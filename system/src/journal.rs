//! The write-ahead log around the proved table: a request is on disk before its effect starts.
use rules::{Admission, Permit, Status, Table};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{fs::{File, OpenOptions}, io::{self, BufRead, BufReader, Seek, Write}, os::fd::AsRawFd, path::Path, time::*};

pub struct Journal { table: Table, file: File }
pub enum Begin { Fresh(Permit), Replied, Unknown }

pub fn bad(m: impl Into<String>) -> io::Error { io::Error::other(m.into()) }
pub fn now() -> f64 { SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0) }
pub fn sha(parts: &[&[u8]]) -> [u8; 32] {
    let mut h = Sha256::new();
    for p in parts { h.update((p.len() as u64).to_le_bytes()); h.update(p); }
    h.finalize().into()
}
pub fn hex(b: &[u8]) -> String { b.iter().map(|x| format!("{x:02x}")).collect() }
fn halves(h: &[u8; 32]) -> (u128, u128) {
    (u128::from_be_bytes(h[..16].try_into().unwrap()), u128::from_be_bytes(h[16..].try_into().unwrap()))
}

impl Journal {
    /// One writer at a time. Requests left open by an earlier writer become Unknown.
    pub fn open(path: &Path) -> io::Result<Journal> {
        let mut file = OpenOptions::new().read(true).append(true).create(true).open(path)?;
        let began = Instant::now();
        while unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            if began.elapsed() > Duration::from_secs(10) { return Err(bad(format!("{} is in use", path.display()))); }
            std::thread::sleep(Duration::from_millis(50));
        }
        let (mut table, mut good) = (Table::new(), 0u64);
        let mut reader = BufReader::new(&file);
        let mut line = String::new();
        loop {
            line.clear();
            if reader.read_line(&mut line)? == 0 { break; }
            if !line.ends_with('\n') { break; } // torn by a crash; it was never acted on
            let v: Value = serde_json::from_str(&line).map_err(|e| bad(format!("damaged log: {e}")))?;
            let (caller, key) = (v["caller"].as_u64().unwrap_or(0) as u32, v["key"].as_u64().unwrap_or(0));
            match v["event"].as_str() {
                Some("invoke") => {
                    let h = unhex(v["input"].as_str().unwrap_or("")).ok_or_else(|| bad("damaged log: input"))?;
                    if let Admission::Already(_) = table.invoke(caller, key, halves(&h)) { return Err(bad("damaged log: repeated request")); }
                }
                Some("reply") => if !table.replay_reply(caller, key) { return Err(bad("damaged log: reply without request")); },
                _ => {}
            }
            good += line.len() as u64;
        }
        drop(reader);
        file.set_len(good)?;
        file.seek(io::SeekFrom::End(0))?;
        table.recover();
        Ok(Journal { table, file })
    }
    pub fn next_key(&self) -> u64 { self.table.len() as u64 + 1 }

    fn write(&mut self, v: Value) -> io::Result<()> {
        self.file.write_all(format!("{v}\n").as_bytes())?;
        self.file.sync_all()
    }
    /// Only returns a Permit once the request is on disk.
    pub fn begin(&mut self, caller: u32, key: u64, input: &[u8; 32], what: Value) -> io::Result<Begin> {
        match self.table.invoke(caller, key, halves(input)) {
            Admission::Already(i) => Ok(if let Status::Replied = self.table.get(i).status { Begin::Replied } else { Begin::Unknown }),
            Admission::Fresh(permit) => {
                self.write(json!({"event":"invoke","time":now(),"caller":caller,"key":key,"input":hex(input),"what":what}))?;
                Ok(Begin::Fresh(permit))
            }
        }
    }
    pub fn reply(&mut self, permit: Permit, caller: u32, key: u64, what: Value) -> io::Result<()> {
        if !self.table.reply(permit) { return Err(bad("request was already settled")); }
        self.write(json!({"event":"reply","time":now(),"caller":caller,"key":key,"what":what}))
    }
    pub fn lost(&mut self, permit: Permit, caller: u32, key: u64, why: &str) -> io::Result<()> {
        if !self.table.lost(permit) { return Err(bad("request was already settled")); }
        self.write(json!({"event":"unknown","time":now(),"caller":caller,"key":key,"what":why}))
    }
    /// Has any earlier request with exactly this input finished?
    pub fn finished(&self, input: &[u8; 32]) -> bool { self.table.finished_before(halves(input), self.table.len()).is_some() }
}

pub fn unhex(s: &str) -> Option<[u8; 32]> {
    if s.len() != 64 || !s.is_ascii() { return None; }
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() { *o = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()?; }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Stop at every possible byte of the log. It must reopen, and nothing that was on disk may ever start again.
    #[test]
    fn a_crash_at_any_byte_never_repeats_a_request() {
        let dir = std::env::temp_dir().join(format!("journal-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (whole, cut) = (dir.join("whole"), dir.join("cut"));
        let mut j = Journal::open(&whole).unwrap();
        for key in 1..=4u64 {
            let Begin::Fresh(p) = j.begin(1, key, &sha(&[&key.to_le_bytes()]), json!({"n": key})).unwrap() else { panic!() };
            match key { 1 | 3 => j.reply(p, 1, key, json!("ok")).unwrap(), 2 => j.lost(p, 1, key, "gone").unwrap(), _ => {} }
        }
        drop(j);
        let bytes = std::fs::read(&whole).unwrap();
        for n in 0..=bytes.len() {
            std::fs::write(&cut, &bytes[..n]).unwrap();
            let kept: Vec<Value> = bytes[..n].split_inclusive(|b| *b == b'\n').filter(|l| l.ends_with(b"\n")).map(|l| serde_json::from_slice(l).unwrap()).collect();
            let has = |e: &str, k: u64| kept.iter().any(|v| v["event"] == e && v["key"] == k);
            let mut j = Journal::open(&cut).unwrap();
            for key in 1..=4u64 {
                match j.begin(1, key, &sha(&[&key.to_le_bytes()]), json!({"n": key})).unwrap() {
                    Begin::Fresh(_) => assert!(!has("invoke", key), "byte {n}: request {key} started twice"),
                    Begin::Replied => assert!(has("reply", key), "byte {n}"),
                    Begin::Unknown => assert!(has("invoke", key) && !has("reply", key), "byte {n}"),
                }
            }
            drop(j); Journal::open(&cut).unwrap();
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}
