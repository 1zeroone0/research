//! Write-ahead log around the Verus-proved `rules::RequestTable`: every state transition is
//! persisted and fsynced BEFORE `RequestTable` is mutated ("WAL-before-Table").

use crate::{
    hash::{decode_hex_32, encode_hex},
    io::{fsync_dir, invalid_data_error, io_error, unix_timestamp_secs_f64},
};
use rules::{Admission, Permit, RequestStatus, RequestTable};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs::{File, OpenOptions},
    io::{self, Seek, SeekFrom, Write},
    os::{
        fd::AsRawFd,
        unix::fs::{FileExt, OpenOptionsExt},
    },
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT_JOURNAL_ID: AtomicU64 = AtomicU64::new(1);

/// Minimal durable storage port for `Journal`, enabling deterministic fault injection in tests.
pub trait JournalStore {
    fn read_all(&self) -> io::Result<Vec<u8>>;
    fn write_all(&mut self, bytes: &[u8]) -> io::Result<()>;
    fn set_len(&mut self, len: u64) -> io::Result<()>;
    fn sync_all(&mut self) -> io::Result<()>;
    fn seek_end(&mut self) -> io::Result<()>;
}

/// Production single-writer file store guarded by `flock(LOCK_EX)`.
pub struct FileJournalStore {
    file: File,
}

impl FileJournalStore {
    fn open_with_flock(path: &Path, nonblocking: bool) -> io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .append(true)
            .create(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(path)?;
        let flags = if nonblocking {
            libc::LOCK_EX | libc::LOCK_NB
        } else {
            libc::LOCK_EX
        };
        loop {
            // SAFETY: `flock` on a valid descriptor owned exclusively by `file`.
            if unsafe { libc::flock(file.as_raw_fd(), flags) } == 0 {
                break;
            }
            let err = io::Error::last_os_error();
            match err.raw_os_error() {
                Some(code) if code == libc::EINTR => continue,
                Some(code) if nonblocking && (code == libc::EWOULDBLOCK || code == libc::EAGAIN) => {
                    return Err(io::Error::new(
                        io::ErrorKind::WouldBlock,
                        format!("{} is in use", path.display()),
                    ));
                }
                _ => return Err(err),
            }
        }
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        fsync_dir(parent)?;
        Ok(Self { file })
    }

    /// Opens the journal file with blocking `flock(LOCK_EX)` (retrying only on `EINTR`).
    pub fn open(path: &Path) -> io::Result<Self> {
        Self::open_with_flock(path, false)
    }

    /// Opens the journal file with non-blocking `flock(LOCK_EX | LOCK_NB)`, failing immediately
    /// with `ErrorKind::WouldBlock` if already held by another writer.
    pub fn open_nonblocking(path: &Path) -> io::Result<Self> {
        Self::open_with_flock(path, true)
    }
}

impl JournalStore for FileJournalStore {
    fn read_all(&self) -> io::Result<Vec<u8>> {
        let len_u64 = self.file.metadata()?.len();
        let len = usize::try_from(len_u64)
            .map_err(|_| io_error("journal exceeds addressable memory"))?;
        let mut buf = vec![0u8; len];
        let mut off = 0usize;
        while off < len {
            let n = self.file.read_at(&mut buf[off..], off as u64)?;
            if n == 0 {
                buf.truncate(off);
                break;
            }
            off += n;
        }
        Ok(buf)
    }

    fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.file.write_all(bytes)
    }

    fn set_len(&mut self, len: u64) -> io::Result<()> {
        self.file.set_len(len)
    }

    fn sync_all(&mut self) -> io::Result<()> {
        self.file.sync_all()
    }

    fn seek_end(&mut self) -> io::Result<()> {
        self.file.seek(SeekFrom::End(0)).map(|_| ())
    }
}

/// Linear settlement token bound to the specific `Journal` instance that minted it.
#[derive(Debug)]
pub struct JournalPermit {
    journal_id: u64,
    inner: Permit,
}

impl JournalPermit {
    pub fn caller(&self) -> u32 {
        self.inner.caller
    }

    pub fn key(&self) -> u64 {
        self.inner.key
    }
}

pub enum JournalAdmission {
    Fresh(JournalPermit),
    Replied,
    Unknown,
}

pub struct Journal<S: JournalStore = FileJournalStore> {
    journal_id: u64,
    table: RequestTable,
    store: S,
    good_offset: u64,
    poisoned: bool,
}

fn halves(h: &[u8; 32]) -> (u128, u128) {
    (
        u128::from_be_bytes(h[..16].try_into().unwrap()),
        u128::from_be_bytes(h[16..].try_into().unwrap()),
    )
}

fn parse_caller_key(v: &Value) -> io::Result<(u32, u64)> {
    let caller = v["caller"]
        .as_u64()
        .and_then(|c| u32::try_from(c).ok())
        .ok_or_else(|| invalid_data_error("damaged log: caller"))?;
    let key = v["key"]
        .as_u64()
        .ok_or_else(|| invalid_data_error("damaged log: key"))?;
    Ok((caller, key))
}

impl Journal<FileJournalStore> {
    /// One writer at a time (blocking `flock`). Requests left open by an earlier writer become `Unknown`.
    pub fn open(path: &Path) -> io::Result<Journal<FileJournalStore>> {
        let store = FileJournalStore::open(path)?;
        Journal::open_with_store(store)
    }

    /// One writer at a time (non-blocking `flock`), failing immediately with `WouldBlock` if locked.
    pub fn open_nonblocking(path: &Path) -> io::Result<Journal<FileJournalStore>> {
        let store = FileJournalStore::open_nonblocking(path)?;
        Journal::open_with_store(store)
    }
}

impl<S: JournalStore> Journal<S> {
    /// Replays a journal from `store`, rejecting unknown event types, truncating any torn tail,
    /// and marking previously open requests `Unknown`.
    pub fn open_with_store(mut store: S) -> io::Result<Journal<S>> {
        let raw = store.read_all()?;
        let mut table = RequestTable::new();
        let mut open_permits: BTreeMap<(u32, u64), Permit> = BTreeMap::new();
        let mut good: u64 = 0;

        for chunk in raw.split_inclusive(|&b| b == b'\n') {
            if !chunk.ends_with(b"\n") {
                break; // torn by a crash; it was never acted on
            }
            let line = std::str::from_utf8(chunk)
                .map_err(|e| invalid_data_error(format!("damaged log: utf8: {e}")))?;
            let v: Value = serde_json::from_str(line)
                .map_err(|e| invalid_data_error(format!("damaged log: {e}")))?;
            match v["event"].as_str() {
                Some("invoke") => {
                    let (caller, key) = parse_caller_key(&v)?;
                    let h = decode_hex_32(v["input"].as_str().unwrap_or(""))
                        .ok_or_else(|| invalid_data_error("damaged log: input"))?;
                    match table.invoke(caller, key, halves(&h)) {
                        Admission::Fresh(permit) => {
                            let prev = open_permits.insert((caller, key), permit);
                            assert!(prev.is_none(), "fresh invoke must not have an existing permit");
                        }
                        Admission::Already(_) => {
                            return Err(invalid_data_error("damaged log: repeated request"));
                        }
                    }
                }
                Some("reply") => {
                    let (caller, key) = parse_caller_key(&v)?;
                    let Some(permit) = open_permits.remove(&(caller, key)) else {
                        return Err(invalid_data_error("damaged log: reply without request"));
                    };
                    assert!(
                        table.mark_replied(permit),
                        "open permit for ({caller}, {key}) must settle to Replied"
                    );
                }
                Some("unknown") => {
                    let (caller, key) = parse_caller_key(&v)?;
                    let Some(permit) = open_permits.remove(&(caller, key)) else {
                        return Err(invalid_data_error("damaged log: unknown without request"));
                    };
                    assert!(
                        table.mark_unknown(permit),
                        "open permit for ({caller}, {key}) must settle to Unknown"
                    );
                }
                other => {
                    return Err(invalid_data_error(format!(
                        "damaged log: unknown event {other:?}"
                    )));
                }
            }
            good = good
                .checked_add(chunk.len() as u64)
                .ok_or_else(|| invalid_data_error("damaged log: size overflow"))?;
        }

        store.set_len(good)?;
        store.sync_all()?;
        store.seek_end()?;
        table.recover();

        Ok(Journal {
            journal_id: NEXT_JOURNAL_ID.fetch_add(1, Ordering::Relaxed),
            table,
            store,
            good_offset: good,
            poisoned: false,
        })
    }

    pub fn next_key(&self) -> u64 {
        self.table.len() as u64 + 1
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    pub fn good_offset(&self) -> u64 {
        self.good_offset
    }

    pub fn status(&self, caller: u32, key: u64) -> Option<RequestStatus> {
        self.table.find(caller, key).map(|i| self.table.get(i).status)
    }

    fn write_record(&mut self, v: Value) -> io::Result<()> {
        if self.poisoned {
            return Err(io_error("journal is poisoned after a persistence failure"));
        }
        let line = format!("{v}\n");
        let bytes = line.as_bytes();
        debug_assert!(bytes.ends_with(b"\n"));

        if let Err(write_err) = self.store.write_all(bytes) {
            let rollback = self
                .store
                .set_len(self.good_offset)
                .and_then(|()| self.store.sync_all())
                .and_then(|()| self.store.seek_end());
            if rollback.is_err() {
                self.poisoned = true;
            }
            return Err(write_err);
        }

        if let Err(sync_err) = self.store.sync_all() {
            self.poisoned = true;
            return Err(sync_err);
        }

        self.good_offset = self
            .good_offset
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| {
                self.poisoned = true;
                io_error("journal offset overflow")
            })?;
        Ok(())
    }

    /// Strict WAL-before-Table admission:
    /// - If `(caller, key)` was seen before, verifies the full 32-byte `input_hash` matches
    ///   (failing closed with `InvalidData` on mismatch) and returns `Replied` or `Unknown`.
    /// - Otherwise, appends and fsyncs `"invoke"` before mutating `RequestTable` and returning
    ///   `JournalAdmission::Fresh(JournalPermit)`.
    pub fn admit(
        &mut self,
        caller: u32,
        key: u64,
        input_hash: &[u8; 32],
        payload: Value,
    ) -> io::Result<JournalAdmission> {
        if self.poisoned {
            return Err(io_error("journal is poisoned after a persistence failure"));
        }
        let h = halves(input_hash);
        if let Some(i) = self.table.find(caller, key) {
            if !self.table.input_matches(caller, key, h) {
                return Err(invalid_data_error(
                    "request key reused with mismatched input hash",
                ));
            }
            return Ok(match self.table.get(i).status {
                RequestStatus::Replied => JournalAdmission::Replied,
                RequestStatus::Invoked | RequestStatus::Unknown => JournalAdmission::Unknown,
            });
        }
        self.write_record(json!({
            "event": "invoke",
            "time": unix_timestamp_secs_f64(),
            "caller": caller,
            "key": key,
            "input": encode_hex(input_hash),
            "what": payload,
        }))?;
        match self.table.invoke(caller, key, h) {
            Admission::Fresh(permit) => Ok(JournalAdmission::Fresh(JournalPermit {
                journal_id: self.journal_id,
                inner: permit,
            })),
            Admission::Already(_) => {
                unreachable!("table.find confirmed absence of ({caller}, {key}) before WAL write")
            }
        }
    }

    /// Strict WAL-before-Table settlement to `Replied`.
    /// Derives `(caller, key)` exclusively from `permit` and verifies `permit` belongs to this
    /// exact `Journal` instance before touching the WAL or `RequestTable`.
    pub fn record_reply(&mut self, permit: JournalPermit, payload: Value) -> io::Result<()> {
        if self.poisoned {
            return Err(io_error("journal is poisoned after a persistence failure"));
        }
        if permit.journal_id != self.journal_id || !self.table.permit_is_open(&permit.inner) {
            return Err(invalid_data_error("request permit is not open in this journal"));
        }
        let (caller, key) = (permit.caller(), permit.key());
        self.write_record(json!({
            "event": "reply",
            "time": unix_timestamp_secs_f64(),
            "caller": caller,
            "key": key,
            "what": payload,
        }))?;
        assert!(
            self.table.mark_replied(permit.inner),
            "permit must settle open request ({caller}, {key}) after WAL commit"
        );
        Ok(())
    }

    /// Strict WAL-before-Table settlement to `Unknown`.
    /// Derives `(caller, key)` exclusively from `permit` and verifies `permit` belongs to this
    /// exact `Journal` instance before touching the WAL or `RequestTable`.
    pub fn record_unknown(&mut self, permit: JournalPermit, reason: &str) -> io::Result<()> {
        if self.poisoned {
            return Err(io_error("journal is poisoned after a persistence failure"));
        }
        if permit.journal_id != self.journal_id || !self.table.permit_is_open(&permit.inner) {
            return Err(invalid_data_error("request permit is not open in this journal"));
        }
        let (caller, key) = (permit.caller(), permit.key());
        self.write_record(json!({
            "event": "unknown",
            "time": unix_timestamp_secs_f64(),
            "caller": caller,
            "key": key,
            "what": reason,
        }))?;
        assert!(
            self.table.mark_unknown(permit.inner),
            "permit must settle open request ({caller}, {key}) after WAL commit"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::sha256_length_prefixed;
    use std::cell::RefCell;
    use std::collections::VecDeque;
    use std::path::PathBuf;
    use std::rc::Rc;

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(label: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "lab-journal-{label}-{}-{:?}",
                std::process::id(),
                std::thread::current().id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[derive(Clone, Debug)]
    enum Fault {
        WriteFail(io::ErrorKind),
        PartialWrite { prefix_bytes: usize, kind: io::ErrorKind },
        SetLenFail(io::ErrorKind),
        SyncFail(io::ErrorKind),
    }

    #[derive(Default)]
    struct SimDisk {
        bytes: Vec<u8>,
        /// What a power cut would leave of `bytes`.
        synced: Vec<u8>,
        cursor: usize,
        write_faults: VecDeque<Fault>,
        set_len_faults: VecDeque<Fault>,
        sync_faults: VecDeque<Fault>,
        write_calls: usize,
    }

    #[derive(Clone)]
    struct SimJournalStore {
        disk: Rc<RefCell<SimDisk>>,
    }

    impl SimJournalStore {
        fn new() -> Self {
            Self {
                disk: Rc::new(RefCell::new(SimDisk::default())),
            }
        }
        fn push_write_fault(&self, f: Fault) {
            self.disk.borrow_mut().write_faults.push_back(f);
        }
        fn push_set_len_fault(&self, f: Fault) {
            self.disk.borrow_mut().set_len_faults.push_back(f);
        }
        fn push_sync_fault(&self, f: Fault) {
            self.disk.borrow_mut().sync_faults.push_back(f);
        }
        fn bytes(&self) -> Vec<u8> {
            self.disk.borrow().bytes.clone()
        }
        fn after_power_cut(&self) -> Self {
            let bytes = self.disk.borrow().synced.clone();
            Self { disk: Rc::new(RefCell::new(SimDisk { bytes, ..SimDisk::default() })) }
        }
        fn write_calls(&self) -> usize {
            self.disk.borrow().write_calls
        }
    }

    impl JournalStore for SimJournalStore {
        fn read_all(&self) -> io::Result<Vec<u8>> {
            Ok(self.disk.borrow().bytes.clone())
        }

        fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
            let mut d = self.disk.borrow_mut();
            d.write_calls += 1;
            if let Some(fault) = d.write_faults.pop_front() {
                match fault {
                    Fault::WriteFail(kind) => return Err(io::Error::new(kind, "injected write error")),
                    Fault::PartialWrite { prefix_bytes, kind } => {
                        let n = prefix_bytes.min(bytes.len());
                        d.bytes.extend_from_slice(&bytes[..n]);
                        d.cursor = d.bytes.len();
                        return Err(io::Error::new(kind, "injected partial write error"));
                    }
                    _ => unreachable!(),
                }
            }
            d.bytes.extend_from_slice(bytes);
            d.cursor = d.bytes.len();
            Ok(())
        }

        fn set_len(&mut self, len: u64) -> io::Result<()> {
            let mut d = self.disk.borrow_mut();
            if let Some(Fault::SetLenFail(kind)) = d.set_len_faults.pop_front() {
                return Err(io::Error::new(kind, "injected set_len error"));
            }
            d.bytes.resize(len as usize, 0);
            Ok(())
        }

        fn sync_all(&mut self) -> io::Result<()> {
            let mut d = self.disk.borrow_mut();
            if let Some(Fault::SyncFail(kind)) = d.sync_faults.pop_front() {
                return Err(io::Error::new(kind, "injected sync_all error"));
            }
            d.synced = d.bytes.clone();
            Ok(())
        }

        fn seek_end(&mut self) -> io::Result<()> {
            let mut d = self.disk.borrow_mut();
            d.cursor = d.bytes.len();
            Ok(())
        }
    }

    #[test]
    fn permit_binding_input_hash_mismatch_and_unknown_event_rejected() {
        let store1 = SimJournalStore::new();
        let store2 = SimJournalStore::new();
        let mut j1 = Journal::open_with_store(store1.clone()).unwrap();
        let mut j2 = Journal::open_with_store(store2.clone()).unwrap();

        let h1 = sha256_length_prefixed(&[b"cmd-1"]);
        let h_other = sha256_length_prefixed(&[b"cmd-different"]);

        let JournalAdmission::Fresh(p1) = j1.admit(1, 10, &h1, json!({"c": 1})).unwrap() else {
            panic!();
        };
        assert_eq!((p1.caller(), p1.key()), (1, 10));

        // Permit minted by j2 cannot settle j1 even if j1 has an open record at index 0!
        let JournalAdmission::Fresh(p_foreign) =
            j2.admit(9, 99, &h_other, json!({"c": 9})).unwrap()
        else {
            panic!();
        };
        let writes_before = store1.write_calls();
        let err = j1.record_reply(p_foreign, json!("forged")).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert_eq!(store1.write_calls(), writes_before, "rejected permit must not write WAL");
        assert_eq!(j1.status(1, 10), Some(RequestStatus::Invoked));

        // Legitimate permit commits reply for exact (1, 10).
        j1.record_reply(p1, json!("ok")).unwrap();
        assert_eq!(j1.status(1, 10), Some(RequestStatus::Replied));

        // Re-admitting with identical input hash returns Replied with zero writes.
        let writes = store1.write_calls();
        assert!(matches!(
            j1.admit(1, 10, &h1, json!({})).unwrap(),
            JournalAdmission::Replied
        ));
        assert_eq!(store1.write_calls(), writes);

        // Re-admitting same (caller, key) with DIFFERENT input hash MUST fail closed!
        let err = j1
            .admit(1, 10, &h_other, json!({}))
            .err()
            .expect("mismatched input hash on Replied must fail");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        // Same input-hash check on Unknown!
        let h2 = sha256_length_prefixed(&[b"cmd-2"]);
        let JournalAdmission::Fresh(p2) = j1.admit(1, 11, &h2, json!({})).unwrap() else {
            panic!();
        };
        j1.record_unknown(p2, "lost").unwrap();
        assert!(matches!(
            j1.admit(1, 11, &h2, json!({})).unwrap(),
            JournalAdmission::Unknown
        ));
        let err = j1
            .admit(1, 11, &h_other, json!({}))
            .err()
            .expect("mismatched input hash on Unknown must fail");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        // Injecting an unknown event type into WAL must fail closed on reopen!
        let unknown_ev = SimJournalStore::new();
        unknown_ev
            .disk
            .borrow_mut()
            .bytes
            .extend_from_slice(br#"{"event":"bogus","caller":1,"key":1}"#);
        unknown_ev.disk.borrow_mut().bytes.push(b'\n');
        let err = Journal::open_with_store(unknown_ev)
            .err()
            .expect("unknown event type must fail closed");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn crash_at_any_byte_never_repeats_a_request() {
        let dir = TempDir::new("crash-byte");
        let whole = dir.0.join("whole");
        let mut j = Journal::open(&whole).unwrap();
        for key in 1..=4u64 {
            let h = sha256_length_prefixed(&[&key.to_le_bytes()]);
            let JournalAdmission::Fresh(p) = j.admit(1, key, &h, json!({"n": key})).unwrap() else {
                panic!()
            };
            match key {
                1 | 3 => j.record_reply(p, json!("ok")).unwrap(),
                2 => j.record_unknown(p, "gone").unwrap(),
                _ => {}
            }
        }
        drop(j);
        let bytes = std::fs::read(&whole).unwrap();
        // Nearly all the time is spent waiting for the disk, so the cuts run on several threads,
        // each on its own file. Leaving the scope panics if any thread did.
        const THREADS: usize = 16;
        let check_cut = |cut: &Path, n: usize| {
            std::fs::write(cut, &bytes[..n]).unwrap();
            let kept: Vec<Value> = bytes[..n]
                .split_inclusive(|b| *b == b'\n')
                .filter(|l| l.ends_with(b"\n"))
                .map(|l| serde_json::from_slice(l).unwrap())
                .collect();
            let has = |e: &str, k: u64| kept.iter().any(|v| v["event"] == e && v["key"] == k);
            let mut j = Journal::open(cut).unwrap();
            for key in 1..=4u64 {
                let h = sha256_length_prefixed(&[&key.to_le_bytes()]);
                match j.admit(1, key, &h, json!({"n": key})).unwrap() {
                    JournalAdmission::Fresh(_) => {
                        assert!(!has("invoke", key), "byte {n}: request {key} started twice")
                    }
                    JournalAdmission::Replied => assert!(has("reply", key), "byte {n}"),
                    JournalAdmission::Unknown => {
                        assert!(has("invoke", key) && !has("reply", key), "byte {n}")
                    }
                }
            }
            drop(j);
            Journal::open(cut).unwrap();
        };
        let checked = AtomicU64::new(0);
        std::thread::scope(|scope| {
            for first in 0..THREADS {
                let (check_cut, checked, bytes) = (&check_cut, &checked, &bytes);
                let cut = dir.0.join(format!("cut-{first}"));
                scope.spawn(move || {
                    for n in (first..=bytes.len()).step_by(THREADS) {
                        check_cut(&cut, n);
                        checked.fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
        });
        assert_eq!(checked.into_inner(), bytes.len() as u64 + 1);
    }

    #[test]
    fn wal_before_table_on_enospc_partial_write_and_poison() {
        let store = SimJournalStore::new();
        let mut j = Journal::open_with_store(store.clone()).unwrap();

        // Clean ENOSPC on admit: table untouched, not poisoned, retry succeeds.
        store.push_write_fault(Fault::WriteFail(io::ErrorKind::StorageFull));
        let h1 = sha256_length_prefixed(&[b"req-1"]);
        let err = j.admit(1, 1, &h1, json!({})).err().unwrap();
        assert_eq!(err.kind(), io::ErrorKind::StorageFull);
        assert!(!j.is_poisoned());
        assert!(j.status(1, 1).is_none(), "a request that never reached the disk counts as made");

        let JournalAdmission::Fresh(p1) = j.admit(1, 1, &h1, json!({})).unwrap() else {
            panic!();
        };

        // Partial write + rollback success keeps journal usable.
        let good_before = j.good_offset();
        store.push_write_fault(Fault::PartialWrite {
            prefix_bytes: 17,
            kind: io::ErrorKind::StorageFull,
        });
        let err = j.record_reply(p1, json!({"ok": 1})).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::StorageFull);
        assert!(!j.is_poisoned());
        assert_eq!(j.status(1, 1), Some(RequestStatus::Invoked));
        assert_eq!(store.bytes().len() as u64, good_before);

        // Partial write where rollback fails -> poisons writer; reopen truncates torn tail.
        let h2 = sha256_length_prefixed(&[b"req-2"]);
        store.push_write_fault(Fault::PartialWrite {
            prefix_bytes: 19,
            kind: io::ErrorKind::StorageFull,
        });
        store.push_set_len_fault(Fault::SetLenFail(io::ErrorKind::Other));
        assert!(j.admit(1, 2, &h2, json!({})).is_err());
        assert!(j.is_poisoned());
        assert!(j.admit(1, 3, &sha256_length_prefixed(&[b"req-3"]), json!({})).is_err());

        let mut j = Journal::open_with_store(store.clone()).unwrap();
        assert!(!j.is_poisoned());
        assert_eq!(j.good_offset(), good_before);
        assert_eq!(j.status(1, 1), Some(RequestStatus::Unknown));
        assert!(j.status(1, 2).is_none());

        // sync_all error after write -> poisons; reopen sees committed record as Unknown.
        store.push_sync_fault(Fault::SyncFail(io::ErrorKind::Other));
        assert!(j.admit(1, 2, &h2, json!({})).is_err());
        assert!(j.is_poisoned(), "the journal went on after a failed fsync");

        let mut j = Journal::open_with_store(store)
            .expect("a torn record was left in front of the next one");
        assert!(matches!(
            j.admit(1, 2, &h2, json!({})).unwrap(),
            JournalAdmission::Unknown
        ));
    }

    #[test]
    fn cross_journal_permit_with_identical_caller_key_index_rejected() {
        let store1 = SimJournalStore::new();
        let store2 = SimJournalStore::new();
        let mut j1 = Journal::open_with_store(store1.clone()).unwrap();
        let mut j2 = Journal::open_with_store(store2.clone()).unwrap();

        let h = sha256_length_prefixed(&[b"identical-cmd"]);

        // Both journals admit identical (caller=1, key=1) at record_index=0!
        let JournalAdmission::Fresh(p1) = j1.admit(1, 1, &h, json!({"n": 1})).unwrap() else {
            panic!();
        };
        let JournalAdmission::Fresh(p2) = j2.admit(1, 1, &h, json!({"n": 1})).unwrap() else {
            panic!();
        };
        assert_eq!((p1.caller(), p1.key()), (1, 1));
        assert_eq!((p2.caller(), p2.key()), (1, 1));

        // Passing j2's permit to j1.record_reply MUST fail closed with zero WAL writes!
        let writes1 = store1.write_calls();
        let err = j1
            .record_reply(p2, json!("cross-journal"))
            .expect_err("a permit from another journal settled a request of this one");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert_eq!(store1.write_calls(), writes1);
        assert_eq!(j1.status(1, 1), Some(RequestStatus::Invoked));

        // Mint a second identical pair at record_index=1 and test record_unknown cross-journal too.
        let h2 = sha256_length_prefixed(&[b"identical-cmd-2"]);
        let JournalAdmission::Fresh(p1_b) = j1.admit(1, 2, &h2, json!({"n": 2})).unwrap() else {
            panic!();
        };
        let JournalAdmission::Fresh(p2_b) = j2.admit(1, 2, &h2, json!({"n": 2})).unwrap() else {
            panic!();
        };
        let writes1_b = store1.write_calls();
        let err = j1
            .record_unknown(p2_b, "cross-journal")
            .expect_err("a permit from another journal settled a request of this one");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert_eq!(store1.write_calls(), writes1_b);
        assert_eq!(j1.status(1, 2), Some(RequestStatus::Invoked));

        // Original permits still settle their own journal cleanly.
        j1.record_reply(p1, json!("legit")).unwrap();
        j1.record_unknown(p1_b, "legit-unknown").unwrap();
        assert_eq!(j1.status(1, 1), Some(RequestStatus::Replied));
        assert_eq!(j1.status(1, 2), Some(RequestStatus::Unknown));
    }

    /// Every step the journal reports as done must be on the disk by then, as what it was.
    #[test]
    fn a_power_cut_loses_nothing_the_journal_reported() {
        let store = SimJournalStore::new();
        let mut j = Journal::open_with_store(store.clone()).unwrap();
        let kept = |key| Journal::open_with_store(store.after_power_cut()).unwrap().status(1, key);
        let start = |j: &mut Journal<_>, key| match j.admit(1, key, &[0; 32], json!({})).unwrap() {
            JournalAdmission::Fresh(permit) => permit,
            _ => panic!("request {key} is not new"),
        };

        let first = start(&mut j, 1);
        assert_eq!(
            kept(1),
            Some(RequestStatus::Unknown),
            "a power cut forgot a request that had started"
        );
        j.record_reply(first, json!("ok")).unwrap();
        assert_eq!(kept(1), Some(RequestStatus::Replied), "a power cut forgot a reply");
        let second = start(&mut j, 2);
        j.record_unknown(second, "gone").unwrap();
        assert_eq!(
            kept(2),
            Some(RequestStatus::Unknown),
            "an unknown outcome was read back as something else"
        );
    }

    /// Two computers can ask for the same job, and then the key is the same too.
    #[test]
    fn a_key_belongs_to_the_computer_that_used_it() {
        let mut j = Journal::open_with_store(SimJournalStore::new()).unwrap();
        let JournalAdmission::Fresh(first) = j.admit(1, 7, &[0; 32], json!({})).unwrap() else {
            panic!();
        };
        j.record_reply(first, json!("ok")).unwrap();
        assert!(
            matches!(j.admit(2, 7, &[0; 32], json!({})), Ok(JournalAdmission::Fresh(_))),
            "a computer's request was taken for another's"
        );
    }

    #[test]
    fn file_journal_store_nonblocking_detects_active_writer() {
        let dir = TempDir::new("flock");
        let path = dir.0.join("trace.jsonl");
        let _j1 = Journal::open(&path).unwrap();
        let err = Journal::open_nonblocking(&path)
            .err()
            .expect("second nonblocking writer must fail with WouldBlock");
        assert_eq!(err.kind(), io::ErrorKind::WouldBlock);
    }
}
