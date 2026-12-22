//! A computer on this machine: created whole from its definition, started with its limits, asked each request once.
//! Its state is /work, one disk. That, and the conversation if the definition says so, is all another can inherit.
//! This host never opens such a disk: an agent wrote it, and a filesystem is code's way into a kernel.
use crate::{dial, journal::*};
use serde_json::{json, Map, Value};
use std::{collections::BTreeMap, fs::{self, File, OpenOptions}, io::{self, Read, Write}, os::fd::AsRawFd, path::{Path, PathBuf}, process::Command};

const ROOT: &str = "/srv/lab";
const AGENTS: [&str; 4] = ["shell", "claude", "codex", "agy"];
const MAX_DEFINITION: u64 = 16 << 20;

fn at(path: &str) -> PathBuf { Path::new(ROOT).join(path) }
fn run(program: &str, args: &[&str]) -> io::Result<()> {
    let out = Command::new(program).args(args).output()?;
    if out.status.success() { return Ok(()); }
    Err(bad(format!("{program} {}: {}", args.join(" "), String::from_utf8_lossy(&out.stderr).trim())))
}
fn text(path: &Path) -> io::Result<&str> { path.to_str().ok_or_else(|| bad("not a readable path")) }
/// Held while computers are created, asked or described, so nobody sees one halfway.
fn lock() -> io::Result<File> {
    let f = OpenOptions::new().write(true).create(true).truncate(false).open(at(".lock"))?;
    // SAFETY: flock on a descriptor this function owns.
    if unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX) } != 0 { return Err(io::Error::last_os_error()); }
    Ok(f)
}

/// The same as `id` in lib/default.nix: sorted, compact JSON.
pub fn id(definition: &Value) -> String {
    use sha2::{Digest, Sha256};
    hex(&Sha256::digest(definition.to_string().as_bytes())[..8])
}
fn file_name(s: &str) -> bool { !s.is_empty() && s.len() < 256 && s != "." && s != ".." && !s.contains(['/', '\0']) }
fn check_files(files: &Map<String, Value>) -> io::Result<()> {
    for (name, v) in files {
        if !file_name(name) { return Err(bad(format!("not a file name: {name}"))); }
        match v { Value::String(_) => {} Value::Object(inner) => check_files(inner)?, _ => return Err(bad(format!("{name} must be text, a path or a folder"))) }
    }
    Ok(())
}
/// Refused before anything is made. Every field is present, known and within its limits.
pub fn check(d: &Value) -> io::Result<()> {
    let fields = d.as_object().ok_or_else(|| bad("a definition is a set of fields"))?;
    const KNOWN: [&str; 14] = ["agent", "conversation", "disk", "effort", "inherits", "inkling", "memory", "minutes", "model", "network", "processors", "requests", "sample", "work"];
    if let Some(f) = KNOWN.iter().find(|f| !fields.contains_key(**f)) { return Err(bad(format!("{f} is missing"))); }
    if let Some(f) = fields.keys().find(|f| !KNOWN.contains(&f.as_str())) { return Err(bad(format!("a computer has no '{f}'"))); }
    let within = |f: &str, low: u64, high: u64| match d[f].as_u64() { Some(n) if (low..=high).contains(&n) => Ok(()), _ => Err(bad(format!("{f} must be {low} to {high}"))) };
    within("processors", 1, 24)?; within("memory", 1, 32)?; within("disk", 1, 200)?; within("minutes", 1, 1440)?; within("inkling", 0, 1000)?; within("sample", 1, 1000)?;
    if d["network"] != "internet" { return Err(bad("the only network is internet")); }
    if !d["agent"].as_str().is_some_and(|a| AGENTS.contains(&a)) { return Err(bad("no such agent")); }
    for f in ["model", "effort"] {
        if !d[f].as_str().is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))) { return Err(bad(format!("{f} is not a name"))); }
    }
    let requests = d["requests"].as_array().ok_or_else(|| bad("requests must be a list"))?;
    if requests.len() > 100 || !requests.iter().all(|r| r.as_str().is_some_and(|s| !s.trim().is_empty() && s.len() <= 100_000)) { return Err(bad("up to 100 requests, each some text")); }
    check_files(d["work"].as_object().ok_or_else(|| bad("work must be a set of files"))?)?;
    let conversation = d["conversation"].as_bool().ok_or_else(|| bad("conversation must be true or false"))?;
    match &d["inherits"] {
        Value::Null if conversation => Err(bad("there is no conversation to continue")),
        Value::Null => Ok(()),
        Value::Object(i) if i.len() == 2 && i.get("computer").is_some_and(Value::is_string)
            && i.get("folder").and_then(Value::as_str).is_some_and(|f| f == "." || f.bytes().all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b)) && file_name(f)) => Ok(()),
        _ => Err(bad("inherits names a computer and one folder, or '.'")),
    }
}

pub struct Computer { pub run: String, pub active: bool, pub definition: Value, pub requests: Vec<Request> }
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Request { Running, Finished, Failed(i64), Unknown }

fn active(unit: &str) -> bool { Command::new("systemctl").args(["is-active", "--quiet", unit]).status().is_ok_and(|s| s.success()) }
fn describe(run: &str) -> io::Result<Computer> {
    let dir = at("runs").join(run);
    let m: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
    let mut requests = Vec::new();
    while dir.join(format!("conversations/{}-prompt.txt", requests.len() + 1)).exists() {
        let n = requests.len() + 1;
        let open = active(&format!("agent-{run}-{n}")); // asked before reading the file, so an end in between is still seen
        requests.push(match fs::read_to_string(dir.join(format!("trace/{n}.exit"))).map(|s| s.trim().parse::<i64>()) {
            Ok(Ok(0)) => Request::Finished, Ok(Ok(code)) => Request::Failed(code),
            _ if open => Request::Running, _ => Request::Unknown,
        });
    }
    Ok(Computer { run: run.into(), active: active(&format!("computer@{run}")), definition: m["definition"].clone(), requests })
}
/// Every computer that wasn't discarded, by id.
fn all() -> io::Result<BTreeMap<String, Computer>> {
    let mut found = BTreeMap::new();
    for e in fs::read_dir(at("runs"))? {
        let e = e?;
        if e.path().join("discarded").exists() { continue; }
        let c = describe(e.file_name().to_str().ok_or_else(|| bad("not a run"))?)?;
        found.insert(id(&c.definition), c);
    }
    Ok(found)
}
pub fn status() -> io::Result<Value> {
    let _one = lock()?;
    Ok(all()?.into_iter().map(|(id, c)| json!({"id": id, "run": c.run, "active": c.active, "requests": c.requests.iter().map(|r| match r {
        Request::Running => json!("running"), Request::Finished => json!("finished"), Request::Failed(code) => json!(code), Request::Unknown => json!("unknown"),
    }).collect::<Vec<_>>()})).collect())
}

fn put_files(dir: &Path, files: &Map<String, Value>) -> io::Result<()> {
    for (name, v) in files {
        let to = dir.join(name);
        if to.symlink_metadata().is_ok() { return Err(bad(format!("{name} is already there"))); }
        match v {
            Value::Object(inner) => { fs::create_dir(&to)?; put_files(&to, inner)?; }
            // Nix writes a path as where it stored the files.
            Value::String(s) if s.starts_with("/nix/store/") && !s.contains(['\n', ' ']) && !s.contains("..") => {
                run("cp", &["-rT", "--no-dereference", "--reflink=auto", "--preserve=mode,links", s, text(&to)?])?;
                run("chmod", &["-R", "u+w", text(&to)?])?;
            }
            Value::String(s) => fs::write(&to, s)?,
            _ => unreachable!("checked"),
        }
    }
    Ok(())
}
/// Permanent and never reused, even if a run is deleted.
fn next_run() -> io::Result<String> {
    let n: u32 = fs::read_to_string(at("next")).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(1);
    if n > 9999 { return Err(bad("out of run numbers")); }
    let mut f = File::create(at("next.tmp"))?;
    writeln!(f, "{}", n + 1)?; f.sync_all()?;
    fs::rename(at("next.tmp"), at("next"))?;
    Ok(format!("r{n:04}"))
}
fn disk_size(d: &Value) -> u64 { d["disk"].as_u64().unwrap_or(1) << 30 }
/// Has a throwaway machine put the inherited files and the given ones on the new disk.
fn fill(new: &Path, files: &Map<String, Value>, old: Option<&Path>, folder: &str) -> io::Result<()> {
    let (given, tar, parent) = (new.join("given"), new.join("given.tar"), new.join("parent.img"));
    fs::create_dir(&given)?; put_files(&given, files)?;
    run("tar", &["-C", text(&given)?, "--sort=name", "--owner=4000", "--group=4000", "-cf", text(&tar)?, "."])?;
    fs::remove_dir_all(&given)?;
    match old { Some(p) => run("cp", &["--reflink=always", text(p)?, text(&parent)?])?, _ => File::create(&parent)?.set_len(1 << 20)? }
    fs::write(new.join("machine"), format!("FOLDER={}\n", if old.is_some() { folder } else { "" }))?;
    let console = new.join("console"); File::create(&console)?;
    for f in [&new.join("work.img"), &tar, &parent, &console] { run("chown", &["computers:computers", text(f)?])?; } // the files, not their folder: it can't swap one for a link
    let made = run("systemctl", &["start", "make"]);
    let said = fs::read_to_string(&console).unwrap_or_default();
    if made.is_err() || !said.lines().any(|l| l.trim() == "MADE") { return Err(bad(format!("could not make its disk: {}", said.lines().rev().take(5).collect::<Vec<_>>().join(" / ")))); }
    for f in [&tar, &parent, &new.join("machine"), &console] { fs::remove_file(f)?; }
    Ok(())
}
/// The same definition is the same computer: asking again returns it. It appears whole or not at all.
pub fn create(input: impl Read) -> io::Result<String> {
    let mut given = String::new();
    input.take(MAX_DEFINITION).read_to_string(&mut given)?;
    let d: Value = serde_json::from_str(&given)?;
    check(&d)?;
    let _one = lock()?;
    let known = all()?;
    if let Some(c) = known.get(&id(&d)) { return Ok(c.run.clone()); }
    let parent = match d["inherits"]["computer"].as_str() {
        None => None,
        Some(p) => {
            let p = known.get(p).ok_or_else(|| bad("the computer it inherits from does not exist"))?;
            let asked = p.definition["requests"].as_array().map_or(0, Vec::len);
            if p.active || p.requests.len() != asked || p.requests.iter().any(|r| *r != Request::Finished) { return Err(bad(format!("{} has not ended", p.run))); }
            Some(at("runs").join(&p.run))
        }
    };
    let name = next_run()?;
    let new = at("building");
    run("systemctl", &["stop", "make"])?; // left by a crash; no command ever ran in it
    if new.exists() { fs::remove_dir_all(&new)?; }
    fs::create_dir(&new)?;
    let (disk, folder) = (new.join("work.img"), d["inherits"]["folder"].as_str().unwrap_or("."));
    let old = parent.as_ref().map(|p| p.join("work.img"));
    File::create(&disk)?.set_len(disk_size(&d))?;
    fill(&new, d["work"].as_object().unwrap(), old.as_deref(), folder)?;
    for dir in ["conversations", "trace"] { fs::create_dir(new.join(dir))?; }
    if d["conversation"] == true { run("cp", &["-aT", "--reflink=always", text(&parent.as_ref().unwrap().join("conversations/native"))?, text(&new.join("conversations/native"))?])?; }
    run("chown", &["-R", "agents:agents", text(&new.join("conversations"))?, text(&new.join("trace"))?])?;
    run("chown", &["computers:computers", text(&disk)?])?; run("chmod", &["0600", text(&disk)?])?;
    fs::write(new.join("manifest.json"), format!("{}\n", json!({"id": id(&d), "run": name, "created": now(),
        "parent": parent.as_ref().and_then(|p| p.file_name()).and_then(|n| n.to_str()),
        "system": fs::read_link("/run/current-system").ok(), "definition": d})))?;
    run("sync", &["-f", ROOT])?;
    fs::rename(&new, at("runs").join(&name))?;
    File::open(at("runs"))?.sync_all()?;
    Ok(name)
}

/// The limits are the definition's own, and the machine is built to them. `lab start` has cleared what a dead one left.
pub fn start(run_name: &str) -> io::Result<()> {
    let c = describe(run_name)?;
    if c.active { return Ok(()); }
    let d = &c.definition;
    let n: u32 = run_name[1..].parse().map_err(io::Error::other)?;
    let unit = PathBuf::from(format!("/run/systemd/system/computer@{run_name}.service.d"));
    fs::create_dir_all(&unit)?;
    fs::write(unit.join("limits.conf"), format!("[Service]\nAllowedCPUs=0-{}\nMemoryMax={}M\nRuntimeMaxSec={}min\n",
        d["processors"].as_u64().unwrap_or(1) - 1, d["memory"].as_u64().unwrap_or(1) * 1024 + 512, d["minutes"]))?; // its memory, and some for its devices
    let jobs = at("jobs").join(run_name);
    fs::create_dir_all(&jobs)?;
    fs::write(jobs.join("limit"), d["inkling"].to_string())?;
    run("chown", &["agents:agents", text(&jobs)?])?; run("chmod", &["0750", text(&jobs)?])?;
    let scratch = at("runs").join(run_name).join("scratch.img"); // /tmp: kept as evidence, never inherited
    if !scratch.exists() { File::create(&scratch)?.set_len(disk_size(d))?; }
    run("chown", &["computers:computers", text(&scratch)?])?; run("chmod", &["0600", text(&scratch)?])?;
    let lines = PathBuf::from("/run/lab").join(run_name);
    fs::create_dir(&lines)?;
    let address = |last: u32| format!("10.231.{}.{}", n / 64, n % 64 * 4 + last);
    fs::write(lines.join("machine"), format!("PROCESSORS={}\nMEMORY={}\nADDRESS={}\nGATEWAY={}\nTAP=lab{n}\n", d["processors"], d["memory"], address(2), address(1)))?;
    run("chown", &["computers:agents", text(&lines)?])?; run("chmod", &["0750", text(&lines)?])?;
    run("systemctl", &["daemon-reload"])?;
    run("systemctl", &["start", &format!("computer@{run_name}")])?;
    // From here the machine's own program can write to this folder, so root no longer opens anything in it.
    let (socket, console) = (lines.join("vsock"), lines.join("console"));
    let began = std::time::Instant::now();
    while began.elapsed().as_secs() < 30 { // ready once it takes a connection; its trace has started by then
        if dial(text(&socket)?, 1).is_ok() { return run("runuser", &["-u", "computers", "--", "chmod", "0666", text(&socket)?]); } // the folder keeps out all but agents
        if !active(&format!("computer@{run_name}")) { break; }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    let said = Command::new("runuser").args(["-u", "computers", "--", "tail", "-n", "5", text(&console)?]).output()?;
    Err(bad(format!("{run_name} did not start: {}", String::from_utf8_lossy(&said.stdout))))
}
/// Marks request n as asked and writes its prompt; `lab ask` then starts the agent. If that never happens the
/// outcome is unknown, and it is not asked again. The caller holds the lock.
pub fn ask(run_name: &str, n: usize) -> io::Result<String> {
    let c = describe(run_name)?;
    let d = &c.definition;
    let request = n.checked_sub(1).and_then(|i| d["requests"][i].as_str()).ok_or_else(|| bad("no such request"))?;
    if !c.active { return Err(bad(format!("{run_name} is not running"))); }
    if c.requests.len() != n - 1 || c.requests.iter().any(|r| *r != Request::Finished) { return Err(bad("requests are given once, in order, each after the last has finished")); }
    let mut f = OpenOptions::new().write(true).create_new(true).open(at("runs").join(run_name).join(format!("conversations/{n}-prompt.txt")))?;
    f.write_all(request.as_bytes())?; f.sync_all()?;
    let continues = if n > 1 || d["conversation"] == true { "yes" } else { "no" };
    let s = |f: &str| d[f].as_str().unwrap_or("default").to_owned();
    Ok([s("agent"), s("model"), s("effort"), continues.into(), d["minutes"].to_string(),
        format!("{} processors, {} GB of memory, {} GB of disk and {} minutes", d["processors"], d["memory"], d["disk"], d["minutes"])].join("\n"))
}
