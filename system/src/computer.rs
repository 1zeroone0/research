//! A computer on this machine: created whole from its definition, started when there is room, its agents asked each request once.
//! Its state is /work, one disk. That, and its conversations if the definition says so, is all another can inherit.
//! This host never opens such a disk: an agent wrote it, and a filesystem is code's way into a kernel.
use crate::{dial, journal::*};
use serde_json::{json, Map, Value};
use std::{collections::{BTreeMap, BTreeSet}, fs::{self, File, OpenOptions}, io::{self, Read, Seek, SeekFrom, Write}, os::fd::AsRawFd, path::{Path, PathBuf}, process::Command};

const ROOT: &str = "/srv/lab";
const CLIS: [&str; 4] = ["shell", "claude", "codex", "agy"];
const MAX_DEFINITION: u64 = 16 << 20;
const MAX_AGENTS: usize = 32;
const CLI_MB: u64 = 512; // what one agent's CLI is counted as, outside its computer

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
/// r0001-1: the first snapshot of that run.
fn snapshot_name(s: &str) -> bool { s.split_once('-').is_some_and(|(run, n)| crate::run_number(run).is_ok() && !n.is_empty() && n.len() < 6 && n.bytes().all(|b| b.is_ascii_digit())) }
fn file_name(s: &str) -> bool { !s.is_empty() && s.len() < 256 && s != "." && s != ".." && !s.contains(['/', '\0']) }
fn check_files(files: &Map<String, Value>) -> io::Result<()> {
    for (name, v) in files {
        if !file_name(name) { return Err(bad(format!("not a file name: {name}"))); }
        match v { Value::String(_) => {} Value::Object(inner) => check_files(inner)?, _ => return Err(bad(format!("{name} must be text, a path or a folder"))) }
    }
    Ok(())
}
/// Its name is also the name of its folder, its trace and its unit.
fn check_agent(name: &str, a: &Value) -> io::Result<()> {
    let wrong = |what: &str| Err(bad(format!("agent {name}: {what}")));
    if name.is_empty() || name.len() > 16 || !name.starts_with(|c: char| c.is_ascii_lowercase()) || !name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit()) { return wrong("its name must be a short word"); }
    let fields = a.as_object().ok_or_else(|| bad("an agent is a set of fields"))?;
    if fields.len() != 4 || ["cli", "effort", "model", "requests"].iter().any(|f| !fields.contains_key(*f)) { return wrong("it has a cli, a model, an effort and requests"); }
    let Some(cli) = a["cli"].as_str().filter(|c| CLIS.contains(c)) else { return wrong("no such CLI") };
    for f in ["model", "effort"] {
        if !a[f].as_str().is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))) { return wrong(&format!("{f} is not a name")); }
        if (cli == "shell") != (a[f] == "none") { return wrong(&format!("every CLI but a shell has to name its {f}")); }
    }
    let requests = a["requests"].as_array().ok_or_else(|| bad("requests must be a list"))?;
    if requests.len() > 100 || !requests.iter().all(|r| r.as_str().is_some_and(|s| !s.trim().is_empty() && s.len() <= 100_000)) { return wrong("up to 100 requests, each some text"); }
    Ok(())
}
/// Refused before anything is made. Every field is present, known and within its limits.
pub fn check(d: &Value) -> io::Result<()> {
    let fields = d.as_object().ok_or_else(|| bad("a definition is a set of fields"))?;
    const KNOWN: [&str; 11] = ["agents", "conversation", "disk", "inherits", "inkling", "memory", "minutes", "network", "processors", "sample", "work"];
    if let Some(f) = KNOWN.iter().find(|f| !fields.contains_key(**f)) { return Err(bad(format!("{f} is missing"))); }
    if let Some(f) = fields.keys().find(|f| !KNOWN.contains(&f.as_str())) { return Err(bad(format!("a computer has no '{f}'"))); }
    let within = |f: &str, low: u64, high: u64| match d[f].as_u64() { Some(n) if (low..=high).contains(&n) => Ok(()), _ => Err(bad(format!("{f} must be {low} to {high}"))) };
    within("processors", 1, 24)?; within("memory", 1, 32)?; within("disk", 1, 200)?; within("minutes", 1, 1440)?; within("inkling", 0, 1000)?; within("sample", 1, 1000)?;
    if d["network"] != "internet" { return Err(bad("the only network is internet")); }
    let agents = d["agents"].as_object().ok_or_else(|| bad("agents must be a set, by name"))?;
    if agents.len() > MAX_AGENTS { return Err(bad(format!("up to {MAX_AGENTS} agents"))); }
    for (name, a) in agents { check_agent(name, a)?; }
    check_files(d["work"].as_object().ok_or_else(|| bad("work must be a set of files"))?)?;
    let conversation = d["conversation"].as_bool().ok_or_else(|| bad("conversation must be true or false"))?;
    match &d["inherits"] {
        Value::Null if conversation => Err(bad("there is no conversation to continue")),
        Value::Null => Ok(()),
        Value::Object(i) if i.len() == 2 && (i.get("computer").is_some_and(Value::is_string) || i.get("snapshot").and_then(Value::as_str).is_some_and(snapshot_name))
            && i.get("folder").and_then(Value::as_str).is_some_and(|f| f == "." || f.bytes().all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b)) && file_name(f)) => Ok(()),
        _ => Err(bad("inherits names a computer or a snapshot, and one folder or '.'")),
    }
}

pub struct Computer { pub run: String, pub active: bool, pub definition: Value, pub agents: BTreeMap<String, Vec<Request>> }
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Request { Running, Finished, Failed(i64), Unknown }

/// Every computer and agent that is on. One question however many runs there are, asked before their files are read, so an end in between is still seen.
fn on() -> io::Result<BTreeSet<String>> {
    let units = Command::new("systemctl").args(["list-units", "--plain", "--no-legend", "--full", "--state=active,reloading", "computer@*", "agent-*"]).output()?;
    if !units.status.success() { return Err(bad("systemd doesn't say what is on")); }
    Ok(String::from_utf8_lossy(&units.stdout).lines().filter_map(|l| l.split_whitespace().next()?.strip_suffix(".service").map(Into::into)).collect())
}
fn describe(run: &str) -> io::Result<Computer> { read(run, &on()?) }
fn read(run: &str, on: &BTreeSet<String>) -> io::Result<Computer> {
    let dir = at("runs").join(run);
    let m: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
    let mut agents = BTreeMap::new();
    for a in m["definition"]["agents"].as_object().into_iter().flatten().map(|(a, _)| a) {
        let mut requests = Vec::new();
        while dir.join(format!("conversations/{a}/{}-prompt.txt", requests.len() + 1)).exists() {
            let n = requests.len() + 1;
            let open = on.contains(&format!("agent-{run}-{a}-{n}"));
            requests.push(match fs::read_to_string(dir.join(format!("trace/{a}-{n}.exit"))).map(|s| s.trim().parse::<i64>()) {
                Ok(Ok(0)) => Request::Finished, Ok(Ok(code)) => Request::Failed(code),
                _ if open => Request::Running, _ => Request::Unknown,
            });
        }
        agents.insert(a.clone(), requests);
    }
    Ok(Computer { run: run.into(), active: on.contains(&format!("computer@{run}")), definition: m["definition"].clone(), agents })
}
/// It gave every agent every request, and each finished.
fn whole(c: &Computer) -> bool { c.agents.iter().all(|(a, r)| r.len() == c.definition["agents"][a]["requests"].as_array().map_or(0, Vec::len) && r.iter().all(|r| *r == Request::Finished)) }
/// Every computer that wasn't discarded, by id.
fn all() -> io::Result<BTreeMap<String, Computer>> {
    let (mut found, on) = (BTreeMap::new(), on()?);
    for e in fs::read_dir(at("runs"))? {
        let e = e?;
        if e.path().join("discarded").exists() { continue; }
        let c = read(e.file_name().to_str().ok_or_else(|| bad("not a run"))?, &on)?;
        found.insert(id(&c.definition), c);
    }
    Ok(found)
}
/// What was measured, and beside it the last thing each agent said.
pub fn status() -> io::Result<Value> {
    let _one = lock()?;
    Ok(all()?.into_iter().map(|(id, c)| {
        let dir = at("runs").join(&c.run);
        let agents: Map<String, Value> = c.agents.iter().map(|(a, r)| {
            let commands = fs::read_to_string(dir.join(format!("trace/{a}.jsonl"))).map_or(0, |t| t.matches("\"event\":\"invoke\"").count());
            (a.clone(), json!({"cli": c.definition["agents"][a]["cli"], "commands": commands, "said": if r.is_empty() { None } else { said(&dir.join(format!("conversations/{a}/{}.jsonl", r.len()))) },
                "asked": c.definition["agents"][a]["requests"].as_array().map_or(0, Vec::len), "requests": r.iter().map(|r| match r {
                    Request::Running => json!("running"), Request::Finished => json!("finished"), Request::Failed(code) => json!(code), Request::Unknown => json!("unknown"),
                }).collect::<Vec<_>>()}))
        }).collect();
        json!({"id": id, "run": c.run, "active": c.active, "agents": agents, "minutes": c.definition["minutes"], "memory": c.definition["memory"],
            "began": fs::metadata(dir.join("trace/kernel.txt")).and_then(|m| m.created()).ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()),
            "used": used(&dir)})
    }).collect())
}
/// What running it has cost, over every time it was started. `lab stop` writes one file for each.
fn used(dir: &Path) -> Option<Value> {
    let each: Vec<Value> = fs::read_dir(dir.join("trace")).ok()?.filter_map(|e| Some(e.ok()?.path()))
        .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("used-")))
        .filter_map(|p| serde_json::from_str(&fs::read_to_string(p).ok()?).ok()).collect();
    let all = |k: &str| each.iter().filter_map(|v| v[k].as_u64()).collect::<Vec<_>>();
    Some(json!({"cpu_seconds": all("cpu_seconds").iter().sum::<u64>(), "memory_mb": all("memory_mb").into_iter().max()?}))
}
/// The last text in the end of a conversation, whichever CLI wrote it.
fn said(path: &Path) -> Option<String> {
    fn text(v: &Value) -> Option<&str> { match v {
        Value::Object(o) => o.get("text").and_then(Value::as_str).or_else(|| o.values().rev().find_map(text)), Value::Array(a) => a.iter().rev().find_map(text), _ => None } }
    let mut f = File::open(path).ok()?;
    let n = f.metadata().ok()?.len(); f.seek(SeekFrom::Start(n.saturating_sub(1 << 16))).ok()?;
    let mut b = Vec::new(); f.read_to_end(&mut b).ok()?;
    String::from_utf8_lossy(&b).lines().rev().filter_map(|l| serde_json::from_str::<Value>(l).ok()).find_map(|v| text(&v).map(|t| t.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(160).collect()))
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
/// What an agent said before is kept beside what it says next. One of the same name and CLI also continues from it.
fn inherit_conversations(old: &Path, new: &Path, d: &Value) -> io::Result<()> {
    let from: Value = serde_json::from_slice(&fs::read(old.with_file_name("manifest.json"))?)?;
    for (a, v) in d["agents"].as_object().unwrap() {
        if from["definition"]["agents"][a]["cli"] != v["cli"] { return Err(bad(format!("there is no conversation for {a} to continue"))); }
    }
    for e in fs::read_dir(old)? {
        let e = e?; let to = new.join(e.file_name());
        fs::create_dir(&to)?;
        run("cp", &["-aT", "--reflink=always", text(&e.path())?, text(&to.join("before"))?])?;
        let native = to.join("before/native");
        if native.exists() { fs::rename(&native, to.join("native"))?; }
    }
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
    let i = &d["inherits"];
    let parent = match (i["computer"].as_str(), i["snapshot"].as_str()) {
        (Some(p), _) => {
            let p = known.get(p).ok_or_else(|| bad("the computer it inherits from does not exist"))?;
            if p.active || !whole(p) { return Err(bad(format!("{} has not ended. Inherit from a snapshot of it instead", p.run))); }
            Some(at("runs").join(&p.run))
        }
        (_, Some(s)) => Some(at("snapshots").join(s)).filter(|p| p.join("manifest.json").exists()).map_or_else(|| Err(bad(format!("no snapshot {s}"))), |p| Ok(Some(p)))?,
        _ => None,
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
    if d["conversation"] == true { inherit_conversations(&parent.as_ref().unwrap().join("conversations"), &new.join("conversations"), &d)?; }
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

/// What a slice may use, less what was promised to the computers that are on. Nothing is promised twice.
fn room(slice: &str, each: impl Fn(&Value) -> u64) -> io::Result<u64> {
    let max = Command::new("systemctl").args(["show", "-P", "MemoryMax", slice]).output()?;
    let max: u64 = String::from_utf8_lossy(&max.stdout).trim().parse().map_err(|_| bad(format!("{slice} has no limit")))?;
    Ok((max >> 20).saturating_sub(all()?.values().filter(|c| c.active).map(|c| each(&c.definition)).sum()))
}
fn memory(d: &Value) -> u64 { d["memory"].as_u64().unwrap_or(1) * 1024 + 512 } // its own, and some for its devices
fn clis(d: &Value) -> u64 { d["agents"].as_object().map_or(0, |a| a.values().filter(|a| a["cli"] != "shell").count() as u64 * CLI_MB) }
/// The machine is built to the definition's own limits. `lab start` has cleared what a dead one left. False: no room now.
pub fn start(run_name: &str) -> io::Result<bool> {
    let _one = lock()?;
    let c = describe(run_name)?;
    if c.active { return Ok(true); }
    if memory(&c.definition) > room("lab.slice", memory)? || clis(&c.definition) > room("agents.slice", clis)? { return Ok(false); }
    let d = &c.definition;
    let n: u32 = run_name[1..].parse().map_err(io::Error::other)?;
    let unit = PathBuf::from(format!("/run/systemd/system/computer@{run_name}.service.d"));
    fs::create_dir_all(&unit)?;
    fs::write(unit.join("limits.conf"), format!("[Service]\nCPUQuota={}%\nMemoryMax={}M\nRuntimeMaxSec={}min\n",
        d["processors"].as_u64().unwrap_or(1) * 100, memory(d), d["minutes"]))?;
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
        if dial(text(&socket)?, 1).is_ok() { return run("runuser", &["-u", "computers", "--", "chmod", "0666", text(&socket)?]).map(|()| true); } // the folder keeps out all but agents
        if !on()?.contains(&format!("computer@{run_name}")) { break; }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    let said = Command::new("runuser").args(["-u", "computers", "--", "tail", "-n", "5", text(&console)?]).output()?;
    Err(bad(format!("{run_name} did not start: {}", String::from_utf8_lossy(&said.stdout))))
}
/// Marks request n of an agent as asked and writes its prompt; `lab ask` then starts the CLI. If that never happens the
/// outcome is unknown, and it is not asked again. The caller holds the lock.
pub fn ask(run_name: &str, agent: &str, n: usize) -> io::Result<String> {
    let c = describe(run_name)?;
    let (d, asked) = (&c.definition, c.agents.get(agent).ok_or_else(|| bad("no such agent"))?);
    let a = &d["agents"][agent];
    let request = n.checked_sub(1).and_then(|i| a["requests"][i].as_str()).ok_or_else(|| bad("no such request"))?;
    if !c.active { return Err(bad(format!("{run_name} is not running"))); }
    if asked.len() != n - 1 || asked.iter().any(|r| *r != Request::Finished) { return Err(bad("an agent is given its requests once, in order, each after the last has finished")); }
    let folder = at("runs").join(run_name).join("conversations").join(agent);
    if !folder.exists() { fs::create_dir(&folder)?; run("chown", &["agents:agents", text(&folder)?])?; }
    let mut f = OpenOptions::new().write(true).create_new(true).open(folder.join(format!("{n}-prompt.txt")))?;
    f.write_all(request.as_bytes())?; f.sync_all()?;
    let continues = if n > 1 || d["conversation"] == true { "yes" } else { "no" };
    let others: Vec<_> = c.agents.keys().filter(|b| *b != agent).map(String::as_str).collect();
    let about = format!("It has {} processors, {} GB of memory, {} GB of disk and {} minutes. You are agent {agent}.{} Every agent's conversation, yours included, can be read in /conversations.",
        d["processors"], d["memory"], d["disk"], d["minutes"], if others.is_empty() { String::new() } else { format!(" You share it, with everything in it, with {}.", others.join(", ")) });
    let s = |f: &str| a[f].as_str().unwrap_or("none").to_owned();
    Ok([s("cli"), s("model"), s("effort"), continues.into(), d["minutes"].to_string(), about].join("\n"))
}
