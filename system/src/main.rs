//! guest    in the computer: runs each command it receives. The host trusts nothing it says.
//! execute  outside: the one tool an agent has. Logs, sends to the guest, logs the reply.
//! share    outside: sends what the agents say into their computer, where they can only read it.
//! model    in the computer: asks for an Inkling job and waits.
//! queue    outside: stores one computer's jobs and returns replies to that computer only.
//! receive  outside: writes down one computer's trace.
//! run      outside: carries out a plan. create, start, status and ask are its steps.
//! collect  on the Mac: takes jobs one at a time. A result belongs to the computer that asked, and no other sees it.
use vstd::prelude::*;
verus! {}
mod computer;
#[cfg(target_os = "linux")]
mod guest;
mod journal;
mod runner;
use journal::*;
use serde_json::{json, Value};
use std::{
    env, fs::{self, File, OpenOptions}, io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write},
    os::{fd::{AsRawFd, FromRawFd}, unix::{net::{UnixListener, UnixStream}, process::CommandExt}},
    path::{Path, PathBuf}, process::{Child, Command, ExitStatus, Stdio},
    sync::{mpsc, Arc, Mutex}, thread, time::{Duration, Instant},
};

const MAX_LINE: u64 = 4 << 20;
const MAX_JOB: u64 = 64 << 20;
const MAX_RESULT: u64 = 4 << 20; // what one job may send back. Its script can read weights, so this bounds what could leave the Mac; it does not prevent it
const MAX_PENDING: usize = 16;
const JOB_SECONDS: u64 = 1800;
const SHOWN: usize = 30_000;
const MAX_TRACE: u64 = 4 << 30;

fn passed_listener() -> io::Result<UnixListener> {
    if env::var("LISTEN_FDS").as_deref() != Ok("1") { return Err(bad("expected one socket from systemd")); }
    // SAFETY: systemd passes the listening socket as descriptor 3 and nothing else here owns it.
    unsafe { libc::fcntl(3, libc::F_SETFD, libc::FD_CLOEXEC); Ok(UnixListener::from_raw_fd(3)) }
}
fn read_line(r: &mut impl BufRead) -> io::Result<Value> {
    let mut line = String::new();
    Read::take(&mut *r, MAX_LINE).read_line(&mut line)?;
    if !line.ends_with('\n') { return Err(bad("connection closed early")); }
    serde_json::from_str(&line).map_err(io::Error::from)
}
/// Waits, or kills the whole process group when time runs out.
fn wait(mut child: Child, limit: Duration) -> io::Result<(Option<ExitStatus>, bool)> {
    let group = child.id() as i32;
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || { let _ = tx.send(child.wait()); });
    match rx.recv_timeout(limit) {
        Ok(s) => Ok((Some(s?), false)),
        Err(_) => { unsafe { libc::kill(-group, libc::SIGKILL); } let _ = rx.recv(); Ok((None, true)) }
    }
}
/// The start and end of a long file, with the middle left out.
fn excerpt(path: &Path) -> io::Result<(String, u64)> {
    let mut f = File::open(path)?;
    let n = f.metadata()?.len();
    let mut b = Vec::new();
    if n <= SHOWN as u64 { f.take(SHOWN as u64).read_to_end(&mut b)?; return Ok((String::from_utf8_lossy(&b).into(), n)); }
    Read::by_ref(&mut f).take(SHOWN as u64 / 3).read_to_end(&mut b)?;
    let mut end = Vec::new();
    f.seek(SeekFrom::End(-(SHOWN as i64 * 2 / 3)))?;
    f.take(SHOWN as u64 * 2 / 3).read_to_end(&mut end)?;
    Ok((format!("{}\n[... {} bytes left out; all of it is in {} ...]\n{}", String::from_utf8_lossy(&b),
        n - b.len() as u64 - end.len() as u64, path.display(), String::from_utf8_lossy(&end)), n))
}

fn run_number(run: &str) -> io::Result<u32> {
    match run.strip_prefix('r') { Some(n) if n.len() == 4 => n.parse().map_err(io::Error::other), _ => Err(bad("not a run name")) }
}
/// Cloud Hypervisor's side of a computer's port: name the port, then the line is the guest's.
fn dial(socket: &str, port: u32) -> io::Result<UnixStream> {
    let conn = UnixStream::connect(socket)?;
    conn.set_read_timeout(Some(Duration::from_secs(10)))?;
    (&conn).write_all(format!("CONNECT {port}\n").as_bytes())?;
    let mut line = Vec::new();
    while !line.ends_with(b"\n") { let mut b = [0]; (&conn).read_exact(&mut b)?; line.push(b[0]); } // no further than its own line
    if line.starts_with(b"OK ") { Ok(conn) } else { Err(bad("the computer did not answer")) }
}
/// Takes the first connection, made before any command could run, and no other.
fn receive(file: &str) -> io::Result<()> {
    let listener = passed_listener()?;
    let (first, _) = listener.accept()?;
    io::copy(&mut first.take(MAX_TRACE), &mut OpenOptions::new().create(true).append(true).open(file)?)?;
    loop { drop(listener.accept()?); }
}
/// Returns once the machine has closed its disks and gone.
fn halt(socket: &str) -> io::Result<()> {
    let conn = dial(socket, 1)?;
    (&conn).write_all(b"{\"halt\":true}\n")?;
    let _ = (&conn).read_to_end(&mut Vec::new());
    Ok(())
}
/// Returns once everything written to /work so far is on its disk.
fn sync(socket: &str) -> io::Result<()> {
    let conn = dial(socket, 1)?;
    (&conn).write_all(b"{\"sync\":true}\n")?;
    read_line(&mut BufReader::new(&conn)).map(|_| ())
}
/// Copies a run while its computer's disks are held still. If this stops, the connection closes and they carry on.
fn copy(socket: &str, from: &str, to: &str) -> io::Result<()> {
    let held = if Path::new(socket).exists() {
        let conn = dial(socket, 1)?;
        (&conn).write_all(b"{\"hold\":true}\n")?;
        if let Some(e) = read_line(&mut BufReader::new(&conn))?["error"].as_str() { return Err(bad(e)); }
        Some(conn)
    } else { None };
    let done = Command::new("cp").args(["-a", "--reflink=always", from, to]).status()?;
    drop(held);
    if done.success() { Ok(()) } else { Err(bad("could not copy the run")) }
}
/// Sends each conversation as it grows. Nothing comes back, so what is kept out here can't be changed from inside.
fn share(socket: &str, dir: &str) -> io::Result<()> {
    fn files(dir: &Path, found: &mut Vec<PathBuf>) -> io::Result<()> {
        for e in fs::read_dir(dir)? {
            let e = e?; let (path, kind) = (e.path(), e.file_type()?);
            if kind.is_dir() && e.file_name() != "native" { files(&path, found)?; } // the CLI's own copy says the same
            else if kind.is_file() && path.extension().is_some_and(|x| x == "txt" || x == "jsonl") { found.push(path); }
        }
        Ok(())
    }
    let send = |path: &Path, bytes: &[u8]| -> io::Result<()> {
        let conn = dial(socket, 1)?;
        send_job(&conn, &json!({"conversation": path.strip_prefix(dir).map_err(io::Error::other)?, "bytes": bytes.len()}), bytes)?;
        read_line(&mut BufReader::new(&conn)).map(|_| ())
    };
    let (mut sent, mut told) = (std::collections::HashMap::<PathBuf, u64>::new(), false);
    loop {
        let mut whole = true;
        let mut found = Vec::new(); files(Path::new(dir), &mut found)?; found.sort();
        for path in found {
            let at = sent.entry(path.clone()).or_default();
            let mut f = File::open(&path)?; f.seek(SeekFrom::Start(*at))?;
            let mut bytes = Vec::new(); f.take(MAX_LINE).read_to_end(&mut bytes)?;
            if bytes.is_empty() { continue; }
            send(&path, &bytes)?;
            *at += bytes.len() as u64; whole &= (bytes.len() as u64) < MAX_LINE;
        }
        if whole && !told { // everything inherited is in: `lab start` waits for this
            if let Ok(to) = env::var("NOTIFY_SOCKET") { std::os::unix::net::UnixDatagram::unbound()?.send_to(b"READY=1", to)?; }
            told = true;
        }
        thread::sleep(Duration::from_millis(300));
    }
}
fn execute(run: &str, agent: &str, socket: &str, log: &str, about: &str) -> io::Result<()> {
    let caller = run_number(run)?;
    let journal = Arc::new(Mutex::new(Journal::open(Path::new(log))?));
    let (out, socket, agent) = (Arc::new(Mutex::new(io::stdout())), socket.to_owned(), agent.to_owned());
    let say = |out: &Arc<Mutex<io::Stdout>>, v: Value| { let mut o = out.lock().unwrap(); let _ = writeln!(o, "{v}"); let _ = o.flush(); };
    let mut open = Vec::new();
    for line in io::stdin().lock().lines() {
        let Ok(m) = serde_json::from_str::<Value>(&line?) else { continue };
        let Some(id) = m.get("id").cloned() else { continue };
        if m["method"].as_str().is_some_and(|s| s.starts_with("tools/")) { File::create(Path::new(log).with_extension("given"))?; } // agent.sh requires it
        let result = match m["method"].as_str().unwrap_or("") {
            "initialize" => json!({"protocolVersion": m["params"]["protocolVersion"].as_str().unwrap_or("2025-06-18"),
                "capabilities": {"tools": {}}, "serverInfo": {"name": "computer", "version": "1"}}),
            "ping" => json!({}),
            "tools/list" => json!({"tools": [{"name": "execute", "description": format!("Run a bash command in your Linux computer. {about} \
/work is kept; everything else ends with it. The internet is reachable. A process started \
with & keeps running after the command returns. Long output is shortened and saved in full under /tmp/output. \
Commands may run at the same time as each other. If a reply says the outcome is unknown, look before repeating the command."),
                "inputSchema": {"type": "object", "required": ["command"], "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer", "description": "Seconds, 1 to 3600. Default 120. The command and everything it started is then killed."}}}}]}),
            "tools/call" if m["params"]["name"] == "execute" => {
                let (journal, out, socket, agent) = (journal.clone(), out.clone(), socket.clone(), agent.clone());
                open.push(thread::spawn(move || {
                    let a = &m["params"]["arguments"];
                    let (text, failed) = execute_one(&journal, caller, &agent, &socket, a).unwrap_or_else(|e| (format!("The computer could not be used: {e}"), true));
                    say(&out, json!({"jsonrpc":"2.0","id":id,"result":{"content":[{"type":"text","text":text}],"isError":failed}}));
                }));
                continue;
            }
            _ => { say(&out, json!({"jsonrpc":"2.0","id":id,"error":{"code":-32601,"message":"unknown method"}})); continue; }
        };
        say(&out, json!({"jsonrpc":"2.0","id":id,"result":result}));
    }
    for t in open { let _ = t.join(); }
    Ok(())
}
fn execute_one(journal: &Mutex<Journal>, caller: u32, agent: &str, socket: &str, args: &Value) -> io::Result<(String, bool)> {
    let command = args["command"].as_str().ok_or_else(|| bad("command must be text"))?;
    let timeout = args["timeout"].as_u64().unwrap_or(120).clamp(1, 3600);
    let conn = dial(socket, 1)?; // no command has been sent yet, so failing here is safe
    conn.set_read_timeout(Some(Duration::from_secs(timeout + 30)))?;
    let (key, permit) = {
        let mut j = journal.lock().unwrap();
        let key = j.next_key();
        match j.begin(caller, key, &sha(&[command.as_bytes()]), json!({"command": command, "timeout": timeout}))? {
            Begin::Fresh(p) => (key, p), _ => return Err(bad("request number was used before")),
        }
    };
    let answer = (|| { (&conn).write_all(format!("{}\n", json!({"command":command,"timeout":timeout,"name":format!("{agent}-{key}")})).as_bytes())?;
        read_line(&mut BufReader::new(&conn)) })();
    let mut j = journal.lock().unwrap();
    match answer {
        Err(e) => {
            j.lost(permit, caller, key, &e.to_string())?;
            Ok((format!("Outcome unknown: the computer stopped answering ({e}). The command may have run. It was not repeated."), true))
        }
        Ok(v) => {
            j.reply(permit, caller, key, v.clone())?;
            if let Some(e) = v["error"].as_str() { return Ok((format!("Not run: {e}"), true)); }
            let mut text: String = v["output"].as_str().unwrap_or("").into();
            if v["timed_out"] == true { text += &format!("\n[killed after {timeout} s]"); }
            else if v["exit"] != 0 { text += &format!("\n[exit {}]", v["exit"]); }
            if text.is_empty() { text = "[no output]".into(); }
            Ok((text, v["exit"] != 0))
        }
    }
}

fn send_job(mut out: impl Write, head: &Value, body: &[u8]) -> io::Result<()> { writeln!(out, "{head}")?; out.write_all(body)?; out.flush() }
fn receive_job(r: impl Read) -> io::Result<(Value, Vec<u8>)> {
    let mut r = BufReader::new(r);
    let head = read_line(&mut r)?;
    let n = head["bytes"].as_u64().ok_or_else(|| bad("no size"))?;
    if n > MAX_JOB { return Err(bad(format!("larger than {} MB", MAX_JOB >> 20))); }
    let mut body = Vec::new();
    if r.take(n).read_to_end(&mut body)? as u64 != n { return Err(bad("connection closed early")); }
    Ok((head, body))
}
/// The same model, script, arguments and files are the same job.
fn job_input(head: &Value, body: &[u8]) -> [u8; 32] { sha(&[head["args"].to_string().as_bytes(), head["again"].to_string().as_bytes(), body]) }

/// Whole and on disk, or not there at all.
fn publish(path: &Path, write: impl FnOnce(&mut File) -> io::Result<()>) -> io::Result<()> {
    let tmp = path.with_extension(format!("tmp{:?}", thread::current().id()).replace(['(', ')'], ""));
    let mut f = File::create(&tmp)?;
    write(&mut f)?; f.sync_all()?;
    fs::rename(&tmp, path)?;
    File::open(path.parent().unwrap())?.sync_all()
}
fn queue(dir: &str) -> io::Result<()> {
    let dir = PathBuf::from(dir);
    let admit = Arc::new(Mutex::new(()));
    for conn in passed_listener()?.incoming() {
        let (conn, dir, admit) = (conn?, dir.clone(), admit.clone());
        thread::spawn(move || if let Err(e) = queue_one(&conn, &dir, &admit) {
            let _ = send_job(&conn, &json!({"status": e.to_string(), "bytes": 0}), &[]);
        });
    }
    Ok(())
}
fn queue_one(conn: &UnixStream, dir: &Path, admit: &Mutex<()>) -> io::Result<()> {
    let (head, body) = receive_job(conn)?;
    let id = hex(&job_input(&head, &body)[..8]);
    let (request, reply) = (dir.join(format!("{id}.request")), dir.join(format!("{id}.reply")));
    {
        let _one = admit.lock().unwrap();
        if !request.exists() {
            let ends = |x: &str| fs::read_dir(dir).map(|d| d.flatten().filter(|e| e.path().extension().is_some_and(|y| y == x)).count()).unwrap_or(0);
            if ends("request").saturating_sub(ends("reply")) >= MAX_PENDING { return Err(bad("too many jobs waiting")); }
            let limit: usize = fs::read_to_string(dir.join("limit"))?.trim().parse().map_err(io::Error::other)?;
            if ends("request") >= limit { return Err(bad(format!("this computer may send {limit} Inkling jobs, and has"))); }
            publish(&request, |f| send_job(f, &json!({"args": head["args"], "again": head["again"], "bytes": body.len()}), &body))?;
        }
    }
    while !reply.exists() { thread::sleep(Duration::from_millis(200)); }
    let (head, body) = receive_job(File::open(reply)?)?;
    send_job(conn, &head, &body)
}

/// Held by the collector and by the job it starts. If the collector dies, its job still holds the slot.
fn take_slot(path: &Path) -> io::Result<File> {
    let f = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(path)?;
    drop(f);
    let f = File::open(path)?;
    if unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX) } != 0 { return Err(io::Error::last_os_error()); }
    Ok(f)
}
/// Refused before anything is recorded or run.
fn check(head: &Value) -> Result<(), &'static str> {
    let args = head["args"].as_array().ok_or("no arguments")?;
    if args.len() < 2 || !args.iter().all(Value::is_string) { return Err("needs a model and a script"); }
    if !matches!(args[0].as_str(), Some("base" | "post" | "both")) { return Err("the model is base, post or both"); }
    let script = args[1].as_str().unwrap_or("/");
    if script.starts_with(['/', '-']) || script.split('/').any(|p| p == "..") { return Err("the script must be inside the input folder"); }
    Ok(())
}
/// `lab` on the Minisforum. Control only goes this way.
fn remote(lab: &[String], args: &[&str], input: Option<&[u8]>) -> io::Result<Vec<u8>> {
    let args: Vec<_> = args.iter().filter(|a| !a.is_empty()).collect();
    let (program, first) = lab.split_first().ok_or_else(|| bad("remote is missing"))?;
    let mut child = Command::new(program).args(first).args(&args).stdout(Stdio::piped()).stderr(Stdio::inherit())
        .stdin(if input.is_some() { Stdio::piped() } else { Stdio::null() }).spawn()?;
    if let Some(b) = input { child.stdin.take().unwrap().write_all(b)?; }
    let out = child.wait_with_output()?;
    if out.status.success() { Ok(out.stdout) } else { Err(bad(format!("lab {} failed", args[0]))) }
}
struct Mac { slot: File, remote: Vec<String>, state: PathBuf, profile: String, python: String, base: String, post: String }
impl Mac {
    fn remote(&self, args: &[&str], input: Option<&[u8]>) -> io::Result<Vec<u8>> { remote(&self.remote, args, input) }
    fn job(&self, journal: &mut Journal, run: &str, id: &str) -> io::Result<()> {
        let (head, body) = receive_job(&self.remote(&["job-get", run, id], None)?[..])?;
        let input = job_input(&head, &body);
        if hex(&input[..8]) != id { return Err(bad("the job does not match its name")); }
        if let Err(why) = check(&head) {
            let mut b = Vec::new(); send_job(&mut b, &json!({"status": format!("refused: {why}"), "bytes": 0}), &[])?;
            return self.remote(&["job-put", run, id], Some(&b)).map(|_| ());
        }
        let (caller, key) = (run_number(run)?, u64::from_str_radix(id, 16).map_err(io::Error::other)?);
        let saved = self.state.join("results").join(format!("{run}-{id}"));
        let reply = match journal.begin(caller, key, &input, json!({"args": head["args"]}))? {
            Begin::Replied => fs::read(&saved)?,
            Begin::Unknown => { let mut b = Vec::new();
                send_job(&mut b, &json!({"status":"outcome unknown: the Mac stopped during this job. Use --again N to run it once more.","bytes":0}), &[])?; b }
            Begin::Fresh(permit) => match self.compute(&head, &body) {
                Ok((h, out)) => {
                    publish(&saved, |f| send_job(f, &h, &out))?;
                    journal.reply(permit, caller, key, json!({"exit": h["exit"], "ms": h["ms"], "cost": h["cost"], "bytes": out.len(), "output": hex(&sha(&[&out]))}))?;
                    println!("{run} {id} exit {} in {} ms", h["exit"], h["ms"]);
                    fs::read(&saved)?
                }
                Err(e) => { journal.lost(permit, caller, key, &e.to_string())?;
                    let mut b = Vec::new(); send_job(&mut b, &json!({"status": format!("not finished: {e}"), "bytes": 0}), &[])?; b }
            },
        };
        self.remote(&["job-put", run, id], Some(&reply)).map(|_| ())
    }
    fn compute(&self, head: &Value, body: &[u8]) -> io::Result<(Value, Vec<u8>)> {
        let args: Vec<&str> = head["args"].as_array().ok_or_else(|| bad("no arguments"))?.iter().filter_map(Value::as_str).collect();
        let [which, script, rest @ ..] = &args[..] else { return Err(bad("needs a model and a script")) };
        // "both" may open both checkpoints, to put a part of one into the other. The other two open only their own.
        let (weights, other) = match *which { "base" => (&self.base, &self.base), "post" => (&self.post, &self.post), "both" => (&self.base, &self.post), _ => return Err(bad("the model is base, post or both")) };
        // Moved away first, whatever a script did to its files, so nothing of it is there for the next one to find.
        let (work, old) = (self.state.join("work"), self.state.join("old"));
        let clear = || Command::new("/bin/sh").args(["-c", "chmod -R u+rwx \"$0\"; rm -rf \"$0\""]).arg(&old).stderr(Stdio::null()).status();
        if old.exists() { clear()?; }
        if work.exists() { fs::rename(&work, &old)?; clear()?; }
        fs::create_dir(&work)?;
        let (input, output) = (work.join("in"), work.join("out"));
        fs::create_dir(&input)?; fs::create_dir(&output)?;
        let work = work.canonicalize()?;
        let (input, output, log) = (work.join("in"), work.join("out"), work.join("log"));
        let mut t = Command::new("/usr/bin/tar").arg("-C").arg(&input).args(["--no-same-owner", "-xf", "-"]).stdin(Stdio::piped()).spawn()?;
        t.stdin.take().unwrap().write_all(body)?;
        if !t.wait()?.success() { return Err(bad("could not unpack the input")); }
        let define = |k: &str, v: &str| ["-D".to_string(), format!("{k}={v}")];
        let (i, o) = (input.to_string_lossy(), output.to_string_lossy());
        let file = File::create(&log)?;
        let began = Instant::now();
        let slot = self.slot.as_raw_fd();
        let cost = self.state.join("cost"); let _ = fs::remove_file(&cost);
        let mut c = Command::new("/usr/bin/time"); c.args(["-l", "-o"]).arg(&cost).arg("/usr/bin/sandbox-exec"); // exact counts, by the kernel
        // SAFETY: fcntl is async-signal-safe. The slot is an empty file opened read only.
        unsafe { c.pre_exec(move || if libc::fcntl(slot, libc::F_SETFD, 0) == 0 { Ok(()) } else { Err(io::Error::last_os_error()) }); }
        let child = c.args(define("IN", &i)).args(define("OUT", &o)).args(define("WEIGHTS", weights)).args(define("OTHER", other))
            .args(define("PYTHON", &self.python)).args(["-f", &self.profile, &format!("{}/packages/bin/python", self.python), "-B", script]).args(rest)
            .current_dir(&input).env_clear()
            .envs([("IN", &*i), ("OUT", &*o), ("WEIGHTS", weights), ("OTHER", other), ("MODEL", which), ("HOME", &*o), ("TMPDIR", &*o), ("PATH", "/usr/bin:/bin"),
                ("HF_HUB_OFFLINE", "1"), ("OMP_NUM_THREADS", "2"), ("OPENBLAS_NUM_THREADS", "1"), ("MKL_NUM_THREADS", "2"), ("LC_ALL", "en_US.UTF-8")])
            .stdin(Stdio::null()).stdout(file.try_clone()?).stderr(file).process_group(0).spawn()?;
        let (done, over) = mpsc::channel::<()>(); let timer = child.id();
        let gpu = thread::spawn(move || { let mut ns = 0; while let Err(mpsc::RecvTimeoutError::Timeout) = over.recv_timeout(Duration::from_secs(2)) { ns = gpu_ns(timer).unwrap_or(ns).max(ns); } ns });
        let ended = wait(child, Duration::from_secs(JOB_SECONDS)); drop(done);
        let (status, late) = ended?;
        let ms = began.elapsed().as_millis() as u64;
        let cost = spent(&fs::read_to_string(&cost).unwrap_or_default(), gpu.join().unwrap_or(0));
        // A link in the output is stored as a link and never followed.
        // Without the variable, macOS adds a ._ file beside each.
        let tar = Command::new("/usr/bin/tar").arg("-C").arg(&output).args(["-cf", "-", "."]).env("COPYFILE_DISABLE", "1").output()?;
        let (mut text, _) = excerpt(&log)?;
        if late { text += "\n[killed at the time limit]\n"; }
        let mut out = tar.stdout;
        if out.len() as u64 > MAX_RESULT { text += &format!("\n[output was larger than {} MB and was dropped]\n", MAX_RESULT >> 20); out.clear(); }
        let exit = status.map_or(124, |s| s.code().unwrap_or(137));
        Ok((json!({"status":"done","exit":exit,"ms":ms,"cost":cost,"log":text,"bytes":out.len()}), out))
    }
}
/// What `time -l` counted for one job. The GPU time was read every two seconds, so it can miss the last two.
fn spent(text: &str, gpu_ns: u64) -> Value {
    let of = |what: &str| text.lines().find_map(|l| l.trim().strip_suffix(what)?.trim().parse::<u64>().ok());
    let times: Vec<f64> = text.lines().find(|l| l.contains(" real ")).map(|l| l.split_whitespace().filter_map(|w| w.parse().ok()).collect()).unwrap_or_default();
    json!({"cpu_seconds": times.get(1).zip(times.get(2)).map(|(u, s)| u + s), "gpu_seconds": gpu_ns as f64 / 1e9,
        "instructions": of("instructions retired"), "cycles": of("cycles elapsed"), "memory_mb": of("peak memory footprint").map(|b| b >> 20)})
}
/// GPU time so far of the one program that `timer` started, as the driver counts it.
fn gpu_ns(timer: u32) -> Option<u64> {
    let said = |c: &str, a: &[&str]| Some(String::from_utf8_lossy(&Command::new(c).args(a).output().ok()?.stdout).into_owned());
    let pid = said("/usr/bin/pgrep", &["-P", &timer.to_string()])?; let who = format!("\"pid {}, ", pid.trim());
    let all = said("/usr/sbin/ioreg", &["-r", "-c", "AGXDeviceUserClient", "-l", "-w0"])?;
    let mine = all.split("+-o ").filter(|b| b.contains(&who));
    Some(mine.flat_map(|b| b.split("\"accumulatedGPUTime\"=").skip(1)).filter_map(|t| t.split(|c: char| !c.is_ascii_digit()).next()?.parse::<u64>().ok()).sum())
}
fn healthy() -> bool {
    let level = Command::new("/usr/sbin/sysctl").args(["-n", "kern.memorystatus_vm_pressure_level"]).output();
    level.is_ok_and(|o| String::from_utf8_lossy(&o.stdout).trim() == "1")
}
fn collect(config: &str, once: bool) -> io::Result<()> {
    let v: Value = serde_json::from_slice(&fs::read(config)?)?;
    let s = |k: &str| v[k].as_str().map(str::to_owned).ok_or_else(|| bad(format!("{k} is missing from {config}")));
    let state = PathBuf::from(s("state")?);
    fs::create_dir_all(state.join("results"))?;
    let mac = Mac { slot: take_slot(&state.join("slot"))?, remote: v["remote"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_owned)).collect()).unwrap_or_default(),
        state, profile: s("profile")?, python: s("python")?, base: s("base")?, post: s("post")? };
    let mut journal = Journal::open(&mac.state.join("jobs.jsonl"))?; // held for as long as this runs: one job at a time
    loop {
        // Returns as soon as a job is waiting, or after a minute without one.
        let list = match mac.remote(&["job-list", if once { "" } else { "wait" }], None) { Ok(l) => l, Err(e) if once => return Err(e), Err(_) => { thread::sleep(Duration::from_secs(10)); continue } };
        for line in String::from_utf8_lossy(&list).lines() {
            let mut w = line.split_whitespace();
            let (Some(run), Some(id)) = (w.next(), w.next()) else { continue };
            if id.len() != 16 || !id.bytes().all(|b| b.is_ascii_hexdigit()) || run_number(run).is_err() { continue; }
            while !healthy() { thread::sleep(Duration::from_secs(5)); }
            if let Err(e) = mac.job(&mut journal, run, id) { eprintln!("{run} {id}: {e}"); }
        }
        if once { return Ok(()); }
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    let result = match &words[..] {
        #[cfg(target_os = "linux")]
        ["guest", trace] => guest::guest(trace),
        ["execute", run, agent, socket, log, about] => execute(run, agent, socket, log, about),
        ["share", socket, dir] => share(socket, dir),
        ["sync", socket] => sync(socket),
        ["copy", socket, from, to] => copy(socket, from, to),
        #[cfg(target_os = "linux")]
        ["model", ..] => match guest::model(&args[1..]) { Ok(code) => std::process::exit(code), Err(e) => Err(e) },
        ["queue", dir] => queue(dir),
        ["receive", file] => receive(file),
        ["halt", socket] => halt(socket),
        ["create"] => computer::create(io::stdin()).map(|run| println!("{run}")),
        ["start", run] => run_number(run).and_then(|_| computer::start(run)).map(|on| println!("{}", if on { "on" } else { "no room" })),
        ["status"] => computer::status().map(|s| println!("{s}")),
        ["ask", run, agent, n] => run_number(run).and_then(|_| computer::ask(run, agent, n.parse().map_err(io::Error::other)?)).map(|s| println!("{s}")),
        ["keep"] => runner::keep(io::stdin()).map(|name| println!("{name}")),
        ["run", plan] => runner::run(plan),
        ["collect", config] => collect(config, false),
        ["collect", "--once", config] => collect(config, true),
        _ => Err(bad("usage: lab-core guest TRACE | execute RUN AGENT SOCKET LOG ABOUT | share SOCKET DIR | model ... | queue DIR | receive FILE | sync SOCKET | copy SOCKET FROM TO | halt SOCKET | keep | run PLAN | create | start RUN | status | ask RUN AGENT N | collect [--once] CONFIG")),
    };
    if let Err(e) = result { eprintln!("lab-core: {e}"); std::process::exit(1); }
}
