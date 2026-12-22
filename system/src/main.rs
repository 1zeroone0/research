//! guest    in the sandbox: runs each command it receives. Trusted by nobody.
//! execute  outside: the one tool an agent has. Logs, sends to the guest, logs the reply.
//! model    in the sandbox: asks for an Inkling job and waits.
//! queue    outside: stores one run's jobs and returns replies to that run only.
//! collect  on the Mac: takes jobs one at a time. A result belongs to the computer that asked, and no other sees it.
//! run      on the Mac: carries out a plan. create, start, status and ask are its steps on the Minisforum.
use vstd::prelude::*;
verus! {}
mod computer;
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
const MAX_PENDING: usize = 16;
const JOB_SECONDS: u64 = 1800;
const SHOWN: usize = 30_000;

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

fn guest() -> io::Result<()> {
    let listener = passed_listener()?;
    fs::create_dir_all("/tmp/output")?;
    for conn in listener.incoming() {
        let conn = conn?;
        thread::spawn(move || {
            let mut out = &conn;
            let reply = guest_command(&conn).unwrap_or_else(|e| json!({"error": e.to_string()}));
            let _ = out.write_all(format!("{reply}\n").as_bytes());
        });
    }
    Ok(())
}
fn guest_command(conn: &UnixStream) -> io::Result<Value> {
    let v = read_line(&mut BufReader::new(conn))?;
    let (command, key) = (v["command"].as_str().ok_or_else(|| bad("no command"))?, v["key"].as_u64().unwrap_or(0));
    let limit = Duration::from_secs(v["timeout"].as_u64().unwrap_or(120).clamp(1, 3600));
    // With a full disk the output goes to memory, so a command can still make room.
    let open = |dir: &str| { let path = PathBuf::from(format!("{dir}/{key}.txt")); OpenOptions::new().create(true).write(true).truncate(true).open(&path).map(|f| (path, f)) };
    let (path, file) = open("/tmp/output").or_else(|_| open("/dev/shm"))?;
    let began = Instant::now();
    // Output goes to a file, not a pipe, so a server left in the background can't hold up the reply.
    let mut c = Command::new("/usr/local/bin/bash");
    // The guest is root in the container with no power but this: commands run as another user, so they can't touch it.
    if unsafe { libc::geteuid() } == 0 { c.uid(4000).gid(4000); }
    let child = c.arg("-c").arg(command).current_dir("/work").process_group(0)
        .env_remove("LISTEN_FDS").env_remove("LISTEN_PID").env_remove("LISTEN_PIDFDID").env_remove("LISTEN_FDNAMES").env_remove("container_uuid").stdin(Stdio::null())
        .stdout(file.try_clone()?).stderr(file).spawn()?;
    let (status, late) = wait(child, limit)?;
    let (output, bytes) = excerpt(&path)?;
    use std::os::unix::process::ExitStatusExt;
    let exit = status.map(|s| s.code().unwrap_or(128 + s.signal().unwrap_or(0)));
    // A command can't write why it failed to a full disk, so say it here.
    let probe = Path::new("/tmp/output/.probe");
    let full = exit != Some(0) && fs::write(probe, [1; 65536]).is_err();
    let _ = fs::remove_file(probe);
    Ok(json!({"exit": exit, "full": full, "timed_out": late, "output": output, "bytes": bytes, "ms": began.elapsed().as_millis() as u64}))
}

fn run_number(run: &str) -> io::Result<u32> {
    match run.strip_prefix('r') { Some(n) if n.len() == 4 => n.parse().map_err(io::Error::other), _ => Err(bad("not a run name")) }
}
fn execute(run: &str, socket: &str, log: &str, limits: &str) -> io::Result<()> {
    let caller = run_number(run)?;
    let journal = Arc::new(Mutex::new(Journal::open(Path::new(log))?));
    let (out, socket) = (Arc::new(Mutex::new(io::stdout())), socket.to_owned());
    let say = |out: &Arc<Mutex<io::Stdout>>, v: Value| { let mut o = out.lock().unwrap(); let _ = writeln!(o, "{v}"); let _ = o.flush(); };
    let mut open = Vec::new();
    for line in io::stdin().lock().lines() {
        let Ok(m) = serde_json::from_str::<Value>(&line?) else { continue };
        let Some(id) = m.get("id").cloned() else { continue };
        let result = match m["method"].as_str().unwrap_or("") {
            "initialize" => json!({"protocolVersion": m["params"]["protocolVersion"].as_str().unwrap_or("2025-06-18"),
                "capabilities": {"tools": {}}, "serverInfo": {"name": "sandbox", "version": "1"}}),
            "ping" => json!({}),
            "tools/list" => json!({"tools": [{"name": "execute", "description": format!("Run a bash command in your Linux computer. It has {limits}. \
/work is kept; everything else ends with the computer. The internet is reachable. A process started \
with & keeps running after the command returns. Long output is shortened and saved in full under /tmp/output. \
Commands may run at the same time as each other. If a reply says the outcome is unknown, look before repeating the command."),
                "inputSchema": {"type": "object", "required": ["command"], "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer", "description": "Seconds, 1 to 3600. Default 120. The command and everything it started is then killed."}}}}]}),
            "tools/call" if m["params"]["name"] == "execute" => {
                let (journal, out, socket) = (journal.clone(), out.clone(), socket.clone());
                open.push(thread::spawn(move || {
                    let a = &m["params"]["arguments"];
                    let (text, failed) = execute_one(&journal, caller, &socket, a).unwrap_or_else(|e| (format!("The sandbox could not be used: {e}"), true));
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
fn execute_one(journal: &Mutex<Journal>, caller: u32, socket: &str, args: &Value) -> io::Result<(String, bool)> {
    let command = args["command"].as_str().ok_or_else(|| bad("command must be text"))?;
    let timeout = args["timeout"].as_u64().unwrap_or(120).clamp(1, 3600);
    let conn = UnixStream::connect(socket)?; // nothing has been sent yet, so failing here is safe
    conn.set_read_timeout(Some(Duration::from_secs(timeout + 30)))?;
    let (key, permit) = {
        let mut j = journal.lock().unwrap();
        let key = j.next_key();
        match j.begin(caller, key, &sha(&[command.as_bytes()]), json!({"command": command, "timeout": timeout}))? {
            Begin::Fresh(p) => (key, p), _ => return Err(bad("request number was used before")),
        }
    };
    let answer = (|| { (&conn).write_all(format!("{}\n", json!({"command":command,"timeout":timeout,"key":key})).as_bytes())?;
        read_line(&mut BufReader::new(&conn)) })();
    let mut j = journal.lock().unwrap();
    match answer {
        Err(e) => {
            j.lost(permit, caller, key, &e.to_string())?;
            Ok((format!("Outcome unknown: the sandbox stopped answering ({e}). The command may have run. It was not repeated."), true))
        }
        Ok(v) => {
            j.reply(permit, caller, key, v.clone())?;
            if let Some(e) = v["error"].as_str() { return Ok((format!("Not run: {e}"), true)); }
            let mut text: String = v["output"].as_str().unwrap_or("").into();
            if v["timed_out"] == true { text += &format!("\n[killed after {timeout} s]"); }
            else if v["exit"] != 0 { text += &format!("\n[exit {}]", v["exit"]); }
            if v["full"] == true { text += "\n[the disk is full, so output may be missing]"; }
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

fn model(args: &[String]) -> io::Result<i32> {
    let (again, args) = match args { [a, n, rest @ ..] if a == "--again" => (n.parse::<u64>().map_err(io::Error::other)?, rest), _ => (0, args) };
    let [dir, out, which, script, rest @ ..] = args else {
        return Err(bad("usage: model [--again N] INPUT_DIR OUTPUT_DIR base|post SCRIPT [ARGS...]\n\
Runs SCRIPT from INPUT_DIR on the Mac. The script reads its files from $IN, weights from $WEIGHTS, and writes to $OUT.\n\
The same input returns the same result. Use --again N to compute it once more."));
    };
    let tar = Command::new("tar").args(["-C", dir, "--sort=name", "--mtime=@0", "--owner=0", "--group=0", "--numeric-owner", "-cf", "-", "."])
        .stderr(Stdio::inherit()).output()?;
    if !tar.status.success() { return Err(bad("could not read the input folder")); }
    let mut list = vec![which.clone(), script.clone()]; list.extend_from_slice(rest);
    let conn = UnixStream::connect("/run/model.sock")?;
    send_job(&conn, &json!({"args": list, "again": again, "bytes": tar.stdout.len()}), &tar.stdout)?;
    let (head, body) = receive_job(&conn)?;
    if let Some(log) = head["log"].as_str() { print!("{log}"); }
    if head["status"] != "done" { eprintln!("model: {}", head["status"].as_str().unwrap_or("no reply")); return Ok(75); }
    fs::create_dir_all(out)?;
    let mut t = Command::new("tar").args(["-C", out, "-xf", "-"]).stdin(Stdio::piped()).spawn()?;
    t.stdin.take().unwrap().write_all(&body)?;
    if !t.wait()?.success() { return Err(bad("could not unpack the result")); }
    eprintln!("model: {} s", head["ms"].as_u64().unwrap_or(0) / 1000);
    Ok(head["exit"].as_i64().unwrap_or(75) as i32)
}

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
    if !matches!(args[0].as_str(), Some("base" | "post")) { return Err("the model is base or post"); }
    let script = args[1].as_str().unwrap_or("/");
    if script.starts_with(['/', '-']) || script.split('/').any(|p| p == "..") { return Err("the script must be inside the input folder"); }
    Ok(())
}
/// `lab` on the Minisforum. Control only goes this way.
fn remote(lab: &[String], args: &[&str], input: Option<&[u8]>) -> io::Result<Vec<u8>> {
    let (program, first) = lab.split_first().ok_or_else(|| bad("remote is missing"))?;
    let mut child = Command::new(program).args(first).args(args).stdout(Stdio::piped()).stderr(Stdio::inherit())
        .stdin(if input.is_some() { Stdio::piped() } else { Stdio::null() }).spawn()?;
    if let Some(b) = input { child.stdin.take().unwrap().write_all(b)?; }
    let out = child.wait_with_output()?;
    if out.status.success() { Ok(out.stdout) } else { Err(bad(format!("lab {} failed", args[0]))) }
}
struct Mac { slot: File, remote: Vec<String>, state: PathBuf, profile: String, python: String, library: String, base: String, post: String }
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
                    journal.reply(permit, caller, key, json!({"exit": h["exit"], "ms": h["ms"], "bytes": out.len(), "output": hex(&sha(&[&out]))}))?;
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
        let weights = match *which { "base" => &self.base, "post" => &self.post, _ => return Err(bad("the model is base or post")) };
        let work = self.state.join("work");
        let _ = fs::remove_dir_all(&work);
        let (input, output) = (work.join("in"), work.join("out"));
        fs::create_dir_all(&input)?; fs::create_dir_all(&output)?;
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
        let mut c = Command::new("/usr/bin/sandbox-exec");
        // SAFETY: fcntl is async-signal-safe. The slot is an empty file opened read only.
        unsafe { c.pre_exec(move || if libc::fcntl(slot, libc::F_SETFD, 0) == 0 { Ok(()) } else { Err(io::Error::last_os_error()) }); }
        let child = c.args(define("IN", &i)).args(define("OUT", &o)).args(define("WEIGHTS", weights))
            .args(define("LIB", &self.library)).args(["-f", &self.profile, &self.python, "-B", script]).args(rest)
            .current_dir(&input).env_clear()
            .envs([("IN", &*i), ("OUT", &*o), ("WEIGHTS", weights), ("MODEL", which), ("HOME", &*o), ("TMPDIR", &*o), ("PATH", "/usr/bin:/bin"),
                ("HF_HUB_OFFLINE", "1"), ("OMP_NUM_THREADS", "2"), ("OPENBLAS_NUM_THREADS", "1"), ("MKL_NUM_THREADS", "2"), ("LC_ALL", "en_US.UTF-8")])
            .stdin(Stdio::null()).stdout(file.try_clone()?).stderr(file).process_group(0).spawn()?;
        let (status, late) = wait(child, Duration::from_secs(JOB_SECONDS))?;
        let ms = began.elapsed().as_millis() as u64;
        // A link in the output is stored as a link and never followed.
        let tar = Command::new("/usr/bin/tar").arg("-C").arg(&output).args(["-cf", "-", "."]).output()?;
        let (mut text, _) = excerpt(&log)?;
        if late { text += "\n[killed at the time limit]\n"; }
        let mut out = tar.stdout;
        if out.len() as u64 > MAX_JOB { text += "\n[output was larger than 64 MB and was dropped]\n"; out.clear(); }
        let exit = status.map_or(124, |s| s.code().unwrap_or(137));
        Ok((json!({"status":"done","exit":exit,"ms":ms,"log":text,"bytes":out.len()}), out))
    }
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
        state, profile: s("profile")?, python: s("python")?, library: s("library")?, base: s("base")?, post: s("post")? };
    let mut journal = Journal::open(&mac.state.join("jobs.jsonl"))?; // held for as long as this runs: one job at a time
    loop {
        let list = mac.remote(&["job-list"], None).unwrap_or_default();
        for line in String::from_utf8_lossy(&list).lines() {
            let mut w = line.split_whitespace();
            let (Some(run), Some(id)) = (w.next(), w.next()) else { continue };
            if id.len() != 16 || !id.bytes().all(|b| b.is_ascii_hexdigit()) || run_number(run).is_err() { continue; }
            while !healthy() { thread::sleep(Duration::from_secs(5)); }
            if let Err(e) = mac.job(&mut journal, run, id) { eprintln!("{run} {id}: {e}"); }
        }
        if once { return Ok(()); }
        thread::sleep(Duration::from_secs(1));
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    let result = match &words[..] {
        ["guest"] => guest(),
        ["execute", run, socket, log, limits] => execute(run, socket, log, limits),
        ["model", ..] => match model(&args[1..]) { Ok(code) => std::process::exit(code), Err(e) => Err(e) },
        ["queue", dir] => queue(dir),
        ["create"] => computer::create(io::stdin()).map(|run| println!("{run}")),
        ["start", run] => run_number(run).and_then(|_| computer::start(run)),
        ["status"] => computer::status().map(|s| println!("{s}")),
        ["ask", run, n] => run_number(run).and_then(|_| computer::ask(run, n.parse().map_err(io::Error::other)?)).map(|s| println!("{s}")),
        ["run", config, plan] => runner::run(config, plan),
        ["collect", config] => collect(config, false),
        ["collect", "--once", config] => collect(config, true),
        _ => Err(bad("usage: lab-core guest | execute RUN SOCKET LOG LIMITS | model ... | queue DIR | collect [--once] CONFIG | run CONFIG PLAN | create | start RUN | status | ask RUN N")),
    };
    if let Err(e) = result { eprintln!("lab-core: {e}"); std::process::exit(1); }
}
