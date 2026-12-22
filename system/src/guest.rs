//! Inside a computer. Commands run as another user, so they can't touch this program or the trace.
//! The host reaches port 1. From inside, port 2 takes Inkling jobs and port 3 takes the trace, once.
use crate::{bad, excerpt, journal::*, read_line, receive_job, send_job, wait};
use serde_json::{json, Value};
use std::{ffi::CString, fs::{self, File, OpenOptions}, io::{self, BufRead, BufReader, Read, Write}, net::Shutdown, os::{fd::AsRawFd, unix::process::{CommandExt, ExitStatusExt}},
    path::PathBuf, process::{Command, Stdio}, sync::atomic::{AtomicI32, Ordering::SeqCst}, thread, time::{Duration, Instant}};
use vsock::{VsockListener, VsockStream, VMADDR_CID_ANY, VMADDR_CID_HOST};

const WORK: u32 = 4000;
const SHELL: &str = "/usr/local/bin/bash";

static TRACE: AtomicI32 = AtomicI32::new(0);

/// No command can run before the trace reaches the host, and this machine ends when the trace does.
fn trace(program: &str) -> io::Result<()> {
    let mut host = VsockStream::connect_with_cid_port(VMADDR_CID_HOST, 3)?;
    let mut child = Command::new(SHELL).args(["-c", "exec bpftrace --no-warnings -B line \"$0\" 2>&1", program]).stdin(Stdio::null()).stdout(Stdio::piped()).process_group(0).spawn()?;
    TRACE.store(child.id() as i32, SeqCst);
    let (mut lines, mut line, mut said) = (BufReader::new(child.stdout.take().unwrap()), String::new(), String::new());
    while !line.starts_with("Attached") {
        line.clear();
        if lines.read_line(&mut line)? == 0 { return Err(bad(format!("the trace did not start: {said}"))); }
        host.write_all(line.as_bytes())?; said += &line;
    }
    thread::spawn(move || {
        let _ = io::copy(&mut lines, &mut host);
        // The host closes its end once it has everything.
        let _ = host.shutdown(Shutdown::Write).and_then(|()| host.set_read_timeout(Some(Duration::from_secs(2)))).and_then(|()| host.read(&mut [0]));
        off()
    });
    Ok(())
}
pub fn guest(program: &str) -> io::Result<()> {
    trace(program)?;
    let listener = VsockListener::bind_with_cid_port(VMADDR_CID_ANY, 1)?;
    fs::create_dir_all("/tmp/output")?;
    for conn in listener.incoming() {
        let conn = conn?;
        thread::spawn(move || {
            let reply = guest_command(&conn).unwrap_or_else(|e| json!({"error": e.to_string()}));
            let _ = (&conn).write_all(format!("{reply}\n").as_bytes());
        });
    }
    Ok(())
}
fn guest_command(conn: &VsockStream) -> io::Result<Value> {
    let mut lines = BufReader::new(conn);
    let v = read_line(&mut lines)?;
    let on_disk = || -> io::Result<()> {
        // SAFETY: syncfs on a descriptor this function owns.
        if unsafe { libc::syncfs(File::open("/work")?.as_raw_fd()) } == 0 { Ok(()) } else { Err(io::Error::last_os_error()) }
    };
    if v["halt"] == true { halt(); }
    if v["sync"] == true { on_disk()?; return Ok(json!({})); }
    if v["hold"] == true { // nothing on its disks changes until the host hangs up, so what it copies is one moment and whole
        const FREEZE: libc::Ioctl = 0xC0045877u32 as libc::Ioctl;
        const THAW: libc::Ioctl = 0xC0045878u32 as libc::Ioctl;
        let disks = [File::open("/work")?, File::open("/scratch")?];
        // SAFETY: ioctls that take no memory, on descriptors this function owns.
        let held: Vec<_> = disks.iter().filter(|d| unsafe { libc::ioctl(d.as_raw_fd(), FREEZE, 0) } == 0).collect();
        if held.len() == disks.len() { let _ = (&*conn).write_all(b"{}\n"); let _ = lines.read(&mut [0]); }
        for d in &held { unsafe { libc::ioctl(d.as_raw_fd(), THAW, 0); } }
        return if held.len() == disks.len() { Ok(json!({})) } else { Err(bad("its disks could not be held")) };
    }
    if let Some(file) = v["conversation"].as_str() { // commands run as another user, who can only read here
        let to = PathBuf::from("/conversations").join(file);
        fs::create_dir_all(to.parent().unwrap())?;
        io::copy(&mut lines.take(v["bytes"].as_u64().unwrap_or(0)), &mut OpenOptions::new().create(true).append(true).open(to)?)?;
        return Ok(json!({}));
    }
    let (command, name) = (v["command"].as_str().ok_or_else(|| bad("no command"))?, v["name"].as_str().ok_or_else(|| bad("no name"))?);
    let limit = Duration::from_secs(v["timeout"].as_u64().unwrap_or(120).clamp(1, 3600));
    // Output goes to a file, not a pipe, so a server left in the background can't hold up the reply.
    let path = PathBuf::from(format!("/tmp/output/{name}.txt"));
    let file = OpenOptions::new().create(true).write(true).truncate(true).open(&path)?;
    let began = Instant::now();
    let mut c = Command::new(SHELL);
    // Another user with no way back to root, and the first to go when memory runs out: this program and the trace are exempt.
    // SAFETY: every call here is async-signal-safe.
    unsafe { c.pre_exec(|| {
        let f = libc::open(c"/proc/self/oom_score_adj".as_ptr(), libc::O_WRONLY | libc::O_CLOEXEC);
        let done = f >= 0 && libc::write(f, b"0".as_ptr().cast(), 1) == 1 && libc::setgroups(0, std::ptr::null()) == 0 && libc::setgid(WORK) == 0
            && libc::setuid(WORK) == 0 && libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0;
        if done { Ok(()) } else { Err(io::Error::last_os_error()) }
    }); }
    let child = c.arg("-c").arg(command).current_dir("/work").process_group(0).env_clear()
        .envs([("PATH", "/work/.local/bin:/usr/local/bin"), ("HOME", "/work"), ("USER", "work"), ("SHELL", SHELL), ("SSL_CERT_FILE", "/usr/local/etc/ssl/certs/ca-bundle.crt")])
        .stdin(Stdio::null()).stdout(file.try_clone()?).stderr(file).spawn()?;
    let (status, late) = wait(child, limit)?;
    let (output, bytes) = excerpt(&path)?;
    let exit = status.map(|s| s.code().unwrap_or(128 + s.signal().unwrap_or(0)));
    // A reply means the work is on the disk, so it outlives a machine that dies right after.
    on_disk()?;
    Ok(json!({"exit": exit, "timed_out": late, "output": output, "bytes": bytes, "ms": began.elapsed().as_millis() as u64}))
}
/// Ends every command, then the trace, so it has their ends too. The caller sees the connection close.
fn halt() -> ! {
    end_commands();
    // SAFETY: signals the trace this program started, which then switches the machine off.
    unsafe { libc::kill(TRACE.load(SeqCst), libc::SIGINT); }
    thread::sleep(Duration::from_secs(5));
    off()
}
fn end_commands() { let _ = Command::new(SHELL).args(["-c", "kill -9 -1"]).uid(WORK).gid(WORK).status(); } // everything that user may signal
/// Closes /work and /tmp cleanly and switches the machine off.
fn off() -> ! {
    end_commands();
    for dir in ["/tmp", "/var/tmp", "/conversations", "/scratch", "/work"] {
        let dir = CString::new(dir).unwrap();
        for _ in 0..100 {
            // SAFETY: a valid path and no other arguments.
            if unsafe { libc::umount(dir.as_ptr()) } == 0 { break; }
            thread::sleep(Duration::from_millis(10));
        }
    }
    // SAFETY: neither call touches this program's memory.
    unsafe { libc::sync(); libc::reboot(libc::RB_POWER_OFF); }
    std::process::exit(1)
}

pub fn model(args: &[String]) -> io::Result<i32> {
    let (again, args) = match args { [a, n, rest @ ..] if a == "--again" => (n.parse::<u64>().map_err(io::Error::other)?, rest), _ => (0, args) };
    let [dir, out, which, script, rest @ ..] = args else {
        return Err(bad("usage: model [--again N] INPUT_DIR OUTPUT_DIR base|post|both SCRIPT [ARGS...]\n\
Runs SCRIPT from INPUT_DIR on the Mac. The script reads its files from $IN, weights from $WEIGHTS, and writes up to 4 MB to $OUT. For both, $WEIGHTS is Base and $OTHER is Post.\n\
The same input returns the same result. Use --again N to compute it once more."));
    };
    let tar = Command::new("tar").args(["-C", dir, "--sort=name", "--mtime=@0", "--owner=0", "--group=0", "--numeric-owner", "-cf", "-", "."])
        .stderr(Stdio::inherit()).output()?;
    if !tar.status.success() { return Err(bad("could not read the input folder")); }
    let mut list = vec![which.clone(), script.clone()]; list.extend_from_slice(rest);
    let conn = VsockStream::connect_with_cid_port(VMADDR_CID_HOST, 2)?;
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
