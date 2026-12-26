//! Host-side per-computer daemons and guest vsock RPC client:
//! - `adopt_systemd_listener`: adopts FD 3 passed via systemd socket activation
//! - `connect_guest_vsock`: dials Cloud Hypervisor's host-side Unix vsock multiplexor
//! - `receive_kernel_trace`: streams guest eBPF trace into `kernel.txt` with EOF & cap markers
//! - `sync_guest_work_disk`: flushes guest `/work` and requires explicit `{"ok": true}` ack
//! - `copy_quiesced_run`: freezes guest disks (`FIFREEZE`) while reflinking a run directory
//! - `stream_conversations_to_guest`: offset-addressed, symlink-safe conversation streaming
//! - `serve_mcp_execute_tool` & `invoke_guest_command`: MCP `execute` server backed by `Journal`
//! - `serve_inkling_job_queue` & `handle_inkling_job_request`: guest Inkling pull-queue ingress
//! - `request_guest_halt`: graceful guest shutdown over vsock:1

use crate::evidence;
use lab_primitives::{
    constants::{
        MAX_JOB_RESULT_BYTES, MAX_JSON_LINE_BYTES, MAX_KERNEL_TRACE_BYTES,
        MAX_PENDING_INKLING_JOBS, MAX_REQUESTS_PER_AGENT,
    },
    frame::{job_content_hash, read_frame, read_frame_bounded, read_json_line, write_frame},
    hash::{encode_hex, sha256_length_prefixed},
    io::{
        fsync_dir, invalid_data_error, io_error, open_regular_nofollow, path_to_str,
        write_file_atomic, write_file_atomic_with, PollBackoff, POLL_BACKOFF_INITIAL_MS,
    },
    journal::{Journal, JournalAdmission},
    validate::{is_valid_relative_subpath, parse_run_number},
};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    env,
    fs::{self, File, OpenOptions},
    io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write},
    os::{
        fd::FromRawFd,
        unix::{
            fs::{FileTypeExt, OpenOptionsExt},
            net::{UnixDatagram, UnixListener, UnixStream},
        },
    },
    path::{Path, PathBuf},
    process::Command,
    sync::{Arc, Mutex},
    thread,
    time::Duration,
};

const MAX_VSOCK_CONNECT_LINE: usize = 256;
const TRACE_CHUNK_BYTES: usize = 64 * 1024;
const TRACE_EOF_MARKER: &[u8] = b"TRACE_EOF\n";

/// Adopts the single listening Unix socket passed by systemd socket activation as FD 3.
pub fn adopt_systemd_listener() -> io::Result<UnixListener> {
    if env::var("LISTEN_FDS").as_deref() != Ok("1") {
        return Err(io_error("expected one socket from systemd"));
    }
    // SAFETY: systemd passes the listening socket as descriptor 3 and nothing else here owns it.
    unsafe {
        if libc::fcntl(3, libc::F_SETFD, libc::FD_CLOEXEC) != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(UnixListener::from_raw_fd(3))
    }
}

fn negotiate_vsock_connect(conn: &UnixStream, port: u32) -> io::Result<()> {
    conn.set_read_timeout(Some(Duration::from_secs(10)))?;
    (&*conn).write_all(format!("CONNECT {port}\n").as_bytes())?;
    let mut line = Vec::with_capacity(64);
    while !line.ends_with(b"\n") {
        if line.len() >= MAX_VSOCK_CONNECT_LINE {
            return Err(invalid_data_error("vsock CONNECT header exceeded 256 bytes"));
        }
        let mut b = [0u8; 1];
        (&*conn).read_exact(&mut b)?;
        line.push(b[0]);
    }
    if line.starts_with(b"OK ") {
        Ok(())
    } else {
        Err(io_error("the computer did not answer"))
    }
}

/// Dials Cloud Hypervisor's host-side Unix vsock socket for guest `port`.
/// Verifies `socket` is a Unix domain socket (never following a symlink) and bounds the
/// `CONNECT` response header line at 256 bytes.
pub fn connect_guest_vsock(socket: &str, port: u32) -> io::Result<UnixStream> {
    let meta = fs::symlink_metadata(socket)?;
    if !meta.file_type().is_socket() {
        return Err(invalid_data_error(format!(
            "vsock path is not a Unix socket: {socket}"
        )));
    }
    let conn = UnixStream::connect(socket)?;
    negotiate_vsock_connect(&conn, port)?;
    Ok(conn)
}

/// Copies a kernel trace stream into `out_file` up to `max_bytes`, appending explicit host-side
/// sentinel markers if the cap was hit (`TRACE_TRUNCATED_BY_HOST`) or if EOF arrived without a
/// clean `TRACE_EOF` line (`TRACE_MISSING_EOF`).
fn copy_kernel_trace_stream(
    mut reader: impl Read,
    out_file: &mut File,
    max_bytes: u64,
) -> io::Result<()> {
    let mut buf = vec![0u8; TRACE_CHUNK_BYTES];
    let mut tail: Vec<u8> = Vec::with_capacity(64);
    let mut total_written: u64 = 0;
    let mut hit_cap = false;

    loop {
        if total_written >= max_bytes {
            let mut probe = [0u8; 1];
            match reader.read(&mut probe) {
                Ok(0) => break,
                Ok(_) => {
                    hit_cap = true;
                    break;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        let remaining = (max_bytes - total_written).min(buf.len() as u64) as usize;
        let n = match reader.read(&mut buf[..remaining]) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        let slice = &buf[..n];
        out_file.write_all(slice)?;
        total_written = total_written.saturating_add(n as u64);

        const KEEP_TAIL: usize = 32;
        if slice.len() >= KEEP_TAIL {
            tail.clear();
            tail.extend_from_slice(&slice[slice.len() - KEEP_TAIL..]);
        } else {
            let overflow = (tail.len() + slice.len()).saturating_sub(KEEP_TAIL);
            if overflow > 0 {
                tail.drain(..overflow);
            }
            tail.extend_from_slice(slice);
        }
    }

    let saw_trace_eof = (total_written == TRACE_EOF_MARKER.len() as u64
        && tail == TRACE_EOF_MARKER)
        || tail.ends_with(b"\nTRACE_EOF\n");

    let needs_leading_newline = !tail.is_empty() && !tail.ends_with(b"\n");
    if hit_cap {
        if needs_leading_newline {
            out_file.write_all(b"\n")?;
        }
        out_file.write_all(b"TRACE_TRUNCATED_BY_HOST\n")?;
    } else if !saw_trace_eof {
        if needs_leading_newline {
            out_file.write_all(b"\n")?;
        }
        out_file.write_all(b"TRACE_MISSING_EOF\n")?;
    }

    out_file.sync_all()
}

/// Accepts the first vsock:3 connection made before any guest command can run, drops all later
/// connections, writes up to `MAX_KERNEL_TRACE_BYTES`, verifies `TRACE_EOF\n`, and fsyncs file+dir.
pub fn receive_kernel_trace(file: &str) -> io::Result<()> {
    let listener = adopt_systemd_listener()?;
    let (first, _) = listener.accept()?;
    thread::spawn(move || {
        while let Ok((extra, _)) = listener.accept() {
            drop(extra);
        }
    });
    let mut out_file = OpenOptions::new()
        .create(true)
        .append(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(file)?;
    copy_kernel_trace_stream(first, &mut out_file, MAX_KERNEL_TRACE_BYTES)?;
    let parent = Path::new(file)
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fsync_dir(parent)
}

/// Requests graceful guest shutdown over vsock:1 and waits for EOF.
pub fn request_guest_halt(socket: &str) -> io::Result<()> {
    let conn = connect_guest_vsock(socket, 1)?;
    (&conn).write_all(b"{\"halt\":true}\n")?;
    let _ = (&conn).read_to_end(&mut Vec::new());
    Ok(())
}

fn sync_guest_over_stream(conn: &UnixStream) -> io::Result<()> {
    (&*conn).write_all(b"{\"sync\":true}\n")?;
    let v = read_json_line(&mut BufReader::new(conn))?;
    if v["ok"] != Value::Bool(true) {
        return Err(io_error(format!(
            "guest work disk sync was not acknowledged: {v}"
        )));
    }
    Ok(())
}

/// Flushes guest `/work` to its block device and requires explicit `{"ok": true}` acknowledgement.
pub fn sync_guest_work_disk(socket: &str) -> io::Result<()> {
    let conn = connect_guest_vsock(socket, 1)?;
    sync_guest_over_stream(&conn)
}

fn hold_guest_over_stream(conn: &UnixStream) -> io::Result<()> {
    (&*conn).write_all(b"{\"hold\":true}\n")?;
    let v = read_json_line(&mut BufReader::new(conn))?;
    if let Some(e) = v["error"].as_str().or_else(|| v["rejected"].as_str()) {
        return Err(io_error(e));
    }
    if v.get("ok") != Some(&Value::Bool(true)) {
        return Err(io_error(format!(
            "guest did not acknowledge disk hold: {v}"
        )));
    }
    Ok(())
}

/// Copies a run directory while its guest disks are frozen (`FIFREEZE`). Dropping the vsock
/// connection automatically thaws the guest disks on any exit path. Requires explicit
/// `{"ok": true}` hold acknowledgment and fsyncs the copied tree and its parent directory
/// without a filesystem-wide `syncfs` that stalls unrelated VMs.
pub fn copy_quiesced_run(socket: &str, from: &str, to: &str) -> io::Result<()> {
    let held = if Path::new(socket).symlink_metadata().is_ok() {
        let conn = connect_guest_vsock(socket, 1)?;
        hold_guest_over_stream(&conn)?;
        Some(conn)
    } else {
        None
    };
    let done = Command::new("cp")
        .args(["-a", "--reflink=always", from, to])
        .status()?;
    drop(held);
    if !done.success() {
        return Err(io_error("could not copy the run"));
    }
    let to_path = Path::new(to);
    evidence::fsync_tree(to_path)?;
    let parent = to_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fsync_dir(parent)
}

fn collect_conversation_files(dir: &Path, found: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        // `file_type()` does not follow symlinks; symlinks are strictly ignored.
        let kind = entry.file_type()?;
        if kind.is_symlink() {
            continue;
        }
        if kind.is_dir() && entry.file_name() != "native" {
            collect_conversation_files(&path, found)?;
        } else if kind.is_file()
            && path
                .extension()
                .is_some_and(|x| x == "txt" || x == "jsonl")
        {
            found.push(path);
        }
    }
    Ok(())
}

fn send_conversation_chunk_over_stream(
    conn: &UnixStream,
    relpath: &str,
    sent_offset: u64,
    chunk: &[u8],
) -> io::Result<u64> {
    if !is_valid_relative_subpath(relpath) {
        return Err(invalid_data_error(format!(
            "invalid conversation relative path: {relpath}"
        )));
    }
    let expected_end = sent_offset
        .checked_add(chunk.len() as u64)
        .ok_or_else(|| io_error("conversation offset overflow"))?;
    write_frame(
        conn,
        &json!({
            "conversation": relpath,
            "offset": sent_offset,
            "bytes": chunk.len(),
        }),
        chunk,
    )?;
    let reply = read_json_line(&mut BufReader::new(conn))?;
    if reply["ok"] != Value::Bool(true) || reply["offset"].as_u64() != Some(expected_end) {
        return Err(io_error(format!(
            "guest did not acknowledge conversation chunk {relpath}@{sent_offset}+{}: {reply}",
            chunk.len()
        )));
    }
    Ok(expected_end)
}

fn send_conversation_chunk(
    socket: &str,
    relpath: &str,
    sent_offset: u64,
    chunk: &[u8],
) -> io::Result<u64> {
    let conn = connect_guest_vsock(socket, 1)?;
    send_conversation_chunk_over_stream(&conn, relpath, sent_offset, chunk)
}

/// Streams agent conversation files into guest `/conversations` using restart-idempotent
/// offset-addressed chunks and `O_NOFOLLOW` regular-file opens.
pub fn stream_conversations_to_guest(socket: &str, dir: &str) -> io::Result<()> {
    let root = Path::new(dir);
    let mut sent = HashMap::<PathBuf, u64>::new();
    let mut notified_ready = false;
    let mut poll = PollBackoff::new(POLL_BACKOFF_INITIAL_MS, 300);

    loop {
        let mut caught_up = true;
        let mut sent_any = false;
        let mut found = Vec::new();
        collect_conversation_files(root, &mut found)?;
        found.sort();

        for path in found {
            let rel = path.strip_prefix(root).map_err(io::Error::other)?;
            let relpath = path_to_str(rel)?;
            let at = sent.entry(path.clone()).or_default();

            let mut file = open_regular_nofollow(&path)?;
            file.seek(SeekFrom::Start(*at))?;
            let mut chunk = Vec::new();
            file.take(MAX_JSON_LINE_BYTES).read_to_end(&mut chunk)?;
            if chunk.is_empty() {
                continue;
            }
            let new_offset = send_conversation_chunk(socket, relpath, *at, &chunk)?;
            *at = new_offset;
            sent_any = true;
            caught_up &= (chunk.len() as u64) < MAX_JSON_LINE_BYTES;
        }

        if caught_up && !notified_ready {
            if let Ok(notify_sock) = env::var("NOTIFY_SOCKET") {
                UnixDatagram::unbound()?.send_to(b"READY=1", notify_sock)?;
            }
            notified_ready = true;
        }
        if !caught_up {
            poll.reset();
            continue;
        }
        if sent_any {
            poll.reset();
        }
        thread::sleep(poll.next_delay());
    }
}

/// Parsed CLI arguments for `lab-host execute`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExecuteCliArgs<'a> {
    pub run: &'a str,
    pub agent: &'a str,
    pub socket: &'a str,
    pub log: &'a str,
    pub about: &'a str,
    pub allow_unbounded: bool,
    pub board_turn: Option<u64>,
}

/// Validates an optional `board_turn` against `1..=MAX_REQUESTS_PER_AGENT` (`1..=100`).
pub fn validate_board_turn(board_turn: Option<u64>) -> io::Result<Option<u64>> {
    match board_turn {
        None => Ok(None),
        Some(t) if (1..=MAX_REQUESTS_PER_AGENT as u64).contains(&t) => Ok(Some(t)),
        Some(t) => Err(invalid_data_error(format!(
            "invalid board_turn: {t} (must be 1..={MAX_REQUESTS_PER_AGENT})"
        ))),
    }
}

/// Parses `execute` CLI arguments: optional `--unbounded` and optional `--board-turn <N>`
/// (leading or trailing) around the 5 required positionals `RUN AGENT SOCKET LOG ABOUT`.
pub fn parse_execute_cli_args<'a>(args: &[&'a str]) -> io::Result<ExecuteCliArgs<'a>> {
    const EXEC_USAGE: &str =
        "usage: lab-host execute [--unbounded] [--board-turn N] RUN AGENT SOCKET LOG ABOUT";
    let mut allow_unbounded = false;
    let mut board_turn: Option<u64> = None;
    let mut i = 0usize;

    let parse_flag = |slice: &[&'a str],
                      idx: &mut usize,
                      allow_unbounded: &mut bool,
                      board_turn: &mut Option<u64>|
     -> io::Result<bool> {
        match slice.get(*idx).copied() {
            Some("--unbounded") => {
                if *allow_unbounded {
                    return Err(io_error("duplicate --unbounded flag"));
                }
                *allow_unbounded = true;
                *idx += 1;
                Ok(true)
            }
            Some("--board-turn") => {
                if board_turn.is_some() {
                    return Err(io_error("duplicate --board-turn flag"));
                }
                let val_s = slice
                    .get(*idx + 1)
                    .copied()
                    .ok_or_else(|| io_error("--board-turn requires a turn number"))?;
                let parsed = val_s
                    .parse::<u64>()
                    .map_err(|_| invalid_data_error(format!("invalid --board-turn: {val_s}")))?;
                *board_turn = validate_board_turn(Some(parsed))?;
                *idx += 2;
                Ok(true)
            }
            _ => Ok(false),
        }
    };

    while parse_flag(args, &mut i, &mut allow_unbounded, &mut board_turn)? {}
    if args.len().saturating_sub(i) < 5 {
        return Err(io_error(EXEC_USAGE));
    }
    let [run, agent, socket, log, about] = [
        args[i],
        args[i + 1],
        args[i + 2],
        args[i + 3],
        args[i + 4],
    ];
    i += 5;
    while parse_flag(args, &mut i, &mut allow_unbounded, &mut board_turn)? {}
    if i != args.len() {
        return Err(io_error(EXEC_USAGE));
    }
    Ok(ExecuteCliArgs {
        run,
        agent,
        socket,
        log,
        about,
        allow_unbounded,
        board_turn,
    })
}

/// MCP JSON-RPC server exposing the single `execute` tool backed by `Journal`.
/// `allow_unbounded` is set ONLY by host-owned `cli = "shell"` (`--unbounded`) so deterministic
/// stage scripts waiting in the Mac GPU FIFO queue are not killed by an arbitrary 3600 s wall-clock
/// limit; LLM MCP agents always run with `allow_unbounded = false`.
pub fn serve_mcp_execute_tool(
    run: &str,
    agent: &str,
    socket: &str,
    log: &str,
    about: &str,
    allow_unbounded: bool,
    board_turn: Option<u64>,
) -> io::Result<()> {
    let board_turn = validate_board_turn(board_turn)?;
    let caller = parse_run_number(run)?;
    let journal = Arc::new(Mutex::new(Journal::open(Path::new(log))?));
    let out = Arc::new(Mutex::new(io::stdout()));
    let socket = socket.to_owned();
    let agent = agent.to_owned();

    let send_reply = |out: &Arc<Mutex<io::Stdout>>, v: Value| {
        let mut o = out.lock().unwrap();
        let _ = writeln!(o, "{v}");
        let _ = o.flush();
    };

    let mut inflight = Vec::new();
    for line in io::stdin().lock().lines() {
        let Ok(m) = serde_json::from_str::<Value>(&line?) else {
            continue;
        };
        let Some(id) = m.get("id").cloned() else {
            continue;
        };
        if m["method"].as_str().is_some_and(|s| s.starts_with("tools/")) {
            write_file_atomic(&Path::new(log).with_extension("given"), b"1\n")?;
        }
        let result = match m["method"].as_str().unwrap_or("") {
            "initialize" => json!({
                "protocolVersion": m["params"]["protocolVersion"].as_str().unwrap_or("2025-06-18"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "computer", "version": "1"}
            }),
            "ping" => json!({}),
            "tools/list" => json!({"tools": [{"name": "execute", "description": format!(
                "Run a bash command in your Linux computer. {about} \
/work is kept; everything else ends with it. A process started \
with & keeps running after the command returns. Long output is shortened and saved in full under /tmp/output. \
Commands may run at the same time as each other. If a reply says the outcome is unknown, look before repeating the command."
            ),
                "inputSchema": {"type": "object", "required": ["command"], "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer", "description": "Seconds, 1 to 3600. Default 120. The command and everything it started is then killed."}
                }}}]}),
            "tools/call" if m["params"]["name"] == "execute" => {
                let (journal, out, socket, agent) = (
                    journal.clone(),
                    out.clone(),
                    socket.clone(),
                    agent.clone(),
                );
                inflight.push(thread::spawn(move || {
                    let args = &m["params"]["arguments"];
                    let (text, failed) = invoke_guest_command_with_mode(
                        &journal,
                        caller,
                        &agent,
                        &socket,
                        args,
                        allow_unbounded,
                        board_turn,
                    )
                    .unwrap_or_else(|e| {
                        (format!("The computer could not be used: {e}"), true)
                    });
                    send_reply(
                        &out,
                        json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "content": [{"type": "text", "text": text}],
                                "isError": failed
                            }
                        }),
                    );
                }));
                continue;
            }
            _ => {
                send_reply(
                    &out,
                    json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": {"code": -32601, "message": "unknown method"}
                    }),
                );
                continue;
            }
        };
        send_reply(&out, json!({"jsonrpc": "2.0", "id": id, "result": result}));
    }
    for handle in inflight {
        let _ = handle.join();
    }
    Ok(())
}

pub(crate) fn invoke_guest_command_over_stream(
    journal: &Mutex<Journal>,
    caller: u32,
    agent: &str,
    conn: &UnixStream,
    args: &Value,
    allow_unbounded: bool,
    board_turn: Option<u64>,
) -> io::Result<(String, bool)> {
    let board_turn = validate_board_turn(board_turn)?;
    let command = args["command"]
        .as_str()
        .ok_or_else(|| io_error("command must be text"))?;
    let unbounded = allow_unbounded && args["no_timeout"] == Value::Bool(true);
    let timeout = if unbounded {
        conn.set_read_timeout(None)?;
        None
    } else {
        let secs = args["timeout"].as_u64().unwrap_or(120).clamp(1, 3600);
        conn.set_read_timeout(Some(Duration::from_secs(secs + 30)))?;
        Some(secs)
    };

    let (key, permit) = {
        let mut j = journal.lock().unwrap();
        let key = j.next_key();
        let input_hash = sha256_length_prefixed(&[command.as_bytes()]);
        let mut meta = match timeout {
            Some(secs) => json!({"command": command, "timeout": secs}),
            None => json!({"command": command, "no_timeout": true}),
        };
        if let Some(turn) = board_turn {
            meta["board_turn"] = json!(turn);
        }
        match j.admit(caller, key, &input_hash, meta)? {
            JournalAdmission::Fresh(p) => (key, p),
            _ => return Err(io_error("request number was used before")),
        }
    };

    let mut wire_req = match timeout {
        Some(secs) => json!({
            "command": command,
            "timeout": secs,
            "name": format!("{agent}-{key}")
        }),
        None => json!({
            "command": command,
            "no_timeout": true,
            "name": format!("{agent}-{key}")
        }),
    };
    if let Some(turn) = board_turn {
        wire_req["board_turn"] = json!(turn);
    }
    let answer = (|| {
        (&*conn).write_all(format!("{wire_req}\n").as_bytes())?;
        read_json_line(&mut BufReader::new(conn))
    })();

    let mut j = journal.lock().unwrap();
    match answer {
        Err(e) => {
            let reason = format!(
                "the computer stopped answering ({e}). The command may have run. It was not repeated."
            );
            j.record_unknown(permit, &e.to_string())?;
            Ok((format!("Outcome unknown: {reason}"), true))
        }
        Ok(reply) => {
            if let Some(reason) = reply["rejected"].as_str() {
                j.record_reply(permit, json!({"rejected": reason}))?;
                return Ok((format!("Not run: {reason}"), true));
            }
            if let Some(reason) = reply["unknown"].as_str() {
                j.record_unknown(permit, reason)?;
                return Ok((format!("Outcome unknown: {reason}"), true));
            }
            let timed_out = reply["timed_out"] == Value::Bool(true);
            let exit_code = reply["exit"].as_i64();
            if exit_code.is_none() && !timed_out {
                let reason = reply["error"]
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("malformed guest reply: {reply}"));
                j.record_unknown(permit, &reason)?;
                return Ok((format!("Outcome unknown: {reason}"), true));
            }

            j.record_reply(permit, reply.clone())?;
            let mut text: String = reply["output"].as_str().unwrap_or("").into();
            if timed_out {
                match timeout {
                    Some(secs) => text += &format!("\n[killed after {secs} s]"),
                    None => text += "\n[killed after timeout]",
                }
            } else if let Some(code) = exit_code {
                if code != 0 {
                    text += &format!("\n[exit {code}]");
                }
            }
            if text.is_empty() {
                text = "[no output]".into();
            }
            let is_error = timed_out || exit_code != Some(0);
            Ok((text, is_error))
        }
    }
}

/// Executes one guest command with WAL-before-effect `Journal` admission and explicit
/// distinction between pre-execution `"rejected"`, post-admission `"unknown"`, and completed `"exit"`.
#[cfg_attr(not(test), allow(dead_code))]
pub fn invoke_guest_command(
    journal: &Mutex<Journal>,
    caller: u32,
    agent: &str,
    socket: &str,
    args: &Value,
) -> io::Result<(String, bool)> {
    invoke_guest_command_with_mode(journal, caller, agent, socket, args, false, None)
}

pub fn invoke_guest_command_with_mode(
    journal: &Mutex<Journal>,
    caller: u32,
    agent: &str,
    socket: &str,
    args: &Value,
    allow_unbounded: bool,
    board_turn: Option<u64>,
) -> io::Result<(String, bool)> {
    // Validate arguments and dial BEFORE journal admission so pre-send errors leave zero ambiguity.
    let board_turn = validate_board_turn(board_turn)?;
    let _ = args["command"]
        .as_str()
        .ok_or_else(|| io_error("command must be text"))?;
    let conn = connect_guest_vsock(socket, 1)?;
    invoke_guest_command_over_stream(
        journal,
        caller,
        agent,
        &conn,
        args,
        allow_unbounded,
        board_turn,
    )
}

/// Accepts guest vsock:2 connections (from guest `model`) and bridges them to `/srv/lab/jobs/{run}`.
pub fn serve_inkling_job_queue(dir: &str) -> io::Result<()> {
    let dir = PathBuf::from(dir);
    let admission_lock = Arc::new(Mutex::new(()));
    for conn in adopt_systemd_listener()?.incoming() {
        let (conn, dir, admission_lock) = (conn?, dir.clone(), admission_lock.clone());
        thread::spawn(move || {
            if let Err(e) = handle_inkling_job_request(&conn, &dir, &admission_lock) {
                let _ = write_frame(&conn, &json!({"status": e.to_string(), "bytes": 0}), &[]);
            }
        });
    }
    Ok(())
}

/// Handles one guest `model` Inkling job submission under `admission_lock`.
/// Enforces both `MAX_PENDING_INKLING_JOBS` and per-computer `limit` strictly against `*.guest`
/// markers so host `cli = "inkling"` turns (which write `*.request` without `*.guest`) never
/// consume guest `model` quota.
pub fn handle_inkling_job_request(
    conn: &UnixStream,
    dir: &Path,
    admission_lock: &Mutex<()>,
) -> io::Result<()> {
    let (head, body) = read_frame(conn)?;
    // What names a job must read back as it was written, or the Mac can't find it under its name. Some
    // fractions don't.
    let are_words = |args: &Vec<Value>| args.iter().all(Value::is_string);
    if !head["args"].as_array().is_some_and(are_words) || !head["again"].is_u64() {
        return Err(invalid_data_error("a job needs a list of words `args` and a whole number `again`"));
    }
    let id = encode_hex(&job_content_hash(&head, &body)[..8]);
    let request = dir.join(format!("{id}.request"));
    let guest_marker = dir.join(format!("{id}.guest"));
    let reply = dir.join(format!("{id}.reply"));

    {
        let _guard = admission_lock.lock().unwrap();
        if !guest_marker.exists() {
            let mut guest_total = 0usize;
            let mut guest_pending = 0usize;
            for entry in fs::read_dir(dir)? {
                let entry = entry?;
                let fname = entry.file_name();
                let Some(stem) = fname.to_str().and_then(|s| s.strip_suffix(".guest")) else {
                    continue;
                };
                guest_total += 1;
                if !dir.join(format!("{stem}.reply")).exists() {
                    guest_pending += 1;
                }
            }
            if guest_pending >= MAX_PENDING_INKLING_JOBS {
                return Err(io_error("too many jobs waiting"));
            }
            let mut limit_text = String::new();
            open_regular_nofollow(&dir.join("limit"))?.read_to_string(&mut limit_text)?;
            let limit: usize = limit_text.trim().parse().map_err(io::Error::other)?;
            if guest_total >= limit {
                return Err(io_error(format!(
                    "this computer may send {limit} Inkling jobs, and has"
                )));
            }
            if !request.exists() {
                write_file_atomic_with(&request, |f| {
                    write_frame(
                        f,
                        &json!({
                            "args": head["args"],
                            "again": head["again"],
                            "bytes": body.len(),
                        }),
                        &body,
                    )
                })?;
            }
            write_file_atomic(&guest_marker, b"1\n")?;
        }
    }

    let mut poll = PollBackoff::standard();
    while !reply.exists() {
        thread::sleep(poll.next_delay());
    }
    let (reply_head, reply_body) =
        read_frame_bounded(open_regular_nofollow(&reply)?, MAX_JOB_RESULT_BYTES)?;
    write_frame(conn, &reply_head, &reply_body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = env::temp_dir().join(format!(
                "lab-host-daemons-{label}-{}-{seq}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn connect_guest_vsock_rejects_non_sockets_symlinks_and_oversized_connect_headers() {
        let dir = TempDir::new("vsock-bounds");
        let regular = dir.0.join("not-a-sock");
        fs::write(&regular, b"").unwrap();
        let link_sock = dir.0.join("link.sock");
        symlink(&regular, &link_sock).unwrap();

        // Regular file and symlink must both be rejected before connecting.
        assert_eq!(
            connect_guest_vsock(regular.to_str().unwrap(), 1)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            connect_guest_vsock(link_sock.to_str().unwrap(), 1)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );

        // Clean OK header succeeds.
        let (client_ok, mut server_ok) = UnixStream::pair().unwrap();
        let t_ok = thread::spawn(move || {
            let mut line = Vec::new();
            while !line.ends_with(b"\n") {
                let mut b = [0u8; 1];
                server_ok.read_exact(&mut b).unwrap();
                line.push(b[0]);
            }
            assert_eq!(line, b"CONNECT 1\n");
            server_ok.write_all(b"OK 1073741824\n").unwrap();
        });
        negotiate_vsock_connect(&client_ok, 1).unwrap();
        t_ok.join().unwrap();

        // Oversized CONNECT response (> 256 bytes without newline) must be rejected.
        let (client_big, mut server_big) = UnixStream::pair().unwrap();
        let t_big = thread::spawn(move || {
            let mut line = Vec::new();
            while !line.ends_with(b"\n") {
                let mut b = [0u8; 1];
                server_big.read_exact(&mut b).unwrap();
                line.push(b[0]);
            }
            let _ = server_big.write_all(&vec![b'A'; 512]);
        });
        assert_eq!(
            negotiate_vsock_connect(&client_big, 1).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        t_big.join().unwrap();
    }

    #[test]
    fn sync_guest_work_disk_requires_ok_true_ack() {
        let (c1, mut s1) = UnixStream::pair().unwrap();
        let t1 = thread::spawn(move || {
            let req = read_json_line(&mut BufReader::new(&s1)).unwrap();
            assert_eq!(req["sync"], true);
            writeln!(s1, "{{\"ok\":true}}").unwrap();
        });
        sync_guest_over_stream(&c1).unwrap();
        t1.join().unwrap();

        let (c2, mut s2) = UnixStream::pair().unwrap();
        let t2 = thread::spawn(move || {
            let _ = read_json_line(&mut BufReader::new(&s2)).unwrap();
            writeln!(s2, "{{}}").unwrap();
        });
        assert!(sync_guest_over_stream(&c2).is_err());
        t2.join().unwrap();

        let (c3, mut s3) = UnixStream::pair().unwrap();
        let t3 = thread::spawn(move || {
            let _ = read_json_line(&mut BufReader::new(&s3)).unwrap();
            writeln!(s3, "{{\"ok\":false,\"error\":\"io\"}}").unwrap();
        });
        assert!(sync_guest_over_stream(&c3).is_err());
        t3.join().unwrap();
    }

    #[test]
    fn hold_guest_requires_ok_true_ack() {
        let (c1, mut s1) = UnixStream::pair().unwrap();
        let t1 = thread::spawn(move || {
            let req = read_json_line(&mut BufReader::new(&s1)).unwrap();
            assert_eq!(req["hold"], true);
            writeln!(s1, "{{\"ok\":true}}").unwrap();
        });
        hold_guest_over_stream(&c1).unwrap();
        t1.join().unwrap();

        // Empty JSON object (missing ok: true) MUST fail closed!
        let (c2, mut s2) = UnixStream::pair().unwrap();
        let t2 = thread::spawn(move || {
            let _ = read_json_line(&mut BufReader::new(&s2)).unwrap();
            writeln!(s2, "{{}}").unwrap();
        });
        assert!(hold_guest_over_stream(&c2).is_err());
        t2.join().unwrap();

        // Explicit ok: false MUST fail closed!
        let (c3, mut s3) = UnixStream::pair().unwrap();
        let t3 = thread::spawn(move || {
            let _ = read_json_line(&mut BufReader::new(&s3)).unwrap();
            writeln!(s3, "{{\"ok\":false}}").unwrap();
        });
        assert!(hold_guest_over_stream(&c3).is_err());
        t3.join().unwrap();
    }

    #[test]
    fn invoke_guest_command_distinguishes_rejected_unknown_and_exit() {
        let dir = TempDir::new("invoke");
        let log_path = dir.0.join("a.jsonl");
        let journal = Mutex::new(Journal::open(&log_path).unwrap());

        // 1. Pre-execution "rejected" -> recorded as reply, returns ("Not run: ...", true).
        let (c1, mut s1) = UnixStream::pair().unwrap();
        let t1 = thread::spawn(move || {
            let _ = read_json_line(&mut BufReader::new(&s1)).unwrap();
            writeln!(s1, "{{\"rejected\":\"bad command\"}}").unwrap();
        });
        let (txt, err) = invoke_guest_command_over_stream(
            &journal,
            1,
            "a",
            &c1,
            &json!({"command": "x"}),
            false,
            None,
        )
        .unwrap();
        assert_eq!(txt, "Not run: bad command");
        assert!(err);
        t1.join().unwrap();

        // 2. Post-admission "unknown" -> recorded as unknown, returns ("Outcome unknown: ...", true).
        let (c2, mut s2) = UnixStream::pair().unwrap();
        let t2 = thread::spawn(move || {
            let _ = read_json_line(&mut BufReader::new(&s2)).unwrap();
            writeln!(s2, "{{\"unknown\":\"syncfs failed\"}}").unwrap();
        });
        let (txt, err) = invoke_guest_command_over_stream(
            &journal,
            1,
            "a",
            &c2,
            &json!({"command": "y"}),
            false,
            None,
        )
        .unwrap();
        assert_eq!(txt, "Outcome unknown: syncfs failed");
        assert!(err);
        t2.join().unwrap();

        // 3. Transport drop after admission -> recorded as unknown.
        let (c_drop, s_drop) = UnixStream::pair().unwrap();
        let t_drop = thread::spawn(move || {
            let _ = read_json_line(&mut BufReader::new(&s_drop)).unwrap();
            drop(s_drop);
        });
        let (txt, err) = invoke_guest_command_over_stream(
            &journal,
            1,
            "a",
            &c_drop,
            &json!({"command": "d"}),
            false,
            None,
        )
        .unwrap();
        assert!(txt.starts_with("Outcome unknown:"));
        assert!(err);
        t_drop.join().unwrap();

        // 4. Normal exit 0 -> recorded as reply, isError=false.
        let (c3, mut s3) = UnixStream::pair().unwrap();
        let t3 = thread::spawn(move || {
            let _ = read_json_line(&mut BufReader::new(&s3)).unwrap();
            writeln!(s3, "{{\"exit\":0,\"timed_out\":false,\"output\":\"ok\\n\"}}").unwrap();
        });
        let (txt, err) = invoke_guest_command_over_stream(
            &journal,
            1,
            "a",
            &c3,
            &json!({"command": "z"}),
            false,
            None,
        )
        .unwrap();
        assert_eq!(txt, "ok\n");
        assert!(!err);
        t3.join().unwrap();

        let log_txt = fs::read_to_string(&log_path).unwrap();
        assert_eq!(log_txt.matches("\"event\":\"reply\"").count(), 2);
        assert_eq!(log_txt.matches("\"event\":\"unknown\"").count(), 2);
    }

    #[test]
    fn invoke_guest_command_enforces_unbounded_capability_boundary() {
        let dir = TempDir::new("unbounded-cap");
        let log_path = dir.0.join("a.jsonl");
        let journal = Mutex::new(Journal::open(&log_path).unwrap());

        // Untrusted MCP caller (allow_unbounded=false) CANNOT bypass timeout with no_timeout=true.
        let (c1, mut s1) = UnixStream::pair().unwrap();
        let t1 = thread::spawn(move || {
            let req = read_json_line(&mut BufReader::new(&s1)).unwrap();
            assert_eq!(req["timeout"], 120);
            assert!(req.get("no_timeout").is_none());
            writeln!(s1, "{{\"exit\":0,\"timed_out\":false,\"output\":\"bounded\\n\"}}").unwrap();
        });
        let (txt, err) = invoke_guest_command_over_stream(
            &journal,
            1,
            "a",
            &c1,
            &json!({"command": "echo hi", "no_timeout": true}),
            false,
            None,
        )
        .unwrap();
        assert_eq!(txt, "bounded\n");
        assert!(!err);
        assert_eq!(c1.read_timeout().unwrap(), Some(Duration::from_secs(150)));
        t1.join().unwrap();

        // Host-owned shell caller (allow_unbounded=true) with no_timeout=true clears read timeout
        // and forwards no_timeout=true without an arbitrary 3600 s kill deadline.
        let (c2, mut s2) = UnixStream::pair().unwrap();
        let t2 = thread::spawn(move || {
            let req = read_json_line(&mut BufReader::new(&s2)).unwrap();
            assert_eq!(req["no_timeout"], true);
            assert!(req.get("timeout").is_none());
            writeln!(s2, "{{\"exit\":0,\"timed_out\":false,\"output\":\"unbounded\\n\"}}").unwrap();
        });
        let (txt, err) = invoke_guest_command_over_stream(
            &journal,
            1,
            "s",
            &c2,
            &json!({"command": "model ...", "no_timeout": true}),
            true,
            None,
        )
        .unwrap();
        assert_eq!(txt, "unbounded\n");
        assert!(!err);
        assert_eq!(c2.read_timeout().unwrap(), None);
        t2.join().unwrap();
    }

    #[test]
    fn conversation_chunk_protocol_requires_offset_ack() {
        let (c1, mut s1) = UnixStream::pair().unwrap();
        let t1 = thread::spawn(move || {
            let (head, body) = read_frame(&s1).unwrap();
            assert_eq!(head["conversation"], "a/1.jsonl");
            assert_eq!(head["offset"], 10);
            assert_eq!(body, b"hello");
            writeln!(s1, "{{\"ok\":true,\"offset\":15}}").unwrap();
        });
        let next =
            send_conversation_chunk_over_stream(&c1, "a/1.jsonl", 10, b"hello").unwrap();
        assert_eq!(next, 15);
        t1.join().unwrap();

        // Mismatched offset ack must fail.
        let (c2, mut s2) = UnixStream::pair().unwrap();
        let t2 = thread::spawn(move || {
            let _ = read_frame(&s2).unwrap();
            writeln!(s2, "{{\"ok\":true,\"offset\":999}}").unwrap();
        });
        assert!(send_conversation_chunk_over_stream(&c2, "a/1.jsonl", 10, b"hello").is_err());
        t2.join().unwrap();
    }

    #[test]
    fn kernel_trace_stream_checks_eof_and_cap() {
        let dir = TempDir::new("trace");

        // Clean TRACE_EOF -> no error marker appended.
        let clean = dir.0.join("clean.txt");
        let mut f = File::create(&clean).unwrap();
        copy_kernel_trace_stream(
            &b"Attached 6 probes\nDROPS 0\nTRACE_STATUS OK\nTRACE_EOF\n"[..],
            &mut f,
            1024,
        )
        .unwrap();
        let txt = fs::read_to_string(&clean).unwrap();
        assert!(txt.ends_with("TRACE_EOF\n"));
        assert!(!txt.contains("TRACE_MISSING_EOF"));
        assert!(!txt.contains("TRACE_TRUNCATED_BY_HOST"));

        // Missing TRACE_EOF -> appends TRACE_MISSING_EOF.
        let missing = dir.0.join("missing.txt");
        let mut f = File::create(&missing).unwrap();
        copy_kernel_trace_stream(&b"Attached 6 probes\n1 2 exec foo"[..], &mut f, 1024).unwrap();
        let txt = fs::read_to_string(&missing).unwrap();
        assert!(txt.ends_with("\nTRACE_MISSING_EOF\n"));

        // Cap exceeded -> truncates at cap and appends TRACE_TRUNCATED_BY_HOST.
        let capped = dir.0.join("capped.txt");
        let mut f = File::create(&capped).unwrap();
        copy_kernel_trace_stream(&b"0123456789abcdef"[..], &mut f, 8).unwrap();
        let txt = fs::read_to_string(&capped).unwrap();
        assert_eq!(txt, "01234567\nTRACE_TRUNCATED_BY_HOST\n");
    }

    #[test]
    fn guest_inkling_queue_limit_ignores_host_inkling_turn_requests() {
        let dir = TempDir::new("queue-limit");
        fs::write(dir.0.join("limit"), b"1\n").unwrap();
        // Simulate 20 host `cli = "inkling"` turn requests (no `.guest` markers!).
        for i in 0..20u64 {
            let id = format!("{i:016x}");
            fs::write(dir.0.join(format!("{id}.request")), b"{\"bytes\":0}\n").unwrap();
        }

        let lock = Mutex::new(());
        let head1 = json!({"args": ["base", "s1.py"], "again": 0, "bytes": 3});
        let id1 = encode_hex(&job_content_hash(&head1, b"abc")[..8]);
        // Pre-seed reply so handle_inkling_job_request returns immediately.
        write_file_atomic_with(&dir.0.join(format!("{id1}.reply")), |f| {
            write_frame(f, &json!({"status": "done", "exit": 0, "bytes": 2}), b"ok")
        })
        .unwrap();

        let (mut client1, server1) = UnixStream::pair().unwrap();
        write_frame(&mut client1, &head1, b"abc").unwrap();
        handle_inkling_job_request(&server1, &dir.0, &lock).unwrap();
        let (rh, rb) = read_frame(&client1).unwrap();
        assert_eq!(rh["status"], "done");
        assert_eq!(rb, b"ok");
        assert!(dir.0.join(format!("{id1}.guest")).exists());

        // Second distinct guest job must be rejected because limit=1 guest job was used.
        let head2 = json!({"args": ["base", "s2.py"], "again": 0, "bytes": 3});
        let (mut client2, server2) = UnixStream::pair().unwrap();
        write_frame(&mut client2, &head2, b"xyz").unwrap();
        let err = handle_inkling_job_request(&server2, &dir.0, &lock).unwrap_err();
        assert!(err.to_string().contains("may send 1 Inkling jobs"));
    }

    /// The Mac reads the request back, and looks for it under the hash of what it read.
    #[test]
    fn a_job_reads_back_under_its_name_or_is_refused() {
        let dir = TempDir::new("queue-name");
        fs::write(dir.0.join("limit"), b"99\n").unwrap();
        let heads = [
            r#"{"args":["base","a.py"],"again":1.0303030303030303000,"bytes":0}"#,
            r#"{"args":["base",0.9090909090909091234],"again":0,"bytes":0}"#,
            r#"{"args":"base","again":0,"bytes":0}"#,
            r#"{"args":["base","a.py"],"again":-1,"bytes":0}"#,
            r#"{"args":["base","a.py"],"bytes":0}"#,
        ];
        for head in heads {
            let (mut client, server) = UnixStream::pair().unwrap();
            client.write_all(format!("{head}\n").as_bytes()).unwrap();
            drop(client);
            let (at, lock) = (dir.0.clone(), Mutex::new(()));
            // Once taken, a job waits for its reply for ever, so look from outside.
            let handled = thread::spawn(move || handle_inkling_job_request(&server, &at, &lock));
            let is_taken = || fs::read_dir(&dir.0).unwrap().count() > 1;
            while !handled.is_finished() && !is_taken() {
                thread::sleep(Duration::from_millis(5));
            }
            assert!(!is_taken(), "a job was taken that may not read back under its name: {head}");
            assert!(handled.join().unwrap().is_err());
        }
    }

    #[test]
    fn handle_inkling_job_request_wakes_on_async_reply_with_backoff() {
        let dir = TempDir::new("queue-async-wake");
        fs::write(dir.0.join("limit"), b"4\n").unwrap();

        let lock = Mutex::new(());
        let head = json!({"args": ["base", "fast.py"], "again": 0, "bytes": 3});
        let id = encode_hex(&job_content_hash(&head, b"abc")[..8]);
        let reply_path = dir.0.join(format!("{id}.reply"));
        let req_path = dir.0.join(format!("{id}.request"));

        let writer = thread::spawn(move || {
            let mut poll = PollBackoff::standard();
            while !req_path.exists() {
                thread::sleep(poll.next_delay());
            }
            thread::sleep(Duration::from_millis(12));
            write_file_atomic_with(&reply_path, |f| {
                write_frame(f, &json!({"status": "done", "exit": 0, "bytes": 4}), b"fast")
            })
            .unwrap();
        });

        let (mut client, server) = UnixStream::pair().unwrap();
        write_frame(&mut client, &head, b"abc").unwrap();
        handle_inkling_job_request(&server, &dir.0, &lock).unwrap();
        writer.join().unwrap();

        let (rh, rb) = read_frame(&client).unwrap();
        assert_eq!(rh["status"], "done");
        assert_eq!(rb, b"fast");
    }

    #[test]
    fn parse_execute_cli_args_handles_unbounded_and_board_turn_positions() {
        let solo = parse_execute_cli_args(&["r0001", "a", "/vsock", "/log", "about"]).unwrap();
        assert_eq!(
            solo,
            ExecuteCliArgs {
                run: "r0001",
                agent: "a",
                socket: "/vsock",
                log: "/log",
                about: "about",
                allow_unbounded: false,
                board_turn: None,
            }
        );

        let unbounded =
            parse_execute_cli_args(&["--unbounded", "r0001", "s", "/vsock", "/log", "about"])
                .unwrap();
        assert!(unbounded.allow_unbounded);
        assert_eq!(unbounded.board_turn, None);

        let trailing = parse_execute_cli_args(&[
            "r0001",
            "a",
            "/vsock",
            "/log",
            "about",
            "--board-turn",
            "3",
        ])
        .unwrap();
        assert!(!trailing.allow_unbounded);
        assert_eq!(trailing.board_turn, Some(3));

        let both_shell = parse_execute_cli_args(&[
            "--unbounded",
            "r0001",
            "s",
            "/vsock",
            "/log",
            "about",
            "--board-turn",
            "100",
        ])
        .unwrap();
        assert!(both_shell.allow_unbounded);
        assert_eq!(both_shell.board_turn, Some(100));

        let both_leading = parse_execute_cli_args(&[
            "--board-turn",
            "1",
            "--unbounded",
            "r0001",
            "s",
            "/vsock",
            "/log",
            "about",
        ])
        .unwrap();
        assert!(both_leading.allow_unbounded);
        assert_eq!(both_leading.board_turn, Some(1));

        for bad in [
            &["r0001", "a", "/vsock", "/log", "about", "--board-turn", "0"][..],
            &["r0001", "a", "/vsock", "/log", "about", "--board-turn", "101"],
            &["r0001", "a", "/vsock", "/log", "about", "--board-turn", "-1"],
            &["r0001", "a", "/vsock", "/log", "about", "--board-turn", "abc"],
            &["r0001", "a", "/vsock", "/log", "about", "--board-turn"],
            &[
                "--board-turn",
                "1",
                "r0001",
                "a",
                "/vsock",
                "/log",
                "about",
                "--board-turn",
                "2",
            ],
            &[
                "--unbounded",
                "r0001",
                "a",
                "/vsock",
                "/log",
                "about",
                "--unbounded",
            ],
            &["r0001", "a", "/vsock", "/log"],
            &["r0001", "a", "/vsock", "/log", "about", "--unknown"],
        ] {
            assert!(
                parse_execute_cli_args(bad).is_err(),
                "expected rejection for {bad:?}"
            );
        }
    }

    #[test]
    fn invoke_guest_command_plumbs_or_omits_board_turn_over_vsock() {
        let dir = TempDir::new("board-turn-wire");
        let log_path = dir.0.join("a.jsonl");
        let journal = Mutex::new(Journal::open(&log_path).unwrap());

        // 1. board_turn = None omits `board_turn` key (byte-identical solo request).
        let (c1, mut s1) = UnixStream::pair().unwrap();
        let t1 = thread::spawn(move || {
            let req = read_json_line(&mut BufReader::new(&s1)).unwrap();
            assert!(req.get("board_turn").is_none());
            assert_eq!(req["command"], "echo solo");
            writeln!(s1, "{{\"exit\":0,\"timed_out\":false,\"output\":\"solo\\n\"}}").unwrap();
        });
        let (out1, err1) = invoke_guest_command_over_stream(
            &journal,
            1,
            "a",
            &c1,
            &json!({"command": "echo solo"}),
            false,
            None,
        )
        .unwrap();
        assert_eq!(out1, "solo\n");
        assert!(!err1);
        t1.join().unwrap();

        // 2. board_turn = Some(3) sends `"board_turn": 3`.
        let (c2, mut s2) = UnixStream::pair().unwrap();
        let t2 = thread::spawn(move || {
            let req = read_json_line(&mut BufReader::new(&s2)).unwrap();
            assert_eq!(req["board_turn"], 3);
            assert_eq!(req["command"], "board read");
            writeln!(s2, "{{\"exit\":0,\"timed_out\":false,\"output\":\"ok\\n\"}}").unwrap();
        });
        let (out2, err2) = invoke_guest_command_over_stream(
            &journal,
            1,
            "a",
            &c2,
            &json!({"command": "board read"}),
            false,
            Some(3),
        )
        .unwrap();
        assert_eq!(out2, "ok\n");
        assert!(!err2);
        t2.join().unwrap();

        // 3. Unbounded shell + board_turn = Some(100) sends both `no_timeout` and `board_turn`.
        let (c3, mut s3) = UnixStream::pair().unwrap();
        let t3 = thread::spawn(move || {
            let req = read_json_line(&mut BufReader::new(&s3)).unwrap();
            assert_eq!(req["no_timeout"], true);
            assert_eq!(req["board_turn"], 100);
            writeln!(s3, "{{\"exit\":0,\"timed_out\":false,\"output\":\"sh\\n\"}}").unwrap();
        });
        let (out3, err3) = invoke_guest_command_over_stream(
            &journal,
            1,
            "s",
            &c3,
            &json!({"command": "board post", "no_timeout": true}),
            true,
            Some(100),
        )
        .unwrap();
        assert_eq!(out3, "sh\n");
        assert!(!err3);
        t3.join().unwrap();

        // 4. Out-of-range board_turn (0, 101) rejected BEFORE journal admission or socket write.
        let entries_before = fs::read_to_string(&log_path).unwrap().lines().count();
        let (c_bad, _s_bad) = UnixStream::pair().unwrap();
        for bad_turn in [0u64, 101] {
            let err = invoke_guest_command_over_stream(
                &journal,
                1,
                "a",
                &c_bad,
                &json!({"command": "true"}),
                false,
                Some(bad_turn),
            )
            .unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }
        assert_eq!(
            fs::read_to_string(&log_path).unwrap().lines().count(),
            entries_before
        );

        // 5. `invoke_guest_command` wrapper remains compatible and fails cleanly before journal
        //    admission on a non-socket path (leaving journal untouched).
        let not_sock = dir.0.join("not-a-sock");
        fs::write(&not_sock, b"").unwrap();
        let err_wrap = invoke_guest_command(
            &journal,
            1,
            "a",
            not_sock.to_str().unwrap(),
            &json!({"command": "echo wrap"}),
        )
        .unwrap_err();
        assert_eq!(err_wrap.kind(), io::ErrorKind::InvalidData);
        assert_eq!(
            fs::read_to_string(&log_path).unwrap().lines().count(),
            entries_before
        );
    }
}
