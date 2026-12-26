//! Host-side `KvmLive` board transport daemon (`lab-host board-serve RUN`) and unprivileged
//! `boards:boards` WAL/CAS operator (`lab-host board-op ...` + `exec_board_op`).
//!
//! Security & durability invariants:
//! - `board-serve` runs as `User=boards; Group=boards` inside a confined `board-port@%i.service`
//!   unit (systemd socket activation on FD 3), binding ONLY one board directory and immutable
//!   `(BOARD_DIR, BOARD_MEMBER, BOARD_ATTEMPT, BOARD_GROUP, BOARD_MODE)` env.
//! - Wire request headers (`<= 1024 B`) are parsed and validated via `parse_wire_request_header`
//!   BEFORE reading any body bytes (`<= 65536 B`), so `TooLarge`, spoofed `from`, duplicate keys,
//!   or bad JSON never read >64 KiB from the socket.
//! - Truncated/partial EOF or read timeout before a full frame is recorded via
//!   `BoardWal::record_disconnected_malformed` (`reply: null`).
//! - On every request, `BoardWal` (`flock`) and the warm `Mutex<BoardFold>` are ALWAYS dropped
//!   BEFORE writing reply bytes to the client socket, preventing a stalled guest from holding WAL
//!   locks.
//! - `PermissionDenied` (closed / retired) and pre-`Open` states map to clean canonical wire JSON
//!   `{"bytes":0,"error":"unavailable","ok":false}\n` without appending to the WAL.
//! - `exec_board_op` drops root privileges to `boards:boards` (`setgroups(0, null)`, `setgid`,
//!   `setuid`) on Linux when `geteuid() == 0`, so root NEVER parses guest-influenced WAL/CAS.
//! - `board-op inspect` opens `board.wal` and `objects/` strictly read-only (`O_RDONLY` + `LOCK_SH`,
//!   no-op sync/truncate, no quarantine), NEVER mutating or repairing a torn tail.

#[path = "human.rs"]
mod human;

use crate::daemons::adopt_systemd_listener;
use lab_engine::{
    board::{verify_board_dir, BoardFold, BoardStatus, BoardWal},
    engine::{read_file_at, WalStore},
};
use lab_primitives::{
    board::{
        is_valid_board_name, parse_strict_json, parse_wire_request_header, to_canonical_json,
        AgentExitObs, AgentExitStatus, BoardBindings, BoardErrorCode, BoardOpenConfig,
        BoardWalEvent, BoardWireReply, FileObjectStore, TrustDomain, MAX_BOARD_HEADER_BYTES,
        MAX_BOARD_WAL_RECORD_BYTES,
    },
    hash::{decode_hex_32, encode_hex},
    io::{invalid_data_error, io_error, open_regular_nofollow},
    validate::is_valid_run_name,
};
use rules::board::{BoardMode, CloseReason, MAX_BODY_BYTES};
use serde_json::{json, Map, Value};
use std::{
    env,
    fs::{self, File},
    io::{self, BufRead, BufReader, Read, Write},
    os::{
        fd::AsRawFd,
        unix::net::{UnixListener, UnixStream},
    },
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{Arc, Condvar, Mutex},
    thread,
    time::Duration,
};

pub const MAX_BOARD_SERVE_CONNS: usize = 8;
const BOARD_SERVE_IO_TIMEOUT: Duration = Duration::from_secs(5);

/// Immutable environment configuration for `lab-host board-serve <run>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoardServeConfig {
    pub dir: PathBuf,
    pub member: String,
    pub attempt: u64,
    pub group: [u8; 32],
    pub mode: BoardMode,
}

impl BoardServeConfig {
    pub fn from_env() -> io::Result<Self> {
        let get = |k: &str| env::var(k).ok();
        Self::from_lookup(|k| get(k))
    }

    fn from_lookup(mut lookup: impl FnMut(&str) -> Option<String>) -> io::Result<Self> {
        let req = |lookup: &mut dyn FnMut(&str) -> Option<String>, k: &str| -> io::Result<String> {
            lookup(k)
                .filter(|v| !v.is_empty())
                .ok_or_else(|| io_error(format!("missing env var {k}")))
        };
        let dir = PathBuf::from(req(&mut lookup, "BOARD_DIR")?);
        let member = req(&mut lookup, "BOARD_MEMBER")?;
        if !is_valid_board_name(&member) {
            return Err(invalid_data_error(format!("invalid BOARD_MEMBER: {member}")));
        }
        let attempt_s = req(&mut lookup, "BOARD_ATTEMPT")?;
        let attempt = parse_attempt(&attempt_s)?;
        let group_s = req(&mut lookup, "BOARD_GROUP")?;
        let group = decode_hex_32(&group_s)
            .ok_or_else(|| invalid_data_error(format!("invalid BOARD_GROUP: {group_s}")))?;
        let mode_s = req(&mut lookup, "BOARD_MODE")?;
        let mode = match mode_s.as_str() {
            "live" => BoardMode::KvmLive,
            "replay" => BoardMode::KvmReplay,
            _ => {
                return Err(invalid_data_error(format!(
                    "unsupported BOARD_MODE: {mode_s}"
                )));
            }
        };
        Ok(Self {
            dir,
            member,
            attempt,
            group,
            mode,
        })
    }
}

struct ConnSemaphore {
    in_flight: Mutex<usize>,
    cvar: Condvar,
    max: usize,
}

struct ConnPermit {
    sem: Arc<ConnSemaphore>,
}

impl ConnSemaphore {
    fn new(max: usize) -> Arc<Self> {
        Arc::new(Self {
            in_flight: Mutex::new(0),
            cvar: Condvar::new(),
            max,
        })
    }

    fn acquire(self: &Arc<Self>) -> ConnPermit {
        let mut guard = self.in_flight.lock().unwrap();
        while *guard >= self.max {
            guard = self.cvar.wait(guard).unwrap();
        }
        *guard += 1;
        ConnPermit {
            sem: Arc::clone(self),
        }
    }
}

impl Drop for ConnPermit {
    fn drop(&mut self) {
        let mut guard = self.sem.in_flight.lock().unwrap();
        *guard = guard.saturating_sub(1);
        self.sem.cvar.notify_one();
    }
}

#[derive(Debug, PartialEq, Eq)]
enum WireReadOutcome {
    Frame { header: Vec<u8>, body: Vec<u8> },
    Disconnected { header: Vec<u8>, body: Vec<u8> },
}

/// Reads a bounded `rsc-board/1` wire request frame from `stream`.
///
/// Header (`<= 1024 B`) is parsed via `parse_wire_request_header` BEFORE reading any body bytes
/// (`<= 65536 B`), guaranteeing `TooLarge`, spoofed `from`, duplicate keys, or invalid JSON never
/// read past the header buffer.
fn read_wire_request(mut stream: impl Read) -> WireReadOutcome {
    // Limit the underlying read, not just the bytes returned by BufRead. Even a
    // short rejected header can be followed immediately by queued body bytes.
    let mut header = Vec::with_capacity(256);
    let bounded = stream.by_ref().take(MAX_BOARD_HEADER_BYTES as u64);
    if BufReader::with_capacity(1, bounded)
        .read_until(b'\n', &mut header)
        .is_err()
    {
        header.truncate(MAX_BOARD_HEADER_BYTES);
        return WireReadOutcome::Disconnected {
            header,
            body: Vec::new(),
        };
    }

    if !header.ends_with(b"\n") {
        if header.len() == MAX_BOARD_HEADER_BYTES {
            // Oversized header (>= 1024 B without newline): refuse without reading further.
            return WireReadOutcome::Frame {
                header,
                body: Vec::new(),
            };
        }
        return WireReadOutcome::Disconnected {
            header,
            body: Vec::new(),
        };
    }

    let expected_body_bytes = match parse_wire_request_header(&header) {
        Ok(req) => req.expected_body_bytes(),
        Err(_) => {
            // TooLarge / spoofed `from` / bad JSON: never read body bytes!
            return WireReadOutcome::Frame {
                header,
                body: Vec::new(),
            };
        }
    };

    if expected_body_bytes == 0 {
        return WireReadOutcome::Frame {
            header,
            body: Vec::new(),
        };
    }

    debug_assert!(expected_body_bytes <= MAX_BODY_BYTES);
    let mut body = Vec::with_capacity(expected_body_bytes as usize);
    match stream
        .by_ref()
        .take(expected_body_bytes)
        .read_to_end(&mut body)
    {
        Ok(_) if body.len() as u64 == expected_body_bytes => {
            WireReadOutcome::Frame { header, body }
        }
        Ok(_) | Err(_) => {
            body.truncate(MAX_BODY_BYTES as usize);
            WireReadOutcome::Disconnected { header, body }
        }
    }
}

fn is_pre_open_error(e: &io::Error) -> bool {
    e.kind() == io::ErrorKind::NotFound
        || (e.kind() == io::ErrorKind::InvalidData
            && e.to_string().contains("no complete records (missing Open)"))
}

fn write_reply_bytes(mut out: impl Write, header: &[u8], body: &[u8]) -> io::Result<()> {
    out.write_all(header)?;
    if !body.is_empty() {
        out.write_all(body)?;
    }
    out.flush()
}

fn handle_board_stream_with_hook<S: Read + Write>(
    mut stream: S,
    cfg: &BoardServeConfig,
    fold_lock: &Mutex<BoardFold>,
    before_reply: impl FnOnce(),
) -> io::Result<()> {
    let outcome = read_wire_request(&mut stream);

    let (reply_header, reply_body, post_err): (Option<Vec<u8>>, Vec<u8>, Option<io::Error>) = {
        let mut fold = fold_lock.lock().unwrap();
        match BoardWal::open_kvm_with_fold(
            &cfg.dir,
            cfg.mode,
            cfg.attempt,
            &cfg.group,
            &mut fold,
        ) {
            Err(e) => {
                drop(fold);
                let reply = match outcome {
                    WireReadOutcome::Frame { .. } => {
                        Some(BoardWireReply::Error(BoardErrorCode::Unavailable).encode_header()?)
                    }
                    WireReadOutcome::Disconnected { .. } => None,
                };
                let post_err = if is_pre_open_error(&e) {
                    None
                } else {
                    Some(e)
                };
                (reply, Vec::new(), post_err)
            }
            Ok(wal) if cfg.mode == BoardMode::KvmLive && !wal.bindings().runs.contains_key(&cfg.member) => {
                return Err(invalid_data_error("board-port requires a VM binding"));
            }
            Ok(mut wal) => match outcome {
                WireReadOutcome::Disconnected { header, body } => {
                    let res = wal.record_disconnected_malformed(&cfg.member, &header, &body);
                    // Drop BoardWal (`flock`) & swap warm fold BEFORE releasing mutex.
                    *fold = wal.into_fold();
                    drop(fold);
                    let post_err = match res {
                        Ok(_) => None,
                        Err(e) if e.kind() == io::ErrorKind::PermissionDenied => None,
                        Err(e) => Some(e),
                    };
                    (None, Vec::new(), post_err)
                }
                WireReadOutcome::Frame { header, body } => {
                    let res = wal.handle_wire_frame(&cfg.member, &header, &body);
                    // Drop BoardWal (`flock`) & swap warm fold BEFORE any socket reply write!
                    *fold = wal.into_fold();
                    drop(fold);
                    match res {
                        Ok(disp) => (Some(disp.reply_header), disp.reply_body, None),
                        Err(e) if e.kind() == io::ErrorKind::PermissionDenied => (
                            Some(
                                BoardWireReply::Error(BoardErrorCode::Unavailable)
                                    .encode_header()?,
                            ),
                            Vec::new(),
                            None,
                        ),
                        Err(e) => (
                            Some(
                                BoardWireReply::Error(BoardErrorCode::Unavailable)
                                    .encode_header()?,
                            ),
                            Vec::new(),
                            Some(e),
                        ),
                    }
                }
            },
        }
    };

    // Neither `BoardWal` (`flock`) nor `Mutex<BoardFold>` is held here!
    if let Some(hdr) = reply_header {
        before_reply();
        let write_res = write_reply_bytes(&mut stream, &hdr, &reply_body);
        if let Some(err) = post_err {
            return Err(err);
        }
        return write_res;
    }

    match post_err {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

fn handle_board_connection(
    conn: &UnixStream,
    cfg: &BoardServeConfig,
    fold_lock: &Mutex<BoardFold>,
) -> io::Result<()> {
    for res in [
        conn.set_read_timeout(Some(BOARD_SERVE_IO_TIMEOUT)),
        conn.set_write_timeout(Some(BOARD_SERVE_IO_TIMEOUT)),
    ] {
        if let Err(e) = res {
            if !matches!(
                e.kind(),
                io::ErrorKind::InvalidInput
                    | io::ErrorKind::NotConnected
                    | io::ErrorKind::BrokenPipe
                    | io::ErrorKind::ConnectionReset
            ) {
                return Err(e);
            }
        }
    }
    handle_board_stream_with_hook(conn, cfg, fold_lock, || {})
}

fn serve_board_listener(
    listener: UnixListener,
    run_name: String,
    cfg: BoardServeConfig,
) -> io::Result<()> {
    let cfg = Arc::new(cfg);
    let fold = Arc::new(Mutex::new(BoardFold::default()));
    let sem = ConnSemaphore::new(MAX_BOARD_SERVE_CONNS);

    for incoming in listener.incoming() {
        let conn = match incoming {
            Ok(c) => c,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        let permit = sem.acquire();
        let cfg = Arc::clone(&cfg);
        let fold = Arc::clone(&fold);
        let run = run_name.clone();
        thread::spawn(move || {
            let _permit = permit;
            if let Err(e) = handle_board_connection(&conn, &cfg, &fold) {
                if !matches!(
                    e.kind(),
                    io::ErrorKind::BrokenPipe | io::ErrorKind::ConnectionReset
                ) {
                    eprintln!("lab-host: board-serve ({run}): {e}");
                }
            }
        });
    }
    Ok(())
}

/// Entrypoint for `lab-host board-serve <run>`, launched by `board-port@%i.service`
/// as `User=boards; Group=boards` with systemd socket activation on FD 3.
pub fn run_board_serve(run_name: &str) -> io::Result<()> {
    if !is_valid_run_name(run_name) {
        return Err(invalid_data_error(format!("invalid run name: {run_name}")));
    }
    let cfg = BoardServeConfig::from_env()?;
    let listener = adopt_systemd_listener()?;
    serve_board_listener(listener, run_name.to_owned(), cfg)
}

// ============================================================================
// Read-only WalStore for `board-op inspect` (NEVER mutates or repairs)
// ============================================================================

struct ReadOnlyFileWalStore {
    file: File,
    len: u64,
}

impl ReadOnlyFileWalStore {
    fn open(path: &Path) -> io::Result<Self> {
        let file = open_regular_nofollow(path)?;
        loop {
            // SAFETY: `file` is a valid open regular-file descriptor owned by this store.
            if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_SH) } == 0 {
                break;
            }
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(err);
        }
        let mut store = Self { file, len: 0 };
        let len = store.file.metadata()?.len();
        store.len = len;
        Ok(store)
    }
}

impl Drop for ReadOnlyFileWalStore {
    fn drop(&mut self) {
        // SAFETY: `self.file` is a valid open descriptor owned exclusively by this store.
        unsafe {
            libc::flock(self.file.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

impl WalStore for ReadOnlyFileWalStore {
    fn read_all(&self) -> io::Result<Vec<u8>> {
        let len = usize::try_from(self.len)
            .map_err(|_| io_error("board WAL exceeds addressable memory"))?;
        let mut buf = vec![0u8; len];
        let got = read_file_at(&self.file, 0, &mut buf)?;
        buf.truncate(got);
        Ok(buf)
    }

    fn byte_len(&self) -> io::Result<u64> {
        Ok(self.len)
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
        if offset >= self.len {
            return Ok(0);
        }
        let avail = (self.len - offset).min(buf.len() as u64) as usize;
        read_file_at(&self.file, offset, &mut buf[..avail])
    }

    fn sync_only(&mut self) -> io::Result<()> {
        Ok(())
    }

    fn truncate_and_sync(&mut self, _len: u64) -> io::Result<()> {
        Ok(())
    }

    fn append_and_sync(&mut self, _bytes: &[u8]) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "cannot append to read-only board WAL",
        ))
    }

    fn free_bytes(&self) -> io::Result<u64> {
        Ok(0)
    }
}

// ============================================================================
// Unprivileged `lab-host board-op ...` subcommands & `exec_board_op` wrapper
// ============================================================================

pub(crate) fn wal_stamp(meta: &fs::Metadata) -> (u64, u64, u64, i64, i64) {
    use std::os::unix::fs::MetadataExt;
    (meta.dev(), meta.ino(), meta.len(), meta.mtime(), meta.mtime_nsec())
}

/// Recovery barrier for a previously inspected, authorized board.
pub(crate) fn sync_board(dir: &str, insp: &Value) -> io::Result<()> {
    let attempt = insp["attempt"].as_u64().ok_or_else(|| invalid_data_error("missing attempt"))?;
    let group = insp["group"].as_str().ok_or_else(|| invalid_data_error("missing group"))?;
    exec_board_op(&["sync", dir, &attempt.to_string(), group], None)?;
    Ok(())
}

fn parse_attempt(s: &str) -> io::Result<u64> {
    let n = s
        .parse::<u64>()
        .map_err(|_| invalid_data_error(format!("invalid attempt: {s}")))?;
    if n == 0 {
        return Err(invalid_data_error("attempt must be >= 1"));
    }
    Ok(n)
}

fn parse_turn(s: &str) -> io::Result<u64> {
    let n = s
        .parse::<u64>()
        .map_err(|_| invalid_data_error(format!("invalid turn: {s}")))?;
    if n == 0 {
        return Err(invalid_data_error("turn must be >= 1"));
    }
    Ok(n)
}

fn parse_group_hex(s: &str) -> io::Result<[u8; 32]> {
    decode_hex_32(s).ok_or_else(|| invalid_data_error(format!("invalid 64-hex group: {s}")))
}

fn parse_close_reason(s: &str) -> io::Result<CloseReason> {
    match s {
        "normal" => Ok(CloseReason::Normal),
        "failure" => Ok(CloseReason::Failure),
        "cancelled" => Ok(CloseReason::Cancelled),
        _ => Err(invalid_data_error(format!("invalid close reason: {s}"))),
    }
}

fn board_mode_str(m: BoardMode) -> &'static str {
    match m {
        BoardMode::KvmLive => "live",
        BoardMode::KvmReplay => "replay",
        BoardMode::LocalCooperative => "local",
    }
}

fn close_reason_str(r: CloseReason) -> &'static str {
    match r {
        CloseReason::Normal => "normal",
        CloseReason::Failure => "failure",
        CloseReason::Cancelled => "cancelled",
    }
}

pub(crate) fn read_bounded_stdin(mut stdin: impl Read, max_bytes: usize) -> io::Result<String> {
    let mut raw = Vec::new();
    stdin
        .by_ref()
        .take((max_bytes as u64).saturating_add(1))
        .read_to_end(&mut raw)?;
    if raw.len() > max_bytes {
        return Err(invalid_data_error(format!(
            "board-op stdin exceeds {max_bytes} byte limit"
        )));
    }
    String::from_utf8(raw).map_err(|e| invalid_data_error(format!("board-op stdin not UTF-8: {e}")))
}

fn parse_board_open_stdin(
    stdin: impl Read,
) -> io::Result<(TrustDomain, u64, BoardOpenConfig, BoardBindings)> {
    let txt = read_bounded_stdin(stdin, MAX_BOARD_WAL_RECORD_BYTES)?;
    let val = parse_strict_json(txt.trim())?;
    let obj = val
        .as_object()
        .ok_or_else(|| invalid_data_error("open payload must be a JSON object"))?;
    let has_trust = obj.contains_key("trust");
    let expected_len = if has_trust { 4 } else { 3 };
    if obj.len() != expected_len {
        return Err(invalid_data_error(
            "open payload must have fields config, bindings, attempt (and optional trust)",
        ));
    }
    let attempt = obj
        .get("attempt")
        .and_then(Value::as_u64)
        .filter(|&a| a >= 1)
        .ok_or_else(|| invalid_data_error("open payload missing valid attempt >= 1"))?;
    let trust_str = match obj.get("trust") {
        None => TrustDomain::KvmComputer.as_str(),
        Some(v) => v
            .as_str()
            .ok_or_else(|| invalid_data_error("open payload trust must be a string"))?,
    };
    let mut cfg_val = obj
        .get("config")
        .cloned()
        .ok_or_else(|| invalid_data_error("open payload missing config"))?;
    if let Some(cfg_obj) = cfg_val.as_object_mut() {
        if cfg_obj.get("replay") == Some(&Value::Null) {
            cfg_obj.remove("replay");
        }
        if let Some(chs) = cfg_obj.get_mut("channels").and_then(Value::as_array_mut) {
            for ch in chs {
                if let Some(ch_obj) = ch.as_object_mut() {
                    if ch_obj.get("allow") == Some(&Value::Null) {
                        ch_obj.remove("allow");
                    }
                }
            }
        }
    }
    let mut bind_val = obj
        .get("bindings")
        .cloned()
        .ok_or_else(|| invalid_data_error("open payload missing bindings"))?;
    if let Some(bind_obj) = bind_val.as_object_mut() {
        if bind_obj.get("group") == Some(&Value::Null) {
            bind_obj.remove("group");
        }
    }

    let synthetic = json!({
        "op": "open",
        "trust": trust_str,
        "attempt": attempt,
        "config": cfg_val,
        "bindings": bind_val,
    });
    let BoardWalEvent::Open {
        trust,
        attempt,
        config,
        bindings,
    } = BoardWalEvent::from_value(&synthetic)?
    else {
        unreachable!();
    };
    if trust != TrustDomain::KvmComputer {
        return Err(invalid_data_error(
            "board-op open requires trust='kvm-computer'",
        ));
    }
    if bindings.group.is_none() {
        return Err(invalid_data_error(
            "board-op open requires bindings.group (64-hex)",
        ));
    }
    Ok((trust, attempt, config, bindings))
}

fn parse_board_finish_stdin(stdin: impl Read) -> io::Result<Vec<AgentExitObs>> {
    let txt = read_bounded_stdin(stdin, MAX_BOARD_WAL_RECORD_BYTES)?;
    let val = parse_strict_json(txt.trim())?;
    let arr = val
        .as_array()
        .ok_or_else(|| invalid_data_error("finish stdin must be a JSON array of AgentExitObs"))?;
    if arr.len() > rules::board::MAX_AGENTS_PER_MEMBER {
        return Err(invalid_data_error("finish exits exceeds 32"));
    }
    let mut exits = Vec::with_capacity(arr.len());
    for item in arr {
        let eo = item
            .as_object()
            .ok_or_else(|| invalid_data_error("finish exit entry must be an object"))?;
        let has_evidence = eo.contains_key("evidence");
        let expected_len = if has_evidence { 3 } else { 2 };
        if eo.len() != expected_len {
            return Err(invalid_data_error("finish exit entry has unexpected fields"));
        }
        let agent = eo
            .get("agent")
            .and_then(Value::as_str)
            .filter(|a| is_valid_board_name(a))
            .ok_or_else(|| invalid_data_error("finish exit entry missing valid agent"))?
            .to_owned();
        let status_s = eo
            .get("status")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid_data_error("finish exit entry missing status"))?;
        let status = AgentExitStatus::parse(status_s)
            .ok_or_else(|| invalid_data_error(format!("invalid agent exit status: {status_s}")))?;
        let evidence = match eo.get("evidence") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.clone()),
            Some(_) => {
                return Err(invalid_data_error(
                    "finish exit evidence must be string or null",
                ));
            }
        };
        exits.push(AgentExitObs {
            agent,
            status,
            evidence,
        });
    }
    Ok(exits)
}

/// Encodes `(attempt, config, bindings)` into the exact stdin JSON expected by `board-op open`.
#[cfg_attr(not(test), allow(dead_code))]
pub fn encode_board_open_payload(
    attempt: u64,
    config: &BoardOpenConfig,
    bindings: &BoardBindings,
) -> io::Result<Vec<u8>> {
    let open_val = BoardWalEvent::Open {
        trust: TrustDomain::KvmComputer,
        attempt,
        config: config.clone(),
        bindings: bindings.clone(),
    }
    .to_value();
    let payload = json!({
        "attempt": attempt,
        "config": open_val["config"],
        "bindings": open_val["bindings"],
    });
    let mut s = to_canonical_json(&payload)?;
    s.push('\n');
    Ok(s.into_bytes())
}

/// Encodes `&[AgentExitObs]` into the exact stdin JSON expected by `board-op finish`.
#[cfg_attr(not(test), allow(dead_code))]
pub fn encode_board_finish_payload(exits: &[AgentExitObs]) -> io::Result<Vec<u8>> {
    let items: Vec<Value> = exits
        .iter()
        .map(|e| {
            let mut m = Map::new();
            m.insert("agent".into(), Value::String(e.agent.clone()));
            m.insert("status".into(), Value::String(e.status.as_str().into()));
            if let Some(ev) = &e.evidence {
                m.insert("evidence".into(), Value::String(ev.clone()));
            }
            Value::Object(m)
        })
        .collect();
    let mut s = to_canonical_json(&Value::Array(items))?;
    s.push('\n');
    Ok(s.into_bytes())
}

fn emit_json_line(mut stdout: impl Write, val: &Value) -> io::Result<()> {
    let s = to_canonical_json(val)?;
    writeln!(stdout, "{s}")?;
    stdout.flush()
}

fn run_board_op_io(args: &[&str], stdin: impl Read, stdout: impl Write) -> io::Result<()> {
    match args {
        ["human", dir, attempt, group, member, action @ ..] => {
            let body = read_bounded_stdin(stdin, MAX_BODY_BYTES as usize)?;
            let result = human::operate(dir, attempt, group, member, action, body.as_bytes())?;
            emit_json_line(stdout, &result)
        }
        ["open", dir] => {
            let (trust, attempt, config, bindings) = parse_board_open_stdin(stdin)?;
            let wal =
                BoardWal::create_in_dir(Path::new(dir), trust, attempt, config, bindings, &[])?;
            let wal_seq = wal.next_seq();
            drop(wal);
            emit_json_line(stdout, &json!({"ok": true, "wal_seq": wal_seq}))
        }
        ["grant-opening", dir, attempt_s, group_hex] => {
            let attempt = parse_attempt(attempt_s)?;
            let group = parse_group_hex(group_hex)?;
            let mut fold = BoardFold::default();
            let mut wal = BoardWal::open_kvm_with_fold(
                Path::new(dir),
                BoardMode::KvmLive,
                attempt,
                &group,
                &mut fold,
            )?;
            let _ = wal.grant_opening_batch()?;
            let wal_seq = wal.next_seq();
            drop(wal);
            emit_json_line(stdout, &json!({"ok": true, "wal_seq": wal_seq}))
        }
        ["grant", dir, attempt_s, group_hex, member] => {
            let attempt = parse_attempt(attempt_s)?;
            let group = parse_group_hex(group_hex)?;
            if !is_valid_board_name(member) {
                return Err(invalid_data_error(format!("invalid member name: {member}")));
            }
            let mut fold = BoardFold::default();
            let mut wal = BoardWal::open_kvm_with_fold(
                Path::new(dir),
                BoardMode::KvmLive,
                attempt,
                &group,
                &mut fold,
            )?;
            let (_seq, turn) = wal.grant_member(member)?;
            let wal_seq = wal.next_seq();
            drop(wal);
            emit_json_line(
                stdout,
                &json!({"ok": true, "wal_seq": wal_seq, "turn": turn}),
            )
        }
        ["issue", dir, attempt_s, group_hex, member, n_s, agent] => {
            let attempt = parse_attempt(attempt_s)?;
            let group = parse_group_hex(group_hex)?;
            if !is_valid_board_name(member) || !is_valid_board_name(agent) {
                return Err(invalid_data_error("invalid member or agent name"));
            }
            let n = parse_turn(n_s)?;
            let mut fold = BoardFold::default();
            let mut wal = BoardWal::open_kvm_with_fold(
                Path::new(dir),
                BoardMode::KvmLive,
                attempt,
                &group,
                &mut fold,
            )?;
            let _ = wal.issue(member, n, agent)?;
            let wal_seq = wal.next_seq();
            drop(wal);
            emit_json_line(stdout, &json!({"ok": true, "wal_seq": wal_seq}))
        }
        ["finish", dir, attempt_s, group_hex, member, n_s] => {
            let attempt = parse_attempt(attempt_s)?;
            let group = parse_group_hex(group_hex)?;
            if !is_valid_board_name(member) {
                return Err(invalid_data_error(format!("invalid member name: {member}")));
            }
            let n = parse_turn(n_s)?;
            let exits = parse_board_finish_stdin(stdin)?;
            let mut fold = BoardFold::default();
            let mut wal = BoardWal::open_kvm_with_fold(
                Path::new(dir),
                BoardMode::KvmLive,
                attempt,
                &group,
                &mut fold,
            )?;
            let _ = wal.finish(member, n, exits)?;
            let wal_seq = wal.next_seq();
            drop(wal);
            emit_json_line(stdout, &json!({"ok": true, "wal_seq": wal_seq}))
        }
        ["close", dir, attempt_s, group_hex, reason_s] => {
            let attempt = parse_attempt(attempt_s)?;
            let group = parse_group_hex(group_hex)?;
            let reason = parse_close_reason(reason_s)?;
            let mut fold = BoardFold::default();
            let mut wal = BoardWal::open_kvm_with_fold(
                Path::new(dir),
                BoardMode::KvmLive,
                attempt,
                &group,
                &mut fold,
            )?;
            let (_seq, root, already_closed) = wal.close(reason)?;
            let wal_seq = wal.next_seq();
            drop(wal);
            emit_json_line(
                stdout,
                &json!({
                    "ok": true,
                    "wal_seq": wal_seq,
                    "root": encode_hex(&root),
                    "already_closed": already_closed,
                }),
            )
        }
        ["sync", dir, attempt_s, group_hex] => {
            // Unlike inspect, open_kvm_with_fold takes LOCK_EX, checks Open, repairs
            // an interrupted live tail and syncs even a complete, clean prefix.
            let wal = BoardWal::open_kvm_with_fold(
                Path::new(dir), BoardMode::KvmLive, parse_attempt(attempt_s)?,
                &parse_group_hex(group_hex)?, &mut BoardFold::default(),
            )?;
            lab_primitives::io::fsync_dir(Path::new(dir))?;
            drop(wal);
            emit_json_line(stdout, &json!({"ok": true}))
        }
        ["inspect", dir] => {
            let dir_path = Path::new(dir);
            let meta = fs::symlink_metadata(dir_path)?;
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return Err(invalid_data_error("board path is not a real directory"));
            }
            let ro_store = ReadOnlyFileWalStore::open(&dir_path.join("board.wal"))?;
            let objects = FileObjectStore::open_readonly(&dir_path.join("objects"))?;
            let wal = BoardWal::open_with_stores(ro_store, objects, None)?;
            let status = if wal.truncated_tail_bytes() > 0 {
                BoardStatus::TornTail
            } else if wal.core().is_closed() {
                BoardStatus::Closed
            } else {
                BoardStatus::LiveOpen
            };
            let closed = wal.core().is_closed();
            let had_failure = wal.core().had_failure();
            let group = wal.bindings().group.map(|g| encode_hex(&g));
            let attempt = wal.core().attempt();
            let root = if status == BoardStatus::Closed {
                wal.closed_root()?.map(|r| encode_hex(&r))
            } else {
                None
            };
            let wal_seq = wal.next_seq();
            let ready_members = wal.ready_members();
            let open = BoardWalEvent::Open {
                trust: wal.trust(), attempt, config: wal.config().clone(),
                bindings: wal.bindings().clone(),
            }.to_value();
            let stamp = wal_stamp(&wal.store().file.metadata()?);
            let mut members_map = Map::new();
            for (idx, name) in wal.spec().member_names.iter().enumerate() {
                let st = wal.core().member_state(idx);
                let run = wal.bindings().runs.get(name).cloned();
                let host = run.is_none() && wal.core().mode() == BoardMode::KvmLive
                    && wal.bindings().runs.len() + 1 == wal.core().num_members()
                    && wal.config().limits.human_slot(wal.bindings().runs.len())
                        .is_ok_and(|slot| wal.config().members[idx].agents == [slot]);
                let expected: Map<String, Value> = wal.config().members[idx].agents.iter()
                    .map(|a| (a.name.clone(), json!(a.max_requests.min(st.completed_turns))))
                    .collect();
                members_map.insert(
                    name.clone(),
                    json!({
                        "active_turn": st.active_turn,
                        "granted_turn": st.completed_turns,
                        "expected": expected,
                        "issued_mask": st.issued_mask as u64,
                        "retired": st.retired,
                        "host": host,
                        "pending": host && (st.active_turn > 0 && st.issued_mask == 0
                            || wal.read_progress(idx).fetched < wal.core().visible_count(idx, u64::MAX)),
                        "run": run,
                    }),
                );
            }
            drop(wal);
            emit_json_line(
                stdout,
                &json!({
                    "ok": true,
                    "status": status.as_str(),
                    "closed": closed,
                    "had_failure": had_failure,
                    "group": group,
                    "attempt": attempt,
                    "root": root,
                    "wal_seq": wal_seq,
                    "ready_members": ready_members,
                    "config": open["config"],
                    "wal_stamp": stamp,
                    "members": Value::Object(members_map),
                }),
            )
        }
        ["verify", dir, rest @ ..] => {
            let expected_root = match rest {
                [] => None,
                ["--root", hex] => Some(
                    decode_hex_32(hex)
                        .ok_or_else(|| invalid_data_error("invalid --root 64-hex digest"))?,
                ),
                _ => return Err(io_error("usage: board-op verify <dir> [--root <64-hex>]")),
            };
            let s = verify_board_dir(Path::new(dir), expected_root.as_ref())?;
            emit_json_line(
                stdout,
                &json!({
                    "ok": s.ok,
                    "status": s.status.as_str(),
                    "trust": s.trust.as_str(),
                    "mode": board_mode_str(s.mode),
                    "attempt": s.attempt,
                    "events": s.events,
                    "publications": s.publications,
                    "closed": s.closed,
                    "close_reason": s.close_reason.map(close_reason_str),
                    "had_failure": s.had_failure,
                    "wal_bytes": s.wal_bytes,
                    "truncated_tail_bytes": s.truncated_tail_bytes,
                    "last_hash": encode_hex(&s.last_hash),
                    "members": s.members,
                    "ready_members": s.ready_members,
                    "root": s.root.map(|r| encode_hex(&r)),
                }),
            )
        }
        _ => Err(io_error(
            "usage: lab-host board-op open|grant-opening|grant|issue|finish|close|inspect|sync|verify|human ...",
        )),
    }
}

/// Entrypoint for `lab-host board-op ...` (intended to run as `boards:boards`, NEVER root).
pub fn run_board_op(args: &[&str]) -> io::Result<()> {
    run_board_op_io(args, io::stdin().lock(), io::stdout().lock())
}

#[cfg_attr(not(test), allow(dead_code))]
fn exec_board_op_with_bin(
    bin: &Path,
    args: &[&str],
    stdin_bytes: Option<&[u8]>,
) -> io::Result<Value> {
    let mut cmd = Command::new(bin);
    cmd.arg("board-op")
        .args(args)
        .env_clear()
        .stdin(if stdin_bytes.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: `geteuid` is always safe. Drop privileges when running as root so root NEVER
        // parses guest-influenced WAL/CAS bytes.
        if unsafe { libc::geteuid() } == 0 {
            let uid = crate::lab::lookup_uid("boards")?;
            let gid = crate::lab::lookup_gid("boards")?;
            // SAFETY: `setgroups`, `setgid`, and `setuid` are async-signal-safe POSIX calls.
            unsafe {
                cmd.pre_exec(move || {
                    if libc::setgroups(0 as _, std::ptr::null()) != 0 {
                        return Err(io::Error::last_os_error());
                    }
                    if libc::setgid(gid) != 0 {
                        return Err(io::Error::last_os_error());
                    }
                    if libc::setuid(uid) != 0 {
                        return Err(io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
        }
    }

    let mut child = cmd.spawn()?;
    let writer = if let Some(bytes) = stdin_bytes {
        let mut child_in = child
            .stdin
            .take()
            .ok_or_else(|| io_error("missing board-op stdin"))?;
        let owned = bytes.to_vec();
        Some(thread::spawn(move || -> io::Result<()> {
            child_in.write_all(&owned)?;
            child_in.flush()
        }))
    } else {
        None
    };

    let output = child.wait_with_output()?;
    if let Some(handle) = writer {
        match handle.join() {
            Ok(Ok(())) => {}
            Ok(Err(e)) if e.kind() == io::ErrorKind::BrokenPipe => {}
            Ok(Err(e)) => return Err(e),
            Err(_) => return Err(io_error("board-op stdin writer thread panicked")),
        }
    }

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let op = args.first().copied().unwrap_or("");
        let why = format!("board-op {op} failed ({}): {}", output.status, stderr.trim());
        return Err(if output.status.code() == Some(65) {
            invalid_data_error(why)
        } else {
            io_error(why)
        });
    }
    let stdout = std::str::from_utf8(&output.stdout)
        .map_err(|e| io_error(format!("board-op stdout not UTF-8: {e}")))?;
    // A broken helper reply is not proof of corrupt storage.
    parse_strict_json(stdout.trim()).map_err(|e| io_error(format!("bad board-op response: {e}")))
}

/// Runs a `board-op` subcommand via the current `lab-host` executable, dropping root privileges
/// to `boards:boards` on Linux so root never parses guest-influenced WAL/CAS files.
///
/// Under `#[cfg(test)]` (where `current_exe()` is the `libtest` harness binary rather than
/// `lab-host`), executes `run_board_op_io` directly in-process so macOS/Linux unit & machine
/// tests work identically without `setuid`.
#[cfg_attr(not(test), allow(dead_code))]
pub fn exec_board_op(args: &[&str], stdin_bytes: Option<&[u8]>) -> io::Result<Value> {
    #[cfg(not(test))]
    {
        let exe = env::current_exe()?;
        exec_board_op_with_bin(&exe, args, stdin_bytes)
    }
    #[cfg(test)]
    {
        let mut out = Vec::new();
        run_board_op_io(args, stdin_bytes.unwrap_or(b""), &mut out)?;
        let stdout = std::str::from_utf8(&out)
            .map_err(|e| invalid_data_error(format!("board-op stdout not UTF-8: {e}")))?;
        parse_strict_json(stdout.trim())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lab_engine::engine::FileWalStore;
    use lab_primitives::{
        board::{
            derived_post_key, AgentSlotConfig, BoardLimits, BoardWireRequest, ChannelConfig,
            MemberConfig,
        },
        hash::sha256,
    };
    use std::{
        collections::BTreeMap,
        os::unix::fs::PermissionsExt,
        sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    };

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = env::temp_dir().join(format!(
                "lab-host-board-{label}-{}-{seq}",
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

    fn two_member_config() -> BoardOpenConfig {
        BoardOpenConfig {
            mode: BoardMode::KvmLive,
            channels: vec![
                ChannelConfig {
                    name: "alpha_out".into(),
                    from: "alpha".into(),
                    to: vec!["beta".into()],
                    wake: vec!["beta".into()],
                    allow: None,
                },
                ChannelConfig {
                    name: "beta_out".into(),
                    from: "beta".into(),
                    to: vec!["alpha".into()],
                    wake: vec!["alpha".into()],
                    allow: None,
                },
            ],
            members: vec![
                MemberConfig {
                    name: "alpha".into(),
                    agents: vec![AgentSlotConfig {
                        name: "a".into(),
                        max_requests: 3,
                    }],
                },
                MemberConfig {
                    name: "beta".into(),
                    agents: vec![AgentSlotConfig {
                        name: "a".into(),
                        max_requests: 3,
                    }],
                },
            ],
            limits: BoardLimits::default(),
            replay: None,
        }
    }

    fn sample_bindings(group: [u8; 32]) -> BoardBindings {
        BoardBindings {
            group: Some(group),
            runs: BTreeMap::from([
                ("alpha".into(), "r0001".into()),
                ("beta".into(), "r0002".into()),
            ]),
        }
    }

    fn exchange_over_pair(
        cfg: &BoardServeConfig,
        fold: &Mutex<BoardFold>,
        header: &[u8],
        body: &[u8],
    ) -> (Value, Vec<u8>) {
        let (mut client, server) = UnixStream::pair().unwrap();
        let hdr = header.to_vec();
        let bod = body.to_vec();
        let t = thread::spawn(move || {
            client.write_all(&hdr).unwrap();
            if !bod.is_empty() {
                client.write_all(&bod).unwrap();
            }
            client.flush().unwrap();
            let mut reader = BufReader::new(client);
            let mut reply_line = Vec::new();
            reader.read_until(b'\n', &mut reply_line).unwrap();
            let reply_str = std::str::from_utf8(&reply_line).unwrap().trim();
            let reply_val = parse_strict_json(reply_str).unwrap();
            let reply_bytes = reply_val["bytes"].as_u64().unwrap();
            let mut reply_body = Vec::new();
            if reply_bytes > 0 {
                reader
                    .take(reply_bytes)
                    .read_to_end(&mut reply_body)
                    .unwrap();
            }
            (reply_val, reply_body)
        });
        handle_board_connection(&server, cfg, fold).unwrap();
        t.join().unwrap()
    }

    struct CountingStream {
        input: io::Cursor<Vec<u8>>,
        bytes_read: Arc<AtomicUsize>,
        output: Vec<u8>,
    }

    impl Read for CountingStream {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let n = self.input.read(buf)?;
            self.bytes_read.fetch_add(n, Ordering::SeqCst);
            Ok(n)
        }
    }

    impl Write for CountingStream {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.output.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn human_room(dir: &Path, max_calls: u64) {
        let mut cfg = two_member_config();
        if max_calls != u64::MAX {
            cfg.limits.max_posts_per_member = 16;
        } else {
            cfg.members[0].agents[0].max_requests = rules::board::MAX_BOARD_REQUESTS_PER_MEMBER;
        }
        cfg.limits.max_calls_per_member = max_calls;
        cfg.members.push(MemberConfig {
            name: "roone".into(),
            agents: vec![cfg.limits.human_slot(2).unwrap()],
        });
        for (name, from, to, wake) in [
            ("reply", "alpha", vec!["roone"], vec!["roone"]),
            ("reply_beta", "beta", vec!["roone"], vec!["roone"]),
            ("roone", "roone", vec!["alpha", "beta"], vec!["alpha", "beta"]),
            ("at_alpha", "roone", vec!["alpha", "beta"], vec!["alpha"]),
            ("dm_beta", "roone", vec!["beta"], vec!["beta"]),
        ] {
            cfg.channels.push(ChannelConfig {
                name: name.into(), from: from.into(),
                to: to.into_iter().map(str::to_owned).collect(),
                wake: wake.into_iter().map(str::to_owned).collect(), allow: None,
            });
        }
        let mut wal = BoardWal::create_in_dir(
            dir, TrustDomain::KvmComputer, 1, cfg, sample_bindings([7; 32]), &[],
        ).unwrap();
        wal.grant_opening_batch().unwrap();
        for m in ["alpha", "beta"] {
            wal.issue(m, 1, "a").unwrap();
        }
        drop(wal);
        client(dir, &["refresh"], b"").unwrap();
    }

    fn client(dir: &Path, args: &[&str], body: &[u8]) -> io::Result<Value> {
        human::operate(dir.to_str().unwrap(), "1", &"07".repeat(32), "roone", args, body)
    }

    fn live(dir: &Path) -> BoardWal<FileWalStore, FileObjectStore> {
        BoardWal::open_kvm_with_fold(dir, BoardMode::KvmLive, 1, &[7; 32], &mut BoardFold::default()).unwrap()
    }

    fn finish_vm(wal: &mut BoardWal<FileWalStore, FileObjectStore>, m: &str, turn: u64) {
        wal.finish(m, turn, vec![AgentExitObs {
            agent: "a".into(), status: AgentExitStatus::Ok, evidence: None,
        }]).unwrap();
    }

    #[test]
    fn human_routes_and_quiescence() {
        let t = TempDir::new("routes");
        let dir = &t.0.join("room");
        human_room(dir, 80);
        let say = |channel, key, gate| client(dir, &["say", channel, key, gate], b"text");
        let before = live(dir).next_seq();
        let wrong = say("alpha_out", "1", "live").unwrap_err();
        assert!(wrong.to_string().contains("not yours"), "human channel check bypassed");
        assert!(say("roone", "1", "blocked").is_err(), "cancel fence bypassed");
        assert!(human::operate(dir.to_str().unwrap(), "1", &"07".repeat(32), "alpha",
            &["say", "alpha_out", "1", "live"], b"x").is_err(), "VM impersonated via host");
        assert_eq!(live(dir).next_seq(), before);
        for (key, ch) in [("1","roone"), ("2","at_alpha"), ("3","dm_beta")] {
            assert_eq!(say(ch, key, "live").unwrap()["retry"], false);
        }
        assert_eq!(say("roone", "1", "live").unwrap()["retry"], true);
        assert!(say("dm_beta", "1", "live").is_err(), "retry changed channel");
        assert!(client(dir, &["say","roone","1","live"], b"other").is_err());
        let mut wal = live(dir);
        assert_eq!(wal.next_seq(), before + 3);
        for (i, to, wake) in [(0,3,3), (1,3,1), (2,2,2)] {
            let p = wal.core().get_pub(i);
            assert_eq!((p.from, p.to_mask, p.wake_mask), (2,to,wake));
        }
        for m in ["alpha", "beta"] { finish_vm(&mut wal, m, 1); }
        drop(wal);
        say("at_alpha","4","live").unwrap(); // Ready, not active.
        let mut wal = live(dir);
        for m in ["alpha", "beta"] {
            wal.grant_member(m).unwrap();
            wal.issue(m, 2, "a").unwrap();
            finish_vm(&mut wal, m, 2);
        }
        drop(wal);
        let before = live(dir).next_seq();
        assert!(say("roone","5","live").is_err(), "human revived quiescent VMs");
        assert_eq!(live(dir).next_seq(), before);
        client(dir, &["settle"], b"").unwrap();
        let (_, root, _) = live(dir).close(CloseReason::Normal).unwrap();
        assert_eq!(say("roone","1","blocked").unwrap()["retry"], true);
        assert!(say("roone","5","live").is_err());
        assert!(verify_board_dir(dir, Some(&root)).unwrap().ok);
    }

    #[test]
    fn human_only_wakes_with_future_turn() {
        let t = TempDir::new("targets");
        let dir = &t.0.join("room");
        human_room(dir, 80);
        for n in 1..=2 {
            client(dir, &["say","dm_beta",&n.to_string(),"live"], b"hi").unwrap();
            let mut wal = live(dir);
            finish_vm(&mut wal, "beta", n);
            wal.grant_member("beta").unwrap();
            wal.issue("beta", n+1, "a").unwrap();
        }
        assert!(client(dir, &["say","dm_beta","3","live"], b"hi").is_err(),
            "accepted exhausted target despite only unrelated VM work");
        client(dir, &["say","at_alpha","3","live"], b"hi").unwrap();
    }

    #[test]
    fn wake_and_replay_beyond_legacy_credits() {
        let t = TempDir::new("wake");
        let dir = &t.0.join("room");
        human_room(dir, u64::MAX);
        let mut wal = live(dir);
        for n in 1..=105 {
            let hdr = BoardWireRequest::Post {
                channel: "reply".into(), key: n, turn: n, bytes: 1,
            }.encode_header_line().unwrap();
            assert!(wal.handle_wire_frame("alpha", &hdr, b"x").unwrap().committed);
            human::drive(&mut wal, 2, false).unwrap();
            assert_eq!(wal.read_progress(2).fetched, n);
            human::say(&mut wal, 2, "at_alpha", n, b"again", true).unwrap();
            finish_vm(&mut wal, "alpha", n);
            if n == 100 {
                drop(wal);
                wal = live(dir);
                assert_eq!(human::say(&mut wal, 2, "at_alpha", n, b"again", true).unwrap()["retry"], true);
            }
            wal.grant_member("alpha").unwrap();
            wal.issue("alpha", n+1, "a").unwrap();
        }
        assert_eq!(wal.core().member_state(2).calls_used, 315);
        assert_eq!(wal.core().member_state(0).active_turn, 106);
        finish_vm(&mut wal, "alpha", 106);
        finish_vm(&mut wal, "beta", 1);
        human::drive(&mut wal, 2, true).unwrap();
        wal.close(CloseReason::Normal).unwrap();
        drop(wal);
        let verified = verify_board_dir(dir, None).unwrap();
        assert_eq!(verified.publications, 210);
        assert!(verified.closed && !verified.had_failure);
    }

    #[test]
    fn human_exact_budget_at_maximum_refresh_frequency() {
        let mut limits = BoardLimits { max_posts_per_member:16, max_calls_per_member:256, max_body_bytes:65536 };
        assert_eq!(limits.human_slot(6).unwrap().max_requests, 97);
        assert!(limits.human_slot(7).is_ok());
        limits.max_calls_per_member = 79;
        assert!(limits.human_slot(2).is_err());
        let t = TempDir::new("budget");
        let dir = &t.0.join("room");
        human_room(dir, 80);
        let mut wal = live(dir);
        for key in 1..=16 {
            for (m, channel) in [("alpha", "reply"), ("beta", "reply_beta")] {
                let hdr = BoardWireRequest::Post {
                    channel: channel.into(), key, turn: 1, bytes: 1,
                }.encode_header_line().unwrap();
                wal.handle_wire_frame(m, &hdr, &[key as u8]).unwrap();
                human::drive(&mut wal, 2, false).unwrap();
            }
            human::say(&mut wal, 2, "roone", key, b"hi", true).unwrap();
            assert_eq!(human::say(&mut wal, 2, "roone", key, b"hi", true).unwrap()["retry"], true);
        }
        assert_eq!(wal.core().member_state(2).calls_used, 80);
        assert_eq!(wal.core().member_state(2).active_turn, 33);
        assert_eq!(wal.read_progress(2).fetched, 32);
        assert!(human::say(&mut wal, 2, "roone", 17, b"hi", true).is_err());
        drop(wal);
        assert_eq!(live(dir).read_progress(2).fetched, 32);
    }

    #[test]
    fn human_offline_crash_at_every_refresh_append() {
        let t = TempDir::new("refresh");
        let dir = &t.0.join("room");
        human_room(dir, 80);
        let mut wal = live(dir);
        for (key, ch) in [(1,"alpha_out"), (2,"reply"), (3,"reply")] {
            let hdr = BoardWireRequest::Post {
                channel: ch.into(), key, turn: 1, bytes: 1,
            }.encode_header_line().unwrap();
            wal.handle_wire_frame("alpha", &hdr, &[key as u8]).unwrap();
        }
        let start = wal.wal_len() as usize;
        drop(wal);
        assert_eq!(client(dir, &["feed","0"], b"").unwrap()["messages"], json!([]));
        client(dir, &["refresh"], b"").unwrap();
        let path = dir.join("board.wal");
        let full = fs::read(&path).unwrap();
        let mut end = start;
        // Finish, Grant, Issue, Read, Get, Get. Reopen after every possible
        // prefix plus a torn record. Recovery must be byte-for-byte identical.
        for _ in 0..6 {
            fs::write(&path, &full[..end+5]).unwrap();
            client(dir, &["refresh"], b"").unwrap();
            assert!(fs::read(&path).unwrap() == full, "refresh lost or repeated a call");
            end += full[end..].iter().position(|&b| b == b'\n').unwrap() + 1;
        }
        assert_eq!(end, full.len());
        let feed = client(dir, &["feed","0"], b"").unwrap();
        assert_eq!(feed["messages"].as_array().unwrap().len(), 2, "hidden publication leaked");
        assert_eq!(client(dir, &["feed","1"], b"").unwrap()["messages"][0]["hex"], "03",
            "private publication entered the feed");
        client(dir, &["say","roone","1","live"], b"ack").unwrap();
        let wal = live(dir);
        assert_eq!(wal.core().member_state(2).active_turn, 2);
        assert!(wal.core().get_pub(3).causal_cut >= wal.core().get_pub(2).wal_pos);
    }

    #[test]
    fn board_serve_config_validates_env_fields() {
        let g = "a".repeat(64);
        let good = BTreeMap::from([
            ("BOARD_DIR", "/srv/lab/boards/0123456789abcdef"),
            ("BOARD_MEMBER", "alpha_1"),
            ("BOARD_ATTEMPT", "2"),
            ("BOARD_GROUP", g.as_str()),
            ("BOARD_MODE", "live"),
        ]);
        let cfg = BoardServeConfig::from_lookup(|k| good.get(k).map(|s| (*s).to_owned())).unwrap();
        assert_eq!(cfg.dir, PathBuf::from("/srv/lab/boards/0123456789abcdef"));
        assert_eq!(cfg.member, "alpha_1");
        assert_eq!(cfg.attempt, 2);
        assert_eq!(cfg.group, [0xaa; 32]);
        assert_eq!(cfg.mode, BoardMode::KvmLive);

        // Reject local mode, attempt=0, bad group, bad member, missing env.
        for (bad_k, bad_v) in [
            ("BOARD_MODE", "local"),
            ("BOARD_MODE", "bogus"),
            ("BOARD_ATTEMPT", "0"),
            ("BOARD_ATTEMPT", "abc"),
            ("BOARD_GROUP", "deadbeef"),
            ("BOARD_MEMBER", "BadUpper"),
            ("BOARD_DIR", ""),
        ] {
            let mut m = good.clone();
            m.insert(bad_k, bad_v);
            assert!(
                BoardServeConfig::from_lookup(|k| m.get(k).map(|s| (*s).to_owned())).is_err(),
                "expected rejection for {bad_k}={bad_v}"
            );
        }
    }

    #[test]
    fn board_serve_round_trip_read_get_post_and_warm_fold() {
        let tmp = TempDir::new("serve-rt");
        let dir = tmp.0.join("board");
        let group = [0x11; 32];
        let group_hex = encode_hex(&group);
        let dir_s = dir.to_str().unwrap();

        let open_payload =
            encode_board_open_payload(1, &two_member_config(), &sample_bindings(group)).unwrap();
        assert_eq!(
            exec_board_op(&["open", dir_s], Some(&open_payload)).unwrap()["wal_seq"],
            1
        );
        exec_board_op(&["grant-opening", dir_s, "1", &group_hex], None).unwrap();
        exec_board_op(&["issue", dir_s, "1", &group_hex, "alpha", "1", "a"], None).unwrap();
        exec_board_op(&["issue", dir_s, "1", &group_hex, "beta", "1", "a"], None).unwrap();

        let alpha_cfg = BoardServeConfig {
            dir: dir.clone(),
            member: "alpha".into(),
            attempt: 1,
            group,
            mode: BoardMode::KvmLive,
        };
        let beta_cfg = BoardServeConfig {
            member: "beta".into(),
            ..alpha_cfg.clone()
        };
        let alpha_fold = Mutex::new(BoardFold::default());
        let beta_fold = Mutex::new(BoardFold::default());

        // 1. alpha reads turn 1 (empty entries, writable channel alpha_out).
        let read_hdr = BoardWireRequest::Read { after: 0 }
            .encode_header_line()
            .unwrap();
        let (r1, b1) = exchange_over_pair(&alpha_cfg, &alpha_fold, &read_hdr, b"");
        assert_eq!(r1["ok"], true);
        assert_eq!(r1["turn"], 1);
        assert_eq!(r1["write"], json!(["alpha_out"]));
        assert_eq!(r1["entries"], json!([]));
        assert!(b1.is_empty());

        // 2. alpha posts binary bytes on alpha_out and retries idempotently.
        let payload = b"hello\x00world\n\xffbinary";
        let key = derived_post_key("alpha_out", payload);
        let post_hdr = BoardWireRequest::Post {
            channel: "alpha_out".into(),
            key,
            turn: 1,
            bytes: payload.len() as u64,
        }
        .encode_header_line()
        .unwrap();
        let (p1, _) = exchange_over_pair(&alpha_cfg, &alpha_fold, &post_hdr, payload);
        assert_eq!(p1["ok"], true);
        assert_eq!(p1["key"], key);
        let (p2, _) = exchange_over_pair(&alpha_cfg, &alpha_fold, &post_hdr, payload);
        assert_eq!(p2["ok"], true);
        assert_eq!(p2["key"], key);

        // 3. beta in turn 1 still sees empty snapshot (fixed at opening grant cut!).
        let (br1, _) = exchange_over_pair(&beta_cfg, &beta_fold, &read_hdr, b"");
        assert_eq!(br1["ok"], true);
        assert_eq!(br1["entries"], json!([]));

        // 4. Finish turn 1 for both, grant & issue turn 2 for beta -> beta sees & fetches exact bytes!
        let ok_exit = encode_board_finish_payload(&[AgentExitObs {
            agent: "a".into(),
            status: AgentExitStatus::Ok,
            evidence: None,
        }])
        .unwrap();
        exec_board_op(
            &["finish", dir_s, "1", &group_hex, "alpha", "1"],
            Some(&ok_exit),
        )
        .unwrap();
        exec_board_op(
            &["finish", dir_s, "1", &group_hex, "beta", "1"],
            Some(&ok_exit),
        )
        .unwrap();
        let grant2 = exec_board_op(&["grant", dir_s, "1", &group_hex, "beta"], None).unwrap();
        assert_eq!(grant2["turn"], 2);
        exec_board_op(&["issue", dir_s, "1", &group_hex, "beta", "2", "a"], None).unwrap();

        let (br2, _) = exchange_over_pair(&beta_cfg, &beta_fold, &read_hdr, b"");
        assert_eq!(br2["ok"], true);
        assert_eq!(br2["turn"], 2);
        assert_eq!(br2["entries"].as_array().unwrap().len(), 1);
        assert_eq!(br2["entries"][0]["i"], 1);
        assert_eq!(br2["entries"][0]["from"], "alpha");
        assert_eq!(br2["entries"][0]["channel"], "alpha_out");
        assert_eq!(br2["entries"][0]["bytes"], payload.len() as u64);
        assert_eq!(br2["entries"][0]["sha256"], encode_hex(&sha256(payload)));

        let get_hdr = BoardWireRequest::Get { i: 1 }.encode_header_line().unwrap();
        let (bg, bg_body) = exchange_over_pair(&beta_cfg, &beta_fold, &get_hdr, b"");
        assert_eq!(bg["ok"], true);
        assert_eq!(bg["bytes"], payload.len() as u64);
        assert_eq!(bg_body, payload);

        let summary = verify_board_dir(&dir, None).unwrap();
        assert!(summary.ok);
        assert_eq!(summary.publications, 1);
    }

    #[test]
    fn board_serve_rejects_spoofed_from_oversize_body_and_bad_json_without_reading_body() {
        let tmp = TempDir::new("serve-bounds");
        let dir = tmp.0.join("board");
        let group = [0x22; 32];
        let group_hex = encode_hex(&group);
        let dir_s = dir.to_str().unwrap();

        let open_payload =
            encode_board_open_payload(1, &two_member_config(), &sample_bindings(group)).unwrap();
        exec_board_op(&["open", dir_s], Some(&open_payload)).unwrap();
        exec_board_op(&["grant-opening", dir_s, "1", &group_hex], None).unwrap();
        exec_board_op(&["issue", dir_s, "1", &group_hex, "alpha", "1", "a"], None).unwrap();

        let cfg = BoardServeConfig {
            dir: dir.clone(),
            member: "alpha".into(),
            attempt: 1,
            group,
            mode: BoardMode::KvmLive,
        };
        let fold = Mutex::new(BoardFold::default());

        // 1. Spoofed `from` with 64 KiB body queued right behind header: must NOT read body!
        let spoof_hdr =
            b"{\"v\":1,\"op\":\"post\",\"from\":\"beta\",\"bytes\":65536,\"channel\":\"alpha_out\",\"key\":1,\"turn\":1}\n";
        let mut spoof_wire = spoof_hdr.to_vec();
        spoof_wire.extend_from_slice(&vec![b'X'; 65_536]);
        let read_count = Arc::new(AtomicUsize::new(0));
        let mut cs = CountingStream {
            input: io::Cursor::new(spoof_wire),
            bytes_read: Arc::clone(&read_count),
            output: Vec::new(),
        };
        handle_board_stream_with_hook(&mut cs, &cfg, &fold, || {}).unwrap();
        assert!(
            read_count.load(Ordering::SeqCst) == spoof_hdr.len(),
            "spoofed `from` must never read body (read {} bytes)",
            read_count.load(Ordering::SeqCst)
        );
        let reply = parse_strict_json(std::str::from_utf8(&cs.output).unwrap().trim()).unwrap();
        assert_eq!(reply["ok"], false);
        assert_eq!(reply["error"], "invalid");

        // 2. Oversize body (`bytes: 1_000_000`) with 256 KiB queued behind header: NEVER reads >64 KiB!
        let big_hdr =
            b"{\"v\":1,\"op\":\"post\",\"bytes\":1000000,\"channel\":\"alpha_out\",\"key\":2,\"turn\":1}\n";
        let mut big_wire = big_hdr.to_vec();
        big_wire.extend_from_slice(&vec![b'Z'; 256 * 1024]);
        let read_count2 = Arc::new(AtomicUsize::new(0));
        let mut cs2 = CountingStream {
            input: io::Cursor::new(big_wire),
            bytes_read: Arc::clone(&read_count2),
            output: Vec::new(),
        };
        handle_board_stream_with_hook(&mut cs2, &cfg, &fold, || {}).unwrap();
        assert!(
            read_count2.load(Ordering::SeqCst) == big_hdr.len(),
            "oversize body must never be read (read {} bytes)",
            read_count2.load(Ordering::SeqCst)
        );
        let reply2 = parse_strict_json(std::str::from_utf8(&cs2.output).unwrap().trim()).unwrap();
        assert_eq!(reply2["ok"], false);
        assert_eq!(reply2["error"], "too_large");

        // 3. Oversize header (`> 1024 B` without newline) never reads beyond 1024 B.
        let huge_hdr = vec![b'a'; 4096];
        let read_count3 = Arc::new(AtomicUsize::new(0));
        let mut cs3 = CountingStream {
            input: io::Cursor::new(huge_hdr),
            bytes_read: Arc::clone(&read_count3),
            output: Vec::new(),
        };
        handle_board_stream_with_hook(&mut cs3, &cfg, &fold, || {}).unwrap();
        assert_eq!(read_count3.load(Ordering::SeqCst), MAX_BOARD_HEADER_BYTES);
        let reply3 = parse_strict_json(std::str::from_utf8(&cs3.output).unwrap().trim()).unwrap();
        assert_eq!(reply3["ok"], false);
        assert_eq!(reply3["error"], "invalid");

        // 4. Duplicate key / bad JSON over UnixStream::pair returns invalid cleanly.
        let (dup_reply, _) = exchange_over_pair(
            &cfg,
            &fold,
            b"{\"v\":1,\"op\":\"read\",\"bytes\":0,\"after\":0,\"after\":1}\n",
            b"",
        );
        assert_eq!(dup_reply["ok"], false);
        assert_eq!(dup_reply["error"], "invalid");

        assert!(verify_board_dir(&dir, None).unwrap().ok);
    }

    #[test]
    fn fragmented_header_cannot_consume_queued_body() {
        let mut input = io::Cursor::new(b"bad json\nbody".to_vec());
        let mut fragmented = (&b"{"[..]).chain(&mut input);
        assert!(matches!(read_wire_request(&mut fragmented), WireReadOutcome::Frame { .. }));
        assert_eq!(input.position(), 9);
        let mut truncated = io::Cursor::new(vec![b'x'; MAX_BOARD_HEADER_BYTES + 5]);
        read_wire_request((&b"{"[..]).chain(&mut truncated));
        assert_eq!(truncated.position() as usize, MAX_BOARD_HEADER_BYTES - 1);
    }

    #[test]
    fn board_serve_truncated_eof_records_disconnected_malformed() {
        let tmp = TempDir::new("serve-eof");
        let dir = tmp.0.join("board");
        let group = [0x33; 32];
        let group_hex = encode_hex(&group);
        let dir_s = dir.to_str().unwrap();

        let open_payload =
            encode_board_open_payload(1, &two_member_config(), &sample_bindings(group)).unwrap();
        exec_board_op(&["open", dir_s], Some(&open_payload)).unwrap();
        exec_board_op(&["grant-opening", dir_s, "1", &group_hex], None).unwrap();
        exec_board_op(&["issue", dir_s, "1", &group_hex, "alpha", "1", "a"], None).unwrap();

        let cfg = BoardServeConfig {
            dir: dir.clone(),
            member: "alpha".into(),
            attempt: 1,
            group,
            mode: BoardMode::KvmLive,
        };
        let fold = Mutex::new(BoardFold::default());
        let seq_before = exec_board_op(&["inspect", dir_s], None).unwrap()["wal_seq"]
            .as_u64()
            .unwrap();

        // 1. Truncated header before `\n` + EOF.
        let (mut c1, s1) = UnixStream::pair().unwrap();
        c1.write_all(b"{\"v\":1,\"op\":\"po").unwrap();
        drop(c1);
        handle_board_connection(&s1, &cfg, &fold).unwrap();

        // 2. Valid post header declaring 50 bytes, but client sends 10 bytes then EOF.
        let (mut c2, s2) = UnixStream::pair().unwrap();
        let hdr = BoardWireRequest::Post {
            channel: "alpha_out".into(),
            key: 99,
            turn: 1,
            bytes: 50,
        }
        .encode_header_line()
        .unwrap();
        c2.write_all(&hdr).unwrap();
        c2.write_all(b"0123456789").unwrap();
        c2.shutdown(std::net::Shutdown::Write).unwrap();
        handle_board_connection(&s2, &cfg, &fold).unwrap();
        drop(s2);
        assert_eq!(c2.read(&mut [0]).unwrap(), 0, "truncated frame received a reply");

        // 3. Immediate 0-byte EOF.
        let (c3, s3) = UnixStream::pair().unwrap();
        drop(c3);
        handle_board_connection(&s3, &cfg, &fold).unwrap();

        let seq_after = exec_board_op(&["inspect", dir_s], None).unwrap()["wal_seq"]
            .as_u64()
            .unwrap();
        assert_eq!(seq_after, seq_before + 3);

        // WAL lines record `reply: null` and `result: {"error":"invalid","kind":"refused"}`,
        // and full offline verification succeeds cleanly (including the 10-byte partial body CAS).
        let wal_txt = fs::read_to_string(dir.join("board.wal")).unwrap();
        assert_eq!(wal_txt.matches("\"reply\":null").count(), 3, "truncated frame received a reply");
        let v = verify_board_dir(&dir, None).unwrap();
        assert!(v.ok);
        assert_eq!(v.publications, 0);
    }

    #[test]
    fn board_serve_refuses_wrong_attempt_and_group_without_touching_objects() {
        let tmp = TempDir::new("serve-mismatch");
        let dir = tmp.0.join("board");
        let group = [0x44; 32];
        let open_payload =
            encode_board_open_payload(5, &two_member_config(), &sample_bindings(group)).unwrap();
        exec_board_op(&["open", dir.to_str().unwrap()], Some(&open_payload)).unwrap();

        // Append torn tail and remove `objects/` completely so any premature touch fails loudly.
        let wal_path = dir.join("board.wal");
        let mut raw = fs::read(&wal_path).unwrap();
        raw.extend_from_slice(b"{\"torn\":1");
        fs::write(&wal_path, &raw).unwrap();
        fs::remove_dir_all(dir.join("objects")).unwrap();

        let read_hdr = BoardWireRequest::Read { after: 0 }
            .encode_header_line()
            .unwrap();

        for (label, bad_cfg, want_err) in [
            (
                "wrong attempt",
                BoardServeConfig {
                    dir: dir.clone(),
                    member: "alpha".into(),
                    attempt: 6,
                    group,
                    mode: BoardMode::KvmLive,
                },
                "attempt_mismatch",
            ),
            (
                "wrong group",
                BoardServeConfig {
                    dir: dir.clone(),
                    member: "alpha".into(),
                    attempt: 5,
                    group: [0x55; 32],
                    mode: BoardMode::KvmLive,
                },
                "group_mismatch",
            ),
        ] {
            let fold = Mutex::new(BoardFold::default());
            let (mut client, server) = UnixStream::pair().unwrap();
            let hdr = read_hdr.clone();
            let t = thread::spawn(move || {
                client.write_all(&hdr).unwrap();
                client.flush().unwrap();
                let mut line = String::new();
                BufReader::new(client).read_line(&mut line).unwrap();
                parse_strict_json(line.trim()).unwrap()
            });
            let err = handle_board_connection(&server, &bad_cfg, &fold)
                .expect_err("wrong attempt/group must fail closed");
            let wire_reply = t.join().unwrap();
            assert!(
                err.to_string().contains(want_err),
                "{label}: expected {want_err}, got {err}"
            );
            assert_eq!(wire_reply["ok"], false);
            assert_eq!(wire_reply["error"], "unavailable");
            assert!(!dir.join("objects").exists(), "{label}: touched objects/");
            assert_eq!(fs::read(&wal_path).unwrap(), raw, "{label}: mutated WAL");
        }
    }

    #[test]
    fn board_serve_maps_pre_open_closed_and_retired_to_unavailable_without_wal_append() {
        let tmp = TempDir::new("serve-unavail");
        let group = [0x66; 32];
        let group_hex = encode_hex(&group);
        let read_hdr = BoardWireRequest::Read { after: 0 }
            .encode_header_line()
            .unwrap();

        // 1. Pre-Open (empty directory, no board.wal): returns unavailable, creates nothing.
        let pre_dir = tmp.0.join("pre-open");
        fs::create_dir_all(&pre_dir).unwrap();
        let pre_cfg = BoardServeConfig {
            dir: pre_dir.clone(),
            member: "alpha".into(),
            attempt: 1,
            group,
            mode: BoardMode::KvmLive,
        };
        let pre_fold = Mutex::new(BoardFold::default());
        let (r_pre, _) = exchange_over_pair(&pre_cfg, &pre_fold, &read_hdr, b"");
        assert_eq!(r_pre["ok"], false);
        assert_eq!(r_pre["error"], "unavailable");
        assert!(!pre_dir.join("board.wal").exists());
        assert!(!pre_dir.join("objects").exists());

        // 2. Retired member (`finish` with Failed): returns unavailable without WAL append!
        let dir = tmp.0.join("board");
        let dir_s = dir.to_str().unwrap();
        let open_payload =
            encode_board_open_payload(1, &two_member_config(), &sample_bindings(group)).unwrap();
        exec_board_op(&["open", dir_s], Some(&open_payload)).unwrap();
        exec_board_op(&["grant-opening", dir_s, "1", &group_hex], None).unwrap();
        exec_board_op(&["issue", dir_s, "1", &group_hex, "alpha", "1", "a"], None).unwrap();
        exec_board_op(&["issue", dir_s, "1", &group_hex, "beta", "1", "a"], None).unwrap();

        let fail_exit = encode_board_finish_payload(&[AgentExitObs {
            agent: "a".into(),
            status: AgentExitStatus::Failed,
            evidence: Some("exit 1".into()),
        }])
        .unwrap();
        exec_board_op(
            &["finish", dir_s, "1", &group_hex, "alpha", "1"],
            Some(&fail_exit),
        )
        .unwrap();

        let wal_len_after_retire = fs::metadata(dir.join("board.wal")).unwrap().len();
        let alpha_cfg = BoardServeConfig {
            dir: dir.clone(),
            member: "alpha".into(),
            attempt: 1,
            group,
            mode: BoardMode::KvmLive,
        };
        let alpha_fold = Mutex::new(BoardFold::default());
        let (r_ret, _) = exchange_over_pair(&alpha_cfg, &alpha_fold, &read_hdr, b"");
        assert_eq!(r_ret["ok"], false);
        assert_eq!(r_ret["error"], "unavailable");
        assert_eq!(
            fs::metadata(dir.join("board.wal")).unwrap().len(),
            wal_len_after_retire
        );

        // 3. Closed board: returns unavailable without WAL append!
        let ok_exit = encode_board_finish_payload(&[AgentExitObs {
            agent: "a".into(),
            status: AgentExitStatus::Ok,
            evidence: None,
        }])
        .unwrap();
        exec_board_op(
            &["finish", dir_s, "1", &group_hex, "beta", "1"],
            Some(&ok_exit),
        )
        .unwrap();
        exec_board_op(&["close", dir_s, "1", &group_hex, "failure"], None).unwrap();
        let wal_len_closed = fs::metadata(dir.join("board.wal")).unwrap().len();

        let beta_cfg = BoardServeConfig {
            member: "beta".into(),
            ..alpha_cfg
        };
        let beta_fold = Mutex::new(BoardFold::default());
        let (r_closed, _) = exchange_over_pair(&beta_cfg, &beta_fold, &read_hdr, b"");
        assert_eq!(r_closed["ok"], false);
        assert_eq!(r_closed["error"], "unavailable");
        assert_eq!(
            fs::metadata(dir.join("board.wal")).unwrap().len(),
            wal_len_closed
        );
    }

    #[test]
    fn board_serve_drops_flock_before_writing_reply_and_bounds_concurrency() {
        let tmp = TempDir::new("serve-flock");
        let dir = tmp.0.join("board");
        let group = [0x77; 32];
        let group_hex = encode_hex(&group);
        let dir_s = dir.to_str().unwrap();

        let open_payload =
            encode_board_open_payload(1, &two_member_config(), &sample_bindings(group)).unwrap();
        exec_board_op(&["open", dir_s], Some(&open_payload)).unwrap();
        exec_board_op(&["grant-opening", dir_s, "1", &group_hex], None).unwrap();
        exec_board_op(&["issue", dir_s, "1", &group_hex, "alpha", "1", "a"], None).unwrap();

        let cfg = BoardServeConfig {
            dir: dir.clone(),
            member: "alpha".into(),
            attempt: 1,
            group,
            mode: BoardMode::KvmLive,
        };
        let fold = Mutex::new(BoardFold::default());
        let read_hdr = BoardWireRequest::Read { after: 0 }
            .encode_header_line()
            .unwrap();

        let wal_path = dir.join("board.wal");
        let checked = Arc::new(AtomicBool::new(false));
        let checked_c = Arc::clone(&checked);
        let (mut client, server) = UnixStream::pair().unwrap();
        let hdr = read_hdr.clone();
        let t = thread::spawn(move || {
            client.write_all(&hdr).unwrap();
            client.flush().unwrap();
            let mut line = String::new();
            BufReader::new(client).read_line(&mut line).unwrap();
            parse_strict_json(line.trim()).unwrap()
        });
        handle_board_stream_with_hook(&server, &cfg, &fold, || {
            // Right BEFORE any reply byte is written to the socket, board.wal MUST NOT be flocked!
            let store = FileWalStore::try_open_nonblocking(&wal_path)
                .expect("flock on board.wal must be dropped BEFORE writing reply bytes");
            drop(store);
            // Warm fold mutex must also be unlocked!
            assert!(fold.try_lock().is_ok());
            checked_c.store(true, Ordering::SeqCst);
        })
        .unwrap();
        let reply = t.join().unwrap();
        assert!(checked.load(Ordering::SeqCst));
        assert_eq!(reply["ok"], true);

        // Verify ConnSemaphore enforces MAX_BOARD_SERVE_CONNS ceiling.
        let sem = ConnSemaphore::new(MAX_BOARD_SERVE_CONNS);
        let mut permits = Vec::new();
        for _ in 0..MAX_BOARD_SERVE_CONNS {
            permits.push(sem.acquire());
        }
        let acquired_9th = Arc::new(AtomicBool::new(false));
        let acquired_c = Arc::clone(&acquired_9th);
        let sem_c = Arc::clone(&sem);
        let waiter = thread::spawn(move || {
            let _p = sem_c.acquire();
            acquired_c.store(true, Ordering::SeqCst);
        });
        thread::sleep(Duration::from_millis(20));
        assert!(!acquired_9th.load(Ordering::SeqCst));
        permits.pop();
        waiter.join().unwrap();
        assert!(acquired_9th.load(Ordering::SeqCst));
    }

    #[test]
    fn board_op_full_lifecycle_and_readonly_inspect_and_subprocess_wrapper() {
        let tmp = TempDir::new("op-lifecycle");
        let dir = tmp.0.join("board");
        let group = [0x88; 32];
        let group_hex = encode_hex(&group);
        let dir_s = dir.to_str().unwrap();

        // 1. open -> inspect
        let open_payload =
            encode_board_open_payload(2, &two_member_config(), &sample_bindings(group)).unwrap();
        let open_res = exec_board_op(&["open", dir_s], Some(&open_payload)).unwrap();
        assert_eq!(open_res["ok"], true);
        assert_eq!(open_res["wal_seq"], 1);

        let insp0 = exec_board_op(&["inspect", dir_s], None).unwrap();
        assert_eq!(insp0["ok"], true);
        assert_eq!(insp0["status"], "live_open");
        assert_eq!(insp0["closed"], false);
        assert_eq!(insp0["had_failure"], false);
        assert_eq!(insp0["group"], group_hex);
        assert_eq!(insp0["attempt"], 2);
        assert_eq!(insp0["root"], Value::Null);
        assert_eq!(insp0["wal_seq"], 1);
        assert_eq!(insp0["ready_members"], json!([]));
        assert_eq!(insp0["members"]["alpha"]["active_turn"], 0);
        assert_eq!(insp0["members"]["alpha"]["granted_turn"], 0);
        assert_eq!(insp0["members"]["alpha"]["issued_mask"], 0);
        assert_eq!(insp0["members"]["alpha"]["retired"], false);
        assert_eq!(insp0["members"]["alpha"]["run"], "r0001");
        assert_eq!(insp0["members"]["beta"]["run"], "r0002");

        // 2. grant-opening -> issue -> post -> finish
        let go = exec_board_op(&["grant-opening", dir_s, "2", &group_hex], None).unwrap();
        assert_eq!(go["wal_seq"], 2);

        let iss_a = exec_board_op(&["issue", dir_s, "2", &group_hex, "alpha", "1", "a"], None)
            .unwrap();
        assert_eq!(iss_a["wal_seq"], 3);
        let iss_b = exec_board_op(&["issue", dir_s, "2", &group_hex, "beta", "1", "a"], None)
            .unwrap();
        assert_eq!(iss_b["wal_seq"], 4);

        let insp1 = exec_board_op(&["inspect", dir_s], None).unwrap();
        assert_eq!(insp1["members"]["alpha"]["active_turn"], 1);
        assert_eq!(insp1["members"]["alpha"]["granted_turn"], 1);
        assert_eq!(insp1["members"]["alpha"]["issued_mask"], 1);

        // alpha posts to wake beta
        let alpha_cfg = BoardServeConfig {
            dir: dir.clone(),
            member: "alpha".into(),
            attempt: 2,
            group,
            mode: BoardMode::KvmLive,
        };
        let fold = Mutex::new(BoardFold::default());
        let body = b"wake beta!";
        let key = derived_post_key("alpha_out", body);
        let post_hdr = BoardWireRequest::Post {
            channel: "alpha_out".into(),
            key,
            turn: 1,
            bytes: body.len() as u64,
        }
        .encode_header_line()
        .unwrap();
        let (post_rep, _) = exchange_over_pair(&alpha_cfg, &fold, &post_hdr, body);
        assert_eq!(post_rep["ok"], true);

        let ok_exit = encode_board_finish_payload(&[AgentExitObs {
            agent: "a".into(),
            status: AgentExitStatus::Ok,
            evidence: Some("exit 0".into()),
        }])
        .unwrap();
        exec_board_op(
            &["finish", dir_s, "2", &group_hex, "alpha", "1"],
            Some(&ok_exit),
        )
        .unwrap();
        exec_board_op(
            &["finish", dir_s, "2", &group_hex, "beta", "1"],
            Some(&ok_exit),
        )
        .unwrap();

        // beta is ready for turn 2; alpha is idle.
        let insp2 = exec_board_op(&["inspect", dir_s], None).unwrap();
        assert_eq!(insp2["ready_members"], json!(["beta"]));
        assert_eq!(insp2["members"]["alpha"]["active_turn"], 0);
        assert_eq!(insp2["members"]["alpha"]["granted_turn"], 1);
        assert_eq!(insp2["members"]["beta"]["active_turn"], 0);

        // 3. grant beta -> issue beta 2 -> finish beta 2 -> close normal (twice: idempotent!)
        let g2 = exec_board_op(&["grant", dir_s, "2", &group_hex, "beta"], None).unwrap();
        assert_eq!(g2["turn"], 2);
        exec_board_op(&["issue", dir_s, "2", &group_hex, "beta", "2", "a"], None).unwrap();
        exec_board_op(
            &["finish", dir_s, "2", &group_hex, "beta", "2"],
            Some(&ok_exit),
        )
        .unwrap();

        let c1 = exec_board_op(&["close", dir_s, "2", &group_hex, "normal"], None).unwrap();
        assert_eq!(c1["ok"], true);
        assert_eq!(c1["already_closed"], false);
        let root_hex = c1["root"].as_str().unwrap().to_owned();
        assert_eq!(root_hex.len(), 64);

        let c2 = exec_board_op(&["close", dir_s, "2", &group_hex, "normal"], None).unwrap();
        assert_eq!(c2["ok"], true);
        assert_eq!(c2["already_closed"], true);
        assert_eq!(c2["root"], root_hex);
        assert_eq!(c2["wal_seq"], c1["wal_seq"]);

        // 4. inspect & verify on sealed board
        let insp_closed = exec_board_op(&["inspect", dir_s], None).unwrap();
        assert_eq!(insp_closed["status"], "closed");
        assert_eq!(insp_closed["closed"], true);
        assert_eq!(insp_closed["root"], root_hex);
        assert_eq!(insp_closed["ready_members"], json!([]));

        let v1 = exec_board_op(&["verify", dir_s], None).unwrap();
        assert_eq!(v1["ok"], true);
        assert_eq!(v1["status"], "closed");
        assert_eq!(v1["root"], root_hex);
        assert_eq!(v1["publications"], 1);
        assert_eq!(v1["close_reason"], "normal");

        let v2 = exec_board_op(&["verify", dir_s, "--root", &root_hex], None).unwrap();
        assert_eq!(v2["ok"], true);
        assert_eq!(v2["root"], root_hex);

        let wrong_root = "0".repeat(64);
        assert!(exec_board_op(&["verify", dir_s, "--root", &wrong_root], None).is_err());

        // 5. inspect is strictly read-only on a torn-tail unclosed board (NEVER mutates/repairs!).
        let torn_dir = tmp.0.join("torn-board");
        let torn_s = torn_dir.to_str().unwrap();
        exec_board_op(&["open", torn_s], Some(&open_payload)).unwrap();
        let torn_wal = torn_dir.join("board.wal");
        let mut torn_bytes = fs::read(&torn_wal).unwrap();
        torn_bytes.extend_from_slice(b"{\"torn\":1");
        fs::write(&torn_wal, &torn_bytes).unwrap();

        let insp_torn = exec_board_op(&["inspect", torn_s], None).unwrap();
        assert_eq!(insp_torn["ok"], true);
        assert_eq!(insp_torn["status"], "torn_tail");
        assert_eq!(insp_torn["closed"], false);
        assert_eq!(insp_torn["root"], Value::Null);
        assert_eq!(fs::read(&torn_wal).unwrap(), torn_bytes);
        let quar_count = fs::read_dir(&torn_dir)
            .unwrap()
            .filter(|e| {
                e.as_ref()
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .starts_with("quarantine-")
            })
            .count();
        assert_eq!(quar_count, 0, "inspect must NEVER create quarantine files");

        let ver_torn = exec_board_op(&["verify", torn_s], None).unwrap();
        assert_eq!(ver_torn["ok"], false);
        assert_eq!(ver_torn["status"], "torn_tail");
        assert_eq!(ver_torn["truncated_tail_bytes"], 9);
        let mut foreign = insp_torn.clone();
        foreign["attempt"] = json!(3);
        assert!(sync_board(torn_s, &foreign).is_err());
        assert_eq!(fs::read(&torn_wal).unwrap(), torn_bytes);
        sync_board(torn_s, &insp_torn).unwrap();
        assert_eq!(fs::metadata(&torn_wal).unwrap().len(), torn_bytes.len() as u64 - 9);
        sync_board(dir_s, &insp_closed).unwrap();
        assert_eq!(insp_closed["wal_stamp"], json!(wal_stamp(&dir.join("board.wal").metadata().unwrap())));

        // 6. Subprocess wrapper `exec_board_op_with_bin` pipes stdin, parses JSON stdout,
        //    and propagates non-zero stderr cleanly.
        let fake_bin = tmp.0.join("fake-lab-host.sh");
        fs::write(
            &fake_bin,
            "#!/bin/sh\n\
             if [ \"$1\" != \"board-op\" ]; then echo bad arg >&2; exit 2; fi\n\
             if [ \"$2\" = \"fail\" ]; then echo boom >&2; exit 1; fi\n\
             cat >/dev/null\n\
             printf '{\"ok\":true,\"op\":\"%s\"}\\n' \"$2\"\n",
        )
        .unwrap();
        fs::set_permissions(&fake_bin, fs::Permissions::from_mode(0o755)).unwrap();

        let ok_sub = exec_board_op_with_bin(&fake_bin, &["ping"], Some(b"{\"x\":1}\n")).unwrap();
        assert_eq!(ok_sub, json!({"ok": true, "op": "ping"}));
        let err_sub = exec_board_op_with_bin(&fake_bin, &["fail"], None).unwrap_err();
        assert!(err_sub.to_string().contains("boom"), "{err_sub}");
    }
}
