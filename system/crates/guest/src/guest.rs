//! Inside a computer. Commands run as `WORK_UID`, so they cannot touch this daemon or the eBPF trace.
//! The host reaches vsock port 1 (peer CID strictly verified == `VMADDR_CID_HOST`).
//! From inside, vsock port 2 submits Inkling jobs, vsock port 3 streams the kernel eBPF trace once,
//! and vsock port 4 speaks `rsc-board/1` when the host attaches a board socket for this run.
#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

use lab_primitives::{
    board::{
        derived_post_key, is_valid_board_name, parse_strict_json, to_canonical_json,
        BoardWireRequest, MAX_BOARD_REPLY_BYTES,
    },
    encode_hex, invalid_data_error, io_error, is_valid_checkpoint_name,
    is_valid_filename_component, is_valid_relative_subpath, sha256, MAX_REQUESTS_PER_AGENT,
};
#[cfg(target_os = "linux")]
use lab_primitives::{
    read_frame, read_json_line, read_truncated_excerpt, wait_process_group_timeout, write_frame,
    MAX_JOB_PAYLOAD_BYTES, WORK_GID, WORK_UID,
};
use serde_json::{json, Value};
use std::{
    ffi::CString,
    fmt::Write as FmtWrite,
    fs::File,
    io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write},
    os::{
        fd::{AsRawFd, FromRawFd, OwnedFd},
        unix::ffi::OsStrExt,
    },
    path::Path,
    time::Duration,
};
#[cfg(target_os = "linux")]
use std::{
    collections::HashSet,
    ffi::CStr,
    fs::{self, OpenOptions},
    net::Shutdown,
    os::unix::{
        fs::OpenOptionsExt,
        process::{CommandExt, ExitStatusExt},
    },
    path::PathBuf,
    process::{Command, Stdio},
    ptr,
    sync::{
        atomic::{AtomicBool, Ordering::SeqCst},
        Condvar, Mutex, OnceLock,
    },
    thread,
    time::Instant,
};
#[cfg(target_os = "linux")]
use vsock::{VsockListener, VsockStream, VMADDR_CID_ANY, VMADDR_CID_HOST};

#[cfg(target_os = "linux")]
pub const GUEST_SHELL_BIN: &str = "/usr/local/bin/bash";
#[cfg(target_os = "linux")]
const DEFAULT_TRACE_OBJ: &str = "/usr/local/lib/trace.bpf.o";

pub const TRACE_EVENT_DATA_BYTES: usize = 256;
pub const TRACE_EVENT_EXEC: u8 = 1;
pub const TRACE_EVENT_EXIT: u8 = 2;
pub const TRACE_EVENT_OPEN: u8 = 3;
pub const TRACE_EVENT_TCP: u8 = 4;
pub const TRACE_EVENT_UDP: u8 = 5;

pub const BOARD_VSOCK_PORT: u32 = 4;
pub const MAX_BOARD_BODY_BYTES: u64 = 65_536;
pub const MAX_BOARD_TURN: u64 = MAX_REQUESTS_PER_AGENT as u64;

pub const BOARD_HELP_TEXT: &str = "\
board read [--after I]                               posts you can see: number, sender, channel, size, sha256 (large output can be redirected to a file)
board get I [--raw] > FILE                           exact bytes (tool output is cut at 30,000 bytes, so use a file; refuses TTY unless --raw)
board post CHANNEL FILE [--key N] [--turn T]         publish 1..65536 bytes (FILE='-' for stdin; --turn defaults to $BOARD_TURN); repeating the same post is safe

The list is fixed while your turn runs. Newer posts appear in your next turn, if you have one.
Numbers are private to you. To refer to a post, quote its sha256.
Limits for the whole run: 16 posts, 256 calls. read and get count as calls; calls equal to remaining posts are reserved for post.";

#[cfg(target_os = "linux")]
pub const TRACE_FLUSH_THRESHOLD_BYTES: usize = 128 * 1024;
#[cfg(target_os = "linux")]
const EXPECTED_BPF_PROBES: usize = 5;

#[cfg(target_os = "linux")]
pub const FIFREEZE: libc::Ioctl = 0xC0045877u32 as libc::Ioctl;
#[cfg(target_os = "linux")]
pub const FITHAW: libc::Ioctl = 0xC0045878u32 as libc::Ioctl;

#[cfg(target_os = "linux")]
static STOP_TRACE: AtomicBool = AtomicBool::new(false);
#[cfg(target_os = "linux")]
static HALTING: AtomicBool = AtomicBool::new(false);
#[cfg(target_os = "linux")]
static POWERING_OFF: AtomicBool = AtomicBool::new(false);
#[cfg(target_os = "linux")]
static DRAIN_DONE: OnceLock<(Mutex<bool>, Condvar)> = OnceLock::new();
#[cfg(target_os = "linux")]
static MANAGED_PIDS: OnceLock<Mutex<HashSet<i32>>> = OnceLock::new();

#[cfg(target_os = "linux")]
fn drain_done_signal() -> &'static (Mutex<bool>, Condvar) {
    DRAIN_DONE.get_or_init(|| (Mutex::new(false), Condvar::new()))
}

#[cfg(target_os = "linux")]
fn notify_drain_done() {
    let (lock, cvar) = drain_done_signal();
    let mut done = lock.lock().unwrap();
    *done = true;
    cvar.notify_all();
}

/// Direct child PIDs owned by `guest` (so PID 1's orphan reaper in `guest_init` never steals them).
#[cfg(target_os = "linux")]
pub(crate) fn managed_pids() -> &'static Mutex<HashSet<i32>> {
    MANAGED_PIDS.get_or_init(|| Mutex::new(HashSet::new()))
}

/// Fixed 288-byte binary ABI shared with `system/hosts/minis/trace.bpf.c` (`struct lab_trace_event`).
#[repr(C)]
pub(crate) struct TraceEvent {
    pub ts_ns: u64,
    pub pid: u32,
    #[allow(dead_code)] // Part of the fixed 288-byte C kernel ABI (struct lab_trace_event).
    pub uid: u32,
    pub code_or_port: u32,
    pub daddr_v4: u32,
    pub data_len: u16,
    pub kind: u8,
    pub is_cut: u8,
    pub _pad: [u8; 4],
    pub data: [u8; TRACE_EVENT_DATA_BYTES],
}

const _: () = assert!(std::mem::size_of::<TraceEvent>() == 288);

#[inline]
pub(crate) fn is_err_ptr<T>(p: *const T) -> bool {
    p.is_null() || (p as usize) >= (usize::MAX - 4095)
}

fn push_escaped(out: &mut Vec<u8>, bytes: &[u8]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for &b in bytes {
        if (0x20..=0x7e).contains(&b) && b != b'\\' {
            out.push(b);
        } else {
            out.extend_from_slice(&[
                b'\\',
                b'x',
                HEX[(b >> 4) as usize],
                HEX[(b & 0x0f) as usize],
            ]);
        }
    }
}

/// Ends the line of an argument or a path that was too long for its event. No program can write this into
/// its own line: `push_escaped` leaves no backslash but its own `\x`.
const CUT: &[u8] = b"\\...\n";

pub(crate) fn format_trace_event(out: &mut Vec<u8>, ev: &TraceEvent) {
    match ev.kind {
        TRACE_EVENT_EXEC => {
            let len = (ev.data_len as usize).min(ev.data.len());
            let _ = write!(out, "{} {} exec ", ev.ts_ns, ev.pid);
            push_escaped(out, &ev.data[..len]);
            out.extend_from_slice(if ev.is_cut != 0 { CUT } else { b"\n" });
        }
        TRACE_EVENT_EXIT => {
            let _ = writeln!(out, "{} {} exit {}", ev.ts_ns, ev.pid, ev.code_or_port as i32);
        }
        TRACE_EVENT_OPEN => {
            let len = (ev.data_len as usize).min(ev.data.len());
            let _ = write!(out, "{} {} open ", ev.ts_ns, ev.pid);
            push_escaped(out, &ev.data[..len]);
            out.extend_from_slice(if ev.is_cut != 0 { CUT } else { b"\n" });
        }
        TRACE_EVENT_TCP => {
            let [a, b, c, d] = ev.daddr_v4.to_ne_bytes();
            let _ = writeln!(
                out,
                "{} {} tcp {a}.{b}.{c}.{d}:{}",
                ev.ts_ns, ev.pid, ev.code_or_port
            );
        }
        TRACE_EVENT_UDP => {
            let _ = writeln!(out, "{} {} udp", ev.ts_ns, ev.pid);
        }
        _ => {}
    }
}

/// Formats the honest end-of-trace trailer emitted when `drain_ebpf_ringbuf_loop` exits.
/// Never fakes `DROPS 0`, `READ_ERRORS 0`, or `TRUNCATIONS 0` on BPF map lookup failure.
pub(crate) fn format_trace_trailer(
    drops: Option<u64>,
    read_errors: Option<u64>,
    truncations: Option<u64>,
) -> String {
    let mut out = String::new();
    match drops {
        Some(n) => {
            let _ = writeln!(out, "DROPS {n}");
        }
        None => out.push_str("DROPS UNKNOWN\n"),
    }
    match read_errors {
        Some(n) => {
            let _ = writeln!(out, "READ_ERRORS {n}");
        }
        None => out.push_str("READ_ERRORS UNKNOWN\n"),
    }
    match truncations {
        Some(n) => {
            let _ = writeln!(out, "TRUNCATIONS {n}");
        }
        None => out.push_str("TRUNCATIONS UNKNOWN\n"),
    }
    // A long argument that was cut short is no lost event: it is counted above, and marked where it is.
    if drops == Some(0) && read_errors == Some(0) && truncations.is_some() {
        out.push_str("TRACE_STATUS OK\n");
    } else {
        out.push_str("TRACE_STATUS INCOMPLETE\n");
    }
    out.push_str("TRACE_EOF\n");
    out
}

/// Parses the `Uid:` line from `/proc/<pid>/status`, returning `(real_uid, effective_uid)`.
pub(crate) fn parse_proc_status_uid(status: &str) -> Option<(u32, u32)> {
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("Uid:") {
            let mut cols = rest.split_whitespace();
            let real = cols.next()?.parse::<u32>().ok()?;
            let effective = cols.next()?.parse::<u32>().ok()?;
            return Some((real, effective));
        }
    }
    None
}

/// Returns true iff `/proc/<pid>/status` represents a live (non-zombie, non-dead) process
/// whose real or effective UID equals `target_uid`.
pub(crate) fn proc_status_is_live_uid(status: &str, target_uid: u32) -> bool {
    let is_live = status
        .lines()
        .find_map(|line| line.strip_prefix("State:"))
        .and_then(|rest| rest.trim_start().as_bytes().first().copied())
        .is_none_or(|code| !matches!(code, b'Z' | b'X' | b'x'));
    let Some((real, effective)) = parse_proc_status_uid(status) else {
        return false;
    };
    is_live && (real == target_uid || effective == target_uid)
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct CommandRequest<'a> {
    pub command: &'a str,
    pub name: &'a str,
    pub timeout: Option<Duration>,
    pub board_turn: Option<u64>,
}

/// Validates a host vsock:1 command request BEFORE spawning anything.
pub(crate) fn parse_command_request(v: &Value) -> Result<CommandRequest<'_>, String> {
    let command = v
        .get("command")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing or invalid command".to_owned())?;
    let name = v
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing or invalid name".to_owned())?;
    if !is_valid_filename_component(name) {
        return Err(format!("invalid output name: {name}"));
    }
    let no_timeout = match v.get("no_timeout") {
        None | Some(Value::Null) | Some(Value::Bool(false)) => false,
        Some(Value::Bool(true)) => true,
        Some(_) => return Err("invalid no_timeout: must be a boolean".to_owned()),
    };
    let timeout = if no_timeout {
        if !matches!(v.get("timeout"), None | Some(Value::Null)) {
            return Err("cannot specify both timeout and no_timeout".to_owned());
        }
        None
    } else {
        let secs = match v.get("timeout") {
            None | Some(Value::Null) => 120u64,
            Some(t) => match t.as_u64() {
                Some(s) if (1..=3600).contains(&s) => s,
                _ => {
                    return Err(
                        "invalid timeout: must be an integer between 1 and 3600".to_owned(),
                    );
                }
            },
        };
        Some(Duration::from_secs(secs))
    };
    let board_turn = match v.get("board_turn") {
        None | Some(Value::Null) => None,
        Some(t) => match t.as_u64() {
            Some(turn) if (1..=MAX_BOARD_TURN).contains(&turn) => Some(turn),
            _ => {
                return Err(format!(
                    "invalid board_turn: must be an integer between 1 and {MAX_BOARD_TURN}"
                ));
            }
        },
    };
    Ok(CommandRequest {
        command,
        name,
        timeout,
        board_turn,
    })
}

/// Validates a host-to-guest conversation chunk header before reading/writing.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ModelCliArgs<'a> {
    pub again: u64,
    pub dir: &'a str,
    pub out: &'a str,
    pub which: &'a str,
    pub script: &'a str,
    pub rest: &'a [String],
}

fn is_safe_cli_path(p: &str) -> bool {
    !p.is_empty() && p.len() <= 4096 && !p.bytes().any(|b| b < 0x20 || b == 0x7f)
}

fn is_valid_model_spec(which: &str) -> bool {
    if which == "both" {
        return true;
    }
    if let Some(pair_rest) = which.strip_prefix("pair:") {
        let Some((a, b)) = pair_rest.split_once(':') else {
            return false;
        };
        return !b.contains(':') && is_valid_checkpoint_name(a) && is_valid_checkpoint_name(b);
    }
    is_valid_checkpoint_name(which)
}

/// Parses and validates `model [--again N] INPUT_DIR OUTPUT_DIR MODEL SCRIPT [ARGS...]`.
pub(crate) fn parse_model_cli_args(args: &[String]) -> io::Result<ModelCliArgs<'_>> {
    let (again, rest_args) = match args {
        [a, n, rest @ ..] if a == "--again" => {
            (n.parse::<u64>().map_err(io::Error::other)?, rest)
        }
        _ => (0, args),
    };
    let [dir, out, which, script, rest @ ..] = rest_args else {
        return Err(io_error(
            "usage: model [--again N] INPUT_DIR OUTPUT_DIR MODEL SCRIPT [ARGS...]\n\
Runs SCRIPT from INPUT_DIR on the Mac. MODEL is a configured checkpoint name (e.g. base, post, both, pair:<ckptA>:<ckptB>, or any checkpoint configured on the collector). \
The script reads its files from $IN, weights from $WEIGHTS, and writes up to 4 MB to $OUT. For both, $WEIGHTS is Base and $OTHER is Post; for pair:<ckptA>:<ckptB>, $WEIGHTS is <ckptA> and $OTHER is <ckptB>.\n\
The same input returns the same result. Use --again N to compute it once more.",
        ));
    };
    if !is_safe_cli_path(dir) {
        return Err(io_error("invalid input directory path"));
    }
    if !is_safe_cli_path(out) {
        return Err(io_error("invalid output directory path"));
    }
    if !is_valid_model_spec(which) {
        return Err(io_error(format!("invalid model checkpoint name: {which}")));
    }
    let clean_script = script.strip_prefix("./").unwrap_or(script);
    if !is_valid_relative_subpath(clean_script) {
        return Err(io_error(format!("invalid script path: {script}")));
    }
    for arg in rest {
        if arg.contains('\0') {
            return Err(io_error("argument contains NUL byte"));
        }
    }
    Ok(ModelCliArgs {
        again,
        dir,
        out,
        which,
        script: clean_script,
        rest,
    })
}

/// Restart-idempotent, symlink-safe positional write under `base_dir` (`/conversations`).
/// Walks each directory component with `openat(..., O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)` and
/// opens the target file with `O_WRONLY | O_CREAT | O_NOFOLLOW | O_CLOEXEC`, seeks to `offset`,
/// writes `body`, syncs, and returns `offset + body.len()`.
pub(crate) fn write_conversation_chunk(
    base_dir: &Path,
    relpath: &str,
    offset: u64,
    body: &[u8],
) -> io::Result<u64> {
    if !is_valid_relative_subpath(relpath) {
        return Err(io_error("invalid conversation path"));
    }
    let components: Vec<&str> = relpath.split('/').collect();
    let (&filename, parents) = components
        .split_last()
        .ok_or_else(|| io_error("empty conversation path"))?;

    let base_c = CString::new(base_dir.as_os_str().as_bytes())
        .map_err(|_| io_error("base directory contains NUL"))?;
    // SAFETY: valid NUL-terminated path; O_DIRECTORY | O_NOFOLLOW rejects non-dirs and symlinks.
    let raw_base = unsafe {
        libc::open(
            base_c.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if raw_base < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: raw_base is a freshly opened valid fd owned by this function.
    let mut dir_fd = unsafe { OwnedFd::from_raw_fd(raw_base) };

    for &comp in parents {
        let comp_c = CString::new(comp).map_err(|_| io_error("path component contains NUL"))?;
        // SAFETY: dir_fd is a valid directory fd and comp_c is a validated single filename component.
        let mk_rc = unsafe { libc::mkdirat(dir_fd.as_raw_fd(), comp_c.as_ptr(), 0o755) };
        if mk_rc != 0 {
            let err = io::Error::last_os_error();
            if err.kind() != io::ErrorKind::AlreadyExists {
                return Err(err);
            }
        }
        // SAFETY: openat with O_DIRECTORY | O_NOFOLLOW refuses symlinks and non-directories.
        let next_raw = unsafe {
            libc::openat(
                dir_fd.as_raw_fd(),
                comp_c.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if next_raw < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: next_raw is a freshly opened valid fd owned by this function.
        dir_fd = unsafe { OwnedFd::from_raw_fd(next_raw) };
    }

    let file_c = CString::new(filename).map_err(|_| io_error("filename contains NUL"))?;
    // SAFETY: dir_fd is a valid directory fd; O_NOFOLLOW rejects symlink target; mode passed as c_uint for C varargs.
    let raw_file = unsafe {
        libc::openat(
            dir_fd.as_raw_fd(),
            file_c.as_ptr(),
            libc::O_WRONLY | libc::O_CREAT | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            0o644 as libc::c_uint,
        )
    };
    if raw_file < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: raw_file is a freshly opened valid fd owned by this File.
    let mut file = unsafe { File::from_raw_fd(raw_file) };
    if !file.metadata()?.is_file() {
        return Err(io_error("conversation target is not a regular file"));
    }
    let new_offset = offset
        .checked_add(body.len() as u64)
        .ok_or_else(|| io_error("conversation offset overflow"))?;
    file.seek(SeekFrom::Start(offset))?;
    file.write_all(body)?;
    file.sync_all()?;
    Ok(new_offset)
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct bpf_object {
    _private: [u8; 0],
}
#[cfg(target_os = "linux")]
#[repr(C)]
struct bpf_program {
    _private: [u8; 0],
}
#[cfg(target_os = "linux")]
#[repr(C)]
struct bpf_map {
    _private: [u8; 0],
}
#[cfg(target_os = "linux")]
#[repr(C)]
struct bpf_link {
    _private: [u8; 0],
}
#[cfg(target_os = "linux")]
#[repr(C)]
struct ring_buffer {
    _private: [u8; 0],
}

#[cfg(target_os = "linux")]
type RingBufferSampleFn = unsafe extern "C" fn(
    ctx: *mut libc::c_void,
    data: *mut libc::c_void,
    size: libc::size_t,
) -> libc::c_int;

#[cfg(target_os = "linux")]
extern "C" {
    fn bpf_object__open_file(
        path: *const libc::c_char,
        opts: *const libc::c_void,
    ) -> *mut bpf_object;
    fn bpf_object__load(obj: *mut bpf_object) -> libc::c_int;
    fn bpf_object__next_program(
        obj: *const bpf_object,
        prog: *mut bpf_program,
    ) -> *mut bpf_program;
    fn bpf_program__attach(prog: *const bpf_program) -> *mut bpf_link;
    fn bpf_program__name(prog: *const bpf_program) -> *const libc::c_char;
    fn bpf_object__find_map_by_name(
        obj: *const bpf_object,
        name: *const libc::c_char,
    ) -> *mut bpf_map;
    fn bpf_map__fd(map: *const bpf_map) -> libc::c_int;
    fn bpf_map_lookup_elem(
        fd: libc::c_int,
        key: *const libc::c_void,
        value: *mut libc::c_void,
    ) -> libc::c_int;
    fn ring_buffer__new(
        map_fd: libc::c_int,
        sample_cb: RingBufferSampleFn,
        ctx: *mut libc::c_void,
        opts: *const libc::c_void,
    ) -> *mut ring_buffer;
    fn ring_buffer__poll(rb: *mut ring_buffer, timeout_ms: libc::c_int) -> libc::c_int;
    fn ring_buffer__free(rb: *mut ring_buffer);
    fn bpf_link__destroy(link: *mut bpf_link) -> libc::c_int;
    fn bpf_object__close(obj: *mut bpf_object);
}

#[cfg(target_os = "linux")]
pub struct TraceDrainContext {
    host: VsockStream,
    buf: Vec<u8>,
    write_failed: bool,
}

#[cfg(target_os = "linux")]
impl TraceDrainContext {
    fn flush_buf(&mut self) -> bool {
        if self.write_failed {
            return false;
        }
        if !self.buf.is_empty() {
            if self.host.write_all(&self.buf).is_err() {
                self.write_failed = true;
                self.buf.clear();
                return false;
            }
            self.buf.clear();
        }
        true
    }
}

#[cfg(target_os = "linux")]
struct BpfTracer {
    obj: *mut bpf_object,
    links: Vec<*mut bpf_link>,
    rb: *mut ring_buffer,
    drops_fd: libc::c_int,
    ctx: *mut TraceDrainContext,
}

// SAFETY: BpfTracer exclusively owns its libbpf pointers and heap-allocated TraceDrainContext,
// moving once into the single drain thread that accesses them until Drop.
#[cfg(target_os = "linux")]
unsafe impl Send for BpfTracer {}

#[cfg(target_os = "linux")]
impl BpfTracer {
    fn detach_links(&mut self) {
        for link in self.links.drain(..) {
            if !is_err_ptr(link) {
                // SAFETY: link is owned by BpfTracer and destroyed once.
                unsafe {
                    bpf_link__destroy(link);
                }
            }
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for BpfTracer {
    fn drop(&mut self) {
        // Free ring_buffer BEFORE freeing TraceDrainContext so libbpf never touches ctx after drop.
        if !is_err_ptr(self.rb) {
            // SAFETY: rb is owned by BpfTracer and freed once.
            unsafe {
                ring_buffer__free(self.rb);
            }
            self.rb = ptr::null_mut();
        }
        self.detach_links();
        if !is_err_ptr(self.obj) {
            // SAFETY: obj is owned by BpfTracer and closed once.
            unsafe {
                bpf_object__close(self.obj);
            }
            self.obj = ptr::null_mut();
        }
        if !self.ctx.is_null() {
            // SAFETY: ctx was created via Box::into_raw and ring_buffer is already freed.
            unsafe {
                drop(Box::from_raw(self.ctx));
            }
            self.ctx = ptr::null_mut();
        }
    }
}

#[cfg(target_os = "linux")]
unsafe extern "C" fn ebpf_ringbuf_sample_cb(
    ctx: *mut libc::c_void,
    data: *mut libc::c_void,
    size: libc::size_t,
) -> libc::c_int {
    if ctx.is_null() || data.is_null() || size < std::mem::size_of::<TraceEvent>() {
        return 0;
    }
    // SAFETY: ctx points to TraceDrainContext owned by the drain thread currently inside ring_buffer__poll.
    let state = unsafe { &mut *(ctx as *mut TraceDrainContext) };
    if state.write_failed {
        return -1;
    }
    // SAFETY: size >= size_of::<TraceEvent>(); read_unaligned handles any ringbuf alignment safely.
    let ev = unsafe { ptr::read_unaligned(data as *const TraceEvent) };
    format_trace_event(&mut state.buf, &ev);
    if state.buf.len() >= TRACE_FLUSH_THRESHOLD_BYTES && !state.flush_buf() {
        return -1;
    }
    0
}

#[cfg(target_os = "linux")]
fn host_peer_closed(host: &VsockStream) -> bool {
    let mut pfd = libc::pollfd {
        fd: host.as_raw_fd(),
        events: libc::POLLIN | libc::POLLRDHUP,
        revents: 0,
    };
    // SAFETY: pfd is a valid stack pollfd; non-blocking poll (timeout 0).
    let rc = unsafe { libc::poll(&mut pfd, 1, 0) };
    if rc <= 0 {
        return false;
    }
    if (pfd.revents & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL | libc::POLLRDHUP)) != 0 {
        return true;
    }
    if (pfd.revents & libc::POLLIN) != 0 {
        let mut peek: u8 = 0;
        // SAFETY: peeking 1 byte non-blockingly to detect peer EOF on AF_VSOCK.
        let n = unsafe {
            libc::recv(
                host.as_raw_fd(),
                (&mut peek as *mut u8).cast(),
                1,
                libc::MSG_PEEK | libc::MSG_DONTWAIT,
            )
        };
        if n == 0 {
            return true;
        }
        if n < 0 {
            let err = io::Error::last_os_error().raw_os_error().unwrap_or(0);
            if err != libc::EAGAIN && err != libc::EWOULDBLOCK && err != libc::EINTR {
                return true;
            }
        }
    }
    false
}

#[cfg(target_os = "linux")]
fn lookup_drops_slot(drops_fd: libc::c_int, key: u32) -> Option<u64> {
    let mut value: u64 = 0;
    // SAFETY: drops_fd is a valid u32->u64 BPF_MAP_TYPE_ARRAY fd (2 entries: 0=drops, 1=truncations).
    let rc = unsafe {
        bpf_map_lookup_elem(
            drops_fd,
            (&key as *const u32).cast(),
            (&mut value as *mut u64).cast(),
        )
    };
    if rc == 0 {
        Some(value)
    } else {
        None
    }
}

/// Loads compiled CO-RE eBPF probes and streams events to host vsock:3.
/// Fails closed unless all 8 probes attach before reporting to the host and before vsock:1 binds.
#[cfg(target_os = "linux")]
pub fn start_ebpf_tracer(bpf_obj_path: &str) -> io::Result<()> {
    let path = if bpf_obj_path.is_empty() {
        DEFAULT_TRACE_OBJ
    } else {
        bpf_obj_path
    };
    let c_path = CString::new(path).map_err(|_| io_error("BPF object path contains NUL"))?;

    let mut host = VsockStream::connect_with_cid_port(VMADDR_CID_HOST, 3)?;

    // SAFETY: c_path is a valid NUL-terminated path; opts is NULL.
    let obj = unsafe { bpf_object__open_file(c_path.as_ptr(), ptr::null()) };
    if is_err_ptr(obj) {
        return Err(io_error(format!(
            "bpf_object__open_file({path}) failed: {}",
            io::Error::last_os_error()
        )));
    }

    // RAII cleanup guard in case any step before moving into the drain thread fails.
    let mut tracer = BpfTracer {
        obj,
        links: Vec::new(),
        rb: ptr::null_mut(),
        drops_fd: -1,
        ctx: ptr::null_mut(),
    };

    // SAFETY: tracer.obj is a valid opened bpf_object.
    let load_rc = unsafe { bpf_object__load(tracer.obj) };
    if load_rc != 0 {
        return Err(io_error(format!(
            "bpf_object__load({path}) failed: rc={load_rc} ({})",
            io::Error::last_os_error()
        )));
    }

    let mut prog = ptr::null_mut();
    loop {
        // SAFETY: tracer.obj is valid; prog is NULL or previously returned program pointer.
        prog = unsafe { bpf_object__next_program(tracer.obj, prog) };
        if prog.is_null() {
            break;
        }
        // SAFETY: prog is a valid loaded bpf_program.
        let link = unsafe { bpf_program__attach(prog) };
        if is_err_ptr(link) {
            let name = unsafe {
                let p = bpf_program__name(prog);
                if p.is_null() {
                    "<unknown>".to_owned()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            return Err(io_error(format!(
                "bpf_program__attach({name}) failed: {}",
                io::Error::last_os_error()
            )));
        }
        tracer.links.push(link);
    }

    let attached = tracer.links.len();
    if attached < EXPECTED_BPF_PROBES {
        return Err(io_error(format!(
            "expected at least {EXPECTED_BPF_PROBES} BPF probes in {path}, only attached {attached}"
        )));
    }

    let find_map_fd = |name: &CStr| -> io::Result<libc::c_int> {
        // SAFETY: tracer.obj is loaded and name is a valid C string.
        let map = unsafe { bpf_object__find_map_by_name(tracer.obj, name.as_ptr()) };
        if is_err_ptr(map) {
            return Err(io_error(format!("BPF map {name:?} not found")));
        }
        // SAFETY: map is a valid bpf_map belonging to loaded tracer.obj.
        let fd = unsafe { bpf_map__fd(map) };
        if fd < 0 {
            return Err(io_error(format!("BPF map {name:?} invalid fd={fd}")));
        }
        Ok(fd)
    };
    let events_fd = find_map_fd(c"events")?;
    tracer.drops_fd = find_map_fd(c"drops")?;

    // Every probe is attached before reporting "Attached N probes" and before vsock:1 binds.
    host.write_all(format!("Attached {attached} probes\n").as_bytes())?;
    host.flush()?;

    let ctx_ptr = Box::into_raw(Box::new(TraceDrainContext {
        host,
        buf: Vec::with_capacity(64 * 1024),
        write_failed: false,
    }));
    tracer.ctx = ctx_ptr;

    // SAFETY: events_fd is a valid BPF_MAP_TYPE_RINGBUF fd; ctx_ptr outlives rb (freed in Drop).
    let rb = unsafe {
        ring_buffer__new(events_fd, ebpf_ringbuf_sample_cb, ctx_ptr.cast(), ptr::null())
    };
    if is_err_ptr(rb) {
        return Err(io_error(format!(
            "ring_buffer__new failed: {}",
            io::Error::last_os_error()
        )));
    }
    tracer.rb = rb;

    thread::spawn(move || drain_ebpf_ringbuf_loop(tracer));
    Ok(())
}

#[cfg(target_os = "linux")]
struct DrainDoneGuard;

#[cfg(target_os = "linux")]
impl Drop for DrainDoneGuard {
    fn drop(&mut self) {
        notify_drain_done();
    }
}

#[cfg(target_os = "linux")]
fn drain_ebpf_ringbuf_loop(mut tracer: BpfTracer) {
    let done_guard = DrainDoneGuard;
    loop {
        // SAFETY: tracer.rb is valid and exclusively owned by this thread.
        let rc = unsafe { ring_buffer__poll(tracer.rb, 100) };
        // SAFETY: tracer.ctx is exclusively accessed on this thread outside ring_buffer__poll.
        let ctx = unsafe { &mut *tracer.ctx };
        if ctx.write_failed || !ctx.flush_buf() {
            drop(tracer);
            drop(done_guard);
            unmount_and_power_off();
        }
        if rc < 0 && rc != -libc::EINTR {
            drop(tracer);
            drop(done_guard);
            unmount_and_power_off();
        }
        if STOP_TRACE.load(SeqCst) {
            break;
        }
        if host_peer_closed(&ctx.host) {
            drop(tracer);
            drop(done_guard);
            unmount_and_power_off();
        }
        // What came is sent. Let what follows gather for 1 ms: in a burst, sending every few events apart costs ten times the CPU.
        if rc > 0 {
            thread::sleep(Duration::from_millis(1));
        }
    }

    // Ordered shutdown barrier: drain residual events from killed commands, detach probes, drain once more.
    // SAFETY: tracer.rb is valid and exclusively owned by this thread.
    unsafe {
        let _ = ring_buffer__poll(tracer.rb, 50);
        for _ in 0..1024 {
            if ring_buffer__poll(tracer.rb, 0) <= 0 {
                break;
            }
        }
    }
    tracer.detach_links();
    unsafe {
        for _ in 0..1024 {
            if ring_buffer__poll(tracer.rb, 0) <= 0 {
                break;
            }
        }
    }

    let drops = lookup_drops_slot(tracer.drops_fd, 0);
    let read_errors = lookup_drops_slot(tracer.drops_fd, 1);
    let truncations = lookup_drops_slot(tracer.drops_fd, 2);

    // SAFETY: ring_buffer__poll is no longer running; this thread exclusively owns tracer.ctx.
    let ctx = unsafe { &mut *tracer.ctx };
    let _ = ctx.host.set_write_timeout(Some(Duration::from_secs(5)));
    let _ = ctx.flush_buf();

    let trailer = format_trace_trailer(drops, read_errors, truncations);
    let _ = ctx.host.write_all(trailer.as_bytes());
    let _ = ctx.host.flush();
    if trailer.contains("INCOMPLETE") {
        eprintln!(
            "TRACE_STATUS INCOMPLETE drops={drops:?} read_errors={read_errors:?} truncations={truncations:?}"
        );
    }

    // Wait for host receive to finish reading everything up to EOF.
    let _ = ctx
        .host
        .shutdown(Shutdown::Write)
        .and_then(|()| ctx.host.set_read_timeout(Some(Duration::from_secs(2))))
        .and_then(|()| ctx.host.read(&mut [0]));

    drop(tracer);
    drop(done_guard);
}

#[cfg(target_os = "linux")]
fn sync_work_fs() -> io::Result<()> {
    let f = File::open("/work")?;
    // SAFETY: syncfs on a valid descriptor owned by this function.
    if unsafe { libc::syncfs(f.as_raw_fd()) } == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(target_os = "linux")]
pub fn run_guest_daemon(bpf_obj_path: &str) -> io::Result<()> {
    start_ebpf_tracer(bpf_obj_path)?;
    let listener = VsockListener::bind_with_cid_port(VMADDR_CID_ANY, 1)?;
    fs::create_dir_all("/tmp/output")?;
    loop {
        let (conn, peer) = match listener.accept() {
            Ok(pair) => pair,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if peer.cid() != VMADDR_CID_HOST {
            drop(conn);
            continue;
        }
        thread::spawn(move || {
            let reply = handle_host_vsock_request(&conn)
                .unwrap_or_else(|e| json!({"rejected": e.to_string()}));
            let _ = (&conn).write_all(format!("{reply}\n").as_bytes());
        });
    }
}

#[cfg(target_os = "linux")]
pub fn handle_host_vsock_request(conn: &VsockStream) -> io::Result<Value> {
    let mut lines = BufReader::new(conn);
    let v = match read_json_line(&mut lines) {
        Ok(v) => v,
        Err(e) => return Ok(json!({"rejected": format!("invalid request json: {e}")})),
    };

    if v["halt"] == true {
        begin_graceful_shutdown();
    }

    if v["sync"] == true {
        return match sync_work_fs() {
            Ok(()) => Ok(json!({"ok": true})),
            Err(e) => Ok(json!({"ok": false, "error": e.to_string()})),
        };
    }

    if v["hold"] == true {
        // Freeze both writable disks until the host hangs up so snapshots capture one coherent instant.
        let disks = match (File::open("/work"), File::open("/scratch")) {
            (Ok(w), Ok(s)) => [w, s],
            (Err(e), _) | (_, Err(e)) => {
                return Ok(json!({"ok": false, "error": format!("open disk for hold: {e}")}));
            }
        };
        // SAFETY: FIFREEZE takes no pointer argument on descriptors owned by this function.
        let held: Vec<_> = disks
            .iter()
            .filter(|d| unsafe { libc::ioctl(d.as_raw_fd(), FIFREEZE, 0) } == 0)
            .collect();
        if held.len() == disks.len() {
            let _ = (&*conn).write_all(b"{\"ok\":true}\n");
            let _ = lines.read(&mut [0]);
        }
        for d in &held {
            // SAFETY: FITHAW takes no pointer argument on descriptors owned by this function.
            unsafe {
                libc::ioctl(d.as_raw_fd(), FITHAW, 0);
            }
        }
        return if held.len() == disks.len() {
            Ok(json!({"ok": true}))
        } else {
            Ok(json!({"ok": false, "error": "its disks could not be held"}))
        };
    }

    if let Some(conv_val) = v.get("conversation").filter(|c| !c.is_null()) {
        let Some(relpath) = conv_val.as_str() else {
            return Ok(json!({"ok": false, "error": "conversation path must be a string"}));
        };
        if !is_valid_relative_subpath(relpath) {
            return Ok(json!({"ok": false, "error": "invalid conversation path"}));
        }
        let Some(offset) = v.get("offset").and_then(Value::as_u64) else {
            return Ok(json!({"ok": false, "error": "missing offset"}));
        };
        let Some(byte_len) = v.get("bytes").and_then(Value::as_u64) else {
            return Ok(json!({"ok": false, "error": "missing bytes"}));
        };
        if byte_len > MAX_JOB_PAYLOAD_BYTES {
            return Ok(json!({"ok": false, "error": "conversation chunk exceeds size limit"}));
        }
        let Ok(n_usize) = usize::try_from(byte_len) else {
            return Ok(json!({"ok": false, "error": "conversation chunk size overflows usize"}));
        };
        let mut body = Vec::with_capacity(n_usize.min(1 << 20));
        let got = match Read::by_ref(&mut lines).take(byte_len).read_to_end(&mut body) {
            Ok(n) => n as u64,
            Err(e) => {
                return Ok(json!({"ok": false, "error": format!("read conversation body: {e}")}));
            }
        };
        if got != byte_len {
            return Ok(json!({"ok": false, "error": "truncated conversation payload"}));
        }
        return match write_conversation_chunk(Path::new("/conversations"), relpath, offset, &body) {
            Ok(new_offset) => Ok(json!({"ok": true, "offset": new_offset})),
            Err(e) => Ok(json!({"ok": false, "error": e.to_string()})),
        };
    }

    if HALTING.load(SeqCst) {
        return Ok(json!({"rejected": "guest is halting"}));
    }
    let req = match parse_command_request(&v) {
        Ok(r) => r,
        Err(reason) => return Ok(json!({"rejected": reason})),
    };

    // Output goes to a regular file, not a pipe, so a background server cannot hold up the reply.
    let path = PathBuf::from(format!("/tmp/output/{}.txt", req.name));
    let file = match OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .mode(0o644)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(&path)
    {
        Ok(f) => f,
        Err(e) => return Ok(json!({"rejected": format!("open output file: {e}")})),
    };
    let stdout_file = match file.try_clone() {
        Ok(f) => f,
        Err(e) => return Ok(json!({"rejected": format!("clone output fd: {e}")})),
    };

    let began = Instant::now();
    let mut c = Command::new(GUEST_SHELL_BIN);
    // Drop to WORK_UID/WORK_GID with NO_NEW_PRIVS and oom_score_adj=0; PID 1 & tracer stay exempt.
    // SAFETY: every syscall inside pre_exec is async-signal-safe and allocates no memory.
    unsafe {
        c.pre_exec(|| {
            let fd = libc::open(
                c"/proc/self/oom_score_adj".as_ptr(),
                libc::O_WRONLY | libc::O_CLOEXEC,
            );
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            let wrote = libc::write(fd, b"0".as_ptr().cast(), 1);
            let write_err = io::Error::last_os_error();
            libc::close(fd);
            if wrote != 1 {
                return Err(write_err);
            }
            if libc::setgroups(0, ptr::null()) != 0
                || libc::setgid(WORK_GID) != 0
                || libc::setuid(WORK_UID) != 0
                || libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0
            {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
    c.arg("-c")
        .arg(req.command)
        .current_dir("/work")
        .process_group(0)
        .env_clear()
        .envs([
            ("PATH", "/work/.local/bin:/usr/local/bin"),
            ("HOME", "/work"),
            ("USER", "work"),
            ("SHELL", GUEST_SHELL_BIN),
            ("SSL_CERT_FILE", "/usr/local/etc/ssl/certs/ca-bundle.crt"),
        ])
        .stdin(Stdio::null())
        .stdout(stdout_file)
        .stderr(file);
    if let Some(turn) = req.board_turn {
        c.env("BOARD_TURN", turn.to_string());
    }

    let child = {
        let mut owned = managed_pids().lock().unwrap();
        if HALTING.load(SeqCst) {
            return Ok(json!({"rejected": "guest is halting"}));
        }
        let child = match c.spawn() {
            Ok(ch) => ch,
            Err(e) => return Ok(json!({"rejected": format!("spawn failed: {e}")})),
        };
        owned.insert(child.id() as i32);
        child
    };

    // Execution has started: any failure from here onward leaves outcome unknown, never rejected.
    let pid = child.id() as i32;
    let wait_res = match req.timeout {
        Some(limit) => wait_process_group_timeout(child, limit),
        None => {
            let mut child = child;
            child.wait().map(|status| (Some(status), false))
        }
    };
    managed_pids().lock().unwrap().remove(&pid);
    let (status, timed_out) = match wait_res {
        Ok(r) => r,
        Err(e) => return Ok(json!({"unknown": format!("wait failed: {e}")})),
    };
    let (output, bytes) = match read_truncated_excerpt(&path) {
        Ok(r) => r,
        Err(e) => return Ok(json!({"unknown": format!("read output failed: {e}")})),
    };
    let exit = status.map(|s| s.code().unwrap_or(128 + s.signal().unwrap_or(0)));
    // A reply means the work is durable on disk, so it outlives a machine killed right after.
    if let Err(e) = sync_work_fs() {
        return Ok(json!({"unknown": format!("sync failed: {e}")}));
    }
    Ok(json!({
        "exit": exit,
        "timed_out": timed_out,
        "output": output,
        "bytes": bytes,
        "ms": began.elapsed().as_millis() as u64,
    }))
}

/// Zero-fork termination of all `WORK_UID` processes directly from PID 1 via `/proc`,
/// ensuring graceful shutdown works even under fork-bomb or OOM pressure.
#[cfg(target_os = "linux")]
pub fn kill_all_work_processes() {
    for _pass in 0..50 {
        let Ok(entries) = fs::read_dir("/proc") else {
            break;
        };
        let mut victims = Vec::new();
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(s) = name.to_str() else { continue };
            let Ok(pid) = s.parse::<i32>() else { continue };
            if pid <= 1 {
                continue;
            }
            let Ok(status) = fs::read_to_string(format!("/proc/{pid}/status")) else {
                continue;
            };
            if proc_status_is_live_uid(&status, WORK_UID) {
                victims.push(pid);
            }
        }
        if victims.is_empty() {
            break;
        }
        // Freeze fork-bombing parents first, then kill unconditionally.
        for &pid in &victims {
            // SAFETY: pid > 1 and verified to belong to WORK_UID.
            unsafe {
                libc::kill(pid, libc::SIGSTOP);
            }
        }
        for &pid in &victims {
            // SAFETY: pid > 1 and verified to belong to WORK_UID.
            unsafe {
                libc::kill(pid, libc::SIGKILL);
            }
        }
        thread::sleep(Duration::from_millis(10));
    }
}

/// Rejects new commands, kills every `WORK_UID` process without forking, waits on the eBPF
/// drain condvar (capped at 30s so a dead host cannot wedge poweroff forever), and powers off.
#[cfg(target_os = "linux")]
pub fn begin_graceful_shutdown() -> ! {
    HALTING.store(true, SeqCst);
    // Barrier: wait for any in-flight command spawn holding `managed_pids()` to complete before scanning `/proc`.
    {
        let _barrier = managed_pids().lock().unwrap();
    }
    kill_all_work_processes();
    STOP_TRACE.store(true, SeqCst);

    let (lock, cvar) = drain_done_signal();
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut done = lock.lock().unwrap();
    while !*done {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        let (guard, wait_res) = cvar.wait_timeout(done, remaining).unwrap();
        done = guard;
        if wait_res.timed_out() {
            break;
        }
    }
    drop(done);
    unmount_and_power_off()
}

/// Closes writable mounts cleanly and switches the guest machine off.
#[cfg(target_os = "linux")]
pub fn unmount_and_power_off() -> ! {
    if POWERING_OFF.swap(true, SeqCst) {
        loop {
            thread::sleep(Duration::from_secs(60));
        }
    }
    HALTING.store(true, SeqCst);
    kill_all_work_processes();
    for dir in ["/tmp", "/var/tmp", "/conversations", "/scratch", "/work"] {
        let dir = CString::new(dir).unwrap();
        for _ in 0..100 {
            // SAFETY: valid NUL-terminated path and no other arguments.
            if unsafe { libc::umount(dir.as_ptr()) } == 0 {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
    }
    // SAFETY: sync and RB_POWER_OFF touch no userspace memory.
    unsafe {
        libc::sync();
        libc::reboot(libc::RB_POWER_OFF);
    }
    std::process::exit(1)
}

#[cfg(target_os = "linux")]
pub fn run_guest_model_cli(args: &[String]) -> io::Result<i32> {
    let parsed = parse_model_cli_args(args)?;
    let safe_dir = if parsed.dir.starts_with('-') {
        Path::new(".").join(parsed.dir)
    } else {
        PathBuf::from(parsed.dir)
    };
    let safe_out = if parsed.out.starts_with('-') {
        Path::new(".").join(parsed.out)
    } else {
        PathBuf::from(parsed.out)
    };
    if !fs::metadata(&safe_dir).map(|m| m.is_dir()).unwrap_or(false) {
        return Err(io_error("input folder does not exist or is not a directory"));
    }
    if let Ok(meta) = fs::symlink_metadata(&safe_out) {
        if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
            return Err(io_error("output path must be a real directory, not a symlink or file"));
        }
    }

    let tar = Command::new("tar")
        .arg("-C")
        .arg(&safe_dir)
        .args([
            "--sort=name",
            "--mtime=@0",
            "--owner=0",
            "--group=0",
            "--numeric-owner",
            "-cf",
            "-",
            ".",
        ])
        .stderr(Stdio::inherit())
        .output()?;
    if !tar.status.success() {
        return Err(io_error("could not read the input folder"));
    }

    let mut list = vec![parsed.which.to_owned(), parsed.script.to_owned()];
    list.extend_from_slice(parsed.rest);
    let conn = VsockStream::connect_with_cid_port(VMADDR_CID_HOST, 2)?;
    write_frame(
        &conn,
        &json!({"args": list, "again": parsed.again, "bytes": tar.stdout.len()}),
        &tar.stdout,
    )?;
    let (head, body) = read_frame(&conn)?;
    if let Some(log) = head["log"].as_str() {
        print!("{log}");
    }
    if head["status"] != "done" {
        eprintln!("model: {}", head["status"].as_str().unwrap_or("no reply"));
        return Ok(75);
    }

    fs::create_dir_all(&safe_out)?;
    if fs::symlink_metadata(&safe_out)?.file_type().is_symlink() {
        return Err(io_error("output path must not be a symlink"));
    }
    let mut t = Command::new("tar")
        .arg("-C")
        .arg(&safe_out)
        .args(["--no-same-owner", "-xf", "-"])
        .stdin(Stdio::piped())
        .spawn()?;
    t.stdin.take().unwrap().write_all(&body)?;
    if !t.wait()?.success() {
        return Err(io_error("could not unpack the result"));
    }
    eprintln!("model: {} s", head["ms"].as_u64().unwrap_or(0) / 1000);
    Ok(head["exit"].as_i64().unwrap_or(75) as i32)
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum BoardCliCommand {
    Help,
    Read {
        after: u64,
    },
    Get {
        i: u64,
        allow_raw_tty: bool,
    },
    Post {
        channel: String,
        file: String,
        key: Option<u64>,
        turn: u64,
    },
}

fn parse_board_u64_arg(label: &str, s: &str) -> io::Result<u64> {
    s.parse::<u64>()
        .map_err(|_| invalid_data_error(format!("invalid {label}: {s}")))
}

fn emit_board_json_err(stderr: &mut impl Write, code: &str, msg: &str) {
    let payload = json!({
        "ok": false,
        "error": code,
        "message": msg,
    });
    if let Ok(s) = to_canonical_json(&payload) {
        let _ = writeln!(stderr, "{s}");
    } else {
        let _ = writeln!(stderr, "{{\"error\":\"internal\",\"ok\":false}}");
    }
    let _ = stderr.flush();
}

/// Parses and validates `board read|get|post|--help` CLI arguments before any file read or dial.
pub(crate) fn parse_board_cli_args(
    args: &[String],
    env_turn: Option<&str>,
) -> io::Result<BoardCliCommand> {
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    match &words[..] {
        [] | ["-h"] | ["--help"] | ["help"] => Ok(BoardCliCommand::Help),
        ["read"] => Ok(BoardCliCommand::Read { after: 0 }),
        ["read", "--after", val] => Ok(BoardCliCommand::Read {
            after: parse_board_u64_arg("--after", val)?,
        }),
        ["read", ..] => Err(io_error("usage: board read [--after <u64>]")),
        ["get", idx_s] => Ok(BoardCliCommand::Get {
            i: parse_board_u64_arg("index", idx_s)?,
            allow_raw_tty: false,
        }),
        ["get", idx_s, "--raw"] | ["get", "--raw", idx_s] => Ok(BoardCliCommand::Get {
            i: parse_board_u64_arg("index", idx_s)?,
            allow_raw_tty: true,
        }),
        ["get", ..] => Err(io_error("usage: board get <i:u64> [--raw]")),
        ["post", channel, file_arg, rest @ ..] => {
            if !is_valid_board_name(channel) {
                return Err(invalid_data_error(format!("invalid channel name: {channel}")));
            }
            if file_arg.is_empty() {
                return Err(invalid_data_error("post file path must not be empty"));
            }
            let mut explicit_key = None;
            let mut explicit_turn = None;
            let mut idx = 0;
            while idx < rest.len() {
                match rest[idx] {
                    "--key" if explicit_key.is_none() && idx + 1 < rest.len() => {
                        explicit_key = Some(parse_board_u64_arg("--key", rest[idx + 1])?);
                        idx += 2;
                    }
                    "--turn" if explicit_turn.is_none() && idx + 1 < rest.len() => {
                        explicit_turn = Some(parse_board_u64_arg("--turn", rest[idx + 1])?);
                        idx += 2;
                    }
                    _ => {
                        return Err(io_error(
                            "usage: board post <channel> <file> [--key <u64>] [--turn <u64>]",
                        ));
                    }
                }
            }
            let turn = match explicit_turn {
                Some(t) => t,
                None => match env_turn {
                    Some(s) if !s.is_empty() => parse_board_u64_arg("BOARD_TURN", s)?,
                    _ => {
                        return Err(invalid_data_error(
                            "missing --turn and BOARD_TURN is not set",
                        ));
                    }
                },
            };
            Ok(BoardCliCommand::Post {
                channel: (*channel).to_owned(),
                file: (*file_arg).to_owned(),
                key: explicit_key,
                turn,
            })
        }
        ["post", ..] => Err(io_error(
            "usage: board post <channel> <file> [--key <u64>] [--turn <u64>]",
        )),
        _ => Err(io_error("invalid board arguments; run 'board --help'")),
    }
}

/// Reads bounded payload (`<= 65537` bytes) BEFORE dialing `vsock:4`.
/// Returns `(declared_bytes, wire_body)`: if `declared_bytes > 65536`, `wire_body` is empty so
/// host `BoardCore` records `Refused { TooLarge }` cleanly without moving unbounded bytes.
pub(crate) fn read_post_payload_from(
    file_arg: &str,
    stdin: &mut impl Read,
) -> io::Result<(u64, Vec<u8>)> {
    if file_arg == "-" {
        let mut body = Vec::new();
        Read::by_ref(stdin)
            .take(MAX_BOARD_BODY_BYTES.saturating_add(1))
            .read_to_end(&mut body)?;
        let len = body.len() as u64;
        if len > MAX_BOARD_BODY_BYTES {
            return Ok((len, Vec::new()));
        }
        return Ok((len, body));
    }
    let f = File::open(file_arg)?;
    let meta = f.metadata()?;
    if meta.is_file() && meta.len() > MAX_BOARD_BODY_BYTES {
        return Ok((meta.len(), Vec::new()));
    }
    let mut body = Vec::new();
    f.take(MAX_BOARD_BODY_BYTES.saturating_add(1))
        .read_to_end(&mut body)?;
    let len = body.len() as u64;
    if len > MAX_BOARD_BODY_BYTES {
        return Ok((len, Vec::new()));
    }
    Ok((len, body))
}

struct BoardRawReply {
    header_line: Vec<u8>,
    header_val: Value,
    ok: bool,
    body: Vec<u8>,
}

fn read_board_wire_reply(stream: impl Read) -> io::Result<BoardRawReply> {
    let mut reader = BufReader::new(stream);
    let mut header_line = Vec::new();
    reader
        .by_ref()
        .take(MAX_BOARD_REPLY_BYTES)
        .read_until(b'\n', &mut header_line)?;
    if header_line.is_empty() || !header_line.ends_with(b"\n") {
        return Err(invalid_data_error(
            "board reply header missing newline or exceeded 128 KiB limit",
        ));
    }
    let header_body = &header_line[..header_line.len() - 1];
    if header_body.contains(&b'\r') {
        return Err(invalid_data_error("board reply header contains CR"));
    }
    let header_str = std::str::from_utf8(header_body)
        .map_err(|_| invalid_data_error("board reply header is not valid UTF-8"))?;
    let header_val = parse_strict_json(header_str)?;
    let obj = header_val
        .as_object()
        .ok_or_else(|| invalid_data_error("board reply header must be a JSON object"))?;
    let ok = obj
        .get("ok")
        .and_then(Value::as_bool)
        .ok_or_else(|| invalid_data_error("board reply missing boolean 'ok'"))?;
    let body_bytes = obj
        .get("bytes")
        .and_then(Value::as_u64)
        .ok_or_else(|| invalid_data_error("board reply missing unsigned 'bytes'"))?;
    if (header_line.len() as u64).saturating_add(body_bytes) > MAX_BOARD_REPLY_BYTES {
        return Err(invalid_data_error(
            "board reply exceeds 128 KiB total frame ceiling",
        ));
    }
    if !ok {
        if body_bytes != 0 {
            return Err(invalid_data_error(
                "board error reply must have zero body bytes",
            ));
        }
        if obj.get("error").and_then(Value::as_str).is_none() {
            return Err(invalid_data_error("board error reply missing 'error' code"));
        }
    }
    let mut body = if body_bytes > 0 {
        Vec::with_capacity((body_bytes as usize).min(MAX_BOARD_BODY_BYTES as usize))
    } else {
        Vec::new()
    };
    if body_bytes > 0 {
        let got = reader.by_ref().take(body_bytes).read_to_end(&mut body)? as u64;
        if got != body_bytes {
            return Err(invalid_data_error(format!(
                "truncated board reply body: expected {body_bytes} bytes, got {got}"
            )));
        }
    }
    Ok(BoardRawReply {
        header_line,
        header_val,
        ok,
        body,
    })
}

fn exchange_board_wire_frame<S: Read + Write>(
    mut stream: S,
    header: &[u8],
    body: &[u8],
) -> io::Result<BoardRawReply> {
    stream.write_all(header)?;
    if !body.is_empty() {
        stream.write_all(body)?;
    }
    stream.flush()?;
    read_board_wire_reply(stream)
}

pub(crate) fn execute_board_cli<S: Read + Write>(
    cmd: BoardCliCommand,
    stdin: &mut impl Read,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
    stdout_is_tty: bool,
    dial: impl FnOnce() -> io::Result<S>,
) -> io::Result<i32> {
    match cmd {
        BoardCliCommand::Help => {
            writeln!(stdout, "{BOARD_HELP_TEXT}")?;
            stdout.flush()?;
            Ok(0)
        }
        BoardCliCommand::Read { after } => {
            let hdr = BoardWireRequest::Read { after }.encode_header_line()?;
            let stream = dial()?;
            let reply = exchange_board_wire_frame(stream, &hdr, b"")?;
            if reply.ok {
                if !reply.body.is_empty() {
                    return Err(invalid_data_error(
                        "board read reply had unexpected body bytes",
                    ));
                }
                if !reply.header_val["entries"].is_array()
                    || !reply.header_val["turn"].is_u64()
                    || !reply.header_val["write"].is_array()
                {
                    return Err(invalid_data_error(
                        "board read reply missing expected fields",
                    ));
                }
                if let Some(rest) = reply.header_line.strip_prefix(b"{\"bytes\":0,") {
                    stdout.write_all(b"{")?;
                    stdout.write_all(rest)?;
                } else {
                    let mut obj = reply.header_val.as_object().cloned().unwrap_or_default();
                    obj.remove("bytes");
                    let s = to_canonical_json(&Value::Object(obj))?;
                    stdout.write_all(s.as_bytes())?;
                    stdout.write_all(b"\n")?;
                }
                stdout.flush()?;
                Ok(0)
            } else {
                stdout.write_all(&reply.header_line)?;
                stdout.flush()?;
                Ok(1)
            }
        }
        BoardCliCommand::Get { i, allow_raw_tty } => {
            // Refuse raw peer bytes to a TTY unless `--raw` is explicit BEFORE dialing vsock:4!
            if !allow_raw_tty && stdout_is_tty {
                emit_board_json_err(
                    stderr,
                    "tty_refused",
                    "stdout is a terminal; redirect to a file (get I > FILE) or pass --raw",
                );
                return Ok(1);
            }
            let hdr = BoardWireRequest::Get { i }.encode_header_line()?;
            let stream = dial()?;
            let reply = exchange_board_wire_frame(stream, &hdr, b"")?;
            if reply.ok {
                if reply.body.is_empty() || reply.body.len() as u64 > MAX_BOARD_BODY_BYTES {
                    return Err(invalid_data_error(
                        "board get reply body length out of range (1..=65536)",
                    ));
                }
                stdout.write_all(&reply.body)?;
                stdout.flush()?;
                Ok(0)
            } else {
                stderr.write_all(&reply.header_line)?;
                stderr.flush()?;
                Ok(1)
            }
        }
        BoardCliCommand::Post {
            channel,
            file,
            key: explicit_key,
            turn,
        } => {
            // Read bounded payload (<= 65537 B) BEFORE dialing vsock:4!
            let (declared_bytes, wire_body) = read_post_payload_from(&file, stdin)?;
            let key = match explicit_key {
                Some(k) => k,
                None if declared_bytes > MAX_BOARD_BODY_BYTES => {
                    derived_post_key(&channel, &declared_bytes.to_le_bytes())
                }
                None => derived_post_key(&channel, &wire_body),
            };
            let hdr = BoardWireRequest::Post {
                channel,
                key,
                turn,
                bytes: declared_bytes,
            }
            .encode_header_line()?;
            let stream = dial()?;
            let reply = exchange_board_wire_frame(stream, &hdr, &wire_body)?;
            if reply.ok {
                if !reply.body.is_empty() {
                    return Err(invalid_data_error(
                        "board post reply had unexpected body bytes",
                    ));
                }
                if declared_bytes == 0 || declared_bytes > MAX_BOARD_BODY_BYTES {
                    return Err(invalid_data_error(
                        "board server accepted out-of-range post payload",
                    ));
                }
                if reply.header_val.get("key").and_then(Value::as_u64) != Some(key) {
                    return Err(invalid_data_error(
                        "board post reply key did not match request key",
                    ));
                }
                let out = to_canonical_json(&json!({
                    "ok": true,
                    "key": key,
                    "bytes": declared_bytes,
                    "sha256": encode_hex(&sha256(&wire_body)),
                }))?;
                writeln!(stdout, "{out}")?;
                stdout.flush()?;
                Ok(0)
            } else {
                stdout.write_all(&reply.header_line)?;
                stdout.flush()?;
                Ok(1)
            }
        }
    }
}

#[cfg(target_os = "linux")]
pub fn run_guest_board_cli(args: &[String]) -> io::Result<i32> {
    let env_turn = std::env::var("BOARD_TURN").ok();
    // SAFETY: isatty on STDOUT_FILENO is a pure POSIX query with no pointer arguments.
    let stdout_is_tty = unsafe { libc::isatty(libc::STDOUT_FILENO) != 0 };
    let mut stdin = io::stdin().lock();
    let mut stdout = io::stdout().lock();
    let mut stderr = io::stderr().lock();
    let res = parse_board_cli_args(args, env_turn.as_deref()).and_then(|cmd| {
        execute_board_cli(
            cmd,
            &mut stdin,
            &mut stdout,
            &mut stderr,
            stdout_is_tty,
            || VsockStream::connect_with_cid_port(VMADDR_CID_HOST, BOARD_VSOCK_PORT),
        )
    });
    match res {
        Ok(code) => Ok(code),
        Err(e) => {
            emit_board_json_err(&mut stderr, "error", &e.to_string());
            Ok(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lab_primitives::{
        board::{
            parse_wire_request_header, BoardErrorCode, BoardLimits, BoardWireReply, ReadEntryJson,
        },
        WORK_UID,
    };
    use std::os::unix::{fs::symlink, net::UnixStream};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::thread;

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "lab-guest-test-{label}-{}-{seq}",
                std::process::id()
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

    #[test]
    fn format_trace_event_matches_boundary_and_prevents_forging() {
        let mut out = Vec::new();
        let mut data = [0u8; TRACE_EVENT_DATA_BYTES];
        let true_argv = b"/usr/local/bin/true\0";
        data[..true_argv.len()].copy_from_slice(true_argv);
        let base = TraceEvent {
            ts_ns: 123456789,
            pid: 42,
            uid: WORK_UID,
            code_or_port: 0,
            daddr_v4: 0,
            data_len: true_argv.len() as u16,
            kind: TRACE_EVENT_EXEC,
            is_cut: 0,
            _pad: [0; 4],
            data,
        };
        format_trace_event(&mut out, &base);
        let line = String::from_utf8(out.clone()).unwrap();
        assert_eq!(line, "123456789 42 exec /usr/local/bin/true\\x00\n");
        assert!(line.trim_end().ends_with(r"exec /usr/local/bin/true\x00"));

        out.clear();
        let uname_argv = b"/usr/local/bin/uname\0-a\0";
        data[..uname_argv.len()].copy_from_slice(uname_argv);
        let ev2 = TraceEvent {
            data_len: uname_argv.len() as u16,
            data,
            ..base
        };
        format_trace_event(&mut out, &ev2);
        assert_eq!(
            String::from_utf8(out.clone()).unwrap(),
            "123456789 42 exec /usr/local/bin/uname\\x00-a\\x00\n"
        );

        // Newlines and backslashes in untrusted paths or argv are escaped so lines cannot be forged.
        out.clear();
        let forged = b"/work/x\\y\nDROPS 0\nTRACE_EOF\n";
        data[..forged.len()].copy_from_slice(forged);
        let ev3 = TraceEvent {
            kind: TRACE_EVENT_OPEN,
            data_len: forged.len() as u16,
            data,
            ..base
        };
        format_trace_event(&mut out, &ev3);
        let line3 = String::from_utf8(out.clone()).unwrap();
        assert_eq!(line3.lines().count(), 1);
        assert!(!line3.lines().any(|l| l == "DROPS 0" || l == "TRACE_EOF"));
        assert_eq!(
            line3,
            "123456789 42 open /work/x\\x5cy\\x0aDROPS 0\\x0aTRACE_EOF\\x0a\n"
        );

        // A line that was cut short says so, and can't be made to say so.
        for (is_cut, data, line) in [(1, b"ab  ", "42 exec ab\\...\n"), (0, b"\\...", "42 exec \\x5c...\n")] {
            out.clear();
            let len = data.iter().position(|&b| b == b' ').unwrap_or(4);
            let mut bytes = [0u8; TRACE_EVENT_DATA_BYTES];
            bytes[..4].copy_from_slice(data);
            let ev = TraceEvent { data_len: len as u16, is_cut, data: bytes, ..base };
            format_trace_event(&mut out, &ev);
            let got = String::from_utf8(out.clone()).unwrap();
            assert!(got.ends_with(line), "{got:?} isn't {line:?}");
        }

        out.clear();
        let ev4 = TraceEvent {
            kind: TRACE_EVENT_TCP,
            code_or_port: 80,
            daddr_v4: u32::from_ne_bytes([203, 0, 113, 10]),
            data_len: 0,
            ..base
        };
        format_trace_event(&mut out, &ev4);
        assert_eq!(
            String::from_utf8(out.clone()).unwrap(),
            "123456789 42 tcp 203.0.113.10:80\n"
        );

        out.clear();
        format_trace_event(
            &mut out,
            &TraceEvent {
                kind: TRACE_EVENT_EXIT,
                code_or_port: 768,
                ..base
            },
        );
        format_trace_event(
            &mut out,
            &TraceEvent {
                kind: TRACE_EVENT_UDP,
                ..base
            },
        );
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "123456789 42 exit 768\n123456789 42 udp\n"
        );
    }

    #[test]
    fn format_trace_trailer_is_honest_on_drops_truncations_and_lookup_failures() {
        assert_eq!(
            format_trace_trailer(Some(0), Some(0), Some(0)),
            "DROPS 0\nREAD_ERRORS 0\nTRUNCATIONS 0\nTRACE_STATUS OK\nTRACE_EOF\n"
        );
        assert_eq!(
            format_trace_trailer(Some(5), Some(0), Some(0)),
            "DROPS 5\nREAD_ERRORS 0\nTRUNCATIONS 0\nTRACE_STATUS INCOMPLETE\nTRACE_EOF\n"
        );
        assert_eq!(
            format_trace_trailer(Some(0), Some(2), Some(0)),
            "DROPS 0\nREAD_ERRORS 2\nTRUNCATIONS 0\nTRACE_STATUS INCOMPLETE\nTRACE_EOF\n"
        );
        assert_eq!(
            format_trace_trailer(Some(0), Some(0), Some(3)),
            "DROPS 0\nREAD_ERRORS 0\nTRUNCATIONS 3\nTRACE_STATUS OK\nTRACE_EOF\n"
        );
        // Never fake DROPS 0 when BPF lookup fails!
        let lookup_err = format_trace_trailer(None, Some(0), Some(0));
        assert!(!lookup_err.contains("DROPS 0"));
        assert_eq!(
            lookup_err,
            "DROPS UNKNOWN\nREAD_ERRORS 0\nTRUNCATIONS 0\nTRACE_STATUS INCOMPLETE\nTRACE_EOF\n"
        );
        assert_eq!(
            format_trace_trailer(None, None, None),
            "DROPS UNKNOWN\nREAD_ERRORS UNKNOWN\nTRUNCATIONS UNKNOWN\nTRACE_STATUS INCOMPLETE\nTRACE_EOF\n"
        );
    }

    #[test]
    fn parse_proc_status_uid_and_live_filter_work_on_real_status_format() {
        let work_running = "Name:\tbash\nUmask:\t0022\nState:\tS (sleeping)\nTgid:\t42\nPid:\t42\nPPid:\t1\nUid:\t4000\t4000\t4000\t4000\nGid:\t4000\t4000\t4000\t4000\n";
        assert_eq!(parse_proc_status_uid(work_running), Some((4000, 4000)));
        assert!(proc_status_is_live_uid(work_running, WORK_UID));

        let work_zombie = "Name:\tbash\nState:\tZ (zombie)\nPid:\t43\nPPid:\t1\nUid:\t4000\t4000\t4000\t4000\n";
        assert_eq!(parse_proc_status_uid(work_zombie), Some((4000, 4000)));
        assert!(!proc_status_is_live_uid(work_zombie, WORK_UID));

        let root_proc = "Name:\tlab-guest\nState:\tS (sleeping)\nPid:\t1\nPPid:\t0\nUid:\t0\t0\t0\t0\n";
        assert_eq!(parse_proc_status_uid(root_proc), Some((0, 0)));
        assert!(!proc_status_is_live_uid(root_proc, WORK_UID));

        let mixed_euid = "Name:\thelper\nState:\tR (running)\nUid:\t0\t4000\t4000\t4000\n";
        assert_eq!(parse_proc_status_uid(mixed_euid), Some((0, 4000)));
        assert!(proc_status_is_live_uid(mixed_euid, WORK_UID));

        assert_eq!(parse_proc_status_uid("Name:\tcorrupt\n"), None);
        assert!(!proc_status_is_live_uid("Name:\tcorrupt\n", WORK_UID));
    }

    #[test]
    fn parse_command_request_validates_fields_and_rejects_bad_inputs() {
        let ok_json = json!({"command": "echo hi", "name": "a-1", "timeout": 30});
        let ok = parse_command_request(&ok_json).unwrap();
        assert_eq!(ok.command, "echo hi");
        assert_eq!(ok.name, "a-1");
        assert_eq!(ok.timeout, Some(Duration::from_secs(30)));
        assert_eq!(ok.board_turn, None);

        // Omitted timeout defaults to 120s; omitted or null board_turn yields None (solo parity).
        let default_json = json!({"command": "true", "name": "a-2"});
        let default_t = parse_command_request(&default_json).unwrap();
        assert_eq!(default_t.timeout, Some(Duration::from_secs(120)));
        assert_eq!(default_t.board_turn, None);

        let null_turn_json = json!({"command": "true", "name": "a-2", "board_turn": null});
        assert_eq!(parse_command_request(&null_turn_json).unwrap().board_turn, None);

        // Valid board_turn bounds: 1..=100.
        for valid_turn in [1u64, 2, 50, 100] {
            let bt_json = json!({"command": "board read", "name": "a-1", "board_turn": valid_turn});
            assert_eq!(parse_command_request(&bt_json).unwrap().board_turn, Some(valid_turn),
                "guest lost board turn");
        }

        // Invalid board_turn values are rejected before execution.
        for bad_turn in [
            json!(0),
            json!(101),
            json!(-1),
            json!(1.5),
            json!("1"),
            json!(true),
            json!([]),
            json!({}),
        ] {
            let bad = json!({"command": "true", "name": "a-1", "board_turn": bad_turn});
            assert!(
                parse_command_request(&bad).is_err(),
                "expected rejection for board_turn={bad_turn}"
            );
        }

        // Explicit no_timeout (host-only for cli="shell") yields unbounded execution.
        let unbounded_json = json!({"command": "model ...", "name": "s-1", "no_timeout": true});
        let unbounded = parse_command_request(&unbounded_json).unwrap();
        assert_eq!(unbounded.timeout, None);

        // Invalid timeout / no_timeout values are rejected before execution.
        assert!(parse_command_request(&json!({"command": "true", "name": "a-1", "timeout": 0})).is_err());
        assert!(parse_command_request(&json!({"command": "true", "name": "a-1", "timeout": 3601})).is_err());
        assert!(parse_command_request(&json!({"command": "true", "name": "a-1", "timeout": "30"})).is_err());
        assert!(parse_command_request(&json!({"command": "true", "name": "a-1", "timeout": -5})).is_err());
        assert!(parse_command_request(&json!({"command": "true", "name": "a-1", "no_timeout": "yes"})).is_err());
        assert!(parse_command_request(&json!({"command": "true", "name": "a-1", "no_timeout": true, "timeout": 30})).is_err());

        // Path traversal in output name is rejected.
        assert!(parse_command_request(&json!({"command": "true", "name": "../evil"})).is_err());
        assert!(parse_command_request(&json!({"command": "true", "name": "a/b"})).is_err());
        assert!(parse_command_request(&json!({"name": "a-1"})).is_err());
    }

    #[test]
    fn write_conversation_chunk_is_restart_idempotent_and_rejects_symlinks() {
        let root = TempDir::new("conv");
        let outside = TempDir::new("outside");

        // Positional write creates nested directories and advances offset.
        let off1 = write_conversation_chunk(&root.0, "a/before/1.jsonl", 0, b"hello ").unwrap();
        assert_eq!(off1, 6);
        let off2 = write_conversation_chunk(&root.0, "a/before/1.jsonl", off1, b"world\n").unwrap();
        assert_eq!(off2, 12);
        assert_eq!(
            std::fs::read(root.0.join("a/before/1.jsonl")).unwrap(),
            b"hello world\n"
        );

        // Replaying the same offset after a host restart does NOT duplicate bytes!
        let replay = write_conversation_chunk(&root.0, "a/before/1.jsonl", 6, b"world\n").unwrap();
        assert_eq!(replay, 12);
        assert_eq!(
            std::fs::read(root.0.join("a/before/1.jsonl")).unwrap(),
            b"hello world\n"
        );

        // Path traversal rejected.
        assert!(write_conversation_chunk(&root.0, "../escape.txt", 0, b"x").is_err());
        assert!(write_conversation_chunk(&root.0, "/etc/passwd", 0, b"x").is_err());
        assert!(write_conversation_chunk(&root.0, "a//b", 0, b"x").is_err());

        // Symlink in parent component rejected.
        symlink(&outside.0, root.0.join("symdir")).unwrap();
        assert!(write_conversation_chunk(&root.0, "symdir/evil.txt", 0, b"x").is_err());

        // Symlink at target file rejected.
        let outside_file = outside.0.join("victim.txt");
        std::fs::write(&outside_file, b"keep").unwrap();
        symlink(&outside_file, root.0.join("a/link.txt")).unwrap();
        assert!(write_conversation_chunk(&root.0, "a/link.txt", 0, b"pwn").is_err());
        assert_eq!(std::fs::read(&outside_file).unwrap(), b"keep");
    }

    #[test]
    fn parse_model_cli_args_preserves_cli_and_validates_paths() {
        let args: Vec<String> = ["in", "out", "base", "s.py", "--flag"]
            .into_iter()
            .map(String::from)
            .collect();
        let parsed = parse_model_cli_args(&args).unwrap();
        assert_eq!(parsed.again, 0);
        assert_eq!(parsed.dir, "in");
        assert_eq!(parsed.out, "out");
        assert_eq!(parsed.which, "base");
        assert_eq!(parsed.script, "s.py");
        assert_eq!(parsed.rest, &["--flag".to_owned()]);

        let again_args: Vec<String> = ["--again", "3", "/work/job", "/work/out", "both", "./sub/job.py"]
            .into_iter()
            .map(String::from)
            .collect();
        let parsed2 = parse_model_cli_args(&again_args).unwrap();
        assert_eq!(parsed2.again, 3);
        assert_eq!(parsed2.which, "both");
        assert_eq!(parsed2.script, "sub/job.py");

        // Valid pair:<ckptA>:<ckptB> forms accepted.
        for valid_pair in [
            "pair:base:post",
            "pair:exp01-step500:base",
            "pair:run_1.v2:run_2.v3",
            "pair:base:base",
        ] {
            let pair_args: Vec<String> = ["in", "out", valid_pair, "cmp.py"]
                .into_iter()
                .map(String::from)
                .collect();
            let parsed_pair = parse_model_cli_args(&pair_args).unwrap();
            assert_eq!(parsed_pair.which, valid_pair);
            assert_eq!(parsed_pair.script, "cmp.py");
        }

        // Reject invalid checkpoint, malformed/traversing pair:, or path-traversing script.
        for bad_model in [
            "none",
            "pair:",
            "pair:base",
            "pair:base:",
            "pair::post",
            "pair:base:post:extra",
            "pair:base:../evil",
            "pair:../evil:post",
            "pair:base:none",
            "pair:base:both",
            "pair:Upper:post",
            "pair:-flag:post",
            "pair:a..b:post",
            "pair:a/b:post",
        ] {
            let bad_ckpt: Vec<String> = ["in", "out", bad_model, "s.py"]
                .into_iter()
                .map(String::from)
                .collect();
            assert!(
                parse_model_cli_args(&bad_ckpt).is_err(),
                "expected rejection for model={bad_model:?}"
            );
        }

        let bad_script: Vec<String> = ["in", "out", "base", "../evil.py"].into_iter().map(String::from).collect();
        assert!(parse_model_cli_args(&bad_script).is_err());
    }

    #[test]
    fn err_ptr_detects_null_and_linux_err_ptrs() {
        assert!(is_err_ptr(std::ptr::null::<u8>()));
        assert!(is_err_ptr((-1isize) as usize as *const u8));
        assert!(is_err_ptr((-4095isize) as usize as *const u8));
        let x: u8 = 0;
        assert!(!is_err_ptr(&x as *const u8));
    }

    #[test]
    fn board_constants_match_primitives_defaults() {
        assert_eq!(MAX_BOARD_BODY_BYTES, BoardLimits::default().max_body_bytes);
        assert_eq!(MAX_BOARD_TURN, 100);
        assert_eq!(BOARD_VSOCK_PORT, 4);
    }

    #[test]
    fn parse_board_cli_args_covers_valid_and_invalid_invocations() {
        let s = |xs: &[&str]| -> Vec<String> { xs.iter().map(|&x| x.to_owned()).collect() };

        for h in [&[][..], &["-h"], &["--help"], &["help"]] {
            assert_eq!(parse_board_cli_args(&s(h), None).unwrap(), BoardCliCommand::Help);
        }

        assert_eq!(
            parse_board_cli_args(&s(&["read"]), None).unwrap(),
            BoardCliCommand::Read { after: 0 }
        );
        assert_eq!(
            parse_board_cli_args(&s(&["read", "--after", "12"]), None).unwrap(),
            BoardCliCommand::Read { after: 12 }
        );
        assert!(parse_board_cli_args(&s(&["read", "--after"]), None).is_err());
        assert!(parse_board_cli_args(&s(&["read", "--after", "-1"]), None).is_err());
        assert!(parse_board_cli_args(&s(&["read", "extra"]), None).is_err());

        assert_eq!(
            parse_board_cli_args(&s(&["get", "3"]), None).unwrap(),
            BoardCliCommand::Get {
                i: 3,
                allow_raw_tty: false,
            }
        );
        assert_eq!(
            parse_board_cli_args(&s(&["get", "3", "--raw"]), None).unwrap(),
            BoardCliCommand::Get {
                i: 3,
                allow_raw_tty: true,
            }
        );
        assert_eq!(
            parse_board_cli_args(&s(&["get", "--raw", "3"]), None).unwrap(),
            BoardCliCommand::Get {
                i: 3,
                allow_raw_tty: true,
            }
        );
        assert!(parse_board_cli_args(&s(&["get"]), None).is_err());
        assert!(parse_board_cli_args(&s(&["get", "--raw"]), None).is_err());
        assert!(parse_board_cli_args(&s(&["get", "abc"]), None).is_err());

        // `post` defaults `--turn` from BOARD_TURN env var; explicit `--turn` overrides it.
        assert_eq!(
            parse_board_cli_args(&s(&["post", "notes", "msg.txt"]), Some("4")).unwrap(),
            BoardCliCommand::Post {
                channel: "notes".into(),
                file: "msg.txt".into(),
                key: None,
                turn: 4,
            }
        );
        assert_eq!(
            parse_board_cli_args(
                &s(&["post", "notes", "-", "--turn", "7", "--key", "99"]),
                Some("4"),
            )
            .unwrap(),
            BoardCliCommand::Post {
                channel: "notes".into(),
                file: "-".into(),
                key: Some(99),
                turn: 7,
            }
        );
        assert_eq!(
            parse_board_cli_args(
                &s(&["post", "notes", "f", "--key", "11", "--turn", "2"]),
                None,
            )
            .unwrap(),
            BoardCliCommand::Post {
                channel: "notes".into(),
                file: "f".into(),
                key: Some(11),
                turn: 2,
            }
        );

        // Missing turn (no --turn and no/empty BOARD_TURN), bad BOARD_TURN, bad channel, duplicate flags rejected.
        assert!(parse_board_cli_args(&s(&["post", "notes", "f"]), None).is_err());
        assert!(parse_board_cli_args(&s(&["post", "notes", "f"]), Some("")).is_err());
        assert!(parse_board_cli_args(&s(&["post", "notes", "f"]), Some("bad")).is_err());
        assert!(parse_board_cli_args(&s(&["post", "BAD!", "f", "--turn", "1"]), None).is_err());
        assert!(parse_board_cli_args(&s(&["post", "notes", "", "--turn", "1"]), None).is_err());
        assert!(
            parse_board_cli_args(&s(&["post", "notes", "f", "--key", "1", "--key", "2", "--turn", "1"]), None)
                .is_err()
        );
        assert!(
            parse_board_cli_args(&s(&["post", "notes", "f", "--turn", "1", "--turn", "2"]), None)
                .is_err()
        );
        assert!(parse_board_cli_args(&s(&["watch"]), None).is_err());
    }

    #[test]
    fn board_help_and_tty_refusal_never_dial_transport() {
        // 1. `--help` prints factual help and never dials.
        let dialed = AtomicBool::new(false);
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let rc = execute_board_cli(
            BoardCliCommand::Help,
            &mut io::empty(),
            &mut stdout,
            &mut stderr,
            true,
            || -> io::Result<UnixStream> {
                dialed.store(true, Ordering::SeqCst);
                Err(io_error("must not dial on --help"))
            },
        )
        .unwrap();
        assert_eq!(rc, 0);
        assert!(!dialed.load(Ordering::SeqCst));
        let help = String::from_utf8(stdout).unwrap();
        assert!(help.contains("30,000 bytes"));
        assert!(help.contains("quote its sha256"));
        assert!(help.contains("BOARD_TURN"));

        // 2. `get I` with TTY stdout and without `--raw` refuses BEFORE dialing!
        let dialed = AtomicBool::new(false);
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let rc = execute_board_cli(
            BoardCliCommand::Get {
                i: 1,
                allow_raw_tty: false,
            },
            &mut io::empty(),
            &mut stdout,
            &mut stderr,
            true,
            || -> io::Result<UnixStream> {
                dialed.store(true, Ordering::SeqCst);
                Err(io_error("must not dial when refusing TTY"))
            },
        )
        .unwrap();
        assert_eq!(rc, 1);
        assert!(!dialed.load(Ordering::SeqCst));
        assert!(stdout.is_empty());
        let err_v = parse_strict_json(std::str::from_utf8(&stderr).unwrap().trim()).unwrap();
        assert_eq!(err_v["ok"], false);
        assert_eq!(err_v["error"], "tty_refused");
    }

    #[test]
    fn board_read_get_and_post_wire_round_trip_over_unix_socketpair() {
        let dir = TempDir::new("board-wire");

        // 1. `read --after 2` -> wire request matches `rsc-board/1`; stdout omits wire `"bytes":0`.
        let (client, mut server) = UnixStream::pair().unwrap();
        let sample_sha = sha256(b"peer-hello");
        let server_t = thread::spawn(move || {
            let mut line = Vec::new();
            BufReader::new(&mut server).read_until(b'\n', &mut line).unwrap();
            assert_eq!(
                parse_wire_request_header(&line).unwrap(),
                BoardWireRequest::Read { after: 2 }
            );
            let reply = BoardWireReply::Read {
                turn: 3,
                write: vec!["notes"],
                entries: vec![ReadEntryJson {
                    i: 3,
                    from: "peer",
                    channel: "findings",
                    bytes: 10,
                    sha256: sample_sha,
                }],
            }
            .encode_header()
            .unwrap();
            server.write_all(&reply).unwrap();
            server.flush().unwrap();
        });
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let rc = execute_board_cli(
            BoardCliCommand::Read { after: 2 },
            &mut io::empty(),
            &mut stdout,
            &mut stderr,
            false,
            || Ok(client),
        )
        .unwrap();
        server_t.join().unwrap();
        assert_eq!(rc, 0);
        assert!(stderr.is_empty());
        let read_v = parse_strict_json(std::str::from_utf8(&stdout).unwrap().trim()).unwrap();
        assert!(read_v.get("bytes").is_none(), "read output must omit wire bytes:0: {read_v}");
        assert_eq!(read_v["ok"], true);
        assert_eq!(read_v["turn"], 3);
        assert_eq!(read_v["write"][0], "notes");
        assert_eq!(read_v["entries"][0]["i"], 3);
        assert_eq!(read_v["entries"][0]["sha256"], encode_hex(&sample_sha));

        // 2. `get 3 --raw` (even with `stdout_is_tty = true`) returns exact raw binary bytes.
        let raw_payload = b"\x00\xffbinary\npayload\r\n";
        let (client, mut server) = UnixStream::pair().unwrap();
        let server_t = thread::spawn(move || {
            let mut line = Vec::new();
            BufReader::new(&mut server).read_until(b'\n', &mut line).unwrap();
            assert_eq!(
                parse_wire_request_header(&line).unwrap(),
                BoardWireRequest::Get { i: 3 }
            );
            let reply = BoardWireReply::Get {
                body_bytes: raw_payload.len() as u64,
            }
            .encode_header()
            .unwrap();
            server.write_all(&reply).unwrap();
            server.write_all(raw_payload).unwrap();
            server.flush().unwrap();
        });
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let rc = execute_board_cli(
            BoardCliCommand::Get {
                i: 3,
                allow_raw_tty: true,
            },
            &mut io::empty(),
            &mut stdout,
            &mut stderr,
            true,
            || Ok(client),
        )
        .unwrap();
        server_t.join().unwrap();
        assert_eq!(rc, 0);
        assert_eq!(stdout, raw_payload);
        assert!(stderr.is_empty());

        // 3. `get 99` server error writes JSON to stderr (never polluting stdout!).
        let (client, mut server) = UnixStream::pair().unwrap();
        let server_t = thread::spawn(move || {
            let mut line = Vec::new();
            BufReader::new(&mut server).read_until(b'\n', &mut line).unwrap();
            let reply = BoardWireReply::Error(BoardErrorCode::Invalid)
                .encode_header()
                .unwrap();
            server.write_all(&reply).unwrap();
            server.flush().unwrap();
        });
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let rc = execute_board_cli(
            BoardCliCommand::Get {
                i: 99,
                allow_raw_tty: false,
            },
            &mut io::empty(),
            &mut stdout,
            &mut stderr,
            false,
            || Ok(client),
        )
        .unwrap();
        server_t.join().unwrap();
        assert_eq!(rc, 1);
        assert!(stdout.is_empty());
        let get_err = parse_strict_json(std::str::from_utf8(&stderr).unwrap().trim()).unwrap();
        assert_eq!(get_err["error"], "invalid");

        // 4. `post notes <file>` with default derived key & BOARD_TURN prints `{bytes, key, ok, sha256}`.
        let msg_path = dir.0.join("post.bin");
        let msg_bytes = b"exact\x00post-bytes\n";
        std::fs::write(&msg_path, msg_bytes).unwrap();
        let expected_key = derived_post_key("notes", msg_bytes);
        let expected_sha = encode_hex(&sha256(msg_bytes));

        let (client, mut server) = UnixStream::pair().unwrap();
        let server_t = thread::spawn(move || {
            let mut br = BufReader::new(&mut server);
            let mut line = Vec::new();
            br.read_until(b'\n', &mut line).unwrap();
            assert_eq!(
                parse_wire_request_header(&line).unwrap(),
                BoardWireRequest::Post {
                    channel: "notes".into(),
                    key: expected_key,
                    turn: 5,
                    bytes: msg_bytes.len() as u64,
                }
            );
            let mut got_body = vec![0u8; msg_bytes.len()];
            br.read_exact(&mut got_body).unwrap();
            assert_eq!(got_body, msg_bytes);
            let reply = BoardWireReply::Post { key: expected_key }
                .encode_header()
                .unwrap();
            server.write_all(&reply).unwrap();
            server.flush().unwrap();
        });
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let rc = execute_board_cli(
            BoardCliCommand::Post {
                channel: "notes".into(),
                file: msg_path.to_str().unwrap().to_owned(),
                key: None,
                turn: 5,
            },
            &mut io::empty(),
            &mut stdout,
            &mut stderr,
            false,
            || Ok(client),
        )
        .unwrap();
        server_t.join().unwrap();
        assert_eq!(rc, 0);
        assert!(stderr.is_empty());
        let post_line = std::str::from_utf8(&stdout).unwrap().trim();
        assert_eq!(
            post_line,
            format!(
                "{{\"bytes\":{},\"key\":{},\"ok\":true,\"sha256\":\"{}\"}}",
                msg_bytes.len(),
                expected_key,
                expected_sha
            )
        );
    }

    #[test]
    fn board_post_oversize_sends_declared_bytes_with_zero_body_and_records_too_large() {
        let dir = TempDir::new("board-oversize");

        // 1. Oversize regular file (> 65536 B): sends exact file length in header and ZERO body bytes.
        let big_file = dir.0.join("big.bin");
        let big_len = 70_000usize;
        std::fs::write(&big_file, vec![b'X'; big_len]).unwrap();
        let expected_key = derived_post_key("notes", &(big_len as u64).to_le_bytes());

        let (client, mut server) = UnixStream::pair().unwrap();
        let server_t = thread::spawn(move || {
            let mut br = BufReader::new(&mut server);
            let mut line = Vec::new();
            br.read_until(b'\n', &mut line).unwrap();
            // Wire header fails `parse_wire_request_header` with `TooLarge`, and body is 0 bytes!
            assert_eq!(parse_wire_request_header(&line), Err(BoardErrorCode::TooLarge));
            let hdr_v = parse_strict_json(std::str::from_utf8(&line).unwrap().trim()).unwrap();
            assert_eq!(hdr_v["bytes"].as_u64(), Some(big_len as u64));
            assert_eq!(hdr_v["key"].as_u64(), Some(expected_key));
            assert_eq!(hdr_v["turn"].as_u64(), Some(2));
            let reply = BoardWireReply::Error(BoardErrorCode::TooLarge)
                .encode_header()
                .unwrap();
            br.get_mut().write_all(&reply).unwrap();
            br.get_mut().flush().unwrap();
            // After client finishes and closes, verify client sent ZERO extra body bytes!
            let mut trailing = Vec::new();
            br.read_to_end(&mut trailing).unwrap();
            assert!(
                trailing.is_empty(),
                "oversize post must send 0 body bytes, got {} bytes",
                trailing.len()
            );
        });
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let rc = execute_board_cli(
            BoardCliCommand::Post {
                channel: "notes".into(),
                file: big_file.to_str().unwrap().to_owned(),
                key: None,
                turn: 2,
            },
            &mut io::empty(),
            &mut stdout,
            &mut stderr,
            false,
            || Ok(client),
        )
        .unwrap();
        server_t.join().unwrap();
        assert_eq!(rc, 1);
        assert!(stderr.is_empty());
        let err_v = parse_strict_json(std::str::from_utf8(&stdout).unwrap().trim()).unwrap();
        assert_eq!(err_v["ok"], false);
        assert_eq!(err_v["error"], "too_large");

        // 2. Oversize streaming stdin (`-`): reads at most 65537 bytes (never consumes unbounded stdin!)
        //    and sends declared `bytes: 65537` with 0 wire body bytes!
        let mut huge_stdin = io::repeat(b'A').take(200_000);
        let (client, mut server) = UnixStream::pair().unwrap();
        let server_t = thread::spawn(move || {
            let mut br = BufReader::new(&mut server);
            let mut line = Vec::new();
            br.read_until(b'\n', &mut line).unwrap();
            assert_eq!(parse_wire_request_header(&line), Err(BoardErrorCode::TooLarge));
            let hdr_v = parse_strict_json(std::str::from_utf8(&line).unwrap().trim()).unwrap();
            assert_eq!(hdr_v["bytes"].as_u64(), Some(MAX_BOARD_BODY_BYTES + 1));
            let reply = BoardWireReply::Error(BoardErrorCode::TooLarge)
                .encode_header()
                .unwrap();
            br.get_mut().write_all(&reply).unwrap();
            br.get_mut().flush().unwrap();
            let mut trailing = Vec::new();
            br.read_to_end(&mut trailing).unwrap();
            assert!(trailing.is_empty());
        });
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let rc = execute_board_cli(
            BoardCliCommand::Post {
                channel: "notes".into(),
                file: "-".into(),
                key: Some(7),
                turn: 1,
            },
            &mut huge_stdin,
            &mut stdout,
            &mut stderr,
            false,
            || Ok(client),
        )
        .unwrap();
        server_t.join().unwrap();
        assert_eq!(rc, 1);
        // Verify we stopped after reading at most 65,537 bytes of the 200,000-byte stdin!
        assert_eq!(huge_stdin.limit(), 200_000 - (MAX_BOARD_BODY_BYTES + 1));

        // 3. Missing file fails BEFORE dialing transport!
        let dialed = AtomicBool::new(false);
        let missing = dir.0.join("does-not-exist.bin");
        let err = execute_board_cli(
            BoardCliCommand::Post {
                channel: "notes".into(),
                file: missing.to_str().unwrap().to_owned(),
                key: None,
                turn: 1,
            },
            &mut io::empty(),
            &mut Vec::new(),
            &mut Vec::new(),
            false,
            || -> io::Result<UnixStream> {
                dialed.store(true, Ordering::SeqCst);
                Err(io_error("must not dial when input file cannot be opened"))
            },
        )
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
        assert!(!dialed.load(Ordering::SeqCst));
    }

    #[test]
    fn board_wire_reply_rejects_malformed_and_oversize_replies() {
        // Oversize body declared (> 128 KiB total) rejected before allocation.
        let (client, mut server) = UnixStream::pair().unwrap();
        let t = thread::spawn(move || {
            let mut line = Vec::new();
            let _ = BufReader::new(&mut server).read_until(b'\n', &mut line);
            let _ = server.write_all(b"{\"bytes\":999999,\"ok\":true}\n");
        });
        let err = execute_board_cli(
            BoardCliCommand::Get {
                i: 1,
                allow_raw_tty: false,
            },
            &mut io::empty(),
            &mut Vec::new(),
            &mut Vec::new(),
            false,
            || Ok(client),
        )
        .unwrap_err();
        t.join().unwrap();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        // Truncated `get` body rejected.
        let (client, mut server) = UnixStream::pair().unwrap();
        let t = thread::spawn(move || {
            let mut line = Vec::new();
            let _ = BufReader::new(&mut server).read_until(b'\n', &mut line);
            let _ = server.write_all(b"{\"bytes\":10,\"ok\":true}\nabc");
        });
        let err = execute_board_cli(
            BoardCliCommand::Get {
                i: 1,
                allow_raw_tty: false,
            },
            &mut io::empty(),
            &mut Vec::new(),
            &mut Vec::new(),
            false,
            || Ok(client),
        )
        .unwrap_err();
        t.join().unwrap();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        // Post reply key mismatch rejected.
        let (client, mut server) = UnixStream::pair().unwrap();
        let t = thread::spawn(move || {
            let mut br = BufReader::new(&mut server);
            let mut line = Vec::new();
            br.read_until(b'\n', &mut line).unwrap();
            let mut body = [0u8; 2];
            br.read_exact(&mut body).unwrap();
            let _ = server.write_all(b"{\"bytes\":0,\"key\":999,\"ok\":true}\n");
        });
        let mut stdin = &b"hi"[..];
        let err = execute_board_cli(
            BoardCliCommand::Post {
                channel: "notes".into(),
                file: "-".into(),
                key: Some(42),
                turn: 1,
            },
            &mut stdin,
            &mut Vec::new(),
            &mut Vec::new(),
            false,
            || Ok(client),
        )
        .unwrap_err();
        t.join().unwrap();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn board_post_exact_65536_boundary_and_empty_payload_framing() {
        let dir = TempDir::new("board-boundary");

        // 1. Exact 65,536-byte boundary succeeds with full body + matching sha256 & derived key.
        let exact_body: Vec<u8> = (0..MAX_BOARD_BODY_BYTES as usize)
            .map(|i| ((i * 31 + 7) & 0xff) as u8)
            .collect();
        let exact_file = dir.0.join("exact64k.bin");
        std::fs::write(&exact_file, &exact_body).unwrap();
        let expected_key = derived_post_key("notes", &exact_body);
        let expected_sha = encode_hex(&sha256(&exact_body));

        let (client, mut server) = UnixStream::pair().unwrap();
        let exact_clone = exact_body.clone();
        let t = thread::spawn(move || {
            let mut br = BufReader::new(&mut server);
            let mut line = Vec::new();
            br.read_until(b'\n', &mut line).unwrap();
            assert_eq!(
                parse_wire_request_header(&line).unwrap(),
                BoardWireRequest::Post {
                    channel: "notes".into(),
                    key: expected_key,
                    turn: 1,
                    bytes: MAX_BOARD_BODY_BYTES,
                }
            );
            let mut got = vec![0u8; MAX_BOARD_BODY_BYTES as usize];
            br.read_exact(&mut got).unwrap();
            assert_eq!(got, exact_clone);
            let reply = BoardWireReply::Post { key: expected_key }
                .encode_header()
                .unwrap();
            br.get_mut().write_all(&reply).unwrap();
            br.get_mut().flush().unwrap();
        });
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let rc = execute_board_cli(
            BoardCliCommand::Post {
                channel: "notes".into(),
                file: exact_file.to_str().unwrap().to_owned(),
                key: None,
                turn: 1,
            },
            &mut io::empty(),
            &mut stdout,
            &mut stderr,
            false,
            || Ok(client),
        )
        .unwrap();
        t.join().unwrap();
        assert_eq!(rc, 0);
        assert!(stderr.is_empty());
        let v = parse_strict_json(std::str::from_utf8(&stdout).unwrap().trim()).unwrap();
        assert_eq!(v["ok"], true);
        assert_eq!(v["bytes"].as_u64(), Some(MAX_BOARD_BODY_BYTES));
        assert_eq!(v["key"].as_u64(), Some(expected_key));
        assert_eq!(v["sha256"].as_str(), Some(expected_sha.as_str()));

        // 2. Empty post (0 bytes) sends `"bytes":0` and 0 body bytes; host replies `invalid`.
        let (client, mut server) = UnixStream::pair().unwrap();
        let t = thread::spawn(move || {
            let mut br = BufReader::new(&mut server);
            let mut line = Vec::new();
            br.read_until(b'\n', &mut line).unwrap();
            assert_eq!(parse_wire_request_header(&line), Err(BoardErrorCode::Invalid));
            let hdr_v = parse_strict_json(std::str::from_utf8(&line).unwrap().trim()).unwrap();
            assert_eq!(hdr_v["bytes"].as_u64(), Some(0));
            let reply = BoardWireReply::Error(BoardErrorCode::Invalid)
                .encode_header()
                .unwrap();
            br.get_mut().write_all(&reply).unwrap();
            br.get_mut().flush().unwrap();
        });
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let rc = execute_board_cli(
            BoardCliCommand::Post {
                channel: "notes".into(),
                file: "-".into(),
                key: None,
                turn: 1,
            },
            &mut io::empty(),
            &mut stdout,
            &mut stderr,
            false,
            || Ok(client),
        )
        .unwrap();
        t.join().unwrap();
        assert_eq!(rc, 1);
        assert!(stderr.is_empty());
        let v = parse_strict_json(std::str::from_utf8(&stdout).unwrap().trim()).unwrap();
        assert_eq!(v["error"], "invalid");

        // 3. `read` error reply (`exhausted`) goes to stdout with exit 1, matching `lab-board`.
        let (client, mut server) = UnixStream::pair().unwrap();
        let t = thread::spawn(move || {
            let mut line = Vec::new();
            BufReader::new(&mut server).read_until(b'\n', &mut line).unwrap();
            let reply = BoardWireReply::Error(BoardErrorCode::Exhausted)
                .encode_header()
                .unwrap();
            server.write_all(&reply).unwrap();
            server.flush().unwrap();
        });
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let rc = execute_board_cli(
            BoardCliCommand::Read { after: 0 },
            &mut io::empty(),
            &mut stdout,
            &mut stderr,
            false,
            || Ok(client),
        )
        .unwrap();
        t.join().unwrap();
        assert_eq!(rc, 1);
        assert!(stderr.is_empty());
        let v = parse_strict_json(std::str::from_utf8(&stdout).unwrap().trim()).unwrap();
        assert_eq!(v["error"], "exhausted");
    }

    #[test]
    fn board_tty_detection_refuses_real_pty_fd_without_raw() {
        // Verify real OS PTY detection via openpty + isatty feeds cleanly into `execute_board_cli`.
        // SAFETY: openpty writes two valid fds on success; OwnedFd closes both on drop.
        let (master_fd, slave_fd) = unsafe {
            let mut master: libc::c_int = -1;
            let mut slave: libc::c_int = -1;
            assert_eq!(
                libc::openpty(
                    &mut master,
                    &mut slave,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
                0
            );
            (OwnedFd::from_raw_fd(master), OwnedFd::from_raw_fd(slave))
        };
        let is_tty = unsafe { libc::isatty(slave_fd.as_raw_fd()) != 0 };
        assert!(is_tty, "openpty slave fd must report isatty == true");
        let dialed = AtomicBool::new(false);
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let rc = execute_board_cli(
            BoardCliCommand::Get {
                i: 1,
                allow_raw_tty: false,
            },
            &mut io::empty(),
            &mut stdout,
            &mut stderr,
            is_tty,
            || -> io::Result<UnixStream> {
                dialed.store(true, Ordering::SeqCst);
                Err(io_error("must not dial"))
            },
        )
        .unwrap();
        assert_eq!(rc, 1);
        assert!(!dialed.load(Ordering::SeqCst));
        let err_v = parse_strict_json(std::str::from_utf8(&stderr).unwrap().trim()).unwrap();
        assert_eq!(err_v["error"], "tty_refused");
        drop(slave_fd);
        drop(master_fd);
    }
}
