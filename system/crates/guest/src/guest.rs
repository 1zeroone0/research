//! Inside a computer. Commands run as `WORK_UID`, so they cannot touch this daemon or the eBPF trace.
//! The host reaches vsock port 1 (peer CID strictly verified == `VMADDR_CID_HOST`).
//! From inside, vsock port 2 submits Inkling jobs and vsock port 3 streams the kernel eBPF trace once.
#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

use lab_primitives::{
    io_error, is_valid_checkpoint_name, is_valid_filename_component, is_valid_relative_subpath,
};
#[cfg(target_os = "linux")]
use lab_primitives::{
    read_frame, read_json_line, read_truncated_excerpt, wait_process_group_timeout, write_frame,
    MAX_JOB_PAYLOAD_BYTES, WORK_GID, WORK_UID,
};
use serde_json::Value;
#[cfg(target_os = "linux")]
use serde_json::json;
use std::{
    ffi::CString,
    fmt::Write as FmtWrite,
    fs::File,
    io::{self, Seek, SeekFrom, Write},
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
    io::{BufReader, Read},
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
    Ok(CommandRequest {
        command,
        name,
        timeout,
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

#[cfg(test)]
mod tests {
    use super::*;
    use lab_primitives::WORK_UID;
    use serde_json::json;
    use std::os::unix::fs::symlink;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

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

        // Omitted timeout defaults to 120s.
        let default_json = json!({"command": "true", "name": "a-2"});
        let default_t = parse_command_request(&default_json).unwrap();
        assert_eq!(default_t.timeout, Some(Duration::from_secs(120)));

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
}
