//! Production Mac Inkling collector: one-way pull queue, strict memory bounds, cryptographic
//! safetensors weight verification, `WorkerEpoch` fencing, generalized checkpoints, untrusted
//! tar validation, replay digest verification, and sandboxed `cli = "inkling"` agent turns.

use lab_primitives::{
    decode_hex_32, encode_hex, invalid_data_error, io_error, is_valid_checkpoint_name,
    is_valid_hex16, is_valid_relative_subpath, is_valid_run_name, is_valid_worker_id,
    job_content_hash, open_regular_nofollow, parse_run_number, read_frame_bounded,
    read_frame_bounded_exact, read_truncated_excerpt, sha256_length_prefixed,
    write_file_atomic_with, write_frame, Journal, JournalAdmission, MAX_JOB_PAYLOAD_BYTES,
    MAX_JOB_RESULT_BYTES, MAX_TURN_REQUEST_BYTES,
};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::{
    cell::Cell,
    collections::{BTreeMap, BTreeSet},
    ffi::CString,
    fs::{self, File, OpenOptions},
    io::{self, BufRead, BufReader, Read, Write},
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::{
            ffi::OsStrExt,
            fs::{MetadataExt, OpenOptionsExt, PermissionsExt},
            process::{CommandExt, ExitStatusExt},
        },
    },
    path::{Path, PathBuf},
    process::{Child, ChildStdin, ChildStdout, Command, ExitStatus, Stdio},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

/// Default physical safety timeout (seconds) for untrusted participant scripts on the Mac GPU.
/// Overridable via `job_timeout_secs` in `collect.json`.
pub const INKLING_JOB_TIMEOUT_SECS: u64 = 1800;
/// Default physical safety timeout (seconds) for one `cli = "inkling"` turn on the Mac GPU.
/// Overridable via `turn_timeout_secs` in `collect.json`.
pub const INKLING_TURN_TIMEOUT_SECS: u64 = 600;
/// Default idle lifetime (seconds) for persistent turn workers (`0` = one-shot path, explicit opt-in).
/// Overridable via `turn_idle_secs` in `collect.json`.
pub const INKLING_TURN_IDLE_SECS: u64 = 0;
/// Upper bound on `turn_idle_secs` (24 hours) so `TURN_IDLE_LEASE_SECS` never overflows Python `select`.
pub const MAX_TURN_IDLE_SECS: u64 = 86_400;
/// Maximum allowed active MLX GPU memory drift (MiB) above the worker's Turn-1 baseline before eviction.
const WORKER_MAX_ACTIVE_MEM_DRIFT_MB: u64 = 64;
/// Maximum bytes in a single worker acknowledgement line (`"<seq> <active_mb> <peak_mb>\n"`).
const MAX_WORKER_ACK_BYTES: usize = 64;
pub const HASH_CHUNK_BYTES: usize = 4 << 20;
pub const MAX_REMOTE_OUTPUT_BYTES: u64 = 16 << 20;

const MAX_INPUT_TAR_ENTRIES: usize = 4096;
const MAX_INPUT_TAR_UNPACKED_BYTES: u64 = 256 << 20;
const MAX_TAR_META_BYTES: u64 = 64 << 10;
const MAX_WALK_DEPTH: usize = 16;
const MAX_CLEAN_DEPTH: usize = 128;
const WEIGHT_CACHE_VERSION: u64 = 1;

// ============================================================================
// Slot Locking, Untrusted Tar Validation/Packing, and Cleanup
// ============================================================================

/// Acquires an exclusive lock on the collector's slot file with `O_CLOEXEC | O_NOFOLLOW`
/// so sandboxed child processes can never inherit or unlock the slot descriptor.
pub fn acquire_slot_lock(path: &Path) -> io::Result<File> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .custom_flags(libc::O_CLOEXEC | libc::O_NOFOLLOW)
        .open(path)?;
    loop {
        // SAFETY: `flock` on a valid descriptor owned exclusively by `file`.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) } == 0 {
            return Ok(file);
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        return Err(err);
    }
}

/// Kills the job that a collector which died left running, if any. Nothing else would end it, and the
/// next job is given the same paths, which it may still read and write. Caller holds the slot lock, so
/// no collector that is alive has a job under `state`. Only macOS needs this: a Linux test VM has
/// systemd, which stops a unit with all it started.
fn kill_leftover_job(state: &Path) -> io::Result<()> {
    if !cfg!(target_os = "macos") {
        return Ok(());
    }
    let mut start_of_job = String::from("^/usr/bin/time -l -o ");
    for c in state.join("cost").to_string_lossy().chars() {
        if !(c.is_alphanumeric() || c == '/') {
            start_of_job.push('\\');
        }
        start_of_job.push(c);
    }
    let found = Command::new("/usr/bin/pgrep").args(["-f", &format!("{start_of_job} ")]).output()?;
    if !matches!(found.status.code(), Some(0 | 1)) {
        return Err(io_error("pgrep doesn't say whether a job was left running"));
    }
    for pid in String::from_utf8_lossy(&found.stdout).split_whitespace() {
        let group: i32 = pid.parse().map_err(io::Error::other)?;
        assert!(group > 1, "not a job: {group}");
        eprintln!("killing a job that was left running: {group}");
        // SAFETY: plain syscalls. `run_sandboxed_python` makes each job the leader of its own group.
        while unsafe { libc::kill(-group, libc::SIGKILL) } == 0 {
            thread::sleep(Duration::from_millis(10));
        }
    }
    Ok(())
}

/// Kills every live member of `pgid` while `child` is still un-reaped (preventing PGID reuse),
/// waits until no non-zombie members remain, and reaps `child`.
fn kill_and_reap_process_group(child: &mut Child, pgid: i32) -> io::Result<ExitStatus> {
    assert!(pgid > 1, "invalid child process group: {pgid}");
    #[cfg(target_os = "macos")]
    {
        // SAFETY: `child` is still un-reaped so `pgid` cannot be reused by the kernel.
        // On XNU, `kill(-pgid, SIGKILL)` returns 0 while any non-zombie member remains and
        // returns -1 (EPERM once only the un-reaped zombie leader remains, or ESRCH).
        while unsafe { libc::kill(-pgid, libc::SIGKILL) } == 0 {
            thread::sleep(Duration::from_millis(10));
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        // SAFETY: `child` is still un-reaped so `pgid` cannot be reused.
        unsafe {
            libc::kill(-pgid, libc::SIGKILL);
        }
    }
    child.wait()
}

/// Waits for `pid` to exit WITHOUT reaping it (`WEXITED | WNOWAIT`), retrying on `EINTR`.
fn waitid_exited_nowait(pid: i32) -> io::Result<()> {
    assert!(pid > 1, "invalid child pid: {pid}");
    loop {
        // SAFETY: zero-initialized `siginfo_t` passed to POSIX `waitid` with `WNOWAIT`.
        let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
        let rc = unsafe {
            libc::waitid(
                libc::P_PID,
                pid as libc::id_t,
                &mut info,
                libc::WEXITED | libc::WNOWAIT,
            )
        };
        if rc == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        return Err(err);
    }
}

/// Waits up to `limit` for a process-group leader (`process_group(0)`), draining any surviving
/// group members with `SIGKILL` BEFORE reaping `child` on BOTH normal exit and timeout.
fn wait_process_group_timeout_drained(
    mut child: Child,
    limit: Duration,
) -> io::Result<(Option<ExitStatus>, bool)> {
    let pgid = i32::try_from(child.id())
        .map_err(|_| io_error(format!("invalid child pid {}", child.id())))?;
    assert!(pgid > 1, "child process group must be > 1: {pgid}");
    let (tx, rx) = mpsc::channel();
    let waiter = thread::spawn(move || {
        let _ = tx.send(waitid_exited_nowait(pgid));
    });
    match rx.recv_timeout(limit) {
        Ok(wait_res) => {
            let _ = waiter.join();
            if let Err(err) = wait_res {
                let _ = kill_and_reap_process_group(&mut child, pgid);
                return Err(err);
            }
            let status = kill_and_reap_process_group(&mut child, pgid)?;
            Ok((Some(status), false))
        }
        Err(_) => {
            // Kill while un-reaped so `waitid` wakes immediately and `pgid` cannot be reused.
            #[cfg(target_os = "macos")]
            while unsafe { libc::kill(-pgid, libc::SIGKILL) } == 0 {
                thread::sleep(Duration::from_millis(10));
            }
            #[cfg(not(target_os = "macos"))]
            unsafe {
                libc::kill(-pgid, libc::SIGKILL);
            }
            let _ = waiter.join();
            let _ = child.wait();
            Ok((None, true))
        }
    }
}

/// Opens an existing directory without following a final-component symlink (`O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`).
fn open_dir_nofollow(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)
}

/// Opens a regular file by single basename inside a held directory descriptor (`openat` with
/// `O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK`), never traversing path components or following symlinks.
fn open_regular_at_nofollow(dir: &File, name: &str) -> io::Result<File> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\0')
    {
        return Err(invalid_data_error(format!(
            "invalid response filename: {name:?}"
        )));
    }
    let c_name = CString::new(name)
        .map_err(|_| invalid_data_error("response filename contains NUL"))?;
    // SAFETY: `dir` is a valid directory fd and `c_name` is a NUL-terminated basename.
    let fd = unsafe {
        libc::openat(
            dir.as_raw_fd(),
            c_name.as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `fd` was just returned by `openat` and is exclusively owned here.
    let file = unsafe { File::from_raw_fd(fd) };
    if !file.metadata()?.is_file() {
        return Err(invalid_data_error(format!(
            "expected regular file in output dir: {name}"
        )));
    }
    // Clear O_NONBLOCK once verified to be a regular file.
    // SAFETY: valid owned file descriptor.
    unsafe {
        let flags = libc::fcntl(file.as_raw_fd(), libc::F_GETFL);
        if flags >= 0 {
            let _ = libc::fcntl(file.as_raw_fd(), libc::F_SETFL, flags & !libc::O_NONBLOCK);
        }
    }
    Ok(file)
}

/// Verifies `dir_path` is still the exact non-symlink directory represented by `held_dir` `(dev, ino)`.
fn verify_dir_identity(dir_path: &Path, held_dir: &File) -> io::Result<()> {
    let expected = held_dir.metadata()?;
    let current = fs::symlink_metadata(dir_path)?;
    if current.file_type().is_symlink()
        || !current.is_dir()
        || current.dev() != expected.dev()
        || current.ino() != expected.ino()
    {
        return Err(invalid_data_error(format!(
            "output directory {} was replaced or unlinked",
            dir_path.display()
        )));
    }
    Ok(())
}

/// macOS kernel process inspection (`proc_listchildpids`, `proc_pid_rusage`, `proc_reset_footprint_interval`,
/// `mach_timebase_info`) and APFS `clonefile(2)` + `_CS_DARWIN_USER_CACHE_DIR` helpers.
#[cfg(target_os = "macos")]
mod mac_os {
    use super::*;
    use std::sync::OnceLock;

    const RUSAGE_INFO_V4: libc::c_int = 4;
    const CLONE_NOFOLLOW: u32 = 0x0001;
    const RENAME_SWAP: libc::c_uint = 0x0000_0002;
    const CS_DARWIN_USER_CACHE_DIR: libc::c_int = 65538;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RusageInfoV4 {
        ri_uuid: [u8; 16],
        ri_user_time: u64,
        ri_system_time: u64,
        ri_pkg_idle_wkups: u64,
        ri_interrupt_wkups: u64,
        ri_pageins: u64,
        ri_wired_size: u64,
        ri_resident_size: u64,
        ri_phys_footprint: u64,
        ri_proc_start_abstime: u64,
        ri_proc_exit_abstime: u64,
        ri_child_user_time: u64,
        ri_child_system_time: u64,
        ri_child_pkg_idle_wkups: u64,
        ri_child_interrupt_wkups: u64,
        ri_child_pageins: u64,
        ri_child_elapsed_abstime: u64,
        ri_diskio_bytesread: u64,
        ri_diskio_byteswritten: u64,
        ri_cpu_time_qos_default: u64,
        ri_cpu_time_qos_maintenance: u64,
        ri_cpu_time_qos_background: u64,
        ri_cpu_time_qos_utility: u64,
        ri_cpu_time_qos_legacy: u64,
        ri_cpu_time_qos_user_initiated: u64,
        ri_cpu_time_qos_user_interactive: u64,
        ri_billed_system_time: u64,
        ri_serviced_system_time: u64,
        ri_logical_writes: u64,
        ri_lifetime_max_phys_footprint: u64,
        ri_instructions: u64,
        ri_cycles: u64,
        ri_billed_energy: u64,
        ri_serviced_energy: u64,
        ri_interval_max_phys_footprint: u64,
        ri_runnable_time: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MachTimebaseInfo {
        numer: u32,
        denom: u32,
    }

    extern "C" {
        fn proc_listchildpids(
            ppid: libc::pid_t,
            buffer: *mut libc::c_void,
            buffersize: libc::c_int,
        ) -> libc::c_int;
        fn proc_pid_rusage(
            pid: libc::c_int,
            flavor: libc::c_int,
            buffer: *mut libc::c_void,
        ) -> libc::c_int;
        fn mach_timebase_info(info: *mut MachTimebaseInfo) -> libc::c_int;
        fn clonefile(
            src: *const libc::c_char,
            dst: *const libc::c_char,
            flags: u32,
        ) -> libc::c_int;
        fn renamex_np(
            from: *const libc::c_char,
            to: *const libc::c_char,
            flags: libc::c_uint,
        ) -> libc::c_int;
        fn confstr(
            name: libc::c_int,
            buf: *mut libc::c_char,
            len: libc::size_t,
        ) -> libc::size_t;
    }

    #[derive(Clone, Copy, Debug, Default)]
    pub struct ProcRusageSnap {
        pub start_abstime: u64,
        pub user_ns: u64,
        pub sys_ns: u64,
        pub instructions: u64,
        pub cycles: u64,
        pub pageins: u64,
        pub interval_max_phys_footprint: u64,
    }

    fn timebase() -> (u64, u64) {
        static TB: OnceLock<(u64, u64)> = OnceLock::new();
        *TB.get_or_init(|| {
            let mut info = MachTimebaseInfo { numer: 1, denom: 1 };
            // SAFETY: valid pointer to `MachTimebaseInfo`.
            let rc = unsafe { mach_timebase_info(&mut info) };
            if rc == 0 && info.denom > 0 {
                (info.numer as u64, info.denom as u64)
            } else {
                (1, 1)
            }
        })
    }

    fn mach_ticks_to_ns(ticks: u64) -> u64 {
        let (numer, denom) = timebase();
        ((ticks as u128).saturating_mul(numer as u128) / (denom as u128)) as u64
    }

    pub fn read_rusage(pid: i32) -> Option<ProcRusageSnap> {
        if pid <= 1 {
            return None;
        }
        // SAFETY: zeroed `RusageInfoV4` matches `<sys/resource.h>` layout for `RUSAGE_INFO_V4`.
        let mut info: RusageInfoV4 = unsafe { std::mem::zeroed() };
        let rc = unsafe {
            proc_pid_rusage(pid, RUSAGE_INFO_V4, (&mut info as *mut RusageInfoV4).cast())
        };
        if rc != 0 {
            return None;
        }
        Some(ProcRusageSnap {
            start_abstime: info.ri_proc_start_abstime,
            user_ns: mach_ticks_to_ns(info.ri_user_time),
            sys_ns: mach_ticks_to_ns(info.ri_system_time),
            instructions: info.ri_instructions,
            cycles: info.ri_cycles,
            pageins: info.ri_pageins,
            interval_max_phys_footprint: info.ri_interval_max_phys_footprint,
        })
    }

    /// Reads `rusage_info_v4` for `pid` only if its start time still matches `expected_start_abstime`
    /// (preventing PID-reuse confusion).
    pub fn read_rusage_verified(pid: i32, expected_start_abstime: u64) -> Option<ProcRusageSnap> {
        let snap = read_rusage(pid)?;
        (snap.start_abstime == expected_start_abstime).then_some(snap)
    }

    /// Finds the sole child PID of `parent_pid` via `proc_listchildpids` (~12 us), requiring
    /// strictly one child, and returns `(child_pid, ri_proc_start_abstime)`.
    pub fn find_single_child(parent_pid: i32) -> Option<(i32, u64)> {
        if parent_pid <= 1 {
            return None;
        }
        let mut pids = [0 as libc::pid_t; 8];
        let count = unsafe {
            proc_listchildpids(
                parent_pid,
                pids.as_mut_ptr().cast(),
                std::mem::size_of_val(&pids) as libc::c_int,
            )
        };
        if count != 1 {
            return None;
        }
        let child_pid = pids[0];
        let snap = read_rusage(child_pid)?;
        Some((child_pid, snap.start_abstime))
    }

    /// Dynamically resolves `proc_reset_footprint_interval(pid)` via `dlsym` once.
    fn resolve_reset_footprint_interval() -> Option<unsafe extern "C" fn(libc::c_int) -> libc::c_int>
    {
        type ResetFn = unsafe extern "C" fn(libc::c_int) -> libc::c_int;
        static FN: OnceLock<Option<ResetFn>> = OnceLock::new();
        *FN.get_or_init(|| {
            let name = CString::new("proc_reset_footprint_interval").ok()?;
            // SAFETY: `RTLD_DEFAULT` lookup of a C symbol in loaded system libraries.
            let ptr = unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr()) };
            if ptr.is_null() {
                None
            } else {
                // SAFETY: `proc_reset_footprint_interval` has signature `int (*)(int)`.
                Some(unsafe { std::mem::transmute::<*mut libc::c_void, ResetFn>(ptr) })
            }
        })
    }

    pub fn has_reset_footprint_interval() -> bool {
        resolve_reset_footprint_interval().is_some()
    }

    /// Invokes `proc_reset_footprint_interval(pid)` via `dlsym`.
    /// Returns `true` only if the symbol exists and returns 0.
    pub fn reset_footprint_interval(pid: i32) -> bool {
        if pid <= 1 {
            return false;
        }
        // SAFETY: valid resolved `libproc` function pointer.
        resolve_reset_footprint_interval().is_some_and(|reset| unsafe { reset(pid) } == 0)
    }

    /// APFS copy-on-write clone via `clonefile(2)` with `CLONE_NOFOLLOW` (never byte-copies).
    pub fn clonefile_nofollow(src: &Path, dst: &Path) -> io::Result<()> {
        let c_src = CString::new(src.as_os_str().as_bytes())
            .map_err(|_| invalid_data_error("clonefile src contains NUL"))?;
        let c_dst = CString::new(dst.as_os_str().as_bytes())
            .map_err(|_| invalid_data_error("clonefile dst contains NUL"))?;
        // SAFETY: valid NUL-terminated paths with `CLONE_NOFOLLOW`.
        let rc = unsafe { clonefile(c_src.as_ptr(), c_dst.as_ptr(), CLONE_NOFOLLOW) };
        if rc == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }

    /// Atomically exchanges two directory entries via macOS `renamex_np(..., RENAME_SWAP)`.
    pub fn rename_swap(a: &Path, b: &Path) -> io::Result<()> {
        let c_a = CString::new(a.as_os_str().as_bytes())
            .map_err(|_| invalid_data_error("renamex_np src contains NUL"))?;
        let c_b = CString::new(b.as_os_str().as_bytes())
            .map_err(|_| invalid_data_error("renamex_np dst contains NUL"))?;
        // SAFETY: valid NUL-terminated paths with `RENAME_SWAP`.
        let rc = unsafe { renamex_np(c_a.as_ptr(), c_b.as_ptr(), RENAME_SWAP) };
        if rc == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }

    /// Returns the current user's Darwin cache directory (`_CS_DARWIN_USER_CACHE_DIR`).
    pub fn darwin_user_cache_dir() -> Option<PathBuf> {
        let mut buf = vec![0u8; 4096];
        // SAFETY: valid writable buffer passed to POSIX `confstr`.
        let len = unsafe {
            confstr(
                CS_DARWIN_USER_CACHE_DIR,
                buf.as_mut_ptr().cast(),
                buf.len(),
            )
        };
        if len == 0 || len > buf.len() {
            return None;
        }
        let nul = buf.iter().position(|&b| b == 0).unwrap_or(len - 1);
        let s = std::str::from_utf8(&buf[..nul]).ok()?;
        let p = PathBuf::from(s.trim_end_matches('/'));
        p.is_dir().then_some(p)
    }
}

#[cfg(not(target_os = "macos"))]
mod mac_os {
    use super::*;

    #[derive(Clone, Copy, Debug, Default)]
    pub struct ProcRusageSnap {
        #[allow(dead_code)]
        pub start_abstime: u64,
        pub user_ns: u64,
        pub sys_ns: u64,
        pub instructions: u64,
        pub cycles: u64,
        pub pageins: u64,
        pub interval_max_phys_footprint: u64,
    }

    pub fn read_rusage_verified(_pid: i32, _expected_start_abstime: u64) -> Option<ProcRusageSnap> {
        None
    }

    pub fn find_single_child(_parent_pid: i32) -> Option<(i32, u64)> {
        None
    }

    pub fn has_reset_footprint_interval() -> bool {
        false
    }

    pub fn reset_footprint_interval(_pid: i32) -> bool {
        false
    }

    pub fn clonefile_nofollow(_src: &Path, _dst: &Path) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "clonefile is macOS-only",
        ))
    }

    pub fn rename_swap(_a: &Path, _b: &Path) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "renamex_np is macOS-only",
        ))
    }

    pub fn darwin_user_cache_dir() -> Option<PathBuf> {
        None
    }
}

/// Private throwaway APFS-cloned Metal shader cache directory, RAII-deleted on drop.
struct MetalCacheLease {
    path: PathBuf,
    canonical_path: PathBuf,
    suffix: String,
}

impl Drop for MetalCacheLease {
    fn drop(&mut self) {
        let _ = remove_tree_force(&self.path);
    }
}

fn metal_cache_state_hex12(state: &Path) -> io::Result<String> {
    let canon = state.canonicalize()?;
    let digest: [u8; 32] = Sha256::digest(canon.as_os_str().as_bytes()).into();
    Ok(encode_hex(&digest)[..12].to_owned())
}

/// Returns the deterministic 28-byte `DIRHELPER_USER_DIR_SUFFIX` (`lab-inkling-{kind}-{hex12}`)
/// for `state`. `kind` must be 3 ASCII bytes (`"job"`, `"stg"`, `"vrf"`) so every suffix has the
/// exact 28-byte length macOS Metal `libraries.list` requires for cache hits across clones.
fn metal_cache_suffix(kind: &str, state: &Path) -> io::Result<String> {
    debug_assert_eq!(kind.len(), 3);
    let suffix = format!("lab-inkling-{kind}-{}", metal_cache_state_hex12(state)?);
    debug_assert_eq!(suffix.len(), 28);
    Ok(suffix)
}

fn metal_cache_job_suffix(state: &Path) -> io::Result<String> {
    metal_cache_suffix("job", state)
}

/// Cleans any leftover throwaway Metal cache clone or interrupted template build directories
/// belonging to `state` after `kill_leftover_job`.
fn cleanup_metal_cache_for_state(state: &Path) {
    if let Some(cache_root) = mac_os::darwin_user_cache_dir() {
        for kind in ["job", "stg", "vrf"] {
            if let Ok(suffix) = metal_cache_suffix(kind, state) {
                let _ = remove_tree_force(&cache_root.join(suffix));
            }
        }
    }
}

fn tar_bin() -> &'static str {
    if Path::new("/usr/bin/tar").exists() {
        "/usr/bin/tar"
    } else {
        "tar"
    }
}

fn parse_tar_octal(field: &[u8]) -> io::Result<u64> {
    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    let trimmed = std::str::from_utf8(&field[..end])
        .map_err(|_| invalid_data_error("non-UTF8 octal field in input tar header"))?
        .trim();
    if trimmed.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(trimmed, 8).map_err(|_| {
        invalid_data_error(format!(
            "invalid octal field in input tar header: {trimmed:?}"
        ))
    })
}

fn verify_tar_checksum(hdr: &[u8; 512]) -> io::Result<()> {
    let expected = parse_tar_octal(&hdr[148..156])?;
    let mut unsigned_sum: u64 = 0;
    let mut signed_sum: i64 = 0;
    for (i, &b) in hdr.iter().enumerate() {
        let v = if (148..156).contains(&i) { b' ' } else { b };
        unsigned_sum += v as u64;
        signed_sum += (v as i8) as i64;
    }
    if expected == unsigned_sum || (signed_sum >= 0 && expected == signed_sum as u64) {
        Ok(())
    } else {
        Err(invalid_data_error("input tar header checksum mismatch"))
    }
}

fn cstr_slice(field: &[u8]) -> &[u8] {
    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    &field[..end]
}

fn validate_tar_entry_path(raw: &str) -> io::Result<()> {
    if raw.is_empty() {
        return Err(invalid_data_error("input tar entry has empty path"));
    }
    if raw.contains('\0') {
        return Err(invalid_data_error("input tar entry path contains NUL"));
    }
    if raw.starts_with('/') {
        return Err(invalid_data_error(format!(
            "input tar entry uses absolute path: {raw}"
        )));
    }
    if raw.split('/').any(|part| part == "..") {
        return Err(invalid_data_error(format!(
            "input tar entry traverses parent directory: {raw}"
        )));
    }
    Ok(())
}

fn parse_pax_records(data: &[u8]) -> io::Result<Vec<(String, Vec<u8>)>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        let Some(space_rel) = data[pos..].iter().position(|&b| b == b' ') else {
            return Err(invalid_data_error(
                "malformed PAX header: missing length delimiter",
            ));
        };
        let len_str = std::str::from_utf8(&data[pos..pos + space_rel])
            .map_err(|_| invalid_data_error("malformed PAX header: non-UTF8 length"))?;
        let rec_len: usize = len_str
            .parse()
            .map_err(|_| invalid_data_error("malformed PAX header: invalid length"))?;
        if rec_len <= space_rel + 2 || pos + rec_len > data.len() {
            return Err(invalid_data_error(
                "malformed PAX header: record length out of bounds",
            ));
        }
        let rec = &data[pos + space_rel + 1..pos + rec_len];
        if !rec.ends_with(b"\n") {
            return Err(invalid_data_error(
                "malformed PAX header: missing trailing newline",
            ));
        }
        let kv = &rec[..rec.len() - 1];
        let Some(eq_pos) = kv.iter().position(|&b| b == b'=') else {
            return Err(invalid_data_error("malformed PAX header: missing '='"));
        };
        let key = std::str::from_utf8(&kv[..eq_pos])
            .map_err(|_| invalid_data_error("malformed PAX header: non-UTF8 key"))?;
        out.push((key.to_owned(), kv[eq_pos + 1..].to_vec()));
        pos += rec_len;
    }
    Ok(out)
}

/// Pure-Rust POSIX/GNU/PAX tar validator run on untrusted guest input bytes BEFORE spawning `tar`.
/// Rejects absolute paths, `..` traversal, symlinks (`'2'`), hardlinks (`'1'`), devices/FIFOs
/// (`'3'`, `'4'`, `'6'`), sparse/unknown types, > 4096 entries, or > 256 MiB total unpacked size.
pub fn validate_input_tar(body: &[u8]) -> io::Result<()> {
    if body.is_empty() || body.len() % 512 != 0 {
        return Err(invalid_data_error(
            "input tar must be non-empty and 512-byte aligned",
        ));
    }

    let mut offset: usize = 0;
    let mut entry_count: usize = 0;
    let mut header_count: usize = 0;
    let mut total_unpacked: u64 = 0;
    let mut pending_gnu_name: Option<String> = None;
    let mut pending_pax_path: Option<String> = None;
    let mut pending_pax_size: Option<u64> = None;

    while offset < body.len() {
        let hdr: &[u8; 512] = body[offset..offset + 512]
            .try_into()
            .expect("aligned 512-byte slice");
        if hdr.iter().all(|&b| b == 0) {
            if body[offset..].iter().any(|&b| b != 0) {
                return Err(invalid_data_error(
                    "input tar contains trailing non-zero data after end-of-archive block",
                ));
            }
            break;
        }

        header_count += 1;
        if header_count > MAX_INPUT_TAR_ENTRIES * 4 {
            return Err(invalid_data_error(
                "input tar exceeds maximum header count",
            ));
        }

        verify_tar_checksum(hdr)?;

        let typeflag = hdr[156];
        let raw_size = parse_tar_octal(&hdr[124..136])?;
        let data_start = offset + 512;

        match typeflag {
            b'1' => return Err(invalid_data_error("input tar hardlinks are forbidden")),
            b'2' => return Err(invalid_data_error("input tar symlinks are forbidden")),
            b'3' | b'4' | b'6' => {
                return Err(invalid_data_error(
                    "input tar device nodes and FIFOs are forbidden",
                ));
            }
            b'L' => {
                if pending_gnu_name.is_some() {
                    return Err(invalid_data_error("duplicate GNU LongLink header in input tar"));
                }
                if raw_size == 0 || raw_size > MAX_TAR_META_BYTES {
                    return Err(invalid_data_error("GNU LongLink header size out of bounds"));
                }
                let size_usize = raw_size as usize;
                let padded = size_usize
                    .checked_add(511)
                    .ok_or_else(|| invalid_data_error("tar block size overflow"))?
                    / 512
                    * 512;
                let data_end = data_start
                    .checked_add(padded)
                    .filter(|&e| e <= body.len())
                    .ok_or_else(|| invalid_data_error("truncated GNU LongLink payload"))?;
                let name_bytes = cstr_slice(&body[data_start..data_start + size_usize]);
                let name = std::str::from_utf8(name_bytes)
                    .map_err(|_| invalid_data_error("GNU LongLink path is not valid UTF-8"))?;
                pending_gnu_name = Some(name.to_owned());
                offset = data_end;
                continue;
            }
            b'x' | b'g' => {
                if raw_size > MAX_TAR_META_BYTES {
                    return Err(invalid_data_error("PAX extended header size out of bounds"));
                }
                let size_usize = raw_size as usize;
                let padded = size_usize
                    .checked_add(511)
                    .ok_or_else(|| invalid_data_error("tar block size overflow"))?
                    / 512
                    * 512;
                let data_end = data_start
                    .checked_add(padded)
                    .filter(|&e| e <= body.len())
                    .ok_or_else(|| invalid_data_error("truncated PAX header payload"))?;
                let records = parse_pax_records(&body[data_start..data_start + size_usize])?;
                for (key, val) in records {
                    if key == "linkpath" || key.starts_with("GNU.sparse.") {
                        return Err(invalid_data_error(format!(
                            "input tar PAX header uses forbidden attribute: {key}"
                        )));
                    }
                    if typeflag == b'g' && matches!(key.as_str(), "path" | "size") {
                        return Err(invalid_data_error(format!(
                            "input tar global PAX header may not set {key}"
                        )));
                    }
                    if key == "path" {
                        let p = std::str::from_utf8(&val).map_err(|_| {
                            invalid_data_error("input tar PAX path is not valid UTF-8")
                        })?;
                        pending_pax_path = Some(p.to_owned());
                    } else if key == "size" {
                        let s = std::str::from_utf8(&val).map_err(|_| {
                            invalid_data_error("input tar PAX size is not valid UTF-8")
                        })?;
                        let n: u64 = s.parse().map_err(|_| {
                            invalid_data_error("input tar PAX size is not a valid integer")
                        })?;
                        pending_pax_size = Some(n);
                    }
                }
                offset = data_end;
                continue;
            }
            0 | b'0' | b'5' => {}
            other => {
                return Err(invalid_data_error(format!(
                    "input tar contains forbidden entry type 0x{other:02x}"
                )));
            }
        }

        if hdr[157] != 0 {
            return Err(invalid_data_error(
                "input tar regular/directory entry must not specify a link target",
            ));
        }

        entry_count += 1;
        if entry_count > MAX_INPUT_TAR_ENTRIES {
            return Err(invalid_data_error(format!(
                "input tar exceeds limit of {MAX_INPUT_TAR_ENTRIES} entries"
            )));
        }

        let effective_size = match pending_pax_size.take() {
            Some(pax_sz) => {
                if raw_size != 0 && raw_size != pax_sz {
                    return Err(invalid_data_error(
                        "input tar PAX size disagrees with ustar header size",
                    ));
                }
                pax_sz
            }
            None => raw_size,
        };
        if typeflag == b'5' && effective_size != 0 {
            return Err(invalid_data_error(
                "input tar directory entry must have zero size",
            ));
        }

        let path = match (pending_pax_path.take(), pending_gnu_name.take()) {
            (Some(_), Some(_)) => {
                return Err(invalid_data_error(
                    "input tar entry specifies both PAX path and GNU LongLink",
                ));
            }
            (Some(p), None) | (None, Some(p)) => p,
            (None, None) => {
                let name = std::str::from_utf8(cstr_slice(&hdr[0..100]))
                    .map_err(|_| invalid_data_error("input tar filename is not valid UTF-8"))?;
                let is_ustar = &hdr[257..262] == b"ustar";
                let prefix = if is_ustar {
                    std::str::from_utf8(cstr_slice(&hdr[345..500]))
                        .map_err(|_| invalid_data_error("input tar path prefix is not valid UTF-8"))?
                } else {
                    ""
                };
                if prefix.is_empty() {
                    name.to_owned()
                } else {
                    format!("{prefix}/{name}")
                }
            }
        };
        validate_tar_entry_path(&path)?;

        total_unpacked = total_unpacked
            .checked_add(effective_size)
            .ok_or_else(|| invalid_data_error("input tar total unpacked size overflow"))?;
        if total_unpacked > MAX_INPUT_TAR_UNPACKED_BYTES {
            return Err(invalid_data_error(format!(
                "input tar unpacked size {total_unpacked} exceeds limit {MAX_INPUT_TAR_UNPACKED_BYTES} bytes"
            )));
        }

        let padded_u64 = effective_size
            .checked_add(511)
            .ok_or_else(|| invalid_data_error("input tar entry size overflow"))?
            / 512
            * 512;
        let padded = usize::try_from(padded_u64)
            .map_err(|_| invalid_data_error("input tar entry size overflows usize"))?;
        offset = data_start
            .checked_add(padded)
            .filter(|&e| e <= body.len())
            .ok_or_else(|| invalid_data_error("input tar entry payload truncated"))?;
    }

    if pending_gnu_name.is_some() || pending_pax_path.is_some() || pending_pax_size.is_some() {
        return Err(invalid_data_error(
            "input tar ended with dangling extended header",
        ));
    }
    Ok(())
}

/// Validates untrusted tar bytes and unpacks them into `input_dir`, reaping `tar` on write error.
pub fn unpack_input_tar(input_dir: &Path, body: &[u8]) -> io::Result<()> {
    validate_input_tar(body)?;
    let mut child = Command::new(tar_bin())
        .arg("-C")
        .arg(input_dir)
        .args(["--no-same-owner", "-xf", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| io_error("tar stdin pipe missing"))?;
    let write_res = stdin.write_all(body);
    drop(stdin);
    if let Err(e) = write_res {
        let _ = child.kill();
        let _ = child.wait();
        return Err(io_error(format!("could not stream input to tar: {e}")));
    }
    if !child.wait()?.success() {
        return Err(io_error("could not unpack the input"));
    }
    Ok(())
}

/// Streams `tar` stdout directly with `.take(max_bytes + 1)` so an oversized `$OUT`
/// archive from an untrusted script can never exhaust Mac RAM. Returns `(archive, was_dropped)`.
pub fn pack_dir_bounded(dir: &Path, max_bytes: u64) -> io::Result<(Vec<u8>, bool)> {
    let limit = max_bytes.saturating_add(1);
    let mut child = Command::new(tar_bin())
        .arg("-C")
        .arg(dir)
        .args(["-cf", "-", "."])
        .env("COPYFILE_DISABLE", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| io_error("tar stdout pipe missing"))?;
    let initial_cap = usize::try_from(limit).unwrap_or(1 << 20).min(1 << 20);
    let mut out = Vec::with_capacity(initial_cap);
    let read_res = stdout.take(limit).read_to_end(&mut out);

    if out.len() as u64 > max_bytes {
        let _ = child.kill();
        let _ = child.wait();
        return Ok((Vec::new(), true));
    }
    if let Err(e) = read_res {
        let _ = child.kill();
        let _ = child.wait();
        return Err(e);
    }
    let status = child.wait()?;
    // An untrusted script may `chmod 000` a subdirectory in `$OUT` (exercised by tests/equivalence/job/job.py);
    // `tar` skips unreadable entries with exit code 1/2 while still emitting a valid archive of readable outputs.
    if !status.success() && out.is_empty() {
        return Err(io_error("could not pack the output"));
    }
    Ok((out, false))
}

/// Pure-Rust recursive directory removal that unlocks owner permissions on directories created
/// with restrictive modes by untrusted scripts, without ever following symlinks or spawning `/bin/sh`.
fn remove_tree_force(root: &Path) -> io::Result<()> {
    fn clean(path: &Path, depth: usize) -> io::Result<()> {
        if depth > MAX_CLEAN_DEPTH {
            return Err(io_error(format!(
                "directory nesting exceeds {MAX_CLEAN_DEPTH} while cleaning {}",
                path.display()
            )));
        }
        let meta = match fs::symlink_metadata(path) {
            Ok(m) => m,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e),
        };
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return match fs::remove_file(path) {
                Ok(()) => Ok(()),
                Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
                Err(e) => Err(e),
            };
        }
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o700));
        for entry in fs::read_dir(path)? {
            let entry = entry?;
            clean(&entry.path(), depth + 1)?;
        }
        match fs::remove_dir(path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e),
        }
    }
    clean(root, 0)
}

// ============================================================================
// Configuration & Generalized Checkpoint Validation
// ============================================================================

#[derive(Clone, Debug)]
pub struct CollectorConfig {
    pub remote: Vec<String>,
    pub state: PathBuf,
    pub profile: String,
    pub python: String,
    pub checkpoints: BTreeMap<String, String>,
    pub published: BTreeMap<String, BTreeMap<String, String>>,
    pub verify_weights: bool,
    pub worker_id: String,
    pub turn_script: Option<String>,
    pub job_timeout_secs: u64,
    pub turn_timeout_secs: u64,
    pub turn_idle_secs: u64,
    pub metal_cache_template: Option<String>,
}

impl CollectorConfig {
    pub fn from_file(path: &Path) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        let v: Value = serde_json::from_slice(&bytes)?;
        Self::from_json(&v, &path.display().to_string())
    }

    pub fn from_json(v: &Value, source: &str) -> io::Result<Self> {
        let req_str = |k: &str| -> io::Result<String> {
            v[k].as_str()
                .map(str::to_owned)
                .ok_or_else(|| io_error(format!("{k} is missing from {source}")))
        };

        let state = PathBuf::from(req_str("state")?);
        let profile = req_str("profile")?;
        let python = req_str("python")?;

        let remote = match v.get("remote") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(arr)) => arr
                .iter()
                .map(|x| {
                    x.as_str().map(str::to_owned).ok_or_else(|| {
                        io_error(format!("remote entries in {source} must be strings"))
                    })
                })
                .collect::<io::Result<Vec<_>>>()?,
            Some(_) => {
                return Err(io_error(format!(
                    "remote in {source} must be an array of strings"
                )))
            }
        };

        let mut checkpoints = BTreeMap::new();
        for legacy in ["base", "post"] {
            if let Some(p) = v.get(legacy).and_then(Value::as_str) {
                checkpoints.insert(legacy.to_owned(), p.to_owned());
            }
        }
        if let Some(map_val) = v.get("checkpoints") {
            let obj = map_val
                .as_object()
                .ok_or_else(|| io_error(format!("checkpoints in {source} must be a JSON object")))?;
            for (name, path_val) in obj {
                if !is_valid_checkpoint_name(name) {
                    return Err(io_error(format!(
                        "invalid checkpoint name {name:?} in {source}"
                    )));
                }
                let p = path_val.as_str().ok_or_else(|| {
                    io_error(format!("checkpoint {name:?} in {source} must be a path string"))
                })?;
                checkpoints.insert(name.clone(), p.to_owned());
            }
        }
        if checkpoints.is_empty() {
            return Err(io_error(format!(
                "at least one checkpoint (base/post or checkpoints) is required in {source}"
            )));
        }

        let mut published = BTreeMap::new();
        if let Some(pub_val) = v.get("published").filter(|val| !val.is_null()) {
            let obj = pub_val
                .as_object()
                .ok_or_else(|| io_error(format!("published in {source} must be a JSON object")))?;
            for (ckpt_name, files_val) in obj {
                if !is_valid_checkpoint_name(ckpt_name) {
                    return Err(io_error(format!(
                        "invalid published checkpoint name {ckpt_name:?} in {source}"
                    )));
                }
                let files_obj = files_val.as_object().ok_or_else(|| {
                    io_error(format!(
                        "published.{ckpt_name} in {source} must be an object mapping file -> sha256"
                    ))
                })?;
                if files_obj.is_empty() {
                    return Err(io_error(format!(
                        "published.{ckpt_name} in {source} must list at least one .safetensors file"
                    )));
                }
                let mut digests = BTreeMap::new();
                for (rel, sha_val) in files_obj {
                    if !is_valid_relative_subpath(rel) || !rel.ends_with(".safetensors") {
                        return Err(io_error(format!(
                            "invalid published safetensors path {rel:?} for '{ckpt_name}' in {source}"
                        )));
                    }
                    let sha = sha_val.as_str().ok_or_else(|| {
                        io_error(format!(
                            "published.{ckpt_name}.{rel} in {source} must be a sha256 hex string"
                        ))
                    })?;
                    if decode_hex_32(sha).is_none() {
                        return Err(io_error(format!(
                            "invalid sha256 digest for published.{ckpt_name}.{rel} in {source}"
                        )));
                    }
                    digests.insert(rel.clone(), sha.to_owned());
                }
                published.insert(ckpt_name.clone(), digests);
            }
        }

        let verify_weights = match v.get("verify_weights") {
            None | Some(Value::Null) => true,
            Some(Value::Bool(b)) => *b,
            Some(_) => {
                return Err(io_error(format!(
                    "verify_weights in {source} must be a boolean"
                )))
            }
        };

        let worker_id = match v.get("worker_id") {
            None | Some(Value::Null) => "mac".to_owned(),
            Some(Value::String(s)) => {
                if !is_valid_worker_id(s) {
                    return Err(io_error(format!("invalid worker_id {s:?} in {source}")));
                }
                s.clone()
            }
            Some(_) => {
                return Err(io_error(format!(
                    "worker_id in {source} must be a string"
                )))
            }
        };

        let turn_script = match v.get("turn_script") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.clone()),
            Some(_) => {
                return Err(io_error(format!(
                    "turn_script in {source} must be a string"
                )))
            }
        };

        let opt_timeout = |key: &str, default: u64| -> io::Result<u64> {
            match v.get(key) {
                None | Some(Value::Null) => Ok(default),
                Some(val) => match val.as_u64() {
                    Some(n) if n >= 1 => Ok(n),
                    _ => Err(io_error(format!(
                        "{key} in {source} must be a positive integer"
                    ))),
                },
            }
        };
        let job_timeout_secs = opt_timeout("job_timeout_secs", INKLING_JOB_TIMEOUT_SECS)?;
        let turn_timeout_secs = opt_timeout("turn_timeout_secs", INKLING_TURN_TIMEOUT_SECS)?;
        let turn_idle_secs = match v.get("turn_idle_secs") {
            None | Some(Value::Null) => INKLING_TURN_IDLE_SECS,
            Some(val) => match val.as_u64() {
                Some(n) if n <= MAX_TURN_IDLE_SECS => n,
                Some(n) => {
                    return Err(io_error(format!(
                        "turn_idle_secs {n} in {source} exceeds maximum {MAX_TURN_IDLE_SECS}"
                    )))
                }
                None => {
                    return Err(io_error(format!(
                        "turn_idle_secs in {source} must be a non-negative integer"
                    )))
                }
            },
        };
        let metal_cache_template = match v.get("metal_cache_template") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.clone()),
            Some(_) => {
                return Err(io_error(format!(
                    "metal_cache_template in {source} must be a string"
                )))
            }
        };

        Ok(Self {
            remote,
            state,
            profile,
            python,
            checkpoints,
            published,
            verify_weights,
            worker_id,
            turn_script,
            job_timeout_secs,
            turn_timeout_secs,
            turn_idle_secs,
            metal_cache_template,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JobMode {
    Script {
        primary_checkpoint: String,
        secondary_checkpoint: String,
        checkpoint_spec: String,
        script: String,
        rest: Vec<String>,
    },
    Turn {
        checkpoint_name: String,
    },
}

fn validate_registered_checkpoint(
    name: &str,
    checkpoints: &BTreeMap<String, String>,
) -> Result<String, String> {
    if !is_valid_checkpoint_name(name) {
        return Err(format!("invalid checkpoint name: {name}"));
    }
    if !checkpoints.contains_key(name) {
        return Err(format!("unknown checkpoint: {name}"));
    }
    Ok(name.to_owned())
}

/// Validates and resolves a job header before anything is recorded in `Journal` or executed.
pub fn validate_job_header(
    head: &Value,
    checkpoints: &BTreeMap<String, String>,
) -> Result<JobMode, String> {
    let kind_is_turn = head.get("kind").and_then(Value::as_str) == Some("turn");
    let first_arg = head
        .get("args")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str);

    if kind_is_turn {
        let raw_ckpt = head
            .get("checkpoint")
            .and_then(Value::as_str)
            .or_else(|| first_arg.map(|s| s.strip_prefix("turn:").unwrap_or(s)))
            .ok_or_else(|| "turn job requires a checkpoint".to_owned())?;
        let checkpoint_name = validate_registered_checkpoint(raw_ckpt, checkpoints)?;
        return Ok(JobMode::Turn { checkpoint_name });
    }

    if let Some(arg0) = first_arg {
        if let Some(ckpt) = arg0.strip_prefix("turn:") {
            let args = head["args"]
                .as_array()
                .ok_or_else(|| "no arguments".to_owned())?;
            if !args.iter().all(Value::is_string) {
                return Err("arguments must be strings".to_owned());
            }
            let checkpoint_name = validate_registered_checkpoint(ckpt, checkpoints)?;
            return Ok(JobMode::Turn { checkpoint_name });
        }
        if arg0 == "turn" {
            let args = head["args"]
                .as_array()
                .ok_or_else(|| "no arguments".to_owned())?;
            if args.len() < 2 || !args.iter().all(Value::is_string) {
                return Err("turn job requires a checkpoint".to_owned());
            }
            let checkpoint_name =
                validate_registered_checkpoint(args[1].as_str().unwrap(), checkpoints)?;
            return Ok(JobMode::Turn { checkpoint_name });
        }
    }

    let args = head["args"]
        .as_array()
        .ok_or_else(|| "no arguments".to_owned())?;
    if args.len() < 2 || !args.iter().all(Value::is_string) {
        return Err("needs a model and a script".to_owned());
    }
    let checkpoint_spec = args[0].as_str().unwrap();
    let script = args[1].as_str().unwrap();

    let (primary_checkpoint, secondary_checkpoint) = if checkpoint_spec == "both" {
        (
            validate_registered_checkpoint("base", checkpoints)?,
            validate_registered_checkpoint("post", checkpoints)?,
        )
    } else if let Some(pair_rest) = checkpoint_spec.strip_prefix("pair:") {
        let Some((a, b)) = pair_rest.split_once(':') else {
            return Err("pair model must be pair:<ckptA>:<ckptB>".to_owned());
        };
        if b.contains(':') {
            return Err("pair model must name exactly two checkpoints".to_owned());
        }
        (
            validate_registered_checkpoint(a, checkpoints)?,
            validate_registered_checkpoint(b, checkpoints)?,
        )
    } else {
        let c = validate_registered_checkpoint(checkpoint_spec, checkpoints)?;
        (c.clone(), c)
    };

    if script.is_empty()
        || script.starts_with(['/', '-'])
        || script.contains('\0')
        || script.split('/').any(|p| p == "..")
    {
        return Err("the script must be inside the input folder".to_owned());
    }

    let rest = args[2..]
        .iter()
        .map(|v| v.as_str().unwrap().to_owned())
        .collect();

    Ok(JobMode::Script {
        primary_checkpoint,
        secondary_checkpoint,
        checkpoint_spec: checkpoint_spec.to_owned(),
        script: script.to_owned(),
        rest,
    })
}

// ============================================================================
// Rust-Level Cryptographic Safetensors Weight Verification
// ============================================================================

#[derive(Clone, Debug)]
struct CachedFileHash {
    file_size: u64,
    mtime_sec: i64,
    mtime_nsec: i64,
    ino: u64,
    sha256: [u8; 32],
}

fn load_weight_cache(path: &Path) -> BTreeMap<String, CachedFileHash> {
    let mut out = BTreeMap::new();
    let Ok(bytes) = fs::read(path) else {
        return out;
    };
    let Ok(v) = serde_json::from_slice::<Value>(&bytes) else {
        return out;
    };
    if v.get("version").and_then(Value::as_u64) != Some(WEIGHT_CACHE_VERSION) {
        return out;
    }
    let Some(files) = v.get("files").and_then(Value::as_object) else {
        return out;
    };
    for (k, entry) in files {
        let (Some(file_size), Some(mtime_sec), Some(mtime_nsec), Some(ino), Some(sha_hex)) = (
            entry.get("file_size").and_then(Value::as_u64),
            entry.get("mtime_sec").and_then(Value::as_i64),
            entry.get("mtime_nsec").and_then(Value::as_i64),
            entry.get("ino").and_then(Value::as_u64),
            entry.get("sha256").and_then(Value::as_str),
        ) else {
            continue;
        };
        let Some(sha256) = decode_hex_32(sha_hex) else {
            continue;
        };
        out.insert(
            k.clone(),
            CachedFileHash {
                file_size,
                mtime_sec,
                mtime_nsec,
                ino,
                sha256,
            },
        );
    }
    out
}

fn save_weight_cache(path: &Path, cache: &BTreeMap<String, CachedFileHash>) -> io::Result<()> {
    let mut files = Map::new();
    for (k, entry) in cache {
        files.insert(
            k.clone(),
            json!({
                "file_size": entry.file_size,
                "mtime_sec": entry.mtime_sec,
                "mtime_nsec": entry.mtime_nsec,
                "ino": entry.ino,
                "sha256": encode_hex(&entry.sha256),
            }),
        );
    }
    let doc = json!({
        "version": WEIGHT_CACHE_VERSION,
        "files": Value::Object(files),
    });
    let payload = format!("{doc}\n");
    write_file_atomic_with(path, |f| f.write_all(payload.as_bytes()))
}

fn collect_safetensors(
    root: &Path,
    dir: &Path,
    depth: usize,
    visited_dirs: &mut BTreeSet<(u64, u64)>,
    found: &mut Vec<(String, PathBuf)>,
) -> io::Result<()> {
    if depth > MAX_WALK_DEPTH {
        return Err(io_error(format!(
            "checkpoint directory depth exceeds {MAX_WALK_DEPTH}: {}",
            dir.display()
        )));
    }
    let dir_meta = fs::metadata(dir)?;
    if !visited_dirs.insert((dir_meta.dev(), dir_meta.ino())) {
        return Ok(());
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        if name.to_string_lossy().starts_with('.') {
            continue;
        }
        let path = entry.path();
        let meta = match fs::metadata(&path) {
            Ok(m) => m,
            Err(e) => {
                if path
                    .extension()
                    .and_then(|x| x.to_str())
                    .is_some_and(|x| x == "safetensors")
                {
                    return Err(io_error(format!(
                        "unreadable safetensors file {}: {e}",
                        path.display()
                    )));
                }
                continue;
            }
        };
        if meta.is_dir() {
            collect_safetensors(root, &path, depth + 1, visited_dirs, found)?;
        } else if meta.is_file()
            && path
                .extension()
                .and_then(|x| x.to_str())
                .is_some_and(|x| x == "safetensors")
        {
            let rel = path
                .strip_prefix(root)
                .map_err(io::Error::other)?
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            found.push((rel, path));
        }
    }
    Ok(())
}

/// Recursively collects every non-dot regular file under `dir` for worker checkpoint fingerprinting
/// (covering `.safetensors`, `tokenizer.json`, `chat_template.jinja`, `config.json`, etc.).
fn collect_all_files(
    root: &Path,
    dir: &Path,
    depth: usize,
    visited_dirs: &mut BTreeSet<(u64, u64)>,
    found: &mut Vec<(String, PathBuf)>,
) -> io::Result<()> {
    if depth > MAX_WALK_DEPTH {
        return Err(io_error(format!(
            "checkpoint directory depth exceeds {MAX_WALK_DEPTH}: {}",
            dir.display()
        )));
    }
    let dir_meta = fs::metadata(dir)?;
    if !visited_dirs.insert((dir_meta.dev(), dir_meta.ino())) {
        return Ok(());
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        if name.to_string_lossy().starts_with('.') {
            continue;
        }
        let path = entry.path();
        let meta = match fs::metadata(&path) {
            Ok(m) => m,
            Err(_) => continue,
        };
        if meta.is_dir() {
            collect_all_files(root, &path, depth + 1, visited_dirs, found)?;
        } else if meta.is_file() {
            let rel = path
                .strip_prefix(root)
                .map_err(io::Error::other)?
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            found.push((rel, path));
        }
    }
    Ok(())
}

/// SHA-256 for multi-gigabyte weight files. On macOS this calls libSystem's CommonCrypto, which uses
/// the CPU's SHA instructions; the `sha2` crate does so on aarch64 only with the extra `sha2-asm` crate.
#[cfg(target_os = "macos")]
mod bulk_sha256 {
    /// `CC_SHA256_CTX` from `<CommonCrypto/CommonDigest.h>`: `count[2]`, `hash[8]`, `wbuf[16]`.
    #[repr(C)]
    struct Context {
        count: [u32; 2],
        hash: [u32; 8],
        wbuf: [u32; 16],
    }

    extern "C" {
        fn CC_SHA256_Init(c: *mut Context) -> libc::c_int;
        fn CC_SHA256_Update(c: *mut Context, data: *const libc::c_void, len: u32) -> libc::c_int;
        fn CC_SHA256_Final(md: *mut u8, c: *mut Context) -> libc::c_int;
    }

    pub struct BulkSha256(Context);

    impl BulkSha256 {
        pub fn new() -> Self {
            let mut c = Context { count: [0; 2], hash: [0; 8], wbuf: [0; 16] };
            // SAFETY: `c` is a live, exclusively borrowed context with the C layout.
            let ok = unsafe { CC_SHA256_Init(&mut c) };
            assert_eq!(ok, 1, "CC_SHA256_Init failed");
            Self(c)
        }

        pub fn update(&mut self, data: &[u8]) {
            for part in data.chunks(1 << 30) {
                // SAFETY: `self.0` was initialized in `new`; `part` is readable for `part.len()`,
                // which `chunks` bounds below `u32::MAX`.
                let ok = unsafe {
                    CC_SHA256_Update(&mut self.0, part.as_ptr().cast(), part.len() as u32)
                };
                assert_eq!(ok, 1, "CC_SHA256_Update failed");
            }
        }

        pub fn finalize(mut self) -> [u8; 32] {
            let mut digest = [0u8; 32];
            // SAFETY: `digest` holds CC_SHA256_DIGEST_LENGTH (32) bytes; the context is consumed.
            let ok = unsafe { CC_SHA256_Final(digest.as_mut_ptr(), &mut self.0) };
            assert_eq!(ok, 1, "CC_SHA256_Final failed");
            digest
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod bulk_sha256 {
    use sha2::{Digest, Sha256};

    pub struct BulkSha256(Sha256);

    impl BulkSha256 {
        pub fn new() -> Self {
            Self(Sha256::new())
        }

        pub fn update(&mut self, data: &[u8]) {
            self.0.update(data);
        }

        pub fn finalize(self) -> [u8; 32] {
            self.0.finalize().into()
        }
    }
}

fn hash_file_chunked(path: &Path, expected_size: u64, buf: &mut [u8]) -> io::Result<[u8; 32]> {
    assert!(!buf.is_empty(), "hash buffer must be non-empty");
    let mut f = File::open(path)?;
    let mut hasher = bulk_sha256::BulkSha256::new();
    let mut total = 0u64;
    loop {
        let n = f.read(buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total = total
            .checked_add(n as u64)
            .ok_or_else(|| io_error("file byte count overflow"))?;
    }
    if total != expected_size {
        return Err(io_error(format!(
            "safetensors file {} changed while hashing (expected {expected_size} bytes, read {total})",
            path.display()
        )));
    }
    Ok(hasher.finalize())
}

/// Computes deterministic chunked SHA-256 digests over every configured checkpoint whose path is
/// not the explicit test stand-in `"none"`, cached in `<state_dir>/weight-hashes.json` keyed by
/// `(canonical_path, file_size, mtime_sec, mtime_nsec, ino)`, and verifies every checkpoint's
/// exact set of `.safetensors` file digests against `published`.
///
/// Fails closed if any non-`"none"` checkpoint has no `published` entry, its directory is missing
/// or contains zero `.safetensors` files, any expected file is missing, any extra `.safetensors`
/// file is present, or any digest differs from `published`.
pub fn verify_checkpoint_weights(
    state_dir: &Path,
    checkpoints: &BTreeMap<String, String>,
    published: &BTreeMap<String, BTreeMap<String, String>>,
) -> io::Result<BTreeMap<String, String>> {
    fs::create_dir_all(state_dir)?;
    let cache_path = state_dir.join("weight-hashes.json");
    let mut cache = load_weight_cache(&cache_path);
    let mut cache_dirty = false;
    let mut chunk_buf: Option<Vec<u8>> = None;
    let mut verified = BTreeMap::new();

    for (name, dir_str) in checkpoints {
        if dir_str == "none" {
            continue; // explicit test stand-in (e.g., tests/mac.nix)
        }
        let expected = published.get(name).ok_or_else(|| {
            io_error(format!(
                "checkpoint '{name}' has no published digests configured"
            ))
        })?;
        let dir = Path::new(dir_str);
        if !dir.is_dir() {
            return Err(io_error(format!(
                "checkpoint '{name}' directory does not exist: {}",
                dir.display()
            )));
        }
        let mut found = Vec::new();
        let mut visited_dirs = BTreeSet::new();
        collect_safetensors(dir, dir, 0, &mut visited_dirs, &mut found)?;
        if found.is_empty() {
            return Err(io_error(format!(
                "checkpoint '{name}' contains no .safetensors files: {}",
                dir.display()
            )));
        }
        found.sort_by(|a, b| a.0.cmp(&b.0));

        let mut ckpt_hasher = Sha256::new();
        ckpt_hasher.update(b"safetensors-checkpoint-v1\0");
        ckpt_hasher.update((found.len() as u64).to_le_bytes());
        let mut shard_hashes = BTreeMap::new();

        for (rel, file_path) in &found {
            let meta = fs::metadata(file_path)?;
            let canon = fs::canonicalize(file_path)?;
            let canon_key = canon.to_string_lossy().into_owned();
            let (file_size, mtime_sec, mtime_nsec, ino) =
                (meta.len(), meta.mtime(), meta.mtime_nsec(), meta.ino());

            let file_sha = match cache.get(&canon_key) {
                Some(entry)
                    if entry.file_size == file_size
                        && entry.mtime_sec == mtime_sec
                        && entry.mtime_nsec == mtime_nsec
                        && entry.ino == ino =>
                {
                    entry.sha256
                }
                _ => {
                    let buf = chunk_buf.get_or_insert_with(|| vec![0u8; HASH_CHUNK_BYTES]);
                    let digest = hash_file_chunked(&canon, file_size, buf)?;
                    cache.insert(
                        canon_key,
                        CachedFileHash {
                            file_size,
                            mtime_sec,
                            mtime_nsec,
                            ino,
                            sha256: digest,
                        },
                    );
                    cache_dirty = true;
                    digest
                }
            };

            ckpt_hasher.update((rel.len() as u64).to_le_bytes());
            ckpt_hasher.update(rel.as_bytes());
            ckpt_hasher.update(file_size.to_le_bytes());
            ckpt_hasher.update(file_sha);
            shard_hashes.insert(rel.clone(), file_sha);
        }

        if cache_dirty {
            save_weight_cache(&cache_path, &cache)?;
            cache_dirty = false;
        }

        let found_hex: BTreeMap<String, String> = shard_hashes
            .iter()
            .map(|(f, h)| (f.clone(), encode_hex(h)))
            .collect();
        if &found_hex != expected {
            return Err(io_error(format!(
                "'{name}' isn't the published checkpoint: found {found_hex:?}, expected {expected:?}"
            )));
        }

        let ckpt_digest: [u8; 32] = ckpt_hasher.finalize().into();
        verified.insert(name.clone(), encode_hex(&ckpt_digest));
    }

    Ok(verified)
}

// ============================================================================
// WorkerEpoch Fencing & Remote Transport
// ============================================================================

/// Parses a `WorkerEpoch` returned by `lab job-fence <worker_id>` (either plain decimal `u64`
/// or JSON `{"epoch": N}` / `{"worker_epoch": N}`).
pub fn parse_worker_epoch(bytes: &[u8]) -> io::Result<u64> {
    let text = std::str::from_utf8(bytes)
        .map_err(|e| io_error(format!("invalid UTF-8 from job-fence: {e}")))?
        .trim();
    if let Ok(n) = text.parse::<u64>() {
        if n == 0 {
            return Err(io_error("worker epoch must be >= 1"));
        }
        return Ok(n);
    }
    if let Ok(v) = serde_json::from_str::<Value>(text) {
        if let Some(n) = v["epoch"].as_u64().or_else(|| v["worker_epoch"].as_u64()) {
            if n == 0 {
                return Err(io_error("worker epoch must be >= 1"));
            }
            return Ok(n);
        }
    }
    Err(io_error(format!(
        "invalid worker epoch from job-fence: {text:?}"
    )))
}

/// Stamps `"worker_epoch"` and `"worker_id"` onto every `job-put` header.
pub fn stamp_worker_fence_header(mut head: Value, worker_id: &str, epoch: u64) -> Value {
    assert!(epoch >= 1, "worker epoch must be >= 1");
    if let Value::Object(ref mut map) = head {
        map.insert("worker_epoch".to_owned(), json!(epoch));
        map.insert("worker_id".to_owned(), json!(worker_id));
    }
    head
}

/// Invokes `lab` on the Minisforum with bounded stdout capture. Control only goes Mac -> Minisforum.
pub fn run_remote_lab(lab: &[String], args: &[&str], input: Option<&[u8]>) -> io::Result<Vec<u8>> {
    let args: Vec<&str> = args.iter().copied().filter(|a| !a.is_empty()).collect();
    let (program, first) = lab
        .split_first()
        .ok_or_else(|| io_error("remote is missing"))?;
    let mut child = Command::new(program)
        .args(first)
        .args(&args)
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .stdin(if input.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .spawn()?;
    if let Some(b) = input {
        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| io_error("remote stdin pipe missing"))?;
        let write_res = stdin.write_all(b);
        drop(stdin);
        if let Err(e) = write_res {
            let _ = child.kill();
            let _ = child.wait();
            return Err(e);
        }
    }
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| io_error("remote stdout pipe missing"))?;
    let mut out = Vec::new();
    let read_res = stdout
        .take(MAX_REMOTE_OUTPUT_BYTES.saturating_add(1))
        .read_to_end(&mut out);
    if out.len() as u64 > MAX_REMOTE_OUTPUT_BYTES {
        let _ = child.kill();
        let _ = child.wait();
        return Err(io_error(format!(
            "lab {} output exceeded {} MB",
            args.first().copied().unwrap_or(""),
            MAX_REMOTE_OUTPUT_BYTES >> 20
        )));
    }
    if let Err(e) = read_res {
        let _ = child.kill();
        let _ = child.wait();
        return Err(e);
    }
    let status = child.wait()?;
    if status.success() {
        Ok(out)
    } else {
        Err(io_error(format!(
            "lab {} failed",
            args.first().copied().unwrap_or("")
        )))
    }
}

/// Streams a framed job directly from `remote` stdout using `read_frame_bounded`, aborting
/// immediately before allocating if `bytes > max_bytes`.
pub fn stream_remote_frame(
    lab: &[String],
    args: &[&str],
    max_bytes: u64,
) -> io::Result<(Value, Vec<u8>)> {
    let args: Vec<&str> = args.iter().copied().filter(|a| !a.is_empty()).collect();
    let (program, first) = lab
        .split_first()
        .ok_or_else(|| io_error("remote is missing"))?;
    let mut child = Command::new(program)
        .args(first)
        .args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| io_error("remote stdout pipe missing"))?;
    let received = read_frame_bounded(stdout, max_bytes);
    match received {
        Ok(pair) => {
            let status = child.wait()?;
            if status.success() {
                Ok(pair)
            } else {
                Err(io_error(format!(
                    "lab {} failed",
                    args.first().copied().unwrap_or("")
                )))
            }
        }
        Err(e) => {
            let _ = child.kill();
            let _ = child.wait();
            Err(e)
        }
    }
}

// ============================================================================
// Replay Digest Verification
// ============================================================================

/// Path where the raw framed Inkling job input (`<head>\n<body>`) is persisted. Not in `results/`:
/// experiments read every `results/{run}-*` as a reply.
pub fn saved_input_path(state: &Path, run: &str, id: &str) -> PathBuf {
    state.join("inputs").join(format!("{run}-{id}.input"))
}

/// Verifies a persisted `.input` frame matches `expected_hash` (`job_content_hash(&head, &body)`).
pub fn verify_saved_input_frame(path: &Path, expected_hash: &[u8; 32]) -> io::Result<()> {
    let (saved_head, saved_body) =
        read_frame_bounded_exact(open_regular_nofollow(path)?, MAX_JOB_PAYLOAD_BYTES)?;
    let actual = job_content_hash(&saved_head, &saved_body);
    if actual != *expected_hash {
        return Err(invalid_data_error(format!(
            "saved input digest mismatch at {}: expected {}, got {}",
            path.display(),
            encode_hex(expected_hash),
            encode_hex(&actual),
        )));
    }
    Ok(())
}

/// Atomically persists the raw framed job input if absent, or verifies it matches `expected_hash`
/// if already present (failing closed on tamper or symlinks).
fn persist_or_verify_saved_input(
    path: &Path,
    head: &Value,
    body: &[u8],
    expected_hash: &[u8; 32],
) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(_) => verify_saved_input_frame(path, expected_hash),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            write_file_atomic_with(path, |f| write_frame(f, head, body))
        }
        Err(e) => Err(e),
    }
}

/// Looks up the recorded `"output"` SHA-256 digest for a settled `(caller, key)` `"reply"` record
/// in `journal_path`. Returns `Ok(None)` if the reply record omitted `"output"`, or fails closed
/// with `InvalidData` if `"output"` is present but malformed.
pub fn recorded_reply_output_digest(
    journal_path: &Path,
    caller: u32,
    key: u64,
) -> io::Result<Option<[u8; 32]>> {
    let file = open_regular_nofollow(journal_path)?;
    let reader = BufReader::new(file);
    let mut recorded: Option<[u8; 32]> = None;
    for line in reader.lines() {
        let line = line?;
        if line.is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(&line)
            .map_err(|e| invalid_data_error(format!("damaged journal line during replay check: {e}")))?;
        if v.get("event").and_then(Value::as_str) != Some("reply") {
            continue;
        }
        if v.get("caller").and_then(Value::as_u64) != Some(caller as u64)
            || v.get("key").and_then(Value::as_u64) != Some(key)
        {
            continue;
        }
        if let Some(output_val) = v.get("what").and_then(|w| w.get("output")) {
            let hex_str = output_val.as_str().ok_or_else(|| {
                invalid_data_error("journal reply 'output' digest must be a hex string")
            })?;
            let digest = decode_hex_32(hex_str).ok_or_else(|| {
                invalid_data_error("journal reply 'output' digest is not valid 32-byte hex")
            })?;
            recorded = Some(digest);
        }
    }
    Ok(recorded)
}

/// Verifies a saved reply payload against the `"output"` SHA-256 recorded in the journal (if any).
pub fn verify_saved_reply_digest(
    journal_path: &Path,
    caller: u32,
    key: u64,
    saved_body: &[u8],
) -> io::Result<()> {
    if let Some(expected) = recorded_reply_output_digest(journal_path, caller, key)? {
        let actual = sha256_length_prefixed(&[saved_body]);
        if actual != expected {
            return Err(invalid_data_error(format!(
                "saved reply digest mismatch for caller={caller} key={key}: expected {}, got {}",
                encode_hex(&expected),
                encode_hex(&actual),
            )));
        }
    }
    Ok(())
}

// ============================================================================
// Built-in Sandboxed Inkling Agent Turn Driver
// ============================================================================

/// Self-contained Python turn driver executed inside `sandbox-exec` (`inkling.sb`) for
/// `cli = "inkling"` agent turns. Speaks Inkling-2-Mini's native chat template & response format.
pub const INKLING_TURN_DRIVER_PY: &str = r#"import json
import os
import re
import sys
from pathlib import Path


def parse_inkling_output(raw: str):
    cleaned = raw.split("<|content_model_end_sampling|>", 1)[0]
    reasoning_parts = []
    text_parts = []
    tool_calls = []
    parse_errors = []

    seg_re = re.compile(
        r"(?:<\|message_model\|>([^<]*))?"
        r"(<\|content_thinking\|>|<\|content_text\|>|<\|content_tool_error\|>|<\|content_invoke_tool_text\|>|<\|content_invoke_tool_json\|>)"
        r"(.*?)(?:<\|end_message\|>|$)",
        re.DOTALL,
    )
    matches = list(seg_re.finditer(cleaned))
    if not matches:
        text = cleaned.strip()
        return text, "", [], None

    for idx, m in enumerate(matches):
        header_name = (m.group(1) or "").strip()
        kind = m.group(2)
        body = m.group(3)
        if kind == "<|content_thinking|>":
            reasoning_parts.append(body)
        elif kind in (
            "<|content_text|>",
            "<|content_tool_error|>",
            "<|content_invoke_tool_text|>",
        ):
            text_parts.append(body)
        elif kind == "<|content_invoke_tool_json|>":
            closed = m.group(0).endswith("<|end_message|>")
            try:
                payload = json.loads(body)
                if not isinstance(payload, dict):
                    raise TypeError(
                        f"tool call payload must be a JSON object, got {type(payload).__name__}"
                    )
                fn_name = payload.get("name") or header_name
                if not isinstance(fn_name, str) or not fn_name:
                    raise ValueError("tool call missing function name")
                if "args" in payload:
                    fn_args = payload["args"]
                elif "arguments" in payload:
                    fn_args = payload["arguments"]
                else:
                    fn_args = {}
                if isinstance(fn_args, str):
                    fn_args = json.loads(fn_args)
                if not isinstance(fn_args, dict):
                    raise TypeError(
                        f"tool call arguments must be an object, got {type(fn_args).__name__}"
                    )
                tool_calls.append({
                    "id": f"call_{idx}",
                    "type": "function",
                    "function": {"name": fn_name, "arguments": fn_args},
                })
            except (json.JSONDecodeError, ValueError, TypeError, AttributeError) as exc:
                suffix = " (truncated before <|end_message|>)" if not closed else ""
                parse_errors.append(f"segment {idx}{suffix}: {exc}")

    parse_error = "; ".join(parse_errors) if parse_errors else None
    return "".join(text_parts), "".join(reasoning_parts), tool_calls, parse_error


DEFAULT_TOOLS = [{
    "type": "function",
    "function": {
        "name": "execute",
        "description": "Run a bash command in your Linux computer.",
        "parameters": {
            "type": "object",
            "required": ["command"],
            "properties": {
                "command": {"type": "string"},
                "timeout": {"type": "integer", "description": "Seconds, 1 to 3600. Default 120."},
            },
        },
    },
}]


def canonicalize_tool_calls(raw_tool_calls, msg_idx: int):
    canonical = []
    for tc_idx, tc in enumerate(raw_tool_calls):
        if not isinstance(tc, dict):
            raise ValueError(f"message {msg_idx} tool_call {tc_idx} must be an object")
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        fn_name = fn.get("name")
        if not isinstance(fn_name, str) or not fn_name:
            raise ValueError(f"message {msg_idx} tool_call {tc_idx} missing function name")
        raw_args = fn.get("arguments", fn.get("args", {}))
        if raw_args is None:
            args = {}
        elif isinstance(raw_args, str):
            args = json.loads(raw_args) if raw_args.strip() else {}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            raise TypeError(
                f"message {msg_idx} tool_call {tc_idx} arguments must be an object"
            )
        if not isinstance(args, dict):
            raise TypeError(
                f"message {msg_idx} tool_call {tc_idx} arguments must decode to an object"
            )
        canonical.append({
            "id": tc.get("id") or f"call_{msg_idx}_{tc_idx}",
            "type": tc.get("type") or "function",
            "function": {"name": fn_name, "arguments": args},
        })
    return canonical


def normalize_messages(raw_messages):
    out = []
    for idx, m in enumerate(raw_messages):
        if not isinstance(m, dict):
            continue
        msg = dict(m)
        role = msg.get("role")
        cmd = msg.pop("command", None)
        if role == "assistant":
            if msg.get("tool_calls"):
                msg["tool_calls"] = canonicalize_tool_calls(msg["tool_calls"], idx)
            elif isinstance(cmd, str):
                msg["tool_calls"] = [{
                    "id": f"call_{idx}",
                    "type": "function",
                    "function": {"name": "execute", "arguments": {"command": cmd}},
                }]
            if "reasoning_content" in m and m["reasoning_content"] is not None:
                msg["reasoning_content"] = str(m["reasoning_content"])
        elif role == "tool":
            if "tool_call_id" in m and m["tool_call_id"] is not None:
                msg["tool_call_id"] = str(m["tool_call_id"])
            if "name" in m and m["name"] is not None:
                msg["name"] = str(m["name"])
        out.append(msg)
    return out


def render_prompt(tokenizer, req):
    messages = normalize_messages(req.get("messages", []))
    tools = DEFAULT_TOOLS if req.get("tools") is None else req["tools"]
    effort = req.get("reasoning_effort")
    if effort is None:
        effort = req.get("effort")
    has_template = hasattr(tokenizer, "apply_chat_template") and bool(
        getattr(tokenizer, "chat_template", None)
    )
    if has_template:
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        if tools:
            kwargs["tools"] = tools
        if effort is not None:
            kwargs["reasoning_effort"] = effort
        try:
            return tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError:
            kwargs.pop("reasoning_effort", None)
            return tokenizer.apply_chat_template(messages, **kwargs)
    if tools:
        raise ValueError(
            "tools were requested, but this checkpoint has no chat_template; "
            "refusing plaintext fallback without tool declarations"
        )
    lines = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            content = "".join(
                p.get("text", "") if isinstance(p, dict) else str(p) for p in content
            )
        lines.append(f"{role}: {content}")
    lines.append("assistant:")
    return "\n".join(lines)


def build_turn_response(
    raw_text: str,
    prompt_tokens: int,
    completion_tokens: int,
    max_tokens: int,
):
    content, reasoning_content, tool_calls, parse_error = parse_inkling_output(raw_text)
    hit_eos = "<|content_model_end_sampling|>" in raw_text
    if parse_error is not None:
        finish_reason = "malformed_tool_call"
    elif not hit_eos and completion_tokens >= max_tokens:
        finish_reason = "length"
    elif tool_calls:
        finish_reason = "tool_calls"
    elif not content.strip():
        finish_reason = "empty_response"
    else:
        finish_reason = "stop"

    first_cmd = None
    first_timeout = None
    first_tool_call = None
    for tc in tool_calls:
        fn = tc.get("function", {})
        args = fn.get("arguments", {})
        if isinstance(args, dict) and isinstance(args.get("command"), str):
            first_cmd = args["command"]
            timeout_val = args.get("timeout")
            if isinstance(timeout_val, int) and not isinstance(timeout_val, bool):
                first_timeout = timeout_val
            first_tool_call = {
                "id": tc.get("id"),
                "name": fn.get("name", "execute"),
                "command": first_cmd,
                "timeout": first_timeout,
                "arguments": args,
            }
            break

    ok = (parse_error is None) and finish_reason in ("stop", "tool_calls")
    resp = {
        "ok": ok,
        "role": "assistant",
        "text": content,
        "content": content,
        "reasoning_content": reasoning_content,
        "tool_calls": tool_calls,
        "command": first_cmd,
        "done": ok and finish_reason == "stop",
        "finish_reason": finish_reason,
        "raw_output": raw_text,
        "usage": {
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        },
    }
    if parse_error is not None:
        resp["parse_error"] = parse_error
    if first_timeout is not None:
        resp["timeout"] = first_timeout
    if first_tool_call is not None:
        resp["tool_call"] = first_tool_call
    return resp


def parse_generation_params(req: dict):
    raw_seed = req.get("seed")
    seed = None if raw_seed is None else int(raw_seed)
    raw_max = req.get("max_tokens")
    max_tokens = max(1, min(int(4096 if raw_max is None else raw_max), 16384))
    raw_temp = req.get("temperature")
    temperature = float(0.0 if raw_temp is None else raw_temp)
    raw_top_p = req.get("top_p")
    top_p = float(1.0 if raw_top_p is None else raw_top_p)
    return {
        "seed": seed,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
    }


def load_backend(weights_dir: str):
    try:
        import mlx_vlm

        model, processor = mlx_vlm.load(weights_dir)
        tokenizer = getattr(processor, "tokenizer", processor)
        return ("vlm", mlx_vlm, model, processor, tokenizer)
    except Exception as vlm_err:
        try:
            import mlx_lm

            model, tokenizer = mlx_lm.load(weights_dir)
            return ("lm", mlx_lm, model, None, tokenizer)
        except Exception as lm_err:
            raise RuntimeError(
                f"mlx_vlm failed ({vlm_err}); mlx_lm fallback failed ({lm_err})"
            ) from lm_err


def generate_turn_with_backend(backend, req: dict):
    import mlx.core as mx

    params = parse_generation_params(req)
    seed = params["seed"]
    max_tokens = params["max_tokens"]
    temperature = params["temperature"]
    top_p = params["top_p"]

    prompt = render_prompt(backend[4], req)
    # Seed AFTER model load (load() consumes global MLX RNG state) and reseed from os.urandom
    # when unseeded so an unseeded turn never inherits a prior turn's deterministic seed.
    if seed is not None:
        mx.random.seed(seed)
    else:
        mx.random.seed(int.from_bytes(os.urandom(4), "little"))
    mx.reset_peak_memory()

    raw_text = None
    prompt_tokens = 0
    completion_tokens = 0

    if backend[0] == "vlm":
        _, mlx_vlm, model, processor, _ = backend
        result = mlx_vlm.generate(
            model,
            processor,
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            verbose=False,
        )
        mx.synchronize()
        if isinstance(result, str):
            raw_text = result
        else:
            raw_text = getattr(result, "text", str(result))
            prompt_tokens = int(getattr(result, "prompt_tokens", 0) or 0)
            completion_tokens = int(getattr(result, "generation_tokens", 0) or 0)
    else:
        _, mlx_lm, model, _, tokenizer = backend
        from mlx_lm.sample_utils import make_sampler

        sampler = make_sampler(temp=temperature, top_p=top_p)
        raw_text = mlx_lm.generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=sampler,
            verbose=False,
        )
        mx.synchronize()
        prompt_tokens = len(tokenizer.encode(prompt))
        completion_tokens = len(tokenizer.encode(raw_text))

    return build_turn_response(raw_text, prompt_tokens, completion_tokens, max_tokens)


def generate_turn(weights_dir: str, req: dict):
    backend = load_backend(weights_dir)
    return generate_turn_with_backend(backend, req)


def serve_loop():
    import gc
    import select
    import mlx.core as mx

    # Isolate the acknowledgement pipe fd BEFORE importing/loading MLX so stray stdout prints
    # (e.g. mlx_vlm wired_limit warnings) go to stderr/log and never corrupt acknowledgements.
    ack_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    weights_dir = os.environ["WEIGHTS"]
    in_dir = Path(os.environ["IN"])
    out_dir = Path(os.environ["OUT"])
    lease = float(os.environ.get("TURN_IDLE_LEASE_SECS", "240"))

    backend = load_backend(weights_dir)
    active_mb = int(mx.get_active_memory() // (1024 * 1024))
    peak_mb = int(mx.get_peak_memory() // (1024 * 1024))
    os.write(ack_fd, f"0 {active_mb} {peak_mb}\n".encode("ascii"))

    baseline_active_mb = None
    prev_resp = None
    while True:
        ready, _, _ = select.select([0], [], [], lease if lease > 0 else None)
        if not ready:
            return
        buf = bytearray()
        while True:
            ch = os.read(0, 1)
            if not ch:
                return
            buf.extend(ch)
            if ch == b"\n":
                break
            if len(buf) > 64:
                raise ValueError("oversized worker request line")
        seq = int(buf.decode("ascii").strip())
        if seq <= 0:
            raise ValueError(f"invalid turn sequence: {seq}")
        req_path = in_dir / f"request-{seq}.json"
        resp_path = out_dir / f"response-{seq}.json"
        if prev_resp is not None:
            try:
                prev_resp.unlink()
            except FileNotFoundError:
                pass
        req = json.loads(req_path.read_text(encoding="utf-8"))
        if not isinstance(req, dict):
            raise ValueError("turn request must be a JSON object")
        resp = generate_turn_with_backend(backend, req)
        resp_path.write_text(json.dumps(resp, separators=(",", ":")), encoding="utf-8")
        prev_resp = resp_path
        peak_mb = int(mx.get_peak_memory() // (1024 * 1024))
        del resp
        gc.collect(0)
        mx.clear_cache()
        active_mb = int(mx.get_active_memory() // (1024 * 1024))
        if baseline_active_mb is None:
            baseline_active_mb = active_mb
        elif active_mb > baseline_active_mb:
            gc.collect()
            mx.clear_cache()
            active_mb = int(mx.get_active_memory() // (1024 * 1024))
        os.write(ack_fd, f"{seq} {active_mb} {peak_mb}\n".encode("ascii"))


def main():
    if "--serve" in sys.argv[1:]:
        serve_loop()
        return
    req_path = Path(os.environ.get("TURN_REQUEST", Path(os.environ["IN"]) / "request.json"))
    resp_path = Path(os.environ.get("TURN_RESPONSE", Path(os.environ["OUT"]) / "response.json"))
    req = json.loads(req_path.read_text(encoding="utf-8"))
    if not isinstance(req, dict):
        raise ValueError("turn request must be a JSON object")
    resp = generate_turn(os.environ["WEIGHTS"], req)
    resp_path.write_text(json.dumps(resp, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
"#;

/// Finalizes a completed turn driver invocation by opening `resp_name` strictly via the held
/// directory descriptor `out_dir` (`openat` + `O_NOFOLLOW`), never traversing path components.
/// Never reports `"status": "done"` on non-zero exit, timeout, missing/empty/invalid response,
/// or structured `ok: false` / `finish_reason: "malformed_tool_call"` responses.
#[allow(clippy::too_many_arguments)]
fn finalize_turn_outcome_at(
    checkpoint_name: &str,
    out_dir: &File,
    out_path: &Path,
    resp_name: &str,
    status: Option<ExitStatus>,
    late: bool,
    python_ms: u64,
    cost: Value,
    mut log_text: String,
) -> (Value, Vec<u8>) {
    let _ = out_path;
    if late {
        log_text += "\n[killed at the time limit]\n";
    }
    let exit = status.map_or(124, |s| s.code().unwrap_or(137));

    if late || exit != 0 {
        return (
            json!({
                "status": format!("turn failed (exit {exit})"),
                "kind": "turn",
                "checkpoint": checkpoint_name,
                "exit": exit,
                "ms": python_ms,
                "cost": cost,
                "log": log_text,
                "bytes": 0,
            }),
            Vec::new(),
        );
    }

    let read_response = (|| -> io::Result<(Vec<u8>, Value)> {
        let open_res = open_regular_at_nofollow(out_dir, resp_name);
        let f = open_res?;
        let mut out = Vec::new();
        f.take(MAX_JOB_RESULT_BYTES.saturating_add(1))
            .read_to_end(&mut out)?;
        if out.is_empty() {
            return Err(invalid_data_error("turn driver wrote empty response.json"));
        }
        if out.len() as u64 > MAX_JOB_RESULT_BYTES {
            return Err(invalid_data_error(format!(
                "turn response exceeded {} MB",
                MAX_JOB_RESULT_BYTES >> 20
            )));
        }
        let val: Value = serde_json::from_slice(&out)
            .map_err(|e| invalid_data_error(format!("turn driver wrote invalid JSON: {e}")))?;
        if !val.is_object() {
            return Err(invalid_data_error(
                "turn response.json must be a JSON object",
            ));
        }
        Ok((out, val))
    })();

    match read_response {
        Err(err) => {
            log_text += &format!("\n[invalid turn response: {err}]\n");
            (
                json!({
                    "status": format!("turn failed (exit {exit})"),
                    "kind": "turn",
                    "checkpoint": checkpoint_name,
                    "exit": exit,
                    "ms": python_ms,
                    "cost": cost,
                    "log": log_text,
                    "bytes": 0,
                }),
                Vec::new(),
            )
        }
        Ok((out, resp_val)) => {
            let finish_reason = resp_val.get("finish_reason").and_then(Value::as_str);
            let empty_terminal = finish_reason == Some("stop")
                && resp_val
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .is_none_or(Vec::is_empty)
                && resp_val.get("command").and_then(Value::as_str).is_none()
                && resp_val
                    .get("content")
                    .and_then(Value::as_str)
                    .or_else(|| resp_val.get("text").and_then(Value::as_str))
                    .or_else(|| resp_val.get("assistant").and_then(Value::as_str))
                    .unwrap_or("")
                    .trim()
                    .is_empty();
            let is_bad = resp_val.get("ok") == Some(&Value::Bool(false))
                || matches!(
                    finish_reason,
                    Some("length" | "empty_response" | "malformed_tool_call")
                )
                || empty_terminal;
            let status_str = if is_bad {
                let label = if empty_terminal {
                    "empty_response"
                } else {
                    finish_reason.unwrap_or("invalid_response")
                };
                format!("turn failed ({label})")
            } else {
                "done".to_owned()
            };
            (
                json!({
                    "status": status_str,
                    "kind": "turn",
                    "checkpoint": checkpoint_name,
                    "exit": exit,
                    "ms": python_ms,
                    "cost": cost,
                    "log": log_text,
                    "bytes": out.len(),
                }),
                out,
            )
        }
    }
}

/// Convenience wrapper for tests that have a `resp_path` inside an existing directory.
#[cfg(test)]
fn finalize_turn_outcome(
    checkpoint_name: &str,
    resp_path: &Path,
    status: Option<ExitStatus>,
    late: bool,
    python_ms: u64,
    cost: Value,
    log_text: String,
) -> (Value, Vec<u8>) {
    let parent = resp_path.parent().unwrap_or_else(|| Path::new("."));
    let name = resp_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("response.json");
    match open_dir_nofollow(parent) {
        Ok(dir) => finalize_turn_outcome_at(
            checkpoint_name,
            &dir,
            parent,
            name,
            status,
            late,
            python_ms,
            cost,
            log_text,
        ),
        Err(err) => finalize_turn_outcome_at(
            checkpoint_name,
            &File::open("/dev/null").expect("/dev/null"),
            parent,
            &format!("invalid/{err}"),
            status,
            late,
            python_ms,
            cost,
            log_text,
        ),
    }
}

// ============================================================================
// Mac Inkling Collector Execution Engine & Persistent Turn Worker
// ============================================================================

/// One run of `packages/bin/python` inside `sandbox-exec` (`inkling.sb`).
struct SandboxedPythonParams<'a> {
    /// `$IN`: working directory, read-only inside the sandbox.
    input: &'a Path,
    /// `$OUT`, `$HOME` and `$TMPDIR`: the only place the process may write.
    output: &'a Path,
    /// Receives stdout and stderr.
    log: &'a Path,
    /// `$MODEL`: the checkpoints as the caller asked for them, e.g. `both` or `pair:a:b`.
    checkpoint_spec: &'a str,
    /// `$WEIGHTS_NAME`: registered name of the checkpoint in `primary_weights`.
    primary_checkpoint: &'a str,
    /// `$WEIGHTS`: directory of the primary checkpoint.
    primary_weights: &'a str,
    /// `$OTHER_NAME`: registered name of the checkpoint in `secondary_weights`.
    secondary_checkpoint: &'a str,
    /// `$OTHER`: directory of the secondary checkpoint, the primary one's again if only one was asked for.
    secondary_weights: &'a str,
    /// Path of the script to run, relative to `input`.
    script: &'a str,
    /// Arguments that follow `script` on the command line.
    script_args: &'a [String],
    extra_envs: &'a [(&'a str, String)],
    /// Optional throwaway APFS-cloned Metal shader cache (built-in turn driver ONLY).
    metal_cache: Option<&'a MetalCacheLease>,
    /// Wall time after which the whole process group is killed.
    timeout: Duration,
}

/// How one `run_sandboxed_python` ended and what it used.
struct SandboxedPythonRun {
    /// `None` if it was killed at the time limit.
    status: Option<ExitStatus>,
    /// Whether it was killed at the time limit.
    timed_out: bool,
    /// Wall time of the Python process only, from just before it starts until it exits:
    /// importing MLX, reading weights and computing. None of the collector's own work is in it
    /// (fetching the job, checking weights, unpacking the input, packing the output, replying).
    python_ms: u64,
    /// CPU, GPU and memory use of the same process (`parse_rusage_cost`). GPU time is sampled every 2 s,
    /// so what comes after the last sample is missing: up to 2 s, or all of a shorter job.
    cost: Value,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct WorkerKey {
    run: String,
    checkpoint: String,
    fingerprint: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WorkerAck {
    seq: u64,
    active_mb: u64,
    peak_mb: u64,
}

fn parse_worker_ack(line: &[u8]) -> io::Result<WorkerAck> {
    if line.len() > MAX_WORKER_ACK_BYTES {
        return Err(invalid_data_error("worker acknowledgement exceeded 64 bytes"));
    }
    let text = std::str::from_utf8(line)
        .map_err(|_| invalid_data_error("worker acknowledgement is not UTF-8"))?
        .trim();
    let mut parts = text.split_whitespace();
    let (Some(s), Some(a), Some(p), None) = (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(invalid_data_error(format!(
            "malformed worker acknowledgement: {text:?}"
        )));
    };
    let seq = s
        .parse::<u64>()
        .map_err(|_| invalid_data_error(format!("invalid worker ack seq: {s:?}")))?;
    let active_mb = a
        .parse::<u64>()
        .map_err(|_| invalid_data_error(format!("invalid worker ack active_mb: {a:?}")))?;
    let peak_mb = p
        .parse::<u64>()
        .map_err(|_| invalid_data_error(format!("invalid worker ack peak_mb: {p:?}")))?;
    Ok(WorkerAck {
        seq,
        active_mb,
        peak_mb,
    })
}

fn set_nonblocking(fd: libc::c_int) -> io::Result<()> {
    // SAFETY: valid owned fd.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags < 0 {
        return Err(io::Error::last_os_error());
    }
    if unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Returns `state/cost`, matching `kill_leftover_job`'s stray process detection prefix.
fn worker_cost_path(state: &Path) -> io::Result<PathBuf> {
    Ok(state.canonicalize()?.join("cost"))
}

struct TurnWorker {
    key: WorkerKey,
    input_dir: PathBuf,
    output_dir: PathBuf,
    /// Directory descriptor opened BEFORE spawning the worker (`O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`).
    out_dir: File,
    log_path: PathBuf,
    log_file: File,
    cost_path: PathBuf,
    child: Child,
    pgid: i32,
    reaped: bool,
    stdin: ChildStdin,
    stdout: ChildStdout,
    /// Cached `(child_pid, ri_proc_start_abstime)` discovered from `proc_listchildpids(pgid)`.
    child_identity: Option<(i32, u64)>,
    prev_rusage: mac_os::ProcRusageSnap,
    has_prev_rusage: bool,
    prev_gpu_ns: u64,
    next_seq: u64,
    load_ms: u64,
    baseline_active_mb: Option<u64>,
    idle_since: Instant,
    metal_cache: Option<MetalCacheLease>,
    has_metal_cache: bool,
}

enum AckOutcome {
    Ack(WorkerAck),
    Eof,
    TimedOut,
    BadAck(String),
}

struct WorkerTurnRun {
    status: Option<ExitStatus>,
    acked: bool,
    timed_out: bool,
    bad_ack: Option<String>,
    python_ms: u64,
    cost: Value,
    resp_name: String,
    turn_number: u64,
    load_ms: Option<u64>,
    mlx_active_mb: u64,
    mlx_peak_mb: u64,
    metal_cache: bool,
}

fn build_delta_cost_from_snaps(
    prev: Option<mac_os::ProcRusageSnap>,
    end_rusage: Option<mac_os::ProcRusageSnap>,
    prev_gpu_ns: u64,
    end_gpu_ns: u64,
    footprint_reset_ok: bool,
) -> Value {
    let gpu_delta_ns = end_gpu_ns.saturating_sub(prev_gpu_ns);
    let Some(end) = end_rusage else {
        return RusageCost {
            cpu_seconds: None,
            user_seconds: None,
            sys_seconds: None,
            gpu_seconds: gpu_delta_ns as f64 / 1e9,
            instructions: None,
            cycles: None,
            memory_mb: None,
            page_faults: None,
            page_reclaims: None,
        }
        .to_json();
    };
    let base = prev.unwrap_or_default();
    let user_s = end.user_ns.saturating_sub(base.user_ns) as f64 / 1e9;
    let sys_s = end.sys_ns.saturating_sub(base.sys_ns) as f64 / 1e9;
    let memory_mb = if footprint_reset_ok {
        Some(end.interval_max_phys_footprint >> 20)
    } else {
        None
    };
    RusageCost {
        cpu_seconds: Some(user_s + sys_s),
        user_seconds: Some(user_s),
        sys_seconds: Some(sys_s),
        gpu_seconds: gpu_delta_ns as f64 / 1e9,
        instructions: Some(end.instructions.saturating_sub(base.instructions)),
        cycles: Some(end.cycles.saturating_sub(base.cycles)),
        memory_mb,
        page_faults: Some(end.pageins.saturating_sub(base.pageins)),
        page_reclaims: None,
    }
    .to_json()
}

impl TurnWorker {
    /// Checks `poll(POLLIN, 0)` without reaping `child` (so `pgid` stays pinned).
    /// Returns `true` only if an idle worker has written nothing and has not closed stdout.
    fn is_quiet(&self) -> bool {
        let mut pfd = libc::pollfd {
            fd: self.stdout.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        loop {
            // SAFETY: valid single `pollfd` on owned stdout pipe.
            let rc = unsafe { libc::poll(&mut pfd, 1, 0) };
            if rc < 0 && io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return rc == 0 && pfd.revents == 0;
        }
    }

    fn ensure_child_identity(&mut self) {
        if self.child_identity.is_none() {
            self.child_identity = mac_os::find_single_child(self.pgid);
        }
    }

    fn sample_live_rusage(&mut self) -> Option<mac_os::ProcRusageSnap> {
        self.ensure_child_identity();
        let (pid, start_abstime) = self.child_identity?;
        mac_os::read_rusage_verified(pid, start_abstime)
    }

    fn sample_live_gpu_ns(&mut self) -> Option<u64> {
        self.ensure_child_identity();
        if let Some((pid, _)) = self.child_identity {
            sample_agx_gpu_time_ns_for_pid(pid as u32)
        } else {
            sample_agx_gpu_time_ns(self.pgid as u32)
        }
    }

    /// Reads one newline-terminated ack line (<= 64 bytes) using `poll(2)` in 2 s ticks up to
    /// `deadline`, updating `last_rusage` and `last_gpu_ns` on every tick and before timeout.
    fn wait_for_ack(
        &mut self,
        deadline: Instant,
        last_rusage: &mut Option<mac_os::ProcRusageSnap>,
        last_gpu_ns: &mut u64,
    ) -> io::Result<AckOutcome> {
        let fd = self.stdout.as_raw_fd();
        let mut buf = Vec::with_capacity(MAX_WORKER_ACK_BYTES + 1);
        loop {
            let now = Instant::now();
            if now >= deadline {
                if let Some(r) = self.sample_live_rusage() {
                    *last_rusage = Some(r);
                }
                if let Some(g) = self.sample_live_gpu_ns() {
                    *last_gpu_ns = (*last_gpu_ns).max(g);
                }
                return Ok(AckOutcome::TimedOut);
            }
            let remaining = deadline.saturating_duration_since(now);
            let tick = remaining.min(Duration::from_secs(2));
            let timeout_ms = tick.as_millis().min(i32::MAX as u128).max(1) as libc::c_int;
            let mut pfd = libc::pollfd {
                fd,
                events: libc::POLLIN,
                revents: 0,
            };
            // SAFETY: valid `pollfd` on owned non-blocking stdout pipe.
            let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
            if rc < 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
                return Err(err);
            }
            if rc == 0 {
                if let Some(r) = self.sample_live_rusage() {
                    *last_rusage = Some(r);
                }
                if let Some(g) = self.sample_live_gpu_ns() {
                    *last_gpu_ns = (*last_gpu_ns).max(g);
                }
                continue;
            }
            // Drain available bytes up to newline or 64-byte cap.
            loop {
                let mut byte = 0u8;
                // SAFETY: non-blocking 1-byte read from owned stdout pipe.
                let n = unsafe { libc::read(fd, (&mut byte as *mut u8).cast(), 1) };
                if n > 0 {
                    buf.push(byte);
                    if byte == b'\n' {
                        return match parse_worker_ack(&buf) {
                            Ok(ack) => Ok(AckOutcome::Ack(ack)),
                            Err(e) => Ok(AckOutcome::BadAck(e.to_string())),
                        };
                    }
                    if buf.len() > MAX_WORKER_ACK_BYTES {
                        return Ok(AckOutcome::BadAck(
                            "worker acknowledgement exceeded 64 bytes".to_owned(),
                        ));
                    }
                } else if n == 0 {
                    return Ok(AckOutcome::Eof);
                } else {
                    let err = io::Error::last_os_error();
                    match err.raw_os_error() {
                        Some(libc::EINTR) => continue,
                        Some(libc::EAGAIN) => break,
                        _ => return Err(err),
                    }
                }
            }
        }
    }

    fn build_delta_cost(
        &self,
        end_rusage: Option<mac_os::ProcRusageSnap>,
        end_gpu_ns: u64,
        footprint_reset_ok: bool,
    ) -> Value {
        build_delta_cost_from_snaps(
            self.has_prev_rusage.then_some(self.prev_rusage),
            end_rusage,
            self.prev_gpu_ns,
            end_gpu_ns,
            footprint_reset_ok,
        )
    }

    fn build_crash_fallback_cost(
        &self,
        seq: u64,
        last_rusage: Option<mac_os::ProcRusageSnap>,
        last_gpu_ns: u64,
    ) -> Value {
        let text = fs::read_to_string(&self.cost_path).unwrap_or_default();
        if text.trim().is_empty() && last_rusage.is_some() {
            // `/usr/bin/time` died without writing `cost`; fall back to the last live sample
            // with `footprint_reset_ok = false` so lifetime peak is never reported on crash.
            return self.build_delta_cost(last_rusage, last_gpu_ns, false);
        }
        let gpu_delta_ns = last_gpu_ns.saturating_sub(self.prev_gpu_ns);
        let mut parsed = RusageCost::parse(&text, gpu_delta_ns);
        if self.has_prev_rusage {
            let base = self.prev_rusage;
            let base_user = base.user_ns as f64 / 1e9;
            let base_sys = base.sys_ns as f64 / 1e9;
            parsed.user_seconds = parsed.user_seconds.map(|u| (u - base_user).max(0.0));
            parsed.sys_seconds = parsed.sys_seconds.map(|s| (s - base_sys).max(0.0));
            parsed.cpu_seconds = match (parsed.user_seconds, parsed.sys_seconds) {
                (Some(u), Some(s)) if (u + s).is_finite() => Some(u + s),
                _ => None,
            };
            parsed.instructions = parsed
                .instructions
                .map(|v| v.saturating_sub(base.instructions));
            parsed.cycles = parsed.cycles.map(|v| v.saturating_sub(base.cycles));
            parsed.page_faults = parsed.page_faults.map(|v| v.saturating_sub(base.pageins));
        }
        // `/usr/bin/time` reports lifetime peak; never misreport it as per-turn peak after turn 1.
        if seq >= 2 {
            parsed.memory_mb = None;
        }
        parsed.to_json()
    }

    fn reap_after_eof(&mut self) -> io::Result<ExitStatus> {
        let pgid = self.pgid;
        let (tx, rx) = mpsc::channel();
        let waiter = thread::spawn(move || {
            let _ = tx.send(waitid_exited_nowait(pgid));
        });
        let exited = rx.recv_timeout(Duration::from_secs(2)).is_ok();
        if !exited {
            #[cfg(target_os = "macos")]
            while unsafe { libc::kill(-pgid, libc::SIGKILL) } == 0 {
                thread::sleep(Duration::from_millis(10));
            }
            #[cfg(not(target_os = "macos"))]
            unsafe {
                libc::kill(-pgid, libc::SIGKILL);
            }
        }
        let _ = waiter.join();
        let status = kill_and_reap_process_group(&mut self.child, pgid)?;
        self.reaped = true;
        Ok(status)
    }

    fn memory_is_steady(&mut self, active_mb: u64) -> bool {
        match self.baseline_active_mb {
            None => {
                // Capture baseline after turn 1 so one-time caches like `_head_projection_cache`
                // are included in the steady-state baseline.
                self.baseline_active_mb = Some(active_mb);
                true
            }
            Some(base) => active_mb <= base.saturating_add(WORKER_MAX_ACTIVE_MEM_DRIFT_MB),
        }
    }

    fn turn(
        &mut self,
        request_json: &[u8],
        deadline: Instant,
        began: Instant,
    ) -> io::Result<WorkerTurnRun> {
        let seq = self.next_seq;
        self.next_seq += 1;

        if seq > 1 {
            let _ = fs::remove_file(self.input_dir.join(format!("request-{}.json", seq - 1)));
        }
        let req_path = self.input_dir.join(format!("request-{seq}.json"));
        fs::write(&req_path, request_json)?;
        let resp_name = format!("response-{seq}.json");

        // Keep Turn 1's log intact (contains startup/load warnings); truncate before Turn 2+.
        if seq >= 2 {
            self.log_file.set_len(0)?;
        }

        self.ensure_child_identity();
        let footprint_reset_ok = if let Some((pid, _)) = self.child_identity {
            if seq >= 2 {
                mac_os::reset_footprint_interval(pid)
            } else {
                // Turn 1's interval peak since process start already spans spawn + load + Turn 1.
                mac_os::has_reset_footprint_interval()
            }
        } else {
            false
        };

        let mut last_rusage = self.sample_live_rusage();
        let mut last_gpu_ns = self.prev_gpu_ns;
        // On warm turns (`seq >= 2`), `prev_gpu_ns` already holds the post-ack GPU counter
        // from the prior turn while the worker slept in `select()`, avoiding a ~15 ms pre-turn
        // `ioreg` subprocess spawn on the critical path.
        if seq == 1 {
            if let Some(g) = self.sample_live_gpu_ns() {
                last_gpu_ns = last_gpu_ns.max(g);
            }
        }

        let cmd_line = format!("{seq}\n");
        if self.stdin.write_all(cmd_line.as_bytes()).is_err() || self.stdin.flush().is_err() {
            let status = self.reap_after_eof().ok();
            let cost = self.build_crash_fallback_cost(seq, last_rusage, last_gpu_ns);
            return Ok(WorkerTurnRun {
                status,
                acked: false,
                timed_out: false,
                bad_ack: None,
                python_ms: began.elapsed().as_millis() as u64,
                cost,
                resp_name,
                turn_number: seq,
                load_ms: (seq == 1).then_some(self.load_ms),
                mlx_active_mb: 0,
                mlx_peak_mb: 0,
                metal_cache: self.has_metal_cache,
            });
        }

        match self.wait_for_ack(deadline, &mut last_rusage, &mut last_gpu_ns)? {
            AckOutcome::Ack(ack) => {
                if ack.seq != seq {
                    let cost = self.build_delta_cost(last_rusage, last_gpu_ns, footprint_reset_ok);
                    return Ok(WorkerTurnRun {
                        status: None,
                        acked: false,
                        timed_out: false,
                        bad_ack: Some(format!(
                            "worker ack sequence mismatch: expected {seq}, got {}",
                            ack.seq
                        )),
                        python_ms: began.elapsed().as_millis() as u64,
                        cost,
                        resp_name,
                        turn_number: seq,
                        load_ms: (seq == 1).then_some(self.load_ms),
                        mlx_active_mb: ack.active_mb,
                        mlx_peak_mb: ack.peak_mb,
                        metal_cache: self.has_metal_cache,
                    });
                }
                if let Some(r) = self.sample_live_rusage() {
                    last_rusage = Some(r);
                }
                if let Some(g) = self.sample_live_gpu_ns() {
                    last_gpu_ns = last_gpu_ns.max(g);
                }
                let cost = self.build_delta_cost(last_rusage, last_gpu_ns, footprint_reset_ok);
                if let Some(r) = last_rusage {
                    self.prev_rusage = r;
                    self.has_prev_rusage = true;
                }
                self.prev_gpu_ns = last_gpu_ns;
                self.idle_since = Instant::now();
                Ok(WorkerTurnRun {
                    status: Some(ExitStatus::from_raw(0)),
                    acked: true,
                    timed_out: false,
                    bad_ack: None,
                    python_ms: began.elapsed().as_millis() as u64,
                    cost,
                    resp_name,
                    turn_number: seq,
                    load_ms: (seq == 1).then_some(self.load_ms),
                    mlx_active_mb: ack.active_mb,
                    mlx_peak_mb: ack.peak_mb,
                    metal_cache: self.has_metal_cache,
                })
            }
            AckOutcome::TimedOut => {
                let cost = self.build_delta_cost(last_rusage, last_gpu_ns, footprint_reset_ok);
                Ok(WorkerTurnRun {
                    status: None,
                    acked: false,
                    timed_out: true,
                    bad_ack: None,
                    python_ms: began.elapsed().as_millis() as u64,
                    cost,
                    resp_name,
                    turn_number: seq,
                    load_ms: (seq == 1).then_some(self.load_ms),
                    mlx_active_mb: 0,
                    mlx_peak_mb: 0,
                    metal_cache: self.has_metal_cache,
                })
            }
            AckOutcome::Eof => {
                let status = self.reap_after_eof().ok();
                let cost = self.build_crash_fallback_cost(seq, last_rusage, last_gpu_ns);
                Ok(WorkerTurnRun {
                    status,
                    acked: false,
                    timed_out: false,
                    bad_ack: None,
                    python_ms: began.elapsed().as_millis() as u64,
                    cost,
                    resp_name,
                    turn_number: seq,
                    load_ms: (seq == 1).then_some(self.load_ms),
                    mlx_active_mb: 0,
                    mlx_peak_mb: 0,
                    metal_cache: self.has_metal_cache,
                })
            }
            AckOutcome::BadAck(why) => {
                let cost = self.build_delta_cost(last_rusage, last_gpu_ns, footprint_reset_ok);
                Ok(WorkerTurnRun {
                    status: None,
                    acked: false,
                    timed_out: false,
                    bad_ack: Some(why),
                    python_ms: began.elapsed().as_millis() as u64,
                    cost,
                    resp_name,
                    turn_number: seq,
                    load_ms: (seq == 1).then_some(self.load_ms),
                    mlx_active_mb: 0,
                    mlx_peak_mb: 0,
                    metal_cache: self.has_metal_cache,
                })
            }
        }
    }
}

impl Drop for TurnWorker {
    fn drop(&mut self) {
        if !self.reaped {
            let _ = kill_and_reap_process_group(&mut self.child, self.pgid);
            self.reaped = true;
        }
        // Delete the throwaway Metal cache clone only AFTER the worker group is completely gone.
        let _ = self.metal_cache.take();
    }
}

pub struct InklingCollector {
    _slot: File,
    config: CollectorConfig,
    worker: Cell<Option<TurnWorker>>,
    #[cfg(test)]
    test_worker_script: Option<PathBuf>,
    #[cfg(test)]
    test_memory_healthy: Option<Box<dyn Fn() -> bool>>,
}

impl InklingCollector {
    pub fn new(config: CollectorConfig) -> io::Result<Self> {
        fs::create_dir_all(config.state.join("results"))?;
        fs::create_dir_all(config.state.join("inputs"))?;
        let slot = acquire_slot_lock(&config.state.join("slot"))?;
        kill_leftover_job(&config.state.canonicalize()?)?;
        cleanup_metal_cache_for_state(&config.state);
        Ok(Self {
            _slot: slot,
            config,
            worker: Cell::new(None),
            #[cfg(test)]
            test_worker_script: None,
            #[cfg(test)]
            test_memory_healthy: None,
        })
    }

    fn journal_path(&self) -> PathBuf {
        self.config.state.join("jobs.jsonl")
    }

    fn run_remote(&self, args: &[&str], input: Option<&[u8]>) -> io::Result<Vec<u8>> {
        run_remote_lab(&self.config.remote, args, input)
    }

    fn fence(&self, min_epoch: u64) -> io::Result<u64> {
        let out = self.run_remote(&["job-fence", &self.config.worker_id], None)?;
        let epoch = parse_worker_epoch(&out)?;
        if epoch < min_epoch {
            return Err(io_error(format!(
                "job-fence epoch regressed from {min_epoch} to {epoch}"
            )));
        }
        Ok(epoch)
    }

    fn evict_worker(&self) {
        drop(self.worker.take());
    }

    fn evict_worker_if_idle(&self) {
        let idle = Duration::from_secs(self.config.turn_idle_secs);
        if let Some(w) = self.worker.take() {
            if self.config.turn_idle_secs > 0 && w.is_quiet() && w.idle_since.elapsed() < idle {
                self.worker.set(Some(w));
            }
        }
    }

    fn memory_is_healthy(&self) -> bool {
        #[cfg(test)]
        if let Some(ref f) = self.test_memory_healthy {
            return f();
        }
        is_mac_memory_healthy()
    }

    fn verify_weights(&self) -> io::Result<BTreeMap<String, String>> {
        if !self.config.verify_weights {
            return Ok(BTreeMap::new());
        }
        let res = verify_checkpoint_weights(
            &self.config.state,
            &self.config.checkpoints,
            &self.config.published,
        );
        if res.is_err() {
            self.evict_worker();
        }
        res
    }

    /// Clones the trusted Metal shader cache template into a per-state throwaway folder via
    /// `clonefile(2)` (`CLONE_NOFOLLOW`). Granted ONLY to the built-in turn driver.
    fn prepare_metal_cache(&self) -> Option<MetalCacheLease> {
        if self.config.metal_cache_template.as_deref() == Some("") {
            return None;
        }
        let Some(cache_root) = mac_os::darwin_user_cache_dir() else {
            eprintln!("metal-cache disabled: DARWIN_USER_CACHE_DIR unavailable");
            return None;
        };
        let template = match self.config.metal_cache_template.as_deref() {
            Some(custom) => PathBuf::from(custom),
            None => cache_root.join("lab-inkling-template"),
        };
        let meta = match fs::symlink_metadata(&template) {
            Ok(m) => m,
            Err(e) => {
                eprintln!(
                    "metal-cache disabled: template {} unavailable ({e})",
                    template.display()
                );
                return None;
            }
        };
        if meta.file_type().is_symlink() || !meta.is_dir() {
            eprintln!(
                "metal-cache disabled: template {} is not a real directory",
                template.display()
            );
            return None;
        }
        // SAFETY: plain `geteuid()` syscall.
        if meta.uid() != unsafe { libc::geteuid() } {
            eprintln!(
                "metal-cache disabled: template {} is not owned by current user",
                template.display()
            );
            return None;
        }
        match fs::read_dir(&template) {
            Ok(mut entries) => {
                if entries.next().is_none() {
                    eprintln!(
                        "metal-cache disabled: template {} is empty",
                        template.display()
                    );
                    return None;
                }
            }
            Err(e) => {
                eprintln!(
                    "metal-cache disabled: cannot read template {} ({e})",
                    template.display()
                );
                return None;
            }
        }
        let suffix = match metal_cache_job_suffix(&self.config.state) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("metal-cache disabled: cannot hash state path ({e})");
                return None;
            }
        };
        let dst = cache_root.join(&suffix);
        let _ = remove_tree_force(&dst);
        if let Err(e) = mac_os::clonefile_nofollow(&template, &dst) {
            eprintln!(
                "metal-cache disabled: clonefile {} -> {} failed ({e})",
                template.display(),
                dst.display()
            );
            let _ = remove_tree_force(&dst);
            return None;
        }
        let canonical_path = match fs::canonicalize(&dst) {
            Ok(p) => p,
            Err(e) => {
                eprintln!(
                    "metal-cache disabled: canonicalize {} failed ({e})",
                    dst.display()
                );
                let _ = remove_tree_force(&dst);
                return None;
            }
        };
        Some(MetalCacheLease {
            path: dst,
            canonical_path,
            suffix,
        })
    }

    /// Computes a fast metadata fingerprint covering every file in `weights_dir` (weights,
    /// `tokenizer.json`, `chat_template.jinja`, `config.json`, etc.), `profile`, and `python`.
    fn worker_fingerprint(&self, weights_dir: &str) -> io::Result<String> {
        let mut h = Sha256::new();
        h.update(b"turn-worker-fingerprint-v1\0");
        let hash_meta = |h: &mut Sha256, tag: &str, path: &Path| -> io::Result<()> {
            let meta = fs::metadata(path)?;
            h.update((tag.len() as u64).to_le_bytes());
            h.update(tag.as_bytes());
            h.update(meta.len().to_le_bytes());
            h.update(meta.mtime().to_le_bytes());
            h.update(meta.mtime_nsec().to_le_bytes());
            h.update(meta.ctime().to_le_bytes());
            h.update(meta.ctime_nsec().to_le_bytes());
            h.update(meta.ino().to_le_bytes());
            Ok(())
        };

        if weights_dir != "none" {
            let dir = Path::new(weights_dir);
            let mut visited = BTreeSet::new();
            let mut files = Vec::new();
            collect_all_files(dir, dir, 0, &mut visited, &mut files)?;
            files.sort_by(|a, b| a.0.cmp(&b.0));
            h.update((files.len() as u64).to_le_bytes());
            for (rel, path) in &files {
                hash_meta(&mut h, rel, path)?;
            }
        }
        if self.config.profile != "none" {
            let p = Path::new(&self.config.profile);
            if p.exists() {
                hash_meta(&mut h, "__profile__", p)?;
            }
        }
        let py = PathBuf::from(format!("{}/packages/bin/python", self.config.python));
        if py.exists() {
            hash_meta(&mut h, "__python__", &py)?;
        }
        let digest: [u8; 32] = h.finalize().into();
        Ok(encode_hex(&digest))
    }

    fn prepare_work_dirs(&self) -> io::Result<(PathBuf, PathBuf, File, PathBuf)> {
        // Moved away first so nothing left by an earlier script is visible to the next one.
        let (work, old) = (self.config.state.join("work"), self.config.state.join("old"));
        if old.symlink_metadata().is_ok() {
            remove_tree_force(&old)?;
        }
        if work.symlink_metadata().is_ok() {
            fs::rename(&work, &old)?;
            remove_tree_force(&old)?;
        }
        fs::create_dir(&work)?;
        let (input, output) = (work.join("in"), work.join("out"));
        fs::create_dir(&input)?;
        fs::create_dir(&output)?;
        let work = work.canonicalize()?;
        let out_path = work.join("out");
        let out_dir = open_dir_nofollow(&out_path)?;
        Ok((work.join("in"), out_path, out_dir, work.join("log")))
    }

    /// Shared sandboxed `Command` builder used by BOTH one-shot jobs and persistent turn workers,
    /// guaranteeing identical `/usr/bin/time -l -o STATE/cost`, Seatbelt profile, and env isolation.
    fn sandboxed_command(&self, cost_path: &Path, p: &SandboxedPythonParams) -> Command {
        let define = |k: &str, v: &str| ["-D".to_string(), format!("{k}={v}")];
        let (i, o) = (p.input.to_string_lossy(), p.output.to_string_lossy());
        let python_bin = format!("{}/packages/bin/python", self.config.python);
        let mut envs: Vec<(&str, String)> = vec![
            ("IN", i.to_string()),
            ("OUT", o.to_string()),
            ("WEIGHTS", p.primary_weights.to_owned()),
            ("OTHER", p.secondary_weights.to_owned()),
            ("MODEL", p.checkpoint_spec.to_owned()),
            ("WEIGHTS_NAME", p.primary_checkpoint.to_owned()),
            ("OTHER_NAME", p.secondary_checkpoint.to_owned()),
            ("HOME", o.to_string()),
            ("TMPDIR", o.to_string()),
            ("PATH", "/usr/bin:/bin".to_owned()),
            ("HF_HUB_OFFLINE", "1".to_owned()),
            ("OMP_NUM_THREADS", "2".to_owned()),
            ("OPENBLAS_NUM_THREADS", "1".to_owned()),
            ("MKL_NUM_THREADS", "2".to_owned()),
            ("LC_ALL", "en_US.UTF-8".to_owned()),
        ];
        envs.extend(p.extra_envs.iter().cloned());

        let mut cmd = Command::new("/usr/bin/time");
        cmd.args(["-l", "-o"])
            .arg(cost_path)
            .arg("/usr/bin/sandbox-exec")
            .args(define("IN", &i))
            .args(define("OUT", &o))
            .args(define("WEIGHTS", p.primary_weights))
            .args(define("OTHER", p.secondary_weights))
            .args(define("PYTHON", &self.config.python));
        if let Some(mc) = p.metal_cache {
            cmd.args(define("METAL_CACHE", &mc.canonical_path.to_string_lossy()));
            envs.push(("DIRHELPER_USER_DIR_SUFFIX", mc.suffix.clone()));
        }
        cmd.args(["-f", &self.config.profile, &python_bin, "-B", p.script])
            .args(p.script_args)
            .current_dir(p.input)
            .env_clear()
            .envs(envs)
            .process_group(0);
        cmd
    }

    fn run_sandboxed_python(&self, p: &SandboxedPythonParams) -> io::Result<SandboxedPythonRun> {
        let file = File::create(p.log)?;
        let began = Instant::now();
        let cost_path = self.config.state.canonicalize()?.join("cost"); // `kill_leftover_job` looks for it
        let _ = fs::remove_file(&cost_path);

        let mut cmd = self.sandboxed_command(&cost_path, p);
        let child = cmd
            .stdin(Stdio::null())
            .stdout(file.try_clone()?)
            .stderr(file)
            .spawn()?;

        let (done, over) = mpsc::channel::<()>();
        let timer = child.id();
        let gpu = thread::spawn(move || {
            let mut ns = 0;
            while let Err(mpsc::RecvTimeoutError::Timeout) =
                over.recv_timeout(Duration::from_secs(2))
            {
                ns = sample_agx_gpu_time_ns(timer).unwrap_or(ns).max(ns);
            }
            ns
        });
        let ended = wait_process_group_timeout_drained(child, p.timeout);
        drop(done);
        let (status, timed_out) = ended?;
        let python_ms = began.elapsed().as_millis() as u64;
        let cost = parse_rusage_cost(
            &fs::read_to_string(&cost_path).unwrap_or_default(),
            gpu.join().unwrap_or(0),
        );
        Ok(SandboxedPythonRun {
            status,
            timed_out,
            python_ms,
            cost,
        })
    }

    fn spawn_turn_worker(
        &self,
        key: &WorkerKey,
        weights: &str,
        deadline: Instant,
    ) -> io::Result<Result<TurnWorker, (Value, Vec<u8>)>> {
        let spawn_began = Instant::now();
        let (input, output, out_dir, log_path) = self.prepare_work_dirs()?;
        let driver_path = input.join("turn_driver.py");
        let is_builtin;
        #[cfg(test)]
        if let Some(ref custom_test) = self.test_worker_script {
            fs::copy(custom_test, &driver_path)?;
            is_builtin = false;
        } else {
            fs::write(&driver_path, INKLING_TURN_DRIVER_PY)?;
            is_builtin = true;
        }
        #[cfg(not(test))]
        {
            fs::write(&driver_path, INKLING_TURN_DRIVER_PY)?;
            is_builtin = true;
        }

        let log_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .append(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(&log_path)?;
        let cost_path = worker_cost_path(&self.config.state)?;
        let _ = fs::remove_file(&cost_path);
        let metal_cache = if is_builtin {
            self.prepare_metal_cache()
        } else {
            None
        };
        let has_metal_cache = metal_cache.is_some();

        let lease_secs = self.config.turn_idle_secs.saturating_mul(2);
        let extra_envs = [("TURN_IDLE_LEASE_SECS", lease_secs.to_string())];
        let serve_args = vec!["--serve".to_owned()];
        let params = SandboxedPythonParams {
            input: &input,
            output: &output,
            log: &log_path,
            checkpoint_spec: &key.checkpoint,
            primary_checkpoint: &key.checkpoint,
            primary_weights: weights,
            secondary_checkpoint: &key.checkpoint,
            secondary_weights: weights,
            script: "turn_driver.py",
            script_args: &serve_args,
            extra_envs: &extra_envs,
            metal_cache: metal_cache.as_ref(),
            timeout: Duration::from_secs(self.config.turn_timeout_secs),
        };
        let mut cmd = self.sandboxed_command(&cost_path, &params);
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::from(log_file.try_clone()?))
            .spawn()?;

        let pgid = match i32::try_from(child.id()) {
            Ok(p) if p > 1 => p,
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(io_error(format!("invalid worker pid {}", child.id())));
            }
        };
        let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
            let _ = kill_and_reap_process_group(&mut child, pgid);
            return Err(io_error("worker stdio pipe missing"));
        };

        // Construct `TurnWorker` immediately so any subsequent `?` kills and reaps the group
        // before dropping `metal_cache`.
        let mut worker = TurnWorker {
            key: key.clone(),
            input_dir: input,
            output_dir: output,
            out_dir,
            log_path,
            log_file,
            cost_path,
            child,
            pgid,
            reaped: false,
            stdin,
            stdout,
            child_identity: None,
            prev_rusage: mac_os::ProcRusageSnap::default(),
            has_prev_rusage: false,
            prev_gpu_ns: 0,
            next_seq: 1,
            load_ms: 0,
            baseline_active_mb: None,
            idle_since: Instant::now(),
            metal_cache,
            has_metal_cache,
        };
        set_nonblocking(worker.stdout.as_raw_fd())?;

        // Discover single child immediately after spawn (exists within ~5 ms) so a timeout
        // during load still has exact `proc_pid_rusage` cost data.
        for _ in 0..25 {
            if let Some(id) = mac_os::find_single_child(pgid) {
                worker.child_identity = Some(id);
                break;
            }
            if Instant::now() >= deadline {
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }

        let mut last_rusage = worker.sample_live_rusage();
        let mut last_gpu_ns = 0u64;
        match worker.wait_for_ack(deadline, &mut last_rusage, &mut last_gpu_ns)? {
            AckOutcome::Ack(ack) if ack.seq == 0 => {
                worker.load_ms = spawn_began.elapsed().as_millis() as u64;
                worker.idle_since = Instant::now();
                Ok(Ok(worker))
            }
            AckOutcome::Ack(ack) => {
                let cost = worker.build_delta_cost(last_rusage, last_gpu_ns, false);
                let log_path = worker.log_path.clone();
                let has_mc = worker.has_metal_cache;
                drop(worker);
                let mut log_text = read_truncated_excerpt(&log_path)
                    .map(|(t, _)| t)
                    .unwrap_or_default();
                log_text += &format!(
                    "\n[worker startup ack mismatch: expected 0, got {}]\n",
                    ack.seq
                );
                let mut h = json!({
                    "status": "turn failed (invalid worker startup)",
                    "kind": "turn",
                    "checkpoint": key.checkpoint,
                    "exit": 1,
                    "ms": spawn_began.elapsed().as_millis() as u64,
                    "cost": cost,
                    "log": log_text,
                    "bytes": 0,
                    "metal_cache": has_mc,
                });
                if let Value::Object(ref mut m) = h {
                    m.insert(
                        "worker".to_owned(),
                        json!({"turn": 1, "load_ms": spawn_began.elapsed().as_millis() as u64, "mlx_active_mb": ack.active_mb, "mlx_peak_mb": ack.peak_mb}),
                    );
                }
                Ok(Err((h, Vec::new())))
            }
            AckOutcome::TimedOut => {
                let cost = worker.build_delta_cost(last_rusage, last_gpu_ns, false);
                let log_path = worker.log_path.clone();
                let has_mc = worker.has_metal_cache;
                drop(worker);
                let (mut log_text, _) = read_truncated_excerpt(&log_path)?;
                log_text += "\n[killed at the time limit]\n";
                Ok(Err((
                    json!({
                        "status": "turn failed (exit 124)",
                        "kind": "turn",
                        "checkpoint": key.checkpoint,
                        "exit": 124,
                        "ms": spawn_began.elapsed().as_millis() as u64,
                        "cost": cost,
                        "log": log_text,
                        "bytes": 0,
                        "metal_cache": has_mc,
                    }),
                    Vec::new(),
                )))
            }
            AckOutcome::Eof => {
                let status = worker.reap_after_eof().ok();
                let cost = worker.build_crash_fallback_cost(1, last_rusage, last_gpu_ns);
                let log_path = worker.log_path.clone();
                let has_mc = worker.has_metal_cache;
                drop(worker);
                let (log_text, _) = read_truncated_excerpt(&log_path)?;
                let exit = status.map_or(1, |s| s.code().unwrap_or(137));
                Ok(Err((
                    json!({
                        "status": format!("turn failed (exit {exit})"),
                        "kind": "turn",
                        "checkpoint": key.checkpoint,
                        "exit": exit,
                        "ms": spawn_began.elapsed().as_millis() as u64,
                        "cost": cost,
                        "log": log_text,
                        "bytes": 0,
                        "metal_cache": has_mc,
                    }),
                    Vec::new(),
                )))
            }
            AckOutcome::BadAck(why) => {
                let cost = worker.build_delta_cost(last_rusage, last_gpu_ns, false);
                let log_path = worker.log_path.clone();
                let has_mc = worker.has_metal_cache;
                drop(worker);
                let (mut log_text, _) = read_truncated_excerpt(&log_path)?;
                log_text += &format!("\n[invalid worker startup ack: {why}]\n");
                Ok(Err((
                    json!({
                        "status": "turn failed (invalid worker startup)",
                        "kind": "turn",
                        "checkpoint": key.checkpoint,
                        "exit": 1,
                        "ms": spawn_began.elapsed().as_millis() as u64,
                        "cost": cost,
                        "log": log_text,
                        "bytes": 0,
                        "metal_cache": has_mc,
                    }),
                    Vec::new(),
                )))
            }
        }
    }

    pub fn execute_script_job(
        &self,
        primary_checkpoint: &str,
        secondary_checkpoint: &str,
        checkpoint_spec: &str,
        script: &str,
        rest: &[String],
        body: &[u8],
    ) -> io::Result<(Value, Vec<u8>)> {
        self.evict_worker();
        let weights = self
            .config
            .checkpoints
            .get(primary_checkpoint)
            .ok_or_else(|| io_error(format!("unknown checkpoint: {primary_checkpoint}")))?;
        let other = self
            .config
            .checkpoints
            .get(secondary_checkpoint)
            .ok_or_else(|| io_error(format!("unknown checkpoint: {secondary_checkpoint}")))?;

        let (input, output, out_dir, log) = self.prepare_work_dirs()?;
        unpack_input_tar(&input, body)?;

        let run = self.run_sandboxed_python(&SandboxedPythonParams {
            input: &input,
            output: &output,
            log: &log,
            checkpoint_spec,
            primary_checkpoint,
            primary_weights: weights,
            secondary_checkpoint,
            secondary_weights: other,
            script,
            script_args: rest,
            extra_envs: &[],
            metal_cache: None,
            timeout: Duration::from_secs(self.config.job_timeout_secs),
        })?;

        // Process group is completely dead and drained before verifying `$OUT` `(dev, ino)` and packing.
        verify_dir_identity(&output, &out_dir)?;
        let (out, was_dropped) = pack_dir_bounded(&output, MAX_JOB_RESULT_BYTES)?;
        let (mut text, _) = read_truncated_excerpt(&log)?;
        if run.timed_out {
            text += "\n[killed at the time limit]\n";
        }
        if was_dropped {
            text += &format!(
                "\n[output was larger than {} MB and was dropped]\n",
                MAX_JOB_RESULT_BYTES >> 20
            );
        }
        let exit = run.status.map_or(124, |s| s.code().unwrap_or(137));
        Ok((
            json!({
                "status": "done",
                "exit": exit,
                // The Python process alone (`SandboxedPythonRun::python_ms`). The guest's `model`
                // command and earlier records read this key, so it keeps the shorter name.
                "ms": run.python_ms,
                "cost": run.cost,
                "log": text,
                "bytes": out.len(),
            }),
            out,
        ))
    }

    pub fn execute_turn_job(
        &self,
        checkpoint_name: &str,
        request_json: &[u8],
    ) -> io::Result<(Value, Vec<u8>)> {
        self.execute_turn_job_for_run(None, checkpoint_name, request_json)
    }

    fn execute_turn_job_for_run(
        &self,
        run_name: Option<&str>,
        checkpoint_name: &str,
        request_json: &[u8],
    ) -> io::Result<(Value, Vec<u8>)> {
        if request_json.len() as u64 > MAX_TURN_REQUEST_BYTES {
            return Err(io_error(format!(
                "turn request {} bytes exceeds limit {} bytes",
                request_json.len(),
                MAX_TURN_REQUEST_BYTES
            )));
        }
        let req_val: Value = serde_json::from_slice(request_json)
            .map_err(|e| io_error(format!("invalid turn request JSON: {e}")))?;
        if !req_val.is_object() {
            return Err(io_error("turn request must be a JSON object"));
        }
        let weights = self
            .config
            .checkpoints
            .get(checkpoint_name)
            .ok_or_else(|| io_error(format!("unknown checkpoint: {checkpoint_name}")))?;

        if self.config.turn_idle_secs > 0 && self.config.turn_script.is_none() {
            if let Some(run) = run_name {
                return self.execute_turn_warm(run, checkpoint_name, weights, request_json);
            }
        }
        self.execute_turn_oneshot(checkpoint_name, weights, request_json)
    }

    fn execute_turn_oneshot(
        &self,
        checkpoint_name: &str,
        weights: &str,
        request_json: &[u8],
    ) -> io::Result<(Value, Vec<u8>)> {
        self.evict_worker();
        let (input, output, out_dir, log) = self.prepare_work_dirs()?;
        let req_path = input.join("request.json");
        let resp_name = "response.json";
        let resp_path = output.join(resp_name);
        let driver_path = input.join("turn_driver.py");

        fs::write(&req_path, request_json)?;
        let is_builtin = match &self.config.turn_script {
            Some(custom) => {
                fs::copy(custom, &driver_path)?;
                false
            }
            None => {
                #[cfg(test)]
                if let Some(ref custom_test) = self.test_worker_script {
                    fs::copy(custom_test, &driver_path)?;
                    false
                } else {
                    fs::write(&driver_path, INKLING_TURN_DRIVER_PY)?;
                    true
                }
                #[cfg(not(test))]
                {
                    fs::write(&driver_path, INKLING_TURN_DRIVER_PY)?;
                    true
                }
            }
        };

        let metal_cache = if is_builtin {
            self.prepare_metal_cache()
        } else {
            None
        };
        let has_metal_cache = metal_cache.is_some();

        let extra_envs = [
            ("TURN_REQUEST", req_path.to_string_lossy().into_owned()),
            ("TURN_RESPONSE", resp_path.to_string_lossy().into_owned()),
        ];

        let run = self.run_sandboxed_python(&SandboxedPythonParams {
            input: &input,
            output: &output,
            log: &log,
            checkpoint_spec: checkpoint_name,
            primary_checkpoint: checkpoint_name,
            primary_weights: weights,
            secondary_checkpoint: checkpoint_name,
            secondary_weights: weights,
            script: "turn_driver.py",
            script_args: &[],
            extra_envs: &extra_envs,
            metal_cache: metal_cache.as_ref(),
            timeout: Duration::from_secs(self.config.turn_timeout_secs),
        })?;
        drop(metal_cache);

        let (log_text, _) = read_truncated_excerpt(&log)?;
        let (mut head, out) = finalize_turn_outcome_at(
            checkpoint_name,
            &out_dir,
            &output,
            resp_name,
            run.status,
            run.timed_out,
            run.python_ms,
            run.cost,
            log_text,
        );
        if let Value::Object(ref mut map) = head {
            map.insert("metal_cache".to_owned(), json!(has_metal_cache));
        }
        Ok((head, out))
    }

    fn execute_turn_warm(
        &self,
        run_name: &str,
        checkpoint_name: &str,
        weights: &str,
        request_json: &[u8],
    ) -> io::Result<(Value, Vec<u8>)> {
        let idle = Duration::from_secs(self.config.turn_idle_secs);
        let key = WorkerKey {
            run: run_name.to_owned(),
            checkpoint: checkpoint_name.to_owned(),
            fingerprint: self.worker_fingerprint(weights)?,
        };

        // Take ownership out of `Cell`: every early `?` or non-success path evicts by default.
        let parked = self.worker.take();
        let reusable = match parked {
            Some(w) if w.key == key && w.is_quiet() && w.idle_since.elapsed() < idle => Some(w),
            other => {
                drop(other);
                None
            }
        };

        // Start turn timing and deadline AFTER fingerprinting and previous-worker eviction.
        let began = Instant::now();
        let deadline = began + Duration::from_secs(self.config.turn_timeout_secs);
        let mut worker = match reusable {
            Some(w) => w,
            None => match self.spawn_turn_worker(&key, weights, deadline)? {
                Ok(w) => w,
                Err(startup_failure) => return Ok(startup_failure),
            },
        };

        let run = worker.turn(request_json, deadline, began)?;
        let (mut log_text, _) = read_truncated_excerpt(&worker.log_path)?;
        if let Some(ref why) = run.bad_ack {
            log_text += &format!("\n[{why}]\n");
        }
        let missing_ack = !run.acked && !run.timed_out && run.status.is_some_and(|s| s.success());
        let (mut head, out) = if run.bad_ack.is_some() {
            (
                json!({
                    "status": "turn failed (invalid worker ack)",
                    "kind": "turn",
                    "checkpoint": checkpoint_name,
                    "exit": 1,
                    "ms": run.python_ms,
                    "cost": run.cost,
                    "log": log_text,
                    "bytes": 0,
                }),
                Vec::new(),
            )
        } else if missing_ack {
            log_text += "\n[worker exited without acknowledgement]\n";
            (
                json!({
                    "status": "turn failed (missing worker ack)",
                    "kind": "turn",
                    "checkpoint": checkpoint_name,
                    "exit": 1,
                    "ms": run.python_ms,
                    "cost": run.cost,
                    "log": log_text,
                    "bytes": 0,
                }),
                Vec::new(),
            )
        } else {
            finalize_turn_outcome_at(
                checkpoint_name,
                &worker.out_dir,
                &worker.output_dir,
                &run.resp_name,
                run.status,
                run.timed_out,
                run.python_ms,
                run.cost,
                log_text,
            )
        };
        if let Value::Object(ref mut map) = head {
            map.insert("metal_cache".to_owned(), json!(run.metal_cache));
            map.insert(
                "worker".to_owned(),
                json!({
                    "turn": run.turn_number,
                    "load_ms": run.load_ms,
                    "mlx_active_mb": run.mlx_active_mb,
                    "mlx_peak_mb": run.mlx_peak_mb,
                }),
            );
        }

        let keep = run.acked && !run.timed_out && !out.is_empty() && worker.memory_is_steady(run.mlx_active_mb);
        if keep {
            self.worker.set(Some(worker));
        } else {
            drop(worker);
        }
        Ok((head, out))
    }

    #[cfg(test)]
    fn take_worker_for_test(&self) -> Option<TurnWorker> {
        self.worker.take()
    }

    #[cfg(test)]
    fn worker_is_quiet_for_test(&self) -> Option<bool> {
        let w = self.worker.take()?;
        let quiet = w.is_quiet();
        self.worker.set(Some(w));
        Some(quiet)
    }

    #[cfg(test)]
    fn worker_pgid_for_test(&self) -> Option<i32> {
        let w = self.worker.take()?;
        let pgid = w.pgid;
        self.worker.set(Some(w));
        Some(pgid)
    }

    #[cfg(test)]
    fn backdate_worker_idle_for_test(&self, age: Duration) {
        if let Some(mut w) = self.worker.take() {
            w.idle_since = Instant::now().checked_sub(age).unwrap_or_else(Instant::now);
            self.worker.set(Some(w));
        }
    }

    #[cfg(test)]
    fn set_test_worker_script(&mut self, path: PathBuf) {
        self.test_worker_script = Some(path);
    }

    #[cfg(test)]
    fn set_test_memory_healthy(&mut self, f: impl Fn() -> bool + 'static) {
        self.test_memory_healthy = Some(Box::new(f));
    }

    fn job_weights_map(
        mode: &JobMode,
        verified: &BTreeMap<String, String>,
    ) -> BTreeMap<String, String> {
        let mut used = BTreeMap::new();
        match mode {
            JobMode::Script {
                primary_checkpoint,
                secondary_checkpoint,
                ..
            } => {
                if let Some(h) = verified.get(primary_checkpoint) {
                    used.insert(primary_checkpoint.clone(), h.clone());
                }
                if let Some(h) = verified.get(secondary_checkpoint) {
                    used.insert(secondary_checkpoint.clone(), h.clone());
                }
            }
            JobMode::Turn { checkpoint_name } => {
                if let Some(h) = verified.get(checkpoint_name) {
                    used.insert(checkpoint_name.clone(), h.clone());
                }
            }
        }
        used
    }

    fn parked_worker_run(&self) -> Option<String> {
        let w = self.worker.take()?;
        let run = w.key.run.clone();
        self.worker.set(Some(w));
        Some(run)
    }

    /// Parses valid `(run, id)` lines from `job-list` and prioritizes jobs whose `run` matches
    /// the currently parked `TurnWorker` so multi-run sweeps reuse the warm worker before evicting
    /// it. Preserves relative order within both partitions and answers every job in `listed`.
    fn order_listed_jobs<'a>(&self, listed: &'a str) -> Vec<(&'a str, &'a str)> {
        let parked = self.parked_worker_run();
        order_listed_jobs_for_run(listed, parked.as_deref())
    }

    /// Answers the jobs that `job-list` named, one after another. One that fails stays listed, to be
    /// tried again later, and doesn't hold up the others. Returns how many were answered, and the last
    /// error of the others. It is an error itself if no more can be answered under `epoch`.
    fn answer_listed(
        &self,
        journal: &mut Journal,
        listed: &str,
        epoch: &mut u64,
    ) -> io::Result<(usize, Option<io::Error>)> {
        let (mut answered, mut failed) = (0, None);
        for (run, id) in self.order_listed_jobs(listed) {
            while !self.memory_is_healthy() {
                if let Some(w) = self.worker.take() {
                    drop(w);
                    continue;
                }
                thread::sleep(Duration::from_secs(5));
            }
            let Err(e) = self.process_job(journal, run, id, *epoch) else {
                answered += 1;
                continue;
            };
            eprintln!("{run} {id}: {e}");
            if journal.is_poisoned() {
                return Err(io_error(format!(
                    "collector journal became poisoned while processing {run} {id}: {e}"
                )));
            }
            failed = Some(e);
            *epoch = self.fence(*epoch)?; // it may have failed because its epoch is over
        }
        Ok((answered, failed))
    }

    pub fn process_job(
        &self,
        journal: &mut Journal,
        run: &str,
        id: &str,
        epoch: u64,
    ) -> io::Result<()> {
        let (head, body) =
            stream_remote_frame(&self.config.remote, &["job-get", run, id], MAX_JOB_PAYLOAD_BYTES)?;
        let input = job_content_hash(&head, &body);
        if encode_hex(&input[..8]) != id {
            return Err(io_error("the job does not match its name"));
        }

        let mode = match validate_job_header(&head, &self.config.checkpoints) {
            Ok(m) => m,
            Err(why) => {
                let h = stamp_worker_fence_header(
                    json!({"status": format!("refused: {why}"), "bytes": 0}),
                    &self.config.worker_id,
                    epoch,
                );
                let mut b = Vec::new();
                write_frame(&mut b, &h, &[])?;
                return self.run_remote(&["job-put", run, id], Some(&b)).map(|_| ());
            }
        };

        if matches!(mode, JobMode::Script { .. }) {
            if let Err(why) = validate_input_tar(&body) {
                let h = stamp_worker_fence_header(
                    json!({"status": format!("refused: {why}"), "bytes": 0}),
                    &self.config.worker_id,
                    epoch,
                );
                let mut b = Vec::new();
                write_frame(&mut b, &h, &[])?;
                return self.run_remote(&["job-put", run, id], Some(&b)).map(|_| ());
            }
        }

        let (caller, key) = (
            parse_run_number(run)?,
            u64::from_str_radix(id, 16).map_err(io::Error::other)?,
        );
        let saved = self.config.state.join("results").join(format!("{run}-{id}"));
        let invoke_what = match &mode {
            JobMode::Script { .. } => json!({"args": head["args"]}),
            JobMode::Turn { checkpoint_name } => {
                let args = head
                    .get("args")
                    .and_then(Value::as_array)
                    .filter(|arr| !arr.is_empty() && arr.iter().all(Value::is_string))
                    .cloned()
                    .map(Value::Array)
                    .unwrap_or_else(|| json!(["turn", checkpoint_name]));
                json!({"kind": "turn", "checkpoint": checkpoint_name, "args": args})
            }
        };

        // Verify safetensors weights BEFORE admitting a fresh request into the WAL or running Python.
        let verified = self.verify_weights()?;
        let used_weights = Self::job_weights_map(&mode, &verified);

        let saved_input = saved_input_path(&self.config.state, run, id);
        persist_or_verify_saved_input(&saved_input, &head, &body, &input)?;

        let mut exec_error: Option<io::Error> = None;
        let reply_bytes = match journal.admit(caller, key, &input, invoke_what)? {
            JournalAdmission::Replied => {
                let (saved_head, saved_body) =
                    read_frame_bounded(open_regular_nofollow(&saved)?, MAX_JOB_RESULT_BYTES)?;
                verify_saved_reply_digest(&self.journal_path(), caller, key, &saved_body)?;
                let fenced = stamp_worker_fence_header(saved_head, &self.config.worker_id, epoch);
                let mut b = Vec::new();
                write_frame(&mut b, &fenced, &saved_body)?;
                b
            }
            JournalAdmission::Unknown => {
                let h = stamp_worker_fence_header(
                    json!({
                        "status": "outcome unknown: the Mac stopped during this job. Use --again N to run it once more.",
                        "bytes": 0,
                    }),
                    &self.config.worker_id,
                    epoch,
                );
                let mut b = Vec::new();
                write_frame(&mut b, &h, &[])?;
                b
            }
            JournalAdmission::Fresh(permit) => {
                let outcome = (|| -> io::Result<(Value, Vec<u8>)> {
                    let (mut h, out) = match &mode {
                        JobMode::Script {
                            primary_checkpoint,
                            secondary_checkpoint,
                            checkpoint_spec,
                            script,
                            rest,
                        } => self.execute_script_job(
                            primary_checkpoint,
                            secondary_checkpoint,
                            checkpoint_spec,
                            script,
                            rest,
                            &body,
                        )?,
                        JobMode::Turn { checkpoint_name } => {
                            self.execute_turn_job_for_run(Some(run), checkpoint_name, &body)?
                        }
                    };
                    if !used_weights.is_empty() {
                        if let Value::Object(ref mut map) = h {
                            map.insert("weights_sha256".to_owned(), json!(used_weights));
                        }
                    }
                    Ok((h, out))
                })();

                match outcome {
                    Ok((h, out)) => {
                        let fenced = stamp_worker_fence_header(h, &self.config.worker_id, epoch);
                        write_file_atomic_with(&saved, |f| write_frame(f, &fenced, &out))?;
                        let mut reply_meta = json!({
                            "exit": fenced["exit"],
                            "ms": fenced["ms"],
                            "cost": fenced["cost"],
                            "bytes": out.len(),
                            "output": encode_hex(&sha256_length_prefixed(&[&out])),
                            "weights_sha256": used_weights,
                        });
                        if let Value::Object(ref mut m) = reply_meta {
                            if let Some(mc) = fenced.get("metal_cache") {
                                m.insert("metal_cache".to_owned(), mc.clone());
                            }
                            if let Some(w) = fenced.get("worker") {
                                m.insert("worker".to_owned(), w.clone());
                            }
                        }
                        journal.record_reply(permit, reply_meta)?;
                        println!("{run} {id} exit {} in {} ms", fenced["exit"], fenced["ms"]);
                        let mut b = Vec::new();
                        write_frame(&mut b, &fenced, &out)?;
                        b
                    }
                    Err(e) => {
                        journal.record_unknown(permit, &e.to_string())?;
                        let h = stamp_worker_fence_header(
                            json!({"status": format!("not finished: {e}"), "bytes": 0}),
                            &self.config.worker_id,
                            epoch,
                        );
                        let mut b = Vec::new();
                        write_frame(&mut b, &h, &[])?;
                        exec_error = Some(e);
                        b
                    }
                }
            }
        };

        let put_res = self
            .run_remote(&["job-put", run, id], Some(&reply_bytes))
            .map(|_| ());
        if let Some(err) = exec_error {
            if let Err(put_err) = put_res {
                eprintln!("{run} {id} job-put after exec error failed: {put_err}");
            }
            return Err(err);
        }
        put_res
    }
}

/// Parses valid `(run, id)` lines from `job-list` and puts jobs for `parked_run` first while
/// preserving relative order within both partitions (zero starvation, zero cross-run sharing).
fn order_listed_jobs_for_run<'a>(listed: &'a str, parked_run: Option<&str>) -> Vec<(&'a str, &'a str)> {
    let mut all: Vec<(&'a str, &'a str)> = listed
        .lines()
        .filter_map(|line| {
            let mut w = line.split_whitespace();
            let (Some(run), Some(id)) = (w.next(), w.next()) else {
                return None;
            };
            (is_valid_hex16(id) && is_valid_run_name(run)).then_some((run, id))
        })
        .collect();
    if let Some(parked) = parked_run {
        let mut matching = Vec::new();
        let mut others = Vec::with_capacity(all.len());
        for item in all.drain(..) {
            if item.0 == parked {
                matching.push(item);
            } else {
                others.push(item);
            }
        }
        matching.extend(others);
        return matching;
    }
    all
}

/// Resource accounting parsed from `/usr/bin/time -l` alongside sampled AGX GPU nanoseconds.
#[derive(Clone, Debug, PartialEq)]
pub struct RusageCost {
    pub cpu_seconds: Option<f64>,
    pub user_seconds: Option<f64>,
    pub sys_seconds: Option<f64>,
    pub gpu_seconds: f64,
    pub instructions: Option<u64>,
    pub cycles: Option<u64>,
    pub memory_mb: Option<u64>,
    pub page_faults: Option<u64>,
    pub page_reclaims: Option<u64>,
}

impl RusageCost {
    pub fn parse(text: &str, gpu_ns: u64) -> Self {
        let of = |what: &str| {
            text.lines()
                .find_map(|l| l.trim().strip_suffix(what)?.trim().parse::<u64>().ok())
        };
        let (mut user_seconds, mut sys_seconds) = (None, None);
        if let Some(line) = text
            .lines()
            .find(|l| l.split_whitespace().any(|w| w == "real"))
        {
            let toks: Vec<&str> = line.split_whitespace().collect();
            for pair in toks.windows(2) {
                match pair[1] {
                    "user" => {
                        user_seconds = pair[0]
                            .parse::<f64>()
                            .ok()
                            .filter(|v| v.is_finite() && *v >= 0.0 && !v.is_sign_negative());
                    }
                    "sys" => {
                        sys_seconds = pair[0]
                            .parse::<f64>()
                            .ok()
                            .filter(|v| v.is_finite() && *v >= 0.0 && !v.is_sign_negative());
                    }
                    _ => {}
                }
            }
        }
        let cpu_seconds = match (user_seconds, sys_seconds) {
            (Some(u), Some(s)) if (u + s).is_finite() => Some(u + s),
            _ => None,
        };
        Self {
            cpu_seconds,
            user_seconds,
            sys_seconds,
            gpu_seconds: gpu_ns as f64 / 1e9,
            instructions: of("instructions retired"),
            cycles: of("cycles elapsed"),
            memory_mb: of("peak memory footprint").map(|b| b >> 20),
            page_faults: of("page faults"),
            page_reclaims: of("page reclaims"),
        }
    }

    pub fn to_json(&self) -> Value {
        let mut map = Map::new();
        map.insert("cpu_seconds".to_owned(), json!(self.cpu_seconds));
        map.insert("gpu_seconds".to_owned(), json!(self.gpu_seconds));
        map.insert("instructions".to_owned(), json!(self.instructions));
        map.insert("cycles".to_owned(), json!(self.cycles));
        map.insert("memory_mb".to_owned(), json!(self.memory_mb));
        if let Some(v) = self.user_seconds {
            map.insert("user_seconds".to_owned(), json!(v));
        }
        if let Some(v) = self.sys_seconds {
            map.insert("sys_seconds".to_owned(), json!(v));
        }
        if let Some(v) = self.page_faults {
            map.insert("page_faults".to_owned(), json!(v));
        }
        if let Some(v) = self.page_reclaims {
            map.insert("page_reclaims".to_owned(), json!(v));
        }
        Value::Object(map)
    }
}

/// Parses `time -l` resource accounting output alongside sampled AGX GPU nanoseconds.
pub fn parse_rusage_cost(text: &str, gpu_ns: u64) -> Value {
    RusageCost::parse(text, gpu_ns).to_json()
}

/// GPU time so far of a specific process PID, as reported by `AGXDeviceUserClient`.
pub fn sample_agx_gpu_time_ns_for_pid(pid: u32) -> Option<u64> {
    let who = format!("\"pid {pid}, ");
    let out = Command::new("/usr/sbin/ioreg")
        .args(["-r", "-c", "AGXDeviceUserClient", "-l", "-w0"])
        .output()
        .ok()?;
    let all = String::from_utf8_lossy(&out.stdout);
    let mine = all.split("+-o ").filter(|b| b.contains(&who));
    Some(
        mine.flat_map(|b| b.split("\"accumulatedGPUTime\"=").skip(1))
            .filter_map(|t| {
                t.split(|c: char| !c.is_ascii_digit())
                    .next()?
                    .parse::<u64>()
                    .ok()
            })
            .sum(),
    )
}

/// GPU time so far of the sandboxed child started by `timer`, as reported by `AGXDeviceUserClient`.
pub fn sample_agx_gpu_time_ns(timer: u32) -> Option<u64> {
    if let Some((child_pid, _)) = mac_os::find_single_child(timer as i32) {
        return sample_agx_gpu_time_ns_for_pid(child_pid as u32);
    }
    let out = Command::new("/usr/bin/pgrep")
        .args(["-P", &timer.to_string()])
        .output()
        .ok()?;
    let pid: u32 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
    sample_agx_gpu_time_ns_for_pid(pid)
}

/// Checks macOS VM memory pressure level (`1` == normal) directly via `sysctlbyname(3)`
/// (~2 us vs spawning `/usr/sbin/sysctl` on every job).
#[cfg(target_os = "macos")]
pub fn is_mac_memory_healthy() -> bool {
    let mut level: libc::c_int = 0;
    let mut len: libc::size_t = std::mem::size_of::<libc::c_int>();
    // SAFETY: NUL-terminated sysctl MIB name and valid writable `c_int` buffer.
    let rc = unsafe {
        libc::sysctlbyname(
            b"kern.memorystatus_vm_pressure_level\0".as_ptr().cast(),
            (&mut level as *mut libc::c_int).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    rc == 0 && len == std::mem::size_of::<libc::c_int>() && level == 1
}

/// Checks macOS VM memory pressure level (`1` == normal).
#[cfg(not(target_os = "macos"))]
pub fn is_mac_memory_healthy() -> bool {
    let level = Command::new("/usr/sbin/sysctl")
        .args(["-n", "kern.memorystatus_vm_pressure_level"])
        .output();
    level.is_ok_and(|o| String::from_utf8_lossy(&o.stdout).trim() == "1")
}

// ============================================================================
// Public Entrypoints
// ============================================================================

/// Executes a single `cli = "inkling"` agent turn locally on the Mac inside `sandbox-exec`
/// (`inkling.sb`), verifying safetensors weights before running Python.
pub fn run_inkling_turn(
    config_path: &str,
    checkpoint: &str,
    request_json: &[u8],
) -> io::Result<Vec<u8>> {
    let config = CollectorConfig::from_file(Path::new(config_path))?;
    if !is_valid_checkpoint_name(checkpoint) || !config.checkpoints.contains_key(checkpoint) {
        return Err(io_error(format!(
            "unknown or invalid checkpoint: {checkpoint}"
        )));
    }
    let collector = InklingCollector::new(config)?;
    let _verified = collector.verify_weights()?;
    let (head, body) = collector.execute_turn_job(checkpoint, request_json)?;
    if head["status"].as_str() != Some("done") || head["exit"].as_i64() != Some(0) {
        return Err(io_error(format!(
            "inkling turn failed ({}): {}",
            head["status"].as_str().unwrap_or("unknown"),
            head["log"].as_str().unwrap_or("")
        )));
    }
    Ok(body)
}

/// Trusted warm-up script executed twice inside `sandbox-exec` to populate and verify
/// `<DARWIN_USER_CACHE_DIR>/lab-inkling-template`. Exercises greedy & sampled paths across
/// Inkling-2 kernel regimes (prompt lengths 1, 2-8, 9-15, and >2048 tokens).
const METAL_CACHE_WARMUP_PY: &str = r#"import json
import os
import sys
import time
import mlx.core as mx
import mlx_vlm

mode = sys.argv[1]
weights = os.environ["WEIGHTS"]
model, processor = mlx_vlm.load(weights)
tokenizer = getattr(processor, "tokenizer", processor)

def make_prompt(target_tokens: int) -> str:
    if target_tokens <= 1:
        return "hi"
    unit = " alpha beta gamma delta"
    text = unit * max(1, (target_tokens // 4) + 2)
    ids = tokenizer.encode(text, add_special_tokens=False)[:target_tokens]
    return tokenizer.decode(ids)

def run_once(prompt: str, temperature: float, seed):
    if seed is not None:
        mx.random.seed(seed)
    res = mlx_vlm.generate(
        model,
        processor,
        prompt,
        max_tokens=4,
        temperature=temperature,
        top_p=0.95 if temperature > 0 else 1.0,
        verbose=False,
    )
    mx.synchronize()
    ptok = int(getattr(res, "prompt_tokens", 0) or 0)
    ptps = float(getattr(res, "prompt_tps", 0.0) or 0.0)
    return (ptok / ptps) if ptps > 0 else 0.0

if mode == "fill":
    for n_tok in (1, 4, 12, 220, 2100):
        p = make_prompt(n_tok)
        run_once(p, 0.0, None)
        run_once(p, 0.7, 42)
    print(json.dumps({"ok": True}))
elif mode == "verify":
    p = make_prompt(220)
    g1 = run_once(p, 0.0, None)
    g2 = run_once(p, 0.0, None)
    s1 = run_once(p, 0.7, 42)
    s2 = run_once(p, 0.7, 42)
    print(json.dumps({
        "greedy_first_s": g1,
        "greedy_repeat_s": g2,
        "sampled_first_s": s1,
        "sampled_repeat_s": s2,
    }))
else:
    raise ValueError(f"unknown warmup mode: {mode}")
"#;

/// Builds and verifies `<DARWIN_USER_CACHE_DIR>/lab-inkling-template` by running two trusted
/// sandboxed fills on `checkpoint` and checking that a fresh `clonefile(2)` starts hot
/// (`first_prefill < 2 * repeat_prefill` for both greedy and sampled decoding).
pub fn warm_metal_cache(config_path: &str, checkpoint: &str) -> io::Result<()> {
    let cache_root = mac_os::darwin_user_cache_dir()
        .ok_or_else(|| io_error("DARWIN_USER_CACHE_DIR is unavailable on this platform"))?;
    let config = CollectorConfig::from_file(Path::new(config_path))?;
    if !is_valid_checkpoint_name(checkpoint) || !config.checkpoints.contains_key(checkpoint) {
        return Err(io_error(format!(
            "unknown or invalid checkpoint: {checkpoint}"
        )));
    }
    let weights = config.checkpoints[checkpoint].clone();
    if weights == "none" {
        return Err(io_error(
            "cannot warm Metal shader cache for stand-in checkpoint 'none'",
        ));
    }
    // Notify operator if another collector currently holds the slot lock.
    if fs::create_dir_all(&config.state).is_ok() {
        if let Ok(probe) = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .custom_flags(libc::O_CLOEXEC | libc::O_NOFOLLOW)
            .open(config.state.join("slot"))
        {
            // SAFETY: non-blocking probe on a descriptor immediately closed afterward.
            let rc = unsafe { libc::flock(probe.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
            if rc != 0 && io::Error::last_os_error().raw_os_error() == Some(libc::EWOULDBLOCK) {
                eprintln!(
                    "warm-metal-cache: waiting for slot lock on {} (held by another collector)...",
                    config.state.display()
                );
            }
        }
    }
    let collector = InklingCollector::new(config)?;
    let _verified = collector.verify_weights()?;

    // Apple Metal's `libraries.list` / `MTLCompilerService` only hits the cloned cache at full
    // speed when `DIRHELPER_USER_DIR_SUFFIX` has the exact same byte length as the suffix used
    // during template fill (measured on macOS 26.6: 0.68 s / 0.59 s with equal 28-byte suffixes
    // vs 2.34 s / 1.46 s when suffix lengths differ). Derive staging, verify, and per-state job
    // suffixes deterministically from the state hash (28 ASCII bytes each) so an interrupted
    // build is cleaned automatically by `cleanup_metal_cache_for_state` on the next startup.
    let staging_suffix = metal_cache_suffix("stg", &collector.config.state)?;
    let verify_suffix = metal_cache_suffix("vrf", &collector.config.state)?;
    let staging_path = cache_root.join(&staging_suffix);
    let verify_path = cache_root.join(&verify_suffix);
    let _ = remove_tree_force(&staging_path);
    let _ = remove_tree_force(&verify_path);
    fs::create_dir_all(&staging_path)?;
    let staging_canon = fs::canonicalize(&staging_path)?;

    struct DirGuard(PathBuf);
    impl Drop for DirGuard {
        fn drop(&mut self) {
            let _ = remove_tree_force(&self.0);
        }
    }
    let mut staging_guard = Some(DirGuard(staging_path.clone()));
    let _verify_guard = DirGuard(verify_path.clone());

    let run_step = |mode: &str, lease: &MetalCacheLease| -> io::Result<String> {
        let (input, output, _out_dir, log) = collector.prepare_work_dirs()?;
        fs::write(input.join("warmup.py"), METAL_CACHE_WARMUP_PY)?;
        let args = vec![mode.to_owned()];
        let run = collector.run_sandboxed_python(&SandboxedPythonParams {
            input: &input,
            output: &output,
            log: &log,
            checkpoint_spec: checkpoint,
            primary_checkpoint: checkpoint,
            primary_weights: &weights,
            secondary_checkpoint: checkpoint,
            secondary_weights: &weights,
            script: "warmup.py",
            script_args: &args,
            extra_envs: &[],
            metal_cache: Some(lease),
            timeout: Duration::from_secs(collector.config.turn_timeout_secs),
        })?;
        let (text, _) = read_truncated_excerpt(&log)?;
        if run.timed_out || !run.status.is_some_and(|s| s.success()) {
            return Err(io_error(format!("warm-metal-cache {mode} failed: {text}")));
        }
        Ok(text)
    };

    // Two full fills in separate processes are required before clones start hot.
    let staging_lease = MetalCacheLease {
        path: staging_path.clone(),
        canonical_path: staging_canon,
        suffix: staging_suffix,
    };
    for pass in 1..=2 {
        eprintln!("warm-metal-cache: fill pass {pass}/2 for checkpoint '{checkpoint}'...");
        run_step("fill", &staging_lease)?;
    }
    // Disarm staging_lease Drop so staging_path survives cloning & atomic install.
    std::mem::forget(staging_lease);

    // Clone staging to verify_path via clonefile(2) and require first_prefill < 2 * repeat_prefill.
    mac_os::clonefile_nofollow(&staging_path, &verify_path)?;
    let verify_lease = MetalCacheLease {
        path: verify_path.clone(),
        canonical_path: fs::canonicalize(&verify_path)?,
        suffix: verify_suffix,
    };
    let verify_out = run_step("verify", &verify_lease)?;
    drop(verify_lease);

    let last_line = verify_out
        .lines()
        .rev()
        .find(|l| l.trim_start().starts_with('{'))
        .ok_or_else(|| io_error(format!("warm-metal-cache verify emitted no JSON: {verify_out}")))?;
    let v: Value = serde_json::from_str(last_line)?;
    let g1 = v["greedy_first_s"].as_f64().unwrap_or(f64::INFINITY);
    let g2 = v["greedy_repeat_s"].as_f64().unwrap_or(0.0);
    let s1 = v["sampled_first_s"].as_f64().unwrap_or(f64::INFINITY);
    let s2 = v["sampled_repeat_s"].as_f64().unwrap_or(0.0);
    if !(g2 > 0.0 && s2 > 0.0 && g1 < 2.0 * g2 && s1 < 2.0 * s2) {
        return Err(io_error(format!(
            "Metal cache template clone is not hot (greedy {g1:.3}s vs 2*{g2:.3}s, sampled {s1:.3}s vs 2*{s2:.3}s); refusing to install"
        )));
    }

    let final_path = match collector.config.metal_cache_template.as_deref() {
        Some(custom) if !custom.is_empty() => PathBuf::from(custom),
        _ => cache_root.join("lab-inkling-template"),
    };
    if final_path.symlink_metadata().is_ok() {
        // Atomically swap staging and existing template so a crash can never leave no template.
        // After swap, `staging_path` holds the previous template and `staging_guard` removes it on drop.
        mac_os::rename_swap(&staging_path, &final_path)?;
    } else {
        fs::rename(&staging_path, &final_path)?;
        if let Some(g) = staging_guard.take() {
            std::mem::forget(g);
        }
    }
    eprintln!(
        "warm-metal-cache: installed hot template at {} (greedy {:.2}x, sampled {:.2}x)",
        final_path.display(),
        g1 / g2,
        s1 / s2
    );
    Ok(())
}

/// Runs the Mac collector pull loop (`once == true` drains once and exits, propagating errors).
pub fn run_collector_loop(config_path: &str, once: bool) -> io::Result<()> {
    let config = CollectorConfig::from_file(Path::new(config_path))?;
    let collector = InklingCollector::new(config)?;
    // Verify safetensors weights BEFORE opening the remote loop or running any Python.
    let _verified = collector.verify_weights()?;
    let mut journal = Journal::open(&collector.journal_path())?;

    let mut epoch: u64 = 0;
    let mut need_fence = true;

    loop {
        collector.evict_worker_if_idle();
        if journal.is_poisoned() {
            return Err(io_error(
                "collector journal is poisoned after a persistence failure; stopping",
            ));
        }

        if need_fence {
            match collector.fence(epoch) {
                Ok(new_epoch) => {
                    epoch = new_epoch;
                    need_fence = false;
                }
                Err(e) if once => return Err(e),
                Err(e) => {
                    eprintln!("job-fence failed: {e}");
                    collector.evict_worker_if_idle();
                    thread::sleep(Duration::from_secs(10));
                    continue;
                }
            }
        }

        // Returns as soon as a job is waiting, or after a minute without one.
        let list = match collector.run_remote(&["job-list", if once { "" } else { "wait" }], None) {
            Ok(l) => l,
            Err(e) if once => return Err(e),
            Err(_) => {
                need_fence = true;
                collector.evict_worker_if_idle();
                thread::sleep(Duration::from_secs(10));
                continue;
            }
        };

        let listed = String::from_utf8_lossy(&list);
        let answered = collector.answer_listed(&mut journal, &listed, &mut epoch);
        if once {
            return answered.and_then(|(_, failed)| failed.map_or(Ok(()), Err));
        }
        match answered {
            // `job-list` names the same jobs again at once.
            Ok((0, Some(_))) => {
                collector.evict_worker_if_idle();
                thread::sleep(Duration::from_secs(10));
            }
            Ok(_) => {}
            Err(e) => {
                eprintln!("{e}");
                need_fence = true;
            }
        }
    }
}

// The collector works on a Mac only. Elsewhere it is built for the VM checks, and some of those plant
// bugs in it which these tests would find before the VM could.
#[cfg(all(test, target_os = "macos"))]
#[path = "crash_tests.rs"]
mod crash_tests;

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(label: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "lab-collect-{label}-{}-{:?}",
                std::process::id(),
                std::thread::current().id()
            ));
            let _ = remove_tree_force(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = remove_tree_force(&self.0);
        }
    }

    /// Builds a valid `.safetensors` file with a fixed JSON header and caller-supplied tensor bytes.
    fn make_safetensors(tensor_payload: &[u8]) -> Vec<u8> {
        let header = format!(
            "{{\"weight\":{{\"dtype\":\"U8\",\"shape\":[{}],\"data_offsets\":[0,{}]}}}}",
            tensor_payload.len(),
            tensor_payload.len()
        );
        let hdr_bytes = header.as_bytes();
        let mut out = Vec::with_capacity(8 + hdr_bytes.len() + tensor_payload.len());
        out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(hdr_bytes);
        out.extend_from_slice(tensor_payload);
        out
    }

    /// Builds one 512-byte ustar tar header + padded payload for unit tests.
    fn make_tar_entry(name: &str, typeflag: u8, payload: &[u8], linkname: &str) -> Vec<u8> {
        let mut hdr = [0u8; 512];
        let name_b = name.as_bytes();
        hdr[..name_b.len()].copy_from_slice(name_b);
        hdr[100..108].copy_from_slice(if typeflag == b'5' {
            b"0000755\0"
        } else {
            b"0000644\0"
        });
        hdr[108..116].copy_from_slice(b"0000000\0");
        hdr[116..124].copy_from_slice(b"0000000\0");
        let size_oct = format!("{:011o}\0", payload.len());
        hdr[124..136].copy_from_slice(size_oct.as_bytes());
        hdr[136..148].copy_from_slice(b"00000000000\0");
        hdr[148..156].copy_from_slice(b"        ");
        hdr[156] = typeflag;
        let link_b = linkname.as_bytes();
        hdr[157..157 + link_b.len()].copy_from_slice(link_b);
        hdr[257..263].copy_from_slice(b"ustar\0");
        hdr[263..265].copy_from_slice(b"00");
        let sum: u32 = hdr.iter().map(|&b| b as u32).sum();
        let chk = format!("{sum:06o}\0 ");
        hdr[148..156].copy_from_slice(chk.as_bytes());

        let mut out = hdr.to_vec();
        out.extend_from_slice(payload);
        let rem = payload.len() % 512;
        if rem != 0 {
            out.resize(out.len() + (512 - rem), 0);
        }
        out
    }

    fn finish_tar(mut entries: Vec<u8>) -> Vec<u8> {
        entries.extend_from_slice(&[0u8; 1024]);
        entries
    }

    #[test]
    fn bulk_sha256_matches_the_sha2_crate_at_every_block_boundary() {
        // FIPS 180-4 "abc" vector, so agreement with `sha2` can't hide a shared mistake.
        let mut abc = bulk_sha256::BulkSha256::new();
        abc.update(b"abc");
        assert_eq!(
            encode_hex(&abc.finalize()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let data: Vec<u8> = (0..100_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect();
        for len in (0..=260).chain([4095, 4096, 4097, 65_535, 99_999]) {
            for step in [1usize, 7, 63, 64, 65, 4096] {
                if len > 4097 && step < 63 {
                    continue;
                }
                let mut h = bulk_sha256::BulkSha256::new();
                for part in data[..len].chunks(step) {
                    h.update(part);
                }
                let expected: [u8; 32] = Sha256::digest(&data[..len]).into();
                assert_eq!(h.finalize(), expected, "len {len} step {step}");
            }
        }
    }

    #[test]
    fn verify_checkpoint_weights_enforces_published_digests() {
        let tmp = TempDir::new("weight-published");
        let state = tmp.0.join("state");
        let base_dir = tmp.0.join("base");
        let post_dir = tmp.0.join("post");
        fs::create_dir_all(&base_dir).unwrap();
        fs::create_dir_all(&post_dir).unwrap();

        let sha_hex = |bytes: &[u8]| encode_hex(&Sha256::digest(bytes));

        // Identical safetensors header and byte length, differing by 1 byte inside tensor payload.
        let mut base_payload = vec![0x42u8; 64 * 1024];
        let mut post_payload = base_payload.clone();
        post_payload[50_000] ^= 0x01;
        let mtp_payload = vec![0x99u8; 4096];

        let base_st = make_safetensors(&base_payload);
        let post_st = make_safetensors(&post_payload);
        let mtp_st = make_safetensors(&mtp_payload);
        assert_eq!(base_st.len(), post_st.len());
        let hdr_len = u64::from_le_bytes(base_st[..8].try_into().unwrap()) as usize;
        assert_eq!(
            &base_st[..8 + hdr_len],
            &post_st[..8 + hdr_len],
            "headers must be byte-for-byte identical"
        );

        let published = BTreeMap::from([
            (
                "base".to_owned(),
                BTreeMap::from([("model-00001-of-00001.safetensors".to_owned(), sha_hex(&base_st))]),
            ),
            (
                "post".to_owned(),
                BTreeMap::from([
                    ("model-00001-of-00001.safetensors".to_owned(), sha_hex(&post_st)),
                    ("mtp.safetensors".to_owned(), sha_hex(&mtp_st)),
                ]),
            ),
        ]);

        // Fail closed on empty checkpoint directory and nonexistent directory.
        let empty_ckpts = BTreeMap::from([("base".to_owned(), base_dir.to_string_lossy().into_owned())]);
        assert!(
            verify_checkpoint_weights(&state, &empty_ckpts, &published).is_err(),
            "checkpoint dir with 0 safetensors must fail closed"
        );
        let missing_ckpts = BTreeMap::from([(
            "base".to_owned(),
            tmp.0.join("does-not-exist").to_string_lossy().into_owned(),
        )]);
        assert!(
            verify_checkpoint_weights(&state, &missing_ckpts, &published).is_err(),
            "nonexistent checkpoint dir must fail closed"
        );

        let base_file = base_dir.join("model-00001-of-00001.safetensors");
        let post_file = post_dir.join("model-00001-of-00001.safetensors");
        let mtp_file = post_dir.join("mtp.safetensors");
        fs::write(&base_file, &base_st).unwrap();
        fs::write(&post_file, &post_st).unwrap();
        fs::write(&mtp_file, &mtp_st).unwrap();

        let ckpts = BTreeMap::from([
            ("base".to_owned(), base_dir.to_string_lossy().into_owned()),
            ("post".to_owned(), post_dir.to_string_lossy().into_owned()),
            ("standin".to_owned(), "none".to_owned()),
        ]);

        // 1. Valid pair matching published digests passes (cold and warm cache); "none" skipped.
        let hashes1 = verify_checkpoint_weights(&state, &ckpts, &published).unwrap();
        assert_eq!(hashes1.len(), 2);
        assert_ne!(hashes1["base"], hashes1["post"]);
        assert!(state.join("weight-hashes.json").is_file());
        let hashes2 = verify_checkpoint_weights(&state, &ckpts, &published).unwrap();
        assert_eq!(hashes1, hashes2);

        // 2. Missing published entry fails closed.
        let mut incomplete_pub = published.clone();
        incomplete_pub.remove("post");
        let err_missing_pub = verify_checkpoint_weights(&state, &ckpts, &incomplete_pub)
            .expect_err("checkpoint with no published entry must be refused");
        assert!(err_missing_pub.to_string().contains("no published digests"), "{err_missing_pub}");

        // 3. Swapped base and post directories are refused!
        let swapped = BTreeMap::from([
            ("base".to_owned(), post_dir.to_string_lossy().into_owned()),
            ("post".to_owned(), base_dir.to_string_lossy().into_owned()),
        ]);
        let err_swapped = verify_checkpoint_weights(&state, &swapped, &published)
            .expect_err("swapped base and post directories must be refused");
        assert!(
            err_swapped.to_string().contains("isn't the published checkpoint"),
            "{err_swapped}"
        );

        // 4. Missing expected file (mtp.safetensors removed) is refused!
        fs::remove_file(&mtp_file).unwrap();
        let err_missing_file = verify_checkpoint_weights(&state, &ckpts, &published)
            .expect_err("missing expected safetensors file must be refused");
        assert!(
            err_missing_file.to_string().contains("isn't the published checkpoint"),
            "{err_missing_file}"
        );
        fs::write(&mtp_file, &mtp_st).unwrap();

        // 5. Extra .safetensors file is refused!
        let extra = base_dir.join("extra.safetensors");
        fs::write(&extra, &mtp_st).unwrap();
        let err_extra = verify_checkpoint_weights(&state, &ckpts, &published)
            .expect_err("extra safetensors file must be refused");
        assert!(
            err_extra.to_string().contains("isn't the published checkpoint"),
            "{err_extra}"
        );
        fs::remove_file(&extra).unwrap();

        // 6. One flipped byte inside tensor payload invalidates cache and is refused!
        base_payload[12_345] ^= 0x80;
        let flipped_st = make_safetensors(&base_payload);
        write_file_atomic_with(&base_file, |f| f.write_all(&flipped_st)).unwrap();
        let err_flipped = verify_checkpoint_weights(&state, &ckpts, &published)
            .expect_err("flipped byte in checkpoint weights must be refused");
        assert!(
            err_flipped.to_string().contains("isn't the published checkpoint"),
            "{err_flipped}"
        );
        write_file_atomic_with(&base_file, |f| f.write_all(&base_st)).unwrap();
        assert!(verify_checkpoint_weights(&state, &ckpts, &published).is_ok());
    }

    #[test]
    fn run_inkling_turn_rejects_bad_inputs_and_weight_mismatches_before_python() {
        let tmp = TempDir::new("turn-precheck");
        let state = tmp.0.join("state");
        let base_dir = tmp.0.join("base");
        let post_dir = tmp.0.join("post");
        fs::create_dir_all(&base_dir).unwrap();
        fs::create_dir_all(&post_dir).unwrap();

        let base_st = make_safetensors(&[0x11u8; 1024]);
        let post_st = make_safetensors(&[0x22u8; 1024]);
        fs::write(base_dir.join("model-00001-of-00001.safetensors"), &base_st).unwrap();
        fs::write(post_dir.join("model-00001-of-00001.safetensors"), &base_st).unwrap();

        let cfg_path = tmp.0.join("collect.json");
        let cfg = json!({
            "state": state.to_string_lossy(),
            "profile": "none",
            "python": "/nonexistent-python",
            "base": base_dir.to_string_lossy(),
            "post": post_dir.to_string_lossy(),
            "published": {
                "base": { "model-00001-of-00001.safetensors": encode_hex(&Sha256::digest(&base_st)) },
                "post": { "model-00001-of-00001.safetensors": encode_hex(&Sha256::digest(&post_st)) },
            }
        });
        fs::write(&cfg_path, cfg.to_string()).unwrap();

        assert!(run_inkling_turn(cfg_path.to_str().unwrap(), "../escape", b"{}").is_err());
        assert!(run_inkling_turn(cfg_path.to_str().unwrap(), "missing", b"{}").is_err());

        let err = run_inkling_turn(cfg_path.to_str().unwrap(), "base", b"{}")
            .expect_err("published digest mismatch must fail run_inkling_turn before spawning Python");
        assert!(
            err.to_string().contains("isn't the published checkpoint"),
            "{err}"
        );

        write_file_atomic_with(&post_dir.join("model-00001-of-00001.safetensors"), |f| {
            f.write_all(&post_st)
        })
        .unwrap();
        assert!(run_inkling_turn(cfg_path.to_str().unwrap(), "base", b"not json").is_err());
        assert!(run_inkling_turn(cfg_path.to_str().unwrap(), "base", b"[1,2,3]").is_err());
        let oversized = vec![b' '; (MAX_TURN_REQUEST_BYTES as usize) + 1];
        assert!(run_inkling_turn(cfg_path.to_str().unwrap(), "base", &oversized).is_err());
    }

    #[test]
    fn bounded_receive_and_oversized_result_rejection() {
        let huge_header = format!(
            "{{\"args\":[\"base\",\"s.py\"],\"bytes\":{}}}\n",
            MAX_JOB_PAYLOAD_BYTES + 1
        );
        let err = read_frame_bounded(huge_header.as_bytes(), MAX_JOB_PAYLOAD_BYTES)
            .expect_err("must reject bytes > MAX_JOB_PAYLOAD_BYTES");
        assert!(err.to_string().contains("exceeds limit"), "{err}");

        let max_u64_header = format!(
            "{{\"args\":[\"base\",\"s.py\"],\"bytes\":{}}}\n",
            u64::MAX
        );
        assert!(read_frame_bounded(max_u64_header.as_bytes(), MAX_JOB_PAYLOAD_BYTES).is_err());

        let truncated = b"{\"args\":[\"base\",\"s.py\"],\"bytes\":100}\nshort";
        assert!(read_frame_bounded(&truncated[..], MAX_JOB_PAYLOAD_BYTES).is_err());

        let mut wire = Vec::new();
        write_frame(
            &mut wire,
            &json!({"args": ["base", "s.py"], "bytes": 11}),
            b"hello world",
        )
        .unwrap();
        let (head, body) = read_frame_bounded(&wire[..], MAX_JOB_PAYLOAD_BYTES).unwrap();
        assert_eq!(head["args"], json!(["base", "s.py"]));
        assert_eq!(body, b"hello world");

        let tmp = TempDir::new("bounded-tar");
        let small_dir = tmp.0.join("small");
        let big_dir = tmp.0.join("big");
        fs::create_dir_all(&small_dir).unwrap();
        fs::create_dir_all(&big_dir).unwrap();
        fs::write(small_dir.join("ok.txt"), b"small result").unwrap();
        fs::write(big_dir.join("blob.bin"), vec![0xABu8; 256 * 1024]).unwrap();

        let (small_tar, dropped) = pack_dir_bounded(&small_dir, 64 * 1024).unwrap();
        assert!(!dropped);
        assert!(!small_tar.is_empty());

        let (big_tar, dropped) = pack_dir_bounded(&big_dir, 8 * 1024).unwrap();
        assert!(dropped, "oversized tar must be reported as dropped");
        assert!(big_tar.is_empty(), "oversized tar bytes must be cleared");
    }

    #[test]
    fn generalized_checkpoint_validation() {
        let mut ckpts = BTreeMap::new();
        ckpts.insert("base".to_owned(), "/weights/base".to_owned());
        ckpts.insert("post".to_owned(), "/weights/post".to_owned());
        ckpts.insert(
            "exp01-step500".to_owned(),
            "/weights/exp01-step500".to_owned(),
        );
        ckpts.insert("run_2.v3".to_owned(), "/weights/run_2.v3".to_owned());

        assert_eq!(
            validate_job_header(&json!({"args": ["base", "eval.py"]}), &ckpts).unwrap(),
            JobMode::Script {
                primary_checkpoint: "base".into(),
                secondary_checkpoint: "base".into(),
                checkpoint_spec: "base".into(),
                script: "eval.py".into(),
                rest: vec![],
            }
        );
        assert_eq!(
            validate_job_header(&json!({"args": ["both", "cmp.py", "--n", "4"]}), &ckpts).unwrap(),
            JobMode::Script {
                primary_checkpoint: "base".into(),
                secondary_checkpoint: "post".into(),
                checkpoint_spec: "both".into(),
                script: "cmp.py".into(),
                rest: vec!["--n".into(), "4".into()],
            }
        );
        assert_eq!(
            validate_job_header(&json!({"args": ["exp01-step500", "sub/run.py"]}), &ckpts).unwrap(),
            JobMode::Script {
                primary_checkpoint: "exp01-step500".into(),
                secondary_checkpoint: "exp01-step500".into(),
                checkpoint_spec: "exp01-step500".into(),
                script: "sub/run.py".into(),
                rest: vec![],
            }
        );
        assert_eq!(
            validate_job_header(&json!({"args": ["pair:exp01-step500:base", "diff.py"]}), &ckpts)
                .unwrap(),
            JobMode::Script {
                primary_checkpoint: "exp01-step500".into(),
                secondary_checkpoint: "base".into(),
                checkpoint_spec: "pair:exp01-step500:base".into(),
                script: "diff.py".into(),
                rest: vec![],
            }
        );
        assert_eq!(
            validate_job_header(&json!({"args": ["turn:exp01-step500"]}), &ckpts).unwrap(),
            JobMode::Turn {
                checkpoint_name: "exp01-step500".into(),
            }
        );
        assert_eq!(
            validate_job_header(&json!({"kind": "turn", "checkpoint": "post"}), &ckpts).unwrap(),
            JobMode::Turn {
                checkpoint_name: "post".into(),
            }
        );
        assert_eq!(
            validate_job_header(&json!({"args": ["turn", "base"]}), &ckpts).unwrap(),
            JobMode::Turn {
                checkpoint_name: "base".into(),
            }
        );

        for bad_head in [
            json!({"args": ["../escape", "eval.py"]}),
            json!({"args": ["a/b", "eval.py"]}),
            json!({"args": ["a..b", "eval.py"]}),
            json!({"args": ["Upper", "eval.py"]}),
            json!({"args": ["-flag", "eval.py"]}),
            json!({"args": ["unknown-ckpt", "eval.py"]}),
            json!({"args": ["pair:base:../evil", "eval.py"]}),
            json!({"args": ["pair:base:unknown", "eval.py"]}),
            json!({"args": ["pair:base:post:extra", "eval.py"]}),
            json!({"args": ["pair:base", "eval.py"]}),
            json!({"args": ["turn:../evil"]}),
            json!({"args": ["turn:unknown"]}),
            json!({"kind": "turn", "checkpoint": "../escape"}),
            json!({"args": ["base", "../escape.py"]}),
            json!({"args": ["base", "/etc/passwd"]}),
            json!({"args": ["base", "-c"]}),
            json!({"args": ["base"]}),
            json!({"args": ["a".repeat(65), "eval.py"]}),
        ] {
            assert!(
                validate_job_header(&bad_head, &ckpts).is_err(),
                "expected rejection for {bad_head}"
            );
        }

        let cfg_bad = json!({
            "state": "/tmp/s", "profile": "p", "python": "py",
            "checkpoints": {"../bad": "/x"}
        });
        assert!(CollectorConfig::from_json(&cfg_bad, "test").is_err());

        let cfg_both = json!({
            "state": "/tmp/s", "profile": "p", "python": "py",
            "checkpoints": {"both": "/x"}
        });
        assert!(CollectorConfig::from_json(&cfg_both, "test").is_err());

        let cfg_bad_pub = json!({
            "state": "/tmp/s", "profile": "p", "python": "py", "base": "none",
            "published": {"base": {"model.safetensors": "not-hex"}}
        });
        assert!(CollectorConfig::from_json(&cfg_bad_pub, "test").is_err());

        let cfg_empty_pub = json!({
            "state": "/tmp/s", "profile": "p", "python": "py", "base": "none",
            "published": {"base": {}}
        });
        assert!(CollectorConfig::from_json(&cfg_empty_pub, "test").is_err());

        let cfg_legacy = json!({
            "remote": ["/usr/bin/true"],
            "state": "/tmp/s",
            "profile": "none",
            "python": "/py",
            "base": "none",
            "post": "none",
            "published": {}
        });
        let parsed = CollectorConfig::from_json(&cfg_legacy, "mac.json").unwrap();
        assert_eq!(parsed.worker_id, "mac");
        assert!(parsed.verify_weights);
        assert_eq!(parsed.job_timeout_secs, INKLING_JOB_TIMEOUT_SECS);
        assert_eq!(parsed.turn_timeout_secs, INKLING_TURN_TIMEOUT_SECS);
        assert_eq!(
            parsed.checkpoints.get("base").map(String::as_str),
            Some("none")
        );
        assert_eq!(
            parsed.checkpoints.get("post").map(String::as_str),
            Some("none")
        );
    }

    #[test]
    fn worker_epoch_parsing_and_fence_headers() {
        assert_eq!(parse_worker_epoch(b"1\n").unwrap(), 1);
        assert_eq!(parse_worker_epoch(b"  42 \r\n").unwrap(), 42);
        assert_eq!(parse_worker_epoch(br#"{"epoch":17}"#).unwrap(), 17);
        assert_eq!(parse_worker_epoch(br#"{"worker_epoch":99}"#).unwrap(), 99);
        assert!(parse_worker_epoch(b"0\n").is_err());
        assert!(parse_worker_epoch(b"").is_err());
        assert!(parse_worker_epoch(b"not-a-number").is_err());

        let h = stamp_worker_fence_header(json!({"status": "done", "bytes": 0}), "mac-1", 5);
        assert_eq!(h["worker_epoch"], json!(5));
        assert_eq!(h["worker_id"], json!("mac-1"));
        assert_eq!(h["status"], json!("done"));
    }

    #[test]
    fn remove_tree_force_handles_readonly_and_symlinks() {
        let tmp = TempDir::new("clean-tree");
        let outside = tmp.0.join("outside.txt");
        fs::write(&outside, b"must survive").unwrap();

        let target = tmp.0.join("work");
        let locked = target.join("locked");
        fs::create_dir_all(&locked).unwrap();
        fs::write(locked.join("f.txt"), b"secret").unwrap();
        std::os::unix::fs::symlink(&outside, target.join("escape_link")).unwrap();
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();

        remove_tree_force(&target).unwrap();
        assert!(!target.exists());
        assert_eq!(fs::read(&outside).unwrap(), b"must survive");
    }

    #[test]
    fn slot_lock_sets_cloexec_flag() {
        let tmp = TempDir::new("slot-cloexec");
        let lock_file = acquire_slot_lock(&tmp.0.join("slot")).unwrap();
        // SAFETY: valid owned fd.
        let flags = unsafe { libc::fcntl(lock_file.as_raw_fd(), libc::F_GETFD) };
        assert!(flags >= 0);
        assert_ne!(
            flags & libc::FD_CLOEXEC,
            0,
            "slot lock fd MUST have FD_CLOEXEC set"
        );
    }

    #[test]
    fn validate_input_tar_accepts_safe_archives_and_rejects_malicious_entries() {
        // 1. Valid archive with dir + file (and real packed archive).
        let mut valid = Vec::new();
        valid.extend_from_slice(&make_tar_entry("./", b'5', &[], ""));
        valid.extend_from_slice(&make_tar_entry("./job.py", b'0', b"print('hi')\n", ""));
        let valid_tar = finish_tar(valid);
        validate_input_tar(&valid_tar).unwrap();

        let tmp = TempDir::new("tar-unpack");
        let unpack_dir = tmp.0.join("in");
        fs::create_dir_all(&unpack_dir).unwrap();
        unpack_input_tar(&unpack_dir, &valid_tar).unwrap();
        assert_eq!(fs::read(unpack_dir.join("job.py")).unwrap(), b"print('hi')\n");

        // 2. Reject absolute paths, traversal, symlinks, hardlinks, devices/FIFOs, bad checksums.
        let abs = finish_tar(make_tar_entry("/etc/passwd", b'0', b"x", ""));
        assert!(validate_input_tar(&abs).is_err());

        let trav = finish_tar(make_tar_entry("a/../../escape.py", b'0', b"x", ""));
        assert!(validate_input_tar(&trav).is_err());

        let symlink = finish_tar(make_tar_entry("link", b'2', &[], "/etc/passwd"));
        assert!(validate_input_tar(&symlink).is_err());

        let hardlink = finish_tar(make_tar_entry("hard", b'1', &[], "job.py"));
        assert!(validate_input_tar(&hardlink).is_err());

        for dev_type in [b'3', b'4', b'6'] {
            let dev = finish_tar(make_tar_entry("dev", dev_type, &[], ""));
            assert!(validate_input_tar(&dev).is_err());
        }

        // 3. Reject PAX linkpath and PAX path traversal.
        let pax_trav_rec = b"22 path=../escape.py\n";
        let mut pax_trav = Vec::new();
        pax_trav.extend_from_slice(&make_tar_entry("PaxHeaders/f", b'x', pax_trav_rec, ""));
        pax_trav.extend_from_slice(&make_tar_entry("benign.py", b'0', b"x", ""));
        assert!(validate_input_tar(&finish_tar(pax_trav)).is_err());

        let pax_link_rec = b"25 linkpath=/etc/passwd\n";
        let mut pax_link = Vec::new();
        pax_link.extend_from_slice(&make_tar_entry("PaxHeaders/f", b'x', pax_link_rec, ""));
        pax_link.extend_from_slice(&make_tar_entry("benign.py", b'0', b"x", ""));
        assert!(validate_input_tar(&finish_tar(pax_link)).is_err());

        // 4. Reject > MAX_INPUT_TAR_ENTRIES entries.
        let mut many = Vec::new();
        for i in 0..=MAX_INPUT_TAR_ENTRIES {
            many.extend_from_slice(&make_tar_entry(&format!("f{i}"), b'0', &[], ""));
        }
        assert!(validate_input_tar(&finish_tar(many)).is_err());

        // 5. Reject PAX size exceeding MAX_INPUT_TAR_UNPACKED_BYTES (even without 256 MiB in RAM).
        let huge_rec = format!("{} size={}\n", 0, MAX_INPUT_TAR_UNPACKED_BYTES + 1);
        let huge_len = huge_rec.len() - 1; // fix exact PAX decimal length
        let body_kv = format!(" size={}\n", MAX_INPUT_TAR_UNPACKED_BYTES + 1);
        let mut rec_len = body_kv.len() + 2;
        while format!("{rec_len}{body_kv}").len() != rec_len {
            rec_len = format!("{rec_len}{body_kv}").len();
        }
        let pax_huge_rec = format!("{rec_len}{body_kv}");
        let _ = huge_len;
        let mut pax_huge = Vec::new();
        pax_huge.extend_from_slice(&make_tar_entry(
            "PaxHeaders/big",
            b'x',
            pax_huge_rec.as_bytes(),
            "",
        ));
        pax_huge.extend_from_slice(&make_tar_entry("big.bin", b'0', &[], ""));
        assert!(validate_input_tar(&finish_tar(pax_huge)).is_err());

        // 6. Reject gzip/non-tar bytes and corrupted checksums.
        assert!(validate_input_tar(&[0x1f, 0x8b, 0x08, 0x00]).is_err());
        let mut bad_cksum = valid_tar.clone();
        bad_cksum[0] ^= 0x01;
        assert!(validate_input_tar(&bad_cksum).is_err());

        // 7. Real `tar` round-trip (pack_dir_bounded -> validate_input_tar -> unpack_input_tar).
        let src_dir = tmp.0.join("real-src");
        let dst_dir = tmp.0.join("real-dst");
        fs::create_dir_all(src_dir.join("sub")).unwrap();
        fs::create_dir_all(&dst_dir).unwrap();
        fs::write(src_dir.join("sub/script.py"), b"print(42)\n").unwrap();
        let (packed, dropped) = pack_dir_bounded(&src_dir, 64 * 1024).unwrap();
        assert!(!dropped);
        unpack_input_tar(&dst_dir, &packed).unwrap();
        assert_eq!(
            fs::read(dst_dir.join("sub/script.py")).unwrap(),
            b"print(42)\n"
        );
    }

    #[test]
    fn once_mode_propagates_job_errors_and_replay_verifies_saved_archive() {
        let tmp = TempDir::new("once-and-replay");
        let state = tmp.0.join("state");
        let fake_remote = tmp.0.join("remote.sh");
        let put_out = tmp.0.join("put.bin");

        // Build a valid refused/hash-mismatch job for --once error propagation test.
        let bad_head = json!({"args": ["base", "a.py"], "again": 0, "bytes": 0});
        let wrong_id = "0123456789abcdef";
        fs::write(
            &fake_remote,
            format!(
                "#!/bin/sh\ncase \"$1\" in\n\
                 job-fence) echo 1 ;;\n\
                 job-list) echo 'r0001 {wrong_id}' ;;\n\
                 job-get) printf '%s\\n' '{bad_head}' ;;\n\
                 job-put) cat > '{}' ;;\n\
                 *) exit 1 ;;\nesac\n",
                put_out.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&fake_remote, fs::Permissions::from_mode(0o755)).unwrap();

        let cfg_path = tmp.0.join("collect.json");
        let cfg = json!({
            "remote": [fake_remote.to_string_lossy()],
            "state": state.to_string_lossy(),
            "profile": "none",
            "python": "/nonexistent",
            "base": "none",
            "post": "none",
        });
        fs::write(&cfg_path, cfg.to_string()).unwrap();

        // --once MUST propagate the hash-mismatch error instead of returning Ok(()).
        if is_mac_memory_healthy() {
            let err = run_collector_loop(cfg_path.to_str().unwrap(), true)
                .expect_err("--once must propagate job execution errors");
            assert!(err.to_string().contains("does not match its name"), "{err}");
        }

        // Also test process_job replay path directly (independent of sysctl/sandbox-exec).
        let req_body = finish_tar(make_tar_entry("a.py", b'0', b"pass\n", ""));
        let req_head = json!({"args": ["base", "a.py"], "again": 0, "bytes": req_body.len()});
        let req_hash = job_content_hash(&req_head, &req_body);
        let req_id = encode_hex(&req_hash[..8]);
        let req_key = u64::from_str_radix(&req_id, 16).unwrap();
        let req_frame = tmp.0.join("req-frame.bin");
        write_file_atomic_with(&req_frame, |f| write_frame(f, &req_head, &req_body)).unwrap();

        fs::write(
            &fake_remote,
            format!(
                "#!/bin/sh\ncase \"$1\" in\n\
                 job-get) cat '{}' ;;\n\
                 job-put) cat > '{}' ;;\n\
                 *) exit 1 ;;\nesac\n",
                req_frame.display(),
                put_out.display()
            ),
        )
        .unwrap();

        let parsed_cfg = CollectorConfig::from_file(&cfg_path).unwrap();
        let collector = InklingCollector::new(parsed_cfg).unwrap();
        let mut journal = Journal::open(&collector.journal_path()).unwrap();

        // Pre-seed settled reply + saved archive.
        let saved_body = b"saved-tar-payload";
        let saved_head = json!({"status": "done", "exit": 0, "bytes": saved_body.len()});
        let (run, id) = ("r0001", req_id.as_str());
        let saved_path = state.join("results").join(format!("{run}-{id}"));
        write_file_atomic_with(&saved_path, |f| write_frame(f, &saved_head, saved_body)).unwrap();
        let JournalAdmission::Fresh(permit) = journal
            .admit(1, req_key, &req_hash, json!({"args": ["base", "a.py"]}))
            .unwrap()
        else {
            panic!("expected Fresh");
        };
        journal
            .record_reply(
                permit,
                json!({
                    "exit": 0,
                    "bytes": saved_body.len(),
                    "output": encode_hex(&sha256_length_prefixed(&[saved_body])),
                }),
            )
            .unwrap();

        // Untampered saved reply replays cleanly, stamps new worker_epoch, and persists exact .input.
        collector
            .process_job(&mut journal, "r0001", &req_id, 7)
            .unwrap();
        let (replayed_head, replayed_body) =
            read_frame_bounded(File::open(&put_out).unwrap(), MAX_JOB_RESULT_BYTES).unwrap();
        assert_eq!(replayed_head["worker_epoch"], json!(7));
        assert_eq!(replayed_body, saved_body);
        let input_path = saved_input_path(&state, "r0001", &req_id);
        verify_saved_input_frame(&input_path, &req_hash).unwrap();
        let (saved_in_head, saved_in_body) =
            read_frame_bounded_exact(File::open(&input_path).unwrap(), MAX_JOB_PAYLOAD_BYTES)
                .unwrap();
        assert_eq!(saved_in_head["args"], req_head["args"]);
        assert_eq!(saved_in_body, req_body);

        // Tamper 1 byte in saved .input -> replay MUST fail closed with InvalidData!
        let mut bad_in_body = req_body.clone();
        bad_in_body[0] ^= 0x01;
        write_file_atomic_with(&input_path, |f| write_frame(f, &req_head, &bad_in_body)).unwrap();
        let err_in = collector
            .process_job(&mut journal, "r0001", &req_id, 8)
            .expect_err("tampered saved input must fail closed on replay");
        assert_eq!(err_in.kind(), io::ErrorKind::InvalidData);
        // Deleting .input and retrying re-persists exact verified input bytes.
        fs::remove_file(&input_path).unwrap();
        collector
            .process_job(&mut journal, "r0001", &req_id, 8)
            .unwrap();
        verify_saved_input_frame(&input_path, &req_hash).unwrap();

        // Tamper 1 byte in saved reply archive -> replay MUST fail closed with InvalidData!
        let mut bad_body = saved_body.to_vec();
        bad_body[0] ^= 0x42;
        write_file_atomic_with(&saved_path, |f| write_frame(f, &saved_head, &bad_body)).unwrap();
        let err = collector
            .process_job(&mut journal, "r0001", &req_id, 8)
            .expect_err("tampered saved reply archive must fail closed on replay");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        // Execution error inside process_job MUST STILL send "not finished" via job-put AND return Err!
        let bad_turn_body = b"not valid turn json";
        let bad_turn_head = json!({
            "kind": "turn",
            "checkpoint": "base",
            "args": ["turn", "base"],
            "again": 0,
            "bytes": bad_turn_body.len(),
        });
        let bad_turn_hash = job_content_hash(&bad_turn_head, bad_turn_body);
        let bad_turn_id = encode_hex(&bad_turn_hash[..8]);
        let bad_turn_frame = tmp.0.join("bad-turn-frame.bin");
        write_file_atomic_with(&bad_turn_frame, |f| {
            write_frame(f, &bad_turn_head, bad_turn_body)
        })
        .unwrap();
        let err_put_out = tmp.0.join("err-put.bin");
        fs::write(
            &fake_remote,
            format!(
                "#!/bin/sh\ncase \"$1\" in\n\
                 job-get) cat '{}' ;;\n\
                 job-put) cat > '{}' ;;\n\
                 *) exit 1 ;;\nesac\n",
                bad_turn_frame.display(),
                err_put_out.display()
            ),
        )
        .unwrap();
        let exec_err = collector
            .process_job(&mut journal, "r0001", &bad_turn_id, 9)
            .expect_err("process_job must propagate execution errors so collect --once fails non-zero");
        assert!(
            exec_err.to_string().contains("invalid turn request JSON"),
            "{exec_err}"
        );
        let (err_head, err_body) =
            read_frame_bounded(File::open(&err_put_out).unwrap(), MAX_JOB_RESULT_BYTES).unwrap();
        assert!(
            err_head["status"]
                .as_str()
                .unwrap_or("")
                .starts_with("not finished:"),
            "{err_head}"
        );
        assert_eq!(err_head["worker_epoch"], json!(9));
        assert!(err_body.is_empty());
    }

    #[test]
    fn replay_digest_verification_detects_tampered_saved_reply() {
        let tmp = TempDir::new("replay-digest");
        let journal_path = tmp.0.join("jobs.jsonl");
        let mut journal = Journal::open(&journal_path).unwrap();

        let input_hash = sha256_length_prefixed(&[b"req"]);
        let out_bytes = b"original archive bytes".to_vec();
        let JournalAdmission::Fresh(permit) = journal
            .admit(1, 0xabcd, &input_hash, json!({"args": ["base", "a.py"]}))
            .unwrap()
        else {
            panic!("expected Fresh");
        };
        journal
            .record_reply(
                permit,
                json!({
                    "exit": 0,
                    "bytes": out_bytes.len(),
                    "output": encode_hex(&sha256_length_prefixed(&[&out_bytes])),
                }),
            )
            .unwrap();

        // Exact bytes pass verification.
        verify_saved_reply_digest(&journal_path, 1, 0xabcd, &out_bytes).unwrap();

        // Single flipped byte fails closed with InvalidData.
        let mut tampered = out_bytes.clone();
        tampered[0] ^= 0xff;
        let err = verify_saved_reply_digest(&journal_path, 1, 0xabcd, &tampered)
            .expect_err("tampered saved reply must fail verification");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn finalize_turn_outcome_never_reports_done_on_failure_or_malformed_response() {
        let tmp = TempDir::new("turn-finalize");
        let resp_path = tmp.0.join("response.json");

        // 1. Non-zero exit must NOT report "done".
        let (h, b) = finalize_turn_outcome(
            "post",
            &resp_path,
            Some(ExitStatus::from_raw(1 << 8)),
            false,
            42,
            json!({}),
            "traceback".into(),
        );
        assert_eq!(h["status"], json!("turn failed (exit 1)"));
        assert_eq!(h["exit"], json!(1));
        assert_eq!(h["kind"], json!("turn"));
        assert!(b.is_empty());

        // 2. Timeout must NOT report "done".
        let (h, b) = finalize_turn_outcome("post", &resp_path, None, true, 600_000, json!({}), "".into());
        assert_eq!(h["status"], json!("turn failed (exit 124)"));
        assert_eq!(h["exit"], json!(124));
        assert!(h["log"].as_str().unwrap().contains("killed at the time limit"));
        assert!(b.is_empty());

        // 3. Exit 0 with missing or empty or invalid response.json must NOT report "done".
        let (h, _) = finalize_turn_outcome(
            "post",
            &resp_path,
            Some(ExitStatus::from_raw(0)),
            false,
            10,
            json!({}),
            "".into(),
        );
        assert_eq!(h["status"], json!("turn failed (exit 0)"));

        fs::write(&resp_path, b"").unwrap();
        let (h, _) = finalize_turn_outcome(
            "post",
            &resp_path,
            Some(ExitStatus::from_raw(0)),
            false,
            10,
            json!({}),
            "".into(),
        );
        assert_eq!(h["status"], json!("turn failed (exit 0)"));

        fs::write(&resp_path, b"not json").unwrap();
        let (h, _) = finalize_turn_outcome(
            "post",
            &resp_path,
            Some(ExitStatus::from_raw(0)),
            false,
            10,
            json!({}),
            "".into(),
        );
        assert_eq!(h["status"], json!("turn failed (exit 0)"));

        // 4. Structured malformed_tool_call JSON (ok: false) must NOT report "done", while preserving body!
        let malformed_resp = json!({
            "ok": false,
            "finish_reason": "malformed_tool_call",
            "parse_error": "segment 0 (truncated before <|end_message|>): Unterminated string",
            "done": false,
            "tool_calls": [],
        });
        fs::write(&resp_path, malformed_resp.to_string()).unwrap();
        let (h, b) = finalize_turn_outcome(
            "post",
            &resp_path,
            Some(ExitStatus::from_raw(0)),
            false,
            15,
            json!({}),
            "".into(),
        );
        assert_eq!(h["status"], json!("turn failed (malformed_tool_call)"));
        assert!(!b.is_empty());
        let parsed: Value = serde_json::from_slice(&b).unwrap();
        assert_eq!(parsed["ok"], json!(false));
        assert_eq!(parsed["finish_reason"], json!("malformed_tool_call"));

        // 4b. finish_reason == "length", "empty_response", and empty terminal "stop" must NOT report "done"!
        for (label, resp) in [
            (
                "length",
                json!({"ok": false, "finish_reason": "length", "content": "cut", "done": false, "tool_calls": []}),
            ),
            (
                "empty_response",
                json!({"ok": false, "finish_reason": "empty_response", "content": "", "done": false, "tool_calls": []}),
            ),
            (
                "empty_response",
                json!({"ok": true, "finish_reason": "stop", "content": "  \n ", "done": true, "tool_calls": []}),
            ),
        ] {
            fs::write(&resp_path, resp.to_string()).unwrap();
            let (h, _) = finalize_turn_outcome(
                "post",
                &resp_path,
                Some(ExitStatus::from_raw(0)),
                false,
                11,
                json!({}),
                "".into(),
            );
            assert_eq!(h["status"], json!(format!("turn failed ({label})")), "{h}");
        }

        // 5. Valid ok: true response reports "done".
        let ok_resp = json!({
            "ok": true,
            "role": "assistant",
            "content": "all done",
            "done": true,
            "finish_reason": "stop",
            "raw_output": "<|content_text|>all done<|end_message|><|content_model_end_sampling|>",
            "usage": {
                "input_tokens": 12,
                "output_tokens": 4,
                "prompt_tokens": 12,
                "completion_tokens": 4,
            },
            "tool_calls": [],
        });
        fs::write(&resp_path, ok_resp.to_string()).unwrap();
        let (h, b) = finalize_turn_outcome(
            "post",
            &resp_path,
            Some(ExitStatus::from_raw(0)),
            false,
            12,
            json!({}),
            "".into(),
        );
        assert_eq!(h["status"], json!("done"));
        assert_eq!(h["exit"], json!(0));
        assert_eq!(h["ms"], json!(12));
        let parsed_ok: Value = serde_json::from_slice(&b).unwrap();
        assert_eq!(parsed_ok, ok_resp);
        assert_eq!(parsed_ok["usage"]["input_tokens"], json!(12));
        assert_eq!(parsed_ok["usage"]["output_tokens"], json!(4));
        assert!(INKLING_TURN_DRIVER_PY.contains("def parse_generation_params"));
        assert!(INKLING_TURN_DRIVER_PY.contains("\"input_tokens\": prompt_tokens"));
    }

    #[test]
    fn parse_rusage_cost_extracts_full_macos_time_l_and_omits_missing_optional_fields() {
        let full = "\
      690.36 real        30.10 user       280.23 sys
          21368881152  maximum resident set size
                    0  average shared memory size
                    0  average unshared data size
                    0  average unshared stack size
              2135699  page reclaims
               667183  page faults
                    0  swaps
                    0  block input operations
                    0  block output operations
                    0  messages sent
                    0  messages received
                    0  signals received
                 1234  voluntary context switches
                 5678  involuntary context switches
         987654321000  instructions retired
         456789012345  cycles elapsed
          21368881152  peak memory footprint
";
        let cost = parse_rusage_cost(full, 549_100_000_000);
        let obj = cost.as_object().expect("cost must be a JSON object");
        assert!((obj["cpu_seconds"].as_f64().unwrap() - 310.33).abs() < 1e-9);
        assert!((obj["user_seconds"].as_f64().unwrap() - 30.10).abs() < 1e-9);
        assert!((obj["sys_seconds"].as_f64().unwrap() - 280.23).abs() < 1e-9);
        assert!((obj["gpu_seconds"].as_f64().unwrap() - 549.1).abs() < 1e-9);
        assert_eq!(obj["instructions"], json!(987_654_321_000u64));
        assert_eq!(obj["cycles"], json!(456_789_012_345u64));
        assert_eq!(obj["memory_mb"], json!(21_368_881_152u64 >> 20));
        assert_eq!(obj["page_reclaims"], json!(2_135_699u64));
        assert_eq!(obj["page_faults"], json!(667_183u64));

        // Empty / missing input keeps legacy 5 keys and omits the 4 optional keys.
        let empty = parse_rusage_cost("", 0);
        let empty_obj = empty.as_object().unwrap();
        assert_eq!(empty_obj["cpu_seconds"], Value::Null);
        assert_eq!(empty_obj["gpu_seconds"], json!(0.0));
        assert_eq!(empty_obj["instructions"], Value::Null);
        assert_eq!(empty_obj["cycles"], Value::Null);
        assert_eq!(empty_obj["memory_mb"], Value::Null);
        for omitted in ["user_seconds", "sys_seconds", "page_faults", "page_reclaims"] {
            assert!(
                !empty_obj.contains_key(omitted),
                "missing optional field {omitted} must be omitted: {empty}"
            );
        }

        // Zero values are preserved when explicitly present; missing siblings stay omitted.
        let partial = "0.05 real 0.01 user\n0 page faults\n";
        let partial_obj = parse_rusage_cost(partial, 1_500_000_000);
        let po = partial_obj.as_object().unwrap();
        assert_eq!(po["cpu_seconds"], Value::Null);
        assert!((po["user_seconds"].as_f64().unwrap() - 0.01).abs() < 1e-9);
        assert!(!po.contains_key("sys_seconds"));
        assert_eq!(po["page_faults"], json!(0u64));
        assert!(!po.contains_key("page_reclaims"));
        assert!((po["gpu_seconds"].as_f64().unwrap() - 1.5).abs() < 1e-9);
    }

    #[test]
    fn parse_rusage_cost_rejects_negative_non_finite_and_overflowing_cpu_seconds() {
        // Negative user/sys values are rejected and never produce negative cpu_seconds.
        let neg = RusageCost::parse("1.00 real -2.50 user 1.25 sys\n", 0);
        assert_eq!(neg.user_seconds, None);
        assert_eq!(neg.sys_seconds, Some(1.25));
        assert_eq!(neg.cpu_seconds, None);
        let neg_json = neg.to_json();
        assert_eq!(neg_json["cpu_seconds"], Value::Null);
        assert!(!neg_json.as_object().unwrap().contains_key("user_seconds"));
        assert_eq!(neg_json["sys_seconds"], json!(1.25));

        let neg_sys = RusageCost::parse("1.00 real 0.50 user -0.10 sys\n", 0);
        assert_eq!(neg_sys.user_seconds, Some(0.50));
        assert_eq!(neg_sys.sys_seconds, None);
        assert_eq!(neg_sys.cpu_seconds, None);

        let neg_zero = RusageCost::parse("1.00 real -0.0 user 0.0 sys\n", 0);
        assert_eq!(neg_zero.user_seconds, None);
        assert_eq!(neg_zero.sys_seconds, Some(0.0));
        assert_eq!(neg_zero.cpu_seconds, None);

        // Non-finite inputs (NaN / inf) are rejected.
        for bad in [
            "1.00 real NaN user 1.00 sys\n",
            "1.00 real inf user 1.00 sys\n",
            "1.00 real 1.00 user -inf sys\n",
        ] {
            let parsed = RusageCost::parse(bad, 0);
            assert_eq!(parsed.cpu_seconds, None, "{bad}");
        }

        // Finite user + sys that overflow f64 to +inf leave cpu_seconds as None (JSON null).
        let overflow = RusageCost::parse("1.00 real 1e308 user 1e308 sys\n", 0);
        assert_eq!(overflow.user_seconds, Some(1e308));
        assert_eq!(overflow.sys_seconds, Some(1e308));
        assert_eq!(overflow.cpu_seconds, None);
        assert_eq!(overflow.to_json()["cpu_seconds"], Value::Null);
    }

    #[test]
    fn turn_idle_secs_defaults_to_zero_and_rejects_excessive_values() {
        let base_cfg = json!({
            "remote": ["lab"],
            "state": "/tmp/state",
            "profile": "/tmp/profile",
            "python": "/tmp/python",
            "base": "none",
            "published": {},
        });
        let parsed = CollectorConfig::from_json(&base_cfg, "test").unwrap();
        assert_eq!(
            parsed.turn_idle_secs, 0,
            "turn_idle_secs must default to 0"
        );

        let mut at_max = base_cfg.clone();
        at_max["turn_idle_secs"] = json!(MAX_TURN_IDLE_SECS);
        assert_eq!(
            CollectorConfig::from_json(&at_max, "test")
                .unwrap()
                .turn_idle_secs,
            MAX_TURN_IDLE_SECS
        );

        let mut over_max = base_cfg;
        over_max["turn_idle_secs"] = json!(MAX_TURN_IDLE_SECS + 1);
        let err = CollectorConfig::from_json(&over_max, "test").unwrap_err();
        assert!(err.to_string().contains("exceeds maximum"), "{err}");
    }

    #[test]
    fn delta_cost_subtracts_previous_cpu_and_gpu_samples() {
        let prev = mac_os::ProcRusageSnap {
            start_abstime: 42,
            user_ns: 2_500_000_000,
            sys_ns: 500_000_000,
            instructions: 10_000,
            cycles: 20_000,
            pageins: 7,
            interval_max_phys_footprint: 500 << 20,
        };
        let end = mac_os::ProcRusageSnap {
            start_abstime: 42,
            user_ns: 3_000_000_000,
            sys_ns: 750_000_000,
            instructions: 14_000,
            cycles: 25_000,
            pageins: 10,
            interval_max_phys_footprint: 120 << 20,
        };
        let cost = build_delta_cost_from_snaps(
            Some(prev),
            Some(end),
            4_000_000_000,
            5_250_000_000,
            true,
        );
        assert!((cost["user_seconds"].as_f64().unwrap() - 0.5).abs() < 1e-9);
        assert!((cost["sys_seconds"].as_f64().unwrap() - 0.25).abs() < 1e-9);
        assert!((cost["cpu_seconds"].as_f64().unwrap() - 0.75).abs() < 1e-9);
        assert!((cost["gpu_seconds"].as_f64().unwrap() - 1.25).abs() < 1e-9);
        assert_eq!(cost["instructions"], json!(4_000u64));
        assert_eq!(cost["cycles"], json!(5_000u64));
        assert_eq!(cost["page_faults"], json!(3u64));
        assert_eq!(cost["memory_mb"], json!(120u64));

        // When footprint interval reset failed, memory_mb must stay null while gpu_seconds is still a delta.
        let no_mem = build_delta_cost_from_snaps(
            Some(prev),
            Some(end),
            4_000_000_000,
            4_500_000_000,
            false,
        );
        assert!(no_mem["memory_mb"].is_null());
        assert!((no_mem["gpu_seconds"].as_f64().unwrap() - 0.5).abs() < 1e-9);
    }

    #[test]
    fn metal_cache_suffixes_are_28_bytes_and_state_derived() {
        let a = TempDir::new("mc-sfx-a");
        let b = TempDir::new("mc-sfx-b");
        for kind in ["job", "stg", "vrf"] {
            let sa = metal_cache_suffix(kind, &a.0).unwrap();
            let sb = metal_cache_suffix(kind, &b.0).unwrap();
            assert_eq!(sa.len(), 28, "{kind}: {sa}");
            assert_eq!(sb.len(), 28, "{kind}: {sb}");
            assert_ne!(sa, sb, "distinct states must hash to distinct {kind} suffixes");
            assert!(sa.starts_with(&format!("lab-inkling-{kind}-")));
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn read_rusage_verified_rejects_mismatched_start_time() {
        let own = std::process::id() as i32;
        let snap = mac_os::read_rusage(own).expect("proc_pid_rusage should succeed on own pid");
        assert!(
            mac_os::read_rusage_verified(own, snap.start_abstime).is_some(),
            "matching start time must succeed"
        );
        assert!(
            mac_os::read_rusage_verified(own, snap.start_abstime ^ 1).is_none(),
            "mismatched start time must return None"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn rename_swap_atomically_exchanges_two_directories() {
        let td = TempDir::new("rename-swap");
        let a = td.0.join("dir-a");
        let b = td.0.join("dir-b");
        fs::create_dir_all(&a).unwrap();
        fs::create_dir_all(&b).unwrap();
        fs::write(a.join("tag"), "new").unwrap();
        fs::write(b.join("tag"), "old").unwrap();
        mac_os::rename_swap(&a, &b).unwrap();
        assert_eq!(fs::read_to_string(b.join("tag")).unwrap(), "new");
        assert_eq!(fs::read_to_string(a.join("tag")).unwrap(), "old");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn is_mac_memory_healthy_matches_sysctl_cli() {
        let cli = Command::new("/usr/sbin/sysctl")
            .args(["-n", "kern.memorystatus_vm_pressure_level"])
            .output()
            .expect("sysctl should run on macOS");
        let cli_healthy = String::from_utf8_lossy(&cli.stdout).trim() == "1";
        assert_eq!(is_mac_memory_healthy(), cli_healthy);
    }

    #[test]
    fn order_listed_jobs_for_run_prioritizes_parked_run_and_preserves_order() {
        let listed = "\
r0001 1111111111111111\n\
invalid-line\n\
r0002 2222222222222222\n\
r0003 3333333333333333\n\
r0002 4444444444444444\n\
r0001 nothex\n";
        assert_eq!(
            order_listed_jobs_for_run(listed, None),
            vec![
                ("r0001", "1111111111111111"),
                ("r0002", "2222222222222222"),
                ("r0003", "3333333333333333"),
                ("r0002", "4444444444444444"),
            ]
        );
        assert_eq!(
            order_listed_jobs_for_run(listed, Some("r0002")),
            vec![
                ("r0002", "2222222222222222"),
                ("r0002", "4444444444444444"),
                ("r0001", "1111111111111111"),
                ("r0003", "3333333333333333"),
            ]
        );
        assert_eq!(
            order_listed_jobs_for_run(listed, Some("r9999")),
            vec![
                ("r0001", "1111111111111111"),
                ("r0002", "2222222222222222"),
                ("r0003", "3333333333333333"),
                ("r0002", "4444444444444444"),
            ]
        );
    }
}
