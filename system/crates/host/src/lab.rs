//! Pure-Rust host control plane (`lab` multi-call CLI).
//! Runs as root on the Linux host with zero shell string interpolation on any security boundary.

use crate::{
    board_host::exec_board_op,
    computer::{self, AgentRequestSpec},
    daemons::copy_quiesced_run,
    evidence,
    owner::PlanOwner,
    roots::{LAB_RUNTIME_ROOT, LAB_STATE_ROOT},
    run_plan::{cancel_active_plan_boards, computers_on},
};
use lab_engine::engine::{persist_plan_json, BoardPlanSpec, CostModel, NodeKind, PlanIndex};
use lab_primitives::{
    constants::{
        DEFAULT_CORE_BIN, DEFAULT_RESOLV_CONF, MAX_DEFINITION_BYTES, MAX_JOB_RESULT_BYTES,
        MAX_JSON_LINE_BYTES,
    },
    frame::read_frame_bounded_exact,
    hash::decode_hex_32,
    io::{
        create_new_nofollow, exec_checked, fsync_dir, invalid_data_error, io_error,
        open_regular_nofollow, path_to_str, unix_timestamp_ms, write_file_atomic, PollBackoff,
    },
    schema::computer_id,
    validate::{
        is_valid_agent_name, is_valid_hex16, is_valid_hex32, is_valid_run_name,
        is_valid_worker_id, parse_request_index, parse_run_number,
    },
};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    env,
    ffi::{CStr, CString},
    fs::{self, File, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    os::{
        fd::{AsRawFd, FromRawFd, OwnedFd},
        unix::{fs::OpenOptionsExt, process::CommandExt},
    },
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        atomic::{AtomicU64, Ordering},
        Mutex, OnceLock, RwLock,
    },
    thread,
    time::{Duration, Instant, UNIX_EPOCH},
};

const MAX_JOB_PUT_BYTES: u64 = MAX_JOB_RESULT_BYTES + MAX_JSON_LINE_BYTES;
const JOB_WAIT_TIMEOUT: Duration = Duration::from_secs(60);

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

const USAGE: &str = "usage: lab run | resume | cancel PLAN | status | plans | machine | stop RUN | record-used RUN | discard RUN | snapshot RUN | changes | archive RUN | board-follow PLAN FULL_GROUP [current|ATTEMPT [AFTER]] [--json] | board-say PLAN FULL_GROUP ATTEMPT CHANNEL KEY | board-verify GROUP [--root HASH] | board-changes | board-archive NAME [--root HASH] | discard-board GROUP | login CLI | create | start RUN | ask RUN AGENT N | job-list [wait] | job-get RUN JOB | job-put RUN JOB | job-fence WORKER_ID | id | net up|down RUN";

/// Per-provider Linux user and home directory for agent isolation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CliIdentity {
    pub user: &'static str,
    pub home: &'static str,
}

/// Maps each supported agent CLI to its isolated Linux account and home directory.
pub fn cli_identity(cli: &str) -> io::Result<CliIdentity> {
    match cli {
        "claude" => Ok(CliIdentity {
            user: "agent-claude",
            home: "/var/lib/agent-claude",
        }),
        "codex" => Ok(CliIdentity {
            user: "agent-codex",
            home: "/var/lib/agent-codex",
        }),
        "agy" => Ok(CliIdentity {
            user: "agent-agy",
            home: "/var/lib/agent-agy",
        }),
        "shell" | "inkling" => Ok(CliIdentity {
            user: "agents",
            home: "/var/lib/agents",
        }),
        _ => Err(io_error(format!("unknown CLI: {cli}"))),
    }
}

pub fn require_run_exists(run: &str) -> io::Result<()> {
    if is_valid_run_name(run) && Path::new(LAB_STATE_ROOT).join("runs").join(run).is_dir() {
        Ok(())
    } else {
        Err(io_error(format!("no run {run}")))
    }
}

pub fn require_plan_exists(id: &str) -> io::Result<()> {
    if is_valid_hex16(id)
        && Path::new(LAB_STATE_ROOT)
            .join("plans")
            .join(format!("{id}.json"))
            .exists()
    {
        Ok(())
    } else {
        Err(io_error(format!("no plan {id}")))
    }
}

pub fn validate_job_id(id: &str) -> io::Result<()> {
    if is_valid_hex16(id) {
        Ok(())
    } else {
        Err(io_error(format!("not a job: {id}")))
    }
}

pub fn is_systemd_unit_active(unit: &str) -> io::Result<bool> {
    let status = Command::new("systemctl")
        .args(["-q", "is-active", unit])
        .status()?;
    Ok(status.success())
}

pub(crate) fn lookup_uid(user: &str) -> io::Result<u32> {
    if cfg!(all(test, target_os = "macos")) {
        // SAFETY: always succeeds. The made-up machine has no users of its own.
        return Ok(unsafe { libc::geteuid() });
    }
    static UID_CACHE: OnceLock<RwLock<BTreeMap<String, u32>>> = OnceLock::new();
    let cache = UID_CACHE.get_or_init(|| RwLock::new(BTreeMap::new()));
    if let Ok(guard) = cache.read() {
        if let Some(&uid) = guard.get(user) {
            return Ok(uid);
        }
    }
    let c_user = CString::new(user).map_err(|_| io_error("user name contains NUL"))?;
    let mut buf_len = 4096usize;
    loop {
        let mut pwd: libc::passwd = unsafe { std::mem::zeroed() };
        let mut buf = vec![0u8; buf_len];
        let mut result: *mut libc::passwd = std::ptr::null_mut();
        // SAFETY: valid pointers and buffer length passed to POSIX getpwnam_r.
        let rc = unsafe {
            libc::getpwnam_r(
                c_user.as_ptr(),
                &mut pwd,
                buf.as_mut_ptr().cast(),
                buf.len(),
                &mut result,
            )
        };
        if rc == libc::ERANGE && buf_len < (1 << 20) {
            buf_len *= 2;
            continue;
        }
        if rc != 0 {
            return Err(io::Error::from_raw_os_error(rc));
        }
        if result.is_null() {
            return Err(io_error(format!("unknown system user: {user}")));
        }
        if let Ok(mut guard) = cache.write() {
            guard.insert(user.to_owned(), pwd.pw_uid);
        }
        return Ok(pwd.pw_uid);
    }
}

pub(crate) fn lookup_gid(group: &str) -> io::Result<u32> {
    if cfg!(all(test, target_os = "macos")) {
        // SAFETY: always succeeds.
        return Ok(unsafe { libc::getegid() });
    }
    static GID_CACHE: OnceLock<RwLock<BTreeMap<String, u32>>> = OnceLock::new();
    let cache = GID_CACHE.get_or_init(|| RwLock::new(BTreeMap::new()));
    if let Ok(guard) = cache.read() {
        if let Some(&gid) = guard.get(group) {
            return Ok(gid);
        }
    }
    let c_group = CString::new(group).map_err(|_| io_error("group name contains NUL"))?;
    let mut buf_len = 4096usize;
    loop {
        let mut grp: libc::group = unsafe { std::mem::zeroed() };
        let mut buf = vec![0u8; buf_len];
        let mut result: *mut libc::group = std::ptr::null_mut();
        // SAFETY: valid pointers and buffer length passed to POSIX getgrnam_r.
        let rc = unsafe {
            libc::getgrnam_r(
                c_group.as_ptr(),
                &mut grp,
                buf.as_mut_ptr().cast(),
                buf.len(),
                &mut result,
            )
        };
        if rc == libc::ERANGE && buf_len < (1 << 20) {
            buf_len *= 2;
            continue;
        }
        if rc != 0 {
            return Err(io::Error::from_raw_os_error(rc));
        }
        if result.is_null() {
            return Err(io_error(format!("unknown system group: {group}")));
        }
        if let Ok(mut guard) = cache.write() {
            guard.insert(group.to_owned(), grp.gr_gid);
        }
        return Ok(grp.gr_gid);
    }
}

fn require_real_dir(path: &Path) -> io::Result<()> {
    let meta = fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(invalid_data_error(format!(
            "expected real directory (symlinks forbidden): {}",
            path.display()
        )));
    }
    Ok(())
}

fn fchown_fchmod(fd: libc::c_int, uid: u32, gid: u32, mode: u32) -> io::Result<()> {
    // SAFETY: `fd` is a valid open descriptor owned by the caller.
    unsafe {
        if libc::fchown(fd, uid, gid) != 0 {
            return Err(io::Error::last_os_error());
        }
        if libc::fchmod(fd, mode as libc::mode_t) != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

fn open_dir_nofollow(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)
}

#[cfg(target_os = "linux")]
unsafe fn clear_errno() {
    *libc::__errno_location() = 0;
}

#[cfg(target_os = "macos")]
unsafe fn clear_errno() {
    *libc::__error() = 0;
}

struct DirStream(*mut libc::DIR);

impl Drop for DirStream {
    fn drop(&mut self) {
        // SAFETY: `self.0` was returned by `fdopendir` and is owned exclusively by this guard.
        unsafe {
            libc::closedir(self.0);
        }
    }
}

/// Reads child entry names directly from a pinned directory fd via `F_DUPFD_CLOEXEC` + `fdopendir`,
/// never reopening any pathname.
fn read_dir_entry_names(dir_fd: libc::c_int) -> io::Result<Vec<CString>> {
    // SAFETY: `dir_fd` is a valid open directory fd owned by the caller.
    let dup_fd = unsafe { libc::fcntl(dir_fd, libc::F_DUPFD_CLOEXEC, 0) };
    if dup_fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `fdopendir` takes ownership of `dup_fd` on success.
    let dirp = unsafe { libc::fdopendir(dup_fd) };
    if dirp.is_null() {
        let err = io::Error::last_os_error();
        // SAFETY: `fdopendir` failed, so we still own `dup_fd` and must close it.
        unsafe {
            libc::close(dup_fd);
        }
        return Err(err);
    }
    let stream = DirStream(dirp);
    // SAFETY: `stream.0` is a valid `DIR*`.
    unsafe {
        libc::rewinddir(stream.0);
    }

    let mut names = Vec::new();
    loop {
        // SAFETY: reset errno before `readdir` to distinguish EOF from error.
        unsafe {
            clear_errno();
        }
        // SAFETY: `stream.0` is a valid `DIR*` exclusively accessed here.
        let ent = unsafe { libc::readdir(stream.0) };
        if ent.is_null() {
            let err = io::Error::last_os_error();
            if err.raw_os_error().unwrap_or(0) != 0 {
                return Err(err);
            }
            break;
        }
        // SAFETY: `d_name` is a NUL-terminated string inside the valid `dirent`.
        let cname = unsafe { CStr::from_ptr((*ent).d_name.as_ptr()) };
        let bytes = cname.to_bytes();
        if bytes == b"." || bytes == b".." {
            continue;
        }
        names.push(cname.to_owned());
    }
    Ok(names)
}

fn chown_dirfd_nofollow_reject_symlinks(
    root_fd: OwnedFd,
    uid: u32,
    gid: u32,
    dir_mode: u32,
) -> io::Result<()> {
    fchown_fchmod(root_fd.as_raw_fd(), uid, gid, dir_mode)?;
    let root_names = read_dir_entry_names(root_fd.as_raw_fd())?;
    let mut stack: Vec<(OwnedFd, std::vec::IntoIter<CString>)> =
        vec![(root_fd, root_names.into_iter())];

    while let Some((dir_fd, names_iter)) = stack.last_mut() {
        let Some(name_c) = names_iter.next() else {
            stack.pop();
            continue;
        };
        let parent_raw = dir_fd.as_raw_fd();
        // SAFETY: zeroed stat populated by `fstatat` anchored to pinned `parent_raw`.
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe {
            libc::fstatat(
                parent_raw,
                name_c.as_ptr(),
                &mut st,
                libc::AT_SYMLINK_NOFOLLOW,
            )
        } != 0
        {
            return Err(io::Error::last_os_error());
        }
        let kind = st.st_mode & libc::S_IFMT;
        if kind == libc::S_IFLNK {
            return Err(invalid_data_error(format!(
                "symlink forbidden in agent state tree: {}",
                name_c.to_string_lossy()
            )));
        } else if kind == libc::S_IFDIR {
            // SAFETY: open child directory strictly relative to pinned `parent_raw` with O_NOFOLLOW.
            let child_raw = unsafe {
                libc::openat(
                    parent_raw,
                    name_c.as_ptr(),
                    libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                )
            };
            if child_raw < 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::ELOOP) {
                    return Err(invalid_data_error(format!(
                        "symlink forbidden in agent state tree: {}",
                        name_c.to_string_lossy()
                    )));
                }
                return Err(err);
            }
            // SAFETY: `child_raw >= 0` is a freshly opened valid fd.
            let child_fd = unsafe { OwnedFd::from_raw_fd(child_raw) };
            fchown_fchmod(child_fd.as_raw_fd(), uid, gid, dir_mode)?;
            let child_names = read_dir_entry_names(child_fd.as_raw_fd())?;
            stack.push((child_fd, child_names.into_iter()));
        } else if kind == libc::S_IFREG {
            // SAFETY: open child regular file strictly relative to pinned `parent_raw` with O_NOFOLLOW|O_NONBLOCK.
            let child_raw = unsafe {
                libc::openat(
                    parent_raw,
                    name_c.as_ptr(),
                    libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
                )
            };
            if child_raw < 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::ELOOP) {
                    return Err(invalid_data_error(format!(
                        "symlink forbidden in agent state tree: {}",
                        name_c.to_string_lossy()
                    )));
                }
                return Err(err);
            }
            // SAFETY: `child_raw >= 0` is a freshly opened valid fd.
            let child_fd = unsafe { OwnedFd::from_raw_fd(child_raw) };
            // SAFETY: zeroed stat filled by `fstat` on pinned `child_fd`.
            let mut cst: libc::stat = unsafe { std::mem::zeroed() };
            if unsafe { libc::fstat(child_fd.as_raw_fd(), &mut cst) } != 0 {
                return Err(io::Error::last_os_error());
            }
            if (cst.st_mode & libc::S_IFMT) != libc::S_IFREG {
                return Err(invalid_data_error(format!(
                    "unexpected non-regular entry in agent state tree: {}",
                    name_c.to_string_lossy()
                )));
            }
            let file_mode = if (cst.st_mode & 0o100) != 0 {
                0o770
            } else {
                0o660
            };
            fchown_fchmod(child_fd.as_raw_fd(), uid, gid, file_mode)?;
        } else {
            return Err(invalid_data_error(format!(
                "unexpected non-regular entry in agent state tree: {}",
                name_c.to_string_lossy()
            )));
        }
    }
    Ok(())
}

/// Recursively verifies a tree has ZERO symlinks and updates ownership & permissions
/// strictly via pinned dirfd-relative `openat`/`fstatat`/`fchown`/`fchmod` (never reopening pathnames).
fn chown_tree_nofollow_reject_symlinks(
    path: &Path,
    uid: u32,
    gid: u32,
    dir_mode: u32,
) -> io::Result<()> {
    match open_dir_nofollow(path) {
        Ok(dir_file) => {
            chown_dirfd_nofollow_reject_symlinks(OwnedFd::from(dir_file), uid, gid, dir_mode)
        }
        Err(e) if e.raw_os_error() == Some(libc::ELOOP) => Err(invalid_data_error(format!(
            "symlink forbidden in agent state tree: {}",
            path.display()
        ))),
        Err(e) if e.raw_os_error() == Some(libc::ENOTDIR) => {
            let f = open_regular_nofollow(path).map_err(|fe| {
                if fe.raw_os_error() == Some(libc::ELOOP) {
                    invalid_data_error(format!(
                        "symlink forbidden in agent state tree: {}",
                        path.display()
                    ))
                } else {
                    fe
                }
            })?;
            let fmeta = f.metadata()?;
            let exec = std::os::unix::fs::PermissionsExt::mode(&fmeta.permissions()) & 0o100 != 0;
            let file_mode = if exec { 0o770 } else { 0o660 };
            fchown_fchmod(f.as_raw_fd(), uid, gid, file_mode)
        }
        Err(e) => Err(e),
    }
}

fn flock_blocking(fd: libc::c_int, op: libc::c_int) -> io::Result<()> {
    loop {
        // SAFETY: `flock` on a valid open file descriptor.
        if unsafe { libc::flock(fd, op) } == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        return Err(err);
    }
}

struct RemoveDirGuard(Option<PathBuf>);
impl RemoveDirGuard {
    fn new(path: PathBuf) -> Self {
        Self(Some(path))
    }
    fn disarm(&mut self) {
        self.0 = None;
    }
}
impl Drop for RemoveDirGuard {
    fn drop(&mut self) {
        if let Some(p) = &self.0 {
            let _ = fs::remove_dir_all(p);
        }
    }
}

struct UnlinkAtGuard {
    dir_fd: Option<OwnedFd>,
    name: CString,
}
impl UnlinkAtGuard {
    fn new(dir_fd: libc::c_int, name: CString) -> io::Result<Self> {
        // SAFETY: `dir_fd` is a valid open directory fd owned by caller.
        let dup = unsafe { libc::fcntl(dir_fd, libc::F_DUPFD_CLOEXEC, 0) };
        if dup < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `dup >= 0` is a freshly duplicated valid fd.
        Ok(Self {
            dir_fd: Some(unsafe { OwnedFd::from_raw_fd(dup) }),
            name,
        })
    }
    fn disarm(&mut self) {
        self.dir_fd = None;
    }
}
impl Drop for UnlinkAtGuard {
    fn drop(&mut self) {
        if let Some(fd) = self.dir_fd.take() {
            // SAFETY: `fd` is an owned pinned directory fd and `self.name` is a valid CString.
            unsafe {
                let _ = libc::unlinkat(fd.as_raw_fd(), self.name.as_ptr(), 0);
            }
        }
    }
}

/// RAII guard that removes a newly created staging file unless disarmed before launching.
struct UnlinkFileGuard {
    path: Option<PathBuf>,
}

impl UnlinkFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for UnlinkFileGuard {
    fn drop(&mut self) {
        if let Some(p) = self.path.take() {
            let _ = fs::remove_file(p);
        }
    }
}

/// Parameters for constructing a confined transient systemd unit in `lab ask`.
#[derive(Clone, Debug)]
pub struct AgentUnitParams<'a> {
    pub run: &'a str,
    pub agent: &'a str,
    pub n: usize,
    pub spec: &'a AgentRequestSpec,
    pub identity: CliIdentity,
    pub numeric_uid: u32,
    pub core_bin: &'a str,
    pub resolv_path: &'a str,
    pub board_turn: Option<u64>,
}

/// Builds exact typed `systemd-run` arguments for an isolated agent invocation:
/// - Per-provider Linux UID + shared `agents` GID
/// - `PrivatePIDs`, empty `CapabilityBoundingSet`, `RestrictNamespaces`, `DevicePolicy=closed`
/// - `PrivateNetwork=yes` for `shell` and `inkling`
/// - NEVER binds `conv_dir` RW; binds ONLY `native/{cli}` and isolated `trace/{agent}` RW
/// - Single-socket `/run/lab/{run}/vsock` confinement (`TemporaryFileSystem=/run/lab:ro`)
pub fn build_agent_systemd_args(p: &AgentUnitParams<'_>) -> Vec<String> {
    use lab_primitives::constants::{LAB_RUNTIME_ROOT, LAB_STATE_ROOT}; // absolute, under test too
    let conv_dir = format!("{LAB_STATE_ROOT}/runs/{}/conversations/{}", p.run, p.agent);
    let agent_trace_dir = format!("{LAB_STATE_ROOT}/runs/{}/trace/{}", p.run, p.agent);
    let run_vsock = format!("{LAB_RUNTIME_ROOT}/{}/vsock", p.run);
    let home = p.identity.home;
    let continues = if p.spec.continues { "yes" } else { "no" };

    let mut args = vec![
        "--quiet".to_owned(),
        format!("--unit=agent-{}-{}-{}", p.run, p.agent, p.n),
        format!("--uid={}", p.identity.user),
        "--gid=agents".to_owned(),
        "--slice=agents.slice".to_owned(),
    ];
    if let Some(m) = p.spec.minutes {
        args.push(format!("--property=RuntimeMaxSec={m}min"));
    }
    args.extend([
        "--property=MemoryMax=4G".to_owned(),
        format!("--property=BindsTo=computer@{}.service", p.run),
        format!("--property=After=computer@{}.service", p.run),
        "--property=ProtectSystem=strict".to_owned(),
        "--property=ProtectHome=yes".to_owned(),
        "--property=PrivateTmp=yes".to_owned(),
        "--property=PrivatePIDs=yes".to_owned(),
        "--property=NoNewPrivileges=yes".to_owned(),
        "--property=CapabilityBoundingSet=".to_owned(),
        "--property=RestrictNamespaces=yes".to_owned(),
        "--property=ProtectKernelTunables=yes".to_owned(),
        "--property=ProtectControlGroups=yes".to_owned(),
        "--property=DevicePolicy=closed".to_owned(),
        "--property=UMask=0027".to_owned(),
    ]);

    if matches!(p.spec.cli.as_str(), "shell" | "inkling") {
        args.push("--property=PrivateNetwork=yes".to_owned());
        args.push("--property=RestrictAddressFamilies=AF_UNIX".to_owned());
    } else {
        args.push("--property=RestrictAddressFamilies=AF_UNIX AF_INET AF_NETLINK".to_owned());
    }

    args.extend([
        format!("--property=ReadWritePaths={home}"),
        format!(
            "--property=TemporaryFileSystem={home}/work:uid={},mode=0700",
            p.numeric_uid
        ),
        format!("--property=WorkingDirectory={home}/work"),
        "--property=TemporaryFileSystem=/srv/lab:ro".to_owned(),
        // Bind ONLY this agent's isolated `trace/{agent}` directory (NEVER `trace/` or `conv_dir`).
        format!("--property=BindPaths={agent_trace_dir}:{agent_trace_dir}"),
        // Single-socket confinement: agent sees ONLY its computer's vsock:1 endpoint.
        "--property=TemporaryFileSystem=/run/lab:ro".to_owned(),
        format!("--property=BindPaths={run_vsock}:{run_vsock}"),
    ]);

    // Provider-specific native session / queue binds ONLY for the active CLI.
    match p.spec.cli.as_str() {
        "claude" => {
            args.push(format!(
                "--property=BindPaths={conv_dir}/native/claude:{home}/.claude/projects"
            ));
        }
        "codex" => {
            args.push(format!(
                "--property=BindPaths={conv_dir}/native/codex:{home}/.codex/sessions"
            ));
        }
        "agy" => {
            args.push(format!(
                "--property=BindPaths={conv_dir}/native/agy:{home}/.gemini/antigravity-cli/conversations"
            ));
            args.push(format!(
                "--property=BindPaths={conv_dir}/native/agy-brain:{home}/.gemini/antigravity-cli/brain"
            ));
        }
        "inkling" => {
            let jobs_dir = format!("{LAB_STATE_ROOT}/jobs/{}", p.run);
            args.push(format!("--property=BindPaths={jobs_dir}:{jobs_dir}"));
            args.push(format!(
                "--property=BindPaths={conv_dir}/native/inkling:{conv_dir}/native/inkling"
            ));
        }
        _ => {}
    }

    args.extend([
        "--property=IPAddressDeny=10.0.0.0/8 172.16.0.0/12 192.168.0.0/16 100.64.0.0/10 169.254.0.0/16 fc00::/7 fe80::/10".to_owned(),
        format!("--property=BindReadOnlyPaths={}:/etc/resolv.conf", p.resolv_path),
        // Systemd PID 1 opens stdio paths on the host outside the unit's mount namespace.
        format!("--property=StandardInput=file:{conv_dir}/{}-prompt.txt", p.n),
        format!("--property=StandardOutput=append:{conv_dir}/{}.jsonl", p.n),
        format!("--property=StandardError=append:{agent_trace_dir}/{}-{}.err", p.agent, p.n),
        format!("--setenv=HOME={home}"),
        "--setenv=PATH=/run/current-system/sw/bin".to_owned(),
        format!("--setenv=CORE={}", p.core_bin),
        format!("--setenv=RUN={}", p.run),
        format!("--setenv=NAME={}", p.agent),
        format!("--setenv=N={}", p.n),
        format!("--setenv=CLI={}", p.spec.cli),
        format!("--setenv=MODEL={}", p.spec.model),
        format!("--setenv=EFFORT={}", p.spec.effort),
        format!("--setenv=CONTINUE={continues}"),
        format!("--setenv=ABOUT={}", p.spec.about),
        format!("--setenv=SAMPLE={}", p.spec.sample),
    ]);
    if let Some(t) = p.spec.temperature {
        args.push(format!("--setenv=INKLING_TEMPERATURE={t}"));
    }
    if let Some(tp) = p.spec.top_p {
        args.push(format!("--setenv=INKLING_TOP_P={tp}"));
    }
    if let Some(mt) = p.spec.max_tokens {
        args.push(format!("--setenv=INKLING_MAX_TOKENS={mt}"));
    }
    if let Some(seed) = p.spec.seed {
        args.push(format!("--setenv=INKLING_SEED={seed}"));
    }
    if let Some(turn) = p.board_turn {
        args.push(format!("--setenv=BOARD_TURN={turn}"));
    }
    args.extend([
        "--setenv=DISABLE_AUTOUPDATER=1".to_owned(),
        // The CLI accepts a signed millisecond timer, not an infinite wait.
        // This affects transport only; no deadline is passed to the guest.
        format!("--setenv=MCP_TOOL_TIMEOUT={}", i32::MAX),
        "--".to_owned(),
        p.core_bin.to_owned(),
        "agent".to_owned(),
    ]);
    args
}

/// Parses `KEY=VALUE` lines from `/run/lab/{run}/machine` or `systemctl show`.
pub fn parse_kv_lines(text: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for line in text.lines() {
        if let Some((k, v)) = line.split_once('=') {
            map.insert(k.trim().to_owned(), v.trim().to_owned());
        }
    }
    map
}

/// Parses `oom_kill <count>` from cgroup v2 `memory.events`.
pub fn parse_memory_events_oom_kill(text: &str) -> Option<u64> {
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        if parts.next() == Some("oom_kill") {
            return parts.next()?.parse::<u64>().ok();
        }
    }
    None
}

/// Parses 1-minute load average from `/proc/loadavg`.
pub fn parse_loadavg(text: &str) -> io::Result<f64> {
    text.split_whitespace()
        .next()
        .ok_or_else(|| io_error("empty /proc/loadavg"))?
        .parse::<f64>()
        .map_err(|_| io_error("malformed /proc/loadavg"))
}

/// Parses `MemAvailable` in GiB (floored) from `/proc/meminfo`.
pub fn parse_meminfo_free_gb(text: &str) -> io::Result<u64> {
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest
                .split_whitespace()
                .next()
                .ok_or_else(|| io_error("malformed MemAvailable"))?
                .parse()
                .map_err(|_| io_error("invalid MemAvailable kB"))?;
            return Ok(kb / 1_048_576);
        }
    }
    Err(io_error("MemAvailable missing from /proc/meminfo"))
}

/// Computes `df --output=pcent` equivalent percentage from `statvfs` block counts.
pub fn calc_disk_percent(blocks: u64, bfree: u64, bavail: u64) -> u64 {
    let used = blocks.saturating_sub(bfree);
    let nonroot_total = used.saturating_add(bavail);
    if nonroot_total == 0 {
        return 0;
    }
    let pct = (used as u128 * 100).div_ceil(nonroot_total as u128) as u64;
    pct.min(100)
}

/// Computes the exact `ip`/`sysctl` commands for `lab net up RUN`.
/// Returns an empty list (no TAP device) when `NETWORK=none` or `ADDRESS` is empty.
pub fn net_up_commands(run_num: u32, machine_env: &str) -> Vec<(String, Vec<String>)> {
    let kv = parse_kv_lines(machine_env);
    let address = kv.get("ADDRESS").map(String::as_str).unwrap_or("");
    let network = kv.get("NETWORK").map(String::as_str).unwrap_or("");
    if address.is_empty() || network == "none" {
        return Vec::new();
    }
    let tap = format!("lab{run_num}");
    let (gateway, _) = lab_primitives::schema::run_ipv4_addresses(run_num);
    let gateway_cidr = format!("{gateway}/30");
    vec![
        (
            "ip".to_owned(),
            vec![
                "tuntap".to_owned(),
                "add".to_owned(),
                tap.clone(),
                "mode".to_owned(),
                "tap".to_owned(),
                "user".to_owned(),
                "computers".to_owned(),
            ],
        ),
        (
            "sysctl".to_owned(),
            vec![
                "-qw".to_owned(),
                format!("net.ipv6.conf.{tap}.disable_ipv6=1"),
                format!("net.ipv4.conf.{tap}.rp_filter=1"),
            ],
        ),
        (
            "ip".to_owned(),
            vec![
                "addr".to_owned(),
                "add".to_owned(),
                gateway_cidr,
                "dev".to_owned(),
                tap.clone(),
            ],
        ),
        (
            "ip".to_owned(),
            vec![
                "link".to_owned(),
                "set".to_owned(),
                tap,
                "up".to_owned(),
            ],
        ),
    ]
}

/// Records systemd cgroup CPU/RAM/OOM telemetry into `runs/{run}/trace/used-{invocation}.json`.
pub fn record_cgroup_usage(run: &str) -> io::Result<()> {
    let unit = format!("computer@{run}");
    let out = Command::new("systemctl")
        .args([
            "show",
            &unit,
            "-p",
            "InvocationID",
            "-p",
            "CPUUsageNSec",
            "-p",
            "MemoryPeak",
            "-p",
            "ControlGroup",
            "-p",
            "Result",
        ])
        .output()?;
    if !out.status.success() {
        return Ok(());
    }
    let props = parse_kv_lines(&String::from_utf8_lossy(&out.stdout));
    let Some(inv) = props.get("InvocationID").filter(|s| is_valid_hex32(s)) else {
        return Ok(());
    };
    let Ok(cpu_ns) = props
        .get("CPUUsageNSec")
        .map(String::as_str)
        .unwrap_or("")
        .parse::<u64>()
    else {
        return Ok(());
    };
    let Ok(mem_peak) = props
        .get("MemoryPeak")
        .map(String::as_str)
        .unwrap_or("")
        .parse::<u64>()
    else {
        return Ok(());
    };
    if cpu_ns == u64::MAX || mem_peak == u64::MAX {
        return Ok(());
    }

    let mut oom_kill: u64 = 0;
    if let Some(cg) = props.get("ControlGroup") {
        if cg.starts_with('/') && !cg.contains("..") && !cg.contains('\0') {
            let events_path = Path::new("/sys/fs/cgroup")
                .join(cg.trim_start_matches('/'))
                .join("memory.events");
            if let Ok(events_txt) = fs::read_to_string(events_path) {
                if let Some(k) = parse_memory_events_oom_kill(&events_txt) {
                    oom_kill = k;
                }
            }
        }
    }
    if oom_kill == 0 && props.get("Result").map(String::as_str) == Some("oom-kill") {
        oom_kill = 1;
    }

    let path = Path::new(LAB_STATE_ROOT)
        .join("runs")
        .join(run)
        .join("trace")
        .join(format!("used-{inv}.json"));
    if let Ok(prev_bytes) = fs::read(&path) {
        if let Ok(prev) = serde_json::from_slice::<Value>(&prev_bytes) {
            if let Some(prev_oom) = prev["oom_kill"].as_u64() {
                oom_kill = oom_kill.max(prev_oom);
            }
        }
    }
    let payload = format!(
        "{}\n",
        json!({
            "cpu_seconds": (cpu_ns as f64) / 1_000_000_000.0,
            "memory_mb": mem_peak / 1_048_576,
            "oom_kill": oom_kill,
        })
    );
    write_file_atomic(&path, payload.as_bytes())
}

/// Whether a computer was started and not stopped since: `start_run` makes `/run/lab/{run}` before
/// any of its units is on, and `stop_run` removes it after all of them are off.
pub fn has_runtime_dir(run: &str) -> bool {
    Path::new(LAB_RUNTIME_ROOT).join(run).exists()
}

/// Turns a computer off, with all that serves it. For a plan, only if it is still that plan's:
/// someone else may have turned it on since the plan looked.
pub fn stop_run(run: &str, only_for: Option<&str>) -> io::Result<()> {
    require_run_exists(run)?;
    let _one_at_a_time = computer::acquire_run_lock(run)?;
    if !has_runtime_dir(run) {
        return Ok(());
    }
    if let Some(plan_id) = only_for {
        let owner = PlanOwner::read(&Path::new(LAB_STATE_ROOT).join("runs").join(run))?;
        if owner.is_none_or(|o| o.plan_id != plan_id) {
            return Ok(());
        }
    }
    stop_locked(run)
}

/// Also used by start rollback, which already holds the run lock. The runtime
/// marker is the retry handle: never remove it on a failed stop.
pub(crate) fn stop_locked(run: &str) -> io::Result<()> {
    let _ = record_cgroup_usage(run);
    exec_checked("systemctl", ["stop", &format!("computer@{run}")])?;
    let _ = record_cgroup_usage(run);
    exec_checked(
        "systemctl",
        [
            "stop",
            &format!("queue@{run}.socket"),
            &format!("queue@{run}"),
            &format!("trace@{run}.socket"),
            &format!("trace@{run}"),
            &format!("net@{run}"),
        ],
    )?;
    exec_checked(
        "systemctl",
        [
            "stop",
            &format!("board-port@{run}.socket"),
            &format!("board-port@{run}.service"),
        ],
    )?;
    computer::remove_board_port_dropin(run)?;
    let run_dir = Path::new(LAB_RUNTIME_ROOT).join(run);
    match fs::remove_dir_all(&run_dir) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

fn cmd_run() -> io::Result<()> {
    let plans_dir = Path::new(LAB_STATE_ROOT).join("plans");
    let name = persist_plan_json(&plans_dir, io::stdin())?;
    let on_path = plans_dir.join(format!("{name}.on"));
    let f = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(&on_path)?;
    f.sync_all()?;
    fsync_dir(&plans_dir)?;
    let unit = format!("plan@{name}");
    let _ = Command::new("systemctl")
        .args(["reset-failed", &unit])
        .stderr(Stdio::null())
        .status();
    exec_checked("systemctl", ["start", "--no-block", &unit])?;
    println!("{name}");
    Ok(())
}

fn cmd_resume() -> io::Result<()> {
    let plans_dir = Path::new(LAB_STATE_ROOT).join("plans");
    let mut names = Vec::new();
    for entry in fs::read_dir(&plans_dir)? {
        let entry = entry?;
        let fname = entry.file_name();
        if let Some(stem) = fname.to_str().and_then(|s| s.strip_suffix(".on")) {
            if is_valid_hex16(stem) {
                names.push(stem.to_owned());
            }
        }
    }
    names.sort();
    for name in names {
        exec_checked("systemctl", ["start", "--no-block", &format!("plan@{name}")])?;
    }
    Ok(())
}

fn cmd_cancel(plan: &str) -> io::Result<()> {
    require_plan_exists(plan)?;
    let plans_dir = Path::new(LAB_STATE_ROOT).join("plans");
    let on_path = plans_dir.join(format!("{plan}.on"));
    // Linearize cancellation with human input before stopping any service.
    let fence = open_regular_nofollow(&plans_dir.join(format!("{plan}.json")))?;
    flock_blocking(fence.as_raw_fd(), libc::LOCK_EX)?;
    match fs::remove_file(&on_path) {
        Ok(()) => fsync_dir(&plans_dir)?,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    drop(fence);
    exec_checked("systemctl", ["stop", &format!("plan@{plan}")])?;
    for on in computers_on(Path::new(LAB_RUNTIME_ROOT), Path::new(LAB_STATE_ROOT), plan)? {
        stop_run(&on.run_name, Some(plan))?;
    }
    cancel_active_plan_boards(plan)?;
    Ok(())
}

fn cmd_status() -> io::Result<()> {
    let s = computer::collect_runs_status()?;
    println!("{s}");
    Ok(())
}

fn cmd_plans() -> io::Result<()> {
    let plans_dir = Path::new(LAB_STATE_ROOT).join("plans");
    let mut files = Vec::new();
    for entry in fs::read_dir(&plans_dir)? {
        let entry = entry?;
        let fname = entry.file_name();
        if let Some(stem) = fname.to_str().and_then(|s| s.strip_suffix(".json")) {
            if is_valid_hex16(stem) {
                files.push((stem.to_owned(), entry.path()));
            }
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    for (stem, path) in files {
        let v: Value = serde_json::from_slice(&fs::read(&path)?)?;
        let out = Command::new("systemctl")
            .args(["is-active", &format!("plan@{stem}")])
            .output()?;
        let on_state = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        let mut keys: Vec<&str> = v["computers"]
            .as_object()
            .into_iter()
            .flatten()
            .map(|(k, _)| k.as_str())
            .collect();
        keys.sort_unstable();
        println!(
            "{}",
            json!({
                "name": v["name"],
                "id": v["id"],
                "on": on_state,
                "computers": keys,
            })
        );
    }
    Ok(())
}

fn cmd_create() -> io::Result<()> {
    let run = computer::create_run(io::stdin())?;
    println!("{run}");
    Ok(())
}

fn cmd_start(run: &str) -> io::Result<()> {
    require_run_exists(run)?;
    if computer::start_run(run, None)? == computer::Started::On {
        exec_checked("systemctl", ["start", &format!("share@{run}")])?;
        println!("on");
    } else {
        println!("no room");
    }
    Ok(())
}

/// Provider-specific `conversations/{agent}/native/*` directories bound into a transient unit.
fn native_subdirs_for_cli(cli: &str) -> &'static [&'static str] {
    match cli {
        "claude" => &["claude"],
        "codex" => &["codex"],
        "agy" => &["agy", "agy-brain"],
        "inkling" => &["inkling"],
        _ => &[],
    }
}

/// Prepares per-agent directories without following symlinks and launches a confined
/// `agent-{run}-{agent}-{n}` transient systemd unit.
///
/// For a plan, only if the computer is on for that plan.
pub fn launch_agent_request(
    run: &str,
    agent: &str,
    n: usize,
    only_for: Option<&str>,
) -> io::Result<()> {
    launch_agent_request_indexed(run, agent, n, only_for, None, None)
}

/// Indexed variant of `launch_agent_request`.
///
/// Holds `/srv/lab/.lock` in shared mode (`LOCK_SH`) followed by the per-run lock (`LOCK_EX` on
/// `runs/{run}`), obeying the global `lab_lock < run_lock` lock order:
/// - Independent computers launch their agents in parallel across threads.
/// - Concurrent requests, stops, and seals on the same computer are strictly serialized.
/// - Exclusive lab-wide operations (`start`, `create`, `status`, `snapshot`, `archive`, `discard`)
///   remain mutually exclusive with in-flight request preparation and `systemd-run`.
pub(crate) fn launch_agent_request_indexed(
    run: &str,
    agent: &str,
    n: usize,
    only_for: Option<&str>,
    index: Option<&Mutex<computer::RunIndex>>,
    board_turn: Option<u64>,
) -> io::Result<()> {
    require_run_exists(run)?;
    if !is_valid_agent_name(agent) || n == 0 {
        return Err(io_error("not a request"));
    }
    // Acquire `lab_lock (LOCK_SH) -> run_lock (LOCK_EX)` without starving exclusive lab writers:
    // if `run_lock` is contended (e.g., long stop/seal), release `LOCK_SH`, back off, and retry.
    let mut lock_poll = PollBackoff::new(5, 50);
    let (_lab_shared, _run_lock) = loop {
        let lab_sh = computer::acquire_lab_shared_lock()?;
        if let Some(run_ex) = computer::try_acquire_run_lock(run)? {
            break (lab_sh, run_ex);
        }
        drop(lab_sh);
        thread::sleep(lock_poll.next_delay());
    };
    if let Some(plan_id) = only_for {
        let owner = PlanOwner::read(&Path::new(LAB_STATE_ROOT).join("runs").join(run))?;
        if owner.is_none_or(|o| o.plan_id != plan_id) {
            return Err(io_error(format!("{run} isn't on for plan {plan_id}")));
        }
    }

    // Verify existing conversation & native paths BEFORE writing `{n}-prompt.txt` so a
    // symlink attack fails cleanly without marking request `n` as asked!
    let run_dir = Path::new(LAB_STATE_ROOT).join("runs").join(run);
    let conv_dir = run_dir.join("conversations").join(agent);
    let trace_root = run_dir.join("trace");
    let agent_trace_dir = trace_root.join(agent);
    require_real_dir(&trace_root)?;
    if conv_dir.symlink_metadata().is_ok() {
        require_real_dir(&conv_dir)?;
        let native_root = conv_dir.join("native");
        if native_root.symlink_metadata().is_ok() {
            require_real_dir(&native_root)?;
            for sub in ["claude", "codex", "agy", "agy-brain", "inkling"] {
                let sub_path = native_root.join(sub);
                if sub_path.symlink_metadata().is_ok() {
                    require_real_dir(&sub_path)?;
                }
            }
        }
        let jsonl_check = conv_dir.join(format!("{n}.jsonl"));
        if jsonl_check.symlink_metadata().is_ok() {
            return Err(invalid_data_error(format!(
                "refusing pre-existing or symlinked output file: {}",
                jsonl_check.display()
            )));
        }
    }
    if agent_trace_dir.symlink_metadata().is_ok() {
        require_real_dir(&agent_trace_dir)?;
    }

    let spec = computer::prepare_agent_request_indexed(run, agent, n, index, false)?;
    // Roll back `{n}-prompt.txt` (and `{n}.jsonl` below) if pre-launch directory/file setup fails
    // BEFORE `systemd-run` is invoked, so setup errors never poison request `n` into `Unknown`.
    let mut prompt_guard = UnlinkFileGuard::new(conv_dir.join(format!("{n}-prompt.txt")));
    let identity = cli_identity(&spec.cli)?;
    let numeric_uid = lookup_uid(identity.user)?;
    let agents_gid = lookup_gid("agents")?;

    require_real_dir(&conv_dir)?;
    let native_root = conv_dir.join("native");
    let needed_native = native_subdirs_for_cli(&spec.cli);
    if !needed_native.is_empty() {
        if native_root.symlink_metadata().is_err() {
            fs::create_dir(&native_root)?;
        }
        require_real_dir(&native_root)?;
        for sub in needed_native {
            let sub_path = native_root.join(sub);
            if sub_path.symlink_metadata().is_err() {
                fs::create_dir(&sub_path)?;
            }
            require_real_dir(&sub_path)?;
        }
    }
    if native_root.symlink_metadata().is_ok() {
        require_real_dir(&native_root)?;
        chown_tree_nofollow_reject_symlinks(&native_root, numeric_uid, agents_gid, 0o770)?;
    }

    if agent_trace_dir.symlink_metadata().is_err() {
        fs::create_dir(&agent_trace_dir)?;
    }
    require_real_dir(&agent_trace_dir)?;
    chown_tree_nofollow_reject_symlinks(&agent_trace_dir, numeric_uid, agents_gid, 0o700)?;

    let jsonl = conv_dir.join(format!("{n}.jsonl"));
    let f = create_new_nofollow(&jsonl, 0o660)?;
    let mut jsonl_guard = UnlinkFileGuard::new(jsonl);
    fchown_fchmod(f.as_raw_fd(), numeric_uid, agents_gid, 0o660)?;
    f.sync_all()?;
    fsync_dir(&conv_dir)?;

    let core_bin = env::var("LAB_CORE")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_CORE_BIN.to_owned());
    let resolv_path = env::var("LAB_RESOLV")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_RESOLV_CONF.to_owned());

    let args = build_agent_systemd_args(&AgentUnitParams {
        run,
        agent,
        n,
        spec: &spec,
        identity,
        numeric_uid,
        core_bin: &core_bin,
        resolv_path: &resolv_path,
        board_turn,
    });
    // Disarm BEFORE invoking `systemd-run`: once systemd is asked to start the unit, a crash or
    // timeout cannot tell whether the agent ran, so `{n}-prompt.txt` must remain durable on disk.
    prompt_guard.disarm();
    jsonl_guard.disarm();
    exec_checked("systemd-run", &args)
}

fn cmd_ask(run: &str, agent: &str, n_str: &str) -> io::Result<()> {
    let n = parse_request_index(n_str).ok_or_else(|| io_error("not a request"))?;
    require_run_exists(run)?;
    computer::wait_while_starting(run)?;
    launch_agent_request(run, agent, n, None)
}

fn cmd_discard(run: &str) -> io::Result<()> {
    require_run_exists(run)?;
    // Or a plan could start it between its stop and the marker, after which nobody looks at it.
    let _lock = computer::acquire_lab_lock()?;
    let run_dir = Path::new(LAB_STATE_ROOT).join("runs").join(run);
    let mut manifest_bytes = Vec::new();
    open_regular_nofollow(&run_dir.join("manifest.json"))?.read_to_end(&mut manifest_bytes)?;
    let manifest: Value = serde_json::from_slice(&manifest_bytes)?;
    if manifest["definition"].get("board").is_some() {
        let group16 = computer::board_member_binding(&manifest["definition"])
            .map(|(g16, _, _)| g16)
            .unwrap_or_else(|| "<group16>".to_owned());
        return Err(io_error(format!(
            "{run} is a board member; use `lab discard-board {group16}` instead"
        )));
    }
    stop_run(run, None)?;
    let marker = run_dir.join("discarded");
    let f = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(&marker)?;
    f.sync_all()?;
    fsync_dir(&run_dir)
}

// Resolve the route from the persisted, digest-checked plan, never from a
// sender supplied on stdin. An attempt number alone is only plan-local.
fn chat_board(plan: &str, group: &str) -> io::Result<(usize, BoardPlanSpec)> {
    require_plan_exists(plan)?;
    let digest = decode_hex_32(group).ok_or_else(|| io_error("expected full board group"))?;
    let file = open_regular_nofollow(&Path::new(LAB_STATE_ROOT).join(format!("plans/{plan}.json")))?;
    let index = PlanIndex::from_plan_value(&serde_json::from_reader(file)?, &CostModel::default())?;
    if index.plan_id != plan {
        return Err(invalid_data_error("plan id mismatch"));
    }
    index.node_kinds.into_iter().enumerate().find_map(|(node, kind)| match kind {
        NodeKind::Board(b) if b.group == digest && b.human.is_some() => Some((node, b)),
        _ => None,
    }).ok_or_else(|| io_error("no such human board in plan"))
}

// Called with the lifecycle lock held. Inspect authenticates Open and the
// root-owned run owners only; the operator reopens, repairs and syncs under
// LOCK_EX before making any delivery or admission decision.
fn check_chat_owner(
    runs: &BTreeMap<String, String>, owner: &PlanOwner, insp: &Value,
) -> io::Result<()> {
    if insp["attempt"].as_u64() != Some(owner.attempt)
        || !crate::run_plan::owned_member_runs(&Path::new(LAB_STATE_ROOT).join("runs"), runs, owner)?
    {
        return Err(io_error("board route changed"));
    }
    Ok(())
}

pub(crate) fn board_say(
    plan: &str, group: &str, attempt: &str, channel: &str, key: &str, body: &[u8],
) -> io::Result<Value> {
    use lab_primitives::schema::RequestState;
    let (node, board) = chat_board(plan, group)?;
    let attempt_n = attempt.parse().map_err(|_| io_error("bad attempt"))?;
    let owner = PlanOwner { plan_id: plan.into(), node, attempt: attempt_n };
    let root = Path::new(LAB_STATE_ROOT);
    let dir = root.join("boards").join(&board.group16);
    let _group = computer::board_lifecycle_lock(&board.group16)?;
    let fence = open_regular_nofollow(&root.join(format!("plans/{plan}.json")))?;
    flock_blocking(fence.as_raw_fd(), libc::LOCK_SH)?;
    let path = path_to_str(&dir)?;
    let insp = exec_board_op(&["inspect", path], None)?;
    let runs = crate::run_plan::extract_bound_member_runs(&insp, &board)?;
    // Manual stop/restart uses run locks, not the group lock. Never wait on
    // a teardown: a contended run permits receipt lookup only.
    let guards = runs.values().map(|r| computer::try_acquire_run_lock(r))
        .collect::<io::Result<Vec<_>>>()?;
    check_chat_owner(&runs, &owner, &insp)?;
    let healthy = || -> io::Result<bool> {
        if guards.iter().any(Option::is_none) || insp["closed"] == true
            || !root.join(format!("plans/{plan}.on")).try_exists()?
            || dir.join("draining-failure").try_exists()?
        {
            return Ok(false);
        }
        let units = computer::list_active_systemd_units()?;
        for (name, run) in &runs {
            let c = computer::inspect_run_with_units(run, &units)?;
            if !c.active || !has_runtime_dir(run) || computer_id(&c.definition) != board.members[name]
                || !c.models_verified() || c.agents.values().flatten().any(|s|
                    matches!(s, RequestState::Unknown | RequestState::Failed(_)))
            {
                return Ok(false);
            }
        }
        Ok(true)
    };
    // Even on health-probe failure allow receipt lookup, never a fresh Post.
    let gate = if healthy().unwrap_or(false) { "live" } else { "blocked" };
    exec_board_op(&["human", path, attempt, group, board.human.as_deref().unwrap(),
        "say", channel, key, gate], Some(body))
}

// Operator observations, not board messages. No calls, wakes or inbox cursor
// changes. Sample only the verified attempt's VM slots; never relay a command,
// its output, or any other member's inbox. The journal remains authoritative.
#[derive(Default)]
struct ChatActivity {
    turns: BTreeMap<String, (u64, &'static str)>,
    traces: BTreeMap<(String, String), (PathBuf, u64)>,
}

impl ChatActivity {
    fn update(&mut self, out: &mut impl Write, board: &BoardPlanSpec,
              runs: &BTreeMap<String, String>, insp: &Value) -> io::Result<()> {
        for m in board.vm_members() {
            let name = &m.name;
            let s = &insp["members"][name];
            let active = s["active_turn"].as_u64().ok_or_else(|| invalid_data_error("no active turn"))?;
            let n = s["granted_turn"].as_u64().ok_or_else(|| invalid_data_error("no turn count"))?;
            let ready = insp["ready_members"].as_array().is_some_and(|v| v.iter().any(|p| p == name));
            let (turn, state) = if active != 0 {
                (active, if s["issued_mask"] == 0 { "starting" } else { "running" })
            } else if s["retired"] == true || m.agents.iter().all(|a| n >= a.max_requests) {
                (n, "done")
            } else if ready {
                (n + 1, "ready")
            } else {
                (n, "idle")
            };
            if self.turns.insert(name.clone(), (turn, state)) == Some((turn, state)) {
                continue;
            }
            writeln!(out, "{}", json!({"activity":name,"turn":turn,"state":state}))?;
            let dir = Path::new(LAB_STATE_ROOT).join("runs").join(&runs[name]).join("trace");
            for slot in &m.agents {
                let key = (name.clone(), slot.name.clone());
                if state == "running" && turn <= slot.max_requests {
                    let path = dir.join(&slot.name).join(format!("{}.jsonl", slot.name));
                    self.traces.entry(key).or_insert((path, 0));
                } else if state == "done" || turn > slot.max_requests {
                    // The same journal spans turns. Keep its cursor through
                    // idle/ready/starting or the last event will replay.
                    self.traces.remove(&key);
                }
            }
        }
        Ok(())
    }

    fn sample(&mut self, out: &mut impl Write) -> io::Result<()> {
        for ((member, agent), (path, seen)) in &mut self.traces {
            let Ok(meta) = path.symlink_metadata() else { continue };
            if !meta.is_file() || meta.len() == *seen { continue; }
            *seen = meta.len();
            let Some((key, event)) = last_command(path, *seen) else { continue };
            writeln!(out, "{}", json!({"activity":member,"agent":agent,"command":key,"state":event}))?;
        }
        out.flush()
    }
}

// One bounded observation per changed file. A large, torn or unavailable
// record simply produces no update; never recover/truncate a writer's journal.
fn last_command(path: &Path, end: u64) -> Option<(u64, &'static str)> {
    let mut file = open_regular_nofollow(path).ok()?;
    let start = end.saturating_sub(65_536);
    file.seek(SeekFrom::Start(start)).ok()?;
    let mut bytes = vec![0; (end - start) as usize];
    file.read_exact(&mut bytes).ok()?;
    let data = bytes.strip_suffix(b"\n")?;
    let line = match data.iter().rposition(|&b| b == b'\n') {
        Some(i) => &data[i+1..],
        None if start == 0 => data,
        None => return None,
    };
    let record: Value = serde_json::from_slice(line).ok()?;
    let event = match record["event"].as_str()? {
        "invoke" => "invoke", "reply" => "reply", "unknown" => "unknown", _ => return None,
    };
    Some((record["key"].as_u64()?, event))
}

fn cmd_board_follow(plan: &str, group: &str, args: &[&str]) -> io::Result<()> {
    use crate::board_host::wal_stamp;
    let json = args.last() == Some(&"--json");
    let args = if json { &args[..args.len()-1] } else { args };
    let (attempt, cursor) = match args {
        [] => ("current", "0"),
        [a] => (*a, "0"),
        [a, c] => (*a, *c),
        _ => return Err(io_error(USAGE)),
    };
    let mut pinned = match attempt {
        "current" => None,
        a => Some(a.parse::<u64>().map_err(|_| io_error("bad attempt"))?),
    };
    let mut after: u64 = cursor.parse().map_err(|_| io_error("bad cursor"))?;
    let (node, board) = chat_board(plan, group)?;
    let member = board.human.as_deref().unwrap();
    let root = Path::new(LAB_STATE_ROOT);
    let dir = root.join("boards").join(&board.group16);
    let wal = dir.join("board.wal");
    let mut stamp = None;
    let mut attached = false;
    let mut activity = ChatActivity::default();
    let mut out = io::stdout().lock();
    loop {
        // No lock across sleep, terminal writes or SSH backpressure. The stamp
        // is sampled BEFORE the fold, so concurrent appends force another pass.
        if stamp.is_some() && stamp == Some(wal_stamp(&wal.symlink_metadata()?)) {
            if json { activity.sample(&mut out)?; }
            thread::sleep(Duration::from_millis(200));
            continue;
        }
        let lock = computer::board_lifecycle_lock(&board.group16)?;
        let Some(insp) = crate::run_plan::try_inspect_board_if_opened(&dir)? else {
            drop(lock);
            if attached || !root.join(format!("plans/{plan}.on")).try_exists()? {
                return Err(io_error("board not open"));
            }
            thread::sleep(Duration::from_millis(200));
            continue;
        };
        let attempt = *pinned.get_or_insert(insp["attempt"].as_u64().ok_or_else(|| io_error("no attempt"))?);
        let owner = PlanOwner { plan_id: plan.into(), node, attempt };
        let runs = crate::run_plan::extract_bound_member_runs(&insp, &board)?;
        check_chat_owner(&runs, &owner, &insp)?;
        stamp = Some(wal_stamp(&wal.symlink_metadata()?));
        let feed = exec_board_op(&["human", path_to_str(&dir)?, &attempt.to_string(), group,
            member, "feed", &after.to_string()], None)?;
        drop(lock);
        if !attached {
            if json {
                writeln!(out, "{}", json!({"attempt":attempt,"member":member,"activity":true}))?;
            } else {
                writeln!(out, "attached as {member} (attempt {attempt})")?;
            }
            attached = true;
            out.flush()?;
        }
        if json && feed["reason"].is_null() {
            activity.update(&mut out, &board, &runs, &insp)?;
            activity.sample(&mut out)?;
        }
        for msg in feed["messages"].as_array().ok_or_else(|| io_error("missing inbox"))? {
            let from = msg["from"].as_str().ok_or_else(|| io_error("missing sender"))?;
            let body = msg["hex"].as_str().and_then(lab_primitives::board::decode_hex_bytes)
                .ok_or_else(|| io_error("missing message body"))?;
            let escaped = String::from_utf8_lossy(&body).escape_debug().to_string();
            after += 1;
            if json {
                writeln!(out, "{}", json!({"i":after,"from":from,"channel":msg["channel"],"text":escaped}))?;
            } else {
                writeln!(out, "[{from}] {escaped}")?;
            }
        }
        if feed["more"] == true {
            out.flush()?;
            stamp = None; // serve the next committed page even if the board is closed
            continue;
        }
        if let Some(reason) = feed["reason"].as_str() {
            let root = feed["root"].as_str().ok_or_else(|| io_error("missing closed root"))?;
            if json {
                writeln!(out, "{}", json!({"reason":reason,"root":root}))?;
            } else {
                writeln!(out, "closed: {reason} root={root}")?;
            }
            return out.flush();
        }
        out.flush()?;
    }
}

/// Verifies a board directory (`board.wal` + CAS `objects/`, optionally pinning `--root <64-hex>`)
/// and prints the verification JSON summary.
pub fn cmd_board_verify(group16: &str, root_opt: Option<&str>) -> io::Result<()> {
    if !is_valid_hex16(group16) {
        return Err(io_error(format!("not a board: {group16}")));
    }
    if let Some(root) = root_opt {
        if decode_hex_32(root).is_none() {
            return Err(io_error(format!("invalid --root digest: {root}")));
        }
    }
    let board_dir = Path::new(LAB_STATE_ROOT).join("boards").join(group16);
    require_real_dir(&board_dir)?;
    let dir_str = path_to_str(&board_dir)?;
    let summary = match root_opt {
        Some(root) => exec_board_op(&["verify", dir_str, "--root", root], None)?,
        None => exec_board_op(&["verify", dir_str], None)?,
    };
    println!("{summary}");
    if summary["ok"] != Value::Bool(true) {
        return Err(io_error(format!("board {group16} verification failed")));
    }
    Ok(())
}

/// Accept only names created by the board driver and discard-board.
fn archive_group(name: &str) -> Option<&str> {
    if is_valid_hex16(name) {
        return Some(name);
    }
    let (group, suffix) = name.strip_prefix(".discarded-")?.split_once('-')?;
    let mut parts = suffix.split('-');
    let number = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    (is_valid_hex16(group) && number(parts.next()?) && parts.next().is_none_or(number)
        && parts.next().is_none()).then_some(group)
}

/// Prints `<directory> <root|-> <off|on>`, including discarded closed histories.
pub fn cmd_board_changes() -> io::Result<()> {
    let boards_dir = Path::new(LAB_STATE_ROOT).join("boards");
    let entries = match fs::read_dir(&boards_dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    let mut boards = Vec::new();
    for entry in entries {
        let entry = match entry {
            Ok(e) => e,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        let fname = entry.file_name();
        let Some(name) = fname.to_str() else { continue };
        if archive_group(name).is_none() {
            continue;
        }
        let is_dir = match entry.file_type() {
            Ok(ft) => ft.is_dir(),
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        if is_dir {
            boards.push((name.to_owned(), entry.path()));
        }
    }
    boards.sort_by(|a, b| a.0.cmp(&b.0));

    for (name, board_dir) in boards {
        let dir = path_to_str(&board_dir)?;
        let snapshot = exec_board_op(&["inspect", dir], None).ok();
        let root = snapshot.as_ref().filter(|v| {
            v["status"] == "closed" && v["members"].as_object().is_some_and(|members| {
                members.values().all(|mv| mv["host"] == true || mv["run"].as_str().is_some_and(|r| !has_runtime_dir(r)))
            })
        }).and_then(|v| v["root"].as_str());
        match root {
            Some(hash) => println!("{name} {hash} off"),
            None => println!("{name} - on"),
        }
    }
    Ok(())
}

/// Pin the directory through tar, and check the caller's enumerated root under the
/// same lock. Recreating a group cannot substitute a different board for that root.
fn cmd_board_archive(name: &str, root: Option<&str>) -> io::Result<()> {
    let group = archive_group(name).ok_or_else(|| io_error("invalid board archive name"))?;
    let _group = computer::board_lifecycle_lock(group)?;
    let board_dir = Path::new(LAB_STATE_ROOT).join("boards").join(name);
    let dir = OpenOptions::new().read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW).open(&board_dir)?;
    let path = path_to_str(&board_dir)?;
    let insp = exec_board_op(&["inspect", path], None)?;
    if insp["status"] != "closed" || insp["root"].as_str().is_none()
        || root.is_some_and(|r| insp["root"] != r)
    {
        return Err(io_error(format!("board {name} is not cleanly closed at the requested root")));
    }
    crate::board_host::sync_board(path, &insp)?;
    let expected = insp["root"].as_str().unwrap();
    let verified = exec_board_op(&["verify", path, "--root", expected], None)?;
    if verified["ok"] != true || verified["root"] != expected {
        return Err(io_error("board archive verification failed"));
    }
    let mut tar = Command::new("tar");
    // SAFETY: fchdir is async-signal-safe. The captured descriptor is live until exec.
    unsafe {
        tar.pre_exec(move || {
            if libc::fchdir(dir.as_raw_fd()) != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let status = tar.args(["--zstd", "-cf", "-", "."]).stdout(Stdio::inherit()).status()?;
    if !status.success() {
        return Err(io_error("tar board archive failed"));
    }
    Ok(())
}

/// Discards a board and all its member runs under `/srv/lab/.lock`, refusing with `ResourceBusy`
/// if any member run is currently active for a plan or being sealed, stopping and marking every
/// matching member run `discarded`, and atomically renaming `/srv/lab/boards/<group16>` to
/// `.discarded-<group16>-<unix_ms>` with `fsync_dir`.
pub fn cmd_discard_board(group16: &str) -> io::Result<()> {
    if !is_valid_hex16(group16) {
        return Err(io_error(format!("not a board: {group16}")));
    }
    let _group = computer::board_lifecycle_lock(group16)?;
    let _lock = computer::acquire_lab_lock()?;
    let boards_dir = Path::new(LAB_STATE_ROOT).join("boards");
    let board_dir = boards_dir.join(group16);
    let board_dir_exists = match fs::symlink_metadata(&board_dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return Err(invalid_data_error(format!(
                    "expected real board directory: {}",
                    board_dir.display()
                )));
            }
            true
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => false,
        Err(e) => return Err(e),
    };

    let mut full_group_hex: Option<String> = None;
    let mut member_runs = std::collections::BTreeSet::new();
    if board_dir_exists && board_dir.join("board.wal").exists() {
        if let Ok(insp) = exec_board_op(&["inspect", path_to_str(&board_dir)?], None) {
            if let Some(g) = insp["group"].as_str().filter(|g| decode_hex_32(g).is_some()) {
                full_group_hex = Some(g.to_owned());
            }
            if let Some(members) = insp["members"].as_object() {
                for mv in members.values() {
                    if let Some(r) = mv["run"].as_str().filter(|r| is_valid_run_name(r)) {
                        let r_dir = Path::new(LAB_STATE_ROOT).join("runs").join(r);
                        if r_dir.is_dir() && !r_dir.join("discarded").exists() {
                            member_runs.insert(r.to_owned());
                        }
                    }
                }
            }
        }
    }

    let runs_dir = Path::new(LAB_STATE_ROOT).join("runs");
    if let Ok(entries) = fs::read_dir(&runs_dir) {
        for entry in entries {
            let entry = entry?;
            let fname = entry.file_name();
            let Some(name) = fname.to_str() else { continue };
            if !is_valid_run_name(name) {
                continue;
            }
            let r_dir = entry.path();
            if r_dir.join("discarded").exists() {
                continue;
            }
            let Ok(mut mf) = open_regular_nofollow(&r_dir.join("manifest.json")) else {
                continue;
            };
            let mut bytes = Vec::new();
            if mf.read_to_end(&mut bytes).is_err() {
                continue;
            }
            let Ok(manifest) = serde_json::from_slice::<Value>(&bytes) else {
                continue;
            };
            if let Some((g16, ghex, _)) = computer::board_member_binding(&manifest["definition"]) {
                let matches = g16 == group16
                    && full_group_hex
                        .as_deref()
                        .is_none_or(|want| want == ghex.as_str());
                if matches {
                    member_runs.insert(name.to_owned());
                }
            }
        }
    }

    if !board_dir_exists && member_runs.is_empty() {
        return Err(io_error(format!("no board {group16}")));
    }

    // Refuse with ResourceBusy BEFORE mutating anything if any member is active for a plan
    // or currently locked by stop/seal.
    let mut guards = Vec::new();
    for run in &member_runs {
        let r_dir = runs_dir.join(run);
        if has_runtime_dir(run) {
            if let Some(owner) = PlanOwner::read(&r_dir)? {
                return Err(io::Error::new(
                    io::ErrorKind::ResourceBusy,
                    format!(
                        "board {group16} ({run}) is active for plan {}",
                        owner.plan_id
                    ),
                ));
            }
        }
        guards.push(computer::try_acquire_run_lock(run)?.ok_or_else(|| {
            io::Error::new(io::ErrorKind::ResourceBusy,
                format!("board {group16} ({run}) is being stopped or sealed"))
        })?);
    }

    for run in &member_runs {
        if has_runtime_dir(run) {
            stop_locked(run)?;
        }
        let r_dir = runs_dir.join(run);
        let marker = r_dir.join("discarded");
        let f = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(&marker)?;
        f.sync_all()?;
        fsync_dir(&r_dir)?;
    }

    if board_dir_exists {
        let ts = unix_timestamp_ms();
        let mut target = boards_dir.join(format!(".discarded-{group16}-{ts}"));
        if target.symlink_metadata().is_ok() {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            target = boards_dir.join(format!(".discarded-{group16}-{ts}-{seq}"));
        }
        fs::rename(&board_dir, &target)?;
        fsync_dir(&boards_dir)?;
    }
    Ok(())
}

/// Copies a run, held still if it is on. Caller holds the lab lock, so it can't be started meanwhile,
/// but it may still be booting: then its disk is in use before its guest can hold it.
fn copy_run(run: &str, to: &str) -> io::Result<()> {
    computer::wait_while_starting(run)?;
    copy_quiesced_run(
        &format!("{LAB_RUNTIME_ROOT}/{run}/vsock"),
        &format!("{LAB_STATE_ROOT}/runs/{run}"),
        to,
    )
}

fn cmd_snapshot(run: &str) -> io::Result<()> {
    require_run_exists(run)?;
    let _lock = computer::acquire_lab_lock()?;
    let snaps_dir = Path::new(LAB_STATE_ROOT).join("snapshots");
    let mut n: u64 = 1;
    let snap_name = loop {
        let candidate = format!("{run}-{n}");
        if !snaps_dir.join(&candidate).exists() {
            break candidate;
        }
        n = n
            .checked_add(1)
            .ok_or_else(|| io_error("too many snapshots"))?;
    };
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = snaps_dir.join(format!(".{snap_name}.tmp.{}.{seq}", std::process::id()));
    let mut guard = RemoveDirGuard::new(tmp_dir.clone());

    copy_run(run, path_to_str(&tmp_dir)?)?;
    fsync_dir(&tmp_dir)?;
    fs::rename(&tmp_dir, snaps_dir.join(&snap_name))?;
    guard.disarm();
    fsync_dir(&snaps_dir)?;
    println!("{snap_name}");
    Ok(())
}

fn meta_mtime_secs(meta: &fs::Metadata) -> u64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs())
}

fn newest_mtime_secs(dir: &Path) -> io::Result<u64> {
    let mut max_secs = 0u64;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let entries = match fs::read_dir(&cur) {
            Ok(entries) => entries,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        for entry in entries {
            let entry = match entry {
                Ok(entry) => entry,
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => return Err(e),
            };
            let path = entry.path();
            let meta = match fs::symlink_metadata(&path) {
                Ok(meta) => meta,
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => return Err(e),
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                stack.push(path);
            } else if meta.is_file() {
                max_secs = max_secs.max(meta_mtime_secs(&meta));
            }
        }
    }
    Ok(max_secs)
}

/// Computes the newest file mtime (in seconds since `UNIX_EPOCH`) for a run directory.
///
/// For an off run with a regular `evidence.sha256` seal (written only after the computer is
/// stopped and all evidence files are final), short-circuits deep traversal of `conversations/`,
/// `trace/`, and `jobs/` unless a top-level subdirectory's mtime is strictly newer than the seal,
/// keeping `lab changes` `O(runs)` across thousands of historical runs while preserving exact
/// timestamps for active, unsealed, discarded, or post-seal modified runs.
fn run_change_mtime_secs(dir: &Path, is_active: bool, has_runtime_dir: bool) -> io::Result<u64> {
    if !is_active && !has_runtime_dir {
        if let Ok(seal_meta) = fs::symlink_metadata(dir.join(evidence::SEAL)) {
            if seal_meta.is_file() {
                if let Ok(seal_time) = seal_meta.modified() {
                    let mut max_secs = meta_mtime_secs(&seal_meta);
                    let entries = match fs::read_dir(dir) {
                        Ok(entries) => entries,
                        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(max_secs),
                        Err(e) => return Err(e),
                    };
                    for entry in entries {
                        let entry = match entry {
                            Ok(entry) => entry,
                            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                            Err(e) => return Err(e),
                        };
                        let path = entry.path();
                        let meta = match fs::symlink_metadata(&path) {
                            Ok(meta) => meta,
                            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                                if entry.file_name() == evidence::SEAL {
                                    return newest_mtime_secs(dir);
                                }
                                continue;
                            }
                            Err(e) => return Err(e),
                        };
                        if meta.file_type().is_symlink() {
                            continue;
                        }
                        if meta.is_file() {
                            max_secs = max_secs.max(meta_mtime_secs(&meta));
                        } else if meta.is_dir() {
                            let dir_newer = meta.modified().map_or(true, |t| t > seal_time);
                            if dir_newer {
                                max_secs = max_secs.max(newest_mtime_secs(&path)?);
                            }
                        }
                    }
                    return Ok(max_secs);
                }
            }
        }
    }
    newest_mtime_secs(dir)
}

fn collect_changes_in(
    runs_dir: &Path,
    runtime_root: &Path,
    active_units: &std::collections::BTreeSet<String>,
) -> io::Result<Vec<(String, u64, bool)>> {
    let mut runtime_runs = std::collections::BTreeSet::new();
    match fs::read_dir(runtime_root) {
        Ok(entries) => {
            for entry in entries {
                let entry = match entry {
                    Ok(entry) => entry,
                    Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                    Err(e) => return Err(e),
                };
                if let Some(name) = entry.file_name().to_str() {
                    if is_valid_run_name(name) {
                        runtime_runs.insert(name.to_owned());
                    }
                }
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }

    let mut runs = Vec::new();
    for entry in fs::read_dir(runs_dir)? {
        let entry = match entry {
            Ok(entry) => entry,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        let fname = entry.file_name();
        if let Some(name) = fname.to_str() {
            if is_valid_run_name(name) {
                let is_dir = match entry.file_type() {
                    Ok(ft) => ft.is_dir(),
                    Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                    Err(e) => return Err(e),
                };
                if is_dir {
                    runs.push((name.to_owned(), entry.path()));
                }
            }
        }
    }
    runs.sort_by(|a, b| a.0.cmp(&b.0));

    let mut out = Vec::with_capacity(runs.len());
    for (run, path) in runs {
        let computer_active = active_units.contains(&format!("computer@{run}"));
        let agent_prefix = format!("agent-{run}-");
        let agent_active = active_units
            .range(agent_prefix.clone()..)
            .next()
            .is_some_and(|u| u.starts_with(&agent_prefix));
        let is_on = computer_active || agent_active;
        let has_rt = runtime_runs.contains(&run);
        let mtime = run_change_mtime_secs(&path, is_on, has_rt)?;
        out.push((run, mtime, is_on));
    }
    Ok(out)
}

fn cmd_changes() -> io::Result<()> {
    let runs_dir = Path::new(LAB_STATE_ROOT).join("runs");
    let active_units = computer::list_active_systemd_units()?;
    for (run, mtime, is_active) in
        collect_changes_in(&runs_dir, Path::new(LAB_RUNTIME_ROOT), &active_units)?
    {
        let state = if is_active { "on" } else { "off" };
        println!("{run} {mtime} {state}");
    }
    Ok(())
}

fn cmd_archive(run: &str) -> io::Result<()> {
    require_run_exists(run)?;
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = Path::new(LAB_STATE_ROOT)
        .join("snapshots")
        .join(format!(".{run}.archive.{}.{seq}", std::process::id()));
    let _guard = RemoveDirGuard::new(tmp.clone());
    let to = path_to_str(&tmp)?;
    {
        let _lock = computer::acquire_lab_lock()?;
        copy_run(run, to)?;
        if !tmp.join(evidence::SEAL).exists() {
            evidence::preserve_job_requests(
                &Path::new(LAB_STATE_ROOT).join("jobs").join(run),
                &tmp,
            )?;
        }
    }
    evidence::is_as_sealed(&tmp)?;
    let status = Command::new("tar")
        .args(["-C", to, "--sparse", "--zstd", "-cf", "-", "."])
        .stdout(Stdio::inherit())
        .status()?;
    if !status.success() {
        return Err(io_error("tar archive failed"));
    }
    Ok(())
}

fn cmd_login(cli: &str) -> io::Result<()> {
    let (prog, cmd_args): (&str, &[&str]) = match cli {
        "claude" => ("claude", &["auth", "login"]),
        "codex" => ("codex", &["login", "--device-auth"]),
        "agy" => ("agy", &[]),
        _ => return Err(io_error("claude, codex or agy")),
    };
    let identity = cli_identity(cli)?;
    let uid = lookup_uid(identity.user)?;
    let gid = lookup_gid("agents")?;
    let term = env::var("TERM").unwrap_or_else(|_| "xterm".to_owned());
    let mut cmd = Command::new(format!("/run/current-system/sw/bin/{prog}"));
    cmd.args(cmd_args)
        .current_dir(identity.home)
        .env_clear()
        .env("HOME", identity.home)
        .env("TERM", term)
        .env("PATH", "/run/current-system/sw/bin");
    // SAFETY: setgroups, setgid, and setuid are async-signal-safe POSIX calls.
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
    let status = cmd.status()?;
    if status.success() {
        Ok(())
    } else {
        Err(io_error(format!("login {cli} failed")))
    }
}

/// Scans `jobs_dir` for pending `(run, job_id)` pairs lacking a `.reply`.
pub fn list_pending_jobs(jobs_dir: &Path) -> io::Result<Vec<(String, String)>> {
    let mut found = Vec::new();
    let entries = match fs::read_dir(jobs_dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(found),
        Err(e) => return Err(e),
    };
    for run_entry in entries {
        let run_entry = run_entry?;
        let fname = run_entry.file_name();
        let Some(run) = fname.to_str() else { continue };
        if !is_valid_run_name(run) || !run_entry.path().is_dir() {
            continue;
        }
        for job_entry in fs::read_dir(run_entry.path())? {
            let job_entry = job_entry?;
            let jname = job_entry.file_name();
            let Some(id) = jname.to_str().and_then(|s| s.strip_suffix(".request")) else {
                continue;
            };
            if !is_valid_hex16(id) {
                continue;
            }
            if !run_entry.path().join(format!("{id}.reply")).exists() {
                found.push((run.to_owned(), id.to_owned()));
            }
        }
    }
    found.sort();
    Ok(found)
}

/// Polls `jobs_dir` for pending jobs using adaptive backoff (`5 -> 10 -> 20 -> 40 -> 80 -> 100 ms`),
/// strictly preserving the wall-clock `timeout` deadline when `wait` is true.
pub fn wait_for_pending_jobs(
    jobs_dir: &Path,
    wait: bool,
    timeout: Duration,
) -> io::Result<Vec<(String, String)>> {
    let began = Instant::now();
    let mut poll = PollBackoff::standard();
    loop {
        let pending = list_pending_jobs(jobs_dir)?;
        if !pending.is_empty() || !wait {
            return Ok(pending);
        }
        let remaining = timeout.saturating_sub(began.elapsed());
        if remaining.is_zero() {
            return Ok(Vec::new());
        }
        thread::sleep(poll.next_delay().min(remaining));
    }
}

fn cmd_job_list(wait: bool) -> io::Result<()> {
    let jobs_dir = Path::new(LAB_STATE_ROOT).join("jobs");
    let pending = wait_for_pending_jobs(&jobs_dir, wait, JOB_WAIT_TIMEOUT)?;
    if !pending.is_empty() {
        let mut out = io::stdout().lock();
        for (run, id) in pending {
            writeln!(out, "{run} {id}")?;
        }
    }
    Ok(())
}

/// Reads a validated job request into `out` via pinned dirfd `openat(..., O_NOFOLLOW | O_NONBLOCK)`.
pub fn read_job_request_from(
    jobs_dir: &Path,
    run: &str,
    job: &str,
    mut out: impl Write,
) -> io::Result<()> {
    if !is_valid_run_name(run) {
        return Err(io_error(format!("no run {run}")));
    }
    validate_job_id(job)?;
    let run_jobs_dir = jobs_dir.join(run);
    let dir_file = open_dir_nofollow(&run_jobs_dir)?;
    let req_c =
        CString::new(format!("{job}.request")).map_err(|_| io_error("job name contains NUL"))?;
    // SAFETY: `dir_file` is a valid pinned directory fd; O_NOFOLLOW rejects symlinks, O_NONBLOCK avoids FIFO stalls.
    let req_raw = unsafe {
        libc::openat(
            dir_file.as_raw_fd(),
            req_c.as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
        )
    };
    if req_raw < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `req_raw >= 0` is a freshly opened valid fd owned exclusively by `f`.
    let mut f = unsafe { File::from_raw_fd(req_raw) };
    if !f.metadata()?.is_file() {
        return Err(invalid_data_error(format!(
            "expected regular job request file: {run}/{job}.request"
        )));
    }
    // Clear O_NONBLOCK now that `f` is confirmed to be a regular file.
    // SAFETY: valid open file descriptor owned exclusively by `f`.
    unsafe {
        let flags = libc::fcntl(f.as_raw_fd(), libc::F_GETFL);
        if flags >= 0 {
            let _ = libc::fcntl(f.as_raw_fd(), libc::F_SETFL, flags & !libc::O_NONBLOCK);
        }
    }
    io::copy(&mut f, &mut out)?;
    out.flush()
}

fn cmd_job_get(run: &str, job: &str) -> io::Result<()> {
    require_run_exists(run)?;
    validate_job_id(job)?;
    read_job_request_from(
        &Path::new(LAB_STATE_ROOT).join("jobs"),
        run,
        job,
        io::stdout().lock(),
    )
}

/// Streams a job reply into a pinned-dirfd `O_CREAT|O_EXCL|O_NOFOLLOW` temp file, validates the
/// complete bounded frame with zero trailing bytes, enforces exact `WorkerEpoch` fencing under
/// `LOCK_SH`, `fchown`/`fchmod`s the open descriptor, and commits with no-replace `linkat` +
/// `unlinkat` + `fsync(dir_fd)`.
pub fn write_job_reply_to(
    jobs_dir: &Path,
    run: &str,
    job: &str,
    input: impl Read,
    chown_agents: bool,
) -> io::Result<()> {
    if !is_valid_run_name(run) {
        return Err(io_error(format!("no run {run}")));
    }
    validate_job_id(job)?;
    let run_jobs_dir = jobs_dir.join(run);
    let dir_file = open_dir_nofollow(&run_jobs_dir)?;
    let dir_fd = dir_file.as_raw_fd();

    let req_c =
        CString::new(format!("{job}.request")).map_err(|_| io_error("job name contains NUL"))?;
    // SAFETY: zeroed stat filled by `fstatat` anchored to pinned `dir_fd`.
    let mut req_st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe {
        libc::fstatat(
            dir_fd,
            req_c.as_ptr(),
            &mut req_st,
            libc::AT_SYMLINK_NOFOLLOW,
        )
    } != 0
    {
        return Err(io_error("no such job"));
    }
    if (req_st.st_mode & libc::S_IFMT) != libc::S_IFREG {
        return Err(io_error("no such job"));
    }

    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_c = CString::new(format!(".{job}.reply.tmp.{}.{seq}", std::process::id()))
        .map_err(|_| io_error("temp reply name contains NUL"))?;
    let reply_c =
        CString::new(format!("{job}.reply")).map_err(|_| io_error("reply name contains NUL"))?;

    // SAFETY: `dir_fd` is a pinned directory fd; O_CREAT|O_EXCL|O_NOFOLLOW creates a private staging file safely.
    let tmp_raw = unsafe {
        libc::openat(
            dir_fd,
            tmp_c.as_ptr(),
            libc::O_RDWR | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            0o600 as libc::c_uint,
        )
    };
    if tmp_raw < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `tmp_raw >= 0` is a freshly opened valid fd owned exclusively by `tmp`.
    let mut tmp = unsafe { File::from_raw_fd(tmp_raw) };
    let mut guard = UnlinkAtGuard::new(dir_fd, tmp_c.clone())?;

    let written = io::copy(&mut input.take(MAX_JOB_PUT_BYTES + 1), &mut tmp)?;
    if written > MAX_JOB_PUT_BYTES {
        return Err(io_error(format!(
            "job reply exceeds {MAX_JOB_PUT_BYTES} byte limit"
        )));
    }

    tmp.seek(SeekFrom::Start(0))?;
    let (head, _body) =
        read_frame_bounded_exact(&mut tmp, MAX_JOB_RESULT_BYTES).map_err(|e| {
            if e.kind() == io::ErrorKind::InvalidData && e.to_string().contains("trailing bytes") {
                invalid_data_error("trailing bytes after job reply frame")
            } else {
                e
            }
        })?;
    if tmp.stream_position()? != tmp.metadata()?.len() {
        return Err(invalid_data_error("trailing bytes after job reply frame"));
    }

    let worker_id = head["worker_id"]
        .as_str()
        .filter(|s| is_valid_worker_id(s))
        .ok_or_else(|| invalid_data_error("job reply missing valid worker_id"))?;
    let worker_epoch = head["worker_epoch"]
        .as_u64()
        .filter(|&e| e >= 1)
        .ok_or_else(|| invalid_data_error("job reply missing worker_epoch >= 1"))?;

    // Hold shared flock on `.epoch-{worker_id}.lock` across the exact epoch check AND no-replace
    // linkat commit so `advance_worker_epoch_in` (`LOCK_EX`) linearizes strictly against puts.
    let lock_path = jobs_dir.join(format!(".epoch-{worker_id}.lock"));
    let lock_file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(&lock_path)?;
    flock_blocking(lock_file.as_raw_fd(), libc::LOCK_SH)?;

    let epoch_path = jobs_dir.join(format!(".epoch-{worker_id}"));
    let mut ef = match open_regular_nofollow(&epoch_path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            return Err(invalid_data_error(format!(
                "worker {worker_id} has not been fenced"
            )));
        }
        Err(e) => return Err(e),
    };
    let mut txt = String::new();
    ef.read_to_string(&mut txt)?;
    let current_epoch: u64 = txt.trim().parse().map_err(|_| {
        invalid_data_error(format!("corrupt epoch file for worker {worker_id}"))
    })?;
    if worker_epoch != current_epoch {
        return Err(invalid_data_error(format!(
            "worker_epoch {worker_epoch} != current epoch {current_epoch} for worker {worker_id}"
        )));
    }

    if chown_agents {
        let uid = lookup_uid("agents")?;
        let gid = lookup_gid("agents")?;
        fchown_fchmod(tmp.as_raw_fd(), uid, gid, 0o640)?;
    } else {
        // SAFETY: valid open file fd owned by `tmp`.
        unsafe {
            if libc::fchmod(tmp.as_raw_fd(), 0o640 as libc::mode_t) != 0 {
                return Err(io::Error::last_os_error());
            }
        }
    }
    tmp.sync_all()?;

    // No-replace publish strictly on pinned `dir_fd`: fails with `EEXIST` if `{job}.reply` already exists.
    // SAFETY: `dir_fd` is a valid pinned directory fd and `tmp_c`/`reply_c` are valid CStrings.
    if unsafe { libc::linkat(dir_fd, tmp_c.as_ptr(), dir_fd, reply_c.as_ptr(), 0) } != 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: remove staging name from pinned `dir_fd` and disarm RAII guard.
    unsafe {
        let _ = libc::unlinkat(dir_fd, tmp_c.as_ptr(), 0);
    }
    guard.disarm();
    // SAFETY: fsync pinned `dir_fd` directly so the committed reply entry is durable.
    if unsafe { libc::fsync(dir_fd) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn cmd_job_put(run: &str, job: &str) -> io::Result<()> {
    require_run_exists(run)?;
    validate_job_id(job)?;
    write_job_reply_to(
        &Path::new(LAB_STATE_ROOT).join("jobs"),
        run,
        job,
        io::stdin().lock(),
        true,
    )
}

/// Atomically increments `{jobs_dir}/.epoch-{worker_id}` under exclusive `flock`.
pub fn advance_worker_epoch_in(jobs_dir: &Path, worker_id: &str) -> io::Result<u64> {
    if !is_valid_worker_id(worker_id) {
        return Err(io_error(format!("invalid worker id: {worker_id}")));
    }
    let lock_path = jobs_dir.join(format!(".epoch-{worker_id}.lock"));
    let lock_file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(&lock_path)?;
    flock_blocking(lock_file.as_raw_fd(), libc::LOCK_EX)?;

    let epoch_path = jobs_dir.join(format!(".epoch-{worker_id}"));
    let current = match open_regular_nofollow(&epoch_path) {
        Ok(mut f) => {
            let mut s = String::new();
            f.read_to_string(&mut s)?;
            s.trim().parse::<u64>().map_err(|_| {
                invalid_data_error(format!("corrupt epoch file for worker {worker_id}"))
            })?
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => 0,
        Err(e) => return Err(e),
    };
    let next = current
        .checked_add(1)
        .ok_or_else(|| io_error("worker epoch overflow"))?;
    write_file_atomic(&epoch_path, format!("{next}\n").as_bytes())?;
    Ok(next)
}

fn cmd_job_fence(worker_id: &str) -> io::Result<()> {
    let next = advance_worker_epoch_in(&Path::new(LAB_STATE_ROOT).join("jobs"), worker_id)?;
    println!("{next}");
    Ok(())
}

fn disk_percent_for(path: &Path) -> io::Result<u64> {
    let c_path = CString::new(path_to_str(path)?).map_err(|_| io_error("path contains NUL"))?;
    // SAFETY: zeroed statvfs passed to POSIX statvfs with valid NUL-terminated path.
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(c_path.as_ptr(), &mut st) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(calc_disk_percent(
        st.f_blocks as u64,
        st.f_bfree as u64,
        st.f_bavail as u64,
    ))
}

fn cmd_machine() -> io::Result<()> {
    let load = parse_loadavg(&fs::read_to_string("/proc/loadavg")?)?;
    let free_gb = parse_meminfo_free_gb(&fs::read_to_string("/proc/meminfo")?)?;
    let disk_percent = disk_percent_for(Path::new(LAB_STATE_ROOT))?;
    let out = Command::new("systemctl")
        .args([
            "list-units",
            "--plain",
            "--no-legend",
            "--state=failed",
            "computer@*",
            "net@*",
            "queue@*",
            "trace@*",
            "board-port@*",
            "share@*",
            "plan@*",
            "make@*",
        ])
        .output()?;
    if !out.status.success() {
        return Err(io_error("systemctl list-units failed"));
    }
    let failed: Vec<String> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.split_whitespace().next().map(str::to_owned))
        .collect();
    println!(
        "{}",
        json!({
            "load": load,
            "free_gb": free_gb,
            "disk_percent": disk_percent,
            "failed": failed,
        })
    );
    Ok(())
}

fn cmd_id() -> io::Result<()> {
    let mut given = String::new();
    io::stdin()
        .take(MAX_DEFINITION_BYTES)
        .read_to_string(&mut given)?;
    let v: Value = serde_json::from_str(&given)?;
    println!("{}", computer_id(&v));
    Ok(())
}

fn cmd_net(verb: &str, run: &str) -> io::Result<()> {
    if !is_valid_run_name(run) {
        return Err(io_error(format!("no run {run}")));
    }
    let n = parse_run_number(run)?;
    let tap = format!("lab{n}");
    match verb {
        "up" => {
            let env_path = Path::new(LAB_RUNTIME_ROOT).join(run).join("machine");
            let mut env_text = String::new();
            open_regular_nofollow(&env_path)?.read_to_string(&mut env_text)?;
            let cmds = net_up_commands(n, &env_text);
            for (idx, (prog, args)) in cmds.iter().enumerate() {
                if let Err(e) = exec_checked(prog, args) {
                    if idx > 0 {
                        let _ = Command::new("ip")
                            .args(["link", "del", &tap])
                            .stderr(Stdio::null())
                            .status();
                    }
                    return Err(e);
                }
            }
            Ok(())
        }
        "down" => {
            let _ = Command::new("ip")
                .args(["link", "del", &tap])
                .stderr(Stdio::null())
                .status();
            Ok(())
        }
        _ => Err(io_error("net verb must be up or down")),
    }
}

/// Dispatches `lab` subcommands (invoked directly via `argv[0] == "lab"` or `lab-host lab ...`).
pub fn dispatch_lab_cli(args: &[String]) -> io::Result<()> {
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    match &words[..] {
        [] | ["status"] => cmd_status(),
        ["run"] => cmd_run(),
        ["resume"] => cmd_resume(),
        ["cancel", plan] => cmd_cancel(plan),
        ["plans"] => cmd_plans(),
        ["create"] => cmd_create(),
        ["start", run] => cmd_start(run),
        ["ask", run, agent, n] => cmd_ask(run, agent, n),
        ["stop", run] => stop_run(run, None),
        ["record-used", run] => {
            require_run_exists(run)?;
            record_cgroup_usage(run)
        }
        ["discard", run] => cmd_discard(run),
        ["snapshot", run] => cmd_snapshot(run),
        ["changes"] => cmd_changes(),
        ["archive", run] => cmd_archive(run),
        ["board-follow", plan, group, rest @ ..] => cmd_board_follow(plan, group, rest),
        ["board-say", plan, group, attempt, channel, key] => {
            let body = crate::board_host::read_bounded_stdin(io::stdin().lock(), rules::board::MAX_BODY_BYTES as usize)?;
            let result = board_say(plan, group, attempt, channel, key, body.as_bytes())?;
            println!("{}", if result["retry"] == true { "already recorded" } else { "recorded (available on next turn)" });
            Ok(())
        }
        ["board-verify", group16] => cmd_board_verify(group16, None),
        ["board-verify", group16, "--root", root] => cmd_board_verify(group16, Some(root)),
        ["board-changes"] => cmd_board_changes(),
        ["board-archive", name] => cmd_board_archive(name, None),
        ["board-archive", name, "--root", root] => cmd_board_archive(name, Some(root)),
        ["discard-board", group16] => cmd_discard_board(group16),
        ["login", cli] => cmd_login(cli),
        ["job-list"] => cmd_job_list(false),
        ["job-list", "wait"] => cmd_job_list(true),
        ["job-get", run, job] => cmd_job_get(run, job),
        ["job-put", run, job] => cmd_job_put(run, job),
        ["job-fence", worker_id] => cmd_job_fence(worker_id),
        ["machine"] => cmd_machine(),
        ["id"] => cmd_id(),
        ["net", verb, run] => cmd_net(verb, run),
        _ => Err(io_error(USAGE)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lab_primitives::frame::{read_frame_bounded, write_frame};
    use std::os::unix::fs::{symlink, PermissionsExt};

    fn test_spec(cli: &str, continues: bool, minutes: Option<u64>) -> AgentRequestSpec {
        AgentRequestSpec {
            cli: cli.to_owned(),
            model: if cli == "shell" { "none" } else { "test-model" }.to_owned(),
            effort: if cli == "shell" { "none" } else { "high" }.to_owned(),
            continues,
            minutes,
            about: "It has 4 processors. There is no internet.".to_owned(),
            sample: 1,
            temperature: None,
            top_p: None,
            max_tokens: None,
            seed: None,
        }
    }

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = env::temp_dir().join(format!(
                "lab-host-lab-{label}-{}-{seq}",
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
    fn activity_is_bounded_metadata_never_a_transcript() {
        let root = TempDir::new("activity");
        let path = root.0.join("main.jsonl");
        let mut activity = ChatActivity::default();
        activity.traces.insert(("astra1".into(), "main".into()), (path.clone(), 0));
        let mut out = vec![];
        activity.sample(&mut out).unwrap(); // No trace yet.
        let line = json!({"event":"invoke","what":{"command":"secret"},"key":7}).to_string();
        fs::write(&path, &line).unwrap();
        activity.sample(&mut out).unwrap();
        assert!(out.is_empty());
        let mut file = OpenOptions::new().append(true).open(&path).unwrap();
        writeln!(file).unwrap();
        activity.sample(&mut out).unwrap();
        activity.sample(&mut out).unwrap();
        assert_eq!(serde_json::from_slice::<Value>(&out).unwrap(),
            json!({"activity":"astra1","agent":"main","state":"invoke","command":7}));
        out.clear();
        writeln!(file, "{}", json!({"event":"reply","what":"secret".repeat(12000),"key":7})).unwrap();
        activity.sample(&mut out).unwrap();
        assert!(out.is_empty());
        writeln!(file, "{}", json!({"event":"reply","key":8,"what":"secret"})).unwrap();
        activity.sample(&mut out).unwrap();
        assert_eq!(serde_json::from_slice::<Value>(&out).unwrap(),
            json!({"activity":"astra1","agent":"main","state":"reply","command":8}));
    }

    #[test]
    fn agent_systemd_args_isolate_trace_native_socket_and_network() {
        let claude_spec = test_spec("claude", true, Some(45));
        let args = build_agent_systemd_args(&AgentUnitParams {
            run: "r0007",
            agent: "a",
            n: 2,
            spec: &claude_spec,
            identity: cli_identity("claude").unwrap(),
            numeric_uid: 991,
            core_bin: DEFAULT_CORE_BIN,
            resolv_path: DEFAULT_RESOLV_CONF,
            board_turn: None,
        });

        assert!(args.contains(&"--uid=agent-claude".to_owned()));
        assert!(args.contains(&"--property=PrivatePIDs=yes".to_owned()));
        assert!(args.contains(&"--property=CapabilityBoundingSet=".to_owned()));
        assert!(args.contains(&"--property=RestrictNamespaces=yes".to_owned()));
        assert!(args.contains(&"--property=ProtectKernelTunables=yes".to_owned()));
        assert!(args.contains(&"--property=ProtectControlGroups=yes".to_owned()));
        assert!(args.contains(&"--property=DevicePolicy=closed".to_owned()));
        assert!(!args.contains(&"--property=PrivateNetwork=yes".to_owned()));

        // Binds ONLY `trace/{agent}`, NEVER parent `trace/` and NEVER `conv_dir` RW!
        assert!(args.contains(&"--property=BindPaths=/srv/lab/runs/r0007/trace/a:/srv/lab/runs/r0007/trace/a".to_owned()));
        assert!(!args.contains(&"--property=BindPaths=/srv/lab/runs/r0007/trace:/srv/lab/runs/r0007/trace".to_owned()));
        assert!(!args.contains(&"--property=BindPaths=/srv/lab/runs/r0007/conversations/a:/srv/lab/runs/r0007/conversations/a".to_owned()));
        // Binds ONLY single vsock file (not entire `/run/lab/r0007` with vsock_2/vsock_3)!
        assert!(args.contains(&"--property=BindPaths=/run/lab/r0007/vsock:/run/lab/r0007/vsock".to_owned()));
        assert!(!args.contains(&"--property=BindPaths=/run/lab/r0007:/run/lab/r0007".to_owned()));
        // Binds native/claude only.
        assert!(args.contains(&"--property=BindPaths=/srv/lab/runs/r0007/conversations/a/native/claude:/var/lib/agent-claude/.claude/projects".to_owned()));
        assert_eq!(
            &args[args.len() - 3..],
            &["--", DEFAULT_CORE_BIN, "agent"]
        );

        // Shell and inkling get PrivateNetwork=yes!
        let shell_spec = test_spec("shell", false, None);
        let sh_args = build_agent_systemd_args(&AgentUnitParams {
            run: "r0007",
            agent: "s",
            n: 1,
            spec: &shell_spec,
            identity: cli_identity("shell").unwrap(),
            numeric_uid: 990,
            core_bin: DEFAULT_CORE_BIN,
            resolv_path: DEFAULT_RESOLV_CONF,
            board_turn: None,
        });
        assert!(sh_args.contains(&"--property=PrivateNetwork=yes".to_owned()));
        assert!(sh_args.contains(&"--property=RestrictAddressFamilies=AF_UNIX".to_owned()));
        assert!(!sh_args.iter().any(|a| a.starts_with("--setenv=BOARD_TURN=")));

        let sh_board_args = build_agent_systemd_args(&AgentUnitParams {
            run: "r0007",
            agent: "s",
            n: 2,
            spec: &shell_spec,
            identity: cli_identity("shell").unwrap(),
            numeric_uid: 990,
            core_bin: DEFAULT_CORE_BIN,
            resolv_path: DEFAULT_RESOLV_CONF,
            board_turn: Some(2),
        });
        assert!(sh_board_args.contains(&"--setenv=BOARD_TURN=2".to_owned()));

        let mut inkling_spec = test_spec("inkling", false, None);
        let ink_args = build_agent_systemd_args(&AgentUnitParams {
            run: "r0007",
            agent: "i",
            n: 1,
            spec: &inkling_spec,
            identity: cli_identity("inkling").unwrap(),
            numeric_uid: 990,
            core_bin: DEFAULT_CORE_BIN,
            resolv_path: DEFAULT_RESOLV_CONF,
            board_turn: None,
        });
        assert!(ink_args.contains(&"--property=PrivateNetwork=yes".to_owned()));
        assert!(ink_args.contains(&"--property=BindPaths=/srv/lab/jobs/r0007:/srv/lab/jobs/r0007".to_owned()));
        assert!(ink_args.contains(&"--property=BindPaths=/srv/lab/runs/r0007/conversations/i/native/inkling:/srv/lab/runs/r0007/conversations/i/native/inkling".to_owned()));
        assert!(ink_args.contains(&"--setenv=SAMPLE=1".to_owned()));
        assert!(!ink_args.iter().any(|a| a.starts_with("--setenv=INKLING_TEMPERATURE=")));

        inkling_spec.sample = 4;
        inkling_spec.temperature = Some(0.7);
        inkling_spec.top_p = Some(0.9);
        inkling_spec.max_tokens = Some(2048);
        inkling_spec.seed = Some(42);
        let sampled_args = build_agent_systemd_args(&AgentUnitParams {
            run: "r0007",
            agent: "i",
            n: 1,
            spec: &inkling_spec,
            identity: cli_identity("inkling").unwrap(),
            numeric_uid: 990,
            core_bin: DEFAULT_CORE_BIN,
            resolv_path: DEFAULT_RESOLV_CONF,
            board_turn: None,
        });
        assert!(sampled_args.contains(&"--setenv=SAMPLE=4".to_owned()));
        assert!(sampled_args.contains(&"--setenv=INKLING_TEMPERATURE=0.7".to_owned()));
        assert!(sampled_args.contains(&"--setenv=INKLING_TOP_P=0.9".to_owned()));
        assert!(sampled_args.contains(&"--setenv=INKLING_MAX_TOKENS=2048".to_owned()));
        assert!(sampled_args.contains(&"--setenv=INKLING_SEED=42".to_owned()));
    }

    #[test]
    fn write_job_reply_enforces_epoch_fencing_complete_frame_and_no_replace() {
        let dir = TempDir::new("job-put-fence");
        fs::create_dir_all(dir.0.join("r0001")).unwrap();
        let job_id = "0123456789abcdef";
        fs::write(dir.0.join("r0001").join(format!("{job_id}.request")), b"req").unwrap();

        // 0. Unfenced worker (missing `.epoch-unfenced`) MUST be rejected!
        let mut wire = Vec::new();
        write_frame(
            &mut wire,
            &json!({"status": "done", "worker_id": "unfenced", "worker_epoch": 1, "bytes": 2}),
            b"ok",
        )
        .unwrap();
        let err_unfenced = write_job_reply_to(&dir.0, "r0001", job_id, &wire[..], false).unwrap_err();
        assert_eq!(err_unfenced.kind(), io::ErrorKind::InvalidData);
        assert!(err_unfenced.to_string().contains("has not been fenced"), "{err_unfenced}");

        let e1 = advance_worker_epoch_in(&dir.0, "mac").unwrap();
        let e2 = advance_worker_epoch_in(&dir.0, "mac").unwrap();
        assert_eq!((e1, e2), (1, 2));

        // 1. Unstamped reply must be rejected.
        wire.clear();
        write_frame(&mut wire, &json!({"status": "done", "bytes": 2}), b"ok").unwrap();
        assert_eq!(
            write_job_reply_to(&dir.0, "r0001", job_id, &wire[..], false)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );

        // 2. Stale epoch (e1 < e2) must be rejected.
        wire.clear();
        write_frame(
            &mut wire,
            &json!({"status": "done", "worker_id": "mac", "worker_epoch": e1, "bytes": 2}),
            b"ok",
        )
        .unwrap();
        assert_eq!(
            write_job_reply_to(&dir.0, "r0001", job_id, &wire[..], false)
                .expect_err("a reply from an earlier worker epoch was taken")
                .kind(),
            io::ErrorKind::InvalidData
        );

        // 2b. Forged future epoch (e2 + 1 > e2) must be rejected!
        wire.clear();
        write_frame(
            &mut wire,
            &json!({"status": "done", "worker_id": "mac", "worker_epoch": e2 + 1, "bytes": 2}),
            b"ok",
        )
        .unwrap();
        assert_eq!(
            write_job_reply_to(&dir.0, "r0001", job_id, &wire[..], false)
                .expect_err("a reply from a worker epoch that has not begun was taken")
                .kind(),
            io::ErrorKind::InvalidData
        );

        // 3. Truncated frame must be rejected.
        wire.clear();
        writeln!(
            &mut wire,
            "{}",
            json!({"status": "done", "worker_id": "mac", "worker_epoch": e2, "bytes": 50})
        )
        .unwrap();
        wire.extend_from_slice(b"short");
        assert!(write_job_reply_to(&dir.0, "r0001", job_id, &wire[..], false).is_err());

        // 3b. Trailing bytes after declared frame MUST be rejected!
        wire.clear();
        write_frame(
            &mut wire,
            &json!({"status": "done", "worker_id": "mac", "worker_epoch": e2, "bytes": 2}),
            b"ok",
        )
        .unwrap();
        wire.extend_from_slice(b"TRAILING");
        let err_trailing = write_job_reply_to(&dir.0, "r0001", job_id, &wire[..], false).unwrap_err();
        assert_eq!(err_trailing.kind(), io::ErrorKind::InvalidData);
        assert!(
            err_trailing.to_string().contains("trailing bytes after job reply frame"),
            "{err_trailing}"
        );

        // 4. Exact current-epoch frame succeeds!
        wire.clear();
        write_frame(
            &mut wire,
            &json!({"status": "done", "worker_id": "mac", "worker_epoch": e2, "bytes": 5}),
            b"hello",
        )
        .unwrap();
        write_job_reply_to(&dir.0, "r0001", job_id, &wire[..], false).unwrap();
        assert!(list_pending_jobs(&dir.0).unwrap().is_empty());

        // 5. Duplicate commit (even at exact new epoch e3!) MUST fail with AlreadyExists (no-replace!).
        let e3 = advance_worker_epoch_in(&dir.0, "mac").unwrap();
        wire.clear();
        write_frame(
            &mut wire,
            &json!({"status": "done", "worker_id": "mac", "worker_epoch": e3, "bytes": 7}),
            b"clobber",
        )
        .unwrap();
        assert_eq!(
            write_job_reply_to(&dir.0, "r0001", job_id, &wire[..], false)
                .expect_err("a reply was replaced")
                .kind(),
            io::ErrorKind::AlreadyExists
        );
        // Verify original reply bytes are completely intact.
        let (_, body) = read_frame_bounded(
            File::open(dir.0.join("r0001").join(format!("{job_id}.reply"))).unwrap(),
            MAX_JOB_RESULT_BYTES,
        )
        .unwrap();
        assert_eq!(body, b"hello");

        // 6. read_job_request_from rejects symlinked request files and symlinked run dirs.
        let link_job = "fedcba9876543210";
        symlink("/etc/hosts", dir.0.join("r0001").join(format!("{link_job}.request"))).unwrap();
        let mut sink = Vec::new();
        assert!(read_job_request_from(&dir.0, "r0001", link_job, &mut sink).is_err());

        symlink(dir.0.join("r0001"), dir.0.join("r0002")).unwrap();
        assert!(read_job_request_from(&dir.0, "r0002", job_id, &mut sink).is_err());
        assert!(write_job_reply_to(&dir.0, "r0002", job_id, &wire[..], false).is_err());
    }

    #[test]
    fn chown_tree_nofollow_updates_tree_and_rejects_symlinks() {
        let dir = TempDir::new("chown-tree");
        let sub = dir.0.join("sub");
        fs::create_dir_all(&sub).unwrap();
        let plain = sub.join("plain.txt");
        let script = sub.join("run.sh");
        fs::write(&plain, b"hi").unwrap();
        fs::write(&script, b"#!/bin/sh\n").unwrap();
        fs::set_permissions(&plain, fs::Permissions::from_mode(0o600)).unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o700)).unwrap();

        // SAFETY: geteuid/getegid are always safe POSIX getters.
        let (uid, gid) = unsafe { (libc::geteuid(), libc::getegid()) };
        chown_tree_nofollow_reject_symlinks(&dir.0, uid, gid, 0o750).unwrap();
        assert_eq!(fs::metadata(&sub).unwrap().permissions().mode() & 0o777, 0o750);
        assert_eq!(fs::metadata(&plain).unwrap().permissions().mode() & 0o777, 0o660);
        assert_eq!(fs::metadata(&script).unwrap().permissions().mode() & 0o777, 0o770);

        // Introducing a symlink anywhere inside the tree MUST fail closed with InvalidData.
        symlink("/etc/hosts", sub.join("escape")).unwrap();
        let err = chown_tree_nofollow_reject_symlinks(&dir.0, uid, gid, 0o750).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn net_up_and_parsers_work() {
        let offline = "PROCESSORS=4\nMEMORY=4\nNETWORK=none\nADDRESS=\nGATEWAY=\nTAP=\nNET_ARG=\n";
        assert!(net_up_commands(5, offline).is_empty());

        let online = "PROCESSORS=4\nMEMORY=4\nNETWORK=internet\nADDRESS=10.231.0.22\nGATEWAY=10.231.0.21\nTAP=lab5\nNET_ARG=--net tap=lab5,mac=02:00:00:00:00:02\n";
        assert_eq!(net_up_commands(5, online).len(), 4);
        let wrapped_cmds = net_up_commands(16_384, online);
        assert_eq!(wrapped_cmds[0].1[2], "lab16384");
        assert_eq!(wrapped_cmds[2].1[2], "10.231.0.1/30");
        let ten_k_cmds = net_up_commands(10_000, online);
        assert_eq!(ten_k_cmds[0].1[2], "lab10000");
        assert_eq!(ten_k_cmds[2].1[2], "10.231.156.65/30");

        assert!((parse_loadavg("1.25 0.90 0.50 2/300 12345\n").unwrap() - 1.25).abs() < 1e-9);
        let meminfo = "MemTotal:       65536000 kB\nMemAvailable:   45088768 kB\n";
        assert_eq!(parse_meminfo_free_gb(meminfo).unwrap(), 43);
        assert_eq!(calc_disk_percent(100, 50, 45), 53);
        assert_eq!(parse_memory_events_oom_kill("oom 1\noom_kill 3\n"), Some(3));
    }

    fn seed_test_run(run_dir: &Path, nested_files: usize) {
        fs::create_dir_all(run_dir.join("trace/a")).unwrap();
        fs::create_dir_all(run_dir.join("conversations/a/native/claude")).unwrap();
        fs::write(run_dir.join("manifest.json"), b"{}\n").unwrap();
        fs::write(run_dir.join("work.img"), b"disk").unwrap();
        fs::write(run_dir.join("trace/kernel.txt"), b"TRACE_STATUS OK\nTRACE_EOF\n").unwrap();
        fs::write(run_dir.join("trace/a/a.jsonl"), b"{}\n").unwrap();
        fs::write(run_dir.join("conversations/a/1.jsonl"), b"{}\n").unwrap();
        for i in 0..nested_files {
            let sub = run_dir.join(format!("conversations/a/native/claude/s{}", i % 8));
            fs::create_dir_all(&sub).unwrap();
            fs::write(sub.join(format!("f{i}.jsonl")), b"line\n").unwrap();
        }
    }

    #[test]
    fn changes_short_circuits_sealed_off_runs_with_exact_parity() {
        let root = TempDir::new("changes-fastpath");
        let runs_dir = root.0.join("runs");
        let rt_dir = root.0.join("runtime");
        fs::create_dir_all(&runs_dir).unwrap();
        fs::create_dir_all(&rt_dir).unwrap();

        // r0001: sealed off run
        let r1 = runs_dir.join("r0001");
        seed_test_run(&r1, 16);
        // Ensure seal mtime is strictly >= subdir mtimes before sealing.
        thread::sleep(Duration::from_millis(20));
        evidence::seal(&r1).unwrap();

        // r0002: unsealed off run
        let r2 = runs_dir.join("r0002");
        seed_test_run(&r2, 4);

        // r0003: active run (has runtime dir + active unit)
        let r3 = runs_dir.join("r0003");
        seed_test_run(&r3, 4);
        fs::create_dir_all(rt_dir.join("r0003")).unwrap();

        let active = std::collections::BTreeSet::from(["computer@r0003".to_owned()]);
        let changes = collect_changes_in(&runs_dir, &rt_dir, &active).unwrap();
        assert_eq!(changes.len(), 3);
        assert_eq!(changes[0], ("r0001".to_owned(), newest_mtime_secs(&r1).unwrap(), false));
        assert_eq!(changes[1], ("r0002".to_owned(), newest_mtime_secs(&r2).unwrap(), false));
        assert_eq!(changes[2], ("r0003".to_owned(), newest_mtime_secs(&r3).unwrap(), true));

        // Structural proof (non-root): lock nested dir inside sealed off r0001 to 0o000 (chmod
        // updates ctime, NOT parent directory mtime). Full recursive walk fails with
        // PermissionDenied, while fast-path succeeds with the exact same timestamp because it
        // never enters conversations/.
        let deep = r1.join("conversations/a/native/claude/s0");
        let expected_r1 = newest_mtime_secs(&r1).unwrap();
        // SAFETY: geteuid is always safe.
        if unsafe { libc::geteuid() } != 0 {
            fs::set_permissions(&deep, fs::Permissions::from_mode(0o000)).unwrap();
            assert_eq!(
                newest_mtime_secs(&r1).unwrap_err().kind(),
                io::ErrorKind::PermissionDenied
            );
            assert_eq!(run_change_mtime_secs(&r1, false, false).unwrap(), expected_r1);
            // Active or runtime-dir run MUST still perform full traversal (not short-circuit).
            assert_eq!(
                run_change_mtime_secs(&r1, true, false).unwrap_err().kind(),
                io::ErrorKind::PermissionDenied
            );
            assert_eq!(
                run_change_mtime_secs(&r1, false, true).unwrap_err().kind(),
                io::ErrorKind::PermissionDenied
            );
            // A still-active/deactivating `agent-r0001-*` unit MUST also bypass the sealed fast path.
            let dying_agent = std::collections::BTreeSet::from(["agent-r0001-a-1".to_owned()]);
            assert_eq!(
                collect_changes_in(&runs_dir, &rt_dir, &dying_agent)
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::PermissionDenied
            );
            fs::set_permissions(&deep, fs::Permissions::from_mode(0o700)).unwrap();
        }

        // Active/deactivating `agent-r0001-*` unit marks r0001 as on even without `computer@r0001`.
        let dying_agent = std::collections::BTreeSet::from(["agent-r0001-a-1".to_owned()]);
        let with_dying_agent = collect_changes_in(&runs_dir, &rt_dir, &dying_agent).unwrap();
        assert_eq!(
            with_dying_agent[0],
            ("r0001".to_owned(), newest_mtime_secs(&r1).unwrap(), true)
        );

        // Adding top-level `discarded` after sealing MUST advance timestamp cleanly.
        thread::sleep(Duration::from_millis(1100));
        fs::write(r1.join("discarded"), b"").unwrap();
        let after_discard = run_change_mtime_secs(&r1, false, false).unwrap();
        assert_eq!(after_discard, newest_mtime_secs(&r1).unwrap());
        assert!(after_discard > expected_r1);

        // Adding a file inside top-level `trace/` after sealing updates `trace/` mtime > seal_time,
        // triggering fallback recursion into `trace/` and catching the new file's mtime.
        thread::sleep(Duration::from_millis(1100));
        fs::write(r1.join("trace/extra.txt"), b"added\n").unwrap();
        let after_trace_add = run_change_mtime_secs(&r1, false, false).unwrap();
        assert_eq!(after_trace_add, newest_mtime_secs(&r1).unwrap());
        assert!(after_trace_add > after_discard);

        // Adversarial symlinked evidence.sha256 MUST NOT trigger the fast path.
        let r4 = runs_dir.join("r0004");
        seed_test_run(&r4, 2);
        symlink(r1.join(evidence::SEAL), r4.join(evidence::SEAL)).unwrap();
        assert_eq!(
            run_change_mtime_secs(&r4, false, false).unwrap(),
            newest_mtime_secs(&r4).unwrap()
        );
    }

    #[test]
    fn changes_sealed_fast_path_benchmark_matches_full_walk() {
        let root = TempDir::new("changes-bench");
        let r1 = root.0.join("r0001");
        seed_test_run(&r1, 400);
        thread::sleep(Duration::from_millis(20));
        evidence::seal(&r1).unwrap();

        let t_full = Instant::now();
        let full = newest_mtime_secs(&r1).unwrap();
        let d_full = t_full.elapsed();

        let t_fast = Instant::now();
        let fast = run_change_mtime_secs(&r1, false, false).unwrap();
        let d_fast = t_fast.elapsed();

        assert_eq!(fast, full);
        assert!(
            d_fast < d_full,
            "sealed fast path ({d_fast:?}) should beat full 400-file recursive walk ({d_full:?})"
        );
    }

    #[test]
    fn changes_tolerates_concurrent_unlinks_and_renames_without_aborting() {
        use std::sync::{
            atomic::{AtomicBool, Ordering as AtomicOrdering},
            Arc,
        };

        let root = TempDir::new("changes-notfound-race");
        let r1 = root.0.join("r0001");
        seed_test_run(&r1, 8);
        thread::sleep(Duration::from_millis(20));
        evidence::seal(&r1).unwrap();
        let seal_bytes = fs::read(r1.join(evidence::SEAL)).unwrap();

        // Missing path skips harmlessly instead of returning NotFound.
        assert_eq!(newest_mtime_secs(&root.0.join("gone")).unwrap(), 0);
        assert_eq!(run_change_mtime_secs(&root.0.join("gone"), false, false).unwrap(), 0);

        // Concurrently churn `.plan.tmp.*`, `evidence.sha256`, and a transient subdir while
        // scanning via both `run_change_mtime_secs` and `newest_mtime_secs`.
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let r1_bg = r1.clone();
        let churn = thread::spawn(move || {
            let mut i = 0u64;
            while !stop_bg.load(AtomicOrdering::Relaxed) {
                let tmp = r1_bg.join(format!(".plan.tmp.{i}"));
                let _ = fs::write(&tmp, b"tmp");
                let _ = fs::remove_file(&tmp);

                let seal_path = r1_bg.join(evidence::SEAL);
                let _ = fs::remove_file(&seal_path);
                let _ = fs::write(&seal_path, &seal_bytes);

                let sub = r1_bg.join("trace/ephemeral");
                let _ = fs::create_dir(&sub);
                let _ = fs::write(sub.join("f"), b"x");
                let _ = fs::remove_dir_all(&sub);
                i = i.wrapping_add(1);
            }
        });

        for _ in 0..200 {
            let m1 = run_change_mtime_secs(&r1, false, false).unwrap();
            let m2 = newest_mtime_secs(&r1).unwrap();
            assert!(m1 > 0 && m2 > 0);
        }
        stop.store(true, AtomicOrdering::Relaxed);
        churn.join().unwrap();
    }

    #[test]
    fn wait_for_pending_jobs_wakes_promptly_and_preserves_wall_clock_timeout() {
        let root = TempDir::new("job-wait-backoff");
        let run_dir = root.0.join("r0001");
        fs::create_dir_all(&run_dir).unwrap();

        // Non-waiting poll returns immediately when empty.
        assert!(wait_for_pending_jobs(&root.0, false, Duration::from_secs(5))
            .unwrap()
            .is_empty());

        // Waiting poll with no arriving job honors wall-clock timeout without shortening it.
        let t_to = Instant::now();
        assert!(
            wait_for_pending_jobs(&root.0, true, Duration::from_millis(60))
                .unwrap()
                .is_empty()
        );
        assert!(t_to.elapsed() >= Duration::from_millis(55));

        // Arriving job wakes promptly via adaptive backoff instead of a fixed 100 ms sleep.
        let job_id = "0123456789abcdef";
        let req_path = run_dir.join(format!("{job_id}.request"));
        let producer = thread::spawn(move || {
            thread::sleep(Duration::from_millis(12));
            write_file_atomic(&req_path, b"{\"bytes\":0}\n").unwrap();
        });
        let found = wait_for_pending_jobs(&root.0, true, Duration::from_secs(5)).unwrap();
        producer.join().unwrap();
        assert_eq!(found, vec![("r0001".to_owned(), job_id.to_owned())]);
    }

    #[test]
    fn native_subdirs_for_cli_only_includes_bound_providers() {
        assert_eq!(native_subdirs_for_cli("claude"), &["claude"]);
        assert_eq!(native_subdirs_for_cli("codex"), &["codex"]);
        assert_eq!(native_subdirs_for_cli("agy"), &["agy", "agy-brain"]);
        assert_eq!(native_subdirs_for_cli("inkling"), &["inkling"]);
        assert!(native_subdirs_for_cli("shell").is_empty());
    }

    #[test]
    fn unlink_file_guard_removes_on_drop_and_preserves_when_disarmed() {
        let dir = TempDir::new("unlink-guard");
        let a = dir.0.join("prompt.txt");
        let b = dir.0.join("kept.txt");
        fs::write(&a, "temp").unwrap();
        fs::write(&b, "keep").unwrap();
        {
            let _g_drop = UnlinkFileGuard::new(a.clone());
            let mut g_keep = UnlinkFileGuard::new(b.clone());
            g_keep.disarm();
        }
        assert!(!a.exists(), "armed UnlinkFileGuard must remove file on drop");
        assert!(b.exists(), "disarmed UnlinkFileGuard must preserve file");
    }
}
