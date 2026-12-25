//! Pure Rust guest PID 1 init, replacing `guest.sh` and `tini`.
//!
//! Booted directly via `switch_root /root lab-guest guest-init TOOLS TRACE_OBJ`.
//! Dispatches the kernel command line `job=`:
//! - `make`: formats `/dev/vdb` with deterministic ext4 UUID/hash_seed, copies inherited files from
//!   `/dev/vdd` while excluding paths in `given.tar`'s `exclude` BEFORE touching `/dev/vdb`,
//!   extracts `work/` from `given.tar`, `lchown`s `/work` to `4000:4000`, emits `MADE`, and powers off.
//! - `run`: mounts `/work`, `/scratch`, `/tmp`, `/var/tmp` with `MS_NOSUID | MS_NODEV`
//!   (formatting `/dev/vdc` if ext4 magic is absent), sets up `/conversations`, configures networking
//!   (skipping `eth0` when `network = "none"` leaves `address`/`gateway` empty), mounts tracing
//!   filesystems, starts a non-stalling race-free PID 1 orphan reaper, and enters
//!   `guest::run_guest_daemon(trace_obj)` in-process.
#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

#[cfg(target_os = "linux")]
use lab_primitives::{exec_checked, io_error, WORK_GID, WORK_UID};
use lab_primitives::is_valid_filename_component;
use std::{
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    path::Path,
};
#[cfg(target_os = "linux")]
use std::{
    ffi::CString,
    fs::{self, OpenOptions, Permissions},
    io::Write,
    os::unix::{
        ffi::OsStrExt,
        fs::{symlink, PermissionsExt},
    },
    path::PathBuf,
    process::{Command, Stdio},
    ptr, thread,
    time::Duration,
};

const EXT4_SUPER_OFFSET: u64 = 1024 + 56;
const EXT4_SUPER_MAGIC: u16 = 0xEF53;

#[derive(Debug, Default, PartialEq, Eq)]
pub struct KernelCmdline {
    pub job: String,
    pub folder: String,
    pub address: String,
    pub gateway: String,
}

impl KernelCmdline {
    pub fn parse(raw: &str) -> Self {
        let mut c = Self::default();
        for token in raw.split_whitespace() {
            if let Some((k, v)) = token.split_once('=') {
                match k {
                    "job" => c.job = v.to_owned(),
                    "folder" => c.folder = v.to_owned(),
                    "address" => c.address = v.to_owned(),
                    "gateway" => c.gateway = v.to_owned(),
                    _ => {}
                }
            }
        }
        c
    }
}

/// Validates a `folder=` kernel cmdline argument for `init_make_work_disk`.
pub(crate) fn is_valid_make_folder(folder: &str) -> bool {
    folder == "."
        || (!folder.starts_with('-')
            && folder
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
            && is_valid_filename_component(folder))
}

/// Builds the GNU `tar` producer arguments for StrictFresh parent copying:
/// always includes `--no-wildcards`, `--anchored` (immediately paired), and `--` before `folder`.
pub(crate) fn build_parent_tar_args(folder: &str, has_excludes: bool) -> Vec<&str> {
    let mut args = vec![
        "--format=posix",
        "--sort=name",
        "-C",
        "/parent",
        "--no-wildcards",
        "--anchored",
    ];
    if has_excludes {
        args.push("--exclude-from=/tmp/exclude");
    }
    args.extend_from_slice(&["-cf", "-", "--", folder]);
    args
}

/// Resolves a guest tool binary under `/usr/local/bin` or `/usr/local/sbin`.
pub fn resolve_guest_tool_path(name: &str) -> String {
    let bin = format!("/usr/local/bin/{name}");
    if Path::new(&bin).exists() {
        return bin;
    }
    let sbin = format!("/usr/local/sbin/{name}");
    if Path::new(&sbin).exists() {
        return sbin;
    }
    bin
}

/// Checks ext4 superblock magic (`0xEF53`) at offset `1024 + 56` without spawning `blkid`.
pub(crate) fn has_ext4_magic(dev: &str) -> io::Result<bool> {
    let mut f = File::open(dev)?;
    f.seek(SeekFrom::Start(EXT4_SUPER_OFFSET))?;
    let mut magic = [0u8; 2];
    f.read_exact(&mut magic)?;
    Ok(u16::from_le_bytes(magic) == EXT4_SUPER_MAGIC)
}

/// Parses `/proc/<pid>/status` and returns `Some(ppid)` iff the process is a zombie (`State: Z`).
pub(crate) fn parse_proc_status_zombie_ppid(status: &str) -> Option<i32> {
    let mut is_zombie = false;
    let mut ppid = None;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("State:") {
            if rest.trim_start().as_bytes().first().copied() == Some(b'Z') {
                is_zombie = true;
            }
        } else if let Some(rest) = line.strip_prefix("PPid:") {
            ppid = rest.trim().parse::<i32>().ok();
        }
    }
    if is_zombie {
        ppid
    } else {
        None
    }
}

#[cfg(target_os = "linux")]
fn console_log(msg: &str) {
    if let Ok(mut tty) = OpenOptions::new().write(true).open("/dev/ttyS0") {
        let _ = tty.write_all(msg.as_bytes());
        let _ = tty.flush();
    } else {
        eprint!("{msg}");
    }
}

#[cfg(target_os = "linux")]
pub fn sync_and_power_off_now() -> ! {
    // SAFETY: sync and RB_POWER_OFF touch no userspace memory and cleanly halt the guest VM.
    unsafe {
        libc::sync();
        libc::reboot(libc::RB_POWER_OFF);
    }
    loop {
        thread::sleep(Duration::from_secs(60));
    }
}

/// RAII guard guaranteeing PID 1 always flushes and powers off the VM on any exit path.
#[cfg(target_os = "linux")]
struct PowerOffGuard;

#[cfg(target_os = "linux")]
impl Drop for PowerOffGuard {
    fn drop(&mut self) {
        sync_and_power_off_now();
    }
}

#[cfg(target_os = "linux")]
fn symlink_idempotent(original: &str, link: &str) -> io::Result<()> {
    match symlink(original, link) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Ok(()),
        Err(e) => Err(e),
    }
}

#[cfg(target_os = "linux")]
fn mount_fs(
    source: &str,
    target: &str,
    fstype: Option<&str>,
    flags: libc::c_ulong,
    data: Option<&str>,
) -> io::Result<()> {
    let src = CString::new(source).map_err(|_| io_error("mount source contains NUL"))?;
    let dst = CString::new(target).map_err(|_| io_error("mount target contains NUL"))?;
    let fs = match fstype {
        Some(s) => Some(CString::new(s).map_err(|_| io_error("fstype contains NUL"))?),
        None => None,
    };
    let opt = match data {
        Some(s) => Some(CString::new(s).map_err(|_| io_error("mount data contains NUL"))?),
        None => None,
    };
    // SAFETY: all pointers are valid NUL-terminated strings or NULL.
    let rc = unsafe {
        libc::mount(
            src.as_ptr(),
            dst.as_ptr(),
            fs.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            flags,
            opt.as_ref().map_or(ptr::null(), |s| s.as_ptr().cast()),
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        let err = io::Error::last_os_error();
        Err(io::Error::new(
            err.kind(),
            format!("mount {source} -> {target} ({fstype:?}): {err}"),
        ))
    }
}

/// Bind-mounts `src` onto `dst` and explicitly remounts the bind target with `MS_NOSUID | MS_NODEV`
/// (Linux ignores non-bind flags on the initial `MS_BIND` syscall unless remounted).
#[cfg(target_os = "linux")]
fn bind_mount_nosuid_nodev(src: &str, dst: &str) -> io::Result<()> {
    mount_fs(src, dst, None, libc::MS_BIND, None)?;
    mount_fs(
        src,
        dst,
        None,
        libc::MS_REMOUNT | libc::MS_BIND | libc::MS_NOSUID | libc::MS_NODEV,
        None,
    )
}

#[cfg(target_os = "linux")]
fn mount_ro_ext4(dev: &str, target: &str) -> io::Result<()> {
    let flags = libc::MS_RDONLY | libc::MS_NOSUID | libc::MS_NODEV;
    mount_fs(dev, target, Some("ext4"), flags, None)
}

#[cfg(target_os = "linux")]
fn umount_retry(target: &str) -> io::Result<()> {
    let c = CString::new(target).map_err(|_| io_error("umount target contains NUL"))?;
    let mut last_err = None;
    for _ in 0..100 {
        // SAFETY: valid NUL-terminated path.
        if unsafe { libc::umount(c.as_ptr()) } == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() != Some(libc::EBUSY) {
            return Err(io::Error::new(err.kind(), format!("umount {target}: {err}")));
        }
        last_err = Some(err);
        thread::sleep(Duration::from_millis(10));
    }
    Err(io_error(format!(
        "umount {target} timed out: {last_err:?}"
    )))
}

/// Builds deterministic `mkfs.ext4` arguments for a brand-new kernel-zeroed sparse raw image.
///
/// Both `work.img` (`make@`) and fresh `scratch.img` (`!has_ext4_magic`) are freshly created
/// zeroed sparse files on Btrfs. Passing `nodiscard` skips redundant full-disk `BLKDISCARD`
/// punch-hole requests over virtio-blk, and `lazy_journal_init=1` skips synchronously writing
/// 32–128 MiB of zero bytes into already-zero journal blocks while preserving full ext4
/// journaling, crash consistency, and deterministic UUID / `hash_seed` parity (`equivalence.py`).
pub(crate) fn build_mkfs_ext4_args(dev: &str) -> [&str; 8] {
    [
        "-q",
        "-m",
        "0",
        "-U",
        "00000000-0000-0000-0000-000000000002",
        "-E",
        "nodiscard,lazy_itable_init=1,lazy_journal_init=1,hash_seed=00000000-0000-0000-0000-000000000003",
        dev,
    ]
}

/// Deterministic ext4 formatting matching `tests/equivalence.py` (pinned UUID & hash_seed).
#[cfg(target_os = "linux")]
pub fn format_deterministic_ext4(dev: &str) -> io::Result<()> {
    let prog = resolve_guest_tool_path("mkfs.ext4");
    exec_checked(&prog, build_mkfs_ext4_args(dev))
}

#[cfg(target_os = "linux")]
fn lchown_one(path: &Path, uid: u32, gid: u32) -> io::Result<()> {
    let c = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| io_error("path contains NUL byte"))?;
    // SAFETY: c is a valid NUL-terminated path; lchown does not dereference symlinks.
    if unsafe { libc::lchown(c.as_ptr(), uid, gid) } == 0 {
        Ok(())
    } else {
        let err = io::Error::last_os_error();
        Err(io::Error::new(
            err.kind(),
            format!("lchown {}: {err}", path.display()),
        ))
    }
}

/// Iterative recursive `lchown` (never follows symlinks, never overflows the stack).
#[cfg(target_os = "linux")]
fn lchown_recursive(root: &Path, uid: u32, gid: u32) -> io::Result<()> {
    let mut stack: Vec<PathBuf> = vec![root.to_path_buf()];
    while let Some(path) = stack.pop() {
        lchown_one(&path, uid, gid)?;
        let meta = fs::symlink_metadata(&path)?;
        if meta.file_type().is_dir() {
            for entry in fs::read_dir(&path)? {
                let entry = entry?;
                stack.push(entry.path());
            }
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn setup_base_fs(tools_dir: &str) -> io::Result<()> {
    for dir in [
        "/etc",
        "/bin",
        "/usr/bin",
        "/run",
        "/tmp",
        "/var/tmp",
        "/work",
        "/conversations",
        "/scratch",
        "/dev/shm",
        "/dev/pts",
    ] {
        fs::create_dir_all(dir)?;
    }

    symlink_idempotent("/proc/self/fd", "/dev/fd")?;
    symlink_idempotent("/proc/self/fd/0", "/dev/stdin")?;
    symlink_idempotent("/proc/self/fd/1", "/dev/stdout")?;
    symlink_idempotent("/proc/self/fd/2", "/dev/stderr")?;

    mount_fs(
        "shm",
        "/dev/shm",
        Some("tmpfs"),
        libc::MS_NOSUID | libc::MS_NODEV,
        Some("mode=1777"),
    )?;
    mount_fs(
        "pts",
        "/dev/pts",
        Some("devpts"),
        libc::MS_NOSUID | libc::MS_NOEXEC,
        None,
    )?;
    mount_fs(
        "run",
        "/run",
        Some("tmpfs"),
        libc::MS_NOSUID | libc::MS_NODEV,
        Some("mode=755"),
    )?;

    symlink_idempotent(tools_dir, "/usr/local")?;
    symlink_idempotent("/usr/local/bin/bash", "/bin/sh")?;
    symlink_idempotent("/usr/local/bin/env", "/usr/bin/env")?;
    symlink_idempotent("/usr/local/bin/getent", "/usr/bin/getent")?;

    fs::write(
        "/etc/passwd",
        "root:x:0:0::/:/bin/sh\nwork:x:4000:4000::/work:/usr/local/bin/bash\n",
    )?;
    fs::write("/etc/group", "root:x:0:\nwork:x:4000:\n")?;
    fs::write(
        "/etc/resolv.conf",
        "nameserver 1.1.1.1\nnameserver 9.9.9.9\noptions no-aaaa\n",
    )?;
    fs::write("/etc/hosts", "127.0.0.1 localhost computer\n")?;
    fs::write("/proc/sys/kernel/hostname", "computer\n")?;
    fs::write("/proc/sys/kernel/dmesg_restrict", "1\n")?;
    Ok(())
}

#[cfg(target_os = "linux")]
fn copy_parent_excluding(tar_bin: &str, folder: &str) -> io::Result<()> {
    if !is_valid_make_folder(folder) {
        return Err(io_error(format!("invalid inherit folder: {folder}")));
    }
    fs::create_dir_all("/parent")?;
    mount_ro_ext4("/dev/vdd", "/parent")?;

    let copy_res = (|| -> io::Result<()> {
        let has_excludes = fs::metadata("/tmp/exclude")
            .map(|m| m.len() > 0)
            .unwrap_or(false);
        let producer_args = build_parent_tar_args(folder, has_excludes);
        let mut producer = Command::new(tar_bin)
            .args(&producer_args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;

        let prod_stdout = producer
            .stdout
            .take()
            .ok_or_else(|| io_error("tar producer missing stdout pipe"))?;
        let mut prod_stderr = producer
            .stderr
            .take()
            .ok_or_else(|| io_error("tar producer missing stderr pipe"))?;

        let consumer = Command::new(tar_bin)
            .args(["-C", "/work", "-xpf", "-"])
            .stdin(Stdio::from(prod_stdout))
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()?;

        // Drain producer stderr concurrently so neither process can deadlock on full pipe buffers.
        let stderr_reader = thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = prod_stderr.read_to_end(&mut buf);
            buf
        });

        let cons_out = consumer.wait_with_output()?;
        let prod_status = producer.wait()?;
        let prod_err = stderr_reader.join().unwrap_or_default();

        if !prod_status.success() {
            return Err(io_error(format!(
                "tar producer failed ({:?}): {}",
                prod_status.code(),
                String::from_utf8_lossy(&prod_err).trim()
            )));
        }
        if !cons_out.status.success() {
            return Err(io_error(format!(
                "tar consumer failed ({:?}): {}",
                cons_out.status.code(),
                String::from_utf8_lossy(&cons_out.stderr).trim()
            )));
        }
        Ok(())
    })();

    let umount_res = umount_retry("/parent");
    copy_res?;
    umount_res
}

#[cfg(target_os = "linux")]
pub fn init_make_work_disk(folder: &str) -> io::Result<()> {
    format_deterministic_ext4("/dev/vdb")?;
    mount_fs(
        "/dev/vdb",
        "/work",
        Some("ext4"),
        libc::MS_NOSUID | libc::MS_NODEV,
        None,
    )?;
    if Path::new("/work/lost+found").exists() {
        fs::remove_dir("/work/lost+found")?;
    }

    let tar_bin = resolve_guest_tool_path("tar");
    let list_out = Command::new(&tar_bin)
        .args(["-tf", "/dev/vdc"])
        .stdin(Stdio::null())
        .output()?;
    if !list_out.status.success() {
        return Err(io_error(format!(
            "tar -tf /dev/vdc failed ({:?}): {}",
            list_out.status.code(),
            String::from_utf8_lossy(&list_out.stderr).trim()
        )));
    }
    let listing = String::from_utf8_lossy(&list_out.stdout);
    let has_member = |exact: &str| listing.lines().any(|l| l == exact);
    let has_prefix = |prefix: &str| listing.lines().any(|l| l == prefix || l.starts_with(prefix));

    // Extract `exclude` from given.tar if present; otherwise create an empty 0-byte exclude file.
    if has_member("exclude") {
        exec_checked(&tar_bin, ["-C", "/tmp", "-xf", "/dev/vdc", "exclude"])?;
    } else if has_member("./exclude") {
        exec_checked(&tar_bin, ["-C", "/tmp", "-xf", "/dev/vdc", "./exclude"])?;
    } else {
        fs::write("/tmp/exclude", b"")?;
    }

    // StrictFresh: copy inherited files while excluding `/tmp/exclude` BEFORE they touch `/dev/vdb`.
    if !folder.is_empty() {
        copy_parent_excluding(&tar_bin, folder)?;
    }

    // Extract `work/` from given.tar onto `/work` (supporting both new `work/` and legacy `./` layouts).
    if has_member("work") || has_prefix("work/") {
        exec_checked(
            &tar_bin,
            [
                "--keep-old-files",
                "--no-same-owner",
                "--strip-components=1",
                "-C",
                "/work",
                "-xf",
                "/dev/vdc",
                "work",
            ],
        )?;
    } else if has_prefix("./work/")
        && (has_member("./exclude")
            || listing
                .lines()
                .all(|l| l == "." || l == "./" || l.starts_with("./work")))
    {
        exec_checked(
            &tar_bin,
            [
                "--keep-old-files",
                "--no-same-owner",
                "--strip-components=2",
                "-C",
                "/work",
                "-xf",
                "/dev/vdc",
                "./work",
            ],
        )?;
    } else {
        exec_checked(
            &tar_bin,
            [
                "--keep-old-files",
                "--no-same-owner",
                "-C",
                "/work",
                "-xf",
                "/dev/vdc",
            ],
        )?;
    }

    lchown_recursive(Path::new("/work"), WORK_UID, WORK_GID)?;
    umount_retry("/work")?;

    // SAFETY: flush all dirty buffers to disk before signaling completion on ttyS0.
    unsafe {
        libc::sync();
    }
    let mut tty = OpenOptions::new().write(true).open("/dev/ttyS0")?;
    tty.write_all(b"MADE\n")?;
    tty.flush()?;
    drop(tty);
    // SAFETY: final sync before RAII PowerOffGuard issues RB_POWER_OFF.
    unsafe {
        libc::sync();
    }
    Ok(())
}

/// Fallback orphan reaper invoked when `waitid(P_ALL, ..., WNOWAIT)` encounters a managed child
/// at the head of PID 1's child list so orphans behind it are never starved.
#[cfg(target_os = "linux")]
fn reap_proc_orphan_zombies() {
    let Ok(entries) = fs::read_dir("/proc") else {
        return;
    };
    let mut candidates = Vec::new();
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
        if parse_proc_status_zombie_ppid(&status) == Some(1) {
            candidates.push(pid);
        }
    }
    for pid in candidates {
        let owned = crate::guest::managed_pids().lock().unwrap();
        if owned.contains(&pid) {
            continue;
        }
        let mut status: libc::c_int = 0;
        // SAFETY: pid is not in managed_pids while we hold the lock, so it is an adopted orphan.
        unsafe {
            let _ = libc::waitpid(pid, &mut status, libc::WNOHANG);
        }
    }
}

/// PID 1 orphan reaper (replaces `tini`): reaps adopted zombies without ever stealing a direct
/// child process currently waited on by `guest::handle_host_vsock_request`, and falls back to
/// `/proc` zombie scanning whenever a managed child sits at the head of `waitid(P_ALL)`.
#[cfg(target_os = "linux")]
fn spawn_zombie_reaper() {
    thread::spawn(|| loop {
        let mut hit_managed = false;
        for _ in 0..256 {
            let step = {
                let owned = crate::guest::managed_pids().lock().unwrap();
                // SAFETY: siginfo_t is a plain C struct safe to zero-initialize.
                let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
                // SAFETY: waitid with WNOWAIT peeks without consuming wait status until ownership is checked.
                let rc = unsafe {
                    libc::waitid(
                        libc::P_ALL,
                        0,
                        &mut info,
                        libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
                    )
                };
                if rc != 0 {
                    0
                } else {
                    // SAFETY: waitid(WEXITED) populates si_pid (0 when no waitable child exists).
                    let pid = unsafe { info.si_pid() };
                    if pid <= 0 {
                        0
                    } else if owned.contains(&pid) {
                        2
                    } else {
                        let mut status: libc::c_int = 0;
                        // SAFETY: pid is not in owned while we hold the lock, so it is an adopted orphan.
                        if unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) > 0 } {
                            1
                        } else {
                            0
                        }
                    }
                }
            };
            match step {
                1 => continue,
                2 => {
                    hit_managed = true;
                    break;
                }
                _ => break,
            }
        }
        if hit_managed {
            reap_proc_orphan_zombies();
        }
        thread::sleep(Duration::from_millis(50));
    });
}

#[cfg(target_os = "linux")]
pub fn init_run_computer(cmd: &KernelCmdline, trace_obj: &str) -> io::Result<()> {
    // Exempt PID 1 (and its in-process eBPF tracer) from OOM kills; untrusted commands reset to 0.
    fs::write("/proc/self/oom_score_adj", "-1000\n")?;

    // Harden writable mounts with MS_NOSUID | MS_NODEV while preserving exec capability for work builds.
    mount_fs(
        "/dev/vdb",
        "/work",
        Some("ext4"),
        libc::MS_NOSUID | libc::MS_NODEV,
        None,
    )?;

    if !has_ext4_magic("/dev/vdc")? {
        format_deterministic_ext4("/dev/vdc")?;
    }
    mount_fs(
        "/dev/vdc",
        "/scratch",
        Some("ext4"),
        libc::MS_NOSUID | libc::MS_NODEV,
        None,
    )?;

    for d in ["tmp", "var/tmp"] {
        let src = format!("/scratch/{d}");
        let dst = format!("/{d}");
        fs::create_dir_all(&src)?;
        fs::set_permissions(&src, Permissions::from_mode(0o1777))?;
        bind_mount_nosuid_nodev(&src, &dst)?;
    }

    let conv = Path::new("/scratch/conversations");
    if conv.exists() {
        fs::remove_dir_all(conv)?;
    }
    fs::create_dir(conv)?;
    fs::set_permissions(conv, Permissions::from_mode(0o755))?;
    bind_mount_nosuid_nodev("/scratch/conversations", "/conversations")?;

    let ip_bin = resolve_guest_tool_path("ip");
    exec_checked(&ip_bin, ["link", "set", "lo", "up"])?;
    // Only configure eth0 when network = "internet" provides address and gateway.
    if !cmd.address.is_empty() && !cmd.gateway.is_empty() {
        let cidr = format!("{}/30", cmd.address);
        exec_checked(&ip_bin, ["addr", "add", &cidr, "dev", "eth0"])?;
        exec_checked(&ip_bin, ["link", "set", "eth0", "up"])?;
        exec_checked(&ip_bin, ["route", "add", "default", "via", &cmd.gateway])?;
    }

    fs::create_dir_all("/sys/kernel/tracing")?;
    mount_fs("tracefs", "/sys/kernel/tracing", Some("tracefs"), 0, None)?;
    fs::create_dir_all("/sys/kernel/debug")?;
    mount_fs("debugfs", "/sys/kernel/debug", Some("debugfs"), 0, None)?;
    if fs::create_dir_all("/sys/fs/bpf").is_ok()
        && mount_fs("bpffs", "/sys/fs/bpf", Some("bpf"), 0, None).is_ok()
    {
        let _ = fs::set_permissions("/sys/fs/bpf", Permissions::from_mode(0o700));
    }

    spawn_zombie_reaper();
    crate::guest::run_guest_daemon(trace_obj)
}

/// Entry point for guest PID 1 (`lab-guest guest-init TOOLS TRACE_OBJ`).
/// Never returns to the kernel: on completion or any error, flushes disks and powers off cleanly.
#[cfg(target_os = "linux")]
pub fn run_guest_init(tools_dir: &str, trace_obj: &str) -> io::Result<()> {
    // SAFETY: establish predictable default umask for root-owned directories/files.
    unsafe {
        libc::umask(0o022);
    }
    let _power_off = PowerOffGuard;

    let res = (|| -> io::Result<()> {
        let raw_cmdline = fs::read_to_string("/proc/cmdline")?;
        let cmd = KernelCmdline::parse(&raw_cmdline);
        setup_base_fs(tools_dir)?;
        match cmd.job.as_str() {
            "make" => init_make_work_disk(&cmd.folder),
            "run" => {
                let run_res = init_run_computer(&cmd, trace_obj);
                if let Err(ref e) = run_res {
                    console_log(&format!("guest-init run error: {e}\n"));
                }
                crate::guest::unmount_and_power_off();
            }
            other => Err(io_error(format!(
                "unknown job in /proc/cmdline: {other:?}"
            ))),
        }
    })();

    if let Err(e) = res {
        console_log(&format!("guest-init error: {e}\n"));
        // Attempt clean unmount of /work if mounted before RAII PowerOffGuard powers off.
        let _ = umount_retry("/work");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_cmdline_parse_handles_make_internet_and_none() {
        let c = KernelCmdline::parse(
            "console=ttyS0 quiet panic=-1 ipv6.disable=1 job=run address=10.231.0.6 gateway=10.231.0.5",
        );
        assert_eq!(c.job, "run");
        assert_eq!(c.address, "10.231.0.6");
        assert_eq!(c.gateway, "10.231.0.5");
        assert_eq!(c.folder, "");

        let none = KernelCmdline::parse("console=ttyS0 quiet panic=-1 job=run address= gateway=");
        assert_eq!(none.job, "run");
        assert!(none.address.is_empty());
        assert!(none.gateway.is_empty());

        let make = KernelCmdline::parse("console=ttyS0 job=make folder=left");
        assert_eq!(make.job, "make");
        assert_eq!(make.folder, "left");
    }

    #[test]
    fn build_parent_tar_args_includes_anchored_and_double_dash_separator() {
        let with_ex = build_parent_tar_args("left", true);
        assert_eq!(
            with_ex,
            vec![
                "--format=posix",
                "--sort=name",
                "-C",
                "/parent",
                "--no-wildcards",
                "--anchored",
                "--exclude-from=/tmp/exclude",
                "-cf",
                "-",
                "--",
                "left",
            ]
        );
        // Verify `--anchored` sits immediately next to `--no-wildcards` and BEFORE `--exclude-from`.
        let nw = with_ex.iter().position(|&a| a == "--no-wildcards").unwrap();
        let an = with_ex.iter().position(|&a| a == "--anchored").unwrap();
        let ex = with_ex
            .iter()
            .position(|&a| a == "--exclude-from=/tmp/exclude")
            .unwrap();
        let dd = with_ex.iter().position(|&a| a == "--").unwrap();
        assert_eq!(an, nw + 1);
        assert!(an < ex);
        assert_eq!(dd + 1, with_ex.len() - 1);

        let without_ex = build_parent_tar_args(".", false);
        assert_eq!(
            without_ex,
            vec![
                "--format=posix",
                "--sort=name",
                "-C",
                "/parent",
                "--no-wildcards",
                "--anchored",
                "-cf",
                "-",
                "--",
                ".",
            ]
        );
        assert!(!without_ex.contains(&"--exclude-from=/tmp/exclude"));
    }

    #[test]
    fn make_folder_validator_rejects_option_injection_and_traversal() {
        assert!(is_valid_make_folder("."));
        assert!(is_valid_make_folder("left"));
        assert!(is_valid_make_folder("sub_1-a"));
        assert!(!is_valid_make_folder("-rf"));
        assert!(!is_valid_make_folder("--checkpoint=1"));
        assert!(!is_valid_make_folder("../escape"));
        assert!(!is_valid_make_folder("a/b"));
        assert!(!is_valid_make_folder(""));
    }

    #[test]
    fn parse_proc_status_zombie_ppid_identifies_init_zombies_only() {
        let orphan = "Name:\tchild\nState:\tZ (zombie)\nPid:\t99\nPPid:\t1\n";
        assert_eq!(parse_proc_status_zombie_ppid(orphan), Some(1));

        let non_init_zombie = "Name:\tchild\nState:\tZ (zombie)\nPid:\t99\nPPid:\t42\n";
        assert_eq!(parse_proc_status_zombie_ppid(non_init_zombie), Some(42));

        let running = "Name:\tchild\nState:\tS (sleeping)\nPid:\t99\nPPid:\t1\n";
        assert_eq!(parse_proc_status_zombie_ppid(running), None);
    }

    #[test]
    fn ext4_magic_detects_formatted_vs_zeroed_image() {
        let path = std::env::temp_dir().join(format!(
            "guest-init-ext4-magic-{}.img",
            std::process::id()
        ));
        let mut buf = vec![0u8; 2048];
        std::fs::write(&path, &buf).unwrap();
        assert!(!has_ext4_magic(path.to_str().unwrap()).unwrap());

        buf[EXT4_SUPER_OFFSET as usize] = 0x53;
        buf[EXT4_SUPER_OFFSET as usize + 1] = 0xEF;
        std::fs::write(&path, &buf).unwrap();
        assert!(has_ext4_magic(path.to_str().unwrap()).unwrap());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn resolve_guest_tool_path_defaults_to_usr_local_bin() {
        assert_eq!(
            resolve_guest_tool_path("nonexistent_lab_guest_tool"),
            "/usr/local/bin/nonexistent_lab_guest_tool"
        );
    }

    #[test]
    fn build_mkfs_ext4_args_preserves_determinism_and_skips_redundant_io() {
        let args = build_mkfs_ext4_args("/dev/vdc");
        assert_eq!(
            args,
            [
                "-q",
                "-m",
                "0",
                "-U",
                "00000000-0000-0000-0000-000000000002",
                "-E",
                "nodiscard,lazy_itable_init=1,lazy_journal_init=1,hash_seed=00000000-0000-0000-0000-000000000003",
                "/dev/vdc",
            ]
        );
    }
}
