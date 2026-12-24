//! Hardened atomic filesystem I/O, symlink-safe file opening, subprocess helpers, and clocks.

use crate::constants::MAX_EXCERPT_BYTES;
use std::{
    ffi::OsStr,
    fs::{self, File, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    os::{
        fd::AsRawFd,
        unix::fs::OpenOptionsExt,
    },
    path::Path,
    process::{Child, Command, ExitStatus},
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

static ATOMIC_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

pub fn io_error(msg: impl Into<String>) -> io::Error {
    io::Error::other(msg.into())
}

pub fn invalid_data_error(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// Fsyncs a directory path, treating an empty relative path (`""`) as `"."`.
pub fn fsync_dir(dir: &Path) -> io::Result<()> {
    let target = if dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        dir
    };
    File::open(target)?.sync_all()
}

pub fn path_to_str(path: &Path) -> io::Result<&str> {
    path.to_str().ok_or_else(|| io_error("not a readable UTF-8 path"))
}

/// Opens an existing regular file without following a final-component symlink (`O_NOFOLLOW | O_CLOEXEC`)
/// and verifies the opened descriptor refers to a regular file (rejecting directories, FIFOs, devices).
pub fn open_regular_nofollow(path: &Path) -> io::Result<File> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
        .open(path)?;
    if !file.metadata()?.is_file() {
        return Err(invalid_data_error(format!(
            "expected regular file: {}",
            path.display()
        )));
    }
    // Clear O_NONBLOCK once we have verified this fd is a regular file.
    // SAFETY: valid file descriptor owned exclusively by `file`.
    unsafe {
        let flags = libc::fcntl(file.as_raw_fd(), libc::F_GETFL);
        if flags >= 0 {
            let _ = libc::fcntl(file.as_raw_fd(), libc::F_SETFL, flags & !libc::O_NONBLOCK);
        }
    }
    Ok(file)
}

/// Creates a brand-new file exclusively (`O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC`) with `mode`.
pub fn create_new_nofollow(path: &Path, mode: u32) -> io::Result<File> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(mode)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)
}

fn thread_id_tag() -> String {
    format!("{:?}", thread::current().id())
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect()
}

/// Atomically writes `path` using a unique `O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC` temporary
/// file in the same directory, calls `writer`, `sync_all()`s the file, atomically renames into
/// place, and fsyncs the parent directory (handling bare filenames with empty parent as `"."`).
/// Always removes the temporary file on error.
pub fn write_file_atomic_with(
    path: &Path,
    writer: impl FnOnce(&mut File) -> io::Result<()>,
) -> io::Result<()> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| io_error("atomic write target has no file name"))?;

    let pid = std::process::id();
    let tid = thread_id_tag();
    let mut created = None;
    for _ in 0..16 {
        let seq = ATOMIC_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".{name}.tmp.{pid}.{tid}.{seq}"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(&candidate)
        {
            Ok(file) => {
                created = Some((candidate, file));
                break;
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    let (tmp_path, mut file) =
        created.ok_or_else(|| io_error("failed to allocate unique atomic temporary file"))?;

    let write_res = (|| -> io::Result<()> {
        writer(&mut file)?;
        file.sync_all()
    })();
    drop(file);
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    fsync_dir(parent)
}

/// Atomically writes `bytes` to `path` with exclusive nofollow temp creation and parent dir fsync.
pub fn write_file_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    write_file_atomic_with(path, |f| f.write_all(bytes))
}

/// Runs `program` with `args` (zero shell interpretation) and returns stderr context on failure.
pub fn exec_checked<I, S>(program: &str, args: I) -> io::Result<()>
where
    I: IntoIterator<Item = S>,
    S: AsRef<OsStr>,
{
    let arg_list: Vec<std::ffi::OsString> =
        args.into_iter().map(|a| a.as_ref().to_os_string()).collect();
    let out = Command::new(program).args(&arg_list).output()?;
    if out.status.success() {
        return Ok(());
    }
    let rendered_args = arg_list
        .iter()
        .map(|a| a.to_string_lossy())
        .collect::<Vec<_>>()
        .join(" ");
    Err(io_error(format!(
        "{program} {rendered_args}: {}",
        String::from_utf8_lossy(&out.stderr).trim()
    )))
}

/// Waits for a child spawned with `process_group(0)` up to `limit`, sending `SIGKILL` to its
/// entire process group on timeout and reaping it before returning.
pub fn wait_process_group_timeout(
    mut child: Child,
    limit: Duration,
) -> io::Result<(Option<ExitStatus>, bool)> {
    let pid = child.id();
    let group = i32::try_from(pid).map_err(|_| io_error(format!("invalid child pid {pid}")))?;
    assert!(group > 0, "child process group must be positive");
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let _ = tx.send(child.wait());
    });
    match rx.recv_timeout(limit) {
        Ok(status) => Ok((Some(status?), false)),
        Err(_) => {
            // SAFETY: `child` was spawned with `process_group(0)` and `group > 0`.
            unsafe {
                libc::kill(-group, libc::SIGKILL);
            }
            let _ = rx.recv();
            Ok((None, true))
        }
    }
}

/// Returns the head and tail of a long regular file (bounded by `MAX_EXCERPT_BYTES`), omitting
/// the middle, along with the full byte length of the file.
pub fn read_truncated_excerpt(path: &Path) -> io::Result<(String, u64)> {
    let mut file = open_regular_nofollow(path)?;
    let total_bytes = file.metadata()?.len();
    let mut head = Vec::new();
    if total_bytes <= MAX_EXCERPT_BYTES as u64 {
        file.take(MAX_EXCERPT_BYTES as u64).read_to_end(&mut head)?;
        return Ok((String::from_utf8_lossy(&head).into_owned(), total_bytes));
    }
    let head_len = MAX_EXCERPT_BYTES as u64 / 3;
    let tail_len = (MAX_EXCERPT_BYTES as u64 * 2) / 3;
    Read::by_ref(&mut file).take(head_len).read_to_end(&mut head)?;
    let mut tail = Vec::new();
    file.seek(SeekFrom::End(-(tail_len as i64)))?;
    file.take(tail_len).read_to_end(&mut tail)?;
    let omitted = total_bytes.saturating_sub(head.len() as u64 + tail.len() as u64);
    Ok((
        format!(
            "{}\n[... {omitted} bytes left out; all of it is in {} ...]\n{}",
            String::from_utf8_lossy(&head),
            path.display(),
            String::from_utf8_lossy(&tail)
        ),
        total_bytes,
    ))
}

pub fn unix_timestamp_secs_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub fn unix_timestamp_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis().min(u64::MAX as u128) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;
    use std::path::PathBuf;

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = ATOMIC_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "lab-prim-io-{label}-{}-{seq}",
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
    fn write_file_atomic_is_unique_cleans_up_on_err_and_handles_empty_parent() {
        let dir = TempDir::new("atomic");
        let target = dir.0.join("state.json");
        write_file_atomic(&target, b"{\"ok\":1}\n").unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"{\"ok\":1}\n");

        // Error inside writer leaves original intact and leaves no stray temp files.
        let err = write_file_atomic_with(&target, |f| {
            f.write_all(b"partial")?;
            Err(io_error("boom"))
        })
        .unwrap_err();
        assert!(err.to_string().contains("boom"));
        assert_eq!(fs::read(&target).unwrap(), b"{\"ok\":1}\n");
        let entries: Vec<_> = fs::read_dir(&dir.0)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(entries.len(), 1);

        // fsync_dir handles empty path without error.
        fsync_dir(Path::new("")).unwrap();
    }

    #[test]
    fn open_regular_nofollow_rejects_symlinks_and_directories() {
        let dir = TempDir::new("nofollow");
        let real = dir.0.join("real.txt");
        let link = dir.0.join("link.txt");
        fs::write(&real, b"hello").unwrap();
        symlink(&real, &link).unwrap();

        let mut buf = String::new();
        open_regular_nofollow(&real)
            .unwrap()
            .read_to_string(&mut buf)
            .unwrap();
        assert_eq!(buf, "hello");

        assert!(open_regular_nofollow(&link).is_err());
        assert!(open_regular_nofollow(&dir.0).is_err());

        // create_new_nofollow refuses overwriting existing file or symlink.
        let fresh = dir.0.join("fresh.txt");
        create_new_nofollow(&fresh, 0o600).unwrap();
        assert!(create_new_nofollow(&fresh, 0o600).is_err());
        assert!(create_new_nofollow(&link, 0o600).is_err());
    }

    #[test]
    fn read_truncated_excerpt_handles_short_and_long_files() {
        let dir = TempDir::new("excerpt");
        let short = dir.0.join("short.txt");
        fs::write(&short, b"abc").unwrap();
        assert_eq!(read_truncated_excerpt(&short).unwrap(), ("abc".into(), 3));

        let long = dir.0.join("long.txt");
        let data = vec![b'x'; MAX_EXCERPT_BYTES + 1234];
        fs::write(&long, &data).unwrap();
        let (text, len) = read_truncated_excerpt(&long).unwrap();
        assert_eq!(len, (MAX_EXCERPT_BYTES + 1234) as u64);
        assert!(text.contains("1234 bytes left out"));
    }
}
