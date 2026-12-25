//! What a computer leaves as evidence, and the list that pins it.
//!
//! `evidence.sha256` names every file of `manifest.json`, `trace/`, `conversations/`, and (when
//! present) `jobs/` with its SHA-256, as `shasum -a 256 -c` / `sha256sum -c` reads it. It is
//! written once the computer is off, and a plan records its hash as what the computer came to.
//! Turning the computer on again removes it, for then its files may change. Disks aren't listed:
//! Btrfs checks them, and what a child inherits is in its own manifest.

use lab_primitives::{
    hash::{encode_hex, sha256_reader},
    io::{
        fsync_dir, invalid_data_error, open_regular_nofollow, write_file_atomic,
        write_file_atomic_with,
    },
    validate::is_valid_hex16,
};
use std::{
    collections::BTreeSet,
    fmt::Write as _,
    fs, io,
    path::{Path, PathBuf},
};

pub const SEAL: &str = "evidence.sha256";

/// Atomically copies any validated `{job_id}.request` files from `jobs_dir` (`/srv/lab/jobs/{run}`)
/// into `run_dir/jobs/`. Idempotent and safe when `jobs_dir` does not exist or has no requests.
pub fn preserve_job_requests(jobs_dir: &Path, run_dir: &Path) -> io::Result<()> {
    match fs::symlink_metadata(jobs_dir) {
        Ok(meta) if meta.file_type().is_dir() => {}
        Ok(_) => {
            return Err(invalid_data_error(format!(
                "jobs path is not a directory: {}",
                jobs_dir.display()
            )));
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    }

    let mut requests = Vec::new();
    for entry in fs::read_dir(jobs_dir)? {
        let entry = entry?;
        let fname = entry.file_name();
        let Some(name_str) = fname.to_str() else {
            continue;
        };
        let Some(stem) = name_str.strip_suffix(".request") else {
            continue;
        };
        if !is_valid_hex16(stem) {
            continue;
        }
        if !entry.file_type()?.is_file() {
            return Err(invalid_data_error(format!(
                "not a plain file: {}",
                entry.path().display()
            )));
        }
        requests.push(name_str.to_owned());
    }
    if requests.is_empty() {
        return Ok(());
    }
    requests.sort();

    let dst_dir = run_dir.join("jobs");
    match fs::symlink_metadata(&dst_dir) {
        Ok(meta) if meta.file_type().is_dir() => {}
        Ok(_) => {
            return Err(invalid_data_error(format!(
                "run jobs path is not a directory: {}",
                dst_dir.display()
            )));
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            fs::create_dir(&dst_dir)?;
            fsync_dir(run_dir)?;
        }
        Err(e) => return Err(e),
    }

    for name in requests {
        let dst = dst_dir.join(&name);
        match fs::symlink_metadata(&dst) {
            Ok(meta) if meta.file_type().is_file() => continue,
            Ok(_) => {
                return Err(invalid_data_error(format!(
                    "not a plain file: {}",
                    dst.display()
                )));
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        let mut src = open_regular_nofollow(&jobs_dir.join(&name))?;
        write_file_atomic_with(&dst, |out| {
            io::copy(&mut src, out)?;
            Ok(())
        })?;
    }
    fsync_dir(&dst_dir)
}

/// Lists the evidence of a computer that is off, and returns the hash of that list.
pub fn seal(run_dir: &Path) -> io::Result<String> {
    if !is_as_sealed(run_dir)? {
        let list = list(run_dir)?;
        make_durable(run_dir, &list)?;
        write_file_atomic(&run_dir.join(SEAL), list.as_bytes())?;
    }
    Ok(encode_hex(&sha256_reader(fs::File::open(run_dir.join(SEAL))?)?))
}

/// Makes sure that a power cut can't take back what the seal is about to say. Most of these files were
/// written by programs that don't sync them.
fn make_durable(run_dir: &Path, list: &str) -> io::Result<()> {
    let mut dirs = BTreeSet::new();
    for path in list.lines().filter_map(|l| l.split_once("  ")).map(|(_, name)| run_dir.join(name)) {
        open_regular_nofollow(&path)?.sync_all()?;
        dirs.extend(path.ancestors().skip(1).take_while(|d| d.starts_with(run_dir)).map(Path::to_owned));
    }
    dirs.iter().try_for_each(|dir| fsync_dir(dir))
}

/// Fsyncs every regular file and directory under `root` (bottom-up, never following symlinks),
/// making a newly created or cloned run/snapshot tree durable without a filesystem-wide `syncfs`.
pub fn fsync_tree(root: &Path) -> io::Result<()> {
    let meta = fs::symlink_metadata(root)?;
    if meta.file_type().is_symlink() {
        return Ok(());
    }
    if meta.is_file() {
        return open_regular_nofollow(root)?.sync_all();
    }
    if !meta.is_dir() {
        return Ok(());
    }
    let mut stack = vec![root.to_path_buf()];
    let mut dirs = Vec::new();
    while let Some(dir) = stack.pop() {
        dirs.push(dir.clone());
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let kind = entry.file_type()?;
            if kind.is_dir() {
                stack.push(entry.path());
            } else if kind.is_file() {
                open_regular_nofollow(&entry.path())?.sync_all()?;
            }
        }
    }
    for dir in dirs.into_iter().rev() {
        fsync_dir(&dir)?;
    }
    Ok(())
}

/// Whether there is a seal. Its files not being what it says is an error.
pub fn is_as_sealed(run_dir: &Path) -> io::Result<bool> {
    let sealed = match fs::read_to_string(run_dir.join(SEAL)) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        sealed => sealed?,
    };
    let now = list(run_dir)?;
    if let Some(line) = sealed.lines().find(|l| !now.lines().any(|n| n == *l)) {
        return Err(invalid_data_error(format!("changed or missing since it was sealed: {line}")));
    }
    if now != sealed {
        return Err(invalid_data_error("a file was added since the evidence was sealed"));
    }
    Ok(true)
}

/// One line per file, sorted by path.
fn list(run_dir: &Path) -> io::Result<String> {
    let mut files = vec![PathBuf::from("manifest.json")];
    for dir in ["conversations", "trace"] {
        find_files(run_dir, Path::new(dir), &mut files)?;
    }
    match fs::symlink_metadata(run_dir.join("jobs")) {
        Ok(meta) if meta.file_type().is_dir() => {
            find_files(run_dir, Path::new("jobs"), &mut files)?;
        }
        Ok(_) => {
            return Err(invalid_data_error("not a plain file: \"jobs\""));
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    files.sort();
    let mut lines = String::new();
    for path in files {
        let name = path.to_str().filter(|n| !n.contains(|c: char| c.is_control() || c == '\\'));
        let name = name.ok_or_else(|| invalid_data_error(format!("cannot list {path:?}")))?;
        let hash = sha256_reader(open_regular_nofollow(&run_dir.join(&path))?)?;
        let _ = writeln!(lines, "{}  {name}", encode_hex(&hash));
    }
    Ok(lines)
}

fn find_files(run_dir: &Path, dir: &Path, found: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in fs::read_dir(run_dir.join(dir))? {
        let entry = entry?;
        let (path, kind) = (dir.join(entry.file_name()), entry.file_type()?);
        if kind.is_dir() {
            find_files(run_dir, &path, found)?;
        } else if kind.is_file() {
            found.push(path);
        } else {
            return Err(invalid_data_error(format!("not a plain file: {path:?}")));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    struct TempDir(PathBuf);
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn run_dir(name: &str) -> TempDir {
        let unique = format!("lab-host-evidence-{name}-{}", std::process::id());
        let dir = TempDir(std::env::temp_dir().join(unique));
        for (path, text) in [
            ("manifest.json", "{}"),
            ("trace/kernel.txt", "TRACE_STATUS OK\nTRACE_EOF\n"),
            ("trace/a.jsonl", "{\"invoke\": 1}\n"),
            ("trace/a/a-1.exit", "0"),
            ("conversations/a/1.jsonl", "said"),
            ("conversations/a/native/claude/x.jsonl", "native"),
        ] {
            fs::create_dir_all(dir.0.join(path).parent().unwrap()).unwrap();
            fs::write(dir.0.join(path), text).unwrap();
        }
        dir
    }

    #[test]
    fn a_seal_shows_every_change() {
        let dir = run_dir("seal");
        let hash = seal(&dir.0).unwrap();
        assert_eq!(seal(&dir.0).unwrap(), hash, "sealing again changes nothing");
        let files: Vec<PathBuf> = {
            let mut f = vec!["manifest.json".into()];
            find_files(&dir.0, Path::new("trace"), &mut f).unwrap();
            find_files(&dir.0, Path::new("conversations"), &mut f).unwrap();
            f
        };
        assert_eq!(files.len(), 6);
        for file in files {
            let (path, was) = (dir.0.join(&file), fs::read(dir.0.join(&file)).unwrap());
            let mut flipped = was.clone();
            flipped[0] ^= 1;
            fs::write(&path, &flipped).unwrap();
            let e = is_as_sealed(&dir.0).unwrap_err().to_string();
            assert!(e.contains(file.to_str().unwrap()), "{e}");
            assert!(seal(&dir.0).is_err(), "and isn't sealed over");
            fs::remove_file(&path).unwrap();
            assert!(is_as_sealed(&dir.0).is_err());
            fs::write(&path, &was).unwrap();
            assert!(is_as_sealed(&dir.0).unwrap());
        }
        fs::write(dir.0.join("trace/b.jsonl"), "").unwrap();
        assert!(is_as_sealed(&dir.0).unwrap_err().to_string().contains("added"));
        fs::remove_file(dir.0.join("trace/b.jsonl")).unwrap();
        std::os::unix::fs::symlink("kernel.txt", dir.0.join("trace/link")).unwrap();
        assert!(is_as_sealed(&dir.0).unwrap_err().to_string().contains("not a plain file"));
    }

    #[test]
    fn anyone_can_check_a_seal_with_shasum() {
        let dir = run_dir("shasum");
        seal(&dir.0).unwrap();
        let check = || {
            #[cfg(target_os = "macos")]
            let (bin, args): (&str, &[&str]) = ("shasum", &["-a", "256", "-c", "--status", SEAL]);
            #[cfg(not(target_os = "macos"))]
            let (bin, args): (&str, &[&str]) = ("sha256sum", &["-c", "--status", SEAL]);
            let mut c = Command::new(bin);
            c.args(args).current_dir(&dir.0);
            c.status().unwrap().success()
        };
        assert!(check());
        fs::write(dir.0.join("trace/kernel.txt"), "TRACE_STATUS OK\n").unwrap();
        assert!(!check());
    }

    #[test]
    fn sealing_includes_jobs_dir_and_catches_tamper_delete_and_add() {
        let dir = run_dir("seal-jobs");
        fs::create_dir_all(dir.0.join("jobs")).unwrap();
        let job_req = dir.0.join("jobs/0001.request");
        fs::write(&job_req, b"{\"args\":[\"base\",\"probe.py\"],\"bytes\":4}\ndata").unwrap();

        let hash = seal(&dir.0).unwrap();
        let sealed_text = fs::read_to_string(dir.0.join(SEAL)).unwrap();
        assert!(sealed_text.contains("  jobs/0001.request\n"), "{sealed_text}");
        assert_eq!(seal(&dir.0).unwrap(), hash);

        #[cfg(target_os = "macos")]
        let (bin, args): (&str, &[&str]) = ("shasum", &["-a", "256", "-c", "--status", SEAL]);
        #[cfg(not(target_os = "macos"))]
        let (bin, args): (&str, &[&str]) = ("sha256sum", &["-c", "--status", SEAL]);
        assert!(Command::new(bin).args(args).current_dir(&dir.0).status().unwrap().success());

        // Mutate jobs/0001.request -> is_as_sealed fails.
        let orig = fs::read(&job_req).unwrap();
        let mut mutated = orig.clone();
        mutated[0] ^= 1;
        fs::write(&job_req, &mutated).unwrap();
        let err = is_as_sealed(&dir.0).unwrap_err().to_string();
        assert!(err.contains("jobs/0001.request"), "{err}");

        // Delete jobs/0001.request -> is_as_sealed fails.
        fs::remove_file(&job_req).unwrap();
        assert!(is_as_sealed(&dir.0).is_err());

        // Restore -> passes.
        fs::write(&job_req, &orig).unwrap();
        assert!(is_as_sealed(&dir.0).unwrap());

        // Add another file in jobs/ -> is_as_sealed fails.
        let extra = dir.0.join("jobs/0002.request");
        fs::write(&extra, b"extra").unwrap();
        assert!(is_as_sealed(&dir.0).unwrap_err().to_string().contains("added"));
        fs::remove_file(&extra).unwrap();

        // Symlink inside jobs/ -> fails closed.
        std::os::unix::fs::symlink("0001.request", dir.0.join("jobs/link.request")).unwrap();
        assert!(is_as_sealed(&dir.0).unwrap_err().to_string().contains("not a plain file"));
    }

    #[test]
    fn preserve_job_requests_copies_atomically_is_idempotent_and_handles_missing_dir() {
        let dir = run_dir("preserve-jobs");
        let missing_jobs = dir.0.join("no-such-jobs");
        preserve_job_requests(&missing_jobs, &dir.0).unwrap();
        assert!(!dir.0.join("jobs").exists());

        // Jobs dir with only limit / non-request markers creates no empty jobs/ dir.
        let src_jobs = dir.0.join("src-jobs");
        fs::create_dir_all(&src_jobs).unwrap();
        fs::write(src_jobs.join("limit"), b"5\n").unwrap();
        fs::write(src_jobs.join("0123456789abcdef.guest"), b"1\n").unwrap();
        preserve_job_requests(&src_jobs, &dir.0).unwrap();
        assert!(!dir.0.join("jobs").exists());

        // Valid hex16 .request files are copied with exact bytes; non-.request files skipped.
        let req1 = b"{\"args\":[\"base\",\"p1.py\"],\"bytes\":2}\nv1";
        let req2 = b"{\"args\":[\"base\",\"p2.py\"],\"bytes\":2}\nv2";
        fs::write(src_jobs.join("0123456789abcdef.request"), req1).unwrap();
        fs::write(src_jobs.join("fedcba9876543210.request"), req2).unwrap();
        fs::write(src_jobs.join("0123456789abcdef.reply"), b"reply").unwrap();

        preserve_job_requests(&src_jobs, &dir.0).unwrap();
        assert_eq!(fs::read(dir.0.join("jobs/0123456789abcdef.request")).unwrap(), req1);
        assert_eq!(fs::read(dir.0.join("jobs/fedcba9876543210.request")).unwrap(), req2);
        assert!(!dir.0.join("jobs/limit").exists());
        assert!(!dir.0.join("jobs/0123456789abcdef.reply").exists());
        assert!(!dir.0.join("jobs/0123456789abcdef.guest").exists());

        // Idempotent second call succeeds cleanly.
        preserve_job_requests(&src_jobs, &dir.0).unwrap();

        // Symlinked .request in source dir fails closed.
        std::os::unix::fs::symlink(
            src_jobs.join("0123456789abcdef.request"),
            src_jobs.join("aaaaaaaaaaaaaaaa.request"),
        )
        .unwrap();
        assert_eq!(
            preserve_job_requests(&src_jobs, &dir.0).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn fsync_tree_syncs_files_dirs_readonly_and_ignores_symlinks() {
        use std::os::unix::fs::PermissionsExt;

        let dir = run_dir("fsync-tree");
        let ro_file = dir.0.join("readonly.img");
        fs::write(&ro_file, b"image bytes").unwrap();
        fs::set_permissions(&ro_file, fs::Permissions::from_mode(0o444)).unwrap();
        // Dangling symlink must never be followed or cause fsync_tree to fail.
        std::os::unix::fs::symlink("/nonexistent/target", dir.0.join("dangling-link")).unwrap();

        fsync_tree(&dir.0).unwrap();
        fsync_tree(&ro_file).unwrap();
        fsync_tree(&dir.0.join("dangling-link")).unwrap();
        fs::set_permissions(&ro_file, fs::Permissions::from_mode(0o644)).unwrap();
    }
}
