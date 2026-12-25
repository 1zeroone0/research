//! What a computer leaves as evidence, and the list that pins it.
//!
//! `evidence.sha256` names every file of `manifest.json`, `trace/` and `conversations/` with its SHA-256,
//! as `shasum -a 256 -c` / `sha256sum -c` reads it. It is written once the computer is off, and a plan
//! records its hash as what the computer came to. Turning the computer on again removes it, for then its
//! files may change. Disks aren't listed: Btrfs checks them, and what a child inherits is in its own
//! manifest.

use lab_primitives::{
    hash::{encode_hex, sha256_reader},
    io::{invalid_data_error, open_regular_nofollow, write_file_atomic},
};
use std::{
    fmt::Write as _,
    fs, io,
    path::{Path, PathBuf},
};

pub const SEAL: &str = "evidence.sha256";

/// Lists the evidence of a computer that is off, and returns the hash of that list.
pub fn seal(run_dir: &Path) -> io::Result<String> {
    if !is_as_sealed(run_dir)? {
        write_file_atomic(&run_dir.join(SEAL), list(run_dir)?.as_bytes())?;
    }
    Ok(encode_hex(&sha256_reader(fs::File::open(run_dir.join(SEAL))?)?))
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
}
