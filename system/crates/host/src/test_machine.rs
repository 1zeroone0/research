//! A made-up machine on which tests run lab-host as real processes: a folder with the paths of
//! `roots.rs`, and `test_commands.sh` in place of systemd and other commands.
//!
//! lab-host changes what is outside it only through files and those commands. So a test can kill it at
//! any command, or run another lab-host inside one, and nothing depends on timing.
//!
//! No guest boots here: off Linux a computer counts as ready at once, so waiting for its guest is tested
//! only in the VMs (`tests/plans.py`, `tests/boundary-*.py`). And every user is the one running the test.

use serde_json::{json, Value};
use std::{
    env, fs,
    os::unix::fs::symlink,
    path::PathBuf,
    process::{Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
};

const COMMANDS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/test_commands.sh");

/// Memory of a computer from `definition`, in MiB, as `lab.slice` counts it.
pub const COMPUTER_MB: u64 = 1536;

pub struct Machine {
    dir: PathBuf,
    child: String,
}

impl Drop for Machine {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// What a lab-host process said, and whether it ended well.
#[derive(Debug)]
pub struct Said {
    pub ok: bool,
    pub text: String,
}

impl Machine {
    /// `module` is the `module_path!()` of the tests. Their `child` test is what a process runs.
    pub fn new(module: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("lab-host-machine-{}-{n}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        for d in ["srv/lab/runs", "srv/lab/plans", "run/lab", "bin", "on", "queued", "loaded"] {
            fs::create_dir_all(dir.join(d)).unwrap();
        }
        for name in ["systemctl", "systemd-run", "busctl", "tar", "cp", "chown", "sync"] {
            symlink(COMMANDS, dir.join("bin").join(name)).unwrap();
        }
        let (_, path) = module.split_once("::").expect("the crate's name comes first");
        let machine = Self { dir, child: format!("{path}::child") };
        machine.write("rules", "");
        machine.write("room_mb", &(COMPUTER_MB * 4).to_string());
        machine
    }

    pub fn path(&self, file: &str) -> PathBuf {
        self.dir.join(file)
    }

    pub fn write(&self, file: &str, text: &str) {
        fs::write(self.path(file), text).unwrap();
    }

    /// Its content, or nothing if it isn't there.
    pub fn read(&self, file: &str) -> String {
        fs::read_to_string(self.dir.join(file)).unwrap_or_default()
    }

    pub fn list(&self, dir: &str) -> Vec<String> {
        let entries = fs::read_dir(self.dir.join(dir)).unwrap();
        let mut names: Vec<String> =
            entries.map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        names
    }

    /// Starts one lab-host in the background. Caller must wait for or kill it.
    pub fn spawn_lab_host(&self, what: &str) -> std::process::Child {
        let test_binary = env::current_exe().unwrap();
        Command::new(&test_binary)
            .args(["--exact", &self.child, "--ignored", "--nocapture"])
            .current_dir(&self.dir)
            .env("PATH", format!("{}:/usr/bin:/bin", self.dir.join("bin").display()))
            .env("LAB_TEST_DO", what)
            .env("LAB_TEST_BIN", &test_binary)
            .env("LAB_TEST_CHILD", &self.child)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap()
    }

    /// Runs one lab-host to its end, which `rules` may bring about, and does `what` in it.
    pub fn lab_host(&self, what: &str) -> Said {
        let out = self.spawn_lab_host(what).wait_with_output().unwrap();
        let text = [out.stdout, out.stderr].concat();
        Said { ok: out.status.success(), text: String::from_utf8_lossy(&text).into_owned() }
    }

    /// Fails if a rule of the machine was broken.
    pub fn check(&self) {
        let broken = self.read("broken");
        assert!(broken.is_empty(), "{broken}");
    }
}

/// For a `child` test: does what this process is for, if it was started by `lab_host`.
pub fn be_a_child(act: impl FnOnce(&[&str]) -> std::io::Result<String>) {
    let Ok(what) = env::var("LAB_TEST_DO") else { return };
    let words: Vec<&str> = what.split(' ').collect();
    match act(&words) {
        Ok(said) => {
            println!("said: {said}");
            std::process::exit(0);
        }
        Err(e) => {
            println!("failed: {e}");
            std::process::exit(1);
        }
    }
}

/// A computer with one agent, `a`, that gets `requests` requests.
pub fn definition(sample: u64, requests: usize) -> Value {
    json!({
        "agents": {"a": {"cli": "shell", "model": "none", "effort": "none", "requests": vec!["go"; requests]}},
        "conversation": false,
        "disk": 1,
        "inherits": null,
        "inkling": 0,
        "memory": 1,
        "minutes": 30,
        "network": "none",
        "processors": 1,
        "sample": sample,
        "work": {}
    })
}
