//! Computer lifecycle on the Linux host: creation, disk provisioning, starting, inspection,
//! status reporting, and per-agent request preparation.
//!
//! Security invariants:
//! - Guest `/work` disks are never mounted by the host; provisioning runs inside throwaway `make` VM.
//! - Inherited `conversations/` trees reject any symlink before copying and before moving `native/`.
//! - Per-agent trace files live under isolated `runs/{run}/trace/{agent}/` subdirectories.
//! - `/srv/lab/next` fails closed on corrupt contents instead of resetting run IDs to 1.
//! - `start_run` grants `0660 computers:agents` on `vsock` via pinned `O_PATH | O_NOFOLLOW`
//!   socket-inode verification (zero symlink TOCTOU) and reads `console` via `O_NOFOLLOW`.

use crate::{daemons::connect_guest_vsock, lab};
use lab_primitives::{
    constants::{LAB_RUNTIME_ROOT, LAB_STATE_ROOT, MAX_DEFINITION_BYTES},
    io::{
        create_new_nofollow, exec_checked, fsync_dir, invalid_data_error, io_error,
        open_regular_nofollow, path_to_str, unix_timestamp_secs_f64, write_file_atomic,
    },
    schema::{
        agent_cli_memory_budget_mb, build_exclude_file, computer_id, disk_size_bytes,
        format_agent_environment_summary, format_machine_env, format_systemd_limits_conf,
        validate_definition, validate_exclude_list, vm_memory_budget_mb,
    },
    validate::{is_valid_run_name, parse_run_number},
};
use serde_json::{json, Map, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    os::{
        fd::AsRawFd,
        unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt},
    },
    path::{Path, PathBuf},
    process::Command,
    sync::Arc,
};

pub fn state_path(path: &str) -> PathBuf {
    Path::new(LAB_STATE_ROOT).join(path)
}

fn verify_tree_has_no_symlinks(path: &Path) -> io::Result<()> {
    let meta = fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() {
        return Err(invalid_data_error(format!(
            "symlink not allowed in inherited conversations: {}",
            path.display()
        )));
    }
    if meta.is_dir() {
        for entry in fs::read_dir(path)? {
            verify_tree_has_no_symlinks(&entry?.path())?;
        }
    }
    Ok(())
}

fn chmod_tree_group_rw_reject_symlinks(path: &Path) -> io::Result<()> {
    let meta = fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() {
        return Err(invalid_data_error(format!(
            "symlink not allowed in run directory: {}",
            path.display()
        )));
    }
    if meta.is_dir() {
        fs::set_permissions(path, fs::Permissions::from_mode(0o770))?;
        for entry in fs::read_dir(path)? {
            chmod_tree_group_rw_reject_symlinks(&entry?.path())?;
        }
    } else if meta.is_file() {
        let exec = meta.permissions().mode() & 0o100 != 0;
        let mode = if exec { 0o770 } else { 0o660 };
        fs::set_permissions(path, fs::Permissions::from_mode(mode))?;
    }
    Ok(())
}

/// Acquires the global `/srv/lab/.lock` exclusive flock (retrying on `EINTR`).
pub fn acquire_lab_lock() -> io::Result<File> {
    let file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(state_path(".lock"))?;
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

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum RequestState {
    Running,
    Finished,
    Failed(i64),
    Unknown,
}

#[derive(Clone, Debug)]
pub struct ComputerRun {
    pub run: String,
    pub active: bool,
    /// Whether `share@{run}` was on at the time of the scan.
    pub share_active: bool,
    pub definition: Arc<Value>,
    pub agents: BTreeMap<String, Vec<RequestState>>,
}

impl ComputerRun {
    /// Returns true iff every declared agent received all of its requests and every request exited 0.
    pub fn is_complete(&self) -> bool {
        self.agents.iter().all(|(a, reqs)| {
            let expected = self.definition["agents"][a]["requests"]
                .as_array()
                .map_or(0, Vec::len);
            reqs.len() == expected && reqs.iter().all(|r| *r == RequestState::Finished)
        })
    }
}

pub fn is_run_complete(run: &ComputerRun) -> bool {
    run.is_complete()
}

/// Typed specification returned by `prepare_agent_request` for `lab ask`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgentRequestSpec {
    pub cli: String,
    pub model: String,
    pub effort: String,
    pub continues: bool,
    pub minutes: Option<u64>,
    pub about: String,
}

/// Queries systemd once for every active or reloading `computer@*`, `agent-*` and `share@*` unit.
pub fn list_active_systemd_units() -> io::Result<BTreeSet<String>> {
    let units = Command::new("systemctl")
        .args([
            "list-units",
            "--plain",
            "--no-legend",
            "--full",
            "--state=active,reloading",
            "computer@*",
            "agent-*",
            "share@*",
        ])
        .output()?;
    if !units.status.success() {
        return Err(io_error("systemd doesn't say what is on"));
    }
    Ok(String::from_utf8_lossy(&units.stdout)
        .lines()
        .filter_map(|l| {
            l.split_whitespace()
                .next()?
                .strip_suffix(".service")
                .map(Into::into)
        })
        .collect())
}

pub fn inspect_run(run: &str) -> io::Result<ComputerRun> {
    inspect_run_with_units(run, &list_active_systemd_units()?)
}

pub fn inspect_run_with_units(
    run: &str,
    active_units: &BTreeSet<String>,
) -> io::Result<ComputerRun> {
    inspect_run_in(&state_path("runs"), run, active_units)
}

fn inspect_run_in(
    runs_dir: &Path,
    run: &str,
    active_units: &BTreeSet<String>,
) -> io::Result<ComputerRun> {
    let dir = runs_dir.join(run);
    let mut manifest = open_regular_nofollow(&dir.join("manifest.json"))?;
    let definition = Arc::new(read_manifest_definition(&mut manifest)?);
    Ok(observe_run(&dir, run, definition, active_units))
}

fn read_manifest_definition(manifest: &mut File) -> io::Result<Value> {
    let mut bytes = Vec::new();
    manifest.read_to_end(&mut bytes)?;
    let mut m: Value = serde_json::from_slice(&bytes)?;
    Ok(m["definition"].take())
}

/// Reads everything about a run that can change after its creation. Never cached.
fn observe_run(
    dir: &Path,
    run: &str,
    definition: Arc<Value>,
    active_units: &BTreeSet<String>,
) -> ComputerRun {
    let mut agents = BTreeMap::new();
    for a in definition["agents"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(a, _)| a)
    {
        let mut requests = Vec::new();
        while dir
            .join(format!("conversations/{a}/{}-prompt.txt", requests.len() + 1))
            .exists()
        {
            let n = requests.len() + 1;
            let open = active_units.contains(&format!("agent-{run}-{a}-{n}"));
            let exit_path = dir.join(format!("trace/{a}/{a}-{n}.exit"));
            requests.push(
                match fs::read_to_string(&exit_path).map(|s| s.trim().parse::<i64>()) {
                    Ok(Ok(0)) => RequestState::Finished,
                    Ok(Ok(code)) => RequestState::Failed(code),
                    _ if open => RequestState::Running,
                    _ => RequestState::Unknown,
                },
            );
        }
        agents.insert(a.clone(), requests);
    }
    ComputerRun {
        run: run.into(),
        active: active_units.contains(&format!("computer@{run}")),
        share_active: active_units.contains(&format!("share@{run}")),
        definition,
        agents,
    }
}

/// Identity of an open manifest. Any replacement, rename or in-place write changes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ManifestIdentity {
    dev: u64,
    ino: u64,
    size: u64,
    mtime: (i64, i64),
    ctime: (i64, i64),
}

impl ManifestIdentity {
    fn of(manifest: &File) -> io::Result<Self> {
        let m = manifest.metadata()?;
        Ok(Self {
            dev: m.dev(),
            ino: m.ino(),
            size: m.size(),
            mtime: (m.mtime(), m.mtime_nsec()),
            ctime: (m.ctime(), m.ctime_nsec()),
        })
    }
}

struct IndexedManifest {
    identity: ManifestIdentity,
    computer_id: String,
    definition: Arc<Value>,
}

/// Remembers parsed manifests between scans, because history is long and a manifest is written once.
///
/// Holds only what `manifest.json` says. Every scan reopens each manifest with `O_NOFOLLOW` and
/// reparses it unless its identity is unchanged; discards, requests, exits and units are always read
/// afresh. Bounded by the runs seen in the last scan.
#[derive(Default)]
pub struct RunIndex {
    manifests: BTreeMap<String, IndexedManifest>,
}

impl RunIndex {
    /// Lists every non-discarded computer run, keyed by content-addressed `computer_id`.
    pub fn scan(&mut self) -> io::Result<BTreeMap<String, ComputerRun>> {
        self.scan_in(&state_path("runs"), &list_active_systemd_units()?)
    }

    fn scan_in(
        &mut self,
        runs_dir: &Path,
        active_units: &BTreeSet<String>,
    ) -> io::Result<BTreeMap<String, ComputerRun>> {
        let mut found = BTreeMap::new();
        // Entries move across only when seen again, so runs that are gone are forgotten.
        let mut known = std::mem::take(&mut self.manifests);
        for entry in fs::read_dir(runs_dir)? {
            let entry = entry?;
            let dir = entry.path();
            if dir.join("discarded").exists() {
                continue;
            }
            let name = entry
                .file_name()
                .into_string()
                .map_err(|_| io_error("not a run"))?;
            if !is_valid_run_name(&name) {
                continue;
            }
            let mut file = open_regular_nofollow(&dir.join("manifest.json"))?;
            // Taken before reading: a write during the read makes the next scan reparse.
            let identity = ManifestIdentity::of(&file)?;
            let manifest = match known.remove(&name) {
                Some(m) if m.identity == identity => m,
                _ => {
                    let definition = Arc::new(read_manifest_definition(&mut file)?);
                    IndexedManifest {
                        identity,
                        computer_id: computer_id(&definition),
                        definition,
                    }
                }
            };
            let c = observe_run(&dir, &name, Arc::clone(&manifest.definition), active_units);
            found.insert(manifest.computer_id.clone(), c);
            self.manifests.insert(name, manifest);
        }
        Ok(found)
    }
}

/// Lists every non-discarded computer run once, keyed by content-addressed `computer_id`.
pub fn list_runs() -> io::Result<BTreeMap<String, ComputerRun>> {
    RunIndex::default().scan()
}

pub fn slice_memory_max_mb(slice: &str) -> io::Result<u64> {
    let max = Command::new("systemctl")
        .args(["show", "-P", "MemoryMax", slice])
        .output()?;
    if !max.status.success() {
        return Err(io_error(format!("{slice} could not be queried")));
    }
    let max: u64 = String::from_utf8_lossy(&max.stdout)
        .trim()
        .parse()
        .map_err(|_| io_error(format!("{slice} has no limit")))?;
    Ok(max >> 20)
}

/// MiB promised to the computers that are on, in `lab.slice` and `agents.slice`.
/// Reads only the active runs, and refuses to guess when one of them has no readable manifest.
fn promised_memory_mb(runs_dir: &Path, active_units: &BTreeSet<String>) -> io::Result<(u64, u64)> {
    let (mut vm_mb, mut agents_mb) = (0u64, 0u64);
    for run in active_units
        .iter()
        .filter_map(|u| u.strip_prefix("computer@"))
        .filter(|run| is_valid_run_name(run))
    {
        let c = inspect_run_in(runs_dir, run, active_units)
            .map_err(|e| io_error(format!("{run} is on but its memory is not known: {e}")))?;
        vm_mb = vm_mb.saturating_add(vm_memory_budget_mb(&c.definition));
        agents_mb = agents_mb.saturating_add(agent_cli_memory_budget_mb(&c.definition));
    }
    Ok((vm_mb, agents_mb))
}

/// Aggregates recorded `trace/used-*.json` cgroup usage across every start of a computer.
pub fn aggregate_run_resource_usage(dir: &Path) -> Option<Value> {
    let each: Vec<Value> = fs::read_dir(dir.join("trace"))
        .ok()?
        .filter_map(|e| Some(e.ok()?.path()))
        .filter(|p| {
            p.file_name()
                .is_some_and(|n| n.to_string_lossy().starts_with("used-"))
        })
        .filter_map(|p| serde_json::from_str(&fs::read_to_string(p).ok()?).ok())
        .collect();
    let cpu_seconds: f64 = each.iter().filter_map(|v| v["cpu_seconds"].as_f64()).sum();
    let memory_mb = each.iter().filter_map(|v| v["memory_mb"].as_u64()).max()?;
    Some(json!({
        "cpu_seconds": (cpu_seconds * 1000.0).round() / 1000.0,
        "memory_mb": memory_mb,
    }))
}

/// Extracts the last assistant text excerpt from the tail of a JSONL conversation file.
pub fn extract_last_agent_message(path: &Path) -> Option<String> {
    fn extract_text(v: &Value) -> Option<&str> {
        match v {
            Value::Object(o) => o
                .get("text")
                .and_then(Value::as_str)
                .or_else(|| o.values().rev().find_map(extract_text)),
            Value::Array(a) => a.iter().rev().find_map(extract_text),
            _ => None,
        }
    }
    let mut f = open_regular_nofollow(path).ok()?;
    let n = f.metadata().ok()?.len();
    f.seek(SeekFrom::Start(n.saturating_sub(1 << 16))).ok()?;
    let mut bytes = Vec::new();
    f.read_to_end(&mut bytes).ok()?;
    String::from_utf8_lossy(&bytes)
        .lines()
        .rev()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .find_map(|v| {
            extract_text(&v).map(|t| {
                t.split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .chars()
                    .take(160)
                    .collect()
            })
        })
}

/// Returns structured status for every non-discarded computer run.
pub fn collect_runs_status() -> io::Result<Value> {
    let _lock = acquire_lab_lock()?;
    Ok(list_runs()?
        .into_iter()
        .map(|(id, c)| {
            let dir = state_path("runs").join(&c.run);
            let agents: Map<String, Value> = c
                .agents
                .iter()
                .map(|(a, reqs)| {
                    let commands = fs::read_to_string(dir.join(format!("trace/{a}/{a}.jsonl")))
                        .map_or(0, |t| t.matches("\"event\":\"invoke\"").count());
                    let said = if reqs.is_empty() {
                        None
                    } else {
                        extract_last_agent_message(
                            &dir.join(format!("conversations/{a}/{}.jsonl", reqs.len())),
                        )
                    };
                    (
                        a.clone(),
                        json!({
                            "cli": c.definition["agents"][a]["cli"],
                            "commands": commands,
                            "said": said,
                            "asked": c.definition["agents"][a]["requests"].as_array().map_or(0, Vec::len),
                            "requests": reqs.iter().map(|r| match r {
                                RequestState::Running => json!("running"),
                                RequestState::Finished => json!("finished"),
                                RequestState::Failed(code) => json!(code),
                                RequestState::Unknown => json!("unknown"),
                            }).collect::<Vec<_>>(),
                        }),
                    )
                })
                .collect();
            json!({
                "id": id,
                "run": c.run,
                "active": c.active,
                "agents": agents,
                "minutes": c.definition["minutes"],
                "memory": c.definition["memory"],
                "began": fs::metadata(dir.join("trace/kernel.txt"))
                    .and_then(|m| m.created())
                    .ok()
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|d| d.as_secs()),
                "used": aggregate_run_resource_usage(&dir),
            })
        })
        .collect())
}

/// Stages declared `work` files (inline strings, nested directories, or `/nix/store/` paths).
pub fn stage_work_files(dir: &Path, files: &Map<String, Value>) -> io::Result<()> {
    for (name, v) in files {
        let to = dir.join(name);
        if to.symlink_metadata().is_ok() {
            return Err(io_error(format!("{name} is already there")));
        }
        match v {
            Value::Object(inner) => {
                fs::create_dir(&to)?;
                stage_work_files(&to, inner)?;
            }
            Value::String(s)
                if s.starts_with("/nix/store/") && !s.contains(['\n', ' ']) && !s.contains("..") =>
            {
                exec_checked(
                    "cp",
                    [
                        "-rT",
                        "--no-dereference",
                        "--reflink=auto",
                        "--preserve=mode,links",
                        s.as_str(),
                        path_to_str(&to)?,
                    ],
                )?;
                exec_checked("chmod", ["-R", "u+w", path_to_str(&to)?])?;
            }
            Value::String(s) => fs::write(&to, s)?,
            _ => unreachable!("definition already validated"),
        }
    }
    Ok(())
}

fn allocate_run_id_in(next_path: &Path) -> io::Result<String> {
    let n: u32 = match open_regular_nofollow(next_path) {
        Ok(mut f) => {
            let mut text = String::new();
            f.read_to_string(&mut text)?;
            let trimmed = text.trim();
            let parsed = trimmed.parse::<u32>().map_err(|_| {
                invalid_data_error(format!(
                    "corrupt run counter {}: {trimmed:?}",
                    next_path.display()
                ))
            })?;
            if parsed == 0 {
                return Err(invalid_data_error(format!(
                    "corrupt run counter {}: 0 is invalid",
                    next_path.display()
                )));
            }
            parsed
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => 1,
        Err(e) => return Err(e),
    };
    if n > 9999 {
        return Err(io_error("out of run numbers"));
    }
    write_file_atomic(next_path, format!("{}\n", n + 1).as_bytes())?;
    Ok(format!("r{n:04}"))
}

/// Allocates the next permanent `rNNNN` run ID, failing closed if `/srv/lab/next` is corrupt.
pub fn allocate_run_id() -> io::Result<String> {
    allocate_run_id_in(&state_path("next"))
}

/// Provisions `work.img` inside the throwaway `make` VM so the host never mounts untrusted disks.
pub fn provision_work_disk(
    new: &Path,
    files: &Map<String, Value>,
    old: Option<&Path>,
    folder: &str,
    exclude: &[String],
) -> io::Result<()> {
    let (given, tar, parent) = (
        new.join("given"),
        new.join("given.tar"),
        new.join("parent.img"),
    );
    let work_dir = given.join("work");
    fs::create_dir_all(&work_dir)?;
    stage_work_files(&work_dir, files)?;
    let exclude_body = build_exclude_file(folder, exclude)?;
    fs::write(given.join("exclude"), exclude_body)?;
    exec_checked(
        "tar",
        [
            "-C",
            path_to_str(&given)?,
            "--sort=name",
            "--owner=4000",
            "--group=4000",
            "-cf",
            path_to_str(&tar)?,
            "exclude",
            "work",
        ],
    )?;
    fs::remove_dir_all(&given)?;
    match old {
        Some(p) => exec_checked(
            "cp",
            ["--reflink=always", path_to_str(p)?, path_to_str(&parent)?],
        )?,
        None => File::create(&parent)?.set_len(1 << 20)?,
    }
    write_file_atomic(
        &new.join("machine"),
        format!("FOLDER={}\n", if old.is_some() { folder } else { "" }).as_bytes(),
    )?;
    let console = new.join("console");
    File::create(&console)?;
    for f in [&new.join("work.img"), &tar, &parent, &console] {
        exec_checked("chown", ["computers:computers", path_to_str(f)?])?;
    }
    let made = exec_checked("systemctl", ["start", "make"]);
    let said = read_console_tail(&console, 1 << 20).unwrap_or_default();
    if made.is_err() || !said.lines().any(|l| l.trim() == "MADE") {
        return Err(io_error(format!(
            "could not make its disk: {}",
            said.lines().rev().take(5).collect::<Vec<_>>().join(" / ")
        )));
    }
    for f in [&tar, &parent, &new.join("machine"), &console] {
        fs::remove_file(f)?;
    }
    Ok(())
}

fn read_console_tail(path: &Path, max_bytes: u64) -> io::Result<String> {
    let mut f = open_regular_nofollow(path)?;
    let len = f.metadata()?.len();
    let start = len.saturating_sub(max_bytes);
    f.seek(SeekFrom::Start(start))?;
    let mut buf = Vec::new();
    f.take(max_bytes).read_to_end(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn inherit_conversations_from(old: &Path, new: &Path, d: &Value) -> io::Result<()> {
    let mut manifest_bytes = Vec::new();
    open_regular_nofollow(&old.with_file_name("manifest.json"))?
        .read_to_end(&mut manifest_bytes)?;
    let from: Value = serde_json::from_slice(&manifest_bytes)?;
    for (a, v) in d["agents"].as_object().unwrap() {
        if from["definition"]["agents"][a]["cli"] != v["cli"] {
            return Err(io_error(format!(
                "there is no conversation for {a} to continue"
            )));
        }
    }
    // Reject any symlink in the parent conversation tree BEFORE copying.
    verify_tree_has_no_symlinks(old)?;
    for entry in fs::read_dir(old)? {
        let entry = entry?;
        let to = new.join(entry.file_name());
        fs::create_dir(&to)?;
        exec_checked(
            "cp",
            [
                "-aT",
                "--reflink=always",
                path_to_str(&entry.path())?,
                path_to_str(&to.join("before"))?,
            ],
        )?;
        // Double-check the copied subtree contains zero symlinks.
        verify_tree_has_no_symlinks(&to.join("before"))?;
        let native = to.join("before/native");
        if native.exists() {
            fs::rename(&native, to.join("native"))?;
        }
    }
    Ok(())
}

/// Creates a computer atomically from its JSON definition; idempotent by content-addressed ID.
pub fn create_run(input: impl Read) -> io::Result<String> {
    create_run_indexed(input, &mut RunIndex::default())
}

/// `create_run` for a caller that scans repeatedly and keeps its `index`.
pub fn create_run_indexed(input: impl Read, index: &mut RunIndex) -> io::Result<String> {
    let mut given = String::new();
    input.take(MAX_DEFINITION_BYTES).read_to_string(&mut given)?;
    let d: Value = serde_json::from_str(&given)?;
    validate_definition(&d)?;
    let _lock = acquire_lab_lock()?;
    let known = index.scan()?;
    if let Some(c) = known.get(&computer_id(&d)) {
        return Ok(c.run.clone());
    }
    let i = &d["inherits"];
    let parent = match (i["computer"].as_str(), i["snapshot"].as_str()) {
        (Some(p), _) => {
            let p = known
                .get(p)
                .ok_or_else(|| io_error("the computer it inherits from does not exist"))?;
            if p.active || !is_run_complete(p) {
                return Err(io_error(format!(
                    "{} has not ended. Inherit from a snapshot of it instead",
                    p.run
                )));
            }
            Some(state_path("runs").join(&p.run))
        }
        (_, Some(s)) => Some(state_path("snapshots").join(s))
            .filter(|p| p.join("manifest.json").exists())
            .map_or_else(|| Err(io_error(format!("no snapshot {s}"))), |p| Ok(Some(p)))?,
        _ => None,
    };
    let exclude: Vec<String> = i
        .get("exclude")
        .map(validate_exclude_list)
        .transpose()?
        .unwrap_or_default();
    let name = allocate_run_id()?;
    let new = state_path("building");
    exec_checked("systemctl", ["stop", "make"])?;
    if new.exists() {
        fs::remove_dir_all(&new)?;
    }
    fs::create_dir(&new)?;
    let (disk, folder) = (
        new.join("work.img"),
        d["inherits"]["folder"].as_str().unwrap_or("."),
    );
    let old = parent.as_ref().map(|p| p.join("work.img"));
    File::create(&disk)?.set_len(disk_size_bytes(&d))?;
    provision_work_disk(&new, d["work"].as_object().unwrap(), old.as_deref(), folder, &exclude)?;
    for dir in ["conversations", "trace"] {
        fs::create_dir(new.join(dir))?;
    }
    if d["conversation"] == true {
        inherit_conversations_from(
            &parent.as_ref().unwrap().join("conversations"),
            &new.join("conversations"),
            &d,
        )?;
    }
    // Create isolated per-agent trace directories under `trace/{agent}` (mode 0700).
    let trace_root = new.join("trace");
    for agent_name in d["agents"].as_object().into_iter().flatten().map(|(a, _)| a) {
        let agent_trace = trace_root.join(agent_name);
        fs::create_dir(&agent_trace)?;
    }
    exec_checked(
        "chown",
        [
            "-R",
            "agents:agents",
            path_to_str(&new.join("conversations"))?,
            path_to_str(&trace_root)?,
        ],
    )?;
    chmod_tree_group_rw_reject_symlinks(&new.join("conversations"))?;
    fs::set_permissions(&trace_root, fs::Permissions::from_mode(0o770))?;
    for agent_name in d["agents"].as_object().into_iter().flatten().map(|(a, _)| a) {
        fs::set_permissions(trace_root.join(agent_name), fs::Permissions::from_mode(0o700))?;
    }
    exec_checked("chown", ["computers:computers", path_to_str(&disk)?])?;
    exec_checked("chmod", ["0600", path_to_str(&disk)?])?;
    write_file_atomic(
        &new.join("manifest.json"),
        format!(
            "{}\n",
            json!({
                "id": computer_id(&d),
                "run": name,
                "created": unix_timestamp_secs_f64(),
                "parent": parent.as_ref().and_then(|p| p.file_name()).and_then(|n| n.to_str()),
                "system": fs::read_link("/run/current-system").ok(),
                "definition": d
            })
        )
        .as_bytes(),
    )?;
    exec_checked("sync", ["-f", LAB_STATE_ROOT])?;
    fs::rename(&new, state_path("runs").join(&name))?;
    fsync_dir(&state_path("runs"))?;
    Ok(name)
}

/// Grants `computers:agents` `0660` access to `{run_dir}/vsock` without following any symlink.
/// Pins the socket inode via `openat(dir_fd, "vsock", O_PATH | O_NOFOLLOW | O_CLOEXEC)`, verifies
/// `S_IFSOCK` and `st_uid == computers`, and mutates only that pinned inode via `AT_EMPTY_PATH`
/// and `/proc/self/fd/{fd}`.
#[cfg(target_os = "linux")]
fn grant_agents_vsock_access(run_dir: &Path) -> io::Result<()> {
    use std::ffi::CString;
    use std::os::fd::{FromRawFd, OwnedFd};

    let computers_uid = lab::lookup_uid("computers")?;
    let agents_gid = lab::lookup_gid("agents")?;

    let dir_c = CString::new(path_to_str(run_dir)?).map_err(|_| io_error("bad runtime path"))?;
    // SAFETY: valid CString; owned fd closed via OwnedFd.
    let dir_raw = unsafe {
        libc::open(
            dir_c.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if dir_raw < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: dir_raw >= 0 is a freshly opened valid fd.
    let dir_fd = unsafe { OwnedFd::from_raw_fd(dir_raw) };

    let vsock_c = CString::new("vsock").unwrap();
    // SAFETY: dir_fd is valid; O_PATH | O_NOFOLLOW pins the exact entry without following symlinks.
    let sock_raw = unsafe {
        libc::openat(
            dir_fd.as_raw_fd(),
            vsock_c.as_ptr(),
            libc::O_PATH | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if sock_raw < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: sock_raw >= 0 is a freshly opened valid fd.
    let sock_fd = unsafe { OwnedFd::from_raw_fd(sock_raw) };

    // SAFETY: zero-initialized stat struct filled by fstat on valid sock_fd.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(sock_fd.as_raw_fd(), &mut st) } != 0 {
        return Err(io::Error::last_os_error());
    }
    if (st.st_mode & libc::S_IFMT) != libc::S_IFSOCK {
        return Err(invalid_data_error("vsock path is not a Unix domain socket"));
    }
    if st.st_uid != computers_uid {
        return Err(invalid_data_error(
            "vsock socket is not owned by computers user",
        ));
    }

    let empty = CString::new("").unwrap();
    // SAFETY: AT_EMPTY_PATH operates directly on the pinned O_PATH socket inode.
    if unsafe {
        libc::fchownat(
            sock_fd.as_raw_fd(),
            empty.as_ptr(),
            computers_uid,
            agents_gid,
            libc::AT_EMPTY_PATH,
        )
    } != 0
    {
        return Err(io::Error::last_os_error());
    }
    let proc_fd = CString::new(format!("/proc/self/fd/{}", sock_fd.as_raw_fd())).unwrap();
    // SAFETY: /proc/self/fd/{fd} resolves directly to the pinned O_PATH socket inode on Linux.
    if unsafe { libc::chmod(proc_fd.as_ptr(), 0o660) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn grant_agents_vsock_access(_run_dir: &Path) -> io::Result<()> {
    Ok(())
}

/// Starts a computer VM when slice memory budgets permit. Returns `Ok(false)` when full.
pub fn start_run(run_name: &str) -> io::Result<bool> {
    let _lock = acquire_lab_lock()?;
    let active_units = list_active_systemd_units()?;
    let c = inspect_run_with_units(run_name, &active_units)?;
    if c.active {
        return Ok(true);
    }
    // The lab lock is held, so no other computer can start between this count and our start.
    let (vm_promised, agents_promised) = promised_memory_mb(&state_path("runs"), &active_units)?;
    if vm_memory_budget_mb(&c.definition)
        > slice_memory_max_mb("lab.slice")?.saturating_sub(vm_promised)
        || agent_cli_memory_budget_mb(&c.definition)
            > slice_memory_max_mb("agents.slice")?.saturating_sub(agents_promised)
    {
        return Ok(false);
    }
    let d = &c.definition;
    let n = parse_run_number(run_name)?;
    let unit = PathBuf::from(format!("/run/systemd/system/computer@{run_name}.service.d"));
    fs::create_dir_all(&unit)?;
    write_file_atomic(
        &unit.join("limits.conf"),
        format_systemd_limits_conf(d).as_bytes(),
    )?;
    let jobs = state_path("jobs").join(run_name);
    fs::create_dir_all(&jobs)?;
    write_file_atomic(&jobs.join("limit"), d["inkling"].to_string().as_bytes())?;
    exec_checked("chown", ["agents:agents", path_to_str(&jobs)?])?;
    exec_checked("chmod", ["0770", path_to_str(&jobs)?])?;
    let scratch = state_path("runs").join(run_name).join("scratch.img");
    if !scratch.exists() {
        File::create(&scratch)?.set_len(disk_size_bytes(d))?;
    }
    exec_checked("chown", ["computers:computers", path_to_str(&scratch)?])?;
    exec_checked("chmod", ["0600", path_to_str(&scratch)?])?;
    let lines = Path::new(LAB_RUNTIME_ROOT).join(run_name);
    fs::create_dir(&lines)?;
    write_file_atomic(&lines.join("machine"), format_machine_env(d, n).as_bytes())?;
    exec_checked("chown", ["computers:agents", path_to_str(&lines)?])?;
    exec_checked("chmod", ["0750", path_to_str(&lines)?])?;
    exec_checked("systemctl", ["daemon-reload"])?;
    exec_checked("systemctl", ["start", &format!("computer@{run_name}")])?;

    // Wait for guest readiness, then grant `0660 computers:agents` on the pinned vsock inode.
    let (socket, console) = (lines.join("vsock"), lines.join("console"));
    let began = std::time::Instant::now();
    while began.elapsed().as_secs() < 30 {
        if connect_guest_vsock(path_to_str(&socket)?, 1).is_ok() {
            grant_agents_vsock_access(&lines)?;
            return Ok(true);
        }
        if !list_active_systemd_units()?.contains(&format!("computer@{run_name}")) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    let said = read_console_tail(&console, 8192).unwrap_or_default();
    let last_lines = said
        .lines()
        .rev()
        .take(5)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect::<Vec<_>>()
        .join("\n");
    Err(io_error(format!("{run_name} did not start: {last_lines}")))
}

/// Records request `n` for `agent` by atomically writing `{n}-prompt.txt` (`O_CREAT|O_EXCL|O_NOFOLLOW`).
/// Caller holds `acquire_lab_lock()`.
pub fn prepare_agent_request(
    run_name: &str,
    agent: &str,
    n: usize,
) -> io::Result<AgentRequestSpec> {
    let c = inspect_run(run_name)?;
    let d = &c.definition;
    let asked = c
        .agents
        .get(agent)
        .ok_or_else(|| io_error("no such agent"))?;
    let a = &d["agents"][agent];
    let request = n
        .checked_sub(1)
        .and_then(|i| a["requests"][i].as_str())
        .ok_or_else(|| io_error("no such request"))?;
    if !c.active {
        return Err(io_error(format!("{run_name} is not running")));
    }
    if asked.len() != n - 1 || asked.iter().any(|r| *r != RequestState::Finished) {
        return Err(io_error(
            "an agent is given its requests once, in order, each after the last has finished",
        ));
    }
    let agents_uid = lab::lookup_uid("agents")?;
    let agents_gid = lab::lookup_gid("agents")?;

    let conv_root = state_path("runs").join(run_name).join("conversations");
    let folder = conv_root.join(agent);
    match fs::symlink_metadata(&folder) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return Err(invalid_data_error(format!(
                    "conversation path is not a directory: {}",
                    folder.display()
                )));
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            fs::create_dir(&folder)?;
            let dir_fd = OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
                .open(&folder)?;
            // SAFETY: valid open directory fd owned by `dir_fd`.
            unsafe {
                if libc::fchown(dir_fd.as_raw_fd(), agents_uid, agents_gid) != 0 {
                    return Err(io::Error::last_os_error());
                }
                if libc::fchmod(dir_fd.as_raw_fd(), 0o770 as libc::mode_t) != 0 {
                    return Err(io::Error::last_os_error());
                }
            }
        }
        Err(e) => return Err(e),
    }

    let prompt_path = folder.join(format!("{n}-prompt.txt"));
    let mut f = create_new_nofollow(&prompt_path, 0o640)?;
    f.write_all(request.as_bytes())?;
    // SAFETY: valid open file fd owned by `f`.
    unsafe {
        if libc::fchown(f.as_raw_fd(), agents_uid, agents_gid) != 0 {
            return Err(io::Error::last_os_error());
        }
        if libc::fchmod(f.as_raw_fd(), 0o640 as libc::mode_t) != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    f.sync_all()?;
    fsync_dir(&folder)?;

    let continues = n > 1 || d["conversation"] == true;
    let others: Vec<_> = c
        .agents
        .keys()
        .filter(|b| *b != agent)
        .map(String::as_str)
        .collect();
    let about = format_agent_environment_summary(d, agent, &others);
    let field = |k: &str| a[k].as_str().unwrap_or("none").to_owned();
    Ok(AgentRequestSpec {
        cli: field("cli"),
        model: field("model"),
        effort: field("effort"),
        continues,
        minutes: d["minutes"].as_u64(),
        about,
    })
}

/// Newline-delimited CLI wrapper around `prepare_agent_request` for `lab-host ask`.
pub fn prepare_agent_request_lines(run_name: &str, agent: &str, n: usize) -> io::Result<String> {
    let _lock = acquire_lab_lock()?;
    let s = prepare_agent_request(run_name, agent, n)?;
    Ok([
        s.cli,
        s.model,
        s.effort,
        if s.continues { "yes" } else { "no" }.to_owned(),
        s.minutes
            .map_or_else(|| "none".to_owned(), |m| m.to_string()),
        s.about,
    ]
    .join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "lab-host-computer-{label}-{}-{seq}",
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
    fn allocate_run_id_fails_closed_on_corrupt_next_file() {
        let dir = TempDir::new("next-id");
        let next = dir.0.join("next");

        // Missing file initializes at r0001 and advances to 2.
        assert_eq!(allocate_run_id_in(&next).unwrap(), "r0001");
        assert_eq!(fs::read_to_string(&next).unwrap(), "2\n");
        assert_eq!(allocate_run_id_in(&next).unwrap(), "r0002");

        // Corrupt values must fail closed with InvalidData (NEVER reset to 1!).
        for bad in ["", "   \n", "0\n", "-1\n", "not-a-number\n"] {
            fs::write(&next, bad).unwrap();
            let err = allocate_run_id_in(&next).unwrap_err();
            assert_eq!(
                err.kind(),
                io::ErrorKind::InvalidData,
                "expected InvalidData for {bad:?}, got {err}"
            );
        }

        // Exhaustion (> 9999) must fail.
        fs::write(&next, "10000\n").unwrap();
        assert!(allocate_run_id_in(&next).is_err());

        // Symlink at `next` must fail closed.
        let real = dir.0.join("real");
        fs::write(&real, "5\n").unwrap();
        fs::remove_file(&next).unwrap();
        symlink(&real, &next).unwrap();
        assert!(allocate_run_id_in(&next).is_err());
    }

    #[test]
    fn inherit_conversations_rejects_symlinks_anywhere_in_tree() {
        let dir = TempDir::new("inherit-symlink");
        let parent_dir = dir.0.join("parent");
        let old_conv = parent_dir.join("conversations");
        let new_conv = dir.0.join("child/conversations");
        fs::create_dir_all(old_conv.join("a/native/claude")).unwrap();
        fs::create_dir_all(&new_conv).unwrap();

        let def = json!({
            "agents": {
                "a": { "cli": "claude", "model": "m", "effort": "high", "requests": ["hi"] }
            }
        });
        fs::write(
            parent_dir.join("manifest.json"),
            json!({"definition": def}).to_string(),
        )
        .unwrap();

        // Plant a symlink inside native/claude.
        symlink("/etc/passwd", old_conv.join("a/native/claude/evil")).unwrap();

        let err = inherit_conversations_from(&old_conv, &new_conv, &def).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(!new_conv.join("a").exists());
    }

    #[test]
    fn read_console_tail_rejects_symlinks_and_reads_tail() {
        let dir = TempDir::new("console-tail");
        let console = dir.0.join("console");
        fs::write(&console, "line1\nline2\nMADE\n").unwrap();
        assert_eq!(read_console_tail(&console, 1024).unwrap(), "line1\nline2\nMADE\n");

        let link = dir.0.join("console-link");
        symlink(&console, &link).unwrap();
        assert!(read_console_tail(&link, 1024).is_err());
    }

    /// Writes a run as `create_run` leaves it: one shell agent that was asked once.
    fn write_run(runs: &Path, run: &str, memory: u64, exit: Option<&str>) {
        let dir = runs.join(run);
        fs::create_dir_all(dir.join("conversations/a")).unwrap();
        fs::create_dir_all(dir.join("trace/a")).unwrap();
        let definition = json!({
            "memory": memory,
            "agents": {"a": {"cli": "claude", "requests": [run]}},
        });
        fs::write(dir.join("manifest.json"), json!({"definition": definition}).to_string()).unwrap();
        fs::write(dir.join("conversations/a/1-prompt.txt"), run).unwrap();
        if let Some(code) = exit {
            fs::write(dir.join("trace/a/a-1.exit"), code).unwrap();
        }
    }

    fn units(names: &[&str]) -> BTreeSet<String> {
        names.iter().map(|n| (*n).to_owned()).collect()
    }

    /// What an index that has already scanned says now, by run name; checked against a fresh one.
    fn rescan(
        index: &mut RunIndex,
        runs: &Path,
        on: &BTreeSet<String>,
    ) -> BTreeMap<String, ComputerRun> {
        let by_run = |found: BTreeMap<String, ComputerRun>| -> BTreeMap<String, ComputerRun> {
            found.into_values().map(|c| (c.run.clone(), c)).collect()
        };
        let warm = index.scan_in(runs, on).unwrap();
        let fresh = RunIndex::default().scan_in(runs, on).unwrap();
        assert_eq!(format!("{warm:?}"), format!("{fresh:?}"));
        by_run(warm)
    }

    #[test]
    fn run_index_sees_every_change_after_its_first_scan() {
        let tmp = TempDir::new("index-changes");
        let runs = &tmp.0;
        for (run, exit) in [("r0001", Some("0")), ("r0002", None), ("r0003", Some("0"))] {
            write_run(runs, run, 1, exit);
        }
        let mut index = RunIndex::default();
        let on = units(&["computer@r0002", "share@r0002", "agent-r0002-a-1"]);
        let first = rescan(&mut index, runs, &on);
        assert!(first["r0002"].active && first["r0002"].share_active);
        assert!(!first["r0001"].active && !first["r0001"].share_active);
        assert_eq!(first["r0002"].agents["a"], [RequestState::Running]);

        // A unit that went off without leaving an exit code.
        let off = units(&[]);
        let now = rescan(&mut index, runs, &off);
        assert!(!now["r0002"].active && !now["r0002"].share_active);
        assert_eq!(now["r0002"].agents["a"], [RequestState::Unknown]);

        // An exit file that appeared, then changed.
        for (code, state) in [("0", RequestState::Finished), ("7", RequestState::Failed(7))] {
            fs::write(runs.join("r0002/trace/a/a-1.exit"), code).unwrap();
            assert_eq!(rescan(&mut index, runs, &off)["r0002"].agents["a"], [state]);
        }

        // A new request.
        fs::write(runs.join("r0001/conversations/a/2-prompt.txt"), "more").unwrap();
        assert_eq!(rescan(&mut index, runs, &off)["r0001"].agents["a"].len(), 2);

        // A discarded run, whose manifest is then forgotten.
        fs::write(runs.join("r0003/discarded"), "").unwrap();
        assert!(!rescan(&mut index, runs, &off).contains_key("r0003"));
        assert_eq!(index.manifests.len(), 2);

        // A run that is gone.
        fs::remove_dir_all(runs.join("r0001")).unwrap();
        assert_eq!(rescan(&mut index, runs, &off).len(), 1);
        assert_eq!(index.manifests.len(), 1);
    }

    #[test]
    fn run_index_rereads_changed_manifests_and_rejects_symlinks() {
        let tmp = TempDir::new("index-manifests");
        let runs = &tmp.0;
        write_run(runs, "r0001", 1, None);
        let manifest = runs.join("r0001/manifest.json");
        let mut index = RunIndex::default();
        let memory = |index: &mut RunIndex| {
            rescan(index, runs, &units(&[]))["r0001"].definition["memory"].clone()
        };
        assert_eq!(memory(&mut index), 1);
        let original = fs::metadata(&manifest).unwrap();
        let edited = |n: u64| {
            let text = fs::read_to_string(&manifest).unwrap();
            let old = text.split("\"memory\":").nth(1).unwrap()[..1].to_owned();
            text.replace(&format!("\"memory\":{old}"), &format!("\"memory\":{n}"))
        };
        let restore_mtime = |path: &Path| {
            let f = OpenOptions::new().write(true).open(path).unwrap();
            f.set_modified(original.modified().unwrap()).unwrap();
        };

        // Same inode, same size, same mtime: only ctime tells.
        fs::write(&manifest, edited(2)).unwrap();
        restore_mtime(&manifest);
        let now = fs::metadata(&manifest).unwrap();
        assert_eq!((now.ino(), now.size()), (original.ino(), original.size()));
        assert_eq!(now.modified().unwrap(), original.modified().unwrap());
        assert_eq!(memory(&mut index), 2);

        // Another file renamed over it.
        let other = runs.join("r0001/other");
        fs::write(&other, edited(3)).unwrap();
        restore_mtime(&other);
        fs::rename(&other, &manifest).unwrap();
        assert_eq!(memory(&mut index), 3);

        // A symlink to the very file that is remembered.
        fs::rename(&manifest, &other).unwrap();
        symlink(&other, &manifest).unwrap();
        assert!(index.scan_in(runs, &units(&[])).is_err());
    }

    #[test]
    fn promised_memory_counts_every_computer_that_is_on() {
        let tmp = TempDir::new("promised");
        let runs = &tmp.0;
        for (run, memory) in [("r0001", 1), ("r0002", 2), ("r0003", 4), ("r0004", 8)] {
            write_run(runs, run, memory, None);
        }
        // Memory is held until the unit is off, whatever is said about the run.
        fs::write(runs.join("r0002/discarded"), "").unwrap();
        let on = units(&["computer@r0001", "computer@r0002", "computer@r0003", "agent-r0004-a-1"]);
        let each = |gb: u64| vm_memory_budget_mb(&json!({"memory": gb}));
        let cli = agent_cli_memory_budget_mb(&json!({"agents": {"a": {"cli": "claude"}}}));
        assert_eq!(
            promised_memory_mb(runs, &on).unwrap(),
            (each(1) + each(2) + each(4), 3 * cli)
        );
        assert_eq!(promised_memory_mb(runs, &units(&[])).unwrap(), (0, 0));

        fs::remove_file(runs.join("r0003/manifest.json")).unwrap();
        assert!(promised_memory_mb(runs, &on).is_err());
    }
}
