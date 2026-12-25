//! Computer lifecycle on the Linux host: creation, disk provisioning, starting, inspection,
//! status reporting, and per-agent request preparation.
//!
//! Security invariants:
//! - Guest `/work` disks are never mounted by the host; provisioning runs inside throwaway `make` VM.
//! - Inherited `conversations/` trees reject any symlink before copying and before moving `native/`.
//! - Per-agent trace files live under isolated `runs/{run}/trace/{agent}/` subdirectories.
//! - `/srv/lab/next` fails closed on corrupt contents instead of resetting run IDs to 1.
//! - Several computers are made and booted at once. Of a launch, the lab lock covers only what
//!   computers share: run IDs, one run per computer ID, a parent's disk while it is copied, and the
//!   promise of memory. It is also held to record and start a request, for `lab status`, and while a
//!   run is snapshotted, archived or discarded. It is not held while a disk is filled or a guest boots.
//! - `start_run` starts nothing until systemd itself reports the memory and processor limits.
//! - `start_run` grants `0660 computers:agents` on `vsock` via pinned `O_PATH | O_NOFOLLOW`
//!   socket-inode verification (zero symlink TOCTOU) and reads `console` via `O_NOFOLLOW`.

use crate::{
    daemons::connect_guest_vsock,
    evidence, lab,
    owner::PlanOwner,
    roots::{LAB_RUNTIME_ROOT, LAB_STATE_ROOT, SYSTEMD_RUNTIME_UNITS},
};
use lab_primitives::{
    constants::MAX_DEFINITION_BYTES,
    io::{
        create_new_nofollow, exec_checked, fsync_dir, invalid_data_error, io_error,
        open_regular_nofollow, path_to_str, unix_timestamp_secs_f64, write_file_atomic,
    },
    schema::{
        agent_cli_memory_budget_mb, build_exclude_file, computer_id, disk_size_bytes,
        format_agent_environment_summary, format_machine_env, format_systemd_limits_conf,
        run_ipv4_slot, systemd_limits, validate_definition, validate_exclude_list,
        vm_memory_budget_mb, RequestState, SYSTEMD_LIMIT_PROPERTIES,
    },
    validate::{is_valid_run_name, parse_run_number, MAX_RUN_NUMBER},
};
use rules::Start;
use serde_json::{json, Map, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    os::{
        fd::AsRawFd,
        unix::fs::{chown, MetadataExt, OpenOptionsExt, PermissionsExt},
    },
    path::{Path, PathBuf},
    process::Command,
    sync::{Arc, Mutex, PoisonError},
    thread,
    time::{Duration, Instant},
};

/// Computers that can be put together at once. `make.slice` in `computers.nix` has room for as many.
pub const BUILD_SLOTS: usize = 8;
const BUILD_SLOT_POLL: Duration = Duration::from_millis(50);
const GUEST_BOOT_TIMEOUT: Duration = Duration::from_secs(30);
const GUEST_BOOT_POLL: Duration = Duration::from_millis(50);
/// How often a guest that doesn't answer yet is checked for having died. Every launch would ask
/// systemd, which is what launches wait for.
const GUEST_DEATH_POLL: Duration = Duration::from_secs(1);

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

/// A file on which this process holds the exclusive flock.
struct Flock(File);

impl Drop for Flock {
    /// Closing the file isn't enough: a command that another thread is just starting has a copy of its
    /// descriptor until it runs, and the lock would last as long.
    fn drop(&mut self) {
        // SAFETY: `flock` on a valid descriptor owned exclusively by `self.0`.
        unsafe { libc::flock(self.0.as_raw_fd(), libc::LOCK_UN) };
    }
}

fn lock_file(path: &Path, flags: libc::c_int) -> io::Result<Option<Flock>> {
    let mut opts = OpenOptions::new();
    opts.write(true).create(true).truncate(false);
    lock(opts.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC).open(path)?, flags)
}

/// Takes the exclusive flock of `file` (retrying on `EINTR`), which ends with the `Flock` or us.
/// With `LOCK_NB`, returns `None` when another holds it.
fn lock(file: File, flags: libc::c_int) -> io::Result<Option<Flock>> {
    loop {
        // SAFETY: `flock` on a valid descriptor owned exclusively by `file`.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | flags) } == 0 {
            return Ok(Some(Flock(file)));
        }
        let err = io::Error::last_os_error();
        match err.raw_os_error() {
            Some(libc::EINTR) => continue,
            Some(libc::EWOULDBLOCK) => return Ok(None),
            _ => return Err(err),
        }
    }
}

/// Acquires the global `/srv/lab/.lock` exclusive flock. Every launch needs it, so hold it briefly;
/// `lab snapshot` and `lab archive` can't, and hold it for as long as they copy.
pub fn acquire_lab_lock() -> io::Result<impl Drop> {
    lock_file(&state_path(".lock"), 0)?.ok_or_else(|| io_error("a blocking lock was refused"))
}

/// Lets one process at a time stop a computer, seal its evidence or turn it on. A second stop, which may
/// be late, then sees what the first left, and doesn't hit a computer that someone turned on in between.
/// Take it after the lab lock, if both are needed.
pub fn acquire_run_lock(run_name: &str) -> io::Result<impl Drop> {
    let run_dir = File::open(state_path("runs").join(run_name))?;
    lock(run_dir, 0)?.ok_or_else(|| io_error("a blocking lock was refused"))
}

/// One of `BUILD_SLOTS` places, `building/{n}`, where a computer is put together by `make@{n}`
/// before it appears whole in `runs/`. If its holder dies, the next one clears what it left.
struct BuildSlot {
    dir: PathBuf,
    make_unit: String,
    _lock: Flock,
}

impl BuildSlot {
    /// Waits for a free slot and empties it.
    fn acquire() -> io::Result<Self> {
        let building = state_path("building");
        fs::create_dir_all(&building)?;
        let (n, _lock) = loop {
            if let Some(free) = Self::lock_free_slot(&building)? {
                break free;
            }
            thread::sleep(BUILD_SLOT_POLL);
        };
        let slot = Self {
            dir: building.join(n.to_string()),
            make_unit: format!("make@{n}"),
            _lock,
        };
        if slot.dir.symlink_metadata().is_ok() {
            // Its last holder was killed, and may have left its machine running on these very files.
            exec_checked("systemctl", ["stop", &slot.make_unit])?;
            slot.clear()?;
        }
        fs::create_dir(&slot.dir)?;
        Ok(slot)
    }

    /// Prefers one that a killed holder left something in, so that nothing stays there for long.
    fn lock_free_slot(building: &Path) -> io::Result<Option<(usize, Flock)>> {
        let has_dir = |n: &usize| building.join(n.to_string()).symlink_metadata().is_ok();
        let (used, empty): (Vec<usize>, Vec<usize>) = (0..BUILD_SLOTS).partition(has_dir);
        for n in used.into_iter().chain(empty) {
            if let Some(lock) = lock_file(&building.join(format!("{n}.lock")), libc::LOCK_NB)? {
                return Ok(Some((n, lock)));
            }
        }
        Ok(None)
    }

    fn clear(&self) -> io::Result<()> {
        match fs::remove_dir_all(&self.dir) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        }
    }
}

impl Drop for BuildSlot {
    /// Does nothing after success: the directory is the run by then. The lock is let go after this.
    fn drop(&mut self) {
        let _ = self.clear();
    }
}

#[derive(Clone, Debug)]
pub struct ComputerRun {
    pub run: String,
    pub active: bool,
    /// Whether `share@{run}` was on when the units were listed.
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
#[derive(Clone, Debug, PartialEq)]
pub struct AgentRequestSpec {
    pub cli: String,
    pub model: String,
    pub effort: String,
    pub continues: bool,
    pub minutes: Option<u64>,
    pub about: String,
    pub sample: u64,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub max_tokens: Option<u64>,
    pub seed: Option<u64>,
}

/// Queries systemd once for every active, reloading, or deactivating `computer@*`, `agent-*` and `share@*` unit.
pub fn list_active_systemd_units() -> io::Result<BTreeSet<String>> {
    Ok(list_systemd_units(
        "active,reloading,deactivating",
        &["computer@*", "agent-*", "share@*"],
    )?
    .into_keys()
    .collect())
}

/// The loaded units that match, each with its active state: "active", "deactivating", ...
fn list_systemd_units(states: &str, patterns: &[&str]) -> io::Result<BTreeMap<String, String>> {
    let units = Command::new("systemctl")
        .args(["list-units", "--plain", "--no-legend", "--full"])
        .arg(format!("--state={states}"))
        .args(patterns)
        .output()?;
    if !units.status.success() {
        return Err(io_error("systemd doesn't say what is on"));
    }
    Ok(parse_unit_states(&String::from_utf8_lossy(&units.stdout)))
}

/// Parses `systemctl list-units --plain --no-legend`: UNIT LOAD ACTIVE SUB DESCRIPTION.
fn parse_unit_states(text: &str) -> BTreeMap<String, String> {
    text.lines()
        .filter_map(|l| {
            let mut columns = l.split_whitespace();
            let unit = columns.next()?.strip_suffix(".service")?;
            Some((unit.to_owned(), columns.nth(1)?.to_owned()))
        })
        .collect()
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

/// Where the trace of an agent is. Runs made before each agent had a folder of its own, which are still
/// inherited from and reused, have all of it in `trace/`. New ones have the folder from the start.
fn agent_trace_dir(run_dir: &Path, agent: &str) -> PathBuf {
    let own = run_dir.join("trace").join(agent);
    if own.is_dir() { own } else { run_dir.join("trace") }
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
        let (mut requests, trace) = (Vec::new(), agent_trace_dir(dir, a));
        while dir
            .join(format!("conversations/{a}/{}-prompt.txt", requests.len() + 1))
            .exists()
        {
            let n = requests.len() + 1;
            let open = active_units.contains(&format!("agent-{run}-{a}-{n}"));
            let exit_path = trace.join(format!("{a}-{n}.exit"));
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

impl IndexedManifest {
    /// Opens the manifest of the run in `dir`, and parses it unless `known` is that very file.
    fn open(dir: &Path, known: Option<Self>) -> io::Result<Self> {
        let mut file = open_regular_nofollow(&dir.join("manifest.json"))?;
        // Taken before reading: a write during the read makes the next scan reparse.
        let identity = ManifestIdentity::of(&file)?;
        if let Some(known) = known.filter(|m| m.identity == identity) {
            return Ok(known);
        }
        let definition = Arc::new(read_manifest_definition(&mut file)?);
        Ok(Self {
            identity,
            computer_id: computer_id(&definition),
            definition,
        })
    }
}

/// Remembers parsed manifests, because history is long and a manifest is written once.
///
/// Holds only what `manifest.json` says. Each look at a run, in a scan of them all or on its own with
/// `inspect_one`, reopens its manifest with `O_NOFOLLOW` and reparses it unless its identity is
/// unchanged; discards, requests, exits and units are always read afresh. A scan forgets the runs that
/// are gone.
#[derive(Default)]
pub struct RunIndex {
    manifests: BTreeMap<String, IndexedManifest>,
}

impl RunIndex {
    /// Inspects one known run without scanning the rest of `runs/`. Returns `Ok(None)` if it is
    /// missing or discarded. Reuses the cached manifest when unchanged on disk.
    pub fn inspect_one(
        &mut self,
        run: &str,
        active_units: &BTreeSet<String>,
    ) -> io::Result<Option<(String, ComputerRun)>> {
        self.inspect_one_in(&state_path("runs"), run, active_units)
    }

    fn inspect_one_in(
        &mut self,
        runs_dir: &Path,
        run: &str,
        active_units: &BTreeSet<String>,
    ) -> io::Result<Option<(String, ComputerRun)>> {
        let dir = runs_dir.join(run);
        if dir.join("discarded").exists() {
            self.manifests.remove(run);
            return Ok(None);
        }
        let manifest = match IndexedManifest::open(&dir, self.manifests.remove(run)) {
            Ok(m) => m,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        let cid = manifest.computer_id.clone();
        let c = observe_run(&dir, run, Arc::clone(&manifest.definition), active_units);
        self.manifests.insert(run.to_owned(), manifest);
        Ok(Some((cid, c)))
    }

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
            let manifest = IndexedManifest::open(&dir, known.remove(&name))?;
            let c = observe_run(&dir, &name, Arc::clone(&manifest.definition), active_units);
            found.insert(manifest.computer_id.clone(), c);
            self.manifests.insert(name, manifest);
        }
        Ok(found)
    }

    /// The name of the run that computer `id` was made as, if it was made and not discarded.
    ///
    /// Much cheaper than a scan, because the lab lock is held around it: of the runs already
    /// remembered it opens only those said to be `id`, and it reads the manifests of new ones.
    ///
    /// Any new run without a readable manifest is an error, except `ours`, which the caller is making.
    pub fn find(&mut self, id: &str, ours: Option<&str>) -> io::Result<Option<String>> {
        self.find_in(&state_path("runs"), id, ours)
    }

    fn find_in(
        &mut self,
        runs_dir: &Path,
        id: &str,
        ours: Option<&str>,
    ) -> io::Result<Option<String>> {
        let is_discarded = |name: &str| runs_dir.join(name).join("discarded").exists();
        for entry in fs::read_dir(runs_dir)? {
            let entry = entry?;
            let Ok(name) = entry.file_name().into_string() else {
                return Err(io_error("not a run"));
            };
            let is_new = is_valid_run_name(&name) && !self.manifests.contains_key(&name);
            if is_new && ours != Some(name.as_str()) && !is_discarded(&name) {
                let manifest = IndexedManifest::open(&entry.path(), None)?;
                self.manifests.insert(name, manifest);
            }
        }
        let said_to_be: Vec<String> = self
            .manifests
            .iter()
            .filter(|(_, m)| m.computer_id == id)
            .map(|(name, _)| name.clone())
            .collect();
        for name in said_to_be {
            let known = self.manifests.remove(&name);
            let dir = runs_dir.join(&name);
            if !dir.exists() || is_discarded(&name) {
                continue;
            }
            let manifest = IndexedManifest::open(&dir, known)?;
            let is_it = manifest.computer_id == id;
            self.manifests.insert(name.clone(), manifest);
            if is_it {
                return Ok(Some(name));
            }
        }
        Ok(None)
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

/// MiB promised to the computers in `units`, in `lab.slice` and `agents.slice`.
/// Reads only their runs, and refuses to guess when one of them has no readable manifest.
fn promised_memory_mb(runs_dir: &Path, units: &BTreeSet<String>) -> io::Result<(u64, u64)> {
    let (mut vm_mb, mut agents_mb) = (0u64, 0u64);
    for run in units
        .iter()
        .filter_map(|u| u.strip_prefix("computer@"))
        .filter(|run| is_valid_run_name(run))
    {
        let c = inspect_run_in(runs_dir, run, units)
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

/// Returns structured status for every non-discarded computer run. One is "active" once it can be
/// used: it has started, and agents may connect to it.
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
                    let commands = fs::read_to_string(agent_trace_dir(&dir, a).join(format!("{a}.jsonl")))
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
                "active": c.active
                    && is_ready(&Path::new(LAB_RUNTIME_ROOT).join(&c.run)).unwrap_or(true),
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
    if n > MAX_RUN_NUMBER {
        return Err(io_error("out of run numbers"));
    }
    let next = n
        .checked_add(1)
        .ok_or_else(|| io_error("out of run numbers"))?;
    write_file_atomic(next_path, format!("{next}\n").as_bytes())?;
    Ok(format!("r{n:04}"))
}

/// Allocates the next permanent `rNNNN` run ID, failing closed if `/srv/lab/next` is corrupt.
pub fn allocate_run_id() -> io::Result<String> {
    allocate_run_id_in(&state_path("next"))
}

/// Provisions `work.img` inside a throwaway `make@` VM so the host never mounts untrusted disks.
/// `parent.img` is already there. `folder` names what to take from it, if anything.
fn provision_work_disk(
    new: &Path,
    make_unit: &str,
    files: &Map<String, Value>,
    folder: Option<&str>,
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
    let exclude_body = build_exclude_file(folder.unwrap_or("."), exclude)?;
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
    write_file_atomic(
        &new.join("machine"),
        format!("FOLDER={}\n", folder.unwrap_or("")).as_bytes(),
    )?;
    let console = new.join("console");
    File::create(&console)?;
    for f in [&new.join("work.img"), &tar, &parent, &console] {
        give(f, "computers", "computers", 0o600)?;
    }
    let made = exec_checked("systemctl", ["start", make_unit]);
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

fn copy_dir_cow(src: &Path, dst: &Path) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        exec_checked(
            "cp",
            [
                "-aT",
                "--reflink=always",
                path_to_str(src)?,
                path_to_str(dst)?,
            ],
        )
    }
    #[cfg(not(target_os = "linux"))]
    {
        fs::create_dir(dst)?;
        for entry in fs::read_dir(src)? {
            let entry = entry?;
            let from = entry.path();
            let to = dst.join(entry.file_name());
            let kind = entry.file_type()?;
            if kind.is_dir() {
                copy_dir_cow(&from, &to)?;
            } else if kind.is_file() {
                fs::copy(&from, &to)?;
            }
        }
        Ok(())
    }
}

fn inherit_conversations_from(old: &Path, new: &Path, d: &Value) -> io::Result<()> {
    let mut manifest_bytes = Vec::new();
    open_regular_nofollow(&old.with_file_name("manifest.json"))?
        .read_to_end(&mut manifest_bytes)?;
    let from: Value = serde_json::from_slice(&manifest_bytes)?;
    // Reject any symlink in the parent conversation tree BEFORE copying.
    verify_tree_has_no_symlinks(old)?;
    for entry in fs::read_dir(old)? {
        let entry = entry?;
        let to = new.join(entry.file_name());
        fs::create_dir(&to)?;
        copy_dir_cow(&entry.path(), &to.join("before"))?;
        // Double-check the copied subtree contains zero symlinks.
        verify_tree_has_no_symlinks(&to.join("before"))?;
        let same_cli = entry
            .file_name()
            .to_str()
            .and_then(|name| {
                let parent_cli = from["definition"]["agents"]
                    .get(name)?
                    .get("cli")?
                    .as_str()?;
                let child_cli = d["agents"].get(name)?.get("cli")?.as_str()?;
                Some(parent_cli == child_cli)
            })
            .unwrap_or(false);
        let native = to.join("before/native");
        if let Ok(meta) = fs::symlink_metadata(&native) {
            if same_cli && meta.is_dir() {
                fs::rename(&native, to.join("native"))?;
            } else if meta.is_dir() {
                fs::remove_dir_all(&native)?;
            } else {
                fs::remove_file(&native)?;
            }
        }
    }
    Ok(())
}

/// Finds what a definition inherits: the directory of a computer that has ended, or of a snapshot.
fn find_parent(
    d: &Value,
    find: impl Fn(&str) -> io::Result<Option<String>>,
) -> io::Result<Option<PathBuf>> {
    let i = &d["inherits"];
    match (i["computer"].as_str(), i["snapshot"].as_str()) {
        (Some(p), _) => {
            let run = find(p)?
                .ok_or_else(|| io_error("the computer it inherits from does not exist"))?;
            let p = inspect_run(&run)?;
            if p.active && is_run_complete(&p) {
                // Someone turned it on again to look at it.
                let why = format!("{} is on, and is to be inherited from", p.run);
                return Err(io::Error::new(io::ErrorKind::ResourceBusy, why));
            }
            if p.active || !is_run_complete(&p) {
                return Err(io_error(format!(
                    "{} has not ended. Inherit from a snapshot of it instead",
                    p.run
                )));
            }
            // It may still be writing its last files, stopped by someone else. This waits for that.
            exec_checked("systemctl", ["stop", &format!("computer@{run}")])?;
            Ok(Some(state_path("runs").join(&p.run)))
        }
        (_, Some(s)) => {
            let p = state_path("snapshots").join(s);
            if !p.join("manifest.json").exists() {
                return Err(io_error(format!("no snapshot {s}")));
            }
            Ok(Some(p))
        }
        _ => Ok(None),
    }
}

/// Creates a computer atomically from its JSON definition; idempotent by content-addressed ID.
pub fn create_run(input: impl Read) -> io::Result<String> {
    create_run_indexed(input, &Mutex::new(RunIndex::default()))
}

/// `create_run` for a caller that scans repeatedly and keeps its `index`.
///
/// Its disk is made without the lab lock, so others are made at the same time. The lock is taken
/// twice: to take a number and copy the parent's disk, and to let the whole computer appear.
pub fn create_run_indexed(input: impl Read, index: &Mutex<RunIndex>) -> io::Result<String> {
    let mut given = String::new();
    input.take(MAX_DEFINITION_BYTES).read_to_string(&mut given)?;
    let d: Value = serde_json::from_str(&given)?;
    validate_definition(&d)?;
    let id = computer_id(&d);
    let find = |id: &str, ours: Option<&str>| {
        index.lock().unwrap_or_else(PoisonError::into_inner).find(id, ours)
    };
    let exclude: Vec<String> = d["inherits"]
        .get("exclude")
        .map(validate_exclude_list)
        .transpose()?
        .unwrap_or_default();

    let slot = BuildSlot::acquire()?;
    let new = slot.dir.clone();
    let disk = new.join("work.img");
    let (name, parent, old) = {
        // Nothing starts while this is held, so a parent that has ended keeps its disk as it is.
        let _lock = acquire_lab_lock()?;
        if let Some(run) = find(&id, None)? {
            return Ok(run);
        }
        let parent = find_parent(&d, |parent_id| find(parent_id, None))?;
        let old = parent.as_ref().map(|p| p.join("work.img"));
        let parent_copy = new.join("parent.img");
        match &old {
            Some(p) => exec_checked(
                "cp",
                ["--reflink=always", path_to_str(p)?, path_to_str(&parent_copy)?],
            )?,
            None => File::create(&parent_copy)?.set_len(1 << 20)?,
        }
        (allocate_run_id()?, parent, old)
    };
    let folder = old
        .as_ref()
        .map(|_| d["inherits"]["folder"].as_str().unwrap_or("."));
    File::create(&disk)?.set_len(disk_size_bytes(&d))?;
    provision_work_disk(&new, &slot.make_unit, d["work"].as_object().unwrap(), folder, &exclude)?;
    for dir in ["conversations", "trace"] {
        fs::create_dir(new.join(dir))?;
    }
    if d["conversation"] == true {
        // Every request of an ended computer has finished, so its conversations can't change either.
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
    write_file_atomic(
        &new.join("manifest.json"),
        format!(
            "{}\n",
            json!({
                "id": id,
                "run": name,
                "created": unix_timestamp_secs_f64(),
                "parent": parent.as_ref().and_then(|p| p.file_name()).and_then(|n| n.to_str()),
                "system": fs::read_link("/run/current-system").ok(),
                "definition": d
            })
        )
        .as_bytes(),
    )?;
    evidence::fsync_tree(&new)?;
    let _lock = acquire_lab_lock()?;
    if let Some(run) = find(&id, Some(&name))? {
        // Another caller made the same computer meanwhile. There is only ever one.
        return Ok(run);
    }
    fs::rename(&new, state_path("runs").join(&name))?;
    fsync_dir(&state_path("runs"))?;
    Ok(name)
}

/// Pins `{run_dir}/vsock` without following any symlink, and returns its `O_PATH` descriptor and
/// status once it is verified to be a socket owned by `computers`.
#[cfg(target_os = "linux")]
fn pin_guest_vsock(run_dir: &Path) -> io::Result<(std::os::fd::OwnedFd, libc::stat)> {
    use std::ffi::CString;
    use std::os::fd::{FromRawFd, OwnedFd};

    let computers_uid = lab::lookup_uid("computers")?;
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
    Ok((sock_fd, st))
}

/// Grants `computers:agents` `0660` access to `{run_dir}/vsock`, mutating only the pinned inode via
/// `AT_EMPTY_PATH` and `/proc/self/fd/{fd}`. This is the last step of a start: see `is_ready`.
#[cfg(target_os = "linux")]
fn grant_agents_vsock_access(run_dir: &Path) -> io::Result<()> {
    use std::ffi::CString;

    let agents_gid = lab::lookup_gid("agents")?;
    let (sock_fd, st) = pin_guest_vsock(run_dir)?;
    let empty = CString::new("").unwrap();
    // SAFETY: AT_EMPTY_PATH operates directly on the pinned O_PATH socket inode.
    if unsafe {
        libc::fchownat(
            sock_fd.as_raw_fd(),
            empty.as_ptr(),
            st.st_uid,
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

/// Whether the guest has answered and agents were let in. Its mode is set last, so it tells.
#[cfg(target_os = "linux")]
fn is_ready(run_dir: &Path) -> io::Result<bool> {
    let agents_gid = lab::lookup_gid("agents")?;
    match pin_guest_vsock(run_dir) {
        Ok((_, st)) => Ok(st.st_gid == agents_gid && st.st_mode & 0o777 == 0o660),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

#[cfg(not(target_os = "linux"))]
fn grant_agents_vsock_access(_run_dir: &Path) -> io::Result<()> {
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn is_ready(_run_dir: &Path) -> io::Result<bool> {
    Ok(true)
}

/// What came of turning a computer on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Started {
    On,
    NoRoom,
    /// Only for a plan: it was used before. Each request is asked once, so what it came to is final.
    Over,
}

/// Starts a computer VM for a node of a plan, or for a person, when slice memory budgets permit, and
/// waits until its guest answers. If another plan has it on, that is an error of kind `ResourceBusy`.
pub fn start_run(run_name: &str, by: Option<&PlanOwner>) -> io::Result<Started> {
    let started = start_within_memory(run_name, by)?;
    if started == Started::On {
        wait_until_ready(run_name)?;
    }
    Ok(started)
}

/// Promises memory to a computer and starts its unit, both under the lab lock. From then on the
/// unit itself holds the promise, so the guest boots without the lock.
fn start_within_memory(run_name: &str, by: Option<&PlanOwner>) -> io::Result<Started> {
    let _lock = acquire_lab_lock()?;
    let run_dir = state_path("runs").join(run_name);
    if run_dir.join("discarded").exists() {
        return Err(io_error(format!("{run_name} was discarded")));
    }
    let computers = computers_with_memory()?;
    let unit = format!("computer@{run_name}");
    let holding: BTreeSet<String> = computers.into_keys().collect();
    let runs_dir = state_path("runs");
    let (vm_promised, agents_promised) = promised_memory_mb(&runs_dir, &holding)?;
    let c = inspect_run_in(&runs_dir, run_name, &holding)?;
    if lab::has_runtime_dir(run_name) && !holding.contains(&unit) {
        lab::stop_run(run_name, None)?; // it ended by itself, and what served it is still there
    }
    let on = lab::has_runtime_dir(run_name);
    let was_used = c.is_complete() || c.agents.values().any(|r| !r.is_empty());
    if by.is_some() && was_used && !on {
        return Ok(Started::Over);
    }
    let d = &c.definition;
    let room = vm_memory_budget_mb(d)
        <= slice_memory_max_mb("lab.slice")?.saturating_sub(vm_promised)
        && agent_cli_memory_budget_mb(d)
            <= slice_memory_max_mb("agents.slice")?.saturating_sub(agents_promised);
    let owner = PlanOwner::read(&run_dir)?;
    // A person may use any computer that is on.
    let mine = by.is_none_or(|by| owner.as_ref().is_some_and(|o| o.plan_id == by.plan_id));
    match rules::start(on, mine, room) {
        Start::Go => {}
        Start::Ours => return Ok(Started::On),
        Start::NoRoom => return Ok(Started::NoRoom),
        Start::Busy => {
            let whom = owner.map_or_else(|| "a person".to_owned(), |o| format!("plan {}", o.plan_id));
            return Err(io::Error::new(
                io::ErrorKind::ResourceBusy,
                format!("{run_name} is on for {whom}"),
            ));
        }
    }
    let n = parse_run_number(run_name)?;
    if d["network"] == "internet" {
        if let Some(other) = active_ipv4_collision(
            &runs_dir,
            Path::new(LAB_RUNTIME_ROOT),
            &holding,
            run_name,
            n,
        )? {
            return Err(io::Error::new(
                io::ErrorKind::ResourceBusy,
                format!("{run_name} shares IPv4 address with active {other}"),
            ));
        }
    }
    // Doesn't wait for it: whoever seals a lot of evidence would hold up every launch meanwhile.
    let _not_while_sealing = lock(File::open(&run_dir)?, libc::LOCK_NB)?.ok_or_else(|| {
        let why = format!("{run_name} is being stopped or its evidence sealed. Try again");
        io::Error::new(io::ErrorKind::ResourceBusy, why)
    })?;
    match fs::remove_file(run_dir.join(evidence::SEAL)) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
        _ => {} // its files may change from now on. The next line makes this durable
    }
    PlanOwner::replace(&run_dir, by)?; // before it counts as on
    let jobs = state_path("jobs").join(run_name);
    fs::create_dir_all(&jobs)?;
    write_file_atomic(&jobs.join("limit"), d["inkling"].to_string().as_bytes())?;
    give(&jobs, "agents", "agents", 0o770)?;
    let scratch = run_dir.join("scratch.img");
    // Each time, for the last start may have been cut off between the two.
    let mut create = OpenOptions::new();
    create.write(true).create(true).truncate(false).custom_flags(libc::O_NOFOLLOW);
    create.open(&scratch)?.set_len(disk_size_bytes(d))?;
    give(&scratch, "computers", "computers", 0o600)?;
    let lines = Path::new(LAB_RUNTIME_ROOT).join(run_name);
    fs::create_dir(&lines)?;
    write_file_atomic(&lines.join("machine"), format_machine_env(d, n).as_bytes())?;
    give(&lines, "computers", "agents", 0o750)?;
    set_unit_limits(run_name, d)?;
    exec_checked("systemctl", ["start", &unit])?;
    Ok(Started::On)
}

/// Returns the name of another simultaneously active/on internet computer that maps to the same
/// wrapped `/30` subnet (`run_num % 16384`), if any. Caller holds the lab lock.
fn active_ipv4_collision(
    runs_dir: &Path,
    runtime_root: &Path,
    holding: &BTreeSet<String>,
    run_name: &str,
    run_num: u32,
) -> io::Result<Option<String>> {
    let target_slot = run_ipv4_slot(run_num);
    let mut active_runs: BTreeSet<String> = holding
        .iter()
        .filter_map(|u| u.strip_prefix("computer@"))
        .filter(|r| is_valid_run_name(r))
        .map(str::to_owned)
        .collect();
    match fs::read_dir(runtime_root) {
        Ok(entries) => {
            for entry in entries {
                let entry = entry?;
                if let Ok(name) = entry.file_name().into_string() {
                    if is_valid_run_name(&name) {
                        active_runs.insert(name);
                    }
                }
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    active_runs.remove(run_name);
    for other in active_runs {
        let other_num = parse_run_number(&other)?;
        if run_ipv4_slot(other_num) != target_slot {
            continue;
        }
        let mut manifest = open_regular_nofollow(&runs_dir.join(&other).join("manifest.json"))?;
        let def = read_manifest_definition(&mut manifest)?;
        if def["network"] == "internet" {
            return Ok(Some(other));
        }
    }
    Ok(None)
}

/// The units of all computers that have memory or are about to, each with its state. One that is
/// stopping has its memory until it is gone. Caller holds the lab lock, so nothing is added.
fn computers_with_memory() -> io::Result<BTreeMap<String, String>> {
    let states = "active,reloading,activating,deactivating";
    let mut found = list_systemd_units(states, &["computer@*"])?;
    // `lab` may have been killed while its start was still queued in systemd: that computer isn't on
    // yet, but will be. Its runtime directory was made before.
    let some_not_on = match fs::read_dir(LAB_RUNTIME_ROOT) {
        Ok(dirs) => dirs
            .filter_map(|e| e.ok()?.file_name().into_string().ok())
            .any(|run| is_valid_run_name(&run) && !found.contains_key(&format!("computer@{run}"))),
        Err(e) if e.kind() == io::ErrorKind::NotFound => false,
        Err(e) => return Err(e),
    };
    if some_not_on {
        let jobs = Command::new("systemctl")
            .args(["list-jobs", "--plain", "--no-legend", "--full"])
            .output()?;
        if !jobs.status.success() {
            return Err(io_error("systemd doesn't say what it is about to start"));
        }
        for unit in parse_queued_starts(&String::from_utf8_lossy(&jobs.stdout)) {
            if unit.starts_with("computer@") {
                found.entry(unit).or_insert_with(|| "queued".to_owned());
            }
        }
    }
    Ok(found)
}

/// Parses `systemctl list-jobs --plain --no-legend`: JOB UNIT TYPE STATE.
fn parse_queued_starts(text: &str) -> Vec<String> {
    text.lines()
        .filter_map(|l| {
            let mut columns = l.split_whitespace().skip(1);
            let unit = columns.next()?.strip_suffix(".service")?;
            (columns.next()? == "start").then(|| unit.to_owned())
        })
        .collect()
}

/// Sets owner and mode of a file or directory in a directory only root can write.
fn give(path: &Path, user: &str, group: &str, mode: u32) -> io::Result<()> {
    chown(path, Some(lab::lookup_uid(user)?), Some(lab::lookup_gid(group)?))?;
    fs::set_permissions(path, fs::Permissions::from_mode(mode))
}

/// Writes `limits.conf` and makes sure systemd will apply it to this start, asking systemd itself:
/// a drop-in it hasn't read is ignored without a word. Reloading is slow and usually not needed,
/// because a unit that isn't loaded reads its drop-ins when it is.
fn set_unit_limits(run_name: &str, d: &Value) -> io::Result<()> {
    let unit = Path::new(SYSTEMD_RUNTIME_UNITS).join(format!("computer@{run_name}.service.d"));
    fs::create_dir_all(&unit)?;
    write_file_atomic(
        &unit.join("limits.conf"),
        format_systemd_limits_conf(d).as_bytes(),
    )?;
    let wanted = systemd_limits(d);
    if loaded_unit_limits(run_name)? == wanted {
        return Ok(());
    }
    exec_checked("systemctl", ["daemon-reload"])?;
    let loaded = loaded_unit_limits(run_name)?;
    if loaded != wanted {
        return Err(io_error(format!(
            "systemd would start {run_name} with limits {loaded:?}, not {wanted:?}"
        )));
    }
    Ok(())
}

/// The limits of `computer@{run_name}` as systemd has them loaded, in the order of `systemd_limits`.
fn loaded_unit_limits(run_name: &str) -> io::Result<Vec<u64>> {
    let out = Command::new("busctl")
        .args(["get-property", "org.freedesktop.systemd1"])
        .arg(format!(
            "/org/freedesktop/systemd1/unit/computer_40{run_name}_2eservice"
        ))
        .arg("org.freedesktop.systemd1.Service")
        .args(SYSTEMD_LIMIT_PROPERTIES)
        .output()?;
    if !out.status.success() {
        return Err(io_error(format!("systemd doesn't say the limits of {run_name}")));
    }
    parse_busctl_u64s(&String::from_utf8_lossy(&out.stdout))
}

/// Parses `busctl get-property` output for `t` (u64) properties, one `t VALUE` per line.
fn parse_busctl_u64s(text: &str) -> io::Result<Vec<u64>> {
    text.lines()
        .map(|l| {
            l.strip_prefix("t ")
                .and_then(|v| v.trim().parse().ok())
                .ok_or_else(|| invalid_data_error(format!("not a systemd limit: {l:?}")))
        })
        .collect()
}

/// Waits until the guest answers, then lets agents reach it. The boot is outside the lab lock, so
/// `active` alone doesn't mean ready: whoever finds a computer on goes through here.
pub fn wait_until_ready(run_name: &str) -> io::Result<()> {
    let lines = Path::new(LAB_RUNTIME_ROOT).join(run_name);
    if is_ready(&lines)? {
        return Ok(());
    }
    let (socket, console) = (lines.join("vsock"), lines.join("console"));
    let (began, mut next_check) = (Instant::now(), GUEST_DEATH_POLL);
    while began.elapsed() < GUEST_BOOT_TIMEOUT {
        if connect_guest_vsock(path_to_str(&socket)?, 1).is_ok() {
            return grant_agents_vsock_access(&lines);
        }
        if began.elapsed() >= next_check {
            if !lab::is_systemd_unit_active(&format!("computer@{run_name}"))? {
                break;
            }
            next_check += GUEST_DEATH_POLL;
        }
        thread::sleep(GUEST_BOOT_POLL);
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
    let ready = is_ready(&Path::new(LAB_RUNTIME_ROOT).join(run_name))?;
    let agents_uid = lab::lookup_uid("agents")?;
    let agents_gid = lab::lookup_gid("agents")?;
    prepare_agent_request_in(
        &state_path("runs"),
        run_name,
        agent,
        n,
        &c,
        ready,
        agents_uid,
        agents_gid,
    )
}

#[allow(clippy::too_many_arguments)]
fn prepare_agent_request_in(
    runs_dir: &Path,
    run_name: &str,
    agent: &str,
    n: usize,
    c: &ComputerRun,
    ready: bool,
    agents_uid: u32,
    agents_gid: u32,
) -> io::Result<AgentRequestSpec> {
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
    if !ready {
        return Err(io_error(format!("{run_name} is still starting")));
    }
    if asked.len() != n - 1 || asked.iter().any(|r| *r != RequestState::Finished) {
        return Err(io_error(
            "an agent is given its requests once, in order, each after the last has finished",
        ));
    }

    let conv_root = runs_dir.join(run_name).join("conversations");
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

    let inherited_native =
        fs::symlink_metadata(folder.join("native")).is_ok_and(|m| m.is_dir());
    let continues = n > 1 || (d["conversation"] == true && inherited_native);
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
        sample: d["sample"].as_u64().unwrap_or(1),
        temperature: a.get("temperature").and_then(Value::as_f64),
        top_p: a.get("top_p").and_then(Value::as_f64),
        max_tokens: a.get("max_tokens").and_then(Value::as_u64),
        seed: a.get("seed").and_then(Value::as_u64),
    })
}

/// Waits for a computer that is on but still booting. Returns at once for any other.
pub fn wait_while_starting(run_name: &str) -> io::Result<()> {
    if lab::is_systemd_unit_active(&format!("computer@{run_name}"))? {
        wait_until_ready(run_name)?;
    }
    Ok(())
}

#[cfg(all(test, target_os = "macos"))]
#[path = "computer_machine_tests.rs"]
mod machine_tests;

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

        // Past r9999: r9999 -> r10000 -> r16384 work cleanly.
        fs::write(&next, "9999\n").unwrap();
        assert_eq!(allocate_run_id_in(&next).unwrap(), "r9999");
        assert_eq!(allocate_run_id_in(&next).unwrap(), "r10000");
        fs::write(&next, "16384\n").unwrap();
        assert_eq!(allocate_run_id_in(&next).unwrap(), "r16384");
        assert_eq!(allocate_run_id_in(&next).unwrap(), "r16385");

        // Exhaustion (> MAX_RUN_NUMBER) must fail cleanly.
        fs::write(&next, format!("{}\n", MAX_RUN_NUMBER + 1)).unwrap();
        assert!(allocate_run_id_in(&next).is_err());

        // Symlink at `next` must fail closed.
        let real = dir.0.join("real");
        fs::write(&real, "5\n").unwrap();
        fs::remove_file(&next).unwrap();
        symlink(&real, &next).unwrap();
        assert!(allocate_run_id_in(&next).is_err());
    }

    #[test]
    fn a_lock_ends_though_a_command_being_started_has_a_copy_of_its_file() {
        let dir = TempDir::new("flock");
        let path = dir.0.join("lock");
        let held = lock_file(&path, libc::LOCK_NB).unwrap().expect("nobody has it");
        let copy = held.0.try_clone().unwrap(); // as a process has between its fork and its exec
        assert!(lock_file(&path, libc::LOCK_NB).unwrap().is_none(), "it is exclusive");
        drop(held);
        assert!(lock_file(&path, libc::LOCK_NB).unwrap().is_some(), "the lock outlived its holder");
        drop(copy);
    }

    #[test]
    fn build_slots_are_exclusive_and_come_back_when_their_holder_goes() {
        let dir = TempDir::new("slots");
        let mut held: Vec<(usize, Flock)> = (0..BUILD_SLOTS)
            .map(|_| BuildSlot::lock_free_slot(&dir.0).unwrap().expect("a free slot"))
            .collect();
        let numbers: BTreeSet<usize> = held.iter().map(|(n, _)| *n).collect();
        assert_eq!(numbers, (0..BUILD_SLOTS).collect(), "no slot is given twice");
        assert!(BuildSlot::lock_free_slot(&dir.0).unwrap().is_none());

        let (freed, lock) = held.remove(3);
        drop(lock);
        assert_eq!(BuildSlot::lock_free_slot(&dir.0).unwrap().unwrap().0, freed);

        // One with something left in it is taken before those that are empty, unless it is in use.
        let (last, left) = held.pop().unwrap();
        fs::create_dir(dir.0.join(last.to_string())).unwrap();
        assert!(BuildSlot::lock_free_slot(&dir.0).unwrap().is_some_and(|(n, _)| n == freed));
        drop(left);
        assert_eq!(BuildSlot::lock_free_slot(&dir.0).unwrap().unwrap().0, last);

        // A symlink planted as a lock is not followed.
        drop(held);
        fs::remove_dir(dir.0.join(last.to_string())).unwrap();
        fs::remove_file(dir.0.join("0.lock")).unwrap();
        symlink(dir.0.join("elsewhere"), dir.0.join("0.lock")).unwrap();
        assert!(BuildSlot::lock_free_slot(&dir.0).is_err());
        assert!(!dir.0.join("elsewhere").exists());
    }

    #[test]
    fn systemd_limits_are_compared_as_numbers_and_never_guessed() {
        let bounded = json!({"processors": 2, "memory": 1, "minutes": 90});
        assert_eq!(
            format_systemd_limits_conf(&bounded),
            "[Service]\nCPUQuota=200%\nMemoryMax=1536M\nRuntimeMaxSec=90min\n"
        );
        let said = "t 2000000\nt 1610612736\nt 5400000000\n";
        assert_eq!(parse_busctl_u64s(said).unwrap(), systemd_limits(&bounded));

        // Without the drop-in everything is unlimited, which is never what a computer wants.
        let none = "t 18446744073709551615\n".repeat(3);
        let unbounded = json!({"processors": 2, "memory": 1, "minutes": null});
        assert_ne!(parse_busctl_u64s(&none).unwrap(), systemd_limits(&unbounded));
        assert_eq!(systemd_limits(&unbounded)[2], u64::MAX);

        for bad in ["s \"infinity\"\n", "t \n", "t -1\n", "2000000\n"] {
            assert!(parse_busctl_u64s(bad).is_err(), "{bad:?}");
        }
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

    fn make_parent_with_claude_conversation(root: &Path) -> PathBuf {
        let parent_dir = root.join("parent");
        let old_conv = parent_dir.join("conversations");
        fs::create_dir_all(old_conv.join("first/native/claude")).unwrap();
        fs::write(old_conv.join("first/1-prompt.txt"), "initial prompt").unwrap();
        fs::write(old_conv.join("first/1.jsonl"), "{\"text\":\"parent reply\"}\n").unwrap();
        fs::write(old_conv.join("first/native/claude/session.jsonl"), "claude-state").unwrap();
        let parent_def = json!({
            "processors": 4,
            "memory": 4,
            "disk": 20,
            "minutes": null,
            "network": "none",
            "inkling": 0,
            "inherits": null,
            "conversation": false,
            "work": {},
            "sample": 1,
            "agents": {
                "first": { "cli": "claude", "model": "claude-opus-5-6", "effort": "high", "requests": ["initial prompt"] }
            }
        });
        fs::write(
            parent_dir.join("manifest.json"),
            json!({"definition": parent_def}).to_string(),
        )
        .unwrap();
        old_conv
    }

    fn child_def_with_agent(name: &str, cli: &str, model: &str) -> Value {
        json!({
            "processors": 4,
            "memory": 4,
            "disk": 20,
            "minutes": null,
            "network": "none",
            "inkling": 0,
            "inherits": {"computer": "0123456789abcdef", "folder": "."},
            "conversation": true,
            "work": {},
            "sample": 1,
            "agents": {
                name: { "cli": cli, "model": model, "effort": "high", "requests": ["req 1", "req 2"] }
            }
        })
    }

    fn test_uid_gid() -> (u32, u32) {
        // SAFETY: geteuid/getegid are always safe POSIX getters.
        unsafe { (libc::geteuid(), libc::getegid()) }
    }

    #[test]
    fn inherit_conversations_cross_agent_and_cross_cli_reads_before_without_continuing() {
        let dir = TempDir::new("inherit-cross-agent");
        let old_conv = make_parent_with_claude_conversation(&dir.0);
        let runs_dir = dir.0.join("runs");
        let child_conv = runs_dir.join("r0002/conversations");
        fs::create_dir_all(&child_conv).unwrap();

        // README.md pattern: parent has `first` (claude), child has `second` (codex), conversation = true.
        let child_def = child_def_with_agent("second", "codex", "gpt-6.3-astra");
        inherit_conversations_from(&old_conv, &child_conv, &child_def).unwrap();

        assert_eq!(
            fs::read_to_string(child_conv.join("first/before/1-prompt.txt")).unwrap(),
            "initial prompt"
        );
        assert_eq!(
            fs::read_to_string(child_conv.join("first/before/1.jsonl")).unwrap(),
            "{\"text\":\"parent reply\"}\n"
        );
        assert!(!child_conv.join("first/native").exists());
        assert!(!child_conv.join("first/before/native").exists());
        assert!(!child_conv.join("second/native").exists());

        let (uid, gid) = test_uid_gid();
        let mut run = ComputerRun {
            run: "r0002".to_owned(),
            active: true,
            share_active: true,
            definition: Arc::new(child_def),
            agents: BTreeMap::from([("second".to_owned(), vec![])]),
        };
        let req1 =
            prepare_agent_request_in(&runs_dir, "r0002", "second", 1, &run, true, uid, gid)
                .unwrap();
        assert!(!req1.continues, "new child agent must NOT continue incompatible parent session");
        // Second request within the same run still continues.
        run.agents.insert("second".to_owned(), vec![RequestState::Finished]);
        let req2 =
            prepare_agent_request_in(&runs_dir, "r0002", "second", 2, &run, true, uid, gid)
                .unwrap();
        assert!(req2.continues, "n > 1 within the same run must still continue");
    }

    #[test]
    fn inherit_conversations_same_name_same_cli_promotes_native_and_continues() {
        let dir = TempDir::new("inherit-same-cli");
        let old_conv = make_parent_with_claude_conversation(&dir.0);
        let runs_dir = dir.0.join("runs");
        let child_conv = runs_dir.join("r0002/conversations");
        fs::create_dir_all(&child_conv).unwrap();

        let child_def = child_def_with_agent("first", "claude", "claude-opus-5-6");
        inherit_conversations_from(&old_conv, &child_conv, &child_def).unwrap();

        assert_eq!(
            fs::read_to_string(child_conv.join("first/before/1.jsonl")).unwrap(),
            "{\"text\":\"parent reply\"}\n"
        );
        assert_eq!(
            fs::read_to_string(child_conv.join("first/native/claude/session.jsonl")).unwrap(),
            "claude-state"
        );
        assert!(!child_conv.join("first/before/native").exists());

        let (uid, gid) = test_uid_gid();
        let run = ComputerRun {
            run: "r0002".to_owned(),
            active: true,
            share_active: true,
            definition: Arc::new(child_def),
            agents: BTreeMap::from([("first".to_owned(), vec![])]),
        };
        let req1 =
            prepare_agent_request_in(&runs_dir, "r0002", "first", 1, &run, true, uid, gid).unwrap();
        assert!(req1.continues, "same-name same-CLI agent must continue parent session");
    }

    #[test]
    fn inherit_conversations_same_name_different_cli_drops_native_and_keeps_before() {
        let dir = TempDir::new("inherit-diff-cli");
        let old_conv = make_parent_with_claude_conversation(&dir.0);
        let runs_dir = dir.0.join("runs");
        let child_conv = runs_dir.join("r0002/conversations");
        fs::create_dir_all(&child_conv).unwrap();

        let child_def = child_def_with_agent("first", "codex", "gpt-6.3-astra");
        inherit_conversations_from(&old_conv, &child_conv, &child_def).unwrap();

        assert_eq!(
            fs::read_to_string(child_conv.join("first/before/1-prompt.txt")).unwrap(),
            "initial prompt"
        );
        assert_eq!(
            fs::read_to_string(child_conv.join("first/before/1.jsonl")).unwrap(),
            "{\"text\":\"parent reply\"}\n"
        );
        assert!(
            !child_conv.join("first/native").exists(),
            "incompatible native/ must NOT be promoted"
        );
        assert!(
            !child_conv.join("first/before/native").exists(),
            "incompatible native/ must NOT remain in before/"
        );

        let (uid, gid) = test_uid_gid();
        let mut run = ComputerRun {
            run: "r0002".to_owned(),
            active: true,
            share_active: true,
            definition: Arc::new(child_def),
            agents: BTreeMap::from([("first".to_owned(), vec![])]),
        };
        let req1 =
            prepare_agent_request_in(&runs_dir, "r0002", "first", 1, &run, true, uid, gid).unwrap();
        assert!(!req1.continues, "same-name different-CLI agent must NOT continue");
        run.agents.insert("first".to_owned(), vec![RequestState::Finished]);
        let req2 =
            prepare_agent_request_in(&runs_dir, "r0002", "first", 2, &run, true, uid, gid).unwrap();
        assert!(req2.continues, "n > 1 within the same run must still continue");
    }

    #[test]
    fn prepare_agent_request_threads_sample_and_optional_inkling_sampling_fields() {
        let dir = TempDir::new("sampling-spec");
        let runs_dir = dir.0.join("runs");
        fs::create_dir_all(runs_dir.join("r0001/conversations")).unwrap();
        let def = json!({
            "processors": 4,
            "memory": 4,
            "disk": 20,
            "minutes": null,
            "network": "none",
            "inkling": 0,
            "inherits": null,
            "conversation": false,
            "work": {},
            "sample": 3,
            "agents": {
                "i": {
                    "cli": "inkling",
                    "model": "base",
                    "effort": "none",
                    "requests": ["solve"],
                    "temperature": 0.6,
                    "top_p": 0.95,
                    "max_tokens": 1024,
                    "seed": 99
                },
                "d": {
                    "cli": "inkling",
                    "model": "base",
                    "effort": "none",
                    "requests": ["solve"]
                }
            }
        });
        let (uid, gid) = test_uid_gid();
        let run = ComputerRun {
            run: "r0001".to_owned(),
            active: true,
            share_active: true,
            definition: Arc::new(def),
            agents: BTreeMap::from([("i".to_owned(), vec![]), ("d".to_owned(), vec![])]),
        };
        let sampled =
            prepare_agent_request_in(&runs_dir, "r0001", "i", 1, &run, true, uid, gid).unwrap();
        assert_eq!(sampled.sample, 3);
        assert_eq!(sampled.temperature, Some(0.6));
        assert_eq!(sampled.top_p, Some(0.95));
        assert_eq!(sampled.max_tokens, Some(1024));
        assert_eq!(sampled.seed, Some(99));

        let default =
            prepare_agent_request_in(&runs_dir, "r0001", "d", 1, &run, true, uid, gid).unwrap();
        assert_eq!(default.sample, 3);
        assert_eq!(default.temperature, None);
        assert_eq!(default.top_p, None);
        assert_eq!(default.max_tokens, None);
        assert_eq!(default.seed, None);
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
    fn find_agrees_with_a_scan_whatever_happened_since_the_last_one() {
        let tmp = TempDir::new("index-find");
        let runs = &tmp.0;
        let mut index = RunIndex::default();
        let mut ids = BTreeSet::new();
        // Every id ever seen is looked up after each change, in an index that remembers the past.
        let mut check = |index: &mut RunIndex| {
            let scanned = RunIndex::default().scan_in(runs, &units(&[])).unwrap();
            ids.extend(scanned.keys().cloned());
            for id in &ids {
                let run = scanned.get(id).map(|c| c.run.clone());
                assert_eq!(index.find_in(runs, id, None).unwrap(), run, "{id}");
            }
            assert_eq!(index.find_in(runs, "0000000000000000", None).unwrap(), None);
            scanned.len()
        };
        assert_eq!(check(&mut index), 0);
        for run in ["r0001", "r0002", "r0003"] {
            write_run(runs, run, 1, None);
        }
        assert_eq!(check(&mut index), 3);
        write_run(runs, "r0004", 1, None);
        assert_eq!(check(&mut index), 4);
        fs::write(runs.join("r0002/discarded"), "").unwrap();
        assert_eq!(check(&mut index), 3);
        fs::remove_dir_all(runs.join("r0003")).unwrap();
        assert_eq!(check(&mut index), 2);
        // Made again under another name after it was discarded: the same id, a new run.
        fs::create_dir(runs.join("r0005")).unwrap();
        fs::copy(runs.join("r0002/manifest.json"), runs.join("r0005/manifest.json")).unwrap();
        assert_eq!(check(&mut index), 3);
        // A manifest that became another computer's is not taken for the one it was.
        fs::copy(runs.join("r0005/manifest.json"), runs.join("r0001/manifest.json")).unwrap();
        fs::remove_dir_all(runs.join("r0005")).unwrap();
        assert_eq!(check(&mut index), 2);
    }

    #[test]
    fn queued_starts_are_told_from_other_jobs() {
        let said = "4711 computer@r0007.service start waiting\n\
                    4712 net@r0007.service      start running\n\
                    4713 computer@r0008.service stop  waiting\n\
                    No jobs running.\n";
        assert_eq!(parse_queued_starts(said), ["computer@r0007", "net@r0007"]);
        assert!(parse_queued_starts("").is_empty());
    }

    #[test]
    fn find_refuses_a_half_made_run_unless_it_is_ours() {
        let tmp = TempDir::new("index-half-made");
        let runs = &tmp.0;
        write_run(runs, "r0001", 1, None);
        let id = RunIndex::default().scan_in(runs, &units(&[])).unwrap().into_keys().next().unwrap();
        fs::create_dir(runs.join("r0002")).unwrap(); // no manifest
        let find = |ours| RunIndex::default().find_in(runs, &id, ours);
        assert!(find(None).is_err());
        assert!(find(Some("r0003")).is_err());
        assert_eq!(find(Some("r0002")).unwrap().as_deref(), Some("r0001"));
    }

    #[test]
    fn unit_states_tell_a_computer_that_is_on_from_one_that_is_leaving() {
        let said = "computer@r0001.service loaded active running computer@r0001.service\n\
                    computer@r0002.service loaded deactivating stop-sigterm computer@r0002.service\n\
                    lab.slice loaded active active Slice /lab\n\n";
        let states = parse_unit_states(said);
        assert_eq!(states.len(), 2);
        assert_eq!(states["computer@r0001"], "active");
        assert_eq!(states["computer@r0002"], "deactivating");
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

    #[test]
    fn active_ipv4_collision_refuses_wrapped_active_internet_pair_and_allows_others() {
        let tmp = TempDir::new("ipv4-collision");
        let (runs, runtime) = (tmp.0.join("runs"), tmp.0.join("run"));
        fs::create_dir_all(&runs).unwrap();
        fs::create_dir_all(&runtime).unwrap();
        let make = |run: &str, network: &str| {
            let dir = runs.join(run);
            fs::create_dir_all(&dir).unwrap();
            let def = json!({"memory": 1, "network": network, "agents": {}});
            fs::write(dir.join("manifest.json"), json!({"definition": def}).to_string()).unwrap();
        };
        make("r0001", "internet");
        make("r0002", "internet");
        make("r16384", "none");
        make("r16385", "internet");
        make("r32768", "internet");

        // r0001 and r16385 share slot 1: active r0001 blocks r16385.
        let holding = units(&["computer@r0001", "computer@r0002"]);
        assert_eq!(
            active_ipv4_collision(&runs, &runtime, &holding, "r16385", 16_385).unwrap().as_deref(),
            Some("r0001")
        );
        // Different slot (r32768 is slot 0): no collision with r0001/r0002.
        assert_eq!(
            active_ipv4_collision(&runs, &runtime, &holding, "r32768", 32_768).unwrap(),
            None
        );
        // Active non-internet computer in same slot (r16384, slot 0) does NOT collide.
        let holding_none = units(&["computer@r16384"]);
        assert_eq!(
            active_ipv4_collision(&runs, &runtime, &holding_none, "r32768", 32_768).unwrap(),
            None
        );
        // Runtime dir alone (still tearing down net@) also blocks a colliding internet start.
        fs::create_dir_all(runtime.join("r0001")).unwrap();
        assert_eq!(
            active_ipv4_collision(&runs, &runtime, &units(&[]), "r16385", 16_385).unwrap().as_deref(),
            Some("r0001")
        );
        // Self does not collide with self; once r0001 is off, r16385 is free.
        assert_eq!(
            active_ipv4_collision(&runs, &runtime, &units(&[]), "r0001", 1).unwrap(),
            None
        );
        fs::remove_dir_all(runtime.join("r0001")).unwrap();
        assert_eq!(
            active_ipv4_collision(&runs, &runtime, &units(&[]), "r16385", 16_385).unwrap(),
            None
        );
    }

    #[test]
    fn inspect_one_reads_only_the_target_run_without_scanning_history() {
        let tmp = TempDir::new("inspect-one");
        let runs = &tmp.0;
        write_run(runs, "r0001", 1, Some("0"));
        write_run(runs, "r10000", 2, None);
        // An unrelated corrupt run in history must NOT break targeted inspection of r10000!
        fs::create_dir_all(runs.join("r0002")).unwrap();
        fs::write(runs.join("r0002/manifest.json"), b"{corrupt").unwrap();

        let mut index = RunIndex::default();
        let on = units(&["computer@r10000", "share@r10000", "agent-r10000-a-1"]);
        let (cid, c) = index.inspect_one_in(runs, "r10000", &on).unwrap().unwrap();
        assert_eq!(c.run, "r10000");
        assert!(c.active && c.share_active);
        assert_eq!(c.agents["a"], [RequestState::Running]);
        assert_eq!(cid, computer_id(&c.definition));

        // Discarded and missing runs return Ok(None).
        fs::write(runs.join("r10000/discarded"), "").unwrap();
        assert!(index.inspect_one_in(runs, "r10000", &on).unwrap().is_none());
        assert!(index.inspect_one_in(runs, "r99999", &on).unwrap().is_none());
    }
}
