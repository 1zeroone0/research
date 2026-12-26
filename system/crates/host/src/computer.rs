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
    board_host::exec_board_op,
    daemons::connect_guest_vsock,
    evidence, lab,
    owner::PlanOwner,
    roots::{LAB_RUNTIME_ROOT, LAB_STATE_ROOT, SYSTEMD_RUNTIME_UNITS},
};
use lab_primitives::{
    board::is_valid_board_name,
    constants::MAX_DEFINITION_BYTES,
    hash::decode_hex_32,
    io::{
        create_new_nofollow, exec_checked, fsync_dir, invalid_data_error, io_error,
        open_regular_nofollow, path_to_str, unix_timestamp_secs_f64, write_file_atomic,
        PollBackoff,
    },
    schema::{
        agent_cli_memory_budget_mb, build_exclude_file, computer_id, disk_size_bytes,
        format_agent_environment_summary, format_machine_env, format_systemd_limits_conf,
        run_ipv4_slot, systemd_limits, validate_definition, validate_exclude_list,
        vm_memory_budget_mb, RequestState, SYSTEMD_LIMIT_PROPERTIES,
    },
    validate::{is_valid_hex16, is_valid_run_name, parse_run_number, MAX_RUN_NUMBER},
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
    sync::{Arc, Condvar, Mutex, OnceLock, PoisonError},
    thread,
    time::{Duration, Instant},
};

/// Computers that can be put together at once. `make.slice` in `computers.nix` has room for as many.
pub const BUILD_SLOTS: usize = 8;
const BUILD_SLOT_POLL_MIN_MS: u64 = 5;
const BUILD_SLOT_POLL_MAX_MS: u64 = 25;
const GUEST_BOOT_TIMEOUT: Duration = Duration::from_secs(30);
const GUEST_BOOT_POLL_MIN_MS: u64 = 5;
const GUEST_BOOT_POLL_MAX_MS: u64 = 20;
/// How often a guest that doesn't answer yet is checked for having died. Every launch would ask
/// systemd, which is what launches wait for.
const GUEST_DEATH_POLL: Duration = Duration::from_secs(1);
/// Maximum number of full parsed `manifest.json` `Value` trees retained in `RunIndex` at once.
/// Lightweight `(identity, computer_id)` metadata is kept for up to `MAX_INDEXED_MANIFESTS` runs
/// so `find()` never reparses historical runs while RAM stays strictly bounded.
const MAX_CACHED_DEFINITIONS: usize = 128;
const MAX_INDEXED_MANIFESTS: usize = 32_768;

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

/// A file on which this process holds a flock (exclusive or shared).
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
    lock_file_op(path, libc::LOCK_EX | flags)
}

fn lock_file_op(path: &Path, op: libc::c_int) -> io::Result<Option<Flock>> {
    let mut opts = OpenOptions::new();
    opts.write(true).create(true).truncate(false);
    lock_op(opts.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC).open(path)?, op)
}

/// Takes the exclusive flock of `file` (retrying on `EINTR`), which ends with the `Flock` or us.
/// With `LOCK_NB`, returns `None` when another holds it.
fn lock(file: File, flags: libc::c_int) -> io::Result<Option<Flock>> {
    lock_op(file, libc::LOCK_EX | flags)
}

fn lock_op(file: File, op: libc::c_int) -> io::Result<Option<Flock>> {
    loop {
        // SAFETY: `flock` on a valid descriptor owned exclusively by `file`.
        if unsafe { libc::flock(file.as_raw_fd(), op) } == 0 {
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

/// Acquires the global `/srv/lab/.lock` shared flock, letting independent per-run operations
/// (such as launching agents on distinct computers, each serialized by its own run lock) run in
/// parallel while remaining mutually exclusive with lab-wide exclusive operations (`start`,
/// `create`, `status`, `snapshot`, `archive`, `discard`).
pub fn acquire_lab_shared_lock() -> io::Result<impl Drop> {
    lock_file_op(&state_path(".lock"), libc::LOCK_SH)?
        .ok_or_else(|| io_error("a blocking lock was refused"))
}

/// Lets one process at a time stop a computer, seal its evidence or turn it on. A second stop, which may
/// be late, then sees what the first left, and doesn't hit a computer that someone turned on in between.
/// Take it after the lab lock, if both are needed.
pub fn acquire_run_lock(run_name: &str) -> io::Result<impl Drop> {
    let run_dir = File::open(state_path("runs").join(run_name))?;
    lock(run_dir, 0)?.ok_or_else(|| io_error("a blocking lock was refused"))
}

/// Non-blocking variant of `acquire_run_lock`: returns `Ok(None)` if another process/thread holds
/// the per-run lock, letting `LOCK_SH` callers release `/srv/lab/.lock` before retrying so
/// exclusive lab operations are never starved behind a long `stop`/`seal`.
pub fn try_acquire_run_lock(run_name: &str) -> io::Result<Option<impl Drop>> {
    let run_dir = File::open(state_path("runs").join(run_name))?;
    lock(run_dir, libc::LOCK_NB)
}

fn build_slot_signal() -> &'static (Mutex<u64>, Condvar) {
    static SIGNAL: OnceLock<(Mutex<u64>, Condvar)> = OnceLock::new();
    SIGNAL.get_or_init(|| (Mutex::new(0), Condvar::new()))
}

fn notify_build_slot_freed() {
    let (mu, cv) = build_slot_signal();
    let mut gen = mu.lock().unwrap_or_else(PoisonError::into_inner);
    *gen = gen.wrapping_add(1);
    cv.notify_all();
}

/// One of `BUILD_SLOTS` places, `building/{n}`, where a computer is put together by `make@{n}`
/// before it appears whole in `runs/`. If its holder dies, the next one clears what it left.
struct BuildSlot {
    dir: PathBuf,
    make_unit: String,
    _lock: Option<Flock>,
}

impl BuildSlot {
    /// Waits for a free slot and empties it.
    fn acquire() -> io::Result<Self> {
        let building = state_path("building");
        let (n, lock) = Self::acquire_slot_in(&building)?;
        let slot = Self {
            dir: building.join(n.to_string()),
            make_unit: format!("make@{n}"),
            _lock: Some(lock),
        };
        if slot.dir.symlink_metadata().is_ok() {
            // Its last holder was killed, and may have left its machine running on these very files.
            exec_checked("systemctl", ["stop", &slot.make_unit])?;
            slot.clear()?;
        }
        fs::create_dir(&slot.dir)?;
        Ok(slot)
    }

    /// Acquires one exclusive build slot flock in `building`, waking immediately on intra-process
    /// releases via a condition variable and falling back to bounded backoff for cross-process peers.
    fn acquire_slot_in(building: &Path) -> io::Result<(usize, Flock)> {
        fs::create_dir_all(building)?;
        let (mu, cv) = build_slot_signal();
        let mut poll = PollBackoff::new(BUILD_SLOT_POLL_MIN_MS, BUILD_SLOT_POLL_MAX_MS);
        loop {
            let gen = *mu.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(free) = Self::lock_free_slot(building)? {
                return Ok(free);
            }
            let delay = poll.next_delay();
            let guard = mu.lock().unwrap_or_else(PoisonError::into_inner);
            if *guard == gen {
                let _ = cv.wait_timeout(guard, delay);
            }
        }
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
    /// Does nothing after success: the directory is the run by then. Releases the slot flock
    /// BEFORE notifying intra-process waiters so the next wave claims the slot immediately.
    fn drop(&mut self) {
        let _ = self.clear();
        self._lock.take();
        notify_build_slot_freed();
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
    definition: Option<Arc<Value>>,
    last_used: u64,
}

impl IndexedManifest {
    /// Opens the manifest of the run in `dir`, returning both the indexed record and the parsed
    /// `definition`, reusing `known`'s cached `Value` when its file identity is unchanged.
    fn open_with_def(
        dir: &Path,
        known: Option<Self>,
        clock: u64,
    ) -> io::Result<(Self, Arc<Value>)> {
        let mut file = open_regular_nofollow(&dir.join("manifest.json"))?;
        // Taken before reading: a write during the read makes the next scan reparse.
        let identity = ManifestIdentity::of(&file)?;
        if let Some(mut known) = known.filter(|m| m.identity == identity) {
            if let Some(def) = known.definition.clone() {
                known.last_used = clock;
                return Ok((known, def));
            }
        }
        let definition = Arc::new(read_manifest_definition(&mut file)?);
        let entry = Self {
            identity,
            computer_id: computer_id(&definition),
            definition: Some(Arc::clone(&definition)),
            last_used: clock,
        };
        Ok((entry, definition))
    }

    /// Opens the manifest of the run in `dir` for ID lookup only, keeping lightweight
    /// `(identity, computer_id)` metadata without retaining heavy `definition` JSON in memory.
    fn open_meta(dir: &Path, known: Option<Self>, clock: u64) -> io::Result<Self> {
        let mut file = open_regular_nofollow(&dir.join("manifest.json"))?;
        let identity = ManifestIdentity::of(&file)?;
        if let Some(mut known) = known.filter(|m| m.identity == identity) {
            known.last_used = clock;
            return Ok(known);
        }
        let definition = read_manifest_definition(&mut file)?;
        Ok(Self {
            identity,
            computer_id: computer_id(&definition),
            definition: None,
            last_used: clock,
        })
    }
}

/// Remembers parsed manifests in an explicit bounded arena, because history is long and a manifest
/// is written once.
///
/// Holds only what `manifest.json` says, retaining at most `MAX_CACHED_DEFINITIONS` full parsed
/// JSON trees (LRU-evicted to metadata-only) and at most `MAX_INDEXED_MANIFESTS` metadata entries.
/// Each look at a run, in a scan of them all or on its own with `inspect_one`, reopens its
/// manifest with `O_NOFOLLOW` and reparses it unless its identity is unchanged; discards,
/// requests, exits and units are always read afresh. Both `scan` and `find` forget runs that are
/// gone or discarded.
#[derive(Default)]
pub struct RunIndex {
    manifests: BTreeMap<String, IndexedManifest>,
    cached_definitions: usize,
    clock: u64,
}

impl RunIndex {
    fn next_clock(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    fn take_entry(&mut self, run: &str) -> Option<IndexedManifest> {
        let entry = self.manifests.remove(run)?;
        if entry.definition.is_some() {
            self.cached_definitions = self.cached_definitions.saturating_sub(1);
        }
        Some(entry)
    }

    fn put_entry(&mut self, run: String, entry: IndexedManifest) {
        if let Some(prev) = self.manifests.insert(run, entry) {
            if prev.definition.is_some() {
                self.cached_definitions = self.cached_definitions.saturating_sub(1);
            }
        }
        self.cached_definitions = self
            .manifests
            .values()
            .filter(|m| m.definition.is_some())
            .count();
        self.evict_over_budget();
    }

    fn evict_over_budget(&mut self) {
        while self.cached_definitions > MAX_CACHED_DEFINITIONS {
            let oldest = self
                .manifests
                .iter()
                .filter(|(_, m)| m.definition.is_some())
                .min_by_key(|(_, m)| m.last_used)
                .map(|(k, _)| k.clone());
            let Some(key) = oldest else {
                self.cached_definitions = 0;
                break;
            };
            if let Some(entry) = self.manifests.get_mut(&key) {
                if entry.definition.take().is_some() {
                    self.cached_definitions = self.cached_definitions.saturating_sub(1);
                }
            }
        }
        while self.manifests.len() > MAX_INDEXED_MANIFESTS {
            let oldest = self
                .manifests
                .iter()
                .min_by_key(|(_, m)| m.last_used)
                .map(|(k, _)| k.clone());
            let Some(key) = oldest else {
                break;
            };
            let _ = self.take_entry(&key);
        }
    }

    /// Reads the `definition` from `runs_dir/{run}/manifest.json`, reusing the cached parsed JSON
    /// when the file's `ManifestIdentity` is unchanged. Does not skip `discarded` runs because a
    /// discarded run whose VM is still active still holds slice memory.
    fn definition_in(&mut self, runs_dir: &Path, run: &str) -> io::Result<Arc<Value>> {
        let dir = runs_dir.join(run);
        let known = self.take_entry(run);
        let tick = self.next_clock();
        let (manifest, def) = IndexedManifest::open_with_def(&dir, known, tick)?;
        self.put_entry(run.to_owned(), manifest);
        Ok(def)
    }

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
            let _ = self.take_entry(run);
            return Ok(None);
        }
        let known = self.take_entry(run);
        let tick = self.next_clock();
        let (manifest, def) = match IndexedManifest::open_with_def(&dir, known, tick) {
            Ok(pair) => pair,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        let cid = manifest.computer_id.clone();
        let c = observe_run(&dir, run, def, active_units);
        self.put_entry(run.to_owned(), manifest);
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
        self.cached_definitions = 0;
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
            let tick = self.next_clock();
            let (manifest, def) = IndexedManifest::open_with_def(&dir, known.remove(&name), tick)?;
            let c = observe_run(&dir, &name, def, active_units);
            found.insert(manifest.computer_id.clone(), c);
            if manifest.definition.is_some() {
                self.cached_definitions += 1;
            }
            self.manifests.insert(name, manifest);
        }
        self.evict_over_budget();
        Ok(found)
    }

    /// The name of the run that computer `id` was made as, if it was made and not discarded.
    ///
    /// Much cheaper than a scan, because the lab lock is held around it: of the runs already
    /// remembered it opens only those said to be `id`, and it reads the manifests of new ones
    /// (retaining only lightweight `(identity, computer_id)` metadata, never bloating RAM with
    /// historical definitions, and pruning vanished or discarded entries).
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
        let mut seen = BTreeSet::new();
        for entry in fs::read_dir(runs_dir)? {
            let entry = entry?;
            let Ok(name) = entry.file_name().into_string() else {
                return Err(io_error("not a run"));
            };
            if !is_valid_run_name(&name) || ours == Some(name.as_str()) || is_discarded(&name) {
                continue;
            }
            if !self.manifests.contains_key(&name) {
                let tick = self.next_clock();
                let manifest = IndexedManifest::open_meta(&entry.path(), None, tick)?;
                self.manifests.insert(name.clone(), manifest);
            }
            seen.insert(name);
        }
        self.manifests.retain(|name, _| seen.contains(name));
        self.cached_definitions = self
            .manifests
            .values()
            .filter(|m| m.definition.is_some())
            .count();
        self.evict_over_budget();

        let said_to_be: Vec<String> = self
            .manifests
            .iter()
            .filter(|(_, m)| m.computer_id == id)
            .map(|(name, _)| name.clone())
            .collect();
        for name in said_to_be {
            let known = self.take_entry(&name);
            let dir = runs_dir.join(&name);
            if !dir.exists() || is_discarded(&name) {
                continue;
            }
            let tick = self.next_clock();
            let manifest = IndexedManifest::open_meta(&dir, known, tick)?;
            let is_it = manifest.computer_id == id;
            self.put_entry(name.clone(), manifest);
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

/// Queries both `lab.slice` and `agents.slice` `MemoryMax` limits in a single `systemctl show`
/// invocation, failing closed if either slice is absent or unbounded.
fn slice_memory_limits_mb() -> io::Result<(u64, u64)> {
    let out = Command::new("systemctl")
        .args([
            "show",
            "-p",
            "Id",
            "-p",
            "MemoryMax",
            "lab.slice",
            "agents.slice",
        ])
        .output()?;
    if !out.status.success() {
        return Err(io_error("lab.slice and agents.slice could not be queried"));
    }
    parse_slice_memory_limits_mb(&String::from_utf8_lossy(&out.stdout))
}

fn parse_slice_memory_limits_mb(text: &str) -> io::Result<(u64, u64)> {
    let mut lab_mb: Option<u64> = None;
    let mut agents_mb: Option<u64> = None;
    let mut cur_id: Option<&str> = None;
    let mut cur_mem: Option<&str> = None;
    let mut commit = |id: Option<&str>, mem: Option<&str>| -> io::Result<()> {
        let Some(slice) = id else {
            if mem.is_some() {
                return Err(io_error("unexpected MemoryMax without slice Id"));
            }
            return Ok(());
        };
        let raw = mem.ok_or_else(|| io_error(format!("{slice} has no limit")))?;
        let bytes: u64 = raw
            .parse()
            .map_err(|_| io_error(format!("{slice} has no limit")))?;
        if bytes == u64::MAX {
            return Err(io_error(format!("{slice} has unbounded MemoryMax")));
        }
        let mb = bytes >> 20;
        match slice {
            "lab.slice" => {
                if lab_mb.replace(mb).is_some() {
                    return Err(io_error("duplicate lab.slice entry"));
                }
            }
            "agents.slice" => {
                if agents_mb.replace(mb).is_some() {
                    return Err(io_error("duplicate agents.slice entry"));
                }
            }
            other => return Err(io_error(format!("unexpected slice in output: {other}"))),
        }
        Ok(())
    };
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            commit(cur_id.take(), cur_mem.take())?;
            continue;
        }
        if let Some(id) = trimmed.strip_prefix("Id=") {
            if cur_id.is_some() {
                commit(cur_id.take(), cur_mem.take())?;
            }
            cur_id = Some(id);
        } else if let Some(mem) = trimmed.strip_prefix("MemoryMax=") {
            if cur_mem.replace(mem).is_some() {
                return Err(io_error("duplicate MemoryMax property in slice record"));
            }
        }
    }
    commit(cur_id.take(), cur_mem.take())?;
    let lab = lab_mb.ok_or_else(|| io_error("lab.slice could not be queried"))?;
    let agents = agents_mb.ok_or_else(|| io_error("agents.slice could not be queried"))?;
    Ok((lab, agents))
}

fn load_definition_in(
    runs_dir: &Path,
    run: &str,
    index: Option<&Mutex<RunIndex>>,
) -> io::Result<Arc<Value>> {
    if let Some(index) = index {
        index
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .definition_in(runs_dir, run)
    } else {
        let mut manifest = open_regular_nofollow(&runs_dir.join(run).join("manifest.json"))?;
        Ok(Arc::new(read_manifest_definition(&mut manifest)?))
    }
}

/// MiB promised to the computers in `units`, in `lab.slice` and `agents.slice`.
/// Reads only their manifests (reusing verified `RunIndex` entries when available), and refuses
/// to guess when one of them has no readable manifest.
#[cfg_attr(not(test), allow(dead_code))]
fn promised_memory_mb(runs_dir: &Path, units: &BTreeSet<String>) -> io::Result<(u64, u64)> {
    promised_memory_mb_in(runs_dir, units, None)
}

fn promised_memory_mb_in(
    runs_dir: &Path,
    units: &BTreeSet<String>,
    index: Option<&Mutex<RunIndex>>,
) -> io::Result<(u64, u64)> {
    let (mut vm_mb, mut agents_mb) = (0u64, 0u64);
    if let Some(index) = index {
        let mut idx = index.lock().unwrap_or_else(PoisonError::into_inner);
        for run in units
            .iter()
            .filter_map(|u| u.strip_prefix("computer@"))
            .filter(|run| is_valid_run_name(run))
        {
            let def = idx
                .definition_in(runs_dir, run)
                .map_err(|e| io_error(format!("{run} is on but its memory is not known: {e}")))?;
            vm_mb = vm_mb.saturating_add(vm_memory_budget_mb(&def));
            agents_mb = agents_mb.saturating_add(agent_cli_memory_budget_mb(&def));
        }
    } else {
        for run in units
            .iter()
            .filter_map(|u| u.strip_prefix("computer@"))
            .filter(|run| is_valid_run_name(run))
        {
            let def = load_definition_in(runs_dir, run, None)
                .map_err(|e| io_error(format!("{run} is on but its memory is not known: {e}")))?;
            vm_mb = vm_mb.saturating_add(vm_memory_budget_mb(&def));
            agents_mb = agents_mb.saturating_add(agent_cli_memory_budget_mb(&def));
        }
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

/// Runtime board-port attachment specification for one member computer of a `KvmLive` board.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoardPortSpec {
    pub group16: String,
    pub group_hex: String,
    pub member: String,
    pub attempt: u64,
    pub mode: String,
}

impl BoardPortSpec {
    fn validate(&self) -> io::Result<()> {
        if !is_valid_hex16(&self.group16) {
            return Err(invalid_data_error(format!(
                "invalid board group16: {}",
                self.group16
            )));
        }
        if decode_hex_32(&self.group_hex).is_none() || !self.group_hex.starts_with(&self.group16) {
            return Err(invalid_data_error(format!(
                "invalid board group_hex for {}",
                self.group16
            )));
        }
        if !is_valid_board_name(&self.member) {
            return Err(invalid_data_error(format!(
                "invalid board member: {}",
                self.member
            )));
        }
        if self.mode != "live" {
            return Err(invalid_data_error(format!(
                "unsupported board port mode: {}",
                self.mode
            )));
        }
        Ok(())
    }
}

/// Extracts `(group16, group_hex, member)` from a computer definition carrying a `board` binding.
pub(crate) fn board_member_binding(definition: &Value) -> Option<(String, String, String)> {
    let board = definition.get("board")?.as_object()?;
    let group_hex = board.get("group")?.as_str()?;
    let member = board.get("member")?.as_str()?;
    decode_hex_32(group_hex)?;
    if !is_valid_board_name(member) {
        return None;
    }
    Some((group_hex[..16].to_owned(), group_hex.to_owned(), member.to_owned()))
}

#[derive(Clone, Debug)]
pub(crate) struct VerifiedClosedBoard {
    pub group_hex: String,
    pub runs: BTreeMap<String, String>,
}

/// Strictly verifies via privilege-separated `board-op verify` + `board-op inspect` that
/// `/srv/lab/boards/<group16>` is a clean `Closed(Normal)` board and returns its verified full
/// group digest and bound `member -> run` table. Root never parses WAL/CAS bytes in-process.
pub(crate) fn verify_closed_normal_board(group16: &str) -> io::Result<Option<VerifiedClosedBoard>> {
    if !is_valid_hex16(group16) {
        return Ok(None);
    }
    let board_dir = state_path("boards").join(group16);
    if !board_dir.join("board.wal").exists() {
        return Ok(None);
    }
    let dir_str = path_to_str(&board_dir)?;
    let verified = match exec_board_op(&["verify", dir_str], None) {
        Ok(v) => v,
        Err(_) => return Ok(None),
    };
    if verified["ok"] != Value::Bool(true)
        || verified["status"].as_str() != Some("closed")
        || verified["close_reason"].as_str() != Some("normal")
    {
        return Ok(None);
    }
    let insp = match exec_board_op(&["inspect", dir_str], None) {
        Ok(v) => v,
        Err(_) => return Ok(None),
    };
    if insp["closed"] != Value::Bool(true) || insp["had_failure"] == Value::Bool(true) {
        return Ok(None);
    }
    let Some(group_hex) = insp["group"].as_str().filter(|g| {
        decode_hex_32(g).is_some() && g.starts_with(group16)
    }) else {
        return Ok(None);
    };
    let mut runs = BTreeMap::new();
    if let Some(members) = insp["members"].as_object() {
        for (m, mv) in members {
            if let Some(run_name) = mv["run"].as_str().filter(|r| is_valid_run_name(r)) {
                runs.insert(m.clone(), run_name.to_owned());
            }
        }
    }
    Ok(Some(VerifiedClosedBoard {
        group_hex: group_hex.to_owned(),
        runs,
    }))
}

/// Returns structured status for every non-discarded computer run. One is "active" once it can be
/// used: it has started, and agents may connect to it.
pub fn collect_runs_status() -> io::Result<Value> {
    let _lock = acquire_lab_lock()?;
    let mut verified_boards: BTreeMap<String, Option<VerifiedClosedBoard>> = BTreeMap::new();
    Ok(list_runs()?
        .into_iter()
        .map(|(id, c)| {
            let dir = state_path("runs").join(&c.run);
            let board_closed_normal =
                if let Some((group16, group_hex, member)) = board_member_binding(&c.definition) {
                    let cached = if let Some(found) = verified_boards.get(&group16) {
                        found.as_ref()
                    } else {
                        let verified = verify_closed_normal_board(&group16).ok().flatten();
                        verified_boards.insert(group16.clone(), verified);
                        verified_boards.get(&group16).and_then(Option::as_ref)
                    };
                    cached.is_some_and(|b| {
                        b.group_hex == group_hex
                            && b.runs.get(&member).map(String::as_str) == Some(c.run.as_str())
                    })
                } else {
                    false
                };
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
                    let asked = if board_closed_normal {
                        reqs.len()
                    } else {
                        c.definition["agents"][a]["requests"]
                            .as_array()
                            .map_or(0, Vec::len)
                    };
                    (
                        a.clone(),
                        json!({
                            "cli": c.definition["agents"][a]["cli"],
                            "commands": commands,
                            "said": said,
                            "asked": asked,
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
            if let Some((group16, group_hex, member)) = board_member_binding(&p.definition) {
                let complete = verify_closed_normal_board(&group16)?.is_some_and(|b| {
                    b.group_hex == group_hex
                        && b.runs.get(&member).map(String::as_str) == Some(p.run.as_str())
                }) && p
                    .agents
                    .values()
                    .flatten()
                    .all(|r| *r == RequestState::Finished);
                if p.active && complete {
                    let why = format!("{} is on, and is to be inherited from", p.run);
                    return Err(io::Error::new(io::ErrorKind::ResourceBusy, why));
                }
                if p.active || !complete {
                    return Err(io_error(format!(
                        "{} has not ended. Inherit from a snapshot of it instead",
                        p.run
                    )));
                }
                exec_checked("systemctl", ["stop", &format!("computer@{run}")])?;
                return Ok(Some(state_path("runs").join(&p.run)));
            }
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
    let parent_copy = new.join("parent.img");
    let (name, parent, old) = {
        // Nothing starts while this is held, so a parent that has ended keeps its disk as it is.
        let _lock = acquire_lab_lock()?;
        if let Some(run) = find(&id, None)? {
            return Ok(run);
        }
        let parent = find_parent(&d, |parent_id| find(parent_id, None))?;
        let old = parent.as_ref().map(|p| p.join("work.img"));
        if let Some(p) = &old {
            exec_checked(
                "cp",
                ["--reflink=always", path_to_str(p)?, path_to_str(&parent_copy)?],
            )?;
        }
        (allocate_run_id()?, parent, old)
    };
    if old.is_none() {
        File::create(&parent_copy)?.set_len(1 << 20)?;
    }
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

/// Per-run start prerequisites prepared safely outside `/srv/lab/.lock`.
/// Binds preparation to the exact `jobs/{run}/limit`, `limits.conf`, and optional `board.conf`
/// payload bytes so `start_within_memory` / `start_runs_batch` never trust stale pre-lock prep.
#[derive(Clone, Debug, Default)]
struct PreStart {
    jobs_limit_bytes: Option<Vec<u8>>,
    limits_conf_bytes: Option<Vec<u8>>,
    board_conf_bytes: Option<Vec<u8>>,
}

fn read_regular_nofollow(path: &Path) -> io::Result<Vec<u8>> {
    let mut f = open_regular_nofollow(path)?;
    let mut bytes = Vec::new();
    f.read_to_end(&mut bytes)?;
    Ok(bytes)
}

/// Removes a freshly created `/run/lab/{run}` directory if `start_within_memory` fails before
/// `systemctl start computer@{run}` succeeds.
struct RuntimeDirGuard {
    dir: Option<PathBuf>,
}

impl RuntimeDirGuard {
    fn new(dir: PathBuf) -> Self {
        Self { dir: Some(dir) }
    }

    fn disarm(&mut self) {
        self.dir = None;
    }
}

impl Drop for RuntimeDirGuard {
    fn drop(&mut self) {
        if let Some(dir) = self.dir.take() {
            let _ = fs::remove_dir_all(dir);
        }
    }
}

fn prepare_jobs_limit(run_name: &str, d: &Value) -> io::Result<Vec<u8>> {
    let jobs_root = state_path("jobs");
    fs::create_dir_all(&jobs_root)?;
    let jobs = jobs_root.join(run_name);
    match fs::create_dir(&jobs) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
        Err(e) => return Err(e),
    }
    // Validate `jobs/{run}` is a real directory without following symlinks BEFORE mutating owner/mode.
    let _dir = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(&jobs)?;
    give(&jobs, "agents", "agents", 0o770)?;
    let bytes = d["inkling"].to_string().into_bytes();
    let limit_path = jobs.join("limit");
    if read_regular_nofollow(&limit_path).ok().as_deref() != Some(bytes.as_slice()) {
        write_file_atomic(&limit_path, &bytes)?;
    }
    Ok(bytes)
}

/// Prepares `jobs/{run}/limit` and systemd unit drop-in limits outside `/srv/lab/.lock` for an off,
/// non-discarded run so concurrent starts do not serialize Btrfs fsyncs or `busctl`/`daemon-reload`
/// under the global lab lock.
fn prepare_start_outside_lock(
    run_name: &str,
    by: Option<&PlanOwner>,
    index: Option<&Mutex<RunIndex>>,
) -> io::Result<PreStart> {
    let runs_dir = state_path("runs");
    let run_dir = runs_dir.join(run_name);
    if run_dir.join("discarded").exists() || lab::has_runtime_dir(run_name) {
        return Ok(PreStart::default());
    }
    let def = load_definition_in(&runs_dir, run_name, index)?;
    if by.is_some() {
        let c = observe_run(&run_dir, run_name, Arc::clone(&def), &BTreeSet::new());
        if c.is_complete() || c.agents.values().any(|r| !r.is_empty()) {
            return Ok(PreStart::default());
        }
    }
    let jobs_bytes = prepare_jobs_limit(run_name, &def)?;
    let limits_bytes = format_systemd_limits_conf(&def).into_bytes();
    set_unit_limits(run_name, &def)?;
    Ok(PreStart {
        jobs_limit_bytes: Some(jobs_bytes),
        limits_conf_bytes: Some(limits_bytes),
        board_conf_bytes: None,
    })
}

/// Formats `/run/systemd/system/board-port@{run}.service.d/board.conf` binding ONLY
/// `/srv/lab/boards/<group16>` and setting the exact `BOARD_*` environment variables.
pub(crate) fn format_board_port_conf(spec: &BoardPortSpec) -> io::Result<String> {
    spec.validate()?;
    let board_dir = format!(
        "{}/boards/{}",
        lab_primitives::constants::LAB_STATE_ROOT,
        spec.group16
    );
    Ok(format!(
        "[Service]\nBindPaths={board_dir}\nEnvironment=BOARD_DIR={board_dir} BOARD_MEMBER={} BOARD_ATTEMPT={} BOARD_GROUP={} BOARD_MODE={}\n",
        spec.member, spec.attempt, spec.group_hex, spec.mode
    ))
}

/// Removes `/run/systemd/system/board-port@{run}.service.d/board.conf` (and the drop-in dir if
/// empty) so a later manual `lab start` can never re-expose `vsock_4` with stale board bindings.
pub(crate) fn remove_board_port_dropin(run_name: &str) -> io::Result<()> {
    let dir = Path::new(SYSTEMD_RUNTIME_UNITS).join(format!("board-port@{run_name}.service.d"));
    let conf = dir.join("board.conf");
    match fs::remove_file(&conf) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    match fs::remove_dir(&dir) {
        Ok(()) => {}
        Err(e)
            if e.kind() == io::ErrorKind::NotFound
                || e.kind() == io::ErrorKind::DirectoryNotEmpty
                || e.raw_os_error() == Some(libc::ENOTEMPTY) => {}
        Err(e) => return Err(e),
    }
    Ok(())
}

/// RAII cleanup guard that removes freshly written `board.conf` drop-ins unless disarmed once the
/// batch has committed its starts.
struct BoardConfCleanupGuard {
    runs: Vec<String>,
}

impl BoardConfCleanupGuard {
    fn new() -> Self {
        Self { runs: Vec::new() }
    }

    fn track(&mut self, run_name: &str) {
        if !self.runs.iter().any(|r| r == run_name) {
            self.runs.push(run_name.to_owned());
        }
    }

    fn disarm(&mut self) {
        self.runs.clear();
    }
}

impl Drop for BoardConfCleanupGuard {
    fn drop(&mut self) {
        for run in &self.runs {
            let _ = remove_board_port_dropin(run);
        }
    }
}

fn daemon_reload_lock() -> &'static Mutex<()> {
    static DAEMON_RELOAD_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    DAEMON_RELOAD_LOCK.get_or_init(|| Mutex::new(()))
}

/// Extracts double-quoted tokens from a single `busctl get-property` output line.
fn parse_busctl_quoted_strings(line: &str) -> io::Result<Vec<String>> {
    let mut out = Vec::new();
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            i += 1;
            let mut s = String::new();
            let mut closed = false;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 1;
                    s.push(bytes[i] as char);
                    i += 1;
                } else if bytes[i] == b'"' {
                    i += 1;
                    closed = true;
                    break;
                } else {
                    s.push(bytes[i] as char);
                    i += 1;
                }
            }
            if !closed {
                return Err(invalid_data_error(format!(
                    "unterminated quoted string in busctl output: {line:?}"
                )));
            }
            out.push(s);
        } else {
            i += 1;
        }
    }
    Ok(out)
}

/// Verifies that `busctl get-property ... BindPaths Environment` on `board-port@{run}.service`
/// reports the exact single `BindPaths=/srv/lab/boards/<group16>` and all five `BOARD_*` env vars.
fn parse_busctl_board_port(text: &str, spec: &BoardPortSpec) -> io::Result<bool> {
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() != 2 {
        return Err(invalid_data_error(format!(
            "unexpected busctl board-port property output: {text:?}"
        )));
    }
    let bp_line = lines[0];
    let env_line = lines[1];
    if !bp_line.starts_with("a(ssbt) ") || !env_line.starts_with("as ") {
        return Err(invalid_data_error(format!(
            "malformed busctl board-port property types: {text:?}"
        )));
    }
    let board_dir = format!(
        "{}/boards/{}",
        lab_primitives::constants::LAB_STATE_ROOT,
        spec.group16
    );
    let bp_strings = parse_busctl_quoted_strings(bp_line)?;
    if bp_strings != [board_dir.as_str(), board_dir.as_str()] {
        return Ok(false);
    }
    let env_strings = parse_busctl_quoted_strings(env_line)?;
    let expected = [
        format!("BOARD_DIR={board_dir}"),
        format!("BOARD_MEMBER={}", spec.member),
        format!("BOARD_ATTEMPT={}", spec.attempt),
        format!("BOARD_GROUP={}", spec.group_hex),
        format!("BOARD_MODE={}", spec.mode),
    ];
    let board_vars: Vec<&String> = env_strings
        .iter()
        .filter(|e| e.starts_with("BOARD_"))
        .collect();
    if board_vars.len() != expected.len() {
        return Ok(false);
    }
    Ok(expected.iter().all(|want| env_strings.iter().any(|got| got == want)))
}

fn loaded_board_port_matches(run_name: &str, spec: &BoardPortSpec) -> io::Result<bool> {
    let out = Command::new("busctl")
        .args(["get-property", "org.freedesktop.systemd1"])
        .arg(format!(
            "/org/freedesktop/systemd1/unit/board_2dport_40{run_name}_2eservice"
        ))
        .args(["org.freedesktop.systemd1.Service", "BindPaths", "Environment"])
        .output()?;
    if !out.status.success() {
        return Err(io_error(format!(
            "systemd doesn't say the board-port config of {run_name}"
        )));
    }
    parse_busctl_board_port(&String::from_utf8_lossy(&out.stdout), spec)
}

fn write_limits_dropin_file(run_name: &str, d: &Value) -> io::Result<Vec<u8>> {
    let unit = Path::new(SYSTEMD_RUNTIME_UNITS).join(format!("computer@{run_name}.service.d"));
    fs::create_dir_all(&unit)?;
    let conf_path = unit.join("limits.conf");
    let conf_bytes = format_systemd_limits_conf(d).into_bytes();
    if read_regular_nofollow(&conf_path).ok().as_deref() != Some(conf_bytes.as_slice()) {
        write_file_atomic(&conf_path, &conf_bytes)?;
    }
    Ok(conf_bytes)
}

fn write_board_port_dropin_file(run_name: &str, spec: &BoardPortSpec) -> io::Result<Vec<u8>> {
    let unit = Path::new(SYSTEMD_RUNTIME_UNITS).join(format!("board-port@{run_name}.service.d"));
    fs::create_dir_all(&unit)?;
    let conf_path = unit.join("board.conf");
    let conf_bytes = format_board_port_conf(spec)?.into_bytes();
    if read_regular_nofollow(&conf_path).ok().as_deref() != Some(conf_bytes.as_slice()) {
        write_file_atomic(&conf_path, &conf_bytes)?;
    }
    Ok(conf_bytes)
}

/// Verifies every `(run_name, definition, optional board spec)` drop-in via `busctl`, coalescing
/// `systemctl daemon-reload` to at most one call for the whole batch.
fn ensure_batch_dropins_loaded(checks: &[(&str, &Value, Option<&BoardPortSpec>)]) -> io::Result<()> {
    let all_match = || -> io::Result<bool> {
        for &(run_name, def, board_spec) in checks {
            if loaded_unit_limits(run_name)? != systemd_limits(def) {
                return Ok(false);
            }
            if let Some(spec) = board_spec {
                if !loaded_board_port_matches(run_name, spec)? {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    };
    if all_match()? {
        return Ok(());
    }
    let _reload = daemon_reload_lock()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if all_match()? {
        return Ok(());
    }
    exec_checked("systemctl", ["daemon-reload"])?;
    for &(run_name, def, board_spec) in checks {
        let wanted = systemd_limits(def);
        let loaded = loaded_unit_limits(run_name)?;
        if wanted != loaded {
            return Err(io_error(format!(
                "systemd would start {run_name} with limits {loaded:?}, not {wanted:?}"
            )));
        }
        if let Some(spec) = board_spec {
            if !loaded_board_port_matches(run_name, spec)? {
                return Err(io_error(format!(
                    "systemd would start board-port@{run_name} without its board drop-in"
                )));
            }
        }
    }
    Ok(())
}

fn rollback_started_unit(run_name: &str, has_board_port: bool) {
    let unit = format!("computer@{run_name}");
    let _ = Command::new("systemctl")
        .args([
            "stop",
            &unit,
            &format!("board-port@{run_name}.socket"),
            &format!("board-port@{run_name}.service"),
            &format!("queue@{run_name}.socket"),
            &format!("queue@{run_name}"),
            &format!("trace@{run_name}.socket"),
            &format!("trace@{run_name}"),
            &format!("net@{run_name}"),
        ])
        .status();
    if has_board_port {
        let _ = remove_board_port_dropin(run_name);
    }
}

/// Starts a batch of computers (such as all `M` members of a `KvmLive` board) atomically under a
/// single `/srv/lab/.lock` acquisition, checking aggregate `lab.slice` + `agents.slice` budgets,
/// cross-member and active IPv4 collisions, `PlanOwner` ownership, and non-blocking per-run
/// sealing locks, writing & `busctl`-verifying `board-port@{run}.service.d/board.conf` drop-ins
/// with coalesced `daemon-reload`, rolling back every started unit on error, and booting all `M`
/// guests side-by-side outside the lock.
pub fn start_runs_batch(
    runs: &[(&str, Option<&BoardPortSpec>)],
    by: Option<&PlanOwner>,
    index: Option<&Mutex<RunIndex>>,
) -> io::Result<Started> {
    if runs.is_empty() {
        return Ok(Started::On);
    }
    let mut seen_names = BTreeSet::new();
    for &(run_name, board_spec) in runs {
        if !is_valid_run_name(run_name) {
            return Err(io_error(format!("invalid run name: {run_name}")));
        }
        if !seen_names.insert(run_name) {
            return Err(io_error(format!("duplicate run in batch: {run_name}")));
        }
        if let Some(spec) = board_spec {
            spec.validate()?;
        }
    }

    let runs_dir = state_path("runs");
    let mut board_conf_guard = BoardConfCleanupGuard::new();

    // 1. Prepare jobs limits and systemd drop-ins OUTSIDE `/srv/lab/.lock`, coalescing reload.
    let mut pre_map: BTreeMap<String, PreStart> = BTreeMap::new();
    let mut pre_defs: Vec<(String, Arc<Value>, Option<&BoardPortSpec>)> = Vec::new();
    for &(run_name, board_spec) in runs {
        let run_dir = runs_dir.join(run_name);
        if run_dir.join("discarded").exists() || lab::has_runtime_dir(run_name) {
            pre_map.insert(run_name.to_owned(), PreStart::default());
            continue;
        }
        let def = load_definition_in(&runs_dir, run_name, index)?;
        if by.is_some() {
            let c = observe_run(&run_dir, run_name, Arc::clone(&def), &BTreeSet::new());
            let was_used = if board_spec.is_some() {
                c.agents.values().any(|r| !r.is_empty())
            } else {
                c.is_complete() || c.agents.values().any(|r| !r.is_empty())
            };
            if was_used {
                pre_map.insert(run_name.to_owned(), PreStart::default());
                continue;
            }
        }
        let jobs_bytes = prepare_jobs_limit(run_name, &def)?;
        let limits_bytes = write_limits_dropin_file(run_name, &def)?;
        let board_bytes = match board_spec {
            Some(spec) => {
                board_conf_guard.track(run_name);
                Some(write_board_port_dropin_file(run_name, spec)?)
            }
            None => None,
        };
        pre_map.insert(
            run_name.to_owned(),
            PreStart {
                jobs_limit_bytes: Some(jobs_bytes),
                limits_conf_bytes: Some(limits_bytes),
                board_conf_bytes: board_bytes,
            },
        );
        pre_defs.push((run_name.to_owned(), def, board_spec));
    }
    if !pre_defs.is_empty() {
        let checks: Vec<(&str, &Value, Option<&BoardPortSpec>)> = pre_defs
            .iter()
            .map(|(r, d, b)| (r.as_str(), d.as_ref(), *b))
            .collect();
        ensure_batch_dropins_loaded(&checks)?;
    }

    // 2. Acquire `/srv/lab/.lock` ONCE for the whole batch: verify budgets, ownership, IPv4
    //    uniqueness, and sealing locks before mutating any run, then start atomically.
    let started_by_us: Vec<String>;
    {
        let _lock = acquire_lab_lock()?;
        for &(run_name, _) in runs {
            if runs_dir.join(run_name).join("discarded").exists() {
                return Err(io_error(format!("{run_name} was discarded")));
            }
        }
        let computers = computers_with_memory()?;
        let holding: BTreeSet<String> = computers.into_keys().collect();
        let (vm_promised, agents_promised) = promised_memory_mb_in(&runs_dir, &holding, index)?;

        struct BatchEntry<'a> {
            run_name: &'a str,
            board_spec: Option<&'a BoardPortSpec>,
            def: Arc<Value>,
            on: bool,
            was_used: bool,
            stopped_stale: bool,
        }
        let mut entries = Vec::with_capacity(runs.len());
        for &(run_name, board_spec) in runs {
            let run_dir = runs_dir.join(run_name);
            let unit = format!("computer@{run_name}");
            let def = load_definition_in(&runs_dir, run_name, index)?;
            let c = observe_run(&run_dir, run_name, Arc::clone(&def), &holding);
            let mut stopped_stale = false;
            if !holding.contains(&unit) && lab::has_runtime_dir(run_name) {
                lab::stop_run(run_name, None)?;
                stopped_stale = true;
            }
            let on = lab::has_runtime_dir(run_name);
            let owner = PlanOwner::read(&run_dir)?;
            let owned_by_caller =
                by.is_none_or(|caller| owner.as_ref().is_some_and(|o| o.plan_id == caller.plan_id));
            if on && !owned_by_caller {
                let whom = owner.map_or_else(|| "a person".to_owned(), |o| format!("plan {}", o.plan_id));
                return Err(io::Error::new(
                    io::ErrorKind::ResourceBusy,
                    format!("{run_name} is on for {whom}"),
                ));
            }
            let was_used = if board_spec.is_some() {
                c.agents.values().any(|r| !r.is_empty())
            } else {
                c.is_complete() || c.agents.values().any(|r| !r.is_empty())
            };
            entries.push(BatchEntry {
                run_name,
                board_spec,
                def,
                on,
                was_used,
                stopped_stale,
            });
        }

        if entries.iter().all(|e| e.on) {
            board_conf_guard.disarm();
            started_by_us = Vec::new();
        } else {
            let any_on = entries.iter().any(|e| e.on);
            if by.is_some() && entries.iter().any(|e| !e.on && e.was_used) {
                if !any_on {
                    return Ok(Started::Over);
                }
                return Err(io_error(
                    "some batch members were already used while others are still active",
                ));
            }

            let to_start: Vec<&BatchEntry<'_>> = entries.iter().filter(|e| !e.on).collect();
            let (lab_max_mb, agents_max_mb) = slice_memory_limits_mb()?;
            let need_vm_mb = to_start
                .iter()
                .map(|e| vm_memory_budget_mb(&e.def))
                .fold(0u64, u64::saturating_add);
            let need_agents_mb = to_start
                .iter()
                .map(|e| agent_cli_memory_budget_mb(&e.def))
                .fold(0u64, u64::saturating_add);
            if need_vm_mb > lab_max_mb.saturating_sub(vm_promised)
                || need_agents_mb > agents_max_mb.saturating_sub(agents_promised)
            {
                return Ok(Started::NoRoom);
            }

            // Check both active host IPv4 collisions AND cross-member collisions within this batch.
            let mut batch_ipv4_slots: BTreeMap<u32, &str> = BTreeMap::new();
            for e in &to_start {
                let n = parse_run_number(e.run_name)?;
                if e.def["network"] == "internet" {
                    if let Some(other) = active_ipv4_collision(
                        &runs_dir,
                        Path::new(LAB_RUNTIME_ROOT),
                        &holding,
                        e.run_name,
                        n,
                    )? {
                        return Err(io::Error::new(
                            io::ErrorKind::ResourceBusy,
                            format!("{} shares IPv4 address with active {other}", e.run_name),
                        ));
                    }
                    let slot = run_ipv4_slot(n);
                    if let Some(other) = batch_ipv4_slots.insert(slot, e.run_name) {
                        return Err(io::Error::new(
                            io::ErrorKind::ResourceBusy,
                            format!("{} shares IPv4 address with batch member {other}", e.run_name),
                        ));
                    }
                }
            }

            // Acquire non-blocking sealing locks on all runs in sorted name order before mutating.
            let mut lock_order: Vec<&str> = to_start.iter().map(|e| e.run_name).collect();
            lock_order.sort_unstable();
            let mut run_locks = Vec::with_capacity(lock_order.len());
            for run_name in lock_order {
                let run_dir = runs_dir.join(run_name);
                let l = lock(File::open(&run_dir)?, libc::LOCK_NB)?.ok_or_else(|| {
                    let why =
                        format!("{run_name} is being stopped or its evidence sealed. Try again");
                    io::Error::new(io::ErrorKind::ResourceBusy, why)
                })?;
                run_locks.push(l);
            }

            // Revalidate jobs limits, limits.conf, and board.conf BEFORE removing any seal,
            // writing PlanOwner, sizing scratch.img, or creating /run/lab/{run}.
            let mut need_dropin_check: Vec<(&str, &Value, Option<&BoardPortSpec>)> = Vec::new();
            for e in &to_start {
                let pre = pre_map.get(e.run_name);
                let want_jobs = e.def["inkling"].to_string().into_bytes();
                let jobs_path = state_path("jobs").join(e.run_name).join("limit");
                let jobs_ok = pre.and_then(|p| p.jobs_limit_bytes.as_deref())
                    == Some(want_jobs.as_slice())
                    && read_regular_nofollow(&jobs_path).ok().as_deref()
                        == Some(want_jobs.as_slice());
                if !jobs_ok {
                    prepare_jobs_limit(e.run_name, &e.def)?;
                }

                let limits_path = Path::new(SYSTEMD_RUNTIME_UNITS)
                    .join(format!("computer@{}.service.d", e.run_name))
                    .join("limits.conf");
                let want_limits = format_systemd_limits_conf(&e.def).into_bytes();
                let limits_ok = !e.stopped_stale
                    && pre.and_then(|p| p.limits_conf_bytes.as_deref())
                        == Some(want_limits.as_slice())
                    && read_regular_nofollow(&limits_path).ok().as_deref()
                        == Some(want_limits.as_slice());
                if !limits_ok {
                    write_limits_dropin_file(e.run_name, &e.def)?;
                }

                let mut board_ok = true;
                if let Some(spec) = e.board_spec {
                    let board_path = Path::new(SYSTEMD_RUNTIME_UNITS)
                        .join(format!("board-port@{}.service.d", e.run_name))
                        .join("board.conf");
                    let want_board = format_board_port_conf(spec)?.into_bytes();
                    board_ok = !e.stopped_stale
                        && pre.and_then(|p| p.board_conf_bytes.as_deref())
                            == Some(want_board.as_slice())
                        && read_regular_nofollow(&board_path).ok().as_deref()
                            == Some(want_board.as_slice());
                    if !board_ok {
                        board_conf_guard.track(e.run_name);
                        write_board_port_dropin_file(e.run_name, spec)?;
                    }
                }
                if !limits_ok || !board_ok {
                    need_dropin_check.push((e.run_name, e.def.as_ref(), e.board_spec));
                }
            }
            if !need_dropin_check.is_empty() {
                ensure_batch_dropins_loaded(&need_dropin_check)?;
            }

            // Atomically start every member; roll back ALL started members on any error.
            let mut started_guards: Vec<(&str, bool, RuntimeDirGuard)> =
                Vec::with_capacity(to_start.len());
            for e in &to_start {
                let run_name = e.run_name;
                let run_dir = runs_dir.join(run_name);
                let n = parse_run_number(run_name)?;
                let has_board = e.board_spec.is_some();

                let start_one = || -> io::Result<RuntimeDirGuard> {
                    match fs::remove_file(run_dir.join(evidence::SEAL)) {
                        Err(err) if err.kind() != io::ErrorKind::NotFound => return Err(err),
                        _ => {}
                    }
                    PlanOwner::replace(&run_dir, by)?;
                    let scratch = run_dir.join("scratch.img");
                    let mut create = OpenOptions::new();
                    create
                        .write(true)
                        .create(true)
                        .truncate(false)
                        .custom_flags(libc::O_NOFOLLOW);
                    create.open(&scratch)?.set_len(disk_size_bytes(&e.def))?;
                    give(&scratch, "computers", "computers", 0o600)?;
                    let lines = Path::new(LAB_RUNTIME_ROOT).join(run_name);
                    fs::create_dir(&lines)?;
                    let runtime_guard = RuntimeDirGuard::new(lines.clone());
                    write_file_atomic(&lines.join("machine"), format_machine_env(&e.def, n).as_bytes())?;
                    give(&lines, "computers", "agents", 0o750)?;
                    if has_board {
                        if let Err(err) = exec_checked(
                            "systemctl",
                            ["start", &format!("board-port@{run_name}.socket")],
                        ) {
                            rollback_started_unit(run_name, true);
                            return Err(err);
                        }
                    }
                    if let Err(err) = exec_checked("systemctl", ["start", &format!("computer@{run_name}")]) {
                        rollback_started_unit(run_name, has_board);
                        return Err(err);
                    }
                    Ok(runtime_guard)
                };

                match start_one() {
                    Ok(guard) => started_guards.push((run_name, has_board, guard)),
                    Err(err) => {
                        for (prev_run, prev_board, prev_guard) in started_guards.drain(..).rev() {
                            rollback_started_unit(prev_run, prev_board);
                            drop(prev_guard);
                        }
                        return Err(err);
                    }
                }
            }

            started_by_us = started_guards
                .iter()
                .map(|(r, _, _)| (*r).to_owned())
                .collect();
            for (_, _, mut g) in started_guards {
                g.disarm();
            }
            board_conf_guard.disarm();
            drop(run_locks);
        }
    }

    // 3. Boot all M guests side-by-side outside `/srv/lab/.lock`.
    let results: Vec<io::Result<()>> = thread::scope(|s| {
        let handles: Vec<_> = runs
            .iter()
            .map(|&(run_name, _)| s.spawn(move || wait_until_ready(run_name)))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
            .collect()
    });
    if let Some(first_err) = results.into_iter().find_map(Result::err) {
        let plan_id = by.map(|o| o.plan_id.as_str());
        for run_name in &started_by_us {
            let _ = lab::stop_run(run_name, plan_id);
        }
        return Err(first_err);
    }
    Ok(Started::On)
}

/// Starts a computer VM for a node of a plan, or for a person, when slice memory budgets permit, and
/// waits until its guest answers. If another plan has it on, that is an error of kind `ResourceBusy`.
pub fn start_run(run_name: &str, by: Option<&PlanOwner>) -> io::Result<Started> {
    start_run_inner(run_name, by, None)
}

/// `start_run` for a caller that keeps a `RunIndex`, avoiding repeated `manifest.json` parses
/// inside the global lab lock.
pub fn start_run_indexed(
    run_name: &str,
    by: Option<&PlanOwner>,
    index: &Mutex<RunIndex>,
) -> io::Result<Started> {
    start_run_inner(run_name, by, Some(index))
}

fn start_run_inner(
    run_name: &str,
    by: Option<&PlanOwner>,
    index: Option<&Mutex<RunIndex>>,
) -> io::Result<Started> {
    let pre = prepare_start_outside_lock(run_name, by, index)?;
    let started = start_within_memory(run_name, by, index, pre)?;
    if started == Started::On {
        wait_until_ready(run_name)?;
    }
    Ok(started)
}

/// Promises memory to a computer and starts its unit, both under the lab lock. From then on the
/// unit itself holds the promise, so the guest boots without the lock.
///
/// `systemctl start computer@{run}` remains synchronous inside the lab lock so `computer@{run}` is
/// `active` (not queued/`activating`) before the lock drops: `computers_with_memory()` sees it
/// directly in `list-units`, `wait_until_ready`'s death check never false-positives on slow `net@`,
/// `wait_while_starting` (snapshot/archive) never misses a starting VM, and `net@` errors surface
/// immediately.
fn start_within_memory(
    run_name: &str,
    by: Option<&PlanOwner>,
    index: Option<&Mutex<RunIndex>>,
    pre: PreStart,
) -> io::Result<Started> {
    let _lock = acquire_lab_lock()?;
    let run_dir = state_path("runs").join(run_name);
    if run_dir.join("discarded").exists() {
        return Err(io_error(format!("{run_name} was discarded")));
    }
    let computers = computers_with_memory()?;
    let unit = format!("computer@{run_name}");
    let holding: BTreeSet<String> = computers.into_keys().collect();
    let runs_dir = state_path("runs");
    let (vm_promised, agents_promised) = promised_memory_mb_in(&runs_dir, &holding, index)?;
    let def = load_definition_in(&runs_dir, run_name, index)?;
    let c = observe_run(&run_dir, run_name, def, &holding);
    let mut stopped_stale = false;
    if lab::has_runtime_dir(run_name) && !holding.contains(&unit) {
        lab::stop_run(run_name, None)?; // it ended by itself, and what served it is still there
        stopped_stale = true;
    }
    let on = lab::has_runtime_dir(run_name);
    let was_used = c.is_complete() || c.agents.values().any(|r| !r.is_empty());
    if by.is_some() && was_used && !on {
        return Ok(Started::Over);
    }
    let d = &c.definition;
    let room = if on {
        false
    } else {
        let (lab_max_mb, agents_max_mb) = slice_memory_limits_mb()?;
        vm_memory_budget_mb(d) <= lab_max_mb.saturating_sub(vm_promised)
            && agent_cli_memory_budget_mb(d) <= agents_max_mb.saturating_sub(agents_promised)
    };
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
    // Validate/apply jobs limit and systemd unit limits BEFORE removing evidence seal, claiming
    // ownership, allocating scratch disk, or creating `/run/lab/{run}`, so any limits failure
    // leaves the run cleanly untouched. Uses `read_regular_nofollow` to reject symlink spoofing.
    let want_jobs_bytes = d["inkling"].to_string().into_bytes();
    let jobs_limit_path = state_path("jobs").join(run_name).join("limit");
    let jobs_matches = pre.jobs_limit_bytes.as_deref() == Some(want_jobs_bytes.as_slice())
        && read_regular_nofollow(&jobs_limit_path).ok().as_deref()
            == Some(want_jobs_bytes.as_slice());
    if !jobs_matches {
        prepare_jobs_limit(run_name, d)?;
    }
    let limits_conf = Path::new(SYSTEMD_RUNTIME_UNITS)
        .join(format!("computer@{run_name}.service.d"))
        .join("limits.conf");
    let want_limits_bytes = format_systemd_limits_conf(d).into_bytes();
    let limits_matches = !stopped_stale
        && pre.limits_conf_bytes.as_deref() == Some(want_limits_bytes.as_slice())
        && read_regular_nofollow(&limits_conf).ok().as_deref()
            == Some(want_limits_bytes.as_slice());
    if !limits_matches {
        set_unit_limits(run_name, d)?;
    }
    match fs::remove_file(run_dir.join(evidence::SEAL)) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
        _ => {} // its files may change from now on. The next line makes this durable
    }
    PlanOwner::replace(&run_dir, by)?; // before it counts as on
    let scratch = run_dir.join("scratch.img");
    // Each time, for the last start may have been cut off between the two.
    let mut create = OpenOptions::new();
    create.write(true).create(true).truncate(false).custom_flags(libc::O_NOFOLLOW);
    create.open(&scratch)?.set_len(disk_size_bytes(d))?;
    give(&scratch, "computers", "computers", 0o600)?;
    let lines = Path::new(LAB_RUNTIME_ROOT).join(run_name);
    fs::create_dir(&lines)?;
    let mut runtime_guard = RuntimeDirGuard::new(lines.clone());
    write_file_atomic(&lines.join("machine"), format_machine_env(d, n).as_bytes())?;
    give(&lines, "computers", "agents", 0o750)?;
    if let Err(err) = exec_checked("systemctl", ["start", &unit]) {
        // Roll back any partially-started Requires= units while holding both the lab lock and
        // per-run lock; `runtime_guard` removes `/run/lab/{run}` on return.
        let _ = Command::new("systemctl")
            .args([
                "stop",
                &unit,
                &format!("queue@{run_name}.socket"),
                &format!("queue@{run_name}"),
                &format!("trace@{run_name}.socket"),
                &format!("trace@{run_name}"),
                &format!("net@{run_name}"),
            ])
            .status();
        return Err(err);
    }
    runtime_guard.disarm();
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
    let conf_path = unit.join("limits.conf");
    let conf_bytes = format_systemd_limits_conf(d).into_bytes();
    if read_regular_nofollow(&conf_path).ok().as_deref() != Some(conf_bytes.as_slice()) {
        write_file_atomic(&conf_path, &conf_bytes)?;
    }
    let wanted = systemd_limits(d);
    if loaded_unit_limits(run_name)? == wanted {
        return Ok(());
    }
    // Coalesce concurrent `daemon-reload` calls across launch threads so one reload covers all
    // already-written `limits.conf` drop-ins instead of hammering PID 1 in parallel.
    let _reload = daemon_reload_lock()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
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
    let mut poll = PollBackoff::new(GUEST_BOOT_POLL_MIN_MS, GUEST_BOOT_POLL_MAX_MS);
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
        let remaining = GUEST_BOOT_TIMEOUT.saturating_sub(began.elapsed());
        if remaining.is_zero() {
            break;
        }
        thread::sleep(poll.next_delay().min(remaining));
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

/// Records request `n` for `agent` by atomically writing `{n}-prompt.txt` (`O_CREAT|O_EXCL|O_NOFOLLOW`),
/// querying only `computer@{run_name}` (instead of enumerating every systemd unit), reusing verified
/// `RunIndex` manifests when supplied, and optionally deferring `fsync_dir` when the caller creates
/// `{n}.jsonl` and syncs the directory immediately after.
///
/// Caller holds `/srv/lab/.lock` (shared or exclusive) and the per-run lock on `runs/{run_name}`.
pub(crate) fn prepare_agent_request_indexed(
    run_name: &str,
    agent: &str,
    n: usize,
    index: Option<&Mutex<RunIndex>>,
    sync_dir: bool,
) -> io::Result<AgentRequestSpec> {
    let runs_dir = state_path("runs");
    let dir = runs_dir.join(run_name);
    let definition = load_definition_in(&runs_dir, run_name, index)?;
    let active = lab::is_systemd_unit_active(&format!("computer@{run_name}"))?;
    let ready = is_ready(&Path::new(LAB_RUNTIME_ROOT).join(run_name))?;
    let agents_uid = lab::lookup_uid("agents")?;
    let agents_gid = lab::lookup_gid("agents")?;
    let mut agents = BTreeMap::new();
    for a in definition["agents"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(a, _)| a)
    {
        let mut requests = Vec::new();
        if a == agent {
            let trace = agent_trace_dir(&dir, a);
            while dir
                .join(format!("conversations/{a}/{}-prompt.txt", requests.len() + 1))
                .exists()
            {
                let k = requests.len() + 1;
                let exit_path = trace.join(format!("{a}-{k}.exit"));
                requests.push(
                    match fs::read_to_string(&exit_path).map(|s| s.trim().parse::<i64>()) {
                        Ok(Ok(0)) => RequestState::Finished,
                        Ok(Ok(code)) => RequestState::Failed(code),
                        _ => RequestState::Unknown,
                    },
                );
            }
        }
        agents.insert(a.clone(), requests);
    }
    let c = ComputerRun {
        run: run_name.into(),
        active,
        share_active: false,
        definition,
        agents,
    };
    prepare_agent_request_in(
        &runs_dir,
        run_name,
        agent,
        n,
        &c,
        ready,
        agents_uid,
        agents_gid,
        sync_dir,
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
    sync_dir: bool,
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
    if sync_dir {
        fsync_dir(&folder)?;
    }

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
            prepare_agent_request_in(&runs_dir, "r0002", "second", 1, &run, true, uid, gid, true)
                .unwrap();
        assert!(!req1.continues, "new child agent must NOT continue incompatible parent session");
        // Second request within the same run still continues.
        run.agents.insert("second".to_owned(), vec![RequestState::Finished]);
        let req2 =
            prepare_agent_request_in(&runs_dir, "r0002", "second", 2, &run, true, uid, gid, true)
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
            prepare_agent_request_in(&runs_dir, "r0002", "first", 1, &run, true, uid, gid, true).unwrap();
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
            prepare_agent_request_in(&runs_dir, "r0002", "first", 1, &run, true, uid, gid, true).unwrap();
        assert!(!req1.continues, "same-name different-CLI agent must NOT continue");
        run.agents.insert("first".to_owned(), vec![RequestState::Finished]);
        let req2 =
            prepare_agent_request_in(&runs_dir, "r0002", "first", 2, &run, true, uid, gid, true).unwrap();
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
            prepare_agent_request_in(&runs_dir, "r0001", "i", 1, &run, true, uid, gid, true).unwrap();
        assert_eq!(sampled.sample, 3);
        assert_eq!(sampled.temperature, Some(0.6));
        assert_eq!(sampled.top_p, Some(0.95));
        assert_eq!(sampled.max_tokens, Some(1024));
        assert_eq!(sampled.seed, Some(99));

        let default =
            prepare_agent_request_in(&runs_dir, "r0001", "d", 1, &run, true, uid, gid, true).unwrap();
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

    #[test]
    fn parse_slice_memory_limits_mb_parses_combined_show_and_fails_closed() {
        let std_out = "Id=lab.slice\nMemoryMax=38654705664\n\nId=agents.slice\nMemoryMax=12884901888\n";
        assert_eq!(parse_slice_memory_limits_mb(std_out).unwrap(), (36 * 1024, 12 * 1024));

        // Contiguous stanzas without blank separator, reversed order, and MemoryMax before Id are handled.
        let compact = "Id=agents.slice\nMemoryMax=12884901888\nId=lab.slice\nMemoryMax=38654705664\n";
        assert_eq!(parse_slice_memory_limits_mb(compact).unwrap(), (36 * 1024, 12 * 1024));

        for bad in [
            "",
            "Id=lab.slice\nMemoryMax=infinity\n\nId=agents.slice\nMemoryMax=12884901888\n",
            "Id=lab.slice\nMemoryMax=38654705664\n",
            "Id=agents.slice\nMemoryMax=12884901888\n",
            "Id=lab.slice\nMemoryMax=38654705664\n\nId=lab.slice\nMemoryMax=38654705664\n\nId=agents.slice\nMemoryMax=12884901888\n",
            "Id=make.slice\nMemoryMax=6442450944\n",
            "MemoryMax=38654705664\n",
        ] {
            assert!(parse_slice_memory_limits_mb(bad).is_err(), "expected error for {bad:?}");
        }
    }

    #[test]
    fn shared_and_exclusive_lab_locks_allow_parallel_readers_and_exclude_writers() {
        let dir = TempDir::new("rw-flock");
        let path = dir.0.join(".lock");

        // 8 concurrent shared holders must all enter simultaneously without blocking one another.
        let barrier = Arc::new(std::sync::Barrier::new(8));
        thread::scope(|s| {
            for _ in 0..8 {
                let p = path.clone();
                let b = Arc::clone(&barrier);
                s.spawn(move || {
                    let _sh = lock_file_op(&p, libc::LOCK_SH).unwrap().expect("shared lock");
                    b.wait();
                    assert!(
                        lock_file(&p, libc::LOCK_NB).unwrap().is_none(),
                        "exclusive lock must be blocked while shared locks are held"
                    );
                });
            }
        });

        // Dropping one shared lock does not release another shared holder's lock.
        let sh1 = lock_file_op(&path, libc::LOCK_SH).unwrap().unwrap();
        let sh2 = lock_file_op(&path, libc::LOCK_SH).unwrap().unwrap();
        assert!(lock_file(&path, libc::LOCK_NB).unwrap().is_none());
        drop(sh1);
        assert!(lock_file(&path, libc::LOCK_NB).unwrap().is_none());
        drop(sh2);

        // Once all shared holders drop, exclusive lock succeeds and blocks shared lock.
        let ex = lock_file(&path, libc::LOCK_NB).unwrap().expect("exclusive lock");
        assert!(lock_file_op(&path, libc::LOCK_SH | libc::LOCK_NB).unwrap().is_none());
        drop(ex);
        assert!(lock_file_op(&path, libc::LOCK_SH | libc::LOCK_NB).unwrap().is_some());
    }

    #[test]
    fn build_slots_pipeline_16_threads_strictly_bounds_8_and_wakes_immediately() {
        use std::sync::atomic::AtomicUsize;

        let dir = TempDir::new("slots-pipeline-16");
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let wave1_ready = Arc::new(std::sync::Barrier::new(BUILD_SLOTS));
        let wave1_release = Arc::new((Mutex::new(false), Condvar::new()));

        let wake_latencies = Mutex::new(Vec::new());
        let drop_time = Mutex::new(None::<Instant>);

        thread::scope(|s| {
            // Spawn 8 wave-1 holders that pin all BUILD_SLOTS simultaneously.
            for _ in 0..BUILD_SLOTS {
                let d = dir.0.clone();
                let active = Arc::clone(&active);
                let peak = Arc::clone(&peak);
                let ready = Arc::clone(&wave1_ready);
                let release = Arc::clone(&wave1_release);
                let drop_time = &drop_time;
                s.spawn(move || {
                    let (_n, flock) = BuildSlot::acquire_slot_in(&d).unwrap();
                    let cur = active.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(cur, Ordering::SeqCst);
                    ready.wait();
                    let (mu, cv) = &*release;
                    let mut go = mu.lock().unwrap();
                    while !*go {
                        go = cv.wait(go).unwrap();
                    }
                    drop(go);
                    active.fetch_sub(1, Ordering::SeqCst);
                    {
                        let mut dt = drop_time.lock().unwrap();
                        if dt.is_none() {
                            *dt = Some(Instant::now());
                        }
                    }
                    drop(flock);
                    notify_build_slot_freed();
                });
            }

            // Wait until all 8 slots are held before spawning wave 2 so wave 2 must block.
            while active.load(Ordering::SeqCst) < BUILD_SLOTS {
                thread::sleep(Duration::from_millis(1));
            }

            let mut wave2 = Vec::new();
            for _ in 0..BUILD_SLOTS {
                let d = dir.0.clone();
                let active = Arc::clone(&active);
                let peak = Arc::clone(&peak);
                let wake_latencies = &wake_latencies;
                let drop_time = &drop_time;
                wave2.push(s.spawn(move || {
                    let (_n, flock) = BuildSlot::acquire_slot_in(&d).unwrap();
                    if let Some(t0) = *drop_time.lock().unwrap() {
                        wake_latencies.lock().unwrap().push(t0.elapsed());
                    }
                    let cur = active.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(cur, Ordering::SeqCst);
                    thread::sleep(Duration::from_millis(5));
                    active.fetch_sub(1, Ordering::SeqCst);
                    drop(flock);
                    notify_build_slot_freed();
                }));
            }

            // Let wave-2 threads enter wait_timeout, then release wave 1.
            thread::sleep(Duration::from_millis(15));
            {
                let (mu, cv) = &*wave1_release;
                *mu.lock().unwrap() = true;
                cv.notify_all();
            }
            for t in wave2 {
                t.join().unwrap();
            }
        });

        assert_eq!(active.load(Ordering::SeqCst), 0);
        assert_eq!(
            peak.load(Ordering::SeqCst),
            BUILD_SLOTS,
            "concurrent build slots must reach and never exceed BUILD_SLOTS ({BUILD_SLOTS})"
        );
        let latencies = wake_latencies.into_inner().unwrap();
        assert_eq!(latencies.len(), BUILD_SLOTS);
        let first_wake = *latencies.iter().min().unwrap();
        assert!(
            first_wake < Duration::from_millis(20),
            "wave 2 should wake promptly via condvar instead of 50ms poll (got {first_wake:?})"
        );
    }

    #[test]
    fn promised_memory_indexed_matches_unindexed_and_detects_edits() {
        let tmp = TempDir::new("promised-indexed");
        let runs = &tmp.0;
        for (run, memory) in [("r0001", 1), ("r0002", 2), ("r0003", 4)] {
            write_run(runs, run, memory, None);
        }
        // Discarded run that is still active in systemd MUST still count toward promised memory.
        fs::write(runs.join("r0002/discarded"), "").unwrap();

        let on = units(&["computer@r0001", "computer@r0002", "computer@r0003"]);
        let index = Mutex::new(RunIndex::default());
        let expected = promised_memory_mb(runs, &on).unwrap();
        assert_eq!(promised_memory_mb_in(runs, &on, Some(&index)).unwrap(), expected);
        // Second call hits warm RunIndex cache with identical result.
        assert_eq!(promised_memory_mb_in(runs, &on, Some(&index)).unwrap(), expected);

        // Editing r0001/manifest.json must be observed by the cached RunIndex via ManifestIdentity.
        let m1 = runs.join("r0001/manifest.json");
        let updated = fs::read_to_string(&m1).unwrap().replace("\"memory\":1", "\"memory\":3");
        fs::write(&m1, updated).unwrap();
        assert_eq!(
            promised_memory_mb_in(runs, &on, Some(&index)).unwrap(),
            promised_memory_mb(runs, &on).unwrap()
        );

        // Replacing manifest with a symlink or removing it must fail closed.
        fs::remove_file(runs.join("r0003/manifest.json")).unwrap();
        assert!(promised_memory_mb_in(runs, &on, Some(&index)).is_err());
    }

    #[test]
    fn parse_slice_memory_limits_mb_rejects_duplicate_unbounded_and_missing() {
        let valid = "Id=lab.slice\nMemoryMax=4294967296\n\nId=agents.slice\nMemoryMax=2147483648\n";
        assert_eq!(parse_slice_memory_limits_mb(valid).unwrap(), (4096, 2048));

        let dup_mem = "Id=lab.slice\nMemoryMax=4294967296\nMemoryMax=4294967296\n\nId=agents.slice\nMemoryMax=2147483648\n";
        assert!(parse_slice_memory_limits_mb(dup_mem).is_err());

        let unbounded = format!(
            "Id=lab.slice\nMemoryMax={}\n\nId=agents.slice\nMemoryMax=2147483648\n",
            u64::MAX
        );
        assert!(parse_slice_memory_limits_mb(&unbounded).is_err());

        let missing = "Id=lab.slice\nMemoryMax=4294967296\n";
        assert!(parse_slice_memory_limits_mb(missing).is_err());

        let dup_slice = "Id=lab.slice\nMemoryMax=4294967296\n\nId=lab.slice\nMemoryMax=4294967296\n\nId=agents.slice\nMemoryMax=2147483648\n";
        assert!(parse_slice_memory_limits_mb(dup_slice).is_err());
    }

    #[test]
    fn run_index_bounds_cached_definitions_and_prunes_vanished_runs_in_find() {
        let tmp = TempDir::new("run-index-arena");
        let runs = &tmp.0;
        let total = MAX_CACHED_DEFINITIONS + 24;
        let mut ids = Vec::with_capacity(total);
        for i in 1..=total {
            let run = format!("r{i:04}");
            let def = json!({"sample": i, "memory": 1, "agents": {}});
            let dir = runs.join(&run);
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("manifest.json"), json!({"definition": def}).to_string()).unwrap();
            ids.push((run, computer_id(&def)));
        }

        let mut idx = RunIndex::default();
        // scan_in returns all runs while bounding retained parsed definitions to MAX_CACHED_DEFINITIONS.
        let scanned = idx.scan_in(runs, &BTreeSet::new()).unwrap();
        assert_eq!(scanned.len(), total);
        assert_eq!(idx.manifests.len(), total);
        assert!(
            idx.cached_definitions <= MAX_CACHED_DEFINITIONS,
            "cached definitions {} exceeded cap {}",
            idx.cached_definitions,
            MAX_CACHED_DEFINITIONS
        );

        // Even an evicted early run reloads transparently on definition_in and stays findable via find_in.
        let (first_run, first_cid) = &ids[0];
        let def = idx.definition_in(runs, first_run).unwrap();
        assert_eq!(def["sample"], 1);
        assert!(idx.cached_definitions <= MAX_CACHED_DEFINITIONS);
        assert_eq!(idx.find_in(runs, first_cid, None).unwrap().as_deref(), Some(first_run.as_str()));

        // Deleting or discarding runs is pruned on the next find_in pass.
        fs::remove_dir_all(runs.join(&ids[1].0)).unwrap();
        fs::write(runs.join(&ids[2].0).join("discarded"), "").unwrap();
        assert_eq!(idx.find_in(runs, &ids[1].1, None).unwrap(), None);
        assert_eq!(idx.find_in(runs, &ids[2].1, None).unwrap(), None);
        assert!(!idx.manifests.contains_key(&ids[1].0));
        assert!(!idx.manifests.contains_key(&ids[2].0));
        assert_eq!(idx.manifests.len(), total - 2);
    }

    #[test]
    fn read_regular_nofollow_rejects_symlinks() {
        let tmp = TempDir::new("read-nofollow");
        let real = tmp.0.join("real");
        let link = tmp.0.join("link");
        fs::write(&real, b"hello").unwrap();
        symlink(&real, &link).unwrap();
        assert_eq!(read_regular_nofollow(&real).unwrap(), b"hello");
        assert!(read_regular_nofollow(&link).is_err());
    }

    #[test]
    fn board_port_conf_and_busctl_parser_validate_exact_bind_and_env() {
        let group_hex = "a".repeat(64);
        let spec = BoardPortSpec {
            group16: "a".repeat(16),
            group_hex: group_hex.clone(),
            member: "alice".to_owned(),
            attempt: 3,
            mode: "live".to_owned(),
        };
        let conf = format_board_port_conf(&spec).unwrap();
        assert_eq!(
            conf,
            format!(
                "[Service]\nBindPaths=/srv/lab/boards/{0}\nEnvironment=BOARD_DIR=/srv/lab/boards/{0} BOARD_MEMBER=alice BOARD_ATTEMPT=3 BOARD_GROUP={1} BOARD_MODE=live\n",
                spec.group16, group_hex
            )
        );

        let good_busctl = format!(
            "a(ssbt) 1 \"/srv/lab/boards/{0}\" \"/srv/lab/boards/{0}\" false 0\nas 5 \"BOARD_DIR=/srv/lab/boards/{0}\" \"BOARD_MEMBER=alice\" \"BOARD_ATTEMPT=3\" \"BOARD_GROUP={1}\" \"BOARD_MODE=live\"\n",
            spec.group16, group_hex
        );
        assert!(parse_busctl_board_port(&good_busctl, &spec).unwrap());

        // Empty / unloaded properties must return Ok(false).
        assert!(!parse_busctl_board_port("a(ssbt) 0\nas 0\n", &spec).unwrap());
        // Sibling board bind path or extra bind path must NOT match.
        let extra_bind = format!(
            "a(ssbt) 2 \"/srv/lab/boards/{0}\" \"/srv/lab/boards/{0}\" false 0 \"/srv/lab/boards/{2}\" \"/srv/lab/boards/{2}\" false 0\nas 5 \"BOARD_DIR=/srv/lab/boards/{0}\" \"BOARD_MEMBER=alice\" \"BOARD_ATTEMPT=3\" \"BOARD_GROUP={1}\" \"BOARD_MODE=live\"\n",
            spec.group16, group_hex, "b".repeat(16)
        );
        assert!(!parse_busctl_board_port(&extra_bind, &spec).unwrap());
        // Wrong attempt must NOT match.
        let wrong_attempt = good_busctl.replace("BOARD_ATTEMPT=3", "BOARD_ATTEMPT=2");
        assert!(!parse_busctl_board_port(&wrong_attempt, &spec).unwrap());
        // Extra conflicting BOARD_* env var must NOT match.
        let extra_env = format!(
            "a(ssbt) 1 \"/srv/lab/boards/{0}\" \"/srv/lab/boards/{0}\" false 0\nas 6 \"BOARD_DIR=/srv/lab/boards/{0}\" \"BOARD_MEMBER=alice\" \"BOARD_ATTEMPT=3\" \"BOARD_GROUP={1}\" \"BOARD_MODE=live\" \"BOARD_EXTRA=1\"\n",
            spec.group16, group_hex
        );
        assert!(!parse_busctl_board_port(&extra_env, &spec).unwrap());
    }
}
