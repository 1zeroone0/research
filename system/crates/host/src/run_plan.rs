//! Production Linux/systemd plan runner driving `lab_engine::engine::Engine`.
//!
//! Hardening invariants:
//! - Acquires `FileWalStore::try_open_nonblocking` flock FIRST, then calls
//!   `PlanWal::inspect_existing_locked` under the lock (zero pre-lock WAL reads).
//! - Rejects permanently unschedulable nodes (slice RAM / pool capacity / budget cap) upfront.
//! - `runs/{run}/plan.owner` says which plan turned a computer on last. While it is on, no other plan
//!   stops it, asks it or records what it came to; they wait until it is off.
//! - An attempt is active in the WAL for as long as its computer is on, so a restart finds all that is
//!   left to stop. It first finishes the starts that the last process left half done.
//! - Ensures the guest answers and `share@{run}` is active on recovery and before any `ask`.
//! - Launches computers side by side, one thread each, which only report back; the engine, its WAL
//!   and every decision stay on one thread.
//! - Never destroys healthy Linux VMs when Mac `.epoch-mac` bumps (fencing happens at `job-put`).
//! - Stops the computer and its auxiliary units on a failed launch and before an outcome is recorded.
//! - Charges real conservative measured/reserved cost on completion & failure. A run that was discarded
//!   or is gone is charged 0: nothing is left to measure.
//!
//! Names: a `computer_id` is the hash of a definition and is what a plan lists; a `run_name`
//! (`r0001`) is the one place on this machine where that computer was made. State is looked up by the
//! first and acted on by the second. A `node` is a computer's index in the sorted plan. An `attempt`
//! counts the plan's launches, so several attempts at a node can have one `run_name`.

use crate::{
    computer::{self, ComputerRun, RunIndex, Started},
    evidence, lab,
    owner::PlanOwner,
    roots::{LAB_RUNTIME_ROOT, LAB_STATE_ROOT},
};
use lab_engine::engine::{
    CostModel, Engine, EngineConfig, ExitManifestDigest, FileMetricsSink, FileWalStore,
    HostAdapter, HostSnapshot, Launch, Launched, LiveUnit, PlanIndex, PlanWal, TerminalFailure,
    BUSY,
};
use lab_primitives::{
    io::{exec_checked, io_error, open_regular_nofollow, unix_timestamp_ms},
    schema::{agent_cli_memory_budget_mb, vm_memory_budget_mb, RequestState},
    validate::is_valid_run_name,
};
use rules::{NodeSpec, NodeState, Pool, PoolCounts};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::CString,
    fs::{self, File},
    io::{self, Cursor, Read},
    panic::{self, AssertUnwindSafe},
    path::{Path, PathBuf},
    sync::{mpsc, Arc, Mutex, PoisonError},
    thread,
    time::Duration,
};

/// Computers one plan launches side by side, so that its launches never wait for each other's build
/// slots. The machine's memory is not promised here but in `computer::start_run`, for all plans.
const LAUNCH_WIDTH: usize = computer::BUILD_SLOTS;
const POLL: Duration = Duration::from_millis(if cfg!(test) { 10 } else { 200 });
const BUSY_RETRY_MS: u64 = if cfg!(test) { 50 } else { 5_000 };

/// POSIX `EX_CONFIG` (`<sysexits.h>`): permanent configuration/plan error that systemd must
/// never restart-loop (`RestartPreventExitStatus = 78` in `plan@.service`).
pub const EX_CONFIG: i32 = 78;

#[derive(Debug)]
struct PlanConfigError(String);

impl std::fmt::Display for PlanConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PlanConfigError {}

fn config_error(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, PlanConfigError(msg.into()))
}

/// Returns `true` when `err` represents a permanent plan/configuration error (`EX_CONFIG`).
pub fn is_config_error(err: &io::Error) -> bool {
    err.get_ref()
        .is_some_and(|inner| inner.is::<PlanConfigError>())
}

/// The computers that are on and that `plan_id` turned on. `/run/lab/{run}` is made before any unit of
/// a computer starts and removed after all of them have stopped, and a reboot empties `/run`.
pub fn computers_on(runtime_root: &Path, state_root: &Path, plan_id: &str) -> io::Result<Vec<LiveUnit>> {
    let mut on = Vec::new();
    for entry in fs::read_dir(runtime_root)? {
        let Ok(run_name) = entry?.file_name().into_string() else { continue };
        if !is_valid_run_name(&run_name) {
            continue;
        }
        let owner = PlanOwner::read(&state_root.join("runs").join(&run_name))?;
        if let Some(PlanOwner { node, attempt, .. }) = owner.filter(|o| o.plan_id == plan_id) {
            on.push(LiveUnit { node, attempt, worker_epoch: 0, run_name });
        }
    }
    Ok(on)
}

/// Ensures that `run_name` can be used and `share@{run_name}` is running, before any agent ask or
/// recovery step. A guest whose kernel restarted has a new socket, which agents must be let into again.
/// If we died while the computer was booting, this is also what finishes its start.
fn ensure_share_active(run_name: &str) -> io::Result<()> {
    let unit = format!("share@{run_name}");
    computer::wait_until_ready(run_name)?;
    if !lab::is_systemd_unit_active(&unit)? {
        exec_checked("systemctl", ["start", &unit])?;
    }
    Ok(())
}

/// Runs `f` on each item at the same time and returns the results in the same order.
fn side_by_side<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    thread::scope(|s| {
        let threads: Vec<_> = items.iter().map(|item| s.spawn(|| f(item))).collect();
        threads
            .into_iter()
            .map(|t| t.join().unwrap_or_else(|p| panic::resume_unwind(p)))
            .collect()
    })
}

fn cli_to_pool(cli: &str) -> Option<Pool> {
    match cli {
        "claude" => Some(Pool::Claude),
        "codex" => Some(Pool::Codex),
        "agy" => Some(Pool::Agy),
        "inkling" => Some(Pool::Inkling),
        _ => None,
    }
}

fn agent_pools_for(definition: &Value) -> BTreeSet<Pool> {
    let mut pools = BTreeSet::new();
    if let Some(agents) = definition["agents"].as_object() {
        for a in agents.values() {
            if let Some(p) = a["cli"].as_str().and_then(cli_to_pool) {
                pools.insert(p);
            }
        }
    }
    pools
}

fn detect_rate_limited_pools(
    state_root: &Path,
    run_name: &str,
    c: &ComputerRun,
) -> BTreeSet<Pool> {
    let mut limited = BTreeSet::new();
    let trace_dir = state_root.join("runs").join(run_name).join("trace");
    for (agent, reqs) in &c.agents {
        let Some(pool) = c.definition["agents"][agent]["cli"]
            .as_str()
            .and_then(cli_to_pool)
        else {
            continue;
        };
        let agent_dir = trace_dir.join(agent);
        for n in 1..=reqs.len() {
            let path = agent_dir.join(format!("{agent}-{n}.exit.json"));
            if let Ok(mut f) = open_regular_nofollow(&path) {
                let mut bytes = Vec::new();
                if f.read_to_end(&mut bytes).is_ok() {
                    if let Ok(v) = serde_json::from_slice::<Value>(&bytes) {
                        if v["rate_limited"] == Value::Bool(true) {
                            limited.insert(pool);
                        }
                    }
                }
            }
        }
    }
    limited
}

/// Computes conservative measured/reserved cost in micro-dollars so `budget_spent` accurately
/// reflects executed requests, guest Inkling jobs, and VM usage.
pub fn estimate_attempt_cost_micros(
    state_root: &Path,
    run_name: &str,
    c: &ComputerRun,
    spec: &NodeSpec,
    cost_model: &CostModel,
) -> u64 {
    let mut total = 0u64;

    if let Some(agents) = c.definition["agents"].as_object() {
        for (agent, def) in agents {
            let attempted = c.agents.get(agent).map_or(0, Vec::len) as u64;
            let rate = match def["cli"].as_str() {
                Some("claude") => cost_model.micros_per_claude_request,
                Some("codex") => cost_model.micros_per_codex_request,
                Some("agy") => cost_model.micros_per_agy_request,
                Some("inkling") => cost_model.micros_per_inkling_turn,
                _ => 0,
            };
            total = total.saturating_add(attempted.saturating_mul(rate));
        }
    }

    let jobs_dir = state_root.join("jobs").join(run_name);
    if let Ok(entries) = fs::read_dir(&jobs_dir) {
        let guest_jobs = entries
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().ends_with(".guest"))
            .count() as u64;
        total = total.saturating_add(guest_jobs.saturating_mul(cost_model.micros_per_inkling_job));
    }

    if let Some(used) = computer::aggregate_run_resource_usage(&state_root.join("runs").join(run_name))
    {
        if let Some(cpu_secs) = used["cpu_seconds"].as_f64() {
            let mins = (cpu_secs.max(0.0) / 60.0).ceil() as u64;
            total = total.saturating_add(mins.saturating_mul(cost_model.micros_per_vm_minute));
        }
    } else if let Some(mins) = c.definition["minutes"].as_u64() {
        if c.is_complete() {
            total = total.saturating_add(mins.saturating_mul(cost_model.micros_per_vm_minute));
        }
    }

    if total == 0 && c.is_complete() {
        total = spec.max_cost_micros;
    }
    total
}

/// Rejects plans containing any node that can never fit within host slices, pool capacities,
/// or budget cap — preventing infinite `WouldBlock` spin loops.
pub fn validate_plan_schedulable(
    plan: &PlanIndex,
    lab_slice_max_mb: u64,
    agents_slice_max_mb: u64,
    capacity: PoolCounts,
    budget_cap: u64,
) -> io::Result<()> {
    for (idx, (def, spec)) in plan.definitions.iter().zip(plan.specs.iter()).enumerate() {
        let cid = &plan.computer_ids[idx];
        let vm_mb = vm_memory_budget_mb(def);
        if vm_mb > lab_slice_max_mb {
            return Err(config_error(format!(
                "computer {cid} needs {vm_mb} MiB VM memory, exceeding lab.slice MemoryMax ({lab_slice_max_mb} MiB)"
            )));
        }
        let cli_mb = agent_cli_memory_budget_mb(def);
        if cli_mb > agents_slice_max_mb {
            return Err(config_error(format!(
                "computer {cid} needs {cli_mb} MiB agent CLI memory, exceeding agents.slice MemoryMax ({agents_slice_max_mb} MiB)"
            )));
        }
        if spec.demands.vm_ram > capacity.vm_ram
            || spec.demands.claude > capacity.claude
            || spec.demands.codex > capacity.codex
            || spec.demands.agy > capacity.agy
            || spec.demands.inkling > capacity.inkling
        {
            return Err(config_error(format!(
                "computer {cid} pool demands exceed configured plan capacity"
            )));
        }
        if spec.max_cost_micros > budget_cap {
            return Err(config_error(format!(
                "computer {cid} max_cost_micros ({}) exceeds budget_cap ({budget_cap})",
                spec.max_cost_micros
            )));
        }
    }
    Ok(())
}

/// Production Linux/systemd host adapter for `lab_engine::engine::Engine`.
pub struct SystemdHost {
    plan: PlanIndex,
    state_root: PathBuf,
    cost_model: CostModel,
    known_attempts: BTreeMap<usize, (u64, u64)>,
    last_terminal_failures: BTreeMap<(usize, u64), TerminalFailure>,
    /// By node and attempt.
    failed_asks: BTreeSet<(usize, u64, String)>,
    index: Arc<Mutex<RunIndex>>,
    reports: (mpsc::Sender<LaunchReport>, mpsc::Receiver<LaunchReport>),
    /// Received, but not yet taken by the engine.
    reported: Vec<LaunchReport>,
}

/// One launch, with all its thread needs.
struct LaunchJob {
    owner: PlanOwner,
    definition: Value,
    state_root: PathBuf,
    index: Arc<Mutex<RunIndex>>,
}

/// What a launch thread says when it ends.
struct LaunchReport {
    node: usize,
    attempt: u64,
    run: io::Result<String>,
    /// The agents that couldn't be asked.
    failed_asks: Vec<String>,
}

impl LaunchJob {
    /// Makes, starts and first asks the computer. A panic counts as a failed launch, so that it
    /// uses up retries: in the plan's thread it would come back each time the plan is started.
    fn carry_out(&self) -> LaunchReport {
        let mut failed_asks = Vec::new();
        let run = panic::catch_unwind(AssertUnwindSafe(|| {
            self.launch(&mut failed_asks).inspect_err(|_| {
                // Here it holds up nobody. If it fails, the engine tries again.
                let PlanOwner { plan_id, node, .. } = &self.owner;
                if let Err(e) = stop_computer_of(&self.state_root, plan_id, *node) {
                    eprintln!("node {node} stop: {e}");
                }
            })
        }))
        .unwrap_or_else(|_| Err(io_error("the launch panicked")));
        LaunchReport { node: self.owner.node, attempt: self.owner.attempt, run, failed_asks }
    }

    fn launch(&self, failed_asks: &mut Vec<String>) -> io::Result<String> {
        let run_name = computer::create_run_indexed(
            Cursor::new(self.definition.to_string().into_bytes()),
            &self.index,
        )?;
        match computer::start_run(&run_name, Some(&self.owner))? {
            Started::On => {}
            Started::Over => return Ok(run_name),
            Started::NoRoom => return Err(io::Error::new(io::ErrorKind::WouldBlock, "no room")),
        }
        ensure_share_active(&run_name)?;
        for (agent, agent_def) in self.definition["agents"].as_object().into_iter().flatten() {
            if agent_def["requests"].as_array().is_none_or(Vec::is_empty) {
                continue;
            }
            let asked = lab::launch_agent_request(&run_name, agent, 1, Some(&self.owner.plan_id));
            if let Err(e) = asked {
                eprintln!("{run_name} ask {agent} 1: {e}");
                failed_asks.push(agent.clone());
            }
        }
        Ok(run_name)
    }
}

/// Turns off the computer that a plan has on for a node, if there is one.
fn stop_computer_of(state_root: &Path, plan_id: &str, node: usize) -> io::Result<()> {
    for on in computers_on(Path::new(LAB_RUNTIME_ROOT), state_root, plan_id)? {
        if on.node == node {
            lab::stop_run(&on.run_name, Some(plan_id))?;
        }
    }
    Ok(())
}

impl SystemdHost {
    /// `state_root` moves only what this file reads and writes itself. Computers are always made and
    /// started under the folders in `roots.rs`, so on Linux a test must not launch through this.
    pub fn for_plan(
        plan: PlanIndex,
        state_root: impl Into<PathBuf>,
        known_attempts: BTreeMap<usize, (u64, u64)>,
    ) -> Self {
        Self {
            plan,
            state_root: state_root.into(),
            cost_model: CostModel::default(),
            known_attempts,
            last_terminal_failures: BTreeMap::new(),
            failed_asks: BTreeSet::new(),
            index: Arc::default(),
            reports: mpsc::channel(),
            reported: Vec::new(),
        }
    }

    /// Scans every run, reparsing only manifests that changed since this plan's last scan.
    pub fn list_runs(&self) -> io::Result<BTreeMap<String, ComputerRun>> {
        self.index
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .scan()
    }

    /// Inspects only the named active runs (`(run_name, expected_computer_id)`), never scanning
    /// historical runs in `runs/`.
    pub fn inspect_runs(
        &self,
        targets: &[(&str, &str)],
    ) -> io::Result<BTreeMap<String, ComputerRun>> {
        let active_units = computer::list_active_systemd_units()?;
        let mut index = self.index.lock().unwrap_or_else(PoisonError::into_inner);
        let mut found = BTreeMap::new();
        for &(run_name, expected_cid) in targets {
            if let Some((cid, c)) = index.inspect_one(run_name, &active_units)? {
                if cid == expected_cid {
                    found.insert(run_name.to_owned(), c);
                }
            }
        }
        Ok(found)
    }

    /// Finishes the starts that an earlier process of this plan had under way when it died. What it had
    /// yet to stop, the engine stops: its attempt is still active.
    pub fn take_up_starts(&self, plan_id: &str) -> io::Result<()> {
        let mut ours = computers_on(Path::new(LAB_RUNTIME_ROOT), &self.state_root, plan_id)?;
        ours.retain(|on| self.known_attempts.contains_key(&on.node));
        side_by_side(&ours, |on| {
            let run = &on.run_name;
            let ready = lab::is_systemd_unit_active(&format!("computer@{run}")).and_then(|is_on| {
                if is_on { ensure_share_active(run) } else { Ok(()) }
            });
            let Err(e) = ready else { return };
            eprintln!("{run}: {e}");
            // One that was asked nothing yet can start again. The agents of another may still be at work.
            let unused = computer::inspect_run(run).is_ok_and(|c| c.agents.values().all(Vec::is_empty));
            if unused {
                if let Err(e) = lab::stop_run(run, Some(plan_id)) {
                    eprintln!("{run}: {e}");
                }
            }
        });
        Ok(())
    }

    pub fn take_failed_asks(&mut self) -> BTreeSet<(usize, u64, String)> {
        std::mem::take(&mut self.failed_asks)
    }

    /// Sleeps for `at_most`, or until a launch ends.
    fn wait_for_launch(&mut self, at_most: Duration) {
        // It can't be disconnected: this host holds a sender.
        self.reported.extend(self.reports.1.recv_timeout(at_most));
    }
}

impl HostAdapter for SystemdHost {
    fn probe_state(&mut self, plan_id: &str) -> io::Result<HostSnapshot> {
        let mut snap = HostSnapshot::default();
        self.last_terminal_failures.clear();
        let runs = self.list_runs()?;

        for (node, cid) in self.plan.computer_ids.iter().enumerate() {
            let Some(c) = runs.get(cid) else { continue };
            let Some(&(attempt, worker_epoch)) = self.known_attempts.get(&node) else {
                continue;
            };
            if lab::has_runtime_dir(&c.run) && !is_on_for(&self.state_root, &c.run, plan_id)? {
                snap.taken.insert((node, attempt)); // it went off, and someone else turned it on since
                continue;
            }

            let any_running = c
                .agents
                .values()
                .flatten()
                .any(|r| *r == RequestState::Running);
            if c.active || any_running {
                snap.live_units.push(LiveUnit {
                    node,
                    attempt,
                    worker_epoch,
                    run_name: c.run.clone(),
                });
                continue;
            }
            if c.agents.values().all(Vec::is_empty) {
                continue;
            }
            let cost_micros = estimate_attempt_cost_micros(
                &self.state_root,
                &c.run,
                c,
                &self.plan.specs[node],
                &self.cost_model,
            );
            // What serves it may still be writing its trace.
            if let Err(e) = lab::stop_run(&c.run, Some(plan_id)) {
                eprintln!("{} stop: {e}", c.run);
                let run_name = c.run.clone(); // `settle` tries again
                snap.live_units.push(LiveUnit { node, attempt, worker_epoch, run_name });
                continue;
            }
            let sealed = match seal(&self.state_root, &c.run) {
                Err(e) if e.kind() == io::ErrorKind::ResourceBusy => {
                    snap.taken.insert((node, attempt));
                    continue;
                }
                sealed => sealed?,
            };
            let reason = if sealed.is_none() { "evidence_changed" } else { "agent_failed_or_unknown" };
            if let (true, Some(artifact_hash)) = (c.is_complete(), sealed) {
                snap.completed_artifacts.insert(
                    (node, attempt),
                    ExitManifestDigest {
                        cost_micros,
                        artifact_hash,
                    },
                );
            } else {
                let reason = reason.to_owned();
                self.last_terminal_failures
                    .insert((node, attempt), TerminalFailure { reason, cost_micros });
            }
        }
        Ok(snap)
    }

    fn probe_terminal_failures(
        &mut self,
        _plan_id: &str,
    ) -> io::Result<BTreeMap<(usize, u64), TerminalFailure>> {
        Ok(self.last_terminal_failures.clone())
    }

    fn begin_launch(&mut self, launch: Launch<'_>) {
        let (node, attempt) = (launch.node, launch.attempt);
        self.known_attempts.insert(node, (attempt, launch.worker_epoch));
        let job = LaunchJob {
            owner: PlanOwner { plan_id: launch.plan_id.to_owned(), node, attempt },
            definition: launch.definition.clone(),
            state_root: self.state_root.clone(),
            index: Arc::clone(&self.index),
        };
        let report = self.reports.0.clone();
        thread::spawn(move || {
            // Nobody listens once the plan has ended with an error.
            let _ = report.send(job.carry_out());
        });
    }

    fn take_launched(&mut self) -> Vec<Launched> {
        self.reported.extend(self.reports.1.try_iter());
        let mut launched = Vec::new();
        for LaunchReport { node, attempt, run, failed_asks } in self.reported.drain(..) {
            self.failed_asks.extend(failed_asks.into_iter().map(|agent| (node, attempt, agent)));
            launched.push(Launched { node, attempt, run });
        }
        launched
    }

    fn stop_attempt(&mut self, plan_id: &str, node: usize, _attempt: u64) -> io::Result<()> {
        stop_computer_of(&self.state_root, plan_id, node)
    }
}

/// The hash of a computer's evidence, or `None` if it isn't what it was when it was sealed. If someone
/// has turned the computer on again, that is an error of kind `ResourceBusy`.
fn seal(state_root: &Path, run_name: &str) -> io::Result<Option<String>> {
    let run_dir = state_root.join("runs").join(run_name);
    let _one_at_a_time = computer::acquire_run_lock(run_name)?;
    if lab::has_runtime_dir(run_name) {
        let why = format!("{run_name} is on again, so its files may change");
        return Err(io::Error::new(io::ErrorKind::ResourceBusy, why));
    }
    if !run_dir.join(evidence::SEAL).exists() {
        evidence::preserve_job_requests(&state_root.join("jobs").join(run_name), &run_dir)?;
    }
    match evidence::seal(&run_dir) {
        // `EIO` is what Btrfs says of a file that no longer has its checksum. Trying again won't help.
        Err(e) if e.kind() == io::ErrorKind::InvalidData || e.raw_os_error() == Some(libc::EIO) => {
            eprintln!("{run_name} evidence: {e}");
            Ok(None)
        }
        sealed => sealed.map(Some),
    }
}

/// Whether the plan is the one that turned the computer on last.
fn is_on_for(state_root: &Path, run_name: &str, plan_id: &str) -> io::Result<bool> {
    let owner = PlanOwner::read(&state_root.join("runs").join(run_name))?;
    Ok(owner.is_some_and(|o| o.plan_id == plan_id))
}

fn disk_thresholds_for(dir: &Path) -> (u64, u64) {
    let default_floor: u64 = 2 << 30;
    let default_resume: u64 = 4 << 30;
    let Some(c_path) = dir.to_str().and_then(|s| CString::new(s).ok()) else {
        return (128 << 20, 256 << 20);
    };
    // SAFETY: zeroed statvfs passed to POSIX statvfs with valid NUL-terminated path.
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(c_path.as_ptr(), &mut st) } != 0 {
        return (128 << 20, 256 << 20);
    }
    let total = (st.f_blocks as u64).saturating_mul(st.f_frsize as u64);
    if total == 0 {
        return (128 << 20, 256 << 20);
    }
    let floor = default_floor.min(total / 8);
    let resume = default_resume.min(total / 4).max(floor);
    (floor, resume)
}

type HostEngine = Engine<FileWalStore, SystemdHost, FileMetricsSink>;

/// Executes a plan using `Engine<FileWalStore, SystemdHost, FileMetricsSink>`.
pub fn run_plan(plan_path: &str) -> io::Result<()> {
    let mut run = PlanRun::open(plan_path, Path::new(LAB_STATE_ROOT))?;
    run.carry_out()?;
    mark_plan_ended(plan_path)?;
    let (computers, finished) = run.count_finished();
    println!("{}", json!({"computers": computers, "finished": finished}));
    Ok(())
}

/// A plan being carried out: the engine that decides, and what this process learned on the way.
struct PlanRun {
    engine: HostEngine,
    plan_id: String,
    state_root: PathBuf,
    cost_model: CostModel,
    /// Agents that could not be asked, by node and attempt. They are not asked again in that attempt.
    unaskable: BTreeSet<(usize, u64, String)>,
}

/// An active attempt whose launch has ended.
struct ActiveAttempt {
    node: usize,
    attempt: u64,
    worker_epoch: u64,
    computer_id: String,
    run_name: String,
}

/// An active attempt that has nothing running and nothing left to ask.
struct EndedAttempt<'a> {
    at: &'a ActiveAttempt,
    run: &'a ComputerRun,
}

/// What asking the next requests of a computer came to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Asked {
    /// At least one agent was given its next request.
    More,
    /// No agent is waiting for a request, or none could be given one.
    Nothing,
    /// Agents wait, but they couldn't read each other's conversations yet. Look again later.
    WaitForShare,
}

impl PlanRun {
    /// Reads and checks the plan, then opens its WAL and reconciles it with this machine.
    fn open(plan_path: &str, state_root: &Path) -> io::Result<Self> {
        let raw_plan = fs::read(plan_path)?;
        let plan_val: Value = serde_json::from_slice(&raw_plan)
            .map_err(|e| config_error(format!("invalid plan JSON {plan_path}: {e}")))?;
        let cost_model = CostModel::default();
        let plan = PlanIndex::from_plan_value(&plan_val, &cost_model)
            .map_err(|e| config_error(format!("invalid plan {plan_path}: {e}")))?;
        let plan_id = plan.plan_id.clone();

        let plans_dir = state_root.join("plans");
        fs::create_dir_all(&plans_dir)?;

        let lab_slice_max_mb = computer::slice_memory_max_mb("lab.slice").unwrap_or(36 * 1024);
        let agents_slice_max_mb =
            computer::slice_memory_max_mb("agents.slice").unwrap_or(12 * 1024);
        let mut capacity = plan_capacity(&plan, lab_slice_max_mb, agents_slice_max_mb);
        let mut budget_cap = plan_budget_cap(&plan, &plan_val);

        // Lock WAL FIRST (non-blocking exclusive flock), then inspect existing header/active state
        // strictly under the acquired lock.
        let store = FileWalStore::try_open_nonblocking(&plans_dir.join(format!("{plan_id}.wal")))?;
        let mut known_attempts: BTreeMap<usize, (u64, u64)> = BTreeMap::new();
        if let Some(existing) = PlanWal::inspect_existing_locked(&store, &plan)? {
            capacity = existing.capacity;
            budget_cap = existing.budget_cap;
            for (node, meta) in existing.active_meta {
                known_attempts.insert(node, (meta.attempt, meta.worker_epoch));
            }
        }
        let (lab_mb, agents_mb) = (lab_slice_max_mb, agents_slice_max_mb);
        if let Err(e) = validate_plan_schedulable(&plan, lab_mb, agents_mb, capacity, budget_cap) {
            // systemd doesn't start this plan again, so nothing else would turn these off.
            for on in computers_on(Path::new(LAB_RUNTIME_ROOT), state_root, &plan_id)? {
                lab::stop_run(&on.run_name, Some(&plan_id))?;
            }
            return Err(e);
        }

        let (disk_floor_bytes, disk_resume_bytes) = disk_thresholds_for(&plans_dir);
        let cfg = EngineConfig {
            capacity,
            budget_cap,
            max_retries: 1, // of a failed launch only: see EngineConfig
            disk_floor_bytes,
            disk_resume_bytes,
            backoff_base_ms: 5_000,
            backoff_max_ms: 300_000,
            mac_worker_id: "mac".to_owned(),
            launch_width: LAUNCH_WIDTH,
            no_room_retry_ms: 1_000,
            busy_retry_ms: BUSY_RETRY_MS,
        };
        let metrics = FileMetricsSink::open(&plans_dir.join(format!("{plan_id}.metrics.jsonl")))?;
        let host = SystemdHost::for_plan(plan.clone(), state_root, known_attempts);
        host.take_up_starts(&plan_id)?;
        Ok(Self {
            engine: Engine::open(plan, store, host, metrics, cfg, unix_timestamp_ms())?,
            plan_id,
            state_root: state_root.to_path_buf(),
            cost_model,
            unaskable: BTreeSet::new(),
        })
    }

    /// Launches what is ready, asks and settles what is active, until nothing more can happen.
    fn carry_out(&mut self) -> io::Result<()> {
        loop {
            self.engine.tick(unix_timestamp_ms())?;
            self.unaskable
                .extend(self.engine.host_mut().take_failed_asks());
            if self.engine.is_quiescent() {
                return Ok(());
            }
            // What ended may have made room, or be what another computer inherits from.
            if !self.poll_active()? {
                self.engine.host_mut().wait_for_launch(POLL);
            }
        }
    }

    /// The attempts that have a run, on or off. One still being launched has none yet, and is left alone.
    fn active_attempts(&self) -> Vec<ActiveAttempt> {
        self.engine
            .active_meta()
            .iter()
            .filter_map(|(&node, meta)| {
                Some(ActiveAttempt {
                    node,
                    attempt: meta.attempt,
                    worker_epoch: meta.worker_epoch,
                    computer_id: self.engine.plan().computer_ids[node].clone(),
                    run_name: meta.run_name.clone()?,
                })
            })
            .collect()
    }

    /// Looks once at every active attempt without scanning historical runs. Returns whether any
    /// of them was settled.
    fn poll_active(&mut self) -> io::Result<bool> {
        let active = self.active_attempts();
        if active.is_empty() {
            return Ok(false);
        }
        let targets: Vec<(&str, &str)> = active
            .iter()
            .map(|at| (at.run_name.as_str(), at.computer_id.as_str()))
            .collect();
        let runs = self.engine.host().inspect_runs(&targets)?;
        let mut any_settled = false;
        let mut ended = Vec::new();
        for at in &active {
            // The computer may since have been discarded, and even made again under another name.
            let Some(run) = runs.get(&at.run_name) else {
                any_settled |= self.engine.on_attempt_failed(
                    at.node,
                    at.attempt,
                    at.worker_epoch,
                    0,
                    false,
                    "run_missing_or_discarded",
                    unix_timestamp_ms(),
                )?;
                continue;
            };
            if lab::has_runtime_dir(&run.run) && !is_on_for(&self.state_root, &run.run, &self.plan_id)? {
                // It went off, and someone else turned it on since. Its node waits for it like any other.
                let (epoch, now_ms) = (at.worker_epoch, unix_timestamp_ms());
                any_settled |= self
                    .engine
                    .on_attempt_failed(at.node, at.attempt, epoch, 0, true, BUSY, now_ms)?;
                continue;
            }
            let asked = self.ask_next_requests(at, run);
            if asked == Asked::WaitForShare {
                continue;
            }
            if asked == Asked::More || is_any_request_running(run) {
                self.engine
                    .on_heartbeat(at.node, at.attempt, unix_timestamp_ms());
                continue;
            }
            ended.push(EndedAttempt { at, run });
        }
        Ok(self.settle(&ended)? || any_settled)
    }

    /// Gives every agent that has finished what it was asked its next request.
    fn ask_next_requests(&mut self, at: &ActiveAttempt, c: &ComputerRun) -> Asked {
        if !c.active {
            return Asked::Nothing;
        }
        let run_name = &c.run;
        let next: Vec<(String, usize)> = next_requests(c)
            .into_iter()
            .filter(|(agent, _)| !self.unaskable.contains(&(at.node, at.attempt, agent.clone())))
            .collect();
        // The scan that opened this round is recent enough to leave a working share alone. Before
        // an ask, systemd is asked again.
        if !next.is_empty() || !c.share_active {
            if let Err(e) = ensure_share_active(run_name) {
                eprintln!("{run_name} share@{run_name} not active: {e}");
                return if next.is_empty() {
                    Asked::Nothing
                } else {
                    Asked::WaitForShare
                };
            }
        }
        let mut asked = Asked::Nothing;
        for (agent, n) in next {
            match lab::launch_agent_request(run_name, &agent, n, Some(&self.plan_id)) {
                Ok(()) => asked = Asked::More,
                Err(e) => {
                    eprintln!("{run_name} ask {agent} {n}: {e}");
                    self.unaskable.insert((at.node, at.attempt, agent));
                }
            }
        }
        asked
    }

    /// Stops the computers of ended attempts side by side, then records each outcome in the WAL.
    /// Returns whether any was recorded. While a computer is on, its attempt stays active: once the
    /// WAL says it ended, nothing would stop it after a crash. One that won't stop is tried again.
    fn settle(&mut self, ended: &[EndedAttempt<'_>]) -> io::Result<bool> {
        // One that is off may still have its auxiliary units (`net@`, `queue@`, `trace@`).
        let stops = side_by_side(ended, |e| lab::stop_run(&e.run.run, Some(&self.plan_id)));
        let mut any_settled = false;
        for (e, stopped) in ended.iter().zip(stops) {
            if let Err(err) = stopped {
                eprintln!("{} stop: {err}", e.run.run);
            }
            if lab::has_runtime_dir(&e.run.run) {
                continue; // still on, or on again for someone else: look again
            }
            any_settled |= self.record_outcome(e)?;
        }
        Ok(any_settled)
    }

    /// Returns whether it was recorded. If not, the engine tries again, or the next look does.
    fn record_outcome(&mut self, e: &EndedAttempt<'_>) -> io::Result<bool> {
        let (at, c, run_name) = (e.at, e.run, e.run.run.as_str());
        let now_ms = unix_timestamp_ms();
        for pool in detect_rate_limited_pools(&self.state_root, run_name, c) {
            self.engine.on_provider_rate_limit(pool, 0, now_ms);
        }
        let cost_micros = estimate_attempt_cost_micros(
            &self.state_root,
            run_name,
            c,
            &self.engine.plan().specs[at.node],
            &self.cost_model,
        );
        let sealed = match seal(&self.state_root, run_name) {
            Err(e) if e.kind() == io::ErrorKind::ResourceBusy => return Ok(false),
            sealed => sealed?,
        };
        let reason = if sealed.is_none() { "evidence_changed" } else { "agent_failed_or_unknown" };
        if let (true, Some(artifact_hash)) = (c.is_complete(), sealed) {
            for pool in agent_pools_for(&c.definition) {
                self.engine.on_provider_success(pool);
            }
            self.engine.on_completion(
                at.node,
                at.attempt,
                at.worker_epoch,
                cost_micros,
                artifact_hash,
                now_ms,
            )
        } else {
            self.engine.on_attempt_failed(
                at.node,
                at.attempt,
                at.worker_epoch,
                cost_micros,
                false,
                reason,
                now_ms,
            )
        }
    }

    /// How many computers the plan has, and how many of them finished.
    fn count_finished(&self) -> (usize, usize) {
        let core = self.engine.core();
        let finished = (0..core.len())
            .filter(|&i| matches!(core.state(i), NodeState::Published { .. }))
            .count();
        (core.len(), finished)
    }
}

fn is_any_request_running(c: &ComputerRun) -> bool {
    c.agents
        .values()
        .flatten()
        .any(|r| *r == RequestState::Running)
}

/// The next request, counted from 1, of every agent that has one and has finished all before it.
fn next_requests(c: &ComputerRun) -> Vec<(String, usize)> {
    c.agents
        .iter()
        .filter(|(agent, asked)| {
            let total = c.definition["agents"][agent.as_str()]["requests"]
                .as_array()
                .map_or(0, Vec::len);
            asked.len() < total && asked.iter().all(|r| *r == RequestState::Finished)
        })
        .map(|(agent, asked)| (agent.clone(), asked.len() + 1))
        .collect()
}

/// What a new plan may use at once. A plan that was started keeps the capacity its WAL records.
fn plan_capacity(plan: &PlanIndex, lab_slice_max_mb: u64, agents_slice_max_mb: u64) -> PoolCounts {
    let max_agents = (agents_slice_max_mb / 512).max(1);
    PoolCounts {
        vm_ram: lab_slice_max_mb,
        claude: max_agents,
        codex: max_agents,
        agy: max_agents,
        inkling: (plan.specs.len() as u64).max(1024),
    }
}

/// The plan's own cap, or four times what every computer could cost once.
fn plan_budget_cap(plan: &PlanIndex, plan_val: &Value) -> u64 {
    plan_val["budget_cap_micros"].as_u64().unwrap_or_else(|| {
        plan.specs
            .iter()
            .fold(0u64, |acc, s| acc.saturating_add(s.max_cost_micros))
            .saturating_mul(4)
            .max(1_000_000_000)
    })
}

/// Removes the `.on` mark that makes `lab resume` carry the plan on after a reboot.
fn mark_plan_ended(plan_path: &str) -> io::Result<()> {
    let on_path = Path::new(plan_path).with_extension("on");
    match fs::remove_file(&on_path) {
        Ok(()) => {
            if let Some(dir) = on_path.parent().and_then(|p| File::open(p).ok()) {
                let _ = dir.sync_all();
            }
            Ok(())
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

#[cfg(all(test, target_os = "macos"))]
#[path = "run_plan_machine_tests.rs"]
mod machine_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use lab_primitives::schema::computer_id;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "lab-host-runplan-{label}-{}-{seq}",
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

    fn sample_computer(memory: u64, agents: Value) -> Value {
        json!({
            "agents": agents,
            "conversation": false,
            "disk": 10,
            "inherits": null,
            "inkling": 0,
            "memory": memory,
            "minutes": 30,
            "network": "none",
            "processors": 2,
            "sample": 1,
            "work": {}
        })
    }

    #[test]
    fn a_plan_finds_the_computers_it_turned_on_and_no_others() {
        let dir = TempDir::new("on");
        let (runtime, runs) = (dir.0.join("run"), dir.0.join("runs"));
        let by = |plan: &str, node, attempt| PlanOwner { plan_id: plan.into(), node, attempt };
        let (a, b) = (by("aaaaaaaaaaaaaaaa", 3, 7), by("bbbbbbbbbbbbbbbb", 0, 1));
        for (run, owner, on) in [
            ("r0001", Some(&a), true),
            ("r0002", Some(&b), true),
            ("r0003", None, true),      // turned on by a person
            ("r0004", Some(&a), false), // off again
        ] {
            fs::create_dir_all(runs.join(run)).unwrap();
            PlanOwner::replace(&runs.join(run), owner).unwrap();
            assert_eq!(PlanOwner::read(&runs.join(run)).unwrap().as_ref(), owner);
            if on {
                fs::create_dir_all(runtime.join(run)).unwrap();
            }
        }
        fs::write(runtime.join("something"), "").unwrap(); // which is no computer
        let on = |plan: &PlanOwner| computers_on(&runtime, &dir.0, &plan.plan_id).unwrap();
        let found: Vec<_> = on(&a).into_iter().map(|u| (u.run_name, u.node, u.attempt)).collect();
        assert_eq!(found, [("r0001".to_owned(), 3, 7)]);

        // Someone else turns it on once it is off. Then it is theirs.
        PlanOwner::replace(&runs.join("r0001"), Some(&b)).unwrap();
        assert!(on(&a).is_empty());
        assert_eq!(on(&b).len(), 2);
        PlanOwner::replace(&runs.join("r0001"), None).unwrap();
        assert_eq!(on(&b).len(), 1);

        fs::write(runs.join("r0002").join(crate::owner::PLAN_OWNER_FILE), "{\"plan_id\": 1}").unwrap();
        assert!(computers_on(&runtime, &dir.0, &b.plan_id).is_err(), "never guesses an owner");
    }

    #[test]
    fn side_by_side_runs_at_once_and_keeps_the_order() {
        // Nobody passes the barrier unless all are running at the same time.
        let all = std::sync::Barrier::new(LAUNCH_WIDTH);
        let items: Vec<usize> = (0..LAUNCH_WIDTH).collect();
        let doubled = side_by_side(&items, |i| {
            all.wait();
            i * 2
        });
        assert_eq!(doubled, items.iter().map(|i| i * 2).collect::<Vec<_>>());
    }

    #[test]
    fn an_agent_is_asked_in_order_and_only_after_all_before_it_finished() {
        use RequestState::{Failed, Finished, Running, Unknown};
        let requests = |n: usize| json!({"cli": "shell", "requests": vec!["go"; n]});
        let asked = |a: &[RequestState], b: &[RequestState]| {
            let c = ComputerRun {
                run: "r0001".to_owned(),
                active: true,
                share_active: true,
                definition: json!({"agents": {"a": requests(3), "b": requests(1)}}).into(),
                agents: BTreeMap::from([("a".to_owned(), a.to_vec()), ("b".to_owned(), b.to_vec())]),
            };
            let next: Vec<String> =
                next_requests(&c).iter().map(|(agent, n)| format!("{agent}{n}")).collect();
            next.join(" ")
        };
        assert_eq!(asked(&[], &[]), "a1 b1");
        assert_eq!(asked(&[Finished], &[Running]), "a2");
        assert_eq!(asked(&[Finished, Finished, Finished], &[Finished]), "");
        // Never past one that is running, failed, or whose outcome was cut off.
        for stuck in [Running, Failed(1), Unknown] {
            assert_eq!(asked(&[Finished, stuck.clone()], &[stuck]), "");
        }
    }

    #[test]
    fn validate_plan_schedulable_rejects_oversized_vm_or_agent_slices() {
        let def = sample_computer(
            8,
            json!({
                "a": {"cli": "claude", "model": "m1", "effort": "high", "requests": ["hi"]},
                "b": {"cli": "claude", "model": "m1", "effort": "high", "requests": ["hi"]},
            }),
        );
        let cid = computer_id(&def);
        let plan_json = json!({
            "name": "sched-test",
            "id": "0123456789abcdef",
            "computers": { &cid: def }
        });
        let plan = PlanIndex::from_plan_value(&plan_json, &CostModel::default()).unwrap();
        let cap = PoolCounts {
            vm_ram: 16 * 1024,
            claude: 8,
            codex: 8,
            agy: 8,
            inkling: 8,
        };

        // Fits cleanly.
        validate_plan_schedulable(&plan, 16 * 1024, 4096, cap, 100_000_000).unwrap();

        // VM requires 8*1024 + 512 = 8704 MiB > 8192 MiB -> rejected upfront with EX_CONFIG!
        let err_vm = validate_plan_schedulable(&plan, 8192, 4096, cap, 100_000_000).unwrap_err();
        assert!(is_config_error(&err_vm));

        // 2 claude agents require 1024 MiB > 512 MiB -> rejected upfront with EX_CONFIG!
        let err_cli = validate_plan_schedulable(&plan, 16 * 1024, 512, cap, 100_000_000).unwrap_err();
        assert!(is_config_error(&err_cli));

        // Budget cap too low -> rejected upfront with EX_CONFIG!
        let err_budget = validate_plan_schedulable(&plan, 16 * 1024, 4096, cap, 100).unwrap_err();
        assert!(is_config_error(&err_budget));

        // Invalid plan JSON file fails with EX_CONFIG; normal io_error does not.
        let dir = TempDir::new("bad-plan-json");
        let bad_path = dir.0.join("bad.json");
        fs::write(&bad_path, b"{not valid json").unwrap();
        let err_json = run_plan(bad_path.to_str().unwrap()).unwrap_err();
        assert!(is_config_error(&err_json));
        assert!(!is_config_error(&io_error("transient")));
    }

    #[test]
    fn rate_limits_and_cost_use_per_agent_trace_dirs() {
        let dir = TempDir::new("trace-cost");
        let run_dir = dir.0.join("runs/r0001");
        fs::create_dir_all(run_dir.join("trace/a")).unwrap();
        fs::create_dir_all(dir.0.join("jobs/r0001")).unwrap();

        let def = sample_computer(
            2,
            json!({
                "a": {"cli": "claude", "model": "m1", "effort": "high", "requests": ["hi"]}
            }),
        );
        fs::write(run_dir.join("manifest.json"), json!({"definition": def}).to_string()).unwrap();
        fs::write(run_dir.join("trace/a/a-1.exit"), b"0\n").unwrap();
        fs::write(
            run_dir.join("trace/a/a-1.exit.json"),
            b"{\"code\":0,\"rate_limited\":true}\n",
        )
        .unwrap();
        fs::write(dir.0.join("jobs/r0001/0123456789abcdef.guest"), b"1\n").unwrap();

        let c = ComputerRun {
            run: "r0001".to_owned(),
            active: false,
            share_active: false,
            definition: def.clone().into(),
            agents: BTreeMap::from([("a".to_owned(), vec![RequestState::Finished])]),
        };
        let limited = detect_rate_limited_pools(&dir.0, "r0001", &c);
        assert!(limited.contains(&Pool::Claude));

        let cm = CostModel::default();
        let spec = NodeSpec {
            parent: None,
            demands: PoolCounts::zero(),
            max_cost_micros: cm.estimate_max_cost(&def).unwrap() + cm.micros_per_inkling_job,
        };
        let cost = estimate_attempt_cost_micros(&dir.0, "r0001", &c, &spec, &cm);
        assert!(cost >= cm.micros_per_claude_request + cm.micros_per_inkling_job);
        // Actual cost overruns must not be clipped to max_cost_micros (`PlanCore` tracks overruns).
        let tight_spec = NodeSpec { max_cost_micros: 1, ..spec };
        assert_eq!(estimate_attempt_cost_micros(&dir.0, "r0001", &c, &tight_spec, &cm), cost);
    }
}
