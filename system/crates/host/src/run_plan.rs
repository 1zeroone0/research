//! Production Linux/systemd plan runner driving `lab_engine::engine::Engine`.
//!
//! Hardening invariants:
//! - Acquires `FileWalStore::try_open_nonblocking` flock FIRST, then calls
//!   `PlanWal::inspect_existing_locked` under the lock (zero pre-lock WAL reads).
//! - Rejects permanently unschedulable nodes (slice RAM / pool capacity / budget cap) upfront.
//! - Binds each owned run directory via `runs/{run}/plan.owner`, which appears whole or not at all,
//!   refusing to adopt, mutate, or stop an active/incomplete run owned by another plan.
//! - After a restart, first finishes the starts and stops the last process left half done.
//! - Ensures the guest answers and `share@{run}` is active on recovery and before any `ask`.
//! - Launches computers side by side, one thread each, which only report back; the engine, its WAL
//!   and every decision stay on one thread.
//! - Never destroys healthy Linux VMs when Mac `.epoch-mac` bumps (fencing happens at `job-put`).
//! - Stops the computer and its auxiliary units on a failed launch and before an outcome is recorded.
//!   Auxiliary units that won't stop while the computer itself is off are only logged, and stay on.
//! - Charges real conservative measured/reserved cost on completion & failure. A run that was discarded
//!   or is gone is charged 0: nothing is left to measure.
//!
//! Names: a `computer_id` is the hash of a definition and is what a plan lists; a `run_name`
//! (`r0001`) is the one place on this machine where that computer was made. State is looked up by the
//! first and acted on by the second. A `node` is a computer's index in the sorted plan. An `attempt`
//! counts the plan's launches, so several attempts at a node can have one `run_name`.

use crate::{
    computer::{self, ComputerRun, RunIndex},
    lab,
};
use lab_engine::engine::{
    CostModel, Engine, EngineConfig, ExitManifestDigest, FileMetricsSink, FileWalStore,
    HostAdapter, HostSnapshot, Launch, Launched, LiveUnit, PlanIndex, PlanWal, TerminalFailure,
};
use lab_primitives::{
    constants::LAB_STATE_ROOT,
    hash::{encode_hex, sha256_length_prefixed},
    io::{
        exec_checked, fsync_dir, invalid_data_error, io_error, open_regular_nofollow,
        unix_timestamp_ms, write_file_atomic,
    },
    schema::{agent_cli_memory_budget_mb, computer_id, vm_memory_budget_mb, RequestState},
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

const PLAN_OWNER_FILE: &str = "plan.owner";
/// Computers one plan launches side by side, so that its launches never wait for each other's build
/// slots. The machine's memory is not promised here but in `computer::start_run`, for all plans.
const LAUNCH_WIDTH: usize = computer::BUILD_SLOTS;
const POLL: Duration = Duration::from_millis(if cfg!(test) { 10 } else { 200 });
const STOP_RETRY: Duration = Duration::from_millis(if cfg!(test) { 10 } else { 1_000 });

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

fn plan_owner_path(state_root: &Path, run_name: &str) -> PathBuf {
    state_root.join("runs").join(run_name).join(PLAN_OWNER_FILE)
}

fn read_plan_owner(state_root: &Path, run_name: &str) -> io::Result<Option<Value>> {
    let path = plan_owner_path(state_root, run_name);
    match open_regular_nofollow(&path) {
        Ok(mut f) => {
            let mut raw = Vec::new();
            f.read_to_end(&mut raw)?;
            let v: Value = serde_json::from_slice(&raw).map_err(|e| {
                invalid_data_error(format!("corrupt {}: {e}", path.display()))
            })?;
            Ok(Some(v))
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

pub fn is_owned_by_other_plan(state_root: &Path, run_name: &str, plan_id: &str) -> io::Result<bool> {
    Ok(match read_plan_owner(state_root, run_name)? {
        Some(v) => v["plan_id"].as_str() != Some(plan_id),
        None => false,
    })
}

/// Atomically claims exclusive ownership of `runs/{run_name}/plan.owner` for `plan_id`.
/// Fails closed if another `plan_id` already owns this run directory.
///
/// Needs no lock: the claim appears whole or not at all, one claimant wins, and only the owner, of
/// which the plan's WAL lock allows one, ever replaces it.
fn claim_or_verify_plan_owner(
    state_root: &Path,
    run_name: &str,
    plan_id: &str,
    node: usize,
    attempt: u64,
    cid: &str,
) -> io::Result<()> {
    let run_dir = state_root.join("runs").join(run_name);
    let path = run_dir.join(PLAN_OWNER_FILE);
    let payload = format!(
        "{}\n",
        json!({
            "plan_id": plan_id,
            "node": node,
            "attempt": attempt,
            "computer_id": cid,
        })
    );
    if read_plan_owner(state_root, run_name)?.is_none() {
        // Written beside it first, then linked: a link never replaces what is there.
        let claim = run_dir.join(format!(".{PLAN_OWNER_FILE}.{plan_id}"));
        write_file_atomic(&claim, payload.as_bytes())?;
        let linked = fs::hard_link(&claim, &path);
        fs::remove_file(&claim)?;
        match linked {
            Ok(()) => return fsync_dir(&run_dir),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    }
    let existing = read_plan_owner(state_root, run_name)?
        .ok_or_else(|| io_error(format!("{} disappeared during claim", path.display())))?;
    if existing["plan_id"].as_str() != Some(plan_id) {
        return Err(io_error(format!(
            "run {run_name} is owned by plan {:?}, refusing claim by plan {plan_id}",
            existing["plan_id"]
        )));
    }
    if existing["computer_id"].as_str().is_some_and(|c| c != cid) {
        return Err(invalid_data_error(format!(
            "run {run_name} plan.owner computer_id mismatch"
        )));
    }
    write_file_atomic(&path, payload.as_bytes())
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

/// Computes a deterministic SHA-256 artifact hash over `manifest.json` and sorted
/// per-agent `trace/{agent}/{agent}-{n}.exit` files.
pub fn compute_run_artifact_hash(state_root: &Path, run: &str) -> io::Result<String> {
    let run_dir = state_root.join("runs").join(run);
    let mut manifest = Vec::new();
    open_regular_nofollow(&run_dir.join("manifest.json"))?.read_to_end(&mut manifest)?;

    let trace_dir = run_dir.join("trace");
    let mut exits: Vec<(String, PathBuf)> = Vec::new();
    if trace_dir.is_dir() {
        for entry in fs::read_dir(&trace_dir)? {
            let entry = entry?;
            let meta = fs::symlink_metadata(entry.path())?;
            if meta.file_type().is_symlink() {
                continue;
            }
            let entry_name = entry.file_name().to_string_lossy().into_owned();
            if meta.is_dir() {
                for sub in fs::read_dir(entry.path())? {
                    let sub = sub?;
                    let sub_meta = fs::symlink_metadata(sub.path())?;
                    if !sub_meta.is_file() {
                        continue;
                    }
                    let sub_name = sub.file_name().to_string_lossy().into_owned();
                    if sub_name.ends_with(".exit") && sub_name.contains('-') {
                        exits.push((format!("{entry_name}/{sub_name}"), sub.path()));
                    }
                }
            } else if meta.is_file() && entry_name.ends_with(".exit") && entry_name.contains('-') {
                exits.push((entry_name, entry.path()));
            }
        }
    }
    exits.sort_by(|a, b| a.0.cmp(&b.0));

    let mut parts: Vec<Vec<u8>> = Vec::with_capacity(2 + exits.len() * 2);
    parts.push(b"run-artifact-v2".to_vec());
    parts.push(manifest);
    for (name, path) in exits {
        let mut body = Vec::new();
        open_regular_nofollow(&path)?.read_to_end(&mut body)?;
        parts.push(name.into_bytes());
        parts.push(body);
    }
    let refs: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
    Ok(encode_hex(&sha256_length_prefixed(&refs)))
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
    if spec.max_cost_micros > 0 {
        total.min(spec.max_cost_micros)
    } else {
        total
    }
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
    failed_asks: BTreeSet<(usize, String)>,
    index: Arc<Mutex<RunIndex>>,
    reports: (mpsc::Sender<LaunchReport>, mpsc::Receiver<LaunchReport>),
    /// Received, but not yet taken by the engine.
    reported: Vec<LaunchReport>,
}

/// One launch, with all its thread needs.
struct LaunchJob {
    plan_id: String,
    node: usize,
    attempt: u64,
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
        let run = panic::catch_unwind(AssertUnwindSafe(|| self.launch(&mut failed_asks)))
            .unwrap_or_else(|_| Err(io_error("the launch panicked")));
        LaunchReport { node: self.node, attempt: self.attempt, run, failed_asks }
    }

    fn launch(&self, failed_asks: &mut Vec<String>) -> io::Result<String> {
        let cid = computer_id(&self.definition);
        let run_name = computer::create_run_indexed(
            Cursor::new(self.definition.to_string().into_bytes()),
            &self.index,
        )?;
        let c = computer::inspect_run(&run_name)?;

        // Read-only reuse of an already-completed immutable content-addressed run (even if
        // originally created by an earlier finished plan, e.g. `tests/equivalence.py`).
        if !c.active && c.is_complete() {
            return Ok(run_name);
        }

        // For any active or incomplete run that this plan will start, ask, or stop, enforce
        // exclusive ownership via `runs/{run}/plan.owner`.
        claim_or_verify_plan_owner(
            &self.state_root,
            &run_name,
            &self.plan_id,
            self.node,
            self.attempt,
            &cid,
        )?;

        if !c.active && c.agents.values().any(|r| !r.is_empty()) {
            return Ok(run_name);
        }
        if !c.active && lab::has_runtime_dir(&run_name) {
            lab::stop_run(&run_name)?; // what an earlier start left
        }
        match computer::start_run(&run_name) {
            Ok(true) => {}
            Ok(false) => return Err(io::Error::new(io::ErrorKind::WouldBlock, "no room")),
            Err(e) => {
                stop_until_off(&run_name);
                return Err(e);
            }
        }
        if let Err(e) = ensure_share_active(&run_name) {
            stop_until_off(&run_name);
            return Err(e);
        }
        for (agent, agent_def) in self.definition["agents"].as_object().into_iter().flatten() {
            let has_requests = agent_def["requests"].as_array().is_some_and(|r| !r.is_empty());
            let asked_none = c.agents.get(agent).is_none_or(Vec::is_empty);
            if has_requests && asked_none {
                if let Err(e) = lab::launch_agent_request(&run_name, agent, 1) {
                    eprintln!("{run_name} ask {agent} 1: {e}");
                    failed_asks.push(agent.clone());
                }
            }
        }
        Ok(run_name)
    }
}

/// Stops a computer whose launch failed. Only then may the launch end: once the WAL says that an
/// attempt failed, nothing looks at its computer again.
fn stop_until_off(run_name: &str) {
    while let Err(e) = lab::stop_run(run_name) {
        eprintln!("{run_name} stop: {e}");
        // If systemd doesn't say, it may be on.
        if !lab::is_systemd_unit_active(&format!("computer@{run_name}")).unwrap_or(true) {
            return;
        }
        thread::sleep(STOP_RETRY);
    }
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

    /// Finishes what an earlier process of this plan was doing with its computers when it died:
    /// starts still under way, and stops that left something on. Called before anything else.
    pub fn take_up_computers(&self, plan_id: &str) -> io::Result<()> {
        let runs = self.list_runs()?;
        let mut ours = Vec::new();
        for node in self.known_attempts.keys() {
            if let Some(c) = runs.get(&self.plan.computer_ids[*node]) {
                // Someone else may be starting one that has no owner.
                let owner = read_plan_owner(&self.state_root, &c.run)?;
                if owner.is_some_and(|o| o["plan_id"].as_str() == Some(plan_id)) {
                    ours.push(c);
                }
            }
        }
        side_by_side(&ours, |c| {
            let done = if c.active {
                ensure_share_active(&c.run).or_else(|e| {
                    if c.agents.values().any(|reqs| !reqs.is_empty()) {
                        return Err(e); // its agents may still be at work
                    }
                    eprintln!("{}: {e}", c.run);
                    lab::stop_run(&c.run)
                })
            } else if lab::has_runtime_dir(&c.run) {
                lab::stop_run(&c.run)
            } else {
                Ok(())
            };
            if let Err(e) = done {
                eprintln!("{}: {e}", c.run);
            }
        });
        Ok(())
    }

    pub fn take_failed_asks(&mut self) -> BTreeSet<(usize, String)> {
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
            let foreign_owner = is_owned_by_other_plan(&self.state_root, &c.run, plan_id)?;
            if foreign_owner && (c.active || !c.is_complete()) {
                // Never adopt or stop an active/incomplete run owned by a different plan.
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
            if c.is_complete() {
                let artifact_hash = compute_run_artifact_hash(&self.state_root, &c.run)?;
                snap.completed_artifacts.insert(
                    (node, attempt),
                    ExitManifestDigest {
                        cost_micros,
                        artifact_hash,
                    },
                );
            } else {
                let reason = "agent_failed_or_unknown".to_owned();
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
            plan_id: launch.plan_id.to_owned(),
            node,
            attempt,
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
            self.failed_asks.extend(failed_asks.into_iter().map(|agent| (node, agent)));
            launched.push(Launched { node, attempt, run });
        }
        launched
    }

    fn stop_attempt(
        &mut self,
        plan_id: &str,
        _node: usize,
        _attempt: u64,
        run_name: &str,
    ) -> io::Result<()> {
        if is_owned_by_other_plan(&self.state_root, run_name, plan_id)? {
            return Err(io_error(format!(
                "refusing to stop run {run_name} owned by another plan"
            )));
        }
        lab::stop_run(run_name)
    }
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
    /// Agents of a node that could not be asked. They are not asked again.
    unaskable: BTreeSet<(usize, String)>,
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
    owned_by_other_plan: bool,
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

        let lab_slice_max_mb = computer::slice_memory_max_mb("lab.slice").unwrap_or(40 * 1024);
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
        validate_plan_schedulable(
            &plan,
            lab_slice_max_mb,
            agents_slice_max_mb,
            capacity,
            budget_cap,
        )?;

        let (disk_floor_bytes, disk_resume_bytes) = disk_thresholds_for(&plans_dir);
        let cfg = EngineConfig {
            capacity,
            budget_cap,
            max_retries: 1, // of a failed launch only: see EngineConfig
            stall_timeout_ms: u64::MAX / 4, // never: research work has no time limit
            disk_floor_bytes,
            disk_resume_bytes,
            backoff_base_ms: 5_000,
            backoff_max_ms: 300_000,
            mac_worker_id: "mac".to_owned(),
            launch_width: LAUNCH_WIDTH,
            no_room_retry_ms: 1_000,
        };
        let metrics = FileMetricsSink::open(&plans_dir.join(format!("{plan_id}.metrics.jsonl")))?;
        let host = SystemdHost::for_plan(plan.clone(), state_root, known_attempts);
        host.take_up_computers(&plan_id)?;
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
            if self.engine.is_done() || (!self.engine.has_active() && self.engine.is_quiescent()) {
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

    /// Looks once at every active attempt. Returns whether any of them was settled.
    fn poll_active(&mut self) -> io::Result<bool> {
        let active = self.active_attempts();
        if active.is_empty() {
            return Ok(false);
        }
        let runs = self.engine.host().list_runs()?;
        let mut any_settled = false;
        let mut ended = Vec::new();
        for at in &active {
            // The computer may since have been discarded, and even made again under another name.
            let run = runs
                .get(&at.computer_id)
                .filter(|c| c.run == at.run_name);
            let Some(run) = run else {
                let recorded = self.engine.on_attempt_failed(
                    at.node,
                    at.attempt,
                    at.worker_epoch,
                    0,
                    false,
                    "run_missing_or_discarded",
                    unix_timestamp_ms(),
                )?;
                assert!(recorded, "attempt {} at {} was active", at.attempt, at.run_name);
                any_settled = true;
                continue;
            };
            let asked = self.ask_next_requests(at.node, run);
            if asked == Asked::WaitForShare {
                continue;
            }
            if asked == Asked::More || is_any_request_running(run) {
                self.engine
                    .on_heartbeat(at.node, at.attempt, unix_timestamp_ms());
                continue;
            }
            ended.push(EndedAttempt {
                at,
                run,
                owned_by_other_plan: is_owned_by_other_plan(
                    &self.state_root,
                    &run.run,
                    &self.plan_id,
                )?,
            });
        }
        Ok(self.settle(&ended)? || any_settled)
    }

    /// Gives every agent that has finished what it was asked its next request.
    fn ask_next_requests(&mut self, node: usize, c: &ComputerRun) -> Asked {
        if !c.active {
            return Asked::Nothing;
        }
        let run_name = &c.run;
        let next: Vec<(String, usize)> = next_requests(c)
            .into_iter()
            .filter(|(agent, _)| !self.unaskable.contains(&(node, agent.clone())))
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
            match lab::launch_agent_request(run_name, &agent, n) {
                Ok(()) => asked = Asked::More,
                Err(e) => {
                    eprintln!("{run_name} ask {agent} {n}: {e}");
                    self.unaskable.insert((node, agent));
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
        let stops = side_by_side(ended, |e| {
            if e.owned_by_other_plan {
                Ok(())
            } else {
                lab::stop_run(&e.run.run)
            }
        });
        let mut any_settled = false;
        for (e, stopped) in ended.iter().zip(stops) {
            if let Err(err) = stopped {
                eprintln!("{} stop: {err}", e.run.run);
                if e.run.active {
                    continue;
                }
            }
            self.record_outcome(e)?;
            any_settled = true;
        }
        Ok(any_settled)
    }

    fn record_outcome(&mut self, e: &EndedAttempt<'_>) -> io::Result<()> {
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
        let recorded = if c.is_complete() {
            for pool in agent_pools_for(&c.definition) {
                self.engine.on_provider_success(pool);
            }
            let artifact_hash = compute_run_artifact_hash(&self.state_root, run_name)?;
            self.engine.on_completion(
                at.node,
                at.attempt,
                at.worker_epoch,
                cost_micros,
                artifact_hash,
                now_ms,
            )?
        } else {
            self.engine.on_attempt_failed(
                at.node,
                at.attempt,
                at.worker_epoch,
                cost_micros,
                false,
                "agent_failed_or_unknown",
                now_ms,
            )?
        };
        assert!(recorded, "attempt {} at {run_name} was active", at.attempt);
        Ok(())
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
    fn plan_owner_enforces_exclusive_ownership_per_run() {
        let dir = TempDir::new("owner");
        fs::create_dir_all(dir.0.join("runs/r0001")).unwrap();

        claim_or_verify_plan_owner(&dir.0, "r0001", "aaaaaaaaaaaaaaaa", 0, 1, "1111111111111111")
            .unwrap();
        assert!(!is_owned_by_other_plan(&dir.0, "r0001", "aaaaaaaaaaaaaaaa").unwrap());
        assert!(is_owned_by_other_plan(&dir.0, "r0001", "bbbbbbbbbbbbbbbb").unwrap());

        // Same plan updating attempt succeeds.
        claim_or_verify_plan_owner(&dir.0, "r0001", "aaaaaaaaaaaaaaaa", 0, 2, "1111111111111111")
            .unwrap();

        // What a claim cut off by a crash leaves is not a claim.
        fs::create_dir_all(dir.0.join("runs/r0002")).unwrap();
        fs::write(dir.0.join("runs/r0002/.plan.owner.aaaaaaaaaaaaaaaa"), b"{\"pla").unwrap();
        assert!(!is_owned_by_other_plan(&dir.0, "r0002", "bbbbbbbbbbbbbbbb").unwrap());
        claim_or_verify_plan_owner(&dir.0, "r0002", "bbbbbbbbbbbbbbbb", 0, 1, "1111111111111111")
            .unwrap();
        assert!(is_owned_by_other_plan(&dir.0, "r0002", "aaaaaaaaaaaaaaaa").unwrap());

        // Different plan MUST be rejected.
        assert!(claim_or_verify_plan_owner(
            &dir.0,
            "r0001",
            "bbbbbbbbbbbbbbbb",
            0,
            1,
            "1111111111111111"
        )
        .is_err());
    }

    #[test]
    fn of_many_plans_claiming_a_run_at_once_one_wins_and_none_sees_half_a_claim() {
        let dir = TempDir::new("contest");
        for round in 0..50 {
            let run = format!("r{round:04}");
            fs::create_dir_all(dir.0.join("runs").join(&run)).unwrap();
            let start = std::sync::Barrier::new(8);
            let plans: Vec<String> = (0..8).map(|i| format!("{i:016x}")).collect();
            let claims = side_by_side(&plans, |plan| {
                start.wait();
                claim_or_verify_plan_owner(&dir.0, &run, plan, 0, 1, "1111111111111111")
            });
            let owner = read_plan_owner(&dir.0, &run).unwrap().unwrap();
            for (plan, claim) in plans.iter().zip(claims) {
                let won = owner["plan_id"] == plan.as_str();
                match claim {
                    Ok(()) => assert!(won, "{plan} claimed {run}, which is {owner}"),
                    Err(e) => assert!(!won && e.to_string().contains("is owned by plan"), "{e}"),
                }
            }
            let left = fs::read_dir(dir.0.join("runs").join(&run)).unwrap().count();
            assert_eq!(left, 1, "only plan.owner stays");
        }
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
    fn artifact_hash_rate_limits_and_cost_use_per_agent_trace_dirs() {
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

        let h1 = compute_run_artifact_hash(&dir.0, "r0001").unwrap();
        assert_eq!(h1.len(), 64);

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
    }
}
