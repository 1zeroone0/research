//! Production Linux/systemd plan runner driving `lab_engine::engine::Engine`.
//!
//! Hardening invariants:
//! - Acquires `FileWalStore::try_open_nonblocking` flock FIRST, then calls
//!   `PlanWal::inspect_existing_locked` under the lock (zero pre-lock WAL reads).
//! - Rejects permanently unschedulable nodes (slice RAM / pool capacity / budget cap) upfront.
//! - Binds each owned run directory via `runs/{run}/plan.owner` (`O_CREAT|O_EXCL|O_NOFOLLOW`),
//!   refusing to adopt, mutate, or stop an active/incomplete run owned by another plan.
//! - Ensures `share@{run}` is active on recovery and before any `ask`.
//! - Never destroys healthy Linux VMs when Mac `.epoch-mac` bumps (fencing happens at `job-put`).
//! - Always cleans up auxiliary systemd units on `start_run` failure and terminal settlement.
//! - Charges real conservative measured/reserved cost on completion & failure.

use crate::{
    computer::{self, ComputerRun, RunIndex},
    lab,
};
use lab_engine::engine::{
    CostModel, Engine, EngineConfig, ExitManifestDigest, FileMetricsSink, FileWalStore,
    HostAdapter, HostSnapshot, LiveUnit, PlanIndex, PlanWal,
};
use lab_primitives::{
    constants::LAB_STATE_ROOT,
    hash::{encode_hex, sha256_length_prefixed},
    io::{
        create_new_nofollow, exec_checked, fsync_dir, invalid_data_error, io_error,
        open_regular_nofollow, unix_timestamp_ms, write_file_atomic,
    },
    schema::{agent_cli_memory_budget_mb, computer_id, vm_memory_budget_mb, RequestState},
};
use rules::{NodeSpec, NodeState, Pool, PoolCounts};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::CString,
    fs::{self, File},
    io::{self, Cursor, Read, Write},
    path::{Path, PathBuf},
    sync::{Mutex, PoisonError},
    thread,
    time::{Duration, Instant},
};

const PLAN_OWNER_FILE: &str = "plan.owner";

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

    match create_new_nofollow(&path, 0o644) {
        Ok(mut f) => {
            f.write_all(payload.as_bytes())?;
            f.sync_all()?;
            fsync_dir(&run_dir)
        }
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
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
        Err(e) => Err(e),
    }
}

/// Ensures `share@{run_name}` is running idempotently before any agent ask or recovery step.
fn ensure_share_active(run_name: &str) -> io::Result<()> {
    let unit = format!("share@{run_name}");
    computer::wait_until_ready(run_name)?;
    if !lab::is_systemd_unit_active(&unit)? {
        exec_checked("systemctl", ["start", &unit])?;
    }
    Ok(())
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
/// reflects executed requests, guest Inkling jobs, and VM usage (never hardcoded `0`).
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
    last_terminal_failures: BTreeMap<(usize, u64), String>,
    failed_asks: BTreeSet<(usize, String)>,
    saw_no_room: bool,
    index: Mutex<RunIndex>,
}

impl SystemdHost {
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
            saw_no_room: false,
            index: Mutex::new(RunIndex::default()),
        }
    }

    /// Scans every run, reparsing only manifests that changed since this plan's last scan.
    pub fn list_runs(&mut self) -> io::Result<BTreeMap<String, ComputerRun>> {
        self.index
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .scan()
    }

    pub fn take_saw_no_room(&mut self) -> bool {
        std::mem::take(&mut self.saw_no_room)
    }

    pub fn take_failed_asks(&mut self) -> BTreeSet<(usize, String)> {
        std::mem::take(&mut self.failed_asks)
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
                if c.active {
                    ensure_share_active(&c.run)?;
                }
                snap.live_units.push(LiveUnit {
                    node,
                    attempt,
                    worker_epoch,
                    run_name: c.run.clone(),
                });
            } else if c.is_complete() {
                let artifact_hash = compute_run_artifact_hash(&self.state_root, &c.run)?;
                let cost_micros = estimate_attempt_cost_micros(
                    &self.state_root,
                    &c.run,
                    c,
                    &self.plan.specs[node],
                    &self.cost_model,
                );
                snap.completed_artifacts.insert(
                    (node, attempt),
                    ExitManifestDigest {
                        cost_micros,
                        artifact_hash,
                    },
                );
            } else if c.agents.values().any(|reqs| !reqs.is_empty()) {
                self.last_terminal_failures
                    .insert((node, attempt), "agent_failed_or_unknown".to_owned());
            }
        }
        Ok(snap)
    }

    fn probe_terminal_failures(
        &mut self,
        _plan_id: &str,
    ) -> io::Result<BTreeMap<(usize, u64), String>> {
        Ok(self.last_terminal_failures.clone())
    }

    fn spawn_attempt(
        &mut self,
        plan_id: &str,
        node: usize,
        attempt: u64,
        worker_epoch: u64,
        def: &Value,
    ) -> io::Result<String> {
        self.known_attempts.insert(node, (attempt, worker_epoch));
        let cid = computer_id(def);
        let run_name = computer::create_run_indexed(
            Cursor::new(def.to_string().into_bytes()),
            &self.index,
        )?;
        let c = computer::inspect_run(&run_name)?;

        // Read-only reuse of an already-completed immutable content-addressed run (even if
        // originally created by an earlier finished plan, e.g. `tests/equivalence.py`).
        if !c.active && c.is_complete() {
            return Ok(run_name);
        }

        // For any active or incomplete run that this plan will start, ask, or stop, enforce
        // exclusive ownership via `runs/{run}/plan.owner` under `/srv/lab/.lock`.
        {
            let _lock = computer::acquire_lab_lock()?;
            claim_or_verify_plan_owner(&self.state_root, &run_name, plan_id, node, attempt, &cid)?;
        }

        if !c.active && c.agents.values().any(|r| !r.is_empty()) {
            return Ok(run_name);
        }
        if !c.active {
            lab::stop_run(&run_name)?;
        }
        match computer::start_run(&run_name) {
            Ok(true) => {}
            Ok(false) => {
                self.saw_no_room = true;
                return Err(io::Error::new(io::ErrorKind::WouldBlock, "no room"));
            }
            Err(e) => {
                let _ = lab::stop_run(&run_name);
                return Err(e);
            }
        }
        if let Err(e) = ensure_share_active(&run_name) {
            let _ = lab::stop_run(&run_name);
            return Err(e);
        }
        if let Some(agent_defs) = def["agents"].as_object() {
            for (agent, adef) in agent_defs {
                let has_requests = adef["requests"].as_array().is_some_and(|r| !r.is_empty());
                let asked_none = c.agents.get(agent).is_none_or(Vec::is_empty);
                if has_requests && asked_none {
                    if let Err(e) = lab::launch_agent_request(&run_name, agent, 1) {
                        eprintln!("{run_name} ask {agent} 1: {e}");
                        self.failed_asks.insert((node, agent.clone()));
                    }
                }
            }
        }
        Ok(run_name)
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

/// Executes a plan using `Engine<FileWalStore, SystemdHost, FileMetricsSink>`.
pub fn run_plan(plan_path: &str) -> io::Result<()> {
    let raw_plan = fs::read(plan_path)?;
    let plan_val: Value = serde_json::from_slice(&raw_plan)
        .map_err(|e| config_error(format!("invalid plan JSON {plan_path}: {e}")))?;
    let cost_model = CostModel::default();
    let plan = PlanIndex::from_plan_value(&plan_val, &cost_model)
        .map_err(|e| config_error(format!("invalid plan {plan_path}: {e}")))?;

    let state_root = PathBuf::from(LAB_STATE_ROOT);
    let plans_dir = state_root.join("plans");
    fs::create_dir_all(&plans_dir)?;
    let wal_path = plans_dir.join(format!("{}.wal", plan.plan_id));
    let metrics_path = plans_dir.join(format!("{}.metrics.jsonl", plan.plan_id));

    let lab_slice_max_mb = computer::slice_memory_max_mb("lab.slice").unwrap_or(40 * 1024);
    let agents_slice_max_mb = computer::slice_memory_max_mb("agents.slice").unwrap_or(12 * 1024);
    let max_agents = (agents_slice_max_mb / 512).max(1);
    let inkling_slots = (plan.specs.len() as u64).max(1024);
    let mut capacity = PoolCounts {
        vm_ram: lab_slice_max_mb,
        claude: max_agents,
        codex: max_agents,
        agy: max_agents,
        inkling: inkling_slots,
    };
    let mut budget_cap = plan_val["budget_cap_micros"].as_u64().unwrap_or_else(|| {
        plan.specs
            .iter()
            .fold(0u64, |acc, s| acc.saturating_add(s.max_cost_micros))
            .saturating_mul(4)
            .max(1_000_000_000)
    });

    // Lock WAL FIRST (non-blocking exclusive flock), then inspect existing header/active state
    // strictly under the acquired lock.
    let store = FileWalStore::try_open_nonblocking(&wal_path)?;
    let mut known_attempts: BTreeMap<usize, (u64, u64)> = BTreeMap::new();
    if let Some(existing) = PlanWal::inspect_existing_locked(&store, &plan)? {
        capacity = existing.capacity;
        budget_cap = existing.budget_cap;
        for (node, meta) in existing.active_meta {
            known_attempts.insert(node, (meta.attempt, meta.worker_epoch));
        }
    }

    validate_plan_schedulable(&plan, lab_slice_max_mb, agents_slice_max_mb, capacity, budget_cap)?;

    let (disk_floor_bytes, disk_resume_bytes) = disk_thresholds_for(&plans_dir);
    let cfg = EngineConfig {
        capacity,
        budget_cap,
        max_retries: 1,
        stall_timeout_ms: u64::MAX / 4,
        disk_floor_bytes,
        disk_resume_bytes,
        backoff_base_ms: 5_000,
        backoff_max_ms: 300_000,
        mac_worker_id: "mac".to_owned(),
    };

    let metrics = FileMetricsSink::open(&metrics_path)?;
    let host = SystemdHost::for_plan(plan.clone(), &state_root, known_attempts);
    let mut engine = Engine::open(plan, store, host, metrics, cfg, unix_timestamp_ms())?;

    let mut next_admit_at = Instant::now();
    let mut ask_failed_agents: BTreeSet<(usize, String)> = BTreeSet::new();

    loop {
        let now_ms = unix_timestamp_ms();

        if Instant::now() >= next_admit_at {
            engine.tick(now_ms)?;
            for pair in engine.host_mut().take_failed_asks() {
                ask_failed_agents.insert(pair);
            }
            if engine.host_mut().take_saw_no_room() {
                next_admit_at = Instant::now() + Duration::from_secs(1);
            }
        }

        if engine.is_done() || (!engine.has_active() && engine.is_quiescent()) {
            break;
        }

        let active_nodes: Vec<(usize, u64, u64, Option<String>)> = (0..engine.core().len())
            .filter_map(|node| match engine.core().state(node) {
                NodeState::Active { attempt } => {
                    let meta = engine.active_meta().get(&node)?;
                    Some((node, attempt, meta.worker_epoch, meta.run_name.clone()))
                }
                _ => None,
            })
            .collect();

        if !active_nodes.is_empty() {
            let all_runs = engine.host_mut().list_runs()?;
            let plan_id = engine.plan().plan_id.clone();
            let mut any_settled = false;

            for (node, attempt, worker_epoch, run_name_opt) in active_nodes {
                let cid = &engine.plan().computer_ids[node];
                let Some(c) = all_runs.get(cid) else {
                    let _ = engine.on_attempt_failed(
                        node,
                        attempt,
                        worker_epoch,
                        0,
                        false,
                        "run_missing_or_discarded",
                        unix_timestamp_ms(),
                    )?;
                    any_settled = true;
                    continue;
                };
                let run_name = run_name_opt.as_deref().unwrap_or(&c.run);

                let mut asked_new = false;
                let mut defer_for_share = false;
                if c.active {
                    let has_askable = c.definition["agents"].as_object().is_some_and(|agent_defs| {
                        agent_defs.iter().any(|(agent, def)| {
                            if ask_failed_agents.contains(&(node, agent.clone())) {
                                return false;
                            }
                            let total = def["requests"].as_array().map_or(0, Vec::len);
                            let asked = c.agents.get(agent).map_or(&[][..], Vec::as_slice);
                            asked.len() < total
                                && asked.iter().all(|r| *r == RequestState::Finished)
                        })
                    });
                    // The scan that opened this iteration is recent enough to leave a working share
                    // alone. Before an ask, systemd is asked again.
                    let share_seen = !has_askable && c.share_active && c.run == run_name;
                    let share = if share_seen { Ok(()) } else { ensure_share_active(run_name) };
                    if let Err(e) = share {
                        eprintln!("{run_name} share@{run_name} not active: {e}");
                        if has_askable {
                            defer_for_share = true;
                        }
                    } else if let Some(agent_defs) = c.definition["agents"].as_object() {
                        for (agent, def) in agent_defs {
                            if ask_failed_agents.contains(&(node, agent.clone())) {
                                continue;
                            }
                            let total = def["requests"].as_array().map_or(0, Vec::len);
                            let asked = c.agents.get(agent).map_or(&[][..], Vec::as_slice);
                            if asked.len() < total
                                && asked.iter().all(|r| *r == RequestState::Finished)
                            {
                                let next_n = asked.len() + 1;
                                match lab::launch_agent_request(run_name, agent, next_n) {
                                    Ok(()) => {
                                        asked_new = true;
                                    }
                                    Err(e) => {
                                        eprintln!("{run_name} ask {agent} {next_n}: {e}");
                                        ask_failed_agents.insert((node, agent.clone()));
                                    }
                                }
                            }
                        }
                    }
                }

                if defer_for_share {
                    continue;
                }

                let any_running = asked_new
                    || c.agents
                        .values()
                        .flatten()
                        .any(|r| *r == RequestState::Running);

                if any_running {
                    engine.on_heartbeat(node, attempt, unix_timestamp_ms());
                    continue;
                }

                let settle_ms = unix_timestamp_ms();
                for pool in detect_rate_limited_pools(&state_root, run_name, c) {
                    engine.on_provider_rate_limit(pool, 0, settle_ms);
                }

                let actual_cost = estimate_attempt_cost_micros(
                    &state_root,
                    run_name,
                    c,
                    &engine.plan().specs[node],
                    &cost_model,
                );
                let foreign_owner = is_owned_by_other_plan(&state_root, run_name, &plan_id)?;

                if c.is_complete() {
                    if !foreign_owner {
                        if c.active {
                            if let Err(e) = lab::stop_run(run_name) {
                                eprintln!("{run_name} stop: {e}");
                                continue;
                            }
                        } else {
                            // Always tear down residual auxiliary units (`net@`, `queue@`, `trace@`).
                            let _ = lab::stop_run(run_name);
                        }
                    }
                    for pool in agent_pools_for(&c.definition) {
                        engine.on_provider_success(pool);
                    }
                    let artifact_hash = compute_run_artifact_hash(&state_root, run_name)?;
                    engine.on_completion(
                        node,
                        attempt,
                        worker_epoch,
                        actual_cost,
                        artifact_hash,
                        settle_ms,
                    )?;
                } else {
                    if !foreign_owner && !c.active {
                        let _ = lab::stop_run(run_name);
                    }
                    engine.on_attempt_failed(
                        node,
                        attempt,
                        worker_epoch,
                        actual_cost,
                        false,
                        "agent_failed_or_unknown",
                        settle_ms,
                    )?;
                }
                any_settled = true;
            }
            if any_settled {
                next_admit_at = Instant::now();
                continue;
            }
        }

        thread::sleep(Duration::from_millis(200));
    }

    let on_path = Path::new(plan_path).with_extension("on");
    match fs::remove_file(&on_path) {
        Ok(()) => {
            if let Some(parent) = on_path.parent() {
                if let Ok(dir) = File::open(parent) {
                    let _ = dir.sync_all();
                }
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }

    let computers = engine.plan().computer_ids.len();
    let finished = (0..engine.core().len())
        .filter(|&i| matches!(engine.core().state(i), NodeState::Published { .. }))
        .count();
    println!("{}", json!({"computers": computers, "finished": finished}));
    Ok(())
}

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
