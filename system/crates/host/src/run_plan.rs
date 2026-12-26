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
    board_host::{exec_board_op, sync_board, wal_stamp},
    computer::{self, BoardPortSpec, ComputerRun, RunIndex, Started},
    evidence, lab,
    owner::PlanOwner,
    roots::{LAB_RUNTIME_ROOT, LAB_STATE_ROOT},
};
use lab_engine::engine::{
    BoardPlanSpec, CostModel, Engine, EngineConfig, ExitManifestDigest, FileMetricsSink,
    FileWalStore, HostAdapter, HostSnapshot, Launch, Launched, LiveUnit, MetricsSink, NodeKind,
    PlanIndex, PlanWal, TerminalFailure, BUSY, LAUNCH_CUT_OFF,
};
use lab_primitives::{
    board::{AgentExitObs, AgentExitStatus, AgentSlotConfig, BoardBindings, BoardWalEvent, TrustDomain},
    hash::{encode_hex, sha256_length_prefixed},
    io::{exec_checked, fsync_dir, invalid_data_error, io_error, open_regular_nofollow, path_to_str, unix_timestamp_ms},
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
    os::unix::fs::DirBuilderExt,
    panic::{self, AssertUnwindSafe},
    path::Path,
    sync::{mpsc, Arc, Mutex, PoisonError},
    thread,
    time::Duration,
};

/// Computers one plan launches side by side: twice `BUILD_SLOTS` so a second wave of `make@`
/// disk builds (still strictly bounded to `BUILD_SLOTS` by `BuildSlot` for `make.slice`) overlaps
/// cleanly with the first wave's `computer@` boots, `share@` starts, and agent launches.
/// The machine's memory is not promised here but in `computer::start_run`, for all plans.
const LAUNCH_WIDTH: usize = computer::BUILD_SLOTS * 2;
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

fn ensure_board_port_socket_active(run_name: &str) -> io::Result<()> {
    let unit = format!("board-port@{run_name}.socket");
    if !lab::is_systemd_unit_active(&unit)? {
        exec_checked("systemctl", ["start", &unit])?;
    }
    Ok(())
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

/// Summary of a Claude agent request whose recorded `exit.json` observed served model(s)
/// mismatching its requested model (e.g. silent safeguard fallback from Opus 5.6 to an earlier model).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClaudeModelMismatch {
    pub agent: String,
    pub request_index: usize,
    pub requested_model: String,
    pub served_models: Vec<String>,
    pub mismatched_models: Vec<String>,
}

/// Scans per-agent `{agent}-{n}.exit.json` files (falling back to raw `conversations/{agent}/{n}.jsonl`
/// when `exit.json` is absent or predates served-model tracking) for Claude turns that served a model
/// mismatching the requested model.
pub fn detect_claude_model_mismatches(
    state_root: &Path,
    run_name: &str,
    definition: &Value,
    agents: &BTreeMap<String, Vec<RequestState>>,
) -> Vec<ClaudeModelMismatch> {
    let mut mismatches = Vec::new();
    let run_dir = state_root.join("runs").join(run_name);
    let trace_dir = run_dir.join("trace");
    for (agent, reqs) in agents {
        if definition["agents"][agent]["cli"].as_str() != Some("claude") {
            continue;
        }
        let default_req = definition["agents"][agent]["model"]
            .as_str()
            .unwrap_or("")
            .to_owned();
        let strict = crate::agent::requires_model_verification(&default_req);
        let own = trace_dir.join(agent);
        let agent_dir = if own.is_dir() { own } else { trace_dir.clone() };
        for (i, state) in reqs.iter().enumerate() {
            if *state == RequestState::Running {
                continue; // no final modelUsage yet
            }
            let n = i + 1;
            let exit_path = agent_dir.join(format!("{agent}-{n}.exit.json"));
            let mut parsed_exit = None;
            if let Ok(mut f) = open_regular_nofollow(&exit_path) {
                let mut bytes = Vec::new();
                if f.read_to_end(&mut bytes).is_ok() {
                    if let Ok(v) = serde_json::from_slice::<Value>(&bytes) {
                        if v.get("model_downgraded").and_then(Value::as_bool).is_some()
                            && (!strict || v["model_downgraded"] == true || v["model_verified"].is_boolean())
                        {
                            parsed_exit = Some(v);
                        }
                    }
                }
            }
            if let Some(v) = parsed_exit {
                if v["model_downgraded"] != true && (!strict || (
                    v["model_verified"] == true && v["requested_model"] == default_req
                    && v["mismatched_models"].as_array().is_some_and(Vec::is_empty)
                    && v["served_models"].as_array().is_some_and(|models| !models.is_empty()
                        && models.iter().all(|m| m.as_str().is_some_and(|id|
                            crate::agent::claude_model_matches_requested(&default_req, id))))
                )) {
                    continue;
                }
                let str_vec = |key: &str| -> Vec<String> {
                    v[key]
                        .as_array()
                        .map(|arr| {
                            arr.iter()
                                .filter_map(Value::as_str)
                                .map(str::to_owned)
                                .collect()
                        })
                        .unwrap_or_default()
                };
                let requested_model = default_req.clone();
                mismatches.push(ClaudeModelMismatch {
                    agent: agent.clone(),
                    request_index: n,
                    requested_model,
                    served_models: str_vec("served_models"),
                    mismatched_models: str_vec("mismatched_models"),
                });
            } else {
                let conv_path = run_dir
                    .join("conversations")
                    .join(agent)
                    .join(format!("{n}.jsonl"));
                let mut text = String::new();
                if open_regular_nofollow(&conv_path).and_then(|mut f| f.read_to_string(&mut text)).is_err() {
                    text.clear();
                }
                let report = crate::agent::check_claude_served_models(&default_req, &text);
                if report.downgraded || (strict && !report.verified) {
                    mismatches.push(ClaudeModelMismatch {
                        agent: agent.clone(),
                        request_index: n,
                        requested_model: report.requested_model,
                        served_models: report.observed_models.into_iter().collect(),
                        mismatched_models: report.mismatched_models.into_iter().collect(),
                    });
                }
            }
        }
    }
    mismatches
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
    for (idx, (kind, spec)) in plan.node_kinds.iter().zip(plan.specs.iter()).enumerate() {
        let cid = &plan.computer_ids[idx];
        let (vm_mb, cli_mb, label) = match kind {
            NodeKind::Computer => {
                let def = &plan.definitions[idx];
                (
                    vm_memory_budget_mb(def),
                    agent_cli_memory_budget_mb(def),
                    "computer",
                )
            }
            NodeKind::Board(board_spec) => {
                let vm = board_spec
                    .member_definitions
                    .values()
                    .map(vm_memory_budget_mb)
                    .fold(0u64, u64::saturating_add);
                let cli = board_spec
                    .member_definitions
                    .values()
                    .map(agent_cli_memory_budget_mb)
                    .fold(0u64, u64::saturating_add);
                (vm, cli, "board")
            }
        };
        if vm_mb > lab_slice_max_mb {
            return Err(config_error(format!(
                "{label} {cid} needs {vm_mb} MiB VM memory, exceeding lab.slice MemoryMax ({lab_slice_max_mb} MiB)"
            )));
        }
        if cli_mb > agents_slice_max_mb {
            return Err(config_error(format!(
                "{label} {cid} needs {cli_mb} MiB agent CLI memory, exceeding agents.slice MemoryMax ({agents_slice_max_mb} MiB)"
            )));
        }
        if spec.demands.vm_ram > capacity.vm_ram
            || spec.demands.claude > capacity.claude
            || spec.demands.codex > capacity.codex
            || spec.demands.agy > capacity.agy
            || spec.demands.inkling > capacity.inkling
        {
            return Err(config_error(format!(
                "{label} {cid} pool demands exceed configured plan capacity"
            )));
        }
        if spec.max_cost_micros > budget_cap {
            return Err(config_error(format!(
                "{label} {cid} max_cost_micros ({}) exceeds budget_cap ({budget_cap})",
                spec.max_cost_micros
            )));
        }
    }
    Ok(())
}

fn board_agent_pools(board_spec: &BoardPlanSpec) -> BTreeSet<Pool> {
    let mut pools = BTreeSet::new();
    for def in board_spec.member_definitions.values() {
        pools.extend(agent_pools_for(def));
    }
    pools
}

fn detect_board_rate_limited_pools(
    state_root: &Path,
    member_runs: &BTreeMap<String, ComputerRun>,
) -> BTreeSet<Pool> {
    let mut limited = BTreeSet::new();
    for c in member_runs.values() {
        limited.extend(detect_rate_limited_pools(state_root, &c.run, c));
    }
    limited
}

fn estimate_board_attempt_cost_micros(
    state_root: &Path,
    member_runs: &BTreeMap<String, ComputerRun>,
    spec: &NodeSpec,
    cost_model: &CostModel,
    closed_normal: bool,
) -> u64 {
    let zero_spec = NodeSpec {
        parent: None,
        demands: PoolCounts::zero(),
        max_cost_micros: 0,
    };
    let mut total = 0u64;
    for c in member_runs.values() {
        total = total.saturating_add(estimate_attempt_cost_micros(
            state_root,
            &c.run,
            c,
            &zero_spec,
            cost_model,
        ));
    }
    if total == 0 && closed_normal {
        total = spec.max_cost_micros;
    }
    total
}

fn compute_board_artifact_hash(
    board_root_hex: &str,
    member_seals: &BTreeMap<String, String>,
) -> String {
    let mut parts: Vec<&[u8]> = Vec::with_capacity(1 + member_seals.len());
    parts.push(board_root_hex.as_bytes());
    for seal_hex in member_seals.values() {
        parts.push(seal_hex.as_bytes());
    }
    encode_hex(&sha256_length_prefixed(&parts))
}

/// Probes `board-op inspect` ONLY when `board.wal` exists and is non-empty (lstat-only check on
/// root). Returns `Ok(None)` if `board.wal` is missing, empty, or contains only an incomplete
/// seq-0 fragment (interrupted `open`), so root never reads or parses WAL bytes in-process.
pub(crate) fn try_inspect_board_if_opened(board_dir: &Path) -> io::Result<Option<Value>> {
    let wal_path = board_dir.join("board.wal");
    match fs::symlink_metadata(&wal_path) {
        Ok(meta) if meta.is_file() && meta.len() > 0 => {}
        Ok(meta) if meta.is_file() => return Ok(None),
        Ok(_) => {
            return Err(io_error(format!(
                "board WAL path is not a regular file: {}",
                wal_path.display()
            )));
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    }
    let dir_str = path_to_str(board_dir)?;
    match exec_board_op(&["inspect", dir_str], None) {
        Ok(v) => Ok(Some(v)),
        Err(e) if e.kind() == io::ErrorKind::InvalidData && e.to_string().contains("no complete records (missing Open)") => Ok(None),
        Err(e) => Err(e),
    }
}

/// Caller holds the stable group lock. Repair only the empty pre-Open case:
/// never chown an existing WAL, object tree, or symlink.
fn create_board_dir(board_dir: &Path) -> io::Result<()> {
    let parent = board_dir.parent().ok_or_else(|| io_error("board dir missing parent"))?;
    fs::create_dir_all(parent)?;
    match fs::DirBuilder::new().mode(0o700).create(board_dir) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            if !board_dir.symlink_metadata()?.is_dir() {
                return Err(invalid_data_error("board path is not a real directory"));
            }
            if fs::read_dir(board_dir)?.next().transpose()?.is_some() {
                return Ok(());
            }
        }
        Err(e) => return Err(e),
    }
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(board_dir, fs::Permissions::from_mode(0o700))?;
    #[cfg(target_os = "linux")]
    if unsafe { libc::geteuid() } == 0 {
        std::os::unix::fs::chown(board_dir, Some(lab::lookup_uid("boards")?), Some(lab::lookup_gid("boards")?))?;
    }
    fsync_dir(board_dir)?;
    fsync_dir(parent)
}

pub(crate) fn owned_member_runs(
    runs_dir: &Path,
    runs: &BTreeMap<String, String>,
    expected: &PlanOwner,
) -> io::Result<bool> {
    for run in runs.values() {
        if PlanOwner::read(&runs_dir.join(run))?.as_ref() != Some(expected) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Attempts are plan-local. Neither an equal group nor an equal attempt confers authority.
fn owns_live_board(
    bound: Option<&str>, spec: &BoardPlanSpec, insp: &Value,
    runs: &BTreeMap<String, String>, owner: &PlanOwner,
) -> io::Result<bool> {
    Ok(bound == Some(&spec.group16)
        && insp["attempt"].as_u64() == Some(owner.attempt)
        && owned_member_runs(&Path::new(LAB_STATE_ROOT).join("runs"), runs, owner)?)
}

fn exits_to_json(exits: &[AgentExitObs]) -> String {
    let list: Vec<Value> = exits
        .iter()
        .map(|e| {
            let mut m = serde_json::Map::new();
            m.insert("agent".into(), Value::String(e.agent.clone()));
            m.insert("status".into(), Value::String(e.status.as_str().into()));
            if let Some(ev) = &e.evidence {
                m.insert("evidence".into(), Value::String(ev.clone()));
            }
            Value::Object(m)
        })
        .collect();
    Value::Array(list).to_string()
}

fn build_member_turn_exits(
    agents: &[AgentSlotConfig],
    turn: u64,
    issued_mask: u32,
    run: Option<&ComputerRun>,
) -> Vec<AgentExitObs> {
    let mut exits = Vec::new();
    let mismatches = run.map(ComputerRun::model_mismatches).unwrap_or_default();
    let req_idx = (turn as usize).saturating_sub(1);
    for (a_idx, a_cfg) in agents.iter().enumerate() {
        if a_cfg.max_requests < turn {
            continue;
        }
        let was_issued = a_idx < 32 && ((issued_mask >> (a_idx as u32)) & 1) != 0;
        if !was_issued {
            exits.push(AgentExitObs {
                agent: a_cfg.name.clone(),
                status: AgentExitStatus::NotIssued,
                evidence: None,
            });
            continue;
        }
        let state = run
            .and_then(|r| r.agents.get(&a_cfg.name))
            .and_then(|reqs| reqs.get(req_idx));
        match state {
            Some(RequestState::Finished) if mismatches.iter().any(|mm| {
                mm.agent == a_cfg.name && mm.request_index == req_idx + 1
                    && crate::agent::requires_model_verification(&mm.requested_model)
            }) => exits.push(AgentExitObs {
                agent: a_cfg.name.clone(),
                status: AgentExitStatus::Failed,
                evidence: Some("claude_model_unverified".into()),
            }),
            Some(RequestState::Finished) => exits.push(AgentExitObs {
                agent: a_cfg.name.clone(),
                status: AgentExitStatus::Ok,
                evidence: Some(format!("{}-{turn}.exit:0", a_cfg.name)),
            }),
            Some(RequestState::Failed(code)) => exits.push(AgentExitObs {
                agent: a_cfg.name.clone(),
                status: AgentExitStatus::Failed,
                evidence: Some(format!("{}-{turn}.exit:{code}", a_cfg.name)),
            }),
            Some(RequestState::Running) | Some(RequestState::Unknown) | None => {
                exits.push(AgentExitObs {
                    agent: a_cfg.name.clone(),
                    status: AgentExitStatus::Unknown,
                    evidence: None,
                });
            }
        }
    }
    exits
}

pub(crate) fn extract_bound_member_runs(
    insp: &Value,
    board_spec: &BoardPlanSpec,
) -> io::Result<BTreeMap<String, String>> {
    let members = insp["members"]
        .as_object()
        .ok_or_else(|| io_error("board inspect missing members map"))?;
    let expected = BoardWalEvent::Open {
        trust: TrustDomain::KvmComputer,
        attempt: 1, // only comparing the config
        config: board_spec.open_config.clone(),
        bindings: BoardBindings::default(),
    }.to_value();
    if insp["group"] != encode_hex(&board_spec.group)
        || insp["config"] != expected["config"] || members.len() != board_spec.open_config.members.len()
        || board_spec.human.as_ref().is_some_and(|h| {
            let client = &insp["members"][h];
            client["host"] != true || (insp["closed"] == true && client["pending"] != false)
        })
    {
        return Err(invalid_data_error("board Open does not match plan"));
    }
    let mut out = BTreeMap::new();
    for m_name in board_spec.members.keys() {
        let run = members
            .get(m_name)
            .and_then(|mv| mv["run"].as_str())
            .filter(|r| is_valid_run_name(r))
            .ok_or_else(|| io_error(format!("board inspect missing run binding for '{m_name}'")))?;
        out.insert(m_name.clone(), run.to_owned());
    }
    if out.values().collect::<BTreeSet<_>>().len() != out.len() {
        return Err(invalid_data_error("duplicate member run"));
    }
    Ok(out)
}

/// Settles any remaining active turns (`active_turn > 0`) on a board whose member VMs +
/// `board-port@` daemons have ALREADY been stopped. Returns the fresh post-settle `inspect` JSON.
fn settle_remaining_active_turns(
    board_dir: &Path,
    attempt: u64,
    group_hex: &str,
    board_spec: &BoardPlanSpec,
    member_runs: &BTreeMap<String, String>,
) -> io::Result<Value> {
    let dir_str = path_to_str(board_dir)?;
    let attempt_s = attempt.to_string();
    let mut insp = exec_board_op(&["inspect", dir_str], None)?;
    if insp["closed"] == Value::Bool(true) {
        return Ok(insp);
    }
    let no_active = BTreeSet::new();
    let mut settled_any = false;
    if let Some(h) = board_spec.human.as_ref().filter(|h| {
        let client = &insp["members"][*h];
        client["active_turn"] != 0 || client["pending"] == true
    }) {
        exec_board_op(&["human", dir_str, &attempt_s, group_hex, h, "settle"], None)?;
        settled_any = true;
    }
    for m_cfg in board_spec.vm_members() {
        let mv = &insp["members"][&m_cfg.name];
        let active_turn = mv["active_turn"].as_u64().unwrap_or(0);
        if active_turn == 0 {
            continue;
        }
        let issued_mask = mv["issued_mask"].as_u64().unwrap_or(0) as u32;
        let run_opt = member_runs
            .get(&m_cfg.name)
            .and_then(|r| computer::inspect_run_with_units(r, &no_active).ok());
        let exits = build_member_turn_exits(
            &m_cfg.agents,
            active_turn,
            issued_mask,
            run_opt.as_ref(),
        );
        let exits_json = exits_to_json(&exits);
        let turn_s = active_turn.to_string();
        exec_board_op(
            &["finish", dir_str, &attempt_s, group_hex, &m_cfg.name, &turn_s],
            Some(exits_json.as_bytes()),
        )?;
        settled_any = true;
    }
    if settled_any {
        insp = exec_board_op(&["inspect", dir_str], None)?;
    }
    Ok(insp)
}

/// Called by `lab cancel <plan>` after `plan@<plan>` and all active member VMs owned by `plan`
/// have been stopped: settles any remaining active turns and commits `Close(Cancelled)` on every
/// active board owned by `plan`.
pub(crate) fn cancel_active_plan_boards(plan_id: &str) -> io::Result<()> {
    let state_root = Path::new(LAB_STATE_ROOT);
    let plans_dir = state_root.join("plans");
    let plan_path = plans_dir.join(format!("{plan_id}.json"));
    let wal_path = plans_dir.join(format!("{plan_id}.wal"));
    if !wal_path.exists() {
        return Ok(());
    }
    let raw_plan = fs::read(&plan_path)?;
    let plan_val: Value = serde_json::from_slice(&raw_plan)?;
    let plan = PlanIndex::from_plan_value(&plan_val, &CostModel::default())?;
    if !plan
        .node_kinds
        .iter()
        .any(|k| matches!(k, NodeKind::Board(_)))
    {
        return Ok(());
    }
    let store = FileWalStore::try_open_nonblocking(&wal_path)?;
    let Some(existing) = PlanWal::inspect_existing_locked(&store, &plan)? else {
        return Ok(());
    };
    let boards_dir = state_root.join("boards");
    for (node, meta) in existing.active_meta {
        let NodeKind::Board(board_spec) = &plan.node_kinds[node] else {
            continue;
        };
        if meta.run_name.as_deref() != Some(board_spec.group16.as_str()) {
            continue;
        }
        let _group = computer::board_lifecycle_lock(&board_spec.group16)?;
        let board_dir = boards_dir.join(&board_spec.group16);
        let Some(insp) = try_inspect_board_if_opened(&board_dir)? else {
            continue;
        };
        let dir_str = path_to_str(&board_dir)?;
        let expected_group_hex = encode_hex(&board_spec.group);
        if insp["closed"] == Value::Bool(true) {
            continue;
        }
        if insp["group"].as_str() != Some(expected_group_hex.as_str())
            || insp["attempt"].as_u64() != Some(meta.attempt)
        {
            continue;
        }
        let member_runs = extract_bound_member_runs(&insp, board_spec)?;
        let owner = PlanOwner { plan_id: plan_id.into(), node, attempt: meta.attempt };
        if !owns_live_board(meta.run_name.as_deref(), board_spec, &insp, &member_runs, &owner)? {
            continue;
        }
        sync_board(dir_str, &insp)?;
        // Defense in depth: ensure every bound member run is stopped before Finish/Close.
        // Note: any torn tail on our live board is automatically quarantined & repaired by the
        // `boards:boards` `board-op finish` / `board-op close` calls below (never by root).
        for run_name in member_runs.values() {
            if lab::has_runtime_dir(run_name) {
                lab::stop_run(run_name, Some(plan_id))?;
            }
        }
        let _ = settle_remaining_active_turns(
            &board_dir,
            meta.attempt,
            &expected_group_hex,
            board_spec,
            &member_runs,
        )?;
        let attempt_s = meta.attempt.to_string();
        exec_board_op(
            &["close", dir_str, &attempt_s, &expected_group_hex, "cancelled"],
            None,
        )?;
    }
    Ok(())
}

/// Production Linux/systemd host adapter for `lab_engine::engine::Engine`.
pub struct SystemdHost {
    plan: PlanIndex,
    cost_model: CostModel,
    known_attempts: BTreeMap<usize, (u64, u64)>,
    known_bound_runs: BTreeMap<usize, String>,
    last_terminal_failures: BTreeMap<(usize, u64), TerminalFailure>,
    /// By node and attempt.
    failed_asks: BTreeSet<(usize, u64, String)>,
    index: Arc<Mutex<RunIndex>>,
    reports: (mpsc::Sender<LaunchReport>, mpsc::Receiver<LaunchReport>),
    /// Received, but not yet taken by the engine.
    reported: Vec<LaunchReport>,
}

enum LaunchTarget {
    Computer(Value),
    Board(BoardPlanSpec),
}

/// One launch, with all its thread needs.
struct LaunchJob {
    owner: PlanOwner,
    target: LaunchTarget,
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
    /// Makes, starts and first asks the computer (or starts all members of a board before `Open`).
    /// A panic counts as a failed launch, so that it uses up retries: in the plan's thread it
    /// would come back each time the plan is started.
    fn carry_out(&self) -> LaunchReport {
        let mut failed_asks = Vec::new();
        let run = panic::catch_unwind(AssertUnwindSafe(|| {
            match &self.target {
                LaunchTarget::Computer(def) => self.launch(def, &mut failed_asks),
                LaunchTarget::Board(board_spec) => self.launch_board(board_spec),
            }
            .inspect_err(|_| {
                // Here it holds up nobody. If it fails, the engine tries again.
                let PlanOwner { plan_id, node, attempt } = &self.owner;
                if let Err(e) = stop_computer_of(plan_id, *node, *attempt) {
                    eprintln!("node {node} stop: {e}");
                }
            })
        }))
        .unwrap_or_else(|_| Err(io_error("the launch panicked")));
        LaunchReport { node: self.owner.node, attempt: self.owner.attempt, run, failed_asks }
    }

    fn launch(&self, definition: &Value, failed_asks: &mut Vec<String>) -> io::Result<String> {
        let run_name = computer::create_run_indexed(
            Cursor::new(definition.to_string().into_bytes()),
            &self.index,
        )?;
        match computer::start_run_indexed(&run_name, Some(&self.owner), &self.index)? {
            Started::On => {}
            Started::Over => return Ok(run_name),
            Started::NoRoom => return Err(io::Error::new(io::ErrorKind::WouldBlock, "no room")),
        }
        ensure_share_active(&run_name)?;
        for (agent, agent_def) in definition["agents"].as_object().into_iter().flatten() {
            if agent_def["requests"].as_array().is_none_or(Vec::is_empty) {
                continue;
            }
            let asked = lab::launch_agent_request_indexed(
                &run_name,
                agent,
                1,
                Some(&self.owner.plan_id),
                Some(&self.index),
                None,
            );
            if let Err(e) = asked {
                eprintln!("{run_name} ask {agent} 1: {e}");
                failed_asks.push(agent.clone());
            }
        }
        Ok(run_name)
    }

    /// Launches a `KvmLive` board node, stopping strictly BEFORE `BoardWal::Open` (so `PlanRun`
    /// commits `PlanWal::BindRun` first and drives `BoardWal` single-threaded):
    /// (a) Synchronized reuse check on `/srv/lab/boards/<group16>`:
    ///     - `Closed(Normal)` matching `group` with intact off member runs -> `Ok(group16)` without booting VMs.
    ///     - `Closed(Failure|Cancelled)` matching `group` with off member runs -> `Ok(group16)` without booting VMs.
    ///     - Foreign `LiveOpen` (or unclosed `TornTail`) or active member run -> `ResourceBusy`.
    /// (b) Fresh launch: `create_run_indexed` (side by side) -> `start_runs_batch` -> `ensure_share_active` -> `Ok(group16)`.
    fn launch_board(&self, board_spec: &BoardPlanSpec) -> io::Result<String> {
        let _group = computer::board_lifecycle_lock(&board_spec.group16)?;
        let state_root = Path::new(LAB_STATE_ROOT);
        let board_dir = state_root.join("boards").join(&board_spec.group16);
        let expected_group_hex = encode_hex(&board_spec.group);

        let existing = try_inspect_board_if_opened(&board_dir).map_err(|e| {
            if e.kind() == io::ErrorKind::InvalidData { e }
            else { io::Error::new(io::ErrorKind::ResourceBusy, e) }
        })?;
        if let Some(insp) = existing {
            let dir_str = path_to_str(&board_dir)?;
            if insp["group"].as_str() != Some(expected_group_hex.as_str()) {
                return Err(io_error(format!(
                    "board {} group digest mismatch",
                    board_spec.group16
                )));
            }
            if insp["closed"] != Value::Bool(true) {
                return Err(io::Error::new(
                    io::ErrorKind::ResourceBusy,
                    format!("board {} is live for another plan", board_spec.group16),
                ));
            }
            let member_runs = extract_bound_member_runs(&insp, board_spec)?;
            let runs_dir = state_root.join("runs");
            for (member, run_name) in &member_runs {
                if lab::has_runtime_dir(run_name) {
                    return Err(io::Error::new(
                        io::ErrorKind::ResourceBusy,
                        format!("board {} member {member} ({run_name}) is on", board_spec.group16),
                    ));
                }
                let run_dir = runs_dir.join(run_name);
                if !run_dir.is_dir() || run_dir.join("discarded").exists() {
                    return Err(io_error(format!(
                        "board {} member {member} ({run_name}) is missing or discarded",
                        board_spec.group16
                    )));
                }
            }
            sync_board(dir_str, &insp)?;
            let verified = exec_board_op(&["verify", dir_str], None)?;
            if verified["ok"] == Value::Bool(true)
                && verified["status"].as_str() == Some("closed")
                && verified["close_reason"].as_str() == Some("normal")
            {
                // Verify each member run matches its expected computer_id and has no tampered seal.
                for (member, run_name) in &member_runs {
                    let expected_cid = &board_spec.members[member];
                    let Some((actual_cid, c)) = self
                        .index
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .inspect_one(run_name, &BTreeSet::new())?
                    else {
                        return Err(io_error(format!(
                            "board {} member {member} ({run_name}) is missing or discarded",
                            board_spec.group16
                        )));
                    };
                    if &actual_cid != expected_cid {
                        return Err(io_error(format!(
                            "board {} member {member} ({run_name}) computer_id mismatch",
                            board_spec.group16
                        )));
                    }
                    if !c.complete_for_board(&insp["members"][member]) || !c.models_verified() {
                        return Err(invalid_data_error(format!("incomplete board evidence for {member}")));
                    }
                    let _ = evidence::is_as_sealed(&runs_dir.join(run_name))?;
                }
            }
            return Ok(board_spec.group16.clone());
        }

        // Fresh launch: create all M member runs side-by-side.
        let members_vec: Vec<(&String, &Value)> = board_spec.member_definitions.iter().collect();
        let created_results: Vec<io::Result<(String, String)>> =
            side_by_side(&members_vec, |&(member, def)| {
                let run_name = computer::create_run_indexed(
                    Cursor::new(def.to_string().into_bytes()),
                    &self.index,
                )?;
                Ok((member.clone(), run_name))
            });
        let mut member_runs: Vec<(String, String)> = Vec::with_capacity(created_results.len());
        for res in created_results {
            member_runs.push(res?);
        }

        let port_specs: Vec<BoardPortSpec> = member_runs
            .iter()
            .map(|(member, _)| BoardPortSpec {
                group16: board_spec.group16.clone(),
                group_hex: expected_group_hex.clone(),
                member: member.clone(),
                attempt: self.owner.attempt,
                mode: "live".to_owned(),
            })
            .collect();
        let batch_args: Vec<(&str, Option<&BoardPortSpec>)> = member_runs
            .iter()
            .zip(port_specs.iter())
            .map(|((_, run), spec)| (run.as_str(), Some(spec)))
            .collect();

        match computer::start_runs_batch(&batch_args, Some(&self.owner), Some(&self.index))? {
            Started::On => {}
            Started::NoRoom => return Err(io::Error::new(io::ErrorKind::WouldBlock, "no room")),
            Started::Over => {
                return Err(io_error(format!(
                    "board {} member run was already used without a board WAL",
                    board_spec.group16
                )));
            }
        }

        let share_results: Vec<io::Result<()>> =
            side_by_side(&member_runs, |(_, run_name)| ensure_share_active(run_name));
        for res in share_results {
            res?;
        }

        Ok(board_spec.group16.clone())
    }
}

/// Turns off the computer that a plan has on for a node, if there is one.
fn stop_computer_of(plan_id: &str, node: usize, attempt: u64) -> io::Result<()> {
    for on in computers_on(Path::new(LAB_RUNTIME_ROOT), Path::new(LAB_STATE_ROOT), plan_id)? {
        if on.node == node && on.attempt == attempt {
            lab::stop_run(&on.run_name, Some(plan_id))?;
        }
    }
    Ok(())
}

impl SystemdHost {
    pub fn for_plan(
        plan: PlanIndex,
        known_attempts: BTreeMap<usize, (u64, u64)>,
        known_bound_runs: BTreeMap<usize, String>,
    ) -> Self {
        Self {
            plan,
            cost_model: CostModel::default(),
            known_attempts,
            known_bound_runs,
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

    /// Inspects only the named active runs (`(run_name, expected_computer_id)`) using a caller-supplied
    /// `active_units` snapshot, never scanning historical runs in `runs/`.
    pub fn inspect_runs_with_units(
        &self,
        targets: &[(&str, &str)],
        active_units: &BTreeSet<String>,
    ) -> io::Result<BTreeMap<String, ComputerRun>> {
        let mut index = self.index.lock().unwrap_or_else(PoisonError::into_inner);
        let mut found = BTreeMap::new();
        for &(run_name, expected_cid) in targets {
            if let Some((cid, c)) = index.inspect_one(run_name, active_units)? {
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
        let mut ours = computers_on(Path::new(LAB_RUNTIME_ROOT), Path::new(LAB_STATE_ROOT), plan_id)?;
        // Board starts resume only after the binding and all owners have been checked.
        ours.retain(|on| matches!(self.plan.node_kinds.get(on.node), Some(NodeKind::Computer))
            && self.known_attempts.get(&on.node).is_some_and(|&(a, _)| a == on.attempt));
        side_by_side(&ours, |on| {
            let run = &on.run_name;
            let ready = lab::is_systemd_unit_active(&format!("computer@{run}")).and_then(|is_on| {
                if is_on {
                    ensure_share_active(run)
                } else {
                    Ok(())
                }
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

    fn probe_board_node(
        &mut self,
        plan_id: &str,
        node: usize,
        board_spec: &BoardPlanSpec,
        runs: &BTreeMap<String, ComputerRun>,
        snap: &mut HostSnapshot,
    ) -> io::Result<()> {
        let Some(&(attempt, worker_epoch)) = self.known_attempts.get(&node) else {
            return Ok(());
        };
        let state_root = Path::new(LAB_STATE_ROOT);
        let board_dir = state_root.join("boards").join(&board_spec.group16);
        let expected_group_hex = encode_hex(&board_spec.group);

        let _group = computer::board_lifecycle_lock(&board_spec.group16)?;
        let bound = self.known_bound_runs.get(&node).map(String::as_str);
        let owner = PlanOwner { plan_id: plan_id.into(), node, attempt };
        let inspected = match try_inspect_board_if_opened(&board_dir) {
            Ok(value) => value,
            Err(e) if e.kind() == io::ErrorKind::InvalidData => {
                eprintln!("board {} inspect: {e}", board_spec.group16);
                self.last_terminal_failures.insert((node, attempt), TerminalFailure {
                    reason: "board_corrupt".into(), cost_micros: 0,
                });
                return Ok(());
            }
            Err(e) => return Err(e), // retry startup, not a terminal WAL verdict
        };
        if let Some(insp) = inspected {
            if insp["group"] != expected_group_hex {
                self.last_terminal_failures.insert((node, attempt), TerminalFailure {
                    reason: "board_group_mismatch".into(), cost_micros: 0,
                });
                return Ok(());
            }
            let members = match extract_bound_member_runs(&insp, board_spec) {
                Ok(names) => names,
                Err(e) => {
                    self.last_terminal_failures.insert((node, attempt), TerminalFailure {
                        reason: e.to_string(), cost_micros: 0,
                    });
                    return Ok(());
                }
            };
            if bound != Some(&board_spec.group16) || (insp["closed"] != true
                && !owns_live_board(bound, board_spec, &insp, &members, &owner)?)
            {
                snap.taken.insert((node, attempt));
                return Ok(());
            }
            // Re-enter the normal driver even for Close. It syncs, checks evidence,
            // seals and publishes under one lifecycle lock, never in separate passes.
            snap.live_units.push(LiveUnit {
                node, attempt, worker_epoch, run_name: board_spec.group16.clone(),
            });
            return Ok(());
        }

        // Pre-Open recovery: check whether any member is owned by another plan, or whether
        // BindRun already committed and ALL M member VMs are active for us.
        let mut all_active_for_us =
            self.known_bound_runs.get(&node).map(String::as_str) == Some(board_spec.group16.as_str());
        for cid in board_spec.members.values() {
            let Some(c) = runs.get(cid) else {
                all_active_for_us = false;
                continue;
            };
            let has_rt = lab::has_runtime_dir(&c.run);
            if has_rt && PlanOwner::read(&state_root.join("runs").join(&c.run))?.as_ref() != Some(&owner) {
                snap.taken.insert((node, attempt));
                return Ok(());
            }
            if !c.active || !has_rt {
                all_active_for_us = false;
            }
        }
        if all_active_for_us {
            snap.live_units.push(LiveUnit {
                node,
                attempt,
                worker_epoch,
                run_name: board_spec.group16.clone(),
            });
        } else {
            snap.pre_open.insert((node, attempt));
        }
        // Partial pre-Open (or pre-BindRun) is intentionally omitted from `snap.live_units` so
        // `reconcile_on_startup` stops any surviving member VMs via `stop_computer_of` and reaps cleanly.
        Ok(())
    }
}

impl HostAdapter for SystemdHost {
    fn probe_state(&mut self, plan_id: &str) -> io::Result<HostSnapshot> {
        let mut snap = HostSnapshot::default();
        self.last_terminal_failures.clear();
        let runs = self.list_runs()?;

        for node in 0..self.plan.computer_ids.len() {
            if let NodeKind::Board(board_spec) = &self.plan.node_kinds[node] {
                let board_spec = board_spec.clone();
                self.probe_board_node(plan_id, node, &board_spec, &runs, &mut snap)?;
                continue;
            }
            let cid = &self.plan.computer_ids[node];
            let Some(c) = runs.get(cid) else { continue };
            let Some(&(attempt, worker_epoch)) = self.known_attempts.get(&node) else {
                continue;
            };
            if lab::has_runtime_dir(&c.run) && !is_on_for(&c.run, plan_id)? {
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
                Path::new(LAB_STATE_ROOT),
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
            let sealed = match seal(&c.run) {
                Err(e) if e.kind() == io::ErrorKind::ResourceBusy => {
                    snap.taken.insert((node, attempt));
                    continue;
                }
                sealed => sealed?,
            };
            let mut model_ok = true;
            for mm in c.model_mismatches() {
                model_ok &= !crate::agent::requires_model_verification(&mm.requested_model);
                eprintln!(
                    "{} {}-{} claude served model mismatched or unverified: requested={} served={:?} mismatched={:?}",
                    c.run, mm.agent, mm.request_index, mm.requested_model, mm.served_models, mm.mismatched_models
                );
            }
            let reason = if !model_ok { "claude_model_unverified" } else if sealed.is_none() { "evidence_changed" } else { "agent_failed_or_unknown" };
            if let (true, Some(artifact_hash)) = (model_ok && c.is_complete(), sealed) {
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
        let target = match &self.plan.node_kinds[node] {
            NodeKind::Computer => LaunchTarget::Computer(launch.definition.clone()),
            NodeKind::Board(board_spec) => LaunchTarget::Board(board_spec.clone()),
        };
        let job = LaunchJob {
            owner: PlanOwner { plan_id: launch.plan_id.to_owned(), node, attempt },
            target,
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

    fn stop_attempt(&mut self, plan_id: &str, node: usize, attempt: u64) -> io::Result<()> {
        stop_computer_of(plan_id, node, attempt)
    }
}

/// The hash of a computer's evidence, or `None` if it isn't what it was when it was sealed. If someone
/// has turned the computer on again, that is an error of kind `ResourceBusy`.
fn seal(run_name: &str) -> io::Result<Option<String>> {
    let state_root = Path::new(LAB_STATE_ROOT);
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
fn is_on_for(run_name: &str, plan_id: &str) -> io::Result<bool> {
    let owner = PlanOwner::read(&Path::new(LAB_STATE_ROOT).join("runs").join(run_name))?;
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
    let mut run = PlanRun::open(plan_path)?;
    run.carry_out()?;
    mark_plan_ended(plan_path)?;
    let (computers, finished) = run.count_finished();
    println!("{}", json!({"computers": computers, "finished": finished}));
    Ok(())
}

#[derive(Default)]
struct BoardDriveState {
    last_inspect: Option<Value>,
    member_runs: BTreeMap<String, String>,
    draining_failure: bool,
}

impl BoardDriveState {
    fn unchanged(&self, wal: &Path) -> io::Result<bool> {
        let Some(snapshot) = &self.last_inspect else { return Ok(false) };
        // Never tag an old snapshot with a new stat taken after LOCK_SH was released.
        let stamp = &snapshot["wal_stamp"];
        Ok(*stamp == json!(wal_stamp(&wal.symlink_metadata()?)))
    }
}

/// A plan being carried out: the engine that decides, and what this process learned on the way.
struct PlanRun {
    engine: HostEngine,
    plan_id: String,
    cost_model: CostModel,
    /// Agents that could not be asked, by node and attempt. They are not asked again in that attempt.
    unaskable: BTreeSet<(usize, u64, String)>,
    /// Single-threaded per-attempt `KvmLive` board driver state (stat-gated WAL polling + drain).
    board_states: BTreeMap<(usize, u64), BoardDriveState>,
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
    fn open(plan_path: &str) -> io::Result<Self> {
        let raw_plan = fs::read(plan_path)?;
        let plan_val: Value = serde_json::from_slice(&raw_plan)
            .map_err(|e| config_error(format!("invalid plan JSON {plan_path}: {e}")))?;
        let cost_model = CostModel::default();
        let plan = PlanIndex::from_plan_value(&plan_val, &cost_model)
            .map_err(|e| config_error(format!("invalid plan {plan_path}: {e}")))?;
        let plan_id = plan.plan_id.clone();

        let state_root = Path::new(LAB_STATE_ROOT);
        let plans_dir = state_root.join("plans");
        fs::create_dir_all(&plans_dir)?;

        // The WAL keeps these for good, so they are never guessed.
        let lab_slice_max_mb = computer::slice_memory_max_mb("lab.slice")?;
        let agents_slice_max_mb = computer::slice_memory_max_mb("agents.slice")?;
        let mut capacity = plan_capacity(&plan, lab_slice_max_mb, agents_slice_max_mb);
        let mut budget_cap = plan_budget_cap(&plan, &plan_val);

        // Lock WAL FIRST (non-blocking exclusive flock), then inspect existing header/active state
        // strictly under the acquired lock.
        let store = FileWalStore::try_open_nonblocking(&plans_dir.join(format!("{plan_id}.wal")))?;
        let mut known_attempts: BTreeMap<usize, (u64, u64)> = BTreeMap::new();
        let mut known_bound_runs: BTreeMap<usize, String> = BTreeMap::new();
        if let Some(existing) = PlanWal::inspect_existing_locked(&store, &plan)? {
            capacity = existing.capacity;
            budget_cap = existing.budget_cap;
            for (node, meta) in existing.active_meta {
                known_attempts.insert(node, (meta.attempt, meta.worker_epoch));
                if let Some(rn) = meta.run_name {
                    known_bound_runs.insert(node, rn);
                }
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
        let host = SystemdHost::for_plan(plan.clone(), known_attempts, known_bound_runs);
        host.take_up_starts(&plan_id)?;
        Ok(Self {
            engine: Engine::open(plan, store, host, metrics, cfg, unix_timestamp_ms())?,
            plan_id,
            cost_model,
            unaskable: BTreeSet::new(),
            board_states: BTreeMap::new(),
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
        let active_units = computer::list_active_systemd_units()?;
        let mut solo_attempts = Vec::new();
        let mut board_attempts = Vec::new();
        for at in active {
            match &self.engine.plan().node_kinds[at.node] {
                NodeKind::Computer => solo_attempts.push(at),
                NodeKind::Board(spec) => board_attempts.push((at, spec.clone())),
            }
        }

        let mut any_settled = false;

        if !solo_attempts.is_empty() {
            let targets: Vec<(&str, &str)> = solo_attempts
                .iter()
                .map(|at| (at.run_name.as_str(), at.computer_id.as_str()))
                .collect();
            let runs = self
                .engine
                .host()
                .inspect_runs_with_units(&targets, &active_units)?;
            let mut ended = Vec::new();
            for at in &solo_attempts {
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
                if lab::has_runtime_dir(&run.run) && !is_on_for(&run.run, &self.plan_id)? {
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
                    continue;
                }
                ended.push(EndedAttempt { at, run });
            }
            any_settled |= self.settle(&ended)?;
        }

        for (at, board_spec) in &board_attempts {
            if self.poll_board_attempt(at, board_spec, &active_units)? {
                self.board_states.remove(&(at.node, at.attempt));
                any_settled = true;
            }
        }

        Ok(any_settled)
    }

    /// Drives one active `KvmLive` board attempt single-threaded from `Open` -> `grant-opening` ->
    /// `issue`-before-launch -> `finish` -> `grant` -> unified stop-before-`Close` teardown ->
    /// `evidence::seal` -> `board-op verify` -> `PlanWal::Publish`.
    /// Gates `board-op inspect` on `board.wal` `stat (len, mtime)` change or agent exit/VM death
    /// so idle ticks spawn zero subprocesses.
    fn poll_board_attempt(
        &mut self,
        at: &ActiveAttempt,
        board_spec: &BoardPlanSpec,
        initial_active_units: &BTreeSet<String>,
    ) -> io::Result<bool> {
        let state_root = Path::new(LAB_STATE_ROOT);
        let board_dir = state_root.join("boards").join(&board_spec.group16);
        let _group = computer::board_lifecycle_lock(&board_spec.group16)?;
        let owner = PlanOwner { plan_id: self.plan_id.clone(), node: at.node, attempt: at.attempt };
        if at.run_name != board_spec.group16 {
            return Err(invalid_data_error("BindRun does not match board"));
        }
        let wal_path = board_dir.join("board.wal");
        let dir_str = path_to_str(&board_dir)?.to_owned();
        let group_hex = encode_hex(&board_spec.group);
        let attempt_s = at.attempt.to_string();

        // Phase 1: If `board.wal` has not yet committed `Open`, create the board dir, open, and
        // grant the opening batch right here on the main PlanRun thread (after BindRun).
        let needs_open = match fs::symlink_metadata(&wal_path) {
            Ok(meta) if meta.is_file() && meta.len() > 0 => {
                // Only probe inspect on first sight (when state has no cached inspect yet).
                if self
                    .board_states
                    .get(&(at.node, at.attempt))
                    .is_none_or(|s| s.last_inspect.is_none())
                {
                    try_inspect_board_if_opened(&board_dir)?.is_none()
                } else {
                    false
                }
            }
            Ok(meta) if meta.is_file() => true,
            Ok(_) => {
                return Err(io_error(format!(
                    "board WAL path is not a regular file: {}",
                    wal_path.display()
                )));
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => true,
            Err(e) => return Err(e),
        };
        if needs_open {
            let resolved_runs = {
                let mut map = BTreeMap::new();
                let mut missing = false;
                let mut idx = self
                    .engine
                    .host()
                    .index
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                for (member, cid) in &board_spec.members {
                    match idx.find(cid, None)? {
                        Some(run_name) => {
                            map.insert(member.clone(), run_name);
                        }
                        None => {
                            missing = true;
                            break;
                        }
                    }
                }
                if missing { None } else { Some(map) }
            };
            let Some(resolved_runs) = resolved_runs else {
                return self.engine.on_attempt_failed(
                    at.node,
                    at.attempt,
                    at.worker_epoch,
                    0,
                    false,
                    "run_missing_or_discarded",
                    unix_timestamp_ms(),
                );
            };
            if !owned_member_runs(&state_root.join("runs"), &resolved_runs, &owner)? {
                return self.engine.on_attempt_failed(
                    at.node, at.attempt, at.worker_epoch, 0, true, BUSY, unix_timestamp_ms(),
                );
            }
            let targets: Vec<(&str, &str)> = board_spec
                .members
                .iter()
                .map(|(m, cid)| (resolved_runs[m].as_str(), cid.as_str()))
                .collect();
            let member_cruns = self
                .engine
                .host()
                .inspect_runs_with_units(&targets, initial_active_units)?;
            for run_name in resolved_runs.values() {
                let Some(c) = member_cruns.get(run_name) else {
                    return self.engine.on_attempt_failed(
                        at.node,
                        at.attempt,
                        at.worker_epoch,
                        0,
                        false,
                        "run_missing_or_discarded",
                        unix_timestamp_ms(),
                    );
                };
                if lab::has_runtime_dir(&c.run) && !is_on_for(&c.run, &self.plan_id)? {
                    return self.engine.on_attempt_failed(
                        at.node,
                        at.attempt,
                        at.worker_epoch,
                        0,
                        true,
                        BUSY,
                        unix_timestamp_ms(),
                    );
                }
                if !c.active || !lab::has_runtime_dir(run_name) {
                    stop_computer_of(&self.plan_id, at.node, at.attempt)?;
                    if resolved_runs.values().any(|r| lab::has_runtime_dir(r)) {
                        return Ok(false);
                    }
                    return self.engine.on_attempt_failed(
                        at.node,
                        at.attempt,
                        at.worker_epoch,
                        0,
                        true,
                        LAUNCH_CUT_OFF,
                        unix_timestamp_ms(),
                    );
                }
            }

            for run in resolved_runs.values() {
                ensure_board_port_socket_active(run)?;
            }
            create_board_dir(&board_dir)?;
            let bindings = BoardBindings {
                group: Some(board_spec.group),
                runs: resolved_runs.clone(),
            };
            let open_ev = BoardWalEvent::Open {
                trust: TrustDomain::KvmComputer,
                attempt: at.attempt,
                config: board_spec.open_config.clone(),
                bindings,
            }
            .to_value();
            let open_stdin = json!({
                "config": open_ev["config"],
                "bindings": open_ev["bindings"],
                "attempt": open_ev["attempt"],
            })
            .to_string();
            exec_board_op(&["open", &dir_str], Some(open_stdin.as_bytes()))?;
            exec_board_op(
                &["grant-opening", &dir_str, &attempt_s, &group_hex],
                None,
            )?;
            let st = self.board_states.entry((at.node, at.attempt)).or_default();
            st.member_runs = resolved_runs;
            st.last_inspect = None;
        }

        // Phase 2: Stat-gated `board-op inspect`.
        let st = self.board_states.entry((at.node, at.attempt)).or_default();
        let mut active_units = initial_active_units.clone();

        let inspect_member_runs = |host: &SystemdHost,
                                   member_runs: &BTreeMap<String, String>,
                                   units: &BTreeSet<String>|
         -> io::Result<BTreeMap<String, ComputerRun>> {
            let targets: Vec<(&str, &str)> = board_spec
                .members
                .iter()
                .filter_map(|(m, cid)| Some((member_runs.get(m)?.as_str(), cid.as_str())))
                .collect();
            let by_run = host.inspect_runs_with_units(&targets, units)?;
            let mut by_member = BTreeMap::new();
            for (m, run_name) in member_runs {
                if let Some(c) = by_run.get(run_name) {
                    by_member.insert(m.clone(), c.clone());
                }
            }
            Ok(by_member)
        };

        let mut member_cruns = if !st.member_runs.is_empty() {
            inspect_member_runs(self.engine.host(), &st.member_runs, &active_units)?
        } else {
            BTreeMap::new()
        };

        // Decide whether we can skip `board-op inspect` entirely on this idle tick.
        let needs_inspect = if !st.unchanged(&wal_path)?
            || st.draining_failure
            || st.member_runs.len() != board_spec.members.len()
        {
            true
        } else {
            let cached = st.last_inspect.as_ref().unwrap();
            let mut need = cached["closed"] == Value::Bool(true)
                || cached["had_failure"] == Value::Bool(true)
                || board_spec.human.as_ref().is_some_and(|h| cached["members"][h]["pending"] == true)
                || cached["ready_members"]
                    .as_array()
                    .is_some_and(|r| !r.is_empty());
            if !need {
                let mut any_active_turn = false;
                for m_cfg in board_spec.vm_members() {
                    let Some(c) = member_cruns.get(&m_cfg.name) else {
                        need = true;
                        break;
                    };
                    if !c.active
                        || (lab::has_runtime_dir(&c.run) && !is_on_for(&c.run, &self.plan_id)?)
                    {
                        need = true;
                        break;
                    }
                    let mv = &cached["members"][&m_cfg.name];
                    let active_turn = mv["active_turn"].as_u64().unwrap_or(0);
                    let granted_turn = mv["granted_turn"].as_u64().unwrap_or(0);
                    if granted_turn == 0 {
                        need = true;
                        break;
                    }
                    if active_turn > 0 {
                        any_active_turn = true;
                        let issued_mask = mv["issued_mask"].as_u64().unwrap_or(0) as u32;
                        let req_idx = (active_turn as usize).saturating_sub(1);
                        let mut any_running = false;
                        for (a_idx, a_cfg) in m_cfg.agents.iter().enumerate() {
                            if a_cfg.max_requests < active_turn {
                                continue;
                            }
                            let was_issued = a_idx < 32 && ((issued_mask >> (a_idx as u32)) & 1) != 0;
                            if !was_issued {
                                need = true;
                                break;
                            }
                            match c.agents.get(&a_cfg.name).and_then(|reqs| reqs.get(req_idx)) {
                                Some(RequestState::Running) => any_running = true,
                                _ => {}
                            }
                        }
                        if !any_running {
                            need = true;
                            break;
                        }
                    }
                }
                if !any_active_turn {
                    need = true;
                }
            }
            need
        };

        if !needs_inspect {
            return Ok(false);
        }

        let mut insp = exec_board_op(&["inspect", &dir_str], None)?;
        let recovering = st.last_inspect.is_none() && !needs_open;
        if insp["group"].as_str() != Some(group_hex.as_str()) {
            return self.engine.on_attempt_failed(
                at.node,
                at.attempt,
                at.worker_epoch,
                0,
                false,
                "board_group_mismatch",
                unix_timestamp_ms(),
            );
        }
        if insp["status"].as_str() == Some("torn_tail") {
            if insp["closed"] == Value::Bool(true) {
                return self.engine.on_attempt_failed(
                    at.node,
                    at.attempt,
                    at.worker_epoch,
                    0,
                    false,
                    "board_sealed_tail",
                    unix_timestamp_ms(),
                );
            }
            if insp["attempt"].as_u64() != Some(at.attempt) {
                return self.engine.on_attempt_failed(
                    at.node,
                    at.attempt,
                    at.worker_epoch,
                    0,
                    true,
                    BUSY,
                    unix_timestamp_ms(),
                );
            }
            // Any torn tail on our own live board is read-only folded by `board-op inspect` and
            // quarantined/repaired under `boards:boards` by the next mutating `board-op` call.
        }

        let member_runs = extract_bound_member_runs(&insp, board_spec)?;
        if insp["closed"] == Value::Bool(true) {
            sync_board(&dir_str, &insp)?;
            return self.finalize_closed_board(at, board_spec, &board_dir, &member_runs, &insp);
        }
        if !owns_live_board(Some(&at.run_name), board_spec, &insp, &member_runs, &owner)? {
            return self.engine.on_attempt_failed(
                at.node,
                at.attempt,
                at.worker_epoch,
                0,
                true,
                BUSY,
                unix_timestamp_ms(),
            );
        }

        if recovering {
            sync_board(&dir_str, &insp)?;
            for run in member_runs.values() {
                if initial_active_units.contains(&format!("computer@{run}")) {
                    ensure_board_port_socket_active(run)?;
                }
            }
        }
        let failure_marker = board_dir.join("draining-failure");
        st.draining_failure |= failure_marker.try_exists()?;

        // Recover crash between `open` and `grant-opening`.
        let opening_not_granted = board_spec.open_config.members.iter().all(|m_cfg| {
            insp["members"][&m_cfg.name]["granted_turn"]
                .as_u64()
                .unwrap_or(0)
                == 0
        });
        if opening_not_granted {
            exec_board_op(&["grant-opening", &dir_str, &attempt_s, &group_hex], None)?;
            insp = exec_board_op(&["inspect", &dir_str], None)?;
        }

        {
            let st = self.board_states.entry((at.node, at.attempt)).or_default();
            st.member_runs = member_runs.clone();
            st.last_inspect = Some(insp.clone());
        }

        member_cruns = inspect_member_runs(self.engine.host(), &member_runs, &active_units)?;

        // Phase 3: Inner progression loop (issue -> launch -> finish -> grant).
        for _step in 0..1024 {
            let mut draining_failure = self
                .board_states
                .get(&(at.node, at.attempt))
                .is_some_and(|s| s.draining_failure);
            if insp["had_failure"] == Value::Bool(true) {
                draining_failure = true;
            }
            // If `board.wal` has ALREADY cleanly converged (opening batch granted, zero active
            // turns, zero ready members, `!had_failure`), do NOT treat already-stopped VMs (e.g.,
            // after a crash between `stop_run` and `Close(Normal)`) as a VM-death failure!
            let any_active_now = board_spec.vm_members().any(|m_cfg| {
                insp["members"][&m_cfg.name]["active_turn"]
                    .as_u64()
                    .unwrap_or(0)
                    > 0
            });
            let any_ready_now = insp["ready_members"]
                .as_array()
                .is_some_and(|r| r.iter().filter_map(Value::as_str).any(|m| member_runs.contains_key(m)));
            let already_converged = !draining_failure
                && insp["had_failure"] != Value::Bool(true)
                && !any_active_now
                && !any_ready_now;
            if !already_converged {
                for (member, run_name) in &member_runs {
                    match member_cruns.get(member) {
                        None => draining_failure = true,
                        Some(c) => {
                            let has_rt = lab::has_runtime_dir(run_name);
                            if !c.active || (has_rt && !is_on_for(run_name, &self.plan_id)?) {
                                draining_failure = true;
                            }
                        }
                    }
                }
            }
            let st = self.board_states.get_mut(&(at.node, at.attempt)).unwrap();
            if draining_failure && !st.draining_failure && insp["had_failure"] != true {
                // Idle death has no agent exit to carry it. Persist before ANY final Finish.
                lab_primitives::io::write_file_atomic(&failure_marker, b"member unavailable\n")?;
            }
            st.draining_failure = draining_failure;

            let mut wal_mutated = false;
            // Host turns are independent of any attached terminal. Only this
            // driver advances them; the client never enters the VM ask loop.
            if let Some(h) = &board_spec.human {
                if insp["members"][h]["pending"] == true {
                    exec_board_op(&["human", &dir_str, &attempt_s, &group_hex, h, "refresh"], None)?;
                    wal_mutated = true;
                }
            }
            for m_cfg in board_spec.vm_members() {
                let mv = &insp["members"][&m_cfg.name];
                let active_turn = mv["active_turn"].as_u64().unwrap_or(0);
                if active_turn == 0 {
                    continue;
                }
                let mut issued_mask = mv["issued_mask"].as_u64().unwrap_or(0) as u32;
                let run_name = &member_runs[&m_cfg.name];
                let c_opt = member_cruns.get(&m_cfg.name);
                let vm_alive = c_opt.is_some_and(|c| c.active);
                let turn_s = active_turn.to_string();
                let mut waiting_for_share = false;
                let mut launched_now = false;

                // Issue-before-launch + crash recovery via `{n}-prompt.txt` (`O_CREAT|O_EXCL`).
                if !draining_failure && vm_alive {
                    let mut agents_to_launch = Vec::new();
                    for (a_idx, a_cfg) in m_cfg.agents.iter().enumerate() {
                        if a_cfg.max_requests < active_turn {
                            continue;
                        }
                        let was_issued = a_idx < 32 && ((issued_mask >> (a_idx as u32)) & 1) != 0;
                        let prompt_path = state_root
                            .join("runs")
                            .join(run_name)
                            .join("conversations")
                            .join(&a_cfg.name)
                            .join(format!("{active_turn}-prompt.txt"));
                        if !was_issued || !prompt_path.try_exists()? {
                            agents_to_launch.push((a_idx, a_cfg.name.clone(), was_issued, prompt_path));
                        }
                    }

                    if !agents_to_launch.is_empty() {
                        if let Err(e) = ensure_share_active(run_name) {
                            eprintln!("{run_name} share@{run_name} not active: {e}");
                            waiting_for_share = true;
                        } else {
                            for (a_idx, agent_name, was_issued, prompt_path) in agents_to_launch {
                                if !was_issued {
                                    if prompt_path.try_exists()? {
                                        eprintln!(
                                            "{run_name} {agent_name} turn {active_turn}: unexpected pre-existing prompt before Issue"
                                        );
                                        draining_failure = true;
                                        break;
                                    }
                                    exec_board_op(
                                        &[
                                            "issue",
                                            &dir_str,
                                            &attempt_s,
                                            &group_hex,
                                            &m_cfg.name,
                                            &turn_s,
                                            &agent_name,
                                        ],
                                        None,
                                    )?;
                                    issued_mask |= 1u32 << (a_idx as u32);
                                    wal_mutated = true;
                                }
                                if !prompt_path.try_exists()? {
                                    match lab::launch_agent_request_indexed(
                                        run_name,
                                        &agent_name,
                                        active_turn as usize,
                                        Some(&self.plan_id),
                                        Some(&self.engine.host().index),
                                        Some(active_turn),
                                    ) {
                                        Ok(()) => {
                                            launched_now = true;
                                        }
                                        Err(e) => {
                                            eprintln!(
                                                "{run_name} ask {agent_name} {active_turn} (board): {e}"
                                            );
                                            draining_failure = true;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                if draining_failure {
                    let st = self.board_states.get_mut(&(at.node, at.attempt)).unwrap();
                    if !st.draining_failure {
                        lab_primitives::io::write_file_atomic(&failure_marker, b"launch failed\n")?;
                        st.draining_failure = true;
                    }
                }

                if waiting_for_share || launched_now {
                    if launched_now {
                        wal_mutated = true;
                    }
                    continue;
                }

                // Check whether all expected agents of `(m, active_turn)` have completed.
                let req_idx = (active_turn as usize).saturating_sub(1);
                let mut any_running = false;
                let mut any_pending_launch = false;
                for (a_idx, a_cfg) in m_cfg.agents.iter().enumerate() {
                    if a_cfg.max_requests < active_turn {
                        continue;
                    }
                    let was_issued = a_idx < 32 && ((issued_mask >> (a_idx as u32)) & 1) != 0;
                    if !was_issued {
                        if !draining_failure && vm_alive {
                            any_pending_launch = true;
                        }
                        continue;
                    }
                    if c_opt
                        .and_then(|c| c.agents.get(&a_cfg.name))
                        .and_then(|reqs| reqs.get(req_idx))
                        == Some(&RequestState::Running)
                    {
                        any_running = true;
                    }
                }

                if !any_running && !any_pending_launch {
                    let exits = build_member_turn_exits(
                        &m_cfg.agents,
                        active_turn,
                        issued_mask,
                        c_opt,
                    );
                    let any_not_ok = exits.iter().any(|e| e.status != AgentExitStatus::Ok);
                    let exits_json = exits_to_json(&exits);
                    exec_board_op(
                        &[
                            "finish",
                            &dir_str,
                            &attempt_s,
                            &group_hex,
                            &m_cfg.name,
                            &turn_s,
                        ],
                        Some(exits_json.as_bytes()),
                    )?;
                    wal_mutated = true;
                    if any_not_ok {
                        draining_failure = true;
                        if let Some(st) = self.board_states.get_mut(&(at.node, at.attempt)) {
                            st.draining_failure = true;
                        }
                    }
                }
            }

            if wal_mutated {
                insp = exec_board_op(&["inspect", &dir_str], None)?;
                if let Some(st) = self.board_states.get_mut(&(at.node, at.attempt)) {
                    st.last_inspect = Some(insp.clone());
                }
                active_units = computer::list_active_systemd_units()?;
                member_cruns = inspect_member_runs(self.engine.host(), &member_runs, &active_units)?;
                continue;
            }

            // Grant ready members ONLY when healthy (zero VM deaths and `!had_failure`).
            if !draining_failure && insp["had_failure"] != Value::Bool(true) {
                let ready: Vec<String> = insp["ready_members"]
                    .as_array()
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .filter(|m| member_runs.contains_key(*m))
                            .map(str::to_owned)
                            .collect()
                    })
                    .unwrap_or_default();
                if !ready.is_empty() {
                    let all_vms_alive = member_runs
                        .keys()
                        .all(|m| member_cruns.get(m).is_some_and(|c| c.active));
                    if !all_vms_alive {
                        if let Some(st) = self.board_states.get_mut(&(at.node, at.attempt)) {
                            st.draining_failure = true;
                        }
                    } else {
                        for m in &ready {
                            exec_board_op(&["grant", &dir_str, &attempt_s, &group_hex, m], None)?;
                        }
                        insp = exec_board_op(&["inspect", &dir_str], None)?;
                        if let Some(st) = self.board_states.get_mut(&(at.node, at.attempt)) {
                            st.last_inspect = Some(insp.clone());
                        }
                        active_units = computer::list_active_systemd_units()?;
                        member_cruns =
                            inspect_member_runs(self.engine.host(), &member_runs, &active_units)?;
                        continue;
                    }
                }
            }
            break;
        }

        // Phase 4: Check whether any turns are still running / draining, or enter unified teardown.
        let draining_failure = self
            .board_states
            .get(&(at.node, at.attempt))
            .is_some_and(|s| s.draining_failure)
            || insp["had_failure"] == Value::Bool(true);
        let any_active_turn = board_spec.vm_members().any(|m_cfg| {
            insp["members"][&m_cfg.name]["active_turn"]
                .as_u64()
                .unwrap_or(0)
                > 0
        });
        if any_active_turn {
            if !draining_failure {
                return Ok(false);
            }
            let any_agent_running = member_cruns.values().any(is_any_request_running);
            if any_agent_running {
                return Ok(false);
            }
        }

        // The progress loop may yield with grants still due. A human turn
        // cannot keep the room alive or reopen it after VM convergence.
        if !draining_failure && insp["ready_members"].as_array().is_some_and(|r|
            r.iter().filter_map(Value::as_str).any(|m| member_runs.contains_key(m)))
        {
            return Ok(false);
        }
        if let Some(h) = &board_spec.human {
            exec_board_op(&["human", &dir_str, &attempt_s, &group_hex, h, "settle"], None)?;
        }

        // Phase 5: Unified stop-before-Close teardown.
        // 1. Stop ALL member VMs + `board-port@` side-by-side FIRST.
        let run_names: Vec<String> = member_runs.values().cloned().collect();
        let stops = side_by_side(&run_names, |r| lab::stop_run(r, Some(&self.plan_id)));
        for (r, stopped) in run_names.iter().zip(stops) {
            if let Err(err) = stopped {
                eprintln!("{r} stop: {err}");
            }
        }
        if run_names.iter().any(|r| lab::has_runtime_dir(r)) {
            return Ok(false);
        }

        if !owned_member_runs(&state_root.join("runs"), &member_runs, &owner)? {
            return self.engine.on_attempt_failed(
                at.node, at.attempt, at.worker_epoch, 0, true, BUSY, unix_timestamp_ms(),
            );
        }

        // 2. Settle any remaining active turns now that zero guests or `board-port@` daemons are on.
        insp = settle_remaining_active_turns(
            &board_dir,
            at.attempt,
            &group_hex,
            board_spec,
            &member_runs,
        )?;

        // 3. Close(Normal | Failure) cleanly.
        if insp["closed"] != Value::Bool(true) {
            let ready_empty = insp["ready_members"]
                .as_array()
                .is_some_and(Vec::is_empty);
            let close_reason = if !draining_failure
                && insp["had_failure"] != Value::Bool(true)
                && ready_empty
            {
                "normal"
            } else {
                "failure"
            };
            exec_board_op(
                &["close", &dir_str, &attempt_s, &group_hex, close_reason],
                None,
            )?;
        }

        // 4. Seal members, verify board, and Publish / Fail in PlanWal.
        self.finalize_closed_board(at, board_spec, &board_dir, &member_runs, &insp)
    }

    /// Seals every member run, runs `board-op verify`, emits rate-limit / served-model telemetry,
    /// and commits `PlanWal::Publish` (on verified `Closed(Normal)`) or `on_attempt_failed`.
    fn finalize_closed_board(
        &mut self,
        at: &ActiveAttempt,
        board_spec: &BoardPlanSpec,
        board_dir: &Path,
        member_runs: &BTreeMap<String, String>,
        insp: &Value,
    ) -> io::Result<bool> {
        let state_root = Path::new(LAB_STATE_ROOT);
        let now_ms = unix_timestamp_ms();
        let run_names: Vec<String> = member_runs.values().cloned().collect();

        // Ensure every member VM is off (if owned by us, stop; if owned by someone else, yield BUSY).
        for r in &run_names {
            if lab::has_runtime_dir(r) {
                let owner = PlanOwner { plan_id: self.plan_id.clone(), node: at.node, attempt: at.attempt };
                if PlanOwner::read(&state_root.join("runs").join(r))?.as_ref() != Some(&owner) {
                    return self.engine.on_attempt_failed(
                        at.node,
                        at.attempt,
                        at.worker_epoch,
                        0,
                        true,
                        BUSY,
                        now_ms,
                    );
                }
                if let Err(err) = lab::stop_run(r, Some(&self.plan_id)) {
                    eprintln!("{r} stop: {err}");
                }
            }
        }
        if run_names.iter().any(|r| lab::has_runtime_dir(r)) {
            return Ok(false);
        }

        let no_active = BTreeSet::new();
        let targets: Vec<(&str, &str)> = board_spec
            .members
            .iter()
            .map(|(m, cid)| (member_runs[m].as_str(), cid.as_str()))
            .collect();
        let by_run = self
            .engine
            .host()
            .inspect_runs_with_units(&targets, &no_active)?;
        let mut member_cruns = BTreeMap::new();
        for (m, r) in member_runs {
            if let Some(c) = by_run.get(r) {
                member_cruns.insert(m.clone(), c.clone());
            }
        }

        for pool in detect_board_rate_limited_pools(state_root, &member_cruns) {
            self.engine.on_provider_rate_limit(pool, 0, now_ms);
        }
        let mut model_ok = true;
        for c in member_cruns.values() {
            for mm in c.model_mismatches() {
                model_ok &= !crate::agent::requires_model_verification(&mm.requested_model);
                eprintln!(
                    "{} {}-{} claude served model mismatched or unverified: requested={} served={:?} mismatched={:?}",
                    c.run, mm.agent, mm.request_index, mm.requested_model, mm.served_models, mm.mismatched_models
                );
                self.engine.metrics_mut().emit(json!({
                    "kind": "guard",
                    "guard": "claude_model_mismatch",
                    "plan_id": self.plan_id,
                    "ts_ms": now_ms,
                    "node": at.node,
                    "attempt": at.attempt,
                    "run": c.run,
                    "agent": mm.agent,
                    "request": mm.request_index,
                    "requested_model": mm.requested_model,
                    "served_models": mm.served_models,
                    "mismatched_models": mm.mismatched_models,
                }));
            }
        }

        let dir_str = path_to_str(board_dir)?;
        let verified_summary = exec_board_op(&["verify", dir_str], None)?;
        let close_reason = verified_summary["close_reason"].as_str();
        let closed_normal = verified_summary["ok"] == Value::Bool(true)
            && verified_summary["status"].as_str() == Some("closed")
            && close_reason == Some("normal");
        let cost_micros = estimate_board_attempt_cost_micros(
            state_root,
            &member_cruns,
            &self.engine.plan().specs[at.node],
            &self.cost_model,
            closed_normal,
        );

        // inspect_runs_with_units only returns runs whose current CID matches the plan.
        // A missing/mismatched run or a short prompt prefix is never sealable as success.
        if member_cruns.len() != board_spec.members.len()
            || member_cruns.iter().any(|(m, c)| !c.has_board_requests(&insp["members"][m]))
            || (closed_normal && (!model_ok || member_cruns.values().any(|c| !c.requests_succeeded())))
        {
            let reason = if !model_ok { "claude_model_unverified" } else { "incomplete_board_evidence" };
            return self.engine.on_attempt_failed(
                at.node, at.attempt, at.worker_epoch, cost_micros, false, reason, now_ms,
            );
        }

        let mut member_seals = BTreeMap::new();
        let mut any_tampered = false;
        for (member, run_name) in member_runs {
            match seal(run_name) {
                Err(e) if e.kind() == io::ErrorKind::ResourceBusy => return Ok(false),
                Ok(Some(hash)) => {
                    member_seals.insert(member.clone(), hash);
                }
                Ok(None) => {
                    any_tampered = true;
                }
                Err(e) => return Err(e),
            }
        }

        if closed_normal && !any_tampered {
            if let Some(root_hex) = verified_summary["root"].as_str() {
                let verified = exec_board_op(&["verify", dir_str, "--root", root_hex], None)?;
                if verified["ok"] == Value::Bool(true) {
                    let artifact_hash = compute_board_artifact_hash(root_hex, &member_seals);
                    for pool in board_agent_pools(board_spec) {
                        self.engine.on_provider_success(pool);
                    }
                    return self.engine.on_completion(
                        at.node,
                        at.attempt,
                        at.worker_epoch,
                        cost_micros,
                        artifact_hash,
                        now_ms,
                    );
                }
            }
        }

        let reason = if any_tampered {
            "evidence_changed"
        } else if close_reason == Some("cancelled") {
            "board_cancelled"
        } else if closed_normal {
            "board_verify_failed"
        } else {
            "board_failed"
        };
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
        if !next.is_empty() && !c.models_verified() {
            return Asked::Nothing;
        }
        // This round began by looking at the computer, which is recent enough to leave a working share
        // alone. Before an ask, systemd is asked again.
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
            match lab::launch_agent_request_indexed(
                run_name,
                &agent,
                n,
                Some(&self.plan_id),
                Some(&self.engine.host().index),
                None,
            ) {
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
        for pool in detect_rate_limited_pools(Path::new(LAB_STATE_ROOT), run_name, c) {
            self.engine.on_provider_rate_limit(pool, 0, now_ms);
        }
        let cost_micros = estimate_attempt_cost_micros(
            Path::new(LAB_STATE_ROOT),
            run_name,
            c,
            &self.engine.plan().specs[at.node],
            &self.cost_model,
        );
        let sealed = match seal(run_name) {
            Err(e) if e.kind() == io::ErrorKind::ResourceBusy => return Ok(false),
            sealed => sealed?,
        };
        let mut model_ok = true;
        for mm in c.model_mismatches() {
            model_ok &= !crate::agent::requires_model_verification(&mm.requested_model);
            eprintln!(
                "{run_name} {}-{} claude served model mismatched or unverified: requested={} served={:?} mismatched={:?}",
                mm.agent, mm.request_index, mm.requested_model, mm.served_models, mm.mismatched_models
            );
            self.engine.metrics_mut().emit(json!({
                "kind": "guard",
                "guard": "claude_model_mismatch",
                "plan_id": self.plan_id,
                "ts_ms": now_ms,
                "node": at.node,
                "attempt": at.attempt,
                "run": run_name,
                "agent": mm.agent,
                "request": mm.request_index,
                "requested_model": mm.requested_model,
                "served_models": mm.served_models,
                "mismatched_models": mm.mismatched_models,
            }));
        }
        let reason = if !model_ok { "claude_model_unverified" } else if sealed.is_none() { "evidence_changed" } else { "agent_failed_or_unknown" };
        if let (true, Some(artifact_hash)) = (model_ok && c.is_complete(), sealed) {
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
    use std::{
        path::PathBuf,
        sync::atomic::{AtomicU64, Ordering},
    };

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

    #[test]
    fn detect_claude_model_mismatches_reads_exit_json_and_ignores_clean_or_other_clis() {
        let dir = TempDir::new("claude-mismatch");
        let run_dir = dir.0.join("runs/r0001");
        fs::create_dir_all(run_dir.join("trace/a")).unwrap();
        fs::create_dir_all(run_dir.join("trace/b")).unwrap();
        fs::create_dir_all(run_dir.join("conversations/a")).unwrap();

        let def = sample_computer(
            2,
            json!({
                "a": {"cli": "claude", "model": "claude-opus-5-6", "effort": "high", "requests": ["r1", "r2", "r3"]},
                "b": {"cli": "codex", "model": "gpt-6.3-astra", "effort": "high", "requests": ["r1"]}
            }),
        );
        // Request 1: clean exit.json.
        fs::write(
            run_dir.join("trace/a/a-1.exit.json"),
            json!({
                "code": 0,
                "rate_limited": false,
                "provider_error": null,
                "requested_model": "claude-opus-5-6",
                "served_models": ["claude-opus-5-6"],
                "mismatched_models": [],
                "model_downgraded": false,
                "model_verified": true
            })
            .to_string(),
        )
        .unwrap();
        // Request 2: downgraded exit.json fast path.
        fs::write(
            run_dir.join("trace/a/a-2.exit.json"),
            json!({
                "code": 0,
                "rate_limited": false,
                "provider_error": null,
                "requested_model": "claude-opus-5-6",
                "served_models": ["claude-opus-5-5", "claude-opus-5-6"],
                "mismatched_models": ["claude-opus-5-5"],
                "model_downgraded": true
            })
            .to_string(),
        )
        .unwrap();
        // Request 3: legacy exit.json without served-model fields -> falls back to raw 3.jsonl evidence.
        fs::write(
            run_dir.join("trace/a/a-3.exit.json"),
            json!({"code": 0, "rate_limited": false, "provider_error": null}).to_string(),
        )
        .unwrap();
        fs::write(
            run_dir.join("conversations/a/3.jsonl"),
            format!(
                "{}\n{}\n",
                json!({"type": "assistant", "message": {"model": "claude-sonnet-5-6", "content": []}}),
                json!({"type": "result", "modelUsage": {"claude-sonnet-5-6": {}}}),
            ),
        )
        .unwrap();
        // Non-Claude agent ignored.
        fs::write(
            run_dir.join("trace/b/b-1.exit.json"),
            json!({
                "code": 0,
                "rate_limited": false,
                "provider_error": null,
                "model_downgraded": true
            })
            .to_string(),
        )
        .unwrap();

        let c = ComputerRun {
            run: "r0001".to_owned(),
            active: false,
            share_active: false,
            definition: def.into(),
            agents: BTreeMap::from([
                (
                    "a".to_owned(),
                    vec![RequestState::Finished, RequestState::Finished, RequestState::Finished],
                ),
                ("b".to_owned(), vec![RequestState::Finished]),
            ]),
        };

        let mismatches = detect_claude_model_mismatches(&dir.0, "r0001", &c.definition, &c.agents);
        assert_eq!(
            mismatches,
            vec![
                ClaudeModelMismatch {
                    agent: "a".to_owned(),
                    request_index: 2,
                    requested_model: "claude-opus-5-6".to_owned(),
                    served_models: vec!["claude-opus-5-5".to_owned(), "claude-opus-5-6".to_owned()],
                    mismatched_models: vec!["claude-opus-5-5".to_owned()],
                },
                ClaudeModelMismatch {
                    agent: "a".to_owned(),
                    request_index: 3,
                    requested_model: "claude-opus-5-6".to_owned(),
                    served_models: vec!["claude-sonnet-5-6".to_owned()],
                    mismatched_models: vec!["claude-sonnet-5-6".to_owned()],
                },
            ]
        );
    }

    #[test]
    fn pre_open_dir_repairs_only_empty_real_directories() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let dir = TempDir::new("pre-open");
        let path = dir.0.join("group");
        fs::create_dir(&path).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
        create_board_dir(&path).unwrap();
        assert_eq!(path.metadata().unwrap().permissions().mode() & 0o777, 0o700);
        fs::write(path.join("board.wal"), b"existing").unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o750)).unwrap();
        create_board_dir(&path).unwrap();
        assert_eq!(path.metadata().unwrap().permissions().mode() & 0o777, 0o750);
        symlink(&path, dir.0.join("link")).unwrap();
        assert!(create_board_dir(&dir.0.join("link")).is_err());
    }

    #[test]
    fn cached_inspect_invalidates_on_post_after_unlock() {
        let dir = TempDir::new("inspect-race");
        let path = dir.0.join("board.wal");
        fs::write(&path, b"old").unwrap();
        let snapshot = json!({"wal_stamp": wal_stamp(&path.metadata().unwrap())});
        let mut state = BoardDriveState { last_inspect: Some(snapshot.clone()), ..Default::default() };
        assert!(state.unchanged(&path).unwrap());
        fs::write(&path, b"old+post").unwrap();
        state.last_inspect = Some(snapshot);
        assert!(!state.unchanged(&path).unwrap(), "cached inspect lost a post after unlock");
    }

    #[test]
    fn validate_plan_schedulable_aggregates_board_member_vm_and_cli_memory() {
        let group_hex = "a".repeat(64);
        let group16 = "a".repeat(16);
        let make_member = |member: &str, sample: u64| {
            let mut d = sample_computer(
                4,
                json!({
                    "a": {"cli": "claude", "model": "m1", "effort": "high", "requests": ["r1"]},
                    "b": {"cli": "claude", "model": "m1", "effort": "high", "requests": ["r1"]},
                }),
            );
            d["sample"] = json!(sample);
            d["board"] = json!({"group": group_hex, "member": member, "mode": "live"});
            d
        };
        let alice = make_member("alice", 1);
        let bob = make_member("bob", 2);
        let alice_id = computer_id(&alice);
        let bob_id = computer_id(&bob);
        let plan_json = json!({
            "name": "board-sched",
            "id": "0123456789abcdef",
            "computers": { &alice_id: alice, &bob_id: bob },
            "boards": {
                &group16: {
                    "group": group_hex,
                    "members": { "alice": alice_id, "bob": bob_id },
                    "channels": [
                        {"name": "alice", "from": "alice", "to": ["bob"], "wake": ["bob"]},
                        {"name": "bob", "from": "bob", "to": ["alice"], "wake": ["alice"]}
                    ],
                    "limits": {
                        "max_posts_per_member": 16,
                        "max_calls_per_member": 256,
                        "max_body_bytes": 65536
                    }
                }
            }
        });
        let plan = PlanIndex::from_plan_value(&plan_json, &CostModel::default()).unwrap();
        let cap = PoolCounts {
            vm_ram: 16 * 1024,
            claude: 8,
            codex: 8,
            agy: 8,
            inkling: 8,
        };
        // Aggregate: 2 * (4*1024 + 512) = 9216 MiB VM RAM, 4 * 512 = 2048 MiB agent CLI RAM.
        validate_plan_schedulable(&plan, 10_000, 4096, cap, 100_000_000).unwrap();

        // Each member alone fits in 8192 MiB, but aggregate 9216 MiB > 8192 MiB -> EX_CONFIG!
        let err_vm = validate_plan_schedulable(&plan, 8192, 4096, cap, 100_000_000).unwrap_err();
        assert!(is_config_error(&err_vm), "{err_vm}");

        // Each member alone fits in 1536 MiB CLI RAM, but aggregate 2048 MiB > 1536 MiB -> EX_CONFIG!
        let err_cli = validate_plan_schedulable(&plan, 10_000, 1536, cap, 100_000_000).unwrap_err();
        assert!(is_config_error(&err_cli), "{err_cli}");
    }
}
