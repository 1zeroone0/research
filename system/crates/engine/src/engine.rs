//! Single-writer hash-chained WAL, plan bridge, host reconciliation, runtime guards, and 6-stage
//! funnel metrics wrapping the Verus-verified `rules::PlanCore` state machine.
//!
//! Architecture:
//! - `PlanIndex` / `CostModel`: validates Nix plan JSON (via `lab_primitives::schema`), rejects DAG
//!   cycles via Kahn's topological sort, and maps computer definitions to deterministic `NodeSpec`s.
//! - `WalStore` / `PlanWal<S>`: self-framing, SHA-256 hash-chained append-only WAL. Every `PlanCore`
//!   state transition is persisted and fsynced BEFORE mutating `PlanCore` ("WAL-before-Core").
//! - `HostAdapter`: minimal side-effect port (`probe_state`, `probe_terminal_failures`,
//!   `begin_launch`, `take_launched`, `stop_attempt`) so production `lab-host` and deterministic
//!   simulation (`sim.rs`) drive the exact same `Engine<S, H, M>`.
//! - `Engine<S, H, M>`: 100% deterministic (explicit `now_ms: u64`, `BTreeMap`/`BTreeSet` iteration
//!   order). Enforces startup reconciliation, per-provider 429 exponential backoff, `ENOSPC` disk
//!   floor with hysteresis, head-of-line-free `WouldBlock` backpressure, stop-before-log cleanup,
//!   busy-owner waiting, and parent-failure cascade.
//!
//! Mac collector fencing happens at delivery (`lab job-put` against `.epoch-mac` in `host/src/lab.rs`),
//! not by stopping running Linux VMs in the plan engine. `lab-host` never calls `on_worker_reconnect`, so
//! the `worker_epoch` in its WALs is always 0. Research work has no arbitrary stall timeout.

use lab_primitives::{
    board::{
        is_valid_board_name, AgentSlotConfig, BoardLimits, BoardOpenConfig, ChannelConfig,
        MemberConfig, TrustDomain, MAX_ALLOWLIST_PER_CHANNEL,
    },
    hash::{decode_hex_32, encode_hex, sha256_length_prefixed},
    io::{create_new_nofollow, fsync_dir, invalid_data_error, io_error, open_regular_nofollow},
    schema::{computer_id, validate_definition, vm_memory_budget_mb},
    validate::is_valid_hex16,
};
use rules::{
    board::{BoardMode, MAX_BOARD_CHANNELS, MAX_BOARD_MEMBERS},
    NodeSpec, NodeState, PlanCore, Pool, PoolCounts,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    fs::{self, File, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    os::{
        fd::AsRawFd,
        unix::fs::{FileExt, OpenOptionsExt},
    },
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

/// Why an attempt was reaped although nothing went wrong with it: the host was full, or the
/// coordinator ended while it was being launched. Neither uses up a retry.
const NO_ROOM: &str = "no_room";
pub const LAUNCH_CUT_OFF: &str = "launch_cut_off";
/// Someone else has the computer on.
pub const BUSY: &str = "busy";

fn uses_retry(reason: &str) -> bool {
    reason != NO_ROOM && reason != LAUNCH_CUT_OFF && reason != BUSY
}

fn still_on(node: usize, attempt: u64) -> io::Error {
    io::Error::other(format!("node {node}, attempt {attempt}: its computer won't turn off"))
}

pub const WAL_GENESIS_PREV_HASH: [u8; 32] = [0u8; 32];
const MAX_PLAN_JSON_BYTES: u64 = 256 << 20;

static PLAN_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn pool_name(p: Pool) -> &'static str {
    match p {
        Pool::VmRam => "vm_ram",
        Pool::Claude => "claude",
        Pool::Codex => "codex",
        Pool::Agy => "agy",
        Pool::Inkling => "inkling",
    }
}

fn pool_counts_to_json(c: PoolCounts) -> Value {
    json!({
        "agy": c.agy,
        "claude": c.claude,
        "codex": c.codex,
        "inkling": c.inkling,
        "vm_ram": c.vm_ram,
    })
}

fn pool_counts_from_json(v: &Value) -> io::Result<PoolCounts> {
    let o = v
        .as_object()
        .ok_or_else(|| invalid_data_error("pool counts must be an object"))?;
    let get = |k: &str| -> io::Result<u64> {
        o.get(k)
            .and_then(Value::as_u64)
            .ok_or_else(|| invalid_data_error(format!("pool counts missing u64 field '{k}'")))
    };
    Ok(PoolCounts {
        vm_ram: get("vm_ram")?,
        claude: get("claude")?,
        codex: get("codex")?,
        agy: get("agy")?,
        inkling: get("inkling")?,
    })
}

// ============================================================================
// 1. Plan Bridge: CostModel, PlanIndex, and Plan Persistence
// ============================================================================

/// Conservative upper-bound cost estimator (in micro-dollars; $1.00 = 1_000_000 micros).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CostModel {
    pub micros_per_claude_request: u64,
    pub micros_per_codex_request: u64,
    pub micros_per_agy_request: u64,
    pub micros_per_inkling_job: u64,
    pub micros_per_inkling_turn: u64,
    pub micros_per_vm_minute: u64,
}

impl Default for CostModel {
    fn default() -> Self {
        Self {
            micros_per_claude_request: 2_000_000,
            micros_per_codex_request: 2_000_000,
            micros_per_agy_request: 2_000_000,
            micros_per_inkling_job: 50_000,
            micros_per_inkling_turn: 50_000,
            micros_per_vm_minute: 1_000,
        }
    }
}

impl CostModel {
    /// Admission reservation for the declared work. An event-driven plan has
    /// no finite total; the host accounts actual usage, including overruns.
    pub fn estimate_max_cost(&self, def: &Value) -> io::Result<u64> {
        let mut total = 0u64;
        let minutes = def["minutes"].as_u64().unwrap_or(0);
        let vm_cost = minutes
            .checked_mul(self.micros_per_vm_minute)
            .ok_or_else(|| io_error("cost estimate overflow (vm minutes)"))?;
        total = total
            .checked_add(vm_cost)
            .ok_or_else(|| io_error("cost estimate overflow"))?;

        let inkling = def["inkling"].as_u64().unwrap_or(0);
        let inkling_cost = inkling
            .checked_mul(self.micros_per_inkling_job)
            .ok_or_else(|| io_error("cost estimate overflow (inkling)"))?;
        total = total
            .checked_add(inkling_cost)
            .ok_or_else(|| io_error("cost estimate overflow"))?;

        if let Some(agents) = def["agents"].as_object() {
            for agent in agents.values() {
                let reqs = agent["requests"].as_array().map_or(0, Vec::len) as u64;
                let rate = match agent["cli"].as_str() {
                    Some("claude") => self.micros_per_claude_request,
                    Some("codex") => self.micros_per_codex_request,
                    Some("agy") => self.micros_per_agy_request,
                    Some("inkling") => self.micros_per_inkling_turn,
                    _ => 0,
                };
                let agent_cost = reqs
                    .checked_mul(rate)
                    .ok_or_else(|| io_error("cost estimate overflow (agent requests)"))?;
                total = total
                    .checked_add(agent_cost)
                    .ok_or_else(|| io_error("cost estimate overflow"))?;
            }
        }
        Ok(total)
    }
}

/// Validated static specification of a composite `KvmLive` board node in a plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoardPlanSpec {
    /// 16-hex prefix key (`plan.boards.<group16>`), also stored in `PlanIndex::computer_ids[node]`.
    pub group16: String,
    /// Full 32-byte canonical board group hash (`plan.boards.<group16>.group`, `BoardBindings.group`).
    pub group: [u8; 32],
    /// VM members only: name -> 16-hex computer ID.
    pub members: BTreeMap<String, String>,
    /// Host-driven member in open_config, with no run, demand or model requests.
    pub human: Option<String>,
    /// Sorted member name -> full validated member computer definition JSON.
    pub member_definitions: BTreeMap<String, Value>,
    /// Ready-to-open `BoardOpenConfig` (already validated via `compile(TrustDomain::KvmComputer)`).
    pub open_config: BoardOpenConfig,
}

impl BoardPlanSpec {
    pub fn vm_members(&self) -> impl Iterator<Item = &MemberConfig> {
        self.open_config.members.iter().filter(|m| self.members.contains_key(&m.name))
    }
}

/// Whether a `PlanIndex` node represents a single solo computer or a composite multi-VM board.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NodeKind {
    Computer,
    Board(BoardPlanSpec),
}

/// Deterministic, cycle-free indexed representation of a plan ready for `PlanCore` and `Engine`.
#[derive(Clone, Debug)]
pub struct PlanIndex {
    pub plan_id: String,
    pub plan_hash: String,
    pub computer_ids: Vec<String>,
    pub id_to_node: BTreeMap<String, usize>,
    pub definitions: Vec<Value>,
    pub node_kinds: Vec<NodeKind>,
    pub specs: Vec<NodeSpec>,
    pub uses_mac_worker: Vec<bool>,
}

fn computer_demands(def: &Value) -> PoolCounts {
    let vm_ram = vm_memory_budget_mb(def);
    let (mut claude, mut codex, mut agy) = (0u64, 0u64, 0u64);
    let mut has_inkling_agent = false;
    if let Some(agents) = def["agents"].as_object() {
        for a in agents.values() {
            match a["cli"].as_str() {
                Some("claude") => claude += 1,
                Some("codex") => codex += 1,
                Some("agy") => agy += 1,
                Some("inkling") => has_inkling_agent = true,
                _ => {}
            }
        }
    }
    let inkling = if def["inkling"].as_u64().unwrap_or(0) > 0 || has_inkling_agent {
        1
    } else {
        0
    };
    PoolCounts {
        vm_ram,
        claude,
        codex,
        agy,
        inkling,
    }
}

fn add_pool_counts(a: PoolCounts, b: PoolCounts) -> io::Result<PoolCounts> {
    let add = |x: u64, y: u64| {
        x.checked_add(y)
            .ok_or_else(|| io_error("board pool demand overflow"))
    };
    Ok(PoolCounts {
        vm_ram: add(a.vm_ram, b.vm_ram)?,
        claude: add(a.claude, b.claude)?,
        codex: add(a.codex, b.codex)?,
        agy: add(a.agy, b.agy)?,
        inkling: add(a.inkling, b.inkling)?,
    })
}

fn parse_board_channels(v: &Value) -> io::Result<Vec<ChannelConfig>> {
    let arr = v
        .as_array()
        .ok_or_else(|| io_error("board.channels must be a JSON array"))?;
    if arr.len() > MAX_BOARD_CHANNELS {
        return Err(io_error(format!(
            "board.channels exceeds {MAX_BOARD_CHANNELS}"
        )));
    }
    let mut channels = Vec::with_capacity(arr.len());
    for ch_v in arr {
        let obj = ch_v
            .as_object()
            .ok_or_else(|| io_error("board channel entry must be an object"))?;
        let has_allow = obj.contains_key("allow");
        let expected_len = if has_allow { 5 } else { 4 };
        if obj.len() != expected_len {
            return Err(io_error(
                "board channel must have fields name, from, to, wake (and optional allow)",
            ));
        }
        let req_str = |k: &str| -> io::Result<String> {
            obj.get(k)
                .and_then(Value::as_str)
                .map(str::to_owned)
                .ok_or_else(|| io_error(format!("board channel missing string field '{k}'")))
        };
        let req_str_vec = |k: &str| -> io::Result<Vec<String>> {
            let list = obj
                .get(k)
                .and_then(Value::as_array)
                .ok_or_else(|| io_error(format!("board channel missing array field '{k}'")))?;
            if list.len() > MAX_BOARD_MEMBERS {
                return Err(io_error(format!(
                    "board channel '{k}' exceeds {MAX_BOARD_MEMBERS}"
                )));
            }
            let mut out = Vec::with_capacity(list.len());
            for item in list {
                let s = item
                    .as_str()
                    .ok_or_else(|| io_error(format!("board channel '{k}' entries must be strings")))?;
                out.push(s.to_owned());
            }
            Ok(out)
        };
        let name = req_str("name")?;
        let from = req_str("from")?;
        let to = req_str_vec("to")?;
        let wake = req_str_vec("wake")?;
        let allow = match obj.get("allow") {
            None | Some(Value::Null) => None,
            Some(av) => {
                let list = av
                    .as_array()
                    .ok_or_else(|| io_error("board channel.allow must be null or an array"))?;
                if list.len() > MAX_ALLOWLIST_PER_CHANNEL {
                    return Err(io_error("board channel.allow exceeds v1 limit"));
                }
                let mut hashes = Vec::with_capacity(list.len());
                for hv in list {
                    let hs = hv
                        .as_str()
                        .ok_or_else(|| io_error("board channel.allow entries must be 64-hex strings"))?;
                    let digest = decode_hex_32(hs)
                        .ok_or_else(|| io_error("board channel.allow invalid 64-hex digest"))?;
                    hashes.push(digest);
                }
                Some(hashes)
            }
        };
        channels.push(ChannelConfig {
            name,
            from,
            to,
            wake,
            allow,
        });
    }
    Ok(channels)
}

fn parse_board_limits(v: &Value) -> io::Result<BoardLimits> {
    let obj = v
        .as_object()
        .ok_or_else(|| io_error("board.limits must be a JSON object"))?;
    if obj.len() == 1 {
        let max_body_bytes = obj.get("max_body_bytes").and_then(Value::as_u64)
            .ok_or_else(|| io_error("missing board frame size"))?;
        return Ok(BoardLimits { max_body_bytes, ..BoardLimits::default() });
    }
    // Stored plans name their original counters. Never change their replay.
    if obj.len() != 3 {
        return Err(io_error(
            "board.limits must have exact fields max_posts_per_member, max_calls_per_member, max_body_bytes",
        ));
    }
    let req_u64 = |k: &str| -> io::Result<u64> {
        obj.get(k)
            .and_then(Value::as_u64)
            .ok_or_else(|| io_error(format!("board.limits missing u64 field '{k}'")))
    };
    Ok(BoardLimits {
        max_posts_per_member: req_u64("max_posts_per_member")?,
        max_calls_per_member: req_u64("max_calls_per_member")?,
        max_body_bytes: req_u64("max_body_bytes")?,
    })
}

fn member_agent_slots(def: &Value) -> io::Result<Vec<AgentSlotConfig>> {
    let agents_obj = def["agents"]
        .as_object()
        .ok_or_else(|| io_error("board member missing agents object"))?;
    let sorted: BTreeMap<&str, &Value> = agents_obj
        .iter()
        .map(|(k, v)| (k.as_str(), v))
        .collect();
    let mut slots = Vec::with_capacity(sorted.len());
    for (name, a) in sorted {
        let reqs = a["requests"]
            .as_array()
            .ok_or_else(|| io_error(format!("board member agent '{name}' missing requests")))?;
        slots.push(AgentSlotConfig {
            name: name.to_owned(),
            max_requests: if a.get("onWake").is_some() {
                rules::board::MAX_BOARD_REQUESTS_PER_MEMBER
            } else { reqs.len() as u64 },
        });
    }
    Ok(slots)
}

fn validate_dag(specs: &[NodeSpec]) -> io::Result<()> {
    let n = specs.len();
    let mut in_degree = vec![0usize; n];
    let mut children = vec![Vec::<usize>::new(); n];
    for (i, s) in specs.iter().enumerate() {
        if let Some(p) = s.parent {
            if p >= n {
                return Err(io_error(format!(
                    "node {i} references out-of-bounds parent {p}"
                )));
            }
            if p == i {
                return Err(io_error("plan contains a dependency cycle"));
            }
            in_degree[i] = 1;
            children[p].push(i);
        }
    }
    let mut queue = VecDeque::new();
    for (i, &deg) in in_degree.iter().enumerate() {
        if deg == 0 {
            queue.push_back(i);
        }
    }
    let mut visited = 0usize;
    while let Some(u) = queue.pop_front() {
        visited += 1;
        for &c in &children[u] {
            in_degree[c] -= 1;
            if in_degree[c] == 0 {
                queue.push_back(c);
            }
        }
    }
    if visited != n {
        return Err(io_error("plan contains a dependency cycle"));
    }
    Ok(())
}

impl PlanIndex {
    /// Parses and validates a Nix plan JSON object into a deterministic `PlanIndex`.
    pub fn from_plan_value(v: &Value, cost_model: &CostModel) -> io::Result<PlanIndex> {
        let plan_id = v["id"]
            .as_str()
            .filter(|n| is_valid_hex16(n))
            .ok_or_else(|| io_error("the plan has no valid lowercase 16-hex id"))?
            .to_owned();
        let computers_obj = v["computers"]
            .as_object()
            .ok_or_else(|| io_error("the plan has no computers"))?;

        // Explicit BTreeMap ordering ensures determinism independent of serde_json map backend.
        let mut sorted_computers: BTreeMap<String, &Value> = BTreeMap::new();
        for (name, def) in computers_obj {
            validate_definition(def)?;
            if computer_id(def) != *name {
                return Err(io_error(format!("{name} is not the id of its definition")));
            }
            sorted_computers.insert(name.clone(), def);
        }

        // Parse optional top-level `plan["boards"]` and enforce strict bijection with member
        // computers carrying `board`.
        let mut parsed_boards: BTreeMap<String, (BoardPlanSpec, Value)> = BTreeMap::new();
        let mut claimed_cids: BTreeMap<String, (String, String)> = BTreeMap::new();
        if let Some(boards_val) = v.get("boards") {
            let boards_obj = boards_val
                .as_object()
                .ok_or_else(|| io_error("plan.boards must be a JSON object"))?;
            let sorted_boards: BTreeMap<&str, &Value> =
                boards_obj.iter().map(|(k, b)| (k.as_str(), b)).collect();
            for (group16, board_val) in sorted_boards {
                if !is_valid_hex16(group16) {
                    return Err(io_error(format!(
                        "board key '{group16}' is not a valid lowercase 16-hex id"
                    )));
                }
                let bo = board_val
                    .as_object()
                    .ok_or_else(|| io_error(format!("board '{group16}' must be a JSON object")))?;
                if bo.len() != 4 + usize::from(bo.contains_key("sample"))
                    || !bo.contains_key("group")
                    || !bo.contains_key("members")
                    || !bo.contains_key("channels")
                    || !bo.contains_key("limits")
                {
                    return Err(io_error(format!(
                        "board '{group16}' must have fields group, members, channels, limits and optional sample"
                    )));
                }
                let group_hex = bo["group"]
                    .as_str()
                    .ok_or_else(|| io_error(format!("board '{group16}' missing string group")))?;
                let group = decode_hex_32(group_hex).ok_or_else(|| {
                    io_error(format!(
                        "board '{group16}' group must be a 64-character lowercase hex digest"
                    ))
                })?;
                if encode_hex(&group[..8]) != group16 {
                    return Err(io_error(format!(
                        "board key '{group16}' does not match prefix of group '{group_hex}'"
                    )));
                }
                let members_obj = bo["members"].as_object().ok_or_else(|| {
                    io_error(format!("board '{group16}'.members must be a JSON object"))
                })?;
                if members_obj.len() < 2 || members_obj.len() > MAX_BOARD_MEMBERS {
                    return Err(io_error(format!(
                        "board '{group16}' must declare 2 to {MAX_BOARD_MEMBERS} members"
                    )));
                }
                let limits = parse_board_limits(&bo["limits"])?;
                let channels = parse_board_channels(&bo["channels"])?;
                let mut human = None;
                let mut members = BTreeMap::new();
                let mut member_definitions = BTreeMap::new();
                let mut member_cfgs = Vec::with_capacity(members_obj.len());
                let sorted_members: BTreeMap<&str, &Value> =
                    members_obj.iter().map(|(k, c)| (k.as_str(), c)).collect();
                for (m_name, cid_val) in sorted_members {
                    if !is_valid_board_name(m_name) {
                        return Err(io_error(format!(
                            "board '{group16}' has invalid member name '{m_name}'"
                        )));
                    }
                    if cid_val == &json!({"kind":"human"}) {
                        if human.is_some() || !bo.contains_key("sample") {
                            return Err(io_error("a single human member requires a board sample"));
                        }
                        if channels.iter().any(|c| c.to.iter().any(|t| t == m_name)
                            && (c.from == m_name || !c.wake.iter().any(|w| w == m_name)))
                        {
                            return Err(io_error("human inbox requires a VM sender and wake"));
                        }
                        human = Some(m_name.to_owned());
                        member_cfgs.push(MemberConfig {
                            name: m_name.to_owned(),
                            agents: vec![limits.human_slot(members_obj.len() - 1)?],
                        });
                        continue;
                    }
                    let cid = cid_val
                        .as_str()
                        .filter(|c| is_valid_hex16(c))
                        .ok_or_else(|| {
                            io_error(format!(
                                "board '{group16}' member '{m_name}' must map to a 16-hex computer id"
                            ))
                        })?;
                    if let Some((prev_g, prev_m)) =
                        claimed_cids.insert(cid.to_owned(), (group16.to_owned(), m_name.to_owned()))
                    {
                        return Err(io_error(format!(
                            "computer '{cid}' is claimed by multiple board members: ({prev_g}, {prev_m}) and ({group16}, {m_name})"
                        )));
                    }
                    let Some(&def) = sorted_computers.get(cid) else {
                        return Err(io_error(format!(
                            "board '{group16}' member '{m_name}' references missing computer '{cid}'"
                        )));
                    };
                    let Some(binding) = def.get("board").and_then(Value::as_object) else {
                        return Err(io_error(format!(
                            "board '{group16}' member '{m_name}' computer '{cid}' is missing board binding"
                        )));
                    };
                    if binding.get("group").and_then(Value::as_str) != Some(group_hex)
                        || binding.get("member").and_then(Value::as_str) != Some(m_name)
                        || binding.get("mode").and_then(Value::as_str) != Some("live")
                    {
                        return Err(io_error(format!(
                            "board '{group16}' member '{m_name}' binding disagrees with computer '{cid}'"
                        )));
                    }
                    let agents = member_agent_slots(def)?;
                    members.insert(m_name.to_owned(), cid.to_owned());
                    member_definitions.insert(m_name.to_owned(), def.clone());
                    member_cfgs.push(MemberConfig {
                        name: m_name.to_owned(),
                        agents,
                    });
                }

                // New Nix plans retain the sample. Older plans lack it; for both formats
                // the host also compares the complete recorded Open on every reuse.
                if let Some(sample) = bo.get("sample") {
                    if !sample.as_u64().is_some_and(|s| (1..=1000).contains(&s)) {
                        return Err(io_error("invalid board sample"));
                    }
                    let mut unbound = member_definitions.clone();
                    for def in unbound.values_mut() {
                        def.as_object_mut().unwrap().remove("board");
                    }
                    if let Some(name) = &human {
                        unbound.insert(name.clone(), json!({"kind":"human"}));
                    }
                    let canonical = json!({
                        "mode": "live", "members": unbound, "sample": sample,
                        "channels": bo["channels"], "limits": bo["limits"],
                    });
                    if encode_hex(&Sha256::digest(canonical.to_string().as_bytes())) != group_hex {
                        return Err(io_error(format!("board '{group16}' group digest mismatch")));
                    }
                }

                let open_config = BoardOpenConfig {
                    mode: BoardMode::KvmLive,
                    channels,
                    members: member_cfgs,
                    limits,
                    replay: None,
                };
                open_config.compile(TrustDomain::KvmComputer).map_err(|e| {
                    io_error(format!("board '{group16}' invalid board config: {e}"))
                })?;

                parsed_boards.insert(
                    group16.to_owned(),
                    (
                        BoardPlanSpec {
                            group16: group16.to_owned(),
                            group,
                            members,
                            human,
                            member_definitions,
                            open_config,
                        },
                        board_val.clone(),
                    ),
                );
            }
        }

        // Complete strict bijection: reject any computer carrying `board` that was not claimed by
        // its exact `(group, member)` in `plan.boards`.
        enum PendingNode<'a> {
            Computer(&'a Value),
            Board(BoardPlanSpec, Value),
        }
        let mut ordered_nodes: BTreeMap<String, PendingNode<'_>> = BTreeMap::new();
        for (cid, &def) in &sorted_computers {
            if def.get("board").is_some() {
                if !claimed_cids.contains_key(cid) {
                    return Err(io_error(format!(
                        "computer '{cid}' carries a board binding not declared in plan.boards"
                    )));
                }
            } else {
                ordered_nodes.insert(cid.clone(), PendingNode::Computer(def));
            }
        }
        for (group16, (spec, board_val)) in parsed_boards {
            if ordered_nodes.contains_key(&group16) || sorted_computers.contains_key(&group16) {
                return Err(io_error(format!(
                    "board id '{group16}' collides with a computer id in plan.computers"
                )));
            }
            ordered_nodes.insert(group16, PendingNode::Board(spec, board_val));
        }

        let mut computer_ids = Vec::with_capacity(ordered_nodes.len());
        let mut id_to_node = BTreeMap::new();
        let mut definitions = Vec::with_capacity(ordered_nodes.len());
        let mut node_kinds = Vec::with_capacity(ordered_nodes.len());
        for (idx, (node_id, node)) in ordered_nodes.into_iter().enumerate() {
            computer_ids.push(node_id.clone());
            if id_to_node.insert(node_id.clone(), idx).is_some() {
                return Err(io_error(format!("duplicate node id '{node_id}'")));
            }
            match node {
                PendingNode::Computer(def) => {
                    definitions.push(def.clone());
                    node_kinds.push(NodeKind::Computer);
                }
                PendingNode::Board(spec, board_val) => {
                    for member_cid in spec.members.values() {
                        if id_to_node.insert(member_cid.clone(), idx).is_some() {
                            return Err(io_error(format!(
                                "duplicate member computer id '{member_cid}' in plan index"
                            )));
                        }
                    }
                    definitions.push(board_val);
                    node_kinds.push(NodeKind::Board(spec));
                }
            }
        }

        let overrides = match v.get("max_cost_micros") {
            None => None,
            Some(ov) => {
                let map = ov
                    .as_object()
                    .ok_or_else(|| io_error("max_cost_micros must be a JSON object"))?;
                for key in map.keys() {
                    if !id_to_node.contains_key(key) {
                        return Err(io_error(format!(
                            "max_cost_micros override references unknown computer '{key}'"
                        )));
                    }
                }
                Some(map)
            }
        };

        let mut specs = Vec::with_capacity(definitions.len());
        let mut uses_mac_worker = Vec::with_capacity(definitions.len());

        for (idx, kind) in node_kinds.iter().enumerate() {
            let name = &computer_ids[idx];
            match kind {
                NodeKind::Computer => {
                    let def = &definitions[idx];
                    let parent = match def["inherits"]["computer"].as_str() {
                        Some(parent_id) => {
                            if !sorted_computers.contains_key(parent_id) {
                                return Err(io_error(format!(
                                    "{name} inherits from a computer that isn't in the plan"
                                )));
                            }
                            let Some(&p_idx) = id_to_node.get(parent_id) else {
                                return Err(io_error(format!(
                                    "{name} inherits from a computer that isn't in the plan"
                                )));
                            };
                            Some(p_idx)
                        }
                        None => None,
                    };

                    let demands = computer_demands(def);
                    let max_cost_micros = match overrides.and_then(|m| m.get(name)) {
                        Some(ov) => ov.as_u64().ok_or_else(|| {
                            io_error(format!("max_cost_micros override for {name} must be u64"))
                        })?,
                        None => cost_model.estimate_max_cost(def)?,
                    };

                    specs.push(NodeSpec {
                        parent,
                        demands,
                        max_cost_micros,
                    });
                    uses_mac_worker.push(demands.inkling > 0);
                }
                NodeKind::Board(board_spec) => {
                    let mut parent_cids = BTreeSet::new();
                    let mut demands = PoolCounts {
                        vm_ram: 0,
                        claude: 0,
                        codex: 0,
                        agy: 0,
                        inkling: 0,
                    };
                    let board_override = overrides.and_then(|m| m.get(name));
                    let mut member_cost_sum = 0u64;

                    for (m_name, m_cid) in &board_spec.members {
                        let def = &board_spec.member_definitions[m_name];
                        if let Some(parent_id) = def["inherits"]["computer"].as_str() {
                            if !sorted_computers.contains_key(parent_id) {
                                return Err(io_error(format!(
                                    "board {name} member {m_name} ({m_cid}) inherits from a computer that isn't in the plan"
                                )));
                            }
                            parent_cids.insert(parent_id);
                        }
                        demands = add_pool_counts(demands, computer_demands(def))?;
                        if let Some(m_ov) = overrides.and_then(|m| m.get(m_cid)) {
                            if board_override.is_some() {
                                return Err(io_error(format!(
                                    "max_cost_micros specifies both board '{name}' and member '{m_cid}'"
                                )));
                            }
                            let c = m_ov.as_u64().ok_or_else(|| {
                                io_error(format!("max_cost_micros override for {m_cid} must be u64"))
                            })?;
                            member_cost_sum = member_cost_sum
                                .checked_add(c)
                                .ok_or_else(|| io_error("board cost estimate overflow"))?;
                        } else if board_override.is_none() {
                            let c = cost_model.estimate_max_cost(def)?;
                            member_cost_sum = member_cost_sum
                                .checked_add(c)
                                .ok_or_else(|| io_error("board cost estimate overflow"))?;
                        }
                    }

                    if parent_cids.len() > 1 {
                        return Err(io_error(format!(
                            "board {name} may depend on at most 1 distinct in-plan parent computer, found {}",
                            parent_cids.len()
                        )));
                    }
                    let parent = match parent_cids.iter().next().copied() {
                        Some(parent_id) => {
                            let Some(&p_idx) = id_to_node.get(parent_id) else {
                                return Err(io_error(format!(
                                    "board {name} inherits from a computer that isn't in the plan"
                                )));
                            };
                            Some(p_idx)
                        }
                        None => None,
                    };

                    let max_cost_micros = match board_override {
                        Some(ov) => ov.as_u64().ok_or_else(|| {
                            io_error(format!("max_cost_micros override for {name} must be u64"))
                        })?,
                        None => member_cost_sum,
                    };

                    specs.push(NodeSpec {
                        parent,
                        demands,
                        max_cost_micros,
                    });
                    uses_mac_worker.push(demands.inkling > 0);
                }
            }
        }

        validate_dag(&specs)?;
        let effective_specs: Vec<Value> = specs
            .iter()
            .enumerate()
            .map(|(i, s)| {
                json!({
                    "id": computer_ids[i],
                    "parent": s.parent,
                    "demands": pool_counts_to_json(s.demands),
                    "max_cost_micros": s.max_cost_micros,
                })
            })
            .collect();
        let identity = json!({
            "plan": v,
            "specs": effective_specs,
        })
        .to_string();
        let plan_hash = encode_hex(&Sha256::digest(identity.as_bytes()));
        Ok(PlanIndex {
            plan_id,
            plan_hash,
            computer_ids,
            id_to_node,
            definitions,
            node_kinds,
            specs,
            uses_mac_worker,
        })
    }

    /// Direct constructor from `NodeSpec`s for unit tests and deterministic simulation.
    pub fn from_specs(plan_id: impl Into<String>, specs: Vec<NodeSpec>) -> io::Result<PlanIndex> {
        let plan_id = plan_id.into();
        if plan_id.is_empty() {
            return Err(io_error("plan_id must not be empty"));
        }
        validate_dag(&specs)?;
        let mut computer_ids = Vec::with_capacity(specs.len());
        let mut id_to_node = BTreeMap::new();
        let mut definitions = Vec::with_capacity(specs.len());
        let mut node_kinds = Vec::with_capacity(specs.len());
        let mut uses_mac_worker = Vec::with_capacity(specs.len());
        let mut spec_json = Vec::with_capacity(specs.len());

        for (i, s) in specs.iter().enumerate() {
            let id = format!("{i:016x}");
            id_to_node.insert(id.clone(), i);
            computer_ids.push(id.clone());
            let d = json!({
                "node": i,
                "parent": s.parent,
                "demands": pool_counts_to_json(s.demands),
                "max_cost_micros": s.max_cost_micros,
            });
            definitions.push(d.clone());
            node_kinds.push(NodeKind::Computer);
            spec_json.push(d);
            uses_mac_worker.push(s.demands.inkling > 0);
        }
        let canonical = json!({"id": plan_id, "specs": spec_json}).to_string();
        let plan_hash = encode_hex(&Sha256::digest(canonical.as_bytes()));
        Ok(PlanIndex {
            plan_id,
            plan_hash,
            computer_ids,
            id_to_node,
            definitions,
            node_kinds,
            specs,
            uses_mac_worker,
        })
    }
}

/// Validates a plan JSON stream, enforces a strict lowercase 16-hex plan ID, and durably writes
/// `{plans_dir}/{plan_id}.json` without overwriting. If `{plan_id}.json` already exists, verifies
/// byte-for-byte equality and fails closed with `InvalidData` on conflicting bytes.
pub fn persist_plan_json(plans_dir: &Path, input: impl Read) -> io::Result<String> {
    let mut given = Vec::new();
    input
        .take(MAX_PLAN_JSON_BYTES.saturating_add(1))
        .read_to_end(&mut given)?;
    if given.len() as u64 > MAX_PLAN_JSON_BYTES {
        return Err(io_error(format!(
            "plan JSON exceeds {MAX_PLAN_JSON_BYTES} byte limit"
        )));
    }
    let plan: Value = serde_json::from_slice(&given)?;
    let index = PlanIndex::from_plan_value(&plan, &CostModel::default())?;
    let plan_id = index.plan_id;
    assert!(is_valid_hex16(&plan_id));

    fs::create_dir_all(plans_dir)?;
    let target = plans_dir.join(format!("{plan_id}.json"));

    let check_existing = |path: &Path| -> io::Result<()> {
        let f = open_regular_nofollow(path)?;
        let mut existing = Vec::new();
        f.take(MAX_PLAN_JSON_BYTES.saturating_add(1))
            .read_to_end(&mut existing)?;
        if existing != given {
            return Err(invalid_data_error(format!(
                "plan {plan_id} already exists with conflicting bytes"
            )));
        }
        Ok(())
    };

    if target.symlink_metadata().is_ok() {
        check_existing(&target)?;
        return Ok(plan_id);
    }

    let seq = PLAN_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = plans_dir.join(format!(
        ".{plan_id}.json.tmp.{}.{seq}",
        std::process::id()
    ));
    let write_res = (|| -> io::Result<()> {
        let mut f = create_new_nofollow(&tmp, 0o644)?;
        f.write_all(&given)?;
        f.sync_all()
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }

    let link_res = fs::hard_link(&tmp, &target);
    let _ = fs::remove_file(&tmp);
    match link_res {
        Ok(()) => {
            fsync_dir(plans_dir)?;
            Ok(plan_id)
        }
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
            check_existing(&target)?;
            Ok(plan_id)
        }
        Err(err) => Err(err),
    }
}

// ============================================================================
// 2. Storage Port & Self-Framing Hash-Chained WAL
// ============================================================================

/// Minimal durable storage port for `PlanWal` and `BoardWal`.
pub trait WalStore {
    fn read_all(&self) -> io::Result<Vec<u8>>;
    fn read_bounded(&self, max_bytes: u64) -> io::Result<Vec<u8>> {
        let data = self.read_all()?;
        if data.len() as u64 > max_bytes {
            return Err(io_error(format!(
                "WAL exceeds size ceiling ({} > {max_bytes} bytes)",
                data.len()
            )));
        }
        Ok(data)
    }
    fn byte_len(&self) -> io::Result<u64> {
        Ok(self.read_all()?.len() as u64)
    }
    /// Fills `buf` from `offset` and returns how much there was; less than asked only at the end.
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
        read_slice_at(&self.read_all()?, offset, buf)
    }
    fn sync_only(&mut self) -> io::Result<()> {
        let len = self.read_all()?.len() as u64;
        self.truncate_and_sync(len)
    }
    fn truncate_and_sync(&mut self, len: u64) -> io::Result<()>;
    fn append_and_sync(&mut self, bytes: &[u8]) -> io::Result<()>;
    fn free_bytes(&self) -> io::Result<u64>;
    fn is_poisoned(&self) -> bool {
        false
    }
}

/// Production single-writer file-backed WAL store guarded by `flock(LOCK_EX)`.
pub struct FileWalStore {
    file: File,
    good_offset: u64,
    poisoned: bool,
}

impl Drop for FileWalStore {
    fn drop(&mut self) {
        // Explicit unlock discipline before closing fd (matches host computer lock).
        // SAFETY: self.file is a valid open descriptor owned by this store.
        unsafe {
            libc::flock(self.file.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

impl FileWalStore {
    fn lock_file(file: &File, path: &Path, nonblocking: bool) -> io::Result<()> {
        let flags = if nonblocking {
            libc::LOCK_EX | libc::LOCK_NB
        } else {
            libc::LOCK_EX
        };
        loop {
            // SAFETY: flock on a valid descriptor owned exclusively by this File.
            if unsafe { libc::flock(file.as_raw_fd(), flags) } == 0 {
                return Ok(());
            }
            let err = io::Error::last_os_error();
            match err.raw_os_error() {
                Some(code) if code == libc::EINTR => continue,
                Some(code) if nonblocking && (code == libc::EWOULDBLOCK || code == libc::EAGAIN) => {
                    return Err(io::Error::new(
                        io::ErrorKind::WouldBlock,
                        format!("WAL {} is locked by another writer", path.display()),
                    ));
                }
                _ => return Err(err),
            }
        }
    }

    fn open_with_flock(path: &Path, nonblocking: bool) -> io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .append(true)
            .create(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(path)?;
        Self::lock_file(&file, path, nonblocking)?;
        let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
        fsync_dir(parent)?;
        let good_offset = file.metadata()?.len();
        Ok(Self {
            file,
            good_offset,
            poisoned: false,
        })
    }

    /// Opens or creates a private (`0600`) WAL file under blocking `flock(LOCK_EX)` and fsyncs
    /// its parent directory. Used by resumable `init`.
    pub fn open_or_create_private(path: &Path) -> io::Result<Self> {
        use std::os::unix::fs::OpenOptionsExt;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .append(true)
            .create(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("WAL {} is not a regular file", path.display()),
            ));
        }
        Self::lock_file(&file, path, false)?;
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fsync_dir(parent)?;
        let good_offset = file.metadata()?.len();
        Ok(Self {
            file,
            good_offset,
            poisoned: false,
        })
    }

    /// Opens the WAL with blocking `flock(LOCK_EX)` (retrying only on `EINTR`).
    pub fn open(path: &Path) -> io::Result<Self> {
        Self::open_with_flock(path, false)
    }

    /// Opens the WAL with non-blocking `flock(LOCK_EX | LOCK_NB)`, failing immediately with
    /// `ErrorKind::WouldBlock` if another live coordinator holds the WAL lock.
    pub fn try_open_nonblocking(path: &Path) -> io::Result<Self> {
        Self::open_with_flock(path, true)
    }
}

/// Copies from `bytes` at `offset`, like a read of a file with that content.
pub fn read_slice_at(bytes: &[u8], offset: u64, buf: &mut [u8]) -> io::Result<usize> {
    let rest = usize::try_from(offset).ok().and_then(|o| bytes.get(o..)).unwrap_or(&[]);
    let n = rest.len().min(buf.len());
    buf[..n].copy_from_slice(&rest[..n]);
    Ok(n)
}

/// Reads until `buf` is full or the file ends.
pub fn read_file_at(file: &File, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
    let mut got = 0;
    while got < buf.len() {
        match file.read_at(&mut buf[got..], offset + got as u64) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(got)
}

/// An existing WAL that is open but not locked. Reading it can save time later under the lock but
/// decides nothing: a writer may be in the middle of an append.
pub struct UnlockedWal {
    file: File,
    path: PathBuf,
}

impl UnlockedWal {
    /// Opens an EXISTING regular WAL file WITHOUT `O_CREAT`. Fails closed (`NotFound` /
    /// `InvalidData`) if the file is missing or not a regular file.
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .append(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(path)?;
        if !file.metadata()?.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("WAL {} is not a regular file", path.display()),
            ));
        }
        Ok(Self {
            file,
            path: path.to_path_buf(),
        })
    }

    pub fn byte_len(&self) -> io::Result<u64> {
        Ok(self.file.metadata()?.len())
    }

    pub fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
        read_file_at(&self.file, offset, buf)
    }

    /// Waits for the exclusive `flock` on this same open file.
    pub fn lock(self) -> io::Result<FileWalStore> {
        FileWalStore::lock_file(&self.file, &self.path, false)?;
        let good_offset = self.file.metadata()?.len();
        Ok(FileWalStore {
            file: self.file,
            good_offset,
            poisoned: false,
        })
    }
}

impl WalStore for FileWalStore {
    fn read_all(&self) -> io::Result<Vec<u8>> {
        let len_u64 = self.file.metadata()?.len();
        let len = usize::try_from(len_u64)
            .map_err(|_| io_error("WAL exceeds addressable memory"))?;
        let mut buf = vec![0u8; len];
        let mut off = 0usize;
        while off < len {
            let n = self.file.read_at(&mut buf[off..], off as u64)?;
            if n == 0 {
                buf.truncate(off);
                break;
            }
            off += n;
        }
        Ok(buf)
    }

    fn byte_len(&self) -> io::Result<u64> {
        Ok(self.file.metadata()?.len())
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
        read_file_at(&self.file, offset, buf)
    }

    fn read_bounded(&self, max_bytes: u64) -> io::Result<Vec<u8>> {
        let len_u64 = self.file.metadata()?.len();
        if len_u64 > max_bytes {
            return Err(io_error(format!(
                "WAL exceeds size ceiling ({len_u64} > {max_bytes} bytes)"
            )));
        }
        self.read_all()
    }

    fn sync_only(&mut self) -> io::Result<()> {
        if self.poisoned {
            return Err(io_error("WAL store poisoned"));
        }
        if let Err(err) = self.file.sync_all() {
            self.poisoned = true;
            return Err(err);
        }
        Ok(())
    }

    fn truncate_and_sync(&mut self, len: u64) -> io::Result<()> {
        if self.poisoned {
            return Err(io_error("WAL store poisoned"));
        }
        self.file.set_len(len)?;
        if let Err(err) = self.file.sync_all() {
            self.poisoned = true;
            return Err(err);
        }
        if let Err(err) = self.file.seek(SeekFrom::End(0)) {
            self.poisoned = true;
            return Err(err);
        }
        self.good_offset = len;
        Ok(())
    }

    fn append_and_sync(&mut self, bytes: &[u8]) -> io::Result<()> {
        if self.poisoned {
            return Err(io_error("WAL store poisoned"));
        }
        if let Err(write_err) = self.file.write_all(bytes) {
            let rollback = self
                .file
                .set_len(self.good_offset)
                .and_then(|()| self.file.sync_all())
                .and_then(|()| self.file.seek(SeekFrom::End(0)).map(|_| ()));
            if rollback.is_err() {
                self.poisoned = true;
            }
            return Err(write_err);
        }
        if let Err(sync_err) = self.file.sync_all() {
            self.poisoned = true;
            return Err(sync_err);
        }
        self.good_offset = self.good_offset.saturating_add(bytes.len() as u64);
        Ok(())
    }

    fn free_bytes(&self) -> io::Result<u64> {
        // SAFETY: zeroed statvfs passed to fstatvfs on a valid open file descriptor.
        let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstatvfs(self.file.as_raw_fd(), &mut st) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok((st.f_bavail as u64).saturating_mul(st.f_frsize as u64))
    }

    fn is_poisoned(&self) -> bool {
        self.poisoned
    }
}

/// Every durable state transition persisted in the hash-chained WAL.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WalEvent {
    Header {
        plan_id: String,
        plan_hash: String,
        capacity: PoolCounts,
        budget_cap: u64,
        ts_ms: u64,
    },
    EpochFence {
        worker_id: String,
        epoch: u64,
        ts_ms: u64,
    },
    Admit {
        node: usize,
        node_id: String,
        attempt: u64,
        worker_epoch: u64,
        ts_ms: u64,
    },
    BindRun {
        node: usize,
        attempt: u64,
        run_name: String,
        ts_ms: u64,
    },
    Publish {
        node: usize,
        attempt: u64,
        actual_cost_micros: u64,
        artifact_hash: String,
        ts_ms: u64,
    },
    Reap {
        node: usize,
        attempt: u64,
        spent_cost_micros: u64,
        reason: String,
        ts_ms: u64,
    },
    Fail {
        node: usize,
        attempt: u64,
        spent_cost_micros: u64,
        reason: String,
        ts_ms: u64,
    },
    FailPending {
        node: usize,
        reason: String,
        ts_ms: u64,
    },
}

impl WalEvent {
    pub fn to_json(&self) -> Value {
        match self {
            WalEvent::Header {
                plan_id,
                plan_hash,
                capacity,
                budget_cap,
                ts_ms,
            } => json!({
                "type": "header",
                "plan_id": plan_id,
                "plan_hash": plan_hash,
                "capacity": pool_counts_to_json(*capacity),
                "budget_cap": budget_cap,
                "ts_ms": ts_ms,
            }),
            WalEvent::EpochFence {
                worker_id,
                epoch,
                ts_ms,
            } => json!({
                "type": "epoch_fence",
                "worker_id": worker_id,
                "epoch": epoch,
                "ts_ms": ts_ms,
            }),
            WalEvent::Admit {
                node,
                node_id,
                attempt,
                worker_epoch,
                ts_ms,
            } => json!({
                "type": "admit",
                "node": *node as u64,
                "node_id": node_id,
                "attempt": attempt,
                "worker_epoch": worker_epoch,
                "ts_ms": ts_ms,
            }),
            WalEvent::BindRun {
                node,
                attempt,
                run_name,
                ts_ms,
            } => json!({
                "type": "bind_run",
                "node": *node as u64,
                "attempt": attempt,
                "run_name": run_name,
                "ts_ms": ts_ms,
            }),
            WalEvent::Publish {
                node,
                attempt,
                actual_cost_micros,
                artifact_hash,
                ts_ms,
            } => json!({
                "type": "publish",
                "node": *node as u64,
                "attempt": attempt,
                "actual_cost_micros": actual_cost_micros,
                "artifact_hash": artifact_hash,
                "ts_ms": ts_ms,
            }),
            WalEvent::Reap {
                node,
                attempt,
                spent_cost_micros,
                reason,
                ts_ms,
            } => json!({
                "type": "reap",
                "node": *node as u64,
                "attempt": attempt,
                "spent_cost_micros": spent_cost_micros,
                "reason": reason,
                "ts_ms": ts_ms,
            }),
            WalEvent::Fail {
                node,
                attempt,
                spent_cost_micros,
                reason,
                ts_ms,
            } => json!({
                "type": "fail",
                "node": *node as u64,
                "attempt": attempt,
                "spent_cost_micros": spent_cost_micros,
                "reason": reason,
                "ts_ms": ts_ms,
            }),
            WalEvent::FailPending {
                node,
                reason,
                ts_ms,
            } => json!({
                "type": "fail_pending",
                "node": *node as u64,
                "reason": reason,
                "ts_ms": ts_ms,
            }),
        }
    }

    pub fn from_json(v: &Value) -> io::Result<Self> {
        let o = v
            .as_object()
            .ok_or_else(|| invalid_data_error("WAL event must be a JSON object"))?;
        let get_str = |k: &str| -> io::Result<String> {
            o.get(k)
                .and_then(Value::as_str)
                .map(str::to_owned)
                .ok_or_else(|| invalid_data_error(format!("WAL event missing string field '{k}'")))
        };
        let get_u64 = |k: &str| -> io::Result<u64> {
            o.get(k)
                .and_then(Value::as_u64)
                .ok_or_else(|| invalid_data_error(format!("WAL event missing u64 field '{k}'")))
        };
        let get_usize = |k: &str| -> io::Result<usize> {
            usize::try_from(get_u64(k)?)
                .map_err(|_| invalid_data_error(format!("WAL event field '{k}' overflows usize")))
        };

        match o.get("type").and_then(Value::as_str) {
            Some("header") => Ok(WalEvent::Header {
                plan_id: get_str("plan_id")?,
                plan_hash: get_str("plan_hash")?,
                capacity: pool_counts_from_json(
                    o.get("capacity")
                        .ok_or_else(|| invalid_data_error("header missing capacity"))?,
                )?,
                budget_cap: get_u64("budget_cap")?,
                ts_ms: get_u64("ts_ms")?,
            }),
            Some("epoch_fence") => Ok(WalEvent::EpochFence {
                worker_id: get_str("worker_id")?,
                epoch: get_u64("epoch")?,
                ts_ms: get_u64("ts_ms")?,
            }),
            Some("admit") => Ok(WalEvent::Admit {
                node: get_usize("node")?,
                node_id: get_str("node_id")?,
                attempt: get_u64("attempt")?,
                worker_epoch: get_u64("worker_epoch")?,
                ts_ms: get_u64("ts_ms")?,
            }),
            Some("bind_run") => Ok(WalEvent::BindRun {
                node: get_usize("node")?,
                attempt: get_u64("attempt")?,
                run_name: get_str("run_name")?,
                ts_ms: get_u64("ts_ms")?,
            }),
            Some("publish") => Ok(WalEvent::Publish {
                node: get_usize("node")?,
                attempt: get_u64("attempt")?,
                actual_cost_micros: get_u64("actual_cost_micros")?,
                artifact_hash: get_str("artifact_hash")?,
                ts_ms: get_u64("ts_ms")?,
            }),
            Some("reap") => Ok(WalEvent::Reap {
                node: get_usize("node")?,
                attempt: get_u64("attempt")?,
                spent_cost_micros: get_u64("spent_cost_micros")?,
                reason: get_str("reason")?,
                ts_ms: get_u64("ts_ms")?,
            }),
            Some("fail") => Ok(WalEvent::Fail {
                node: get_usize("node")?,
                attempt: get_u64("attempt")?,
                spent_cost_micros: get_u64("spent_cost_micros")?,
                reason: get_str("reason")?,
                ts_ms: get_u64("ts_ms")?,
            }),
            Some("fail_pending") => Ok(WalEvent::FailPending {
                node: get_usize("node")?,
                reason: get_str("reason")?,
                ts_ms: get_u64("ts_ms")?,
            }),
            other => Err(invalid_data_error(format!(
                "unknown WAL event type: {other:?}"
            ))),
        }
    }
}

/// Per-active-node metadata reconstructed from WAL and maintained in memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveAttemptMeta {
    pub attempt: u64,
    pub worker_epoch: u64,
    pub run_name: Option<String>,
}

/// Header & active-attempt metadata inspected under an already-acquired `WalStore` lock.
#[derive(Clone, Debug)]
pub struct ExistingWalState {
    pub capacity: PoolCounts,
    pub budget_cap: u64,
    pub active_meta: BTreeMap<usize, ActiveAttemptMeta>,
    pub worker_epochs: BTreeMap<String, u64>,
    pub replayed_events: u64,
}

/// Result of opening or recovering a `PlanWal`.
pub struct WalRecovery<S: WalStore> {
    pub wal: PlanWal<S>,
    pub core: PlanCore,
    pub active_meta: BTreeMap<usize, ActiveAttemptMeta>,
    pub worker_epochs: BTreeMap<String, u64>,
    pub published_hashes: BTreeMap<usize, String>,
    pub retry_counts: Vec<u32>,
    pub replayed_events: u64,
    pub truncated_bytes: u64,
}

/// Summary returned by read-only WAL verification (`verify_wal_bytes`).
#[derive(Clone, Debug)]
pub struct WalVerifySummary {
    pub plan_id: String,
    pub plan_hash: String,
    pub events: u64,
    pub truncated_tail_bytes: u64,
    pub last_hash: String,
    pub published: usize,
    pub active: usize,
    pub failed: usize,
    pub pending: usize,
    pub budget_spent: u64,
    pub budget_reserved: u64,
    pub budget_cap: u64,
    pub next_attempt: u64,
}

struct ReplayOutput {
    core: PlanCore,
    active_meta: BTreeMap<usize, ActiveAttemptMeta>,
    worker_epochs: BTreeMap<String, u64>,
    published_hashes: BTreeMap<usize, String>,
    retry_counts: Vec<u32>,
    next_seq: u64,
    last_hash: [u8; 32],
    good_offset: u64,
    truncated_bytes: u64,
}

fn hash_record(seq: u64, prev: &[u8; 32], canonical_ev: &str) -> [u8; 32] {
    sha256_length_prefixed(&[&seq.to_le_bytes(), prev, canonical_ev.as_bytes()])
}

fn encode_record(seq: u64, prev: &[u8; 32], ev: &WalEvent) -> (String, [u8; 32]) {
    let ev_val = ev.to_json();
    let canonical_ev = ev_val.to_string();
    let hash = hash_record(seq, prev, &canonical_ev);
    let envelope = json!({
        "seq": seq,
        "prev": encode_hex(prev),
        "hash": encode_hex(&hash),
        "ev": ev_val,
    });
    (format!("{envelope}\n"), hash)
}

fn replay_raw(raw: &[u8], plan: &PlanIndex) -> io::Result<Option<ReplayOutput>> {
    let mut good_offset = 0u64;
    let mut truncated_bytes = 0u64;
    let mut expected_seq = 0u64;
    let mut expected_prev = WAL_GENESIS_PREV_HASH;

    let mut core_opt: Option<PlanCore> = None;
    let mut active_meta: BTreeMap<usize, ActiveAttemptMeta> = BTreeMap::new();
    let mut worker_epochs: BTreeMap<String, u64> = BTreeMap::new();
    let mut published_hashes: BTreeMap<usize, String> = BTreeMap::new();
    let mut retry_counts = vec![0u32; plan.specs.len()];

    for chunk in raw.split_inclusive(|&b| b == b'\n') {
        if !chunk.ends_with(b"\n") {
            truncated_bytes = chunk.len() as u64;
            break;
        }
        let line = std::str::from_utf8(chunk).map_err(|e| {
            invalid_data_error(format!(
                "WAL line seq {expected_seq} is not valid UTF-8: {e}"
            ))
        })?;
        let env_val: Value = serde_json::from_str(line).map_err(|e| {
            invalid_data_error(format!("WAL line seq {expected_seq} is invalid JSON: {e}"))
        })?;
        let env_obj = env_val.as_object().ok_or_else(|| {
            invalid_data_error(format!("WAL line seq {expected_seq} must be a JSON object"))
        })?;

        let seq = env_obj
            .get("seq")
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                invalid_data_error(format!("WAL line seq {expected_seq} missing u64 seq"))
            })?;
        if seq != expected_seq {
            return Err(invalid_data_error(format!(
                "WAL sequence mismatch: expected {expected_seq}, got {seq}"
            )));
        }

        let prev_str = env_obj
            .get("prev")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid_data_error(format!("WAL line seq {seq} missing prev hash")))?;
        let prev_bytes = decode_hex_32(prev_str).ok_or_else(|| {
            invalid_data_error(format!("WAL line seq {seq} has malformed prev hash"))
        })?;
        if prev_bytes != expected_prev {
            return Err(invalid_data_error(format!(
                "WAL prev hash mismatch at seq {seq}: expected {}, got {prev_str}",
                encode_hex(&expected_prev)
            )));
        }

        let hash_str = env_obj
            .get("hash")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid_data_error(format!("WAL line seq {seq} missing hash")))?;
        let hash_bytes = decode_hex_32(hash_str).ok_or_else(|| {
            invalid_data_error(format!("WAL line seq {seq} has malformed hash"))
        })?;

        let ev_val = env_obj
            .get("ev")
            .ok_or_else(|| invalid_data_error(format!("WAL line seq {seq} missing ev")))?;
        let canonical_ev = ev_val.to_string();
        let computed = hash_record(seq, &expected_prev, &canonical_ev);
        if hash_bytes != computed {
            return Err(invalid_data_error(format!(
                "WAL hash mismatch at seq {seq}: expected {}, got {hash_str}",
                encode_hex(&computed)
            )));
        }

        let ev = WalEvent::from_json(ev_val)?;
        match ev {
            WalEvent::Header {
                plan_id,
                plan_hash,
                capacity,
                budget_cap,
                ..
            } => {
                if seq != 0 || core_opt.is_some() {
                    return Err(invalid_data_error("WAL Header may only appear at seq 0"));
                }
                if plan_id != plan.plan_id {
                    return Err(invalid_data_error(format!(
                        "WAL plan_id mismatch: expected {}, got {plan_id}",
                        plan.plan_id
                    )));
                }
                if plan_hash != plan.plan_hash {
                    return Err(invalid_data_error(format!(
                        "WAL plan_hash mismatch: expected {}, got {plan_hash}",
                        plan.plan_hash
                    )));
                }
                let core = PlanCore::new(plan.specs.clone(), capacity, budget_cap)
                    .ok_or_else(|| invalid_data_error("PlanCore rejected plan specs from WAL Header"))?;
                core_opt = Some(core);
            }
            other => {
                let core = core_opt
                    .as_mut()
                    .ok_or_else(|| invalid_data_error("WAL missing Header at seq 0"))?;
                match other {
                    WalEvent::EpochFence {
                        worker_id, epoch, ..
                    } => {
                        let prev_epoch = worker_epochs.get(&worker_id).copied().unwrap_or(0);
                        if epoch <= prev_epoch {
                            return Err(invalid_data_error(format!(
                                "WAL EpochFence for '{worker_id}' not strictly monotonic: {epoch} <= {prev_epoch}"
                            )));
                        }
                        worker_epochs.insert(worker_id, epoch);
                    }
                    WalEvent::Admit {
                        node,
                        node_id,
                        attempt,
                        worker_epoch,
                        ..
                    } => {
                        if node >= plan.computer_ids.len() || plan.computer_ids[node] != node_id {
                            return Err(invalid_data_error(format!(
                                "WAL Admit node {node} / node_id '{node_id}' mismatch at seq {seq}"
                            )));
                        }
                        match core.admit(node) {
                            Some(a) if a == attempt => {
                                active_meta.insert(
                                    node,
                                    ActiveAttemptMeta {
                                        attempt,
                                        worker_epoch,
                                        run_name: None,
                                    },
                                );
                            }
                            other => {
                                return Err(invalid_data_error(format!(
                                    "WAL Admit rejected by PlanCore at seq {seq}: node {node} expected attempt {attempt}, got {other:?}"
                                )));
                            }
                        }
                    }
                    WalEvent::BindRun {
                        node,
                        attempt,
                        run_name,
                        ..
                    } => {
                        if node >= core.len() || core.state(node) != (NodeState::Active { attempt }) {
                            return Err(invalid_data_error(format!(
                                "WAL BindRun at seq {seq} for inactive node {node} attempt {attempt}"
                            )));
                        }
                        let meta = active_meta.get_mut(&node).ok_or_else(|| {
                            invalid_data_error(format!("WAL BindRun at seq {seq} missing active_meta"))
                        })?;
                        if meta.attempt != attempt {
                            return Err(invalid_data_error(format!(
                                "WAL BindRun at seq {seq} attempt mismatch"
                            )));
                        }
                        meta.run_name = Some(run_name);
                    }
                    WalEvent::Publish {
                        node,
                        attempt,
                        actual_cost_micros,
                        artifact_hash,
                        ..
                    } => {
                        if !core.publish(node, attempt, actual_cost_micros) {
                            return Err(invalid_data_error(format!(
                                "WAL Publish rejected by PlanCore at seq {seq}: node {node} attempt {attempt}"
                            )));
                        }
                        active_meta.remove(&node);
                        published_hashes.insert(node, artifact_hash);
                    }
                    WalEvent::Reap {
                        node,
                        attempt,
                        spent_cost_micros,
                        reason,
                        ..
                    } => {
                        if !core.reap(node, attempt, spent_cost_micros) {
                            return Err(invalid_data_error(format!(
                                "WAL Reap rejected by PlanCore at seq {seq}: node {node} attempt {attempt}"
                            )));
                        }
                        active_meta.remove(&node);
                        if uses_retry(&reason) {
                            retry_counts[node] = retry_counts[node].saturating_add(1);
                        }
                    }
                    WalEvent::Fail {
                        node,
                        attempt,
                        spent_cost_micros,
                        ..
                    } => {
                        if !core.fail(node, attempt, spent_cost_micros) {
                            return Err(invalid_data_error(format!(
                                "WAL Fail rejected by PlanCore at seq {seq}: node {node} attempt {attempt}"
                            )));
                        }
                        active_meta.remove(&node);
                    }
                    WalEvent::FailPending { node, .. } => {
                        if !core.fail_pending(node) {
                            return Err(invalid_data_error(format!(
                                "WAL FailPending rejected by PlanCore at seq {seq}: node {node}"
                            )));
                        }
                    }
                    WalEvent::Header { .. } => unreachable!(),
                }
            }
        }

        good_offset += chunk.len() as u64;
        expected_seq += 1;
        expected_prev = computed;
    }

    match core_opt {
        Some(core) => Ok(Some(ReplayOutput {
            core,
            active_meta,
            worker_epochs,
            published_hashes,
            retry_counts,
            next_seq: expected_seq,
            last_hash: expected_prev,
            good_offset,
            truncated_bytes,
        })),
        None => Ok(None),
    }
}

/// Self-framing hash-chained WAL bound to a `WalStore`.
pub struct PlanWal<S: WalStore> {
    store: S,
    next_seq: u64,
    last_hash: [u8; 32],
    poisoned: bool,
}

impl<S: WalStore> PlanWal<S> {
    /// Inspects an existing WAL's header and active attempts strictly AFTER acquiring the
    /// `WalStore` lock (read-only; makes zero modifications to the store).
    pub fn inspect_existing_locked(
        store: &S,
        plan: &PlanIndex,
    ) -> io::Result<Option<ExistingWalState>> {
        let raw = store.read_all()?;
        Ok(replay_raw(&raw, plan)?.map(|out| ExistingWalState {
            capacity: out.core.capacity(),
            budget_cap: out.core.budget_cap(),
            active_meta: out.active_meta,
            worker_epochs: out.worker_epochs,
            replayed_events: out.next_seq,
        }))
    }

    /// Opens an existing WAL (verifying every hash-chained record and truncating any torn trailing
    /// partial line) or initializes a fresh WAL by appending and fsyncing `WalEvent::Header`.
    pub fn open_or_create(
        mut store: S,
        plan: &PlanIndex,
        capacity: PoolCounts,
        budget_cap: u64,
        now_ms: u64,
    ) -> io::Result<WalRecovery<S>> {
        let raw = store.read_all()?;
        match replay_raw(&raw, plan)? {
            Some(out) => {
                if out.truncated_bytes > 0 {
                    store.truncate_and_sync(out.good_offset)?;
                } else {
                    // A complete BindRun may have reached the page cache but not disk.
                    store.sync_only()?;
                }
                let poisoned = store.is_poisoned();
                let wal = PlanWal {
                    store,
                    next_seq: out.next_seq,
                    last_hash: out.last_hash,
                    poisoned,
                };
                Ok(WalRecovery {
                    wal,
                    core: out.core,
                    active_meta: out.active_meta,
                    worker_epochs: out.worker_epochs,
                    published_hashes: out.published_hashes,
                    retry_counts: out.retry_counts,
                    replayed_events: out.next_seq,
                    truncated_bytes: out.truncated_bytes,
                })
            }
            None => {
                let truncated_bytes = raw.len() as u64;
                if truncated_bytes > 0 {
                    store.truncate_and_sync(0)?;
                }
                let core = PlanCore::new(plan.specs.clone(), capacity, budget_cap)
                    .ok_or_else(|| io_error("PlanCore rejected plan specs"))?;
                let poisoned = store.is_poisoned();
                let mut wal = PlanWal {
                    store,
                    next_seq: 0,
                    last_hash: WAL_GENESIS_PREV_HASH,
                    poisoned,
                };
                wal.append(&WalEvent::Header {
                    plan_id: plan.plan_id.clone(),
                    plan_hash: plan.plan_hash.clone(),
                    capacity,
                    budget_cap,
                    ts_ms: now_ms,
                })?;
                Ok(WalRecovery {
                    wal,
                    core,
                    active_meta: BTreeMap::new(),
                    worker_epochs: BTreeMap::new(),
                    published_hashes: BTreeMap::new(),
                    retry_counts: vec![0u32; plan.specs.len()],
                    replayed_events: 0,
                    truncated_bytes,
                })
            }
        }
    }

    /// Appends and fsyncs a single hash-chained event. Advances `next_seq` and `last_hash` ONLY on `Ok(())`.
    pub fn append(&mut self, ev: &WalEvent) -> io::Result<()> {
        if self.poisoned || self.store.is_poisoned() {
            self.poisoned = true;
            return Err(io_error("WAL writer poisoned; reopen and recover"));
        }
        let (line, hash) = encode_record(self.next_seq, &self.last_hash, ev);
        if let Err(err) = self.store.append_and_sync(line.as_bytes()) {
            if self.store.is_poisoned() || err.kind() != io::ErrorKind::StorageFull {
                self.poisoned = true;
            }
            return Err(err);
        }
        self.next_seq += 1;
        self.last_hash = hash;
        Ok(())
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned || self.store.is_poisoned()
    }
    pub fn seq(&self) -> u64 {
        self.next_seq
    }
    pub fn last_hash_hex(&self) -> String {
        encode_hex(&self.last_hash)
    }
    pub fn store(&self) -> &S {
        &self.store
    }
    pub fn store_mut(&mut self) -> &mut S {
        &mut self.store
    }
    pub fn free_bytes(&self) -> io::Result<u64> {
        self.store.free_bytes()
    }
}

/// Strictly read-only WAL verification against a `PlanIndex`.
pub fn verify_wal_bytes(raw: &[u8], plan: &PlanIndex) -> io::Result<WalVerifySummary> {
    let out = replay_raw(raw, plan)?
        .ok_or_else(|| invalid_data_error("WAL contains no complete records (missing Header)"))?;
    let (mut published, mut active, mut failed, mut pending) = (0, 0, 0, 0);
    for i in 0..out.core.len() {
        match out.core.state(i) {
            NodeState::Published { .. } => published += 1,
            NodeState::Active { .. } => active += 1,
            NodeState::Failed { .. } => failed += 1,
            NodeState::Pending => pending += 1,
        }
    }
    Ok(WalVerifySummary {
        plan_id: plan.plan_id.clone(),
        plan_hash: plan.plan_hash.clone(),
        events: out.next_seq,
        truncated_tail_bytes: out.truncated_bytes,
        last_hash: encode_hex(&out.last_hash),
        published,
        active,
        failed,
        pending,
        budget_spent: out.core.budget_spent(),
        budget_reserved: out.core.budget_reserved(),
        budget_cap: out.core.budget_cap(),
        next_attempt: out.core.next_attempt(),
    })
}

/// Read-only CLI entrypoint for `wal-verify PLAN WAL`.
pub fn run_wal_verify(plan_path: &str, wal_path: &str) -> io::Result<()> {
    let plan_val: Value = serde_json::from_slice(&fs::read(plan_path)?)?;
    let plan = PlanIndex::from_plan_value(&plan_val, &CostModel::default())?;
    let raw = fs::read(wal_path)?;
    let s = verify_wal_bytes(&raw, &plan)?;
    println!(
        "{}",
        json!({
            "plan_id": s.plan_id,
            "plan_hash": s.plan_hash,
            "events": s.events,
            "truncated_tail_bytes": s.truncated_tail_bytes,
            "last_hash": s.last_hash,
            "published": s.published,
            "active": s.active,
            "failed": s.failed,
            "pending": s.pending,
            "budget_spent": s.budget_spent,
            "budget_reserved": s.budget_reserved,
            "budget_cap": s.budget_cap,
            "next_attempt": s.next_attempt,
        })
    );
    Ok(())
}

// ============================================================================
// 3. Host Port (HostAdapter) & MetricsSink
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveUnit {
    pub node: usize,
    pub attempt: u64,
    pub worker_epoch: u64,
    pub run_name: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExitManifestDigest {
    pub cost_micros: u64,
    pub artifact_hash: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HostSnapshot {
    pub live_units: Vec<LiveUnit>,
    pub completed_artifacts: BTreeMap<(usize, u64), ExitManifestDigest>,
    /// Attempts whose computer went off, and that someone else has turned on since.
    pub taken: BTreeSet<(usize, u64)>,
    /// Verified interruption before the first board Open, possibly after BindRun.
    pub pre_open: BTreeSet<(usize, u64)>,
}

/// One admitted attempt for the host to launch.
#[derive(Clone, Copy, Debug)]
pub struct Launch<'a> {
    pub plan_id: &'a str,
    pub node: usize,
    pub attempt: u64,
    pub worker_epoch: u64,
    pub definition: &'a Value,
}

/// How a launch ended: the run now bound to the attempt, or why there is none. The run may be off, if
/// all it was asked had ended before. `WouldBlock` means the host has no room now, not a failure.
#[derive(Debug)]
pub struct Launched {
    pub node: usize,
    pub attempt: u64,
    pub run: io::Result<String>,
}

/// An attempt that ended while nobody watched, in a way that trying again can't undo.
#[derive(Clone, Debug)]
pub struct TerminalFailure {
    pub reason: String,
    pub cost_micros: u64,
}

/// Side-effect boundary for probing, starting, and stopping attempt units.
pub trait HostAdapter {
    fn probe_state(&mut self, plan_id: &str) -> io::Result<HostSnapshot>;
    /// Optional report of attempts that terminated with an irreversible agent failure or power-cut
    /// `Unknown` outcome so startup reconciliation marks them `Failed` instead of retrying.
    fn probe_terminal_failures(
        &mut self,
        _plan_id: &str,
    ) -> io::Result<BTreeMap<(usize, u64), TerminalFailure>> {
        Ok(BTreeMap::new())
    }
    /// Begins a launch and returns at once. Launches run side by side and end in any order.
    fn begin_launch(&mut self, launch: Launch<'_>);
    /// The launches that ended since the last call, each exactly once.
    fn take_launched(&mut self) -> Vec<Launched>;
    /// Returns once the computer of this attempt is off, which it may be already.
    fn stop_attempt(&mut self, plan_id: &str, node: usize, attempt: u64) -> io::Result<()>;
}

/// Sink for structured 6-stage funnel and runtime-guard telemetry events.
pub trait MetricsSink {
    fn emit(&mut self, event: Value);
}

/// Append-only JSONL file sink for production metrics.
pub struct FileMetricsSink {
    file: File,
}

impl FileMetricsSink {
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(path)?;
        Ok(Self { file })
    }
}

impl MetricsSink for FileMetricsSink {
    fn emit(&mut self, event: Value) {
        let _ = writeln!(self.file, "{event}");
    }
}

/// In-memory metrics sink for unit tests and deterministic simulation.
#[derive(Clone, Debug, Default)]
pub struct VecMetricsSink {
    pub events: Vec<Value>,
}

impl MetricsSink for VecMetricsSink {
    fn emit(&mut self, event: Value) {
        self.events.push(event);
    }
}

// ============================================================================
// 4. EngineConfig, ProviderGuard, Reports, and Engine<S, H, M>
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineConfig {
    pub capacity: PoolCounts,
    pub budget_cap: u64,
    /// For attempts that failed without doing any work: a failed launch, or a computer found gone after
    /// a restart. What an agent did is never tried again.
    pub max_retries: u32,
    pub disk_floor_bytes: u64,
    pub disk_resume_bytes: u64,
    pub backoff_base_ms: u64,
    pub backoff_max_ms: u64,
    pub mac_worker_id: String,
    /// Most attempts being launched at once, so also the most one crash can leave half launched.
    pub launch_width: usize,
    /// How long nodes wait after the host had no room, before one of them asks again. They wait no
    /// longer once a computer has ended.
    pub no_room_retry_ms: u64,
    /// How long to leave a computer alone that someone else has on.
    pub busy_retry_ms: u64,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            capacity: PoolCounts {
                vm_ram: 64 * 1024,
                claude: 8,
                codex: 8,
                agy: 8,
                inkling: 1,
            },
            budget_cap: 100_000_000,
            max_retries: 2,
            disk_floor_bytes: 2 << 30,
            disk_resume_bytes: 4 << 30,
            backoff_base_ms: 1_000,
            backoff_max_ms: 60_000,
            mac_worker_id: "mac".to_owned(),
            launch_width: 16,
            no_room_retry_ms: 1_000,
            busy_retry_ms: 5_000,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ProviderBackoff {
    streak: u32,
    paused_until_ms: Option<u64>,
}

/// Per-provider exponential backoff tracker.
#[derive(Clone, Debug, Default)]
pub struct ProviderGuard {
    pools: BTreeMap<Pool, ProviderBackoff>,
}

impl ProviderGuard {
    fn on_rate_limit(
        &mut self,
        pool: Pool,
        base_ms: u64,
        max_ms: u64,
        jitter_ms: u64,
        now_ms: u64,
    ) -> (u32, u64) {
        let entry = self.pools.entry(pool).or_default();
        entry.streak = entry.streak.saturating_add(1);
        let shift = entry.streak.saturating_sub(1).min(30);
        let exp = base_ms.saturating_mul(1u64 << shift).min(max_ms);
        let until = now_ms.saturating_add(exp.saturating_add(jitter_ms));
        let effective = entry.paused_until_ms.map_or(until, |prev| prev.max(until));
        entry.paused_until_ms = Some(effective);
        (entry.streak, effective)
    }

    fn on_success(&mut self, pool: Pool) {
        if let Some(entry) = self.pools.get_mut(&pool) {
            entry.streak = 0;
        }
    }

    fn take_expired(&mut self, now_ms: u64) -> Vec<Pool> {
        let mut ready = Vec::new();
        for (&pool, entry) in &mut self.pools {
            if entry.paused_until_ms.is_some_and(|until| now_ms >= until) {
                entry.paused_until_ms = None;
                ready.push(pool);
            }
        }
        ready
    }

    fn is_paused(&self, pool: Pool) -> bool {
        self.pools
            .get(&pool)
            .is_some_and(|e| e.paused_until_ms.is_some())
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReconcileReport {
    pub replayed_events: u64,
    pub truncated_bytes: u64,
    pub published_from_artifacts: usize,
    pub kept_active: usize,
    pub reaped: usize,
    pub failed: usize,
    pub cascaded_failed: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TickReport {
    pub unpaused_pools: usize,
    pub admitted: usize,
    pub spawn_failed: usize,
    pub cascaded_failed: usize,
}

/// Deferred release recorded when an active attempt needs WAL-backed Reap/Fail retried on the next tick.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingRelease {
    pub node: usize,
    pub attempt: u64,
    pub spent_cost_micros: u64,
    pub retryable: bool,
    pub reason: String,
}

/// The host had no room for a computer of `ram_mb`. Smaller ones may still fit, so they are launched
/// all the same; of those as large or larger, one at a time asks again. They take turns, because it
/// may be something else than `ram_mb` that one of them has no room for.
#[derive(Clone, Debug)]
struct NoRoom {
    ram_mb: u64,
    /// Where in the plan to start looking for the next to ask.
    next_to_ask: usize,
    ask_again_at_ms: u64,
    asking: Option<(usize, u64)>,
}

enum ReleaseOutcome {
    /// Not released: its computer couldn't be turned off.
    StillOn,
    Reaped,
    Failed { cascaded: usize },
}

/// Deterministic plan execution engine wrapping `rules::PlanCore`, `PlanWal`, `HostAdapter`, and `MetricsSink`.
pub struct Engine<S: WalStore, H: HostAdapter, M: MetricsSink> {
    plan: PlanIndex,
    wal: PlanWal<S>,
    core: PlanCore,
    host: H,
    metrics: M,
    config: EngineConfig,
    active_meta: BTreeMap<usize, ActiveAttemptMeta>,
    worker_epochs: BTreeMap<String, u64>,
    published_hashes: BTreeMap<usize, String>,
    retry_counts: Vec<u32>,
    provider_guard: ProviderGuard,
    disk_low: bool,
    queued_emitted: Vec<bool>,
    stale_replies_rejected: u64,
    /// Nodes whose computer someone else has on, and when to ask again.
    busy: BTreeMap<usize, u64>,
    unbound_runs: BTreeMap<(usize, u64), String>,
    pending_releases: BTreeMap<(usize, u64), PendingRelease>,
    reconcile_report: ReconcileReport,
    /// Active attempts whose launch hasn't ended. The host may be doing anything for them, so they are
    /// neither stopped nor released before it says how it went.
    launching: BTreeSet<(usize, u64)>,
    no_room: Option<NoRoom>,
}

impl<S: WalStore, H: HostAdapter, M: MetricsSink> Engine<S, H, M> {
    /// Opens or recovers the WAL, builds the engine, and immediately reconciles against host state.
    pub fn open(
        plan: PlanIndex,
        store: S,
        host: H,
        metrics: M,
        config: EngineConfig,
        now_ms: u64,
    ) -> io::Result<Self> {
        if config.disk_resume_bytes < config.disk_floor_bytes {
            return Err(io_error("disk_resume_bytes must be >= disk_floor_bytes"));
        }
        if config.launch_width == 0 {
            return Err(io_error("launch_width must be > 0"));
        }
        if config.no_room_retry_ms == 0 {
            return Err(io_error("no_room_retry_ms must be > 0"));
        }
        if config.busy_retry_ms == 0 {
            return Err(io_error("busy_retry_ms must be > 0"));
        }
        if config.backoff_base_ms > config.backoff_max_ms {
            return Err(io_error("backoff_base_ms must be <= backoff_max_ms"));
        }
        let rec =
            PlanWal::open_or_create(store, &plan, config.capacity, config.budget_cap, now_ms)?;
        if rec.replayed_events > 0
            && (rec.core.capacity() != config.capacity
                || rec.core.budget_cap() != config.budget_cap)
        {
            return Err(invalid_data_error(format!(
                "WAL config mismatch: WAL has capacity={:?} budget_cap={}, config has capacity={:?} budget_cap={}",
                rec.core.capacity(),
                rec.core.budget_cap(),
                config.capacity,
                config.budget_cap,
            )));
        }
        let n = plan.specs.len();
        let queued_emitted = (0..n)
            .map(|i| !matches!(rec.core.state(i), NodeState::Pending))
            .collect();
        let initial_replayed = rec.replayed_events;
        let initial_truncated = rec.truncated_bytes;

        let mut engine = Self {
            plan,
            wal: rec.wal,
            core: rec.core,
            host,
            metrics,
            config,
            active_meta: rec.active_meta,
            worker_epochs: rec.worker_epochs,
            published_hashes: rec.published_hashes,
            retry_counts: rec.retry_counts,
            provider_guard: ProviderGuard::default(),
            disk_low: false,
            queued_emitted,
            stale_replies_rejected: 0,
            busy: BTreeMap::new(),
            unbound_runs: BTreeMap::new(),
            pending_releases: BTreeMap::new(),
            reconcile_report: ReconcileReport {
                replayed_events: initial_replayed,
                truncated_bytes: initial_truncated,
                ..ReconcileReport::default()
            },
            launching: BTreeSet::new(),
            no_room: None,
        };
        let mut report = engine.reconcile_on_startup(now_ms)?;
        report.replayed_events = initial_replayed;
        report.truncated_bytes = initial_truncated;
        engine.reconcile_report = report;
        Ok(engine)
    }

    /// Reconciles WAL-recovered `Active` attempts against live host units and verified artifacts.
    pub fn reconcile_on_startup(&mut self, now_ms: u64) -> io::Result<ReconcileReport> {
        let snap = self.host.probe_state(&self.plan.plan_id)?;
        let terminal_failures = self.host.probe_terminal_failures(&self.plan.plan_id)?;
        let mut report = ReconcileReport {
            replayed_events: self.reconcile_report.replayed_events,
            truncated_bytes: self.reconcile_report.truncated_bytes,
            ..ReconcileReport::default()
        };

        let current_mac_epoch = self.worker_epoch(&self.config.mac_worker_id);

        let active_nodes: Vec<(usize, u64)> = (0..self.core.len())
            .filter_map(|i| match self.core.state(i) {
                NodeState::Active { attempt } => Some((i, attempt)),
                _ => None,
            })
            .collect();

        for (node, attempt) in active_nodes {
            if let Some(art) = snap.completed_artifacts.get(&(node, attempt)) {
                let (cost, hash) = (art.cost_micros, &art.artifact_hash);
                if !self.publish_verified_artifact(node, attempt, cost, hash, now_ms)? {
                    return Err(still_on(node, attempt));
                }
                report.published_from_artifacts += 1;
                continue;
            }
            if let Some(TerminalFailure { reason, cost_micros }) =
                terminal_failures.get(&(node, attempt))
            {
                match self.reap_or_fail_active(node, attempt, *cost_micros, false, reason, now_ms)? {
                    ReleaseOutcome::StillOn => {}
                    ReleaseOutcome::Reaped => report.reaped += 1,
                    ReleaseOutcome::Failed { cascaded } => {
                        report.failed += 1;
                        report.cascaded_failed += cascaded;
                    }
                }
                continue;
            }

            let matching_live: Vec<&LiveUnit> = snap
                .live_units
                .iter()
                .filter(|u| u.node == node && u.attempt == attempt)
                .filter(|u| match &self.plan.node_kinds[node] {
                    NodeKind::Computer => true,
                    NodeKind::Board(b) => u.run_name == b.group16
                        && self.active_meta.get(&node).and_then(|m| m.run_name.as_ref()) == Some(&b.group16),
                })
                .collect();

            let meta_epoch_ok = !self.plan.uses_mac_worker[node]
                || self
                    .active_meta
                    .get(&node)
                    .is_none_or(|m| m.worker_epoch == current_mac_epoch);

            if let Some(unit) = matching_live.iter().copied().find(|u| {
                !self.plan.uses_mac_worker[node]
                    || (u.worker_epoch == current_mac_epoch && meta_epoch_ok)
            }) {
                let already_bound = self
                    .active_meta
                    .get(&node)
                    .and_then(|m| m.run_name.as_deref())
                    == Some(unit.run_name.as_str());
                if !already_bound {
                    self.wal.append(&WalEvent::BindRun {
                        node,
                        attempt,
                        run_name: unit.run_name.clone(),
                        ts_ms: now_ms,
                    })?;
                }
                let entry = self.active_meta.entry(node).or_insert(ActiveAttemptMeta {
                    attempt,
                    worker_epoch: unit.worker_epoch,
                    run_name: None,
                });
                entry.run_name = Some(unit.run_name.clone());
                report.kept_active += 1;
                continue;
            }

            let saw_stale_epoch = !matching_live.is_empty();
            if saw_stale_epoch && self.is_off(node, attempt, now_ms) {
                let post_stop_snap = self.host.probe_state(&self.plan.plan_id)?;
                if let Some(art) = post_stop_snap.completed_artifacts.get(&(node, attempt)) {
                    let (cost, hash) = (art.cost_micros, &art.artifact_hash);
                    if !self.publish_verified_artifact(node, attempt, cost, hash, now_ms)? {
                        return Err(still_on(node, attempt));
                    }
                    report.published_from_artifacts += 1;
                    continue;
                }
            }
            let reason = if saw_stale_epoch {
                "reconcile_stale_epoch"
            } else if snap.taken.contains(&(node, attempt)) {
                BUSY
            } else if snap.pre_open.contains(&(node, attempt))
                || self.active_meta.get(&node).is_none_or(|m| m.run_name.is_none())
            {
                LAUNCH_CUT_OFF
            } else {
                "reconcile_missing_unit"
            };
            match self.reap_or_fail_active(node, attempt, 0, true, reason, now_ms)? {
                ReleaseOutcome::StillOn => {}
                ReleaseOutcome::Reaped => report.reaped += 1,
                ReleaseOutcome::Failed { cascaded } => {
                    report.failed += 1;
                    report.cascaded_failed += cascaded;
                }
            }
        }

        report.cascaded_failed += self.cascade_failed_parents(now_ms)?;

        self.emit_guard(
            "wal_recovered",
            now_ms,
            json!({
                "replayed_events": report.replayed_events,
                "truncated_bytes": report.truncated_bytes,
                "published_from_artifacts": report.published_from_artifacts,
                "kept_active": report.kept_active,
                "reaped": report.reaped,
                "failed": report.failed,
                "cascaded_failed": report.cascaded_failed,
            }),
        );
        Ok(report)
    }

    /// Advances all runtime guards (pending durability flushes, disk floor, backoff)
    /// and admits ready nodes without head-of-line blocking under `WouldBlock` backpressure.
    pub fn tick(&mut self, now_ms: u64) -> io::Result<TickReport> {
        let mut report = TickReport::default();

        // 1. Bind every run whose launch has ended, or whose BindRun failed before (e.g. StorageFull).
        self.take_launched(now_ms, &mut report);
        self.flush_unbound_runs(now_ms)?;

        // 2. Release what could not be launched, or whose WAL Reap/Fail previously failed.
        report.cascaded_failed += self.flush_pending_releases(now_ms)?;

        // 3. Resume any parent-failure cascade interrupted by a transient WAL failure.
        report.cascaded_failed += self.cascade_failed_parents(now_ms)?;

        self.check_disk_floor(now_ms)?;

        for pool in self.provider_guard.take_expired(now_ms) {
            if pool == Pool::VmRam && self.disk_low {
                continue;
            }
            self.core.set_pool_paused(pool, false);
            self.emit_guard("pool_unpaused", now_ms, json!({"pool": pool_name(pool)}));
            report.unpaused_pools += 1;
        }

        for node in 0..self.core.len() {
            if !self.queued_emitted[node] && matches!(self.core.state(node), NodeState::Pending) {
                let parent_ready = match self.core.spec(node).parent {
                    Some(p) => matches!(self.core.state(p), NodeState::Published { .. }),
                    None => true,
                };
                if parent_ready {
                    self.queued_emitted[node] = true;
                    self.emit_stage("queued", node, 0, now_ms, json!({}));
                }
            }
        }

        self.admit_and_launch(now_ms, &mut report)?;
        Ok(report)
    }

    /// Admits ready nodes, each durably before its launch begins, while no more than `launch_width`
    /// are being launched. Later ticks bind or release them as their launches end.
    fn admit_and_launch(&mut self, now_ms: u64, report: &mut TickReport) -> io::Result<()> {
        let asks_again = self.next_to_ask_for_room(now_ms);
        for node in 0..self.core.len() {
            if self.launching.len() >= self.config.launch_width {
                break;
            }
            self.check_disk_floor(now_ms)?;
            if self.disk_low {
                break;
            }
            let has_to_wait = self.has_to_wait_for_room(node);
            if (has_to_wait && asks_again != Some(node)) || !self.may_launch(node, now_ms) {
                continue;
            }
            self.busy.remove(&node);
            let attempt = self.core.next_attempt();
            let worker_epoch = if self.plan.uses_mac_worker[node] {
                self.worker_epoch(&self.config.mac_worker_id)
            } else {
                0
            };
            let admit_ev = WalEvent::Admit {
                node,
                node_id: self.plan.computer_ids[node].clone(),
                attempt,
                worker_epoch,
                ts_ms: now_ms,
            };
            self.wal.append(&admit_ev)?;
            let got = self.core.admit(node);
            assert_eq!(
                got,
                Some(attempt),
                "PlanCore::admit must match can_admit/next_attempt"
            );
            self.active_meta.insert(
                node,
                ActiveAttemptMeta {
                    attempt,
                    worker_epoch,
                    run_name: None,
                },
            );
            self.emit_stage(
                "admitted",
                node,
                attempt,
                now_ms,
                json!({"worker_epoch": worker_epoch}),
            );
            report.admitted += 1;
            if let Some(full) = self.no_room.as_mut().filter(|_| has_to_wait) {
                full.asking = Some((node, attempt));
            }

            self.launching.insert((node, attempt));
            self.host.begin_launch(Launch {
                plan_id: &self.plan.plan_id,
                node,
                attempt,
                worker_epoch,
                definition: &self.plan.definitions[node],
            });
            // Some may have ended already, and tell whether there is room for the next.
            self.take_launched(now_ms, report);
            self.flush_unbound_runs(now_ms)?;
            report.cascaded_failed += self.flush_pending_releases(now_ms)?;
        }
        Ok(())
    }

    fn has_to_wait_for_room(&self, node: usize) -> bool {
        let ram_mb = self.core.spec(node).demands.vm_ram;
        self.no_room.as_ref().is_some_and(|full| ram_mb >= full.ram_mb)
    }

    /// Of the nodes that wait for room, the one that may ask now.
    fn next_to_ask_for_room(&self, now_ms: u64) -> Option<usize> {
        let full = self.no_room.as_ref()?;
        if now_ms < full.ask_again_at_ms || full.asking.is_some() {
            return None;
        }
        (full.next_to_ask..self.core.len())
            .chain(0..full.next_to_ask)
            .find(|&node| self.has_to_wait_for_room(node) && self.may_launch(node, now_ms))
    }

    /// Ready, within all limits, and not on for someone else when we last asked.
    fn may_launch(&self, node: usize, now_ms: u64) -> bool {
        self.busy.get(&node).is_none_or(|&at| now_ms >= at) && self.core.can_admit(node)
    }

    /// A computer has ended, so a host that was full may have room.
    fn expect_room(&mut self) {
        if let Some(full) = self.no_room.as_mut() {
            full.ask_again_at_ms = 0;
        }
    }

    /// Remembers how launches ended, writing nothing: `flush_unbound_runs` and
    /// `flush_pending_releases` do that, and try again if they can't.
    fn take_launched(&mut self, now_ms: u64, report: &mut TickReport) {
        for Launched { node, attempt, run } in self.host.take_launched() {
            let key = (node, attempt);
            assert!(self.launching.remove(&key), "a launch ends once: {key:?}");
            let asked_again = self.no_room.as_ref().is_some_and(|full| full.asking == Some(key));
            let reason = match run {
                Ok(run_name) => {
                    if asked_again {
                        self.no_room = None;
                    }
                    self.unbound_runs.insert(key, run_name);
                    continue;
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                    // What was learned before the one that asked again may no longer hold: a smaller
                    // one that had no room then may have it now.
                    let known = self.no_room.take().filter(|_| !asked_again);
                    let ram_mb = self.core.spec(node).demands.vm_ram;
                    let turn = known.as_ref().map_or(0, |full| full.next_to_ask);
                    self.no_room = Some(NoRoom {
                        ram_mb: known.as_ref().map_or(ram_mb, |full| full.ram_mb.min(ram_mb)),
                        next_to_ask: if asked_again { node + 1 } else { turn },
                        ask_again_at_ms: now_ms.saturating_add(self.config.no_room_retry_ms),
                        asking: known.and_then(|full| full.asking),
                    });
                    NO_ROOM.to_owned()
                }
                Err(err) if err.kind() == io::ErrorKind::ResourceBusy => {
                    if let Some(full) = self.no_room.as_mut().filter(|_| asked_again) {
                        full.asking = None;
                        full.next_to_ask = node + 1;
                    }
                    self.busy.insert(node, now_ms.saturating_add(self.config.busy_retry_ms));
                    BUSY.to_owned()
                }
                Err(err) => {
                    if let Some(full) = self.no_room.as_mut().filter(|_| asked_again) {
                        full.asking = None;
                    }
                    report.spawn_failed += 1;
                    format!("spawn_failed: {err}")
                }
            };
            self.pending_releases.insert(
                key,
                PendingRelease {
                    node,
                    attempt,
                    spent_cost_micros: 0,
                    retryable: true,
                    reason,
                },
            );
        }
    }

    /// Handles a verified completion reply. Rejects stale epochs and non-active/wrong attempts with zero mutation.
    /// Returns whether it was logged. If its computer can't be turned off yet, or the disk is full, later
    /// ticks log it.
    pub fn on_completion(
        &mut self,
        node: usize,
        attempt: u64,
        worker_epoch: u64,
        actual_cost_micros: u64,
        artifact_hash: String,
        now_ms: u64,
    ) -> io::Result<bool> {
        if node >= self.core.len() {
            self.record_stale_reply(node, attempt, worker_epoch, "node_out_of_bounds", now_ms);
            return Ok(false);
        }
        if self.plan.uses_mac_worker[node] {
            let current_epoch = self.worker_epoch(&self.config.mac_worker_id);
            if worker_epoch != current_epoch
                || self
                    .active_meta
                    .get(&node)
                    .is_some_and(|m| m.worker_epoch != worker_epoch)
            {
                self.record_stale_reply(node, attempt, worker_epoch, "stale_worker_epoch", now_ms);
                return Ok(false);
            }
        }
        if self.core.state(node) != (NodeState::Active { attempt })
            || !self
                .active_meta
                .get(&node)
                .is_some_and(|m| m.attempt == attempt)
        {
            self.record_stale_reply(node, attempt, worker_epoch, "stale_attempt", now_ms);
            return Ok(false);
        }
        if self.pending_releases.contains_key(&(node, attempt)) {
            self.record_stale_reply(
                node,
                attempt,
                worker_epoch,
                "attempt_pending_release",
                now_ms,
            );
            return Ok(false);
        }

        self.publish_verified_artifact(
            node,
            attempt,
            actual_cost_micros,
            &artifact_hash,
            now_ms,
        )
    }

    /// Handles an explicit attempt failure (retryable or terminal). Returns whether it was logged. If its
    /// computer can't be turned off yet, or the disk is full, later ticks log it.
    pub fn on_attempt_failed(
        &mut self,
        node: usize,
        attempt: u64,
        worker_epoch: u64,
        spent_cost_micros: u64,
        retryable: bool,
        reason: &str,
        now_ms: u64,
    ) -> io::Result<bool> {
        if node >= self.core.len() {
            self.record_stale_reply(node, attempt, worker_epoch, "node_out_of_bounds", now_ms);
            return Ok(false);
        }
        if self.plan.uses_mac_worker[node] {
            let current_epoch = self.worker_epoch(&self.config.mac_worker_id);
            if worker_epoch != current_epoch
                || self
                    .active_meta
                    .get(&node)
                    .is_some_and(|m| m.worker_epoch != worker_epoch)
            {
                self.record_stale_reply(node, attempt, worker_epoch, "stale_worker_epoch", now_ms);
                return Ok(false);
            }
        }
        if self.core.state(node) != (NodeState::Active { attempt })
            || !self
                .active_meta
                .get(&node)
                .is_some_and(|m| m.attempt == attempt)
        {
            self.record_stale_reply(node, attempt, worker_epoch, "stale_attempt", now_ms);
            return Ok(false);
        }
        if self.pending_releases.contains_key(&(node, attempt)) {
            self.record_stale_reply(
                node,
                attempt,
                worker_epoch,
                "attempt_pending_release",
                now_ms,
            );
            return Ok(false);
        }

        assert!(!self.launching.contains(&(node, attempt)), "failed before its launch ended");
        let release_res =
            self.reap_or_fail_active(node, attempt, spent_cost_micros, retryable, reason, now_ms);
        let transitioned = self.core.state(node) != (NodeState::Active { attempt });
        if transitioned {
            self.expect_room();
            release_res?;
            return Ok(true);
        }

        let Err(err) = release_res else { return Ok(false) };
        if err.kind() == io::ErrorKind::StorageFull && !self.wal.is_poisoned() {
            self.pending_releases.insert(
                (node, attempt),
                PendingRelease {
                    node,
                    attempt,
                    spent_cost_micros,
                    retryable,
                    reason: reason.to_owned(),
                },
            );
        }
        Err(err)
    }

    /// Pauses a provider pool with exponential backoff + deterministic caller-supplied jitter on HTTP 429.
    pub fn on_provider_rate_limit(&mut self, pool: Pool, backoff_jitter_ms: u64, now_ms: u64) {
        let (streak, paused_until_ms) = self.provider_guard.on_rate_limit(
            pool,
            self.config.backoff_base_ms,
            self.config.backoff_max_ms,
            backoff_jitter_ms,
            now_ms,
        );
        self.core.set_pool_paused(pool, true);
        self.emit_guard(
            "pool_paused",
            now_ms,
            json!({
                "pool": pool_name(pool),
                "streak": streak,
                "paused_until_ms": paused_until_ms,
            }),
        );
    }

    /// Resets the consecutive rate-limit backoff streak for `pool`.
    pub fn on_provider_success(&mut self, pool: Pool) {
        self.provider_guard.on_success(pool);
    }

    fn flush_unbound_runs(&mut self, now_ms: u64) -> io::Result<()> {
        let entries: Vec<((usize, u64), String)> = self
            .unbound_runs
            .iter()
            .map(|(&k, v)| (k, v.clone()))
            .collect();
        for ((node, attempt), run_name) in entries {
            if node >= self.core.len()
                || self.core.state(node) != (NodeState::Active { attempt })
                || !self
                    .active_meta
                    .get(&node)
                    .is_some_and(|m| m.attempt == attempt)
            {
                self.unbound_runs.remove(&(node, attempt));
                continue;
            }
            self.wal.append(&WalEvent::BindRun {
                node,
                attempt,
                run_name: run_name.clone(),
                ts_ms: now_ms,
            })?;
            if let Some(meta) = self.active_meta.get_mut(&node) {
                meta.run_name = Some(run_name.clone());
            }
            self.unbound_runs.remove(&(node, attempt));
            self.emit_stage(
                "provisioned",
                node,
                attempt,
                now_ms,
                json!({"run_name": run_name}),
            );
            self.emit_stage(
                "executing",
                node,
                attempt,
                now_ms,
                json!({"run_name": run_name}),
            );
        }
        Ok(())
    }

    fn flush_pending_releases(&mut self, now_ms: u64) -> io::Result<usize> {
        let keys: Vec<(usize, u64)> = self.pending_releases.keys().copied().collect();
        let mut cascaded_failed = 0usize;

        for key in keys {
            let Some(pr) = self.pending_releases.get(&key).cloned() else {
                continue;
            };
            if pr.node >= self.core.len()
                || self.core.state(pr.node) != (NodeState::Active { attempt: pr.attempt })
            {
                self.pending_releases.remove(&key);
                continue;
            }
            let res = self.reap_or_fail_active(
                pr.node,
                pr.attempt,
                pr.spent_cost_micros,
                pr.retryable,
                &pr.reason,
                now_ms,
            );
            if self.core.state(pr.node) != (NodeState::Active { attempt: pr.attempt }) {
                self.pending_releases.remove(&key);
            }
            match res? {
                ReleaseOutcome::StillOn | ReleaseOutcome::Reaped => {}
                ReleaseOutcome::Failed { cascaded } => {
                    cascaded_failed += cascaded;
                }
            }
        }
        Ok(cascaded_failed)
    }

    /// Makes sure that an attempt's computer is off. Nothing may log that the attempt has ended before
    /// this: a restart looks only at the attempts that the log calls active. So the log that says it was
    /// admitted is also what remembers that it must be stopped.
    fn is_off(&mut self, node: usize, attempt: u64, now_ms: u64) -> bool {
        let Err(e) = self.host.stop_attempt(&self.plan.plan_id, node, attempt) else {
            return true;
        };
        self.emit_stage("stop_failed", node, attempt, now_ms, json!({"error": e.to_string()}));
        false
    }

    /// Returns whether it was published. It isn't while its computer is on.
    fn publish_verified_artifact(
        &mut self,
        node: usize,
        attempt: u64,
        actual_cost_micros: u64,
        artifact_hash: &str,
        now_ms: u64,
    ) -> io::Result<bool> {
        assert!(!self.launching.contains(&(node, attempt)), "completed before its launch ended");
        if !self.is_off(node, attempt, now_ms) {
            return Ok(false);
        }
        let publish_ev = WalEvent::Publish {
            node,
            attempt,
            actual_cost_micros,
            artifact_hash: artifact_hash.to_owned(),
            ts_ms: now_ms,
        };
        self.wal.append(&publish_ev)?;
        let ok = self.core.publish(node, attempt, actual_cost_micros);
        assert!(
            ok,
            "PlanCore::publish must accept active attempt with verified artifact"
        );
        self.active_meta.remove(&node);
        self.unbound_runs.remove(&(node, attempt));
        self.pending_releases.remove(&(node, attempt));
        self.published_hashes.insert(node, artifact_hash.to_owned());
        self.expect_room();
        self.emit_stage(
            "verified",
            node,
            attempt,
            now_ms,
            json!({"actual_cost_micros": actual_cost_micros, "artifact_hash": artifact_hash}),
        );
        self.emit_stage(
            "published",
            node,
            attempt,
            now_ms,
            json!({"actual_cost_micros": actual_cost_micros, "artifact_hash": artifact_hash}),
        );
        Ok(true)
    }

    fn check_disk_floor(&mut self, now_ms: u64) -> io::Result<()> {
        let free = self.wal.free_bytes()?;
        if !self.disk_low && free < self.config.disk_floor_bytes {
            self.disk_low = true;
            self.core.set_pool_paused(Pool::VmRam, true);
            self.emit_guard(
                "disk_floor_hit",
                now_ms,
                json!({"free_bytes": free, "floor_bytes": self.config.disk_floor_bytes}),
            );
        } else if self.disk_low && free >= self.config.disk_resume_bytes {
            self.disk_low = false;
            if !self.provider_guard.is_paused(Pool::VmRam) {
                self.core.set_pool_paused(Pool::VmRam, false);
            }
            self.emit_guard(
                "disk_floor_cleared",
                now_ms,
                json!({"free_bytes": free, "resume_bytes": self.config.disk_resume_bytes}),
            );
        }
        Ok(())
    }

    fn reap_or_fail_active(
        &mut self,
        node: usize,
        attempt: u64,
        spent_cost_micros: u64,
        retryable: bool,
        reason: &str,
        now_ms: u64,
    ) -> io::Result<ReleaseOutcome> {
        if !self.is_off(node, attempt, now_ms) {
            // It stays active, and each tick tries again.
            let reason = reason.to_owned();
            let release = PendingRelease { node, attempt, spent_cost_micros, retryable, reason };
            self.pending_releases.insert((node, attempt), release);
            return Ok(ReleaseOutcome::StillOn);
        }
        let uses_retry = uses_retry(reason);
        if retryable && (!uses_retry || self.retry_counts[node] < self.config.max_retries) {
            self.wal.append(&WalEvent::Reap {
                node,
                attempt,
                spent_cost_micros,
                reason: reason.to_owned(),
                ts_ms: now_ms,
            })?;
            let ok = self.core.reap(node, attempt, spent_cost_micros);
            assert!(ok, "PlanCore::reap must accept active attempt");
            self.active_meta.remove(&node);
            self.unbound_runs.remove(&(node, attempt));
            self.pending_releases.remove(&(node, attempt));
            if uses_retry {
                self.retry_counts[node] = self.retry_counts[node].saturating_add(1);
            }
            self.emit_stage(
                "reaped",
                node,
                attempt,
                now_ms,
                json!({"spent_cost_micros": spent_cost_micros, "reason": reason}),
            );
            Ok(ReleaseOutcome::Reaped)
        } else {
            self.wal.append(&WalEvent::Fail {
                node,
                attempt,
                spent_cost_micros,
                reason: reason.to_owned(),
                ts_ms: now_ms,
            })?;
            let ok = self.core.fail(node, attempt, spent_cost_micros);
            assert!(ok, "PlanCore::fail must accept active attempt");
            self.active_meta.remove(&node);
            self.unbound_runs.remove(&(node, attempt));
            self.pending_releases.remove(&(node, attempt));
            self.emit_stage(
                "failed",
                node,
                attempt,
                now_ms,
                json!({"spent_cost_micros": spent_cost_micros, "reason": reason}),
            );
            let cascaded = self.cascade_failed_parents(now_ms)?;
            Ok(ReleaseOutcome::Failed { cascaded })
        }
    }

    fn cascade_failed_parents(&mut self, now_ms: u64) -> io::Result<usize> {
        let mut count = 0usize;
        loop {
            let mut to_fail = Vec::new();
            for i in 0..self.core.len() {
                if matches!(self.core.state(i), NodeState::Pending) {
                    if let Some(p) = self.core.spec(i).parent {
                        if matches!(self.core.state(p), NodeState::Failed { .. }) {
                            to_fail.push(i);
                        }
                    }
                }
            }
            if to_fail.is_empty() {
                break;
            }
            for i in to_fail {
                let reason = "parent_failed".to_owned();
                self.wal.append(&WalEvent::FailPending {
                    node: i,
                    reason: reason.clone(),
                    ts_ms: now_ms,
                })?;
                let ok = self.core.fail_pending(i);
                assert!(ok, "PlanCore::fail_pending must accept Pending node");
                self.emit_stage(
                    "failed",
                    i,
                    0,
                    now_ms,
                    json!({"spent_cost_micros": 0, "reason": reason}),
                );
                count += 1;
            }
        }
        Ok(count)
    }

    fn record_stale_reply(
        &mut self,
        node: usize,
        attempt: u64,
        worker_epoch: u64,
        reason: &str,
        now_ms: u64,
    ) {
        self.stale_replies_rejected = self.stale_replies_rejected.saturating_add(1);
        self.emit_guard(
            "stale_reply_rejected",
            now_ms,
            json!({
                "node": node,
                "attempt": attempt,
                "worker_epoch": worker_epoch,
                "reason": reason,
            }),
        );
    }

    fn emit_stage(&mut self, stage: &str, node: usize, attempt: u64, ts_ms: u64, extra: Value) {
        let mut obj = json!({
            "kind": "stage",
            "stage": stage,
            "plan_id": self.plan.plan_id,
            "node": node,
            "node_id": self.plan.computer_ids[node],
            "attempt": attempt,
            "ts_ms": ts_ms,
        });
        if let (Some(dst), Some(src)) = (obj.as_object_mut(), extra.as_object()) {
            for (k, v) in src {
                dst.insert(k.clone(), v.clone());
            }
        }
        self.metrics.emit(obj);
    }

    fn emit_guard(&mut self, guard: &str, ts_ms: u64, extra: Value) {
        let mut obj = json!({
            "kind": "guard",
            "guard": guard,
            "plan_id": self.plan.plan_id,
            "ts_ms": ts_ms,
        });
        if let (Some(dst), Some(src)) = (obj.as_object_mut(), extra.as_object()) {
            for (k, v) in src {
                dst.insert(k.clone(), v.clone());
            }
        }
        self.metrics.emit(obj);
    }

    // --- Read-only & test/oracle accessors ---

    pub fn core(&self) -> &PlanCore {
        &self.core
    }
    pub fn plan(&self) -> &PlanIndex {
        &self.plan
    }
    pub fn wal(&self) -> &PlanWal<S> {
        &self.wal
    }
    pub fn wal_mut(&mut self) -> &mut PlanWal<S> {
        &mut self.wal
    }
    pub fn host(&self) -> &H {
        &self.host
    }
    pub fn host_mut(&mut self) -> &mut H {
        &mut self.host
    }
    pub fn metrics(&self) -> &M {
        &self.metrics
    }
    pub fn metrics_mut(&mut self) -> &mut M {
        &mut self.metrics
    }
    pub fn published_hashes(&self) -> &BTreeMap<usize, String> {
        &self.published_hashes
    }
    pub fn active_meta(&self) -> &BTreeMap<usize, ActiveAttemptMeta> {
        &self.active_meta
    }
    pub fn retry_counts(&self) -> &[u32] {
        &self.retry_counts
    }
    pub fn config(&self) -> &EngineConfig {
        &self.config
    }
    pub fn reconcile_report(&self) -> &ReconcileReport {
        &self.reconcile_report
    }
    pub fn disk_low(&self) -> bool {
        self.disk_low
    }
    pub fn stale_replies_rejected(&self) -> u64 {
        self.stale_replies_rejected
    }
    pub fn worker_epochs(&self) -> &BTreeMap<String, u64> {
        &self.worker_epochs
    }
    pub fn pending_releases(&self) -> &BTreeMap<(usize, u64), PendingRelease> {
        &self.pending_releases
    }
    pub fn launching(&self) -> &BTreeSet<(usize, u64)> {
        &self.launching
    }
    pub fn unbound_runs(&self) -> &BTreeMap<(usize, u64), String> {
        &self.unbound_runs
    }

    pub fn worker_epoch(&self, worker_id: &str) -> u64 {
        self.worker_epochs.get(worker_id).copied().unwrap_or(0)
    }

    pub fn is_done(&self) -> bool {
        (0..self.core.len()).all(|i| {
            matches!(
                self.core.state(i),
                NodeState::Published { .. } | NodeState::Failed { .. }
            )
        })
    }

    pub fn has_active(&self) -> bool {
        (0..self.core.len()).any(|i| matches!(self.core.state(i), NodeState::Active { .. }))
    }

    pub fn is_quiescent(&self) -> bool {
        if self.has_active()
            || !self.unbound_runs.is_empty()
            || !self.pending_releases.is_empty()
        {
            return false;
        }
        for i in 0..self.core.len() {
            if !matches!(self.core.state(i), NodeState::Pending) {
                continue;
            }
            let spec = self.core.spec(i);
            if let Some(p) = spec.parent {
                if matches!(self.core.state(p), NodeState::Failed { .. }) {
                    return false;
                }
                if !matches!(self.core.state(p), NodeState::Published { .. }) {
                    continue;
                }
            }
            let cap = self.core.capacity();
            let fits_cap = spec.demands.vm_ram <= cap.vm_ram
                && spec.demands.claude <= cap.claude
                && spec.demands.codex <= cap.codex
                && spec.demands.agy <= cap.agy
                && spec.demands.inkling <= cap.inkling;
            let fits_budget = self
                .core
                .budget_spent()
                .checked_add(spec.max_cost_micros)
                .is_some_and(|total| total <= self.core.budget_cap());
            if fits_cap && fits_budget {
                return false;
            }
        }
        true
    }
}

// ============================================================================
// Focused Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[derive(Clone, Default)]
    struct MemWalStore {
        bytes: Vec<u8>,
        free: u64,
        fail_next_append: bool,
    }

    impl MemWalStore {
        fn new(free: u64) -> Self {
            Self {
                bytes: Vec::new(),
                free,
                fail_next_append: false,
            }
        }
    }

    impl WalStore for MemWalStore {
        fn read_all(&self) -> io::Result<Vec<u8>> {
            Ok(self.bytes.clone())
        }
        fn truncate_and_sync(&mut self, len: u64) -> io::Result<()> {
            self.bytes.truncate(len as usize);
            Ok(())
        }
        fn append_and_sync(&mut self, bytes: &[u8]) -> io::Result<()> {
            if self.fail_next_append {
                self.fail_next_append = false;
                return Err(io::Error::new(
                    io::ErrorKind::StorageFull,
                    "injected ENOSPC",
                ));
            }
            self.bytes.extend_from_slice(bytes);
            Ok(())
        }
        fn free_bytes(&self) -> io::Result<u64> {
            Ok(self.free)
        }
    }

    #[derive(Default)]
    struct FakeHost {
        live: BTreeMap<(usize, u64), LiveUnit>,
        artifacts: BTreeMap<(usize, u64), ExitManifestDigest>,
        terminal_failures: BTreeMap<(usize, u64), TerminalFailure>,
        next_run: u64,
        would_block_ram_gte: Option<u64>,
        launched: Vec<Launched>,
    }

    /// Every launch ends before `begin_launch` returns.
    impl HostAdapter for FakeHost {
        fn probe_state(&mut self, _plan_id: &str) -> io::Result<HostSnapshot> {
            Ok(HostSnapshot {
                live_units: self.live.values().cloned().collect(),
                completed_artifacts: self.artifacts.clone(),
                ..HostSnapshot::default()
            })
        }
        fn probe_terminal_failures(
            &mut self,
            _plan_id: &str,
        ) -> io::Result<BTreeMap<(usize, u64), TerminalFailure>> {
            Ok(self.terminal_failures.clone())
        }
        fn begin_launch(&mut self, launch: Launch<'_>) {
            let Launch { node, attempt, worker_epoch, definition, .. } = launch;
            let ram = definition["demands"]["vm_ram"].as_u64().unwrap_or(1024);
            let run = if self.would_block_ram_gte.is_some_and(|lim| ram >= lim) {
                Err(io::Error::new(io::ErrorKind::WouldBlock, "no room"))
            } else {
                self.next_run += 1;
                let run_name = format!("r{:04}", self.next_run);
                let unit = LiveUnit { node, attempt, worker_epoch, run_name: run_name.clone() };
                self.live.insert((node, attempt), unit);
                Ok(run_name)
            };
            self.launched.push(Launched { node, attempt, run });
        }
        fn take_launched(&mut self) -> Vec<Launched> {
            std::mem::take(&mut self.launched)
        }
        fn stop_attempt(&mut self, _plan_id: &str, node: usize, attempt: u64) -> io::Result<()> {
            self.live.remove(&(node, attempt));
            Ok(())
        }
    }

    fn base_computer(sample: u64, cli: &str, inkling: u64, inherits: Value) -> Value {
        let (model, effort) = match cli {
            "shell" => ("none", "none"),
            "inkling" => ("base", "high"),
            _ => ("m1", "high"),
        };
        json!({
            "agents": {
                "a": {
                    "cli": cli,
                    "effort": effort,
                    "model": model,
                    "requests": ["echo hi"],
                }
            },
            "conversation": false,
            "disk": 20,
            "inherits": inherits,
            "inkling": inkling,
            "memory": 4,
            "minutes": 30,
            "network": "internet",
            "processors": 2,
            "sample": sample,
            "work": {},
        })
    }

    #[test]
    fn plan_index_extracts_demands_including_inkling_agent_and_rejects_uppercase_plan_id() {
        let root = base_computer(1, "claude", 0, Value::Null);
        let root_id = computer_id(&root);
        let child = base_computer(2, "codex", 3, json!({"computer": root_id, "folder": "."}));
        let child_id = computer_id(&child);
        let ink_agent = base_computer(3, "inkling", 0, Value::Null);
        let ink_id = computer_id(&ink_agent);

        let plan_json = json!({
            "name": "test-exp",
            "id": "0123456789abcdef",
            "computers": {
                &root_id: root.clone(),
                &child_id: child,
                &ink_id: ink_agent,
            }
        });
        let cost_model = CostModel::default();
        let idx = PlanIndex::from_plan_value(&plan_json, &cost_model).unwrap();
        assert_eq!(idx.computer_ids.len(), 3);

        let r_i = idx.id_to_node[&root_id];
        let c_i = idx.id_to_node[&child_id];
        let k_i = idx.id_to_node[&ink_id];

        assert_eq!(idx.specs[r_i].parent, None);
        assert!(!idx.uses_mac_worker[r_i]);

        assert_eq!(idx.specs[c_i].parent, Some(r_i));
        assert_eq!(idx.specs[c_i].demands.inkling, 1);
        assert!(idx.uses_mac_worker[c_i]);

        // Neon P1-3: cli == "inkling" agent sets demands.inkling = 1, uses_mac_worker = true, and counts turn cost!
        assert_eq!(idx.specs[k_i].demands.inkling, 1);
        assert!(idx.uses_mac_worker[k_i]);
        assert_eq!(
            idx.specs[k_i].max_cost_micros,
            30 * cost_model.micros_per_vm_minute + cost_model.micros_per_inkling_turn
        );

        // Uppercase plan ID must be rejected!
        let upper_plan = json!({
            "name": "upper",
            "id": "0123456789ABCDEF",
            "computers": { &root_id: root }
        });
        assert!(PlanIndex::from_plan_value(&upper_plan, &cost_model).is_err());
    }

    fn board_member_computer(
        group_hex: &str,
        member: &str,
        sample: u64,
        cli: &str,
        inkling: u64,
        inherits: Value,
    ) -> Value {
        let mut c = base_computer(sample, cli, inkling, inherits);
        c["board"] = json!({
            "group": group_hex,
            "member": member,
            "mode": "live",
        });
        c
    }

    fn symmetric_board_entry(group_hex: &str, members: &[(&str, &str)]) -> Value {
        let member_names: Vec<&str> = members.iter().map(|(m, _)| *m).collect();
        let channels: Vec<Value> = member_names
            .iter()
            .map(|&m| {
                let others: Vec<&str> = member_names.iter().copied().filter(|&o| o != m).collect();
                json!({
                    "name": m,
                    "from": m,
                    "to": others,
                    "wake": others,
                    "allow": null,
                })
            })
            .collect();
        let members_map: serde_json::Map<String, Value> = members
            .iter()
            .map(|(m, cid)| ((*m).to_owned(), json!(cid)))
            .collect();
        json!({
            "group": group_hex,
            "members": members_map,
            "channels": channels,
            "limits": {
                "max_posts_per_member": 16,
                "max_calls_per_member": 256,
                "max_body_bytes": 65536,
            }
        })
    }

    #[test]
    fn plan_index_builds_composite_board_nodes_and_resolves_downstream_inherits() {
        let cost_model = CostModel::default();

        // 2-member board whose members inherit two distinct snapshots + 1 shared in-plan parent,
        // and a downstream solo computer inheriting from member `neon`.
        let root = base_computer(1, "shell", 0, Value::Null);
        let root_id = computer_id(&root);

        let group2 = "11".repeat(32);
        let group2_16 = &group2[..16];
        let neon = board_member_computer(
            &group2,
            "neon",
            1,
            "claude",
            2,
            json!({"computer": root_id, "folder": "."}),
        );
        let opus = board_member_computer(
            &group2,
            "opus",
            1,
            "codex",
            0,
            json!({"snapshot": "r0001-1", "folder": "."}),
        );
        let neon_id = computer_id(&neon);
        let opus_id = computer_id(&opus);

        let downstream = base_computer(
            2,
            "agy",
            0,
            json!({"computer": neon_id, "folder": "."}),
        );
        let downstream_id = computer_id(&downstream);

        let plan_2 = json!({
            "name": "board-2-peer",
            "id": "fedcba9876543210",
            "computers": {
                &root_id: root.clone(),
                &neon_id: neon.clone(),
                &opus_id: opus.clone(),
                &downstream_id: downstream.clone(),
            },
            "boards": {
                group2_16: symmetric_board_entry(&group2, &[("neon", &neon_id), ("opus", &opus_id)]),
            }
        });

        let idx = PlanIndex::from_plan_value(&plan_2, &cost_model).unwrap();
        // 3 nodes total: root (solo), board (composite), downstream (solo).
        assert_eq!(idx.computer_ids.len(), 3);
        let root_node = idx.id_to_node[&root_id];
        let board_node = idx.id_to_node[group2_16];
        let down_node = idx.id_to_node[&downstream_id];
        assert_eq!(idx.id_to_node[&neon_id], board_node);
        assert_eq!(idx.id_to_node[&opus_id], board_node);
        assert_eq!(idx.computer_ids[board_node], group2_16);
        assert!(matches!(idx.node_kinds[root_node], NodeKind::Computer));
        assert!(matches!(idx.node_kinds[down_node], NodeKind::Computer));
        match &idx.node_kinds[board_node] {
            NodeKind::Board(bs) => {
                assert_eq!(bs.group16, group2_16);
                assert_eq!(bs.group, [0x11; 32]);
                assert_eq!(bs.members.len(), 2);
                assert_eq!(bs.members["neon"], neon_id);
                assert_eq!(bs.members["opus"], opus_id);
                assert_eq!(bs.open_config.mode, BoardMode::KvmLive);
            }
            NodeKind::Computer => panic!("expected Board node kind"),
        }
        // Parent chain: root -> board -> downstream.
        assert_eq!(idx.specs[root_node].parent, None);
        assert_eq!(idx.specs[board_node].parent, Some(root_node));
        assert_eq!(idx.specs[down_node].parent, Some(board_node));
        // Summed demands and max_cost_micros across both members.
        assert_eq!(
            idx.specs[board_node].demands,
            PoolCounts {
                vm_ram: vm_memory_budget_mb(&neon) + vm_memory_budget_mb(&opus),
                claude: 1,
                codex: 1,
                agy: 0,
                inkling: 1,
            }
        );
        assert!(idx.uses_mac_worker[board_node]);
        assert_eq!(
            idx.specs[board_node].max_cost_micros,
            cost_model.estimate_max_cost(&neon).unwrap()
                + cost_model.estimate_max_cost(&opus).unwrap()
        );

        // 3-member board where each member inherits a distinct snapshot (0 in-plan parents).
        let group3 = "22".repeat(32);
        let group3_16 = &group3[..16];
        let m_a = board_member_computer(
            &group3,
            "alpha",
            1,
            "claude",
            1,
            json!({"snapshot": "r0001-1", "folder": "."}),
        );
        let m_b = board_member_computer(
            &group3,
            "beta",
            1,
            "codex",
            0,
            json!({"snapshot": "r0002-1", "folder": "."}),
        );
        let m_c = board_member_computer(
            &group3,
            "gamma",
            1,
            "inkling",
            0,
            json!({"snapshot": "r0003-2", "folder": "."}),
        );
        let (a_id, b_id, c_id) = (computer_id(&m_a), computer_id(&m_b), computer_id(&m_c));
        let plan_3 = json!({
            "name": "board-3-peer",
            "id": "1234567890abcdef",
            "computers": {
                &a_id: m_a.clone(),
                &b_id: m_b.clone(),
                &c_id: m_c.clone(),
            },
            "boards": {
                group3_16: symmetric_board_entry(&group3, &[("alpha", &a_id), ("beta", &b_id), ("gamma", &c_id)]),
            }
        });
        let idx3 = PlanIndex::from_plan_value(&plan_3, &cost_model).unwrap();
        assert_eq!(idx3.computer_ids.len(), 1);
        assert_eq!(idx3.specs[0].parent, None);
        assert_eq!(idx3.id_to_node[group3_16], 0);
        assert_eq!(idx3.id_to_node[&a_id], 0);
        assert_eq!(idx3.id_to_node[&b_id], 0);
        assert_eq!(idx3.id_to_node[&c_id], 0);
        assert_eq!(
            idx3.specs[0].demands,
            PoolCounts {
                vm_ram: vm_memory_budget_mb(&m_a)
                    + vm_memory_budget_mb(&m_b)
                    + vm_memory_budget_mb(&m_c),
                claude: 1,
                codex: 1,
                agy: 0,
                inkling: 2,
            }
        );
        assert!(idx3.uses_mac_worker[0]);
    }

    #[test]
    fn plan_index_rejects_board_bijection_orphan_and_multi_parent_errors() {
        let cost_model = CostModel::default();
        let group = "33".repeat(32);
        let group16 = &group[..16];
        let a = board_member_computer(&group, "a", 1, "claude", 0, Value::Null);
        let b = board_member_computer(&group, "b", 1, "codex", 0, Value::Null);
        let (a_id, b_id) = (computer_id(&a), computer_id(&b));

        // 1. Orphan board computer (has `board` field, but `plan.boards` omitted).
        let orphan_comp_plan = json!({
            "name": "orphan-comp",
            "id": "aaaaaaaaaaaaaaaa",
            "computers": { &a_id: a.clone(), &b_id: b.clone() }
        });
        assert!(PlanIndex::from_plan_value(&orphan_comp_plan, &cost_model).is_err());

        // 2. Orphan board def (member `b` missing from `plan.computers`).
        let orphan_board_plan = json!({
            "name": "orphan-board",
            "id": "aaaaaaaaaaaaaaaa",
            "computers": { &a_id: a.clone() },
            "boards": { group16: symmetric_board_entry(&group, &[("a", &a_id), ("b", &b_id)]) }
        });
        assert!(PlanIndex::from_plan_value(&orphan_board_plan, &cost_model).is_err());

        // 3. Mismatched member name (`plan.boards` swaps `a` and `b` cids).
        let swapped_plan = json!({
            "name": "swapped",
            "id": "aaaaaaaaaaaaaaaa",
            "computers": { &a_id: a.clone(), &b_id: b.clone() },
            "boards": { group16: symmetric_board_entry(&group, &[("a", &b_id), ("b", &a_id)]) }
        });
        assert!(PlanIndex::from_plan_value(&swapped_plan, &cost_model).is_err());

        // 4. Duplicate member cid claimed twice in `plan.boards`.
        let dup_cid_plan = json!({
            "name": "dup-cid",
            "id": "aaaaaaaaaaaaaaaa",
            "computers": { &a_id: a.clone(), &b_id: b.clone() },
            "boards": { group16: symmetric_board_entry(&group, &[("a", &a_id), ("b", &a_id)]) }
        });
        assert!(PlanIndex::from_plan_value(&dup_cid_plan, &cost_model).is_err());

        // 5. Extra unclaimed board computer carrying same group.
        let c = board_member_computer(&group, "c", 1, "shell", 0, Value::Null);
        let c_id = computer_id(&c);
        let extra_member_plan = json!({
            "name": "extra-member",
            "id": "aaaaaaaaaaaaaaaa",
            "computers": { &a_id: a.clone(), &b_id: b.clone(), &c_id: c },
            "boards": { group16: symmetric_board_entry(&group, &[("a", &a_id), ("b", &b_id)]) }
        });
        assert!(PlanIndex::from_plan_value(&extra_member_plan, &cost_model).is_err());

        // 6. Solo computer claimed by `plan.boards` (missing `board` binding on computer def).
        let solo = base_computer(9, "shell", 0, Value::Null);
        let solo_id = computer_id(&solo);
        let solo_claimed_plan = json!({
            "name": "solo-claimed",
            "id": "aaaaaaaaaaaaaaaa",
            "computers": { &a_id: a.clone(), &solo_id: solo },
            "boards": { group16: symmetric_board_entry(&group, &[("a", &a_id), ("b", &solo_id)]) }
        });
        assert!(PlanIndex::from_plan_value(&solo_claimed_plan, &cost_model).is_err());

        // 7. Board key `group16` disagrees with `group` prefix.
        let bad_key_plan = json!({
            "name": "bad-key",
            "id": "aaaaaaaaaaaaaaaa",
            "computers": { &a_id: a.clone(), &b_id: b.clone() },
            "boards": { "deadbeefdeadbeef": symmetric_board_entry(&group, &[("a", &a_id), ("b", &b_id)]) }
        });
        assert!(PlanIndex::from_plan_value(&bad_key_plan, &cost_model).is_err());

        // 8. Multi-parent rejection: two members inherit from two distinct in-plan computers.
        let p1 = base_computer(1, "shell", 0, Value::Null);
        let p2 = base_computer(2, "shell", 0, Value::Null);
        let (p1_id, p2_id) = (computer_id(&p1), computer_id(&p2));
        let mp_group = "44".repeat(32);
        let mp_a = board_member_computer(
            &mp_group,
            "a",
            1,
            "claude",
            0,
            json!({"computer": p1_id, "folder": "."}),
        );
        let mp_b = board_member_computer(
            &mp_group,
            "b",
            1,
            "codex",
            0,
            json!({"computer": p2_id, "folder": "."}),
        );
        let (mp_a_id, mp_b_id) = (computer_id(&mp_a), computer_id(&mp_b));
        let multi_parent_plan = json!({
            "name": "multi-parent",
            "id": "aaaaaaaaaaaaaaaa",
            "computers": {
                &p1_id: p1,
                &p2_id: p2,
                &mp_a_id: mp_a,
                &mp_b_id: mp_b,
            },
            "boards": {
                &mp_group[..16]: symmetric_board_entry(&mp_group, &[("a", &mp_a_id), ("b", &mp_b_id)]),
            }
        });
        let err = PlanIndex::from_plan_value(&multi_parent_plan, &cost_model).unwrap_err();
        assert!(err.to_string().contains("at most 1 distinct in-plan parent"), "{err}");

        // 9. Self-cycle inside a board (member `b` inherits from sibling `a` in same board).
        let cyc_group = "55".repeat(32);
        let cyc_a = board_member_computer(&cyc_group, "a", 1, "claude", 0, Value::Null);
        let cyc_a_id = computer_id(&cyc_a);
        let cyc_b = board_member_computer(
            &cyc_group,
            "b",
            1,
            "codex",
            0,
            json!({"computer": cyc_a_id, "folder": "."}),
        );
        let cyc_b_id = computer_id(&cyc_b);
        let cyc_plan = json!({
            "name": "board-self-cycle",
            "id": "aaaaaaaaaaaaaaaa",
            "computers": { &cyc_a_id: cyc_a, &cyc_b_id: cyc_b },
            "boards": {
                &cyc_group[..16]: symmetric_board_entry(&cyc_group, &[("a", &cyc_a_id), ("b", &cyc_b_id)]),
            }
        });
        let err = PlanIndex::from_plan_value(&cyc_plan, &cost_model).unwrap_err();
        assert!(err.to_string().contains("cycle"), "{err}");

        // 10. Solo computer cannot inherit directly from bare `group16` (must name a member cid).
        let bad_down = base_computer(1, "shell", 0, json!({"computer": group16, "folder": "."}));
        let bad_down_id = computer_id(&bad_down);
        let bad_down_plan = json!({
            "name": "bad-down",
            "id": "aaaaaaaaaaaaaaaa",
            "computers": { &a_id: a, &b_id: b, &bad_down_id: bad_down },
            "boards": { group16: symmetric_board_entry(&group, &[("a", &a_id), ("b", &b_id)]) }
        });
        assert!(PlanIndex::from_plan_value(&bad_down_plan, &cost_model).is_err());
    }

    #[test]
    fn human_plan_digest_and_vm_accounting() {
        // Same declaration and IDs as tests/board-human.nix.
        let g = "434976b8af6a3feb";
        let group = "434976b8af6a3feba5bd1e3c26dbe7681c323cff604cb74a8ba6f6ebe4876e57";
        let mut p = json!({"id":"446c4f9471a4bf0a", "computers":{}, "boards":{g:{
            "group":group, "sample":1, "members":{"roone":{"kind":"human"}},
            "limits":{"max_body_bytes":65536,"max_calls_per_member":256,"max_posts_per_member":16},
            "channels":[]
        }}});
        let mut channels = vec![];
        for (peer, other, agent, requests) in [
            ("a","b","x",vec!["one";3]), ("b","a","y",vec!["two";2]),
        ] {
            let def = json!({
                "agents":{agent:{"cli":"shell","model":"none","effort":"none","requests":requests}},
                "board":{"group":group,"member":peer,"mode":"live"}, "conversation":false,
                "disk":20,"inherits":null,"inkling":0,"memory":4,"minutes":null,
                "network":"none","processors":4,"sample":1,"work":{}
            });
            let cid = computer_id(&def);
            p["boards"][g]["members"][peer] = json!(cid);
            p["computers"][&cid] = def;
            channels.push(json!({"name":peer,"from":peer,"to":[other,"roone"],"wake":[other,"roone"],"allow":null}));
            for (prefix, to) in [("at", vec!["a","b"]), ("dm",vec![peer])] {
                channels.push(json!({"name":format!("{prefix}_{peer}"),"from":"roone","to":to,"wake":[peer],"allow":null}));
            }
        }
        channels.push(json!({"name":"roone","from":"roone","to":["a","b"],"wake":["a","b"],"allow":null}));
        channels.sort_by_key(|c| c["name"].as_str().unwrap().to_owned());
        p["boards"][g]["channels"] = json!(channels);
        let costs = CostModel::default();
        let index = PlanIndex::from_plan_value(&p,&costs).unwrap();
        let NodeKind::Board(board) = &index.node_kinds[0] else { panic!() };
        assert_eq!(board.vm_members().count(), 2);
        assert_eq!(board.open_config.members[2].agents[0].max_requests, 33);
        assert_eq!(index.specs[0].demands.vm_ram, 2 * (4096 + 512));
        assert_eq!(index.specs[0].max_cost_micros, board.member_definitions.values()
            .map(|def| costs.estimate_max_cost(def).unwrap()).sum::<u64>());
        for (field,value) in [("sample",json!(2)), ("sample",Value::Null), ("channels",json!([]))] {
            let mut bad = p.clone();
            bad["boards"][g][field] = value;
            assert!(PlanIndex::from_plan_value(&bad, &costs).is_err());
        }
        p["boards"][g].as_object_mut().unwrap().remove("sample");
        assert!(PlanIndex::from_plan_value(&p,&costs).is_err());
    }

    #[test]
    fn plan_index_accepts_exact_nix_evaluated_board_plans() {
        let cost_model = CostModel::default();

        // Exact JSON emitted by `nix eval` for `lib/default.nix` (`root -> 2-member board -> fork`).
        let nix_plan_2: Value = serde_json::from_str(r#"{
          "atMost":{"agents":2,"computers":4,"inklingJobs":0,"requests":7},
          "boards":{"4f818437f4167946":{
            "channels":[
              {"allow":null,"from":"neon","name":"neon","to":["opus"],"wake":["opus"]},
              {"allow":null,"from":"opus","name":"opus","to":["neon"],"wake":["neon"]}
            ],
            "group":"4f818437f4167946296b13980256a3ab677cd83b10ee0ffbf76a7f325b6463b6",
            "limits":{"max_body_bytes":65536,"max_calls_per_member":256,"max_posts_per_member":16},
            "members":{"neon":"4a9b7cf81f1c5028","opus":"d258bfde2e3ee4e2"}
          }},
          "computers":{
            "28fa66e6d53c98c6":{"agents":{"synth":{"cli":"shell","effort":"none","model":"none","requests":["echo synth"]}},"conversation":false,"disk":20,"inherits":{"computer":"4a9b7cf81f1c5028","folder":"."},"inkling":0,"memory":4,"minutes":30,"network":"none","processors":2,"sample":1,"work":{}},
            "4a9b7cf81f1c5028":{"agents":{"main":{"cli":"claude","effort":"high","model":"claude-opus-5-6","requests":["open","turn 2","turn 3"]}},"board":{"group":"4f818437f4167946296b13980256a3ab677cd83b10ee0ffbf76a7f325b6463b6","member":"neon","mode":"live"},"conversation":false,"disk":20,"inherits":{"computer":"b2f16465601b23ec","folder":"."},"inkling":0,"memory":4,"minutes":30,"network":"none","processors":2,"sample":1,"work":{}},
            "b2f16465601b23ec":{"agents":{"prep":{"cli":"shell","effort":"none","model":"none","requests":["echo prep"]}},"conversation":false,"disk":20,"inherits":null,"inkling":0,"memory":4,"minutes":15,"network":"none","processors":2,"sample":1,"work":{}},
            "d258bfde2e3ee4e2":{"agents":{"main":{"cli":"codex","effort":"high","model":"gpt-6.3-astra","requests":["check board","check board"]}},"board":{"group":"4f818437f4167946296b13980256a3ab677cd83b10ee0ffbf76a7f325b6463b6","member":"opus","mode":"live"},"conversation":false,"disk":20,"inherits":{"folder":".","snapshot":"r0001-1"},"inkling":0,"memory":4,"minutes":30,"network":"none","processors":2,"sample":1,"work":{}}
          },
          "id":"c2ecc9d148047fb3",
          "name":"board-direct",
          "names":{"after":{"synth":"28fa66e6d53c98c6"},"debate":{"neon":"4a9b7cf81f1c5028","opus":"d258bfde2e3ee4e2"},"setup":{"root":"b2f16465601b23ec"}}
        }"#).unwrap();

        // Preserve old plans, and independently rederive the same group with sample retained.
        let mut sampled = nix_plan_2.clone();
        let key = "4f818437f4167946";
        sampled["boards"][key]["sample"] = json!(1);
        PlanIndex::from_plan_value(&sampled, &cost_model).unwrap();
        for pointer in ["/sample", "/limits/max_body_bytes", "/channels/0/wake"] {
            let mut changed = sampled.clone();
            *changed["boards"][key].pointer_mut(pointer).unwrap() =
                if pointer.ends_with("wake") { json!([]) } else { json!(2) };
            let err = PlanIndex::from_plan_value(&changed, &cost_model).unwrap_err();
            assert!(err.to_string().contains("group digest mismatch"), "{err}");
        }
        let idx2 = PlanIndex::from_plan_value(&nix_plan_2, &cost_model).unwrap();
        assert_eq!(idx2.computer_ids.len(), 3);
        let root_i = idx2.id_to_node["b2f16465601b23ec"];
        let board_i = idx2.id_to_node["4f818437f4167946"];
        let synth_i = idx2.id_to_node["28fa66e6d53c98c6"];
        assert_eq!(idx2.id_to_node["4a9b7cf81f1c5028"], board_i);
        assert_eq!(idx2.id_to_node["d258bfde2e3ee4e2"], board_i);
        assert_eq!(idx2.specs[root_i].parent, None);
        assert_eq!(idx2.specs[board_i].parent, Some(root_i));
        assert_eq!(idx2.specs[synth_i].parent, Some(board_i));

        // Exact JSON emitted by `nix eval` for 3-member custom-channel/allowlist/limits board.
        let nix_plan_3: Value = serde_json::from_str(r#"{
          "atMost":{"agents":3,"computers":3,"inklingJobs":0,"requests":6},
          "boards":{"32a45f01751ac292":{
            "channels":[
              {"allow":null,"from":"alpha","name":"broadcast","to":["beta","gamma"],"wake":["beta"]},
              {"allow":["0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"],"from":"beta","name":"reply","to":["alpha"],"wake":["alpha"]}
            ],
            "group":"32a45f01751ac292eb89ddf0f4854614acffd85c966b80283ce835038c3d290f",
            "limits":{"max_body_bytes":4096,"max_calls_per_member":128,"max_posts_per_member":8},
            "members":{"alpha":"872fdb878770f885","beta":"841968f5c04cee59","gamma":"57e20998253ae07f"}
          }},
          "computers":{
            "57e20998253ae07f":{"agents":{"main":{"cli":"codex","effort":"high","model":"gpt-6.3-astra","requests":["check board","check board"]}},"board":{"group":"32a45f01751ac292eb89ddf0f4854614acffd85c966b80283ce835038c3d290f","member":"gamma","mode":"live"},"conversation":false,"disk":20,"inherits":{"folder":".","snapshot":"r0001-1"},"inkling":0,"memory":4,"minutes":30,"network":"none","processors":2,"sample":1,"work":{}},
            "841968f5c04cee59":{"agents":{"main":{"cli":"codex","effort":"high","model":"gpt-6.3-astra","requests":["check board","check board"]}},"board":{"group":"32a45f01751ac292eb89ddf0f4854614acffd85c966b80283ce835038c3d290f","member":"beta","mode":"live"},"conversation":false,"disk":20,"inherits":{"folder":".","snapshot":"r0001-1"},"inkling":0,"memory":4,"minutes":30,"network":"none","processors":2,"sample":1,"work":{}},
            "872fdb878770f885":{"agents":{"main":{"cli":"codex","effort":"high","model":"gpt-6.3-astra","requests":["check board","check board"]}},"board":{"group":"32a45f01751ac292eb89ddf0f4854614acffd85c966b80283ce835038c3d290f","member":"alpha","mode":"live"},"conversation":false,"disk":20,"inherits":{"folder":".","snapshot":"r0001-1"},"inkling":0,"memory":4,"minutes":30,"network":"none","processors":2,"sample":1,"work":{}}
          },
          "id":"9b3ffd0a60c9f912",
          "name":"board-3-custom",
          "names":{"triad":{"alpha":"872fdb878770f885","beta":"841968f5c04cee59","gamma":"57e20998253ae07f"}}
        }"#).unwrap();

        let idx3 = PlanIndex::from_plan_value(&nix_plan_3, &cost_model).unwrap();
        assert_eq!(idx3.computer_ids.len(), 1);
        assert_eq!(idx3.specs[0].parent, None);
        match &idx3.node_kinds[0] {
            NodeKind::Board(bs) => {
                assert_eq!(bs.open_config.channels.len(), 2);
                assert_eq!(bs.open_config.limits.max_posts_per_member, 8);
                assert_eq!(bs.open_config.limits.max_calls_per_member, 128);
                assert_eq!(bs.open_config.limits.max_body_bytes, 4096);
                assert!(bs.open_config.channels[1].allow.is_some());
            }
            NodeKind::Computer => panic!("expected Board"),
        }
    }

    #[test]
    fn persist_plan_json_is_idempotent_and_rejects_conflicting_bytes() {
        let dir = std::env::temp_dir().join(format!(
            "lab-engine-persist-plan-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let root = base_computer(1, "shell", 0, Value::Null);
        let root_id = computer_id(&root);
        let plan_a = json!({
            "name": "exp-a",
            "id": "abcdef0123456789",
            "computers": { &root_id: root.clone() }
        });
        let bytes_a = serde_json::to_vec(&plan_a).unwrap();

        let id1 = persist_plan_json(&dir, Cursor::new(&bytes_a)).unwrap();
        assert_eq!(id1, "abcdef0123456789");
        // Identical bytes succeed idempotently.
        let id2 = persist_plan_json(&dir, Cursor::new(&bytes_a)).unwrap();
        assert_eq!(id2, id1);

        // Conflicting bytes with same plan ID MUST fail closed with InvalidData!
        let plan_b = json!({
            "name": "exp-tampered",
            "id": "abcdef0123456789",
            "computers": { &root_id: root }
        });
        let bytes_b = serde_json::to_vec(&plan_b).unwrap();
        let err = persist_plan_json(&dir, Cursor::new(&bytes_b)).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn plan_index_rejects_cycles() {
        let d = PoolCounts {
            vm_ram: 1024,
            claude: 1,
            codex: 0,
            agy: 0,
            inkling: 0,
        };
        let cyclic = vec![
            NodeSpec {
                parent: Some(1),
                demands: d,
                max_cost_micros: 100,
            },
            NodeSpec {
                parent: Some(0),
                demands: d,
                max_cost_micros: 100,
            },
        ];
        let err = PlanIndex::from_specs("aaaaaaaaaaaaaaaa", cyclic).unwrap_err();
        assert!(err.to_string().contains("cycle"), "unexpected error: {err}");

        let self_loop = vec![NodeSpec {
            parent: Some(0),
            demands: d,
            max_cost_micros: 100,
        }];
        let err = PlanIndex::from_specs("bbbbbbbbbbbbbbbb", self_loop).unwrap_err();
        assert!(err.to_string().contains("cycle"), "unexpected error: {err}");
    }

    #[test]
    fn file_wal_store_flock_and_inspect_existing_locked() {
        let dir = std::env::temp_dir().join(format!(
            "lab-engine-wal-test-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let wal_path = dir.join("plan.wal");

        let d = PoolCounts {
            vm_ram: 1024,
            claude: 1,
            codex: 0,
            agy: 0,
            inkling: 0,
        };
        let plan = PlanIndex::from_specs(
            "5555555555555555",
            vec![NodeSpec {
                parent: None,
                demands: d,
                max_cost_micros: 1_000,
            }],
        )
        .unwrap();
        let cap = PoolCounts {
            vm_ram: 4096,
            claude: 2,
            codex: 2,
            agy: 2,
            inkling: 1,
        };

        let store = FileWalStore::try_open_nonblocking(&wal_path).unwrap();
        assert!(store.free_bytes().unwrap() > 0);
        assert!(PlanWal::inspect_existing_locked(&store, &plan)
            .unwrap()
            .is_none());

        // Second nonblocking writer must fail immediately with WouldBlock.
        let err = FileWalStore::try_open_nonblocking(&wal_path)
            .err()
            .expect("flock must reject second writer");
        assert_eq!(err.kind(), io::ErrorKind::WouldBlock);

        let mut rec = PlanWal::open_or_create(store, &plan, cap, 5_000, 10).unwrap();
        rec.wal
            .append(&WalEvent::Admit {
                node: 0,
                node_id: plan.computer_ids[0].clone(),
                attempt: 1,
                worker_epoch: 0,
                ts_ms: 20,
            })
            .unwrap();
        drop(rec);

        // Reopen with blocking open and inspect under lock!
        let store2 = FileWalStore::open(&wal_path).unwrap();
        let existing = PlanWal::inspect_existing_locked(&store2, &plan)
            .unwrap()
            .expect("existing WAL state");
        assert_eq!(existing.capacity, cap);
        assert_eq!(existing.budget_cap, 5_000);
        assert_eq!(existing.active_meta[&0].attempt, 1);
        assert_eq!(existing.replayed_events, 2);
        drop(store2);

        let summary = verify_wal_bytes(&fs::read(&wal_path).unwrap(), &plan).unwrap();
        assert_eq!(summary.events, 2);
        assert_eq!(summary.active, 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn would_block_skips_large_nodes_without_blocking_small_nodes_or_retry_penalty() {
        let big = PoolCounts {
            vm_ram: 8192,
            claude: 1,
            codex: 0,
            agy: 0,
            inkling: 0,
        };
        let small = PoolCounts {
            vm_ram: 2048,
            claude: 1,
            codex: 0,
            agy: 0,
            inkling: 0,
        };
        let plan = PlanIndex::from_specs(
            "7777777777777777",
            vec![
                NodeSpec {
                    parent: None,
                    demands: big,
                    max_cost_micros: 500,
                },
                NodeSpec {
                    parent: None,
                    demands: big,
                    max_cost_micros: 500,
                },
                NodeSpec {
                    parent: None,
                    demands: small,
                    max_cost_micros: 500,
                },
            ],
        )
        .unwrap();
        let cfg = EngineConfig {
            capacity: PoolCounts {
                vm_ram: 32 * 1024,
                claude: 4,
                codex: 2,
                agy: 2,
                inkling: 1,
            },
            budget_cap: 10_000,
            max_retries: 0,
            disk_floor_bytes: 1_000,
            disk_resume_bytes: 2_000,
            backoff_base_ms: 1_000,
            backoff_max_ms: 8_000,
            mac_worker_id: "mac".into(),
            launch_width: 1,
            no_room_retry_ms: 1,
            busy_retry_ms: 5_000,
        };
        let mut host = FakeHost::default();
        host.would_block_ram_gte = Some(4096); // big nodes hit WouldBlock, small node fits!

        let mut engine = Engine::open(
            plan.clone(),
            MemWalStore::new(10_000),
            host,
            VecMetricsSink::default(),
            cfg.clone(),
            0,
        )
        .unwrap();

        let t1 = engine.tick(10).unwrap();
        assert_eq!(t1.spawn_failed, 0);
        // Node 0 hit WouldBlock -> reaped without retry penalty; Node 1 (>= 8192) skipped; Node 2 (2048) ADMITTED!
        assert_eq!(engine.core().state(0), NodeState::Pending);
        assert_eq!(engine.core().state(1), NodeState::Pending);
        assert_eq!(engine.core().state(2), NodeState::Active { attempt: 2 });
        assert_eq!(engine.retry_counts(), &[0, 0, 0]);
        assert_eq!(engine.core().allocated(), small);

        // WAL replay preserves retry_counts == [0, 0, 0].
        let persisted = engine.wal().store().clone();
        let rec =
            PlanWal::open_or_create(persisted, &plan, cfg.capacity, cfg.budget_cap, 20).unwrap();
        assert_eq!(rec.retry_counts, vec![0, 0, 0]);

        // Once room frees up, all remaining nodes admit and finish cleanly.
        assert!(engine.on_completion(2, 2, 0, 100, "h2".into(), 25).unwrap());
        engine.host_mut().would_block_ram_gte = None;
        let t2 = engine.tick(30).unwrap();
        assert_eq!(t2.admitted, 2);
        assert!(engine.on_completion(0, 3, 0, 100, "h0".into(), 40).unwrap());
        assert!(engine.on_completion(1, 4, 0, 100, "h1".into(), 41).unwrap());
        assert!(engine.is_done());
    }

    #[test]
    fn reconcile_terminal_failures_marks_failed_and_cascades_without_retry() {
        let d = PoolCounts {
            vm_ram: 1024,
            claude: 0,
            codex: 0,
            agy: 0,
            inkling: 1,
        };
        let plan = PlanIndex::from_specs(
            "8888888888888888",
            vec![
                NodeSpec {
                    parent: None,
                    demands: d,
                    max_cost_micros: 500,
                },
                NodeSpec {
                    parent: None,
                    demands: d,
                    max_cost_micros: 500,
                },
                NodeSpec {
                    parent: Some(0),
                    demands: d,
                    max_cost_micros: 500,
                },
                NodeSpec {
                    parent: Some(1),
                    demands: d,
                    max_cost_micros: 500,
                },
            ],
        )
        .unwrap();
        let cfg = EngineConfig {
            capacity: PoolCounts {
                vm_ram: 8192,
                claude: 2,
                codex: 2,
                agy: 2,
                inkling: 8,
            },
            budget_cap: 10_000,
            max_retries: 3,
            disk_floor_bytes: 1_000,
            disk_resume_bytes: 2_000,
            backoff_base_ms: 1_000,
            backoff_max_ms: 8_000,
            mac_worker_id: "mac".into(),
            launch_width: 1,
            no_room_retry_ms: 1,
            busy_retry_ms: 5_000,
        };

        let mut engine1 = Engine::open(
            plan.clone(),
            MemWalStore::new(10_000),
            FakeHost::default(),
            VecMetricsSink::default(),
            cfg.clone(),
            0,
        )
        .unwrap();
        assert_eq!(engine1.tick(10).unwrap().admitted, 2);
        let persisted = engine1.wal().store().clone();

        let mut crashed = FakeHost::default();
        crashed.artifacts.insert(
            (0, 1),
            ExitManifestDigest {
                cost_micros: 0,
                artifact_hash: "ready-hash".into(),
            },
        );
        crashed
            .terminal_failures
            .insert((1, 2), TerminalFailure { reason: "agent_failed".into(), cost_micros: 7 });

        let mut engine2 = Engine::open(
            plan,
            persisted,
            crashed,
            VecMetricsSink::default(),
            cfg,
            100,
        )
        .unwrap();

        assert_eq!(engine2.core().state(0), NodeState::Published { attempt: 1 });
        assert_eq!(
            engine2.core().state(1),
            NodeState::Failed { last_attempt: 2 }
        );
        assert_eq!(engine2.core().budget_spent(), 7, "what a failure cost is still counted");
        assert_eq!(engine2.core().state(2), NodeState::Pending);
        assert_eq!(
            engine2.core().state(3),
            NodeState::Failed { last_attempt: 0 }
        );
        assert_eq!(engine2.tick(200).unwrap().admitted, 1);
        assert!(engine2.on_completion(2, 3, 0, 0, "then-hash".into(), 300).unwrap());
        assert!(engine2.is_done());
    }
}
