//! Seeded Deterministic Simulation Testing (DST) harness driving the exact
//! production `Engine<SimWalStore, SimHost, VecMetricsSink>` (real `PlanWal`, real `rules::PlanCore`).
//!
//! Guarantees:
//! - 100% deterministic: SplitMix64 PRNG, `BinaryHeap<Reverse<(u64, u64, SimEvent)>>`,
//!   `BTreeMap`/`BTreeSet` only, zero `HashMap`/`HashSet`, zero `SystemTime`/`Instant`, and one
//!   thread per simulation. Large batches run independent simulations on several threads.
//! - Independent `SimOracle` recomputes every safety invariant from scratch after every event
//!   without trusting `PlanCore` counters, and verifies bounded liveness once faults stop.
//! - Every failure prints a copy-pasteable reproducer (`LAB_SIM_SCENARIO` + `LAB_SIM_SEED`).

use crate::engine::{
    verify_wal_bytes, Engine, EngineConfig, ExitManifestDigest, HostAdapter, HostSnapshot, Launch,
    Launched,
    LiveUnit, PlanIndex, PlanWal, TerminalFailure, VecMetricsSink, WalEvent, WalStore,
};
use rules::{NodeSpec, NodeState, Pool, PoolCounts, PoolFlags};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet, BinaryHeap, VecDeque},
    env, io,
    panic::{self, AssertUnwindSafe},
    sync::atomic::{AtomicU64, Ordering},
    thread,
    time::Duration,
};

const ALL_POOLS: [Pool; 5] = [
    Pool::VmRam,
    Pool::Claude,
    Pool::Codex,
    Pool::Agy,
    Pool::Inkling,
];

fn pool_from_ord(ord: u8) -> Pool {
    match ord {
        0 => Pool::VmRam,
        1 => Pool::Claude,
        2 => Pool::Codex,
        3 => Pool::Agy,
        _ => Pool::Inkling,
    }
}

fn pool_to_ord(p: Pool) -> u8 {
    match p {
        Pool::VmRam => 0,
        Pool::Claude => 1,
        Pool::Codex => 2,
        Pool::Agy => 3,
        Pool::Inkling => 4,
    }
}

fn attempt_of_state(s: NodeState) -> u64 {
    match s {
        NodeState::Pending => 0,
        NodeState::Active { attempt } => attempt,
        NodeState::Published { attempt } => attempt,
        NodeState::Failed { last_attempt } => last_attempt,
    }
}

fn any_pool_paused(engine: &Engine<SimWalStore, SimHost, VecMetricsSink>) -> bool {
    ALL_POOLS.iter().any(|&p| engine.core().is_pool_paused(p))
}

// ============================================================================
// 1. Deterministic Kernel: SplitMix64 PRNG, Event Queue, Ring Buffer
// ============================================================================

fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn derive_batch_seed(base_seed: u64, i: u64) -> u64 {
    splitmix64(base_seed.wrapping_add(i))
}

#[derive(Clone, Debug)]
struct SplitMix64Rng(u64);

impl SplitMix64Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn range(&mut self, lo: u64, hi: u64) -> u64 {
        assert!(
            lo < hi,
            "SplitMix64Rng::range requires lo < hi (got {lo}..{hi})"
        );
        lo + (self.next_u64() % (hi - lo))
    }

    fn chance(&mut self, num: u64, den: u64) -> bool {
        assert!(
            den > 0 && num <= den,
            "SplitMix64Rng::chance requires 0 <= num <= den"
        );
        (self.next_u64() % den) < num
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum SimEvent {
    Tick,
    Heartbeat {
        node: usize,
        attempt: u64,
    },
    EffectComplete {
        node: usize,
        attempt: u64,
        worker_epoch: u64,
        actual_cost_micros: u64,
        artifact_hash: String,
        deliver_delay_ms: u64,
        crash_before_deliver: bool,
    },
    DeliverCompletion {
        node: usize,
        attempt: u64,
        worker_epoch: u64,
        actual_cost_micros: u64,
        artifact_hash: String,
        is_zombie: bool,
    },
    DeliverFailure {
        node: usize,
        attempt: u64,
        worker_epoch: u64,
        spent_cost_micros: u64,
        retryable: bool,
        reason: String,
        is_zombie: bool,
    },
    DeliverStaleEpochProbe {
        node: usize,
        stale_epoch: u64,
    },
    Provider429 {
        pool_ord: u8,
        jitter_ms: u64,
    },
    MacReconnect,
    CrashCoordinator {
        inject_torn_tail: bool,
        drop_some_live: bool,
        restart_delay_ms: u64,
    },
    RestartCoordinator,
    SetDiskFree {
        free_bytes: u64,
    },
    InjectWalStorageFull,
    InjectWalStorageFullAfter {
        skip: usize,
    },
    InjectSpawnFailure,
    LaunchEnds {
        node: usize,
        attempt: u64,
    },
    EndFaultPhase,
}

#[derive(Clone, Debug)]
struct EventRing {
    buf: VecDeque<String>,
}

impl EventRing {
    const CAP: usize = 15;

    fn new() -> Self {
        Self {
            buf: VecDeque::with_capacity(Self::CAP),
        }
    }

    fn push(&mut self, entry: String) {
        if self.buf.len() == Self::CAP {
            self.buf.pop_front();
        }
        self.buf.push_back(entry);
    }

    fn format(&self) -> String {
        if self.buf.is_empty() {
            return "  <none>".to_owned();
        }
        self.buf
            .iter()
            .map(|e| format!("  {e}"))
            .collect::<Vec<_>>()
            .join("\n")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scenario {
    PostEffectCrash,
    TornWalTail,
    ZombieStaleReply,
    Claude429Storm,
    SilentStall,
    WorkerEpochFence,
    EnospcFloor,
    BudgetCap,
    ChaosAll7,
}

impl Scenario {
    fn name(self) -> &'static str {
        match self {
            Scenario::PostEffectCrash => "post_effect_crash",
            Scenario::TornWalTail => "torn_wal_tail",
            Scenario::ZombieStaleReply => "zombie_stale_reply",
            Scenario::Claude429Storm => "claude_429_storm",
            Scenario::SilentStall => "silent_stall",
            Scenario::WorkerEpochFence => "worker_epoch_fence",
            Scenario::EnospcFloor => "enospc_floor",
            Scenario::BudgetCap => "budget_cap",
            Scenario::ChaosAll7 => "chaos_all_7",
        }
    }

    fn from_name(s: &str) -> Option<Self> {
        match s {
            "post_effect_crash" => Some(Scenario::PostEffectCrash),
            "torn_wal_tail" => Some(Scenario::TornWalTail),
            "zombie_stale_reply" => Some(Scenario::ZombieStaleReply),
            "claude_429_storm" => Some(Scenario::Claude429Storm),
            "silent_stall" => Some(Scenario::SilentStall),
            "worker_epoch_fence" => Some(Scenario::WorkerEpochFence),
            "enospc_floor" => Some(Scenario::EnospcFloor),
            "budget_cap" => Some(Scenario::BudgetCap),
            "chaos_all_7" => Some(Scenario::ChaosAll7),
            _ => None,
        }
    }
}

// ============================================================================
// 2. Simulated Storage & Host Ports: SimWalStore & SimHost
// ============================================================================

#[derive(Clone, Debug)]
struct SimWalStore {
    bytes: Vec<u8>,
    free_bytes: u64,
    fail_next_append: Option<io::ErrorKind>,
    fail_append_after_n: Option<usize>,
    torn_tail_bytes: Option<Vec<u8>>,
    partial_write_storage_full: Option<(Vec<u8>, bool)>,
    fail_sync_after_write: Option<io::ErrorKind>,
    poisoned: bool,
}

impl SimWalStore {
    fn new(free_bytes: u64) -> Self {
        Self {
            bytes: Vec::new(),
            free_bytes,
            fail_next_append: None,
            fail_append_after_n: None,
            torn_tail_bytes: None,
            partial_write_storage_full: None,
            fail_sync_after_write: None,
            poisoned: false,
        }
    }

    fn from_bytes(bytes: Vec<u8>, free_bytes: u64) -> Self {
        Self {
            bytes,
            free_bytes,
            fail_next_append: None,
            fail_append_after_n: None,
            torn_tail_bytes: None,
            partial_write_storage_full: None,
            fail_sync_after_write: None,
            poisoned: false,
        }
    }

    fn inject_torn_tail(&mut self, tail: &[u8]) {
        assert!(
            !tail.contains(&b'\n'),
            "torn tail fragment must not contain newline"
        );
        self.bytes.extend_from_slice(tail);
    }
}

impl WalStore for SimWalStore {
    fn read_all(&self) -> io::Result<Vec<u8>> {
        Ok(self.bytes.clone())
    }

    fn truncate_and_sync(&mut self, len: u64) -> io::Result<()> {
        if self.poisoned {
            return Err(io::Error::other("WAL store poisoned"));
        }
        self.bytes.truncate(len as usize);
        Ok(())
    }

    fn append_and_sync(&mut self, bytes: &[u8]) -> io::Result<()> {
        if self.poisoned {
            return Err(io::Error::other("WAL store poisoned"));
        }
        if let Some(kind) = self.fail_next_append.take() {
            if kind != io::ErrorKind::StorageFull {
                self.poisoned = true;
            }
            return Err(io::Error::new(kind, "injected WAL append error"));
        }
        if let Some(rem) = self.fail_append_after_n {
            if rem == 0 {
                self.fail_append_after_n = None;
                return Err(io::Error::new(
                    io::ErrorKind::StorageFull,
                    "injected Nth WAL append StorageFull",
                ));
            } else {
                self.fail_append_after_n = Some(rem - 1);
            }
        }
        if let Some((partial, rollback_ok)) = self.partial_write_storage_full.take() {
            let good_offset = self.bytes.len();
            self.bytes.extend_from_slice(&partial);
            if rollback_ok {
                self.bytes.truncate(good_offset);
            } else {
                self.poisoned = true;
            }
            return Err(io::Error::new(
                io::ErrorKind::StorageFull,
                "injected partial WAL write + StorageFull",
            ));
        }
        if let Some(tail) = self.torn_tail_bytes.take() {
            self.bytes.extend_from_slice(&tail);
            self.poisoned = true;
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "injected torn WAL write",
            ));
        }
        self.bytes.extend_from_slice(bytes);
        if let Some(sync_kind) = self.fail_sync_after_write.take() {
            self.poisoned = true;
            return Err(io::Error::new(
                sync_kind,
                "injected WAL sync_all error after full write",
            ));
        }
        Ok(())
    }

    fn free_bytes(&self) -> io::Result<u64> {
        Ok(self.free_bytes)
    }

    fn is_poisoned(&self) -> bool {
        self.poisoned
    }
}

#[derive(Clone, Copy, Debug)]
struct InFlight {
    worker_epoch: u64,
    ram_mb: u64,
}

#[derive(Clone, Debug, Default)]
struct SimHost {
    live: BTreeMap<(usize, u64), LiveUnit>,
    zombies: Vec<(usize, u64, u64, String)>,
    completed_artifacts: BTreeMap<(usize, u64), ExitManifestDigest>,
    effect_counts: BTreeMap<usize, u32>,
    fail_next_spawn: bool,
    /// The next launch that fails leaves its computer on.
    leave_next_on: bool,
    /// Those that were left on so. After a crash they may come up after all.
    left_on: BTreeSet<(usize, u64)>,
    fail_stops: u32,
    /// How attempts failed, as their agents wrote it to disk. A restart reads this once their computer is off.
    exit_markers: BTreeMap<(usize, u64), TerminalFailure>,
    /// Nodes whose computer someone else has on.
    held: BTreeSet<usize>,
    waited: u64,
    /// As in `SystemdHost`: `probe_state` tells only of nodes that were active in the WAL or launched since.
    known: BTreeSet<usize>,
    would_block_ram_gte: Option<u64>,
    /// Never have room, for a reason that `vm_ram` doesn't tell.
    no_room_for: BTreeSet<usize>,
    next_run: u64,
    /// Whether a launch waits for its `SimEvent::LaunchEnds`, or ends as it begins.
    slow_launches: bool,
    in_flight: BTreeMap<(usize, u64), InFlight>,
    most_in_flight: usize,
    newly_begun: Vec<(usize, u64)>,
    /// Ended, but not yet taken by the engine.
    ended: Vec<((usize, u64), Result<String, io::ErrorKind>)>,
    spawn_log: Vec<(usize, u64, u64, bool)>,
    stop_log: Vec<(usize, u64, String)>,
    newly_spawned: Vec<(usize, u64, u64)>,
    newly_stopped: Vec<(usize, u64, u64, String)>,
}

impl SimHost {
    fn end_launch(&mut self, key: (usize, u64)) {
        let Some(InFlight { worker_epoch, ram_mb }) = self.in_flight.remove(&key) else {
            return; // the coordinator crashed since
        };
        let (node, attempt) = key;
        let refusal = if self.held.contains(&node) {
            self.waited += 1;
            Some(io::ErrorKind::ResourceBusy)
        } else if self.would_block_ram_gte.is_some_and(|lim| ram_mb >= lim)
            || self.no_room_for.contains(&node)
        {
            Some(io::ErrorKind::WouldBlock)
        } else {
            std::mem::take(&mut self.fail_next_spawn).then_some(io::ErrorKind::Other)
        };
        self.spawn_log.push((node, attempt, worker_epoch, refusal.is_none()));
        let failed = refusal == Some(io::ErrorKind::Other);
        let leaves_on = failed && std::mem::take(&mut self.leave_next_on);
        if leaves_on {
            self.left_on.insert(key);
        }
        let run = match refusal {
            Some(kind) if !leaves_on => Err(kind),
            _ => {
                self.next_run += 1;
                let run_name = format!("r{:04}", self.next_run);
                let unit = LiveUnit { node, attempt, worker_epoch, run_name: run_name.clone() };
                assert!(self.live.insert(key, unit).is_none(), "{key:?} launched twice");
                refusal.map_or(Ok(run_name), Err)
            }
        };
        self.ended.push((key, run));
    }

    /// The coordinator died. Of the launches it had in hand, `lands` says which still come up; the
    /// others left nothing. Nobody is told.
    fn abandon_launches(&mut self, mut lands: impl FnMut() -> bool) {
        for key in self.in_flight.keys().copied().collect::<Vec<_>>() {
            if lands() {
                self.end_launch(key);
            }
        }
        self.in_flight.clear();
        self.newly_begun.clear();
        self.newly_spawned.clear();
        for (key, _) in std::mem::take(&mut self.ended) {
            if let Some(unit) = self.live.get(&key) {
                self.newly_spawned.push((unit.node, unit.attempt, unit.worker_epoch));
            }
        }
    }

    fn record_effect_complete(
        &mut self,
        node: usize,
        attempt: u64,
        cost_micros: u64,
        artifact_hash: String,
    ) -> bool {
        if self.live.remove(&(node, attempt)).is_none() {
            return false;
        }
        *self.effect_counts.entry(node).or_insert(0) += 1;
        self.completed_artifacts.insert(
            (node, attempt),
            ExitManifestDigest {
                cost_micros,
                artifact_hash,
            },
        );
        true
    }
}

impl HostAdapter for SimHost {
    fn probe_state(&mut self, _plan_id: &str) -> io::Result<HostSnapshot> {
        Ok(HostSnapshot {
            live_units: self.live.values().filter(|u| self.known.contains(&u.node)).cloned().collect(),
            completed_artifacts: self.completed_artifacts.clone(),
        })
    }

    fn probe_terminal_failures(
        &mut self,
        _plan_id: &str,
    ) -> io::Result<BTreeMap<(usize, u64), TerminalFailure>> {
        let is_off = |key: &(usize, u64)| !self.live.contains_key(key);
        Ok(self.exit_markers.iter().filter(|(k, _)| is_off(k)).map(|(k, f)| (*k, f.clone())).collect())
    }

    fn begin_launch(&mut self, launch: Launch<'_>) {
        let Launch { node, attempt, worker_epoch, definition, .. } = launch;
        self.known.insert(node);
        let ram_mb = definition["demands"]["vm_ram"].as_u64().unwrap_or(1024);
        let begun = self.in_flight.insert((node, attempt), InFlight { worker_epoch, ram_mb });
        assert!(begun.is_none(), "{:?} launched twice", (node, attempt));
        self.most_in_flight = self.most_in_flight.max(self.in_flight.len());
        if self.slow_launches {
            self.newly_begun.push((node, attempt));
        } else {
            self.end_launch((node, attempt));
        }
    }

    fn take_launched(&mut self) -> Vec<Launched> {
        let mut launched = Vec::new();
        for ((node, attempt), run) in std::mem::take(&mut self.ended) {
            if run.is_ok() {
                let worker_epoch = self.live[&(node, attempt)].worker_epoch;
                self.newly_spawned.push((node, attempt, worker_epoch));
            }
            let run = run.map_err(|kind| io::Error::new(kind, "injected launch failure"));
            launched.push(Launched { node, attempt, run });
        }
        launched
    }

    fn stop_attempt(&mut self, _plan_id: &str, node: usize, attempt: u64) -> io::Result<()> {
        if self.live.contains_key(&(node, attempt)) && self.fail_stops > 0 {
            self.fail_stops -= 1;
            return Err(io::Error::other("injected stop failure"));
        }
        if let Some(u) = self.live.remove(&(node, attempt)) {
            self.left_on.remove(&(node, attempt));
            self.stop_log.push((node, attempt, u.run_name.clone()));
            let entry = (u.node, u.attempt, u.worker_epoch, u.run_name);
            self.zombies.push(entry.clone());
            self.newly_stopped.push(entry);
        }
        Ok(())
    }
}

// ============================================================================
// 3. Independent SimOracle (Never Trusts PlanCore Counters)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
struct EngineStateSnapshot {
    states: Vec<NodeState>,
    capacity: PoolCounts,
    allocated: PoolCounts,
    budget_cap: u64,
    budget_spent: u64,
    budget_reserved: u64,
    next_attempt: u64,
    active_meta: BTreeMap<usize, (u64, u64, Option<String>)>,
    retry_counts: Vec<u32>,
    published_hashes: BTreeMap<usize, String>,
    worker_epochs: BTreeMap<String, u64>,
}

impl EngineStateSnapshot {
    fn from_engine(engine: &Engine<SimWalStore, SimHost, VecMetricsSink>) -> Self {
        let core = engine.core();
        let states = (0..core.len()).map(|i| core.state(i)).collect();
        let active_meta = engine
            .active_meta()
            .iter()
            .map(|(&node, m)| (node, (m.attempt, m.worker_epoch, m.run_name.clone())))
            .collect();
        Self {
            states,
            capacity: core.capacity(),
            allocated: core.allocated(),
            budget_cap: core.budget_cap(),
            budget_spent: core.budget_spent(),
            budget_reserved: core.budget_reserved(),
            next_attempt: core.next_attempt(),
            active_meta,
            retry_counts: engine.retry_counts().to_vec(),
            published_hashes: engine.published_hashes().clone(),
            worker_epochs: engine.worker_epochs().clone(),
        }
    }
}

struct SimOracle {
    scenario: Scenario,
    seed: u64,
    plan: PlanIndex,
    config: EngineConfig,
    tick_ms: u64,
    step: u64,
    now_ms: u64,
    ring: EventRing,

    prev_states: Vec<NodeState>,
    prev_next_attempt: u64,
    last_seen_admit_attempt: u64,
    prev_budget_spent: u64,
    truth_budget_spent: u64,
    pending_failure_costs: BTreeMap<(usize, u64), u64>,
    truth_fatal_failed: BTreeSet<usize>,
    unpersisted_fatal_failures: BTreeSet<(usize, u64)>,
    truth_published: BTreeMap<usize, (u64, String)>,
    published_at_ms: BTreeMap<usize, u64>,
    admitted_at_ms: BTreeMap<usize, u64>,
    issued_attempts: BTreeMap<u64, usize>,
    node_max_attempt: Vec<u64>,

    oracle_disk_low: bool,
    oracle_backoff: BTreeMap<Pool, (u32, Option<u64>)>,
    expected_paused: PoolFlags,
    overrun_occurred: bool,
    last_wal_bytes: Vec<u8>,
    last_wal_replay: Option<EngineStateSnapshot>,

    storm_end_ms: Option<u64>,
    first_codex_published_ms: Option<u64>,
    zombie_active_checks: u64,
    stale_epoch_probes_checked: u64,
    post_effect_promotions: u64,
    stalls_reaped: u64,
    stalled_since_ms: BTreeMap<(usize, u64), u64>,
    expected_all_publish: bool,
}

impl SimOracle {
    fn new(
        scenario: Scenario,
        seed: u64,
        plan: PlanIndex,
        config: EngineConfig,
        tick_ms: u64,
        expected_all_publish: bool,
    ) -> Self {
        let n = plan.specs.len();
        Self {
            scenario,
            seed,
            plan,
            config,
            tick_ms,
            step: 0,
            now_ms: 0,
            ring: EventRing::new(),
            prev_states: vec![NodeState::Pending; n],
            prev_next_attempt: 1,
            last_seen_admit_attempt: 1,
            prev_budget_spent: 0,
            truth_budget_spent: 0,
            pending_failure_costs: BTreeMap::new(),
            truth_fatal_failed: BTreeSet::new(),
            unpersisted_fatal_failures: BTreeSet::new(),
            truth_published: BTreeMap::new(),
            published_at_ms: BTreeMap::new(),
            admitted_at_ms: BTreeMap::new(),
            issued_attempts: BTreeMap::new(),
            node_max_attempt: vec![0; n],
            oracle_disk_low: false,
            oracle_backoff: BTreeMap::new(),
            expected_paused: PoolFlags::none(),
            overrun_occurred: false,
            last_wal_bytes: Vec::new(),
            last_wal_replay: None,
            storm_end_ms: None,
            first_codex_published_ms: None,
            zombie_active_checks: 0,
            stale_epoch_probes_checked: 0,
            post_effect_promotions: 0,
            stalls_reaped: 0,
            stalled_since_ms: BTreeMap::new(),
            expected_all_publish,
        }
    }

    fn fail(&self, reason: &str) -> ! {
        panic!(
            "DST FAIL scenario={} seed=0x{:016x} step={} t_ms={}\nreason: {}\nrecent_events:\n{}\nrepro: LAB_SIM_SCENARIO={} LAB_SIM_SEED=0x{:016x} cargo test --release -p lab-engine --lib sim::repro_env -- --nocapture",
            self.scenario.name(),
            self.seed,
            self.step,
            self.now_ms,
            reason,
            self.ring.format(),
            self.scenario.name(),
            self.seed,
        );
    }

    fn note_event(&mut self, step: u64, now_ms: u64, desc: String) {
        self.step = step;
        self.now_ms = now_ms;
        let line = format!("[step={step} t={now_ms}] {desc}");
        if env::var("LAB_SIM_TRACE").is_ok() {
            eprintln!("{line}");
        }
        self.ring.push(line);
    }

    fn recompute_flags(disk_low: bool, backoff: &BTreeMap<Pool, (u32, Option<u64>)>) -> PoolFlags {
        let mut f = PoolFlags::none();
        for p in ALL_POOLS {
            let provider_paused = backoff.get(&p).is_some_and(|(_, until)| until.is_some());
            let paused = provider_paused || (p == Pool::VmRam && disk_low);
            f.set(p, paused);
        }
        f
    }

    fn note_rate_limit(&mut self, pool: Pool, jitter_ms: u64, now_ms: u64) {
        let entry = self.oracle_backoff.entry(pool).or_insert((0, None));
        entry.0 = entry.0.saturating_add(1);
        let shift = entry.0.saturating_sub(1).min(30);
        let exp = self
            .config
            .backoff_base_ms
            .saturating_mul(1u64 << shift)
            .min(self.config.backoff_max_ms);
        let until = now_ms.saturating_add(exp.saturating_add(jitter_ms));
        entry.1 = Some(entry.1.map_or(until, |prev| prev.max(until)));
        self.expected_paused = Self::recompute_flags(self.oracle_disk_low, &self.oracle_backoff);
    }

    fn note_provider_success(&mut self, pool: Pool) {
        if let Some(entry) = self.oracle_backoff.get_mut(&pool) {
            entry.0 = 0;
        }
    }

    fn compute_post_tick_pause(
        &self,
        free_bytes: u64,
        now_ms: u64,
    ) -> (bool, BTreeMap<Pool, (u32, Option<u64>)>, PoolFlags) {
        let mut disk_low = self.oracle_disk_low;
        if !disk_low && free_bytes < self.config.disk_floor_bytes {
            disk_low = true;
        } else if disk_low && free_bytes >= self.config.disk_resume_bytes {
            disk_low = false;
        }
        let mut backoff = self.oracle_backoff.clone();
        for entry in backoff.values_mut() {
            if entry.1.is_some_and(|until| now_ms >= until) {
                entry.1 = None;
            }
        }
        let flags = Self::recompute_flags(disk_low, &backoff);
        (disk_low, backoff, flags)
    }

    fn apply_tick_pause_transition(
        &mut self,
        engine: &Engine<SimWalStore, SimHost, VecMetricsSink>,
        free_bytes: u64,
        now_ms: u64,
        tick_succeeded: bool,
    ) {
        let (post_disk_low, post_backoff, post_flags) =
            self.compute_post_tick_pause(free_bytes, now_ms);
        if tick_succeeded {
            self.oracle_disk_low = post_disk_low;
            self.oracle_backoff = post_backoff;
            self.expected_paused = post_flags;
            return;
        }
        let core_paused = engine.core().paused();
        let non_vm_matches = |expected: PoolFlags| {
            [Pool::Claude, Pool::Codex, Pool::Agy, Pool::Inkling]
                .iter()
                .all(|&p| core_paused.get(p) == expected.get(p))
        };
        if engine.disk_low() == post_disk_low && non_vm_matches(post_flags) {
            self.oracle_disk_low = post_disk_low;
            self.oracle_backoff = post_backoff;
            self.expected_paused = post_flags;
        } else if engine.disk_low() == self.oracle_disk_low
            && non_vm_matches(self.expected_paused)
        {
            // Failed in steps 1-5 before check_disk_floor / take_expired ran.
        } else {
            self.oracle_disk_low = post_disk_low;
            self.oracle_backoff = post_backoff;
            self.expected_paused = post_flags;
        }
    }

    fn note_reconciled_or_flushed_spend(
        &mut self,
        engine: &Engine<SimWalStore, SimHost, VecMetricsSink>,
    ) {
        let core = engine.core();
        let host = engine.host();
        for i in 0..core.len() {
            let prev = self.prev_states[i];
            let cur = core.state(i);
            if prev != cur {
                if let NodeState::Published { attempt } = cur {
                    if let Some(art) = host.completed_artifacts.get(&(i, attempt)) {
                        self.truth_budget_spent =
                            self.truth_budget_spent.saturating_add(art.cost_micros);
                    }
                    if let NodeState::Active { attempt: old_att } = prev {
                        self.pending_failure_costs.remove(&(i, old_att));
                    }
                } else if let NodeState::Active { attempt: old_att } = prev {
                    if let Some(cost) = self.pending_failure_costs.remove(&(i, old_att)) {
                        self.truth_budget_spent = self.truth_budget_spent.saturating_add(cost);
                    }
                }
            }
        }
    }

    fn replay_wal_snapshot(&self, wal_bytes: &[u8]) -> Result<EngineStateSnapshot, String> {
        verify_wal_bytes(wal_bytes, &self.plan)
            .map_err(|e| format!("verify_wal_bytes failed: {e}"))?;
        let store = SimWalStore::from_bytes(wal_bytes.to_vec(), self.config.disk_resume_bytes);
        let rec = PlanWal::open_or_create(
            store,
            &self.plan,
            self.config.capacity,
            self.config.budget_cap,
            0,
        )
        .map_err(|e| format!("PlanWal replay failed: {e}"))?;
        let states = (0..rec.core.len()).map(|i| rec.core.state(i)).collect();
        let active_meta = rec
            .active_meta
            .iter()
            .map(|(&node, m)| (node, (m.attempt, m.worker_epoch, m.run_name.clone())))
            .collect();
        Ok(EngineStateSnapshot {
            states,
            capacity: rec.core.capacity(),
            allocated: rec.core.allocated(),
            budget_cap: rec.core.budget_cap(),
            budget_spent: rec.core.budget_spent(),
            budget_reserved: rec.core.budget_reserved(),
            next_attempt: rec.core.next_attempt(),
            active_meta,
            retry_counts: rec.retry_counts,
            published_hashes: rec.published_hashes,
            worker_epochs: rec.worker_epochs,
        })
    }

    /// Independent verification of ALL 8 safety invariants against the live `Engine`.
    fn check_safety(
        &mut self,
        engine: &Engine<SimWalStore, SimHost, VecMetricsSink>,
        step_had_wal_err: bool,
    ) {
        let core = engine.core();
        let n = self.plan.specs.len();
        assert_eq!(core.len(), n);

        let mut newly_admitted_any: Vec<(usize, u64)> = Vec::new();
        for i in 0..n {
            let prev = self.prev_states[i];
            let cur = core.state(i);
            if let NodeState::Active { attempt } = cur {
                if prev != cur {
                    newly_admitted_any.push((i, attempt));
                }
            }
            if matches!(cur, NodeState::Failed { .. }) {
                self.truth_fatal_failed.insert(i);
            }
            if let NodeState::Active { attempt: old_a } = prev {
                if cur != prev {
                    if let Some(stall_start) = self.stalled_since_ms.remove(&(i, old_a)) {
                        self.stalls_reaped += 1;
                        if self.scenario == Scenario::SilentStall {
                            let limit = stall_start
                                .saturating_add(self.config.stall_timeout_ms)
                                .saturating_add(self.tick_ms);
                            if self.now_ms > limit {
                                self.fail(&format!(
                                    "liveness: stalled attempt ({i}, {old_a}) reaped late at {} > {}",
                                    self.now_ms, limit
                                ));
                            }
                        }
                    }
                }
            }
        }

        // ---- Safety Invariant 1: Pool conservation & host live-unit accounting ----
        let mut sum_pools = PoolCounts::zero();
        for i in 0..n {
            if matches!(core.state(i), NodeState::Active { .. }) {
                let d = self.plan.specs[i].demands;
                sum_pools.vm_ram = sum_pools.vm_ram.saturating_add(d.vm_ram);
                sum_pools.claude = sum_pools.claude.saturating_add(d.claude);
                sum_pools.codex = sum_pools.codex.saturating_add(d.codex);
                sum_pools.agy = sum_pools.agy.saturating_add(d.agy);
                sum_pools.inkling = sum_pools.inkling.saturating_add(d.inkling);
            }
        }
        let alloc = core.allocated();
        let cap = core.capacity();
        for p in ALL_POOLS {
            if sum_pools.get(p) != alloc.get(p) {
                self.fail(&format!(
                    "pool conservation mismatch on {p:?}: recomputed={} core.allocated={}",
                    sum_pools.get(p),
                    alloc.get(p)
                ));
            }
            if alloc.get(p) > cap.get(p) {
                self.fail(&format!(
                    "pool capacity exceeded on {p:?}: allocated={} capacity={}",
                    alloc.get(p),
                    cap.get(p)
                ));
            }
        }

        let host = engine.host();
        for i in 0..n {
            if let NodeState::Active { attempt } = core.state(i) {
                let bound = engine.active_meta().get(&i).and_then(|m| m.run_name.as_ref());
                let has_run = bound.is_some() || engine.unbound_runs().contains_key(&(i, attempt));
                if has_run {
                    let stopped_pending_release = engine.pending_releases().contains_key(&(i, attempt));
                    let accounted = host.live.contains_key(&(i, attempt))
                        || host.completed_artifacts.contains_key(&(i, attempt))
                        || stopped_pending_release;
                    if !accounted {
                        self.fail(&format!(
                            "pool conservation mismatch: active node {i} attempt {attempt} has run_name but is missing from SimHost.live and pending_releases"
                        ));
                    }
                }
            }
        }
        for &(node, attempt) in host.live.keys() {
            if node >= n || core.state(node) != (NodeState::Active { attempt }) {
                self.fail(&format!(
                    "pool conservation mismatch: SimHost.live contains non-active unit ({node}, {attempt})"
                ));
            }
        }

        // ---- Safety Invariant 2: Budget conservation & exact independent truth_budget_spent ----
        let mut sum_budget: u128 = 0;
        for i in 0..n {
            if matches!(core.state(i), NodeState::Active { .. }) {
                sum_budget += self.plan.specs[i].max_cost_micros as u128;
            }
        }
        if sum_budget != core.budget_reserved() as u128 {
            self.fail(&format!(
                "budget reserved mismatch: recomputed={sum_budget} core.budget_reserved={}",
                core.budget_reserved()
            ));
        }
        if core.budget_spent() < self.prev_budget_spent {
            self.fail(&format!(
                "budget_spent regressed: prev={} now={}",
                self.prev_budget_spent,
                core.budget_spent()
            ));
        }
        if core.budget_spent() != self.truth_budget_spent {
            self.fail(&format!(
                "budget_spent mismatch: core={} truth={}",
                core.budget_spent(),
                self.truth_budget_spent
            ));
        }
        let had_new_admission =
            !newly_admitted_any.is_empty() || core.next_attempt() > self.last_seen_admit_attempt;
        if had_new_admission || !self.overrun_occurred {
            let total_committed = (core.budget_spent() as u128) + (core.budget_reserved() as u128);
            if total_committed > core.budget_cap() as u128 {
                self.fail(&format!(
                    "budget_spent + budget_reserved > budget_cap: {} + {} = {} > {}",
                    core.budget_spent(),
                    core.budget_reserved(),
                    total_committed,
                    core.budget_cap()
                ));
            }
        }

        // ---- Safety Invariant 3: DAG parent order ----
        for i in 0..n {
            if matches!(
                core.state(i),
                NodeState::Active { .. } | NodeState::Published { .. }
            ) {
                if let Some(p) = self.plan.specs[i].parent {
                    if !matches!(core.state(p), NodeState::Published { .. }) {
                        self.fail(&format!(
                            "child admitted before parent published: node {i} is {:?} while parent {p} is {:?}",
                            core.state(i),
                            core.state(p)
                        ));
                    }
                    if let (Some(&p_pub), Some(&c_adm)) =
                        (self.published_at_ms.get(&p), self.admitted_at_ms.get(&i))
                    {
                        if p_pub > c_adm {
                            self.fail(&format!(
                                "child admitted before parent published: parent {p} published at {p_pub} > child {i} admitted at {c_adm}"
                            ));
                        }
                    }
                }
            }
        }

        // ---- Safety Invariant 4: Published-cut immutability, ground-truth hash & fatal terminality ----
        for (&node, &(expected_att, ref expected_hash)) in &self.truth_published {
            let cur = core.state(node);
            if cur != (NodeState::Published { attempt: expected_att }) {
                self.fail(&format!(
                    "published node mutated: node {node} was Published({expected_att}), now {cur:?}"
                ));
            }
            if engine.published_hashes().get(&node) != Some(expected_hash) {
                self.fail(&format!(
                    "published node mutated: node {node} artifact_hash changed from {expected_hash} to {:?}",
                    engine.published_hashes().get(&node)
                ));
            }
        }
        for i in 0..n {
            if let NodeState::Published { attempt } = core.state(i) {
                let Some(truth_art) = host.completed_artifacts.get(&(i, attempt)) else {
                    self.fail(&format!(
                        "published without ground-truth artifact: node {i} attempt {attempt} missing from SimHost.completed_artifacts"
                    ));
                };
                if engine.published_hashes().get(&i) != Some(&truth_art.artifact_hash) {
                    self.fail(&format!(
                        "published artifact_hash mismatch: node {i} attempt {attempt} engine={:?} truth={}",
                        engine.published_hashes().get(&i),
                        truth_art.artifact_hash
                    ));
                }
                if !self.truth_published.contains_key(&i) {
                    self.truth_published
                        .insert(i, (attempt, truth_art.artifact_hash.clone()));
                    self.published_at_ms.insert(i, self.now_ms);
                    let d = self.plan.specs[i].demands;
                    if d.codex > 0 && d.claude == 0 && self.first_codex_published_ms.is_none() {
                        self.first_codex_published_ms = Some(self.now_ms);
                    }
                }
            }
        }
        for &node in &self.truth_fatal_failed {
            if matches!(self.prev_states[node], NodeState::Failed { .. })
                && core.state(node) != self.prev_states[node]
            {
                self.fail(&format!(
                    "fatal failure became free retry: failed node {node} changed from {:?} to {:?}",
                    self.prev_states[node],
                    core.state(node)
                ));
            }
            if host.effect_counts.get(&node).copied().unwrap_or(0) > 0 {
                self.fail(&format!(
                    "fatal failure became free retry: fatally failed node {node} executed an effect"
                ));
            }
        }
        for &(node, attempt) in &newly_admitted_any {
            if self.truth_fatal_failed.contains(&node) {
                self.fail(&format!(
                    "fatal failure became free retry: fatally failed node {node} re-admitted as attempt {attempt}"
                ));
            }
        }
        let unpersisted: Vec<(usize, u64)> =
            self.unpersisted_fatal_failures.iter().copied().collect();
        for (node, attempt) in unpersisted {
            match core.state(node) {
                NodeState::Active { attempt: a } if a == attempt => {}
                NodeState::Failed { .. } => {
                    self.unpersisted_fatal_failures.remove(&(node, attempt));
                    self.truth_fatal_failed.insert(node);
                }
                other => {
                    self.fail(&format!(
                        "fatal failure became free retry: unpersisted fatal attempt ({node}, {attempt}) became {other:?} without crashing"
                    ));
                }
            }
        }

        // ---- Safety Invariant 5: Monotonic unique AttemptId ----
        let cur_next = core.next_attempt();
        if cur_next < self.prev_next_attempt {
            self.fail(&format!(
                "non-monotonic attempt: next_attempt regressed from {} to {cur_next}",
                self.prev_next_attempt
            ));
        }
        if !newly_admitted_any.is_empty() && cur_next <= self.prev_next_attempt {
            self.fail(&format!(
                "non-monotonic attempt: next_attempt stayed at {cur_next} after admitting {:?}",
                newly_admitted_any
            ));
        }
        let mut seen_current_attempts: BTreeMap<u64, usize> = BTreeMap::new();
        for i in 0..n {
            let s = core.state(i);
            let a = attempt_of_state(s);
            match s {
                NodeState::Active { attempt } | NodeState::Published { attempt } => {
                    if attempt == 0 || attempt >= cur_next {
                        self.fail(&format!(
                            "non-monotonic attempt: node {i} state {s:?} has attempt {attempt} outside 1..{cur_next}"
                        ));
                    }
                }
                NodeState::Failed { last_attempt } => {
                    if last_attempt >= cur_next {
                        self.fail(&format!(
                            "non-monotonic attempt: failed node {i} has last_attempt {last_attempt} >= next_attempt {cur_next}"
                        ));
                    }
                }
                NodeState::Pending => {}
            }
            if a > 0 {
                if let Some(other) = seen_current_attempts.insert(a, i) {
                    self.fail(&format!(
                        "duplicate attempt id: nodes {other} and {i} share attempt {a}"
                    ));
                }
            }
        }
        for &(node, attempt) in &newly_admitted_any {
            if attempt <= self.node_max_attempt[node] {
                self.fail(&format!(
                    "non-monotonic attempt: node {node} received attempt {attempt} <= previous {}",
                    self.node_max_attempt[node]
                ));
            }
            if let Some(&prev_node) = self.issued_attempts.get(&attempt) {
                self.fail(&format!(
                    "duplicate attempt id: attempt {attempt} already issued to node {prev_node}, now node {node}"
                ));
            }
            self.issued_attempts.insert(attempt, node);
            self.node_max_attempt[node] = attempt;
            self.admitted_at_ms.insert(node, self.now_ms);
        }

        // ---- Safety Invariant 6: Independent pause & disk-floor isolation ----
        for &(node, _attempt) in &newly_admitted_any {
            if self.oracle_disk_low {
                self.fail(&format!(
                    "admitted below disk floor: node {node} admitted while free_bytes={} (floor={}, resume={})",
                    engine.wal().store().free_bytes,
                    self.config.disk_floor_bytes,
                    self.config.disk_resume_bytes
                ));
            }
            let d = self.plan.specs[node].demands;
            for p in ALL_POOLS {
                if d.get(p) > 0 && (self.expected_paused.get(p) || core.is_pool_paused(p)) {
                    self.fail(&format!(
                        "admitted node while demanded pool paused: node {node} demands {} of paused pool {p:?} (expected_paused={}, core_paused={})",
                        d.get(p),
                        self.expected_paused.get(p),
                        core.is_pool_paused(p)
                    ));
                }
            }
        }
        for p in [Pool::Claude, Pool::Codex, Pool::Agy, Pool::Inkling] {
            if core.is_pool_paused(p) != self.expected_paused.get(p) {
                self.fail(&format!(
                    "pool pause isolation mismatch on {p:?}: core_paused={} expected_paused={}",
                    core.is_pool_paused(p),
                    self.expected_paused.get(p)
                ));
            }
        }
        if engine.disk_low() && !core.is_pool_paused(Pool::VmRam) {
            self.fail(
                "pool pause isolation mismatch on VmRam: disk_low is true but VmRam is unpaused",
            );
        }
        if self.scenario == Scenario::Claude429Storm && self.expected_paused.claude {
            let claude_ram: u64 = (0..n)
                .filter(|&i| {
                    matches!(core.state(i), NodeState::Active { .. })
                        && self.plan.specs[i].demands.claude > 0
                })
                .map(|i| self.plan.specs[i].demands.vm_ram)
                .sum();
            if claude_ram > 0 {
                self.fail(&format!(
                    "admitted node while demanded pool paused: {claude_ram} MiB VM RAM allocated to Claude nodes while Pool::Claude paused"
                ));
            }
        }

        // ---- Safety Invariant 7: Full WAL-replay equivalence ----
        let wal_bytes = &engine.wal().store().bytes;
        if self.last_wal_replay.is_none() || *wal_bytes != self.last_wal_bytes {
            match self.replay_wal_snapshot(wal_bytes) {
                Ok(snap) => {
                    self.last_wal_bytes = wal_bytes.clone();
                    self.last_wal_replay = Some(snap);
                }
                Err(err) => {
                    self.fail(&format!("Core diverged from WAL: {err}"));
                }
            }
        }
        let live_snap = EngineStateSnapshot::from_engine(engine);
        let replay_snap = self.last_wal_replay.as_ref().unwrap();
        if live_snap != *replay_snap {
            self.fail(&format!(
                "Core diverged from WAL (step_had_wal_err={step_had_wal_err}): live={live_snap:?} != wal_replay={replay_snap:?}"
            ));
        }

        // ---- Safety Invariant 8: No double execution ----
        for (&node, &count) in &engine.host().effect_counts {
            if count > 1 {
                self.fail(&format!(
                    "double execution after post-effect crash: node {node} effect ran {count} times"
                ));
            }
        }

        // ---- Safety Invariant 9: Every admitted attempt was launched, and is bound to its own run ----
        let host = engine.host();
        let in_hand: BTreeSet<(usize, u64)> =
            host.in_flight.keys().copied().chain(host.ended.iter().map(|&(key, _)| key)).collect();
        if *engine.launching() != in_hand || in_hand.len() > self.config.launch_width {
            self.fail(&format!(
                "lost track of a launch: engine waits for {:?}, host has {in_hand:?}",
                engine.launching()
            ));
        }
        for &(node, attempt) in engine.launching() {
            if core.state(node) != (NodeState::Active { attempt }) {
                self.fail(&format!("gave up an attempt being launched: {:?}", (node, attempt)));
            }
        }
        for (&node, meta) in engine.active_meta() {
            let key = (node, meta.attempt);
            let live = engine.host().live.get(&key).map(|u| &u.run_name);
            match &meta.run_name {
                None if !engine.launching().contains(&key)
                    && !engine.unbound_runs().contains_key(&key)
                    && !engine.pending_releases().contains_key(&key) =>
                {
                    self.fail(&format!("admitted but never launched: {key:?} has no run"));
                }
                Some(bound) if live.is_some_and(|run| run != bound) => {
                    self.fail(&format!(
                        "bound to another launch's run: {key:?} is {live:?}, not {bound}"
                    ));
                }
                _ => {}
            }
        }

        self.prev_states = live_snap.states;
        self.prev_next_attempt = cur_next;
        self.last_seen_admit_attempt = cur_next;
        self.prev_budget_spent = core.budget_spent();
    }

    fn check_shadow_core_rejects_stale_attempt(
        &mut self,
        engine: &Engine<SimWalStore, SimHost, VecMetricsSink>,
        node: usize,
        stale_attempt: u64,
        cost_micros: u64,
    ) {
        let NodeState::Active {
            attempt: active_attempt,
        } = engine.core().state(node)
        else {
            return;
        };
        if active_attempt == stale_attempt {
            return;
        }
        self.zombie_active_checks += 1;

        let store = SimWalStore::from_bytes(
            engine.wal().store().bytes.clone(),
            self.config.disk_resume_bytes,
        );
        let Ok(mut rec) = PlanWal::open_or_create(
            store,
            &self.plan,
            self.config.capacity,
            self.config.budget_cap,
            0,
        ) else {
            self.fail("Core diverged from WAL: shadow replay failed during zombie check");
        };

        let before_state = rec.core.state(node);
        let before_alloc = rec.core.allocated();
        let before_spent = rec.core.budget_spent();
        let before_res = rec.core.budget_reserved();

        if rec.core.publish(node, stale_attempt, cost_micros)
            || rec.core.state(node) != before_state
            || rec.core.allocated() != before_alloc
            || rec.core.budget_spent() != before_spent
            || rec.core.budget_reserved() != before_res
        {
            self.fail(&format!(
                "zombie reply mutated active attempt: PlanCore::publish accepted stale attempt {stale_attempt} while attempt {active_attempt} active on node {node}"
            ));
        }
        if rec.core.reap(node, stale_attempt, cost_micros)
            || rec.core.state(node) != before_state
            || rec.core.allocated() != before_alloc
            || rec.core.budget_spent() != before_spent
            || rec.core.budget_reserved() != before_res
        {
            self.fail(&format!(
                "zombie reply mutated active attempt: PlanCore::reap accepted stale attempt {stale_attempt} while attempt {active_attempt} active on node {node}"
            ));
        }
        if rec.core.fail(node, stale_attempt, cost_micros)
            || rec.core.state(node) != before_state
            || rec.core.allocated() != before_alloc
            || rec.core.budget_spent() != before_spent
            || rec.core.budget_reserved() != before_res
        {
            self.fail(&format!(
                "zombie reply mutated active attempt: PlanCore::fail accepted stale attempt {stale_attempt} while attempt {active_attempt} active on node {node}"
            ));
        }
    }

    fn has_failed_ancestor(
        &self,
        engine: &Engine<SimWalStore, SimHost, VecMetricsSink>,
        mut node: usize,
    ) -> bool {
        while let Some(p) = self.plan.specs[node].parent {
            if matches!(engine.core().state(p), NodeState::Failed { .. }) {
                return true;
            }
            node = p;
        }
        false
    }

    fn ancestor_unaffordable(
        &self,
        engine: &Engine<SimWalStore, SimHost, VecMetricsSink>,
        mut node: usize,
    ) -> bool {
        let cap = engine.core().capacity();
        let spent = engine.core().budget_spent();
        let budget_cap = engine.core().budget_cap();
        loop {
            let spec = self.plan.specs[node];
            let fits_cap = ALL_POOLS.iter().all(|&p| spec.demands.get(p) <= cap.get(p));
            let fits_budget = spent
                .checked_add(spec.max_cost_micros)
                .is_some_and(|tot| tot <= budget_cap);
            if !matches!(engine.core().state(node), NodeState::Published { .. })
                && (!fits_cap || !fits_budget)
            {
                return true;
            }
            match spec.parent {
                Some(p) => node = p,
                None => return false,
            }
        }
    }

    fn check_liveness(&self, engine: &Engine<SimWalStore, SimHost, VecMetricsSink>) {
        let core = engine.core();

        if core.allocated() != PoolCounts::zero() {
            self.fail(&format!(
                "liveness: non-zero allocated pools at end: {:?}",
                core.allocated()
            ));
        }
        if core.budget_reserved() != 0 {
            self.fail(&format!(
                "liveness: non-zero budget_reserved at end: {}",
                core.budget_reserved()
            ));
        }
        if !engine.host().live.is_empty() {
            self.fail(&format!(
                "liveness: leaked live units in SimHost at end: {:?}",
                engine.host().live
            ));
        }

        for i in 0..core.len() {
            let st = core.state(i);
            if self.has_failed_ancestor(engine, i) {
                if !matches!(st, NodeState::Failed { .. }) {
                    self.fail(&format!(
                        "liveness: node {i} with failed ancestor is {st:?} instead of Failed"
                    ));
                }
                continue;
            }
            if matches!(st, NodeState::Failed { .. }) {
                if self.expected_all_publish {
                    self.fail(&format!(
                        "liveness: reachable node not published: node {i} unexpectedly Failed({st:?})"
                    ));
                }
                continue;
            }
            if !self.ancestor_unaffordable(engine, i) && !matches!(st, NodeState::Published { .. }) {
                self.fail(&format!(
                    "liveness: reachable node not published: node {i} ended in {st:?}"
                ));
            }
            if self.expected_all_publish && !matches!(st, NodeState::Published { .. }) {
                self.fail(&format!(
                    "liveness: reachable node not published: node {i} ended in {st:?}"
                ));
            }
        }
        if !engine.is_quiescent() {
            self.fail("liveness: engine not quiescent at end of simulation");
        }

        match self.scenario {
            Scenario::Claude429Storm => {
                let storm_end = self.storm_end_ms.expect("storm_end_ms must be set");
                match self.first_codex_published_ms {
                    Some(t) if t < storm_end => {}
                    other => {
                        self.fail(&format!(
                            "liveness: codex blocked during claude 429 storm: first_codex_published_ms={other:?}, storm_end_ms={storm_end}"
                        ));
                    }
                }
            }
            Scenario::PostEffectCrash => {
                if self.post_effect_promotions == 0 {
                    self.fail("coverage: post_effect_crash recorded zero artifact promotions");
                }
            }
            Scenario::ZombieStaleReply => {
                if self.zombie_active_checks == 0 {
                    self.fail("coverage: zombie_stale_reply never delivered a zombie against an active newer attempt");
                }
            }
            Scenario::SilentStall => {
                if self.stalls_reaped == 0 {
                    self.fail("coverage: silent_stall recorded zero stall reaps");
                }
            }
            Scenario::WorkerEpochFence => {
                if self.stale_epoch_probes_checked == 0 {
                    self.fail("coverage: worker_epoch_fence checked zero stale-epoch probes against active attempts");
                }
            }
            _ => {}
        }
    }
}

// ============================================================================
// 4. Scenario Generators & Single-Threaded Simulation Driver
// ============================================================================

struct ScenarioSetup {
    plan: PlanIndex,
    config: EngineConfig,
    tick_ms: u64,
    fault_end_ms: u64,
    t_max_ms: u64,
    initial_free_bytes: u64,
    expected_all_publish: bool,
    allow_overruns: bool,
    storm_end_ms: Option<u64>,
}

fn gen_dag_specs(
    rng: &mut SplitMix64Rng,
    node_count: usize,
    force_mac_nodes: usize,
    multi_agent: bool,
    cost_lo: u64,
    cost_hi: u64,
) -> Vec<NodeSpec> {
    let mut specs = Vec::with_capacity(node_count);
    for i in 0..node_count {
        let parent = if i == 0 || rng.chance(1, 3) {
            None
        } else {
            Some(rng.range(0, i as u64) as usize)
        };
        let vm_ram = rng.range(1, 5) * 1024;
        let (mut claude, mut codex, mut agy) = (0u64, 0u64, 0u64);
        if multi_agent && rng.chance(1, 2) {
            if rng.chance(2, 3) {
                claude = 1;
            }
            if rng.chance(2, 3) {
                codex = 1;
            }
            if rng.chance(1, 2) || (claude == 0 && codex == 0) {
                agy = 1;
            }
        } else {
            match rng.range(0, 3) {
                0 => claude = 1,
                1 => codex = 1,
                _ => agy = 1,
            }
        }
        let inkling = if i < force_mac_nodes || rng.chance(1, 4) {
            1
        } else {
            0
        };
        let max_cost_micros = rng.range(cost_lo, cost_hi);
        specs.push(NodeSpec {
            parent,
            demands: PoolCounts {
                vm_ram,
                claude,
                codex,
                agy,
                inkling,
            },
            max_cost_micros,
        });
    }
    specs
}

fn build_scenario(scenario: Scenario, seed: u64, rng: &mut SplitMix64Rng) -> ScenarioSetup {
    let plan_id = format!("{seed:016x}");
    match scenario {
        Scenario::PostEffectCrash => {
            let n = rng.range(3, 7) as usize;
            let specs = gen_dag_specs(rng, n, 1, true, 800, 1_600);
            let total_cost: u64 = specs.iter().map(|s| s.max_cost_micros).sum();
            let config = EngineConfig {
                capacity: PoolCounts {
                    vm_ram: 12 * 1024,
                    claude: 3,
                    codex: 3,
                    agy: 3,
                    inkling: 1,
                },
                budget_cap: total_cost * 3,
                max_retries: 8,
                stall_timeout_ms: 4_000,
                disk_floor_bytes: 2_000,
                disk_resume_bytes: 4_000,
                backoff_base_ms: 500,
                backoff_max_ms: 4_000,
                mac_worker_id: "mac".into(),
                launch_width: 1,
                no_room_retry_ms: 1,
                busy_retry_ms: 5_000,
            };
            ScenarioSetup {
                plan: PlanIndex::from_specs(plan_id, specs).unwrap(),
                config,
                tick_ms: 100,
                fault_end_ms: 10_000,
                t_max_ms: 120_000,
                initial_free_bytes: 50_000,
                expected_all_publish: true,
                allow_overruns: false,
                storm_end_ms: None,
            }
        }
        Scenario::TornWalTail => {
            let n = rng.range(4, 9) as usize;
            let specs = gen_dag_specs(rng, n, 1, true, 500, 1_500);
            let total_cost: u64 = specs.iter().map(|s| s.max_cost_micros).sum();
            let config = EngineConfig {
                capacity: PoolCounts {
                    vm_ram: 10 * 1024,
                    claude: 2,
                    codex: 2,
                    agy: 2,
                    inkling: 1,
                },
                budget_cap: total_cost * 3,
                max_retries: 10,
                stall_timeout_ms: 3_000,
                disk_floor_bytes: 2_000,
                disk_resume_bytes: 4_000,
                backoff_base_ms: 400,
                backoff_max_ms: 4_000,
                mac_worker_id: "mac".into(),
                launch_width: 1,
                no_room_retry_ms: 1,
                busy_retry_ms: 5_000,
            };
            ScenarioSetup {
                plan: PlanIndex::from_specs(plan_id, specs).unwrap(),
                config,
                tick_ms: 100,
                fault_end_ms: 8_000,
                t_max_ms: 120_000,
                initial_free_bytes: 50_000,
                expected_all_publish: true,
                allow_overruns: false,
                storm_end_ms: None,
            }
        }
        Scenario::ZombieStaleReply => {
            let n = rng.range(3, 7) as usize;
            let specs = gen_dag_specs(rng, n, 1, false, 600, 1_200);
            let total_cost: u64 = specs.iter().map(|s| s.max_cost_micros).sum();
            let config = EngineConfig {
                capacity: PoolCounts {
                    vm_ram: 12 * 1024,
                    claude: 3,
                    codex: 3,
                    agy: 3,
                    inkling: 1,
                },
                budget_cap: total_cost * 4,
                max_retries: 12,
                stall_timeout_ms: 1_500,
                disk_floor_bytes: 2_000,
                disk_resume_bytes: 4_000,
                backoff_base_ms: 400,
                backoff_max_ms: 4_000,
                mac_worker_id: "mac".into(),
                launch_width: 1,
                no_room_retry_ms: 1,
                busy_retry_ms: 5_000,
            };
            ScenarioSetup {
                plan: PlanIndex::from_specs(plan_id, specs).unwrap(),
                config,
                tick_ms: 100,
                fault_end_ms: 10_000,
                t_max_ms: 150_000,
                initial_free_bytes: 50_000,
                expected_all_publish: true,
                allow_overruns: false,
                storm_end_ms: None,
            }
        }
        Scenario::Claude429Storm => {
            let claude_n = rng.range(2, 5) as usize;
            let codex_n = rng.range(2, 5) as usize;
            let mut specs = Vec::with_capacity(claude_n + codex_n);
            for i in 0..claude_n {
                specs.push(NodeSpec {
                    parent: if i == 0 || rng.chance(1, 2) {
                        None
                    } else {
                        Some(i - 1)
                    },
                    demands: PoolCounts {
                        vm_ram: 2048,
                        claude: 1,
                        codex: 0,
                        agy: 0,
                        inkling: 0,
                    },
                    max_cost_micros: rng.range(500, 1_200),
                });
            }
            for j in 0..codex_n {
                let idx = claude_n + j;
                specs.push(NodeSpec {
                    parent: if j == 0 || rng.chance(1, 2) {
                        None
                    } else {
                        Some(idx - 1)
                    },
                    demands: PoolCounts {
                        vm_ram: 2048,
                        claude: 0,
                        codex: 1,
                        agy: 0,
                        inkling: 0,
                    },
                    max_cost_micros: rng.range(500, 1_200),
                });
            }
            let total_cost: u64 = specs.iter().map(|s| s.max_cost_micros).sum();
            let storm_end = rng.range(10_000, 16_000);
            let config = EngineConfig {
                capacity: PoolCounts {
                    vm_ram: 6 * 1024,
                    claude: 2,
                    codex: 2,
                    agy: 2,
                    inkling: 1,
                },
                budget_cap: total_cost * 3,
                max_retries: 8,
                stall_timeout_ms: 4_000,
                disk_floor_bytes: 2_000,
                disk_resume_bytes: 4_000,
                backoff_base_ms: 1_000,
                backoff_max_ms: 4_000,
                mac_worker_id: "mac".into(),
                launch_width: 1,
                no_room_retry_ms: 1,
                busy_retry_ms: 5_000,
            };
            ScenarioSetup {
                plan: PlanIndex::from_specs(plan_id, specs).unwrap(),
                config,
                tick_ms: 100,
                fault_end_ms: storm_end,
                t_max_ms: 150_000,
                initial_free_bytes: 50_000,
                expected_all_publish: true,
                allow_overruns: false,
                storm_end_ms: Some(storm_end),
            }
        }
        Scenario::SilentStall => {
            let n = rng.range(3, 7) as usize;
            let specs = gen_dag_specs(rng, n, 1, false, 600, 1_400);
            let total_cost: u64 = specs.iter().map(|s| s.max_cost_micros).sum();
            let config = EngineConfig {
                capacity: PoolCounts {
                    vm_ram: 10 * 1024,
                    claude: 2,
                    codex: 2,
                    agy: 2,
                    inkling: 1,
                },
                budget_cap: total_cost * 3,
                max_retries: 8,
                stall_timeout_ms: 2_000,
                disk_floor_bytes: 2_000,
                disk_resume_bytes: 4_000,
                backoff_base_ms: 500,
                backoff_max_ms: 4_000,
                mac_worker_id: "mac".into(),
                launch_width: 1,
                no_room_retry_ms: 1,
                busy_retry_ms: 5_000,
            };
            ScenarioSetup {
                plan: PlanIndex::from_specs(plan_id, specs).unwrap(),
                config,
                tick_ms: 200,
                fault_end_ms: 12_000,
                t_max_ms: 150_000,
                initial_free_bytes: 50_000,
                expected_all_publish: true,
                allow_overruns: false,
                storm_end_ms: None,
            }
        }
        Scenario::WorkerEpochFence => {
            let n = rng.range(3, 6) as usize;
            let mut specs = gen_dag_specs(rng, n, n, false, 600, 1_400);
            specs[0].parent = None;
            specs[0].demands.inkling = 1;
            let total_cost: u64 = specs.iter().map(|s| s.max_cost_micros).sum();
            let config = EngineConfig {
                capacity: PoolCounts {
                    vm_ram: 12 * 1024,
                    claude: 3,
                    codex: 3,
                    agy: 3,
                    inkling: 2,
                },
                budget_cap: total_cost * 4,
                max_retries: 10,
                stall_timeout_ms: 4_000,
                disk_floor_bytes: 2_000,
                disk_resume_bytes: 4_000,
                backoff_base_ms: 500,
                backoff_max_ms: 4_000,
                mac_worker_id: "mac".into(),
                launch_width: 1,
                no_room_retry_ms: 1,
                busy_retry_ms: 5_000,
            };
            ScenarioSetup {
                plan: PlanIndex::from_specs(plan_id, specs).unwrap(),
                config,
                tick_ms: 100,
                fault_end_ms: 12_000,
                t_max_ms: 150_000,
                initial_free_bytes: 50_000,
                expected_all_publish: true,
                allow_overruns: false,
                storm_end_ms: None,
            }
        }
        Scenario::EnospcFloor => {
            let n = rng.range(4, 7) as usize;
            let mut specs = gen_dag_specs(rng, n, 1, false, 500, 1_200);
            specs[0].parent = None;
            specs[1].parent = None;
            specs[2].parent = None;
            specs[0].demands.vm_ram = 2048;
            specs[1].demands.vm_ram = 2048;
            specs[2].demands.vm_ram = 2048;
            let total_cost: u64 = specs.iter().map(|s| s.max_cost_micros).sum();
            let config = EngineConfig {
                capacity: PoolCounts {
                    vm_ram: 4 * 1024,
                    claude: 2,
                    codex: 2,
                    agy: 2,
                    inkling: 1,
                },
                budget_cap: total_cost * 3,
                max_retries: 8,
                stall_timeout_ms: 5_000,
                disk_floor_bytes: 2_000,
                disk_resume_bytes: 4_000,
                backoff_base_ms: 500,
                backoff_max_ms: 4_000,
                mac_worker_id: "mac".into(),
                launch_width: 1,
                no_room_retry_ms: 1,
                busy_retry_ms: 5_000,
            };
            ScenarioSetup {
                plan: PlanIndex::from_specs(plan_id, specs).unwrap(),
                config,
                tick_ms: 100,
                fault_end_ms: 8_000,
                t_max_ms: 150_000,
                initial_free_bytes: 10_000,
                expected_all_publish: true,
                allow_overruns: false,
                storm_end_ms: None,
            }
        }
        Scenario::BudgetCap => {
            let n = rng.range(4, 8) as usize;
            let mut specs = Vec::with_capacity(n);
            for i in 0..n {
                specs.push(NodeSpec {
                    parent: if i < 2 || rng.chance(2, 3) {
                        None
                    } else {
                        Some(rng.range(0, i as u64) as usize)
                    },
                    demands: PoolCounts {
                        vm_ram: 1024,
                        claude: u64::from(i % 3 == 0),
                        codex: u64::from(i % 3 == 1),
                        agy: u64::from(i % 3 == 2),
                        inkling: 0,
                    },
                    max_cost_micros: 1_000,
                });
            }
            let cap_nodes = rng.range(1, 3);
            let budget_cap = cap_nodes * 1_000 + rng.range(0, 500);
            let config = EngineConfig {
                capacity: PoolCounts {
                    vm_ram: 8 * 1024,
                    claude: 4,
                    codex: 4,
                    agy: 4,
                    inkling: 1,
                },
                budget_cap,
                max_retries: 4,
                stall_timeout_ms: 4_000,
                disk_floor_bytes: 2_000,
                disk_resume_bytes: 4_000,
                backoff_base_ms: 500,
                backoff_max_ms: 4_000,
                mac_worker_id: "mac".into(),
                launch_width: 1,
                no_room_retry_ms: 1,
                busy_retry_ms: 5_000,
            };
            ScenarioSetup {
                plan: PlanIndex::from_specs(plan_id, specs).unwrap(),
                config,
                tick_ms: 100,
                fault_end_ms: 4_000,
                t_max_ms: 100_000,
                initial_free_bytes: 50_000,
                expected_all_publish: false,
                allow_overruns: false,
                storm_end_ms: None,
            }
        }
        Scenario::ChaosAll7 => {
            let n = rng.range(4, 13) as usize;
            let specs = gen_dag_specs(rng, n, 1, true, 600, 1_800);
            let total_cost: u64 = specs.iter().map(|s| s.max_cost_micros).sum();
            let max_ram = specs.iter().map(|s| s.demands.vm_ram).max().unwrap_or(1024);
            let max_claude = specs
                .iter()
                .map(|s| s.demands.claude)
                .max()
                .unwrap_or(1)
                .max(1);
            let max_codex = specs
                .iter()
                .map(|s| s.demands.codex)
                .max()
                .unwrap_or(1)
                .max(1);
            let max_agy = specs.iter().map(|s| s.demands.agy).max().unwrap_or(1).max(1);
            let max_inkling = specs
                .iter()
                .map(|s| s.demands.inkling)
                .max()
                .unwrap_or(1)
                .max(1);

            let tight_budget = rng.chance(1, 3);
            let allow_overruns = rng.chance(1, 3);
            let budget_cap = if tight_budget {
                let min_node = specs.iter().map(|s| s.max_cost_micros).min().unwrap_or(600);
                let hi = (total_cost / 2).max(min_node + 500);
                rng.range(min_node, hi + 1)
            } else {
                total_cost * 4
            };
            let config = EngineConfig {
                capacity: PoolCounts {
                    vm_ram: max_ram + rng.range(1, 5) * 1024,
                    claude: max_claude + rng.range(0, 3),
                    codex: max_codex + rng.range(0, 3),
                    agy: max_agy + rng.range(0, 3),
                    inkling: max_inkling + rng.range(0, 2),
                },
                budget_cap,
                max_retries: rng.range(2, 7) as u32,
                stall_timeout_ms: rng.range(1_500, 3_500),
                disk_floor_bytes: 2_000,
                disk_resume_bytes: 4_000,
                backoff_base_ms: 400,
                backoff_max_ms: 3_200,
                mac_worker_id: "mac".into(),
                launch_width: 1,
                no_room_retry_ms: 1,
                busy_retry_ms: 5_000,
            };
            ScenarioSetup {
                plan: PlanIndex::from_specs(plan_id, specs).unwrap(),
                config,
                tick_ms: 150,
                fault_end_ms: rng.range(8_000, 16_000),
                t_max_ms: 300_000,
                initial_free_bytes: 20_000,
                expected_all_publish: false,
                allow_overruns,
                storm_end_ms: None,
            }
        }
    }
}

struct Simulator {
    scenario: Scenario,
    rng: SplitMix64Rng,
    launch_rng: SplitMix64Rng,
    stop_rng: SplitMix64Rng,
    setup: ScenarioSetup,
    queue: BinaryHeap<Reverse<(u64, u64, SimEvent)>>,
    event_seq: u64,
    step: u64,
    now_ms: u64,
    faults_active: bool,
    engine: Option<Engine<SimWalStore, SimHost, VecMetricsSink>>,
    crashed_wal: Option<SimWalStore>,
    crashed_host: Option<SimHost>,
    oracle: SimOracle,
    node_stalls_injected: Vec<u32>,
    node_post_effect_crashes: Vec<u32>,
    node_zombie_reaps: Vec<u32>,
    epoch_probes_scheduled: u32,
    tick_scheduled: bool,
}

impl Simulator {
    fn new(scenario: Scenario, seed: u64, launches: Launches) -> Self {
        let mut rng = SplitMix64Rng::new(seed);
        let mut setup = build_scenario(scenario, seed, &mut rng);
        setup.config.launch_width = launches.width;
        let n = setup.plan.specs.len();
        let wal = SimWalStore::new(setup.initial_free_bytes);
        let host = SimHost { slow_launches: launches.slow, ..SimHost::default() };
        let engine = Engine::open(
            setup.plan.clone(),
            wal,
            host,
            VecMetricsSink::default(),
            setup.config.clone(),
            0,
        )
        .expect("initial Engine::open must succeed");

        let mut oracle = SimOracle::new(
            scenario,
            seed,
            setup.plan.clone(),
            setup.config.clone(),
            setup.tick_ms,
            setup.expected_all_publish,
        );
        oracle.storm_end_ms = setup.storm_end_ms;
        oracle.note_event(0, 0, "Engine::open (initial)".to_owned());
        oracle.check_safety(&engine, false);

        Self {
            scenario,
            rng,
            launch_rng: SplitMix64Rng::new(launches_of(seed).1),
            stop_rng: SplitMix64Rng::new(seed ^ 0x570b),
            setup,
            queue: BinaryHeap::new(),
            event_seq: 0,
            step: 0,
            now_ms: 0,
            faults_active: true,
            engine: Some(engine),
            crashed_wal: None,
            crashed_host: None,
            oracle,
            node_stalls_injected: vec![0; n],
            node_post_effect_crashes: vec![0; n],
            node_zombie_reaps: vec![0; n],
            epoch_probes_scheduled: 0,
            tick_scheduled: false,
        }
    }

    fn schedule(&mut self, at_ms: u64, ev: SimEvent) {
        let t = at_ms.max(self.now_ms);
        self.event_seq += 1;
        self.queue.push(Reverse((t, self.event_seq, ev)));
    }

    fn ensure_tick_scheduled(&mut self, at_ms: u64) {
        if !self.tick_scheduled {
            self.tick_scheduled = true;
            self.schedule(at_ms, SimEvent::Tick);
        }
    }

    fn seed_initial_events(&mut self) {
        let fault_end = self.setup.fault_end_ms;
        self.schedule(fault_end, SimEvent::EndFaultPhase);

        match self.scenario {
            Scenario::PostEffectCrash => {
                self.ensure_tick_scheduled(10);
            }
            Scenario::TornWalTail => {
                self.ensure_tick_scheduled(10);
                let crashes = self.rng.range(3, 6);
                let mut t = self.rng.range(180, 600);
                for _ in 0..crashes {
                    if t >= fault_end {
                        break;
                    }
                    let restart_delay = self.rng.range(80, 260);
                    let drop_some = self.rng.chance(1, 2);
                    self.schedule(
                        t,
                        SimEvent::CrashCoordinator {
                            inject_torn_tail: true,
                            drop_some_live: drop_some,
                            restart_delay_ms: restart_delay,
                        },
                    );
                    t += restart_delay + self.rng.range(450, 1_100);
                }
            }
            Scenario::ZombieStaleReply => {
                self.ensure_tick_scheduled(10);
                let crash_t = self.rng.range(600, 1_800);
                self.schedule(
                    crash_t,
                    SimEvent::CrashCoordinator {
                        inject_torn_tail: false,
                        drop_some_live: true,
                        restart_delay_ms: 120,
                    },
                );
            }
            Scenario::Claude429Storm => {
                let storm_end = self.setup.storm_end_ms.unwrap();
                let mut t = 5;
                while t < storm_end {
                    let jitter = self.rng.range(50, 300);
                    self.schedule(
                        t,
                        SimEvent::Provider429 {
                            pool_ord: pool_to_ord(Pool::Claude),
                            jitter_ms: jitter,
                        },
                    );
                    t += self.rng.range(400, 900);
                }
                self.schedule(
                    150,
                    SimEvent::Provider429 {
                        pool_ord: pool_to_ord(Pool::Agy),
                        jitter_ms: 100,
                    },
                );
                self.ensure_tick_scheduled(10);
            }
            Scenario::SilentStall => {
                self.ensure_tick_scheduled(10);
            }
            Scenario::WorkerEpochFence => {
                self.ensure_tick_scheduled(10);
                let r1 = self.rng.range(250, 500);
                self.schedule(r1, SimEvent::MacReconnect);
                let r2 = r1 + self.rng.range(1_800, 3_000);
                if r2 < fault_end {
                    self.schedule(r2, SimEvent::MacReconnect);
                }
            }
            Scenario::EnospcFloor => {
                self.schedule(5, SimEvent::InjectWalStorageFull);
                self.ensure_tick_scheduled(10);
                let t_drop = self.rng.range(180, 260);
                let low_free = self.rng.range(200, 1_800);
                self.schedule(t_drop, SimEvent::SetDiskFree { free_bytes: low_free });
                let band_free_1 = self.rng.range(2_000, 3_999);
                self.schedule(
                    t_drop + 400,
                    SimEvent::SetDiskFree {
                        free_bytes: band_free_1,
                    },
                );
                let band_free_2 = self.rng.range(2_000, 3_999);
                self.schedule(
                    t_drop + 900,
                    SimEvent::SetDiskFree {
                        free_bytes: band_free_2,
                    },
                );
                self.schedule(t_drop + 1_200, SimEvent::InjectWalStorageFull);
                let rec_free = self.rng.range(5_000, 12_000);
                self.schedule(
                    t_drop + 2_200,
                    SimEvent::SetDiskFree {
                        free_bytes: rec_free,
                    },
                );
            }
            Scenario::BudgetCap => {
                self.ensure_tick_scheduled(10);
            }
            Scenario::ChaosAll7 => {
                self.ensure_tick_scheduled(10);
                let wave_count = self.rng.range(12, 26);
                for _ in 0..wave_count {
                    let t = self.rng.range(50, fault_end);
                    match self.rng.range(0, 7) {
                        0 => {
                            let pool_ord = self.rng.range(1, 4) as u8;
                            let jitter_ms = self.rng.range(20, 400);
                            self.schedule(t, SimEvent::Provider429 { pool_ord, jitter_ms });
                        }
                        1 => {
                            self.schedule(t, SimEvent::MacReconnect);
                        }
                        2 => {
                            let inject_torn = self.rng.chance(2, 3);
                            let drop_live = self.rng.chance(1, 2);
                            let restart_delay = self.rng.range(80, 350);
                            self.schedule(
                                t,
                                SimEvent::CrashCoordinator {
                                    inject_torn_tail: inject_torn,
                                    drop_some_live: drop_live,
                                    restart_delay_ms: restart_delay,
                                },
                            );
                        }
                        3 => {
                            let free_bytes = match self.rng.range(0, 3) {
                                0 => self.rng.range(0, self.setup.config.disk_floor_bytes),
                                1 => self.rng.range(
                                    self.setup.config.disk_floor_bytes,
                                    self.setup.config.disk_resume_bytes,
                                ),
                                _ => self.rng.range(
                                    self.setup.config.disk_resume_bytes,
                                    self.setup.config.disk_resume_bytes + 10_000,
                                ),
                            };
                            self.schedule(t, SimEvent::SetDiskFree { free_bytes });
                        }
                        4 => {
                            self.schedule(t, SimEvent::InjectWalStorageFull);
                        }
                        5 => {
                            self.schedule(t, SimEvent::InjectSpawnFailure);
                        }
                        _ => {
                            self.schedule(
                                t,
                                SimEvent::SetDiskFree {
                                    free_bytes: self.setup.config.disk_resume_bytes + 8_000,
                                },
                            );
                        }
                    }
                }
                let mut nth_rng =
                    SplitMix64Rng::new(splitmix64(self.oracle.seed ^ 0x517c_c1b7_2722_0a95));
                let nth_waves = nth_rng.range(2, 5);
                for _ in 0..nth_waves {
                    let t = nth_rng.range(50, fault_end);
                    let skip = nth_rng.range(1, 3) as usize;
                    self.schedule(t, SimEvent::InjectWalStorageFullAfter { skip });
                }
            }
        }
    }

    fn gen_torn_fragment(&mut self) -> Vec<u8> {
        let fragments: [&[u8]; 5] = [
            b"{\"seq\":99,\"prev\":\"0000",
            b"{\"seq\":",
            b"{",
            b"{\"seq\":7,\"prev\":\"abcd\",\"hash\":\"1234\",\"ev\":{\"type\":\"admit\"",
            b"\xff\xfe{\"partial\":true",
        ];
        let base = fragments[(self.rng.next_u64() as usize) % fragments.len()];
        let cut = self.rng.range(1, base.len() as u64 + 1) as usize;
        base[..cut].to_vec()
    }

    fn schedule_spawned_attempt(&mut self, node: usize, attempt: u64, worker_epoch: u64) {
        let spec = self.setup.plan.specs[node];
        let is_mac = self.setup.plan.uses_mac_worker[node];

        if is_mac
            && worker_epoch >= 1
            && (self.scenario == Scenario::WorkerEpochFence
                || (self.scenario == Scenario::ChaosAll7 && self.rng.chance(1, 2)))
        {
            let stale_epoch = self.rng.range(0, worker_epoch);
            let probe_t = self.now_ms + self.rng.range(40, 180);
            self.epoch_probes_scheduled += 1;
            self.schedule(
                probe_t,
                SimEvent::DeliverStaleEpochProbe { node, stale_epoch },
            );
        }

        let inject_stall = self.faults_active
            && match self.scenario {
                Scenario::SilentStall => self.node_stalls_injected[node] == 0,
                Scenario::ZombieStaleReply => self.node_zombie_reaps[node] == 0,
                Scenario::ChaosAll7 => {
                    self.node_stalls_injected[node] < 2 && self.rng.chance(1, 5)
                }
                _ => false,
            };

        if inject_stall {
            self.node_stalls_injected[node] += 1;
            self.node_zombie_reaps[node] += 1;
            let stall_start = if self.rng.chance(1, 2) {
                let hb_t = self.now_ms + self.rng.range(50, 300);
                self.schedule(hb_t, SimEvent::Heartbeat { node, attempt });
                hb_t
            } else {
                self.now_ms
            };
            self.oracle
                .stalled_since_ms
                .insert((node, attempt), stall_start);
            return;
        }

        if self.faults_active && self.scenario == Scenario::ChaosAll7 && self.rng.chance(1, 7) {
            let fail_t = self.now_ms + self.rng.range(150, 900);
            let retryable = self.rng.chance(3, 4);
            let spent = self.rng.range(0, spec.max_cost_micros.max(1));
            self.schedule(
                fail_t,
                SimEvent::DeliverFailure {
                    node,
                    attempt,
                    worker_epoch,
                    spent_cost_micros: spent,
                    retryable,
                    reason: if retryable {
                        "transient_vm_err".into()
                    } else {
                        "fatal_script_err".into()
                    },
                    is_zombie: false,
                },
            );
            return;
        }

        let run_dur = match self.scenario {
            Scenario::Claude429Storm => self.rng.range(400, 1_400),
            Scenario::WorkerEpochFence => self.rng.range(700, 1_400),
            Scenario::EnospcFloor => self.rng.range(600, 1_400),
            Scenario::ZombieStaleReply => self.rng.range(800, 1_400),
            _ => self.rng.range(400, 1_600),
        };
        let hb_step = (self.setup.config.stall_timeout_ms / 3).max(150);
        let mut hb_t = self.now_ms + hb_step;
        let finish_t = self.now_ms + run_dur;
        while hb_t < finish_t {
            self.schedule(hb_t, SimEvent::Heartbeat { node, attempt });
            hb_t += hb_step;
        }

        let actual_cost_micros = if self.setup.allow_overruns && self.rng.chance(1, 5) {
            spec.max_cost_micros
                .saturating_add(self.rng.range(100, 1_500))
        } else {
            self.rng.range(100, spec.max_cost_micros.max(101))
        };

        let crash_before_deliver = self.faults_active
            && match self.scenario {
                Scenario::PostEffectCrash => {
                    if self.node_post_effect_crashes[node] == 0
                        && (node == 0 || self.rng.chance(2, 3))
                    {
                        self.node_post_effect_crashes[node] += 1;
                        true
                    } else {
                        false
                    }
                }
                Scenario::ChaosAll7 => {
                    self.node_post_effect_crashes[node] == 0 && self.rng.chance(1, 4)
                }
                _ => false,
            };

        let deliver_delay_ms = if crash_before_deliver {
            self.rng.range(40, 120)
        } else {
            self.rng.range(10, 60)
        };

        let artifact_hash = format!("art-{node}-{attempt}-{:08x}", self.rng.next_u64() as u32);
        self.schedule(
            finish_t,
            SimEvent::EffectComplete {
                node,
                attempt,
                worker_epoch,
                actual_cost_micros,
                artifact_hash,
                deliver_delay_ms,
                crash_before_deliver,
            },
        );
    }

    fn drain_host_side_effects(&mut self) {
        let (begun, spawned, stopped) = {
            let Some(engine) = self.engine.as_mut() else {
                return;
            };
            let host = engine.host_mut();
            (
                std::mem::take(&mut host.newly_begun),
                std::mem::take(&mut host.newly_spawned),
                std::mem::take(&mut host.newly_stopped),
            )
        };
        for (node, attempt) in begun {
            // Mostly a few ticks. Sometimes long enough to look like a stall.
            let longest = if self.launch_rng.chance(1, 8) {
                self.setup.config.stall_timeout_ms * 3 / 2
            } else {
                self.setup.tick_ms * 4
            };
            let ends_at = self.now_ms + self.launch_rng.range(1, longest);
            self.schedule(ends_at, SimEvent::LaunchEnds { node, attempt });
        }
        for (node, attempt, worker_epoch) in spawned {
            self.schedule_spawned_attempt(node, attempt, worker_epoch);
        }
        if self.faults_active
            && matches!(
                self.scenario,
                Scenario::ZombieStaleReply | Scenario::WorkerEpochFence | Scenario::ChaosAll7
            )
        {
            for (node, attempt, worker_epoch, _run_name) in stopped {
                if node >= self.setup.plan.specs.len() {
                    continue;
                }
                let max_c = self.setup.plan.specs[node].max_cost_micros.max(101);
                let delay1 = self.setup.tick_ms + self.rng.range(60, 320);
                let delay2 = self.setup.tick_ms + self.rng.range(160, 480);
                let cost = self.rng.range(50, max_c);
                self.schedule(
                    self.now_ms + delay1,
                    SimEvent::DeliverCompletion {
                        node,
                        attempt,
                        worker_epoch,
                        actual_cost_micros: cost,
                        artifact_hash: format!("stopped-zombie-{node}-{attempt}"),
                        is_zombie: true,
                    },
                );
                self.schedule(
                    self.now_ms + delay2,
                    SimEvent::DeliverFailure {
                        node,
                        attempt,
                        worker_epoch,
                        spent_cost_micros: cost / 2,
                        retryable: false,
                        reason: "stopped_zombie_fail".into(),
                        is_zombie: true,
                    },
                );
            }
        }
    }

    fn should_keep_ticking(&self) -> bool {
        if self.faults_active {
            return true;
        }
        let Some(engine) = self.engine.as_ref() else {
            return true;
        };
        if engine.disk_low() || any_pool_paused(engine) || !engine.is_quiescent() {
            return true;
        }
        false
    }

    fn run(mut self) -> SimOracle {
        self.seed_initial_events();

        while let Some(Reverse((t, _seq, ev))) = self.queue.pop() {
            if t > self.setup.t_max_ms {
                self.oracle.now_ms = t;
                self.oracle.fail(&format!(
                    "liveness: failed to terminate within T_max ({} ms)",
                    self.setup.t_max_ms
                ));
            }
            self.now_ms = t;
            self.step += 1;
            self.oracle.note_event(self.step, t, format!("{ev:?}"));

            match ev {
                SimEvent::Tick => {
                    self.tick_scheduled = false;
                    let mut had_wal_err = false;
                    if let Some(engine) = self.engine.as_mut() {
                        let (rng, host) = (&mut self.stop_rng, engine.host_mut());
                        // A stop that fails puts off the end of a silent attempt, whose bound is measured there.
                        if self.faults_active && self.oracle.scenario != Scenario::SilentStall {
                            if rng.chance(1, 10) {
                                host.fail_stops = rng.range(1, 3) as u32;
                            }
                        }
                        if self.faults_active && self.oracle.scenario == Scenario::ChaosAll7 {
                            if rng.chance(1, 8) {
                                host.held.insert(rng.range(0, self.setup.plan.specs.len() as u64 - 1) as usize);
                            }
                            if rng.chance(1, 5) {
                                host.held.pop_first();
                            }
                        } else {
                            host.held.clear();
                        }
                        let free = engine.wal().store().free_bytes;
                        match engine.tick(t) {
                            Ok(_rep) => {
                                self.oracle
                                    .apply_tick_pause_transition(engine, free, t, true);
                            }
                            Err(err) if err.kind() == io::ErrorKind::StorageFull => {
                                had_wal_err = true;
                                self.oracle
                                    .apply_tick_pause_transition(engine, free, t, false);
                            }
                            Err(err) => {
                                self.oracle
                                    .fail(&format!("unexpected Engine::tick error: {err}"));
                            }
                        }
                        self.oracle.note_reconciled_or_flushed_spend(engine);
                        self.oracle.check_safety(engine, had_wal_err);
                    }
                    self.drain_host_side_effects();
                    if self.should_keep_ticking() {
                        self.ensure_tick_scheduled(t + self.setup.tick_ms);
                    }
                }
                SimEvent::Heartbeat { node, attempt } => {
                    if let Some(engine) = self.engine.as_mut() {
                        let _ = engine.on_heartbeat(node, attempt, t);
                        self.oracle.check_safety(engine, false);
                    }
                }
                SimEvent::EffectComplete {
                    node,
                    attempt,
                    worker_epoch,
                    actual_cost_micros,
                    artifact_hash,
                    deliver_delay_ms,
                    crash_before_deliver,
                } => {
                    let completed = if let Some(engine) = self.engine.as_mut() {
                        engine.host_mut().record_effect_complete(
                            node,
                            attempt,
                            actual_cost_micros,
                            artifact_hash.clone(),
                        )
                    } else if let Some(host) = self.crashed_host.as_mut() {
                        host.record_effect_complete(
                            node,
                            attempt,
                            actual_cost_micros,
                            artifact_hash.clone(),
                        )
                    } else {
                        false
                    };
                    if completed {
                        if actual_cost_micros > self.setup.plan.specs[node].max_cost_micros {
                            self.oracle.overrun_occurred = true;
                        }
                        if let Some(engine) = self.engine.as_ref() {
                            self.oracle.check_safety(engine, false);
                        } else if let Some(host) = self.crashed_host.as_ref() {
                            if host.effect_counts.get(&node).copied().unwrap_or(0) > 1 {
                                self.oracle.fail(&format!(
                                    "double execution after post-effect crash: node {node} executed multiple times"
                                ));
                            }
                        }
                        self.schedule(
                            t + deliver_delay_ms,
                            SimEvent::DeliverCompletion {
                                node,
                                attempt,
                                worker_epoch,
                                actual_cost_micros,
                                artifact_hash,
                                is_zombie: false,
                            },
                        );
                        if crash_before_deliver && self.engine.is_some() {
                            let crash_at = t + (deliver_delay_ms / 4).max(1);
                            let restart_delay = deliver_delay_ms + self.rng.range(20, 80);
                            let inject_torn_tail = self.rng.chance(1, 2);
                            self.schedule(
                                crash_at,
                                SimEvent::CrashCoordinator {
                                    inject_torn_tail,
                                    drop_some_live: false,
                                    restart_delay_ms: restart_delay,
                                },
                            );
                        }
                    }
                }
                SimEvent::DeliverCompletion {
                    node,
                    attempt,
                    worker_epoch,
                    actual_cost_micros,
                    artifact_hash,
                    is_zombie,
                } => {
                    let mut reschedule_for_storage_full = false;
                    let mut should_schedule_duplicate_zombie = false;
                    if let Some(engine) = self.engine.as_mut() {
                        let is_stale_attempt =
                            engine.core().state(node) != NodeState::Active { attempt };
                        let is_pending_stopped_release = engine.pending_releases().contains_key(&(node, attempt));
                        let is_stale_epoch = self.setup.plan.uses_mac_worker[node]
                            && worker_epoch
                                != engine.worker_epoch(&self.setup.config.mac_worker_id);

                        if is_stale_attempt {
                            self.oracle.check_shadow_core_rejects_stale_attempt(
                                engine,
                                node,
                                attempt,
                                actual_cost_micros,
                            );
                        }

                        let before = EngineStateSnapshot::from_engine(engine);
                        let before_stale = engine.stale_replies_rejected();
                        let mut had_wal_err = false;

                        match engine.on_completion(
                            node,
                            attempt,
                            worker_epoch,
                            actual_cost_micros,
                            artifact_hash.clone(),
                            t,
                        ) {
                            Ok(accepted) => {
                                if is_stale_epoch {
                                    if accepted
                                        || EngineStateSnapshot::from_engine(engine) != before
                                        || engine.stale_replies_rejected() != before_stale + 1
                                    {
                                        self.oracle.fail(&format!(
                                            "stale worker_epoch reply accepted: node={node} attempt={attempt} reply_epoch={worker_epoch} current_epoch={}",
                                            engine.worker_epoch(&self.setup.config.mac_worker_id)
                                        ));
                                    }
                                } else if is_stale_attempt || is_pending_stopped_release {
                                    if accepted
                                        || EngineStateSnapshot::from_engine(engine) != before
                                        || engine.stale_replies_rejected() != before_stale + 1
                                    {
                                        self.oracle.fail(&format!(
                                            "zombie reply mutated active attempt: Engine::on_completion accepted stale attempt {attempt} on node {node}"
                                        ));
                                    }
                                } else if accepted {
                                    self.oracle.truth_budget_spent = self
                                        .oracle
                                        .truth_budget_spent
                                        .saturating_add(actual_cost_micros);
                                    self.oracle.pending_failure_costs.remove(&(node, attempt));
                                    let d = self.setup.plan.specs[node].demands;
                                    for p in [Pool::Claude, Pool::Codex, Pool::Agy] {
                                        if d.get(p) > 0 {
                                            engine.on_provider_success(p);
                                            self.oracle.note_provider_success(p);
                                        }
                                    }
                                    if !is_zombie
                                        && matches!(
                                            self.scenario,
                                            Scenario::ZombieStaleReply | Scenario::ChaosAll7
                                        )
                                    {
                                        should_schedule_duplicate_zombie = true;
                                    }
                                }
                            }
                            Err(err) if err.kind() == io::ErrorKind::StorageFull => {
                                had_wal_err = true;
                                if !is_zombie && !is_stale_attempt && !is_stale_epoch {
                                    reschedule_for_storage_full = true;
                                }
                            }
                            Err(err) => {
                                self.oracle
                                    .fail(&format!("unexpected Engine::on_completion error: {err}"));
                            }
                        }
                        self.oracle.check_safety(engine, had_wal_err);
                    }
                    if reschedule_for_storage_full {
                        self.schedule(
                            t + 150,
                            SimEvent::DeliverCompletion {
                                node,
                                attempt,
                                worker_epoch,
                                actual_cost_micros,
                                artifact_hash,
                                is_zombie: false,
                            },
                        );
                    } else if should_schedule_duplicate_zombie {
                        let dup_delay = self.rng.range(40, 200);
                        self.schedule(
                            t + dup_delay,
                            SimEvent::DeliverCompletion {
                                node,
                                attempt,
                                worker_epoch,
                                actual_cost_micros,
                                artifact_hash,
                                is_zombie: true,
                            },
                        );
                    }
                }
                SimEvent::DeliverFailure {
                    node,
                    attempt,
                    worker_epoch,
                    spent_cost_micros,
                    retryable,
                    reason,
                    is_zombie,
                } => {
                    let mut reschedule_for_storage_full = false;
                    if let Some(engine) = self.engine.as_mut() {
                        let is_stale_attempt =
                            engine.core().state(node) != NodeState::Active { attempt };
                        let is_pending_stopped_release = engine.pending_releases().contains_key(&(node, attempt));
                        let is_stale_epoch = self.setup.plan.uses_mac_worker[node]
                            && worker_epoch
                                != engine.worker_epoch(&self.setup.config.mac_worker_id);

                        if is_stale_attempt {
                            self.oracle.check_shadow_core_rejects_stale_attempt(
                                engine,
                                node,
                                attempt,
                                spent_cost_micros,
                            );
                        }
                        if spent_cost_micros > self.setup.plan.specs[node].max_cost_micros
                            && !is_stale_attempt
                            && !is_pending_stopped_release
                            && !is_stale_epoch
                        {
                            self.oracle.overrun_occurred = true;
                        }

                        let before = EngineStateSnapshot::from_engine(engine);
                        let before_stale = engine.stale_replies_rejected();
                        let mut had_wal_err = false;
                        let is_live_fatal = !retryable
                            && !is_zombie
                            && !is_stale_attempt
                            && !is_pending_stopped_release
                            && !is_stale_epoch;

                        if is_live_fatal {
                            let marker = TerminalFailure { reason: reason.clone(), cost_micros: spent_cost_micros };
                            engine.host_mut().exit_markers.insert((node, attempt), marker);
                        }
                        match engine.on_attempt_failed(
                            node,
                            attempt,
                            worker_epoch,
                            spent_cost_micros,
                            retryable,
                            &reason,
                            t,
                        ) {
                            Ok(accepted) => {
                                if is_stale_epoch {
                                    if accepted
                                        || EngineStateSnapshot::from_engine(engine) != before
                                        || engine.stale_replies_rejected() != before_stale + 1
                                    {
                                        self.oracle.fail(&format!(
                                            "stale worker_epoch reply accepted: on_attempt_failed accepted stale epoch {worker_epoch} on node {node}"
                                        ));
                                    }
                                } else if is_stale_attempt || is_pending_stopped_release {
                                    if accepted
                                        || EngineStateSnapshot::from_engine(engine) != before
                                        || engine.stale_replies_rejected() != before_stale + 1
                                    {
                                        self.oracle.fail(&format!(
                                            "zombie reply mutated active attempt: Engine::on_attempt_failed accepted stale attempt {attempt} on node {node}"
                                        ));
                                    }
                                } else if !accepted {
                                    self.oracle.pending_failure_costs.insert((node, attempt), spent_cost_micros);
                                    if is_live_fatal {
                                        self.oracle.unpersisted_fatal_failures.insert((node, attempt));
                                    }
                                } else {
                                    self.oracle.truth_budget_spent = self
                                        .oracle
                                        .truth_budget_spent
                                        .saturating_add(spent_cost_micros);
                                    self.oracle.pending_failure_costs.remove(&(node, attempt));
                                    self.oracle
                                        .unpersisted_fatal_failures
                                        .remove(&(node, attempt));
                                    if is_live_fatal {
                                        self.oracle.truth_fatal_failed.insert(node);
                                    }
                                    if !retryable
                                        && engine.core().state(node)
                                            != (NodeState::Failed {
                                                last_attempt: attempt,
                                            })
                                    {
                                        self.oracle.fail(&format!(
                                            "fatal failure became free retry: node {node} attempt {attempt} ended in {:?}",
                                            engine.core().state(node)
                                        ));
                                    }
                                }
                            }
                            Err(err) if err.kind() == io::ErrorKind::StorageFull => {
                                had_wal_err = true;
                                let transitioned =
                                    engine.core().state(node) != (NodeState::Active { attempt });
                                if !is_stale_attempt && !is_stale_epoch {
                                    if transitioned {
                                        self.oracle.truth_budget_spent = self
                                            .oracle
                                            .truth_budget_spent
                                            .saturating_add(spent_cost_micros);
                                        self.oracle.pending_failure_costs.remove(&(node, attempt));
                                        self.oracle
                                            .unpersisted_fatal_failures
                                            .remove(&(node, attempt));
                                        if is_live_fatal {
                                            self.oracle.truth_fatal_failed.insert(node);
                                        }
                                    } else {
                                        if is_live_fatal {
                                            self.oracle
                                                .unpersisted_fatal_failures
                                                .insert((node, attempt));
                                        }
                                        self.oracle
                                            .pending_failure_costs
                                            .insert((node, attempt), spent_cost_micros);
                                        if !is_zombie {
                                            reschedule_for_storage_full = true;
                                        }
                                    }
                                }
                            }
                            Err(err) => {
                                self.oracle.fail(&format!(
                                    "unexpected Engine::on_attempt_failed error: {err}"
                                ));
                            }
                        }
                        self.oracle.check_safety(engine, had_wal_err);
                    }
                    self.drain_host_side_effects();
                    if reschedule_for_storage_full {
                        self.schedule(
                            t + 150,
                            SimEvent::DeliverFailure {
                                node,
                                attempt,
                                worker_epoch,
                                spent_cost_micros,
                                retryable,
                                reason,
                                is_zombie: false,
                            },
                        );
                    }
                }
                SimEvent::DeliverStaleEpochProbe { node, stale_epoch } => {
                    if let Some(engine) = self.engine.as_mut() {
                        let cur_epoch = engine.worker_epoch(&self.setup.config.mac_worker_id);
                        if self.setup.plan.uses_mac_worker[node] && stale_epoch != cur_epoch {
                            if let NodeState::Active { attempt } = engine.core().state(node) {
                                self.oracle.stale_epoch_probes_checked += 1;
                                let before = EngineStateSnapshot::from_engine(engine);
                                let before_stale = engine.stale_replies_rejected();

                                let ok_c = engine
                                    .on_completion(
                                        node,
                                        attempt,
                                        stale_epoch,
                                        100,
                                        format!("stale-epoch-{node}-{attempt}-{stale_epoch}"),
                                        t,
                                    )
                                    .unwrap_or(true);
                                if ok_c
                                    || EngineStateSnapshot::from_engine(engine) != before
                                    || engine.stale_replies_rejected() != before_stale + 1
                                {
                                    self.oracle.fail(&format!(
                                        "stale worker_epoch reply accepted: on_completion accepted epoch {stale_epoch} (current={cur_epoch}) for active attempt {attempt} on node {node}"
                                    ));
                                }

                                let ok_f = engine
                                    .on_attempt_failed(
                                        node,
                                        attempt,
                                        stale_epoch,
                                        50,
                                        true,
                                        "stale_epoch_probe_fail",
                                        t,
                                    )
                                    .unwrap_or(true);
                                if ok_f
                                    || EngineStateSnapshot::from_engine(engine) != before
                                    || engine.stale_replies_rejected() != before_stale + 2
                                {
                                    self.oracle.fail(&format!(
                                        "stale worker_epoch reply accepted: on_attempt_failed accepted epoch {stale_epoch} (current={cur_epoch}) for active attempt {attempt} on node {node}"
                                    ));
                                }
                                self.oracle.check_safety(engine, false);
                            }
                        }
                    }
                }
                SimEvent::Provider429 {
                    pool_ord,
                    jitter_ms,
                } => {
                    if let Some(engine) = self.engine.as_mut() {
                        let pool = pool_from_ord(pool_ord);
                        engine.on_provider_rate_limit(pool, jitter_ms, t);
                        self.oracle.note_rate_limit(pool, jitter_ms, t);
                        self.oracle.check_safety(engine, false);
                    }
                }
                SimEvent::MacReconnect => {
                    if let Some(engine) = self.engine.as_mut() {
                        let mac_id = self.setup.config.mac_worker_id.clone();
                        let mut had_wal_err = false;
                        match engine.on_worker_reconnect(&mac_id, t) {
                            Ok(_ep) => {}
                            Err(err) if err.kind() == io::ErrorKind::StorageFull => {
                                had_wal_err = true;
                            }
                            Err(err) => {
                                self.oracle.fail(&format!(
                                    "unexpected Engine::on_worker_reconnect error: {err}"
                                ));
                            }
                        }
                        self.oracle.note_reconciled_or_flushed_spend(engine);
                        self.oracle.check_safety(engine, had_wal_err);
                    }
                    self.drain_host_side_effects();
                }
                SimEvent::CrashCoordinator {
                    inject_torn_tail,
                    drop_some_live,
                    restart_delay_ms,
                } => {
                    if let Some(engine) = self.engine.take() {
                        let mut wal = engine.wal().store().clone();
                        let mut host = engine.host().clone();
                        wal.fail_next_append = None;
                        wal.fail_append_after_n = None;
                        wal.torn_tail_bytes = None;
                        wal.partial_write_storage_full = None;
                        wal.fail_sync_after_write = None;
                        wal.poisoned = false;
                        host.fail_next_spawn = false;
                        host.fail_stops = 0;
                        host.abandon_launches(|| self.launch_rng.chance(1, 2));
                        host.newly_stopped.clear();

                        if inject_torn_tail {
                            let frag = self.gen_torn_fragment();
                            wal.inject_torn_tail(&frag);
                        }
                        let mut dropped_for_zombie = Vec::new();
                        if drop_some_live && !host.live.is_empty() {
                            let mut keys: Vec<(usize, u64)> = host.live.keys().copied().collect();
                            self.rng.shuffle(&mut keys);
                            let drop_n = ((keys.len() + 1) / 2).max(1);
                            for key in keys.into_iter().take(drop_n) {
                                if let Some(u) = host.live.remove(&key) {
                                    dropped_for_zombie.push((u.node, u.attempt, u.worker_epoch));
                                    host.zombies.push((
                                        u.node,
                                        u.attempt,
                                        u.worker_epoch,
                                        u.run_name,
                                    ));
                                }
                            }
                        }
                        self.crashed_wal = Some(wal);
                        self.crashed_host = Some(host);
                        self.schedule(t + restart_delay_ms, SimEvent::RestartCoordinator);
                        if self.faults_active
                            && matches!(
                                self.scenario,
                                Scenario::ZombieStaleReply | Scenario::ChaosAll7
                            )
                        {
                            for (node, attempt, worker_epoch) in dropped_for_zombie {
                                if node >= self.setup.plan.specs.len() {
                                    continue;
                                }
                                let delay =
                                    restart_delay_ms + self.setup.tick_ms + self.rng.range(60, 260);
                                let cost = self.rng.range(50, 400);
                                self.schedule(
                                    t + delay,
                                    SimEvent::DeliverCompletion {
                                        node,
                                        attempt,
                                        worker_epoch,
                                        actual_cost_micros: cost,
                                        artifact_hash: format!("crash-zombie-{node}-{attempt}"),
                                        is_zombie: true,
                                    },
                                );
                            }
                        }
                    }
                }
                SimEvent::RestartCoordinator => {
                    if self.engine.is_none() {
                        let wal = self
                            .crashed_wal
                            .take()
                            .expect("crashed_wal must exist on restart");
                        let mut host = self
                            .crashed_host
                            .take()
                            .expect("crashed_host must exist on restart");
                        host.known = PlanWal::inspect_existing_locked(&wal, &self.setup.plan)
                            .unwrap()
                            .map(|w| w.active_meta.into_keys().collect())
                            .unwrap_or_default();
                        for key in std::mem::take(&mut host.left_on) {
                            if let Some(u) = host.live.get(&key) {
                                host.newly_spawned.push((u.node, u.attempt, u.worker_epoch));
                            }
                        }
                        let had_torn_tail = wal.bytes.last().is_some_and(|&b| b != b'\n');

                        let engine = match Engine::open(
                            self.setup.plan.clone(),
                            wal,
                            host,
                            VecMetricsSink::default(),
                            self.setup.config.clone(),
                            t,
                        ) {
                            Ok(e) => e,
                            Err(err) => {
                                self.oracle.fail(&format!(
                                    "Core diverged from WAL: Engine::open failed after crash: {err}"
                                ));
                            }
                        };

                        let rep = engine.reconcile_report().clone();
                        self.oracle.post_effect_promotions += rep.published_from_artifacts as u64;
                        if had_torn_tail && rep.truncated_bytes == 0 {
                            self.oracle.fail(
                                "Core diverged from WAL: torn WAL tail was not truncated on recovery",
                            );
                        }

                        if had_torn_tail {
                            let reopen_store = SimWalStore::from_bytes(
                                engine.wal().store().bytes.clone(),
                                self.setup.config.disk_resume_bytes,
                            );
                            let reopen = PlanWal::open_or_create(
                                reopen_store,
                                &self.setup.plan,
                                self.setup.config.capacity,
                                self.setup.config.budget_cap,
                                t,
                            )
                            .unwrap_or_else(|e| {
                                self.oracle.fail(&format!(
                                    "Core diverged from WAL: idempotent re-open failed: {e}"
                                ))
                            });
                            if reopen.truncated_bytes != 0 {
                                self.oracle.fail(
                                    "Core diverged from WAL: idempotent re-open saw non-zero truncated_bytes",
                                );
                            }
                        }

                        self.oracle.oracle_disk_low = false;
                        self.oracle.oracle_backoff.clear();
                        self.oracle.expected_paused = PoolFlags::none();
                        let markers = engine.host().exit_markers.clone();
                        let is_off = |key: &(usize, u64)| !engine.host().live.contains_key(key);
                        self.oracle.pending_failure_costs.retain(|key, _| markers.contains_key(key) && is_off(key));
                        for key in std::mem::take(&mut self.oracle.unpersisted_fatal_failures) {
                            let (node, last_attempt) = key;
                            if !is_off(&key) {
                                continue; // the plan loop finds its agents ended, as before the crash
                            }
                            if engine.core().state(node) != (NodeState::Failed { last_attempt }) {
                                self.oracle.fail(&format!(
                                    "fatal failure became free retry: {key:?} was stopped but not logged, and a restart made it {:?}",
                                    engine.core().state(node)
                                ));
                            }
                            self.oracle.truth_fatal_failed.insert(node);
                        }
                        let ended_but_on: Vec<_> = markers
                            .iter()
                            .filter_map(|(key, f)| Some((engine.host().live.get(key)?.clone(), f.clone())))
                            .collect();
                        for (&(node, att), stall_ts) in &mut self.oracle.stalled_since_ms {
                            if engine.core().state(node) == (NodeState::Active { attempt: att }) {
                                *stall_ts = t;
                            }
                        }
                        self.oracle.note_reconciled_or_flushed_spend(&engine);
                        self.oracle.last_wal_replay = None;
                        self.oracle.check_safety(&engine, false);
                        self.engine = Some(engine);
                        for (unit, TerminalFailure { reason, cost_micros }) in ended_but_on {
                            self.schedule(
                                t + 20,
                                SimEvent::DeliverFailure {
                                    node: unit.node,
                                    attempt: unit.attempt,
                                    worker_epoch: unit.worker_epoch,
                                    spent_cost_micros: cost_micros,
                                    retryable: false,
                                    reason,
                                    is_zombie: false,
                                },
                            );
                        }
                        self.drain_host_side_effects();
                        self.ensure_tick_scheduled(t + 10);
                    }
                }
                SimEvent::SetDiskFree { free_bytes } => {
                    if let Some(engine) = self.engine.as_mut() {
                        engine.wal_mut().store_mut().free_bytes = free_bytes;
                    } else if let Some(wal) = self.crashed_wal.as_mut() {
                        wal.free_bytes = free_bytes;
                    }
                }
                SimEvent::InjectWalStorageFull => {
                    if let Some(engine) = self.engine.as_mut() {
                        engine.wal_mut().store_mut().fail_next_append =
                            Some(io::ErrorKind::StorageFull);
                    }
                }
                SimEvent::InjectWalStorageFullAfter { skip } => {
                    if let Some(engine) = self.engine.as_mut() {
                        engine.wal_mut().store_mut().fail_append_after_n = Some(skip);
                    }
                }
                SimEvent::InjectSpawnFailure => {
                    if let Some(engine) = self.engine.as_mut() {
                        engine.host_mut().fail_next_spawn = true;
                        engine.host_mut().leave_next_on = t % 2 == 0;
                    }
                }
                SimEvent::LaunchEnds { node, attempt } => {
                    if let Some(engine) = self.engine.as_mut() {
                        engine.host_mut().end_launch((node, attempt));
                        self.oracle.check_safety(engine, false);
                    }
                }
                SimEvent::EndFaultPhase => {
                    self.faults_active = false;
                    let healthy_free = self.setup.config.disk_resume_bytes.saturating_add(100_000);
                    if let Some(engine) = self.engine.as_mut() {
                        let store = engine.wal_mut().store_mut();
                        store.free_bytes = healthy_free;
                        store.fail_next_append = None;
                        store.fail_append_after_n = None;
                        store.torn_tail_bytes = None;
                        store.partial_write_storage_full = None;
                        store.fail_sync_after_write = None;
                        engine.host_mut().fail_next_spawn = false;
                    } else {
                        if let Some(wal) = self.crashed_wal.as_mut() {
                            wal.free_bytes = healthy_free;
                            wal.fail_next_append = None;
                            wal.fail_append_after_n = None;
                            wal.torn_tail_bytes = None;
                            wal.partial_write_storage_full = None;
                            wal.fail_sync_after_write = None;
                        }
                        self.schedule(t + 10, SimEvent::RestartCoordinator);
                    }
                    self.ensure_tick_scheduled(t + 20);
                }
            }
        }

        let Some(engine) = self.engine.as_ref() else {
            self.oracle
                .fail("liveness: simulation ended while coordinator was crashed");
        };
        self.oracle.check_safety(engine, false);
        self.oracle.check_liveness(engine);
        self.oracle
    }
}

/// How launches go in one simulation.
#[derive(Clone, Copy, Debug)]
struct Launches {
    width: usize,
    slow: bool,
}

fn run_scenario(scenario: Scenario, seed: u64) -> SimOracle {
    run_scenario_with(scenario, seed, launches_of(seed).0)
}

fn run_scenario_with(scenario: Scenario, seed: u64, launches: Launches) -> SimOracle {
    Simulator::new(scenario, seed, launches).run()
}

/// How a seed launches, and the seed for how long each launch takes. Both come from the seed but not
/// from its generator, so its other choices stay as they were.
fn launches_of(seed: u64) -> (Launches, u64) {
    let mixed = splitmix64(seed ^ 0x6c61_756e_6368);
    let launches = Launches { width: 1 + (mixed % 4) as usize, slow: mixed & 0x30 != 0 };
    (launches, splitmix64(mixed))
}

/// Below this many seeds per thread, a sweep stays on the calling thread.
const MIN_SEEDS_PER_THREAD: u64 = 256;

/// Runs seeds `derive_batch_seed(base_seed, 0..count)`, across threads when the batch is large.
/// Whatever the thread count, a failing batch panics with the failure of its lowest failing index.
fn run_seed_batch(scenario: Scenario, base_seed: u64, count: u64) {
    let run_index = |i: u64| {
        let _ = run_scenario(scenario, derive_batch_seed(base_seed, i));
    };
    let cores = thread::available_parallelism().map_or(1, |n| n.get() as u64);
    let threads = cores.min(count / MIN_SEEDS_PER_THREAD);
    if threads <= 1 {
        (0..count).for_each(run_index);
        return;
    }
    if let Some(i) = lowest_failing_index(count, threads, run_index) {
        let seed = derive_batch_seed(base_seed, i);
        eprintln!(
            "lowest failing index {i} of {count}: scenario={} seed=0x{seed:016x}; replaying it",
            scenario.name()
        );
        run_index(i);
        panic!(
            "scenario={} seed=0x{seed:016x} failed in the sweep but passed when replayed",
            scenario.name()
        );
    }
}

/// Calls `run_index` on each of `0..count` across `threads` and returns the lowest index that
/// panicked. Indices are claimed in order and a claimed index below the lowest known failure
/// always runs, so the answer does not depend on scheduling.
fn lowest_failing_index(
    count: u64,
    threads: u64,
    run_index: impl Fn(u64) + Sync,
) -> Option<u64> {
    let next = AtomicU64::new(0);
    let lowest_failed = AtomicU64::new(u64::MAX);
    thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::SeqCst);
                if i >= count || i > lowest_failed.load(Ordering::SeqCst) {
                    return;
                }
                if panic::catch_unwind(AssertUnwindSafe(|| run_index(i))).is_err() {
                    lowest_failed.fetch_min(i, Ordering::SeqCst);
                }
            });
        }
    });
    Some(lowest_failed.into_inner()).filter(|&i| i != u64::MAX)
}

fn parse_seed_str(s: &str) -> u64 {
    let trimmed = s.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16).expect("LAB_SIM_SEED must be valid hex u64")
    } else {
        trimmed
            .parse::<u64>()
            .expect("LAB_SIM_SEED must be valid u64")
    }
}

// ============================================================================
// 5. Required Test Suite
// ============================================================================

#[test]
fn post_effect_crash() {
    run_seed_batch(Scenario::PostEffectCrash, 0x1001_0001, 30);
}

#[test]
fn torn_wal_tail() {
    run_seed_batch(Scenario::TornWalTail, 0x2002_0001, 30);
}

#[test]
fn zombie_stale_reply() {
    run_seed_batch(Scenario::ZombieStaleReply, 0x3003_0001, 30);
}

#[test]
fn claude_429_storm() {
    run_seed_batch(Scenario::Claude429Storm, 0x4004_0001, 30);
}

#[test]
fn silent_stall() {
    run_seed_batch(Scenario::SilentStall, 0x5005_0001, 30);
}

#[test]
fn worker_epoch_fence() {
    run_seed_batch(Scenario::WorkerEpochFence, 0x6006_0001, 30);
}

#[test]
fn enospc_floor() {
    run_seed_batch(Scenario::EnospcFloor, 0x7007_0001, 30);
}

#[test]
fn budget_cap_enforcement() {
    run_seed_batch(Scenario::BudgetCap, 0x8008_0001, 30);
}

#[test]
fn would_block_storage_full_and_small_node_bypass() {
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
        "0000bbbb00001111",
        vec![
            NodeSpec {
                parent: None,
                demands: big,
                max_cost_micros: 1_000,
            },
            NodeSpec {
                parent: None,
                demands: small,
                max_cost_micros: 1_000,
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
        max_retries: 0, // zero retries: WouldBlock MUST NOT penalize retry_counts or fail node!
        stall_timeout_ms: 5_000,
        disk_floor_bytes: 1_000,
        disk_resume_bytes: 2_000,
        backoff_base_ms: 500,
        backoff_max_ms: 4_000,
        mac_worker_id: "mac".into(),
        launch_width: 1,
        no_room_retry_ms: 1,
        busy_retry_ms: 5_000,
    };
    let mut host = SimHost::default();
    host.would_block_ram_gte = Some(4096);

    let mut engine = Engine::open(
        plan.clone(),
        SimWalStore::new(50_000),
        host,
        VecMetricsSink::default(),
        cfg.clone(),
        0,
    )
    .unwrap();
    let mut oracle = SimOracle::new(Scenario::EnospcFloor, 0x0B10_C001, plan, cfg, 100, true);
    oracle.note_event(0, 0, "would_block_storage_full init".into());
    oracle.check_safety(&engine, false);

    // Inject StorageFull on append #1 (Reap { reason: "no_room" } right after Admit #0 succeeds).
    engine.wal_mut().store_mut().fail_append_after_n = Some(1);
    let err = engine.tick(10).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::StorageFull);
    assert!(engine.pending_releases().contains_key(&(0, 1)));
    assert_eq!(engine.pending_releases()[&(0, 1)].reason, "no_room");
    assert_eq!(engine.core().state(0), NodeState::Active { attempt: 1 });
    oracle.check_safety(&engine, true);

    // Next tick flushes PendingRelease(0, 1) cleanly WITHOUT incrementing retry_counts,
    // re-tries node 0 (WouldBlock -> reaped again with retry_counts == 0), AND admits small node 1!
    engine.tick(110).unwrap();
    assert!(engine.pending_releases().is_empty());
    assert_eq!(engine.retry_counts(), &[0, 0]);
    assert_eq!(engine.core().state(0), NodeState::Pending);
    assert_eq!(engine.core().state(1), NodeState::Active { attempt: 3 });
    oracle.check_safety(&engine, false);

    // Complete small node 1, free host room, admit and complete big node 0.
    assert!(engine.host_mut().record_effect_complete(1, 3, 200, "h1".into()));
    assert!(engine.on_completion(1, 3, 0, 200, "h1".into(), 200).unwrap());
    oracle.truth_budget_spent += 200;
    oracle.check_safety(&engine, false);

    engine.host_mut().would_block_ram_gte = None;
    engine.tick(300).unwrap();
    assert_eq!(engine.core().state(0), NodeState::Active { attempt: 4 });
    oracle.check_safety(&engine, false);

    assert!(engine.host_mut().record_effect_complete(0, 4, 300, "h0".into()));
    assert!(engine.on_completion(0, 4, 0, 300, "h0".into(), 400).unwrap());
    oracle.truth_budget_spent += 300;
    oracle.check_safety(&engine, false);
    oracle.check_liveness(&engine);
}

#[test]
fn wal_torn_cut_every_byte() {
    let d_claude = PoolCounts {
        vm_ram: 1024,
        claude: 1,
        codex: 0,
        agy: 0,
        inkling: 0,
    };
    let d_mac = PoolCounts {
        vm_ram: 1024,
        claude: 0,
        codex: 1,
        agy: 0,
        inkling: 1,
    };
    let plan = PlanIndex::from_specs(
        "fedcba9876543210",
        vec![
            NodeSpec {
                parent: None,
                demands: d_claude,
                max_cost_micros: 1_000,
            },
            NodeSpec {
                parent: Some(0),
                demands: d_mac,
                max_cost_micros: 1_000,
            },
            NodeSpec {
                parent: None,
                demands: d_claude,
                max_cost_micros: 1_000,
            },
            NodeSpec {
                parent: Some(2),
                demands: d_claude,
                max_cost_micros: 1_000,
            },
        ],
    )
    .unwrap();
    let cfg = EngineConfig {
        capacity: PoolCounts {
            vm_ram: 8 * 1024,
            claude: 4,
            codex: 4,
            agy: 2,
            inkling: 2,
        },
        budget_cap: 10_000,
        max_retries: 2,
        stall_timeout_ms: 5_000,
        disk_floor_bytes: 1_000,
        disk_resume_bytes: 2_000,
        backoff_base_ms: 500,
        backoff_max_ms: 4_000,
        mac_worker_id: "mac".into(),
        launch_width: 1,
        no_room_retry_ms: 1,
        busy_retry_ms: 5_000,
    };

    let mut engine = Engine::open(
        plan.clone(),
        SimWalStore::new(50_000),
        SimHost::default(),
        VecMetricsSink::default(),
        cfg.clone(),
        10,
    )
    .unwrap();
    let mut oracle = SimOracle::new(
        Scenario::TornWalTail,
        0xCAFE_BABE,
        plan.clone(),
        cfg.clone(),
        100,
        false,
    );
    oracle.note_event(0, 10, "wal_torn_cut_every_byte setup".into());
    oracle.check_safety(&engine, false);

    assert_eq!(engine.tick(20).unwrap().admitted, 2);
    oracle.check_safety(&engine, false);

    assert!(engine
        .host_mut()
        .record_effect_complete(0, 1, 300, "h0".into()));
    assert!(engine.on_completion(0, 1, 0, 300, "h0".into(), 30).unwrap());
    oracle.truth_budget_spent += 300;
    oracle.check_safety(&engine, false);

    assert_eq!(engine.tick(40).unwrap().admitted, 1);
    oracle.check_safety(&engine, false);

    assert_eq!(engine.on_worker_reconnect("mac", 50).unwrap(), 1);
    oracle.check_safety(&engine, false);

    assert_eq!(engine.tick(60).unwrap().admitted, 1);
    oracle.check_safety(&engine, false);
    assert!(engine
        .host_mut()
        .record_effect_complete(1, 4, 450, "h1".into()));
    assert!(engine.on_completion(1, 4, 1, 450, "h1".into(), 70).unwrap());
    oracle.truth_budget_spent += 450;
    oracle.check_safety(&engine, false);

    assert!(engine
        .on_attempt_failed(2, 2, 0, 200, false, "terminal_test", 80)
        .unwrap());
    oracle.truth_budget_spent += 200;
    oracle.check_safety(&engine, false);
    assert!(engine.is_done());

    let full_bytes = engine.wal().store().bytes.clone();
    let wal_text = std::str::from_utf8(&full_bytes).expect("WAL must be UTF-8");
    for required_type in [
        "\"type\":\"header\"",
        "\"type\":\"epoch_fence\"",
        "\"type\":\"admit\"",
        "\"type\":\"bind_run\"",
        "\"type\":\"reap\"",
        "\"type\":\"publish\"",
        "\"type\":\"fail\"",
        "\"type\":\"fail_pending\"",
    ] {
        assert!(
            wal_text.contains(required_type),
            "rich WAL missing required event type {required_type}"
        );
    }

    for cut in 0..=full_bytes.len() {
        let prefix = &full_bytes[..cut];
        let expected_lines = prefix.iter().filter(|&&b| b == b'\n').count() as u64;
        let expected_good_len = prefix
            .iter()
            .rposition(|&b| b == b'\n')
            .map_or(0, |idx| idx + 1);
        let expected_trunc = (cut - expected_good_len) as u64;

        let rec = PlanWal::open_or_create(
            SimWalStore::from_bytes(prefix.to_vec(), 50_000),
            &plan,
            cfg.capacity,
            cfg.budget_cap,
            999,
        )
        .unwrap_or_else(|e| {
            panic!(
                "cut {cut}/{} failed PlanWal::open_or_create: {e}",
                full_bytes.len()
            )
        });

        assert_eq!(rec.replayed_events, expected_lines, "cut={cut}");
        assert_eq!(rec.truncated_bytes, expected_trunc, "cut={cut}");

        if expected_lines == 0 {
            assert_eq!(rec.wal.seq(), 1, "cut={cut}: fresh header should be written");
            let v_err = verify_wal_bytes(prefix, &plan)
                .err()
                .expect("cut with 0 complete lines must fail verify_wal_bytes");
            assert_eq!(v_err.kind(), io::ErrorKind::InvalidData);
        } else {
            assert_eq!(
                rec.wal.store().bytes.as_slice(),
                &full_bytes[..expected_good_len],
                "cut={cut}: torn tail must be cleanly truncated"
            );
            let summary = verify_wal_bytes(prefix, &plan)
                .unwrap_or_else(|e| panic!("cut={cut}: verify_wal_bytes failed: {e}"));
            assert_eq!(summary.events, expected_lines, "cut={cut}");
            assert_eq!(summary.truncated_tail_bytes, expected_trunc, "cut={cut}");

            let rec2 = PlanWal::open_or_create(
                SimWalStore::from_bytes(rec.wal.store().bytes.clone(), 50_000),
                &plan,
                cfg.capacity,
                cfg.budget_cap,
                1000,
            )
            .unwrap_or_else(|e| panic!("cut={cut}: idempotent re-open failed: {e}"));
            assert_eq!(rec2.truncated_bytes, 0, "cut={cut}");
            assert_eq!(rec2.replayed_events, expected_lines, "cut={cut}");
            assert_eq!(rec2.core.allocated(), rec.core.allocated(), "cut={cut}");
            assert_eq!(rec2.core.budget_spent(), rec.core.budget_spent(), "cut={cut}");
            assert_eq!(
                rec2.core.budget_reserved(),
                rec.core.budget_reserved(),
                "cut={cut}"
            );
            assert_eq!(rec2.core.next_attempt(), rec.core.next_attempt(), "cut={cut}");
            for i in 0..plan.specs.len() {
                assert_eq!(rec2.core.state(i), rec.core.state(i), "cut={cut} node={i}");
            }
        }

        let is_one_before_boundary = cut < full_bytes.len() && full_bytes[cut] == b'\n';
        if expected_trunc <= 1 || is_one_before_boundary || cut == full_bytes.len() {
            let recovered_engine = Engine::open(
                plan.clone(),
                SimWalStore::from_bytes(prefix.to_vec(), 50_000),
                SimHost::default(),
                VecMetricsSink::default(),
                cfg.clone(),
                1_000,
            )
            .unwrap_or_else(|e| panic!("cut={cut}: Engine::open failed: {e}"));
            assert_eq!(
                recovered_engine.core().allocated(),
                PoolCounts::zero(),
                "cut={cut}: empty host reconciliation must reap all active attempts"
            );
        }
    }

    let mut offset = 0usize;
    for chunk in full_bytes.split_inclusive(|&b| b == b'\n') {
        let mut tampered = full_bytes.clone();
        let pos = offset + (chunk.len() / 2);
        tampered[pos] ^= 0x01;
        let err = verify_wal_bytes(&tampered, &plan)
            .err()
            .expect("tampered WAL line must fail verification");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        let err_open = PlanWal::open_or_create(
            SimWalStore::from_bytes(tampered, 50_000),
            &plan,
            cfg.capacity,
            cfg.budget_cap,
            1_000,
        )
        .err()
        .expect("tampered WAL line must fail open_or_create");
        assert_eq!(err_open.kind(), io::ErrorKind::InvalidData);
        offset += chunk.len();
    }

    let mut store = SimWalStore::from_bytes(full_bytes, 50_000);
    store.torn_tail_bytes = Some(b"{\"seq\":999,\"torn".to_vec());
    let mut rec =
        PlanWal::open_or_create(store, &plan, cfg.capacity, cfg.budget_cap, 2_000).unwrap();
    let err = rec
        .wal
        .append(&WalEvent::EpochFence {
            worker_id: "mac".into(),
            epoch: 2,
            ts_ms: 2_001,
        })
        .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::Interrupted);
    assert!(rec.wal.is_poisoned());
    let rec_after = PlanWal::open_or_create(
        SimWalStore::from_bytes(rec.wal.store().bytes.clone(), 50_000),
        &plan,
        cfg.capacity,
        cfg.budget_cap,
        2_002,
    )
    .unwrap();
    assert!(rec_after.truncated_bytes > 0);
}

#[test]
fn seed_batch_uncorrelated() {
    let base = 0x9009_0001u64;
    let mut seeds = BTreeSet::new();
    let mut first_outputs = BTreeSet::new();
    let mut streams: Vec<[u64; 3]> = Vec::with_capacity(200);
    for i in 0..200u64 {
        let s = derive_batch_seed(base, i);
        assert!(seeds.insert(s), "duplicate batch seed at i={i}");
        let mut rng = SplitMix64Rng::new(s);
        let out = [rng.next_u64(), rng.next_u64(), rng.next_u64()];
        assert!(
            first_outputs.insert(out[0]),
            "duplicate initial RNG output at i={i}"
        );
        streams.push(out);
    }
    for i in 1..streams.len() {
        assert_ne!(streams[i][0], streams[i - 1][1]);
        assert_ne!(streams[i][1], streams[i - 1][2]);
    }
}

#[test]
fn wal_partial_write_poisoning() {
    let d = PoolCounts {
        vm_ram: 1024,
        claude: 1,
        codex: 0,
        agy: 0,
        inkling: 0,
    };
    let plan = PlanIndex::from_specs(
        "abcd1234abcd1234",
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

    let mut rec =
        PlanWal::open_or_create(SimWalStore::new(50_000), &plan, cap, 10_000, 1).unwrap();
    rec.wal.store_mut().partial_write_storage_full =
        Some((b"{\"seq\":1,\"partial".to_vec(), true));
    let ev1 = WalEvent::Admit {
        node: 0,
        node_id: plan.computer_ids[0].clone(),
        attempt: 1,
        worker_epoch: 0,
        ts_ms: 10,
    };
    let err = rec.wal.append(&ev1).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::StorageFull);
    assert!(!rec.wal.is_poisoned());
    assert_eq!(rec.wal.seq(), 1);
    rec.wal.append(&ev1).unwrap();
    assert_eq!(rec.wal.seq(), 2);
    verify_wal_bytes(&rec.wal.store().bytes, &plan).unwrap();

    let seq_before = rec.wal.seq();
    rec.wal.store_mut().partial_write_storage_full = Some((b"{\"seq\":2,\"torn".to_vec(), false));
    let ev2 = WalEvent::Publish {
        node: 0,
        attempt: 1,
        actual_cost_micros: 250,
        artifact_hash: "h0".into(),
        ts_ms: 20,
    };
    let err = rec.wal.append(&ev2).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::StorageFull);
    assert!(rec.wal.is_poisoned());
    assert_eq!(rec.wal.seq(), seq_before);
    let err2 = rec.wal.append(&ev2).unwrap_err();
    assert!(err2.to_string().contains("poisoned"));
    assert_eq!(rec.wal.seq(), seq_before);

    let reopened = PlanWal::open_or_create(
        SimWalStore::from_bytes(rec.wal.store().bytes.clone(), 50_000),
        &plan,
        cap,
        10_000,
        30,
    )
    .unwrap();
    assert_eq!(reopened.replayed_events, 2);
    assert!(reopened.truncated_bytes > 0);
    assert!(!reopened.wal.is_poisoned());
    verify_wal_bytes(&reopened.wal.store().bytes, &plan).unwrap();

    let mut wal_b = reopened.wal;
    wal_b.store_mut().fail_sync_after_write = Some(io::ErrorKind::Other);
    let err_sync = wal_b.append(&ev2).unwrap_err();
    assert_eq!(err_sync.kind(), io::ErrorKind::Other);
    assert!(wal_b.is_poisoned());
    assert!(wal_b.append(&ev2).unwrap_err().to_string().contains("poisoned"));

    let reopened_b = PlanWal::open_or_create(
        SimWalStore::from_bytes(wal_b.store().bytes.clone(), 50_000),
        &plan,
        cap,
        10_000,
        40,
    )
    .unwrap();
    assert_eq!(reopened_b.replayed_events, 3);
    assert_eq!(reopened_b.truncated_bytes, 0);
    assert_eq!(reopened_b.core.state(0), NodeState::Published { attempt: 1 });
    assert_eq!(reopened_b.core.budget_spent(), 250);
    verify_wal_bytes(&reopened_b.wal.store().bytes, &plan).unwrap();
}

#[test]
fn mid_cascade_storage_full() {
    let d = PoolCounts {
        vm_ram: 1024,
        claude: 1,
        codex: 0,
        agy: 0,
        inkling: 0,
    };
    let plan = PlanIndex::from_specs(
        "ca5cade000000001",
        vec![
            NodeSpec {
                parent: None,
                demands: d,
                max_cost_micros: 1_000,
            },
            NodeSpec {
                parent: Some(0),
                demands: d,
                max_cost_micros: 1_000,
            },
            NodeSpec {
                parent: Some(1),
                demands: d,
                max_cost_micros: 1_000,
            },
        ],
    )
    .unwrap();
    let cfg = EngineConfig {
        capacity: PoolCounts {
            vm_ram: 4096,
            claude: 2,
            codex: 2,
            agy: 2,
            inkling: 1,
        },
        budget_cap: 10_000,
        max_retries: 2,
        stall_timeout_ms: 5_000,
        disk_floor_bytes: 1_000,
        disk_resume_bytes: 2_000,
        backoff_base_ms: 500,
        backoff_max_ms: 4_000,
        mac_worker_id: "mac".into(),
        launch_width: 1,
        no_room_retry_ms: 1,
        busy_retry_ms: 5_000,
    };
    let mut engine = Engine::open(
        plan.clone(),
        SimWalStore::new(50_000),
        SimHost::default(),
        VecMetricsSink::default(),
        cfg.clone(),
        0,
    )
    .unwrap();
    let mut oracle = SimOracle::new(Scenario::EnospcFloor, 0xCA5C_ADE1, plan, cfg, 100, false);
    oracle.note_event(0, 0, "mid_cascade_storage_full init".into());
    oracle.check_safety(&engine, false);

    assert_eq!(engine.tick(10).unwrap().admitted, 1);
    oracle.check_safety(&engine, false);

    engine.wal_mut().store_mut().fail_append_after_n = Some(1);
    let err = engine
        .on_attempt_failed(0, 1, 0, 120, false, "fatal_parent", 20)
        .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::StorageFull);
    oracle.truth_fatal_failed.insert(0);
    oracle.truth_budget_spent += 120;
    assert_eq!(
        engine.core().state(0),
        NodeState::Failed { last_attempt: 1 }
    );
    assert_eq!(engine.core().state(1), NodeState::Pending);
    assert!(engine.host().live.is_empty());
    oracle.check_safety(&engine, true);

    engine.tick(120).unwrap();
    oracle.check_safety(&engine, false);
    oracle.check_liveness(&engine);
    assert!(engine.is_done());
    assert_eq!(
        engine.core().state(1),
        NodeState::Failed { last_attempt: 0 }
    );
    assert_eq!(
        engine.core().state(2),
        NodeState::Failed { last_attempt: 0 }
    );
}

#[test]
fn partial_reconnect_storage_full() {
    let d_mac = PoolCounts {
        vm_ram: 1024,
        claude: 0,
        codex: 1,
        agy: 0,
        inkling: 1,
    };
    let plan = PlanIndex::from_specs(
        "e90c400000000001",
        vec![
            NodeSpec {
                parent: None,
                demands: d_mac,
                max_cost_micros: 1_000,
            },
            NodeSpec {
                parent: None,
                demands: d_mac,
                max_cost_micros: 1_000,
            },
            NodeSpec {
                parent: None,
                demands: d_mac,
                max_cost_micros: 1_000,
            },
        ],
    )
    .unwrap();
    let cfg = EngineConfig {
        capacity: PoolCounts {
            vm_ram: 8192,
            claude: 2,
            codex: 4,
            agy: 2,
            inkling: 3,
        },
        budget_cap: 20_000,
        max_retries: 4,
        stall_timeout_ms: 5_000,
        disk_floor_bytes: 1_000,
        disk_resume_bytes: 2_000,
        backoff_base_ms: 500,
        backoff_max_ms: 4_000,
        mac_worker_id: "mac".into(),
        launch_width: 1,
        no_room_retry_ms: 1,
        busy_retry_ms: 5_000,
    };
    let mut engine = Engine::open(
        plan.clone(),
        SimWalStore::new(50_000),
        SimHost::default(),
        VecMetricsSink::default(),
        cfg.clone(),
        0,
    )
    .unwrap();
    let mut oracle = SimOracle::new(Scenario::WorkerEpochFence, 0xE90C_0001, plan, cfg, 100, true);
    oracle.note_event(0, 0, "partial_reconnect_storage_full init".into());
    oracle.check_safety(&engine, false);

    assert_eq!(engine.tick(10).unwrap().admitted, 3);
    oracle.check_safety(&engine, false);

    engine.wal_mut().store_mut().fail_append_after_n = Some(2);
    let err = engine.on_worker_reconnect("mac", 50).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::StorageFull);
    assert_eq!(engine.worker_epoch("mac"), 1);
    assert_eq!(engine.core().state(0), NodeState::Pending);
    assert_eq!(engine.core().state(1), NodeState::Active { attempt: 2 });
    assert_eq!(engine.core().state(2), NodeState::Active { attempt: 3 });
    assert!(engine.pending_releases().contains_key(&(1, 2)));
    assert!(!engine.pending_releases().contains_key(&(2, 3)));
    assert!(!engine.on_heartbeat(2, 3, 60));
    oracle.check_safety(&engine, true);

    engine.tick(100).unwrap();
    oracle.check_safety(&engine, false);
    for node in 0..3 {
        if let Some(meta) = engine.active_meta().get(&node) {
            if meta.worker_epoch < engine.worker_epoch("mac") {
                oracle.fail(&format!(
                    "stale-epoch Mac attempt not swept on tick: node {node} still at epoch {} < {}",
                    meta.worker_epoch,
                    engine.worker_epoch("mac")
                ));
            }
        }
    }

    for node in 0..3 {
        let NodeState::Active { attempt } = engine.core().state(node) else {
            oracle.fail(&format!("expected node {node} Active at epoch 1"));
        };
        assert!(engine
            .host_mut()
            .record_effect_complete(node, attempt, 200, format!("h{node}")));
        assert!(engine
            .on_completion(node, attempt, 1, 200, format!("h{node}"), 200)
            .unwrap());
        oracle.truth_budget_spent += 200;
        oracle.check_safety(&engine, false);
    }
    oracle.stale_epoch_probes_checked = 1;
    oracle.check_liveness(&engine);
}

#[test]
fn bind_run_storage_full() {
    let d = PoolCounts {
        vm_ram: 1024,
        claude: 1,
        codex: 0,
        agy: 0,
        inkling: 0,
    };
    let plan = PlanIndex::from_specs(
        "b1ad000000000001",
        vec![NodeSpec {
            parent: None,
            demands: d,
            max_cost_micros: 1_000,
        }],
    )
    .unwrap();
    let cfg = EngineConfig {
        capacity: PoolCounts {
            vm_ram: 4096,
            claude: 2,
            codex: 2,
            agy: 2,
            inkling: 1,
        },
        budget_cap: 10_000,
        max_retries: 2,
        stall_timeout_ms: 5_000,
        disk_floor_bytes: 1_000,
        disk_resume_bytes: 2_000,
        backoff_base_ms: 500,
        backoff_max_ms: 4_000,
        mac_worker_id: "mac".into(),
        launch_width: 1,
        no_room_retry_ms: 1,
        busy_retry_ms: 5_000,
    };
    let mut engine = Engine::open(
        plan.clone(),
        SimWalStore::new(50_000),
        SimHost::default(),
        VecMetricsSink::default(),
        cfg.clone(),
        0,
    )
    .unwrap();
    let mut oracle = SimOracle::new(Scenario::EnospcFloor, 0xB1AD_0001, plan.clone(), cfg.clone(), 100, true);
    oracle.note_event(0, 0, "bind_run_storage_full init".into());
    oracle.check_safety(&engine, false);

    engine.wal_mut().store_mut().fail_append_after_n = Some(1);
    let err = engine.tick(10).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::StorageFull);
    oracle.check_safety(&engine, true);
    assert_eq!(engine.active_meta()[&0].run_name, None);
    assert_eq!(
        engine.unbound_runs().get(&(0, 1)).map(String::as_str),
        Some("r0001")
    );

    // A coordinator that starts after dying here must put the name in the WAL too when it adopts the run.
    let after_crash = Engine::open(
        plan,
        SimWalStore::from_bytes(engine.wal().store().bytes.clone(), 50_000),
        engine.host().clone(),
        VecMetricsSink::default(),
        cfg,
        50,
    )
    .unwrap();
    assert_eq!(after_crash.active_meta()[&0].run_name.as_deref(), Some("r0001"));
    oracle.check_safety(&after_crash, false);

    engine.tick(110).unwrap();
    oracle.check_safety(&engine, false);
    assert!(engine.unbound_runs().is_empty());
    assert_eq!(engine.active_meta()[&0].run_name.as_deref(), Some("r0001"));

    assert!(engine
        .host_mut()
        .record_effect_complete(0, 1, 350, "h0".into()));
    assert!(engine.on_completion(0, 1, 0, 350, "h0".into(), 200).unwrap());
    oracle.truth_budget_spent += 350;
    oracle.check_safety(&engine, false);
    oracle.check_liveness(&engine);
}

/// Four computers of 2 GB with room in the plan for all, launched up to `launch_width` at once.
fn four_roots(launch_width: usize) -> (Engine<SimWalStore, SimHost, VecMetricsSink>, SimOracle) {
    roots(&[2048; 4], launch_width)
}

fn roots(
    ram_mb: &[u64],
    launch_width: usize,
) -> (Engine<SimWalStore, SimHost, VecMetricsSink>, SimOracle) {
    let specs = ram_mb.iter().map(|&vm_ram| NodeSpec {
        parent: None,
        demands: PoolCounts { vm_ram, claude: 1, codex: 0, agy: 0, inkling: 0 },
        max_cost_micros: 1_000,
    });
    let plan = PlanIndex::from_specs("b1ad000000000004", specs.collect()).unwrap();
    let cfg = EngineConfig {
        capacity: PoolCounts { vm_ram: 8192, claude: 4, codex: 1, agy: 1, inkling: 1 },
        budget_cap: 10_000,
        max_retries: 0,
        stall_timeout_ms: 5_000,
        disk_floor_bytes: 1_000,
        disk_resume_bytes: 2_000,
        backoff_base_ms: 500,
        backoff_max_ms: 4_000,
        mac_worker_id: "mac".into(),
        launch_width,
        no_room_retry_ms: 1,
        busy_retry_ms: 5_000,
    };
    let (wal, host) = (SimWalStore::new(50_000), SimHost::default());
    let engine =
        Engine::open(plan.clone(), wal, host, VecMetricsSink::default(), cfg.clone(), 0).unwrap();
    let oracle = SimOracle::new(Scenario::EnospcFloor, 0xB1AD_0004, plan, cfg, 100, true);
    (engine, oracle)
}

fn active_nodes(engine: &Engine<SimWalStore, SimHost, VecMetricsSink>) -> usize {
    (0..engine.core().len())
        .filter(|&i| matches!(engine.core().state(i), NodeState::Active { .. }))
        .count()
}

#[test]
fn a_wal_failure_while_launching_loses_no_launch() {
    // Each launch ends at once, so the WAL reads admit, bind, admit, bind, ... Fail each in turn.
    for good_appends in 0..8 {
        let (mut engine, mut oracle) = four_roots(4);
        engine.wal_mut().store_mut().fail_append_after_n = Some(good_appends);
        let err = engine.tick(10).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::StorageFull);
        oracle.note_event(1, 10, format!("append {good_appends} failed"));
        oracle.check_safety(&engine, true);
        let admitted = (good_appends + 1) / 2;
        assert_eq!(engine.host().live.len(), admitted, "each admitted attempt is launched once");
        assert_eq!(active_nodes(&engine), admitted);

        engine.tick(110).unwrap();
        oracle.check_safety(&engine, false);
        assert!(engine.unbound_runs().is_empty());
        assert_eq!(engine.host().spawn_log.len(), 4, "nothing is launched twice");
        assert_eq!(engine.host().live.len(), 4);
    }
}

#[test]
fn launches_overlap_up_to_the_width_and_the_next_begins_when_one_ends() {
    let (mut engine, mut oracle) = four_roots(2);
    engine.host_mut().slow_launches = true;
    let admitted = engine.tick(10).unwrap().admitted;
    oracle.check_safety(&engine, false);
    assert_eq!(admitted, 2);
    assert_eq!(engine.tick(20).unwrap().admitted, 0, "two are being launched");
    engine.host_mut().end_launch((1, 2)); // the later of the two is up first
    assert_eq!(engine.tick(30).unwrap().admitted, 1);
    oracle.check_safety(&engine, false);
    assert_eq!(engine.active_meta()[&1].run_name.as_deref(), Some("r0001"));
    assert_eq!(engine.active_meta()[&0].run_name, None);
    assert_eq!(engine.host().most_in_flight, 2);
}

#[test]
fn an_attempt_being_launched_is_not_stopped_as_stalled() {
    let (mut engine, mut oracle) = four_roots(4);
    engine.host_mut().slow_launches = true;
    engine.tick(10).unwrap();
    let report = engine.tick(20_000).unwrap();
    oracle.check_safety(&engine, false);
    assert_eq!((report.stalled_reaped, report.stalled_failed), (0, 0));
    engine.host_mut().end_launch((0, 1));
    engine.tick(20_100).unwrap();
    oracle.check_safety(&engine, false);
    assert_eq!(engine.active_meta()[&0].last_heartbeat_ms, 20_100, "its time starts now");
}

#[test]
fn a_full_host_is_asked_by_one_node_at_a_time() {
    let (mut engine, mut oracle) = four_roots(4);
    engine.host_mut().slow_launches = true;
    engine.host_mut().would_block_ram_gte = Some(1024);
    assert_eq!(engine.tick(10).unwrap().admitted, 4);
    for node in 0..4 {
        engine.host_mut().end_launch((node, node as u64 + 1));
    }
    assert_eq!(engine.tick(20).unwrap().admitted, 0, "it was full just now");
    for i in 0..3 {
        assert_eq!(engine.tick(100 * i + 100).unwrap().admitted, 1, "one node asks for all");
        assert_eq!(engine.tick(100 * i + 110).unwrap().admitted, 0, "and is still asking");
        engine.host_mut().end_launch((i as usize, i + 5)); // they take turns
        assert_eq!(engine.tick(100 * i + 120).unwrap().admitted, 0);
        oracle.check_safety(&engine, false);
    }
    assert_eq!(engine.retry_counts(), &[0; 4], "waiting for room is not a failure");
    engine.host_mut().would_block_ram_gte = None;
    assert_eq!(engine.tick(500).unwrap().admitted, 1);
    engine.host_mut().end_launch((3, 8));
    assert_eq!(engine.tick(510).unwrap().admitted, 3, "there is room again, for all that fit");
    oracle.check_safety(&engine, false);
}

#[test]
fn a_node_that_never_has_room_does_not_keep_others_from_asking() {
    let (mut engine, mut oracle) = roots(&[2048; 2], 2);
    engine.host_mut().no_room_for = BTreeSet::from([0]);
    for t in 1..=3 {
        engine.tick(10 * t).unwrap();
        oracle.check_safety(&engine, false);
    }
    let live: Vec<usize> = engine.host().live.keys().map(|&(node, _)| node).collect();
    assert_eq!(live, [1], "the other one gets its turn");
}

#[test]
fn a_computer_that_someone_else_has_on_is_waited_for() {
    let (mut engine, mut oracle) = roots(&[2048; 2], 2); // max_retries is 0
    engine.host_mut().held = BTreeSet::from([0]);
    for t in 1..=100 {
        engine.tick(100 * t).unwrap();
        engine.on_heartbeat(1, 2, 100 * t);
        oracle.check_safety(&engine, false);
        assert_eq!(engine.retry_counts(), &[0, 0], "waiting isn't failing");
        assert!(!engine.is_quiescent(), "the plan goes on while it waits");
    }
    assert!(matches!(engine.core().state(1), NodeState::Active { .. }), "nor holds it up others");
    assert_eq!(engine.host().waited, 2, "it is asked for every five seconds");
    engine.host_mut().held.clear();
    engine.tick(10_100).unwrap();
    assert!(matches!(engine.core().state(0), NodeState::Active { .. }), "then it is ours");
    oracle.check_safety(&engine, false);
}

#[test]
fn no_end_is_logged_while_its_computer_is_on() {
    let (mut engine, mut oracle) = roots(&[2048; 3], 3);
    engine.host_mut().fail_next_spawn = true; // the first launch fails
    engine.host_mut().leave_next_on = true;
    engine.host_mut().fail_stops = u32::MAX;
    engine.tick(100).unwrap();
    oracle.check_safety(&engine, false);
    assert_eq!(engine.host().live.len(), 3);
    assert_eq!(active_nodes(&engine), 3, "a failed launch lasts until its computer is off");
    engine.host_mut().fail_stops = 0;
    engine.tick(200).unwrap();
    oracle.check_safety(&engine, false);
    assert!(matches!(engine.core().state(0), NodeState::Failed { .. }));

    engine.host_mut().fail_stops = 2;
    assert!(!engine.on_attempt_failed(1, 2, 0, 5, false, "agent_failed", 400).unwrap());
    assert!(!engine.on_completion(2, 3, 0, 5, "h2".into(), 400).unwrap());
    assert_eq!(active_nodes(&engine), 2);
    oracle.check_safety(&engine, false);

    // The log is all that a new process knows. It still finds both.
    let wal = SimWalStore::from_bytes(engine.wal().store().bytes.clone(), 50_000);
    let known = PlanWal::inspect_existing_locked(&wal, engine.plan()).unwrap().unwrap().active_meta;
    assert_eq!(known.into_keys().collect::<Vec<_>>(), engine.host().live.keys().map(|k| k.0).collect::<Vec<_>>());
    engine.tick(500).unwrap();
    assert!(engine.on_completion(2, 3, 0, 5, "h2".into(), 600).unwrap());
    assert!(engine.host().live.is_empty() && engine.is_done());
}

#[test]
fn launches_cut_off_by_crashes_use_up_no_retry() {
    let (mut engine, _) = four_roots(4); // max_retries is 0
    let (plan, cfg) = (engine.plan().clone(), engine.config().clone());
    for crash in 1..=3 {
        engine.host_mut().slow_launches = true;
        assert_eq!(engine.tick(100 * crash).unwrap().admitted, 4);
        let wal = SimWalStore::from_bytes(engine.wal().store().bytes.clone(), 50_000);
        let mut host = engine.host().clone();
        host.abandon_launches(|| false);
        let sink = VecMetricsSink::default();
        engine = Engine::open(plan.clone(), wal, host, sink, cfg.clone(), 100 * crash).unwrap();
        for node in 0..4 {
            assert_eq!(engine.core().state(node), NodeState::Pending, "it can be launched again");
        }
    }
}

#[test]
fn a_large_node_without_room_does_not_hide_a_smaller_one() {
    let (mut engine, mut oracle) = roots(&[4096, 2048], 2);
    engine.host_mut().would_block_ram_gte = Some(1024);
    engine.tick(10).unwrap();
    assert!(engine.host().live.is_empty());
    engine.host_mut().would_block_ram_gte = Some(4096); // now the smaller one fits
    engine.tick(20).unwrap();
    oracle.check_safety(&engine, false);
    let live: Vec<usize> = engine.host().live.keys().map(|&(node, _)| node).collect();
    assert_eq!(live, [1], "the smaller one is asked for too");
}

#[test]
fn a_launch_that_fails_neither_stops_the_others_nor_is_retried_in_the_same_tick() {
    let (mut engine, mut oracle) = four_roots(2);
    engine.host_mut().fail_next_spawn = true;
    let report = engine.tick(10).unwrap();
    assert_eq!((report.admitted, report.spawn_failed), (4, 1));
    assert_eq!(engine.host().live.len(), 3);
    oracle.check_safety(&engine, false);
}

#[test]
fn chaos_all_7_seeds() {
    let count = env::var("LAB_SIM_SEEDS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(200);
    run_seed_batch(Scenario::ChaosAll7, 0x9009_0001, count);
}

#[test]
fn parallel_sweep_runs_every_index_once_and_reports_the_lowest_failure() {
    for (count, threads) in [(0, 4), (1, 4), (3, 4), (1003, 4), (1000, 8), (10, 1)] {
        let runs: Vec<AtomicU64> = (0..count).map(|_| AtomicU64::new(0)).collect();
        let failed = lowest_failing_index(count, threads, |i| {
            runs[i as usize].fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(failed, None);
        assert!(
            runs.iter().all(|r| r.load(Ordering::SeqCst) == 1),
            "count={count} threads={threads}: an index was dropped or repeated"
        );
    }
    // Later indices fail first; the last index fails alone.
    let failed = lowest_failing_index(1003, 8, |i| {
        if i == 401 {
            thread::sleep(Duration::from_millis(20));
        }
        assert!(i < 401, "index {i}");
    });
    assert_eq!(failed, Some(401));
    assert_eq!(lowest_failing_index(1003, 8, |i| assert_ne!(i, 1002)), Some(1002));
}

#[test]
fn regression_seeds() {
    let pinned: &[(Scenario, u64)] = &[
        (Scenario::PostEffectCrash, 0x0000_0000_0000_0001),
        (Scenario::TornWalTail, 0x0000_0000_0000_0002),
        (Scenario::ZombieStaleReply, 0x0000_0000_0000_0003),
        (Scenario::Claude429Storm, 0x0000_0000_0000_0004),
        (Scenario::SilentStall, 0x0000_0000_0000_0005),
        (Scenario::WorkerEpochFence, 0x0000_0000_0000_0006),
        (Scenario::EnospcFloor, 0x0000_0000_0000_0007),
        (Scenario::BudgetCap, 0x0000_0000_0000_0008),
        (Scenario::ChaosAll7, 0xdead_beef_cafe_0001),
        (Scenario::ChaosAll7, 0xdead_beef_cafe_0002),
        (Scenario::ChaosAll7, 0xdead_beef_cafe_0003),
        (Scenario::ChaosAll7, 0x0000_0000_0000_002a),
        (Scenario::ChaosAll7, 0x2f74_12bc_c9d6_fc20),
        (Scenario::ChaosAll7, 0x774d_da21_ac7b_0aee),
        (Scenario::ChaosAll7, 0x86ab_51d1_a390_a389),
        (Scenario::ChaosAll7, 0x44df_e55b_9948_f940),
        (Scenario::ChaosAll7, 0x185c_56c8_e0dd_f137),
    ];
    for &(scenario, seed) in pinned {
        // One launch at a time, each ending at once, a seed replays the history it was pinned for.
        for (width, slow) in (1..=4).flat_map(|w| [(w, false), (w, true)]) {
            let _ = run_scenario_with(scenario, seed, Launches { width, slow });
        }
    }
}

#[test]
fn repro_env() {
    let (Ok(scen_name), Ok(seed_str)) = (env::var("LAB_SIM_SCENARIO"), env::var("LAB_SIM_SEED"))
    else {
        return;
    };
    let scenario = Scenario::from_name(scen_name.trim()).unwrap_or_else(|| {
        panic!(
            "unknown LAB_SIM_SCENARIO='{scen_name}' (valid: post_effect_crash, torn_wal_tail, zombie_stale_reply, claude_429_storm, silent_stall, worker_epoch_fence, enospc_floor, budget_cap, chaos_all_7)"
        )
    });
    let seed = parse_seed_str(&seed_str);
    let _ = run_scenario(scenario, seed);
}
