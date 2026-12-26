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
    Provider429 {
        pool_ord: u8,
        jitter_ms: u64,
    },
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
    /// Retryable failures whose computer was still on when a crash hit; a restart sees them again.
    retryable_markers: BTreeMap<(usize, u64), (u64, String)>,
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
            ..HostSnapshot::default()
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
            self.retryable_markers.remove(&(node, attempt));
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
    post_effect_promotions: u64,
    expected_all_publish: bool,
}

impl SimOracle {
    fn new(
        scenario: Scenario,
        seed: u64,
        plan: PlanIndex,
        config: EngineConfig,
        expected_all_publish: bool,
    ) -> Self {
        let n = plan.specs.len();
        Self {
            scenario,
            seed,
            plan,
            config,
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
            post_effect_promotions: 0,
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
    node_post_effect_crashes: Vec<u32>,
    node_zombie_reaps: Vec<u32>,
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
            node_post_effect_crashes: vec![0; n],
            node_zombie_reaps: vec![0; n],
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
                    match self.rng.range(0, 6) {
                        0 => {
                            let pool_ord = self.rng.range(1, 4) as u8;
                            let jitter_ms = self.rng.range(20, 400);
                            self.schedule(t, SimEvent::Provider429 { pool_ord, jitter_ms });
                        }
                        1 => {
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
                        2 => {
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
                        3 => {
                            self.schedule(t, SimEvent::InjectWalStorageFull);
                        }
                        4 => {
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

        if self.faults_active
            && self.scenario == Scenario::ZombieStaleReply
            && self.node_zombie_reaps[node] == 0
        {
            self.node_zombie_reaps[node] += 1;
            let fail_t = self.now_ms + self.rng.range(100, 350);
            self.schedule(
                fail_t,
                SimEvent::DeliverFailure {
                    node,
                    attempt,
                    worker_epoch,
                    spent_cost_micros: 0,
                    retryable: true,
                    reason: "transient_zombie_reap".into(),
                    is_zombie: false,
                },
            );
            return;
        }

        if self.faults_active && self.scenario == Scenario::ChaosAll7 && self.rng.chance(1, 5) {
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
            Scenario::EnospcFloor => self.rng.range(600, 1_400),
            Scenario::ZombieStaleReply => self.rng.range(800, 1_400),
            _ => self.rng.range(400, 1_600),
        };
        let finish_t = self.now_ms + run_dur;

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
            let ends_at = self.now_ms + self.launch_rng.range(1, self.setup.tick_ms * 4);
            self.schedule(ends_at, SimEvent::LaunchEnds { node, attempt });
        }
        for (node, attempt, worker_epoch) in spawned {
            self.schedule_spawned_attempt(node, attempt, worker_epoch);
        }
        if self.faults_active
            && matches!(self.scenario, Scenario::ZombieStaleReply | Scenario::ChaosAll7)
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
                        if self.faults_active {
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
                                } else if !accepted {
                                    if !is_zombie {
                                        reschedule_for_storage_full = true;
                                    }
                                } else {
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
                        } else if retryable
                            && !is_zombie
                            && !is_stale_attempt
                            && !is_pending_stopped_release
                            && !is_stale_epoch
                        {
                            engine
                                .host_mut()
                                .retryable_markers
                                .insert((node, attempt), (spent_cost_micros, reason.clone()));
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
                    } else if !is_zombie
                        && self
                            .crashed_host
                            .as_ref()
                            .is_some_and(|h| h.live.contains_key(&(node, attempt)))
                    {
                        reschedule_for_storage_full = true;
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
                        let retryable_but_on: Vec<_> = engine
                            .host()
                            .retryable_markers
                            .iter()
                            .filter_map(|(key, (cost, reason))| {
                                Some((engine.host().live.get(key)?.clone(), *cost, reason.clone()))
                            })
                            .collect();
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
                        for (unit, cost_micros, reason) in retryable_but_on {
                            self.schedule(
                                t + 20,
                                SimEvent::DeliverFailure {
                                    node: unit.node,
                                    attempt: unit.attempt,
                                    worker_epoch: unit.worker_epoch,
                                    spent_cost_micros: cost_micros,
                                    retryable: true,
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
    let mut oracle = SimOracle::new(Scenario::EnospcFloor, 0x0B10_C001, plan, cfg, true);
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

    assert!(engine
        .on_attempt_failed(1, 3, 0, 0, true, "transient_test", 50)
        .unwrap());
    oracle.check_safety(&engine, false);

    assert_eq!(engine.tick(60).unwrap().admitted, 1);
    oracle.check_safety(&engine, false);
    assert!(engine
        .host_mut()
        .record_effect_complete(1, 4, 450, "h1".into()));
    assert!(engine.on_completion(1, 4, 0, 450, "h1".into(), 70).unwrap());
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
    let mut oracle = SimOracle::new(Scenario::EnospcFloor, 0xCA5C_ADE1, plan, cfg, false);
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
    let mut oracle = SimOracle::new(Scenario::EnospcFloor, 0xB1AD_0001, plan.clone(), cfg.clone(), true);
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
    let oracle = SimOracle::new(Scenario::EnospcFloor, 0xB1AD_0004, plan, cfg, true);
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
fn pipelined_16_launches_overlap_within_width_and_preserve_oracle_safety() {
    let specs: Vec<NodeSpec> = (0..18)
        .map(|_| NodeSpec {
            parent: None,
            demands: PoolCounts { vm_ram: 1536, claude: 1, codex: 0, agy: 0, inkling: 0 },
            max_cost_micros: 1_000,
        })
        .collect();
    let plan = PlanIndex::from_specs("b1ad000000000016", specs).unwrap();
    let cfg = EngineConfig {
        capacity: PoolCounts { vm_ram: 36 * 1024, claude: 24, codex: 1, agy: 1, inkling: 1 },
        budget_cap: 100_000,
        max_retries: 1,
        disk_floor_bytes: 1_000,
        disk_resume_bytes: 2_000,
        backoff_base_ms: 500,
        backoff_max_ms: 4_000,
        mac_worker_id: "mac".into(),
        launch_width: 16,
        no_room_retry_ms: 1,
        busy_retry_ms: 5_000,
    };
    let (wal, host) = (SimWalStore::new(200_000), SimHost::default());
    let mut engine =
        Engine::open(plan.clone(), wal, host, VecMetricsSink::default(), cfg.clone(), 0).unwrap();
    let mut oracle = SimOracle::new(Scenario::EnospcFloor, 0xB1AD_0016, plan, cfg, true);
    engine.host_mut().slow_launches = true;

    assert_eq!(engine.tick(10).unwrap().admitted, 16);
    oracle.check_safety(&engine, false);
    assert_eq!(engine.launching().len(), 16);
    assert_eq!(engine.host().most_in_flight, 16);
    assert_eq!(engine.tick(20).unwrap().admitted, 0, "capped at launch_width 16");

    // Wave 1 (8 nodes) finishes launch while wave 2 (8 nodes) is still launching; the last 2
    // ready nodes immediately enter the pipeline without waiting for wave 2.
    for node in 0..8 {
        engine.host_mut().end_launch((node, node as u64 + 1));
    }
    assert_eq!(engine.tick(30).unwrap().admitted, 2);
    oracle.check_safety(&engine, false);
    assert_eq!(engine.launching().len(), 10);
    assert_eq!(engine.host().most_in_flight, 16);

    // Finish remaining launches and complete all 18 nodes cleanly.
    for node in 8..18 {
        engine.host_mut().end_launch((node, node as u64 + 1));
    }
    engine.tick(40).unwrap();
    oracle.check_safety(&engine, false);
    assert!(engine.launching().is_empty());
    for node in 0..18 {
        let attempt = node as u64 + 1;
        assert!(engine
            .host_mut()
            .record_effect_complete(node, attempt, 500, format!("h{node}")));
        assert!(engine
            .on_completion(node, attempt, 0, 500, format!("h{node}"), 50 + node as u64)
            .unwrap());
        oracle.truth_budget_spent += 500;
    }
    oracle.check_safety(&engine, false);
    oracle.check_liveness(&engine);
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
            "unknown LAB_SIM_SCENARIO='{scen_name}' (valid: post_effect_crash, torn_wal_tail, zombie_stale_reply, claude_429_storm, enospc_floor, budget_cap, chaos_all_7)"
        )
    });
    let seed = parse_seed_str(&seed_str);
    let _ = run_scenario(scenario, seed);
}

// ============================================================================
// rsc-board/1 Deterministic Simulation Testing (0..10_000 seeds + slow oracle)
// ============================================================================

mod board_sim {
    use super::{lowest_failing_index, splitmix64, SplitMix64Rng};
    use crate::{
        board::{
            build_replay_config, local_cooperative_config,
            test_helpers::{CarriedFold, MemObjectStore},
            verify_board_wal, BoardWal,
        },
        engine::{read_slice_at, WalStore},
    };
    use lab_primitives::board::{
        parse_strict_json, AgentExitObs, AgentExitStatus, BoardBindings, BoardErrorCode,
        BoardLimits, BoardOpenConfig, BoardWireRequest, CallResultRecord, ChannelConfig,
        MemberConfig, ObjectStore, TrustDomain,
    };
    use rules::board::{
        has_bit, BoardCore, BoardError, BoardMode, ChannelSpec, CloseReason, GetResult, MemberSpec,
        PostResult, ReadResult, MAX_BODY_BYTES, MAX_CALLS_PER_MEMBER, MAX_FRESH_POSTS_PER_MEMBER,
    };
    use sha2::{Digest, Sha256};
    use std::{
        collections::{BTreeMap, BTreeSet},
        env, io,
    };

    #[derive(Clone, Default)]
    struct FaultWalStore {
        bytes: Vec<u8>,
        synced: Vec<u8>,
        sync_calls: u64,
        fail_next_append: Option<io::ErrorKind>,
        fail_next_sync: bool,
        poisoned: bool,
    }

    impl FaultWalStore {
        fn after_power_loss(&self) -> Self {
            Self {
                bytes: self.synced.clone(),
                synced: self.synced.clone(),
                sync_calls: 0,
                fail_next_append: None,
                fail_next_sync: false,
                poisoned: false,
            }
        }
    }

    impl WalStore for FaultWalStore {
        fn read_all(&self) -> io::Result<Vec<u8>> {
            Ok(self.bytes.clone())
        }
        fn byte_len(&self) -> io::Result<u64> {
            Ok(self.bytes.len() as u64)
        }
        fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
            read_slice_at(&self.bytes, offset, buf)
        }
        fn sync_only(&mut self) -> io::Result<()> {
            if self.poisoned {
                return Err(io::Error::other("board WAL poisoned"));
            }
            if self.fail_next_sync {
                self.fail_next_sync = false;
                self.poisoned = true;
                return Err(io::Error::other("injected sync_only failure"));
            }
            self.synced = self.bytes.clone();
            self.sync_calls += 1;
            Ok(())
        }
        fn truncate_and_sync(&mut self, len: u64) -> io::Result<()> {
            if self.poisoned {
                return Err(io::Error::other("board WAL poisoned"));
            }
            self.bytes.truncate(len as usize);
            if self.fail_next_sync {
                self.fail_next_sync = false;
                self.poisoned = true;
                return Err(io::Error::other("injected truncate sync failure"));
            }
            self.synced = self.bytes.clone();
            self.sync_calls += 1;
            Ok(())
        }
        fn append_and_sync(&mut self, bytes: &[u8]) -> io::Result<()> {
            if self.poisoned {
                return Err(io::Error::other("board WAL poisoned"));
            }
            if let Some(kind) = self.fail_next_append.take() {
                if kind != io::ErrorKind::StorageFull {
                    self.poisoned = true;
                }
                return Err(io::Error::new(kind, "injected board WAL append failure"));
            }
            if self.fail_next_sync {
                self.fail_next_sync = false;
                // Dirty write survived in memory before sync failed -> poisons writer!
                self.bytes.extend_from_slice(bytes);
                self.poisoned = true;
                return Err(io::Error::other("injected board WAL sync failure"));
            }
            self.bytes.extend_from_slice(bytes);
            self.synced = self.bytes.clone();
            self.sync_calls += 1;
            Ok(())
        }
        fn free_bytes(&self) -> io::Result<u64> {
            Ok(u64::MAX)
        }
        fn is_poisoned(&self) -> bool {
            self.poisoned
        }
    }

    #[derive(Clone, Debug)]
    struct OraclePub {
        wal_pos: u64,
        from: String,
        channel: String,
        key: u64,
        body: Vec<u8>,
        to: BTreeSet<String>,
        wake: BTreeSet<String>,
    }

    #[derive(Clone, Debug, Default)]
    struct OracleMember {
        active_turn: u64,
        grant_cut: u64,
        granted_p: u64,
        finished_p: u64,
        completed_turns: u64,
        issued_agents: BTreeSet<String>,
        retired: bool,
        fresh_posts: u64,
        calls_used: u64,
    }

    /// Independent slow oracle: maintains ground truth from raw transitions and recomputes
    /// every visible projection, cursor, credit, and readiness invariant from scratch after each step.
    struct BoardOracle {
        /// Carried through the whole run, and held to the live board after every step.
        carried: CarriedFold,
        seed: u64,
        mode: BoardMode,
        config: BoardOpenConfig,
        next_seq: u64,
        opened_batch: bool,
        closed: bool,
        had_failure: bool,
        pubs: Vec<OraclePub>,
        members: BTreeMap<String, OracleMember>,
    }

    impl BoardOracle {
        fn new(seed: u64, config: BoardOpenConfig, replay_blobs: &MemObjectStore) -> Self {
            let mut members = BTreeMap::new();
            for m in &config.members {
                members.insert(m.name.clone(), OracleMember::default());
            }
            let mut pubs = Vec::new();
            let opened_batch = config.mode == BoardMode::KvmReplay;
            if let Some(rc) = &config.replay {
                for (i, sp) in rc.source_pubs.iter().enumerate() {
                    let body = replay_blobs.get(&sp.body.sha256, sp.body.bytes).unwrap();
                    pubs.push(OraclePub {
                        wal_pos: sp.wal_pos,
                        from: sp.from.clone(),
                        channel: sp.channel.clone(),
                        key: i as u64,
                        body,
                        to: BTreeSet::from([rc.reader.clone()]),
                        wake: BTreeSet::new(),
                    });
                }
            }
            Self {
                carried: CarriedFold::default(),
                seed,
                mode: config.mode,
                config,
                next_seq: 1,
                opened_batch,
                closed: false,
                had_failure: false,
                pubs,
                members,
            }
        }

        fn is_read_reserved(&self, member: &str) -> bool {
            let om = &self.members[member];
            let calls_left = self.config.limits.max_calls_per_member.saturating_sub(om.calls_used);
            let reserve = if self.mode == BoardMode::KvmReplay || self.config.limits.max_calls_per_member == u64::MAX {
                0
            } else if self.config.channels.iter().any(|c| c.from == member) {
                self.config.limits.max_posts_per_member.saturating_sub(om.fresh_posts)
            } else {
                0
            };
            calls_left <= reserve
        }

        fn visible(&self, member: &str, cut: u64) -> Vec<&OraclePub> {
            self.pubs
                .iter()
                .filter(|p| p.to.contains(member) && p.wal_pos <= cut)
                .collect()
        }

        fn is_ready(&self, member: &str) -> bool {
            if self.closed {
                return false;
            }
            let om = &self.members[member];
            let mcfg = self.config.members.iter().find(|m| m.name == member).unwrap();
            let max_req = mcfg.agents.iter().map(|a| a.max_requests).max().unwrap_or(0);
            if om.retired || om.active_turn != 0 || om.completed_turns >= max_req {
                return false;
            }
            match self.mode {
                BoardMode::KvmLive => {
                    if !self.opened_batch {
                        return false;
                    }
                    let vis = self.visible(member, u64::MAX);
                    vis.iter()
                        .skip(om.finished_p as usize)
                        .any(|p| p.wake.contains(member))
                }
                BoardMode::KvmReplay => true,
                BoardMode::LocalCooperative => false,
            }
        }

        fn check(&self, wal: &BoardWal<FaultWalStore, MemObjectStore>, step: usize) {
            self.carried.check(wal, &format!("seed={} step={step}", self.seed));
            let core = wal.core();
            assert_eq!(
                wal.next_seq(),
                self.next_seq,
                "seed={} step={step}: independent event ordinal mismatch",
                self.seed
            );
            assert_eq!(
                core.is_closed(),
                self.closed,
                "seed={} step={step}: closed mismatch",
                self.seed
            );
            assert_eq!(
                core.had_failure(),
                self.had_failure,
                "seed={} step={step}: had_failure mismatch",
                self.seed
            );
            assert_eq!(
                core.pub_len(),
                self.pubs.len(),
                "seed={} step={step}: duplicate_publication or missing pub",
                self.seed
            );
            for (idx, mcfg) in self.config.members.iter().enumerate() {
                let om = &self.members[&mcfg.name];
                let st = core.member_state(idx);
                let p_len = self.visible(&mcfg.name, u64::MAX).len() as u64;
                assert!(
                    st.finished_p <= st.granted_p && st.granted_p <= p_len,
                    "seed={} step={step} member={}: 3-watermark invariant broken F={} G={} P={}",
                    self.seed,
                    mcfg.name,
                    st.finished_p,
                    st.granted_p,
                    p_len
                );
                assert_eq!(st.active_turn, om.active_turn, "seed={} step={step} active_turn", self.seed);
                if st.active_turn > 0 {
                    assert_eq!(st.grant_wal_cut, om.grant_cut, "seed={} step={step} grant_wal_cut", self.seed);
                    for (ai, ag) in mcfg.agents.iter().enumerate() {
                        assert_eq!(
                            has_bit(st.issued_mask, ai),
                            om.issued_agents.contains(&ag.name),
                            "seed={} step={step} issued_mask mismatch for {}/{}",
                            self.seed,
                            mcfg.name,
                            ag.name
                        );
                    }
                }
                assert_eq!(
                    core.is_read_reserved_for_posts(idx),
                    self.is_read_reserved(&mcfg.name),
                    "seed={} step={step} post_reserve mismatch for {}",
                    self.seed,
                    mcfg.name
                );
                assert_eq!(st.granted_p, om.granted_p, "seed={} step={step} granted_p", self.seed);
                assert_eq!(
                    st.finished_p, om.finished_p,
                    "seed={} step={step}: skipped_cut finished_p mismatch",
                    self.seed
                );
                assert_eq!(st.completed_turns, om.completed_turns, "seed={} step={step} turns", self.seed);
                assert_eq!(st.retired, om.retired, "seed={} step={step} retired", self.seed);
                assert_eq!(st.fresh_posts, om.fresh_posts, "seed={} step={step} fresh_posts", self.seed);
                assert_eq!(
                    st.calls_used, om.calls_used,
                    "seed={} step={step}: credit_created calls_used mismatch",
                    self.seed
                );
                assert_eq!(
                    core.is_member_ready(idx),
                    self.is_ready(&mcfg.name),
                    "seed={} step={step} member={}: hidden_wake or missing_ready mismatch",
                    self.seed,
                    mcfg.name
                );
            }
            // Offline verifier MUST agree with live WAL at every single step!
            let summary = verify_board_wal(&wal.store().bytes, wal.objects())
                .unwrap_or_else(|e| panic!("seed={} step={step}: verify_board_wal failed: {e}", self.seed));
            assert_eq!(summary.events, wal.next_seq());
            assert_eq!(summary.publications, self.pubs.len());
            assert_eq!(summary.closed, self.closed);
            let expected_ready: Vec<String> = self
                .config
                .members
                .iter()
                .filter(|m| self.is_ready(&m.name))
                .map(|m| m.name.clone())
                .collect();
            assert_eq!(summary.ready_members, expected_ready);
        }
    }

    fn gen_live_config(rng: &mut SplitMix64Rng) -> BoardOpenConfig {
        let num_members = rng.range(1, 5) as usize; // 1..=4
        let member_names: Vec<String> = (0..num_members).map(|i| format!("m{i}")).collect();
        let mut members = Vec::with_capacity(num_members);
        for name in &member_names {
            let n_agents = rng.range(1, 3) as usize; // 1..=2 co-located agents
            let mut agents = Vec::with_capacity(n_agents);
            for a in 0..n_agents {
                agents.push(lab_primitives::board::AgentSlotConfig {
                    name: format!("a{a}"),
                    max_requests: rng.range(1, 4), // 1..=3 turns
                });
            }
            members.push(MemberConfig {
                name: name.clone(),
                agents,
            });
        }

        let mut channels = Vec::new();
        let mut cidx = 0usize;
        for m in &member_names {
            let n_ch = rng.range(1, 3) as usize;
            for _ in 0..n_ch {
                let mut to = Vec::new();
                let mut wake = Vec::new();
                for target in &member_names {
                    let include = if num_members == 1 {
                        true // self-edge when single member
                    } else if target == m {
                        rng.chance(1, 5) // occasional explicit self-edge
                    } else {
                        rng.chance(3, 5)
                    };
                    if include {
                        to.push(target.clone());
                        if rng.chance(2, 3) {
                            wake.push(target.clone()); // else passive!
                        }
                    }
                }
                to.sort();
                wake.sort();
                let allow = if rng.chance(1, 6) {
                    if rng.chance(1, 3) {
                        Some(Vec::new()) // empty allowlist denies all!
                    } else {
                        let h: [u8; 32] = Sha256::digest(b"allowed-payload").into();
                        Some(vec![h])
                    }
                } else {
                    None
                };
                channels.push(ChannelConfig {
                    name: format!("c{cidx}"),
                    from: m.clone(),
                    to,
                    wake,
                    allow,
                });
                cidx += 1;
            }
        }
        BoardOpenConfig {
            mode: BoardMode::KvmLive,
            channels,
            members,
            limits: BoardLimits {
                max_posts_per_member: rng.range(2, 6),
                max_calls_per_member: rng.range(16, 40),
                max_body_bytes: 1024,
            },
            replay: None,
        }
    }

    fn run_live_seed(seed: u64, rng: &mut SplitMix64Rng) -> (Vec<u8>, MemObjectStore, BoardOpenConfig) {
        let config = gen_live_config(rng);
        let mut runs = BTreeMap::new();
        for (i, m) in config.members.iter().enumerate() {
            runs.insert(m.name.clone(), format!("r{:04}", i + 1));
        }
        let mut wal = BoardWal::create_with_stores(
            FaultWalStore::default(),
            MemObjectStore::default(),
            TrustDomain::KvmComputer,
            (seed % 997) + 1,
            config.clone(),
            BoardBindings {
                group: Some([0x42; 32]),
                runs,
            },
        )
        .unwrap();
        let mut oracle = BoardOracle::new(seed, config.clone(), wal.objects());
        oracle.check(&wal, 0);

        // Opening batch grant for all members.
        wal.grant_opening_batch().unwrap();
        oracle.next_seq += 1;
        oracle.opened_batch = true;
        for om in oracle.members.values_mut() {
            om.active_turn = 1;
            om.completed_turns = 1;
            om.grant_cut = 0;
            om.granted_p = 0;
        }
        oracle.check(&wal, 1);

        // Track previously sent posts per member for retry/conflict testing.
        let mut sent_posts: BTreeMap<String, Vec<(String, u64, Vec<u8>)>> = BTreeMap::new();
        let mut next_key: u64 = 1;

        for step in 2..=60 {
            // Occasional fault + recovery injection (finite faults in first 30 steps).
            if step <= 30 && rng.chance(1, 8) {
                let raw_copy = wal.store().bytes.clone();
                let mut torn = raw_copy.clone();
                if rng.chance(1, 2) {
                    torn.extend_from_slice(br#"{"seq":999,"ev":{"op":"clo"#);
                }
                let mut crashed_store = FaultWalStore::default();
                crashed_store.bytes = torn;
                crashed_store.synced = raw_copy;
                let recovered = BoardWal::open_with_stores(
                    crashed_store,
                    wal.objects().clone(),
                    None,
                )
                .unwrap();
                assert!(recovered.store().sync_calls >= 1, "recovery must re-sync prefix");
                wal = recovered;
                oracle.check(&wal, step);
            }

            // Pick a random member and take one realistic action.
            let m_idx = rng.range(0, config.members.len() as u64) as usize;
            let mcfg = &config.members[m_idx];
            let mname = mcfg.name.clone();
            let om = oracle.members[&mname].clone();

            if om.active_turn > 0 {
                // Find unissued expected agents for this turn.
                let unissued: Vec<String> = mcfg
                    .agents
                    .iter()
                    .filter(|a| a.max_requests >= om.active_turn && !om.issued_agents.contains(&a.name))
                    .map(|a| a.name.clone())
                    .collect();
                if !unissued.is_empty() && (om.issued_agents.is_empty() || rng.chance(3, 4)) {
                    let ag = &unissued[0];
                    wal.issue(&mname, om.active_turn, ag).unwrap();
                    oracle.next_seq += 1;
                    oracle.members.get_mut(&mname).unwrap().issued_agents.insert(ag.clone());
                    oracle.check(&wal, step);
                    continue;
                }

                // Maybe execute a Call (post / stale-turn / empty / oversize / retry / conflict / read / get / malformed).
                let can_call = om.calls_used < config.limits.max_calls_per_member && !om.retired;
                if can_call && !om.issued_agents.is_empty() && rng.chance(3, 5) {
                    let choice = rng.range(0, 12);
                    if choice < 5 {
                        // Post: fresh, retry, conflict, wrong channel, allowlist, stale/future turn, empty, or oversize!
                        let (ch_name, key, body, send_turn, declared_bytes, wire_body) = if choice == 1
                            && sent_posts.get(&mname).is_some_and(|v| !v.is_empty())
                        {
                            let list = &sent_posts[&mname];
                            let idx = rng.range(0, list.len() as u64) as usize;
                            let (c, k, b) = &list[idx];
                            if rng.chance(1, 2) {
                                (c.clone(), *k, b.clone(), om.active_turn, b.len() as u64, b.clone())
                            } else {
                                let conf = b"conflicting-bytes".to_vec();
                                (c.clone(), *k, conf.clone(), om.active_turn, conf.len() as u64, conf)
                            }
                        } else if choice == 4 && rng.chance(1, 3) {
                            // Stale or future turn attack (Opus 2.2 P1)!
                            let ch_idx = rng.range(0, config.channels.len() as u64) as usize;
                            let ch_name = config.channels[ch_idx].name.clone();
                            let k = next_key;
                            next_key += 1;
                            let bad_turn = if rng.chance(1, 2) {
                                om.active_turn.saturating_sub(1)
                            } else {
                                om.active_turn + 1
                            };
                            let b = format!("stale-{seed}-{step}").into_bytes();
                            (ch_name, k, b.clone(), bad_turn, b.len() as u64, b)
                        } else if choice == 4 && rng.chance(1, 2) {
                            // Oversize post refusal recorded in WAL with true size + empty wire body!
                            let ch_idx = rng.range(0, config.channels.len() as u64) as usize;
                            let ch_name = config.channels[ch_idx].name.clone();
                            let k = next_key;
                            next_key += 1;
                            (ch_name, k, Vec::new(), om.active_turn, MAX_BODY_BYTES + 17, Vec::new())
                        } else if choice == 4 {
                            // Empty post refusal (0 bytes -> Invalid)!
                            let ch_idx = rng.range(0, config.channels.len() as u64) as usize;
                            let ch_name = config.channels[ch_idx].name.clone();
                            let k = next_key;
                            next_key += 1;
                            (ch_name, k, Vec::new(), om.active_turn, 0, Vec::new())
                        } else {
                            let ch_idx = rng.range(0, config.channels.len() as u64) as usize;
                            let ch_name = config.channels[ch_idx].name.clone();
                            let k = next_key;
                            next_key += 1;
                            let b = if rng.chance(1, 3) {
                                b"allowed-payload".to_vec()
                            } else {
                                format!("payload-{seed}-{step}-{k}").into_bytes()
                            };
                            (ch_name, k, b.clone(), om.active_turn, b.len() as u64, b)
                        };
                        let hdr = BoardWireRequest::Post {
                            channel: ch_name.clone(),
                            key,
                            turn: send_turn,
                            bytes: declared_bytes,
                        }
                        .encode_header_line()
                        .unwrap();

                        // Occasional transient WAL StorageFull / sync failure / CAS put error -> WAL-before-Core!
                        if step <= 25 && rng.chance(1, 10) {
                            wal.store_mut().fail_next_append = Some(io::ErrorKind::StorageFull);
                            assert!(wal.handle_wire_frame(&mname, &hdr, &wire_body).is_err());
                            oracle.check(&wal, step);
                            continue;
                        }
                        if step <= 25 && rng.chance(1, 18) {
                            // Dirty-sync failure: writer poisons; power loss reverts dirty bytes cleanly!
                            wal.store_mut().fail_next_sync = true;
                            assert!(wal.handle_wire_frame(&mname, &hdr, &wire_body).is_err());
                            assert!(wal.is_poisoned());
                            // A reader without the lock sees the record that the power cut takes back.
                            oracle.carried.look(&wal);
                            let after_power_cut = wal.store().after_power_loss();
                            wal = BoardWal::open_with_stores(
                                after_power_cut,
                                wal.objects().clone(),
                                None,
                            )
                            .unwrap();
                            oracle.check(&wal, step);
                            continue;
                        }
                        if step <= 25 && !wire_body.is_empty() && rng.chance(1, 12) {
                            wal.objects_mut().fail_next_put = true;
                            assert!(wal.handle_wire_frame(&mname, &hdr, &wire_body).is_err());
                            oracle.check(&wal, step);
                            continue;
                        }

                        let disp = wal.handle_wire_frame(&mname, &hdr, &wire_body).unwrap();
                        assert!(disp.committed);
                        let expected_seq = oracle.next_seq;
                        assert_eq!(disp.seq, expected_seq);
                        oracle.next_seq += 1;
                        oracle.members.get_mut(&mname).unwrap().calls_used += 1;

                        // Verify oracle agreement on post outcome.
                        if declared_bytes == 0 {
                            assert_eq!(
                                disp.result,
                                CallResultRecord::Refused { error: BoardErrorCode::Invalid }
                            );
                        } else if declared_bytes > config.limits.max_body_bytes {
                            assert_eq!(
                                disp.result,
                                CallResultRecord::Refused { error: BoardErrorCode::TooLarge }
                            );
                        } else if let Some(ex) = oracle
                            .pubs
                            .iter()
                            .find(|p| p.from == mname && p.key == key)
                        {
                            if ex.channel == ch_name && ex.body == body {
                                assert_eq!(
                                    disp.result,
                                    CallResultRecord::Retry { channel: ch_name, key }
                                );
                            } else {
                                assert_eq!(
                                    disp.result,
                                    CallResultRecord::Refused { error: BoardErrorCode::Conflict }
                                );
                            }
                        } else if send_turn != om.active_turn {
                            assert_eq!(
                                disp.result,
                                CallResultRecord::Refused { error: BoardErrorCode::Unavailable },
                                "stale_turn: non-active turn {} accepted during turn {}",
                                send_turn,
                                om.active_turn
                            );
                        } else {
                            let ch_cfg = config.channels.iter().find(|c| c.name == ch_name);
                            let allowed_hash = |c: &ChannelConfig| match &c.allow {
                                None => true,
                                Some(list) => {
                                    let h: [u8; 32] = Sha256::digest(&body).into();
                                    list.contains(&h)
                                }
                            };
                            let expected_ok = ch_cfg.is_some_and(|c| c.from == mname && allowed_hash(c))
                                && om.fresh_posts < config.limits.max_posts_per_member;
                            if expected_ok {
                                let c = ch_cfg.unwrap();
                                assert_eq!(
                                    disp.result,
                                    CallResultRecord::Fresh {
                                        channel: ch_name.clone(),
                                        key
                                    }
                                );
                                oracle.pubs.push(OraclePub {
                                    wal_pos: expected_seq,
                                    from: mname.clone(),
                                    channel: ch_name.clone(),
                                    key,
                                    body: body.clone(),
                                    to: c.to.iter().cloned().collect(),
                                    wake: c.wake.iter().cloned().collect(),
                                });
                                oracle.members.get_mut(&mname).unwrap().fresh_posts += 1;
                                sent_posts.entry(mname.clone()).or_default().push((ch_name, key, body));
                            } else {
                                assert!(matches!(disp.result, CallResultRecord::Refused { .. }));
                            }
                        }
                        oracle.check(&wal, step);
                        continue;
                    } else if choice < 8 {
                        // Read with random after (including after > G -> Invalid!).
                        let after = rng.range(0, om.granted_p + 2);
                        let hdr = BoardWireRequest::Read { after }.encode_header_line().unwrap();
                        let reserved = oracle.is_read_reserved(&mname);
                        let disp = wal.handle_wire_frame(&mname, &hdr, b"").unwrap();
                        if reserved {
                            assert!(!disp.committed, "post_reserve: refused read must not append to WAL");
                            assert_eq!(
                                disp.result,
                                CallResultRecord::Refused { error: BoardErrorCode::Exhausted }
                            );
                        } else {
                            assert!(disp.committed);
                            assert_eq!(disp.seq, oracle.next_seq);
                            oracle.next_seq += 1;
                            oracle.members.get_mut(&mname).unwrap().calls_used += 1;
                            let vis = oracle.visible(&mname, om.grant_cut);
                            if after > om.granted_p {
                                assert_eq!(
                                    disp.result,
                                    CallResultRecord::Refused { error: BoardErrorCode::Invalid }
                                );
                            } else {
                                let expected_cnt = vis.len() as u64 - after;
                                assert_eq!(disp.result, CallResultRecord::Read { after, count: expected_cnt });
                                let rep_v = parse_strict_json(
                                    std::str::from_utf8(&disp.reply_header[..disp.reply_header.len() - 1]).unwrap(),
                                )
                                .unwrap();
                                let ents = rep_v["entries"].as_array().unwrap();
                                assert_eq!(ents.len() as u64, expected_cnt);
                                for (k, ev) in ents.iter().enumerate() {
                                    let expected_i = after + 1 + k as u64;
                                    assert_eq!(ev["i"].as_u64(), Some(expected_i), "projection_leak");
                                    let op = vis[(expected_i - 1) as usize];
                                    assert_eq!(ev["from"].as_str(), Some(op.from.as_str()));
                                    assert_eq!(ev["channel"].as_str(), Some(op.channel.as_str()));
                                    assert_eq!(ev["bytes"].as_u64(), Some(op.body.len() as u64));
                                    let exp_hex = lab_primitives::hash::encode_hex(Sha256::digest(&op.body).as_slice());
                                    assert_eq!(ev["sha256"].as_str(), Some(exp_hex.as_str()));
                                }
                            }
                        }
                        oracle.check(&wal, step);
                        continue;
                    } else if choice < 11 {
                        // Get in-range or deliberately past G (up to P+1!) to verify future_delivery refusal.
                        let p_now = oracle.visible(&mname, u64::MAX).len() as u64;
                        let target_i = rng.range(0, p_now + 2);
                        let hdr = BoardWireRequest::Get { i: target_i }.encode_header_line().unwrap();
                        let reserved = oracle.is_read_reserved(&mname);
                        let disp = wal.handle_wire_frame(&mname, &hdr, b"").unwrap();
                        if reserved {
                            assert!(!disp.committed, "post_reserve: refused get must not append to WAL");
                            assert_eq!(
                                disp.result,
                                CallResultRecord::Refused { error: BoardErrorCode::Exhausted }
                            );
                        } else {
                            assert!(disp.committed);
                            assert_eq!(disp.seq, oracle.next_seq);
                            oracle.next_seq += 1;
                            oracle.members.get_mut(&mname).unwrap().calls_used += 1;
                            let vis = oracle.visible(&mname, om.grant_cut);
                            if target_i >= 1 && target_i <= om.granted_p {
                                assert_eq!(disp.result, CallResultRecord::Get { local_index: target_i });
                                assert_eq!(disp.reply_body, vis[(target_i - 1) as usize].body);
                            } else {
                                assert_eq!(
                                    disp.result,
                                    CallResultRecord::Refused { error: BoardErrorCode::Invalid },
                                    "future_delivery: get({target_i}) succeeded outside G={}",
                                    om.granted_p
                                );
                            }
                        }
                        oracle.check(&wal, step);
                        continue;
                    } else {
                        // Malformed or disconnected frame.
                        if rng.chance(1, 2) {
                            let disp = wal.handle_wire_frame(&mname, b"{\"bad\":1}\n", b"").unwrap();
                            assert!(disp.committed);
                            assert_eq!(disp.result, CallResultRecord::Refused { error: BoardErrorCode::Invalid });
                        } else {
                            let _ = wal.record_disconnected_malformed(&mname, b"half-hdr", b"partial").unwrap();
                        }
                        oracle.next_seq += 1;
                        oracle.members.get_mut(&mname).unwrap().calls_used += 1;
                        oracle.check(&wal, step);
                        continue;
                    }
                }

                // Finish this turn (OK if all expected issued, or occasional Fail/Unknown).
                let all_expected_issued = unissued.is_empty();
                let fail_this = !all_expected_issued || (step <= 25 && rng.chance(1, 14));
                let exits: Vec<AgentExitObs> = mcfg
                    .agents
                    .iter()
                    .filter(|a| a.max_requests >= om.active_turn)
                    .map(|a| {
                        let status = if !om.issued_agents.contains(&a.name) {
                            AgentExitStatus::NotIssued
                        } else if fail_this {
                            if rng.chance(1, 2) {
                                AgentExitStatus::Failed
                            } else {
                                AgentExitStatus::Unknown
                            }
                        } else {
                            AgentExitStatus::Ok
                        };
                        AgentExitObs {
                            agent: a.name.clone(),
                            status,
                            evidence: None,
                        }
                    })
                    .collect();
                wal.finish(&mname, om.active_turn, exits).unwrap();
                oracle.next_seq += 1;
                let entry = oracle.members.get_mut(&mname).unwrap();
                entry.active_turn = 0;
                entry.issued_agents.clear();
                if fail_this {
                    entry.retired = true;
                    oracle.had_failure = true;
                } else {
                    entry.finished_p = entry.granted_p;
                }
                oracle.check(&wal, step);
            } else if oracle.is_ready(&mname) {
                let (seq, turn) = wal.grant_member(&mname).unwrap();
                assert_eq!(seq, oracle.next_seq);
                let cut = oracle.next_seq - 1;
                oracle.next_seq += 1;
                let vis_len = oracle.visible(&mname, cut).len() as u64;
                let entry = oracle.members.get_mut(&mname).unwrap();
                entry.active_turn = turn;
                entry.completed_turns = turn;
                entry.grant_cut = cut;
                entry.granted_p = vis_len;
                oracle.check(&wal, step);
            }
        }

        // Fair drain to logical fixed point: finish all active, grant & finish all ready!
        for drain_step in 0..256 {
            let mut progressed = false;
            for mcfg in &config.members {
                let mname = &mcfg.name;
                let om = oracle.members[mname].clone();
                if om.active_turn > 0 {
                    for a in &mcfg.agents {
                        if a.max_requests >= om.active_turn && !om.issued_agents.contains(&a.name) {
                            wal.issue(mname, om.active_turn, &a.name).unwrap();
                            oracle.next_seq += 1;
                            oracle.members.get_mut(mname).unwrap().issued_agents.insert(a.name.clone());
                        }
                    }
                    let exits = mcfg
                        .agents
                        .iter()
                        .filter(|a| a.max_requests >= om.active_turn)
                        .map(|a| AgentExitObs {
                            agent: a.name.clone(),
                            status: AgentExitStatus::Ok,
                            evidence: None,
                        })
                        .collect();
                    wal.finish(mname, om.active_turn, exits).unwrap();
                    oracle.next_seq += 1;
                    let entry = oracle.members.get_mut(mname).unwrap();
                    entry.active_turn = 0;
                    entry.issued_agents.clear();
                    entry.finished_p = entry.granted_p;
                    progressed = true;
                } else if oracle.is_ready(mname) {
                    let (seq, turn) = wal.grant_member(mname).unwrap();
                    assert_eq!(seq, oracle.next_seq);
                    let cut = oracle.next_seq - 1;
                    oracle.next_seq += 1;
                    let vis_len = oracle.visible(mname, cut).len() as u64;
                    let entry = oracle.members.get_mut(mname).unwrap();
                    entry.active_turn = turn;
                    entry.completed_turns = turn;
                    entry.grant_cut = cut;
                    entry.granted_p = vis_len;
                    progressed = true;
                }
            }
            oracle.check(&wal, 100 + drain_step);
            if !progressed {
                break;
            }
        }
        assert!(wal.ready_members().is_empty(), "seed={seed}: stranded enabled work at drain");

        let reason = if oracle.had_failure {
            CloseReason::Failure
        } else {
            CloseReason::Normal
        };
        let (close_seq, root, already) = wal.close(reason).unwrap();
        assert!(!already);
        assert_eq!(close_seq, oracle.next_seq);
        oracle.next_seq += 1;
        oracle.closed = true;
        oracle.check(&wal, 999);

        // Idempotent close succeeds without appending!
        let (close_seq2, root2, already2) = wal.close(reason).unwrap();
        assert!(already2);
        assert_eq!(close_seq2, close_seq);
        assert_eq!(root2, root);

        // Post-close calls on KVM MUST be refused!
        let hdr = BoardWireRequest::Read { after: 0 }.encode_header_line().unwrap();
        assert!(
            wal.handle_wire_frame(&config.members[0].name, &hdr, b"").is_err(),
            "post_after_close: call admitted after Close"
        );
        let summary = verify_board_wal(&wal.store().bytes, wal.objects()).unwrap();
        assert!(summary.ok);
        assert_eq!(summary.root, Some(root));
        (wal.store().bytes.clone(), wal.objects().clone(), config)
    }

    fn run_local_seed(seed: u64, rng: &mut SplitMix64Rng) {
        let n = rng.range(2, 5) as usize;
        let names: Vec<String> = (0..n).map(|i| format!("p{i}")).collect();
        let config = local_cooperative_config(&names).unwrap();
        let mut wal = BoardWal::create_with_stores(
            FaultWalStore::default(),
            MemObjectStore::default(),
            TrustDomain::LocalCooperative,
            1,
            config.clone(),
            BoardBindings::default(),
        )
        .unwrap();
        let mut oracle = BoardOracle::new(seed, config.clone(), wal.objects());
        let mut next_key = 1u64;
        for step in 1..=25 {
            let m = &names[rng.range(0, n as u64) as usize];
            if oracle.members[m].calls_used >= config.limits.max_calls_per_member {
                continue;
            }
            if rng.chance(1, 2) {
                let body = format!("local-{seed}-{step}").into_bytes();
                let key = next_key;
                next_key += 1;
                let hdr = BoardWireRequest::Post {
                    channel: m.clone(),
                    key,
                    turn: 0,
                    bytes: body.len() as u64,
                }
                .encode_header_line()
                .unwrap();
                let disp = wal.handle_wire_frame(m, &hdr, &body).unwrap();
                assert!(disp.committed);
                let expected_seq = oracle.next_seq;
                assert_eq!(disp.seq, expected_seq);
                oracle.next_seq += 1;
                oracle.members.get_mut(m).unwrap().calls_used += 1;
                if oracle.members[m].fresh_posts < config.limits.max_posts_per_member {
                    assert_eq!(disp.result, CallResultRecord::Fresh { channel: m.clone(), key });
                    let ch = config.channels.iter().find(|c| c.name == *m).unwrap();
                    oracle.pubs.push(OraclePub {
                        wal_pos: expected_seq,
                        from: m.clone(),
                        channel: m.clone(),
                        key,
                        body,
                        to: ch.to.iter().cloned().collect(),
                        wake: ch.wake.iter().cloned().collect(),
                    });
                    oracle.members.get_mut(m).unwrap().fresh_posts += 1;
                } else {
                    assert_eq!(disp.result, CallResultRecord::Refused { error: BoardErrorCode::Exhausted });
                }
            } else {
                let hdr = BoardWireRequest::Read { after: 0 }.encode_header_line().unwrap();
                let reserved = oracle.is_read_reserved(m);
                let disp = wal.handle_wire_frame(m, &hdr, b"").unwrap();
                if reserved {
                    assert!(!disp.committed);
                    assert_eq!(disp.result, CallResultRecord::Refused { error: BoardErrorCode::Exhausted });
                } else {
                    assert!(disp.committed);
                    assert_eq!(disp.seq, oracle.next_seq);
                    oracle.next_seq += 1;
                    oracle.members.get_mut(m).unwrap().calls_used += 1;
                    let vis = oracle.visible(m, u64::MAX);
                    assert_eq!(disp.result, CallResultRecord::Read { after: 0, count: vis.len() as u64 });
                    let rep_v = parse_strict_json(
                        std::str::from_utf8(&disp.reply_header[..disp.reply_header.len() - 1]).unwrap(),
                    )
                    .unwrap();
                    let ents = rep_v["entries"].as_array().unwrap();
                    assert_eq!(ents.len(), vis.len());
                    for (k, ev) in ents.iter().enumerate() {
                        assert_eq!(ev["i"].as_u64(), Some(k as u64 + 1));
                        assert_eq!(ev["from"].as_str(), Some(vis[k].from.as_str()));
                        let exp_hex = lab_primitives::hash::encode_hex(Sha256::digest(&vis[k].body).as_slice());
                        assert_eq!(ev["sha256"].as_str(), Some(exp_hex.as_str()));
                    }
                }
            }
            oracle.check(&wal, step);
        }
        let (_, root, already) = wal.close(CloseReason::Normal).unwrap();
        assert!(!already);
        oracle.next_seq += 1;
        oracle.closed = true;
        oracle.check(&wal, 99);
        assert_eq!(verify_board_wal(&wal.store().bytes, wal.objects()).unwrap().root, Some(root));

        // Closed LocalCooperative board MUST still serve read & get read-only without mutating WAL!
        let pre_len = wal.store().bytes.len();
        for m in &names {
            let vis = oracle.visible(m, u64::MAX);
            let rh = BoardWireRequest::Read { after: 0 }.encode_header_line().unwrap();
            let rd = wal.handle_wire_frame(m, &rh, b"").unwrap();
            assert!(!rd.committed);
            assert_eq!(rd.result, CallResultRecord::Read { after: 0, count: vis.len() as u64 });
            for (k, op) in vis.iter().enumerate() {
                let gh = BoardWireRequest::Get { i: k as u64 + 1 }.encode_header_line().unwrap();
                let gd = wal.handle_wire_frame(m, &gh, b"").unwrap();
                assert!(!gd.committed);
                assert_eq!(gd.reply_body, op.body);
            }
        }
        assert_eq!(wal.store().bytes.len(), pre_len);
    }

    fn run_replay_seed(seed: u64, rng: &mut SplitMix64Rng) {
        let (src_wal, src_objs, src_cfg) = run_live_seed(seed ^ 0x55AA_0001, rng);
        let reader = src_cfg.members[rng.range(0, src_cfg.members.len() as u64) as usize]
            .name
            .clone();
        // Inspect which publications were addressed to `reader`.
        let src_sum = verify_board_wal(&src_wal, &src_objs).unwrap();
        let sealed_end = src_sum.events - 1;
        let max_req = rng.range(1, 4);
        let mut cuts = Vec::with_capacity(max_req as usize);
        let mut cur = 0u64;
        for _ in 0..max_req {
            cur = rng.range(cur, sealed_end + 1);
            cuts.push(cur);
        }
        let (full_rc, _) =
            build_replay_config(&src_wal, &src_objs, &reader, max_req, Some(cuts.clone()), None)
                .unwrap();
        // Subtractive keep subset (possibly empty or with holes!).
        let mut keep = Vec::new();
        for sp in &full_rc.source_pubs {
            if rng.chance(1, 2) {
                keep.push(sp.wal_pos);
            }
        }
        let (rc, blobs) = build_replay_config(
            &src_wal,
            &src_objs,
            &reader,
            max_req,
            Some(cuts.clone()),
            Some(&keep),
        )
        .unwrap();
        let mut objs = MemObjectStore::default();
        for b in &blobs {
            objs.put(b).unwrap();
        }
        let rcfg = BoardOpenConfig {
            mode: BoardMode::KvmReplay,
            channels: Vec::new(),
            members: vec![MemberConfig {
                name: reader.clone(),
                agents: vec![lab_primitives::board::AgentSlotConfig {
                    name: "main".into(),
                    max_requests: max_req,
                }],
            }],
            limits: BoardLimits::default(),
            replay: Some(rc),
        };
        let mut wal = BoardWal::create_with_stores(
            FaultWalStore::default(),
            objs,
            TrustDomain::KvmComputer,
            1,
            rcfg.clone(),
            BoardBindings::default(),
        )
        .unwrap();
        let mut oracle = BoardOracle::new(seed, rcfg, wal.objects());
        oracle.check(&wal, 0);

        for t in 1..=max_req {
            let (seq, got_t) = wal.grant_member(&reader).unwrap();
            assert_eq!(seq, oracle.next_seq);
            assert_eq!(got_t, t);
            oracle.next_seq += 1;
            let cut = cuts[(t - 1) as usize];
            assert_eq!(wal.core().member_state(0).grant_wal_cut, cut);
            let vis = oracle.visible(&reader, cut);
            let vis_len = vis.len() as u64;
            let expected_bodies: Vec<Vec<u8>> = vis.iter().map(|p| p.body.clone()).collect();
            {
                let om = oracle.members.get_mut(&reader).unwrap();
                om.active_turn = t;
                om.completed_turns = t;
                om.grant_cut = cut;
                om.granted_p = vis_len;
            }
            wal.issue(&reader, t, "main").unwrap();
            oracle.next_seq += 1;
            oracle.members.get_mut(&reader).unwrap().issued_agents.insert("main".into());

            // Posts on replay MUST be denied!
            let post_hdr = BoardWireRequest::Post {
                channel: reader.clone(),
                key: t,
                turn: t,
                bytes: 1,
            }
            .encode_header_line()
            .unwrap();
            let pdisp = wal.handle_wire_frame(&reader, &post_hdr, b"x").unwrap();
            assert_eq!(
                pdisp.result,
                CallResultRecord::Refused { error: BoardErrorCode::PostDenied }
            );
            oracle.next_seq += 1;
            oracle.members.get_mut(&reader).unwrap().calls_used += 1;

            // Read & get EVERY visible entry (exact byte verification!), plus probe G+1 -> Invalid!
            let read_hdr = BoardWireRequest::Read { after: 0 }.encode_header_line().unwrap();
            let rdisp = wal.handle_wire_frame(&reader, &read_hdr, b"").unwrap();
            assert_eq!(rdisp.result, CallResultRecord::Read { after: 0, count: vis_len });
            oracle.next_seq += 1;
            oracle.members.get_mut(&reader).unwrap().calls_used += 1;

            for (idx, exp_body) in expected_bodies.iter().enumerate() {
                if oracle.members[&reader].calls_used + 2 >= MAX_CALLS_PER_MEMBER {
                    break;
                }
                let gh = BoardWireRequest::Get { i: idx as u64 + 1 }.encode_header_line().unwrap();
                let gd = wal.handle_wire_frame(&reader, &gh, b"").unwrap();
                assert_eq!(gd.result, CallResultRecord::Get { local_index: idx as u64 + 1 });
                assert_eq!(&gd.reply_body, exp_body, "replay get body mismatch");
                oracle.next_seq += 1;
                oracle.members.get_mut(&reader).unwrap().calls_used += 1;
            }

            let oob_r = BoardWireRequest::Read { after: vis_len + 1 }.encode_header_line().unwrap();
            let oob_rd = wal.handle_wire_frame(&reader, &oob_r, b"").unwrap();
            assert_eq!(oob_rd.result, CallResultRecord::Refused { error: BoardErrorCode::Invalid });
            oracle.next_seq += 1;
            oracle.members.get_mut(&reader).unwrap().calls_used += 1;

            let oob_hdr = BoardWireRequest::Get { i: vis_len + 1 }.encode_header_line().unwrap();
            let oob = wal.handle_wire_frame(&reader, &oob_hdr, b"").unwrap();
            assert_eq!(oob.result, CallResultRecord::Refused { error: BoardErrorCode::Invalid });
            oracle.next_seq += 1;
            oracle.members.get_mut(&reader).unwrap().calls_used += 1;

            wal.finish(
                &reader,
                t,
                vec![AgentExitObs {
                    agent: "main".into(),
                    status: AgentExitStatus::Ok,
                    evidence: None,
                }],
            )
            .unwrap();
            oracle.next_seq += 1;
            let om = oracle.members.get_mut(&reader).unwrap();
            om.active_turn = 0;
            om.issued_agents.clear();
            om.finished_p = om.granted_p;
            oracle.check(&wal, t as usize);
        }
        let (_, root, already) = wal.close(CloseReason::Normal).unwrap();
        assert!(!already);
        oracle.next_seq += 1;
        oracle.closed = true;
        oracle.check(&wal, 99);
        assert_eq!(verify_board_wal(&wal.store().bytes, wal.objects()).unwrap().root, Some(root));
    }

    fn run_one_board_seed(seed: u64) {
        let mut rng = SplitMix64Rng::new(splitmix64(0xB0A4_D001 ^ seed));
        let mode_pick = rng.range(0, 20);
        if mode_pick < 14 {
            let _ = run_live_seed(seed, &mut rng);
        } else if mode_pick < 17 {
            run_replay_seed(seed, &mut rng);
        } else {
            run_local_seed(seed, &mut rng);
        }
    }

    #[test]
    fn board_dst_10k_seeds() {
        let count = env::var("LAB_BOARD_SIM_SEEDS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(10_000);
        assert!(count > 0, "LAB_BOARD_SIM_SEEDS must be > 0 (refusing silent empty pass)");
        let threads = std::thread::available_parallelism().map_or(4u64, |n| n.get().min(8) as u64);
        let failed = lowest_failing_index(count, threads, run_one_board_seed);
        assert_eq!(failed, None, "board DST failed at seed {:?}", failed);
    }

    #[test]
    fn board_wal_cut_at_every_byte_and_tamper_rejected() {
        let mut rng = SplitMix64Rng::new(0xC0DE_0001);
        let (full_bytes, objs, _) = run_live_seed(42, &mut rng);
        assert!(full_bytes.len() > 200);

        for cut in 0..=full_bytes.len() {
            let prefix = &full_bytes[..cut];
            let complete_lines = prefix
                .split_inclusive(|&b| b == b'\n')
                .filter(|l| l.ends_with(b"\n"))
                .count();
            let mut store = FaultWalStore::default();
            store.bytes = prefix.to_vec();
            store.synced = prefix.to_vec();
            if complete_lines == 0 {
                assert!(BoardWal::open_with_stores(store, objs.clone(), None).is_err());
            } else {
                let recovered = BoardWal::open_with_stores(store, objs.clone(), None)
                    .unwrap_or_else(|e| panic!("cut {cut}: recovery failed: {e}"));
                assert_eq!(recovered.next_seq(), complete_lines as u64, "cut {cut}");
                assert!(recovered.store().sync_calls >= 1, "cut {cut}: must re-sync");
                assert!(verify_board_wal(&recovered.store().bytes, recovered.objects()).is_ok());
                // After power loss right after recovery, recovered prefix must survive intact!
                let after_cut = recovered.store().after_power_loss();
                assert_eq!(after_cut.bytes, recovered.store().bytes);
            }
        }

        // Trailing bytes AFTER a complete Close MUST fail closed on open!
        let mut after_close = full_bytes.clone();
        after_close.extend_from_slice(b"{\"extra\":1");
        let mut store_ac = FaultWalStore::default();
        store_ac.bytes = after_close;
        assert!(BoardWal::open_with_stores(store_ac, objs.clone(), None).is_err());

        // Flip a byte inside a complete line -> verify_board_wal MUST fail closed!
        let mut tampered = full_bytes.clone();
        tampered[20] ^= 0x01;
        assert!(verify_board_wal(&tampered, &objs).is_err());
    }

    #[test]
    fn board_two_run_noninterference_and_replay_holes() {
        let mk_board = |extra_hidden_posts: usize, include_visible: bool| {
            let cfg = BoardOpenConfig {
                mode: BoardMode::KvmLive,
                channels: vec![
                    ChannelConfig {
                        name: "n_all".into(),
                        from: "neon".into(),
                        to: vec!["astra".into(), "opus".into()],
                        wake: vec!["astra".into(), "opus".into()],
                        allow: None,
                    },
                    ChannelConfig {
                        name: "n_hidden".into(),
                        from: "neon".into(),
                        to: vec!["astra".into()], // opus NEVER sees this!
                        wake: vec!["astra".into()],
                        allow: None,
                    },
                ],
                members: vec![
                    MemberConfig {
                        name: "neon".into(),
                        agents: vec![lab_primitives::board::AgentSlotConfig {
                            name: "main".into(),
                            max_requests: 2,
                        }],
                    },
                    MemberConfig {
                        name: "opus".into(),
                        agents: vec![lab_primitives::board::AgentSlotConfig {
                            name: "main".into(),
                            max_requests: 2,
                        }],
                    },
                    MemberConfig {
                        name: "astra".into(),
                        agents: vec![lab_primitives::board::AgentSlotConfig {
                            name: "main".into(),
                            max_requests: 2,
                        }],
                    },
                ],
                limits: BoardLimits::default(),
                replay: None,
            };
            let mut wal = BoardWal::create_with_stores(
                FaultWalStore::default(),
                MemObjectStore::default(),
                TrustDomain::KvmComputer,
                1,
                cfg,
                BoardBindings::default(),
            )
            .unwrap();
            wal.grant_opening_batch().unwrap();
            for m in ["neon", "opus", "astra"] {
                wal.issue(m, 1, "main").unwrap();
            }
            let mut hidden_positions = Vec::new();
            for k in 1..=extra_hidden_posts as u64 {
                let h = BoardWireRequest::Post {
                    channel: "n_hidden".into(),
                    key: 100 + k,
                    turn: 1,
                    bytes: 6,
                }
                .encode_header_line()
                .unwrap();
                let d = wal.handle_wire_frame("neon", &h, b"secret").unwrap();
                hidden_positions.push(d.seq);
            }
            let mut vis_positions = Vec::new();
            if include_visible {
                for (k, body) in [(1u64, b"vis-one".as_slice()), (2u64, b"vis-two".as_slice())] {
                    let vis_h = BoardWireRequest::Post {
                        channel: "n_all".into(),
                        key: k,
                        turn: 1,
                        bytes: body.len() as u64,
                    }
                    .encode_header_line()
                    .unwrap();
                    let d = wal.handle_wire_frame("neon", &vis_h, body).unwrap();
                    vis_positions.push(d.seq);
                }
            }
            wal.finish(
                "opus",
                1,
                vec![AgentExitObs {
                    agent: "main".into(),
                    status: AgentExitStatus::Ok,
                    evidence: None,
                }],
            )
            .unwrap();
            let opus_ready = wal.ready_members().contains(&"opus".to_owned());
            if !include_visible {
                assert!(!opus_ready, "hidden_wake: hidden-only traffic woke opus!");
                return (Vec::new(), Vec::new(), Vec::new(), Vec::new(), wal.objects().clone(), hidden_positions, vis_positions);
            }
            assert!(opus_ready);
            wal.grant_member("opus").unwrap();
            wal.issue("opus", 2, "main").unwrap();
            let rh = BoardWireRequest::Read { after: 0 }.encode_header_line().unwrap();
            let rdisp = wal.handle_wire_frame("opus", &rh, b"").unwrap();
            let gh = BoardWireRequest::Get { i: 1 }.encode_header_line().unwrap();
            let gdisp = wal.handle_wire_frame("opus", &gh, b"").unwrap();
            for (m, t) in [("neon", 1), ("astra", 1), ("opus", 2)] {
                wal.finish(
                    m,
                    t,
                    vec![AgentExitObs {
                        agent: "main".into(),
                        status: AgentExitStatus::Ok,
                        evidence: None,
                    }],
                )
                .unwrap();
            }
            // Drain astra's wake turn before normal close.
            if wal.ready_members().contains(&"astra".to_owned()) {
                wal.grant_member("astra").unwrap();
                wal.issue("astra", 2, "main").unwrap();
                wal.finish(
                    "astra",
                    2,
                    vec![AgentExitObs {
                        agent: "main".into(),
                        status: AgentExitStatus::Ok,
                        evidence: None,
                    }],
                )
                .unwrap();
            }
            wal.close(CloseReason::Normal).unwrap();
            (
                rdisp.reply_header,
                gdisp.reply_header,
                gdisp.reply_body,
                wal.store().bytes.clone(),
                wal.objects().clone(),
                hidden_positions,
                vis_positions,
            )
        };

        // 1. Hidden-only traffic MUST NOT wake opus!
        let _ = mk_board(3, false);

        // 2. Varying hidden traffic (0 vs 3 hidden posts BEFORE visible posts) produces
        //    byte-for-byte identical read/get replies for opus!
        let (r0, g0, b0, _, _, _, _) = mk_board(0, true);
        let (r3, g3, b3, wal3, objs3, hidden_pos3, vis_pos3) = mk_board(3, true);
        assert_eq!(r0, r3, "projection_leak: hidden traffic altered opus read bytes");
        assert_eq!(g0, g3, "projection_leak: hidden traffic altered opus get header");
        assert_eq!(b0, b3, "projection_leak: hidden traffic altered opus get body");
        assert_eq!(b0, b"vis-one");

        // 3. Subtractive replay holes: keeping ONLY vis_pos3[1] renumbers it cleanly to dense i=1;
        //    attempting to keep a hidden post MUST be rejected!
        assert!(build_replay_config(&wal3, &objs3, "opus", 1, None, Some(&[hidden_pos3[0]])).is_err());
        let (rc_hole, hole_blobs) =
            build_replay_config(&wal3, &objs3, "opus", 1, None, Some(&[vis_pos3[1]])).unwrap();
        assert_eq!(rc_hole.source_pubs.len(), 1);
        assert_eq!(hole_blobs, vec![b"vis-two".to_vec()]);
    }

    /// Focused unit-level killer covering all Phase-1 Verus & reducer mutant failure reasons.
    #[test]
    fn board_mutant_guard_invariants() {
        let allowed_hash = (0xABCD_u128, 0x1234_u128);
        let denied_hash = (0xDEAD_u128, 0xBEEF_u128);
        let channels = vec![
            ChannelSpec {
                from: 0,
                to_mask: 0b010, // ONLY member 1 (not member 2!)
                wake_mask: 0b010,
                has_allowlist: false,
                allow_start: 0,
                allow_len: 0,
            },
            ChannelSpec {
                from: 0,
                to_mask: 0b010,
                wake_mask: 0, // passive!
                has_allowlist: false,
                allow_start: 0,
                allow_len: 0,
            },
            ChannelSpec {
                from: 0,
                to_mask: 0b010,
                wake_mask: 0b010,
                has_allowlist: true,
                allow_start: 0,
                allow_len: 1,
            },
        ];
        let members = vec![
            MemberSpec { max_requests: 2, agents_start: 0, agents_len: 1 },
            MemberSpec { max_requests: 2, agents_start: 1, agents_len: 1 },
            MemberSpec { max_requests: 2, agents_start: 2, agents_len: 1 },
        ];
        let mut b = BoardCore::new(
            7,
            BoardMode::KvmLive,
            channels,
            members,
            vec![2, 2, 2],
            vec![allowed_hash],
            MAX_FRESH_POSTS_PER_MEMBER,
            MAX_CALLS_PER_MEMBER,
            MAX_BODY_BYTES,
        )
        .unwrap();
        assert!(b.grant_opening_batch(7));
        assert!(b.issue(7, 0, 1, 0));
        assert!(!b.issue(7, 0, 1, 0), "duplicate_issue: second issue of same agent accepted");
        assert!(b.issue(7, 1, 1, 0));
        assert!(b.issue(7, 2, 1, 0));

        // B1 / B2: wrong_origin (wrong attempt and non-owner channel)
        assert!(b.call_post(999, 0, 1, 0, 1, (1, 1), 4).is_none(), "wrong_origin: bad attempt accepted");
        assert_eq!(
            b.call_post(7, 1, 1, 0, 1, (1, 1), 4),
            Some(PostResult::Err(BoardError::PostDenied)),
            "wrong_origin: non-owner posted to channel 0"
        );

        // B15: allowlist_bypass
        assert_eq!(
            b.call_post(7, 0, 1, 2, 50, denied_hash, 4),
            Some(PostResult::Err(BoardError::PostDenied)),
            "allowlist_bypass: non-allowlisted body hash accepted"
        );

        // B20: stale_turn (wrong turn number in active KvmLive session)
        assert_eq!(
            b.call_post(7, 0, 99, 0, 51, (5, 5), 4),
            Some(PostResult::Err(BoardError::Unavailable)),
            "stale_turn: mismatched turn accepted"
        );

        // B5: passive channel must NOT wake member 1!
        assert!(matches!(
            b.call_post(7, 0, 1, 1, 10, (10, 10), 4),
            Some(PostResult::Fresh { .. })
        ));
        let mut b_passive = b.clone();
        assert!(b_passive.finish(7, 1, 1, true));
        assert!(!b_passive.is_member_ready(1), "hidden_wake: passive channel woke member 1");

        // B16: authority_widened (member 2 was NOT in to_mask of channel 1!)
        assert_eq!(
            b.visible_count(2, u64::MAX),
            0,
            "authority_widened: unaddressed member 2 saw channel 1 publication"
        );

        // B3, B10, B19, B26: dedup + exact retry never conflicts + mismatched key returns Conflict
        // + consumes 1 call credit!
        let calls_before = b.member_state(0).calls_used;
        let r_dup = b.call_post(7, 0, 1, 1, 10, (10, 10), 4).unwrap();
        assert!(
            matches!(r_dup, PostResult::Retry { .. }),
            "duplicate_publication / false_conflict: exact retry returned {r_dup:?}"
        );
        assert_eq!(b.pub_len(), 1, "duplicate_publication: pub_len grew on retry");
        assert_eq!(
            b.member_state(0).calls_used,
            calls_before + 1,
            "credit_created: retry failed to debit calls_used"
        );
        let r_conf = b.call_post(7, 0, 1, 1, 10, (10, 99), 4).unwrap();
        assert_eq!(
            r_conf,
            PostResult::Err(BoardError::Conflict),
            "conflict_code: mismatched key retry returned {r_conf:?} instead of Conflict"
        );

        // B6: get outside pinned grant G=0 must be rejected even though P=1!
        assert_eq!(
            b.call_get(7, 1, 1),
            Some(GetResult::Err(BoardError::Invalid)),
            "future_delivery: get fetched publication outside pinned grant"
        );

        // B4 & B17: finish(Ok) must advance F to G=0, NOT P=2, AND waking post must wake member 1!
        assert!(matches!(
            b.call_post(7, 0, 1, 0, 11, (11, 11), 4),
            Some(PostResult::Fresh { .. })
        ));
        let mut b_ok = b.clone();
        assert!(b_ok.finish(7, 1, 1, true));
        assert_eq!(b_ok.member_state(1).finished_p, 0, "skipped_cut: finish(Ok) moved F to P instead of G");
        assert!(b_ok.is_member_ready(1), "skipped_cut / missing_wake: late wake-eligible post did not wake member 1");

        // B18: incomplete_view (read must return ALL 2 visible entries on turn 2, never empty!)
        let mut b_read = b_ok.clone();
        let t2 = b_read.grant_member(7, 1).unwrap();
        assert!(b_read.issue(7, 1, t2, 0));
        match b_read.call_read(7, 1, 0) {
            Some(ReadResult::Ok { entries, visible_total, .. }) => {
                assert_eq!(visible_total, 2);
                assert_eq!(entries.len(), 2, "incomplete_view: read dropped visible entries");
            }
            other => panic!("incomplete_view: unexpected read result {other:?}"),
        }

        // B7: finish(Fail) must retire without advancing F!
        let mut b_fail = b_ok.clone();
        let t2 = b_fail.grant_member(7, 1).unwrap();
        assert!(b_fail.issue(7, 1, t2, 0));
        assert_eq!(b_fail.member_state(1).granted_p, 2);
        assert!(b_fail.finish(7, 1, t2, false));
        assert_eq!(b_fail.member_state(1).finished_p, 0, "skipped_cut: failed finish advanced F");

        // B9: post after Close must be rejected!
        assert!(b_fail.finish(7, 0, 1, true));
        assert!(b_fail.finish(7, 2, 1, true));
        assert!(b_fail.close(7, CloseReason::Failure));
        assert!(
            b_fail.call_post(7, 0, 1, 0, 99, (9, 9), 1).is_none(),
            "post_after_close: call accepted after Close"
        );
        assert_eq!(b_fail.call_read(7, 0, 0), None, "post_after_close");

        // B21: post_reserve (writer at 1 call, 1 post left refuses read WITHOUT burning final call;
        // pure non-writer uses ALL calls on read/get!)
        let res_channels = vec![ChannelSpec {
            from: 0,
            to_mask: 0b10,
            wake_mask: 0b10,
            has_allowlist: false,
            allow_start: 0,
            allow_len: 0,
        }];
        let res_members = vec![
            MemberSpec { max_requests: 0, agents_start: 0, agents_len: 0 },
            MemberSpec { max_requests: 0, agents_start: 0, agents_len: 0 },
        ];
        let mut br = BoardCore::new(1, BoardMode::LocalCooperative, res_channels, res_members, vec![], vec![], 1, 2, 64).unwrap();
        assert!(matches!(br.call_read(1, 0, 0), Some(ReadResult::Ok { .. })));
        assert_eq!(
            br.call_read(1, 0, 0),
            None,
            "post_reserve: writer read admitted when calls_left <= post_reserve"
        );
        assert_eq!(br.member_state(0).calls_used, 1, "post_reserve: refused read debited final call");
        assert!(matches!(
            br.call_post(1, 0, 0, 0, 1, (1, 2), 4),
            Some(PostResult::Fresh { .. })
        ));
        assert!(matches!(br.call_read(1, 1, 0), Some(ReadResult::Ok { .. })));
        assert!(matches!(br.call_get(1, 1, 1), Some(GetResult::Found { .. })));
    }
}

// ============================================================================
// Phase 2 KvmLive Board Lifecycle DST (PlanCore + NodeKind::Board + BoardWal)
// ============================================================================

mod board_lifecycle_sim {
    use super::{lowest_failing_index, splitmix64, SimWalStore, SplitMix64Rng};
    use crate::{
        board::{test_helpers::MemObjectStore, verify_board_wal, BoardStatus, BoardWal},
        engine::{
            read_slice_at, verify_wal_bytes, BoardPlanSpec, CostModel, Engine, EngineConfig,
            ExitManifestDigest, HostAdapter, HostSnapshot, Launch, Launched, LiveUnit, NodeKind,
            PlanIndex, PlanWal, TerminalFailure, VecMetricsSink, WalStore,
        },
    };
    use lab_primitives::{
        board::{
            AgentExitObs, AgentExitStatus, BoardBindings, BoardErrorCode, BoardWireRequest,
            CallResultRecord, TrustDomain,
        },
        hash::{encode_hex, sha256, sha256_length_prefixed},
        schema::{computer_id, vm_memory_budget_mb},
    };
    use rules::{
        board::{has_bit, CloseReason},
        NodeState, PoolCounts,
    };
    use serde_json::{json, Value};
    use std::{
        cell::RefCell,
        collections::{BTreeMap, BTreeSet},
        env, io,
        rc::Rc,
    };

    const LAUNCH_CUT_OFF: &str = "launch_cut_off";

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    enum CrashWindow {
        W1MidStartBatch,
        W2aPostBindPreOpenAllActive,
        W2bPostBindPreOpenPartialActive,
        W3PostGrantPreIssue,
        W4aPostIssueNoPrompt,
        W4bPostIssuePromptNoExit,
        W5PostExitPreFinish,
        W6UnexpectedIdleVmDeath,
        W7PostClosePrePublish,
        CancelMidBoard,
        TightRamWouldBlock,
        LatePostWake,
    }

    #[derive(Clone, Default)]
    struct BoardMemWalStore {
        bytes: Vec<u8>,
        synced: Vec<u8>,
        poisoned: bool,
    }

    impl BoardMemWalStore {
        fn inject_torn_tail(&mut self, tail: &[u8]) {
            assert!(!tail.contains(&b'\n'));
            self.bytes.extend_from_slice(tail);
        }
    }

    impl WalStore for BoardMemWalStore {
        fn read_all(&self) -> io::Result<Vec<u8>> {
            Ok(self.bytes.clone())
        }
        fn byte_len(&self) -> io::Result<u64> {
            Ok(self.bytes.len() as u64)
        }
        fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
            read_slice_at(&self.bytes, offset, buf)
        }
        fn sync_only(&mut self) -> io::Result<()> {
            if self.poisoned {
                return Err(io::Error::other("board WAL poisoned"));
            }
            self.synced = self.bytes.clone();
            Ok(())
        }
        fn truncate_and_sync(&mut self, len: u64) -> io::Result<()> {
            if self.poisoned {
                return Err(io::Error::other("board WAL poisoned"));
            }
            self.bytes.truncate(len as usize);
            self.synced = self.bytes.clone();
            Ok(())
        }
        fn append_and_sync(&mut self, bytes: &[u8]) -> io::Result<()> {
            if self.poisoned {
                return Err(io::Error::other("board WAL poisoned"));
            }
            self.bytes.extend_from_slice(bytes);
            self.synced = self.bytes.clone();
            Ok(())
        }
        fn free_bytes(&self) -> io::Result<u64> {
            Ok(u64::MAX)
        }
        fn is_poisoned(&self) -> bool {
            self.poisoned
        }
    }

    #[derive(Clone, Debug, Default)]
    struct SimAgentDisk {
        prompts_written: BTreeSet<u64>,
        running_turn: Option<u64>,
        exits: BTreeMap<u64, AgentExitStatus>,
        /// Exact ground-truth count of `systemd-run` invocations for each turn (MUST NEVER > 1!).
        ask_launches: BTreeMap<u64, u32>,
    }

    #[derive(Clone, Debug)]
    struct SimRun {
        run_name: String,
        cid: String,
        ram_mb: u64,
        board_group: Option<String>,
        active: bool,
        board_port_active: bool,
        share_active: bool,
        owner: Option<(String, usize, u64)>,
        sealed_hash: Option<String>,
        solo_done: bool,
        solo_failed: bool,
        agents: BTreeMap<String, SimAgentDisk>,
    }

    #[derive(Clone)]
    struct SimBoardDisk {
        opened: bool,
        group: [u8; 32],
        wal_store: BoardMemWalStore,
        objects: MemObjectStore,
    }

    #[derive(Clone, Debug)]
    struct LatePostObligation {
        recipient: String,
        pub_seq: u64,
        sent_during_turn: u64,
        observed_in_later_turn: bool,
    }

    #[derive(Clone)]
    struct SimBoardMachine {
        lab_slice_max_mb: u64,
        next_run_num: u64,
        next_post_key: u64,
        runs: BTreeMap<String, SimRun>,
        cid_to_run: BTreeMap<String, String>,
        boards: BTreeMap<String, SimBoardDisk>,
        peak_active_ram_mb: u64,
        vm_boots_for_board: BTreeMap<String, u32>,
        late_posts: BTreeMap<String, Vec<LatePostObligation>>,
        windows_hit: BTreeSet<CrashWindow>,
    }

    impl SimBoardMachine {
        fn new(lab_slice_max_mb: u64) -> Self {
            Self {
                lab_slice_max_mb,
                next_run_num: 0,
                next_post_key: 1,
                runs: BTreeMap::new(),
                cid_to_run: BTreeMap::new(),
                boards: BTreeMap::new(),
                peak_active_ram_mb: 0,
                vm_boots_for_board: BTreeMap::new(),
                late_posts: BTreeMap::new(),
                windows_hit: BTreeSet::new(),
            }
        }

        fn active_ram_mb(&self) -> u64 {
            self.runs
                .values()
                .filter(|r| r.active)
                .map(|r| r.ram_mb)
                .sum()
        }

        fn ensure_run(
            &mut self,
            cid: &str,
            def: &Value,
            board_group: Option<&str>,
        ) -> String {
            if let Some(existing) = self.cid_to_run.get(cid) {
                return existing.clone();
            }
            self.next_run_num += 1;
            let run_name = format!("r{:04}", self.next_run_num);
            let ram_mb = vm_memory_budget_mb(def);
            let mut agents = BTreeMap::new();
            if let Some(obj) = def["agents"].as_object() {
                for name in obj.keys() {
                    agents.insert(name.clone(), SimAgentDisk::default());
                }
            }
            self.runs.insert(
                run_name.clone(),
                SimRun {
                    run_name: run_name.clone(),
                    cid: cid.to_owned(),
                    ram_mb,
                    board_group: board_group.map(str::to_owned),
                    active: false,
                    board_port_active: false,
                    share_active: false,
                    owner: None,
                    sealed_hash: None,
                    solo_done: false,
                    solo_failed: false,
                    agents,
                },
            );
            self.cid_to_run.insert(cid.to_owned(), run_name.clone());
            run_name
        }

        fn stop_run(&mut self, run_name: &str) {
            if let Some(r) = self.runs.get_mut(run_name) {
                r.active = false;
                r.board_port_active = false;
                r.share_active = false;
                for ag in r.agents.values_mut() {
                    // Stopping a VM kills any running agent unit WITHOUT writing `.exit`!
                    ag.running_turn = None;
                }
            }
        }

        fn seal_run(&mut self, run_name: &str) -> String {
            let r = self.runs.get_mut(run_name).expect("missing run to seal");
            assert!(!r.active, "cannot seal active run {run_name}");
            assert!(!r.board_port_active, "board-port@ must be off before sealing {run_name}");
            let h = r.sealed_hash.clone().unwrap_or_else(|| {
                let mut payload = format!("{}:{}:", r.run_name, r.cid);
                for (ag, st) in &r.agents {
                    payload.push_str(&format!("{ag}:{:?};", st.exits));
                }
                let digest = encode_hex(&sha256(payload.as_bytes()));
                r.sealed_hash = Some(digest.clone());
                digest
            });
            h
        }

        fn combined_board_hash(&mut self, bs: &BoardPlanSpec, board_root: &[u8; 32]) -> String {
            let mut seals = Vec::with_capacity(bs.members.len());
            for cid in bs.members.values() {
                let run_name = self.cid_to_run[cid].clone();
                let seal = self.seal_run(&run_name);
                seals.push(seal);
            }
            let mut parts: Vec<&[u8]> = Vec::with_capacity(1 + seals.len());
            parts.push(board_root.as_slice());
            for s in &seals {
                parts.push(s.as_bytes());
            }
            encode_hex(&sha256_length_prefixed(&parts))
        }

        fn open_board_wal(
            &mut self,
            group16: &str,
            expected_attempt: u64,
            expected_group: &[u8; 32],
        ) -> io::Result<BoardWal<BoardMemWalStore, MemObjectStore>> {
            let disk = self
                .boards
                .get(group16)
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "board not opened"))?;
            let wal = BoardWal::open_with_stores(
                disk.wal_store.clone(),
                disk.objects.clone(),
                None,
            )?;
            if wal.core().attempt() != expected_attempt || wal.bindings().group != Some(*expected_group)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "board attempt/group gate mismatch",
                ));
            }
            // Persist any torn-tail truncation performed by `open_with_stores`.
            let disk_mut = self.boards.get_mut(group16).unwrap();
            disk_mut.wal_store = wal.store().clone();
            disk_mut.objects = wal.objects().clone();
            Ok(wal)
        }

        fn save_board_wal(
            &mut self,
            group16: &str,
            wal: &BoardWal<BoardMemWalStore, MemObjectStore>,
        ) {
            let disk = self.boards.get_mut(group16).expect("missing board disk");
            disk.wal_store = wal.store().clone();
            disk.objects = wal.objects().clone();
        }

        fn assert_global_safety(&self, ctx: &str) {
            let cur_ram = self.active_ram_mb();
            assert!(
                cur_ram <= self.lab_slice_max_mb,
                "{ctx}: lab.slice RAM exceeded: active={cur_ram} > max={}",
                self.lab_slice_max_mb
            );
            assert!(
                self.peak_active_ram_mb <= self.lab_slice_max_mb,
                "{ctx}: peak RAM exceeded lab.slice"
            );
            for (run_name, run) in &self.runs {
                if run.board_group.is_none() {
                    assert!(
                        !run.board_port_active,
                        "{ctx}: solo run {run_name} exposed board-port@ (vsock:4)!"
                    );
                }
                if !run.active {
                    assert!(
                        !run.board_port_active,
                        "{ctx}: stopped run {run_name} retained board-port@!"
                    );
                }
                for (ag_name, ag) in &run.agents {
                    for (&turn, &cnt) in &ag.ask_launches {
                        assert!(
                            cnt <= 1,
                            "{ctx}: DUPLICATE ASK on {run_name}/{ag_name}/turn={turn} (count={cnt})"
                        );
                    }
                }
            }
        }

        fn assert_no_live_vms(&self, ctx: &str) {
            for (run_name, run) in &self.runs {
                assert!(
                    !run.active && !run.board_port_active && !run.share_active,
                    "{ctx}: leaked live VM or unit for {run_name}: active={} port={} share={}",
                    run.active,
                    run.board_port_active,
                    run.share_active
                );
                for (ag_name, ag) in &run.agents {
                    assert!(
                        ag.running_turn.is_none(),
                        "{ctx}: leaked running agent {run_name}/{ag_name}"
                    );
                }
            }
        }
    }

    #[derive(Clone, Debug)]
    struct PendingLaunch {
        plan_id: String,
        node: usize,
        attempt: u64,
        /// For board nodes: how many of the M members have started so far (0..=M).
        started_members: usize,
        /// If `Some(k)`, stall after starting `k` members to let a Window 1 crash strike!
        stall_mid_batch_at: Option<usize>,
    }

    struct SimBoardHost {
        plan: PlanIndex,
        machine: Rc<RefCell<SimBoardMachine>>,
        /// Active attempts known from `PlanWal::inspect_existing_locked` on startup: `node -> (attempt, epoch, was_bound)`.
        known_attempts: BTreeMap<usize, (u64, u64, bool)>,
        last_terminal_failures: BTreeMap<(usize, u64), TerminalFailure>,
        pending: Vec<PendingLaunch>,
        ended: Vec<Launched>,
        /// Next board launch stalls mid-`start_runs_batch` at `k` VMs (for Window 1 crash injection).
        inject_w1_stall_at: Option<usize>,
    }

    impl SimBoardHost {
        fn new(
            plan: PlanIndex,
            machine: Rc<RefCell<SimBoardMachine>>,
            known_attempts: BTreeMap<usize, (u64, u64, bool)>,
        ) -> Self {
            Self {
                plan,
                machine,
                known_attempts,
                last_terminal_failures: BTreeMap::new(),
                pending: Vec::new(),
                ended: Vec::new(),
                inject_w1_stall_at: None,
            }
        }

        /// Advances pending launches; stops early on a board launch if `stall_mid_batch_at` is set
        /// (returning `true` if a launch is intentionally stalled mid-batch for Window 1 crash).
        fn drive_launches(&mut self) -> bool {
            let mut stalled_mid_batch = false;
            let mut still_pending = Vec::new();
            for mut p in std::mem::take(&mut self.pending) {
                match &self.plan.node_kinds[p.node] {
                    NodeKind::Computer => {
                        let cid = self.plan.computer_ids[p.node].clone();
                        let def = self.plan.definitions[p.node].clone();
                        let mut m = self.machine.borrow_mut();
                        let run_name = m.ensure_run(&cid, &def, None);
                        let run = &m.runs[&run_name];
                        if run.solo_done && !run.active && run.sealed_hash.is_some() {
                            self.ended.push(Launched {
                                node: p.node,
                                attempt: p.attempt,
                                run: Ok(run_name),
                            });
                            continue;
                        }
                        let ram_mb = run.ram_mb;
                        if m.active_ram_mb() + ram_mb > m.lab_slice_max_mb {
                            m.windows_hit.insert(CrashWindow::TightRamWouldBlock);
                            self.ended.push(Launched {
                                node: p.node,
                                attempt: p.attempt,
                                run: Err(io::Error::new(io::ErrorKind::WouldBlock, "no room")),
                            });
                            continue;
                        }
                        let r = m.runs.get_mut(&run_name).unwrap();
                        r.active = true;
                        r.share_active = true;
                        r.owner = Some((p.plan_id.clone(), p.node, p.attempt));
                        if let Some(ag) = r.agents.values_mut().next() {
                            if !ag.prompts_written.contains(&1) {
                                ag.prompts_written.insert(1);
                                ag.running_turn = Some(1);
                                *ag.ask_launches.entry(1).or_insert(0) += 1;
                            }
                        }
                        let active_ram = m.active_ram_mb();
                        m.peak_active_ram_mb = m.peak_active_ram_mb.max(active_ram);
                        self.ended.push(Launched {
                            node: p.node,
                            attempt: p.attempt,
                            run: Ok(run_name),
                        });
                    }
                    NodeKind::Board(bs) => {
                        let mut m = self.machine.borrow_mut();
                        // Idempotent reuse check: already Closed(Normal) with matching group + sealed runs!
                        let can_reuse = m.boards.get(&bs.group16).is_some_and(|bd| {
                            bd.opened
                                && bd.group == bs.group
                                && verify_board_wal(&bd.wal_store.bytes, &bd.objects)
                                    .is_ok_and(|s| {
                                        s.ok
                                            && s.status == BoardStatus::Closed
                                            && s.close_reason == Some(CloseReason::Normal)
                                    })
                                && bs.members.values().all(|cid| {
                                    m.cid_to_run
                                        .get(cid)
                                        .and_then(|rn| m.runs.get(rn))
                                        .is_some_and(|r| !r.active && r.sealed_hash.is_some())
                                })
                        });
                        if can_reuse {
                            self.ended.push(Launched {
                                node: p.node,
                                attempt: p.attempt,
                                run: Ok(bs.group16.clone()),
                            });
                            continue;
                        }

                        // Ensure all member runs exist.
                        let member_runs: Vec<(String, String, u64)> = bs
                            .members
                            .iter()
                            .map(|(m_name, cid)| {
                                let def = &bs.member_definitions[m_name];
                                let rn = m.ensure_run(cid, def, Some(&bs.group16));
                                let ram = m.runs[&rn].ram_mb;
                                (m_name.clone(), rn, ram)
                            })
                            .collect();

                        // Atomic aggregate `lab.slice` RAM check on first member start!
                        if p.started_members == 0 {
                            let needed: u64 = member_runs
                                .iter()
                                .filter(|(_, rn, _)| !m.runs[rn].active)
                                .map(|(_, _, ram)| *ram)
                                .sum();
                            if m.active_ram_mb() + needed > m.lab_slice_max_mb {
                                m.windows_hit.insert(CrashWindow::TightRamWouldBlock);
                                self.ended.push(Launched {
                                    node: p.node,
                                    attempt: p.attempt,
                                    run: Err(io::Error::new(
                                        io::ErrorKind::WouldBlock,
                                        "no room for board batch",
                                    )),
                                });
                                continue;
                            }
                        }

                        let target_stop = p
                            .stall_mid_batch_at
                            .map(|k| k.min(member_runs.len().saturating_sub(1)).max(1))
                            .unwrap_or(member_runs.len());

                        while p.started_members < target_stop {
                            let (_, rn, _) = &member_runs[p.started_members];
                            let r = m.runs.get_mut(rn).unwrap();
                            r.active = true;
                            r.board_port_active = true;
                            r.share_active = true;
                            r.owner = Some((p.plan_id.clone(), p.node, p.attempt));
                            p.started_members += 1;
                            let active_ram = m.active_ram_mb();
                            m.peak_active_ram_mb = m.peak_active_ram_mb.max(active_ram);
                            *m.vm_boots_for_board.entry(bs.group16.clone()).or_insert(0) += 1;
                        }

                        if p.started_members < member_runs.len() {
                            // Intentionally stalled mid-`start_runs_batch` for Window 1 crash!
                            stalled_mid_batch = true;
                            still_pending.push(p);
                        } else {
                            self.ended.push(Launched {
                                node: p.node,
                                attempt: p.attempt,
                                run: Ok(bs.group16.clone()),
                            });
                        }
                    }
                }
            }
            self.pending = still_pending;
            stalled_mid_batch
        }
    }

    impl HostAdapter for SimBoardHost {
        fn probe_state(&mut self, plan_id: &str) -> io::Result<HostSnapshot> {
            let mut snap = HostSnapshot::default();
            self.last_terminal_failures.clear();
            let mut m = self.machine.borrow_mut();

            for node in 0..self.plan.node_kinds.len() {
                let Some(&(attempt, worker_epoch, was_bound)) = self.known_attempts.get(&node)
                else {
                    continue;
                };
                match &self.plan.node_kinds[node] {
                    NodeKind::Computer => {
                        let cid = &self.plan.computer_ids[node];
                        let Some(run_name) = m.cid_to_run.get(cid).cloned() else {
                            continue;
                        };
                        let run = &m.runs[&run_name];
                        if run.active {
                            if run.owner.as_ref().is_some_and(|o| o.0 == plan_id) {
                                snap.live_units.push(LiveUnit {
                                    node,
                                    attempt,
                                    worker_epoch,
                                    run_name,
                                });
                            } else {
                                snap.taken.insert((node, attempt));
                            }
                            continue;
                        }
                        if run.solo_done {
                            let hash = m.seal_run(&run_name);
                            snap.completed_artifacts.insert(
                                (node, attempt),
                                ExitManifestDigest {
                                    cost_micros: 100,
                                    artifact_hash: hash,
                                },
                            );
                        } else if run.solo_failed {
                            self.last_terminal_failures.insert(
                                (node, attempt),
                                TerminalFailure {
                                    reason: "solo_failed".into(),
                                    cost_micros: 100,
                                },
                            );
                        }
                    }
                    NodeKind::Board(bs) => {
                        let group16 = &bs.group16;
                        // Check if board.wal has already been opened for this group.
                        if let Some(bd) = m.boards.get(group16).cloned() {
                            if bd.opened && bd.group == bs.group {
                                // Check whether closed (Normal / Failure / Cancelled) vs LiveOpen / TornTail.
                                if let Ok(sum) = verify_board_wal(&bd.wal_store.bytes, &bd.objects) {
                                    if sum.status == BoardStatus::Closed {
                                        let all_off = bs.members.values().all(|cid| {
                                            m.cid_to_run
                                                .get(cid)
                                                .and_then(|rn| m.runs.get(rn))
                                                .is_none_or(|r| !r.active)
                                        });
                                        if sum.close_reason == Some(CloseReason::Normal) && all_off {
                                            // Window 7 / idempotent reuse: publish verified root without rebooting!
                                            let root = sum.root.expect("closed board must have root");
                                            let hash = m.combined_board_hash(bs, &root);
                                            snap.completed_artifacts.insert(
                                                (node, attempt),
                                                ExitManifestDigest {
                                                    cost_micros: 500,
                                                    artifact_hash: hash,
                                                },
                                            );
                                            continue;
                                        }
                                        if matches!(
                                            sum.close_reason,
                                            Some(CloseReason::Failure | CloseReason::Cancelled)
                                        ) && sum.attempt == attempt
                                            && all_off
                                        {
                                            let reason = match sum.close_reason {
                                                Some(CloseReason::Cancelled) => "board_cancelled",
                                                _ => "board_failed",
                                            };
                                            self.last_terminal_failures.insert(
                                                (node, attempt),
                                                TerminalFailure {
                                                    reason: reason.into(),
                                                    cost_micros: 500,
                                                },
                                            );
                                            continue;
                                        }
                                    }
                                    if sum.attempt == attempt
                                        && matches!(
                                            sum.status,
                                            BoardStatus::LiveOpen | BoardStatus::TornTail
                                        )
                                    {
                                        snap.live_units.push(LiveUnit {
                                            node,
                                            attempt,
                                            worker_epoch,
                                            run_name: group16.clone(),
                                        });
                                        continue;
                                    }
                                }
                            }
                        }

                        // Pre-Open state (`!board.opened`): inspect how many member VMs are active for this attempt.
                        let active_owned = bs
                            .members
                            .values()
                            .filter(|cid| {
                                m.cid_to_run
                                    .get(*cid)
                                    .and_then(|rn| m.runs.get(rn))
                                    .is_some_and(|r| {
                                        r.active
                                            && r.owner.as_ref().is_some_and(|o| {
                                                o.0 == plan_id && o.1 == node && o.2 == attempt
                                            })
                                    })
                            })
                            .count();
                        if active_owned == bs.members.len() || was_bound {
                            // Either all M VMs are live (Window 2a live adopt) OR BindRun already
                            // committed pre-Open with partial/0 VMs (Window 2b: let `poll_board`
                            // stop leftovers and emit `LAUNCH_CUT_OFF` with 0 retries burned!).
                            snap.live_units.push(LiveUnit {
                                node,
                                attempt,
                                worker_epoch,
                                run_name: group16.clone(),
                            });
                        }
                        // Else: `!was_bound && active_owned < M` (Window 1 mid-start_runs_batch crash!):
                        // Omit `LiveUnit` so `Engine::reconcile_on_startup` stops partial VMs via
                        // `stop_attempt` and reaps cleanly with `LAUNCH_CUT_OFF` (0 retries burned!).
                    }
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
            self.known_attempts
                .insert(launch.node, (launch.attempt, launch.worker_epoch, false));
            let stall = if matches!(self.plan.node_kinds[launch.node], NodeKind::Board(_)) {
                self.inject_w1_stall_at.take()
            } else {
                None
            };
            self.pending.push(PendingLaunch {
                plan_id: launch.plan_id.to_owned(),
                node: launch.node,
                attempt: launch.attempt,
                started_members: 0,
                stall_mid_batch_at: stall,
            });
            // Drive immediately unless intentionally stalled mid-batch.
            let _ = self.drive_launches();
        }

        fn take_launched(&mut self) -> Vec<Launched> {
            std::mem::take(&mut self.ended)
        }

        fn stop_attempt(&mut self, plan_id: &str, node: usize, _attempt: u64) -> io::Result<()> {
            let mut m = self.machine.borrow_mut();
            let to_stop: Vec<String> = m
                .runs
                .iter()
                .filter(|(_, r)| {
                    r.owner
                        .as_ref()
                        .is_some_and(|o| o.0 == plan_id && o.1 == node)
                })
                .map(|(rn, _)| rn.clone())
                .collect();
            for rn in to_stop {
                m.stop_run(&rn);
            }
            Ok(())
        }
    }

    type BoardEngine = Engine<SimWalStore, SimBoardHost, VecMetricsSink>;

    #[derive(Clone, Debug, Default)]
    struct FaultSchedule {
        /// Faults still armed for this simulation run (disarmed once fired so liveness holds!).
        crash_w1_mid_batch: bool,
        crash_w2a_post_bind_pre_open_all: bool,
        crash_w2b_post_bind_pre_open_partial: bool,
        crash_w3_post_grant_pre_issue: bool,
        crash_w4a_post_issue_no_prompt: bool,
        crash_w4b_post_issue_prompt_no_exit: bool,
        crash_w5_post_exit_pre_finish: bool,
        inject_w6_idle_vm_death: bool,
        crash_w7_post_close_pre_publish: bool,
        inject_cancel_mid_board: bool,
        inject_torn_wal_on_crash: bool,
        expect_permanent_failure: bool,
    }

    struct SimCoordinator {
        plan: PlanIndex,
        cfg: EngineConfig,
        machine: Rc<RefCell<SimBoardMachine>>,
        engine: BoardEngine,
        now_ms: u64,
        crashes: u32,
        faults: FaultSchedule,
        rng: SplitMix64Rng,
        cancelled: bool,
    }

    impl SimCoordinator {
        fn new(
            plan: PlanIndex,
            cfg: EngineConfig,
            machine: Rc<RefCell<SimBoardMachine>>,
            faults: FaultSchedule,
            rng: SplitMix64Rng,
        ) -> Self {
            let store = SimWalStore::new(10 << 30);
            let host = SimBoardHost::new(plan.clone(), Rc::clone(&machine), BTreeMap::new());
            let engine = Engine::open(
                plan.clone(),
                store,
                host,
                VecMetricsSink::default(),
                cfg.clone(),
                0,
            )
            .unwrap();
            Self {
                plan,
                cfg,
                machine,
                engine,
                now_ms: 100,
                crashes: 0,
                faults,
                rng,
                cancelled: false,
            }
        }

        fn verify_wal_equivalence(&self, ctx: &str) {
            // 1. PlanWal offline replay equivalence with live Engine::core().
            let raw_plan_wal = &self.engine.wal().store().bytes;
            let ps = verify_wal_bytes(raw_plan_wal, &self.plan)
                .unwrap_or_else(|e| panic!("{ctx}: verify_wal_bytes failed: {e}"));
            assert_eq!(ps.events, self.engine.wal().seq(), "{ctx}: PlanWal seq drift");
            assert_eq!(
                ps.next_attempt,
                self.engine.core().next_attempt(),
                "{ctx}: PlanCore next_attempt drift"
            );
            assert_eq!(
                ps.budget_spent,
                self.engine.core().budget_spent(),
                "{ctx}: PlanCore budget_spent drift"
            );
            let (mut pub_n, mut act_n, mut fail_n, mut pend_n) = (0, 0, 0, 0);
            for i in 0..self.engine.core().len() {
                match self.engine.core().state(i) {
                    NodeState::Published { .. } => pub_n += 1,
                    NodeState::Active { .. } => act_n += 1,
                    NodeState::Failed { .. } => fail_n += 1,
                    NodeState::Pending => pend_n += 1,
                }
            }
            assert_eq!(
                (ps.published, ps.active, ps.failed, ps.pending),
                (pub_n, act_n, fail_n, pend_n),
                "{ctx}: PlanWal replay node-state count drift"
            );

            // 2. Every opened board's `board.wal` offline replay equivalence + global VM safety.
            let m = self.machine.borrow();
            m.assert_global_safety(ctx);
            for (g16, bd) in &m.boards {
                if bd.opened {
                    let sum = verify_board_wal(&bd.wal_store.bytes, &bd.objects)
                        .unwrap_or_else(|e| panic!("{ctx}: verify_board_wal({g16}) failed: {e}"));
                    assert!(
                        sum.ok || sum.status == BoardStatus::TornTail,
                        "{ctx}: board {g16} verify failed: {sum:?}"
                    );
                }
            }
        }

        /// Simulates coordinator `SIGKILL` + optional torn WAL tail + full restart & recovery.
        fn crash_and_restart(&mut self, reason: &str, corrupt_unclosed_board_tail: bool) {
            self.crashes += 1;
            let mut plan_wal_bytes = self.engine.wal().store().bytes.clone();
            if self.faults.inject_torn_wal_on_crash {
                plan_wal_bytes.extend_from_slice(b"{\"seq\":999999,\"ev\":{\"type\":\"ad");
            }
            if corrupt_unclosed_board_tail && self.faults.inject_torn_wal_on_crash {
                let mut m = self.machine.borrow_mut();
                for bd in m.boards.values_mut() {
                    if bd.opened {
                        let is_closed = verify_board_wal(&bd.wal_store.bytes, &bd.objects)
                            .is_ok_and(|s| s.closed);
                        if !is_closed {
                            bd.wal_store.inject_torn_tail(br#"{"seq":999,"ev":{"op":"fin"#);
                        }
                    }
                }
            }

            let store = SimWalStore::from_bytes(plan_wal_bytes, 10 << 30);
            let mut known = BTreeMap::new();
            if let Some(existing) = PlanWal::inspect_existing_locked(&store, &self.plan).unwrap() {
                for (node, meta) in existing.active_meta {
                    known.insert(node, (meta.attempt, meta.worker_epoch, meta.run_name.is_some()));
                }
            }
            let host = SimBoardHost::new(self.plan.clone(), Rc::clone(&self.machine), known);
            self.now_ms += 250;
            self.engine = Engine::open(
                self.plan.clone(),
                store,
                host,
                VecMetricsSink::default(),
                self.cfg.clone(),
                self.now_ms,
            )
            .unwrap_or_else(|e| panic!("restart after {reason} failed: {e}"));
            self.verify_wal_equivalence(&format!("post-restart({reason})"));
        }

        /// Simulates `lab cancel <plan_id>`: stops coordinator + all VMs, settles active board turns
        /// (`Unknown`/`NotIssued`), and commits `Close(Cancelled)`.
        fn cancel_plan(&mut self) {
            self.cancelled = true;
            let plan_id = self.plan.plan_id.clone();
            let active_nodes: Vec<(usize, u64)> = (0..self.plan.node_kinds.len())
                .filter_map(|n| match self.engine.core().state(n) {
                    NodeState::Active { attempt } => Some((n, attempt)),
                    _ => None,
                })
                .collect();

            for (node, attempt) in active_nodes {
                self.engine
                    .host_mut()
                    .stop_attempt(&plan_id, node, attempt)
                    .unwrap();
                if let NodeKind::Board(bs) = &self.plan.node_kinds[node] {
                    let opened = self
                        .machine
                        .borrow()
                        .boards
                        .get(&bs.group16)
                        .is_some_and(|b| b.opened);
                    if opened {
                        let mut wal = self
                            .machine
                            .borrow_mut()
                            .open_board_wal(&bs.group16, attempt, &bs.group)
                            .unwrap();
                        if !wal.core().is_closed() {
                            // Settle every active turn with Unknown/NotIssued before Close(Cancelled).
                            let member_specs = wal.config().members.clone();
                            for (m_idx, mcfg) in member_specs.iter().enumerate() {
                                let st = wal.core().member_state(m_idx);
                                if st.active_turn > 0 {
                                    let t = st.active_turn;
                                    let exits: Vec<AgentExitObs> = mcfg
                                        .agents
                                        .iter()
                                        .enumerate()
                                        .filter(|(_, a)| a.max_requests >= t)
                                        .map(|(ai, a)| {
                                            let status = if has_bit(st.issued_mask, ai) {
                                                AgentExitStatus::Unknown
                                            } else {
                                                AgentExitStatus::NotIssued
                                            };
                                            AgentExitObs {
                                                agent: a.name.clone(),
                                                status,
                                                evidence: None,
                                            }
                                        })
                                        .collect();
                                    wal.finish(&mcfg.name, t, exits).unwrap();
                                }
                            }
                            let (_, root, _) = wal.close(CloseReason::Cancelled).unwrap();
                            self.machine.borrow_mut().save_board_wal(&bs.group16, &wal);
                            let sum = verify_board_wal(
                                &wal.store().bytes,
                                wal.objects(),
                            )
                            .unwrap();
                            assert!(sum.ok && sum.closed);
                            assert_eq!(sum.close_reason, Some(CloseReason::Cancelled));
                            assert_eq!(sum.root, Some(root));
                        }
                    }
                }
            }
            self.machine.borrow_mut().windows_hit.insert(CrashWindow::CancelMidBoard);
            self.machine.borrow().assert_no_live_vms("post-cancel");
        }

        /// Executes one simulated guest step for active board members: reads, posts (including
        /// late posts while a peer is active!), stale-turn probes, and agent exit completion.
        fn simulate_guest_activity(&mut self, node: usize, attempt: u64, bs: &BoardPlanSpec) {
            let opened = self
                .machine
                .borrow()
                .boards
                .get(&bs.group16)
                .is_some_and(|b| b.opened);
            if !opened {
                return;
            }
            let mut wal = self
                .machine
                .borrow_mut()
                .open_board_wal(&bs.group16, attempt, &bs.group)
                .unwrap();
            if wal.core().is_closed() {
                return;
            }

            // Pick active members whose VM is on and has a running agent turn.
            let member_names: Vec<String> = bs.members.keys().cloned().collect();
            for (m_idx, m_name) in member_names.iter().enumerate() {
                let st = wal.core().member_state(m_idx);
                if st.active_turn == 0 || st.retired {
                    continue;
                }
                let t = st.active_turn;
                let cid = &bs.members[m_name];
                let run_name = self.machine.borrow().cid_to_run[cid].clone();
                let (vm_active, port_active, running_agents): (bool, bool, Vec<String>) = {
                    let m = self.machine.borrow();
                    let r = &m.runs[&run_name];
                    let ra = r
                        .agents
                        .iter()
                        .filter(|(_, ag)| ag.running_turn == Some(t))
                        .map(|(an, _)| an.clone())
                        .collect();
                    (r.active, r.board_port_active, ra)
                };
                if !vm_active || !port_active || running_agents.is_empty() {
                    continue;
                }

                // 1. Always do a `read` on turn > 1 (or randomly on turn 1) and verify any late post
                //    obligations sent during an earlier turn are now visible!
                if !wal.core().is_read_reserved_for_posts(m_idx)
                    && (t > 1 || self.rng.chance(1, 2))
                {
                    let rh = BoardWireRequest::Read { after: 0 }
                        .encode_header_line()
                        .unwrap();
                    let disp = wal.handle_wire_frame(m_name, &rh, b"").unwrap();
                    assert!(matches!(disp.result, CallResultRecord::Read { .. }));
                    if let CallResultRecord::Read { count, .. } = disp.result {
                        // Every visible entry in 1..=count is fetchable via `get`.
                        if count > 0 && !wal.core().is_read_reserved_for_posts(m_idx) {
                            let gh = BoardWireRequest::Get { i: count }
                                .encode_header_line()
                                .unwrap();
                            let gd = wal.handle_wire_frame(m_name, &gh, b"").unwrap();
                            assert_eq!(gd.result, CallResultRecord::Get { local_index: count });
                        }
                        // Mark late-post obligations whose pub_seq <= grant_wal_cut as observed!
                        let grant_cut = wal.core().member_state(m_idx).grant_wal_cut;
                        if let Some(obls) = self.machine.borrow_mut().late_posts.get_mut(&bs.group16)
                        {
                            for ob in obls.iter_mut() {
                                if ob.recipient == *m_name
                                    && t > ob.sent_during_turn
                                    && ob.pub_seq <= grant_cut
                                {
                                    ob.observed_in_later_turn = true;
                                }
                            }
                        }
                    }
                }

                // 2. Occasional adversarial stale-turn probe (`B20`): must be refused `Unavailable`!
                if t > 1 && self.rng.chance(1, 4) {
                    let stale_hdr = BoardWireRequest::Post {
                        channel: m_name.clone(),
                        key: 900_000 + t,
                        turn: t - 1,
                        bytes: 5,
                    }
                    .encode_header_line()
                    .unwrap();
                    let sdisp = wal.handle_wire_frame(m_name, &stale_hdr, b"stale").unwrap();
                    assert_eq!(
                        sdisp.result,
                        CallResultRecord::Refused {
                            error: BoardErrorCode::Unavailable
                        },
                        "B20: stale turn post must be refused"
                    );
                }

                // 3. Decide whether to post on a writable channel (prefer posting on turn 1 so peers
                //    wake and late-post F := G is exercised, and converge cleanly on later turns!).
                let writable: Vec<String> = wal
                    .config()
                    .channels
                    .iter()
                    .filter(|c| c.from == *m_name)
                    .map(|c| c.name.clone())
                    .collect();
                let should_post = !writable.is_empty()
                    && st.fresh_posts < wal.config().limits.max_posts_per_member
                    && ((t == 1 && st.fresh_posts == 0)
                        || (t == 2 && st.fresh_posts < 2 && self.rng.chance(1, 3)));
                if should_post {
                    let ch = &writable[0];
                    let key = {
                        let mut m = self.machine.borrow_mut();
                        let k = m.next_post_key;
                        m.next_post_key += 1;
                        k
                    };
                    let body = format!("msg-{}-{m_name}-t{t}-k{key}", bs.group16).into_bytes();
                    let ph = BoardWireRequest::Post {
                        channel: ch.clone(),
                        key,
                        turn: t,
                        bytes: body.len() as u64,
                    }
                    .encode_header_line()
                    .unwrap();
                    let pdisp = wal.handle_wire_frame(m_name, &ph, &body).unwrap();
                    if let CallResultRecord::Fresh { .. } = pdisp.result {
                        // Check if any wake-eligible recipient currently has an active turn (`F := G` test!).
                        let wake_targets: Vec<String> = wal
                            .config()
                            .channels
                            .iter()
                            .find(|c| c.name == *ch)
                            .map(|c| c.wake.clone())
                            .unwrap_or_default();
                        for wt in wake_targets {
                            if let Some(&w_idx) = wal.spec().member_to_idx.get(&wt) {
                                let wst = wal.core().member_state(w_idx);
                                if wst.active_turn > 0 && !wst.retired {
                                    let mut m = self.machine.borrow_mut();
                                    m.windows_hit.insert(CrashWindow::LatePostWake);
                                    m.late_posts
                                        .entry(bs.group16.clone())
                                        .or_default()
                                        .push(LatePostObligation {
                                            recipient: wt,
                                            pub_seq: pdisp.seq,
                                            sent_during_turn: wst.active_turn,
                                            observed_in_later_turn: false,
                                        });
                                }
                            }
                        }
                    }
                }

                // 4. Finish running agents on this member (staggering exits so late posts happen
                //    while another peer is still active!).
                for ag_name in running_agents {
                    if self.rng.chance(2, 3) {
                        let mut m = self.machine.borrow_mut();
                        let ag = m
                            .runs
                            .get_mut(&run_name)
                            .unwrap()
                            .agents
                            .get_mut(&ag_name)
                            .unwrap();
                        ag.running_turn = None;
                        ag.exits.insert(t, AgentExitStatus::Ok);
                    }
                }
            }

            self.machine.borrow_mut().save_board_wal(&bs.group16, &wal);

            // Optional Window 6: unexpected idle-VM death (`!active` for an unretired idle member)!
            if self.faults.inject_w6_idle_vm_death {
                let mut idle_victim = None;
                for (m_idx, m_name) in member_names.iter().enumerate() {
                    let st = wal.core().member_state(m_idx);
                    if st.active_turn == 0 && !st.retired && wal.core().opened_batch() {
                        let cid = &bs.members[m_name];
                        let rn = self.machine.borrow().cid_to_run[cid].clone();
                        if self.machine.borrow().runs[&rn].active {
                            idle_victim = Some(rn);
                            break;
                        }
                    }
                }
                if let Some(victim_rn) = idle_victim {
                    self.faults.inject_w6_idle_vm_death = false;
                    let mut m = self.machine.borrow_mut();
                    m.stop_run(&victim_rn);
                    m.windows_hit.insert(CrashWindow::W6UnexpectedIdleVmDeath);
                }
            }
            let _ = node;
        }

        /// Polls all active solo and board nodes once (mirroring `PlanRun::poll_active`).
        fn poll_active(&mut self) -> bool {
            let active: Vec<(usize, u64, u64, String)> = self
                .engine
                .active_meta()
                .iter()
                .filter_map(|(&node, meta)| {
                    Some((node, meta.attempt, meta.worker_epoch, meta.run_name.clone()?))
                })
                .collect();
            let mut progressed = false;

            for (node, attempt, epoch, run_name) in active {
                match self.plan.node_kinds[node].clone() {
                    NodeKind::Computer => {
                        // Advance solo computer.
                        let done_now = {
                            let mut m = self.machine.borrow_mut();
                            let r = m.runs.get_mut(&run_name).unwrap();
                            if r.active && self.rng.chance(2, 3) {
                                if let Some(ag) = r.agents.values_mut().next() {
                                    ag.running_turn = None;
                                    ag.exits.insert(1, AgentExitStatus::Ok);
                                }
                                r.solo_done = true;
                                true
                            } else {
                                r.solo_done
                            }
                        };
                        if done_now {
                            let hash = {
                                let mut m = self.machine.borrow_mut();
                                m.stop_run(&run_name);
                                m.seal_run(&run_name)
                            };
                            self.now_ms += 10;
                            self.engine
                                .on_completion(node, attempt, epoch, 100, hash, self.now_ms)
                                .unwrap();
                            progressed = true;
                        }
                    }
                    NodeKind::Board(bs) => {
                        if self.poll_board_node(node, attempt, epoch, &bs) {
                            progressed = true;
                            // If a crash occurred inside `poll_board_node`, re-read active list next tick.
                            break;
                        }
                    }
                }
            }
            progressed
        }

        /// Drives one step of a composite `KvmLive` board node with all 7 crash windows!
        fn poll_board_node(
            &mut self,
            node: usize,
            attempt: u64,
            epoch: u64,
            bs: &BoardPlanSpec,
        ) -> bool {
            let group16 = &bs.group16;

            // 1. Check idempotent already-Closed(Normal) board reuse (e.g. fresh plan reusing sealed board).
            let already_closed_normal = {
                let m = self.machine.borrow();
                m.boards.get(group16).and_then(|bd| {
                    if !bd.opened || bd.group != bs.group {
                        return None;
                    }
                    let sum = verify_board_wal(&bd.wal_store.bytes, &bd.objects).ok()?;
                    if sum.status == BoardStatus::Closed
                        && sum.close_reason == Some(CloseReason::Normal)
                    {
                        sum.root
                    } else {
                        None
                    }
                })
            };
            if let Some(root) = already_closed_normal {
                let hash = {
                    let mut m = self.machine.borrow_mut();
                    for cid in bs.members.values() {
                        if let Some(rn) = m.cid_to_run.get(cid).cloned() {
                            m.stop_run(&rn);
                        }
                    }
                    m.combined_board_hash(bs, &root)
                };
                self.now_ms += 10;
                self.engine
                    .on_completion(node, attempt, epoch, 500, hash, self.now_ms)
                    .unwrap();
                return true;
            }

            // 2. Pre-`Open` phase: verify all M member VMs are active (Window 2a / 2b!).
            let is_opened = self
                .machine
                .borrow()
                .boards
                .get(group16)
                .is_some_and(|b| b.opened);
            if !is_opened {
                // Inject Window 2a (crash post-BindRun / pre-Open, ALL M VMs active)
                if self.faults.crash_w2a_post_bind_pre_open_all {
                    self.faults.crash_w2a_post_bind_pre_open_all = false;
                    self.machine
                        .borrow_mut()
                        .windows_hit
                        .insert(CrashWindow::W2aPostBindPreOpenAllActive);
                    let boots_before = self
                        .machine
                        .borrow()
                        .vm_boots_for_board
                        .get(group16)
                        .copied()
                        .unwrap_or(0);
                    self.crash_and_restart("W2a_post_bind_pre_open_all", false);
                    assert_eq!(
                        self.engine.core().state(node),
                        NodeState::Active { attempt },
                        "W2a must live-adopt all M active VMs"
                    );
                    assert_eq!(
                        self.machine
                            .borrow()
                            .vm_boots_for_board
                            .get(group16)
                            .copied()
                            .unwrap_or(0),
                        boots_before,
                        "W2a live-adopt must NOT reboot VMs"
                    );
                    return true;
                }
                // Inject Window 2b (crash post-BindRun / pre-Open, PARTIAL VMs active -> LAUNCH_CUT_OFF, 0 retry!)
                if self.faults.crash_w2b_post_bind_pre_open_partial {
                    self.faults.crash_w2b_post_bind_pre_open_partial = false;
                    let first_cid = bs.members.values().next().unwrap();
                    let first_rn = self.machine.borrow().cid_to_run[first_cid].clone();
                    {
                        let mut m = self.machine.borrow_mut();
                        m.stop_run(&first_rn);
                        m.windows_hit
                            .insert(CrashWindow::W2bPostBindPreOpenPartialActive);
                    }
                    let retries_before = self.engine.retry_counts()[node];
                    self.crash_and_restart("W2b_post_bind_pre_open_partial", false);
                    assert_eq!(
                        self.engine.retry_counts()[node], retries_before,
                        "W2b must burn 0 retries"
                    );
                    return true;
                }

                let plan_id = self.plan.plan_id.clone();
                let active_count = {
                    let m = self.machine.borrow();
                    bs.members
                        .values()
                        .filter(|cid| {
                            m.cid_to_run
                                .get(*cid)
                                .and_then(|rn| m.runs.get(rn))
                                .is_some_and(|r| {
                                    r.active
                                        && r.owner.as_ref().is_some_and(|o| {
                                            o.0 == plan_id && o.1 == node && o.2 == attempt
                                        })
                                })
                        })
                        .count()
                };
                if active_count < bs.members.len() {
                    // Partial/0 VMs before `Open`: stop survivors and reap via `LAUNCH_CUT_OFF` (0 retries!).
                    let retries_before = self.engine.retry_counts()[node];
                    {
                        let mut m = self.machine.borrow_mut();
                        for cid in bs.members.values() {
                            if let Some(rn) = m.cid_to_run.get(cid).cloned() {
                                m.stop_run(&rn);
                            }
                        }
                    }
                    self.now_ms += 10;
                    self.engine
                        .on_attempt_failed(node, attempt, epoch, 0, true, LAUNCH_CUT_OFF, self.now_ms)
                        .unwrap();
                    assert_eq!(
                        self.engine.retry_counts()[node], retries_before,
                        "LAUNCH_CUT_OFF must burn 0 retries"
                    );
                    return true;
                }

                // All M VMs live -> commit `Open`!
                let mut runs_map = BTreeMap::new();
                {
                    let m = self.machine.borrow();
                    for (m_name, cid) in &bs.members {
                        runs_map.insert(m_name.clone(), m.cid_to_run[cid].clone());
                    }
                }
                let wal = BoardWal::create_with_stores(
                    BoardMemWalStore::default(),
                    MemObjectStore::default(),
                    TrustDomain::KvmComputer,
                    attempt,
                    bs.open_config.clone(),
                    BoardBindings {
                        group: Some(bs.group),
                        runs: runs_map,
                    },
                )
                .unwrap();
                self.machine.borrow_mut().boards.insert(
                    group16.clone(),
                    SimBoardDisk {
                        opened: true,
                        group: bs.group,
                        wal_store: wal.store().clone(),
                        objects: wal.objects().clone(),
                    },
                );
                return true;
            }

            // 3. `LiveOpen` phase: open WAL and inspect liveness + active turns.
            let mut wal = self
                .machine
                .borrow_mut()
                .open_board_wal(group16, attempt, &bs.group)
                .unwrap();
            assert!(!wal.core().is_closed(), "already-closed handled above or via failure");

            // Check unexpected idle-VM death for ANY unretired member (`!active`).
            let idle_vm_dead = {
                let m = self.machine.borrow();
                bs.members.iter().enumerate().any(|(m_idx, (_, cid))| {
                    let st = wal.core().member_state(m_idx);
                    !st.retired
                        && m.cid_to_run
                            .get(cid)
                            .and_then(|rn| m.runs.get(rn))
                            .is_none_or(|r| !r.active)
                })
            };
            let draining = wal.core().had_failure() || idle_vm_dead;

            // 3a. Opening batch grant.
            if !wal.core().opened_batch() && !draining {
                wal.grant_opening_batch().unwrap();
                self.machine.borrow_mut().save_board_wal(group16, &wal);
                if self.faults.crash_w3_post_grant_pre_issue {
                    self.faults.crash_w3_post_grant_pre_issue = false;
                    self.machine
                        .borrow_mut()
                        .windows_hit
                        .insert(CrashWindow::W3PostGrantPreIssue);
                    self.crash_and_restart("W3_post_grant_pre_issue", true);
                }
                return true;
            }

            // 3b. Issue & launch agents for any active turn (`active_turn > 0`).
            let member_cfgs = wal.config().members.clone();
            for (m_idx, mcfg) in member_cfgs.iter().enumerate() {
                let st = wal.core().member_state(m_idx);
                if st.active_turn == 0 {
                    continue;
                }
                let t = st.active_turn;
                let cid = &bs.members[&mcfg.name];
                let rn = self.machine.borrow().cid_to_run[cid].clone();
                let vm_active = self.machine.borrow().runs[&rn].active;

                for (a_idx, acfg) in mcfg.agents.iter().enumerate() {
                    if acfg.max_requests < t {
                        continue;
                    }
                    let is_issued = has_bit(st.issued_mask, a_idx);
                    if !is_issued {
                        if !vm_active || draining {
                            continue; // Will settle as NotIssued once running peers finish.
                        }
                        // Commit `Issue` to BoardWal BEFORE writing prompt / launching `systemd-run`!
                        wal.issue(&mcfg.name, t, &acfg.name).unwrap();
                        self.machine.borrow_mut().save_board_wal(group16, &wal);

                        // Window 4a: crash post-`Issue` / pre-prompt (prompt file ABSENT)!
                        if self.faults.crash_w4a_post_issue_no_prompt {
                            self.faults.crash_w4a_post_issue_no_prompt = false;
                            self.machine
                                .borrow_mut()
                                .windows_hit
                                .insert(CrashWindow::W4aPostIssueNoPrompt);
                            self.crash_and_restart("W4a_post_issue_no_prompt", true);
                            return true;
                        }

                        // Write `{t}-prompt.txt` (`O_CREAT|O_EXCL`) right before `systemd-run`.
                        {
                            let mut m = self.machine.borrow_mut();
                            let ag = m
                                .runs
                                .get_mut(&rn)
                                .unwrap()
                                .agents
                                .get_mut(&acfg.name)
                                .unwrap();
                            assert!(
                                ag.prompts_written.insert(t),
                                "prompt {rn}/{}/t{t} created twice",
                                acfg.name
                            );
                        }

                        // Window 4b: crash post-prompt / pre-`systemd-run` (prompt PRESENT, no `.exit`)!
                        if self.faults.crash_w4b_post_issue_prompt_no_exit {
                            self.faults.crash_w4b_post_issue_prompt_no_exit = false;
                            self.machine
                                .borrow_mut()
                                .windows_hit
                                .insert(CrashWindow::W4bPostIssuePromptNoExit);
                            self.crash_and_restart("W4b_post_issue_prompt_no_exit", true);
                            return true;
                        }

                        // Invoke `systemd-run`!
                        {
                            let mut m = self.machine.borrow_mut();
                            let ag = m
                                .runs
                                .get_mut(&rn)
                                .unwrap()
                                .agents
                                .get_mut(&acfg.name)
                                .unwrap();
                            ag.running_turn = Some(t);
                            *ag.ask_launches.entry(t).or_insert(0) += 1;
                        }
                        return true;
                    } else {
                        // Already `Issue`d: recover Window 4a if prompt file absent and VM still active!
                        let (has_prompt, is_running, has_exit) = {
                            let m = self.machine.borrow();
                            let ag = &m.runs[&rn].agents[&acfg.name];
                            (
                                ag.prompts_written.contains(&t),
                                ag.running_turn == Some(t),
                                ag.exits.contains_key(&t),
                            )
                        };
                        if !has_prompt && !is_running && !has_exit && vm_active && !draining {
                            let mut m = self.machine.borrow_mut();
                            let ag = m
                                .runs
                                .get_mut(&rn)
                                .unwrap()
                                .agents
                                .get_mut(&acfg.name)
                                .unwrap();
                            assert!(ag.prompts_written.insert(t));
                            ag.running_turn = Some(t);
                            *ag.ask_launches.entry(t).or_insert(0) += 1;
                            return true;
                        }
                    }
                }
            }

            // Optional `lab cancel` mid-board while agents are running!
            if self.faults.inject_cancel_mid_board
                && (0..member_cfgs.len()).any(|i| wal.core().member_state(i).active_turn > 0)
            {
                self.faults.inject_cancel_mid_board = false;
                self.cancel_plan();
                return true;
            }

            // 3c. Settle any active turn whose expected agents are all non-running & observable.
            for (m_idx, mcfg) in member_cfgs.iter().enumerate() {
                let st = wal.core().member_state(m_idx);
                if st.active_turn == 0 {
                    continue;
                }
                let t = st.active_turn;
                let cid = &bs.members[&mcfg.name];
                let rn = self.machine.borrow().cid_to_run[cid].clone();
                let (vm_active, any_running, exits_obs) = {
                    let m = self.machine.borrow();
                    let r = &m.runs[&rn];
                    let mut any_run = false;
                    let mut obs = Vec::new();
                    let mut ready_to_finish = true;
                    for (a_idx, acfg) in mcfg.agents.iter().enumerate() {
                        if acfg.max_requests < t {
                            continue;
                        }
                        let ag = &r.agents[&acfg.name];
                        if ag.running_turn == Some(t) {
                            any_run = true;
                            ready_to_finish = false;
                            break;
                        }
                        let is_issued = has_bit(st.issued_mask, a_idx);
                        let status = if let Some(&ex) = ag.exits.get(&t) {
                            ex
                        } else if !is_issued {
                            if r.active && !draining {
                                ready_to_finish = false;
                                break;
                            }
                            AgentExitStatus::NotIssued
                        } else if ag.prompts_written.contains(&t) {
                            // Window 4b or VM death while running: prompt exists without `.exit` -> Unknown!
                            AgentExitStatus::Unknown
                        } else if !r.active || draining {
                            AgentExitStatus::Unknown
                        } else {
                            ready_to_finish = false;
                            break;
                        };
                        obs.push(AgentExitObs {
                            agent: acfg.name.clone(),
                            status,
                            evidence: Some(format!("{}-{t}.exit", acfg.name)),
                        });
                    }
                    (r.active, any_run || !ready_to_finish, obs)
                };
                if !any_running {
                    // Window 5: crash post-exit / pre-`Finish` (only when at least one agent wrote `.exit`)!
                    if self.faults.crash_w5_post_exit_pre_finish
                        && exits_obs.iter().any(|e| e.status == AgentExitStatus::Ok)
                    {
                        self.faults.crash_w5_post_exit_pre_finish = false;
                        self.machine
                            .borrow_mut()
                            .windows_hit
                            .insert(CrashWindow::W5PostExitPreFinish);
                        self.crash_and_restart("W5_post_exit_pre_finish", true);
                        return true;
                    }
                    let prev_g = st.granted_p;
                    let all_ok = exits_obs.iter().all(|e| e.status == AgentExitStatus::Ok);
                    wal.finish(&mcfg.name, t, exits_obs).unwrap();
                    let after_st = wal.core().member_state(m_idx);
                    if all_ok {
                        assert_eq!(
                            after_st.finished_p, prev_g,
                            "F := G invariant broken on Finish(Ok)!"
                        );
                    } else {
                        assert!(after_st.retired, "failed/unknown Finish must retire member");
                    }
                    self.machine.borrow_mut().save_board_wal(group16, &wal);
                    let _ = vm_active;
                    return true;
                }
            }

            // 3d. Grant next turns for wake-eligible ready members (ONLY if not draining!).
            if !draining {
                let ready = wal.ready_members();
                if let Some(m_name) = ready.into_iter().next() {
                    let (_, _) = wal.grant_member(&m_name).unwrap();
                    self.machine.borrow_mut().save_board_wal(group16, &wal);
                    if self.faults.crash_w3_post_grant_pre_issue {
                        self.faults.crash_w3_post_grant_pre_issue = false;
                        self.machine
                            .borrow_mut()
                            .windows_hit
                            .insert(CrashWindow::W3PostGrantPreIssue);
                        self.crash_and_restart("W3_post_member_grant_pre_issue", true);
                    }
                    return true;
                }
            }

            // 3e. Unified teardown: zero active turns AND (draining OR ready_members empty).
            let any_active_turn = (0..member_cfgs.len())
                .any(|i| wal.core().member_state(i).active_turn > 0);
            if !any_active_turn && (draining || wal.ready_members().is_empty()) {
                // Stop ALL member VMs + board-port@ BEFORE Close!
                {
                    let mut m = self.machine.borrow_mut();
                    for cid in bs.members.values() {
                        if let Some(rn) = m.cid_to_run.get(cid).cloned() {
                            m.stop_run(&rn);
                        }
                    }
                }
                let close_reason = if wal.core().had_failure() || idle_vm_dead {
                    CloseReason::Failure
                } else {
                    CloseReason::Normal
                };
                if idle_vm_dead {
                    assert_eq!(
                        close_reason,
                        CloseReason::Failure,
                        "Window 6: unexpected idle-VM death MUST NEVER close Normal!"
                    );
                }
                let (_, board_root, _) = wal.close(close_reason).unwrap();
                self.machine.borrow_mut().save_board_wal(group16, &wal);

                // Seal all member runs and offline-verify closed board WAL!
                let combined_hash = self
                    .machine
                    .borrow_mut()
                    .combined_board_hash(bs, &board_root);
                let sum = verify_board_wal(&wal.store().bytes, wal.objects()).unwrap();
                assert!(sum.ok && sum.closed);
                assert_eq!(sum.close_reason, Some(close_reason));
                assert_eq!(sum.root, Some(board_root));

                // Window 7: crash post-`Close` / pre-`Publish` (or pre-`Fail`)!
                if self.faults.crash_w7_post_close_pre_publish {
                    self.faults.crash_w7_post_close_pre_publish = false;
                    self.machine
                        .borrow_mut()
                        .windows_hit
                        .insert(CrashWindow::W7PostClosePrePublish);
                    let boots_before = self
                        .machine
                        .borrow()
                        .vm_boots_for_board
                        .get(group16)
                        .copied()
                        .unwrap_or(0);
                    let wal_events_before = wal.next_seq();
                    self.crash_and_restart("W7_post_close_pre_publish", false);
                    assert_eq!(
                        self.machine
                            .borrow()
                            .vm_boots_for_board
                            .get(group16)
                            .copied()
                            .unwrap_or(0),
                        boots_before,
                        "W7 restart must NOT reboot VMs"
                    );
                    let bd_after = &self.machine.borrow().boards[group16];
                    assert_eq!(
                        verify_board_wal(&bd_after.wal_store.bytes, &bd_after.objects)
                            .unwrap()
                            .events,
                        wal_events_before,
                        "W7 restart must NOT append to closed board.wal"
                    );
                    return true;
                }

                self.now_ms += 10;
                if close_reason == CloseReason::Normal {
                    self.engine
                        .on_completion(node, attempt, epoch, 500, combined_hash, self.now_ms)
                        .unwrap();
                } else {
                    self.engine
                        .on_attempt_failed(node, attempt, epoch, 500, false, "board_failed", self.now_ms)
                        .unwrap();
                }
                return true;
            }

            false
        }

        /// Runs the simulation to termination (quiescence or cancellation) with bounded liveness!
        fn run_to_completion(&mut self, max_steps: usize, ctx: &str) {
            for step in 0..max_steps {
                if self.cancelled || self.engine.is_quiescent() {
                    break;
                }
                // Arm Window 1 mid-`start_runs_batch` stall before tick admits the board!
                if self.faults.crash_w1_mid_batch && self.engine.launching().is_empty() {
                    self.engine.host_mut().inject_w1_stall_at = Some(1);
                }
                self.now_ms += 50;
                self.engine.tick(self.now_ms).unwrap();

                // If Window 1 stalled mid-`start_runs_batch` (partial VMs started before BindRun), CRASH!
                if !self.engine.launching().is_empty() && self.faults.crash_w1_mid_batch {
                    self.faults.crash_w1_mid_batch = false;
                    let board_node = self
                        .plan
                        .node_kinds
                        .iter()
                        .position(|k| matches!(k, NodeKind::Board(_)))
                        .unwrap();
                    let retries_before = self.engine.retry_counts()[board_node];
                    self.machine
                        .borrow_mut()
                        .windows_hit
                        .insert(CrashWindow::W1MidStartBatch);
                    self.crash_and_restart("W1_mid_start_runs_batch", false);
                    assert_eq!(
                        self.engine.retry_counts()[board_node], retries_before,
                        "{ctx}: W1 mid-start_runs_batch must burn 0 retries!"
                    );
                    assert!(
                        self.engine.core().state(board_node) == NodeState::Pending,
                        "{ctx}: W1 must reap partial board back to Pending"
                    );
                    continue;
                }

                // Drive simulated guest calls & exits on any active board.
                let active_boards: Vec<(usize, u64, BoardPlanSpec)> = self
                    .engine
                    .active_meta()
                    .iter()
                    .filter_map(|(&node, meta)| match &self.plan.node_kinds[node] {
                        NodeKind::Board(bs) if meta.run_name.is_some() => {
                            Some((node, meta.attempt, bs.clone()))
                        }
                        _ => None,
                    })
                    .collect();
                for (b_node, b_att, bs) in active_boards {
                    self.simulate_guest_activity(b_node, b_att, &bs);
                }

                let _ = self.poll_active();
                if step % 4 == 0 {
                    self.verify_wal_equivalence(&format!("{ctx} step={step}"));
                }
            }

            // Final safety & liveness assertions!
            self.verify_wal_equivalence(&format!("{ctx} final"));
            self.machine.borrow().assert_no_live_vms(&format!("{ctx} final"));

            if self.cancelled {
                return;
            }
            assert!(
                self.engine.is_quiescent() && self.engine.is_done(),
                "{ctx}: liveness violation — plan failed to terminate within {max_steps} steps"
            );

            // Check every board's final invariants: no swallowed late posts on Normal boards,
            // downstream child published iff board published (or cascaded Failed if board failed)!
            let board_node = self
                .plan
                .node_kinds
                .iter()
                .position(|k| matches!(k, NodeKind::Board(_)))
                .unwrap();
            let bs = match &self.plan.node_kinds[board_node] {
                NodeKind::Board(bs) => bs.clone(),
                NodeKind::Computer => unreachable!(),
            };
            let b_state = self.engine.core().state(board_node);
            let bd = &self.machine.borrow().boards[&bs.group16];
            let bsum = verify_board_wal(&bd.wal_store.bytes, &bd.objects).unwrap();
            assert!(bsum.ok && bsum.closed, "{ctx}: final board WAL not cleanly closed");

            if self.faults.expect_permanent_failure {
                assert!(
                    matches!(b_state, NodeState::Failed { .. }),
                    "{ctx}: expected permanent board failure, got {b_state:?}"
                );
                assert_eq!(
                    bsum.close_reason,
                    Some(CloseReason::Failure),
                    "{ctx}: failed board must close with CloseReason::Failure (NEVER Normal!)"
                );
            } else {
                assert!(
                    matches!(b_state, NodeState::Published { .. }),
                    "{ctx}: expected clean board publish, got {b_state:?}"
                );
                assert_eq!(bsum.close_reason, Some(CloseReason::Normal));
                assert!(bsum.root.is_some());
                // Verify ZERO swallowed late posts on clean Normal boards!
                let wal = BoardWal::open_with_stores(
                    bd.wal_store.clone(),
                    bd.objects.clone(),
                    None,
                )
                .unwrap();
                if let Some(obls) = self.machine.borrow().late_posts.get(&bs.group16) {
                    for ob in obls {
                        let m_idx = wal.spec().member_to_idx[&ob.recipient];
                        let ms = wal.core().member_spec(m_idx);
                        let st = wal.core().member_state(m_idx);
                        if ob.sent_during_turn < ms.max_requests {
                            assert!(
                                st.completed_turns > ob.sent_during_turn,
                                "{ctx}: SWALLOWED LATE POST for {} sent during turn {} (completed_turns={})",
                                ob.recipient,
                                ob.sent_during_turn,
                                st.completed_turns
                            );
                            assert!(
                                ob.observed_in_later_turn,
                                "{ctx}: late post seq {} was not visible in {}'s follow-up read!",
                                ob.pub_seq,
                                ob.recipient
                            );
                        }
                    }
                }
            }

            // Downstream child inherits from board member -> Published iff board Published, Failed iff board Failed!
            for i in 0..self.plan.specs.len() {
                if self.plan.specs[i].parent == Some(board_node) {
                    match b_state {
                        NodeState::Published { .. } => assert!(
                            matches!(self.engine.core().state(i), NodeState::Published { .. }),
                            "{ctx}: downstream child {i} did not publish after clean board"
                        ),
                        NodeState::Failed { .. } => assert!(
                            matches!(self.engine.core().state(i), NodeState::Failed { .. }),
                            "{ctx}: downstream child {i} did not cascade Failed after board failure"
                        ),
                        other => panic!("{ctx}: unexpected terminal board state {other:?}"),
                    }
                }
            }
        }
    }

    fn make_computer(
        sample: u64,
        memory_gb: u64,
        agents: Value,
        inherits: Value,
        board: Option<(&str, &str)>,
    ) -> Value {
        let mut c = json!({
            "agents": agents,
            "conversation": false,
            "disk": 10,
            "inherits": inherits,
            "inkling": 0,
            "memory": memory_gb,
            "minutes": 30,
            "network": "none",
            "processors": 2,
            "sample": sample,
            "work": {},
        });
        if let Some((group_hex, member)) = board {
            c["board"] = json!({
                "group": group_hex,
                "member": member,
                "mode": "live",
            });
        }
        c
    }

    fn build_board_plan(
        seed: u64,
        n_members: usize,
        n_agents: usize,
        max_turns: usize,
        with_root: bool,
        with_downstream: bool,
        with_competing_solo: bool,
    ) -> (PlanIndex, u64, u64) {
        let mut computers = serde_json::Map::new();
        let root_cid = if with_root {
            let root = make_computer(
                1,
                1,
                json!({"a0": {"cli": "shell", "model": "none", "effort": "none", "requests": ["echo root"]}}),
                Value::Null,
                None,
            );
            let cid = computer_id(&root);
            computers.insert(cid.clone(), root);
            Some(cid)
        } else {
            None
        };

        let group_digest = sha256(format!("dst-board-group-{seed}-{n_members}-{n_agents}-{max_turns}").as_bytes());
        let group_hex = encode_hex(&group_digest);
        let group16 = group_hex[..16].to_owned();

        let member_names: Vec<String> = (0..n_members).map(|i| format!("m{i}")).collect();
        let mut members_map = serde_json::Map::new();
        let mut board_ram_mb = 0u64;
        let mut first_member_cid = String::new();

        for (i, m_name) in member_names.iter().enumerate() {
            let mut ag_map = serde_json::Map::new();
            for a in 0..n_agents {
                let turns = if a == 0 { max_turns } else { (max_turns - 1).max(1) };
                let reqs: Vec<String> = (1..=turns).map(|t| format!("turn {t}")).collect();
                ag_map.insert(
                    format!("a{a}"),
                    json!({
                        "cli": "shell",
                        "model": "none",
                        "effort": "none",
                        "requests": reqs,
                    }),
                );
            }
            let inherits = if i == 0 {
                root_cid
                    .as_ref()
                    .map_or(Value::Null, |rc| json!({"computer": rc, "folder": "."}))
            } else {
                Value::Null
            };
            let comp = make_computer(
                1,
                1,
                Value::Object(ag_map),
                inherits,
                Some((&group_hex, m_name)),
            );
            board_ram_mb += vm_memory_budget_mb(&comp);
            let cid = computer_id(&comp);
            if i == 0 {
                first_member_cid = cid.clone();
            }
            members_map.insert(m_name.clone(), json!(cid));
            computers.insert(cid, comp);
        }

        let channels: Vec<Value> = member_names
            .iter()
            .map(|m| {
                let others: Vec<&str> = member_names
                    .iter()
                    .filter(|o| *o != m)
                    .map(String::as_str)
                    .collect();
                json!({
                    "name": m,
                    "from": m,
                    "to": others,
                    "wake": others,
                    "allow": null,
                })
            })
            .collect();

        let mut solo_ram_mb = 0u64;
        if with_downstream {
            let down = make_computer(
                2,
                1,
                json!({"a0": {"cli": "shell", "model": "none", "effort": "none", "requests": ["echo down"]}}),
                json!({"computer": first_member_cid, "folder": "."}),
                None,
            );
            let cid = computer_id(&down);
            computers.insert(cid, down);
        }
        if with_competing_solo {
            let solo = make_computer(
                3,
                2,
                json!({"a0": {"cli": "shell", "model": "none", "effort": "none", "requests": ["echo solo"]}}),
                Value::Null,
                None,
            );
            solo_ram_mb = vm_memory_budget_mb(&solo);
            let cid = computer_id(&solo);
            computers.insert(cid, solo);
        }

        let plan_id = encode_hex(&sha256(format!("dst-plan-{seed}").as_bytes()))[..16].to_owned();
        let plan_val = json!({
            "name": format!("dst-board-{seed}"),
            "id": plan_id,
            "computers": computers,
            "boards": {
                group16: {
                    "group": group_hex,
                    "members": members_map,
                    "channels": channels,
                    "limits": {
                        "max_posts_per_member": 16,
                        "max_calls_per_member": 256,
                        "max_body_bytes": 65536,
                    }
                }
            }
        });
        let plan = PlanIndex::from_plan_value(&plan_val, &CostModel::default()).unwrap();
        (plan, board_ram_mb, solo_ram_mb)
    }

    fn make_engine_cfg(engine_ram_mb: u64) -> EngineConfig {
        EngineConfig {
            capacity: PoolCounts {
                vm_ram: engine_ram_mb,
                claude: 8,
                codex: 8,
                agy: 8,
                inkling: 8,
            },
            budget_cap: 500_000_000,
            max_retries: 1,
            disk_floor_bytes: 1 << 20,
            disk_resume_bytes: 2 << 20,
            backoff_base_ms: 50,
            backoff_max_ms: 500,
            mac_worker_id: "mac".into(),
            launch_width: 8,
            no_room_retry_ms: 50,
            busy_retry_ms: 50,
        }
    }

    /// Targeted deterministic test proving EVERY SINGLE ONE of the 7 crash/fault windows,
    /// `lab cancel`, idempotent post-`Close` reuse, and tight `lab.slice` co-scheduling!
    #[test]
    fn board_lifecycle_dst_targeted_all_7_windows() {
        let cases: &[(&str, FaultSchedule, bool)] = &[
            (
                "W1_mid_start_runs_batch",
                FaultSchedule {
                    crash_w1_mid_batch: true,
                    inject_torn_wal_on_crash: true,
                    ..FaultSchedule::default()
                },
                false,
            ),
            (
                "W2a_post_bind_pre_open_all_active",
                FaultSchedule {
                    crash_w2a_post_bind_pre_open_all: true,
                    inject_torn_wal_on_crash: true,
                    ..FaultSchedule::default()
                },
                false,
            ),
            (
                "W2b_post_bind_pre_open_partial_active",
                FaultSchedule {
                    crash_w2b_post_bind_pre_open_partial: true,
                    inject_torn_wal_on_crash: true,
                    ..FaultSchedule::default()
                },
                false,
            ),
            (
                "W3_post_grant_pre_issue",
                FaultSchedule {
                    crash_w3_post_grant_pre_issue: true,
                    inject_torn_wal_on_crash: true,
                    ..FaultSchedule::default()
                },
                false,
            ),
            (
                "W4a_post_issue_prompt_absent",
                FaultSchedule {
                    crash_w4a_post_issue_no_prompt: true,
                    inject_torn_wal_on_crash: true,
                    ..FaultSchedule::default()
                },
                false,
            ),
            (
                "W4b_post_issue_prompt_present_no_exit",
                FaultSchedule {
                    crash_w4b_post_issue_prompt_no_exit: true,
                    inject_torn_wal_on_crash: true,
                    expect_permanent_failure: true,
                    ..FaultSchedule::default()
                },
                false,
            ),
            (
                "W5_post_exit_pre_finish",
                FaultSchedule {
                    crash_w5_post_exit_pre_finish: true,
                    inject_torn_wal_on_crash: true,
                    ..FaultSchedule::default()
                },
                false,
            ),
            (
                "W6_unexpected_idle_vm_death",
                FaultSchedule {
                    inject_w6_idle_vm_death: true,
                    expect_permanent_failure: true,
                    ..FaultSchedule::default()
                },
                false,
            ),
            (
                "W7_post_close_pre_publish_and_tight_ram",
                FaultSchedule {
                    crash_w7_post_close_pre_publish: true,
                    inject_torn_wal_on_crash: true,
                    ..FaultSchedule::default()
                },
                true,
            ),
            (
                "cancel_mid_board",
                FaultSchedule {
                    inject_cancel_mid_board: true,
                    ..FaultSchedule::default()
                },
                false,
            ),
        ];

        let mut all_windows_hit = BTreeSet::new();
        for (idx, (label, faults, tight_ram)) in cases.iter().enumerate() {
            let seed = 0xB200_0001 + idx as u64;
            let with_root = !*tight_ram && idx % 2 == 0;
            let (plan, board_ram_mb, solo_ram_mb) =
                build_board_plan(seed, 3, 2, 3, with_root, true, *tight_ram);
            let slice_mb = if *tight_ram {
                // Strictly enough for board OR competing solo, NEVER both simultaneously!
                board_ram_mb.max(solo_ram_mb)
            } else {
                board_ram_mb + solo_ram_mb + 4096
            };
            // Engine capacity intentionally exceeds `slice_mb` in tight-RAM mode to force real host `WouldBlock`!
            let engine_ram_mb = board_ram_mb + solo_ram_mb + 4096;
            let machine = Rc::new(RefCell::new(SimBoardMachine::new(slice_mb)));
            let mut coord = SimCoordinator::new(
                plan.clone(),
                make_engine_cfg(engine_ram_mb),
                Rc::clone(&machine),
                faults.clone(),
                SplitMix64Rng::new(splitmix64(seed)),
            );
            coord.run_to_completion(400, label);
            all_windows_hit.extend(machine.borrow().windows_hit.iter().copied());

            // Window 4b: verify prompt-present-without-.exit slot was NEVER launched (`ask_launches == 0`)!
            if *label == "W4b_post_issue_prompt_present_no_exit" {
                let unlaunched_with_prompt = machine.borrow().runs.values().any(|r| {
                    r.board_group.is_some()
                        && r.agents.values().any(|ag| {
                            ag.prompts_written
                                .iter()
                                .any(|t| ag.ask_launches.get(t).copied().unwrap_or(0) == 0)
                        })
                });
                assert!(
                    unlaunched_with_prompt,
                    "W4b must settle prompt-present-no-exit as Unknown without invoking systemd-run"
                );
            }

            // For Window 7, also verify brand-new plan idempotently reuses sealed Closed(Normal)
            // board with ZERO VM boots!
            if *label == "W7_post_close_pre_publish_and_tight_ram" {
                let board_node = plan
                    .node_kinds
                    .iter()
                    .position(|k| matches!(k, NodeKind::Board(_)))
                    .unwrap();
                let group16 = plan.computer_ids[board_node].clone();
                let boots_before = machine.borrow().vm_boots_for_board[&group16];
                let mut reuse_coord = SimCoordinator::new(
                    plan,
                    make_engine_cfg(engine_ram_mb),
                    Rc::clone(&machine),
                    FaultSchedule::default(),
                    SplitMix64Rng::new(splitmix64(seed ^ 0x9999)),
                );
                reuse_coord.run_to_completion(100, "W7_idempotent_reuse");
                assert_eq!(
                    machine.borrow().vm_boots_for_board[&group16], boots_before,
                    "idempotent board reuse must boot 0 VMs"
                );
            }
        }

        for expected in [
            CrashWindow::W1MidStartBatch,
            CrashWindow::W2aPostBindPreOpenAllActive,
            CrashWindow::W2bPostBindPreOpenPartialActive,
            CrashWindow::W3PostGrantPreIssue,
            CrashWindow::W4aPostIssueNoPrompt,
            CrashWindow::W4bPostIssuePromptNoExit,
            CrashWindow::W5PostExitPreFinish,
            CrashWindow::W6UnexpectedIdleVmDeath,
            CrashWindow::W7PostClosePrePublish,
            CrashWindow::CancelMidBoard,
            CrashWindow::TightRamWouldBlock,
        ] {
            assert!(
                all_windows_hit.contains(&expected),
                "targeted suite failed to exercise {expected:?} (hit={all_windows_hit:?})"
            );
        }
    }

    fn run_one_lifecycle_seed(seed: u64) -> BTreeSet<CrashWindow> {
        let mut rng = SplitMix64Rng::new(splitmix64(0xB2C0_FFEE ^ seed));
        let n_members = rng.range(2, 4) as usize; // 2..=3 members
        let n_agents = rng.range(1, 3) as usize; // 1..=2 agents per member
        let max_turns = rng.range(2, 5) as usize; // 2..=4 turns
        let with_root = rng.chance(1, 2);
        let with_downstream = true;
        let with_competing_solo = rng.chance(2, 3);

        let (plan, board_ram_mb, solo_ram_mb) = build_board_plan(
            seed,
            n_members,
            n_agents,
            max_turns,
            with_root,
            with_downstream,
            with_competing_solo,
        );

        let tight_ram = with_competing_solo && rng.chance(1, 2);
        let slice_mb = if tight_ram {
            board_ram_mb.max(solo_ram_mb)
        } else {
            board_ram_mb + solo_ram_mb + 4096
        };
        let engine_ram_mb = if tight_ram && rng.chance(1, 2) {
            board_ram_mb + solo_ram_mb + 2048 // host `WouldBlock` contention!
        } else {
            slice_mb // `PlanCore` PoolCounts contention!
        };

        let mut faults = FaultSchedule {
            inject_torn_wal_on_crash: rng.chance(2, 3),
            ..FaultSchedule::default()
        };
        // Mix recoverable crashes across all seeds; inject permanent failures or cancel in a subset.
        let mode = seed % 10;
        match mode {
            0 => {
                faults.crash_w1_mid_batch = true;
                faults.crash_w3_post_grant_pre_issue = rng.chance(1, 2);
                faults.crash_w7_post_close_pre_publish = true;
            }
            1 => {
                faults.crash_w2a_post_bind_pre_open_all = true;
                faults.crash_w5_post_exit_pre_finish = true;
            }
            2 => {
                faults.crash_w2b_post_bind_pre_open_partial = true;
                faults.crash_w4a_post_issue_no_prompt = true;
            }
            3 => {
                faults.crash_w3_post_grant_pre_issue = true;
                faults.crash_w4a_post_issue_no_prompt = true;
                faults.crash_w5_post_exit_pre_finish = true;
                faults.crash_w7_post_close_pre_publish = true;
            }
            4 => {
                faults.crash_w4b_post_issue_prompt_no_exit = true;
                faults.expect_permanent_failure = true;
            }
            5 => {
                faults.inject_w6_idle_vm_death = true;
                faults.expect_permanent_failure = true;
            }
            6 => {
                faults.inject_cancel_mid_board = true;
            }
            _ => {
                // Random combination of recoverable crashes!
                faults.crash_w1_mid_batch = rng.chance(1, 3);
                faults.crash_w2a_post_bind_pre_open_all = rng.chance(1, 3);
                faults.crash_w2b_post_bind_pre_open_partial =
                    !faults.crash_w2a_post_bind_pre_open_all && rng.chance(1, 3);
                faults.crash_w3_post_grant_pre_issue = rng.chance(1, 2);
                faults.crash_w4a_post_issue_no_prompt = rng.chance(1, 2);
                faults.crash_w5_post_exit_pre_finish = rng.chance(1, 2);
                faults.crash_w7_post_close_pre_publish = rng.chance(1, 2);
            }
        }

        let machine = Rc::new(RefCell::new(SimBoardMachine::new(slice_mb)));
        let mut coord = SimCoordinator::new(
            plan,
            make_engine_cfg(engine_ram_mb),
            Rc::clone(&machine),
            faults,
            rng,
        );
        coord.run_to_completion(500, &format!("lifecycle_seed={seed}"));
        let hits = machine.borrow().windows_hit.clone();
        hits
    }

    #[test]
    fn board_lifecycle_dst_500_seeds() {
        let count = env::var("LAB_SIM_SEEDS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(500);
        assert!(count > 0, "LAB_SIM_SEEDS must be > 0");
        let threads = std::thread::available_parallelism().map_or(4u64, |n| n.get().min(8) as u64);
        let hits_mask = std::sync::atomic::AtomicU32::new(0);
        let failed = lowest_failing_index(count, threads, |seed| {
            let hits = run_one_lifecycle_seed(seed);
            let mut bits = 0u32;
            for w in hits {
                bits |= 1u32 << (w as u32);
            }
            hits_mask.fetch_or(bits, std::sync::atomic::Ordering::Relaxed);
        });
        assert_eq!(failed, None, "board_lifecycle_dst_500_seeds failed at seed {:?}", failed);
        if count >= 50 {
            let mask = hits_mask.load(std::sync::atomic::Ordering::SeqCst);
            for expected in [
                CrashWindow::W1MidStartBatch,
                CrashWindow::W2aPostBindPreOpenAllActive,
                CrashWindow::W2bPostBindPreOpenPartialActive,
                CrashWindow::W3PostGrantPreIssue,
                CrashWindow::W4aPostIssueNoPrompt,
                CrashWindow::W4bPostIssuePromptNoExit,
                CrashWindow::W5PostExitPreFinish,
                CrashWindow::W6UnexpectedIdleVmDeath,
                CrashWindow::W7PostClosePrePublish,
                CrashWindow::CancelMidBoard,
                CrashWindow::TightRamWouldBlock,
                CrashWindow::LatePostWake,
            ] {
                assert!(
                    (mask & (1u32 << (expected as u32))) != 0,
                    "500-seed sweep never exercised {expected:?}!"
                );
            }
        }
    }
}
