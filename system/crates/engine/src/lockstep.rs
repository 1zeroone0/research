//! The live `Engine` held to the reference model in `runner.rs`.
//!
//! The model decides each step from the computers it sees, so where it is stopped and resumed can't
//! matter. `Engine` remembers attempts in a WAL instead. Here both run the same small plan through every
//! history: each request may finish or not, and any computer may die. The coordinator may be down when it
//! happens, die at any WAL append, or be unable to stop or start a computer at first. Afterwards the same
//! computers must have been started, asked and stopped.
//!
//! `coordinate` stands in for `PlanRun::carry_out` in `host/src/run_plan.rs`, and `Outside` for
//! `SystemdHost`: this checks `Engine` and the order in which those two use it, not their code.

use crate::{
    engine::{
        Engine, EngineConfig, ExitManifestDigest, HostAdapter, HostSnapshot, Launch, Launched, LiveUnit,
        MetricsSink, PlanIndex, PlanWal, TerminalFailure, WalStore,
    },
    runner::{next, small_plan, Next, Planned, Seen},
};
use lab_primitives::{io::io_error, schema::RequestState};
use rules::{NodeSpec, NodeState, PoolCounts};
use serde_json::Value;
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet, HashSet},
    io,
    rc::Rc,
};

type World = BTreeMap<String, Seen>;

/// Computers the machine has room for at once.
const ROOM: usize = 2;

fn asked<'a>(s: &'a Seen, agent: &str) -> &'a [RequestState] {
    s.agents.get(agent).map_or(&[], Vec::as_slice)
}

fn works(s: &Seen) -> bool {
    s.agents.values().flatten().any(|r| *r == RequestState::Running)
}

fn complete(p: &Planned, s: &Seen) -> bool {
    p.agents.iter().all(|(a, n)| asked(s, a) == vec![RequestState::Finished; *n])
}

/// Asks each agent that has finished what it was asked for its next request, if it has one.
fn ask(p: &Planned, s: &mut Seen) {
    for (a, n) in &p.agents {
        if asked(s, a).len() < *n && asked(s, a).iter().all(|r| *r == RequestState::Finished) {
            s.agents.entry(a.clone()).or_default().push(RequestState::Running);
        }
    }
}

/// What the model makes of `world`, up to where it can only wait. Returns whether it is done.
fn follow_model(plan: &[Planned], refused: &BTreeSet<String>, world: &mut World) -> bool {
    let mut given_up = BTreeSet::new();
    for _ in 0..100 {
        let full = world.values().filter(|s| s.active).count() == ROOM;
        match next(plan, world, full, &given_up) {
            Next::Create(id) => {
                let new = Seen { run: id.clone(), active: false, agents: BTreeMap::new() };
                assert!(world.insert(id, new).is_none(), "the model made a computer twice");
            }
            Next::Start(run) if refused.contains(&run) => {
                given_up.insert(run);
            }
            Next::Start(run) => world.get_mut(&run).unwrap().active = true,
            Next::Ask(run, agent, _) => {
                let s = world.get_mut(&run).unwrap();
                s.agents.entry(agent).or_default().push(RequestState::Running);
            }
            Next::Stop(run) => world.get_mut(&run).unwrap().active = false,
            Next::Wait => return false,
            Next::Done => return true,
        }
    }
    panic!("the model doesn't end: {world:?}");
}

#[derive(Clone, Copy, Debug)]
enum Fault {
    /// The coordinator dies at one WAL append, just before or just after the record is on the disk, and
    /// is started again. Every launch under way ends there, having come as far as `launches_got`.
    Dies { at_append: usize, record_kept: bool, launches_got: Stage },
    /// One stop fails, this many times.
    StopFails { at_stop: usize, times: usize },
    /// The first computer launched doesn't start at first, then there is no room for it, then it starts.
    LaunchFails,
}

/// How far a launch has come.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Stage {
    NotMade,
    Made,
    On,
}

/// What outlives the coordinator: its WAL and the machine its computers run on.
#[derive(Clone)]
struct Outside {
    plan: Rc<Vec<Planned>>,
    refused: BTreeSet<String>,
    world: World,
    wal: Vec<u8>,
    appends: usize,
    stops: usize,
    fault: Option<Fault>,
    /// The attempts the coordinator knows of. After a restart, those the WAL still has as active.
    attempts: BTreeMap<usize, u64>,
    /// Launches under way, and whether they were already when the coordinator last asked.
    launching: BTreeMap<(usize, u64), bool>,
    /// Launches that were under way when the coordinator died.
    cut_off: usize,
    /// The computer `LaunchFails` picked, and how often it was launched since.
    slow_to_start: Option<(usize, usize)>,
}

impl Outside {
    fn stop(&mut self, run: &str) -> io::Result<()> {
        self.stops += 1;
        if let Some(Fault::StopFails { at_stop, times }) = self.fault {
            if (at_stop..at_stop + times).contains(&self.stops) {
                return Err(io_error("systemctl stop failed"));
            }
        }
        self.world.get_mut(run).unwrap().active = false;
        Ok(())
    }

    /// Makes, starts and first asks a computer, but goes no further than `up_to`.
    fn launch(&mut self, node: usize, up_to: Stage) -> io::Result<String> {
        let p = &self.plan[node];
        if up_to == Stage::NotMade {
            return Err(io_error("cut off"));
        }
        let new = Seen { run: p.id.clone(), active: false, agents: BTreeMap::new() };
        let s = self.world.entry(p.id.clone()).or_insert(new);
        if complete(p, s) || !s.agents.is_empty() || up_to == Stage::Made {
            return Ok(p.id.clone());
        }
        if self.refused.contains(&p.id) {
            return Err(io_error("it did not start"));
        }
        if let Some(Fault::LaunchFails) = self.fault {
            let (picked, launches) = self.slow_to_start.get_or_insert((node, 0));
            if *picked == node {
                *launches += 1;
                match *launches {
                    1 => return Err(io_error("it did not start")),
                    2 => return Err(io::Error::new(io::ErrorKind::WouldBlock, "no room")),
                    _ => self.fault = None,
                }
            }
        }
        s.active = true;
        Ok(p.id.clone())
    }

    /// Leaves every launch under way where the coordinator's death stopped it.
    fn cut_off_launches(&mut self, launches_got: Stage) {
        self.cut_off = self.launching.len();
        for (node, _) in std::mem::take(&mut self.launching).into_keys() {
            let _ = self.launch(node, launches_got);
        }
    }
}

#[derive(Clone)]
struct Shared(Rc<RefCell<Outside>>);

impl WalStore for Shared {
    fn read_all(&self) -> io::Result<Vec<u8>> {
        Ok(self.0.borrow().wal.clone())
    }
    fn truncate_and_sync(&mut self, len: u64) -> io::Result<()> {
        self.0.borrow_mut().wal.truncate(len as usize);
        Ok(())
    }
    fn append_and_sync(&mut self, bytes: &[u8]) -> io::Result<()> {
        let mut o = self.0.borrow_mut();
        o.appends += 1;
        match o.fault {
            Some(Fault::Dies { at_append, record_kept, .. }) if at_append == o.appends => {
                if record_kept {
                    o.wal.extend_from_slice(bytes);
                }
                Err(io_error("the coordinator died"))
            }
            _ => {
                o.wal.extend_from_slice(bytes);
                Ok(())
            }
        }
    }
    fn free_bytes(&self) -> io::Result<u64> {
        Ok(u64::MAX)
    }
}

impl HostAdapter for Shared {
    fn probe_state(&mut self, _plan_id: &str) -> io::Result<HostSnapshot> {
        let o = self.0.borrow();
        let mut snap = HostSnapshot::default();
        for (&node, &attempt) in &o.attempts {
            let p = &o.plan[node];
            let Some(s) = o.world.get(&p.id) else { continue };
            if s.active || works(s) {
                let run_name = s.run.clone();
                snap.live_units.push(LiveUnit { node, attempt, worker_epoch: 0, run_name });
            } else if !s.agents.is_empty() && complete(p, s) {
                let result = ExitManifestDigest { cost_micros: 0, artifact_hash: p.id.clone() };
                snap.completed_artifacts.insert((node, attempt), result);
            }
        }
        Ok(snap)
    }
    fn probe_terminal_failures(
        &mut self,
        _plan_id: &str,
    ) -> io::Result<BTreeMap<(usize, u64), TerminalFailure>> {
        let o = self.0.borrow();
        let ended_badly = |(&node, &attempt): (&usize, &u64)| {
            let p = &o.plan[node];
            let s = o.world.get(&p.id)?;
            let ended = !s.active && !works(s) && !s.agents.is_empty() && !complete(p, s);
            let failure = TerminalFailure { reason: "agent_failed_or_unknown".into(), cost_micros: 0 };
            ended.then_some(((node, attempt), failure))
        };
        Ok(o.attempts.iter().filter_map(ended_badly).collect())
    }
    fn begin_launch(&mut self, launch: Launch<'_>) {
        let mut o = self.0.borrow_mut();
        o.attempts.insert(launch.node, launch.attempt);
        // Every other computer comes up at once, and the rest only when asked about a second time.
        o.launching.insert((launch.node, launch.attempt), launch.node % 2 == 0);
    }
    fn take_launched(&mut self) -> Vec<Launched> {
        let o = &mut *self.0.borrow_mut();
        let mut ended = Vec::new();
        for ((node, attempt), was_asked) in std::mem::take(&mut o.launching) {
            if !was_asked {
                o.launching.insert((node, attempt), true);
                continue;
            }
            let run = o.launch(node, Stage::On);
            if run.is_ok() {
                let p = &o.plan[node];
                ask(p, o.world.get_mut(&p.id).unwrap());
            }
            ended.push(Launched { node, attempt, run });
        }
        ended
    }
    fn stop_attempt(&mut self, _: &str, node: usize, _: u64) -> io::Result<()> {
        let mut o = self.0.borrow_mut();
        let run = o.plan[node].id.clone();
        if o.world.get(&run).is_some_and(|s| s.active) {
            o.stop(&run)?;
        }
        Ok(())
    }
}

struct NoMetrics;
impl MetricsSink for NoMetrics {
    fn emit(&mut self, _event: Value) {}
}

type LiveEngine = Engine<Shared, Shared, NoMetrics>;

fn index(plan: &[Planned]) -> PlanIndex {
    let node = |id: &String| plan.iter().position(|p| p.id == *id).unwrap();
    let demands = PoolCounts { vm_ram: 1024, claude: 0, codex: 0, agy: 0, inkling: 0 };
    let spec = |p: &Planned| NodeSpec {
        parent: p.parent.as_ref().map(node),
        demands,
        max_cost_micros: 0,
    };
    let mut index = PlanIndex::from_specs("0123456789abcdef", plan.iter().map(spec).collect()).unwrap();
    index.computer_ids = plan.iter().map(|p| p.id.clone()).collect();
    index
}

/// Opens the engine as `run_plan` does. `max_retries` is also what it uses.
fn open(outside: &Shared, plan: &PlanIndex) -> io::Result<LiveEngine> {
    let known = PlanWal::inspect_existing_locked(outside, plan)?.map(|w| w.active_meta);
    outside.0.borrow_mut().attempts =
        known.into_iter().flatten().map(|(node, m)| (node, m.attempt)).collect();
    let config = EngineConfig {
        capacity: PoolCounts {
            vm_ram: 1024 * ROOM as u64,
            claude: 1,
            codex: 1,
            agy: 1,
            inkling: 1,
        },
        max_retries: 1,
        ..EngineConfig::default()
    };
    Engine::open(plan.clone(), outside.clone(), outside.clone(), NoMetrics, config, 1)
}

/// `PlanRun::carry_out`, up to where it can only wait. Returns whether it is done.
fn coordinate(engine: &mut LiveEngine, outside: &Shared) -> io::Result<bool> {
    for round in 1..100 {
        let now_ms = round * 1000;
        engine.tick(now_ms)?;
        if engine.is_done() || (!engine.has_active() && engine.is_quiescent()) {
            return Ok(true);
        }
        let mut ended = Vec::new();
        for (&node, meta) in engine.active_meta() {
            let Some(run) = &meta.run_name else { continue };
            let o = &mut *outside.0.borrow_mut();
            let (p, s) = (&o.plan[node], o.world.get_mut(run).unwrap());
            if s.active {
                ask(p, s);
            }
            if !works(s) {
                ended.push((node, meta.attempt, s.clone(), complete(p, s)));
            }
        }
        let stopped: Vec<bool> =
            ended.iter().map(|(.., s, _)| outside.0.borrow_mut().stop(&s.run).is_ok()).collect();
        for ((node, attempt, s, whole), stopped) in ended.iter().zip(stopped) {
            if s.active && !stopped {
                continue; // tried again the next time round
            }
            if *whole {
                engine.on_completion(*node, *attempt, 0, 0, s.run.clone(), now_ms)?;
            } else {
                engine.on_attempt_failed(*node, *attempt, 0, 0, false, "agent_failed", now_ms)?;
            }
        }
        let is_pending = |(node, _)| engine.core().state(node) == NodeState::Pending;
        let launching = !engine.launching().is_empty()
            || outside.0.borrow().slow_to_start.is_some_and(is_pending);
        if ended.is_empty() && !launching && engine.pending_releases().is_empty() {
            return Ok(false);
        }
    }
    panic!("the engine doesn't come to rest: {:?}", outside.0.borrow().world);
}

/// Every change the world can make by itself: a request ends, or a computer dies. `Failed` is left out:
/// here nothing tells it from `Unknown`.
fn events(world: &World) -> Vec<(String, World)> {
    let mut all = Vec::new();
    for (id, s) in world {
        for (agent, _) in s.agents.iter().filter(|(_, r)| r.last() == Some(&RequestState::Running)) {
            for end in [RequestState::Finished, RequestState::Unknown] {
                let mut w = world.clone();
                let what = format!("{agent} in {id} ended {end:?}");
                *w.get_mut(id).unwrap().agents.get_mut(agent).unwrap().last_mut().unwrap() = end;
                all.push((what, w));
            }
        }
        if s.active {
            let mut w = world.clone();
            w.get_mut(id).unwrap().active = false;
            all.push((format!("{id} died"), w));
        }
    }
    all
}

/// Fails, naming what the engine did otherwise than the model.
fn compare(model: &(World, bool), engine: &(World, bool), when: &str) {
    for id in model.0.keys().chain(engine.0.keys()) {
        let started = |w: &World| w.get(id).is_some_and(|s| !s.agents.is_empty());
        let (m, e) = (started(&model.0), started(&engine.0));
        assert!(m || !e, "the engine started {id} but the model doesn't: {when}");
        assert!(e || !m, "the model started {id} but the engine doesn't: {when}");
        let (Some(m), Some(e)) = (model.0.get(id), engine.0.get(id)) else {
            panic!("only one of the engine and the model made {id}: {when}");
        };
        assert!(m.active || !e.active, "the engine left {id} on: {when}");
        assert!(e.active || !m.active, "the engine stopped {id} too early: {when}");
        assert_eq!(m.agents, e.agents, "the engine asked {id} something else: {when}");
    }
    assert_eq!(model.1, engine.1, "the engine and the model disagree on being done: {when}");
}

/// Runs the engine and the model through every history, with each single fault at every step.
#[test]
fn the_engine_does_what_the_model_does_in_every_history() {
    let plan = Rc::new(small_plan());
    let index = index(&plan);
    let (mut steps, mut faults) = (0, 0);
    for refused in [&[][..], &["b"], &["d"]] {
        let refused: BTreeSet<String> = refused.iter().map(|s| (*s).to_owned()).collect();
        let new = Outside {
            plan: Rc::clone(&plan),
            refused: refused.clone(),
            world: World::new(),
            wal: Vec::new(),
            appends: 0,
            stops: 0,
            fault: None,
            attempts: BTreeMap::new(),
            launching: BTreeMap::new(),
            cut_off: 0,
            slow_to_start: None,
        };
        let first = ("the plan began".to_owned(), World::new());
        let (mut unexplored, mut known) = (vec![(new, first)], HashSet::new());
        while let Some((before, (what, after))) = unexplored.pop() {
            let mut expected = after.clone();
            let done = follow_model(&plan, &refused, &mut expected);
            let expected = (expected, done);

            // The coordinator is up when it happens.
            let mut run = |fault: Option<Fault>| {
                let outside = Shared(Rc::new(RefCell::new(before.clone())));
                let mut engine = open(&outside, &index).unwrap();
                {
                    let mut o = outside.0.borrow_mut();
                    (o.world, o.appends, o.stops, o.fault) = (after.clone(), 0, 0, fault);
                }
                let mut finished = coordinate(&mut engine, &outside);
                drop(engine);
                if finished.is_err() {
                    let mut o = outside.0.borrow_mut();
                    if let Some(Fault::Dies { launches_got, .. }) = o.fault.take() {
                        o.cut_off_launches(launches_got);
                    }
                    drop(o);
                    finished = coordinate(&mut open(&outside, &index).unwrap(), &outside);
                }
                let o = outside.0.borrow().clone();
                let when = format!("{what}, fault: {fault:?}, before: {:?}", before.world);
                compare(&expected, &(o.world.clone(), finished.unwrap()), &when);
                faults += usize::from(fault.is_some());
                o
            };
            let up = run(None);
            for (at_append, record_kept) in
                (1..=up.appends).flat_map(|n| [(n, false), (n, true)])
            {
                let dies = |launches_got| Some(Fault::Dies { at_append, record_kept, launches_got });
                if run(dies(Stage::NotMade)).cut_off > 0 {
                    run(dies(Stage::Made));
                    run(dies(Stage::On));
                }
            }
            for (at_stop, times) in (1..=up.stops).flat_map(|n| [(n, 1), (n, 2)]) {
                run(Some(Fault::StopFails { at_stop, times }));
            }
            run(Some(Fault::LaunchFails));

            // The coordinator is down when it happens, and learns of it on starting.
            let down = Shared(Rc::new(RefCell::new(Outside { world: after, ..before.clone() })));
            let finished = coordinate(&mut open(&down, &index).unwrap(), &down).unwrap();
            let world = down.0.borrow().world.clone();
            compare(&expected, &(world, finished), &format!("{what} while the coordinator was down"));

            steps += 1;
            if known.insert(up.world.clone()) {
                unexplored.extend(events(&up.world).into_iter().map(|e| (up.clone(), e)));
            }
        }
    }
    println!("{steps} steps, {faults} faults");
    assert!(steps > 1000 && faults > steps, "the search ended early");
}

// ============================================================================
// rsc-board/1 Small Exhaustive 602-Schedule Gate + Live BoardCore Lockstep
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum PeerPhase {
    Idle,
    Running,
    Sent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct PeerAbs {
    phase: PeerPhase,
    g: u8,
    f: u8,
    p: u8,
    w: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ExploreStats {
    states: usize,
    edges: usize,
    leaves: usize,
    paths: u64,
    max_len: usize,
    swallowed_late_posts: usize,
}

fn explore_two_peer_board(mutant_finish_to_head: bool) -> ExploreStats {
    type State = (PeerAbs, PeerAbs);
    fn walk(
        s: State,
        mutant: bool,
        memo: &mut BTreeMap<State, (u64, usize)>,
        edges: &mut usize,
        leaves: &mut usize,
        swallowed: &mut usize,
    ) -> (u64, usize) {
        if let Some(&cached) = memo.get(&s) {
            return cached;
        }
        let mut out: Vec<(u64, usize)> = Vec::new();
        for i in 0..2 {
            let (me, other) = if i == 0 { (s.0, s.1) } else { (s.1, s.0) };
            assert!(me.f <= me.g && me.g <= me.p && me.p <= 2);
            let pair = |next_me: PeerAbs, next_other: PeerAbs| -> State {
                if i == 0 {
                    (next_me, next_other)
                } else {
                    (next_other, next_me)
                }
            };
            if me.phase == PeerPhase::Running {
                // Cross-post once to peer.
                let mut nm = me;
                nm.phase = PeerPhase::Sent;
                let mut no = other;
                no.p += 1;
                out.push(walk(pair(nm, no), mutant, memo, edges, leaves, swallowed));
            }
            if me.phase != PeerPhase::Idle {
                // Finish with or without sending.
                let new_e = if mutant { me.p } else { me.g };
                // Independently count finish edges that swallow an eligible late post with credit left.
                if me.p > me.g && me.w > 0 && new_e >= me.p {
                    *swallowed += 1;
                }
                let nm = PeerAbs {
                    phase: PeerPhase::Idle,
                    g: new_e,
                    f: new_e,
                    p: me.p,
                    w: me.w,
                };
                out.push(walk(pair(nm, other), mutant, memo, edges, leaves, swallowed));
            } else if me.w > 0 && me.p > me.f {
                let nm = PeerAbs {
                    phase: PeerPhase::Running,
                    g: me.p,
                    f: me.f,
                    p: me.p,
                    w: me.w - 1,
                };
                out.push(walk(pair(nm, other), mutant, memo, edges, leaves, swallowed));
            }
        }
        *edges += out.len();
        if out.is_empty() {
            *leaves += 1;
            let res = (1, 0);
            memo.insert(s, res);
            res
        } else {
            let paths: u64 = out.iter().map(|(n, _)| *n).sum();
            let max_len = 1 + out.iter().map(|(_, d)| *d).max().unwrap();
            let res = (paths, max_len);
            memo.insert(s, res);
            res
        }
    }

    let init = PeerAbs {
        phase: PeerPhase::Running,
        g: 0,
        f: 0,
        p: 0,
        w: 1,
    };
    let mut memo = BTreeMap::new();
    let (mut edges, mut leaves, mut swallowed) = (0, 0, 0);
    let (paths, max_len) = walk(
        (init, init),
        mutant_finish_to_head,
        &mut memo,
        &mut edges,
        &mut leaves,
        &mut swallowed,
    );
    ExploreStats {
        states: memo.len(),
        edges,
        leaves,
        paths,
        max_len,
        swallowed_late_posts: swallowed,
    }
}

#[test]
fn board_602_exhaustive_schedule_gate_and_live_core_lockstep() {
    use rules::board::{
        BoardCore, BoardMode, ChannelSpec, CloseReason, MemberSpec, PostResult,
        MAX_BODY_BYTES, MAX_CALLS_PER_MEMBER, MAX_FRESH_POSTS_PER_MEMBER,
    };

    // 1. Exact abstraction gate from final-v1-spec.md Section 5.
    let good = explore_two_peer_board(false);
    assert_eq!(
        good,
        ExploreStats {
            states: 84,
            edges: 138,
            leaves: 11,
            paths: 602,
            max_len: 10,
            swallowed_late_posts: 0,
        },
        "correct 2-peer schedule space must match 84/138/11/602/10 with 0 swallowed late posts"
    );

    let bad = explore_two_peer_board(true);
    assert_eq!(
        bad,
        ExploreStats {
            states: 94,
            edges: 128,
            leaves: 18,
            paths: 86,
            max_len: 10,
            swallowed_late_posts: 20,
        },
        "mutant F=G=P schedule space must match 94/128/18/86/10 with 20 swallowed late posts"
    );

    // 2. Drive the REAL production `rules::board::BoardCore` across every reachable state of
    //    the exact same 2-peer board and verify 1-to-1 equivalence with the 84/138/11/602/10 graph.
    let channels = vec![
        ChannelSpec {
            from: 0,
            to_mask: 0b10,
            wake_mask: 0b10,
            has_allowlist: false,
            allow_start: 0,
            allow_len: 0,
        },
        ChannelSpec {
            from: 1,
            to_mask: 0b01,
            wake_mask: 0b01,
            has_allowlist: false,
            allow_start: 0,
            allow_len: 0,
        },
    ];
    let members = vec![
        MemberSpec { max_requests: 2, agents_start: 0, agents_len: 1 },
        MemberSpec { max_requests: 2, agents_start: 1, agents_len: 1 },
    ];
    let mut root_core = BoardCore::new(
        1,
        BoardMode::KvmLive,
        channels,
        members,
        vec![2, 2],
        vec![],
        MAX_FRESH_POSTS_PER_MEMBER,
        MAX_CALLS_PER_MEMBER,
        MAX_BODY_BYTES,
    )
    .unwrap();
    assert!(root_core.grant_opening_batch(1));
    assert!(root_core.issue(1, 0, 1, 0));
    assert!(root_core.issue(1, 1, 1, 0));

    let project_abs = |core: &BoardCore, sent: [bool; 2]| -> (PeerAbs, PeerAbs) {
        let mk = |m: usize| {
            let st = core.member_state(m);
            let p = core.visible_count(m, u64::MAX) as u8;
            let phase = if st.active_turn == 0 {
                PeerPhase::Idle
            } else if sent[m] {
                PeerPhase::Sent
            } else {
                PeerPhase::Running
            };
            PeerAbs {
                phase,
                g: st.granted_p as u8,
                f: st.finished_p as u8,
                p,
                w: (2 - st.completed_turns) as u8,
            }
        };
        (mk(0), mk(1))
    };

    type State = (PeerAbs, PeerAbs);
    let mut memo: BTreeMap<State, (u64, usize)> = BTreeMap::new();
    let (mut edges, mut leaves, mut swallowed) = (0usize, 0usize, 0usize);

    fn walk_real(
        core: &BoardCore,
        sent: [bool; 2],
        next_key: u64,
        project_abs: &dyn Fn(&BoardCore, [bool; 2]) -> State,
        memo: &mut BTreeMap<State, (u64, usize)>,
        edges: &mut usize,
        leaves: &mut usize,
        swallowed: &mut usize,
    ) -> (u64, usize) {
        let abs = project_abs(core, sent);
        if let Some(&cached) = memo.get(&abs) {
            return cached;
        }
        let mut out: Vec<(u64, usize)> = Vec::new();
        for m in 0..2 {
            let st = core.member_state(m);
            let p_before = core.visible_count(m, u64::MAX);
            assert!(
                st.finished_p <= st.granted_p && st.granted_p <= p_before,
                "3-watermark invariant violated: F={} G={} P={}",
                st.finished_p,
                st.granted_p,
                p_before
            );
            if st.active_turn > 0 && !sent[m] {
                let mut next_core = core.clone();
                let res = next_core
                    .call_post(1, m, st.active_turn, m, next_key, (next_key as u128, m as u128), 8)
                    .unwrap();
                assert!(matches!(res, PostResult::Fresh { .. }));
                let mut next_sent = sent;
                next_sent[m] = true;
                out.push(walk_real(
                    &next_core,
                    next_sent,
                    next_key + 1,
                    project_abs,
                    memo,
                    edges,
                    leaves,
                    swallowed,
                ));
            }
            if st.active_turn > 0 {
                let mut next_core = core.clone();
                let rem_before = 2 - st.completed_turns;
                assert!(next_core.finish(1, m, st.active_turn, true));
                let st_after = next_core.member_state(m);
                assert_eq!(
                    st_after.finished_p, st.granted_p,
                    "skipped_cut: BoardCore::finish moved F from {} to {} instead of G={}",
                    st.finished_p, st_after.finished_p, st.granted_p
                );
                if p_before > st.granted_p && rem_before > 0 && !next_core.is_member_ready(m) {
                    *swallowed += 1;
                    panic!("skipped_cut: BoardCore::finish swallowed eligible late post for member {m}");
                }
                let mut next_sent = sent;
                next_sent[m] = false;
                out.push(walk_real(
                    &next_core,
                    next_sent,
                    next_key,
                    project_abs,
                    memo,
                    edges,
                    leaves,
                    swallowed,
                ));
            } else if core.is_member_ready(m) {
                let mut next_core = core.clone();
                let t = next_core.grant_member(1, m).expect("ready member must grant");
                assert!(next_core.issue(1, m, t, 0));
                let mut next_sent = sent;
                next_sent[m] = false;
                out.push(walk_real(
                    &next_core,
                    next_sent,
                    next_key,
                    project_abs,
                    memo,
                    edges,
                    leaves,
                    swallowed,
                ));
            }
        }
        *edges += out.len();
        if out.is_empty() {
            // Every terminal state MUST accept Close(Normal) cleanly!
            let mut closing = core.clone();
            assert!(closing.close(1, CloseReason::Normal), "terminal state refused Close(Normal)");
            *leaves += 1;
            let res = (1, 0);
            memo.insert(abs, res);
            res
        } else {
            // Non-terminal states MUST refuse Close(Normal)!
            let mut closing = core.clone();
            assert!(!closing.close(1, CloseReason::Normal), "non-terminal state allowed Close(Normal)");
            let paths: u64 = out.iter().map(|(n, _)| *n).sum();
            let max_len = 1 + out.iter().map(|(_, d)| *d).max().unwrap();
            let res = (paths, max_len);
            memo.insert(abs, res);
            res
        }
    }

    let (paths, max_len) = walk_real(
        &root_core,
        [false, false],
        1,
        &project_abs,
        &mut memo,
        &mut edges,
        &mut leaves,
        &mut swallowed,
    );
    assert_eq!(
        ExploreStats {
            states: memo.len(),
            edges,
            leaves,
            paths,
            max_len,
            swallowed_late_posts: swallowed,
        },
        good,
        "real BoardCore reachable schedule graph diverged from 84/138/11/602/10"
    );

    // 3. Unmemoized concrete history lockstep: walk ALL 602 concrete maximal schedules
    //    (1,563 concrete history prefixes, 1,562 edges, 602 leaves) comparing the abstract model
    //    and real `BoardCore` successor sets side-by-side at every single history!
    fn abs_enabled(abs: (PeerAbs, PeerAbs)) -> Vec<(usize, &'static str)> {
        let peers = [abs.0, abs.1];
        let mut acts = Vec::new();
        for m in 0..2 {
            let p = peers[m];
            if p.phase == PeerPhase::Running {
                acts.push((m, "post"));
            }
            if p.phase == PeerPhase::Running || p.phase == PeerPhase::Sent {
                acts.push((m, "finish"));
            } else if p.w > 0 && p.p > p.f {
                acts.push((m, "grant"));
            }
        }
        acts
    }

    fn walk_concrete(
        core: &BoardCore,
        sent: [bool; 2],
        next_key: u64,
        project_abs: &dyn Fn(&BoardCore, [bool; 2]) -> State,
        prefixes: &mut usize,
        concrete_edges: &mut usize,
        concrete_leaves: &mut usize,
    ) {
        *prefixes += 1;
        let abs = project_abs(core, sent);
        let mut real_acts = Vec::new();
        for m in 0..2 {
            let st = core.member_state(m);
            if st.active_turn > 0 && !sent[m] {
                real_acts.push((m, "post"));
            }
            if st.active_turn > 0 {
                real_acts.push((m, "finish"));
            } else if core.is_member_ready(m) {
                real_acts.push((m, "grant"));
            }
        }
        assert_eq!(
            real_acts,
            abs_enabled(abs),
            "enabled transition set mismatch between abstract model and real BoardCore"
        );
        if real_acts.is_empty() {
            let mut closing = core.clone();
            assert!(closing.close(1, CloseReason::Normal));
            *concrete_leaves += 1;
            return;
        }
        for (m, kind) in real_acts {
            *concrete_edges += 1;
            let mut next_core = core.clone();
            let mut next_sent = sent;
            let mut nk = next_key;
            match kind {
                "post" => {
                    let st = core.member_state(m);
                    let res = next_core
                        .call_post(1, m, st.active_turn, m, next_key, (next_key as u128, m as u128), 8)
                        .unwrap();
                    assert!(matches!(res, PostResult::Fresh { .. }));
                    next_sent[m] = true;
                    nk += 1;
                }
                "finish" => {
                    let st = core.member_state(m);
                    assert!(next_core.finish(1, m, st.active_turn, true));
                    next_sent[m] = false;
                }
                "grant" => {
                    let t = next_core.grant_member(1, m).unwrap();
                    assert!(next_core.issue(1, m, t, 0));
                    next_sent[m] = false;
                }
                _ => unreachable!(),
            }
            walk_concrete(
                &next_core,
                next_sent,
                nk,
                project_abs,
                prefixes,
                concrete_edges,
                concrete_leaves,
            );
        }
    }

    let (mut prefixes, mut concrete_edges, mut concrete_leaves) = (0usize, 0usize, 0usize);
    walk_concrete(
        &root_core,
        [false, false],
        1,
        &project_abs,
        &mut prefixes,
        &mut concrete_edges,
        &mut concrete_leaves,
    );
    assert_eq!(prefixes, 1_563, "concrete history prefixes must equal 1563");
    assert_eq!(concrete_edges, 1_562, "concrete history edges must equal 1562");
    assert_eq!(concrete_leaves, 602, "concrete maximal schedules must equal 602");
}
