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

/// Opens the engine as `run_plan` does. `max_retries` and `stall_timeout_ms` are also what it uses.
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
        stall_timeout_ms: u64::MAX / 4,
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
