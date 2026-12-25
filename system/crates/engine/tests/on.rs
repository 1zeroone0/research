//! No plan ends with one of its computers on, and nobody touches a computer that someone else has on.
use lab_engine::engine::*;
use rules::{NodeSpec, NodeState, PoolCounts, Start};
use std::{collections::BTreeMap, io};

#[derive(Clone, Default)]
struct Wal(Vec<u8>);
impl WalStore for Wal {
    fn read_all(&self) -> io::Result<Vec<u8>> { Ok(self.0.clone()) }
    fn truncate_and_sync(&mut self, len: u64) -> io::Result<()> { self.0.truncate(len as usize); Ok(()) }
    fn append_and_sync(&mut self, b: &[u8]) -> io::Result<()> { self.0.extend_from_slice(b); Ok(()) }
    fn free_bytes(&self) -> io::Result<u64> { Ok(1 << 40) }
}

/// One run per computer (`r{node}`), as in production. Its owner is whoever turned it on last.
#[derive(Default)]
struct Host {
    on: BTreeMap<String, (usize, u64, &'static str)>,
    not_ready: u32,   // launches whose guest never answers
    stop_errors: u32, // stops that fail
    finished: bool,   // all agents have finished what they were asked
    launched: Vec<Launched>,
    stopped: Vec<String>,
    asked: Vec<usize>,
}
impl Host {
    fn after_restart(&self) -> Self { Self { on: self.on.clone(), ..Self::default() } }
}
impl HostAdapter for Host {
    fn probe_state(&mut self, _p: &str) -> io::Result<HostSnapshot> {
        let live_units = self.on.iter().filter(|(_, &(_, _, owner))| owner == "me")
            .map(|(run, &(node, attempt, _))| LiveUnit { node, attempt, worker_epoch: 0, run_name: run.clone() });
        let mut snap = HostSnapshot::default();
        if self.finished {
            let result = ExitManifestDigest { cost_micros: 0, artifact_hash: "h".into() };
            snap.completed_artifacts = live_units.map(|u| ((u.node, u.attempt), result.clone())).collect();
        } else {
            snap.live_units = live_units.collect();
        }
        Ok(snap)
    }
    fn begin_launch(&mut self, l: Launch<'_>) {
        let (node, attempt) = (l.node, l.attempt);
        self.asked.push(node);
        let run_name = format!("r{node:04}");
        let owner = self.on.get(&run_name).map(|&(_, _, owner)| owner);
        let run = match rules::start(owner.is_some(), owner == Some("me"), true) {
            Start::Busy => Err(io::Error::new(io::ErrorKind::ResourceBusy, "someone else has it on")),
            Start::NoRoom => unreachable!(),
            Start::Go | Start::Ours => {
                self.on.insert(run_name.clone(), (node, attempt, "me"));
                if self.not_ready > 0 {
                    self.not_ready -= 1;
                    let _ = self.stop_attempt("", node, attempt);
                    Err(io::Error::other("did not start"))
                } else { Ok(run_name) }
            }
        };
        self.launched.push(Launched { node, attempt, run });
    }
    fn take_launched(&mut self) -> Vec<Launched> { std::mem::take(&mut self.launched) }
    fn stop_attempt(&mut self, _p: &str, node: usize, _a: u64) -> io::Result<()> {
        let run = format!("r{node:04}");
        if self.on.get(&run).is_none_or(|&(_, _, owner)| owner != "me") { return Ok(()); }
        if self.stop_errors > 0 { self.stop_errors -= 1; return Err(io::Error::other("systemctl stop: Connection timed out")); }
        self.on.remove(&run); self.stopped.push(run); Ok(())
    }
}

type E = Engine<Wal, Host, VecMetricsSink>;
fn open(nodes: usize, wal: Wal, host: Host) -> E { try_open(nodes, wal, host).unwrap() }
fn try_open(nodes: usize, wal: Wal, host: Host) -> io::Result<E> {
    let demands = PoolCounts { vm_ram: 1024, claude: 0, codex: 0, agy: 0, inkling: 0 };
    let spec = NodeSpec { parent: None, demands, max_cost_micros: 5 };
    let plan = PlanIndex::from_specs("8888888888888888", vec![spec; nodes]).unwrap();
    let capacity = PoolCounts { vm_ram: 8192, claude: 1, codex: 1, agy: 1, inkling: 1 };
    let cfg = EngineConfig { capacity, budget_cap: 100, max_retries: 1, ..EngineConfig::default() };
    Engine::open(plan, wal, host, VecMetricsSink::default(), cfg, 0)
}
/// `PlanRun::carry_out`. Returns the tick after which the plan ended.
fn carry_out(e: &mut E) -> Option<u64> {
    (1..100).find(|t| {
        e.tick(t * 200).unwrap();
        !e.has_active() && e.is_quiescent()
    })
}

#[test]
fn a_failed_launch_does_not_outlive_its_plan() {
    let mut e = open(1, Wal::default(), Host { not_ready: 2, stop_errors: 4, ..Host::default() });
    assert!(carry_out(&mut e).is_some());
    assert!(matches!(e.core().state(0), NodeState::Failed { .. }));
    assert!(e.host().on.is_empty(), "the plan has ended and {:?} is still on", e.host().on);
}

#[test]
fn a_restart_finds_what_is_still_to_be_stopped() {
    let mut e = open(1, Wal::default(), Host::default());
    e.tick(200).unwrap();
    e.host_mut().stop_errors = 3;
    assert!(!e.on_attempt_failed(0, 1, 0, 3, false, "agent_failed", 300).unwrap());
    e.tick(400).unwrap(); // a stop that fails doesn't end the plan's process
    assert!(matches!(e.core().state(0), NodeState::Active { .. }), "its end isn't logged while it is on");

    // The log tells the next process that the attempt is active, and the run how it ended.
    let mut e = open(1, e.wal().store().clone(), Host { stop_errors: 2, ..e.host().after_restart() });
    assert_eq!(e.active_meta()[&0].run_name.as_deref(), Some("r0000"));
    assert!(!e.on_attempt_failed(0, 1, 0, 3, false, "agent_failed", 500).unwrap());
    assert!(carry_out(&mut e).is_some());
    assert!(matches!(e.core().state(0), NodeState::Failed { .. }));
    assert!(e.host().on.is_empty(), "after the restart {:?} is still on", e.host().on);
}

#[test]
fn a_result_is_not_logged_at_startup_while_its_computer_is_on() {
    let mut e = open(1, Wal::default(), Host::default());
    e.tick(200).unwrap();
    let host = |stop_errors| Host { stop_errors, finished: true, ..e.host().after_restart() };
    let Err(err) = try_open(1, e.wal().store().clone(), host(1)) else { panic!("it is still on") };
    assert!(err.to_string().contains("won't turn off"), "{err}");

    let e = try_open(1, e.wal().store().clone(), host(0)).unwrap(); // systemd starts the plan again
    assert!(matches!(e.core().state(0), NodeState::Published { .. }));
    assert!(e.host().on.is_empty());
}

#[test]
fn a_computer_in_use_is_not_stopped() {
    let mut e = open(2, Wal::default(), Host::default());
    e.tick(200).unwrap();
    e.on_attempt_failed(0, 1, 0, 3, false, "agent_failed", 300).unwrap();
    e.tick(400).unwrap();
    assert_eq!(e.host().stopped, ["r0000"], "only the one whose attempt has ended");
}

#[test]
fn a_computer_that_someone_else_has_on_is_waited_for() {
    let mut host = Host::default();
    host.on.insert("r0000".into(), (0, 9, "another plan"));
    let mut e = open(2, Wal::default(), host);
    for t in 1..=60 { e.tick(t * 200).unwrap(); } // 12 s
    assert_eq!(e.core().state(0), NodeState::Pending, "waiting isn't failing");
    assert!(!e.is_quiescent(), "the plan goes on while it waits");
    assert_eq!(e.retry_counts(), &[0, 0]);
    assert!(matches!(e.core().state(1), NodeState::Active { .. }), "the other computer isn't held up");
    assert_eq!(e.host().asked.iter().filter(|&&n| n == 0).count(), 3, "asked every five seconds");
    assert!(e.host().stopped.is_empty(), "and left alone");

    let mut e = open(2, e.wal().store().clone(), e.host().after_restart());
    assert_eq!(e.retry_counts(), &[0, 0], "nor does replaying the WAL count it");
    e.host_mut().on.remove("r0000"); // the other plan is done with it
    e.tick(20_000).unwrap();
    assert!(matches!(e.core().state(0), NodeState::Active { .. }), "then it is ours");
    assert_eq!(e.host().on["r0000"].2, "me");
}
