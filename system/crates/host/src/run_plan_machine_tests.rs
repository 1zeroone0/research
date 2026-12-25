//! Whole plans, on a machine where lab-host dies, commands fail and two plans want the same computer.

use super::*;
use crate::{
    roots::LAB_STATE_ROOT,
    test_machine::{be_a_child, definition, Machine},
};
use lab_primitives::schema::computer_id;
use std::os::fd::AsRawFd;

const PLAN: &str = "aaaaaaaaaaaaaaaa";
const OTHER_PLAN: &str = "bbbbbbbbbbbbbbbb";

/// The units of a computer that is ready for its agents.
const WHILE_ON: [&str; 5] =
    ["computer@r0001", "net@r0001", "queue@r0001.socket", "share@r0001", "trace@r0001.socket"];

#[test]
#[ignore = "a process that the other tests start"]
fn child() {
    be_a_child(|words| match words {
        ["run", plan] => {
            let path = format!("{LAB_STATE_ROOT}/plans/{plan}.json");
            let mut run = PlanRun::open(&path)?;
            run.carry_out()?;
            Ok(format!("{} finished", run.count_finished().1))
        }
        ["claim-on-a-full-disk", run, plan] => {
            // SAFETY: plain values. From here on this process can't add a byte to any file.
            unsafe {
                libc::signal(libc::SIGXFSZ, libc::SIG_IGN);
                libc::setrlimit(libc::RLIMIT_FSIZE, &libc::rlimit { rlim_cur: 0, rlim_max: 0 });
            }
            let owner = PlanOwner { plan_id: (*plan).to_owned(), node: 0, attempt: 1 };
            PlanOwner::replace(&Path::new(LAB_STATE_ROOT).join("runs").join(run), Some(&owner))?;
            Ok("claimed".to_owned())
        }
        ["seal", run] => Ok(match seal(run) {
            Err(e) if e.kind() == io::ErrorKind::ResourceBusy => "it is on".to_owned(),
            sealed => format!("sealed {}", sealed?.is_some()),
        }),
        ["lab", rest @ ..] => {
            let args: Vec<String> = rest.iter().map(|w| (*w).to_owned()).collect();
            lab::dispatch_lab_cli(&args).map(|()| "done".to_owned())
        }
        _ => Err(io_error(format!("not something to do: {words:?}"))),
    });
}

fn does(m: &Machine, what: &str) {
    let said = m.lab_host(what);
    assert!(said.ok, "{what}: {}", said.text);
}

/// Like `finishes`, but gives up on a plan that waits for ever.
fn finishes_in_time(m: &Machine, plan: &str, computers: usize) {
    let mut host = m.spawn_lab_host(&format!("run {plan}"));
    let began = std::time::Instant::now();
    while host.try_wait().unwrap().is_none() && began.elapsed() < Duration::from_secs(10) {
        thread::sleep(Duration::from_millis(10));
    }
    let _ = host.kill();
    let out = host.wait_with_output().unwrap();
    let text = String::from_utf8_lossy(&[out.stdout, out.stderr].concat()).into_owned();
    let wal = m.read(&format!("srv/lab/plans/{plan}.wal"));
    assert!(
        text.contains(&format!("said: {computers} finished")),
        "the plan didn't finish {computers}: {text}\n{}",
        &wal[wal.len().saturating_sub(1500)..]
    );
}

/// For `rules`: someone turns r0001 off again once the plan has been told twice that it is on for them.
const IS_GIVEN_BACK: &str = r#"before() { case "$line" in *list-units*)
    [ -e gave ] || [ "$(grep -c '"reason":"busy"' srv/lab/plans/aaaaaaaaaaaaaaaa.wal)" -lt 2 ] ||
        { touch gave; other_lab_host lab stop r0001; };; esac; }"#;

/// A machine with two plans of the same single computer, whose agent gets two requests.
fn machine() -> Machine {
    let m = Machine::new(module_path!());
    let computer = definition(1, 2);
    for id in [PLAN, OTHER_PLAN] {
        let plan = json!({"id": id, "name": "test", "computers": {computer_id(&computer): computer}});
        m.write(&format!("srv/lab/plans/{id}.json"), &plan.to_string());
    }
    m
}

fn finishes(m: &Machine, plan: &str, computers: usize) {
    let said = m.lab_host(&format!("run {plan}"));
    assert!(said.ok && said.text.contains(&format!("said: {computers} finished")), "{}", said.text);
}

fn is_at_rest(m: &Machine) {
    m.check();
    let on = m.list("on");
    assert!(on.is_empty(), "the plan ended and left on {on:?}");
    let sockets = m.list("run/lab");
    assert!(sockets.is_empty(), "the plan ended and left the sockets of {sockets:?}");
}

/// Kills lab-host at each command it runs, just before and, if it has one, just after its effect.
#[test]
fn wherever_lab_host_dies_the_plan_goes_on() {
    let m = machine();
    finishes(&m, PLAN, 1);
    is_at_rest(&m);
    assert_eq!(m.read("asked"), "r0001-a-1\nr0001-a-2\n");
    let commands: Vec<String> = m.read("log").lines().map(str::to_owned).collect();
    assert!(commands.len() > 20, "{commands:?}");

    let only_reads = |command: &str| {
        ["systemctl list-", "systemctl show ", "systemctl -q is-active ", "busctl get-property "]
            .iter()
            .any(|c| command.starts_with(c))
    };
    let deaths: Vec<(usize, &str)> = (1..=commands.len())
        .flat_map(|n| [(n, "before"), (n, "after")])
        .filter(|&(n, when)| when == "before" || !only_reads(&commands[n - 1]))
        .collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    side_by_side(&[(); 8], |()| {
        while let Some(&(n, when)) = deaths.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
            let at = format!("died {when} {}", commands[n - 1]);
            let m = machine();
            m.write("rules", &format!("{when}() {{ [ \"$nth\" != {n} ] || die; }}"));
            assert!(!m.lab_host(&format!("run {PLAN}")).ok, "{at}: it lived");
            m.write("rules", "");
            let said = m.lab_host(&format!("run {PLAN}"));
            assert!(said.ok, "{at}: {}", said.text);
            is_at_rest(&m);
            // Dying before the computer was whole costs its number.
            let runs = m.list("srv/lab/runs");
            assert_eq!(runs.len(), 1, "{at}: one computer was made more than once: {runs:?}");
            let asked = m.read("asked").replace(&runs[0], "r0001");
            // Whether a request that was cut off reached the agent can't be known, so it isn't repeated.
            let cut_off = commands[n - 1].starts_with("systemd-run");
            let whole = asked == "r0001-a-1\nr0001-a-2\n" && said.text.contains("said: 1 finished");
            assert!(whole || cut_off, "{at}: {asked} {}", said.text);
            assert!("r0001-a-1\nr0001-a-2\n".starts_with(&asked), "{at}: asked again: {asked}");
        }
    });
}

/// The part of the test above that concerns stopping, which takes a moment only.
#[test]
fn a_stop_that_was_cut_off_is_finished() {
    for when in ["before", "after"] {
        let m = machine();
        m.write("rules", &format!(r#"{when}() {{ case "$line" in *"stop computer@"*) die;; esac; }}"#));
        assert!(!m.lab_host(&format!("run {PLAN}")).ok, "it lived");
        m.write("rules", "");
        finishes(&m, PLAN, 1);
        is_at_rest(&m);
    }
}

#[test]
fn a_computer_that_another_plan_works_in_is_left_alone() {
    // The first plan dies while its computer is on, before anything was asked.
    let first_dies = |m: &Machine| {
        m.write("rules", r#"after() { case "$line" in *"start share@"*) die;; esac; }"#);
        assert!(!m.lab_host(&format!("run {PLAN}")).ok);
        m.write("rules", "");
        assert_eq!(m.list("on"), WHILE_ON);
    };
    let is_untouched = |m: &Machine| {
        let (on, asked) = (m.list("on"), m.read("asked"));
        let other_wal = m.read(&format!("srv/lab/plans/{OTHER_PLAN}.wal"));
        assert!(
            on == WHILE_ON && asked.is_empty() && !other_wal.contains("\"type\":\"bind_run\""),
            "a plan used a computer that another plan works in: on {on:?}, asked {asked:?}"
        );
    };
    // The other plan waits without touching the computer until the first plan finishes, then uses the result.
    struct KillOnDrop(Option<std::process::Child>);
    impl Drop for KillOnDrop {
        fn drop(&mut self) {
            if let Some(mut c) = self.0.take() {
                let _ = c.kill();
                let _ = c.wait();
            }
        }
    }
    let waits_then_uses = |m: &Machine| {
        let wal = format!("srv/lab/plans/{OTHER_PLAN}.wal");
        let mut other = KillOnDrop(Some(m.spawn_lab_host(&format!("run {OTHER_PLAN}"))));
        let start = std::time::Instant::now();
        loop {
            let text = m.read(&wal);
            let done = other.0.as_mut().unwrap().try_wait().unwrap().is_some();
            if text.contains("\"reason\":\"busy\"")
                || text.contains("\"type\":\"bind_run\"")
                || done
                || start.elapsed() > Duration::from_secs(5)
            {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        is_untouched(m);
        assert!(
            other.0.as_mut().unwrap().try_wait().unwrap().is_none(),
            "the other plan ended instead of waiting for {PLAN}"
        );
        finishes(m, PLAN, 1);
        let out = other.0.take().unwrap().wait_with_output().unwrap();
        let text = String::from_utf8_lossy(&[out.stdout, out.stderr].concat()).into_owned();
        assert!(
            out.status.success() && text.contains("said: 1 finished"),
            "other plan after {PLAN} finished: {text}"
        );
        assert_eq!(m.read("asked"), "r0001-a-1\nr0001-a-2\n");
        is_at_rest(m);
    };
    let m = machine();
    first_dies(&m);
    waits_then_uses(&m);

    // The other plan may also die while it tries, and then find the computer on when it starts again.
    let m = machine();
    first_dies(&m);
    m.write("rules", r#"before() { case "$line" in *list-units*) [ -e srv/lab/plans/bbbbbbbbbbbbbbbb.wal ] &&
        grep -q '"type":"admit"' srv/lab/plans/bbbbbbbbbbbbbbbb.wal && die;; esac; }"#);
    assert!(!m.lab_host(&format!("run {OTHER_PLAN}")).ok);
    m.write("rules", "");
    waits_then_uses(&m);
}

#[test]
fn a_claim_that_was_cut_off_is_no_claim() {
    let m = machine();
    fs::create_dir(m.path("srv/lab/runs/r0001")).unwrap();
    assert!(!m.lab_host(&format!("claim-on-a-full-disk r0001 {PLAN}")).ok);
    let run_dir = m.path("srv/lab/runs/r0001");
    let read = PlanOwner::read(&run_dir);
    assert!(
        matches!(read, Ok(None)),
        "a claim that was cut off is still there: {read:?}"
    );
}

/// `share@` is what lets agents read each other's conversations. It fails once each time.
#[test]
fn no_agent_is_asked_while_its_share_is_off() {
    let fails_once = r#"before() { case "$line" in *"start share@"*) [ -e failed ] || { touch failed; exit 1; };; esac; }"#;
    let m = machine();
    m.write("rules", fails_once);
    finishes(&m, PLAN, 1);
    is_at_rest(&m);

    // It works at first and dies while the first request is at work.
    let m = machine();
    let dies = r#"after() { case "$line" in systemd-run*a-1*) rm on/share@*;; esac; }"#;
    m.write("rules", &format!("[ ! -e asked ] || {fails_once}\n{dies}"));
    finishes(&m, PLAN, 1);
    is_at_rest(&m);
}

#[test]
fn a_failed_launch_ends_only_once_its_computer_is_off() {
    let m = machine();
    // Its share never starts. At the second and last launch, both the launch thread's own stop and the
    // engine's first stop fail; only a later tick succeeds.
    m.write("rules", r#"before() { case "$line" in
        *"start share@"*) exit 1;;
        *"stop computer@"*)
            if [ "$(grep -c 'start share@' log)" = 2 ]; then
                if [ ! -e failed1 ]; then touch failed1; exit 1; fi
                if [ ! -e failed2 ]; then touch failed2; exit 1; fi
            fi;;
    esac; }"#);
    finishes(&m, PLAN, 0);
    is_at_rest(&m);
}

/// Its time may run out, or its kernel may stop. Then only its own units are gone.
#[test]
fn a_computer_that_ended_by_itself_holds_up_nobody() {
    let m = machine();
    m.write("rules", r#"after() { case "$line" in *"start share@"*) die;; esac; }"#);
    assert!(!m.lab_host(&format!("run {PLAN}")).ok);
    m.write("rules", "");
    does(&m, "lab stop r0001");
    does(&m, "lab start r0001"); // now it is on for a person
    for unit in ["on/computer@r0001", "on/share@r0001"] {
        fs::remove_file(m.path(unit)).unwrap();
    }
    finishes_in_time(&m, PLAN, 1);
    is_at_rest(&m);
}

/// Someone takes the computer between its start and its first request, and gives it back.
#[test]
fn an_agent_that_could_not_be_asked_is_asked_in_the_next_attempt() {
    let m = machine();
    m.write("rules", &format!(r#"after() {{ case "$line" in *"start share@"*) [ -e took ] ||
        {{ touch took; other_lab_host lab stop r0001; other_lab_host lab start r0001; }};; esac; }}
        {IS_GIVEN_BACK}"#));
    finishes_in_time(&m, PLAN, 1);
    assert_eq!(m.read("asked"), "r0001-a-1\nr0001-a-2\n");
    is_at_rest(&m);
}

#[test]
fn a_restart_does_not_count_a_computer_that_someone_has_on_as_a_failure() {
    let m = machine();
    // One launch fails, which is all that may. Then the plan's process dies when all is done but the stop.
    m.write("rules", r#"before() { case "$line" in
        *"start share@"*) [ -e failed ] || { touch failed; exit 1; };;
        *"stop computer@"*) [ "$(wc -l < asked)" -ne 2 ] || die;; esac; }"#);
    m.write("asked", "");
    assert!(!m.lab_host(&format!("run {PLAN}")).ok);
    m.write("rules", "");
    does(&m, "lab stop r0001");
    does(&m, "lab start r0001");
    m.write("rules", IS_GIVEN_BACK);
    finishes_in_time(&m, PLAN, 1);
    is_at_rest(&m);
}

#[test]
fn a_child_waits_for_a_parent_that_someone_has_on() {
    let m = machine();
    let parent = definition(1, 2);
    let mut child = definition(2, 1);
    child["inherits"] = json!({"computer": computer_id(&parent), "folder": "."});
    let computers = json!({computer_id(&parent): parent, computer_id(&child): child});
    let plan = json!({"id": PLAN, "name": "test", "computers": computers});
    m.write(&format!("srv/lab/plans/{PLAN}.json"), &plan.to_string());
    m.write("rules", r#"before() { case "$line" in *"start make@"*) [ ! -e srv/lab/runs/r0001 ] || die;; esac; }"#);
    assert!(!m.lab_host(&format!("run {PLAN}")).ok);
    m.write("rules", "");
    does(&m, "lab start r0001"); // to look at what the parent left
    m.write("rules", IS_GIVEN_BACK);
    finishes_in_time(&m, PLAN, 2);
    is_at_rest(&m);
}

/// systemd doesn't start such a plan again.
#[test]
fn a_plan_that_no_longer_fits_leaves_nothing_on() {
    let m = machine();
    m.write("rules", r#"after() { case "$line" in *"start share@"*) die;; esac; }"#);
    assert!(!m.lab_host(&format!("run {PLAN}")).ok);
    m.write("rules", "");
    m.write("room_mb", "1000");
    let said = m.lab_host(&format!("run {PLAN}"));
    assert!(!said.ok && said.text.contains("exceeding lab.slice"), "{}", said.text);
    is_at_rest(&m);
}

#[test]
fn a_plan_does_not_guess_how_much_memory_there_is() {
    for slice in ["lab.slice", "agents.slice"] {
        let m = machine();
        m.write("rules", &format!(r#"before() {{ case "$line" in *"MemoryMax {slice}") exit 1;; esac; }}"#));
        assert!(!m.lab_host(&format!("run {PLAN}")).ok, "a plan guessed the size of {slice}");
        assert!(!m.path(&format!("srv/lab/plans/{PLAN}.wal")).exists());
        m.write("rules", "");
        does(&m, &format!("run {PLAN}"));
    }
}

/// More than 1,500 finished computers have the trace of every agent in one folder.
#[test]
fn a_computer_that_finished_in_the_old_layout_is_reused() {
    let m = machine();
    does(&m, &format!("run {PLAN}"));
    let trace = m.path("srv/lab/runs/r0001/trace");
    for n in 1..=2 {
        fs::rename(trace.join(format!("a/a-{n}.exit")), trace.join(format!("a-{n}.exit"))).unwrap();
    }
    fs::remove_dir(trace.join("a")).unwrap();
    fs::remove_file(m.path("srv/lab/runs/r0001/evidence.sha256")).unwrap();
    finishes_in_time(&m, OTHER_PLAN, 1);
    assert_eq!(m.read("asked"), "r0001-a-1\nr0001-a-2\n");
}

/// Otherwise the seal would name files that change, or that another process is still writing.
#[test]
fn evidence_is_sealed_by_one_at_a_time_and_only_of_a_computer_that_is_off() {
    let m = machine();
    does(&m, &format!("run {PLAN}"));
    let seal = m.path("srv/lab/runs/r0001/evidence.sha256");
    fs::remove_file(&seal).unwrap();

    let run_dir = File::open(m.path("srv/lab/runs/r0001")).unwrap();
    // SAFETY: a valid descriptor. The lock ends with `LOCK_UN` below.
    assert_eq!(unsafe { libc::flock(run_dir.as_raw_fd(), libc::LOCK_EX) }, 0);
    let start = m.lab_host("lab start r0001");
    let is_on = m.path("run/lab/r0001").exists();
    assert!(!start.ok && !is_on, "a computer was turned on while it was being sealed: {}", start.text);
    let mut other = m.spawn_lab_host("seal r0001");
    thread::sleep(Duration::from_millis(700));
    let waited = other.try_wait().unwrap().is_none() && !seal.exists();
    unsafe { libc::flock(run_dir.as_raw_fd(), libc::LOCK_UN) };
    let said = String::from_utf8_lossy(&other.wait_with_output().unwrap().stdout).into_owned();
    assert!(waited && said.contains("said: sealed true"), "two sealed at once: {said}");

    fs::remove_file(&seal).unwrap();
    does(&m, "lab start r0001");
    let said = m.lab_host("seal r0001").text;
    assert!(said.contains("said: it is on") && !seal.exists(), "evidence was sealed while on: {said}");
}

#[test]
fn an_outcome_is_recorded_only_once_its_computer_is_off() {
    let m = machine();
    m.write("rules", r#"before() { case "$line" in *"stop computer@"*) [ -e failed ] || { touch failed; exit 1; };; esac; }"#);
    finishes(&m, PLAN, 1);
    is_at_rest(&m);
}
