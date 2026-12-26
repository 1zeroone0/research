//! Whole plans, on a machine where lab-host dies, commands fail and two plans want the same computer.

use super::*;
use crate::{
    roots::LAB_STATE_ROOT,
    test_machine::{be_a_child, definition, Machine},
};
use lab_engine::board::{verify_board_dir, BoardFold, BoardStatus, BoardWal};
use lab_primitives::{
    board::{derived_post_key, BoardWireRequest},
    hash::{decode_hex_32, encode_hex, sha256},
    schema::computer_id,
};
use rules::board::{BoardMode, CloseReason};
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
        ["bind", plan] => {
            let mut run = PlanRun::open(&format!("{LAB_STATE_ROOT}/plans/{plan}.json"))?;
            run.engine.tick(unix_timestamp_ms())?;
            while !run.engine.launching().is_empty() {
                run.engine.host_mut().wait_for_launch(POLL);
                run.engine.tick(unix_timestamp_ms())?;
            }
            assert_eq!(run.active_attempts().len(), 1);
            Ok("bound".into()) // crash after BindRun, before Open
        }
        ["recover", plan] => {
            let run = PlanRun::open(&format!("{LAB_STATE_ROOT}/plans/{plan}.json"))?;
            Ok(format!("active={} retries={:?}", run.active_attempts().len(), run.engine.retry_counts()))
        }
        ["dispatch", run] => {
            lab::launch_agent_request_indexed(run, "a", 1, Some(PLAN), None, Some(1))?;
            Ok("sent".into())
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
        ["say", plan, group, attempt, channel, key] => {
            lab::board_say(plan, group, attempt, channel, key, b"hi").map(|v| v.to_string())
        }
        ["status-json"] => computer::collect_runs_status().map(|v| v.to_string()),
        ["board-post", group16, group_hex, attempt_s, member, channel, turn_s, body] => {
            let attempt: u64 = attempt_s.parse().map_err(|_| io_error("bad attempt"))?;
            let turn: u64 = turn_s.parse().map_err(|_| io_error("bad turn"))?;
            let group = decode_hex_32(group_hex).ok_or_else(|| io_error("bad group"))?;
            let dir = Path::new(LAB_STATE_ROOT).join("boards").join(group16);
            let mut fold = BoardFold::default();
            let mut wal = BoardWal::open_kvm_with_fold(
                &dir,
                BoardMode::KvmLive,
                attempt,
                &group,
                &mut fold,
            )?;
            let body_bytes = body.as_bytes();
            let key = derived_post_key(channel, body_bytes);
            let hdr = BoardWireRequest::Post {
                channel: (*channel).to_owned(),
                key,
                turn,
                bytes: body_bytes.len() as u64,
            }
            .encode_header_line()?;
            let d = wal.handle_wire_frame(member, &hdr, body_bytes)?;
            Ok(format!("posted seq={} committed={}", d.seq, d.committed))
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

#[test]
fn sixteen_computer_fan_out_pipelines_wave_two_builds_while_wave_one_boots() {
    use crate::test_machine::COMPUTER_MB;
    let m = Machine::new(module_path!());
    m.write("room_mb", &(COMPUTER_MB * 16).to_string());
    let mut computers = serde_json::Map::new();
    for sample in 1..=16u64 {
        let def = definition(sample, 1);
        computers.insert(computer_id(&def), def);
    }
    let plan = json!({"id": PLAN, "name": "fanout16", "computers": computers});
    m.write(&format!("srv/lab/plans/{PLAN}.json"), &plan.to_string());
    // Pause wave-1 computers at `start share@` until at least 9 `make@` builds have started.
    // With LAUNCH_WIDTH == 8 this would deadlock/timeout; with LAUNCH_WIDTH == 16 and
    // BUILD_SLOTS == 8, wave 2 immediately grabs freed build slots and overlaps wave 1.
    // Also assert no slot outside 0..BUILD_SLOTS is ever used.
    m.write(
        "rules",
        r#"before() { case "$line" in
            "systemctl start make@"*)
                slot="${2#make@}"
                [ "$slot" -lt 8 ] || broken "build slot out of bounds: $slot"
                echo "$slot" >> make_starts ;;
            "systemctl start share@"*)
                i=0
                while [ "$(wc -l < make_starts 2>/dev/null || echo 0)" -lt 9 ] && [ "$i" -lt 300 ]; do
                    sleep 0.01
                    i=$((i + 1))
                done
                [ "$(wc -l < make_starts 2>/dev/null || echo 0)" -ge 9 ] || broken "wave 2 did not overlap wave 1" ;;
            "systemd-run "*)
                perl -e 'use Fcntl ":flock"; open(F, "+<", "srv/lab/.lock"); exit(flock(F, LOCK_SH | LOCK_NB) ? 0 : 1)' ||
                    broken "systemd-run held exclusive lab lock"
                perl -e 'use Fcntl ":flock"; open(F, "+<", "srv/lab/.lock"); exit(flock(F, LOCK_EX | LOCK_NB) ? 1 : 0)' ||
                    broken "systemd-run did not hold shared lab lock"
                for arg; do case "$arg" in --unit=agent-*) req="${arg#--unit=agent-}" ;; esac; done
                run="${req%%-*}"
                perl -e 'use Fcntl ":flock"; open(F, "<", "srv/lab/runs/'"$run"'"); exit(flock(F, LOCK_EX | LOCK_NB) ? 1 : 0)' ||
                    broken "systemd-run did not hold per-run lock on $run" ;;
        esac; }"#,
    );
    finishes_in_time(&m, PLAN, 16);
    is_at_rest(&m);
    let asked = m.read("asked");
    let asked_lines: Vec<&str> = asked.lines().collect();
    assert_eq!(asked_lines.len(), 16, "all 16 computers must be asked once: {asked_lines:?}");
    let make_starts = m.read("make_starts");
    let make_lines: Vec<&str> = make_starts.lines().collect();
    assert_eq!(make_lines.len(), 16, "all 16 disks built: {make_lines:?}");
}

/// Builds a 2-member (`alice`, `bob`) `KvmLive` board plan with `turns` declared requests per
/// member and an optional downstream solo computer inheriting from `bob`.
fn write_two_member_board_plan(
    m: &Machine,
    plan_id: &str,
    tag: &str,
    turns: usize,
    with_downstream_child: bool,
) -> (String, String, String, String) {
    write_board_with_alice(m, plan_id, tag, turns, with_downstream_child, definition(1, turns))
}

fn write_board_with_alice(
    m: &Machine, plan_id: &str, tag: &str, turns: usize, with_downstream_child: bool, mut alice: Value,
) -> (String, String, String, String) {
    let group = sha256(format!("board-group-{tag}").as_bytes());
    let group_hex = encode_hex(&group);
    let group16 = group_hex[..16].to_owned();

    alice["board"] = json!({"group": group_hex, "member": "alice", "mode": "live"});
    let mut bob = definition(2, turns);
    bob["board"] = json!({"group": group_hex, "member": "bob", "mode": "live"});

    let alice_id = computer_id(&alice);
    let bob_id = computer_id(&bob);

    let mut computers = serde_json::Map::new();
    computers.insert(alice_id.clone(), alice);
    computers.insert(bob_id.clone(), bob);
    if with_downstream_child {
        let mut child = definition(3, 1);
        child["inherits"] = json!({"computer": bob_id, "folder": "."});
        let child_id = computer_id(&child);
        computers.insert(child_id, child);
    }

    let plan = json!({
        "id": plan_id,
        "name": format!("board-{tag}"),
        "computers": computers,
        "boards": {
            &group16: {
                "group": group_hex,
                "members": {
                    "alice": alice_id,
                    "bob": bob_id,
                },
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
    m.write(&format!("srv/lab/plans/{plan_id}.json"), &plan.to_string());
    (group16, group_hex, alice_id, bob_id)
}

#[test]
fn kvm_live_two_member_board_end_to_end_wake_early_convergence_and_downstream_inherits() {
    let m = Machine::new(module_path!());
    let (group16, group_hex, alice_id, bob_id) =
        write_two_member_board_plan(&m, PLAN, "e2e", 3, true);
    let _ = write_two_member_board_plan(&m, OTHER_PLAN, "e2e", 3, false);

    // When `alice` runs turn 1, simulate a real peer post on channel `alice` (waking `bob`).
    // `bob` receives turn 2 and does not post back -> early convergence (`alice` 1/3, `bob` 2/3).
    m.write(
        "rules",
        &format!(
            r#"after() {{ case "$line" in "systemd-run "*)
                for arg; do case "$arg" in --unit=agent-*) req="${{arg#--unit=agent-}}" ;; esac; done
                run="${{req%%-*}}" n="${{req##*-}}"
                if [ "$n" = "1" ] && grep -q '"member":"alice"' "srv/lab/runs/$run/manifest.json"; then
                    other_lab_host board-post {group16} {group_hex} 1 alice alice 1 hello_from_alice > post_out
                fi ;;
            esac; }}"#
        ),
    );

    finishes_in_time(&m, PLAN, 2);
    is_at_rest(&m);
    assert!(
        m.read("post_out").contains("posted seq="),
        "alice turn 1 post did not commit: {}",
        m.read("post_out")
    );

    // Verify exact turns asked and BOARD_TURN injection (solo child must NOT get BOARD_TURN).
    let asked_turns = m.read("asked_turns");
    let turn_lines: Vec<&str> = asked_turns.lines().collect();
    assert_eq!(
        turn_lines.len(),
        3,
        "expected exactly 3 board turns (alice t1, bob t1, bob t2): {turn_lines:?}"
    );
    assert!(turn_lines.iter().filter(|l| l.ends_with(" turn=1")).count() == 2);
    assert!(turn_lines.iter().filter(|l| l.ends_with(" turn=2")).count() == 1);
    let asked = m.read("asked");
    assert_eq!(
        asked.lines().count(),
        4,
        "expected 3 board turns + 1 downstream solo child request: {asked}"
    );

    // Verify board WAL is cleanly Closed(Normal) with 1 publication and a sealed root.
    let board_dir = m.path(&format!("srv/lab/boards/{group16}"));
    let summary = verify_board_dir(&board_dir, None).unwrap();
    assert!(summary.ok);
    assert_eq!(summary.status, BoardStatus::Closed);
    assert_eq!(summary.close_reason, Some(CloseReason::Normal));
    assert!(!summary.had_failure);
    assert_eq!(summary.publications, 1);
    let root_hex = encode_hex(&summary.root.expect("closed normal board must have root"));

    // Verify board-port drop-ins were cleaned on stop_run.
    for run in m.list("srv/lab/runs") {
        assert!(
            !m.path(&format!("run/systemd/system/board-port@{run}.service.d/board.conf")).exists(),
            "board.conf left behind for {run}"
        );
    }

    // Verify host CLI commands: board-verify (plain & --root), board-changes, board-archive.
    does(&m, &format!("lab board-verify {group16}"));
    does(&m, &format!("lab board-verify {group16} --root {root_hex}"));
    let changes = m.lab_host("lab board-changes");
    assert!(
        changes.ok && changes.text.contains(&format!("{group16} ")) && changes.text.contains(" off\n"),
        "unexpected board-changes output: {}",
        changes.text
    );
    let archive = m.lab_host(&format!("lab board-archive {group16}"));
    assert!(
        archive.ok && archive.text.contains("ARCHIVE_OK"),
        "unexpected board-archive output: {}",
        archive.text
    );

    // Verify `collect_runs_status` reports `"asked": reqs.len()` on clean early convergence!
    let status_out = m.lab_host("status-json");
    assert!(status_out.ok, "{}", status_out.text);
    let status_line = status_out
        .text
        .lines()
        .find_map(|l| l.strip_prefix("said: "))
        .expect("status-json output");
    let status_arr: Vec<Value> = serde_json::from_str(status_line).unwrap();
    let alice_st = status_arr.iter().find(|r| r["id"] == alice_id).unwrap();
    let bob_st = status_arr.iter().find(|r| r["id"] == bob_id).unwrap();
    assert_eq!(alice_st["agents"]["a"]["asked"], json!(1));
    assert_eq!(alice_st["agents"]["a"]["requests"], json!(["finished"]));
    assert_eq!(bob_st["agents"]["a"]["asked"], json!(2));
    assert_eq!(bob_st["agents"]["a"]["requests"], json!(["finished", "finished"]));

    // Verify a second plan reuses the Closed(Normal) board WITHOUT booting any VMs or asking turns!
    m.write("rules", "");
    let asked_before = m.read("asked");
    let starts_before = m.read("log").lines().filter(|l| l.starts_with("systemctl start computer@")).count();
    finishes_in_time(&m, OTHER_PLAN, 1);
    is_at_rest(&m);
    assert_eq!(m.read("asked"), asked_before, "reuse must not ask any new turns");
    let starts_after = m.read("log").lines().filter(|l| l.starts_with("systemctl start computer@")).count();
    assert_eq!(starts_after, starts_before, "reuse must not boot any member VMs");
}

#[test]
fn lab_cancel_settles_active_board_turns_and_closes_cancelled() {
    let m = Machine::new(module_path!());
    let (group16, _, alice_id, bob_id) =
        write_two_member_board_plan(&m, PLAN, "cancel", 3, false);

    // Kill lab-host right after the first agent launches so the board is LiveOpen with active turns
    // and both member VMs are active.
    m.write(
        "rules",
        r#"after() { case "$line" in "systemd-run "*) die;; esac; }"#,
    );
    assert!(!m.lab_host(&format!("run {PLAN}")).ok, "expected death mid-board");
    m.write("rules", "");

    let board_dir = m.path(&format!("srv/lab/boards/{group16}"));
    let mid_summary = verify_board_dir(&board_dir, None).unwrap();
    assert_eq!(mid_summary.status, BoardStatus::LiveOpen);
    assert!(!mid_summary.closed);

    // `lab discard-board` MUST refuse with ResourceBusy while the board is active for PLAN!
    let busy_discard = m.lab_host(&format!("lab discard-board {group16}"));
    assert!(
        !busy_discard.ok && busy_discard.text.contains(&format!("active for plan {PLAN}")),
        "discard-board must refuse active board: {}",
        busy_discard.text
    );

    // `lab board-archive` MUST refuse an unclosed live board!
    let open_archive = m.lab_host(&format!("lab board-archive {group16}"));
    assert!(
        !open_archive.ok && open_archive.text.contains("not cleanly closed"),
        "board-archive must refuse open board: {}",
        open_archive.text
    );

    // `lab cancel PLAN` stops member VMs + board-port@, settles active turns, and commits Close(Cancelled)!
    does(&m, &format!("lab cancel {PLAN}"));
    is_at_rest(&m);

    let after_summary = verify_board_dir(&board_dir, None).unwrap();
    assert!(after_summary.ok);
    assert_eq!(after_summary.status, BoardStatus::Closed);
    assert_eq!(after_summary.close_reason, Some(CloseReason::Cancelled));
    assert!(after_summary.root.is_some());

    // `collect_runs_status` must NOT truncate `asked` for a Closed(Cancelled) board!
    let status_out = m.lab_host("status-json");
    assert!(status_out.ok, "{}", status_out.text);
    let status_line = status_out
        .text
        .lines()
        .find_map(|l| l.strip_prefix("said: "))
        .unwrap();
    let status_arr: Vec<Value> = serde_json::from_str(status_line).unwrap();
    let alice_st = status_arr.iter().find(|r| r["id"] == alice_id).unwrap();
    let bob_st = status_arr.iter().find(|r| r["id"] == bob_id).unwrap();
    assert_eq!(alice_st["agents"]["a"]["asked"], json!(3));
    assert_eq!(bob_st["agents"]["a"]["asked"], json!(3));
}

#[test]
fn lab_discard_refuses_board_member_and_discard_board_discards_atomically() {
    let m = Machine::new(module_path!());
    let (group16, _, _, _) = write_two_member_board_plan(&m, PLAN, "discard", 2, false);
    finishes_in_time(&m, PLAN, 1);
    is_at_rest(&m);

    let runs = m.list("srv/lab/runs");
    assert_eq!(runs.len(), 2, "expected 2 member runs: {runs:?}");

    // `lab discard <member_run>` MUST refuse with guidance to `lab discard-board <group16>`.
    let refused = m.lab_host(&format!("lab discard {}", runs[0]));
    assert!(
        !refused.ok
            && refused
                .text
                .contains(&format!("lab discard-board {group16}")),
        "expected board-member discard refusal: {}",
        refused.text
    );
    assert!(!m.path(&format!("srv/lab/runs/{}/discarded", runs[0])).exists());
    assert!(m.path(&format!("srv/lab/boards/{group16}/board.wal")).exists());

    // `lab discard-board <group16>` stops/marks all members discarded and renames board dir atomically.
    does(&m, &format!("lab discard-board {group16}"));
    for r in &runs {
        assert!(
            m.path(&format!("srv/lab/runs/{r}/discarded")).exists(),
            "{r} was not marked discarded"
        );
    }
    assert!(
        !m.path(&format!("srv/lab/boards/{group16}")).exists(),
        "live board dir must be renamed away"
    );
    let board_entries = m.list("srv/lab/boards");
    assert_eq!(board_entries.len(), 1, "expected 1 renamed discarded board: {board_entries:?}");
    assert!(
        board_entries[0].starts_with(&format!(".discarded-{group16}-")),
        "unexpected renamed board dir: {:?}",
        board_entries
    );
    assert!(
        m.path(&format!("srv/lab/boards/{}/board.wal", board_entries[0])).exists(),
        "board.wal must be preserved inside renamed .discarded dir"
    );
    let name = &board_entries[0];
    let root = verify_board_dir(&m.path(&format!("srv/lab/boards/{name}")), None).unwrap().root.unwrap();
    let root = encode_hex(&root);
    assert!(m.lab_host("lab board-changes").text.contains(&format!("{name} {root} off")));
    does(&m, &format!("lab board-archive {name} --root {root}"));
    assert!(!m.lab_host(&format!("lab board-archive {name} --root {}", "0".repeat(64))).ok);
}

#[test]
fn board_member_failure_drains_inflight_and_closes_failure_without_granting_more_turns() {
    let m = Machine::new(module_path!());
    let (group16, group_hex, _, _) = write_two_member_board_plan(&m, PLAN, "fail-drain", 3, false);

    // `alice` posts to wake `bob` during turn 1 AND then exits non-zero (exit code 7).
    // `PlanRun` must drain `bob`'s turn 1, refuse to grant `bob` turn 2, and Close(Failure).
    m.write(
        "rules",
        &format!(
            r#"after() {{ case "$line" in "systemd-run "*)
                for arg; do case "$arg" in --unit=agent-*) req="${{arg#--unit=agent-}}" ;; esac; done
                run="${{req%%-*}}" n="${{req##*-}}"
                if [ "$n" = "1" ] && grep -q '"member":"alice"' "srv/lab/runs/$run/manifest.json"; then
                    other_lab_host board-post {group16} {group_hex} 1 alice alice 1 wake_bob > /dev/null
                    echo 7 > "srv/lab/runs/$run/trace/a/a-1.exit"
                fi ;;
            esac; }}"#
        ),
    );

    finishes_in_time(&m, PLAN, 0);
    is_at_rest(&m);

    // `bob` must NEVER have been granted turn 2!
    assert!(
        !m.read("asked_turns").contains("turn=2"),
        "no turn 2 may be granted after had_failure: {}",
        m.read("asked_turns")
    );
    let board_dir = m.path(&format!("srv/lab/boards/{group16}"));
    let summary = verify_board_dir(&board_dir, None).unwrap();
    assert!(summary.ok);
    assert_eq!(summary.status, BoardStatus::Closed);
    assert_eq!(summary.close_reason, Some(CloseReason::Failure));
    assert!(summary.had_failure);
    let wal_text = m.read(&format!("srv/lab/boards/{group16}/board.wal"));
    assert!(wal_text.contains("\"evidence\":\"a-1.exit:7\""), "{wal_text}");
    assert!(wal_text.contains("\"evidence\":\"a-1.exit:0\""), "{wal_text}");
}

#[test]
fn board_recovery_requires_exact_owner_and_binding() {
    let m = Machine::new(module_path!());
    let (group, _, _, _) = write_two_member_board_plan(&m, PLAN, "foreign", 2, false);
    m.write("rules", r#"after() { case "$line" in "systemd-run "*) die;; esac; }"#);
    assert!(!m.lab_host(&format!("run {PLAN}")).ok);
    m.write("rules", "");
    let wal = format!("srv/lab/boards/{group}/board.wal");
    let before = m.read(&wal);
    assert!(before.contains("\"op\":\"issue\""));
    let plan_wal = format!("srv/lab/plans/{PLAN}.wal");
    let bound = m.read(&plan_wal);
    let owner = "srv/lab/runs/r0002/plan.owner";
    let original = m.read(owner);
    for foreign in [original.replace(PLAN, OTHER_PLAN), original.replace("\"node\":0", "\"node\":1"),
                    original.replace("\"attempt\":1", "\"attempt\":2")] {
        assert_ne!(foreign, original);
        m.write(owner, &foreign);
        m.write(&plan_wal, &bound);
        let got = m.lab_host(&format!("recover {PLAN}"));
        assert!(got.ok && got.text.contains("active=0"), "adopted foreign live board: {got:?}");
        assert_eq!(m.read(&wal), before);
    }
    m.write(owner, &original);
    // Remove only the last (BindRun) record. Even exact ownership is not a binding.
    let (_, bind) = bound.trim_end().rsplit_once('\n').unwrap();
    assert!(bind.contains(&group));
    m.write(&plan_wal, &bound[..bound.len() - bind.len() - 1]);
    let got = m.lab_host(&format!("recover {PLAN}"));
    assert!(got.ok && got.text.contains("active=0"), "manufactured BindRun: {got:?}");
}

#[test]
fn inspect_io_failure_can_retry_but_corruption_is_terminal() {
    for corrupt in [false, true] {
        let m = Machine::new(module_path!());
        let (group, _, _, _) = write_two_member_board_plan(&m, PLAN, "inspect", 1, false);
        m.write("rules", r#"after() { case "$line" in "systemd-run "*) die;; esac; }"#);
        assert!(!m.lab_host(&format!("run {PLAN}")).ok);
        m.write("rules", "");
        let root = m.path(&format!("srv/lab/boards/{group}"));
        let plan = format!("srv/lab/plans/{PLAN}.wal");
        let before = m.read(&plan);
        if corrupt {
            fs::write(root.join("board.wal"), b"not a WAL record\n").unwrap();
            does(&m, &format!("recover {PLAN}"));
            assert!(m.read(&plan).contains("board_corrupt"));
        } else {
            fs::rename(root.join("objects"), root.join("offline")).unwrap();
            assert!(!m.lab_host(&format!("recover {PLAN}")).ok);
            assert_eq!(m.read(&plan), before, "I/O failure changed the plan");
            fs::rename(root.join("offline"), root.join("objects")).unwrap();
            finishes_in_time(&m, PLAN, 1);
        }
        is_at_rest(&m);
    }
}

#[test]
fn recovered_opus_zero_exit_without_model_evidence_fails() {
    let m = Machine::new(module_path!());
    let mut alice = definition(1, 1);
    alice["agents"]["a"] = json!({
        "cli":"claude", "model":"claude-opus-5-6", "effort":"high", "requests":["go"],
    });
    let (group, _, _, _) = write_board_with_alice(&m, PLAN, "opus", 1, false, alice);
    m.write("rules", r#"after() { case "$line" in "systemd-run "*) die;; esac; }"#);
    assert!(!m.lab_host(&format!("run {PLAN}")).ok);
    assert_eq!(m.read("asked").lines().count(), 1);
    m.write("rules", "");
    finishes_in_time(&m, PLAN, 0);
    let wal = m.read(&format!("srv/lab/boards/{group}/board.wal"));
    assert!(wal.contains("claude_model_unverified") && wal.contains("\"reason\":\"failure\""), "{wal}");
}

#[test]
fn idle_death_survives_final_finish_crash() {
    let m = Machine::new(module_path!());
    let (group, _, _, _) = write_two_member_board_plan(&m, PLAN, "idle", 2, false);
    m.write("rules", r#"
        after() { case "$line" in "systemd-run "*)
            if [ "$(wc -l < asked)" -eq 2 ]; then
                rm "srv/lab/runs/$run/trace/a/a-1.exit"
                touch "on/agent-$request"
            fi ;;
        esac; }
        before() { case "$line" in
            "systemctl list-units"*)
                if [ ! -f lost ] && grep -q '"op":"finish"' srv/lab/boards/*/board.wal 2>/dev/null; then
                    touch lost
                    first=$(head -1 asked | cut -d- -f1)
                    second=$(tail -1 asked | cut -d- -f1)
                    rm "on/computer@$first" "on/agent-$second-a-1"
                    echo 0 > "srv/lab/runs/$second/trace/a/a-1.exit"
                fi ;;
            "systemctl stop computer@"*) die ;;
        esac; }"#);
    assert!(!m.lab_host(&format!("run {PLAN}")).ok);
    let dir = m.path(&format!("srv/lab/boards/{group}"));
    let mid = verify_board_dir(&dir, None).unwrap();
    assert!(!mid.had_failure && !mid.closed && m.path("lost").exists());
    assert_eq!(m.read(&format!("srv/lab/boards/{group}/board.wal")).matches("\"op\":\"finish\"").count(), 2);
    m.write("rules", "");
    let got = m.lab_host(&format!("run {PLAN}"));
    assert!(got.ok, "{got:?}");
    assert_eq!(verify_board_dir(&dir, None).unwrap().close_reason, Some(CloseReason::Failure),
        "idle death forgotten after final Finish");
}

#[test]
fn bound_pre_open_loss_is_not_a_retry() {
    let m = Machine::new(module_path!());
    let (group, _, _, _) = write_two_member_board_plan(&m, PLAN, "w2b", 2, false);
    for _ in 0..2 {
        does(&m, &format!("bind {PLAN}"));
        assert!(!m.path(&format!("srv/lab/boards/{group}/board.wal")).exists());
        does(&m, "lab stop r0001");
        let got = m.lab_host(&format!("recover {PLAN}"));
        assert!(got.ok && got.text.contains("active=0 retries=[0]"), "W2b charged a retry: {got:?}");
        is_at_rest(&m);
    }
    finishes_in_time(&m, PLAN, 1);
}

#[test]
fn ambiguous_dispatch_is_not_reissued() {
    let m = Machine::new(module_path!());
    write_two_member_board_plan(&m, PLAN, "ambiguous", 1, false);
    m.write("rules", r#"before() { case "$line" in "systemd-run "*)
        for arg; do case "$arg" in --unit=agent-*) req="${arg#--unit=agent-}" ;; esac; done
        run="${req%%-*}"
        echo "$run" > pending
        rm "srv/lab/runs/$run/conversations/a/1-prompt.txt" "srv/lab/runs/$run/conversations/a/1.jsonl"
        die ;;
    esac; }"#);
    assert!(!m.lab_host(&format!("run {PLAN}")).ok);
    let run = m.read("pending");
    let run = run.trim();
    // Recovered Issue. systemd accepted the unit but the response was lost.
    m.write("rules", r#"after() { case "$line" in "systemd-run "*) exit 1;; esac; }"#);
    assert!(!m.lab_host(&format!("dispatch {run}")).ok);
    assert_eq!(m.read("asked").lines().count(), 1);
    m.write("rules", "");
    finishes_in_time(&m, PLAN, 1);
    assert_eq!(m.read("asked").lines().filter(|s| s.starts_with(run)).count(), 1,
        "ambiguous dispatch launched twice");
}

#[test]
fn normal_close_requires_every_prompt_before_seal() {
    let m = Machine::new(module_path!());
    write_two_member_board_plan(&m, PLAN, "missing", 3, false);
    m.write("rules", r#"after() { case "$line" in "systemctl stop computer@r0001")
        rm srv/lab/runs/r0001/conversations/a/1-prompt.txt ;; esac; }"#);
    let got = m.lab_host(&format!("run {PLAN}"));
    assert!(got.ok && got.text.contains("0 finished"), "published incomplete member evidence: {got:?}");
    assert!(!m.path(&format!("srv/lab/runs/r0001/{}", evidence::SEAL)).exists());
    assert!(m.lab_host("status-json").text.contains("\"asked\":1"));
}

#[test]
fn failed_dispatch_stops_same_member_issuance() {
    let m = Machine::new(module_path!());
    let mut alice = definition(1, 1);
    alice["agents"]["b"] = alice["agents"]["a"].clone();
    let (group, _, _, _) = write_board_with_alice(&m, PLAN, "drain", 1, false, alice);
    m.write("rules", r#"before() { case "$line" in "systemd-run "*) exit 1;; esac; }"#);
    finishes_in_time(&m, PLAN, 0);
    let wal = m.read(&format!("srv/lab/boards/{group}/board.wal"));
    assert_eq!(wal.matches("\"op\":\"issue\"").count(), 1, "issued another agent during drain");
    assert!(wal.contains("\"agent\":\"b\",\"status\":\"not_issued\""), "{wal}");
}

#[test]
fn lifecycle_lock_covers_stop_through_publish() {
    let m = Machine::new(module_path!());
    let (group, _, _, _) = write_two_member_board_plan(&m, PLAN, "lock", 1, false);
    m.write("rules", &format!(r#"before() {{ case "$line" in "systemctl stop computer@"*)
        perl -e 'use Fcntl ":flock"; open(F, "+<", "srv/lab/.board-{group}.lock") or die; exit(flock(F, LOCK_EX | LOCK_NB) ? 0 : 1)' &&
            touch discard_won
        touch checked ;;
    esac; }}"#));
    finishes_in_time(&m, PLAN, 1);
    assert!(m.path("checked").exists());
    assert!(!m.path("discard_won").exists(), "discard overlapped board finalization");
    does(&m, &format!("lab discard-board {group}"));
}

#[test]
fn board_recovers_partial_pre_open_and_crash_between_issue_and_launch() {
    // 1. Crash mid-batch pre-Open (after first computer starts, before second starts):
    //    `probe_state` omits partial pre-Open, `reconcile_on_startup` stops via `stop_computer_of`,
    //    reaps cleanly, and retry completes the board.
    let m = Machine::new(module_path!());
    let (group16, _, _, _) = write_two_member_board_plan(&m, PLAN, "pre-open-crash", 2, false);
    m.write(
        "rules",
        r#"after() { case "$line" in "systemctl start computer@r0001") die;; esac; }"#,
    );
    assert!(!m.lab_host(&format!("run {PLAN}")).ok);
    assert!(!m.path(&format!("srv/lab/boards/{group16}/board.wal")).exists());
    m.write("rules", "");
    finishes_in_time(&m, PLAN, 1);
    is_at_rest(&m);
    let summary = verify_board_dir(&m.path(&format!("srv/lab/boards/{group16}")), None).unwrap();
    assert_eq!(summary.close_reason, Some(CloseReason::Normal));

    // 2. Crash strictly between `board-op issue` and creating `1-prompt.txt`:
    //    Restart recovers via `!1-prompt.txt.exists()` without duplicating `Issue`, completes normally!
    let m = Machine::new(module_path!());
    let (group16, _, _, _) = write_two_member_board_plan(&m, PLAN, "issue-crash", 2, false);
    m.write(
        "rules",
        r#"before() { case "$line" in "systemd-run "*)
            for arg; do case "$arg" in --unit=agent-*) req="${arg#--unit=agent-}" ;; esac; done
            run="${req%%-*}" n="${req##*-}"
            agent="${req#*-}" agent="${agent%-*}"
            rm -f "srv/lab/runs/$run/conversations/$agent/$n-prompt.txt" "srv/lab/runs/$run/conversations/$agent/$n.jsonl"
            die ;;
        esac; }"#,
    );
    assert!(!m.lab_host(&format!("run {PLAN}")).ok);
    // Board WAL must already have committed `issue` while `1-prompt.txt` does not exist!
    let wal_mid = m.read(&format!("srv/lab/boards/{group16}/board.wal"));
    assert!(wal_mid.contains("\"op\":\"issue\""), "{wal_mid}");
    m.write("rules", "");
    finishes_in_time(&m, PLAN, 1);
    is_at_rest(&m);
    let summary = verify_board_dir(&m.path(&format!("srv/lab/boards/{group16}")), None).unwrap();
    assert!(summary.ok);
    assert_eq!(summary.close_reason, Some(CloseReason::Normal));

    // 3. Crash strictly between stopping all member VMs for normal convergence and Close(Normal):
    //    Restart sees already-converged LiveOpen WAL with stopped VMs and STILL commits Close(Normal)!
    let m = Machine::new(module_path!());
    let (group16, _, _, _) = write_two_member_board_plan(&m, PLAN, "pre-close-crash", 2, false);
    m.write(
        "rules",
        r#"after() { case "$line" in "systemctl stop board-port@"*)
            if [ ! -e on/computer@r0001 ] && [ ! -e on/computer@r0002 ]; then
                die
            fi ;;
        esac; }"#,
    );
    assert!(!m.lab_host(&format!("run {PLAN}")).ok);
    let mid = verify_board_dir(&m.path(&format!("srv/lab/boards/{group16}")), None).unwrap();
    assert_eq!(mid.status, BoardStatus::LiveOpen);
    m.write("rules", "");
    finishes_in_time(&m, PLAN, 1);
    is_at_rest(&m);
    let summary = verify_board_dir(&m.path(&format!("srv/lab/boards/{group16}")), None).unwrap();
    assert!(summary.ok);
    assert_eq!(summary.close_reason, Some(CloseReason::Normal));
}

fn human_machine() -> (Machine, String) {
    let m = Machine::new(module_path!());
    let mut peer = definition(1, 3);
    let mut spec = json!({
        "members":{"alice":peer, "roone":{"kind":"human"}},
        "mode":"live","sample":1,
        "limits":{"max_posts_per_member":16,"max_calls_per_member":48,"max_body_bytes":65536},
        "channels":[
            {"name":"alice","from":"alice","to":["roone"],"wake":["roone"],"allow":null},
            {"name":"roone","from":"roone","to":["alice"],"wake":["alice"],"allow":null}
        ]
    });
    let group = encode_hex(&sha256(spec.to_string().as_bytes()));
    peer["board"] = json!({"group":group,"member":"alice","mode":"live"});
    let id = computer_id(&peer);
    spec.as_object_mut().unwrap().remove("mode");
    spec["group"] = json!(group);
    spec["members"]["alice"] = json!(id);
    for plan in [PLAN, OTHER_PLAN] {
        let p = json!({"id":plan,"computers":{&id:peer},"boards":{&group[..16]:spec}});
        m.write(&format!("srv/lab/plans/{plan}.json"), &p.to_string());
        m.write(&format!("srv/lab/plans/{plan}.on"), "");
    }
    (m, group)
}

#[test]
fn human_driver_fetches_offline_and_recovers_after_vm_stop() {
    let (m, group) = human_machine();
    let g = &group[..16];
    m.write("rules", &format!(r#"after() {{ case "$line" in
        "systemd-run "*)
            mv srv/lab/runs/r0001/trace/a/a-1.exit delayed
            touch on/agent-r0001-a-1
            other_lab_host board-post {g} {group} 1 alice alice 1 "$(printf 'reply\033[31m\nx')" > posted ;;
        "systemctl list-units "*)
            if test -e delayed && grep -q '"kind":"get"' srv/lab/boards/{g}/board.wal; then die; fi ;;
    esac; }}"#));
    assert!(!m.lab_host(&format!("run {PLAN}")).ok);
    let path = format!("srv/lab/boards/{g}/board.wal");
    assert!(m.read(&path).contains("\"kind\":\"get\""), "no refresh during VM work");
    assert!(m.path("on/computer@r0001").exists());
    fs::rename(m.path("delayed"), m.path("srv/lab/runs/r0001/trace/a/a-1.exit")).unwrap();
    fs::remove_file(m.path("on/agent-r0001-a-1")).unwrap();
    m.write("rules", r#"after() { case "$line" in
        "systemctl stop board-port@"*) die ;;
    esac; }"#);
    assert!(!m.lab_host(&format!("run {PLAN}")).ok);
    let before = m.read(&path);
    assert!(m.read("posted").contains("committed=true"));
    assert_eq!(before.matches("\"kind\":\"get\"").count(), 1);
    assert!(!m.lab_host(&format!("say {PLAN} {group} 1 roone 1")).ok);
    assert_eq!(m.read(&path), before);
    m.write("rules", "");
    finishes_in_time(&m, PLAN, 1);
    is_at_rest(&m);
    assert_eq!(m.read("asked").lines().count(), 1, "human triggered a paid ask");
    let verified = verify_board_dir(&m.path(&format!("srv/lab/boards/{g}")), None).unwrap();
    assert_eq!(verified.close_reason, Some(CloseReason::Normal));
    let root = encode_hex(&verified.root.unwrap());
    let feed = m.lab_host(&format!("lab board-follow {PLAN} {group} 1 0"));
    assert!(feed.ok && feed.text.contains(r"[alice] reply\u{1b}[31m\nx") && feed.text.contains(&root), "{feed:?}");
    let resumed = m.lab_host(&format!("lab board-follow {PLAN} {group} 1 1 --json"));
    assert!(resumed.ok && !resumed.text.contains("reply") && resumed.text.contains(&root));
    assert!(m.lab_host("lab board-changes").text.contains(&format!("{g} {root} off")));
    does(&m, &format!("lab board-archive {g} --root {root}"));
}

#[test]
fn human_route_and_cancel() {
    let (m, group) = human_machine();
    let g = &group[..16];
    m.write("rules", r#"after() { case "$line" in "systemd-run "*) die ;; esac; }"#);
    assert!(!m.lab_host(&format!("run {PLAN}")).ok);
    m.write("rules", "");
    let say = format!("say {PLAN} {group} 1 roone 9");
    let run = File::open(m.path("srv/lab/runs/r0001")).unwrap();
    run.lock().unwrap();
    assert!(!m.lab_host(&say).ok, "human posted during manual stop");
    drop(run);
    let marker = format!("srv/lab/boards/{g}/draining-failure");
    m.write(&marker, "draining");
    assert!(!m.lab_host(&say).ok);
    fs::remove_file(m.path(&marker)).unwrap();
    assert!(!m.lab_host(&say.replace(PLAN, OTHER_PLAN)).ok, "foreign plan posted");
    assert!(!m.lab_host(&say.replace(" 1 roone", " 2 roone")).ok, "stale attempt posted");
    assert!(!m.lab_host(&say.replace(&group, &format!("{g}{}", "0".repeat(48)))).ok);
    let follow = format!("lab board-follow {PLAN} {group} 1 0 --json");
    assert!(!m.lab_host(&follow.replace(PLAN, OTHER_PLAN)).ok);
    assert!(!m.lab_host(&follow.replace(" 1 0", " 2 0")).ok);
    let mut feed = m.spawn_lab_host(&follow);
    let mut events = std::io::BufReader::new(feed.stdout.take().unwrap());
    let mut next = || {
        use std::io::BufRead;
        let mut line = String::new();
        loop {
            line.clear();
            assert!(events.read_line(&mut line).unwrap() != 0);
            if line.starts_with('{') { return serde_json::from_str::<Value>(&line).unwrap(); }
        }
    };
    let hello = next();
    let status = next();
    // New tool activity without a board post or a WAL change.
    let trace = "srv/lab/runs/r0001/trace/a/a.jsonl";
    m.write(trace, "{\"event\":\"invoke\",\"key\":1,\"what\":\"not in feed\"}\n");
    let command = next();
    let on = format!("srv/lab/plans/{PLAN}.on");
    fs::remove_file(m.path(&on)).unwrap();
    assert!(!m.lab_host(&say).ok, "cancelled plan accepted input");
    m.write(&on, "");
    does(&m, &say);
    does(&m, &format!("board-post {g} {group} 1 alice alice 1 goodbye"));
    does(&m, &format!("lab cancel {PLAN}"));
    assert!(feed.wait().unwrap().success());
    assert_eq!(hello, json!({"attempt":1,"member":"roone","activity":true}));
    assert_eq!(status, json!({"activity":"alice","turn":1,"state":"running"}));
    assert_eq!(command, json!({"activity":"alice","agent":"a","command":1,"state":"invoke"}));
    is_at_rest(&m);
    let dir = m.path(&format!("srv/lab/boards/{g}"));
    let summary = verify_board_dir(&dir, None).unwrap();
    assert_eq!(summary.close_reason, Some(CloseReason::Cancelled));
    assert_eq!(summary.publications, 2);
    assert!(m.lab_host(&say).text.contains("\"retry\":true"));
    assert!(!m.lab_host(&format!("say {PLAN} {group} 1 roone 10")).ok);
    let feed = m.lab_host(&format!("lab board-follow {PLAN} {group}"));
    assert!(feed.ok && feed.text.contains("[alice] goodbye") && feed.text.contains("cancelled"), "{feed:?}");
    assert!(verify_board_dir(&dir, summary.root.as_ref()).unwrap().ok);
}
