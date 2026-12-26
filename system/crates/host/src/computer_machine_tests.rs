//! Making and starting computers, by several lab-hosts at once and by one that dies.

use super::*;
use crate::test_machine::{be_a_child, definition, Machine, COMPUTER_MB};

#[test]
#[ignore = "a process that the other tests start"]
fn child() {
    be_a_child(|words| match words {
        ["create", sample] => create_run(definition(sample.parse().unwrap(), 1).to_string().as_bytes()),
        ["start", run] => Ok(match start_run(run, None)? {
            Started::On => "on",
            Started::NoRoom => "no room",
            Started::Over => "over",
        }
        .to_owned()),
        ["stop", run] => lab::stop_run(run, None).map(|()| "stopped".to_owned()),
        ["start-batch", group16, runs_csv] => {
            let group_hex = format!("{group16}{}", "0".repeat(48));
            let run_names: Vec<&str> = runs_csv.split(',').filter(|s| !s.is_empty()).collect();
            let specs: Vec<BoardPortSpec> = run_names
                .iter()
                .enumerate()
                .map(|(i, _)| BoardPortSpec {
                    group16: (*group16).to_owned(),
                    group_hex: group_hex.clone(),
                    member: format!("m{i}"),
                    attempt: 1,
                    mode: "live".to_owned(),
                })
                .collect();
            let batch: Vec<(&str, Option<&BoardPortSpec>)> = run_names
                .iter()
                .zip(specs.iter())
                .map(|(&r, s)| (r, Some(s)))
                .collect();
            Ok(match start_runs_batch(&batch, None, None)? {
                Started::On => "on",
                Started::NoRoom => "no room",
                Started::Over => "over",
            }
            .to_owned())
        }
        _ => Err(io_error(format!("not something to do: {words:?}"))),
    });
}

fn does(m: &Machine, what: &str, said: &str) {
    let got = m.lab_host(what);
    assert!(got.ok && got.text.contains(&format!("said: {said}\n")), "{what}: {}", got.text);
}

#[test]
fn a_computer_asked_for_twice_at_once_is_made_once() {
    let m = Machine::new(module_path!());
    // The second is asked for while the disk of the first is made, and is done before it.
    m.write("rules", r#"before() { case "$line" in *"start make@"*) other_lab_host create 1 > other;; esac; }"#);
    let first = m.lab_host("create 1");
    let runs = m.list("srv/lab/runs");
    assert_eq!(runs.len(), 1, "one computer was made more than once: {runs:?}");
    for said in [first.text, m.read("other")] {
        assert!(said.contains(&format!("said: {}\n", runs[0])), "{said}");
    }
    assert!(m.list("srv/lab/building").iter().all(|f| f.ends_with(".lock")), "something is left");
    m.check();
}

#[test]
fn a_computer_is_seen_only_whole() {
    let m = Machine::new(module_path!());
    m.write("rules", r#"before() {
        for run in srv/lab/runs/*; do
            [ -e "$run" ] || continue
            [ -s "$run/manifest.json" ] || broken "a computer can be seen before it is whole"
        done
    }"#);
    let made = m.lab_host("create 1");
    m.check();
    assert!(made.ok, "{}", made.text);
    assert_eq!(m.list("srv/lab/runs"), ["r0001"]);
}

#[test]
fn memory_is_promised_under_the_lab_lock_and_to_no_more_than_fit() {
    let m = Machine::new(module_path!());
    m.write("room_mb", &(COMPUTER_MB * 2 - 1).to_string());
    m.write("rules", r#"before() { case "$line" in *"start computer@"*)
        perl -e 'use Fcntl ":flock"; open(F, "+<", "srv/lab/.lock"); exit(flock(F, LOCK_EX | LOCK_NB))' ||
            broken "memory was promised without the lab lock";;
    esac; }"#);
    does(&m, "create 1", "r0001");
    does(&m, "create 2", "r0002");
    does(&m, "start r0001", "on");
    m.check();
    does(&m, "start r0002", "no room");
    assert!(!m.path("on/computer@r0002").exists());
}

#[test]
fn a_computer_that_systemd_is_yet_to_start_has_its_memory() {
    let m = Machine::new(module_path!());
    m.write("room_mb", &(COMPUTER_MB * 2 - 1).to_string());
    does(&m, "create 1", "r0001");
    does(&m, "create 2", "r0002");
    // lab-host dies while its start still waits in systemd's queue.
    m.write("rules", r#"before() { case "$line" in *"start computer@"*) touch "queued/$2"; die;; esac; }"#);
    assert!(!m.lab_host("start r0001").ok);
    m.write("rules", "");
    let second = m.lab_host("start r0002");
    assert!(second.text.contains("said: no room\n"), "memory was promised twice: {}", second.text);
}

#[test]
fn a_scratch_disk_that_was_cut_off_gets_its_size() {
    let m = Machine::new(module_path!());
    does(&m, "create 1", "r0001");
    m.write("srv/lab/runs/r0001/scratch.img", "");
    does(&m, "start r0001", "on");
    let size = fs::metadata(m.path("srv/lab/runs/r0001/scratch.img")).unwrap().len();
    assert_eq!(size, 1 << 30, "a computer was started with a scratch disk of another size");
}

#[test]
fn a_computer_never_starts_without_its_limits() {
    let m = Machine::new(module_path!());
    does(&m, "create 1", "r0001");
    does(&m, "start r0001", "on");
    m.check();

    // Reloading may do nothing, and then it must not start.
    let m = Machine::new(module_path!());
    m.write("rules", r#"before() { case "$line" in *daemon-reload) exit 0;; esac; }"#);
    does(&m, "create 1", "r0001");
    let started = m.lab_host("start r0001");
    m.check();
    assert!(started.text.contains("systemd would start r0001 with limits"), "{}", started.text);
}

#[test]
fn unit_limits_and_jobs_prepare_outside_the_lab_lock() {
    let m = Machine::new(module_path!());
    // busctl and daemon-reload during fresh start prep must NOT hold srv/lab/.lock,
    // while `systemctl start computer@` MUST hold srv/lab/.lock.
    m.write(
        "rules",
        r#"before() { case "$line" in
            "busctl get-property "*|*"daemon-reload")
                perl -e 'use Fcntl ":flock"; open(F, "+<", "srv/lab/.lock"); exit(!flock(F, LOCK_EX | LOCK_NB))' ||
                    broken "limits prep held the lab lock: $line";;
            *"start computer@"*)
                perl -e 'use Fcntl ":flock"; open(F, "+<", "srv/lab/.lock"); exit(flock(F, LOCK_EX | LOCK_NB))' ||
                    broken "start computer@ did not hold the lab lock";;
        esac; }"#,
    );
    does(&m, "create 1", "r0001");
    does(&m, "start r0001", "on");
    m.check();
    assert!(m.path("srv/lab/jobs/r0001/limit").exists());
}

#[test]
fn prestart_revalidates_limits_and_jobs_under_lock() {
    let m = Machine::new(module_path!());
    // Tamper with both limits.conf and jobs/r0001/limit right after outside-lock pre-start finishes
    // (when Lock 3 runs `systemctl list-units`). start_within_memory must detect the drift and
    // restore both before `systemctl start computer@r0001`.
    m.write(
        "rules",
        r#"before() { case "$line" in
            *"list-units"*)
                if [ ! -f tampered ] && [ -f run/systemd/system/computer@r0001.service.d/limits.conf ]; then
                    touch tampered
                    printf '[Service]\nMemoryMax=999G\n' > run/systemd/system/computer@r0001.service.d/limits.conf
                    printf '999' > srv/lab/jobs/r0001/limit
                fi;;
            *"start computer@r0001"*)
                grep -q 'MemoryMax=999G' run/systemd/system/computer@r0001.service.d/limits.conf &&
                    broken "stale tampered limits.conf survived into start"
                [ "$(cat srv/lab/jobs/r0001/limit)" = "999" ] &&
                    broken "stale tampered jobs limit survived into start";;
        esac; }"#,
    );
    does(&m, "create 1", "r0001");
    does(&m, "start r0001", "on");
    m.check();
    assert!(m.path("tampered").exists(), "tamper hook must have fired");
    assert_eq!(std::fs::read_to_string(m.path("srv/lab/jobs/r0001/limit")).unwrap(), "0");
}

#[test]
fn failed_start_cleans_runtime_dir_and_auxiliary_units() {
    // 1. If `set_unit_limits` fails under the lock (e.g. after tampered limits.conf and broken reload),
    //    `evidence.sha256` must stay intact and neither `scratch.img` nor `/run/lab/r0001` may be left.
    let m = Machine::new(module_path!());
    does(&m, "create 1", "r0001");
    m.write("srv/lab/runs/r0001/evidence.sha256", "sealed-sentinel\n");
    m.write(
        "rules",
        r#"before() { case "$line" in
            *"list-units"*)
                if [ ! -f tampered ] && [ -f run/systemd/system/computer@r0001.service.d/limits.conf ]; then
                    touch tampered
                    rm -f loaded/computer@r0001
                    printf '[Service]\nMemoryMax=999G\n' > run/systemd/system/computer@r0001.service.d/limits.conf
                fi;;
            *"daemon-reload")
                [ ! -f tampered ] || exit 0;;
        esac; }"#,
    );
    let failed = m.lab_host("start r0001");
    assert!(!failed.ok, "expected start failure when limits reload fails: {}", failed.text);
    assert!(m.path("tampered").exists());
    assert!(!m.path("run/lab/r0001").exists(), "failed limits check left orphan /run/lab/r0001");
    assert!(!m.path("srv/lab/runs/r0001/scratch.img").exists(), "failed limits check left scratch.img");
    assert_eq!(
        m.read("srv/lab/runs/r0001/evidence.sha256"),
        "sealed-sentinel\n",
        "failed limits check deleted evidence.sha256"
    );

    // 2. If `systemctl start computer@r0001` fails partway (after auxiliary units like net@ came up),
    //    `start_within_memory` must stop auxiliary units and remove `/run/lab/r0001`.
    let m = Machine::new(module_path!());
    does(&m, "create 1", "r0001");
    m.write(
        "rules",
        r#"before() { case "$line" in
            "systemctl start computer@r0001")
                touch on/net@r0001 on/queue@r0001.socket on/trace@r0001.socket
                exit 1;;
        esac; }"#,
    );
    let failed = m.lab_host("start r0001");
    assert!(!failed.ok, "expected start failure: {}", failed.text);
    assert!(!m.path("run/lab/r0001").exists(), "failed systemctl start left orphan /run/lab/r0001");
    assert!(m.list("on").is_empty(), "failed systemctl start left auxiliary units on: {:?}", m.list("on"));
    m.check();
}

#[test]
fn prestart_revalidates_symlinked_limit_and_conf_files() {
    let m = Machine::new(module_path!());
    m.write("decoy-limit", "0");
    m.write(
        "rules",
        r#"before() { case "$line" in
            *"list-units"*)
                if [ ! -f planted ] && [ -f srv/lab/jobs/r0001/limit ]; then
                    touch planted
                    rm -f srv/lab/jobs/r0001/limit
                    ln -s "$PWD/decoy-limit" srv/lab/jobs/r0001/limit
                fi;;
        esac; }"#,
    );
    does(&m, "create 1", "r0001");
    does(&m, "start r0001", "on");
    m.check();
    assert!(m.path("planted").exists());
    assert!(
        !fs::symlink_metadata(m.path("srv/lab/jobs/r0001/limit"))
            .unwrap()
            .file_type()
            .is_symlink(),
        "symlinked jobs/r0001/limit survived into start"
    );
}

#[test]
fn start_runs_batch_rejects_aggregate_memory_without_starting_any_member() {
    let m = Machine::new(module_path!());
    // Room for 1 VM, NOT 2 VMs.
    m.write("room_mb", &(COMPUTER_MB * 2 - 1).to_string());
    does(&m, "create 1", "r0001");
    does(&m, "create 2", "r0002");

    let g16 = "1111222233334444";
    does(&m, &format!("start-batch {g16} r0001,r0002"), "no room");
    m.check();
    assert!(m.list("on").is_empty(), "no member may start on aggregate NoRoom: {:?}", m.list("on"));
    assert!(m.list("run/lab").is_empty(), "no runtime dir may be left: {:?}", m.list("run/lab"));
    assert!(
        !m.path("run/systemd/system/board-port@r0001.service.d/board.conf").exists(),
        "board.conf for r0001 must be cleaned on NoRoom"
    );
    assert!(
        !m.path("run/systemd/system/board-port@r0002.service.d/board.conf").exists(),
        "board.conf for r0002 must be cleaned on NoRoom"
    );
}

#[test]
fn start_runs_batch_rolls_back_all_members_atomically_on_second_start_failure() {
    let m = Machine::new(module_path!());
    does(&m, "create 1", "r0001");
    does(&m, "create 2", "r0002");
    m.write(
        "rules",
        r#"before() { case "$line" in
            "systemctl start computer@r0002")
                touch on/net@r0002 on/queue@r0002.socket on/trace@r0002.socket
                exit 1;;
        esac; }"#,
    );
    let g16 = "aaaa1111bbbb2222";
    let failed = m.lab_host(&format!("start-batch {g16} r0001,r0002"));
    assert!(!failed.ok, "expected batch start failure: {}", failed.text);
    m.check();
    assert!(
        m.list("on").is_empty(),
        "rollback must stop r0001, r0002, board-port@*, and aux units: {:?}",
        m.list("on")
    );
    assert!(
        m.list("run/lab").is_empty(),
        "rollback must remove /run/lab dirs for all members: {:?}",
        m.list("run/lab")
    );
    for run in ["r0001", "r0002"] {
        assert!(
            !m.path(&format!("run/systemd/system/board-port@{run}.service.d/board.conf")).exists(),
            "rollback must remove board.conf for {run}"
        );
    }
}

#[test]
fn failed_rollback_keeps_retry_handle() {
    for batch in [true, false] {
        let m = Machine::new(module_path!());
        does(&m, "create 1", "r0001");
        does(&m, "create 2", "r0002");
        let fail = if batch { "r0002" } else { "r0001" };
        m.write("rules", &format!(r#"before() {{ case "$line" in
            "systemctl start computer@{fail}") touch on/net@{fail}; exit 1 ;;
            "systemctl stop computer@r0001") exit 1 ;;
        esac; }}"#));
        let command = if batch { "start-batch aaaa1111bbbb2222 r0001,r0002" } else { "start r0001" };
        let result = m.lab_host(command);
        assert!(!result.ok && result.text.contains("rollback of r0001 failed"), "{result:?}");
        assert!(m.path("on/net@r0001").exists());
        assert!(m.path("run/lab/r0001").exists(), "failed rollback lost runtime marker");
        if batch {
            assert!(m.path("run/systemd/system/board-port@r0001.service.d/board.conf").exists());
        }
        m.write("rules", "");
        does(&m, "stop r0001", "stopped");
        assert!(m.list("on").is_empty() && m.list("run/lab").is_empty());
    }
}

#[test]
fn board_port_dropin_is_written_coalesced_and_removed_on_stop_run() {
    let m = Machine::new(module_path!());
    does(&m, "create 1", "r0001");
    does(&m, "create 2", "r0002");
    let g16 = "deadbeefcafebabe";
    does(&m, &format!("start-batch {g16} r0001,r0002"), "on");
    m.check();

    // Coalesced daemon-reload: at most one reload for the whole 2-member batch!
    let reloads = m.read("log").lines().filter(|l| *l == "systemctl daemon-reload").count();
    assert_eq!(reloads, 1, "expected 1 coalesced daemon-reload, got {reloads}");

    for (idx, run) in ["r0001", "r0002"].iter().enumerate() {
        let conf_path = format!("run/systemd/system/board-port@{run}.service.d/board.conf");
        let conf = m.read(&conf_path);
        assert!(conf.contains(&format!("BindPaths=/srv/lab/boards/{g16}\n")), "{conf}");
        assert!(conf.contains(&format!("BOARD_DIR=/srv/lab/boards/{g16}")), "{conf}");
        assert!(conf.contains(&format!("BOARD_MEMBER=m{idx}")), "{conf}");
        assert!(conf.contains("BOARD_ATTEMPT=1"), "{conf}");
        assert!(conf.contains("BOARD_MODE=live"), "{conf}");
        assert!(m.path(&format!("on/board-port@{run}.socket")).exists());
        assert!(m.path(&format!("on/computer@{run}")).exists());
    }

    // `stop_run` must stop `board-port@` socket/service and remove `board.conf` + empty drop-in dir.
    does(&m, "stop r0001", "stopped");
    does(&m, "stop r0002", "stopped");
    m.check();
    assert!(m.list("on").is_empty(), "stop_run left units on: {:?}", m.list("on"));
    for run in ["r0001", "r0002"] {
        assert!(!m.path(&format!("run/systemd/system/board-port@{run}.service.d/board.conf")).exists());
        assert!(!m.path(&format!("run/systemd/system/board-port@{run}.service.d")).exists());
    }

    // Manual `lab start r0001` afterwards MUST NOT re-expose `board-port@r0001.socket` or `board.conf`.
    does(&m, "start r0001", "on");
    m.check();
    assert!(m.path("on/computer@r0001").exists());
    assert!(!m.path("on/board-port@r0001.socket").exists());
    assert!(!m.path("run/systemd/system/board-port@r0001.service.d/board.conf").exists());
}
