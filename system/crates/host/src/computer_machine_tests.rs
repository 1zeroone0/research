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
