//! The collector stopped, refused or lied to at each step of a job. `lab` is a shell script here, and
//! what a crash leaves behind is put on disk before the collector starts, so nothing depends on timing.

use super::*;
use lab_primitives::JournalPermit;
use rules::RequestStatus;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

const RUN: &str = "r0001";
const CALLER: u32 = 1;

/// A collector's state folder, a `lab` that serves one job, and a job that notes each time it runs.
/// `/bin/sh` runs both of them, because macOS takes a quarter of a second to scan a new executable.
struct Bench {
    dir: PathBuf,
    id: String,
    key: u64,
    hash: [u8; 32],
}

impl Drop for Bench {
    fn drop(&mut self) {
        let _ = remove_tree_force(&self.dir);
    }
}

impl Bench {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("lab-crash-{name}-{}", std::process::id()));
        let _ = remove_tree_force(&dir);
        fs::create_dir_all(&dir).unwrap();
        let d = dir.display();
        let lab = format!(
            "case \"$1\" in\n\
             job-get) cat '{d}/request' ;;\n\
             job-put) cat > '{d}/put'; echo \"$3\" >> '{d}/answered'; [ ! -e '{d}/refuse' ] ;;\n\
             job-fence) cat '{d}/epoch' ;;\n\
             *) exit 1 ;;\nesac\n"
        );
        let job = format!(
            "echo ran >> '{d}/runs'\ncat '{d}/state/jobs.jsonl' > '{d}/journal-during-job'\n\
             printf answer > \"$OUT/answer\"\n"
        );
        fs::write(dir.join("lab"), lab).unwrap();
        fs::write(dir.join("profile"), "(version 1)\n(allow default)\n").unwrap();
        fs::create_dir_all(dir.join("python/packages/bin")).unwrap();
        std::os::unix::fs::symlink("/bin/sh", dir.join("python/packages/bin/python")).unwrap();
        fs::create_dir(dir.join("job")).unwrap();
        fs::write(dir.join("job/a.py"), job).unwrap();

        let (body, _) = pack_dir_bounded(&dir.join("job"), MAX_JOB_PAYLOAD_BYTES).unwrap();
        let head = json!({"args": ["base", "a.py"], "again": 0, "bytes": body.len()});
        write_file_atomic_with(&dir.join("request"), |f| write_frame(f, &head, &body)).unwrap();
        let hash = job_content_hash(&head, &body);
        let id = encode_hex(&hash[..8]);
        let key = u64::from_str_radix(&id, 16).unwrap();
        Self { dir, id, key, hash }
    }

    fn collector_with_base(&self, base: &str) -> InklingCollector {
        let at = |name: &str| self.dir.join(name).to_string_lossy().into_owned();
        let config = json!({
            "remote": ["/bin/sh", at("lab")], "state": at("state"), "profile": at("profile"),
            "python": at("python"), "base": base, "published": {}, "metal_cache_template": "",
        });
        InklingCollector::new(CollectorConfig::from_json(&config, "test").unwrap()).unwrap()
    }

    fn collector(&self) -> InklingCollector {
        self.collector_with_base("none")
    }

    fn journal(&self) -> Journal {
        fs::create_dir_all(self.dir.join("state")).unwrap();
        Journal::open(&self.dir.join("state/jobs.jsonl")).unwrap()
    }

    fn admit(&self, journal: &mut Journal) -> JournalPermit {
        match journal.admit(CALLER, self.key, &self.hash, json!({})).unwrap() {
            JournalAdmission::Fresh(permit) => permit,
            _ => panic!("the job is not new"),
        }
    }

    fn saved_reply(&self) -> PathBuf {
        self.dir.join("state/results").join(format!("{RUN}-{}", self.id))
    }

    fn saved_input(&self) -> PathBuf {
        saved_input_path(&self.dir.join("state"), RUN, &self.id)
    }

    fn save_reply(&self, epoch: u64, body: &[u8]) {
        fs::create_dir_all(self.dir.join("state/results")).unwrap();
        let head = json!({"status": "done", "exit": 0, "bytes": body.len()});
        let head = stamp_worker_fence_header(head, "mac", epoch);
        write_file_atomic_with(&self.saved_reply(), |f| write_frame(f, &head, body)).unwrap();
    }

    /// The disk of a collector that finished the job under `epoch`.
    fn finish_job(&self, epoch: u64, body: &[u8]) {
        let mut journal = self.journal();
        let permit = self.admit(&mut journal);
        self.save_reply(epoch, body);
        let output = encode_hex(&sha256_length_prefixed(&[body]));
        journal.record_reply(permit, json!({"output": output})).unwrap();
    }

    fn sent(&self) -> Option<(Value, Vec<u8>)> {
        let put = File::open(self.dir.join("put")).ok()?;
        Some(read_frame_bounded(put, MAX_JOB_RESULT_BYTES).unwrap())
    }

    fn runs(&self) -> usize {
        fs::read_to_string(self.dir.join("runs")).map_or(0, |s| s.lines().count())
    }
}

#[test]
fn a_job_left_unfinished_is_not_run_again() {
    let bench = Bench::new("unfinished");
    drop(bench.admit(&mut bench.journal())); // the collector died during the job
    let answered = bench.collector().process_job(&mut bench.journal(), RUN, &bench.id, 2);
    let (head, body) = bench.sent().unwrap_or_default();
    let status = head["status"].as_str().unwrap_or_default();
    assert!(
        answered.is_ok() && status.starts_with("outcome unknown") && body.is_empty(),
        "a job whose outcome is unknown was run again: {answered:?} {head}"
    );
    assert_eq!(head["worker_epoch"], 2, "the reply doesn't carry the current epoch");
}

#[test]
fn a_finished_job_is_answered_under_the_current_epoch() {
    let bench = Bench::new("replay-epoch");
    bench.finish_job(1, b"answer");
    bench.collector().process_job(&mut bench.journal(), RUN, &bench.id, 2).unwrap();
    let (head, body) = bench.sent().unwrap();
    assert_eq!(body, b"answer");
    assert_eq!(head["worker_epoch"], 2, "a saved reply was sent under the epoch it was made in");
}

#[test]
fn a_saved_reply_that_changed_is_not_sent() {
    let bench = Bench::new("replay-changed");
    bench.finish_job(1, b"answer");
    bench.save_reply(1, b"Answer");
    let sent = bench.collector().process_job(&mut bench.journal(), RUN, &bench.id, 2);
    assert!(
        sent.is_err() && bench.sent().is_none(),
        "a saved reply that is not what the journal recorded was sent"
    );
}

#[test]
fn a_saved_input_that_changed_is_not_sent() {
    let bench = Bench::new("replay-input-changed");
    bench.collector().process_job(&mut bench.journal(), RUN, &bench.id, 1).unwrap();
    assert_eq!(bench.runs(), 1);
    verify_saved_input_frame(&bench.saved_input(), &bench.hash).unwrap();
    let (req_h, req_b) =
        read_frame_bounded_exact(File::open(bench.dir.join("request")).unwrap(), MAX_JOB_PAYLOAD_BYTES)
            .unwrap();
    let (saved_h, saved_b) =
        read_frame_bounded_exact(File::open(bench.saved_input()).unwrap(), MAX_JOB_PAYLOAD_BYTES)
            .unwrap();
    assert_eq!((saved_h["args"].clone(), saved_b), (req_h["args"].clone(), req_b));
    let results = fs::read_dir(bench.dir.join("state/results")).unwrap();
    let results: Vec<_> = results.map(|f| f.unwrap().path()).collect();
    assert_eq!(results, [bench.saved_reply()], "experiments read every file here as a reply");
    fs::remove_file(bench.dir.join("put")).unwrap();
    let mut tampered = fs::read(bench.saved_input()).unwrap();
    let last = tampered.len() - 1;
    tampered[last] ^= 0xff;
    fs::write(bench.saved_input(), tampered).unwrap();
    let sent = bench.collector().process_job(&mut bench.journal(), RUN, &bench.id, 2);
    assert!(
        sent.is_err() && bench.sent().is_none(),
        "a saved input that changed on disk was accepted"
    );
}

#[test]
fn a_reply_that_is_refused_is_an_error_and_is_sent_again() {
    let bench = Bench::new("refused-put");
    bench.finish_job(1, b"answer");
    let (collector, mut journal) = (bench.collector(), bench.journal());
    fs::write(bench.dir.join("refuse"), "").unwrap();
    // The caller fetches a new epoch only after an error, so a stale one would be used for ever.
    let refused = collector.process_job(&mut journal, RUN, &bench.id, 2);
    assert!(refused.is_err(), "a reply that lab refused was taken for delivered");
    fs::remove_file(bench.dir.join("refuse")).unwrap();
    collector.process_job(&mut journal, RUN, &bench.id, 3).unwrap();
    assert_eq!(bench.sent().unwrap().0["worker_epoch"], 3);
}

#[test]
fn a_job_is_not_started_on_weights_that_cannot_be_verified() {
    let bench = Bench::new("weights");
    let missing = bench.dir.join("weights").to_string_lossy().into_owned();
    let mut journal = bench.journal();
    let ran = bench.collector_with_base(&missing).process_job(&mut journal, RUN, &bench.id, 1);
    assert!(
        ran.is_err() && journal.status(CALLER, bench.key).is_none(),
        "a job was started on weights that could not be verified"
    );
}

#[test]
fn a_job_that_does_not_match_its_name_is_not_started() {
    let bench = Bench::new("name");
    let (mut journal, other) = (bench.journal(), "0123456789abcdef");
    let ran = bench.collector().process_job(&mut journal, RUN, other, 1);
    let key = u64::from_str_radix(other, 16).unwrap();
    assert!(
        ran.is_err() && journal.status(CALLER, key).is_none() && bench.sent().is_none(),
        "a job was answered under the name of another"
    );
}

#[test]
fn an_epoch_older_than_the_last_is_refused() {
    let bench = Bench::new("fence");
    let collector = bench.collector();
    fs::write(bench.dir.join("epoch"), "3\n").unwrap();
    assert_eq!(collector.fence(2).unwrap(), 3);
    assert!(collector.fence(4).is_err(), "job-fence went back to an older epoch and was believed");
}

#[test]
fn a_job_that_keeps_failing_does_not_hold_up_the_others() {
    let bench = Bench::new("queue");
    fs::write(bench.dir.join("epoch"), "2\n").unwrap();
    let (collector, mut journal, mut epoch) = (bench.collector(), bench.journal(), 1);
    // `lab` serves the same job under both names, so the first never matches its own.
    let listed = format!("{RUN} 0123456789abcdef\n{RUN} {}\n", bench.id);
    let (answered, failed) = collector.answer_listed(&mut journal, &listed, &mut epoch).unwrap();
    let sent = fs::read_to_string(bench.dir.join("answered")).unwrap_or_default();
    assert_eq!(sent, format!("{}\n", bench.id), "a job waits behind one that can't be answered");
    assert_eq!((answered, epoch), (1, 2), "it is answered under a new epoch");
    assert!(failed.unwrap().to_string().contains("does not match its name"));
}

/// Its paths are the next job's too.
#[test]
fn a_job_that_outlived_its_collector_is_killed_before_the_next() {
    let bench = Bench::new("left-over");
    let state = bench.dir.join("state");
    fs::create_dir_all(&state).unwrap();
    let job = |cost: PathBuf| {
        let mut time = Command::new("/usr/bin/time");
        let job = time.arg("-l").arg("-o").arg(cost).args(["/bin/sleep", "5"]);
        let mut job = job.stderr(Stdio::null()).process_group(0).spawn().unwrap();
        thread::spawn(move || job.wait().unwrap())
    };
    let left = job(state.canonicalize().unwrap().join("cost"));
    let of_another = job(bench.dir.canonicalize().unwrap().join("other-state-cost"));
    thread::sleep(Duration::from_millis(300)); // until both run `time`
    bench.collector();
    assert_eq!(left.join().unwrap().signal(), Some(libc::SIGKILL), "a job was left running");
    assert!(!of_another.is_finished(), "a job of another collector was killed");
}

/// Making the saved reply impossible to write is what shows the order: it must be on disk first.
#[test]
fn a_reply_that_was_not_saved_is_not_recorded_as_given() {
    let bench = Bench::new("unsaved");
    fs::create_dir_all(bench.saved_reply().join("in-the-way")).unwrap();
    let mut journal = bench.journal();
    let ran = bench.collector().process_job(&mut journal, RUN, &bench.id, 1);
    assert_eq!(bench.runs(), 1, "the job must run for its reply to be saved");
    assert_ne!(
        journal.status(CALLER, bench.key),
        Some(RequestStatus::Replied),
        "the journal says a reply was given that was never saved"
    );
    assert!(ran.is_err() && bench.sent().is_none());
}

/// Runs one job, then starts a new collector from every state its disk went through on the way.
#[test]
fn a_job_runs_once_wherever_the_collector_dies() {
    let bench = Bench::new("every-step");
    bench.collector().process_job(&mut bench.journal(), RUN, &bench.id, 1).unwrap();
    let (first, answer) = bench.sent().unwrap();
    assert_eq!((&first["status"], bench.runs()), (&json!("done"), 1), "{first}");
    verify_saved_input_frame(&bench.saved_input(), &bench.hash).unwrap();
    let journal_path = bench.dir.join("state/jobs.jsonl");
    let (log, reply) = (fs::read(&journal_path).unwrap(), fs::read(bench.saved_reply()).unwrap());
    let during = fs::read(bench.dir.join("journal-during-job")).unwrap();

    for (step, log, saved, status) in [
        ("during the job", &during[..], false, "outcome unknown"),
        ("after saving the reply", &during[..], true, "outcome unknown"),
        ("while recording it", &log[..log.len() - 1], true, "outcome unknown"),
        ("before sending it", &log[..], true, "done"),
    ] {
        fs::write(&journal_path, log).unwrap();
        fs::remove_file(bench.saved_reply()).ok();
        if saved {
            fs::write(bench.saved_reply(), &reply).unwrap();
        }
        bench.collector().process_job(&mut bench.journal(), RUN, &bench.id, 2).unwrap();
        verify_saved_input_frame(&bench.saved_input(), &bench.hash).unwrap();
        let (head, body) = bench.sent().unwrap();
        assert_eq!(bench.runs(), 1, "the job ran again after a crash {step}");
        assert!(head["status"].as_str().unwrap().starts_with(status), "{step}: {head}");
        assert_eq!(head["worker_epoch"], 2, "{step}");
        assert_eq!(body, if status == "done" { &answer[..] } else { b"" }, "{step}");
    }
}

// ============================================================================
// Persistent Turn Worker, Metal Cache & `$OUT` Escape Crash Tests (C13-C24)
// ============================================================================

struct TurnBench {
    dir: PathBuf,
}

impl Drop for TurnBench {
    fn drop(&mut self) {
        let _ = remove_tree_force(&self.dir);
    }
}

impl TurnBench {
    fn new(name: &str, worker_body: &str) -> Self {
        let dir = std::env::temp_dir()
            .canonicalize()
            .unwrap_or_else(|_| std::env::temp_dir())
            .join(format!("lab-turn-crash-{name}-{}", std::process::id()));
        let _ = remove_tree_force(&dir);
        fs::create_dir_all(&dir).unwrap();
        let d = dir.display();
        let lab = format!(
            "case \"$1\" in\n\
             job-get) cat '{d}/req-'\"$3\" ;;\n\
             job-put) cat > '{d}/put-'\"$3\"; echo \"$3\" >> '{d}/answered'; [ ! -e '{d}/refuse' ] ;;\n\
             job-fence) cat '{d}/epoch' ;;\n\
             *) exit 1 ;;\nesac\n"
        );
        fs::write(dir.join("lab"), lab).unwrap();
        fs::write(dir.join("epoch"), "1\n").unwrap();
        fs::write(dir.join("profile"), "(version 1)\n(allow default)\n").unwrap();
        fs::create_dir_all(dir.join("python/packages/bin")).unwrap();
        std::os::unix::fs::symlink("/bin/sh", dir.join("python/packages/bin/python")).unwrap();
        fs::write(dir.join("worker.sh"), worker_body).unwrap();
        Self { dir }
    }

    fn default_worker_body(dir: &Path) -> String {
        let d = dir.display();
        format!(
            "exec 3>&1 1>&2\n\
             echo \"0 100 100\" >&3\n\
             while IFS= read -r seq; do\n\
               [ -n \"$seq\" ] || exit 0\n\
               echo \"$$\" >> '{d}/pids'\n\
               printf '{{\"ok\":true,\"role\":\"assistant\",\"content\":\"ok %s\",\"done\":true,\"finish_reason\":\"stop\",\"tool_calls\":[]}}' \"$seq\" > \"$OUT/response-$seq.json\"\n\
               echo \"$seq 100 110\" >&3\n\
             done\n"
        )
    }

    fn warm_collector(&self, idle_secs: u64, timeout_secs: u64) -> InklingCollector {
        self.warm_collector_with_ckpt("none", json!({}), idle_secs, timeout_secs)
    }

    fn warm_collector_with_ckpt(
        &self,
        base: &str,
        published: Value,
        idle_secs: u64,
        timeout_secs: u64,
    ) -> InklingCollector {
        let at = |name: &str| self.dir.join(name).to_string_lossy().into_owned();
        let config = json!({
            "remote": ["/bin/sh", at("lab")],
            "state": at("state"),
            "profile": at("profile"),
            "python": at("python"),
            "base": base,
            "published": published,
            "turn_idle_secs": idle_secs,
            "turn_timeout_secs": timeout_secs,
            "metal_cache_template": "",
        });
        let mut c =
            InklingCollector::new(CollectorConfig::from_json(&config, "test").unwrap()).unwrap();
        c.set_test_worker_script(self.dir.join("worker.sh"));
        c
    }

    fn journal(&self) -> Journal {
        fs::create_dir_all(self.dir.join("state")).unwrap();
        Journal::open(&self.dir.join("state/jobs.jsonl")).unwrap()
    }

    fn enqueue_turn(&self, ckpt: &str, turn: u64, prompt: &str) -> (String, [u8; 32]) {
        let body = serde_json::to_vec(&json!({
            "messages": [{"role": "user", "content": prompt}],
            "turn": turn,
        }))
        .unwrap();
        let head = json!({
            "kind": "turn",
            "checkpoint": ckpt,
            "args": ["turn", ckpt],
            "again": turn,
            "bytes": body.len(),
        });
        let hash = job_content_hash(&head, &body);
        let id = encode_hex(&hash[..8]);
        write_file_atomic_with(&self.dir.join(format!("req-{id}")), |f| {
            write_frame(f, &head, &body)
        })
        .unwrap();
        (id, hash)
    }

    fn enqueue_script(&self, ckpt: &str, script_body: &str) -> String {
        let job_dir = self.dir.join("script-job");
        let _ = remove_tree_force(&job_dir);
        fs::create_dir_all(&job_dir).unwrap();
        fs::write(job_dir.join("s.py"), script_body).unwrap();
        let (body, _) = pack_dir_bounded(&job_dir, MAX_JOB_PAYLOAD_BYTES).unwrap();
        let head = json!({"args": [ckpt, "s.py"], "again": 0, "bytes": body.len()});
        let hash = job_content_hash(&head, &body);
        let id = encode_hex(&hash[..8]);
        write_file_atomic_with(&self.dir.join(format!("req-{id}")), |f| {
            write_frame(f, &head, &body)
        })
        .unwrap();
        id
    }

    fn sent_for(&self, id: &str) -> Option<(Value, Vec<u8>)> {
        let put = File::open(self.dir.join(format!("put-{id}"))).ok()?;
        Some(read_frame_bounded(put, MAX_JOB_RESULT_BYTES).unwrap())
    }

    fn pids(&self) -> Vec<i32> {
        fs::read_to_string(self.dir.join("pids"))
            .unwrap_or_default()
            .lines()
            .filter_map(|l| l.trim().parse::<i32>().ok())
            .collect()
    }
}

#[test]
fn two_turns_of_a_run_share_a_worker() {
    let probe = std::env::temp_dir()
        .canonicalize()
        .unwrap_or_else(|_| std::env::temp_dir())
        .join(format!("lab-turn-crash-share-{}", std::process::id()));
    let body = TurnBench::default_worker_body(&probe);
    let bench = TurnBench::new("share", &body);
    let (collector, mut journal) = (bench.warm_collector(60, 30), bench.journal());
    let (id1, _) = bench.enqueue_turn("base", 1, "first");
    let (id2, _) = bench.enqueue_turn("base", 2, "second");
    collector.process_job(&mut journal, RUN, &id1, 1).unwrap();
    collector.process_job(&mut journal, RUN, &id2, 1).unwrap();
    let pids = bench.pids();
    assert!(
        pids.len() == 2 && pids[0] == pids[1],
        "two turns of one run did not share a worker: {pids:?}"
    );
    let (h1, _) = bench.sent_for(&id1).unwrap();
    let (h2, _) = bench.sent_for(&id2).unwrap();
    assert_eq!(h1["worker"]["turn"], 1);
    assert!(h1["worker"]["load_ms"].is_u64());
    assert_eq!(h2["worker"]["turn"], 2);
    assert!(h2["worker"]["load_ms"].is_null());
}

#[test]
fn a_script_never_meets_a_worker() {
    let probe = std::env::temp_dir()
        .canonicalize()
        .unwrap_or_else(|_| std::env::temp_dir())
        .join(format!("lab-turn-crash-script-evict-{}", std::process::id()));
    let body = TurnBench::default_worker_body(&probe);
    let bench = TurnBench::new("script-evict", &body);
    let (collector, mut journal) = (bench.warm_collector(60, 30), bench.journal());
    let (turn_id, _) = bench.enqueue_turn("base", 1, "warm");
    collector.process_job(&mut journal, RUN, &turn_id, 1).unwrap();
    let wpid = bench.pids()[0];

    let d = bench.dir.display();
    let script = format!(
        "if kill -0 {wpid} 2>/dev/null; then echo ALIVE > '{d}/seen'; else echo DEAD > '{d}/seen'; fi\n\
         printf ok > \"$OUT/ok\"\n"
    );
    let script_id = bench.enqueue_script("base", &script);
    collector.process_job(&mut journal, RUN, &script_id, 1).unwrap();
    let seen = fs::read_to_string(bench.dir.join("seen")).unwrap_or_default();
    assert_eq!(
        seen.trim(),
        "DEAD",
        "the worker was still alive when the script ran"
    );
}

#[test]
fn a_turn_of_another_run_gets_a_new_worker() {
    let probe = std::env::temp_dir()
        .canonicalize()
        .unwrap_or_else(|_| std::env::temp_dir())
        .join(format!("lab-turn-crash-other-run-{}", std::process::id()));
    let body = TurnBench::default_worker_body(&probe);
    let bench = TurnBench::new("other-run", &body);
    let (collector, mut journal) = (bench.warm_collector(60, 30), bench.journal());
    let (id1, _) = bench.enqueue_turn("base", 1, "run1");
    let (id2, _) = bench.enqueue_turn("base", 2, "run2");
    collector.process_job(&mut journal, "r0001", &id1, 1).unwrap();
    collector.process_job(&mut journal, "r0002", &id2, 1).unwrap();
    let pids = bench.pids();
    assert!(
        pids.len() == 2 && pids[0] != pids[1],
        "another run reused the previous run's worker: {pids:?}"
    );
}

#[test]
fn a_changed_tokenizer_gets_a_new_worker() {
    let probe = std::env::temp_dir()
        .canonicalize()
        .unwrap_or_else(|_| std::env::temp_dir())
        .join(format!("lab-turn-crash-tokenizer-{}", std::process::id()));
    let body = TurnBench::default_worker_body(&probe);
    let bench = TurnBench::new("tokenizer", &body);
    let ckpt = bench.dir.join("ckpt");
    fs::create_dir_all(&ckpt).unwrap();
    let st_bytes = b"0123456789safetensors";
    fs::write(ckpt.join("model.safetensors"), st_bytes).unwrap();
    fs::write(ckpt.join("tokenizer.json"), b"{\"v\":1}").unwrap();
    let published = json!({
        "base": {
            "model.safetensors": encode_hex(&Sha256::digest(st_bytes)),
        }
    });
    let (collector, mut journal) = (
        bench.warm_collector_with_ckpt(&ckpt.to_string_lossy(), published, 60, 30),
        bench.journal(),
    );
    let (id1, _) = bench.enqueue_turn("base", 1, "before");
    let (id2, _) = bench.enqueue_turn("base", 2, "after");
    collector.process_job(&mut journal, RUN, &id1, 1).unwrap();

    // Update tokenizer.json atomically (new size & inode) while leaving model.safetensors untouched.
    write_file_atomic_with(&ckpt.join("tokenizer.json"), |f| {
        f.write_all(b"{\"v\":2,\"changed\":true}")
    })
    .unwrap();
    collector.process_job(&mut journal, RUN, &id2, 1).unwrap();
    let pids = bench.pids();
    assert!(
        pids.len() == 2 && pids[0] != pids[1],
        "a changed tokenizer reused the old worker: {pids:?}"
    );
}

#[test]
fn a_worker_that_outlived_its_collector_is_killed() {
    let probe = std::env::temp_dir()
        .canonicalize()
        .unwrap_or_else(|_| std::env::temp_dir())
        .join(format!("lab-turn-crash-stray-worker-{}", std::process::id()));
    let body = TurnBench::default_worker_body(&probe);
    let bench = TurnBench::new("stray-worker", &body);
    let mut journal = bench.journal();
    let (id1, _) = bench.enqueue_turn("base", 1, "warm");

    let wpid = {
        let collector = bench.warm_collector(60, 30);
        collector.process_job(&mut journal, RUN, &id1, 1).unwrap();
        let pid = bench.pids()[0];
        // Forget ONLY the worker (never the collector, so the slot lock is released cleanly).
        let leaked = collector
            .take_worker_for_test()
            .expect("worker should be parked after turn 1");
        std::mem::forget(leaked);
        pid
    };
    assert_eq!(
        unsafe { libc::kill(wpid, 0) },
        0,
        "leaked worker should still be alive before restart"
    );

    // Next collector must kill the orphaned worker via kill_leftover_job.
    let _next = bench.warm_collector(60, 30);
    let still_alive = unsafe { libc::kill(wpid, 0) } == 0;
    if still_alive {
        unsafe {
            libc::kill(wpid, libc::SIGKILL);
        }
    }
    assert!(!still_alive, "a worker was left running");
}

#[test]
fn memory_is_not_awaited_while_a_worker_holds_it() {
    let probe = std::env::temp_dir()
        .canonicalize()
        .unwrap_or_else(|_| std::env::temp_dir())
        .join(format!("lab-turn-crash-mem-pressure-{}", std::process::id()));
    let body = TurnBench::default_worker_body(&probe);
    let bench = TurnBench::new("mem-pressure", &body);
    let (mut collector, mut journal) = (bench.warm_collector(60, 30), bench.journal());
    let (id1, _) = bench.enqueue_turn("base", 1, "warm");
    let (id2, _) = bench.enqueue_turn("base", 2, "after-pressure");
    collector.process_job(&mut journal, RUN, &id1, 1).unwrap();
    let wpid = bench.pids()[0];

    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cb = Arc::clone(&calls);
    collector.set_test_memory_healthy(move || {
        let n = calls_cb.fetch_add(1, Ordering::SeqCst) + 1;
        let alive = unsafe { libc::kill(wpid, 0) } == 0;
        if n == 1 {
            assert!(alive, "worker should be alive on first memory check");
            return false;
        }
        assert!(
            !alive,
            "waited for memory while holding a worker (call {n})"
        );
        true
    });

    let mut epoch = 1u64;
    let listed = format!("{RUN} {id2}\n");
    let (answered, failed) = collector
        .answer_listed(&mut journal, &listed, &mut epoch)
        .unwrap();
    assert_eq!(answered, 1);
    assert!(failed.is_none());
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}

#[test]
fn a_failed_turn_keeps_its_exit_code_and_ends_the_worker() {
    let probe = std::env::temp_dir()
        .canonicalize()
        .unwrap_or_else(|_| std::env::temp_dir())
        .join(format!("lab-turn-crash-failed-turn-{}", std::process::id()));
    let d = probe.display();
    let worker_body = format!(
        "exec 3>&1 1>&2\n\
         echo \"0 100 100\" >&3\n\
         while IFS= read -r seq; do\n\
           [ -n \"$seq\" ] || exit 0\n\
           echo \"$$\" >> '{d}/pids'\n\
           body=$(cat \"$IN/request-$seq.json\")\n\
           case \"$body\" in\n\
             *EMPTY_RESP*)\n\
               : > \"$OUT/response-$seq.json\"\n\
               echo \"$seq 100 110\" >&3\n\
               ;;\n\
             *EXIT_7*)\n\
               echo \"boom\" >&2\n\
               exit 7\n\
               ;;\n\
             *)\n\
               printf '{{\"ok\":true,\"role\":\"assistant\",\"content\":\"ok %s\",\"done\":true,\"finish_reason\":\"stop\",\"tool_calls\":[]}}' \"$seq\" > \"$OUT/response-$seq.json\"\n\
               echo \"$seq 100 110\" >&3\n\
               ;;\n\
           esac\n\
         done\n"
    );
    let bench = TurnBench::new("failed-turn", &worker_body);
    let (collector, mut journal) = (bench.warm_collector(60, 30), bench.journal());
    let (id1, _) = bench.enqueue_turn("base", 1, "good");
    let (id2, _) = bench.enqueue_turn("base", 2, "EMPTY_RESP");
    let (id3, _) = bench.enqueue_turn("base", 3, "good-after-empty");
    let (id4, _) = bench.enqueue_turn("base", 4, "EXIT_7");
    let (id5, _) = bench.enqueue_turn("base", 5, "good-after-exit7");

    collector.process_job(&mut journal, RUN, &id1, 1).unwrap();
    collector.process_job(&mut journal, RUN, &id2, 1).unwrap();
    let (h2, b2) = bench.sent_for(&id2).unwrap();
    assert_ne!(h2["status"], "done");
    assert!(b2.is_empty());

    collector.process_job(&mut journal, RUN, &id3, 1).unwrap();
    let pids = bench.pids();
    assert!(
        pids.len() == 3 && pids[2] != pids[0],
        "a failed turn kept the broken worker: {pids:?}"
    );

    collector.process_job(&mut journal, RUN, &id4, 1).unwrap();
    let (h4, b4) = bench.sent_for(&id4).unwrap();
    assert_eq!(h4["exit"], 7, "exit code not preserved: {h4}");
    assert_eq!(h4["status"], "turn failed (exit 7)");
    assert!(b4.is_empty());

    collector.process_job(&mut journal, RUN, &id5, 1).unwrap();
    let pids = bench.pids();
    assert!(
        pids.len() == 5 && pids[4] != pids[2],
        "a crashed turn kept the old worker: {pids:?}"
    );
}

#[test]
fn an_answer_to_another_request_is_refused() {
    let probe = std::env::temp_dir()
        .canonicalize()
        .unwrap_or_else(|_| std::env::temp_dir())
        .join(format!("lab-turn-crash-wrong-seq-{}", std::process::id()));
    let d = probe.display();
    let worker_body = format!(
        "exec 3>&1 1>&2\n\
         echo \"0 100 100\" >&3\n\
         while IFS= read -r seq; do\n\
           [ -n \"$seq\" ] || exit 0\n\
           echo \"$$\" >> '{d}/pids'\n\
           printf '{{\"ok\":true,\"role\":\"assistant\",\"content\":\"ok %s\",\"done\":true,\"finish_reason\":\"stop\",\"tool_calls\":[]}}' \"$seq\" > \"$OUT/response-$seq.json\"\n\
           if [ \"$seq\" = \"2\" ]; then echo \"1 100 110\" >&3; else echo \"$seq 100 110\" >&3; fi\n\
         done\n"
    );
    let bench = TurnBench::new("wrong-seq", &worker_body);
    let (collector, mut journal) = (bench.warm_collector(60, 30), bench.journal());
    let (id1, _) = bench.enqueue_turn("base", 1, "t1");
    let (id2, _) = bench.enqueue_turn("base", 2, "t2");
    collector.process_job(&mut journal, RUN, &id1, 1).unwrap();
    collector.process_job(&mut journal, RUN, &id2, 1).unwrap();
    let (h2, b2) = bench.sent_for(&id2).unwrap();
    assert!(
        h2["status"] != "done" && b2.is_empty(),
        "an answer for another request was accepted: {h2}"
    );
}

#[test]
fn a_response_behind_a_link_is_refused() {
    let probe = std::env::temp_dir()
        .canonicalize()
        .unwrap_or_else(|_| std::env::temp_dir())
        .join(format!("lab-turn-crash-link-resp-{}", std::process::id()));
    let outside = probe.join("outside");
    let worker_body = format!(
        "exec 3>&1 1>&2\n\
         echo \"0 100 100\" >&3\n\
         while IFS= read -r seq; do\n\
           [ -n \"$seq\" ] || exit 0\n\
           rmdir \"$OUT\" && ln -s '{}' \"$OUT\"\n\
           echo \"$seq 100 110\" >&3\n\
         done\n",
        outside.display()
    );
    let bench = TurnBench::new("link-resp", &worker_body);
    fs::create_dir_all(&outside).unwrap();
    fs::write(
        outside.join("response-1.json"),
        r#"{"ok":true,"role":"assistant","content":"stolen","done":true,"finish_reason":"stop","tool_calls":[]}"#,
    )
    .unwrap();
    let (collector, mut journal) = (bench.warm_collector(60, 30), bench.journal());
    let (id1, _) = bench.enqueue_turn("base", 1, "t1");
    collector.process_job(&mut journal, RUN, &id1, 1).unwrap();
    let (h1, b1) = bench.sent_for(&id1).unwrap();
    assert!(
        h1["status"] != "done" && b1.is_empty(),
        "a response behind a symlinked OUT was accepted: {h1}"
    );
}

#[test]
fn a_turn_logs_only_itself() {
    let probe = std::env::temp_dir()
        .canonicalize()
        .unwrap_or_else(|_| std::env::temp_dir())
        .join(format!("lab-turn-crash-turn-log-{}", std::process::id()));
    let d = probe.display();
    let worker_body = format!(
        "exec 3>&1 1>&2\n\
         echo \"0 100 100\" >&3\n\
         while IFS= read -r seq; do\n\
           [ -n \"$seq\" ] || exit 0\n\
           echo \"$$\" >> '{d}/pids'\n\
           echo \"MARKER_TURN_$seq\" >&2\n\
           printf '{{\"ok\":true,\"role\":\"assistant\",\"content\":\"ok %s\",\"done\":true,\"finish_reason\":\"stop\",\"tool_calls\":[]}}' \"$seq\" > \"$OUT/response-$seq.json\"\n\
           echo \"$seq 100 110\" >&3\n\
         done\n"
    );
    let bench = TurnBench::new("turn-log", &worker_body);
    let (collector, mut journal) = (bench.warm_collector(60, 30), bench.journal());
    let (id1, _) = bench.enqueue_turn("base", 1, "t1");
    let (id2, _) = bench.enqueue_turn("base", 2, "t2");
    collector.process_job(&mut journal, RUN, &id1, 1).unwrap();
    collector.process_job(&mut journal, RUN, &id2, 1).unwrap();
    let (h1, _) = bench.sent_for(&id1).unwrap();
    let (h2, _) = bench.sent_for(&id2).unwrap();
    assert!(h1["log"].as_str().unwrap_or("").contains("MARKER_TURN_1"));
    let log2 = h2["log"].as_str().unwrap_or("");
    assert!(log2.contains("MARKER_TURN_2"), "missing turn 2 log: {log2:?}");
    assert!(
        !log2.contains("MARKER_TURN_1"),
        "a turn's log included an earlier turn: {log2:?}"
    );
}

#[test]
fn a_worker_past_its_idle_limit_is_not_used() {
    let probe = std::env::temp_dir()
        .canonicalize()
        .unwrap_or_else(|_| std::env::temp_dir())
        .join(format!("lab-turn-crash-idle-limit-{}", std::process::id()));
    let body = TurnBench::default_worker_body(&probe);
    let bench = TurnBench::new("idle-limit", &body);
    let (collector, mut journal) = (bench.warm_collector(10, 30), bench.journal());
    let (id1, _) = bench.enqueue_turn("base", 1, "t1");
    let (id2, _) = bench.enqueue_turn("base", 2, "t2");
    collector.process_job(&mut journal, RUN, &id1, 1).unwrap();
    collector.backdate_worker_idle_for_test(Duration::from_secs(20));
    collector.process_job(&mut journal, RUN, &id2, 1).unwrap();
    let pids = bench.pids();
    assert!(
        pids.len() == 2 && pids[0] != pids[1],
        "a worker past its idle limit was reused: {pids:?}"
    );
}

#[test]
fn a_late_turn_is_killed_and_the_next_is_answered() {
    let probe = std::env::temp_dir()
        .canonicalize()
        .unwrap_or_else(|_| std::env::temp_dir())
        .join(format!("lab-turn-crash-late-turn-{}", std::process::id()));
    let d = probe.display();
    let worker_body = format!(
        "exec 3>&1 1>&2\n\
         echo \"0 100 100\" >&3\n\
         while IFS= read -r seq; do\n\
           [ -n \"$seq\" ] || exit 0\n\
           echo \"$$\" >> '{d}/pids'\n\
           case \"$(cat \"$IN/request-$seq.json\")\" in\n\
             *SLOW_TURN*) /bin/sleep 10 ;;\n\
           esac\n\
           printf '{{\"ok\":true,\"role\":\"assistant\",\"content\":\"ok %s\",\"done\":true,\"finish_reason\":\"stop\",\"tool_calls\":[]}}' \"$seq\" > \"$OUT/response-$seq.json\"\n\
           echo \"$seq 100 110\" >&3\n\
         done\n"
    );
    let bench = TurnBench::new("late-turn", &worker_body);
    let (collector, mut journal) = (bench.warm_collector(60, 1), bench.journal());
    let (id1, _) = bench.enqueue_turn("base", 1, "fast1");
    let (id2, _) = bench.enqueue_turn("base", 2, "SLOW_TURN");
    let (id3, _) = bench.enqueue_turn("base", 3, "fast3");

    collector.process_job(&mut journal, RUN, &id1, 1).unwrap();
    let pid1 = bench.pids()[0];

    collector.process_job(&mut journal, RUN, &id2, 1).unwrap();
    let (h2, b2) = bench.sent_for(&id2).unwrap();
    assert_eq!(h2["exit"], 124, "expected timeout exit 124: {h2}");
    assert!(b2.is_empty());
    assert!(
        unsafe { libc::kill(pid1, 0) } != 0,
        "a timed-out worker was kept alive"
    );

    collector.process_job(&mut journal, RUN, &id3, 1).unwrap();
    let (h3, _) = bench.sent_for(&id3).unwrap();
    assert_eq!(h3["status"], "done", "next turn after timeout failed: {h3}");
    let pids = bench.pids();
    assert!(pids.len() == 3 && pids[2] != pid1, "expected fresh worker: {pids:?}");
}

#[test]
fn a_turn_runs_once_wherever_the_collector_dies() {
    let probe = std::env::temp_dir()
        .canonicalize()
        .unwrap_or_else(|_| std::env::temp_dir())
        .join(format!("lab-turn-crash-every-step-turn-{}", std::process::id()));
    let d = probe.display();
    let worker_body = format!(
        "exec 3>&1 1>&2\n\
         echo \"0 100 100\" >&3\n\
         while IFS= read -r seq; do\n\
           [ -n \"$seq\" ] || exit 0\n\
           echo ran >> '{d}/turn-runs'\n\
           cat '{d}/state/jobs.jsonl' > '{d}/journal-during-turn'\n\
           printf '{{\"ok\":true,\"role\":\"assistant\",\"content\":\"turn-answer\",\"done\":true,\"finish_reason\":\"stop\",\"tool_calls\":[]}}' > \"$OUT/response-$seq.json\"\n\
           echo \"$seq 100 110\" >&3\n\
         done\n"
    );
    let bench = TurnBench::new("every-step-turn", &worker_body);
    let (id, hash) = bench.enqueue_turn("base", 1, "once-only");
    bench
        .warm_collector(60, 30)
        .process_job(&mut bench.journal(), RUN, &id, 1)
        .unwrap();
    let (first, answer) = bench.sent_for(&id).unwrap();
    let runs = || {
        fs::read_to_string(bench.dir.join("turn-runs"))
            .map_or(0, |s| s.lines().count())
    };
    assert_eq!((&first["status"], runs()), (&json!("done"), 1), "{first}");
    let saved_input = saved_input_path(&bench.dir.join("state"), RUN, &id);
    let saved_reply = bench.dir.join("state/results").join(format!("{RUN}-{id}"));
    verify_saved_input_frame(&saved_input, &hash).unwrap();

    let journal_path = bench.dir.join("state/jobs.jsonl");
    let (log, reply) = (fs::read(&journal_path).unwrap(), fs::read(&saved_reply).unwrap());
    let during = fs::read(bench.dir.join("journal-during-turn")).unwrap();

    for (step, log, saved, status) in [
        ("during the turn", &during[..], false, "outcome unknown"),
        ("after saving the reply", &during[..], true, "outcome unknown"),
        ("while recording it", &log[..log.len() - 1], true, "outcome unknown"),
        ("before sending it", &log[..], true, "done"),
    ] {
        fs::write(&journal_path, log).unwrap();
        fs::remove_file(&saved_reply).ok();
        if saved {
            fs::write(&saved_reply, &reply).unwrap();
        }
        bench
            .warm_collector(60, 30)
            .process_job(&mut bench.journal(), RUN, &id, 2)
            .unwrap();
        verify_saved_input_frame(&saved_input, &hash).unwrap();
        let (head, body) = bench.sent_for(&id).unwrap();
        assert_eq!(runs(), 1, "the turn ran again after a crash {step}");
        assert!(
            head["status"].as_str().unwrap().starts_with(status),
            "{step}: {head}"
        );
        assert_eq!(head["worker_epoch"], 2, "{step}");
        assert_eq!(body, if status == "done" { &answer[..] } else { b"" }, "{step}");
    }
}

#[test]
fn a_script_that_kills_its_parent_is_still_drained() {
    let bench = TurnBench::new("kill-parent", "");
    let d = bench.dir.display();
    let script = format!(
        "/bin/sleep 30 &\n\
         echo $! > '{d}/stray-pid'\n\
         kill -9 \"$PPID\"\n\
         /bin/sleep 5\n"
    );
    let collector = bench.warm_collector(0, 30);
    let job_dir = bench.dir.join("kp-job");
    fs::create_dir_all(&job_dir).unwrap();
    fs::write(job_dir.join("kp.py"), script).unwrap();
    let (body, _) = pack_dir_bounded(&job_dir, MAX_JOB_PAYLOAD_BYTES).unwrap();
    let _ = collector
        .execute_script_job("base", "base", "base", "kp.py", &[], &body)
        .unwrap();
    let stray: i32 = fs::read_to_string(bench.dir.join("stray-pid"))
        .expect("script must record background pid")
        .trim()
        .parse()
        .unwrap();
    let alive = unsafe { libc::kill(stray, 0) } == 0;
    if alive {
        unsafe {
            libc::kill(stray, libc::SIGKILL);
        }
    }
    assert!(
        !alive,
        "child surviving after killing /usr/bin/time was not drained"
    );
}

#[test]
fn a_script_that_replaces_out_with_a_symlink_is_refused() {
    let bench = TurnBench::new("out-symlink", "");
    let secret = bench.dir.join("secret");
    fs::create_dir_all(&secret).unwrap();
    fs::write(secret.join("private_key"), "TOP_SECRET").unwrap();
    let script = format!("rmdir \"$OUT\" && ln -s '{}' \"$OUT\"\n", secret.display());
    let collector = bench.warm_collector(0, 30);
    let job_dir = bench.dir.join("sym-job");
    fs::create_dir_all(&job_dir).unwrap();
    fs::write(job_dir.join("sym.py"), script).unwrap();
    let (body, _) = pack_dir_bounded(&job_dir, MAX_JOB_PAYLOAD_BYTES).unwrap();
    let err = collector
        .execute_script_job("base", "base", "base", "sym.py", &[], &body)
        .expect_err("replaced $OUT symlink must be refused before packing");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{err}");
    assert!(err.to_string().contains("replaced"), "{err}");
}

#[test]
fn metal_cache_is_never_passed_to_script_or_custom_turn_script() {
    let bench = TurnBench::new("metal-cache-gate", "");
    let tpl = bench.dir.join("fake-template");
    fs::create_dir_all(&tpl).unwrap();
    fs::write(tpl.join("shader.metallib"), b"fake").unwrap();

    let custom_turn = bench.dir.join("custom-turn.sh");
    let d = bench.dir.display();
    fs::write(
        &custom_turn,
        format!(
            "echo \"SUFFIX=${{DIRHELPER_USER_DIR_SUFFIX:-NONE}}\" > '{d}/custom-turn-env'\n\
             printf '{{\"ok\":true,\"role\":\"assistant\",\"content\":\"ok\",\"done\":true,\"finish_reason\":\"stop\",\"tool_calls\":[]}}' > \"$TURN_RESPONSE\"\n"
        ),
    )
    .unwrap();

    let at = |name: &str| bench.dir.join(name).to_string_lossy().into_owned();
    let cfg = json!({
        "remote": ["/bin/sh", at("lab")],
        "state": at("state"),
        "profile": at("profile"),
        "python": at("python"),
        "base": "none",
        "published": {},
        "turn_script": custom_turn.to_string_lossy(),
        "metal_cache_template": tpl.to_string_lossy(),
    });
    let collector =
        InklingCollector::new(CollectorConfig::from_json(&cfg, "test").unwrap()).unwrap();

    // 1. Script job must NEVER receive DIRHELPER_USER_DIR_SUFFIX or -D METAL_CACHE.
    let job_dir = bench.dir.join("mc-script");
    fs::create_dir_all(&job_dir).unwrap();
    fs::write(
        job_dir.join("env.py"),
        format!("echo \"SUFFIX=${{DIRHELPER_USER_DIR_SUFFIX:-NONE}}\" > '{d}/script-env'\n"),
    )
    .unwrap();
    let (body, _) = pack_dir_bounded(&job_dir, MAX_JOB_PAYLOAD_BYTES).unwrap();
    collector
        .execute_script_job("base", "base", "base", "env.py", &[], &body)
        .unwrap();
    assert_eq!(
        fs::read_to_string(bench.dir.join("script-env")).unwrap().trim(),
        "SUFFIX=NONE",
        "script job received METAL_CACHE / DIRHELPER_USER_DIR_SUFFIX"
    );

    // 2. Custom turn_script must NEVER receive DIRHELPER_USER_DIR_SUFFIX or metal_cache=true.
    let (head, _) = collector
        .execute_turn_job("base", br#"{"messages":[{"role":"user","content":"hi"}]}"#)
        .unwrap();
    assert_eq!(head["metal_cache"], json!(false));
    assert_eq!(
        fs::read_to_string(bench.dir.join("custom-turn-env"))
            .unwrap()
            .trim(),
        "SUFFIX=NONE",
        "custom turn_script received METAL_CACHE / DIRHELPER_USER_DIR_SUFFIX"
    );

    // 3. Verify sandboxed_command emits `-D METAL_CACHE=...` ONLY when a MetalCacheLease is given.
    let cost_path = bench.dir.join("state/cost");
    let no_mc_cmd = collector.sandboxed_command(
        &cost_path,
        &SandboxedPythonParams {
            input: &bench.dir,
            output: &bench.dir,
            log: &bench.dir.join("l"),
            checkpoint_spec: "base",
            primary_checkpoint: "base",
            primary_weights: "none",
            secondary_checkpoint: "base",
            secondary_weights: "none",
            script: "env.py",
            script_args: &[],
            extra_envs: &[],
            metal_cache: None,
            timeout: Some(Duration::from_secs(30)),
        },
    );
    let no_mc_args: Vec<String> = no_mc_cmd
        .get_args()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    assert!(
        !no_mc_args.iter().any(|a| a.starts_with("METAL_CACHE=")),
        "sandboxed_command passed -D METAL_CACHE without a lease: {no_mc_args:?}"
    );

    // 4. Built-in prepare_metal_cache clones via clonefile(2), passes `-D METAL_CACHE=<canon>`,
    //    and RAII-cleans on drop.
    let lease = collector
        .prepare_metal_cache()
        .expect("clonefile of fake template should succeed on macOS APFS");
    let clone_path = lease.path.clone();
    assert!(clone_path.join("shader.metallib").is_file());
    assert_eq!(lease.canonical_path, fs::canonicalize(&clone_path).unwrap());
    let with_mc_cmd = collector.sandboxed_command(
        &cost_path,
        &SandboxedPythonParams {
            input: &bench.dir,
            output: &bench.dir,
            log: &bench.dir.join("l"),
            checkpoint_spec: "base",
            primary_checkpoint: "base",
            primary_weights: "none",
            secondary_checkpoint: "base",
            secondary_weights: "none",
            script: "turn_driver.py",
            script_args: &[],
            extra_envs: &[],
            metal_cache: Some(&lease),
            timeout: Some(Duration::from_secs(30)),
        },
    );
    let with_mc_args: Vec<String> = with_mc_cmd
        .get_args()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    let expected_def = format!("METAL_CACHE={}", lease.canonical_path.to_string_lossy());
    assert!(
        with_mc_args
            .windows(2)
            .any(|w| w[0] == "-D" && w[1] == expected_def),
        "sandboxed_command missing -D {expected_def}: {with_mc_args:?}"
    );
    drop(lease);
    assert!(
        !clone_path.exists(),
        "MetalCacheLease failed to remove throwaway clone on drop"
    );
}

#[test]
fn a_symlink_response_file_is_refused() {
    let probe = std::env::temp_dir()
        .canonicalize()
        .unwrap_or_else(|_| std::env::temp_dir())
        .join(format!("lab-turn-crash-sym-resp-{}", std::process::id()));
    let outside = probe.join("outside.json");
    let worker_body = format!(
        "exec 3>&1 1>&2\n\
         echo \"0 100 100\" >&3\n\
         while IFS= read -r seq; do\n\
           [ -n \"$seq\" ] || exit 0\n\
           ln -s '{}' \"$OUT/response-$seq.json\"\n\
           echo \"$seq 100 110\" >&3\n\
         done\n",
        outside.display()
    );
    let bench = TurnBench::new("sym-resp", &worker_body);
    fs::write(
        &outside,
        r#"{"ok":true,"role":"assistant","content":"STOLEN","done":true,"finish_reason":"stop","tool_calls":[]}"#,
    )
    .unwrap();
    let (collector, mut journal) = (bench.warm_collector(60, 30), bench.journal());
    let (id1, _) = bench.enqueue_turn("base", 1, "t1");
    collector.process_job(&mut journal, RUN, &id1, 1).unwrap();
    let (h1, b1) = bench.sent_for(&id1).unwrap();
    assert!(
        h1["status"] != "done" && b1.is_empty(),
        "a symlink response file was accepted: {h1}"
    );
}

#[test]
fn turn_idle_zero_uses_oneshot_without_parking_worker() {
    let worker_body = "\
if [ \"${1:-}\" = \"--serve\" ]; then\n\
  exec 3>&1 1>&2\n\
  echo \"0 100 100\" >&3\n\
  while IFS= read -r seq; do\n\
    [ -n \"$seq\" ] || exit 0\n\
    printf '{\"ok\":true,\"role\":\"assistant\",\"content\":\"warm %s\",\"done\":true,\"finish_reason\":\"stop\",\"tool_calls\":[]}' \"$seq\" > \"$OUT/response-$seq.json\"\n\
    echo \"$seq 100 110\" >&3\n\
  done\n\
  exit 0\n\
fi\n\
printf '{\"ok\":true,\"role\":\"assistant\",\"content\":\"oneshot\",\"done\":true,\"finish_reason\":\"stop\",\"tool_calls\":[]}' > \"$TURN_RESPONSE\"\n";
    let bench = TurnBench::new("idle-zero", worker_body);
    let (collector, mut journal) = (bench.warm_collector(0, 30), bench.journal());
    let (id1, _) = bench.enqueue_turn("base", 1, "t1");
    let (id2, _) = bench.enqueue_turn("base", 2, "t2");
    collector.process_job(&mut journal, RUN, &id1, 1).unwrap();
    collector.process_job(&mut journal, RUN, &id2, 1).unwrap();
    let (h1, _) = bench.sent_for(&id1).unwrap();
    let (h2, _) = bench.sent_for(&id2).unwrap();
    assert_eq!(h1["status"], "done", "{h1}");
    assert_eq!(h2["status"], "done", "{h2}");
    assert!(
        h1.get("worker").is_none()
            && h2.get("worker").is_none()
            && collector.take_worker_for_test().is_none(),
        "turn_idle_secs=0 used a persistent worker: h1={h1} h2={h2}"
    );
}

#[test]
fn an_unacked_exit_zero_is_refused_and_ends_the_worker() {
    let worker_body = "\
exec 3>&1 1>&2\n\
echo \"0 100 100\" >&3\n\
IFS= read -r seq\n\
printf '{\"ok\":true,\"role\":\"assistant\",\"content\":\"no ack\",\"done\":true,\"finish_reason\":\"stop\",\"tool_calls\":[]}' > \"$OUT/response-$seq.json\"\n\
exit 0\n";
    let bench = TurnBench::new("unacked-exit0", worker_body);
    let (collector, mut journal) = (bench.warm_collector(60, 30), bench.journal());
    let (id1, _) = bench.enqueue_turn("base", 1, "t1");
    collector.process_job(&mut journal, RUN, &id1, 1).unwrap();
    let (h1, b1) = bench.sent_for(&id1).unwrap();
    assert!(
        h1["status"] != "done" && b1.is_empty() && collector.take_worker_for_test().is_none(),
        "an unacked exit-0 turn was accepted or parked: {h1}"
    );
}

#[test]
fn a_dead_worker_is_not_treated_as_quiet() {
    let probe = std::env::temp_dir()
        .canonicalize()
        .unwrap_or_else(|_| std::env::temp_dir())
        .join(format!("lab-turn-crash-dead-quiet-{}", std::process::id()));
    let body = TurnBench::default_worker_body(&probe);
    let bench = TurnBench::new("dead-quiet", &body);
    let (collector, mut journal) = (bench.warm_collector(60, 30), bench.journal());
    let (id1, _) = bench.enqueue_turn("base", 1, "t1");
    let (id2, _) = bench.enqueue_turn("base", 2, "t2");
    collector.process_job(&mut journal, RUN, &id1, 1).unwrap();

    let pgid = collector
        .worker_pgid_for_test()
        .expect("worker should be parked after turn 1");
    assert_eq!(collector.worker_is_quiet_for_test(), Some(true));
    // Kill the parked worker group and wait until every member (both `/usr/bin/time` and the
    // shell worker) has finished exiting and closed its pipes, without reaping the leader.
    while unsafe { libc::kill(-pgid, libc::SIGKILL) } == 0 {
        thread::sleep(Duration::from_millis(10));
    }
    waitid_exited_nowait(pgid).unwrap();
    assert_eq!(
        collector.worker_is_quiet_for_test(),
        Some(false),
        "a dead worker was treated as quiet"
    );

    collector.process_job(&mut journal, RUN, &id2, 1).unwrap();
    let (h2, _) = bench.sent_for(&id2).unwrap();
    assert_eq!(h2["status"], "done", "{h2}");
    let pids = bench.pids();
    assert!(
        pids.len() == 2 && pids[0] != pids[1],
        "dead worker was not replaced on turn 2: {pids:?}"
    );
}

#[test]
fn cpu_cost_is_per_turn_delta() {
    let worker_body = r#"exec /usr/bin/perl -MIO::Handle -e '
open(my $ack, ">&", \*STDOUT) or die $!;
$ack->autoflush(1);
open(STDOUT, ">&", \*STDERR) or die $!;
print $ack "0 100 100\n";
while (my $seq = <STDIN>) {
    chomp $seq;
    last if $seq eq "";
    if ($seq eq "1") {
        my $t0 = (times)[0];
        my $x = 0;
        while (((times)[0] - $t0) < 0.40) {
            for (1..50000) { $x += $_; }
        }
    }
    open(my $fh, ">", "$ENV{OUT}/response-$seq.json") or die $!;
    print $fh qq({"ok":true,"role":"assistant","content":"ok $seq","done":true,"finish_reason":"stop","tool_calls":[]});
    close($fh);
    print $ack "$seq 100 110\n";
}
'"#;
    let bench = TurnBench::new("cpu-delta", worker_body);
    let (collector, mut journal) = (bench.warm_collector(60, 30), bench.journal());
    let (id1, _) = bench.enqueue_turn("base", 1, "busy");
    let (id2, _) = bench.enqueue_turn("base", 2, "trivial");
    collector.process_job(&mut journal, RUN, &id1, 1).unwrap();
    collector.process_job(&mut journal, RUN, &id2, 1).unwrap();
    let (h1, _) = bench.sent_for(&id1).unwrap();
    let (h2, _) = bench.sent_for(&id2).unwrap();
    assert_eq!(h1["status"], "done", "{h1}");
    assert_eq!(h2["status"], "done", "{h2}");
    let cpu1 = h1["cost"]["cpu_seconds"]
        .as_f64()
        .expect("turn 1 cpu_seconds must be numeric");
    let cpu2 = h2["cost"]["cpu_seconds"]
        .as_f64()
        .expect("turn 2 cpu_seconds must be numeric");
    assert!(
        cpu1 >= 0.30,
        "busy turn 1 should report >= 0.30s CPU, got {cpu1} ({h1})"
    );
    assert!(
        cpu2 < cpu1 * 0.40,
        "trivial turn 2 CPU ({cpu2}) should be far less than turn 1 ({cpu1}) — cumulative bug?"
    );
}

#[test]
fn memory_peak_interval_resets_between_turns() {
    let worker_body = r#"exec /usr/bin/python3 -u -c '
import mmap, os, sys
ack_fd = os.dup(1)
os.dup2(2, 1)
os.write(ack_fd, b"0 100 100\n")
for line in sys.stdin:
    seq = line.strip()
    if not seq:
        break
    if seq == "1":
        m = mmap.mmap(-1, 96 << 20)
        chunk = b"A" * (1 << 20)
        for i in range(96):
            m[i << 20 : (i + 1) << 20] = chunk
        m.close()
    out_dir = os.environ["OUT"]
    with open(f"{out_dir}/response-{seq}.json", "w") as fh:
        fh.write("{\"ok\":true,\"role\":\"assistant\",\"content\":\"ok\",\"done\":true,\"finish_reason\":\"stop\",\"tool_calls\":[]}")
    os.write(ack_fd, f"{seq} 100 110\n".encode("ascii"))
'"#;
    let bench = TurnBench::new("mem-interval", worker_body);
    let (collector, mut journal) = (bench.warm_collector(60, 30), bench.journal());
    let (id1, _) = bench.enqueue_turn("base", 1, "large");
    let (id2, _) = bench.enqueue_turn("base", 2, "small");
    collector.process_job(&mut journal, RUN, &id1, 1).unwrap();
    collector.process_job(&mut journal, RUN, &id2, 1).unwrap();
    let (h1, _) = bench.sent_for(&id1).unwrap();
    let (h2, _) = bench.sent_for(&id2).unwrap();
    assert_eq!(h1["status"], "done", "{h1}");
    assert_eq!(h2["status"], "done", "{h2}");
    let mem1 = h1["cost"]["memory_mb"]
        .as_u64()
        .expect("turn 1 memory_mb must be numeric on macOS");
    let mem2 = h2["cost"]["memory_mb"]
        .as_u64()
        .expect("turn 2 memory_mb must be numeric on macOS");
    assert!(
        mem1 >= 60,
        "large turn 1 should report >= 60 MB footprint, got {mem1} ({h1})"
    );
    assert!(
        mem2 + 30 < mem1,
        "small turn 2 memory_mb ({mem2}) did not reset below turn 1 ({mem1})"
    );
}

#[test]
fn timed_out_turn_reports_sampled_cpu_cost() {
    let worker_body = r#"exec /usr/bin/perl -MIO::Handle -e '
open(my $ack, ">&", \*STDOUT) or die $!;
$ack->autoflush(1);
open(STDOUT, ">&", \*STDERR) or die $!;
print $ack "0 100 100\n";
while (my $seq = <STDIN>) {
    chomp $seq;
    last if $seq eq "";
    my $x = 0;
    while (1) { $x += 1; }
}
'"#;
    let bench = TurnBench::new("timeout-cpu", worker_body);
    let (collector, mut journal) = (bench.warm_collector(60, 1), bench.journal());
    let (id1, _) = bench.enqueue_turn("base", 1, "spin");
    collector.process_job(&mut journal, RUN, &id1, 1).unwrap();
    let (h1, b1) = bench.sent_for(&id1).unwrap();
    assert_eq!(h1["exit"], 124, "{h1}");
    assert!(b1.is_empty());
    let cpu = h1["cost"]["cpu_seconds"]
        .as_f64()
        .expect("timed-out turn must report sampled cpu_seconds");
    assert!(
        cpu >= 0.40,
        "timed-out 1s CPU spin reported only {cpu:.3}s CPU (missing deadline sample?): {h1}"
    );
}

#[test]
fn crashed_turn2_reports_null_memory_mb() {
    let worker_body = "\
exec 3>&1 1>&2\n\
echo \"0 100 100\" >&3\n\
while IFS= read -r seq; do\n\
  [ -n \"$seq\" ] || exit 0\n\
  if [ \"$seq\" = \"2\" ]; then exit 7; fi\n\
  printf '{\"ok\":true,\"role\":\"assistant\",\"content\":\"ok %s\",\"done\":true,\"finish_reason\":\"stop\",\"tool_calls\":[]}' \"$seq\" > \"$OUT/response-$seq.json\"\n\
  echo \"$seq 100 110\" >&3\n\
done\n";
    let bench = TurnBench::new("crash-null-mem", worker_body);
    let (collector, mut journal) = (bench.warm_collector(60, 30), bench.journal());
    let (id1, _) = bench.enqueue_turn("base", 1, "ok");
    let (id2, _) = bench.enqueue_turn("base", 2, "crash");
    collector.process_job(&mut journal, RUN, &id1, 1).unwrap();
    collector.process_job(&mut journal, RUN, &id2, 1).unwrap();
    let (h2, b2) = bench.sent_for(&id2).unwrap();
    assert_eq!(h2["exit"], 7, "{h2}");
    assert!(b2.is_empty());
    assert!(
        h2["cost"]["memory_mb"].is_null(),
        "crashed turn 2 must report null memory_mb instead of lifetime peak: {h2}"
    );
}

#[test]
fn leftover_metal_cache_dirs_are_removed_at_startup() {
    let bench = TurnBench::new("cleanup-metal-cache", "");
    let state = bench.dir.join("state");
    fs::create_dir_all(&state).unwrap();
    let cache_root = mac_os::darwin_user_cache_dir()
        .expect("DARWIN_USER_CACHE_DIR must be available on macOS");

    let mut dirs = Vec::new();
    for kind in ["job", "stg", "vrf"] {
        let suffix = metal_cache_suffix(kind, &state).unwrap();
        assert_eq!(suffix.len(), 28, "{kind} suffix must be 28 bytes: {suffix}");
        let p = cache_root.join(suffix);
        fs::create_dir_all(&p).unwrap();
        fs::write(p.join("stale"), b"leftover").unwrap();
        dirs.push(p);
    }

    // RAII guard ensures no stray dirs are left behind if the assertion panics under a mutant.
    struct CleanupGuard(Vec<PathBuf>);
    impl Drop for CleanupGuard {
        fn drop(&mut self) {
            for p in &self.0 {
                let _ = remove_tree_force(p);
            }
        }
    }
    let _guard = CleanupGuard(dirs.clone());

    let _collector = bench.warm_collector(0, 30);
    for p in &dirs {
        assert!(
            !p.exists(),
            "leftover metal cache directory was not removed at startup: {}",
            p.display()
        );
    }
}

#[test]
fn answer_listed_prioritizes_parked_worker_run_to_avoid_thrashing() {
    let tmp = std::env::temp_dir()
        .canonicalize()
        .unwrap_or_else(|_| std::env::temp_dir())
        .join(format!("lab-turn-crash-run-affinity-{}", std::process::id()));
    let worker_body = TurnBench::default_worker_body(&tmp);
    let bench = TurnBench::new("run-affinity", &worker_body);
    let (collector, mut journal) = (bench.warm_collector(60, 30), bench.journal());

    // Wave 1: r0001 turn 1, then r0002 turn 1 -> parks r0002's warm worker.
    let (r1_t1, _) = bench.enqueue_turn("base", 1, "r1-t1");
    let (r2_t1, _) = bench.enqueue_turn("base", 2, "r2-t1");
    let mut epoch = 1u64;
    let wave1 = format!("r0001 {r1_t1}\nr0002 {r2_t1}\n");
    let (n1, err1) = collector.answer_listed(&mut journal, &wave1, &mut epoch).unwrap();
    assert_eq!(n1, 2);
    assert!(err1.is_none());

    // Wave 2: job-list returns lexicographically [r0001, r0002], while r0002 is parked.
    // Run-affinity must serve r0002 FIRST (warm hit, turn 2 on same PID) before evicting for r0001!
    let (r1_t2, _) = bench.enqueue_turn("base", 3, "r1-t2");
    let (r2_t2, _) = bench.enqueue_turn("base", 4, "r2-t2");
    let wave2 = format!("r0001 {r1_t2}\nr0002 {r2_t2}\n");
    let (n2, err2) = collector.answer_listed(&mut journal, &wave2, &mut epoch).unwrap();
    assert_eq!(n2, 2);
    assert!(err2.is_none());

    let (h_r2_t2, _) = bench.sent_for(&r2_t2).unwrap();
    let (h_r1_t2, _) = bench.sent_for(&r1_t2).unwrap();
    assert_eq!(
        h_r2_t2["worker"]["turn"], 2,
        "r0002 turn 2 must reuse its parked warm worker before switching to r0001: {h_r2_t2}"
    );
    assert_eq!(
        h_r1_t2["worker"]["turn"], 1,
        "r0001 turn 2 spawns a fresh worker after r0002 finishes: {h_r1_t2}"
    );

    // Confirm answered order had r2_t2 BEFORE r1_t2 and only 3 worker spawns across 4 turns (not 4).
    let answered: Vec<String> = fs::read_to_string(bench.dir.join("answered"))
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    assert_eq!(answered, vec![r1_t1, r2_t1, r2_t2, r1_t2]);
    let pids: Vec<String> = fs::read_to_string(bench.dir.join("pids"))
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    assert_eq!(pids.len(), 4);
    assert_eq!(pids[1], pids[2], "r0002 turn 1 and turn 2 must share the exact same worker PID");
    assert_ne!(pids[0], pids[1], "distinct runs must never share a worker PID");
    assert_ne!(pids[2], pids[3], "distinct runs must never share a worker PID");
}
