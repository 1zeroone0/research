//! The collector stopped, refused or lied to at each step of a job. `lab` is a shell script here, and
//! what a crash leaves behind is put on disk before the collector starts, so nothing depends on timing.

use super::*;
use lab_primitives::JournalPermit;
use rules::RequestStatus;
use std::os::unix::process::ExitStatusExt;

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
            "python": at("python"), "base": base, "published": {},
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

#[test]
fn a_script_that_kills_its_parent_is_still_drained() {
    let bench = Bench::new("kill-parent");
    let d = bench.dir.display();
    let script = format!(
        "/bin/sleep 30 &\n\
         echo $! > '{d}/stray-pid'\n\
         kill -9 \"$PPID\"\n\
         /bin/sleep 5\n"
    );
    let collector = bench.collector();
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
    let bench = Bench::new("out-symlink");
    let secret = bench.dir.join("secret");
    fs::create_dir_all(&secret).unwrap();
    fs::write(secret.join("private_key"), "TOP_SECRET").unwrap();
    let script = format!("rmdir \"$OUT\" && ln -s '{}' \"$OUT\"\n", secret.display());
    let collector = bench.collector();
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
fn a_response_behind_a_link_is_refused() {
    let bench = Bench::new("link-resp");
    let outside = bench.dir.join("outside");
    fs::create_dir_all(&outside).unwrap();
    fs::write(
        outside.join("response.json"),
        r#"{"ok":true,"role":"assistant","content":"stolen","done":true,"finish_reason":"stop","tool_calls":[]}"#,
    )
    .unwrap();
    let script = bench.dir.join("turn-link.sh");
    fs::write(&script, format!("rmdir \"$OUT\" && ln -s '{}' \"$OUT\"\n", outside.display())).unwrap();
    let at = |name: &str| bench.dir.join(name).to_string_lossy().into_owned();
    let cfg = json!({
        "remote": ["/bin/sh", at("lab")],
        "state": at("state"),
        "profile": at("profile"),
        "python": at("python"),
        "base": "none",
        "published": {},
        "turn_script": script.to_string_lossy(),
    });
    let collector = InklingCollector::new(CollectorConfig::from_json(&cfg, "test").unwrap()).unwrap();
    let (h, b) = collector
        .execute_turn_job("base", br#"{"messages":[{"role":"user","content":"t1"}]}"#)
        .unwrap();
    assert!(
        h["status"] != "done" && b.is_empty(),
        "a response behind a symlinked OUT was accepted: {h}"
    );
}

#[test]
fn a_symlink_response_file_is_refused() {
    let bench = Bench::new("sym-resp");
    let outside = bench.dir.join("outside.json");
    fs::write(
        &outside,
        r#"{"ok":true,"role":"assistant","content":"STOLEN","done":true,"finish_reason":"stop","tool_calls":[]}"#,
    )
    .unwrap();
    let script = bench.dir.join("turn-sym.sh");
    fs::write(&script, format!("ln -s '{}' \"$TURN_RESPONSE\"\n", outside.display())).unwrap();
    let at = |name: &str| bench.dir.join(name).to_string_lossy().into_owned();
    let cfg = json!({
        "remote": ["/bin/sh", at("lab")],
        "state": at("state"),
        "profile": at("profile"),
        "python": at("python"),
        "base": "none",
        "published": {},
        "turn_script": script.to_string_lossy(),
    });
    let collector = InklingCollector::new(CollectorConfig::from_json(&cfg, "test").unwrap()).unwrap();
    let (h, b) = collector
        .execute_turn_job("base", br#"{"messages":[{"role":"user","content":"t1"}]}"#)
        .unwrap();
    assert!(
        h["status"] != "done" && b.is_empty(),
        "a symlink response file was accepted: {h}"
    );
}

#[test]
fn metal_cache_is_never_passed_to_script_or_custom_turn_script() {
    let bench = Bench::new("metal-cache-gate");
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
            timeout: Duration::from_secs(30),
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
            timeout: Duration::from_secs(30),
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
fn leftover_metal_cache_dirs_are_removed_at_startup() {
    let bench = Bench::new("cleanup-metal-cache");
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

    struct CleanupGuard(Vec<PathBuf>);
    impl Drop for CleanupGuard {
        fn drop(&mut self) {
            for p in &self.0 {
                let _ = remove_tree_force(p);
            }
        }
    }
    let _guard = CleanupGuard(dirs.clone());

    let _collector = bench.collector();
    for p in &dirs {
        assert!(
            !p.exists(),
            "leftover metal cache directory was not removed at startup: {}",
            p.display()
        );
    }
}
