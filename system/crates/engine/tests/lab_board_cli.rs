//! Integration tests racing real `lab-board` OS child processes on a shared board directory:
//! concurrent posts, default derived keys & explicit `--key` retries, conflicting-key rejections,
//! oversize & empty post WAL refusals, `read` manifest `sha256` & `--after` bounds, exact raw-byte
//! `get`, real PTY refusal (`openpty`) + `--raw`, kqueue-backed `watch` wakes (post, closed with
//! unread posts -> exit 10, missing WAL never creates file), no `chmod` on existing dir,
//! resumable `init` after crash, idempotent `close` (no `root.json`), readable closed local board,
//! distinct offset+digest quarantine files, and `verify --root <hex>`.

use lab_engine::board::BoardWal;
use lab_primitives::{
    board::{derived_post_key, parse_strict_json},
    hash::encode_hex,
};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    io::{Read, Write},
    os::{
        fd::{FromRawFd, OwnedFd},
        unix::fs::PermissionsExt,
    },
    path::PathBuf,
    process::{Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    thread,
    time::Duration,
};

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(label: &str) -> Self {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "lab-board-cli-{label}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        Self(dir)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_lab-board")
}

fn run_cli(args: &[&str], stdin_bytes: Option<&[u8]>) -> (i32, Vec<u8>, String) {
    let mut cmd = Command::new(bin());
    cmd.args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(if stdin_bytes.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        });
    let mut child = cmd.spawn().expect("failed to spawn lab-board");
    if let Some(bytes) = stdin_bytes {
        let mut sin = child.stdin.take().unwrap();
        sin.write_all(bytes).unwrap();
    }
    let out = child.wait_with_output().unwrap();
    (
        out.status.code().unwrap_or(1),
        out.stdout,
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn lab_board_cli_concurrent_processes_watch_retry_get_close_and_verify() {
    let tmp = TempDir::new("race");
    let dir = tmp.0.to_str().unwrap().to_owned();

    // 0. Help text contains pinned factual CLI documentation.
    let (rc_h, out_h, _) = run_cli(&["--help"], None);
    assert_eq!(rc_h, 0);
    let help_s = String::from_utf8(out_h).unwrap();
    assert!(help_s.contains("30,000 bytes"));
    assert!(help_s.contains("quote its sha256"));
    assert!(help_s.contains("exit 0=ready, 10=closed, 1=error"));

    // 1. Initialize board for neon, opus, astra.
    let (rc, out, err) = run_cli(&["init", &dir, "neon", "opus", "astra"], None);
    assert_eq!(rc, 0, "init failed: {err}");
    let init_v = parse_strict_json(std::str::from_utf8(&out).unwrap().trim()).unwrap();
    assert_eq!(init_v["ok"], true);

    // Check hardened permissions on freshly created board: 0700 dir + objects, 0600 board.wal.
    assert_eq!(fs::metadata(&tmp.0).unwrap().permissions().mode() & 0o777, 0o700);
    assert_eq!(fs::metadata(tmp.0.join("objects")).unwrap().permissions().mode() & 0o777, 0o700);
    assert_eq!(fs::metadata(tmp.0.join("board.wal")).unwrap().permissions().mode() & 0o777, 0o600);

    // 2. Spawn `astra watch --after 0` BEFORE any posts arrive!
    let mut watcher = Command::new(bin())
        .args([&dir, "astra", "watch", "--after", "0"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn watcher");

    // Verify watcher stays alive (blocked in kqueue) for a moment before posting.
    thread::sleep(Duration::from_millis(40));
    assert!(watcher.try_wait().unwrap().is_none(), "watcher exited early before any post");

    // 3. Race 12 concurrent child processes: neon & opus posting 4 distinct keys each + retries!
    let mut expected_bodies: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for m in ["neon", "opus"] {
        for k in 1..=4u64 {
            let payload = format!("msg-{m}-{k}\x00binary\n").into_bytes();
            let sha = encode_hex(Sha256::digest(&payload).as_slice());
            expected_bodies.insert(sha, payload);
        }
    }

    let mut handles = Vec::new();
    for m in ["neon", "opus"] {
        for k in 1..=4u64 {
            let dir_c = dir.clone();
            let member = m.to_owned();
            handles.push(thread::spawn(move || {
                let key_s = k.to_string();
                let payload = format!("msg-{member}-{k}\x00binary\n").into_bytes();
                let (rc, out, err) = run_cli(
                    &[&dir_c, &member, "post", &member, "-", "--key", &key_s],
                    Some(&payload),
                );
                assert_eq!(rc, 0, "post {member}/{k} failed: {err}");
                let v = parse_strict_json(std::str::from_utf8(&out).unwrap().trim()).unwrap();
                assert_eq!(v["ok"], true);
                assert_eq!(v["key"].as_u64(), Some(k));
                assert_eq!(v["bytes"].as_u64(), Some(payload.len() as u64));
                assert_eq!(
                    v["sha256"].as_str(),
                    Some(encode_hex(Sha256::digest(&payload).as_slice()).as_str())
                );
            }));
        }
    }
    // Concurrent exact retries of neon key 1 (must succeed without creating duplicate publications!).
    for _ in 0..4 {
        let dir_c = dir.clone();
        handles.push(thread::spawn(move || {
            let payload = b"msg-neon-1\x00binary\n";
            let (rc, out, err) = run_cli(
                &[&dir_c, "neon", "post", "neon", "-", "--key", "1"],
                Some(payload),
            );
            assert_eq!(rc, 0, "retry neon/1 failed: {err}");
            let v = parse_strict_json(std::str::from_utf8(&out).unwrap().trim()).unwrap();
            assert_eq!(v["ok"], true);
            assert_eq!(v["key"].as_u64(), Some(1));
            assert_eq!(v["bytes"].as_u64(), Some(payload.len() as u64));
            assert_eq!(
                v["sha256"].as_str(),
                Some(encode_hex(Sha256::digest(payload).as_slice()).as_str())
            );
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    // 4. Watcher MUST wake cleanly with exit 0 and ONLY a fixed JSON notice (ZERO payload body)!
    let watch_out = watcher.wait_with_output().unwrap();
    assert_eq!(
        watch_out.status.code(),
        Some(0),
        "watch failed: {}",
        String::from_utf8_lossy(&watch_out.stderr)
    );
    let watch_text = String::from_utf8(watch_out.stdout).unwrap();
    assert!(!watch_text.contains("msg-neon"), "watch leaked body bytes: {watch_text}");
    let watch_v = parse_strict_json(watch_text.trim()).unwrap();
    assert_eq!(watch_v["event"], "ready");
    assert!(watch_v["visible"].as_u64().unwrap() >= 1);

    // 5. Default derived key (no `--key` flag!) from a real file: posting twice is idempotent!
    let msg_file = tmp.0.join("derived_msg.bin");
    let derived_body = b"derived-key-payload\x00ok";
    fs::write(&msg_file, derived_body).unwrap();
    let expected_derived_key = derived_post_key("neon", derived_body);
    let derived_sha = encode_hex(Sha256::digest(derived_body).as_slice());
    expected_bodies.insert(derived_sha.clone(), derived_body.to_vec());

    let (rc_d1, out_d1, err_d1) = run_cli(
        &[&dir, "neon", "post", "neon", msg_file.to_str().unwrap()],
        None,
    );
    assert_eq!(rc_d1, 0, "derived key post failed: {err_d1}");
    let dv1 = parse_strict_json(std::str::from_utf8(&out_d1).unwrap().trim()).unwrap();
    assert_eq!(dv1["key"].as_u64(), Some(expected_derived_key));
    assert_eq!(dv1["bytes"].as_u64(), Some(derived_body.len() as u64));
    assert_eq!(dv1["sha256"].as_str(), Some(derived_sha.as_str()));

    let (rc_d2, out_d2, _) = run_cli(
        &[&dir, "neon", "post", "neon", msg_file.to_str().unwrap()],
        None,
    );
    assert_eq!(rc_d2, 0);
    let dv2 = parse_strict_json(std::str::from_utf8(&out_d2).unwrap().trim()).unwrap();
    assert_eq!(dv2["key"].as_u64(), Some(expected_derived_key));
    assert_eq!(dv2["bytes"].as_u64(), Some(derived_body.len() as u64));
    assert_eq!(dv2["sha256"].as_str(), Some(derived_sha.as_str()));

    // 6. Conflicting payload under existing key 1 must fail with `conflict`!
    let (rc_conf, out_conf, _) = run_cli(
        &[&dir, "neon", "post", "neon", "-", "--key", "1"],
        Some(b"different-bytes"),
    );
    assert_ne!(rc_conf, 0);
    let conf_v = parse_strict_json(std::str::from_utf8(&out_conf).unwrap().trim()).unwrap();
    assert_eq!(conf_v["error"], "conflict");

    // 7. Empty post -> `invalid` (recorded in WAL); Oversize post -> `too_large` (recorded in WAL)!
    let pre_ver = parse_strict_json(
        std::str::from_utf8(&run_cli(&["verify", &dir], None).1).unwrap().trim(),
    )
    .unwrap();
    let ev_before = pre_ver["events"].as_u64().unwrap();

    let empty_file = tmp.0.join("empty.bin");
    fs::write(&empty_file, b"").unwrap();
    let (rc_emp, out_emp, _) = run_cli(
        &[&dir, "neon", "post", "neon", empty_file.to_str().unwrap()],
        None,
    );
    assert_ne!(rc_emp, 0);
    let emp_v = parse_strict_json(std::str::from_utf8(&out_emp).unwrap().trim()).unwrap();
    assert_eq!(emp_v["error"], "invalid");

    let big_file = tmp.0.join("oversize.bin");
    fs::write(&big_file, vec![b'X'; 70_000]).unwrap();
    let (rc_big, out_big, _) = run_cli(
        &[&dir, "neon", "post", "neon", big_file.to_str().unwrap()],
        None,
    );
    assert_ne!(rc_big, 0);
    let big_v = parse_strict_json(std::str::from_utf8(&out_big).unwrap().trim()).unwrap();
    assert_eq!(big_v["error"], "too_large");

    let post_ver = parse_strict_json(
        std::str::from_utf8(&run_cli(&["verify", &dir], None).1).unwrap().trim(),
    )
    .unwrap();
    assert_eq!(
        post_ver["events"].as_u64().unwrap(),
        ev_before + 2,
        "both empty and oversize refusals MUST be durably recorded in the WAL"
    );

    // 8. Wrong channel owner (astra trying to post to neon's channel) must fail with `post_denied`!
    let (rc_deny, out_deny, _) = run_cli(
        &[&dir, "astra", "post", "neon", "-", "--key", "99"],
        Some(b"forged"),
    );
    assert_ne!(rc_deny, 0);
    let deny_v = parse_strict_json(std::str::from_utf8(&out_deny).unwrap().trim()).unwrap();
    assert_eq!(deny_v["error"], "post_denied");

    // 9. Astra reads all 9 distinct publications (5 neon + 4 opus), checks `sha256` & EXACT raw bytes!
    let (rc_r, out_r, err_r) = run_cli(&[&dir, "astra", "read", "--after", "0"], None);
    assert_eq!(rc_r, 0, "read failed: {err_r}");
    let rv = parse_strict_json(std::str::from_utf8(&out_r).unwrap().trim()).unwrap();
    assert!(rv.get("bytes").is_none(), "read CLI JSON should omit wire frame bytes:0: {rv}");
    let entries = rv["entries"].as_array().unwrap();
    assert_eq!(entries.len(), 9, "expected exactly 9 deduplicated entries: {rv}");
    for (idx, ent) in entries.iter().enumerate() {
        let local_i = (idx + 1) as u64;
        assert_eq!(ent["i"].as_u64(), Some(local_i));
        let sha = ent["sha256"].as_str().unwrap();
        let i_s = local_i.to_string();
        let (rc_g, raw_body, err_g) = run_cli(&[&dir, "astra", "get", &i_s], None);
        assert_eq!(rc_g, 0, "get {local_i} failed: {err_g}");
        assert_eq!(
            raw_body,
            expected_bodies[sha],
            "get {local_i} exact bytes mismatch"
        );
        assert_eq!(encode_hex(Sha256::digest(&raw_body).as_slice()), sha);
    }

    // `read --after` and `watch --after` past visible_total MUST return `invalid`!
    let (rc_oob, out_oob, _) = run_cli(&[&dir, "astra", "read", "--after", "99"], None);
    assert_ne!(rc_oob, 0);
    let oob_v = parse_strict_json(std::str::from_utf8(&out_oob).unwrap().trim()).unwrap();
    assert_eq!(oob_v["error"], "invalid");
    let (rc_woob, _, err_woob) = run_cli(&[&dir, "astra", "watch", "--after", "99"], None);
    assert_eq!(rc_woob, 1);
    let woob_v = parse_strict_json(err_woob.trim()).unwrap();
    assert_eq!(woob_v["error"], "invalid", "watch --after > G must return error=invalid: {err_woob}");

    // 10. Real PTY refusal test: `get 1` to a TTY refuses by default; `--raw` succeeds!
    unsafe {
        let mut master: libc::c_int = -1;
        let mut slave: libc::c_int = -1;
        assert_eq!(
            libc::openpty(&mut master, &mut slave, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()),
            0,
            "openpty failed"
        );
        let master_fd = OwnedFd::from_raw_fd(master);
        let slave_fd = OwnedFd::from_raw_fd(slave);
        let slave_dup = libc::dup(slave);
        assert!(slave_dup >= 0);

        let pty_out = Command::new(bin())
            .args([&dir, "astra", "get", "1"])
            .stdin(Stdio::null())
            .stdout(Stdio::from(slave_fd))
            .stderr(Stdio::piped())
            .output()
            .unwrap();
        assert_eq!(pty_out.status.code(), Some(1), "get to TTY without --raw must fail");
        let pty_err = String::from_utf8(pty_out.stderr).unwrap();
        let pty_ev = parse_strict_json(pty_err.trim()).unwrap();
        assert_eq!(pty_ev["error"], "tty_refused");

        // With `--raw`, writing to TTY succeeds!
        let pty_raw = Command::new(bin())
            .args([&dir, "astra", "get", "1", "--raw"])
            .stdin(Stdio::null())
            .stdout(Stdio::from(OwnedFd::from_raw_fd(slave_dup)))
            .stderr(Stdio::piped())
            .output()
            .unwrap();
        assert_eq!(pty_raw.status.code(), Some(0), "get --raw to TTY should succeed");
        // Drain master to keep fd clean.
        let mut drain = [0u8; 64];
        let _ = fs::File::from(master_fd).read(&mut drain);
    }

    // 11. Spawn watcher after all 9 entries, then `close` -> watcher MUST exit 10 (`closed`)!
    let mut close_watcher = Command::new(bin())
        .args([&dir, "astra", "watch", "--after", "9"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn close watcher");
    thread::sleep(Duration::from_millis(40));
    assert!(close_watcher.try_wait().unwrap().is_none());

    let (rc_c, out_c, err_c) = run_cli(&["close", &dir], None);
    assert_eq!(rc_c, 0, "close failed: {err_c}");
    let cv = parse_strict_json(std::str::from_utf8(&out_c).unwrap().trim()).unwrap();
    assert_eq!(cv["closed"], true);
    assert_eq!(cv["already_closed"], false);
    let root_hex = cv["root"].as_str().unwrap().to_owned();
    assert_eq!(root_hex.len(), 64);
    // P0.1: NO `root.json` verdict file stored alongside WAL!
    assert!(!tmp.0.join("root.json").exists(), "root.json must not be created");

    // Idempotent second `close` succeeds and returns identical root with `already_closed: true`!
    let wal_size_after_close = fs::metadata(tmp.0.join("board.wal")).unwrap().len();
    let (rc_c2, out_c2, err_c2) = run_cli(&["close", &dir], None);
    assert_eq!(rc_c2, 0, "second close must be idempotent: {err_c2}");
    let cv2 = parse_strict_json(std::str::from_utf8(&out_c2).unwrap().trim()).unwrap();
    assert_eq!(cv2["already_closed"], true);
    assert_eq!(cv2["root"].as_str(), Some(root_hex.as_str()));
    assert_eq!(fs::metadata(tmp.0.join("board.wal")).unwrap().len(), wal_size_after_close);

    let cw_out = close_watcher.wait_with_output().unwrap();
    assert_eq!(cw_out.status.code(), Some(10), "watch on close must exit 10");
    let cw_v = parse_strict_json(std::str::from_utf8(&cw_out.stdout).unwrap().trim()).unwrap();
    assert_eq!(cw_v["event"], "closed");

    // 12. CRITICAL (Astra Rex P1): `watch --after 0` on a CLOSED board with UNREAD posts
    //     MUST exit 10 (`closed`), NEVER `ready`!
    let (rc_wu, out_wu, _) = run_cli(&[&dir, "astra", "watch", "--after", "0"], None);
    assert_eq!(rc_wu, 10, "watch on closed board with unread posts must exit 10");
    let wu_v = parse_strict_json(std::str::from_utf8(&out_wu).unwrap().trim()).unwrap();
    assert_eq!(wu_v["event"], "closed");
    assert_eq!(wu_v["visible"].as_u64(), Some(9));

    // 13. Closed local board STILL serves `read` and `get` without appending to WAL!
    let (rc_cr, out_cr, err_cr) = run_cli(&[&dir, "astra", "read", "--after", "0"], None);
    assert_eq!(rc_cr, 0, "closed local read failed: {err_cr}");
    let crv = parse_strict_json(std::str::from_utf8(&out_cr).unwrap().trim()).unwrap();
    assert_eq!(crv["entries"].as_array().unwrap().len(), 9);
    let (rc_cg, raw_cg, err_cg) = run_cli(&[&dir, "astra", "get", "1"], None);
    assert_eq!(rc_cg, 0, "closed local get failed: {err_cg}");
    assert!(!raw_cg.is_empty());
    assert_eq!(
        fs::metadata(tmp.0.join("board.wal")).unwrap().len(),
        wal_size_after_close,
        "closed local read/get must not append to board.wal"
    );

    // Post after close MUST fail!
    let (rc_after, _, _) = run_cli(&[&dir, "neon", "post", "neon", "-", "--key", "77"], Some(b"late"));
    assert_ne!(rc_after, 0);

    // 14. `verify --root <hex>` checks exact match and rejects wrong root!
    let (rc_v, out_v, err_v) = run_cli(&["verify", &dir, "--root", &root_hex], None);
    assert_eq!(rc_v, 0, "verify --root failed: {err_v}");
    let vv = parse_strict_json(std::str::from_utf8(&out_v).unwrap().trim()).unwrap();
    assert_eq!(vv["ok"], true);
    assert_eq!(vv["status"], "closed");
    assert_eq!(vv["publications"].as_u64(), Some(9));
    assert_eq!(vv["root"].as_str(), Some(root_hex.as_str()));

    let wrong_root = "0".repeat(64);
    let (rc_bad, _, _) = run_cli(&["verify", &dir, "--root", &wrong_root], None);
    assert_ne!(rc_bad, 0, "verify --root must reject wrong digest");
}

#[test]
fn lab_board_cli_resumable_init_no_chmod_existing_and_no_create_on_watch() {
    // 1. Existing directory permissions must NOT be mutated by `init`!
    let existing = TempDir::new("existing");
    fs::create_dir_all(&existing.0).unwrap();
    fs::set_permissions(&existing.0, fs::Permissions::from_mode(0o755)).unwrap();
    let dir = existing.0.to_str().unwrap().to_owned();

    // Simulate crash during prior `init` leaving a torn first line (no LF) in `board.wal`!
    fs::write(existing.0.join("board.wal"), b"{\"seq\":0,\"partial").unwrap();

    // Resumable `init` must quarantine torn fragment and succeed WITHOUT chmodding `existing.0`!
    let (rc, out, err) = run_cli(&["init", &dir, "alpha", "beta"], None);
    assert_eq!(rc, 0, "resumable init failed: {err}");
    assert_eq!(
        parse_strict_json(std::str::from_utf8(&out).unwrap().trim()).unwrap()["ok"],
        true
    );
    assert_eq!(
        fs::metadata(&existing.0).unwrap().permissions().mode() & 0o777,
        0o755,
        "init must NEVER chmod an existing directory"
    );
    // Quarantine file for offset 0 must exist with 0600 permissions!
    let qfiles: Vec<_> = fs::read_dir(&existing.0)
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with("quarantine-0-"))
        .collect();
    assert_eq!(qfiles.len(), 1, "expected 1 quarantined torn init fragment");
    assert_eq!(qfiles[0].metadata().unwrap().permissions().mode() & 0o777, 0o600);

    // Second `init` on already-initialized board MUST fail!
    let (rc2, _, _) = run_cli(&["init", &dir, "alpha", "beta"], None);
    assert_ne!(rc2, 0);

    // 2. Two distinct torn tails at the SAME offset produce two distinct immutable quarantine files!
    let good_len = fs::metadata(existing.0.join("board.wal")).unwrap().len();
    for tail in [b"{\"torn\":\"aaa".as_slice(), b"{\"torn\":\"bbb".as_slice()] {
        let mut f = fs::OpenOptions::new()
            .append(true)
            .open(existing.0.join("board.wal"))
            .unwrap();
        f.write_all(tail).unwrap();
        drop(f);
        // `verify` must report `ok: false`, `status: "torn_tail"`, exit 1!
        let (rc_tv, out_tv, _) = run_cli(&["verify", &dir], None);
        assert_ne!(rc_tv, 0, "verify must fail on torn tail");
        let tv = parse_strict_json(std::str::from_utf8(&out_tv).unwrap().trim()).unwrap();
        assert_eq!(tv["ok"], false);
        assert_eq!(tv["status"], "torn_tail");
        // Opening via `BoardWal::open_local_in_dir` recovers & quarantines back to `good_len`
        // without appending a new event, so the second loop hits the EXACT same offset!
        let wal = BoardWal::open_local_in_dir(&existing.0).unwrap();
        assert_eq!(wal.truncated_tail_bytes(), tail.len() as u64);
        drop(wal);
        assert_eq!(fs::metadata(existing.0.join("board.wal")).unwrap().len(), good_len);
    }
    let same_off_q: Vec<_> = fs::read_dir(&existing.0)
        .unwrap()
        .flatten()
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with(&format!("quarantine-{good_len}-"))
        })
        .collect();
    assert_eq!(
        same_off_q.len(),
        2,
        "two distinct torn tails at the same offset must never overwrite each other"
    );

    // 3. `watch` on a directory WITHOUT `board.wal` MUST fail and NEVER create `board.wal`!
    let empty_dir = TempDir::new("missing_wal");
    fs::create_dir_all(&empty_dir.0).unwrap();
    let (rc_w, _, _) = run_cli(
        &[empty_dir.0.to_str().unwrap(), "alpha", "watch", "--after", "0"],
        None,
    );
    assert_ne!(rc_w, 0);
    assert!(
        !empty_dir.0.join("board.wal").exists(),
        "watch must NEVER create a missing board.wal"
    );

    // 4. Writer at `calls_left == 1, posts_left == 1`: `read` -> `exhausted` WITHOUT appending
    //    to WAL or burning final call; `watch` -> exit 1 `exhausted` (NEVER `ready`); `post` -> OK!
    let res_dir = TempDir::new("reserve");
    let mut cfg = lab_engine::board::local_cooperative_config(&["alpha".into(), "beta".into()]).unwrap();
    cfg.limits.max_posts_per_member = 1;
    cfg.limits.max_calls_per_member = 2;
    let wal = BoardWal::create_in_dir(
        &res_dir.0,
        lab_primitives::board::TrustDomain::LocalCooperative,
        1,
        cfg,
        lab_primitives::board::BoardBindings::default(),
        &[],
    )
    .unwrap();
    drop(wal);
    let rdir = res_dir.0.to_str().unwrap().to_owned();
    let (rc_bp, _, err_bp) = run_cli(&[&rdir, "beta", "post", "beta", "-"], Some(b"from-beta"));
    assert_eq!(rc_bp, 0, "beta post failed: {err_bp}");
    // Alpha spends 1st call on `read` -> now calls_left == 1 == post_reserve!
    let (rc_ar1, _, err_ar1) = run_cli(&[&rdir, "alpha", "read", "--after", "0"], None);
    assert_eq!(rc_ar1, 0, "alpha first read failed: {err_ar1}");
    let wal_len_at_floor = fs::metadata(res_dir.0.join("board.wal")).unwrap().len();

    // Alpha 2nd read MUST return `exhausted` WITHOUT appending to WAL or burning final call!
    let (rc_ar2, out_ar2, _) = run_cli(&[&rdir, "alpha", "read", "--after", "0"], None);
    assert_eq!(rc_ar2, 1);
    assert_eq!(
        parse_strict_json(std::str::from_utf8(&out_ar2).unwrap().trim()).unwrap()["error"],
        "exhausted"
    );
    assert_eq!(
        fs::metadata(res_dir.0.join("board.wal")).unwrap().len(),
        wal_len_at_floor,
        "post_reserve: refused read must not append to board.wal"
    );

    // Alpha `watch --after 0` MUST exit 1 (`exhausted`), NEVER `ready`!
    let (rc_aw, _, err_aw) = run_cli(&[&rdir, "alpha", "watch", "--after", "0"], None);
    assert_eq!(rc_aw, 1);
    assert_eq!(parse_strict_json(err_aw.trim()).unwrap()["event"], "exhausted");

    // Alpha final `post` MUST SUCCEED using its preserved final call!
    let (rc_ap, out_ap, err_ap) = run_cli(&[&rdir, "alpha", "post", "alpha", "-"], Some(b"final-post"));
    assert_eq!(rc_ap, 0, "final post after reserve refusal must succeed: {err_ap}");
    assert_eq!(
        parse_strict_json(std::str::from_utf8(&out_ap).unwrap().trim()).unwrap()["ok"],
        true
    );
}
