import hashlib
import time

def until(true, seconds=90): # of the computers, by id
    end = time.time() + seconds
    while not true({c["id"]: c for c in json.loads(lab("status"))}):
        assert time.time() < end, lab("status")
        time.sleep(0.3)

_ids = {}
def of(d):
    key = json.dumps(d, sort_keys=True)
    if key not in _ids:
        got = box.succeed(f"echo {shlex.quote(json.dumps(d))} | lab id").strip()
        assert len(got) == 16 and all(ch in "0123456789abcdef" for ch in got), got
        _ids[key] = got
    return _ids[key]

def make_board_plan(plan_id, members, channels=None, limits=None, sample=1, extra_computers=None, human=None):
    names = sorted(members.keys())
    norm_limits = {
        "max_posts_per_member": 16,
        "max_calls_per_member": 256,
        "max_body_bytes": 65536,
        **(limits or {}),
    }
    if limits == {}:
        norm_limits = {"max_body_bytes": 65536}
    if channels is None:
        norm_channels = [
            {
                "name": m,
                "from": m,
                "to": [o for o in names if o != m],
                "wake": [o for o in names if o != m],
                "allow": None,
            }
            for m in names
        ]
    else:
        norm_channels = sorted(channels, key=lambda c: c["name"])
    canon_spec = {
        "mode": "live",
        "members": {m: members[m] for m in names},
        "sample": sample,
        "channels": norm_channels,
        "limits": norm_limits,
    }
    if human:
        canon_spec["members"][human] = {"kind": "human"}
    group = hashlib.sha256(json.dumps(canon_spec, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    group16 = group[:16]
    computers = {}
    member_cids = {}
    for m in names:
        comp = {**members[m], "board": {"group": group, "member": m, "mode": "live"}}
        cid = of(comp)
        member_cids[m] = cid
        computers[cid] = comp
    for comp in (extra_computers or []):
        computers[of(comp)] = comp
    plan = {
        "name": f"board-{plan_id}",
        "id": plan_id,
        "computers": computers,
        "boards": {
            group16: {
                "group": group,
                "sample": sample,
                "members": {**member_cids, **({human: {"kind": "human"}} if human else {})},
                "channels": norm_channels,
                "limits": norm_limits,
            }
        },
    }
    return plan, group, group16, member_cids

send = lambda p: f"echo {shlex.quote(json.dumps(p))} | {mac} run"
port = lambda n: f"python3 -c \"import socket; s = socket.socket(socket.AF_VSOCK); s.settimeout(2); s.connect((2, {n})); s.sendall(b'FORGED\\n')\" 2>/dev/null"
small = {**plain, "memory": 1, "inkling": 0}
assert small["network"] == "none", small

def claude(*requests):
    return {"cli": "claude", "model": "test-model", "effort": "high", "requests": list(requests)}

def wal_records(group16):
    return [json.loads(l) for l in box.succeed(f"cat /srv/lab/boards/{group16}/board.wal").splitlines() if l.strip()]

with subtest("solo VM keeps vsock:4 closed and board-port@ inactive"):
    solo = create(sample=101, memory=1, inkling=0)
    lab("start", solo)
    inside(solo, port(4), False)
    inside(solo, "board read", False)
    box.fail(f"test -e /run/lab/{solo}/vsock_4")
    box.fail(f"systemctl is-active board-port@{solo}.socket")
    box.fail(f"systemctl is-active board-port@{solo}.service")
    lab("stop", solo)

with subtest("2-VM live KvmLive coordination (fake-claude + shell, network=none), late post F:=G, early convergence 2/8, board-verify --root, and downstream inherits"):
    alice_t1 = (
        "say hello set -eu; "
        'test "$BOARD_TURN" = "1"; '
        "! ip -o link show | grep -q eth0; "
        "board read > /work/alice_t1_open.json; "
        "printf 'from-alice-t1' > /work/a1.txt; "
        "board post alice /work/a1.txt > /work/a1_post.json; "
        "touch /work/alice_t1_posted; "
        "until [ -e /work/go_alice_t1 ]; do sleep 0.1; done; "
        "board read > /work/alice_t1_late_read.json; "
        "echo OK_ALICE_T1"
    )
    alice_t2 = (
        "say hello set -eu; "
        'test "$BOARD_TURN" = "2"; '
        "board read > /work/alice_t2_read.json; "
        "board get 1 > /work/alice_got_bob.txt; "
        "printf 'converged-from-alice-t2\\n' > /work/final_artifact.txt; "
        "echo OK_ALICE_T2"
    )
    alice_unused = ["say hello echo UNEXPECTED_TURN > /work/unexpected_turn && exit 9"] * 6

    bob_t1 = (
        "set -eu; "
        'test "$BOARD_TURN" = "1"; '
        "! ip -o link show | grep -q eth0; "
        "board read > /work/bob_t1_open.json; "
        "until [ -e /work/go_bob_t1 ]; do sleep 0.1; done; "
        "printf 'from-bob-late-t1' > /work/b1.txt; "
        "board post bob /work/b1.txt > /work/b1_post.json"
    )
    bob_t2 = (
        "set -eu; "
        'test "$BOARD_TURN" = "2"; '
        "board read > /work/bob_t2_read.json; "
        "board get 1 > /work/bob_got_alice.txt"
    )
    bob_unused = ["echo UNEXPECTED_TURN > /work/unexpected_turn && exit 9"] * 6

    alice_def = {**small, "sample": 1, "agents": {"a": claude(alice_t1, alice_t2, *alice_unused)}}
    bob_def = {**small, "sample": 1, "agents": {"b": shell(bob_t1, bob_t2, *bob_unused)}}

    # Build board first to know alice's exact bound computer ID for downstream `inherits`.
    tmp_plan, _, _, tmp_cids = make_board_plan("11" * 8, {"alice": alice_def, "bob": bob_def}, sample=1)
    heir_def = {
        **small,
        "sample": 201,
        "inherits": {"computer": tmp_cids["alice"], "folder": "."},
        "agents": {"h": shell("cat /work/final_artifact.txt && cat /work/alice_got_bob.txt")},
    }
    p2_id = "11" * 8
    plan2, group2, group2_16, cids2 = make_board_plan(
        p2_id,
        {"alice": alice_def, "bob": bob_def},
        sample=1,
        extra_computers=[heir_def],
    )
    heir_cid = of(heir_def)
    assert cids2["alice"] == tmp_cids["alice"]

    assert box.succeed(send(plan2)).strip() == p2_id
    until(lambda now: cids2["alice"] in now and cids2["bob"] in now and now[cids2["alice"]]["active"] and now[cids2["bob"]]["active"])
    by2 = {c["id"]: c for c in json.loads(lab("status"))}
    alice_run = by2[cids2["alice"]]["run"]
    bob_run = by2[cids2["bob"]]["run"]

    # Wait until alice has posted in turn 1 and is parked mid-turn-1; then let bob post LATE during alice's turn 1!
    box.wait_until_succeeds(f"test -e /srv/lab/boards/{group2_16}/board.wal", timeout=60)
    until(lambda now: now[cids2["alice"]]["agents"]["a"]["requests"] == ["running"])
    for _ in range(100):
        if call(alice_run, "test -e /work/alice_t1_posted")[0] == 0:
            break
        time.sleep(0.2)
    else:
        raise AssertionError("alice never posted in turn 1")

    # Release bob turn 1 so bob posts while alice is STILL active in turn 1, and wait for bob's turn 1 to finish.
    inside(bob_run, "touch /work/go_bob_t1", True)
    box.wait_until_succeeds(f"grep -qx 0 /srv/lab/runs/{bob_run}/trace/b/b-1.exit", timeout=60)

    # Now release alice turn 1: alice reads BEFORE exiting turn 1 (must still see G=0, empty entries!),
    # then finishes turn 1 -> F:=G=0 < P=1 -> automatically wakes for turn 2 to read bob's late post!
    inside(alice_run, "touch /work/go_alice_t1", True)

    box.wait_until_fails(f"systemctl is-active plan@{p2_id}", timeout=180)
    box.wait_until_fails(f"test -e /srv/lab/plans/{p2_id}.on", timeout=30)

    by2 = {c["id"]: c for c in json.loads(lab("status"))}
    assert not any(c["active"] for c in by2.values()), by2
    assert heir_cid in by2, by2
    heir_run = by2[heir_cid]["run"]
    assert by2[heir_cid]["agents"]["h"]["requests"] == ["finished"], by2[heir_cid]

    # Verify frozen G=0 during turn 1, late-post wake on turn 2, early convergence at 2/8, and downstream state!
    t1_late_read = json.loads(disk(alice_run, "cat alice_t1_late_read.json"))
    assert t1_late_read["turn"] == 1 and t1_late_read["entries"] == [], t1_late_read
    t2_read = json.loads(disk(alice_run, "cat alice_t2_read.json"))
    assert t2_read["turn"] == 2 and len(t2_read["entries"]) == 1, t2_read
    assert t2_read["entries"][0]["from"] == "bob" and t2_read["entries"][0]["channel"] == "bob", t2_read
    assert disk(alice_run, "cat alice_got_bob.txt") == "from-bob-late-t1"
    assert t2_read["entries"][0]["sha256"] == hashlib.sha256(b"from-bob-late-t1").hexdigest(), t2_read
    assert disk(bob_run, "cat bob_got_alice.txt") == "from-alice-t1"
    box.fail(f"test -e /srv/lab/runs/{alice_run}/trace/a/a-3.exit")
    box.fail(f"test -e /srv/lab/runs/{bob_run}/trace/b/b-3.exit")

    # Verify fake-claude transcripts: no leaks, --continue on turn 2, and clean execution.
    r1 = json.loads(box.succeed(f"tail -1 /srv/lab/runs/{alice_run}/conversations/a/1.jsonl"))
    r2 = json.loads(box.succeed(f"tail -1 /srv/lab/runs/{alice_run}/conversations/a/2.jsonl"))
    assert "OK_ALICE_T1" in r1["execute"] and not r1["leaks"], r1
    assert "OK_ALICE_T2" in r2["execute"] and not r2["leaks"] and "--continue" in r2["args"], r2

    # Verify downstream solo heir inherited early-converged alice's /work cleanly.
    assert disk(heir_run, "cat final_artifact.txt").strip() == "converged-from-alice-t2"
    assert disk(heir_run, "cat alice_got_bob.txt") == "from-bob-late-t1"

    # Verify `lab board-verify --root`, sudo rules, board-changes, and board-archive!
    ver2 = json.loads(lab("board-verify", group2_16))
    assert ver2["ok"] and ver2["status"] == "closed" and ver2["closed"] and not ver2["had_failure"], ver2
    assert ver2["publications"] == 2 and isinstance(ver2["root"], str) and len(ver2["root"]) == 64, ver2
    ver2_root = json.loads(box.succeed(f"{mac} board-verify {group2_16} --root {ver2['root']}"))
    assert ver2_root["ok"] and ver2_root["root"] == ver2["root"], ver2_root
    box.fail(f"{mac} board-verify {group2_16} --root {'0' * 64}")
    assert group2_16 in box.succeed(f"{mac} board-changes")
    arch_list = box.succeed(f"{mac} board-archive {group2_16} | tar --zstd -tf -").splitlines()
    assert any(p.endswith("board.wal") for p in arch_list) and any("objects" in p for p in arch_list), arch_list

with subtest("adversarial board vectors: spoofed from, stale BOARD_TURN (B20), oversize header/body, truncated EOF, concurrent flood under MemoryMax=256M, mount confinement, and manual lab start"):
    # Note: `/srv/lab/boards/{group2_16}` from subtest 2 stays on disk as a real sibling board!
    adv_probe_py = r"""
import json, socket, threading

def send_raw(payload, read_reply=True, allow_reset=False):
    s = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
    s.settimeout(15)
    s.connect((2, 4))
    try:
        s.sendall(payload)
        if not read_reply:
            return b""
        buf = b""
        while b"\n" not in buf:
            chunk = s.recv(4096)
            if not chunk:
                break
            buf += chunk
        return buf
    except OSError:
        if allow_reset:
            return b""
        raise
    finally:
        s.close()

# 1. Spoofed "from" rejected (`invalid`).
r_spoof = send_raw(b'{"bytes":4,"channel":"adv_b","from":"adv_a","key":9901,"op":"post","turn":2,"v":1}\nevil')
j_spoof = json.loads(r_spoof.decode().strip())
assert j_spoof["ok"] is False and j_spoof["error"] == "invalid", j_spoof

# 2. Oversized header (> 1 KiB) rejected cleanly.
big_hdr = b'{"after":0,"bytes":0,"op":"read","pad":"' + (b'A' * 1500) + b'","v":1}\n'
r_hdr = send_raw(big_hdr, allow_reset=True)
if r_hdr:
    j_hdr = json.loads(r_hdr.decode().strip())
    assert j_hdr["ok"] is False and j_hdr["error"] in ("invalid", "too_large"), j_hdr

# 3. Oversized body (> 64 KiB) via raw header -> immediate Refused { TooLarge } without sending 100 KB!
r_big = send_raw(b'{"bytes":100000,"channel":"adv_b","key":9902,"op":"post","turn":2,"v":1}\n')
j_big = json.loads(r_big.decode().strip())
assert j_big["ok"] is False and j_big["error"] == "too_large", j_big

# 4. Mid-frame truncated EOF -> recorded via record_disconnected_malformed!
send_raw(b'{"bytes":50,"channel":"adv_b","key":9903,"op":"post","turn":2,"v":1}\npartial', read_reply=False)

# 5. Concurrent vsock:4 flood (24 simultaneous sockets > MAX_BOARD_SERVE_CONNS=8).
flood_ok = []
flood_errs = []
def worker(idx):
    try:
        if idx % 3 == 0:
            res = send_raw(b'{"after":0,"bytes":0,"op":"read","v":1}\n')
            j = json.loads(res.decode().strip())
            assert j.get("ok") is True, j
        elif idx % 3 == 1:
            res = send_raw(b'{"bad":1}\n')
            j = json.loads(res.decode().strip())
            assert j.get("ok") is False, j
        else:
            send_raw(b'{"bytes":20,"channel":"adv_b","key":' + str(9950 + idx).encode() + b',"op":"post","turn":2,"v":1}\nhalf', read_reply=False)
        flood_ok.append(idx)
    except Exception as e:
        flood_errs.append((idx, str(e)))

ts = [threading.Thread(target=worker, args=(i,)) for i in range(24)]
for t in ts: t.start()
for t in ts: t.join()
assert len(flood_ok) == 24 and not flood_errs, (len(flood_ok), flood_errs)

# 6. Legitimate read still works after flood!
r_after = send_raw(b'{"after":0,"bytes":0,"op":"read","v":1}\n')
j_after = json.loads(r_after.decode().strip())
assert j_after["ok"] is True and j_after["turn"] == 2, j_after
print("ADV_PROBES_OK")
"""

    adv_a_t1 = (
        "say hello set -eu; "
        "printf 'wake-adv-b' > /work/wake.txt; "
        "board post adv_a /work/wake.txt > /work/adv_a_post.json; "
        "touch /work/adv_a_ready; "
        "until [ -e /work/go_adv_a_t1 ]; do sleep 0.1; done; "
        "echo OK_ADV_A_T1"
    )
    adv_b_t1 = (
        "set -eu; "
        'test "$BOARD_TURN" = "1"; '
        "board read > /work/adv_b_t1_read.json; "
        "(until [ -e /work/fire_stale ]; do sleep 0.1; done; "
        "printf 'stale-bg' > /work/stale.txt; "
        "rc=0; board post adv_b /work/stale.txt > /work/stale.out 2>&1 || rc=$?; "
        "echo \"$rc\" > /work/stale.rc) </dev/null >/dev/null 2>&1 & "
        "touch /work/adv_b_ready; "
        "until [ -e /work/go_adv_b_t1 ]; do sleep 0.1; done"
    )
    adv_b_t2 = (
        "set -eu; "
        'test "$BOARD_TURN" = "2"; '
        "touch /work/fire_stale; "
        "until [ -s /work/stale.rc ]; do sleep 0.1; done; "
        "head -c 70000 /dev/zero > /work/big70k.bin; "
        "if board post adv_b /work/big70k.bin > /work/cli_big.out 2>&1; then echo UNEXPECTED_BIG_OK; exit 1; fi; "
        "python3 /work/adv_probe.py > /work/adv_probe.out; "
        "touch /work/adv_b_t2_done; "
        "until [ -e /work/go_adv_b_t2 ]; do sleep 0.1; done"
    )

    adv_a_def = {**small, "sample": 2, "agents": {"a": claude(adv_a_t1, "say hello echo ADV_A_T2")}}
    adv_b_def = {
        **small,
        "sample": 2,
        "work": {"adv_probe.py": adv_probe_py},
        "agents": {"b": shell(adv_b_t1, adv_b_t2, "echo ADV_B_T3")},
    }
    p3_id = "22" * 8
    plan3, group3, group3_16, cids3 = make_board_plan(p3_id, {"adv_a": adv_a_def, "adv_b": adv_b_def}, sample=2)
    assert box.succeed(send(plan3)).strip() == p3_id
    until(lambda now: cids3["adv_a"] in now and cids3["adv_b"] in now and now[cids3["adv_a"]]["active"] and now[cids3["adv_b"]]["active"])
    by3 = {c["id"]: c for c in json.loads(lab("status"))}
    adv_a_run = by3[cids3["adv_a"]]["run"]
    adv_b_run = by3[cids3["adv_b"]]["run"]

    # Wait until both agents are active and `board-port@` has been socket-activated!
    for _ in range(100):
        ok_a = call(adv_a_run, "test -e /work/adv_a_ready")[0] == 0
        ok_b = call(adv_b_run, "test -e /work/adv_b_ready")[0] == 0
        if ok_a and ok_b:
            break
        time.sleep(0.2)
    else:
        raise AssertionError("adv_a/adv_b turn 1 never became ready")

    # Confinement check 1: `agent-*` mount namespace cannot reach `/run/lab/{run}/vsock_4` or `/srv/lab/boards`!
    for unit, run in ((f"agent-{adv_a_run}-a-1", adv_a_run), (f"agent-{adv_b_run}-b-1", adv_b_run)):
        apid = int(box.succeed(f"systemctl show -P MainPID {unit}").strip())
        assert apid > 0, (unit, apid)
        box.fail(f"test -e /proc/{apid}/root/run/lab/{run}/vsock_4")
        box.fail(f"test -e /proc/{apid}/root/srv/lab/boards")

    # Confinement check 2: `board-port@` runs as `boards`, bounded at MemoryMax=256M, and sees ONLY its own board dir!
    bp_pid = int(box.succeed(f"systemctl show -P MainPID board-port@{adv_b_run}.service").strip())
    assert bp_pid > 0, bp_pid
    assert box.succeed(f"stat -c %U /proc/{bp_pid}").strip() == "boards"
    assert box.succeed(f"systemctl show -P MemoryMax board-port@{adv_b_run}.service").strip() == str(256 * 1024 * 1024)
    box.fail(f"test -e /proc/{bp_pid}/root/srv/lab/runs")
    box.fail(f"test -e /proc/{bp_pid}/root/run/lab/{adv_b_run}")
    visible_boards = box.succeed(f"ls /proc/{bp_pid}/root/srv/lab/boards").split()
    assert visible_boards == [group3_16] and group2_16 not in visible_boards, (visible_boards, group3_16, group2_16)

    # Release turn 1 -> adv_b wakes for turn 2 and executes B20 + wire attacks + concurrent flood!
    inside(adv_a_run, "touch /work/go_adv_a_t1", True)
    inside(adv_b_run, "touch /work/go_adv_b_t1", True)

    for _ in range(150):
        if call(adv_b_run, "test -e /work/adv_b_t2_done")[0] == 0:
            break
        time.sleep(0.2)
    else:
        raise AssertionError("adv_b turn 2 adversarial probe did not finish")

    # Verify board-port@ survived the 24-connection flood strictly below MemoryMax=256M!
    box.succeed(f"systemctl is-active board-port@{adv_b_run}.service")
    mem_cur = int(box.succeed(f"systemctl show -P MemoryCurrent board-port@{adv_b_run}.service").strip())
    assert 0 < mem_cur < 256 * 1024 * 1024, mem_cur
    inside(adv_b_run, "touch /work/go_adv_b_t2", True)

    box.wait_until_fails(f"systemctl is-active plan@{p3_id}", timeout=120)
    box.wait_until_fails(f"test -e /srv/lab/plans/{p3_id}.on", timeout=30)

    # Verify B20 stale BOARD_TURN refusal, CLI >64 KiB TooLarge, raw probes, fake-claude leaks=[], and WAL evidence!
    assert disk(adv_b_run, "cat stale.rc").strip() == "1"
    stale_j = json.loads(disk(adv_b_run, "cat stale.out").strip())
    assert stale_j["ok"] is False and stale_j["error"] == "unavailable", stale_j
    cli_big_j = json.loads(disk(adv_b_run, "cat cli_big.out").strip())
    assert cli_big_j["ok"] is False and cli_big_j["error"] == "too_large", cli_big_j
    assert "ADV_PROBES_OK" in disk(adv_b_run, "cat adv_probe.out")
    adv_a_r1 = json.loads(box.succeed(f"tail -1 /srv/lab/runs/{adv_a_run}/conversations/a/1.jsonl"))
    assert "OK_ADV_A_T1" in adv_a_r1["execute"] and not adv_a_r1["leaks"], adv_a_r1

    ver3 = json.loads(lab("board-verify", group3_16))
    assert ver3["ok"] and ver3["closed"] and not ver3["had_failure"], ver3
    recs3 = wal_records(group3_16)
    call_recs = [r["ev"] for r in recs3 if r["ev"].get("op") == "call"]
    assert any(e.get("reply") is None and e.get("result") == {"error": "invalid", "kind": "refused"} for e in call_recs), "missing record_disconnected_malformed in board.wal"
    assert any(e.get("result") == {"error": "too_large", "kind": "refused"} for e in call_recs), "missing TooLarge refusal in board.wal"
    assert any(e.get("result") == {"error": "unavailable", "kind": "refused"} for e in call_recs), "missing B20 stale-turn refusal in board.wal"

    # Manual `lab start` on a stopped board VM MUST NOT re-expose vsock_4!
    box.fail(f"test -e /run/systemd/system/board-port@{adv_b_run}.service.d/board.conf")
    lab("start", adv_b_run)
    inside(adv_b_run, port(4), False)
    box.fail(f"test -e /run/lab/{adv_b_run}/vsock_4")
    box.fail(f"systemctl is-active board-port@{adv_b_run}.socket")
    lab("stop", adv_b_run)

with subtest("lifecycle & crash: SIGKILL plan@ mid-board recovers with zero duplicate asks, lab cancel closes Cancelled, lab discard refused while lab discard-board allows clean re-run"):
    # 1. SIGKILL plan@ mid-board (combining post-exit/pre-Finish on c1 + live in-flight on c2) + restart!
    c1_t1 = (
        "set -eu; echo 1 >> /work/t1_count; "
        "printf 'from-c1' > /work/m1.txt; "
        "board post c1 /work/m1.txt > /work/c1_p1.json; "
        "touch /work/c1_t1_ready; "
        "until [ -e /work/go_c1_t1 ]; do sleep 0.1; done"
    )
    c1_t2 = "set -eu; echo 1 >> /work/t2_count; board read > /work/c1_t2.json; board get 1 > /work/c1_got.txt"
    c2_t1 = (
        "set -eu; echo 1 >> /work/t1_count; "
        "touch /work/c2_t1_ready; "
        "until [ -e /work/go_c2_t1 ]; do sleep 0.1; done; "
        "printf 'from-c2' > /work/m2.txt; "
        "board post c2 /work/m2.txt > /work/c2_p1.json"
    )
    c2_t2 = "set -eu; echo 1 >> /work/t2_count; board read > /work/c2_t2.json; board get 1 > /work/c2_got.txt"

    c1_def = {**small, "sample": 3, "agents": {"x": shell(c1_t1, c1_t2, "exit 9")}}
    c2_def = {**small, "sample": 3, "agents": {"x": shell(c2_t1, c2_t2, "exit 9")}}
    p4_id = "33" * 8
    plan4, group4, group4_16, cids4 = make_board_plan(p4_id, {"c1": c1_def, "c2": c2_def}, sample=3)
    assert box.succeed(send(plan4)).strip() == p4_id
    until(lambda now: cids4["c1"] in now and cids4["c2"] in now and now[cids4["c1"]]["active"] and now[cids4["c2"]]["active"])
    by4 = {c["id"]: c for c in json.loads(lab("status"))}
    c1_run = by4[cids4["c1"]]["run"]
    c2_run = by4[cids4["c2"]]["run"]

    for _ in range(100):
        if call(c1_run, "test -e /work/c1_t1_ready")[0] == 0 and call(c2_run, "test -e /work/c2_t1_ready")[0] == 0:
            break
        time.sleep(0.2)
    else:
        raise AssertionError("c1/c2 turn 1 never became ready")

    # Freeze plan@ cleanly, let c1 finish turn 1 (post-exit/pre-Finish window!), then SIGKILL plan@ while c2 is still running!
    box.succeed(f"flock /srv/lab/.lock systemctl kill -s STOP plan@{p4_id}")
    inside(c1_run, "touch /work/go_c1_t1", True)
    box.wait_until_succeeds(f"grep -qx 0 /srv/lab/runs/{c1_run}/trace/x/x-1.exit", timeout=30)
    box.succeed(f"systemctl kill -s KILL plan@{p4_id}")

    # Systemd restarts plan@ (RestartSec=10), adopts the live board, settles c1 turn 1 without re-asking, and waits for c2.
    box.wait_until_succeeds(f"systemctl is-active plan@{p4_id}", timeout=45)
    inside(c2_run, "touch /work/go_c2_t1", True)
    box.wait_until_fails(f"systemctl is-active plan@{p4_id}", timeout=120)
    box.wait_until_fails(f"test -e /srv/lab/plans/{p4_id}.on", timeout=30)

    ver4 = json.loads(lab("board-verify", group4_16))
    assert ver4["ok"] and ver4["closed"] and not ver4["had_failure"] and ver4["publications"] == 2, ver4
    assert disk(c1_run, "wc -l < t1_count").strip() == "1", "duplicate turn-1 ask on c1!"
    assert disk(c1_run, "wc -l < t2_count").strip() == "1", "duplicate turn-2 ask on c1!"
    assert disk(c2_run, "wc -l < t1_count").strip() == "1", "duplicate turn-1 ask on c2!"
    assert disk(c2_run, "wc -l < t2_count").strip() == "1", "duplicate turn-2 ask on c2!"
    assert disk(c1_run, "cat c1_got.txt") == "from-c2"
    assert disk(c2_run, "cat c2_got.txt") == "from-c1"

    # 2. `lab cancel` stops VMs and closes board `Cancelled`!
    k1_def = {**small, "sample": 4, "agents": {"x": shell("sleep 500")}}
    k2_def = {**small, "sample": 4, "agents": {"x": shell("sleep 500")}}
    p5_id = "44" * 8
    plan5, group5, group5_16, cids5 = make_board_plan(p5_id, {"k1": k1_def, "k2": k2_def}, sample=4)
    assert box.succeed(send(plan5)).strip() == p5_id
    until(lambda now: cids5["k1"] in now and cids5["k2"] in now and now[cids5["k1"]]["active"] and now[cids5["k2"]]["active"])
    box.wait_until_succeeds(f"test -s /srv/lab/boards/{group5_16}/board.wal", timeout=60)
    by5 = {c["id"]: c for c in json.loads(lab("status"))}
    k1_run = by5[cids5["k1"]]["run"]
    k2_run = by5[cids5["k2"]]["run"]

    lab("cancel", p5_id)
    box.wait_until_fails(f"systemctl is-active plan@{p5_id}", timeout=30)
    assert not state(k1_run)["active"] and not state(k2_run)["active"]
    box.fail(f"systemctl is-active board-port@{k1_run}.socket")
    box.fail(f"systemctl is-active board-port@{k2_run}.socket")
    ver5 = json.loads(lab("board-verify", group5_16))
    assert ver5["ok"] and ver5["closed"], ver5
    last_ev5 = wal_records(group5_16)[-1]["ev"]
    assert last_ev5.get("op") == "close" and last_ev5.get("reason") == "cancelled", last_ev5

    # 3. `lab discard <member_run>` refused; `lab discard-board <group16>` succeeds and allows clean re-run!
    box.fail(f"lab discard {c1_run}")
    box.fail(f"lab discard {k1_run}")
    old_max_run = max(int(c1_run[1:]), int(c2_run[1:]))
    lab("discard-board", group4_16)
    box.fail(f"test -e /srv/lab/boards/{group4_16}")

    # Re-run the exact same board group4_16 under a fresh plan ID -> clean fresh runs > old_max_run!
    p6_id = "55" * 8
    plan6 = {**plan4, "name": f"board-rerun-{p6_id}", "id": p6_id}
    assert box.succeed(send(plan6)).strip() == p6_id
    until(lambda now: cids4["c1"] in now and cids4["c2"] in now and now[cids4["c1"]]["active"] and now[cids4["c2"]]["active"])
    by6 = {c["id"]: c for c in json.loads(lab("status"))}
    new_c1_run = by6[cids4["c1"]]["run"]
    new_c2_run = by6[cids4["c2"]]["run"]
    assert int(new_c1_run[1:]) > old_max_run and int(new_c2_run[1:]) > old_max_run, (new_c1_run, new_c2_run, old_max_run)
    for _ in range(100):
        if call(new_c1_run, "test -e /work/c1_t1_ready")[0] == 0 and call(new_c2_run, "test -e /work/c2_t1_ready")[0] == 0:
            break
        time.sleep(0.2)
    else:
        raise AssertionError("re-run c1/c2 turn 1 never became ready")
    inside(new_c1_run, "touch /work/go_c1_t1", True)
    inside(new_c2_run, "touch /work/go_c2_t1", True)
    box.wait_until_fails(f"systemctl is-active plan@{p6_id}", timeout=120)
    box.wait_until_fails(f"test -e /srv/lab/plans/{p6_id}.on", timeout=30)
    ver6 = json.loads(lab("board-verify", group4_16))
    assert ver6["ok"] and ver6["closed"] and not ver6["had_failure"] and ver6["publications"] == 2, ver6
    lab("board-verify", group4_16, "--root", ver6["root"])

with subtest("host member: live phone feed, broadcast, mention, VM-only convergence and cancel"):
    # Alice's private reply wakes only the offline host. Both VMs wait on
    # their first two turns. Only Alice may get a third one after @alice.
    def hold(n):
        return (f"touch /work/ready{n}; "
                f"until test -f /work/go{n}; do sleep 0.1; done")
    def ready(runs, n):
        until(lambda _: all(call(r, f"test -f /work/ready{n}")[0] == 0 for r in runs))
    def human_say(pid, group, channel, key, text):
        return f"printf %s {shlex.quote(text)} | {mac} board-say {pid} {group} 1 {channel} {key}"

    pid = "66" * 8
    peers = {
        "alice": {**small, "agents": {"a": shell(
            r"set -eu; printf 'hello\033[31m\n' > /work/msg; board post reply /work/msg; " + hold(1),
            "set -eu; board get 1 > /work/general; " + hold(2),
            "set -eu; board get 2 > /work/mention")}},
        "bob": {**small, "agents": {"b": shell(
            hold(1), "set -eu; board get 1 > /work/general; " + hold(2), "exit 90")}},
    }
    channels = [
        {"name": "reply", "from": "alice", "to": ["roone"], "wake": ["roone"], "allow": None},
        {"name": "roone", "from": "roone", "to": ["alice","bob"], "wake": ["alice","bob"], "allow": None},
        {"name": "at_alice", "from": "roone", "to": ["alice","bob"], "wake": ["alice"], "allow": None},
    ]
    hp, hg, short, ids = make_board_plan(pid, peers, channels=channels, human="roone")
    assert box.succeed(send(hp)).strip() == pid
    until(lambda now: all(cid in now and now[cid]["active"] for cid in ids.values()))
    active = {c["id"]: c["run"] for c in json.loads(lab("status"))}
    runs = [active[ids[name]] for name in ("alice", "bob")]
    ready(runs, 1)
    log_path = f"/run/chat-{pid}"
    box.succeed(f"{mac} board-follow {pid} {hg} 1 0 </dev/null >{log_path} 2>&1 &")
    box.succeed(f"{mac} board-follow {pid} {hg} 1 0 --json </dev/null >{log_path}.json 2>&1 &")
    box.wait_until_succeeds(f"grep -F '[alice] hello' {log_path}")
    box.wait_until_succeeds(f"""grep -F '"activity":"alice"' {log_path}.json | grep -F '"state":"running"'""")
    box.wait_until_succeeds(f"""grep -F '"activity":"bob"' {log_path}.json | grep -F '"command":1'""")
    feed = box.succeed(f"cat {log_path}")
    assert "\033" not in feed and r"\n" in feed, feed
    general = human_say(pid, hg, "roone", 101, "general")
    assert "recorded" in box.succeed(general)
    assert "already recorded" in box.succeed(general)
    box.fail(human_say(pid, hg, "reply", 102, "not alice"))
    for r in runs:
        inside(r, "touch /work/go1", True)
    ready(runs, 2)
    assert "recorded" in box.succeed(human_say(pid, hg, "at_alice", 103, "mention"))
    for r in runs:
        inside(r, "touch /work/go2", True)
    box.wait_until_fails(f"test -e /srv/lab/plans/{pid}.on")
    box.fail(human_say(pid, hg, "roone", 104, "too late"))
    assert "already recorded" in box.succeed(general)
    check = json.loads(lab("board-verify", short))
    assert check["close_reason"] == "normal" and check["publications"] == 3, check
    box.wait_until_succeeds(f"grep -F 'closed: normal root={check['root']}' {log_path}")
    box.wait_until_succeeds(f"grep -F '{check['root']}' {log_path}.json")
    events = [json.loads(s) for s in box.succeed(f"cat {log_path}.json").splitlines()]
    assert [e["i"] for e in events if "i" in e] == [1]
    changes = [(e["activity"], e["agent"], e["command"], e["state"]) for e in events if "command" in e]
    assert len(changes) == len(set(changes)), changes
    assert not any("/work/" in str(e) or "general" in str(e) for e in events)
    assert f"{short} {check['root']} off" in lab("board-changes")
    lab("board-verify", short, "--root", check["root"])
    for r in runs:
        assert not state(r)["active"] and disk(r, "cat general") == "general"
    assert disk(runs[0], "cat mention") == "mention"

    pid = "77" * 8
    hp, hg, short, ids = make_board_plan(pid, peers, channels=channels, human="roone", sample=7)
    assert box.succeed(send(hp)).strip() == pid
    until(lambda now: all(cid in now and now[cid]["active"] for cid in ids.values()))
    active = {c["id"]: c["run"] for c in json.loads(lab("status"))}
    ready([active[cid] for cid in ids.values()], 1)
    box.succeed(f"{mac} cancel {pid}")
    box.fail(human_say(pid, hg, "roone", 105, "cancelled"))
    check = json.loads(lab("board-verify", short))
    assert check["close_reason"] == "cancelled", check
    lab("board-verify", short, "--root", check["root"])
    assert "[alice] hello" in box.succeed(f"{mac} board-follow {pid} {hg} 1 0")

with subtest("one opening request; actual wakes, not a finite list of turns"):
    pid = "8c" * 8
    # The fixture stops producing messages; the scheduler must neither stop
    # before the last one nor ask another question after quiescence.
    peers = {
        "a": {**small, "agents": {"x": {**shell("echo 1 | board post a -"),
            "onWake": 'set -eu; echo "$BOARD_TURN" >> /work/seen; if [ "$BOARD_TURN" -lt 7 ]; then echo a | board post a -; fi'}}},
        "b": {**small, "agents": {"y": {**shell("true"),
            "onWake": 'set -eu; board read > /work/inbox; echo b | board post b -'}}},
    }
    hp, hg, short, ids = make_board_plan(pid, peers, limits={})
    assert box.succeed(send(hp)).strip() == pid
    box.wait_until_fails(f"test -e /srv/lab/plans/{pid}.on")
    check = json.loads(lab("board-verify", short))
    assert check["close_reason"] == "normal" and check["publications"] == 12, check
    runs = {c["id"]: c["run"] for c in json.loads(lab("status"))}
    assert disk(runs[ids["a"]], "cat seen").splitlines() == ["2","3","4","5","6","7"]
    lab("board-verify", short, "--root", check["root"])

with subtest("stopping all board tests leaves nothing running"):
    left = {
        k: box.execute(v)[1].strip()
        for k, v in {
            "machines": "pgrep -a cloud-hyper",
            "programs": "pgrep -ax lab-host",
            "sockets": "ls /run/lab",
            "links": "ls /sys/class/net | grep ^lab",
            "agents": "pgrep -u agents,agent-claude,agent-codex,agent-agy,boards",
            "board_units": "systemctl list-units --no-legend 'board-port@*'",
        }.items()
    }
    assert not any(left.values()), left
