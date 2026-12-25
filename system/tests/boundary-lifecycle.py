first = dict(network="internet", work={"history": {"n": "past\n"}}, agents={"a": {"cli": "claude", "model": "test-model", "effort": "high", "requests": ["say hello"]}}); a = create(**first); assert a == "r0001", a
lab("start", a)
# Keep sibling r0002 active during `lab ask r0001 a 1` so fake-claude.py actively probes /srv/lab/runs/r0002 and /run/lab/r0002.
peer = create(sample=2); assert peer == "r0002", peer; lab("start", peer)
# Submit one Inkling job on `a` so `/srv/lab/runs/r0001/trace/t` and `/srv/lab/jobs/r0001/{job}.request` exist for agent isolation and `archive` checks.
e1 = int(box.succeed(f"{mac} job-fence mac").strip())
ask = "mkdir -p in && echo 'print(1)' > in/s.py && model in out base s.py; cat out/r"
box.succeed(f"(T=60 runuser -u agents -- python3 /etc/call.py {a} {shlex.quote(ask)} > /tmp/a.out 2>&1 || true; echo done > /tmp/a.rc) >/dev/null 2>&1 &")
box.wait_until_succeeds("lab job-list | grep -q r0001")
run, job = lab("job-list").splitlines()[0].split()
box.succeed("mkdir -p /tmp/o && echo ANSWER > /tmp/o/r && tar -C /tmp/o -cf /tmp/o.tar .")
box.succeed(f"(printf '{{\"status\":\"done\",\"exit\":0,\"ms\":9000,\"log\":\"\",\"worker_id\":\"mac\",\"worker_epoch\":{e1},\"bytes\":%s}}\\n' $(stat -c %s /tmp/o.tar); cat /tmp/o.tar) | {mac} job-put {run} {job}")
box.wait_until_succeeds("test -s /tmp/a.rc"); assert "ANSWER" in box.succeed("cat /tmp/a.out")
with subtest("an agent's CLI: outside the computer, symlink-safe, isolated trace/{agent}, asked each request once"):
    talk = f"/srv/lab/runs/{a}/conversations/a"; trace = f"/srv/lab/runs/{a}/trace/a"
    # Symlink rejection on {n}.jsonl and native/claude BEFORE marking request 1 as asked.
    box.succeed(f"mkdir -p {talk} && ln -s /etc/passwd {talk}/1.jsonl")
    box.fail(f"lab ask {a} a 1")
    box.succeed(f"rm -f {talk}/1.jsonl && mkdir -p {talk}/native && ln -s /etc {talk}/native/claude")
    box.fail(f"lab ask {a} a 1")
    box.succeed(f"rm -f {talk}/native/claude")
    box.fail(f"lab ask {a} a 2"); box.fail(f"lab ask {a} b 1"); lab("ask", a, "a", "1"); box.wait_until_succeeds(f"grep -q finished {talk}/1.jsonl", timeout=20); box.wait_until_succeeds(f"test -s {trace}/a-1.exit")
    r1 = json.loads(box.succeed(f"tail -1 {talk}/1.jsonl")); print(r1); seen = state(a)["agents"]["a"]; assert seen["requests"] == ["finished"] and seen["said"] == "I am working" and seen["commands"] == 1, seen
    assert r1["execute"] == "hello from work" and "test-model" in r1["args"] and not r1["leaks"], r1
    assert box.succeed(f"stat -c '%a %U' {trace}").strip() == "700 agent-claude"
    for u in ("agent-claude", "agent-codex", "agent-agy"):
        assert box.succeed(f"stat -c '%a %U' /var/lib/{u}").strip() == f"700 {u}"
    box.fail("runuser -u agent-claude -- ls /var/lib/agent-codex")
    box.fail("runuser -u agent-claude -- ls /var/lib/agent-agy")
    box.succeed(f"grep -rq 'native turn' {talk}/native/claude"); box.fail(f"lab ask {a} a 1"); box.fail(f"lab ask {a} a 2")
    archive_list = box.succeed(f"{mac} archive {a} | tar --zstd -tf -").splitlines()
    assert all(p in archive_list for p in ("./manifest.json", "./trace/a/a.jsonl", "./conversations/a/1.jsonl", f"./jobs/{job}.request")) and box.succeed("ls -A /srv/lab/snapshots") == "", archive_list
    ch = box.succeed(f"{mac} changes").split(); assert ch[0] == a and int(ch[1]) > 1000000000 and ch[2] == "on", ch
lab("stop", peer)
with subtest("several agents in one computer work at the same time, share its state, and read what the others said"):
    m = create(sample=4, agents={"x": shell("until [ -e y ]; do sleep 0.1; done; echo from x > x"), "y": shell("echo from y > y; until [ -e x ]; do sleep 0.1; done; cat x", "until grep -q 'from x' /conversations/y/1.jsonl; do sleep 0.1; done; cat /conversations/x/1-prompt.txt; ls /conversations; echo forged >> /conversations/x/1.jsonl"),
        "z": {"cli": "claude", "model": "m", "effort": "e", "requests": ["say hello sleep 100"]}, "w": {"cli": "claude", "model": "m", "effort": "e", "requests": ["without the tool"]}})
    lab("start", m); [lab("ask", m, *w) for w in (("x", "1"), ("y", "1"), ("z", "1"), ("w", "1"))]; ok = lambda ag, n: box.wait_until_succeeds(f"grep -qx 0 /srv/lab/runs/{m}/trace/{ag}/{ag}-{n}.exit", timeout=20); ok("x", 1); ok("y", 1); lab("ask", m, "y", "2")
    said = lambda w: box.wait_until_succeeds(f"grep -s jsonrpc /srv/lab/runs/{m}/conversations/{w}.jsonl", timeout=20); got = said("y/2"); print(got)
    assert "from x" in said("y/1") and "until [ -e y ]" in got and "w\\nx\\ny\\nz" in got and "Permission denied" in got and state(m)["agents"]["z"]["requests"] == ["running"]
    assert state(m)["agents"]["w"]["requests"] == [69], "an agent whose CLI never had the tool counts as finished"
with subtest("a snapshot of a computer still working: others start from it, and it carries on"):
    inside(m, "(while true; do date +%s%N >> ticks; sleep 0.01; done) & echo before > moment", True); s = box.succeed(f"{mac} snapshot {m}").strip(); assert s == f"{m}-1"
    inside(m, "echo after > moment; n=$(wc -l < ticks); sleep 0.5; [ $(wc -l < ticks) -gt $n ]", True); assert state(m)["agents"]["z"]["requests"] == ["running"]
    fields = dict(inherits={"snapshot": s, "folder": "."}, agents={"x": shell("grep -c 'from x' /conversations/x/before/1-prompt.txt /conversations/y/before/1.jsonl; cat moment; tail -c 20 ticks")}, conversation=True)
    k = create(**fields); lab("start", k)
    assert inside(k, "cat moment x y", True) == "before\nfrom x\nfrom y"; box.wait_until_succeeds(f"lab-host status >/dev/null && lab ask {k} x 1"); box.wait_until_succeeds(f"test -s /srv/lab/runs/{k}/trace/x/x-1.exit")
    print(got := box.succeed(f"cat /srv/lab/runs/{k}/conversations/x/1.jsonl")); assert "before/1-prompt.txt:1" in got and "before/1.jsonl:1" in got and "u0000" not in got, "what it inherits is not one whole moment"; box.fail(f"test -e /srv/lab/runs/{k}/conversations/x/native/claude/x")
with subtest("an agent ends with its computer, and what the computer used is written down"):
    box.succeed(f"systemctl kill -s KILL computer@{m}"); box.wait_until_succeeds(f"case $(systemctl show -P ActiveState agent-{m}-z-1) in inactive|failed) true;; *) false;; esac", timeout=20); cut = state(m)["agents"]["z"]["requests"]; assert len(cut) == 1 and (cut == ["unknown"] or isinstance(cut[0], int) and cut[0] > 0), cut
    lab("stop", k); used = state(k)["used"]; print(used); assert used["cpu_seconds"] > 0.1 and 100 < used["memory_mb"] < 2560, used; lab("stop", m); assert state(m)["used"]["cpu_seconds"] > 0.1
    lab("stop", k); assert state(k)["used"] == used, "stopped twice, counted twice"; lab("start", k); lab("stop", k); assert state(k)["used"]["cpu_seconds"] > used["cpu_seconds"]
with subtest("the next computer inherits the state, or one folder of it, and the conversations only if that is declared"):
    def parent(r): return json.loads(box.succeed(f"cat /srv/lab/runs/{r}/manifest.json"))["id"]
    sentinel = "SECRET_SENTINEL_9f3c2a1b_STRICT_FRESH_TEST_ONLY"
    inside(a, f"mkdir -p left/left left/sub/left; echo code > left/measure; echo keep-nested > left/sub/left/measure; printf '%s\\n' {sentinel} > left/left/secret.txt; printf '%s\\n' {sentinel} > secret.txt; printf '%s\\n' {sentinel} > replace_me.txt; echo kept-ok > keep.txt", True)
    box.fail(f"echo {shlex.quote(json.dumps({**plain, 'inherits': {'computer': parent(a), 'folder': '.'}}))} | lab create") # still running
    lab("stop", a); p = parent(a); inherits = {"computer": p, "folder": "."}
    d, e = create(inherits=inherits), create(inherits={"computer": p, "folder": "left"}); f = create(inherits=inherits, conversation=True, agents={"a": {**first["agents"]["a"], "requests": ["again"]}}); at = "/srv/lab/runs"
    ex = create(inherits={"computer": p, "folder": ".", "exclude": ["secret.txt", "replace_me.txt", "left/left/secret.txt"]}, work={"replace_me.txt": "clean-replacement\n"})
    ex_sub = create(inherits={"computer": p, "folder": "left", "exclude": ["left/secret.txt"]})
    assert disk(d, "ls") == disk(a, "ls") and disk(e, "ls").split() == ["left"] and disk(e, "cat left/measure") == "code\n"
    assert disk(ex, "cat keep.txt").strip() == "kept-ok" and disk(ex, "test ! -e secret.txt && cat replace_me.txt") == "clean-replacement\n"
    assert disk(ex_sub, "cat left/measure") == "code\n" and disk(ex_sub, "cat left/sub/left/measure") == "keep-nested\n" and disk(ex_sub, "test ! -e left/left/secret.txt") == ""
    box.succeed(f"grep -aFq {sentinel} {at}/{a}/work.img")
    box.fail(f"grep -aFq {sentinel} {at}/{ex}/work.img")
    box.fail(f"grep -aFq {sentinel} {at}/{ex_sub}/work.img")
    assert box.succeed(f"find {at}/{d} -type f | sort").split() == [f"{at}/{d}/manifest.json", f"{at}/{d}/work.img"] and box.succeed(f"ls {at}/{f}/conversations/a").split() == ["before", "native"]
    box.succeed(f"grep -rq 'native turn' {at}/{f}/conversations/a/native/claude"); lab("start", f); lab("ask", f, "a", "1"); box.wait_until_succeeds(f"grep -q finished {at}/{f}/conversations/a/1.jsonl", timeout=20); assert "--continue" in box.succeed(f"tail -1 {at}/{f}/conversations/a/1.jsonl"); lab("stop", f)
with subtest("cross-agent and cross-CLI forks with conversation = true share before/ read-only without continuing"):
    # Parent `a` had agent `a` (claude). Fork to a new agent `b` (claude) + `s` (shell): succeeds, reads before/ read-only, no --continue.
    g = create(inherits=inherits, conversation=True, agents={
        "b": {"cli": "claude", "model": "test-model", "effort": "high", "requests": ["say hello"]},
        "s": shell("grep -q 'say hello' /conversations/a/before/1-prompt.txt && grep -q 'I am working' /conversations/a/before/1.jsonl && echo READ_OK; echo forged >> /conversations/a/before/1.jsonl"),
    })
    assert box.succeed(f"ls {at}/{g}/conversations/a").split() == ["before"]
    box.fail(f"test -e {at}/{g}/conversations/a/before/native")
    box.fail(f"test -e {at}/{g}/conversations/b")
    lab("start", g); lab("ask", g, "b", "1"); lab("ask", g, "s", "1")
    box.wait_until_succeeds(f"grep -q finished {at}/{g}/conversations/b/1.jsonl", timeout=20)
    box.wait_until_succeeds(f"test -s {at}/{g}/trace/s/s-1.exit", timeout=20)
    b1 = json.loads(box.succeed(f"tail -1 {at}/{g}/conversations/b/1.jsonl"))
    assert "--continue" not in b1["args"] and not b1["leaks"], b1
    s1 = box.succeed(f"cat {at}/{g}/conversations/s/1.jsonl")
    assert "READ_OK" in s1 and "Permission denied" in s1, s1
    lab("stop", g)
    # Same-name different-CLI fork: parent `a` (claude) -> child `a` (shell) succeeds, keeps before/ readable, drops incompatible native/.
    h = create(inherits=inherits, conversation=True, agents={"a": shell("grep -q 'I am working' /conversations/a/before/1.jsonl && echo DIFF_CLI_OK; echo forged >> /conversations/a/before/1.jsonl")})
    assert box.succeed(f"ls {at}/{h}/conversations/a").split() == ["before"]
    box.fail(f"test -e {at}/{h}/conversations/a/before/native")
    lab("start", h); lab("ask", h, "a", "1")
    box.wait_until_succeeds(f"test -s {at}/{h}/trace/a/a-1.exit", timeout=20)
    h1 = box.succeed(f"cat {at}/{h}/conversations/a/1.jsonl")
    assert "DIFF_CLI_OK" in h1 and "Permission denied" in h1, h1
    lab("stop", h)
with subtest("stopping all lifecycle computers leaves nothing running"):
    left = {k: box.execute(v)[1].strip() for k, v in {"machines": "pgrep -a cloud-hyper", "programs": "pgrep -ax lab-host", "sockets": "ls /run/lab", "links": "ls /sys/class/net | grep ^lab", "agents": "pgrep -u agents,agent-claude,agent-codex,agent-agy"}.items()}
    assert not any(left.values()), left
