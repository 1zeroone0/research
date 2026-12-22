with subtest("a definition is refused unless every field is known and within its limits"):
    for wrong in ({"memry": 4}, {"memory": 0}, {"memory": 64}, {"network": "home"}, {"agents": {"a": {**shell(), "cli": "bash"}}}, {"agents": {"a": {**shell(), "model": "x;id"}}}, {"agents": {"a": {**shell(), "cli": "claude"}}}, {"agents": {"../a": shell()}}, {"agents": {"a": {"cli": "shell"}}}, {"conversation": True}, {"work": {"../x": "y"}}, {"work": {"a/b": "y"}},
                  {"work": {"x": 1}}, {"agents": {"a": shell("")}}, {"inherits": {"snapshot": "../r0001", "folder": "."}}, {"inherits": {"snapshot": "r0001-1", "folder": "."}}, {"inherits": {"computer": "0" * 16, "folder": "."}}, {"inherits": {"computer": "0" * 16, "folder": "../.."}}):
        box.fail(f"echo {shlex.quote(json.dumps({**plain, **wrong}))} | lab create")
    assert lab("status") == "[]" and box.succeed("ls /srv/lab/runs") == ""
first = dict(work={"history": {"n": "past\n"}}, agents={"a": {"cli": "claude", "model": "test-model", "effort": "high", "requests": ["say hello"]}}); a = create(**first); assert a == "r0001", a
assert a == create(**first), "the same definition is the same computer"
assert disk(a, "stat -c %u history/n").strip() == "4000"
lab("start", a)
with subtest("work happens, through the one tool"):
    assert inside(a, "curl -s -m 5 http://203.0.113.10", True) == "WEB"
    inside(a, "echo base > f; id; touch /tmp/x; python3 -c 'import numpy; print(numpy.__version__)'", True)
    assert inside(a, "exit 3", False) == "[exit 3]"
    assert "bytes left out" in inside(a, "seq 100000", True)
    assert inside(a, "wc -l < $(ls -t /tmp/output/* | sed -n 2p)", True) == "100000"
with subtest("a timeout kills everything the command started; a background server outlives its command"):
    assert "killed after 2 s" in inside(a, "sleep 777 & sleep 778", False, t=2)
    inside(a, "pgrep -x sleep", False)
    inside(a, "python3 -m http.server 8000 --bind 0.0.0.0 >/dev/null 2>&1 &", True); box.sleep(1)
    inside(a, "curl -s -m 3 http://127.0.0.1:8000 >/dev/null", True)
with subtest("the limits are real, and a program is told the truth about them"):
    seen = [int(x) for x in inside(a, "echo $(nproc) $(grep -c ^processor /proc/cpuinfo) $(free -m | awk 'NR==2{print $2}') $(df -m /work | awk 'NR==2{print $2}')", True).split()]
    assert seen[:2] == [2, 2] and 1900 < seen[2] <= 2048 and 900 < seen[3] <= 1024, seen
    assert "MemoryError" in inside(a, "python3 -c 'bytearray(3 << 30)' 2>&1 | tail -n 1")   # refused, as on any 2 GB machine
    fill = "x = []\nwhile True: x.append(bytearray(10 ** 8))"
    assert "[exit 137]" in inside(a, f"python3 -c {shlex.quote(fill)}", False); inside(a, "true", True)
    inside(a, "for i in $(seq 200); do python3 -c 'x = bytearray(2 * 10 ** 7); import time; time.sleep(4)' & done; wait", t=60); inside(a, "true", True)   # many small ones
    assert "No space left" in inside(a, "head -c 1500M /dev/urandom > big", False); n = len(log(a)); inside(a, "echo more > more"); assert len(log(a)) == n + 2, "a full disk stopped the log"
    inside(a, "rm big && echo y > small && cat small", True)
b, c = create(sample=2), create(sample=3); assert (b, c) == ("r0002", "r0003"); lab("start", b); lab("start", c)
inside(a, "echo mine > f", True); inside(b, "cat f", False); inside(b, "pgrep -f http.server", False)
with subtest("home network, host and other computers are out of reach"):
    inside(a, reach("203.0.113.10", 80), True); inside(b, reach("10.231.0.10", 8000), False)
    inside(b, "python3 -m http.server 8000 >/dev/null 2>&1 & sleep 1; " + reach("10.231.0.10", 8000), True)
    box.succeed(reach("192.168.1.2", 80)); home.succeed(reach("192.168.1.1", 22)); web.succeed(reach("203.0.113.1", 22))
    ends = ["192.168.1.2/80", "192.168.1.1/22", "203.0.113.1/22", "10.231.0.5/22", "10.231.0.10/8000", "169.254.186.61/80", "100.100.100.100/80", "203.0.113.10/80"]
    got = inside(a, f"for e in {' '.join(ends)}; do (timeout 3 bash -c \"</dev/tcp/$e\" 2>/dev/null && echo reached $e) & done; wait", True)
    assert got == "reached 203.0.113.10/80", got
    inside(a, "test ! -s /proc/net/if_inet6", True); inside(a, "echo 0 > /proc/sys/net/ipv6/conf/all/disable_ipv6", False)
    assert "packets 0" not in box.succeed("nft list counter inet lab blocked")
with subtest("no authority over the host"):
    for cmd in ["ls /srv/lab", "ls /run/lab", "touch /nix/store/x", "mount -t tmpfs none /tmp", "unshare -n true", "dmesg", "mknod /tmp/d b 8 0", "cat /proc/1/environ", "kill -0 1", "pkill -f lab-core", "echo x > /tmp/output/1.txt", "rm -rf /tmp/output", "echo x > /proc/2/oom_score_adj", "touch /etc/x", "touch /usr/local/x", "ls /var/lib/agents", "ls /home/engineer", "ls /srv/lab/trace", "touch /conversations/x"]: inside(a, cmd, False)
    st = inside(a, "cat /proc/self/status", True); assert "CapEff:\t0000000000000000" in st and "CapPrm:\t0000000000000000" in st and "Uid:\t4000" in st and "NoNewPrivs:\t1" in st
    assert inside(a, "uname -v", True) and inside(a, "cat /proc/sys/kernel/random/boot_id", True) != box.succeed("cat /proc/sys/kernel/random/boot_id").strip(), "it shares this machine's kernel"
    port = lambda n: f"python3 -c \"import socket; s = socket.socket(socket.AF_VSOCK); s.settimeout(2); s.connect((2, {n})); s.sendall(b'FORGED\\n')\" 2>/dev/null"
    inside(a, port(3)); inside(a, port(1), False); inside(a, port(4), False)   # the trace line takes no second caller, and there are no other lines
    pid = box.succeed(f"systemctl show -P MainPID computer@{a}").strip(); own = f"/proc/{pid}/root"
    assert box.succeed(f"stat -c %U /proc/{pid}").strip() == "computers" and box.succeed(f"ls {own}/srv/lab/runs {own}/run/lab").split() == [f"{own}/run/lab:", a, f"{own}/srv/lab/runs:", a], "the program behind it can reach other computers"
    box.fail("runuser -u engineer -- cat /srv/lab/jobs/r0001/x"); box.fail("runuser -u engineer -- sudo -n id"); box.fail(f"{mac} stop '../../etc'"); box.fail(f"{mac} discard .."); box.fail(f"{mac} job-get r0001 ../../../etc/shadow"); box.fail(f"lab ask {a} a '1;id'"); box.fail(f"lab ask {a} '../a' 1")
    for verb in ("status", "plans", "machine", "changes", "job-list"): box.succeed(f"{mac} {verb}")
    for verb in ("login claude", f"start {a}", f"ask {a} a 1", "create </dev/null", "status x"): assert "password" in box.fail(f"{mac} {verb} 2>&1"), verb
with subtest("a computer that dies midway: the outcome is unknown, the command is not repeated, and what was answered is kept"):
    talk = lambda *c: box.succeed(f"(T=60 runuser -u agents -- python3 /etc/call.py {b} {' '.join(map(shlex.quote, c))} > /tmp/b.out 2>&1 || true; echo done > /tmp/b.rc) >/dev/null 2>&1 &")
    answered = lambda text: box.wait_until_succeeds(f"grep -qF {shlex.quote(json.dumps(text)[1:-1])} /srv/lab/runs/{b}/trace/t.jsonl", timeout=30)
    talk("echo once >> count; sleep 30", "sleep 1; echo it says $(cat count)"); answered("it says once"); box.succeed(f"systemctl kill -s KILL computer@{b}")
    box.wait_until_succeeds("test -s /tmp/b.rc"); print(box.succeed("cat /tmp/b.out")); assert "Outcome unknown" in box.succeed("cat /tmp/b.out")
    lab("stop", b); lab("start", b); assert inside(b, "cat count", True) == "once"; assert [e["event"] for e in log(b)].count("unknown") == 1
with subtest("an agent's CLI that dies midway leaves an open request, and the next one carries on"):
    talk("echo twice >> count; sleep 5", "sleep 1; echo it says $(cat count)"); answered("it says once twice"); box.succeed(f"pkill -KILL -f 'lab-core execute {b}'")
    assert inside(b, "cat count", True) == "once\ntwice"
    ev = log(b); assert len([e for e in ev if e["event"] == "invoke"]) == len({e["key"] for e in ev if e["event"] == "invoke"})
with subtest("Inkling jobs: stored once, answered to the asker only, and no more than the definition allows"):
    ask = "mkdir -p in && echo 'print(1)' > in/s.py && model in out base s.py; cat out/r"
    box.succeed(f"(T=60 runuser -u agents -- python3 /etc/call.py {a} {shlex.quote(ask)} {shlex.quote(ask)} > /tmp/a.out 2>&1 || true; echo done > /tmp/a.rc) >/dev/null 2>&1 &")
    box.wait_until_succeeds("lab job-list | grep -q r0001"); box.sleep(1); jobs = lab("job-list").splitlines(); assert len(jobs) == 1, jobs
    run, job = jobs[0].split()
    head = box.succeed(f"runuser -u engineer -- sudo -n lab job-get {run} {job} | head -1"); assert json.loads(head)["args"] == ["base", "s.py"], head
    box.succeed(f"mkdir /tmp/o; echo ANSWER > /tmp/o/r; tar -C /tmp/o -cf /tmp/o.tar .; (printf '{{\"status\":\"done\",\"exit\":0,\"ms\":9000,\"log\":\"\",\"bytes\":%s}}\\n' $(stat -c %s /tmp/o.tar); cat /tmp/o.tar) | runuser -u engineer -- sudo -n lab job-put {run} {job}")
    box.wait_until_succeeds("test -s /tmp/a.rc"); out = box.succeed("cat /tmp/a.out"); print(out); assert out.count("ANSWER") == 2 and lab("job-list") == ""
    inside(a, ask, True)
    refused = inside(c, "for i in 1 2 3; do mkdir -p in$i; echo $i > in$i/s.py; (timeout 5 model in$i out base s.py; echo \"$i: $?\") & done; wait", True); assert "may send 2 Inkling jobs" in refused, refused
with subtest("an agent's CLI: outside the computer, kept to one, asked each request once"):
    talk = f"/srv/lab/runs/{a}/conversations/a"; trace = f"/srv/lab/runs/{a}/trace"
    box.fail(f"lab ask {a} a 2"); box.fail(f"lab ask {a} b 1"); lab("ask", a, "a", "1"); box.wait_until_succeeds(f"grep -q finished {talk}/1.jsonl", timeout=20); box.wait_until_succeeds(f"test -s {trace}/a-1.exit")
    r1 = json.loads(box.succeed(f"tail -1 {talk}/1.jsonl")); print(r1); seen = state(a)["agents"]["a"]; assert seen["requests"] == ["finished"] and seen["said"] == "I am working" and seen["commands"] == 1, seen
    assert r1["execute"] == "hello from work" and "test-model" in r1["args"] and not r1["leaks"], r1
    box.succeed(f"grep -rq 'native turn' {talk}/native/claude"); box.fail(f"lab ask {a} a 1"); box.fail(f"lab ask {a} a 2")
    assert int(box.succeed(f"{mac} archive {a} | tar --zstd -tf - | grep -cE 'manifest.json|trace/a.jsonl|a/1.jsonl'")) == 3 and box.succeed("ls -A /srv/lab/snapshots") == ""
    ch = box.succeed(f"{mac} changes").split(); assert ch[0] == a and int(ch[1]) > 1000000000 and ch[2] == "on", ch
with subtest("several agents in one computer work at the same time, share its state, and read what the others said"):
    m = create(sample=4, agents={"x": shell("until [ -e y ]; do sleep 0.1; done; echo from x > x"), "y": shell("echo from y > y; until [ -e x ]; do sleep 0.1; done; cat x", "until grep -q 'from x' /conversations/y/1.jsonl; do sleep 0.1; done; cat /conversations/x/1-prompt.txt; ls /conversations; echo forged >> /conversations/x/1.jsonl"),
        "z": {"cli": "claude", "model": "m", "effort": "e", "requests": ["say hello sleep 100"]}, "w": {"cli": "claude", "model": "m", "effort": "e", "requests": ["without the tool"]}})
    lab("start", m); [lab("ask", m, *w) for w in (("x", "1"), ("y", "1"), ("z", "1"), ("w", "1"))]; ok = lambda w: box.wait_until_succeeds(f"grep -qx 0 /srv/lab/runs/{m}/trace/{w}.exit", timeout=20); ok("x-1"); ok("y-1"); lab("ask", m, "y", "2")
    said = lambda w: box.wait_until_succeeds(f"grep -s jsonrpc /srv/lab/runs/{m}/conversations/{w}.jsonl", timeout=20); got = said("y/2"); print(got)
    assert "from x" in said("y/1") and "until [ -e y ]" in got and "w\\nx\\ny\\nz" in got and "Permission denied" in got and state(m)["agents"]["z"]["requests"] == ["running"]
    assert state(m)["agents"]["w"]["requests"] == [69], "an agent whose CLI never had the tool counts as finished"
with subtest("a snapshot of a computer still working: others start from it, and it carries on"):
    inside(m, "(while true; do date +%s%N >> ticks; sleep 0.01; done) & echo before > moment", True); s = box.succeed(f"{mac} snapshot {m}").strip(); assert s == f"{m}-1"
    inside(m, "echo after > moment; n=$(wc -l < ticks); sleep 0.5; [ $(wc -l < ticks) -gt $n ]", True); assert state(m)["agents"]["z"]["requests"] == ["running"]
    fields = dict(inherits={"snapshot": s, "folder": "."}, agents={"x": shell("grep -c 'from x' /conversations/x/before/1-prompt.txt /conversations/y/before/1.jsonl; cat moment; tail -c 20 ticks")}, conversation=True)
    box.fail(f"echo {shlex.quote(json.dumps({**plain, **fields, 'agents': {'x': {'cli': 'codex', 'model': 'm', 'effort': 'e', 'requests': []}}}))} | lab create"); k = create(**fields); lab("start", k)
    assert inside(k, "cat moment x y", True) == "before\nfrom x\nfrom y"; box.wait_until_succeeds(f"lab-core status >/dev/null && lab ask {k} x 1"); box.wait_until_succeeds(f"test -s /srv/lab/runs/{k}/trace/x-1.exit")
    print(got := box.succeed(f"cat /srv/lab/runs/{k}/conversations/x/1.jsonl")); assert "before/1-prompt.txt:1" in got and "before/1.jsonl:1" in got and "u0000" not in got, "what it inherits is not one whole moment"; box.fail(f"test -e /srv/lab/runs/{k}/conversations/x/native/claude/x")
with subtest("an agent ends with its computer, and what the computer used is written down"):
    box.succeed(f"systemctl kill -s KILL computer@{m}"); box.wait_until_fails(f"systemctl is-active agent-{m}-z-1", timeout=20); cut = state(m)["agents"]["z"]["requests"]; assert len(cut) == 1 and (cut == ["unknown"] or isinstance(cut[0], int) and cut[0] > 0), cut
    lab("stop", k); used = state(k)["used"]; print(used); assert used["cpu_seconds"] >= 1 and 100 < used["memory_mb"] < 2560, used; lab("stop", m); assert state(m)["used"]["cpu_seconds"] >= 1
    lab("stop", k); assert state(k)["used"] == used, "stopped twice, counted twice"; lab("start", k); lab("stop", k); assert state(k)["used"]["cpu_seconds"] > used["cpu_seconds"]
with subtest("memory is never promised twice"):
    box.succeed("systemctl set-property --runtime lab.slice MemoryMax=8G"); on = [r for r in (c["run"] for c in json.loads(lab("status")) if c["active"])]; assert sorted(on) == [a, b, c], on
    n = create(sample=5); assert lab("start", n) == "no room" and not state(n)["active"]; lab("stop", c); assert lab("start", n) == "on"; lab("stop", n); lab("start", c); box.succeed("systemctl set-property --runtime lab.slice MemoryMax=40G")
with subtest("the next computer inherits the state, or one folder of it, and the conversations only if that is declared"):
    def parent(r): return json.loads(box.succeed(f"cat /srv/lab/runs/{r}/manifest.json"))["id"]
    inside(a, "mkdir left; echo code > left/measure", True); box.fail(f"echo {shlex.quote(json.dumps({**plain, 'inherits': {'computer': parent(a), 'folder': '.'}}))} | lab create") # still running
    lab("stop", a); p = parent(a); inherits = {"computer": p, "folder": "."}
    d, e = create(inherits=inherits), create(inherits={"computer": p, "folder": "left"}); f = create(inherits=inherits, conversation=True, agents={"a": {**first["agents"]["a"], "requests": ["again"]}}); at = "/srv/lab/runs"
    assert disk(d, "ls") == disk(a, "ls") and disk(e, "ls").split() == ["left"] and disk(e, "cat left/measure") == "code\n"
    assert box.succeed(f"find {at}/{d} -type f | sort").split() == [f"{at}/{d}/manifest.json", f"{at}/{d}/work.img"] and box.succeed(f"ls {at}/{f}/conversations/a").split() == ["before", "native"]
    box.succeed(f"grep -rq 'native turn' {at}/{f}/conversations/a/native/claude"); lab("start", f); lab("ask", f, "a", "1"); box.wait_until_succeeds(f"grep -q finished {at}/{f}/conversations/a/1.jsonl", timeout=20); assert "--continue" in box.succeed(f"tail -1 {at}/{f}/conversations/a/1.jsonl"); lab("stop", f); lab("start", a)
with subtest("the kernel's trace: from the first program, every event, and nothing runs without it"):
    q = create(sample=9); lab("start", q); burst = "for p in 1 2 3 4; do (i=0; while [ $i -lt 2500 ]; do /usr/local/bin/true; i=$((i+1)); done) & done; wait"
    inside(q, "/usr/local/bin/uname -a", True); inside(q, "pkill bpftrace", False); inside(q, burst, True, t=60); lab("stop", q)
    t = box.succeed(f"cat /srv/lab/runs/{q}/trace/kernel.txt").splitlines(); print("\n".join(t[:8]))
    assert t[0].startswith("Attached") and any("exec /usr/local/bin/uname" in l for l in t), "the first programs are missing"
    n = sum(l.endswith(r"exec /usr/local/bin/true\x00") for l in t); assert n == 10000, f"{n} of 10000 recorded"
    lab("stop", a); t = box.succeed(f"cat /srv/lab/runs/{a}/trace/kernel.txt"); assert "tcp 203.0.113.10:80" in t and "tcp 192.168.1.2:80" in t and "FORGED" not in t.splitlines()
    lab("start", q); box.succeed(f"systemctl kill -s KILL trace@{q}"); box.wait_until_fails(f"systemctl is-active computer@{q}", timeout=15); lab("stop", q); lab("start", a)
with subtest("stopping leaves nothing running, and numbers are never reused"):
    print(lab("machine"))
    for r in (a, b, c): lab("stop", r)
    left = {k: box.execute(v)[1].strip() for k, v in {"machines": "pgrep -a cloud-hyper", "programs": "pgrep -ax lab-core", "sockets": "ls /run/lab", "links": "ls /sys/class/net | grep ^lab", "agents": "pgrep -u agents"}.items()}
    assert not any(left.values()), left
    lab("discard", c); last = int(create(sample=3)[1:]); assert last > int(c[1:]) and create(sample=30) == f"r{last + 1:04}"
