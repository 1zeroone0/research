with subtest("a definition is refused unless every field is known and within its limits"):
    for wrong in ({"memry": 4}, {"memory": 0}, {"memory": 64}, {"minutes": 0}, {"minutes": 1441}, {"network": "home"}, {"agents": {"a": {**shell(), "cli": "bash"}}}, {"agents": {"a": {**shell(), "model": "x;id"}}}, {"agents": {"a": {**shell(), "cli": "claude"}}}, {"agents": {"a": {**shell(), "cli": "inkling", "model": "none"}}}, {"agents": {"../a": shell()}}, {"agents": {"a": {"cli": "shell"}}}, {"conversation": True}, {"work": {"../x": "y"}}, {"work": {"a/b": "y"}},
                  {"work": {"x": 1}}, {"agents": {"a": shell("")}}, {"inherits": {"snapshot": "../r0001", "folder": "."}}, {"inherits": {"snapshot": "r0001-1", "folder": "."}}, {"inherits": {"computer": "0" * 16, "folder": "."}}, {"inherits": {"computer": "0" * 16, "folder": "../.."}},
                  {"inherits": {"computer": "0" * 16, "folder": "-rf"}},
                  {"inherits": {"computer": "0" * 16, "folder": ".", "exclude": ["../x"]}}, {"inherits": {"computer": "0" * 16, "folder": ".", "exclude": ["/etc/passwd"]}}, {"inherits": {"computer": "0" * 16, "folder": ".", "exclude": ["*.txt"]}}):
        box.fail(f"echo {shlex.quote(json.dumps({**plain, **wrong}))} | lab create")
    assert lab("status") == "[]" and box.succeed("ls /srv/lab/runs") == ""
first = dict(network="internet", work={"history": {"n": "past\n"}}, agents={"a": {"cli": "claude", "model": "test-model", "effort": "high", "requests": ["say hello"]}}); a = create(**first); assert a == "r0001", a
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
    inside(a, "curl -s -m 3 --retry 10 --retry-delay 1 --retry-connrefused http://127.0.0.1:8000 >/dev/null", True)
with subtest("the limits are real, and a program is told the truth about them"):
    seen = [int(x) for x in inside(a, "echo $(nproc) $(grep -c ^processor /proc/cpuinfo) $(free -m | awk 'NR==2{print $2}') $(df -m /work | awk 'NR==2{print $2}')", True).split()]
    assert seen[:2] == [2, 2] and 1900 < seen[2] <= 2048 and 900 < seen[3] <= 1024, seen
    assert "MemoryError" in inside(a, "python3 -c 'bytearray(3 << 30)' 2>&1 | tail -n 1")   # refused, as on any 2 GB machine
    fill = "x = []\nwhile True: x.append(bytearray(10 ** 8))"
    assert "[exit 137]" in inside(a, f"python3 -c {shlex.quote(fill)}", False); inside(a, "true", True)
    inside(a, "for i in $(seq 200); do python3 -c 'x = bytearray(2 * 10 ** 7); import time; time.sleep(4)' & done; wait", t=60); inside(a, "true", True)   # many small ones
    assert "No space left" in inside(a, "head -c 1500M /dev/urandom > big", False); n = len(log(a)); inside(a, "echo more > more"); assert len(log(a)) == n + 2, "a full disk stopped the log"
    inside(a, "rm big && echo y > small && cat small", True)
b, c = create(sample=2, network="internet"), create(sample=3, network="internet"); assert (b, c) == ("r0002", "r0003"); lab("start", b); lab("start", c)
inside(a, "echo mine > f", True); inside(b, "cat f", False); inside(b, "pgrep -f http.server", False)
with subtest("home network, host and other computers are out of reach"):
    inside(a, reach("203.0.113.10", 80), True); inside(b, reach("10.231.0.10", 8000), False)
    inside(b, "python3 -m http.server 8000 >/dev/null 2>&1 & for i in $(seq 50); do " + reach("10.231.0.10", 8000) + " && exit; sleep 0.2; done; exit 1", True)
    box.succeed(reach("192.168.1.2", 80)); home.succeed(reach("192.168.1.1", 22)); web.succeed(reach("203.0.113.1", 22))
    ends = ["192.168.1.2/80", "192.168.1.1/22", "203.0.113.1/22", "10.231.0.5/22", "10.231.0.10/8000", "169.254.186.61/80", "100.100.100.100/80", "203.0.113.10/80"]
    got = inside(a, f"for e in {' '.join(ends)}; do (timeout 3 bash -c \"</dev/tcp/$e\" 2>/dev/null && echo reached $e) & done; wait", True)
    assert got == "reached 203.0.113.10/80", got
    inside(a, "test ! -s /proc/net/if_inet6", True); inside(a, "echo 0 > /proc/sys/net/ipv6/conf/all/disable_ipv6", False)
    assert "packets 0" not in box.succeed("nft list counter inet lab blocked")
with subtest("default network = none has no NIC, no TAP device, and no internet"):
    off = create(sample=10); lab("start", off)
    links = inside(off, "ip -o link show", True)
    assert "lo:" in links and "eth0" not in links, links
    inside(off, "curl -s -m 3 http://203.0.113.10", False)
    tap = f"lab{int(off[1:])}"
    assert tap not in box.succeed("ls /sys/class/net").split(), tap
    lab("stop", off)
with subtest("no authority over the host"):
    for cmd in ["ls /srv/lab", "ls /run/lab", "touch /nix/store/x", "mount -t tmpfs none /tmp", "unshare -n true", "dmesg", "mknod /tmp/d b 8 0", "cat /proc/1/environ", "kill -0 1", "pkill -f lab-guest", "echo x > /tmp/output/1.txt", "rm -rf /tmp/output", "echo x > /proc/2/oom_score_adj", "touch /etc/x", "touch /usr/local/x", "ls /var/lib/agents", "ls /home/engineer", "ls /srv/lab/trace", "touch /conversations/x"]: inside(a, cmd, False)
    st = inside(a, "cat /proc/self/status", True); assert "CapEff:\t0000000000000000" in st and "CapPrm:\t0000000000000000" in st and "Uid:\t4000" in st and "NoNewPrivs:\t1" in st
    assert inside(a, "uname -v", True) and inside(a, "cat /proc/sys/kernel/random/boot_id", True) != box.succeed("cat /proc/sys/kernel/random/boot_id").strip(), "it shares this machine's kernel"
    port = lambda n: f"python3 -c \"import socket; s = socket.socket(socket.AF_VSOCK); s.settimeout(2); s.connect((2, {n})); s.sendall(b'FORGED\\n')\" 2>/dev/null"
    inside(a, port(3)); inside(a, port(1), False); inside(a, port(4), False)   # the trace line takes no second caller, and there are no other lines
    pid = box.succeed(f"systemctl show -P MainPID computer@{a}").strip(); own = f"/proc/{pid}/root"
    assert box.succeed(f"stat -c %U /proc/{pid}").strip() == "computers" and box.succeed(f"ls {own}/srv/lab/runs {own}/run/lab").split() == [f"{own}/run/lab:", a, f"{own}/srv/lab/runs:", a], "the program behind it can reach other computers"
    box.fail("runuser -u engineer -- cat /srv/lab/jobs/r0001/x"); box.fail("runuser -u engineer -- sudo -n id"); box.fail(f"{mac} stop '../../etc'"); box.fail(f"{mac} discard .."); box.fail(f"{mac} job-get r0001 ../../../etc/shadow"); box.fail(f"lab ask {a} a '1;id'"); box.fail(f"lab ask {a} '../a' 1")
    for verb in ("status", "plans", "machine", "changes", "job-list"): box.succeed(f"{mac} {verb}")
    e1, e2 = int(box.succeed(f"{mac} job-fence mac").strip()), int(box.succeed(f"{mac} job-fence mac").strip())
    assert 1 <= e1 < e2, (e1, e2)
    cid = box.succeed(f"echo {shlex.quote(json.dumps(plain))} | {mac} id").strip()
    assert len(cid) == 16 and all(ch in "0123456789abcdef" for ch in cid), cid
    for verb in ("login claude", f"start {a}", f"ask {a} a 1", "create </dev/null", "status x"): assert "password" in box.fail(f"{mac} {verb} 2>&1"), verb
with subtest("Inkling jobs: stored once, fenced by worker epoch, no-replace, answered to the asker only, and bounded by limit"):
    ask = "mkdir -p in && echo 'print(1)' > in/s.py && model in out base s.py; cat out/r"
    box.succeed(f"(T=60 runuser -u agents -- python3 /etc/call.py {a} {shlex.quote(ask)} {shlex.quote(ask)} > /tmp/a.out 2>&1 || true; echo done > /tmp/a.rc) >/dev/null 2>&1 &")
    box.wait_until_succeeds("lab job-list | grep -q r0001"); box.sleep(1); jobs = lab("job-list").splitlines(); assert len(jobs) == 1, jobs
    run, job = jobs[0].split()
    head = box.succeed(f"runuser -u engineer -- sudo -n lab job-get {run} {job} | head -1"); assert json.loads(head)["args"] == ["base", "s.py"], head
    box.succeed("mkdir -p /tmp/o && echo ANSWER > /tmp/o/r && tar -C /tmp/o -cf /tmp/o.tar .")
    # Unstamped, unfenced, stale-epoch, future-epoch, trailing-bytes, and truncated job-put replies MUST all be rejected!
    box.fail(f"(printf '{{\"status\":\"done\",\"exit\":0,\"ms\":9000,\"log\":\"\",\"bytes\":%s}}\\n' $(stat -c %s /tmp/o.tar); cat /tmp/o.tar) | {mac} job-put {run} {job}")
    box.fail(f"(printf '{{\"status\":\"done\",\"exit\":0,\"ms\":9000,\"log\":\"\",\"worker_id\":\"unfenced\",\"worker_epoch\":1,\"bytes\":%s}}\\n' $(stat -c %s /tmp/o.tar); cat /tmp/o.tar) | {mac} job-put {run} {job}")
    box.fail(f"(printf '{{\"status\":\"done\",\"exit\":0,\"ms\":9000,\"log\":\"\",\"worker_id\":\"mac\",\"worker_epoch\":{e1},\"bytes\":%s}}\\n' $(stat -c %s /tmp/o.tar); cat /tmp/o.tar) | {mac} job-put {run} {job}")
    box.fail(f"(printf '{{\"status\":\"done\",\"exit\":0,\"ms\":9000,\"log\":\"\",\"worker_id\":\"mac\",\"worker_epoch\":{e2 + 1},\"bytes\":%s}}\\n' $(stat -c %s /tmp/o.tar); cat /tmp/o.tar) | {mac} job-put {run} {job}")
    box.fail(f"(printf '{{\"status\":\"done\",\"exit\":0,\"ms\":9000,\"log\":\"\",\"worker_id\":\"mac\",\"worker_epoch\":{e2},\"bytes\":%s}}\\n' $(stat -c %s /tmp/o.tar); cat /tmp/o.tar; printf 'TRAILING') | {mac} job-put {run} {job}")
    box.fail(f"(printf '{{\"status\":\"done\",\"exit\":0,\"ms\":9000,\"log\":\"\",\"worker_id\":\"mac\",\"worker_epoch\":{e2},\"bytes\":9999}}\\nshort') | {mac} job-put {run} {job}")
    # Stamped reply at exact current epoch succeeds!
    box.succeed(f"(printf '{{\"status\":\"done\",\"exit\":0,\"ms\":9000,\"log\":\"\",\"worker_id\":\"mac\",\"worker_epoch\":{e2},\"bytes\":%s}}\\n' $(stat -c %s /tmp/o.tar); cat /tmp/o.tar) | {mac} job-put {run} {job}")
    # Duplicate job-put on an already-committed reply MUST be rejected (no-replace)!
    e3 = int(box.succeed(f"{mac} job-fence mac").strip())
    box.fail(f"(printf '{{\"status\":\"done\",\"exit\":0,\"ms\":9000,\"log\":\"\",\"worker_id\":\"mac\",\"worker_epoch\":{e3},\"bytes\":%s}}\\n' $(stat -c %s /tmp/o.tar); cat /tmp/o.tar) | {mac} job-put {run} {job}")
    box.wait_until_succeeds("test -s /tmp/a.rc"); out = box.succeed("cat /tmp/a.out"); print(out); assert out.count("ANSWER") == 2 and lab("job-list") == ""
    inside(a, ask, True)
    refused = inside(c, "for i in 1 2 3; do mkdir -p in$i; echo $i > in$i/s.py; (timeout 5 model in$i out base s.py; echo \"$i: $?\") & done; wait", True); assert "may send 2 Inkling jobs" in refused, refused
with subtest("memory is never promised twice"):
    box.succeed("systemctl set-property --runtime lab.slice MemoryMax=8G"); on = [r for r in (c["run"] for c in json.loads(lab("status")) if c["active"])]; assert sorted(on) == [a, b, c], on
    n = create(sample=5); assert lab("start", n) == "no room" and not state(n)["active"]; lab("stop", c); assert lab("start", n) == "on"; lab("stop", n); lab("start", c); box.succeed("systemctl set-property --runtime lab.slice MemoryMax=36G")
with subtest("stopping leaves nothing running, and numbers are never reused"):
    print(lab("machine"))
    for r in (a, b, c): lab("stop", r)
    left = {k: box.execute(v)[1].strip() for k, v in {"machines": "pgrep -a cloud-hyper", "programs": "pgrep -ax lab-host", "sockets": "ls /run/lab", "links": "ls /sys/class/net | grep ^lab", "agents": "pgrep -u agents,agent-claude,agent-codex,agent-agy"}.items()}
    assert not any(left.values()), left
    lab("discard", c); last = int(create(sample=3, network="internet")[1:]); assert last > int(c[1:]) and create(sample=30) == f"r{last + 1:04}"
