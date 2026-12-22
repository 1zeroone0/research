import json, shlex
start_all(); box.wait_for_unit("multi-user.target"); home.wait_for_open_port(80); web.wait_for_open_port(80)
box.succeed("mkfs.btrfs -q /dev/vdb && mount /dev/vdb /srv/lab && mkdir -p /srv/lab/{runs,snapshots,jobs}")
def lab(*a): return box.succeed("lab " + " ".join(a)).strip()
def call(r, *cmds, t=20): return box.execute(f"T={t} timeout {t + 40} runuser -u agents -- python3 /etc/call.py {r} {' '.join(map(shlex.quote, cmds))} 2>&1")
def inside(r, cmd, ok=None, t=20):
    rc, out = call(r, cmd, t=t); out = out.strip(); print(f"[{r}] {cmd} -> {rc} {out[:300]}")
    assert "could not be used" not in out and "Traceback" not in out, out + box.execute(f"journalctl -u sandbox@{r} -n 30 --no-pager")[1]
    if ok is not None: assert (rc == 0) == ok, f"{cmd}: expected ok={ok}, got {rc}: {out}"
    return out
def log(r): return [json.loads(l) for l in box.succeed(f"cat /srv/lab/runs/{r}/trace/execute.jsonl").splitlines()]
reach = lambda ip, port: f"timeout 3 bash -c '</dev/tcp/{ip}/{port}' 2>/dev/null"

a = lab("new"); assert a == "r0001", a
box.succeed(f"echo '{{\"turn\":1}}' > /srv/lab/runs/{a}/conversations/c.jsonl; chown agents /srv/lab/runs/{a}/conversations/c.jsonl")
box.succeed(f"mkdir -p /tmp/h/history; echo past > /tmp/h/history/n; ln -s /etc /tmp/h/link; tar -C /tmp/h -cf - . | runuser -u engineer -- sudo -n lab load {a}; test $(stat -c %u /srv/lab/runs/{a}/files/work/history/n) = 4000")
lab("start", a)
with subtest("work happens, through the one tool"):
    assert inside(a, "curl -s -m 5 http://203.0.113.10", True) == "WEB"
    inside(a, "echo base > f; id; touch /tmp/x; python3 -c 'import numpy; print(numpy.__version__)'", True)
    assert inside(a, "exit 3", False).endswith("[exit 3]")
    assert "bytes left out" in inside(a, "seq 100000", True)
    assert inside(a, "wc -l < $(ls -t /tmp/output/* | sed -n 2p)", True) == "100000"
with subtest("a timeout kills everything the command started; a background server outlives its command"):
    assert "killed after 2 s" in inside(a, "sleep 777 & sleep 778", False, t=2)
    inside(a, "pgrep -x sleep", False)
    inside(a, "python3 -m http.server 8000 --bind 0.0.0.0 >/dev/null 2>&1 &", True); box.sleep(1)
    inside(a, "curl -s -m 3 http://127.0.0.1:8000 >/dev/null", True)
b = lab("fork", a); c = lab("fork", a + "-1", "files"); assert (b, c) == ("r0002", "r0003")
lab("start", b); lab("start", c)
with subtest("a fork shares the past, not the future, and says what it inherited"):
    inside(a, "echo mine > f", True); assert inside(b, "cat f", True) == "base"
    box.succeed(f"echo '{{\"turn\":2}}' >> /srv/lab/runs/{a}/conversations/c.jsonl")
    assert inside(b, "wc -l < /conversations/c.jsonl", True) == "1"; assert inside(c, "ls /conversations", True) == "[no output]"
    assert "inherits=files\n" in box.succeed(f"cat /srv/lab/runs/{c}/manifest") and len(log(b)) == 4
    inside(a, "echo x >> /conversations/c.jsonl", False); inside(b, "pgrep -f http.server", False)
with subtest("home network, host and other sandboxes are out of reach"):
    inside(a, reach("203.0.113.10", 80), True); inside(b, reach("10.231.0.10", 8000), False)
    inside(b, "python3 -m http.server 8000 >/dev/null 2>&1 & sleep 1; " + reach("10.231.0.10", 8000), True)
    box.succeed(reach("192.168.1.2", 80)); home.succeed(reach("192.168.1.1", 22)); web.succeed(reach("203.0.113.1", 22))
    ends = ["192.168.1.2/80", "192.168.1.1/22", "203.0.113.1/22", "10.231.0.5/22", "10.231.0.10/8000", "169.254.186.61/80", "100.100.100.100/80", "203.0.113.10/80"]
    got = inside(a, f"for e in {' '.join(ends)}; do (timeout 3 bash -c \"</dev/tcp/$e\" 2>/dev/null && echo reached $e) & done; wait", True)
    assert got == "reached 203.0.113.10/80", got
    assert inside(a, "cat /proc/net/if_inet6", True) == "[no output]"; inside(a, "echo 0 > /proc/sys/net/ipv6/conf/all/disable_ipv6", False)
    assert "packets 0" not in box.succeed("nft list counter inet lab blocked")
with subtest("no authority over the host"):
    for cmd in ["ls /srv/lab", "ls /run/lab", "touch /nix/store/x", "mount -t tmpfs none /tmp", "unshare -n true", "dmesg", "mknod /tmp/d b 8 0", "cat /proc/1/environ", "kill -0 1", "pkill -f lab-core", "echo x > /tmp/output/1.txt", "rm -rf /tmp/output", "echo x > /proc/2/oom_score_adj", "touch /etc/x", "touch /usr/local/x", "ls /var/lib/agents", "ls /home/engineer"]: inside(a, cmd, False)
    st = inside(a, "cat /proc/self/status", True); assert "CapEff:\t0000000000000000" in st and "CapPrm:\t0000000000000000" in st and "CapBnd:\t00000000000000e0" in st and "Uid:\t4000" in st and "NoNewPrivs:\t1" in st
    print("KNOWN nested user namespace:", inside(a, "unshare -Ur id -u"))
    box.fail("runuser -u engineer -- cat /srv/lab/jobs/r0001/x"); box.fail("runuser -u engineer -- sudo -n id"); box.succeed("runuser -u engineer -- sudo -n lab ps")
    box.fail("runuser -u engineer -- sudo -n lab start '../../etc'"); box.fail("runuser -u engineer -- sudo -n lab job-get r0001 ../../../etc/shadow")
with subtest("a sandbox that dies midway: the outcome is unknown and the command is not repeated"):
    box.succeed(f"(T=60 runuser -u agents -- python3 /etc/call.py {b} 'echo once >> count; sleep 30' > /tmp/b.out 2>&1 || true; echo done > /tmp/b.rc) >/dev/null 2>&1 &")
    box.wait_until_succeeds(f"test -s /srv/lab/runs/{b}/files/work/count"); box.succeed(f"systemctl kill -s KILL sandbox@{b}")
    box.wait_until_succeeds("test -s /tmp/b.rc"); print(box.succeed("cat /tmp/b.out")); assert "Outcome unknown" in box.succeed("cat /tmp/b.out")
    lab("stop", b); lab("start", b); assert inside(b, "cat count", True) == "once"; assert [e["event"] for e in log(b)].count("unknown") == 1
with subtest("an agent's CLI that dies midway leaves an open request, and the next one carries on"):
    box.succeed(f"(T=60 runuser -u agents -- python3 /etc/call.py {b} 'echo twice >> count; sleep 5' >/dev/null 2>&1 || true) >/dev/null 2>&1 &")
    box.wait_until_succeeds(f"grep -q twice /srv/lab/runs/{b}/files/work/count"); box.succeed(f"pkill -KILL -f 'lab-core execute {b}'")
    assert inside(b, "cat count", True) == "once\ntwice"
    ev = log(b); assert len([e for e in ev if e["event"] == "invoke"]) == len({e["key"] for e in ev if e["event"] == "invoke"})
with subtest("model jobs: stored once, answered to the asker only, not carried by a fork"):
    ask = "mkdir -p in && echo 'print(1)' > in/s.py && model in out base s.py; cat out/r"
    box.succeed(f"(T=60 runuser -u agents -- python3 /etc/call.py {a} {shlex.quote(ask)} {shlex.quote(ask)} > /tmp/a.out 2>&1 || true; echo done > /tmp/a.rc) >/dev/null 2>&1 &")
    box.wait_until_succeeds("lab job-list | grep -q r0001"); box.sleep(1); jobs = lab("job-list").splitlines(); assert len(jobs) == 1, jobs
    d = lab("fork", a); lab("start", d); assert lab("job-list").splitlines() == jobs
    run, job = jobs[0].split()
    head = box.succeed(f"runuser -u engineer -- sudo -n lab job-get {run} {job} | head -1"); assert json.loads(head)["args"] == ["base", "s.py"], head
    box.succeed(f"mkdir /tmp/o; echo ANSWER > /tmp/o/r; tar -C /tmp/o -cf /tmp/o.tar .; (printf '{{\"status\":\"done\",\"exit\":0,\"ms\":9000,\"log\":\"\",\"bytes\":%s}}\\n' $(stat -c %s /tmp/o.tar); cat /tmp/o.tar) | runuser -u engineer -- sudo -n lab job-put {run} {job}")
    box.wait_until_succeeds("test -s /tmp/a.rc"); out = box.succeed("cat /tmp/a.out"); print(out); assert out.count("ANSWER") == 2 and lab("job-list") == ""
    inside(d, "cat out/r", False); inside(a, ask, True)
with subtest("an agent's CLI: outside the sandbox, kept to one run, conversation written into the run"):
    box.succeed(f"echo 'say hello' | runuser -u engineer -- sudo -n lab ask {a} claude model=test-model effort=high"); box.wait_until_succeeds(f"grep -q finished /srv/lab/runs/{a}/conversations/1-claude.jsonl", timeout=20)
    r1 = json.loads(box.succeed(f"tail -1 /srv/lab/runs/{a}/conversations/1-claude.jsonl")); print(r1)
    assert r1["execute"] == "hello from work" and r1["prompt"] == "say hello" and "test-model" in r1["args"] and not r1["leaks"], r1
    assert "native" in inside(a, "rg -l 'native turn' /conversations", True); assert "say hello" in inside(a, "cat /conversations/1-prompt.txt", True)
    box.fail(f"echo x | runuser -u engineer -- sudo -n lab ask {a} claude 'model=x;id'"); box.fail(f"echo x | runuser -u engineer -- sudo -n lab ask {a} bash")
    assert int(box.succeed(f"runuser -u engineer -- sudo -n lab archive {a} | tar --zstd -tf - | grep -cE 'manifest|execute.jsonl|1-claude.jsonl'")) == 3
    ch = box.succeed("runuser -u engineer -- sudo -n lab changes").split(); assert ch[0] == a and int(ch[1]) > 1000000000, ch
with subtest("known gaps, printed until they are closed"):
    print("KNOWN sees", inside(a, "echo processors $(nproc), memory $(free -m | awk 'NR==2{print $2}') MB, disk $(df -m / | awk 'NR==2{print $2}') MB"), "| allowed: 2 processors, 2048 MB, no disk limit")
    print("KNOWN a files-only fork still holds", inside(c, "ls /tmp/output | wc -l; grep -l WEB /tmp/output/* | head -2"))
    print("KNOWN first recorded:", box.succeed(f"grep -m3 -E 'exec|tracing' /srv/lab/runs/{a}/trace/kernel.txt"), "first command:", log(a)[0]["what"]["command"], "| in the record:", box.execute(f"grep -c 'curl -s -m 5' /srv/lab/runs/{a}/trace/kernel.txt")[1])
with subtest("the kernel's record agrees"):
    t = box.succeed(f"cat /srv/lab/runs/{a}/trace/kernel.txt"); print(t[-1500:]); assert "tcp 203.0.113.10:80" in t and "tcp 192.168.1.2:80" in t and "exec /usr/local/bin/bash" in t
with subtest("stopping leaves nothing running, and numbers are never reused"):
    print(lab("ps"))
    for r in (a, b, c, d): lab("stop", r)
    left = {k: box.execute(v)[1].strip() for k, v in {"networks": "ip netns list", "programs": "pgrep -ax lab-core", "sockets": "ls /run/lab", "links": "ls /sys/class/net | grep ^lab", "tracers": "pgrep -ax bpftrace"}.items()}
    assert not any(left.values()), left
    box.succeed(f"btrfs subvolume delete /srv/lab/runs/{d}"); assert lab("new") == "r0005"
