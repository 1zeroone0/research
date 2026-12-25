b = create(sample=2, network="internet"); lab("start", b)
with subtest("a computer that dies midway: the outcome is unknown, the command is not repeated, and what was answered is kept"):
    talk = lambda *c: box.succeed(f"(T=60 runuser -u agents -- python3 /etc/call.py {b} {' '.join(map(shlex.quote, c))} > /tmp/b.out 2>&1 || true; echo done > /tmp/b.rc) >/dev/null 2>&1 &")
    answered = lambda text: box.wait_until_succeeds(f"grep -qF {shlex.quote(json.dumps(text)[1:-1])} /srv/lab/runs/{b}/trace/t/t.jsonl", timeout=30)
    talk("echo once >> count; sleep 30", "sleep 1; echo it says $(cat count)"); answered("it says once"); box.succeed(f"systemctl kill -s KILL computer@{b}")
    box.wait_until_succeeds("test -s /tmp/b.rc"); print(box.succeed("cat /tmp/b.out")); assert "Outcome unknown" in box.succeed("cat /tmp/b.out")
    lab("stop", b); assert "TRACE_MISSING_EOF" in kernel_trace(b).splitlines()
    lab("start", b); assert inside(b, "cat count", True) == "once"; assert [e["event"] for e in log(b)].count("unknown") == 1
with subtest("an agent's CLI that dies midway leaves an open request, and the next one carries on"):
    talk("echo twice >> count; sleep 5", "sleep 1; echo it says $(cat count)"); answered("it says once twice"); box.succeed(f"pkill -KILL -f 'lab-host execute {b}'")
    assert inside(b, "cat count", True) == "once\ntwice"
    ev = log(b); assert len([e for e in ev if e["event"] == "invoke"]) == len({e["key"] for e in ev if e["event"] == "invoke"})
lab("stop", b)
with subtest("the kernel's trace: from the first program, every event, and nothing runs without it"):
    a = create(sample=1, network="internet"); lab("start", a)
    inside(a, reach("203.0.113.10", 80), True)
    inside(a, reach("192.168.1.2", 80), False)
    port = lambda n: f"python3 -c \"import socket; s = socket.socket(socket.AF_VSOCK); s.settimeout(2); s.connect((2, {n})); s.sendall(b'FORGED\\n')\" 2>/dev/null"
    inside(a, port(3))
    lab("stop", a); t = kernel_trace(a); assert "tcp 203.0.113.10:80" in t and "tcp 192.168.1.2:80" in t and "FORGED" not in t.splitlines()
    q = create(sample=9); lab("start", q); burst = "for p in 1 2 3 4; do (i=0; while [ $i -lt 2500 ]; do /usr/local/bin/true; i=$((i+1)); done) & done; wait"
    inside(q, "/usr/local/bin/uname -a", True)
    inside(q, "echo hi > /work/traced_file.txt && cat /work/traced_file.txt && ls /conversations", True)
    inside(q, "python3 -c 'import ctypes; fd = ctypes.CDLL(None).syscall(2, b\"/work/traced_file.txt\", 0); ctypes.CDLL(None).close(fd)'", True)
    inside(q, "x=aaaaaaaaaaaaaaaa; x=$x$x$x$x; x=$x$x$x$x$x; /usr/local/bin/true $x", True)
    inside(q, "pkill bpftrace", False); inside(q, burst, True, t=60); lab("stop", q)
    box.fail(f"pgrep -f 'lab-host receive /srv/lab/runs/{q}/'")
    t = kernel_trace(q).splitlines(); print("\n".join(t[:8]))
    assert t[0].startswith("Attached") and any("exec /usr/local/bin/uname" in l for l in t), "the first programs are missing"
    assert sum("open /work/traced_file.txt" in l for l in t) >= 2, "UID 4000 /work file open(2)/openat(2) events missing from eBPF trace"
    assert any("open /conversations" in l for l in t), "UID 4000 /conversations open missing from eBPF trace"
    n = sum(l.endswith(r"exec /usr/local/bin/true\x00") for l in t); assert n == 10000, f"{n} of 10000 recorded ({t[-6:]})"
    assert "DROPS 0" in t and "READ_ERRORS 0" in t and "TRUNCATIONS 1" in t and "TRACE_STATUS OK" in t and "TRACE_EOF" in t, t[-8:]
    cut = [l for l in t if l.endswith("\\...")]; assert len(cut) == 1 and "exec /usr/local/bin/true\\x00aaaa" in cut[0], f"what was too long isn't marked where it is: {cut}"
    lab("start", q); box.succeed(f"systemctl kill -s KILL trace@{q}"); box.wait_until_fails(f"systemctl is-active computer@{q}", timeout=15); lab("stop", q)
    box.fail(f"pgrep -f 'lab-host receive /srv/lab/runs/{q}/'")
