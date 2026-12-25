import shlex
start_all(); box.wait_for_unit("multi-user.target"); home.wait_for_open_port(80); web.wait_for_open_port(80)
def disk(run, command, image="work"): # opened by the test only, on a copy
    return box.succeed(f"cd /srv/lab && cp --reflink=always runs/{run}/{image}.img look.img && mkdir -p /mnt && mount -o loop look.img /mnt && (cd /mnt && {command}); code=$?; umount /mnt; rm look.img; (exit $code)")
def lab(*a): return box.succeed("lab " + " ".join(a)).strip()
def create(**fields): return box.succeed(f"echo {shlex.quote(json.dumps({**plain, **fields}))} | lab create").strip()
def shell(*requests): return {"cli": "shell", "model": "none", "effort": "none", "requests": list(requests)}
mac = "runuser -u engineer -- sudo -n lab"
def state(r): return next(c for c in json.loads(lab("status")) if c["run"] == r)
def call(r, *cmds, t=20): return box.execute(f"T={t} timeout {t + 40} runuser -u agents -- python3 /etc/call.py {r} {' '.join(map(shlex.quote, cmds))} 2>&1")
def inside(r, cmd, ok=None, t=20):
    rc, out = call(r, cmd, t=t); out = out.strip(); print(f"[{r}] {cmd} -> {rc} {out[:300]}")
    assert "could not be used" not in out and "Traceback" not in out, out + box.execute(f"journalctl -u computer@{r} -n 30 --no-pager; tail -5 /run/lab/{r}/console")[1]
    if ok is not None: assert (rc == 0) == ok, f"{cmd}: expected ok={ok}, got {rc}: {out}"
    return out
def kernel_trace(r): # through the shared folder: a console drops whatever the driver is slow to read, and says nothing (QEMU, virtio-console.c)
    box.succeed(f"cp /srv/lab/runs/{r}/trace/kernel.txt /tmp/shared/{r}"); return (box.shared_dir / r).read_text()
def log(r): return [json.loads(l) for l in box.succeed(f"cat /srv/lab/runs/{r}/trace/t/t.jsonl").splitlines()]
reach = lambda ip, port: f"timeout 3 bash -c '</dev/tcp/{ip}/{port}' 2>/dev/null"
