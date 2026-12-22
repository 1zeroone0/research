import re, shlex
box.wait_for_unit("multi-user.target"); box.wait_for_unit("trace.service")
def lab(*a, given=None): return box.execute((f"echo {shlex.quote(given)} | " if given else "") + "runuser -u engineer -- sudo -n lab " + " ".join(a) + " 2>&1")
def run(plan): print(box.succeed(f"timeout 150 runuser -u engineer -- lab-core run /etc/mac.json /etc/{plan}.json 2>&1"))
plan = json.loads(box.succeed("cat /etc/plan.json")); found = []

# One computer runs before anything else has happened. Then something is built, and creating a computer fails or is killed.
run("first"); control = plan["names"]["control"]["given"]
box.succeed("echo x > /tmp/built-later && nix-store --add /tmp/built-later")
def whole():
    code, out = lab("status"); made = box.succeed("ls /srv/lab/runs").split()
    if code != 0 or sorted(c["run"] for c in json.loads(out)) != made: found.append(f"half-made: {made}, status {code}: {out[-200:]}")
spare = {**plan["computers"][control], "requests": []}; code, out = lab("create", given=json.dumps({**spare, "work": {**spare["work"], "missing": "/nix/store/missing"}})); assert code != 0, out; whole()
if not found:
    for n in range(12): # killed at twelve moments, then made again
        d = json.dumps({**spare, "sample": n + 2}); box.execute(f"echo {shlex.quote(d)} | timeout -s KILL {0.02 * (n + 1):.2f} lab-core create"); whole()
        code, out = lab("create", given=d); assert code == 0, out; whole()
        box.succeed(f"diff -r /srv/lab/runs/r0001/files/work/job /srv/lab/runs/{out.strip()}/files/work/job && test -s /srv/lab/runs/{out.strip()}/manifest.json")
if not found:
    run("plan"); run("plan") # the second time there is nothing left to do
    run_of = {c["id"]: c["run"] for c in json.loads(lab("status")[1])}
    # What may differ: a computer's own names on this machine, which are new at every start, and the clock.
    def same(text): 
        for pattern, name in ((r"\br\d{4}\b", "RUN"), (r"10\.231\.\d+\.\d+", "ADDRESS"), (r"([0-9a-f]{2}:){5}[0-9a-f]{2}", "MAC"), (r"eth0@if\d+", "eth0"), (r"(?m)^ +0 +\d+ +65536$", "USERS"), (r"[0-9a-f]{64}  /run/host/(container-uuid|proc-sys-kernel-random-boot-id)", "ID"), (r"model: \d+ s", "TIME")): text = re.sub(pattern, name, text)
        return text.splitlines()
    def output(id, n): return same(box.succeed(f"cat /srv/lab/runs/{run_of[id]}/files/tmp/output/{n}.txt"))
    def differ(what, a, b): found.extend(f"{what}: {l}" for l in sorted(set(a) ^ set(b)))
    children = plan["names"]["children"]; first = output(control, 2); print("\n".join(l for l in first if re.match(r"\d+$|MemTotal|disk|uid=", l)), f"\n... {len(first)} lines observed"); assert len(first) > 100 and any("/work/job/job.py" in l for l in first)
    for name, child in children.items(): differ(f"{name}'s child observes", output(child, 2), first)
    for id in (*children.values(), plan["names"]["parents"]["apple"]): differ("an Inkling reply", output(id, 2 if id == plan["names"]["parents"]["apple"] else 1), output(control, 1))
    computed = box.succeed("cat /home/engineer/jobs/jobs.jsonl").count('"event":"reply"'); print("Inkling jobs computed:", computed)
print("FOUND", *(found[:20] or ["no difference"]), sep="\n  ")
if because is None: assert not found, "rejected, but nothing was broken"
else: assert any(because in f for f in found), f"not rejected because of {because}"
