import re, shlex
box.wait_for_unit("multi-user.target")
def disk(run, command, image="work"): # opened by the test only, on a copy
    return box.succeed(f"cd /srv/lab && cp --reflink=always runs/{run}/{image}.img look.img && mkdir -p /mnt && mount -o loop look.img /mnt && (cd /mnt && {command}); code=$?; umount /mnt; rm look.img; (exit $code)")
def lab(*a, given=None): return box.execute((f"echo {shlex.quote(given)} | " if given else "") + "lab " + " ".join(a) + " 2>&1")
def run(plan): # as the Mac does, without a password
    unit = "plan@" + box.succeed(f"runuser -u engineer -- sudo -n lab run < /etc/{plan}.json").strip(); box.wait_until_fails(f"systemctl is-active {unit}", timeout=200)
    said = box.succeed(f"journalctl -u {unit} -o cat"); print(said); n = len(json.loads(box.succeed(f"cat /etc/{plan}.json"))["computers"]); assert f'{{"computers":{n},"finished":{n}}}' in said, "the plan was not finished"
plan = json.loads(box.succeed("cat /etc/plan.json")); found = []

# One computer runs before anything else has happened. Then something is built, and creating a computer fails or is killed.
run("first"); control = plan["names"]["control"]["given"]
box.succeed("echo x > /tmp/built-later && nix-store --add /tmp/built-later")
def whole():
    code, out = lab("status"); made = box.succeed("ls /srv/lab/runs").split()
    if code != 0 or sorted(c["run"] for c in json.loads(out)) != made: found.append(f"half-made: {made}, status {code}: {out[-200:]}")
spare = {**plan["computers"][control], "agents": {}}; code, out = lab("create", given=json.dumps({**spare, "work": {**spare["work"], "missing": "/nix/store/missing"}})); assert code != 0, out; whole()
given = disk("r0001", "sha256sum job/*")
if not found:
    for n in range(6): # killed at six moments, then made again
        d = json.dumps({**spare, "sample": n + 2}); box.execute(f"echo {shlex.quote(d)} | timeout -s KILL {0.02 + 0.3 * n:.2f} lab-host create"); whole()
        code, out = lab("create", given=d); assert code == 0, out; whole()
        assert disk(out.strip(), "sha256sum job/*") == given and json.loads(box.succeed(f"cat /srv/lab/runs/{out.strip()}/manifest.json"))
if not found:
    run("plan"); run("plan") # the second time there is nothing left to do
    run_of = {c["id"]: c["run"] for c in json.loads(lab("status")[1])}
    # What may differ: a computer's own address, and the clock.
    def same(text): 
        for pattern, name in ((r"10\.231\.\d+\.\d+", "ADDRESS"), (r"model: \d+ s", "TIME")): text = re.sub(pattern, name, text)
        return text.splitlines()
    def output(id, n): return same(disk(run_of[id], f"cat tmp/output/a-{n}.txt", "scratch"))
    def differ(what, a, b): found.extend(f"{what}: {l}" for l in sorted(set(a) ^ set(b)))
    children = plan["names"]["children"]; first = output(control, 2); print("\n".join(l for l in first if re.match(r"\d+$|MemTotal|disk|uid=", l)), f"\n... {len(first)} lines observed"); assert len(first) > 100 and any("/work/job/job.py" in l for l in first)
    for name, child in children.items(): differ(f"{name}'s child observes", output(child, 2), first)
    for id in (*children.values(), plan["names"]["parents"]["apple"]): differ("an Inkling reply", output(id, 2 if id == plan["names"]["parents"]["apple"] else 1), output(control, 1))
    computed = box.succeed("cat /home/engineer/jobs/jobs.jsonl").count('"event":"reply"'); print("Inkling jobs computed:", computed)
print("FOUND", *(found[:20] or ["no difference"]), sep="\n  ")
if because is None: assert not found, "rejected, but nothing was broken"
else: assert any(because in f for f in found), f"not rejected because of {because}"
