with subtest("a plan: computers run side by side, and one that fails takes only its heirs with it"):
    import time
    def until(true, seconds=60): # of the computers, by id
        end = time.time() + seconds
        while not true({c["id"]: c for c in json.loads(lab("status"))}): assert time.time() < end, lab("status"); time.sleep(0.3)
    _ids = {}
    def of(d):
        key = json.dumps(d, sort_keys=True)
        if key not in _ids:
            got = box.succeed(f"echo {shlex.quote(json.dumps(d))} | lab id").strip()
            assert len(got) == 16 and all(ch in "0123456789abcdef" for ch in got), got
            _ids[key] = got
        return _ids[key]
    small = {**plain, "memory": 1}; wait = "until [ -e go ]; do sleep 0.1; done"
    ds = {"left": {**small, "agents": {"x": shell(wait, "echo done > f")}}, "right": {**small, "sample": 2, "agents": {"x": shell(wait)}}, "breaks": {**small, "sample": 3, "agents": {"x": shell("exit 3", "echo never > never"), "y": shell(wait + "; echo carried on > f")}}}
    ds["heir"] = {**small, "inherits": {"computer": of(ds["left"]), "folder": "."}, "agents": {"x": shell("cat f")}}; ds["orphan"] = {**small, "inherits": {"computer": of(ds["breaks"]), "folder": "."}, "agents": {"x": shell("cat f")}}
    whole = {"name": "test", "id": "a" * 16, "computers": {of(d): d for d in ds.values()}}; send = lambda p: f"echo {shlex.quote(json.dumps(p))} | {mac} run"
    box.fail(send({**whole, "computers": {"0" * 16: small}})); box.fail(send({**whole, "id": "../x"})); box.fail(send({**whole, "computers": {of(ds["heir"]): ds["heir"]}}))
    assert box.succeed(send(whole)).strip() == "a" * 16; until(lambda now: sum(c["active"] and c["memory"] == 1 for c in now.values()) == 3); assert '"on":"active"' in lab("plans"); [inside(c["run"], "touch go", True) for c in json.loads(lab("status")) if c["active"] and c["memory"] == 1]
    box.wait_until_fails(f"systemctl is-active plan@{'a' * 16}", timeout=120); print(said := box.succeed(f"journalctl -u plan@{'a' * 16} -o cat")); by = {c["id"]: c for c in json.loads(lab("status"))}
    asked = lambda n: {k: v["requests"] for k, v in by[of(ds[n])]["agents"].items()}
    assert '{"computers":5,"finished":3}' in said and asked("breaks") == {"x": [1], "y": ["finished"]} and asked("heir") == {"x": ["finished"]} and of(ds["orphan"]) not in by and not any(c["active"] for i, c in by.items() if i in whole["computers"])
    long = {**small, "sample": 4, "agents": {"x": shell("sleep 500")}}; box.succeed(send({**whole, "id": "b" * 16, "computers": {of(long): long}})); box.wait_until_succeeds("lab status | grep -q running", timeout=60)
    lab("cancel", "b" * 16); assert not next(c for c in json.loads(lab("status")) if c["id"] == of(long))["active"] and json.loads(lab("plans").splitlines()[1])["on"] == "inactive"
with subtest("evidence is sealed once a computer is off, and archive refuses any change"):
    sealed_run = by[of(ds["heir"])]["run"]
    seal_text = box.succeed(f"cat /srv/lab/runs/{sealed_run}/evidence.sha256")
    for want in ("manifest.json", "trace/kernel.txt", "trace/x/x-1.exit", "conversations/x/1.jsonl"):
        assert want in seal_text, (want, seal_text)
    box.succeed(f"cd /srv/lab/runs/{sealed_run} && sha256sum -c --status evidence.sha256")
    box.succeed(f"{mac} archive {sealed_run} >/dev/null")
    for rel in ("trace/kernel.txt", "conversations/x/1.jsonl"):
        path = f"/srv/lab/runs/{sealed_run}/{rel}"
        box.succeed(f"cp -a {path} /tmp/orig.ev && printf 'tamper' >> {path}")
        box.fail(f"{mac} archive {sealed_run} >/dev/null")
        box.succeed(f"mv /tmp/orig.ev {path}")
    box.succeed(f"echo extra > /srv/lab/runs/{sealed_run}/trace/extra.txt")
    box.fail(f"{mac} archive {sealed_run} >/dev/null")
    box.succeed(f"rm /srv/lab/runs/{sealed_run}/trace/extra.txt")
    box.succeed(f"{mac} archive {sealed_run} >/dev/null")
with subtest("after a power cut the plan carries on, and the request it cut off is not repeated"):
    ready = {**small, "sample": 5, "agents": {"x": shell("until [ -e go ]; do sleep 0.1; done; echo done > f")}}; cut = {**small, "sample": 6, "agents": {"x": shell("echo once >> f; sleep 500")}}
    then = {**small, "inherits": {"computer": of(ready), "folder": "."}, "agents": {"x": shell("cat f")}}; id = "c" * 16; box.succeed(send({**whole, "id": id, "computers": {of(d): d for d in (ready, cut, then)}}))
    until(lambda now: all(i in now and now[i]["agents"]["x"]["commands"] == 1 for i in (of(ready), of(cut)))); box.succeed(f"flock /srv/lab/.lock systemctl kill -s STOP plan@{id}") # between two steps, so the next computer isn't made before the cut
    inside(next(c["run"] for c in json.loads(lab("status")) if c["id"] == of(ready)), "touch go", True); until(lambda now: now[of(ready)]["agents"]["x"]["requests"] == ["finished"])
    box.crash(); box.start(); box.wait_for_unit("multi-user.target"); box.wait_until_fails(f"test -e /srv/lab/plans/{id}.on", timeout=90); now = {c["id"]: c for c in json.loads(lab("status"))}
    asked = {n: (now[of(d)]["agents"]["x"]["requests"], now[of(d)]["agents"]["x"]["commands"]) for n, d in (("ready", ready), ("cut", cut), ("then", then))}; print(asked)
    assert asked == {"ready": (["finished"], 1), "cut": (["unknown"], 1), "then": (["finished"], 1)} and not any(c["active"] for c in now.values()), asked
with subtest("killing a plan right after an agent fails leaves nothing running once it restarts"):
    fail_d = {**small, "sample": 7, "agents": {"x": shell(wait + "; exit 5")}}
    fail_id = "d" * 16
    box.succeed(send({**whole, "id": fail_id, "computers": {of(fail_d): fail_d}}))
    until(lambda now: of(fail_d) in now and now[of(fail_d)]["active"] and now[of(fail_d)]["agents"]["x"]["commands"] == 1)
    fail_run = next(c["run"] for c in json.loads(lab("status")) if c["id"] == of(fail_d))
    box.succeed(f"flock /srv/lab/.lock systemctl kill -s STOP plan@{fail_id}")
    inside(fail_run, "touch go", True)
    box.wait_until_succeeds(f"grep -qx 1 /srv/lab/runs/{fail_run}/trace/x/x-1.exit", timeout=30)
    assert state(fail_run)["active"], "computer stopped before SIGKILL"
    box.succeed(f"systemctl kill -s KILL plan@{fail_id}")
    box.wait_until_fails(f"test -e /srv/lab/plans/{fail_id}.on", timeout=90)
    box.wait_until_fails(f"systemctl is-active plan@{fail_id}", timeout=30)
    assert not state(fail_run)["active"] and state(fail_run)["agents"]["x"]["requests"] == [1], state(fail_run)
    box.fail(f"test -e /run/lab/{fail_run}")
    for unit in (f"computer@{fail_run}", f"share@{fail_run}", f"trace@{fail_run}", f"queue@{fail_run}", f"net@{fail_run}"):
        box.fail(f"systemctl is-active {unit}")
    box.succeed(f"cd /srv/lab/runs/{fail_run} && sha256sum -c --status evidence.sha256")
with subtest("a plan waits for a computer another plan has on, cancelling leaves it on, and then uses its result"):
    shared = {**small, "sample": 8, "agents": {"x": shell(wait + "; echo shared-ok > f")}}
    own = {**small, "sample": 9, "agents": {"x": shell("echo own-ok > f")}}
    id_a, id_b = "e" * 16, "f" * 16
    plan_a = {**whole, "name": "test-a", "id": id_a, "computers": {of(shared): shared}}
    plan_b = {**whole, "name": "test-b", "id": id_b, "computers": {of(shared): shared, of(own): own}}
    box.succeed(send(plan_a))
    until(lambda now: of(shared) in now and now[of(shared)]["active"] and now[of(shared)]["agents"]["x"]["commands"] == 1)
    shared_run = next(c["run"] for c in json.loads(lab("status")) if c["id"] == of(shared))
    box.succeed(send(plan_b))
    until(lambda now: of(own) in now and not now[of(own)]["active"] and now[of(own)]["agents"]["x"]["requests"] == ["finished"])
    box.sleep(6)
    box.succeed(f"systemctl is-active plan@{id_b}")
    sh_now = state(shared_run)
    assert sh_now["active"] and sh_now["agents"]["x"]["requests"] == ["running"] and sh_now["agents"]["x"]["commands"] == 1, sh_now
    assert json.loads(box.succeed(f"cat /srv/lab/runs/{shared_run}/plan.owner"))["plan_id"] == id_a
    lab("cancel", id_b)
    box.wait_until_fails(f"systemctl is-active plan@{id_b}", timeout=30)
    sh_after_cancel = state(shared_run)
    assert sh_after_cancel["active"] and sh_after_cancel["agents"]["x"]["requests"] == ["running"], sh_after_cancel
    box.succeed(send(plan_b))
    box.wait_until_succeeds(f"systemctl is-active plan@{id_b}", timeout=30)
    box.sleep(1)
    inside(shared_run, "touch go", True)
    box.wait_until_fails(f"systemctl is-active plan@{id_a}", timeout=90)
    box.wait_until_fails(f"systemctl is-active plan@{id_b}", timeout=90)
    said_a = box.succeed(f"journalctl -u plan@{id_a} -o cat")
    said_b = box.succeed(f"journalctl -u plan@{id_b} -o cat")
    assert '{"computers":1,"finished":1}' in said_a, said_a
    assert '{"computers":2,"finished":2}' in said_b, said_b
    sh_done = state(shared_run)
    assert not sh_done["active"] and sh_done["agents"]["x"]["requests"] == ["finished"] and sh_done["agents"]["x"]["commands"] == 1, sh_done
    assert not any(c["active"] for c in json.loads(lab("status")))
