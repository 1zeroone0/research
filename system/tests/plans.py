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
with subtest("after a power cut the plan carries on, and the request it cut off is not repeated"):
    ready = {**small, "sample": 5, "agents": {"x": shell("until [ -e go ]; do sleep 0.1; done; echo done > f")}}; cut = {**small, "sample": 6, "agents": {"x": shell("echo once >> f; sleep 500")}}
    then = {**small, "inherits": {"computer": of(ready), "folder": "."}, "agents": {"x": shell("cat f")}}; id = "c" * 16; box.succeed(send({**whole, "id": id, "computers": {of(d): d for d in (ready, cut, then)}}))
    until(lambda now: all(i in now and now[i]["agents"]["x"]["commands"] == 1 for i in (of(ready), of(cut)))); box.succeed(f"flock /srv/lab/.lock systemctl kill -s STOP plan@{id}") # between two steps, so the next computer isn't made before the cut
    inside(next(c["run"] for c in json.loads(lab("status")) if c["id"] == of(ready)), "touch go", True); until(lambda now: now[of(ready)]["agents"]["x"]["requests"] == ["finished"])
    box.crash(); box.start(); box.wait_for_unit("multi-user.target"); box.wait_until_fails(f"test -e /srv/lab/plans/{id}.on", timeout=90); now = {c["id"]: c for c in json.loads(lab("status"))}
    asked = {n: (now[of(d)]["agents"]["x"]["requests"], now[of(d)]["agents"]["x"]["commands"]) for n, d in (("ready", ready), ("cut", cut), ("then", then))}; print(asked)
    assert asked == {"ready": (["finished"], 1), "cut": (["unknown"], 1), "then": (["finished"], 1)} and not any(c["active"] for c in now.values()), asked
