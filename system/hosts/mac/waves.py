#!/usr/bin/env python3
"""waves.py [--until HH:MM] EXPERIMENT...: carry out experiments one group of computers at a time, each group whole before the next, and wait for the subscriptions in between.
A plan sent at once keeps starting computers after a subscription has run out, and each of those fails for good. Here a group only starts while every subscription
it needs is below its mark, and computers that a limit did cut off are set aside and made again, twice at most. Any other failure stays as it is.
After --until, no new group starts. It keeps nothing: what is done is read from the Minisforum, so it can be stopped and started again anywhere. Several experiments run side by side."""
import hashlib, json, os, pathlib, re, subprocess, sys, threading, time
top = pathlib.Path(__file__).resolve().parents[3]; LAB = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "minis", "sudo -n /run/current-system/sw/bin/lab"]
NAMES = {"claude": "claude", "codex": "codex", "agy": "antigravity"}; MARK = {"claude": 70, "codex": 88, "agy": 85} # percent used. Above it, nothing new starts
LIMIT = re.compile(r"hit your .{0,20}limit|usage limit|rate.?limit.{0,20}(reached|exceeded|rejected)|quota|RESOURCE_EXHAUSTED|\b429\b", re.I)
def say(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def lab(*a, input=None): # the network may be away for a while, and then ssh says 255. Anything else is the Minisforum's own refusal
    for wait in (5, 15, 60, 300, None):
        r = subprocess.run([*LAB[:-1], " ".join([LAB[-1], *a])], input=input, capture_output=True, text=True)
        if r.returncode == 0: return r.stdout
        if wait is None or r.returncode != 255: raise RuntimeError(f"lab {' '.join(a)}: {r.stderr[-300:]}")
        time.sleep(wait)
def seen(): return {c["id"]: c for c in json.loads(lab("status"))}
asking = threading.Lock()
def used(): # percent and reset time of each, read now if the last reading is over four minutes old
    f = top / "data/used.json"
    with asking:
        if not f.exists() or time.time() - f.stat().st_mtime > 240: subprocess.run([sys.executable, str(top / "system/hosts/mac/facts.py"), "used"], timeout=180)
        return {c: json.loads(f.read_text())["read"].get(n, {}) for c, n in NAMES.items()}
def finished(c, d): return c is not None and all(len(c["agents"].get(a, {}).get("requests", [])) == len(v["requests"]) and set(c["agents"][a]["requests"]) == {"finished"} for a, v in d["agents"].items())
def cut_off(run): # did a limit end one of its requests? Only the last words of a conversation count, and what the CLI said on its error output
    r = subprocess.run([*LAB[:-1], f"{LAB[-1]} archive {run} | zstd -dc | tar -xf - -O --wildcards './conversations/*/[0-9]*.jsonl' './trace/*.err' | tail -c 6000"], capture_output=True, text=True)
    return bool(LIMIT.search(r.stdout))
def late(): return UNTIL is not None and time.time() > UNTIL
def carry_out(name):
    said = subprocess.run([str(top / "system/hosts/mac/run.sh"), name], capture_output=True, text=True, check=True).stdout; plan = json.loads((top / re.search(r"plan: (\S+)", said)[1]).read_text()); say(name, said.split("\n")[0])
    for group, members in sorted(plan["names"].items()):
        for attempt in range(3):
            now = seen(); left = {i: plan["computers"][i] for i in members.values() if not finished(now.get(i), plan["computers"][i]) and (i not in now or now[i]["active"] or not any(v["requests"] for v in now[i]["agents"].values()))}
            if not left: break
            need = {a["cli"] for d in left.values() for a in d["agents"].values()} & set(NAMES)
            while not late():
                full = {c: u for c, u in used().items() if c in need and u.get("percent", 0) >= MARK[c] and (u.get("resets") or 0) > time.time()}
                if not full: break
                say(name, group, "waits:", ", ".join(f"{NAMES[c]} {u['percent']}% used, resets {time.strftime('%a %H:%M', time.localtime(u['resets']))}" for c, u in full.items())); time.sleep(300)
            if late(): say(name, group, "not started: it is past the time given"); break
            part = {"name": plan["name"], "id": hashlib.sha256(json.dumps([group, sorted(left), attempt]).encode()).hexdigest()[:16], "computers": left}
            say(name, group, f"starts: {len(left)} computers"); lab("run", input=json.dumps(part)); time.sleep(20)
            while any(p["id"] == part["id"] and p["on"] in ("active", "activating") for p in map(json.loads, lab("plans").splitlines())): time.sleep(20)
            now = seen(); bad = {i: now[i]["run"] for i in left if i in now and not finished(now[i], left[i])}; again = [r for r in bad.values() if cut_off(r)]
            say(name, group, f"ended: {len(left) - len(bad)} finished, {len(bad)} not {sorted(bad.values()) or ''}", f"a limit cut off {again}" if again else "")
            for r in again: lab("discard", r)
            if not again: break
    now = seen(); ids = [i for g in plan["names"].values() for i in g.values()]; say(name, "done:", sum(finished(now.get(i), plan["computers"][i]) for i in ids), "of", len(ids), "computers finished")
def tried(name):
    try: carry_out(name)
    except Exception as e: say(name, "STOPPED:", e, getattr(e, "stderr", "") or ""); broke.append(name)
a, UNTIL, broke = sys.argv[1:], None, []
if a[:1] == ["--until"]: h, m = map(int, a[1].split(":")); t = time.localtime(); UNTIL = time.mktime((*t[:3], h, m, 0, 0, 0, -1)); UNTIL += 86400 * (UNTIL < time.time()); a = a[2:]
threads = [threading.Thread(target=tried, args=(n,)) for n in a]; [t.start() for t in threads]; [t.join() for t in threads]; sys.exit(bool(broke))
