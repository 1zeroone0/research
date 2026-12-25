#!/usr/bin/env python3
"""What the bar in Rex shows (bar.lua draws it): the experiments, their computers, Inkling, the subscriptions, the machines.
facts.py: one line of JSON. Subscriptions take seconds to read, so facts.py used does that on its own, every five minutes. It only reads, and never says what an experiment found.
States, everywhere: error, blocked, working, done, idle. Times are seconds since 1970."""
import datetime, json, os, re, shutil, statistics, subprocess, sys, threading, time
os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/../../..")
LAB = "sudo -n /run/current-system/sw/bin/lab"; HOME = os.environ["HOME"]; NAMES = {"claude": "claude", "codex": "codex", "agy": "antigravity"}; MINISFORUM_GB = 60; MINISFORUM_THREADS = 24

def call(*a, seconds=30):
    try: r = subprocess.run(a, input="", capture_output=True, text=True, timeout=seconds, cwd="/tmp"); return r.stdout if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired): return None

# Each returns [(percent used, when it starts again at 0)]. None of them starts a model.
def claude():
    def when(s): # "Dec 27 at 2pm": the year is the one that puts it nearest to now
        for form in ("%Y %b %d at %I:%M%p", "%Y %b %d at %I%p"):
            try: return min((datetime.datetime.strptime(f"{y} {s}", form).timestamp() for y in range(datetime.date.today().year, datetime.date.today().year + 2)), key=lambda t: abs(t - time.time()))
            except ValueError: pass
    said = json.loads(call("claude", "-p", "/usage", "--output-format", "json", "--no-session-persistence") or "{}").get("result", "")
    return [(int(p), when(s.strip())) for p, s in re.findall(r"^Current (?:session|week \(all models\)): (\d+)% used.*?resets ([^(\n]+)", said, re.M)]
def codex():
    p = subprocess.Popen(["codex", "app-server"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True); stop = threading.Timer(20, p.kill); stop.start()
    send = lambda m: (p.stdin.write(json.dumps(m) + "\n"), p.stdin.flush()); send({"id": 0, "method": "initialize", "params": {"clientInfo": {"name": "facts", "version": "1"}}}); found = []
    for line in p.stdout:
        m = json.loads(line)
        if m.get("id") == 0: send({"method": "initialized"}); send({"id": 1, "method": "account/rateLimits/read"})
        if m.get("id") == 1: l = m["result"]["rateLimits"]; found = [(round(w["usedPercent"]), w["resetsAt"]) for w in (l["primary"], l["secondary"]) if w]; break
    stop.cancel(); p.kill(); p.wait(); return found
def antigravity():
    rows = re.findall(r"^Gemini Models\t[^\t]*\t(\d+)%\t?(\S*)", call(f"{HOME}/.local/bin/agy", "usage") or "", re.M)
    return [(100 - int(p), datetime.datetime.fromisoformat(t).timestamp() if t else None) for p, t in rows]
def kept():
    try: return json.load(open("data/used.json"))
    except (OSError, ValueError): return {"asked": 0, "read": {}}
def keep(v):
    with open("data/used.json.new", "w") as f: json.dump(v, f)
    os.replace("data/used.json.new", "data/used.json")
def read_used(): # the limit that is closest; a subscription that can't be read keeps its last reading
    read = {}
    for f in (claude, codex, antigravity):
        try: percent, resets = max(f(), key=lambda w: w[0]); read[f.__name__] = {"percent": percent, "resets": resets, "at": time.time()}
        except Exception: pass
    v = kept(); keep({**v, "read": {**v["read"], **read}})
def used():
    v, now = kept(), time.time(); at = lambda n: v["read"].get(n, {}).get("at", 0)
    if now - v["asked"] > 30 and any(now - at(n) > 300 for n in NAMES.values()):
        keep({**v, "asked": now}); subprocess.Popen([sys.executable, os.path.abspath("system/hosts/mac/facts.py"), "used"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    return {n: v["read"][n] if now - at(n) < 3600 else {} for n in NAMES.values()}

def look():
    ssh = lambda command: call("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "minis", command)
    got = ssh(f"{LAB} status; {LAB} machine; {LAB} plans; echo; {LAB} job-list")
    if not got: return "minisforum doesn't answer" if ssh("true") is None else "lab on the minisforum doesn't answer"
    lines = got.split("\n"); end = lines.index("", 2); return json.loads(lines[0]), json.loads(lines[1]), [json.loads(l) for l in lines[2:end]], [l.split() for l in lines[end:] if l]
def jobs(): # what the collector wrote down: [run, input, what was asked, began, seconds or None]
    found = []
    try: lines = open("data/jobs/jobs.jsonl").read().splitlines()
    except OSError: return found
    for l in lines:
        try: e = json.loads(l)
        except ValueError: continue # its last line may be half written
        if e["event"] == "invoke":
            what = e.get("what") if isinstance(e.get("what"), dict) else {}
            args = what.get("args") if isinstance(what.get("args"), list) and what.get("args") else [what.get("checkpoint") or what.get("kind") or "job"]
            found.append([f"r{e['caller']:04}", e["input"][:16], args[0], e["time"], None])
        elif found and found[-1][4] is None: found[-1][4] = e["time"] - found[-1][3]
    return found

def facts():
    seen, needs = look(), []; trouble = seen if isinstance(seen, str) else None
    computers, machine, plans, waiting = ([], None, [], []) if trouble else seen; done = jobs(); by = {c["id"]: c for c in computers}
    now = done[-1] if done and done[-1][4] is None else None; queue = [w[0] for w in waiting if not now or w != now[:2]]
    if trouble: needs.append(trouble)
    if "state = running" not in (call("launchctl", "print", f"gui/{os.getuid()}/research.collect") or ""): needs.append("inkling's jobs aren't collected")
    if not os.path.exists("data/copied/.changes") or time.time() - os.path.getmtime("data/copied/.changes") > 3600: needs.append("runs aren't copied to this mac")
    def one(c, v, on): # what an agent is at: done, an error, or the place its work is in now, which is the agent itself, Inkling's queue or Inkling
        at = v["requests"]; last = at[-1] if at else None; name = NAMES.get(v["cli"], v["cli"])
        starting = on and not c["active"] and not any(a["requests"] for a in c["agents"].values()) # the plan is still making it, or it boots
        state, place = ("working", "starting") if starting else ("done", "done") if len(at) == v["asked"] and last == "finished" else ("error", "cut off") if last == "unknown" else ("error", f"error {last}") if isinstance(last, int) else ("error", "ended early") if not c["active"] else \
            ("working", "inkling" if now and now[0] == c["run"] else f"queue {queue.index(c['run']) + 1}" if c["run"] in queue else "agent")
        if state == "error": needs.append(f"{c['run']} {name}: {place}")
        return {"run": c["run"], "agent": name, "state": state, "place": place, "finished": at.count("finished"), "of": v["asked"]}
    shown = []
    for p in plans:
        own = [by[i] for i in p["computers"] if i in by]; on = p["on"] == "active"; agents = [one(c, v, on) for c in own for v in c["agents"].values()]; runs = {c["run"] for c in own}
        if p["on"] == "failed" or not on and any(c["active"] for c in own): needs.append(f"{p['name']} stopped before its end")
        shown.append({"name": p["name"].replace("-", " "), "state": "error" if any(a["state"] == "error" for a in agents) or p["on"] == "failed" else "working" if on else "done", "on": on, "agents": agents, "finished": sum(a["finished"] for a in agents), "of": sum(a["of"] for a in agents),
            "coming": len(p["computers"]) - len(own), "began": min((c["began"] for c in own if c["began"]), default=None), "limit": max((c["began"] + 60 * c["minutes"] for c in own if c["active"] and c["began"] and c["minutes"] is not None), default=None),
            "ended": None if on else max((j[3] + (j[4] or 0) for j in done if j[0] in runs), default=None)})
    shown.sort(key=lambda p: p["began"] or 0, reverse=True); disk = shutil.disk_usage("/"); full = round(100 - 100 * disk.free / disk.total)
    if full > 85: needs.append(f"mac's disk is {full}% full")
    if machine: needs += [f"{f} failed" for f in machine["failed"]] + ([f"minisforum's disk is {machine['disk_percent']}% full"] if machine["disk_percent"] > 85 else [])
    gpu = re.search(r'"Device Utilization %"=(\d+)', call("ioreg", "-r", "-d", "1", "-c", "IOAccelerator") or ""); free = re.sub(r"\D", "", call("sysctl", "-n", "kern.memorystatus_level") or ""); took = [j[4] for j in done if now and j[1] == now[1] and j[4]]
    return {"needs": needs, "subscriptions": used(), "experiments": None if trouble else [p for p in shown if p["on"]] or shown[:1], # the last one stays until the next one starts
        "inkling": {"state": "working", "run": now[0], "what": now[2], "began": now[3], "takes": statistics.median(took) if took else None, "queue": len(queue)} if now else {"state": "idle", "since": done[-1][3] + done[-1][4] if done else None, "queue": len(queue)},
        "mac": {"gpu": int(gpu[1]) if gpu else None, "cpu": min(100, round(100 * os.getloadavg()[0] / os.cpu_count())), "memory": 100 - int(free) if free else None},
        "minisforum": {"cpu": min(100, round(100 * machine["load"] / MINISFORUM_THREADS)), "memory": round(100 - 100 * machine["free_gb"] / MINISFORUM_GB)} if machine else {}}

if __name__ == "__main__":
    if sys.argv[1:] == ["used"]: read_used()
    else: print(json.dumps(facts()))
