#!/usr/bin/env python3
"""The pane in Rex. Does anything need you, is anything scarce, what is each computer doing, is a machine in trouble?
Plain text was measured by the system. Grey text is what an agent said about itself. It only reads."""
import datetime, json, os, re, shutil, subprocess, sys, threading, time
os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/../../..")
LAB = "sudo -n /run/current-system/sw/bin/lab"; HOME = os.environ["HOME"]
bold, grey, pink, off = "\x1b[1m", "\x1b[90m", "\x1b[1;35m", "\x1b[0m"

def call(*a, given=None, seconds=30):
    try: r = subprocess.run(a, input=given, capture_output=True, text=True, timeout=seconds, cwd="/tmp"); return r.stdout if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired): return None
def day(t): return datetime.datetime.fromtimestamp(t).strftime("%a %H:%M") if t else ""
def span(s): return f"{int(s // 60)} min" if s < 5400 else f"{s / 3600:.1f} h" if s < 172800 else f"{int(s // 86400)} days"

# Each returns [(percent left, when it is full again)], tightest first. None of them starts a model.
def claude():
    said = json.loads(call("claude", "-p", "/usage", "--output-format", "json", "--no-session-persistence", given="") or "{}").get("result", "")
    return [(100 - int(p), when) for p, when in re.findall(r"^Current (?:session|week \(all models\)): (\d+)% used.*?resets ([^(\n]+)", said, re.M)]
def codex():
    p = subprocess.Popen(["codex", "app-server"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True); stop = threading.Timer(20, p.kill); stop.start()
    send = lambda m: (p.stdin.write(json.dumps(m) + "\n"), p.stdin.flush()); send({"id": 0, "method": "initialize", "params": {"clientInfo": {"name": "pane", "version": "1"}}}); found = []
    for line in p.stdout:
        m = json.loads(line)
        if m.get("id") == 0: send({"method": "initialized"}); send({"id": 1, "method": "account/rateLimits/read"})
        if m.get("id") == 1: l = m["result"]["rateLimits"]; found = [(100 - round(w["usedPercent"]), day(w["resetsAt"])) for w in (l["primary"], l["secondary"]) if w]; break
    stop.cancel(); p.kill(); p.wait(); return found
def gemini():
    rows = re.findall(r"^Gemini Models\t[^\t]*\t(\d+)%\t?(\S*)", call(f"{HOME}/.local/bin/agy", "usage") or "", re.M)
    return [(int(p), day(datetime.datetime.fromisoformat(t).timestamp()) if t else "") for p, t in rows]
left = {}
def usage():
    while True:
        for name, f in (("Claude", claude), ("Codex", codex), ("Gemini", gemini)):
            try: left[name] = sorted(f())
            except Exception: left[name] = []
        time.sleep(300)

def look():
    got = call("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "minis", f"{LAB} status; {LAB} machine; {LAB} plans; echo; {LAB} job-list")
    if not got: return "no answer" if call("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "minis", "true") is None else "answers, but lab isn't set up there"
    lines = got.split("\n"); end = lines.index("", 2); return json.loads(lines[0]), json.loads(lines[1]), [json.loads(l) for l in lines[2:end]], [l for l in lines[end:] if l]
def inkling(): # the job the collector last wrote down, if it has no reply yet
    try: last = json.loads(open("data/jobs/jobs.jsonl", "rb").read()[-20000:].splitlines()[-1])
    except (OSError, IndexError, ValueError): return None
    return time.time() - last["time"] if last["event"] == "invoke" else None

def show():
    seen, needs, out = look(), [], []; trouble = seen if isinstance(seen, str) else None; seen = None if trouble else seen; wide = shutil.get_terminal_size().columns
    line = lambda text="", tone="": out.append(tone + text[:wide - 1] + (off if tone else ""))
    collecting = "state = running" in (call("launchctl", "print", f"gui/{os.getuid()}/research.collect") or "")
    copied = time.time() - os.path.getmtime("data/copied/.changes") if os.path.exists("data/copied/.changes") else None
    if trouble: needs.append(f"the Minisforum: {trouble}")
    if not collecting: needs.append("Inkling jobs aren't being collected")
    if copied is None or copied > 3600: needs.append("runs aren't being copied")
    computers, machine, plans, waiting = seen or ([], None, [], []); of = {c: p["name"] for p in plans for c in p["computers"]}
    for c in computers:
        if not c["active"]:
            bad = {a: r for a, v in c["agents"].items() for r in v["requests"][-1:] if r not in ("finished", "running")}
            if bad: needs.append(f"{c['run']} {of.get(c['id'], '')}: " + ", ".join(f"{a} {'was cut off' if r == 'unknown' else f'failed ({r})'}" for a, r in bad.items()))
    for p in plans:
        made = [c for c in computers if c["id"] in p["computers"]]
        if p["on"] == "failed" or p["on"] != "active" and any(c["active"] for c in made): needs.append(f"plan {p['name']} has stopped")
    if machine:
        needs += [f"failed: {f}" for f in machine["failed"]]
        if machine["disk_percent"] > 85: needs.append(f"the Minisforum's disk is {machine['disk_percent']}% full")
    disk = shutil.disk_usage("/"); full = round(100 - 100 * disk.free / disk.total)
    if full > 85: needs.append(f"the Mac's disk is {full}% full")
    needs += [f"{n} has {w[0][0]}% left until {w[0][1]}" for n, w in left.items() if w and w[0][0] < 10]

    line("NEEDS YOU", bold); [line("  " + n, pink) for n in needs] or line("  nothing")
    line(); line("SCARCE", bold); busy = inkling()
    line(f"  Inkling  {f'computing for {int(busy // 60)}:{int(busy % 60):02}' if busy is not None else 'idle'}, {max(0, len(waiting) - (busy is not None))} waiting")
    for n in ("Claude", "Codex", "Gemini"): w = left.get(n); line(f"  {n:8} " + (f"{w[0][0]:3}% left until {w[0][1]}" if w else "unknown" if n in left else "asking"))
    on = [c for c in computers if c["active"]]; line(); line(f"COMPUTERS, {len(on)} on", bold)
    for c in on:
        line(f"  {c['run']} {of.get(c['id'], '')}  {span(time.time() - (c['began'] or time.time()))} of {c['minutes']}")
        for a, v in c["agents"].items():
            line(f"    {a} ({v['cli']})  request {len(v['requests'])} of {v['asked']}, {v['commands']} commands")
            if v["said"]: line(f"      “{v['said'][:wide - 10]}”", grey)
    if not on: line("  none")
    line(); line("MACHINES", bold)
    line("  Minisforum  " + (f"load {machine['load']:.0f} of 24, {machine['free_gb']} GB memory free" if machine else trouble))
    pressure = (call("sysctl", "-n", "kern.memorystatus_vm_pressure_level") or "").strip(); line(f"  Mac         load {os.getloadavg()[0]:.0f} of 14, {'memory fine' if pressure == '1' else 'short of memory'}")
    line(f"  copied {span(copied) + ' ago' if copied is not None else 'never'}")
    return out

if "once" in sys.argv: left.update({"Claude": sorted(claude()), "Codex": sorted(codex()), "Gemini": sorted(gemini())}); print("\n".join(show())); sys.exit()
threading.Thread(target=usage, daemon=True).start()
print("\x1b[?25l\x1b[2J", end="")
while True:
    try: out = show()
    except Exception as e: out = [f"{pink}this pane broke: {e}{off}"]
    print("\x1b[H" + "".join(l + "\x1b[K\n" for l in out) + "\x1b[J", end="", flush=True); time.sleep(5)
