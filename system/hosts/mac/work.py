#!/usr/bin/env python3
"""How hard did each machine work, for how long, and on what? Exact counts where the kernel or the driver keeps them; samples only for a machine as a whole.
work.py watch       write down both machines' state every ten seconds, until it is stopped: data/work/machines.jsonl
work.py [HOURS]     what was done in the last HOURS (24): the machines, each experiment, Inkling's jobs, and the fixed work of experiments/machines
work.py rows [HOURS]  the same as one JSON line for each request, computer and Inkling job, to compare settings with
Nothing is stored but what the machines said themselves (data/work/journal.jsonl is systemd's own record of each unit that ended)."""
import glob, json, os, re, statistics, subprocess, sys, time
os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/../../.."); os.makedirs("data/work", exist_ok=True); SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=20", "minis"]
out = lambda *a: subprocess.run(a, capture_output=True, text=True).stdout
number = lambda pattern, text: (lambda m: int(m[1]) if m else None)(re.search(pattern, text))

def watch():
    loop = "while :; do echo \"$(date +%s) $(head -1 /proc/stat | cut -c6-) | $(awk '/MemAvailable/ {print $2}' /proc/meminfo) | $(grep -h some /proc/pressure/cpu /proc/pressure/memory /proc/pressure/io | sed 's/.*total=//' | tr '\\n' ' ')\"; sleep 10; done"
    while True:
        p = subprocess.Popen([*SSH, loop], stdout=subprocess.PIPE, text=True)
        for l in p.stdout:
            cpu, free, stalled = l.split("|"); t, *c = map(int, cpu.split()); s = list(map(int, stalled.split())); io = out("ioreg", "-r", "-d", "1", "-c", "IOAccelerator")
            row = {"time": t, "minisforum": {"busy": sum(c[:8]) - c[3] - c[4], "all": sum(c[:8]), "free_mb": int(free) >> 10, "stalled_us": dict(zip(("cpu", "memory", "io"), s))},
                "mac": {"gpu_percent": number(r'"Device Utilization %"=(\d+)', io), "gpu_mb": (number(r'"In use system memory"=(\d+)', io) or 0) >> 20, "load": os.getloadavg()[0], "free_percent": number(r"(\d+)", out("sysctl", "-n", "kern.memorystatus_level"))}}
            with open("data/work/machines.jsonl", "a") as f: f.write(json.dumps(row) + "\n")
        time.sleep(30) # the Minisforum went away

def lines(path):
    for l in open(path) if os.path.exists(path) else []:
        try: yield json.loads(l)
        except ValueError: pass
def seconds(text): # "1h 21min 43.332s", as systemd writes it
    return sum(float(n) * {"d": 86400, "h": 3600, "min": 60, "s": 1, "ms": .001, "us": 1e-6}[u] for n, u in re.findall(r"([\d.]+)(min|ms|us|d|h|s)\b", text))
def journal(since): # each unit that ended, once
    known = {r["__CURSOR"] for r in lines("data/work/journal.jsonl")}
    said = out(*SSH, f"journalctl -o json --since @{int(since)} --no-pager -u 'agent-*' -u 'computer@*' MESSAGE_ID=ae8f7b866b0347b9af31fe1c80b127c0")
    with open("data/work/journal.jsonl", "a") as f: [f.write(l + "\n") for l in said.splitlines() if l.startswith("{") and json.loads(l)["__CURSOR"] not in known]
    return [r for r in lines("data/work/journal.jsonl") if int(r["__REALTIME_TIMESTAMP"]) / 1e6 >= since]
def tokens(text): # what one request used, in each CLI's own words. in: read anew; cached: read again; out: written, thinking included
    last = None
    for l in text.splitlines():
        try: v = json.loads(l)
        except ValueError: continue
        if not isinstance(v, dict): continue
        u = v.get("usage") if v.get("type") in ("result", "turn.completed") else (v.get("result") or {}).get("usage") if isinstance(v.get("result"), dict) else None
        if u: last = (u, v)
    if not last: # antigravity writes it wherever its last event is
        found = re.findall(r'"usage":(\{[^{}]*"total_tokens"[^{}]*\})', text); last = (json.loads(found[-1]), {}) if found else None
    if not last: return {}
    u, v = last; cached = u.get("cache_read_input_tokens", u.get("cached_input_tokens", u.get("cache_read_tokens", 0))); new = u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0)
    return {"in": new - (cached if "cached_input_tokens" in u else 0), "cached": cached, "out": u.get("output_tokens", 0), **({"dollars_so_far": v["total_cost_usd"]} if "total_cost_usd" in v else {})}
def kept(run, *names): # files of a run, from its copy on this Mac
    p = f"data/runs/{run}.tar.zst"
    if not os.path.exists(p): return {}
    z = subprocess.Popen(["zstd", "-dcq", p], stdout=subprocess.PIPE); import tarfile; found = {}
    with tarfile.open(fileobj=z.stdout, mode="r|") as t:
        for m in t:
            if m.isfile() and any(re.fullmatch(n, m.name) for n in names): found[m.name[2:]] = t.extractfile(m).read().decode(errors="replace")
    return found
def rows(since):
    status = {c["run"]: c for c in json.loads(out(*SSH, "sudo -n /run/current-system/sw/bin/lab status") or "[]")}; where = {}
    for f in sorted(glob.glob("data/experiments/*.json"), key=os.path.getmtime):
        p = json.load(open(f)); [where.__setitem__(i, (p["name"], g, n, p["computers"][i])) for g, v in p["names"].items() for n, i in v.items()]
    texts, made = {}, []
    for r in journal(since):
        unit = r["UNIT"].removesuffix(".service"); run = re.search(r"r\d{4,}", unit)[0]; name, group, what, d = where.get(status.get(run, {}).get("id"), ("?", "?", "?", {})); wall = seconds(r["MESSAGE"].split(" over ")[-1].split(" wall")[0]) if " over " in r["MESSAGE"] else None
        row = {"machine": "minisforum", "run": run, "experiment": name, "group": group, "what": what, "ended": int(r["__REALTIME_TIMESTAMP"]) / 1e6, "seconds": wall, "cpu_seconds": int(r["CPU_USAGE_NSEC"]) / 1e9, "memory_mb": int(r.get("MEMORY_PEAK", 0)) >> 20,
            "read_mb": int(r.get("IO_METRIC_READ_BYTES", 0)) >> 20, "written_mb": int(r.get("IO_METRIC_WRITE_BYTES", 0)) >> 20}
        if unit.startswith("agent-"):
            _, _, agent, n = unit.split("-"); a = d.get("agents", {}).get(agent, {})
            if run not in texts: texts[run] = kept(run, r"\./conversations/[a-z0-9]+/\d+\.jsonl")
            row = {"kind": "request", **row, "agent": agent, "n": int(n), "cli": a.get("cli"), "model": a.get("model"), "effort": a.get("effort"), "tokens": tokens(texts[run].get(f"conversations/{agent}/{n}.jsonl", ""))}
        else: row = {"kind": "computer", **row, "given": {k: d.get(k) for k in ("processors", "memory", "minutes")}, "agents": len(d.get("agents", {}))}
        made.append(row)
    began = None
    for e in lines("data/jobs/jobs.jsonl"):
        if e["event"] == "invoke": began = e
        elif began and e["time"] >= since:
            run = f"r{e['caller']:04}"; w = e["what"] if isinstance(e["what"], dict) else {}; name, group, what, _ = where.get(status.get(run, {}).get("id"), ("?", "?", "?", {}))
            made.append({"kind": "inkling", "machine": "mac", "run": run, "experiment": name, "group": group, "what": what, "script": " ".join(began["what"]["args"]), "ended": e["time"], "seconds": e["time"] - began["time"], "exit": w.get("exit"), **(w.get("cost") or {}), "returned_kb": (w.get("bytes") or 0) >> 10})
    return made
def fixed_work_entry(run): # isolated trace/{agent}/{agent}.jsonl first, then legacy trace/{agent}.jsonl, then conversation
    found = kept(run, r"\./trace/main/main\.jsonl", r"\./trace/main\.jsonl", r"\./conversations/main/1\.jsonl")
    for key in ("trace/main/main.jsonl", "trace/main.jsonl", "conversations/main/1.jsonl"):
        if key not in found: continue
        m = re.search(r"FIXED (\{.*?\}\s*,.*?\})", found[key].replace('\\"', '"'))
        if m: return json.loads(m[1])
    return None
def report(since):
    made = rows(since); s = [r for r in lines("data/work/machines.jsonl") if r["time"] >= since]; pick = lambda **k: [r for r in made if all(r.get(a) == b for a, b in k.items())]; tot = lambda rs, k: sum(r.get(k) or 0 for r in rs)
    if len(s) > 1:
        a, b = s[0], s[-1]; hours = (b["time"] - a["time"]) / 3600; m, n = a["minisforum"], b["minisforum"]; g = [r["mac"]["gpu_percent"] or 0 for r in s]
        print(f"machines over {hours:.1f} h\n  minisforum  processors busy {100 * (n['busy'] - m['busy']) / max(1, n['all'] - m['all']):.0f}% of 24 threads, least memory free {min(r['minisforum']['free_mb'] for r in s) / 1024:.0f} of 60 GB, work stalled for processors {(n['stalled_us']['cpu'] - m['stalled_us']['cpu']) / 1e6:.0f} s, memory {(n['stalled_us']['memory'] - m['stalled_us']['memory']) / 1e6:.0f} s, disk {(n['stalled_us']['io'] - m['stalled_us']['io']) / 1e6:.0f} s")
        print(f"  mac         gpu busy {statistics.mean(g):.0f}% on average, over half busy {100 * sum(x > 50 for x in g) / len(g):.0f}% of the time, most gpu memory {max(r['mac']['gpu_mb'] for r in s) / 1024:.0f} GB, least memory free {min(r['mac']['free_percent'] or 100 for r in s)}%")
    for name in sorted({r["experiment"] for r in made}):
        c, q, j = pick(experiment=name, kind="computer"), pick(experiment=name, kind="request"), pick(experiment=name, kind="inkling"); print(f"\n{name}: {len(c)} computers, {len(q)} requests, {len(j)} Inkling jobs")
        if c: print(f"  computers   {statistics.median(r['seconds'] or 0 for r in c) / 60:.1f} min each (median), {tot(c, 'cpu_seconds'):.0f} processor seconds in all, most memory {max(r['memory_mb'] for r in c)} MB of the {max((r['given']['memory'] or 0) for r in c) * 1024} given")
        for model in sorted({r["model"] for r in q if r.get("model") not in (None, "none")}):
            v = [r for r in q if r["model"] == model]; t = lambda k: sum(r["tokens"].get(k, 0) for r in v); print(f"  {model:20} {len(v)} requests, {statistics.median(r['seconds'] or 0 for r in v) / 60:.1f} min each (median), {max(r['memory_mb'] for r in v)} MB at most; last token counts of each request add up to {t('in') / 1e3:.0f}k new, {t('cached') / 1e6:.1f}M cached, {t('out') / 1e3:.0f}k written")
        if j: print(f"  inkling     {tot(j, 'seconds') / 60:.0f} min, of which gpu {tot(j, 'gpu_seconds') / 60:.0f} min; {tot(j, 'instructions') / 1e12:.1f}T instructions, {tot(j, 'cpu_seconds'):.0f} processor seconds, most memory {max((r.get('memory_mb') or 0) for r in j) / 1024:.1f} GB; {sum(r['exit'] != 0 for r in j)} failed")
    fixed = {}
    for r in pick(experiment="machines", kind="computer"):
        entry = fixed_work_entry(r["run"])
        if entry is not None: fixed.setdefault(r["group"], {})[r["run"]] = entry
    if fixed:
        print("\nthe fixed work, seconds (median); same results:", len({v["results"] for g in fixed.values() for v in g.values()}) == 1)
        for g, v in sorted(fixed.items()): print(f"  {g:10}", "  ".join(f"{k} {statistics.median(x['seconds'][k] for x in v.values()):.1f}" for k in next(iter(v.values()))["seconds"]))
if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["watch"]: watch()
    elif a[:1] == ["rows"]: [print(json.dumps(r)) for r in rows(time.time() - 3600 * float((a[1:] or [24])[0]))]
    else: report(time.time() - 3600 * float((a or [24])[0]))
