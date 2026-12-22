#!/usr/bin/env python3
"""Breaks the runner in twelve ways. Its test (every_history_of_a_small_plan) must reject each one, for the reason named here."""
import os, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
system = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
stuck = 'return Next::Stuck(format!('
broken = {
    "repeats a request whose outcome is unknown": ("asked out of order", "asked(a).iter().all(|r| *r == Request::Finished) { return Next::Ask(s.run.clone(), a.clone(), asked(a).len() + 1); }", "asked(a).iter().all(|r| *r == Request::Finished || *r == Request::Unknown) { return Next::Ask(s.run.clone(), a.clone(), asked(a).len() + 1); }"),
    "asks more of an agent that failed": ("asked out of order", "asked(a).iter().all(|r| *r == Request::Finished) { return Next::Ask", "asked(a).iter().all(|r| *r != Request::Running && *r != Request::Unknown) { return Next::Ask"),
    "asks the next request before the last has finished": ("asked out of order", "asked(a).iter().all(|r| *r == Request::Finished) { return Next::Ask", "!asked(a).iter().any(|r| matches!(r, Request::Failed(_) | Request::Unknown)) { return Next::Ask"),
    "stops a computer while another of its agents works": ("stopped while an agent works", "if !running { return Next::Stop", "if !running || p.agents.keys().any(|a| asked(a).iter().any(|r| matches!(r, Request::Failed(_)))) { return Next::Stop"),
    "never stops a finished computer": ("done with one still on", "if !running { return Next::Stop(s.run.clone()); }\n            waiting = true;", "waiting |= running;"),
    "restarts a computer that died": ("started again", "else if p.agents.keys().all(|a| asked(a).is_empty())", "else if p.agents.keys().any(|a| asked(a).is_empty())"),
    "starts again what it could not start": ("started again", "else if failed.contains(&p.id) {}\n", ""),
    "creates a computer before the one it inherits from has ended": ("hasn't ended", "p.parent.as_ref().is_none_or(|q| ended.contains(q))", "true"),
    "lets one failure end the whole plan": ("it says it is done without", "        else { failed.insert(p.id.clone()); }", "        else { return Next::Done; }"),
    "says it is done too early": ("done with one still on", "None if !waiting => Next::Done,", "None => Next::Done,"),
    "waits for what can never be made": ("waits for nothing", "None if !waiting => Next::Done,", "None if !waiting && failed.is_empty() => Next::Done,"),
    "runs one computer at a time": ("never two at once", "Some(step) if !full => step,", "Some(step) if !full && !waiting => step,"),
}
def reject(item):
    name, (reason, real, wrong) = item
    with tempfile.TemporaryDirectory() as d: # its own build too: a shared one can test a stale program
        shutil.copytree(system, f"{d}/system", ignore=shutil.ignore_patterns("target"))
        path = f"{d}/system/src/runner.rs"; source = open(path).read()
        assert source.count(real) == 1, f"{name}: the line to break has changed"
        open(path, "w").write(source.replace(real, wrong))
        r = subprocess.run(["cargo", "test", "--release", "--bin", "lab-core", "every_history"], cwd=f"{d}/system", capture_output=True, text=True)
        said = re.search(r"panicked at .*?:\n(.*)", r.stdout + r.stderr)
        return name, "ACCEPTED" if r.returncode == 0 else "rejected" if said and reason in said[1] else "REJECTED FOR ANOTHER REASON: " + (said[1] if said else r.stderr[-300:])
with ThreadPoolExecutor(6) as pool: results = list(pool.map(reject, broken.items()))
for name, result in results: print(f"{result:10} {name}")
sys.exit(any(result != "rejected" for _, result in results))
