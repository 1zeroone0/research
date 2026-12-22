#!/usr/bin/env python3
"""Breaks the runner in seven ways. Its test (every_history_of_a_small_plan) must reject each one, for the reason named here."""
import os, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
system = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
stuck = 'return Next::Stuck(format!('
broken = {
    "repeats a request whose outcome is unknown": ("asked out of order", 'Request::Unknown => ' + stuck + '"the outcome of request {} of {} is unknown", i + 1, s.run)),', "Request::Unknown => return Next::Ask(s.run.clone(), i + 1),"),
    "carries on after a failure": ("asked out of order", 'Request::Failed(code) => ' + stuck + '"request {} of {} failed with {code}", i + 1, s.run)),', "Request::Failed(_) => {}"),
    "asks the next request before the last has finished": ("asked out of order", "Request::Running => return Next::Wait,", "Request::Running => {}"),
    "never stops a finished computer": ("not done", "(true, false) => return Next::Stop(s.run.clone()),", "(true, false) => ended.push(&p.id),"),
    "restarts a computer that died": ("started again", "(false, true) if s.requests.is_empty() =>", "(false, true) if s.requests.len() < 9 =>"),
    "creates a computer before the one it inherits from": ("hasn't ended", "p.parent.as_ref().is_none_or(|q| ended.contains(&q))", "true"),
    "says it is done too early": ("not done", "if ended.len() == plan.len()", "if ended.len() + 1 >= plan.len()"),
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
with ThreadPoolExecutor(7) as pool: results = list(pool.map(reject, broken.items()))
for name, result in results: print(f"{result:10} {name}")
sys.exit(any(result != "rejected" for _, result in results))
