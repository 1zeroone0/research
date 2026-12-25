#!/usr/bin/env python3
"""Read-only SessionStart hydration hook for collaborator sessions in /Users/engineer/rsc.

Derives live repo, deploy, Minisforum plan, and experiment-stage state directly
from authoritative sources on disk and over SSH (fast, bounded, fail-open).
Never writes state and never runs inside participant computers.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[3]


def run_cmd(cmd: list[str], timeout: float = 2.0, cwd: pathlib.Path | None = None) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout.strip()
    except Exception:
        return 1, ""


def git_summary() -> dict[str, Any]:
    _, branch = run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO)
    _, log_out = run_cmd(["git", "log", "--oneline", "-n", "5"], cwd=REPO)
    _, status_out = run_cmd(["git", "status", "--short"], cwd=REPO)
    commits = [line for line in log_out.splitlines() if line.strip()]
    dirty = [line for line in status_out.splitlines() if line.strip()]
    return {"branch": branch or "unknown", "commits": commits, "dirty": dirty}


def mac_collector_status() -> str:
    installed = pathlib.Path.home() / ".local/bin/lab-collect"
    built = REPO / "system/target/release/lab-collect"
    rc, launch_out = run_cmd(["/bin/launchctl", "list"], timeout=1.5)
    running = []
    if rc == 0:
        for line in launch_out.splitlines():
            for svc in ("research.collect", "research.copy"):
                if line.endswith(svc):
                    pid = line.split()[0]
                    running.append(f"{svc}({'pid ' + pid if pid != '-' else 'scheduled'})")
    sync = "pre-deploy (needs deploy.sh)"
    if installed.is_file() and built.is_file():
        sync = "current" if installed.stat().st_size == built.stat().st_size and installed.read_bytes() == built.read_bytes() else "stale (needs deploy/setup.sh)"
    elif installed.is_file():
        sync = "installed"
    return f"{', '.join(running) if running else 'none'}; binary {sync}"


def minis_live_state() -> dict[str, Any]:
    remote_cmd = (
        "SLICE=$(systemctl show -p MemoryMax --value lab.slice 2>/dev/null || echo unknown); "
        "ACTIVE=$(systemctl list-units --no-legend --state=active 'computer@*' 'plan@*' 2>/dev/null | wc -l); "
        "printf 'SLICE=%s\\nACTIVE=%s\\n---PLANS---\\n' \"$SLICE\" \"$ACTIVE\"; "
        "sudo -n /run/current-system/sw/bin/lab plans 2>/dev/null || true"
    )
    rc, out = run_cmd(
        ["/usr/bin/ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=1", "minis", remote_cmd],
        timeout=2.5,
    )
    if rc != 0 or not out:
        return {"reachable": False}
    info: dict[str, Any] = {"reachable": True, "slice": "unknown", "active_units": 0, "plans": []}
    in_plans = False
    for line in out.splitlines():
        if line == "---PLANS---":
            in_plans = True
            continue
        if in_plans:
            line = line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
                if isinstance(parsed, dict):
                    info["plans"].append(parsed)
                elif isinstance(parsed, list):
                    info["plans"].extend(p for p in parsed if isinstance(p, dict))
            except Exception:
                pass
        elif line.startswith("SLICE="):
            info["slice"] = line.split("=", 1)[1].strip()
        elif line.startswith("ACTIVE="):
            try:
                info["active_units"] = int(line.split("=", 1)[1].strip())
            except ValueError:
                pass
    return info


def active_experiments() -> list[dict[str, Any]]:
    exp_root = REPO / "experiments"
    found: list[dict[str, Any]] = []
    if not exp_root.is_dir():
        return found
    for spec_path in sorted(exp_root.glob("*/spec.nix")):
        exp_dir = spec_path.parent
        stages = []
        for nix_file in sorted(exp_dir.glob("*.nix")):
            if nix_file.name == "spec.nix":
                continue
            txt = nix_file.read_text(encoding="utf-8", errors="ignore")
            gated = bool(re.search(r"=\s*null\s*;", txt) and "throw " in txt)
            stages.append(f"{nix_file.stem}({'awaiting snapshot' if gated else 'ready'})")
        plans_saved = sorted(
            p.name for p in (REPO / "data/experiments").glob(f"{exp_dir.name}-*.json")
        ) if (REPO / "data/experiments").is_dir() else []
        found.append({"name": exp_dir.name, "stages": stages, "saved_plans": plans_saved[-4:]})
    return found


def recent_runs() -> list[str]:
    runs_dir = REPO / "data/runs"
    if not runs_dir.is_dir():
        return []
    entries = sorted(runs_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
    return [e.name for e in entries[:5]]


def build_context() -> str:
    git = git_summary()
    mac = mac_collector_status()
    minis = minis_live_state()
    exps = active_experiments()
    runs = recent_runs()

    lines = ["[rsc live state — derived at SessionStart]"]
    head_line = git["commits"][0] if git["commits"] else "none"
    lines.append(f"Git: branch={git['branch']} HEAD={head_line}")
    if len(git["commits"]) > 1:
        lines.append("Recent commits: " + " | ".join(git["commits"][1:4]))
    if git["dirty"]:
        lines.append("Dirty files: " + ", ".join(git["dirty"]))

    # Deploy check: 36 GiB == 38654705664 bytes.
    plan_ids_on_minis: dict[str, dict[str, Any]] = {}
    if minis.get("reachable"):
        slice_val = minis.get("slice", "unknown")
        deployed_36g = slice_val == "38654705664"
        slice_note = "36G (current)" if deployed_36g else f"{slice_val} (pre-deploy; run system/hosts/minis/deploy.sh)"
        plans = minis.get("plans", [])
        for p in plans:
            pid = p.get("id")
            if isinstance(pid, str):
                plan_ids_on_minis[pid] = p
        active_plans = [p for p in plans if p.get("on") not in (None, "inactive") or p.get("active")]
        lines.append(
            f"Minisforum: lab.slice={slice_note}, active units={minis.get('active_units', 0)}, "
            f"recorded plans={len(plans)} ({len(active_plans)} active)"
        )
        for p in active_plans[:5]:
            n_comp = len(p.get("computers", [])) if isinstance(p.get("computers"), list) else "?"
            lines.append(
                f"  ACTIVE plan {p.get('name', '?')} ({str(p.get('id', '?'))[:8]}): "
                f"on={p.get('on', '?')} computers={n_comp}"
            )
    else:
        lines.append("Minisforum: unreachable (SSH timed out or offline)")

    lines.append(f"Mac: {mac}")

    for exp in exps:
        lines.append(f"Active experiment `{exp['name']}`: stages=[{', '.join(exp['stages'])}]")
        for pname in exp["saved_plans"]:
            stem = pname.removesuffix(".json")
            pid = stem.rsplit("-", 1)[-1]
            live = plan_ids_on_minis.get(pid)
            status = f"on minis ({live.get('on', 'recorded')})" if live else "not launched yet"
            lines.append(f"  plan {pname}: {status}")
    if runs:
        lines.append("Latest Mac data/runs: " + ", ".join(runs))

    lines.append(
        "Session guidance: if the user opens without a specific directive, state the live frontier "
        "in 2-3 lines and offer 2-4 concrete next-step options to choose from instead of summarizing the repo."
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only SessionStart hydration hook for rsc.")
    parser.add_argument("--format", choices=("agy", "plain"), default="plain")
    args = parser.parse_args()

    # Drain stdin cleanly if a host CLI sends hook metadata.
    if not sys.stdin.isatty():
        try:
            sys.stdin.read()
        except Exception:
            pass

    text = build_context()
    if args.format == "agy":
        payload = {"injectSteps": [{"systemMessage": {"systemMessage": text}}]}
        print(json.dumps(payload))
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
