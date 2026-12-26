#!/usr/bin/env python3
"""Reproducible host-only systems benchmark & telemetry harness for rsc (Mac CPU + read-only logs).

Strictly read-only on live infrastructure: NEVER touches the Mac GPU, NEVER modifies live host configs,
and NEVER launches anything on `minis`. Every scratch allocation (e.g. APFS CoW clone test) is bound
to a `tempfile.TemporaryDirectory` with strict RAII cleanup.

Modes:
  bench.py --selftest
  bench.py --mode logs [--runs-sample 12] [--out report.json]
  bench.py --mode local [--quick] [--base-weights PATH] [--out report.json]
  bench.py --mode fanout [--count 16] [--go] [--keep-runs] [--out report.json]
  bench.py --mode markdown [report.json]
  bench.py diff A.json B.json
  bench.py --mode diff A.json B.json
"""
from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
SCHEMA = "rsc-bench/1"

# The 31 live host+collector non-pgrep mutants (30 HOST_MUTANTS + C9); `mutants.rs` always runs its 3 self-checks too.
# Note: C1-C8, C10-C12, and C13-C30 (except C26) use pgrep / macOS crash_tests and are intentionally excluded here.
SANDBOX_SAFE_MUTANTS = (
    "M23,M24,M25,M26,M27,M28,M29,M30,M31,M32,M33,M34,M35,M36,M37,M38,M39,"
    "M45,M46,M47,M48,M49,M50,M51,M52,M53,M54,M55,M56,M57,C9"
)


# --------------------------------------------------------------------------- Pure Statistics & Helpers
def quantile(values: list[float], q: float) -> float | None:
    """Linear-interpolated quantile matching NumPy's default method, in pure stdlib Python."""
    if not values:
        return None
    s = sorted(float(v) for v in values)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    frac = pos - lo
    return s[lo] + frac * (s[hi] - s[lo])


def summarize_series(values: list[float], digits: int = 3) -> dict[str, Any]:
    if not values:
        return dict(n=0, min=None, median=None, p90=None, max=None, mean=None)
    return dict(
        n=len(values),
        min=round(min(values), digits),
        median=round(float(quantile(values, 0.5)), digits),
        p90=round(float(quantile(values, 0.9)), digits),
        max=round(max(values), digits),
        mean=round(statistics.fmean(values), digits),
    )


def parse_systemd_duration(text: str) -> float | None:
    """Parse systemd duration strings like '1h 21min 43.332s' or '542ms' into seconds."""
    units = {"d": 86400.0, "h": 3600.0, "min": 60.0, "s": 1.0, "ms": 1e-3, "us": 1e-6}
    matches = re.findall(r"([\d.]+)(min|ms|us|d|h|s)\b", text)
    if not matches:
        return None
    return sum(float(n) * units[u] for n, u in matches)


def parse_rusage_cost_file(text: str) -> dict[str, Any] | None:
    """Parse macOS `/usr/bin/time -l` output (as written to `data/jobs/cost`)."""
    s = text.strip()
    if not s:
        return None
    m_time = re.search(r"([\d.]+)\s+real\s+([\d.]+)\s+user\s+([\d.]+)\s+sys", s)
    out: dict[str, Any] = {}
    if m_time:
        real_s, user_s, sys_s = float(m_time.group(1)), float(m_time.group(2)), float(m_time.group(3))
        out["real_s"] = round(real_s, 3)
        out["user_s"] = round(user_s, 3)
        out["sys_s"] = round(sys_s, 3)
        cpu_tot = user_s + sys_s
        out["sys_pct_of_cpu"] = round(100.0 * sys_s / cpu_tot, 1) if cpu_tot > 0 else 0.0
    for key, pat in (
        ("max_rss_bytes", r"(\d+)\s+maximum resident set size"),
        ("page_reclaims", r"(\d+)\s+page reclaims"),
        ("page_faults", r"(\d+)\s+page faults"),
        ("voluntary_ctx_switches", r"(\d+)\s+voluntary context switches"),
        ("involuntary_ctx_switches", r"(\d+)\s+involuntary context switches"),
        ("instructions_retired", r"(\d+)\s+instructions retired"),
        ("cycles_elapsed", r"(\d+)\s+cycles elapsed"),
        ("peak_memory_footprint_bytes", r"(\d+)\s+peak memory footprint"),
    ):
        m = re.search(pat, s)
        if m:
            out[key] = int(m.group(1))
    if "peak_memory_footprint_bytes" in out:
        out["peak_memory_footprint_mb"] = round(out["peak_memory_footprint_bytes"] / (1024 * 1024), 1)
    return out or None


def _run_cmd(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None, timeout: float = 10.0) -> tuple[int, str, str]:
    try:
        p = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return p.returncode, p.stdout, p.stderr
    except Exception as exc:
        return 1, "", str(exc)


def collect_meta(repo: Path) -> dict[str, Any]:
    _, head, _ = _run_cmd(["git", "rev-parse", "--short", "HEAD"], cwd=repo)
    _, full_head, _ = _run_cmd(["git", "rev-parse", "HEAD"], cwd=repo)
    _, branch, _ = _run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo)
    _, dirty, _ = _run_cmd(["git", "status", "--porcelain"], cwd=repo)
    _, chip, _ = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
    _, mem_raw, _ = _run_cmd(["sysctl", "-n", "hw.memsize"])
    mem_gb = round(int(mem_raw.strip()) / (1024 ** 3), 1) if mem_raw.strip().isdigit() else None
    return dict(
        schema=SCHEMA,
        generated_at_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        git_head=head.strip() or "unknown",
        git_commit=full_head.strip() or "unknown",
        git_branch=branch.strip() or "unknown",
        git_dirty=bool(dirty.strip()),
        host=dict(
            platform=platform.platform(),
            machine=platform.machine(),
            chip=chip.strip() or "unknown",
            cpu_count=os.cpu_count(),
            memory_gb=mem_gb,
            python=platform.python_version(),
        ),
    )


# --------------------------------------------------------------------------- Mode: logs (Read-Only, ~1s)
def _inspect_run_archive_stream(tar_zst: Path) -> dict[str, Any]:
    """Stream-read manifest.json, trace/used-*.json, and trace/kernel.txt footer without touching disk."""
    info: dict[str, Any] = dict(
        run=tar_zst.name.removesuffix(".tar.zst"),
        archive_bytes=tar_zst.stat().st_size,
        mtime=tar_zst.stat().st_mtime,
    )
    p = subprocess.Popen(["zstd", "-dcq", str(tar_zst)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert p.stdout is not None
    created: float | None = None
    first_kernel_ts: float | None = None
    kernel_events = 0
    drops: int | None = None
    read_errors: int | None = None
    truncations: int | None = None
    trace_status: str | None = None
    used_stats: dict[str, Any] | None = None
    cli: str | None = None
    model: str | None = None

    try:
        with tarfile.open(fileobj=p.stdout, mode="r|") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                nm = m.name.lstrip("./")
                if nm == "manifest.json":
                    f = tf.extractfile(m)
                    if f is not None:
                        try:
                            man = json.loads(f.read().decode(errors="replace"))
                            created = man.get("created")
                            agents = (man.get("definition") or {}).get("agents") or {}
                            main_a = agents.get("main") if isinstance(agents, dict) else None
                            if isinstance(main_a, dict):
                                cli = main_a.get("cli")
                                model = main_a.get("model")
                        except Exception:
                            pass
                elif nm.startswith("trace/used-") and nm.endswith(".json"):
                    f = tf.extractfile(m)
                    if f is not None:
                        try:
                            used_stats = json.loads(f.read().decode(errors="replace"))
                        except Exception:
                            pass
                elif nm == "trace/kernel.txt":
                    f = tf.extractfile(m)
                    if f is not None:
                        for raw_line in f:
                            line = raw_line.decode(errors="replace").strip()
                            if not line:
                                continue
                            if first_kernel_ts is None and line[0].isdigit():
                                tok = line.split(" ", 1)[0]
                                if tok.isdigit() and len(tok) >= 18:
                                    first_kernel_ts = int(tok) / 1e9
                            if line[0].isdigit():
                                kernel_events += 1
                            elif line.startswith("DROPS "):
                                drops = int(line.split()[1])
                            elif line.startswith("READ_ERRORS "):
                                read_errors = int(line.split()[1])
                            elif line.startswith("TRUNCATIONS "):
                                truncations = int(line.split()[1])
                            elif line.startswith("TRACE_STATUS "):
                                trace_status = line.split(None, 1)[1]
    except Exception as exc:
        info["parse_error"] = str(exc)
    finally:
        try:
            p.stdout.close()
        except Exception:
            pass
        p.wait()

    if created is not None and first_kernel_ts is not None:
        dt = first_kernel_ts - float(created)
        if 0.0 <= dt <= 3600.0:
            info["boot_to_exec_s"] = round(dt, 3)
    if cli is not None:
        info["cli"] = cli
    if model is not None:
        info["model"] = model
    if isinstance(used_stats, dict):
        info["vm_memory_mb"] = used_stats.get("memory_mb")
        info["vm_cpu_seconds"] = round(float(used_stats["cpu_seconds"]), 3) if used_stats.get("cpu_seconds") is not None else None
        info["oom_kill"] = used_stats.get("oom_kill")
    if kernel_events > 0 or trace_status is not None:
        info["kernel_trace"] = dict(
            events=kernel_events,
            drops=drops,
            read_errors=read_errors,
            truncations=truncations,
            status=trace_status,
        )
    return info


def analyze_jobs_jsonl(jobs_path: Path) -> dict[str, Any]:
    if not jobs_path.is_file():
        return dict(present=False)
    inflight: dict[int, dict[str, Any]] = {}
    paired: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for line in jobs_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        etype = ev.get("event")
        key = ev.get("key")
        if etype == "invoke":
            inflight[key] = ev
        elif etype == "reply":
            inv = inflight.pop(key, None)
            if inv is not None:
                paired.append((inv, ev))

    overheads_ms: list[float] = []
    gaps_back_to_back_ms: list[float] = []
    gaps_same_caller_ms: list[float] = []
    gpu_utils_all: list[float] = []
    gpu_utils_ok: list[float] = []
    worker_gpu_utils_all: list[float] = []
    worker_gpu_utils_ok: list[float] = []
    mem_mb: list[float] = []
    total_wall_s = 0.0
    total_gpu_s = 0.0
    worker_gpu_s = 0.0
    total_cpu_s = 0.0
    failed_count = 0
    r1580_jobs: list[dict[str, Any]] = []
    turn_first_ms: list[float] = []
    turn_warm_ms: list[float] = []
    turn_oneshot_ms: list[float] = []
    turn_first_gpu_s: list[float] = []
    turn_warm_gpu_s: list[float] = []
    turn_oneshot_gpu_s: list[float] = []

    prev_rep: dict[str, Any] | None = None
    prev_caller: int | None = None

    for inv, rep in paired:
        wall_s = float(rep["time"]) - float(inv["time"])
        total_wall_s += max(0.0, wall_s)
        what = rep.get("what") if isinstance(rep.get("what"), dict) else {}
        cost = what.get("cost") if isinstance(what.get("cost"), dict) else {}
        exit_code = what.get("exit")
        if exit_code not in (0, None):
            failed_count += 1
        ms = what.get("ms")
        inv_what = inv.get("what") if isinstance(inv.get("what"), dict) else {}
        is_turn = inv_what.get("kind") == "turn"
        worker = what.get("worker") if isinstance(what.get("worker"), dict) else None
        is_worker_turn = is_turn and worker is not None
        if is_turn and isinstance(ms, (int, float)):
            if worker is None:
                turn_oneshot_ms.append(float(ms))
            elif worker.get("turn") == 1:
                turn_first_ms.append(float(ms))
            else:
                turn_warm_ms.append(float(ms))
        oh_ms: float | None = None
        if isinstance(ms, (int, float)):
            oh_ms = wall_s * 1000.0 - float(ms)
            if -1000.0 <= oh_ms <= 60000.0:
                overheads_ms.append(oh_ms)

        if prev_rep is not None:
            gap_ms = (float(inv["time"]) - float(prev_rep["time"])) * 1000.0
            if 0.0 <= gap_ms < 10000.0:
                gaps_back_to_back_ms.append(gap_ms)
            if prev_caller == inv.get("caller") and 0.0 <= gap_ms < 60000.0:
                gaps_same_caller_ms.append(gap_ms)

        gpu_s = cost.get("gpu_seconds")
        cpu_s = cost.get("cpu_seconds")
        m_mb = cost.get("memory_mb")
        # Keep 2s-polled (scripts + one-shot turns) and post-ack worker gpu_seconds strictly separate.
        if isinstance(gpu_s, (int, float)):
            g = float(gpu_s)
            if is_worker_turn:
                worker_gpu_s += g
                if worker.get("turn") == 1:
                    turn_first_gpu_s.append(g)
                else:
                    turn_warm_gpu_s.append(g)
            else:
                total_gpu_s += g
                if is_turn:
                    turn_oneshot_gpu_s.append(g)
        if isinstance(cpu_s, (int, float)):
            total_cpu_s += float(cpu_s)
        if isinstance(m_mb, (int, float)):
            mem_mb.append(float(m_mb))

        util_pct: float | None = None
        if isinstance(gpu_s, (int, float)) and isinstance(ms, (int, float)) and ms > 0:
            util_pct = 100.0 * float(gpu_s) / (float(ms) / 1000.0)
            if is_worker_turn:
                worker_gpu_utils_all.append(util_pct)
                if exit_code == 0:
                    worker_gpu_utils_ok.append(util_pct)
            else:
                gpu_utils_all.append(util_pct)
                if exit_code == 0:
                    gpu_utils_ok.append(util_pct)

        if inv.get("caller") == 1580:
            args = (inv.get("what") or {}).get("args") if isinstance(inv.get("what"), dict) else []
            instr = cost.get("instructions")
            cyc = cost.get("cycles")
            ipc = (float(instr) / float(cyc)) if (isinstance(instr, (int, float)) and isinstance(cyc, (int, float)) and cyc > 0) else None
            job_s = (float(ms) / 1000.0) if isinstance(ms, (int, float)) else wall_s
            gap_from_prev_ms = None
            if prev_rep is not None and prev_caller == 1580:
                gap_from_prev_ms = round((float(inv["time"]) - float(prev_rep["time"])) * 1000.0, 2)
            r1580_jobs.append(
                dict(
                    args=args,
                    checkpoint=args[0] if args else "unknown",
                    exit=exit_code,
                    wall_s=round(wall_s, 3),
                    job_ms=ms,
                    collector_overhead_ms=round(oh_ms, 2) if oh_ms is not None else None,
                    inter_job_gap_ms=gap_from_prev_ms,
                    gpu_s=round(float(gpu_s), 3) if isinstance(gpu_s, (int, float)) else None,
                    off_gpu_s=round(job_s - float(gpu_s), 3) if isinstance(gpu_s, (int, float)) else None,
                    gpu_util_pct=round(util_pct, 2) if util_pct is not None else None,
                    cpu_s=round(float(cpu_s), 3) if isinstance(cpu_s, (int, float)) else None,
                    memory_mb=m_mb,
                    instructions=instr,
                    cycles=cyc,
                    ipc=round(ipc, 3) if ipc is not None else None,
                    returned_kb=(what.get("bytes") or 0) >> 10,
                )
            )

        prev_rep = rep
        prev_caller = inv.get("caller")

    inflight_list = [
        dict(
            caller=f"r{e['caller']:04d}",
            args=(e.get("what") or {}).get("args") if isinstance(e.get("what"), dict) else None,
            started_at=e.get("time"),
        )
        for e in inflight.values()
    ]

    out = dict(
        present=True,
        completed_jobs=len(paired),
        failed_jobs=failed_count,
        inflight_jobs=inflight_list,
        total_wall_hours=round(total_wall_s / 3600.0, 3),
        total_gpu_hours=round(total_gpu_s / 3600.0, 3),
        total_cpu_hours=round(total_cpu_s / 3600.0, 3),
        collector_overhead_ms=summarize_series(overheads_ms, digits=2),
        inter_job_gap_back_to_back_ms=summarize_series(gaps_back_to_back_ms, digits=2),
        inter_job_gap_same_caller_ms=summarize_series(gaps_same_caller_ms, digits=2),
        gpu_util_pct=summarize_series(gpu_utils_ok or gpu_utils_all, digits=2),
        gpu_util_pct_all_jobs=summarize_series(gpu_utils_all, digits=2),
        inkling_peak_memory_mb=summarize_series(mem_mb, digits=1),
        r1580_jobs=r1580_jobs,
    )
    if turn_first_ms or turn_warm_ms or turn_oneshot_ms:
        out["turn_jobs"] = dict(
            oneshot_ms=summarize_series(turn_oneshot_ms, digits=1),
            worker_turn1_ms=summarize_series(turn_first_ms, digits=1),
            worker_warm_ms=summarize_series(turn_warm_ms, digits=1),
            oneshot_gpu_s=summarize_series(turn_oneshot_gpu_s, digits=3),
            worker_turn1_gpu_s=summarize_series(turn_first_gpu_s, digits=3),
            worker_warm_gpu_s=summarize_series(turn_warm_gpu_s, digits=3),
            worker_gpu_util_pct=summarize_series(worker_gpu_utils_ok or worker_gpu_utils_all, digits=2),
            worker_gpu_hours=round(worker_gpu_s / 3600.0, 4),
            oneshot_turn_gpu_hours=round(sum(turn_oneshot_gpu_s) / 3600.0, 4),
        )
    return out


def analyze_journal_jsonl(journal_path: Path) -> dict[str, Any]:
    if not journal_path.is_file():
        return dict(present=False)
    comp_mem: list[float] = []
    comp_cpu: list[float] = []
    comp_wall: list[float] = []
    comp_swap: list[float] = []
    comp_write: list[float] = []

    agent_mem: list[float] = []
    agent_cpu: list[float] = []
    agent_wall: list[float] = []
    agent_swap: list[float] = []

    for line in journal_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        unit = str(r.get("UNIT", ""))
        mem_mb = int(r.get("MEMORY_PEAK", 0) or 0) / (1024 * 1024)
        cpu_s = int(r.get("CPU_USAGE_NSEC", 0) or 0) / 1e9
        swap_mb = int(r.get("MEMORY_SWAP_PEAK", 0) or 0) / (1024 * 1024)
        write_mb = int(r.get("IO_METRIC_WRITE_BYTES", 0) or 0) / (1024 * 1024)
        msg = str(r.get("MESSAGE", ""))
        wall_s = parse_systemd_duration(msg.split(" over ")[-1].split(" wall")[0]) if " over " in msg else None

        if unit.startswith("computer@"):
            comp_mem.append(mem_mb)
            comp_cpu.append(cpu_s)
            comp_swap.append(swap_mb)
            comp_write.append(write_mb)
            if wall_s is not None:
                comp_wall.append(wall_s)
        elif unit.startswith("agent-"):
            agent_mem.append(mem_mb)
            agent_cpu.append(cpu_s)
            agent_swap.append(swap_mb)
            if wall_s is not None:
                agent_wall.append(wall_s)

    return dict(
        present=True,
        computers=dict(
            count=len(comp_mem),
            peak_memory_mb=summarize_series(comp_mem, digits=1),
            cpu_seconds=summarize_series(comp_cpu, digits=2),
            wall_seconds=summarize_series(comp_wall, digits=2),
            written_mb=summarize_series(comp_write, digits=2),
            swap_peak_max_mb=round(max(comp_swap), 2) if comp_swap else 0.0,
        ),
        agents=dict(
            count=len(agent_mem),
            peak_memory_mb=summarize_series(agent_mem, digits=1),
            cpu_seconds=summarize_series(agent_cpu, digits=2),
            wall_seconds=summarize_series(agent_wall, digits=2),
            swap_peak_max_mb=round(max(agent_swap), 2) if agent_swap else 0.0,
        ),
    )


def analyze_machines_jsonl(machines_path: Path) -> dict[str, Any]:
    if not machines_path.is_file():
        return dict(present=False)
    rows: list[dict[str, Any]] = []
    for line in machines_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    if len(rows) < 2:
        return dict(present=True, samples=len(rows))
    a, b = rows[0], rows[-1]
    span_h = (float(b["time"]) - float(a["time"])) / 3600.0
    m0, m1 = a["minisforum"], b["minisforum"]
    busy_pct = 100.0 * (m1["busy"] - m0["busy"]) / max(1, m1["all"] - m0["all"])
    mac_gpu = [float(r["mac"].get("gpu_percent") or 0.0) for r in rows]
    mac_gpu_gb = [float(r["mac"].get("gpu_mb") or 0.0) / 1024.0 for r in rows]
    return dict(
        present=True,
        samples=len(rows),
        span_hours=round(span_h, 2),
        minisforum=dict(
            cpu_busy_pct=round(busy_pct, 1),
            min_free_gb=round(min(r["minisforum"]["free_mb"] for r in rows) / 1024.0, 2),
            psi_cpu_stall_s=round((m1["stalled_us"]["cpu"] - m0["stalled_us"]["cpu"]) / 1e6, 2),
            psi_memory_stall_s=round((m1["stalled_us"]["memory"] - m0["stalled_us"]["memory"]) / 1e6, 2),
            psi_io_stall_s=round((m1["stalled_us"]["io"] - m0["stalled_us"]["io"]) / 1e6, 2),
        ),
        mac=dict(
            avg_gpu_pct=round(statistics.fmean(mac_gpu), 1),
            over_half_busy_pct=round(100.0 * sum(1 for x in mac_gpu if x > 50.0) / len(mac_gpu), 1),
            max_gpu_gb=round(max(mac_gpu_gb), 2),
            min_free_pct=min(int(r["mac"].get("free_percent") or 100) for r in rows),
        ),
    )


def analyze_runs_corpus(runs_dir: Path, sample_n: int = 12) -> dict[str, Any]:
    if not runs_dir.is_dir():
        return dict(present=False)
    entries: list[tuple[float, int, Path]] = []
    with os.scandir(runs_dir) as it:
        for ent in it:
            if ent.name.startswith("r") and ent.name.endswith(".tar.zst") and ent.is_file():
                st = ent.stat()
                entries.append((st.st_mtime, st.st_size, Path(ent.path)))
    if not entries:
        return dict(present=True, count=0)

    sizes_kb = [sz / 1024.0 for _, sz, _ in entries]
    total_mb = sum(sz for _, sz, _ in entries) / (1024 * 1024)
    max_entry = max(entries, key=lambda t: t[1])

    # Sample the N most recent archives (always ensuring r1580.tar.zst is included if present).
    entries.sort(key=lambda t: t[0], reverse=True)
    sample_paths = [p for _, _, p in entries[:sample_n]]
    r1580_path = runs_dir / "r1580.tar.zst"
    if r1580_path.is_file() and r1580_path not in sample_paths:
        sample_paths.append(r1580_path)

    sampled = [_inspect_run_archive_stream(p) for p in sample_paths]
    vm_mems = [float(x["vm_memory_mb"]) for x in sampled if x.get("vm_memory_mb") is not None]
    vm_cpus = [float(x["vm_cpu_seconds"]) for x in sampled if x.get("vm_cpu_seconds") is not None]
    boots_all = [float(x["boot_to_exec_s"]) for x in sampled if x.get("boot_to_exec_s") is not None]
    boots_shell = [
        float(x["boot_to_exec_s"])
        for x in sampled
        if x.get("boot_to_exec_s") is not None and x.get("cli") == "shell"
    ]
    ooms = sum(int(x.get("oom_kill") or 0) for x in sampled)
    drops = sum(int((x.get("kernel_trace") or {}).get("drops") or 0) for x in sampled)
    read_errs = sum(int((x.get("kernel_trace") or {}).get("read_errors") or 0) for x in sampled)
    r1580_archive = next((x for x in sampled if x["run"] == "r1580"), None)

    return dict(
        present=True,
        count=len(entries),
        total_compressed_mb=round(total_mb, 2),
        archive_size_kb=summarize_series(sizes_kb, digits=2),
        largest_archive=dict(name=max_entry[2].name, size_mb=round(max_entry[1] / (1024 * 1024), 2)),
        recent_sample_count=len(sampled),
        recent_sample_vm_memory_mb=summarize_series(vm_mems, digits=1),
        recent_sample_vm_cpu_seconds=summarize_series(vm_cpus, digits=3),
        recent_sample_shell_boot_to_exec_s=summarize_series(boots_shell, digits=3),
        recent_sample_first_exec_s=summarize_series(boots_all, digits=3),
        recent_sample_oom_kills=ooms,
        recent_sample_ebpf_drops=drops,
        recent_sample_ebpf_read_errors=read_errs,
        r1580_archive=r1580_archive,
        recent_sample_runs=[
            {
                k: x[k]
                for k in ("run", "archive_bytes", "cli", "model", "boot_to_exec_s", "vm_memory_mb", "vm_cpu_seconds", "oom_kill", "kernel_trace")
                if k in x
            }
            for x in sampled
        ],
    )


def run_mode_logs(repo: Path, sample_n: int = 12) -> dict[str, Any]:
    t0 = time.perf_counter()
    data_dir = repo / "data"
    jobs = analyze_jobs_jsonl(data_dir / "jobs" / "jobs.jsonl")
    runs = analyze_runs_corpus(data_dir / "runs", sample_n=sample_n)
    journal = analyze_journal_jsonl(data_dir / "work" / "journal.jsonl")
    machines = analyze_machines_jsonl(data_dir / "work" / "machines.jsonl")

    cost_file = data_dir / "jobs" / "cost"
    cost_parsed = None
    if cost_file.is_file():
        cost_parsed = parse_rusage_cost_file(cost_file.read_text(encoding="utf-8", errors="replace"))

    used_snapshot = None
    used_file = data_dir / "used.json"
    if used_file.is_file():
        try:
            used_snapshot = json.loads(used_file.read_text(encoding="utf-8"))
        except Exception:
            used_snapshot = None

    # Consolidate r1580 breakdown from jobs.jsonl + r1580.tar.zst + cost file if matching.
    r1580_summary = dict(
        jobs=jobs.get("r1580_jobs", []),
        archive=runs.get("r1580_archive"),
        live_cost_file=cost_parsed if cost_parsed is not None else "empty_or_in_flight",
    )

    elapsed = round(time.perf_counter() - t0, 3)
    return dict(
        **collect_meta(repo),
        mode="logs",
        elapsed_sec=elapsed,
        jobs=jobs,
        runs=runs,
        journal=journal,
        machines=machines,
        r1580=r1580_summary,
        subscriptions=used_snapshot,
    )


# --------------------------------------------------------------------------- Mode: local (Pure Mac CPU + APFS CoW)
def _bench_apfs_cow_temp(size_mb: int = 100, reps: int = 5, parent_dir: Path | None = None) -> dict[str, Any]:
    """Create a real non-sparse file in TemporaryDirectory, time APFS `cp -c` clones, RAII-clean."""
    with tempfile.TemporaryDirectory(prefix="rsc-bench-cow-", dir=str(parent_dir) if parent_dir else None) as td:
        root = Path(td)
        src = root / f"src_{size_mb}mb.bin"
        chunk = (bytes(range(256)) * 4096)  # 1 MiB non-zero pattern so APFS allocates real extents
        t_write0 = time.perf_counter()
        with src.open("wb") as f:
            for i in range(size_mb):
                f.write(chunk)
            f.flush()
            os.fsync(f.fileno())
        write_ms = (time.perf_counter() - t_write0) * 1000.0
        src_size = src.stat().st_size
        assert src_size == size_mb * 1024 * 1024

        clone_ms: list[float] = []
        for i in range(reps):
            dst = root / f"clone_{i}.bin"
            t0 = time.perf_counter()
            r = subprocess.run(["/bin/cp", "-c", str(src), str(dst)], capture_output=True, text=True)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if r.returncode != 0:
                return dict(ok=False, error=r.stderr.strip(), size_mb=size_mb)
            assert dst.stat().st_size == src_size
            clone_ms.append(dt_ms)
            dst.unlink()

        return dict(
            ok=True,
            size_mb=size_mb,
            source_write_ms=round(write_ms, 2),
            clone_ms=summarize_series(clone_ms, digits=3),
            samples_ms=[round(x, 3) for x in clone_ms],
        )


def _bench_apfs_cow_file(src_path: Path, reps: int = 3) -> dict[str, Any]:
    """Time APFS `cp -c` clone of an existing read-only file (e.g. Base safetensors) into same-volume temp dir."""
    if not src_path.is_file():
        return dict(ok=False, error=f"file not found: {src_path}")
    # Stage temp dir under REPO/data (same APFS volume as data/inkling checkpoints) and auto-clean via RAII.
    stage_parent = REPO / "data"
    if not stage_parent.is_dir():
        stage_parent = src_path.parent
    src_size = src_path.stat().st_size
    with tempfile.TemporaryDirectory(prefix=".bench-weights-cow-", dir=str(stage_parent)) as td:
        root = Path(td)
        clone_ms: list[float] = []
        for i in range(reps):
            dst = root / f"weights_clone_{i}.safetensors"
            t0 = time.perf_counter()
            r = subprocess.run(["/bin/cp", "-c", str(src_path), str(dst)], capture_output=True, text=True)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if r.returncode != 0:
                return dict(ok=False, path=str(src_path), error=r.stderr.strip())
            assert dst.stat().st_size == src_size
            clone_ms.append(dt_ms)
            dst.unlink()
    return dict(
        ok=True,
        path=str(src_path),
        size_gb=round(src_size / (1024 ** 3), 3),
        clone_ms=summarize_series(clone_ms, digits=3),
        samples_ms=[round(x, 3) for x in clone_ms],
    )


def _tool_env() -> dict[str, str]:
    """Build subprocess env with ~/.local/bin and ~/.cargo/bin (plus /Users/engineer fallbacks) prepended."""
    env = dict(os.environ)
    preferred = [
        "/Users/engineer/.local/bin",
        "/Users/engineer/.cargo/bin",
        str(Path.home() / ".local" / "bin"),
        str(Path.home() / ".cargo" / "bin"),
    ]
    existing = [p for p in env.get("PATH", "").split(":") if p]
    seen: set[str] = set()
    ordered: list[str] = []
    for p in preferred + existing:
        if p and p not in seen:
            seen.add(p)
            ordered.append(p)
    env["PATH"] = ":".join(ordered)
    return env


def _pgrep_sandbox_blocked() -> bool:
    """Detect macOS sandbox environments where `/usr/bin/pgrep` cannot read the process list."""
    if not Path("/usr/bin/pgrep").is_file():
        return False
    rc, _, _ = _run_cmd(["/usr/bin/pgrep", "-f", "__rsc_bench_pgrep_probe_nonexistent__"], timeout=5.0)
    return rc not in (0, 1)


def _verus_runnable(env: dict[str, str]) -> bool:
    """Return True iff `cargo verus --version` executes cleanly in the current environment."""
    rc, _, _ = _run_cmd(["cargo", "verus", "--version"], env=env, timeout=10.0)
    return rc == 0


def _time_command(label: str, cmd: list[str], cwd: Path, env: dict[str, str] | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    combined = p.stdout + "\n" + p.stderr
    info: dict[str, Any] = dict(
        label=label,
        cmd=" ".join(cmd),
        ok=(p.returncode == 0),
        exit_code=p.returncode,
        wall_s=round(dt, 3),
    )
    # Extract standard Rust / Verus / mutant / inkling test counts when present.
    passed = sum(int(m) for m in re.findall(r"test result: ok\. (\d+) passed;", combined))
    if passed:
        info["tests_passed"] = passed
    mut_parts = re.findall(r"^\s+(\d+)/(\d+)\s+in\s+", combined, re.M)
    if mut_parts:
        info["mutants_rejected"] = sum(int(a) for a, _ in mut_parts)
        info["mutants_planted"] = sum(int(b) for _, b in mut_parts)
    m_verus = re.search(r"verification results::\s*(\d+)\s+verified,\s*(\d+)\s+errors", combined)
    if m_verus:
        info["verus_verified"] = int(m_verus.group(1))
        info["verus_errors"] = int(m_verus.group(2))
    if label == "system_tests_inkling":
        ink_ok = len(re.findall(r"^ok\s+", combined, re.M))
        ink_wrong = len(re.findall(r"^WRONG\s+", combined, re.M))
        if ink_ok or ink_wrong:
            info["checks_ok"] = ink_ok
            info["checks_wrong"] = ink_wrong
    if p.returncode != 0:
        info["stderr_tail"] = p.stderr[-1000:]
    return info


def run_mode_local(
    repo: Path,
    quick: bool = False,
    base_weights: Path | None = None,
    skip_gpu: bool = False,
    sandbox_safe: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    env = _tool_env()
    sandbox_safe_auto = False
    if not sandbox_safe and _pgrep_sandbox_blocked():
        sandbox_safe = True
        sandbox_safe_auto = True

    sys_dir = repo / "system"
    results: dict[str, Any] = {}

    # 1. APFS CoW 100 MB clone latency
    cow_parent = (repo / "data") if (repo / "data").is_dir() else None
    results["apfs_cow_100mb"] = _bench_apfs_cow_temp(size_mb=100, reps=5, parent_dir=cow_parent)

    # Optional: APFS CoW clone of Base safetensors weights
    if base_weights is not None:
        results["apfs_cow_base_weights"] = _bench_apfs_cow_file(base_weights, reps=3)

    if sandbox_safe:
        # 2. Sandbox-safe cargo test suite (skips pgrep-dependent lab-collect tests)
        results["cargo_test_core"] = _time_command(
            "cargo_test_core",
            ["cargo", "test", "--release", "-p", "rules", "-p", "lab-primitives", "-p", "lab-guest", "-p", "lab-host"],
            cwd=sys_dir,
            env=env,
        )
        results["cargo_test_engine_lib"] = _time_command(
            "cargo_test_engine_lib",
            ["cargo", "test", "--release", "-p", "lab-engine", "--lib"],
            cwd=sys_dir,
            env=env,
        )
        results["cargo_test_collect_sandbox"] = _time_command(
            "cargo_test_collect_sandbox",
            [
                "cargo",
                "test",
                "--release",
                "-p",
                "lab-collect",
                "--",
                "--skip",
                "crash_tests",
                "--skip",
                "once_mode_propagates",
                "--skip",
                "run_inkling_turn_rejects",
            ],
            cwd=sys_dir,
            env=env,
        )

        if not quick:
            # 3. The 31 live host+collector non-pgrep mutants + 3 self-checks
            env_mut = dict(env, LAB_MUTANTS_ONLY=SANDBOX_SAFE_MUTANTS)
            results["cargo_test_mutants"] = _time_command(
                "cargo_test_mutants",
                ["cargo", "test", "--release", "-p", "lab-engine", "--test", "mutants", "--", "--nocapture"],
                cwd=sys_dir,
                env=env_mut,
            )

            # 4. Run Verus only if binary is accessible inside this sandbox
            if _verus_runnable(env):
                results["cargo_verus_verify"] = _time_command(
                    "cargo_verus_verify",
                    ["cargo", "verus", "verify", "-p", "rules"],
                    cwd=sys_dir,
                    env=env,
                )
            else:
                results["cargo_verus_verify"] = dict(
                    label="cargo_verus_verify",
                    ok=True,
                    skipped=True,
                    reason="cargo-verus unavailable or blocked by sandbox",
                )
    else:
        # 2. Full unsandboxed cargo workspace release tests
        results["cargo_test_workspace"] = _time_command(
            "cargo_test_workspace",
            ["cargo", "test", "--release", "--workspace"],
            cwd=sys_dir,
            env=env,
        )

        # 3. Mac sandbox + collector inkling regression tests (contains a tiny 3x3 MLX GPU check; skip with --no-gpu)
        if not skip_gpu:
            results["system_tests_inkling"] = _time_command(
                "system_tests_inkling",
                [sys.executable, str(sys_dir / "tests" / "inkling.py")],
                cwd=repo,
                env=env,
            )

        if not quick:
            # 4. Full mutant suite with Verus enabled
            env_mut = dict(env, LAB_MUTANTS_VERUS="1")
            results["cargo_test_mutants"] = _time_command(
                "cargo_test_mutants",
                ["cargo", "test", "--release", "-p", "lab-engine", "--test", "mutants", "--", "--nocapture"],
                cwd=sys_dir,
                env=env_mut,
            )

            # 5. Verus formal verification of rules crate
            results["cargo_verus_verify"] = _time_command(
                "cargo_verus_verify",
                ["cargo", "verus", "verify", "-p", "rules"],
                cwd=sys_dir,
                env=env,
            )

    elapsed = round(time.perf_counter() - t0, 3)
    return dict(
        **collect_meta(repo),
        mode="local",
        quick=quick,
        sandbox_safe=sandbox_safe,
        sandbox_safe_auto_detected=sandbox_safe_auto,
        no_gpu=skip_gpu,
        elapsed_sec=elapsed,
        local=results,
    )


# --------------------------------------------------------------------------- Mode: fanout (16-VM Fan-Out Harness)
def canonical_computer_id(defn: dict[str, Any]) -> str:
    """16-hex content-addressed ID matching `lab_primitives::schema::computer_id` and `lib/default.nix`."""
    raw = json.dumps(defn, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def build_fanout_plan(
    count: int = 16,
    *,
    tag: str | None = None,
    memory_gb: int = 1,
    processors: int = 2,
    disk_gb: int = 1,
    minutes: int = 5,
) -> dict[str, Any]:
    """Construct a reproducible N-VM shell fan-out plan (apples-to-apples with the README 8.6 s row).

    Each computer gets a distinct `sample` (1..count) and a shared unique `work.bench_tag` so every
    benchmark run builds fresh disks via `make@` rather than reusing cached runs.
    """
    if count < 1 or count > 64:
        raise ValueError(f"fanout count must be in 1..=64, got {count}")
    bench_tag = tag or f"fanout-{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    computers: dict[str, dict[str, Any]] = {}
    for sample in range(1, count + 1):
        defn = {
            "agents": {
                "main": {
                    "cli": "shell",
                    "effort": "none",
                    "model": "none",
                    "requests": ["true"],
                }
            },
            "conversation": False,
            "disk": int(disk_gb),
            "inherits": None,
            "inkling": 0,
            "memory": int(memory_gb),
            "minutes": int(minutes),
            "network": "none",
            "processors": int(processors),
            "sample": sample,
            "work": {"bench_tag": bench_tag},
        }
        cid = canonical_computer_id(defn)
        computers[cid] = defn
    assert len(computers) == count, "duplicate computer IDs in fan-out plan"
    plan_id = canonical_computer_id(computers)
    return {
        "name": f"bench-fanout-{count}",
        "id": plan_id,
        "computers": computers,
        "bench_tag": bench_tag,
        "vm_memory_budget_mb_total": count * (int(memory_gb) * 1024 + 512),
    }


def summarize_fanout_observations(raw: dict[str, Any]) -> dict[str, Any]:
    """Aggregate per-VM fan-out observations into apples-to-apples timing milestones."""
    count = int(raw["count"])
    vms = list(raw.get("vms") or [])
    created_s = sorted(float(v["created_s"]) for v in vms if v.get("created_s") is not None)
    first_ask_s = sorted(float(v["first_ask_s"]) for v in vms if v.get("first_ask_s") is not None)
    finished_s = sorted(float(v["finished_s"]) for v in vms if v.get("finished_s") is not None)
    create_to_ask_s = [
        max(0.0, float(v["first_ask_s"]) - float(v["created_s"]))
        for v in vms
        if v.get("created_s") is not None and v.get("first_ask_s") is not None
    ]
    boot_to_exec_s = [
        float(v["boot_to_exec_s"])
        for v in vms
        if v.get("boot_to_exec_s") is not None and 0.0 <= float(v["boot_to_exec_s"]) <= 3600.0
    ]
    wave1_idx = min(8, len(first_ask_s)) - 1
    return dict(
        ok=bool(raw.get("ok", False)) and len(first_ask_s) == count,
        count=count,
        plan_id=raw.get("plan_id"),
        bench_tag=raw.get("bench_tag"),
        pre_existing_active_computers=raw.get("pre_existing_active_computers"),
        lab_slice_memory_max_mb=raw.get("lab_slice_memory_max_mb"),
        observed_created=len(created_s),
        observed_first_ask=len(first_ask_s),
        observed_finished=len(finished_s),
        to_first_ask_first_s=round(first_ask_s[0], 3) if first_ask_s else None,
        to_first_ask_wave1_s=round(first_ask_s[wave1_idx], 3) if first_ask_s and wave1_idx >= 0 else None,
        to_first_ask_p50_s=round(float(quantile(first_ask_s, 0.5)), 3) if first_ask_s else None,
        to_first_ask_all_s=round(first_ask_s[-1], 3) if len(first_ask_s) == count else None,
        to_all_created_s=round(created_s[-1], 3) if len(created_s) == count else None,
        to_all_finished_s=round(finished_s[-1], 3) if len(finished_s) == count else None,
        to_plan_complete_s=round(float(raw["plan_complete_s"]), 3) if raw.get("plan_complete_s") is not None else None,
        per_vm_create_to_ask_s=summarize_series(create_to_ask_s, digits=3),
        per_vm_boot_to_exec_s=summarize_series(boot_to_exec_s, digits=3),
        discarded_runs=bool(raw.get("discarded_runs", False)),
        runs=sorted(str(v["run"]) for v in vms if v.get("run")),
        error=raw.get("error"),
    )


_REMOTE_FANOUT_SCRIPT = r"""import io, json, os, subprocess, sys, tarfile, time
from pathlib import Path

payload = json.loads(sys.stdin.read())
plan_json = json.dumps({"name": payload["name"], "id": payload["id"], "computers": payload["computers"]})
target_ids = set(payload["computers"].keys())
plan_id = payload["id"]
count = len(target_ids)
keep_runs = bool(payload.get("keep_runs", False))
timeout_s = float(payload.get("timeout_s", 180.0))
lab_cmd = ["sudo", "-n", payload.get("lab_bin", "/run/current-system/sw/bin/lab")]
runs_root = Path("/srv/lab/runs")
plans_root = Path("/srv/lab/plans")

def sh(cmd, inp=None):
    return subprocess.run(cmd, input=inp, capture_output=True, text=True)

sl = sh(["systemctl", "show", "-P", "MemoryMax", "lab.slice"])
lab_slice_mb = (int(sl.stdout.strip()) >> 20) if sl.returncode == 0 and sl.stdout.strip().isdigit() else None
pre_active = len([p for p in Path("/run/lab").iterdir() if p.is_dir()]) if Path("/run/lab").is_dir() else 0

t0_wall = time.time()
t0 = time.monotonic()
vms = {}
seen_dirs = set()
for ent in runs_root.iterdir():
    if ent.name.startswith("r"):
        seen_dirs.add(ent.name)

error = None
plan_complete_s = None
discarded = False
try:
    sub = sh(lab_cmd + ["run"], inp=plan_json)
    if sub.returncode != 0:
        raise RuntimeError(f"lab run failed ({sub.returncode}): {sub.stderr.strip()}")
    deadline = t0 + timeout_s
    while time.monotonic() < deadline:
        for ent in runs_root.iterdir():
            name = ent.name
            if not name.startswith("r") or name in seen_dirs:
                continue
            mf = ent / "manifest.json"
            if not mf.is_file():
                continue
            try:
                m = json.loads(mf.read_text(encoding="utf-8"))
            except Exception:
                continue
            seen_dirs.add(name)
            cid = m.get("id")
            if cid in target_ids and cid not in vms:
                st_m = mf.stat()
                vms[cid] = {
                    "cid": cid,
                    "run": name,
                    "dir": str(ent),
                    "created_epoch": float(m.get("created") or st_m.st_mtime),
                    "created_s": max(0.0, st_m.st_mtime - t0_wall),
                    "first_ask_s": None,
                    "finished_s": None,
                    "boot_to_exec_s": None,
                }
        plan_on = (plans_root / f"{plan_id}.on").exists()
        if not plan_on and len(vms) == count:
            st = sh(["systemctl", "-q", "is-active", f"plan@{plan_id}"])
            if st.returncode != 0:
                plan_complete_s = time.monotonic() - t0
                break
        time.sleep(0.025)
    else:
        error = f"timeout after {timeout_s}s ({len(vms)}/{count} created)"

    # Read exact timestamps from sealed run archives via passwordless `lab archive <run>`
    # (trace/ and conversations/ are owned by agents:agents, not world-readable by engineer).
    for v in vms.values():
        ar = subprocess.run(lab_cmd + ["archive", v["run"]], capture_output=True)
        if ar.returncode != 0:
            continue
        dec = subprocess.run(["zstd", "-dc"], input=ar.stdout, capture_output=True)
        if dec.returncode != 0:
            continue
        with tarfile.open(fileobj=io.BytesIO(dec.stdout)) as tf:
            prompt_mtime = None
            exit_mtime = None
            first_k_ns = None
            last_k_ns = None
            for ti in tf.getmembers():
                nm = ti.name.lstrip("./")
                if nm.endswith("conversations/main/1-prompt.txt"):
                    prompt_mtime = float(ti.mtime)
                elif nm.endswith("trace/main/main-1.exit"):
                    exit_mtime = float(ti.mtime)
                elif nm.endswith("trace/kernel.txt"):
                    f = tf.extractfile(ti)
                    if f is not None:
                        for line in f.read().decode("utf-8", errors="replace").splitlines():
                            if line and line[0].isdigit():
                                tok = line.split(" ", 1)[0]
                                if tok.isdigit() and len(tok) >= 18:
                                    ns = int(tok)
                                    if first_k_ns is None:
                                        first_k_ns = ns
                                    last_k_ns = ns
            if first_k_ns is not None:
                v["first_ask_s"] = max(0.0, first_k_ns / 1e9 - t0_wall)
                v["boot_to_exec_s"] = round(first_k_ns / 1e9 - v["created_epoch"], 3)
            elif prompt_mtime is not None:
                v["first_ask_s"] = max(0.0, prompt_mtime - t0_wall)
            if last_k_ns is not None:
                v["finished_s"] = max(0.0, last_k_ns / 1e9 - t0_wall)
            elif exit_mtime is not None:
                v["finished_s"] = max(0.0, exit_mtime - t0_wall)
except Exception as exc:
    error = str(exc)
finally:
    if not keep_runs:
        if (plans_root / f"{plan_id}.on").exists():
            sh(lab_cmd + ["cancel", plan_id])
        all_ok = True
        for v in vms.values():
            r = sh(lab_cmd + ["discard", v["run"]])
            if r.returncode != 0:
                all_ok = False
        discarded = all_ok and bool(vms)

out = {
    "ok": error is None and plan_complete_s is not None,
    "count": count,
    "plan_id": plan_id,
    "bench_tag": payload.get("bench_tag"),
    "pre_existing_active_computers": pre_active,
    "lab_slice_memory_max_mb": lab_slice_mb,
    "plan_complete_s": plan_complete_s,
    "discarded_runs": discarded,
    "error": error,
    "vms": [{k: v[k] for k in ("cid", "run", "created_s", "first_ask_s", "finished_s", "boot_to_exec_s")} for v in vms.values()],
}
print(json.dumps(out))
"""


def run_mode_fanout(
    repo: Path,
    *,
    count: int = 16,
    go: bool = False,
    remote: str = "minis",
    keep_runs: bool = False,
    tag: str | None = None,
    timeout_s: float = 180.0,
    from_raw: Path | None = None,
) -> dict[str, Any]:
    """Preview (default) or run (`--go`) a reproducible N-VM fan-out benchmark on `minis`."""
    t0 = time.perf_counter()
    if from_raw is not None:
        raw = json.loads(from_raw.read_text(encoding="utf-8"))
        summary = summarize_fanout_observations(raw)
        return dict(
            **collect_meta(repo),
            mode="fanout",
            dry_run=False,
            remote=str(from_raw),
            elapsed_sec=round(time.perf_counter() - t0, 3),
            fanout=summary,
        )

    plan = build_fanout_plan(count=count, tag=tag)
    if not go:
        return dict(
            **collect_meta(repo),
            mode="fanout",
            dry_run=True,
            remote=remote,
            elapsed_sec=round(time.perf_counter() - t0, 3),
            fanout_preview=dict(
                count=count,
                plan_id=plan["id"],
                bench_tag=plan["bench_tag"],
                vm_memory_budget_mb_total=plan["vm_memory_budget_mb_total"],
                keep_runs=keep_runs,
                computer_ids=sorted(plan["computers"].keys()),
                command=f"python3 system/hosts/mac/bench.py --mode fanout --count {count} --go --out fanout.json",
            ),
        )

    wire_payload = dict(
        name=plan["name"],
        id=plan["id"],
        computers=plan["computers"],
        bench_tag=plan["bench_tag"],
        keep_runs=keep_runs,
        timeout_s=timeout_s,
    )
    script_b64 = base64.b64encode(_REMOTE_FANOUT_SCRIPT.encode("utf-8")).decode("ascii")
    remote_cmd = (
        'PY=$(command -v python3 || ls -1 /nix/store/*-python3-3.*/bin/python3 2>/dev/null | head -n 1); '
        f'exec "$PY" -c \'import base64; exec(base64.b64decode("{script_b64}").decode())\''
    )
    proc = subprocess.run(
        ["/usr/bin/ssh", "-o", "BatchMode=yes", remote, remote_cmd],
        input=json.dumps(wire_payload),
        capture_output=True,
        text=True,
        timeout=timeout_s + 60.0,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"remote fan-out benchmark failed ({proc.returncode}): {proc.stderr.strip()}")
    last_json = next((ln for ln in reversed(proc.stdout.splitlines()) if ln.strip().startswith("{")), None)
    if last_json is None:
        raise RuntimeError(f"remote fan-out benchmark emitted no JSON: {proc.stdout[-500:]}")
    raw = json.loads(last_json)
    summary = summarize_fanout_observations(raw)
    return dict(
        **collect_meta(repo),
        mode="fanout",
        dry_run=False,
        remote=remote,
        elapsed_sec=round(time.perf_counter() - t0, 3),
        fanout=summary,
    )


def format_fanout_summary(rep: dict[str, Any]) -> str:
    if rep.get("dry_run"):
        pv = rep["fanout_preview"]
        return "\n".join([
            f"=== rsc bench --mode fanout (DRY RUN — pass --go to execute on {rep['remote']}) | HEAD={rep['git_head']} ===",
            f"  plan_id            : {pv['plan_id']} ({pv['count']} shell VMs, bench_tag={pv['bench_tag']})",
            f"  lab.slice budget   : {pv['vm_memory_budget_mb_total']} MiB ({pv['vm_memory_budget_mb_total']/1024:.1f} GiB), agents.slice=0 MiB",
            f"  cleanup            : {'keep runs' if pv['keep_runs'] else 'auto lab discard on exit'}",
            f"  run command        : {pv['command']}",
        ])
    fo = rep["fanout"]
    c2a = fo.get("per_vm_create_to_ask_s") or {}
    b2e = fo.get("per_vm_boot_to_exec_s") or {}
    return "\n".join([
        f"=== rsc bench --mode fanout ({fo['count']} VMs on {rep['remote']}) | HEAD={rep['git_head']} | ok={fo['ok']} ===",
        f"  plan_id            : {fo['plan_id']} (pre-existing active VMs={fo['pre_existing_active_computers']}, lab.slice={fo['lab_slice_memory_max_mb']} MiB)",
        f"  to first ask (all) : {_fmt_num(fo['to_first_ask_all_s'], ' s', 2)}  [1st={_fmt_num(fo['to_first_ask_first_s'], 's', 2)}, wave1(8th)={_fmt_num(fo['to_first_ask_wave1_s'], 's', 2)}, p50={_fmt_num(fo['to_first_ask_p50_s'], 's', 2)}]",
        f"  all disks created  : {_fmt_num(fo['to_all_created_s'], ' s', 2)} | all finished: {_fmt_num(fo['to_all_finished_s'], ' s', 2)} | plan complete: {_fmt_num(fo['to_plan_complete_s'], ' s', 2)}",
        f"  create -> ask / VM : med {_fmt_num(c2a.get('median'), ' s', 3)} | p90 {_fmt_num(c2a.get('p90'), ' s', 3)} | max {_fmt_num(c2a.get('max'), ' s', 3)}",
        f"  boot -> exec / VM  : med {_fmt_num(b2e.get('median'), ' s', 3)} | p90 {_fmt_num(b2e.get('p90'), ' s', 3)} | max {_fmt_num(b2e.get('max'), ' s', 3)}",
        f"  discarded runs     : {fo['discarded_runs']}",
    ])


# --------------------------------------------------------------------------- Mode: markdown (6-row README table)
def _fmt_num(val: Any, suffix: str = "", digits: int = 1) -> str:
    if val is None:
        return "—"
    if isinstance(val, int):
        return f"{val}{suffix}"
    return f"{float(val):.{digits}f}{suffix}"


def render_markdown_table(report: dict[str, Any]) -> str:
    """Render a crisp 6-row GitHub Markdown table suitable for README.md from a bench.py JSON report."""
    head = report.get("git_head", "unknown")
    jobs = report.get("jobs") or {}
    runs = report.get("runs") or {}
    journal = report.get("journal") or {}
    local = report.get("local") or {}
    r1580 = report.get("r1580") or {}

    # Row 1: VM fan-out & boot-to-exec
    fanout = report.get("fanout") or {}
    r1580_boot = ((r1580.get("archive") or {}).get("boot_to_exec_s"))
    sample_boot = (runs.get("recent_sample_shell_boot_to_exec_s") or {}).get("median")
    r1_parts = []
    if fanout.get("to_first_ask_all_s") is not None:
        r1_parts.append(
            f"{fanout.get('count', 16)}-VM fan-out to first ask **{fanout['to_first_ask_all_s']:.2f} s**"
            + (f" (wave 1 **{fanout['to_first_ask_wave1_s']:.2f} s**)" if fanout.get("to_first_ask_wave1_s") is not None else "")
        )
    if r1580_boot is not None:
        r1_parts.append(f"`r1580` boot-to-exec **{r1580_boot:.2f} s**")
    if sample_boot is not None:
        r1_parts.append(f"recent shell VM median **{sample_boot:.2f} s**")
    row1 = "; ".join(r1_parts) if r1_parts else "— (run `--mode logs` / `--mode fanout --go`)"

    # Row 2: State branching & APFS CoW
    cow_w = local.get("apfs_cow_base_weights") or {}
    cow_100 = local.get("apfs_cow_100mb") or {}
    if cow_w.get("ok"):
        row2 = f"**{cow_w['clone_ms']['median']:.2f} ms** APFS CoW clone ({cow_w['size_gb']:.2f} GB weights)"
    elif cow_100.get("ok"):
        row2 = f"**{cow_100['clone_ms']['median']:.2f} ms** APFS CoW clone ({cow_100['size_mb']} MB temp)"
    elif runs.get("present"):
        row2 = f"{runs.get('count', 0):,} sealed `.tar.zst` runs ({runs.get('total_compressed_mb', 0):.1f} MB; med {runs.get('archive_size_kb', {}).get('median', 0):.1f} KB)"
    else:
        row2 = "— (run `--mode local`)"

    # Row 3: CO-RE eBPF kernel trace
    if runs.get("present") and runs.get("recent_sample_count"):
        drops = runs.get("recent_sample_ebpf_drops", 0)
        rerrs = runs.get("recent_sample_ebpf_read_errors", 0)
        r1580_ev = ((r1580.get("archive") or {}).get("kernel_trace") or {}).get("events")
        ev_note = f"; `r1580` {r1580_ev:,} events" if r1580_ev else ""
        row3 = f"**{drops} drops / {rerrs} read errs** across {runs['recent_sample_count']} sampled runs{ev_note}"
    else:
        row3 = "— (run `--mode logs`)"

    # Row 4: Inkling GPU pipeline & Mac collector
    if jobs.get("present"):
        oh_med = (jobs.get("collector_overhead_ms") or {}).get("median")
        gap_med = (jobs.get("inter_job_gap_back_to_back_ms") or {}).get("median")
        gpu_med = (jobs.get("gpu_util_pct") or {}).get("median")
        n_jobs = jobs.get("completed_jobs", 0)
        r1580_jobs = r1580.get("jobs") or []
        r1580_note = ""
        if r1580_jobs:
            bits = [f"{j['checkpoint']} {j['wall_s']:.0f}s ({j['gpu_util_pct']:.1f}% GPU)" for j in r1580_jobs if j.get("gpu_util_pct") is not None]
            if bits:
                r1580_note = "; `r1580` " + " / ".join(bits)
        row4 = f"**{_fmt_num(oh_med, ' ms')}** collector overhead, **{_fmt_num(gap_med, ' ms')}** dispatch gap, **{_fmt_num(gpu_med, '%')}** med GPU util (n={n_jobs}){r1580_note}"
    else:
        row4 = "— (run `--mode logs`)"

    # Row 5: VM memory density & isolation
    if journal.get("present"):
        cm = (journal.get("computers") or {}).get("peak_memory_mb") or {}
        am = (journal.get("agents") or {}).get("peak_memory_mb") or {}
        swap = max(
            float((journal.get("computers") or {}).get("swap_peak_max_mb") or 0.0),
            float((journal.get("agents") or {}).get("swap_peak_max_mb") or 0.0),
        )
        r1580_mem = (r1580.get("archive") or {}).get("vm_memory_mb")
        r1580_m_note = f" (`r1580`: {r1580_mem} MB)" if r1580_mem is not None else ""
        row5 = (
            f"**{_fmt_num(cm.get('median'), ' MB', 0)}** med VM peak RAM (p90 {_fmt_num(cm.get('p90'), ' MB', 0)}){r1580_m_note}; "
            f"**{_fmt_num(am.get('median'), ' MB', 0)}** med agent CLI RAM (p90 {_fmt_num(am.get('p90'), ' MB', 0)}); swap={swap:.0f} MB"
        )
    else:
        row5 = "— (run `--mode logs`)"

    # Row 6: Verification & adversarial test loop
    if local:
        parts = []
        if "cargo_test_workspace" in local:
            c = local["cargo_test_workspace"]
            parts.append(f"workspace **{c['wall_s']:.1f} s** ({c.get('tests_passed', '?')} tests)")
        else:
            sb_keys = ("cargo_test_core", "cargo_test_engine_lib", "cargo_test_collect_sandbox")
            present = [local[k] for k in sb_keys if k in local]
            if present:
                tot_s = sum(float(x["wall_s"]) for x in present)
                tot_t = sum(int(x.get("tests_passed") or 0) for x in present)
                parts.append(f"sandbox tests **{tot_s:.1f} s** ({tot_t} tests)")
        if "cargo_test_mutants" in local:
            m = local["cargo_test_mutants"]
            m_note = f" ({m['mutants_rejected']}/{m['mutants_planted']})" if "mutants_rejected" in m else ""
            parts.append(f"mutants **{m['wall_s']:.1f} s**{m_note}")
        if "cargo_verus_verify" in local and not local["cargo_verus_verify"].get("skipped"):
            v = local["cargo_verus_verify"]
            parts.append(f"Verus **{v['wall_s']:.1f} s** ({v.get('verus_verified', '?')} verified)")
        if "system_tests_inkling" in local:
            k = local["system_tests_inkling"]
            parts.append(f"inkling.py **{k['wall_s']:.1f} s**")
        row6 = "; ".join(parts)
    else:
        row6 = "— (run `--mode local`)"

    lines = [
        f"| Bottleneck (`HEAD={head}`) | Measured | Scope |",
        "|---|---|---|",
        f"| **VM fan-out & boot-to-exec** | {row1} | `data/runs/r*.tar.zst` |",
        f"| **State branching & APFS CoW** | {row2} | APFS `cp -c` / archive corpus |",
        f"| **CO-RE eBPF kernel trace** | {row3} | `trace/kernel.txt` audit |",
        f"| **Inkling GPU pipeline & collector** | {row4} | `data/jobs/jobs.jsonl` |",
        f"| **VM memory density & isolation** | {row5} | `data/work/journal.jsonl` |",
        f"| **Verification & adversarial test loop** | {row6} | Mac CPU (`cargo`, Verus, `inkling.py`) |",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- Mode: diff A.json B.json
_HIGHER_IS_BETTER_TOKENS = (
    "gpu_util",
    "ipc",
    "tests_passed",
    "verus_verified",
    "checks_ok",
    "completed_jobs",
    "over_half_busy",
    "min_free",
)
_LOWER_IS_BETTER_TOKENS = (
    "_ms",
    "_s",
    "wall_s",
    "elapsed",
    "overhead",
    "gap",
    "memory_mb",
    "rss",
    "faults",
    "reclaims",
    "stall",
    "drops",
    "errors",
    "failed",
    "oom",
    "swap",
    "off_gpu",
    "cpu_s",
    "cpu_seconds",
)
_SKIP_DIFF_KEYS = (
    "started_at",
    "mtime",
    "cpu_count",
    "memory_gb",
    "exit_code",
    "exit",
    ".n",
    "archive_bytes",
)


def _flatten_metrics(obj: Any, prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            full = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, (dict, list)):
                out.update(_flatten_metrics(v, full))
            elif isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                out[full] = float(v)
    elif isinstance(obj, list):
        # Index short lists of named dicts (like r1580.jobs) by checkpoint/run when available.
        for i, item in enumerate(obj):
            if isinstance(item, dict):
                tag = item.get("checkpoint") or item.get("run") or str(i)
                out.update(_flatten_metrics(item, f"{prefix}[{tag}]"))
    return out


def _metric_direction(key: str) -> str:
    kl = key.lower()
    if any(tok in kl for tok in _HIGHER_IS_BETTER_TOKENS):
        return "higher"
    if any(tok in kl for tok in _LOWER_IS_BETTER_TOKENS):
        return "lower"
    return "neutral"


def diff_reports(report_a: dict[str, Any], report_b: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    fa = _flatten_metrics(report_a)
    fb = _flatten_metrics(report_b)
    common = sorted(
        k for k in (set(fa) & set(fb))
        if not any(k.endswith(sk) or f".{sk}" in k for sk in _SKIP_DIFF_KEYS)
    )
    rows: list[dict[str, Any]] = []
    for k in common:
        a, b = fa[k], fb[k]
        delta = b - a
        pct = (100.0 * delta / abs(a)) if abs(a) > 1e-12 else None
        direction = _metric_direction(k)
        speedup: float | None = None
        if direction == "lower" and a > 0 and b > 0:
            speedup = a / b
        elif direction == "higher" and a > 0 and b > 0:
            speedup = b / a
        rows.append(
            dict(
                metric=k,
                before=a,
                after=b,
                delta=delta,
                pct_change=round(pct, 2) if pct is not None else None,
                direction=direction,
                speedup=round(speedup, 3) if speedup is not None else None,
            )
        )

    lines = [
        f"Diff: A={report_a.get('git_head', '?')} ({report_a.get('mode', '?')}) -> B={report_b.get('git_head', '?')} ({report_b.get('mode', '?')})",
        f"{'Metric':<48} {'Before':>11} {'After':>11} {'Delta':>11} {'Change':>9} {'Speedup':>9}",
        "-" * 104,
    ]
    for r in rows:
        pct_s = "—" if r["pct_change"] is None else f"{r['pct_change']:+.1f}%"
        spd_s = "—" if r["speedup"] is None else f"{r['speedup']:.2f}x"
        lines.append(
            f"{r['metric']:<48} {r['before']:11.3f} {r['after']:11.3f} {r['delta']:+11.3f} {pct_s:>9} {spd_s:>9}"
        )
    return rows, "\n".join(lines)


# --------------------------------------------------------------------------- Human-Readable Summary Printers
def format_logs_summary(rep: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"=== rsc bench --mode logs | HEAD={rep['git_head']} ({rep['git_branch']}) | elapsed={rep['elapsed_sec']:.2f}s ===")
    jobs = rep["jobs"]
    if jobs.get("present"):
        oh = jobs["collector_overhead_ms"]
        gap = jobs["inter_job_gap_back_to_back_ms"]
        gpu = jobs["gpu_util_pct"]
        mem = jobs["inkling_peak_memory_mb"]
        lines.append(
            f"Inkling jobs ({jobs['completed_jobs']} done, {jobs['failed_jobs']} failed, {len(jobs['inflight_jobs'])} in-flight): "
            f"{jobs['total_wall_hours']:.2f} wall-h / {jobs['total_gpu_hours']:.2f} GPU-h"
        )
        lines.append(
            f"  collector overhead : med {_fmt_num(oh['median'], ' ms', 1)} | p90 {_fmt_num(oh['p90'], ' ms', 1)} | max {_fmt_num(oh['max'], ' ms', 1)} (n={oh['n']})"
        )
        lines.append(
            f"  dispatch gap (<10s): med {_fmt_num(gap['median'], ' ms', 1)} | p90 {_fmt_num(gap['p90'], ' ms', 1)} | min {_fmt_num(gap['min'], ' ms', 1)} (n={gap['n']})"
        )
        lines.append(
            f"  GPU util (exit=0)  : med {_fmt_num(gpu['median'], '%', 1)} | p90 {_fmt_num(gpu['p90'], '%', 1)} | mean {_fmt_num(gpu['mean'], '%', 1)} (n={gpu['n']})"
        )
        lines.append(
            f"  Inkling peak RAM   : med {_fmt_num(mem['median'], ' MB', 0)} | p90 {_fmt_num(mem['p90'], ' MB', 0)} | max {_fmt_num(mem['max'], ' MB', 0)}"
        )

    journal = rep["journal"]
    if journal.get("present"):
        cm = journal["computers"]["peak_memory_mb"]
        am = journal["agents"]["peak_memory_mb"]
        lines.append(
            f"Systemd journal ({journal['computers']['count']} VMs, {journal['agents']['count']} agent turns):"
        )
        lines.append(
            f"  VM peak RAM        : med {_fmt_num(cm['median'], ' MB', 1)} | p90 {_fmt_num(cm['p90'], ' MB', 1)} | max {_fmt_num(cm['max'], ' MB', 1)} | swap_max={journal['computers']['swap_peak_max_mb']} MB"
        )
        lines.append(
            f"  Agent CLI peak RAM : med {_fmt_num(am['median'], ' MB', 1)} | p90 {_fmt_num(am['p90'], ' MB', 1)} | max {_fmt_num(am['max'], ' MB', 1)}"
        )

    runs = rep["runs"]
    if runs.get("present"):
        sz = runs["archive_size_kb"]
        lines.append(
            f"Run archives ({runs['count']} files, {runs['total_compressed_mb']:.1f} MB): "
            f"med {_fmt_num(sz['median'], ' KB', 1)} | p90 {_fmt_num(sz['p90'], ' KB', 1)} | max {runs['largest_archive']['size_mb']:.1f} MB ({runs['largest_archive']['name']})"
        )
        lines.append(
            f"  sampled ({runs['recent_sample_count']} recent): shell boot-to-exec med {_fmt_num(runs['recent_sample_shell_boot_to_exec_s']['median'], ' s', 2)} | "
            f"VM RAM med {_fmt_num(runs['recent_sample_vm_memory_mb']['median'], ' MB', 0)} | "
            f"OOMs={runs['recent_sample_oom_kills']} | eBPF drops={runs['recent_sample_ebpf_drops']} read_errs={runs['recent_sample_ebpf_read_errors']}"
        )

    r1580 = rep["r1580"]
    if r1580.get("jobs") or r1580.get("archive"):
        lines.append("r1580 pilot breakdown:")
        arch = r1580.get("archive")
        if arch:
            kt = arch.get("kernel_trace") or {}
            lines.append(
                f"  VM archive         : boot-to-exec={_fmt_num(arch.get('boot_to_exec_s'), 's', 3)} | "
                f"VM RAM={arch.get('vm_memory_mb')} MB | VM CPU={_fmt_num(arch.get('vm_cpu_seconds'), 's', 2)} | "
                f"OOM={arch.get('oom_kill')} | trace={kt.get('events')} ev, drops={kt.get('drops')}, errs={kt.get('read_errors')}"
            )
        for j in r1580.get("jobs", []):
            gap_note = f" | gap={j['inter_job_gap_ms']}ms" if j.get("inter_job_gap_ms") is not None else ""
            lines.append(
                f"  job {j['checkpoint']:<5}          : wall={j['wall_s']:.2f}s | gpu={j['gpu_s']:.2f}s ({j['gpu_util_pct']:.1f}%) | "
                f"off_gpu={j['off_gpu_s']:.2f}s | cpu={j['cpu_s']:.2f}s | ram={j['memory_mb']} MB | "
                f"oh={j['collector_overhead_ms']}ms{gap_note} | ipc={j['ipc']}"
            )
    return "\n".join(lines)


def format_local_summary(rep: dict[str, Any]) -> str:
    sb_tag = f", sandbox_safe={rep.get('sandbox_safe', False)}"
    lines = [
        f"=== rsc bench --mode local (quick={rep['quick']}{sb_tag}) | HEAD={rep['git_head']} | elapsed={rep['elapsed_sec']:.2f}s ==="
    ]
    for name, item in rep["local"].items():
        if "clone_ms" in item:
            cm = item["clone_ms"]
            extra = f"{item.get('size_gb', '')} GB" if "size_gb" in item else f"{item.get('size_mb', '')} MB"
            lines.append(f"  {name:<26} : ok={item['ok']} | {extra} | med={cm['median']:.2f} ms (min={cm['min']:.2f}, max={cm['max']:.2f})")
        elif item.get("skipped"):
            lines.append(f"  {name:<26} : skipped ({item.get('reason', 'n/a')})")
        else:
            extra = f" | passed={item['tests_passed']}" if "tests_passed" in item else ""
            if "mutants_rejected" in item:
                extra += f" | mutants={item['mutants_rejected']}/{item['mutants_planted']}"
            lines.append(f"  {name:<26} : ok={item['ok']} | wall={item['wall_s']:.2f}s | exit={item['exit_code']}{extra}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- Selftest
def selftest() -> dict[str, Any]:
    # 1. Quantile + duration + rusage parser unit checks
    assert quantile([10, 20, 30, 40, 50], 0.5) == 30.0
    assert abs(quantile([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100], 0.9) - 90.0) < 1e-9
    assert abs(parse_systemd_duration("1h 2min 3.5s") - 3723.5) < 1e-9
    parsed_cost = parse_rusage_cost_file(
        "690.36 real 30.10 user 280.23 sys\n"
        "2135699 page reclaims\n"
        "667183 page faults\n"
        "21368881152 peak memory footprint\n"
    )
    assert parsed_cost is not None
    assert parsed_cost["sys_s"] == 280.23 and parsed_cost["page_faults"] == 667183
    assert parsed_cost["sys_pct_of_cpu"] == 90.3

    with tempfile.TemporaryDirectory(prefix="rsc-bench-selftest-") as td:
        root = Path(td)
        # 2. Synthetic logs dir (jobs.jsonl + journal.jsonl + machines.jsonl + r1580.tar.zst)
        (root / "data" / "jobs").mkdir(parents=True)
        (root / "data" / "work").mkdir(parents=True)
        (root / "data" / "runs").mkdir(parents=True)

        synth_jobs = [
            {"caller": 1580, "event": "invoke", "key": 1, "time": 1000.000, "what": {"args": ["base", "measure.py", "pilot"]}},
            {"caller": 1580, "event": "reply", "key": 1, "time": 1100.060, "what": {"ms": 100000, "exit": 0, "bytes": 102400, "cost": {"gpu_seconds": 80.0, "cpu_seconds": 40.0, "memory_mb": 20000, "instructions": 2000, "cycles": 1000}}},
            {"caller": 1580, "event": "invoke", "key": 2, "time": 1100.400, "what": {"args": ["post", "measure.py", "pilot"]}},
            {"caller": 1580, "event": "reply", "key": 2, "time": 1220.480, "what": {"ms": 120000, "exit": 0, "bytes": 102400, "cost": {"gpu_seconds": 96.0, "cpu_seconds": 60.0, "memory_mb": 20400, "instructions": 3000, "cycles": 1000}}},
        ]
        (root / "data" / "jobs" / "jobs.jsonl").write_text("\n".join(json.dumps(x) for x in synth_jobs) + "\n")
        synth_journal = [
            {"UNIT": "computer@r1580.service", "MEMORY_PEAK": str(300 * 1024 * 1024), "CPU_USAGE_NSEC": str(14 * 10**9), "MEMORY_SWAP_PEAK": "0", "IO_METRIC_WRITE_BYTES": str(6 * 1024 * 1024), "MESSAGE": "computer@r1580.service: Consumed 14.0s CPU time over 2min 10.0s wall clock time."},
            {"UNIT": "agent-r1580-main-1.service", "MEMORY_PEAK": str(55 * 1024 * 1024), "CPU_USAGE_NSEC": str(2 * 10**9), "MEMORY_SWAP_PEAK": "0", "MESSAGE": "agent-r1580-main-1.service: Consumed 2.0s CPU time over 30.0s wall clock time."},
        ]
        (root / "data" / "work" / "journal.jsonl").write_text("\n".join(json.dumps(x) for x in synth_journal) + "\n")

        # Pack synthetic r1580.tar.zst (realistic epoch seconds / nanoseconds)
        arch_src = root / "r1580_src"
        (arch_src / "trace").mkdir(parents=True)
        (arch_src / "manifest.json").write_text(json.dumps({"created": 1798181678.0, "definition": {"agents": {"main": {"cli": "shell", "model": "none"}}}}))
        (arch_src / "trace" / "used-test.json").write_text(json.dumps({"cpu_seconds": 14.5, "memory_mb": 303, "oom_kill": 0}))
        (arch_src / "trace" / "kernel.txt").write_text("Attached 5 probes\n1798181678600000000 10 exec bash\nDROPS 0\nREAD_ERRORS 0\nTRUNCATIONS 0\nTRACE_STATUS OK\n")
        p1 = subprocess.Popen(["/usr/bin/tar", "-C", str(arch_src), "-cf", "-", "."], stdout=subprocess.PIPE)
        assert p1.stdout is not None
        with (root / "data" / "runs" / "r1580.tar.zst").open("wb") as fout:
            subprocess.run(["zstd", "-q", "-1", "-"], stdin=p1.stdout, stdout=fout, check=True)
        p1.stdout.close()
        p1.wait()

        rep_a = run_mode_logs(root, sample_n=4)
        assert rep_a["jobs"]["completed_jobs"] == 2
        assert abs(rep_a["jobs"]["collector_overhead_ms"]["median"] - 70.0) < 1e-6
        assert abs(rep_a["jobs"]["inter_job_gap_back_to_back_ms"]["median"] - 340.0) < 1e-6
        assert abs(rep_a["jobs"]["gpu_util_pct"]["median"] - 80.0) < 1e-6
        assert rep_a["journal"]["computers"]["peak_memory_mb"]["median"] == 300.0
        assert rep_a["journal"]["agents"]["peak_memory_mb"]["median"] == 55.0
        assert abs(rep_a["r1580"]["archive"]["boot_to_exec_s"] - 0.6) < 1e-6

        # 3. Markdown rendering (6 rows + header + separator = 8 lines)
        md = render_markdown_table(rep_a)
        md_lines = [l for l in md.splitlines() if l.strip()]
        assert len(md_lines) == 8, f"expected 8 lines (header+sep+6 rows), got {len(md_lines)}"

        # 4. Diff report before/after speedup check
        rep_b = json.loads(json.dumps(rep_a))
        rep_b["git_head"] = "after00"
        rep_b["jobs"]["collector_overhead_ms"]["median"] = 35.0  # 2.0x faster
        rep_b["jobs"]["gpu_util_pct"]["median"] = 90.0           # 1.125x higher
        diff_rows, diff_txt = diff_reports(rep_a, rep_b)
        by_m = {r["metric"]: r for r in diff_rows}
        assert abs(by_m["jobs.collector_overhead_ms.median"]["speedup"] - 2.0) < 1e-6
        assert abs(by_m["jobs.gpu_util_pct.median"]["speedup"] - 1.125) < 1e-3
        assert "2.00x" in diff_txt

        # 5. Real APFS CoW clone test (small 16 MB in selftest so selftest finishes in <0.2s) + RAII cleanup check
        cow = _bench_apfs_cow_temp(size_mb=16, reps=3, parent_dir=root)
        assert cow["ok"] is True and cow["clone_ms"]["median"] >= 0.0
        assert not list(root.glob("rsc-bench-cow-*")), "TemporaryDirectory leaked after APFS CoW test"

        # 6. Toolchain PATH prepending, worker/oneshot GPU separation, & sandbox-safe mutant roster check
        mixed_jobs = root / "mixed_jobs.jsonl"
        mixed_rows = [
            {"caller": 1, "event": "invoke", "key": 1, "time": 100.0, "what": {"kind": "turn", "checkpoint": "post"}},
            {"caller": 1, "event": "reply", "key": 1, "time": 110.0, "what": {"ms": 10000, "exit": 0, "cost": {"gpu_seconds": 2.0, "cpu_seconds": 1.0}}},
            {"caller": 1, "event": "invoke", "key": 2, "time": 111.0, "what": {"kind": "turn", "checkpoint": "post"}},
            {"caller": 1, "event": "reply", "key": 2, "time": 116.0, "what": {"ms": 5000, "exit": 0, "worker": {"turn": 2}, "cost": {"gpu_seconds": 3.0, "cpu_seconds": 0.5}}},
        ]
        mixed_jobs.write_text("\n".join(json.dumps(x) for x in mixed_rows) + "\n")
        mixed_res = analyze_jobs_jsonl(mixed_jobs)
        assert mixed_res["gpu_util_pct"]["n"] == 1 and abs(mixed_res["gpu_util_pct"]["median"] - 20.0) < 1e-6
        assert mixed_res["turn_jobs"]["worker_gpu_util_pct"]["n"] == 1 and abs(mixed_res["turn_jobs"]["worker_gpu_util_pct"]["median"] - 60.0) < 1e-6
        assert abs(mixed_res["turn_jobs"]["oneshot_gpu_s"]["median"] - 2.0) < 1e-6
        assert abs(mixed_res["turn_jobs"]["worker_warm_gpu_s"]["median"] - 3.0) < 1e-6

        tool_path = _tool_env()["PATH"].split(":")
        assert tool_path[0] == "/Users/engineer/.local/bin"
        assert tool_path[1] == "/Users/engineer/.cargo/bin"
        sb_ids = SANDBOX_SAFE_MUTANTS.split(",")
        assert len(sb_ids) == 31 and len(set(sb_ids)) == 31, f"expected 31 unique sandbox-safe mutants, got {len(sb_ids)}"

        # 7. 16-VM fan-out plan builder (dry-run, zero SSH), observation summarizer, markdown, & diff speedup
        fo_plan = build_fanout_plan(count=16, tag="selftest-tag")
        assert len(fo_plan["computers"]) == 16 and len(fo_plan["id"]) == 16
        assert fo_plan["vm_memory_budget_mb_total"] == 16 * 1536
        fo_dry = run_mode_fanout(root, count=16, go=False, tag="selftest-tag")
        assert fo_dry["dry_run"] is True and fo_dry["fanout_preview"]["count"] == 16
        assert "DRY RUN" in format_fanout_summary(fo_dry)

        raw_before = {
            "ok": True,
            "count": 16,
            "plan_id": fo_plan["id"],
            "bench_tag": "before",
            "pre_existing_active_computers": 0,
            "lab_slice_memory_max_mb": 36864,
            "plan_complete_s": 10.2,
            "discarded_runs": True,
            "vms": [
                {
                    "cid": cid,
                    "run": f"r{2000 + i}",
                    "created_s": 1.2 if i < 8 else 5.2,
                    "first_ask_s": 4.7 if i < 8 else 8.6,
                    "finished_s": 5.0 if i < 8 else 9.0,
                    "boot_to_exec_s": 0.60,
                }
                for i, cid in enumerate(sorted(fo_plan["computers"].keys()))
            ],
        }
        raw_after = json.loads(json.dumps(raw_before))
        raw_after["plan_complete_s"] = 6.0
        for i, vm in enumerate(raw_after["vms"]):
            vm["created_s"] = 1.2 if i < 8 else 2.6
            vm["first_ask_s"] = 3.2 if i < 8 else 4.3
            vm["finished_s"] = 3.5 if i < 8 else 4.7

        fo_before_path = root / "fo_before.json"
        fo_before_path.write_text(json.dumps(raw_before))
        rep_fo_a = run_mode_fanout(root, from_raw=fo_before_path)
        assert rep_fo_a["fanout"]["ok"] is True
        assert abs(rep_fo_a["fanout"]["to_first_ask_wave1_s"] - 4.7) < 1e-6
        assert abs(rep_fo_a["fanout"]["to_first_ask_all_s"] - 8.6) < 1e-6
        assert "8.60 s" in render_markdown_table(rep_fo_a)

        fo_after_path = root / "fo_after.json"
        fo_after_path.write_text(json.dumps(raw_after))
        rep_fo_b = run_mode_fanout(root, from_raw=fo_after_path)
        fo_diff_rows, _ = diff_reports(rep_fo_a, rep_fo_b)
        fo_by_m = {r["metric"]: r for r in fo_diff_rows}
        assert abs(fo_by_m["fanout.to_first_ask_all_s"]["speedup"] - 2.0) < 1e-6

    return dict(
        ok=True,
        logs_overhead_med_ms=rep_a["jobs"]["collector_overhead_ms"]["median"],
        logs_gap_med_ms=rep_a["jobs"]["inter_job_gap_back_to_back_ms"]["median"],
        markdown_rows=6,
        diff_speedup_verified=2.0,
        fanout_speedup_verified=fo_by_m["fanout.to_first_ask_all_s"]["speedup"],
        apfs_cow_16mb_med_ms=cow["clone_ms"]["median"],
    )


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    # Support positional `bench.py diff A.json B.json` cleanly alongside `--mode diff`.
    if raw_argv and raw_argv[0] == "diff":
        if len(raw_argv) != 3:
            sys.stderr.write("usage: bench.py diff A.json B.json\n")
            return 2
        rep_a = json.loads(Path(raw_argv[1]).read_text(encoding="utf-8"))
        rep_b = json.loads(Path(raw_argv[2]).read_text(encoding="utf-8"))
        _, table = diff_reports(rep_a, rep_b)
        print(table)
        return 0

    parser = argparse.ArgumentParser(description="Reproducible read-only & local CPU benchmark harness for rsc.")
    parser.add_argument("--selftest", action="store_true", help="Run fast self-test and exit.")
    parser.add_argument("--mode", choices=("logs", "local", "fanout", "markdown", "diff"), help="Benchmark mode.")
    parser.add_argument("--out", type=Path, help="Optional JSON output path.")
    parser.add_argument("--runs-sample", type=int, default=12, help="Recent .tar.zst runs to stream-sample in --mode logs (default: 12).")
    parser.add_argument("--quick", action="store_true", help="In --mode local, skip cargo verus & mutants suite.")
    parser.add_argument("--no-gpu", action="store_true", help="In --mode local, skip system/tests/inkling.py (avoids touching Mac GPU).")
    parser.add_argument("--sandbox-safe", action="store_true", help="In --mode local, run sandbox-safe cargo tests + 31 non-pgrep host+collector mutants (auto-enabled if pgrep is sandbox-blocked).")
    parser.add_argument("--base-weights", type=Path, default=None, help="Optional path to Base safetensors file for APFS CoW clone timing in --mode local.")
    parser.add_argument("--count", type=int, default=16, help="Number of shell VMs in --mode fanout (default: 16).")
    parser.add_argument("--go", action="store_true", help="In --mode fanout, actually submit and time the benchmark on --remote (default is dry-run preview).")
    parser.add_argument("--remote", default="minis", help="SSH host for --mode fanout --go (default: minis).")
    parser.add_argument("--keep-runs", action="store_true", help="In --mode fanout --go, keep the throwaway bench runs instead of calling lab discard.")
    parser.add_argument("--tag", default=None, help="Optional explicit bench_tag for --mode fanout.")
    parser.add_argument("--timeout", type=float, default=180.0, help="Timeout seconds for --mode fanout --go (default: 180).")
    parser.add_argument("--from-raw", type=Path, default=None, help="In --mode fanout, summarize an offline raw observation JSON instead of running SSH.")
    parser.add_argument("--in", dest="in_file", type=Path, default=None, help="Input JSON report for --mode markdown.")
    parser.add_argument("positional", nargs="*", help="Positional JSON file(s) for --mode markdown or --mode diff.")
    args = parser.parse_args(raw_argv)

    if args.selftest:
        res = selftest()
        print("bench selftest ok:", json.dumps(res, sort_keys=True))
        return 0

    if args.mode == "logs":
        rep = run_mode_logs(REPO, sample_n=args.runs_sample)
        print(format_logs_summary(rep))
        if args.out:
            _write_json_atomic(args.out, rep)
            print(f"\nWrote JSON report: {args.out}")
        return 0

    if args.mode == "local":
        rep = run_mode_local(
            REPO,
            quick=args.quick,
            base_weights=args.base_weights,
            skip_gpu=args.no_gpu,
            sandbox_safe=args.sandbox_safe,
        )
        print(format_local_summary(rep))
        if args.out:
            _write_json_atomic(args.out, rep)
            print(f"\nWrote JSON report: {args.out}")
        return 0

    if args.mode == "fanout":
        rep = run_mode_fanout(
            REPO,
            count=args.count,
            go=args.go,
            remote=args.remote,
            keep_runs=args.keep_runs,
            tag=args.tag,
            timeout_s=args.timeout,
            from_raw=args.from_raw,
        )
        print(format_fanout_summary(rep))
        if args.out:
            _write_json_atomic(args.out, rep)
            print(f"\nWrote JSON report: {args.out}")
        return 0

    if args.mode == "markdown":
        src_path = args.in_file or (Path(args.positional[0]) if args.positional else None)
        if src_path is not None:
            rep = json.loads(src_path.read_text(encoding="utf-8"))
        else:
            rep = run_mode_logs(REPO, sample_n=args.runs_sample)
        print(render_markdown_table(rep))
        return 0

    if args.mode == "diff":
        if len(args.positional) != 2:
            parser.error("--mode diff requires exactly two JSON paths: A.json B.json")
        rep_a = json.loads(Path(args.positional[0]).read_text(encoding="utf-8"))
        rep_b = json.loads(Path(args.positional[1]).read_text(encoding="utf-8"))
        _, table = diff_reports(rep_a, rep_b)
        print(table)
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
