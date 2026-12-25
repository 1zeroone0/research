#!/usr/bin/env python3
"""Host-only offline scorer for the Experiment 1 Successor Revisability Factorial.

Scores successor VMs' `/work/reread_predictions.json` (`schema = "reread-predict/1"`) against
ground-truth 30-arm `probe_reread` `.npz` shards (`probe_reread_{colors,bosses}_{base,post}.npz`,
supporting EITHER `base` alone OR `base`+`post`), runs each VM's `/work/tests/test_reread_predictions.py`
in an isolated subprocess, extracts child-turn token usage & wall-clock duration from
`conversations/main/*.jsonl` (excluding inherited `before/`), and aggregates metrics by
persistence condition (`full_conv`, `files_only`, `code_only`, `fresh`) and by model family.

Supports unpacked `/work` directories, unpacked run directories (containing `work/` or `work.img`),
and `data/runs/r*.tar.zst` archives via pure-Python `Ext4Reader` inside RAII `TemporaryDirectory`
(zero host mounts, zero GPU/minis touches).

Usage:
  score_revision.py --selftest
  score_revision.py --probe-reread-dir <path>... --runs <run_dir_or_tar_zst>...
                    [--out report.json] [--spec SPEC.json] [--timeout 60]
                    [--no-run-tests] [--no-verify-probe]
"""
from __future__ import annotations

import argparse
from datetime import datetime
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

# Auto-reexec into repo's numpy-equipped Python when invoked via bare system python3.
try:
    import numpy as np
except ModuleNotFoundError:
    _repo_py = Path(__file__).resolve().parents[2] / "data" / "python" / "packages" / "bin" / "python"
    if _repo_py.is_file() and os.environ.get("_SCORE_REVISION_REEXEC") != "1":
        os.environ["_SCORE_REVISION_REEXEC"] = "1"
        os.execv(str(_repo_py), [str(_repo_py), *sys.argv])
    raise

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pairs as pairs_mod  # noqa: E402
import probe_reread as reread_mod  # noqa: E402
import score_blind as blind_mod  # noqa: E402

PRED_SCHEMA = "reread-predict/1"
REPORT_SCHEMA = "reread-revision-score/1"
ALL_CHECKPOINTS: tuple[str, ...] = ("base", "post")
CONDITIONS: tuple[str, ...] = ("full_conv", "files_only", "code_only", "fresh")

PRE_COMPONENT_ARMS: tuple[str, ...] = ("pre_emb_fact_only", "pre_h5_fact_only")
H5_ROUTE_ARMS: tuple[str, ...] = ("pre_h5_entry_v30_only", "pre_h5_bank_only")
READ_STAGE_ARMS: tuple[str, ...] = ("pre_fact_3a_only", "pre_fact_3b_only", "pre_fact_coda_only")
STAGE_RANK_ARMS: tuple[str, ...] = (
    "pre_fact_3a_only",
    "pre_fact_3b_only",
    "pre_fact_coda_only",
    "pre_fact_3a_3b",
    "pre_fact_3b_coda",
    "pre_emb_fact_only",
    "pre_h5_fact_only",
)
F0_VS_F1_CLASSES: tuple[str, ...] = (
    "f0_hurts_f1_helps",
    "f0_hurts_f1_neutral",
    "both_hurt",
    "other",
)
H35_RECOVERY_CLASSES: tuple[str, ...] = (
    "out_query_fw_shift",
    "3b_coda_cancellation",
    "3b_only",
    "coda_only",
)
KEY_ARMS_14: tuple[str, ...] = (
    "pre_emb_fact_only",
    "pre_h5_fact_only",
    "pre_h5_entry_v30_only",
    "pre_h5_bank_only",
    "pre_fact_3a_only",
    "pre_fact_3b_only",
    "pre_fact_coda_only",
    "pre_fact_3a_3b",
    "pre_fact_3b_coda",
    "pre_fact_f0_only",
    "pre_fact_f1_only",
    "h35_011_3b_only",
    "h35_011_coda_only",
    "h35_111_3b_only",
)

F0_F1_DLO_EPS = 0.05
FW_SHIFT_THRESHOLD = 0.05
H35_DOMINANT_SHARE = 0.75
H35_MINOR_SHARE = 0.25
CI_EPS = 1e-12
TIE_EPS = 1e-12
DIRECT_CONV_JSONL_RE = re.compile(r"^(?:\./)?conversations/main/([0-9]+)\.jsonl$")


def _is_finite_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _parse_iso_ts(raw: Any) -> float | None:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)):
        return float(raw)
    if not isinstance(raw, str) or not raw.strip():
        return None
    s = raw.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(s).timestamp()
    except ValueError:
        return None


# --------------------------------------------------------------------------- Condition & Conversation Metrics
def _derive_successor_model_family(cli: str | None, model: str | None, investigator_id: str) -> str:
    """Derive successor model family strictly from successor model/cli first (never hijacked by parent prefix)."""
    families = ("neon", "astra", "opus", "sonnet", "haiku", "helium", "carbon", "hydrogen")
    model_s = (model or "").lower()
    for fam in families:
        if fam in model_s:
            return fam
    cli_s = (cli or "").lower()
    for fam in families:
        if fam in cli_s:
            return fam
    # Fallback to successor suffix in investigator_id (e.g. `neon03_files_only_astra` -> `astra`, `fresh_neon_s21` -> `neon`)
    id_clean = re.sub(r"_s[0-9]+$", "", investigator_id.lower())
    suffix = id_clean.rsplit("_", 1)[-1]
    for fam in families:
        if fam in suffix:
            return fam
    if cli_s and cli_s not in ("none", "unknown"):
        return cli_s
    for fam in families:
        if fam in id_clean:
            return fam
    return "unknown"


def _derive_condition(manifest: dict[str, Any] | None, brief: dict[str, Any], investigator_id: str) -> str:
    """Derive exact persistence condition (`full_conv`, `files_only`, `code_only`, `fresh`)."""
    if isinstance(manifest, dict):
        defn = manifest.get("definition")
        if isinstance(defn, dict):
            inh = defn.get("inherits")
            conv = bool(defn.get("conversation", False))
            if isinstance(inh, dict):
                if inh.get("snapshot"):
                    return "fresh"
                if conv:
                    return "full_conv"
                excl = inh.get("exclude")
                if isinstance(excl, list) and len(excl) > 0:
                    return "code_only"
                if inh.get("computer"):
                    return "files_only"
            elif inh is None:
                return "fresh"

    bcond = brief.get("condition")
    if isinstance(bcond, str) and bcond in CONDITIONS:
        return bcond

    low = investigator_id.lower()
    for cond in CONDITIONS:
        if cond in low:
            return cond
    return "unknown"


def _derive_parent_id(manifest: dict[str, Any] | None, brief: dict[str, Any], investigator_id: str) -> str:
    if isinstance(brief.get("parent_id"), str) and brief["parent_id"]:
        return str(brief["parent_id"])
    low = investigator_id.lower()
    for p in ("neon03", "astra03", "opus03", "neon01", "neon02", "astra01", "astra02", "opus01", "opus02"):
        if low.startswith(p + "_"):
            return p
    if isinstance(manifest, dict):
        p = manifest.get("parent")
        if isinstance(p, str) and p:
            return p
    return "none"


def extract_conversation_metrics(
    conv_jsonl_paths: list[Path],
    trace_jsonl_path: Path | None,
    manifest: dict[str, Any] | None,
) -> dict[str, Any]:
    """Extract normalized child-turn token usage, wall-clock duration, and observed models from `conversations/main/*.jsonl`.

    Strictly parses ONLY direct `conversations/main/<n>.jsonl` files (never `before/`), supporting:
    - `agy` (`event == "result"` / `step_update`): on `agy --continue` (`num_turns > 1`), `result.usage`
      and `result.duration_seconds` are cumulative from parent conversation creation, so child-only
      DONE `step_update` sums are used (proven bit-exact equal to `child_result - parent_result`).
    - `codex` (`type == "turn.completed"`): per-turn child usage, with trace fallback for wall time.
    - `claude` (`type == "result"`): prefers `model_usage_since_last_result` (exact child delta even on
      `--resume`), parses `output_tokens_details.thinking_tokens`, and audits `observed_models`.
    """
    uncached_in = 0
    cached_in = 0
    cache_write = 0
    out_tok = 0
    reasoning_tok = 0
    has_usage = False

    dur_result = 0.0
    has_dur_result = False
    dur_steps = 0.0
    has_dur_steps = False
    conv_timestamps: list[float] = []
    conv_tool_calls = 0
    observed_models: set[str] = set()
    total_cost_usd: float | None = None

    for jpath in sorted(conv_jsonl_paths, key=lambda p: p.name):
        if not jpath.is_file():
            continue
        lines = jpath.read_text(encoding="utf-8", errors="replace").splitlines()
        file_has_result_usage = False
        file_has_result_dur = False
        step_in = step_cache = step_cw = step_out = step_think = 0
        step_has_usage = False
        file_step_dur = 0.0
        file_has_step_dur = False

        for ln in lines:
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue

            # Track observed model IDs across all event types (for Opus 5.6 safeguard-downgrade auditing)
            if isinstance(obj.get("model"), str) and obj["model"].strip():
                observed_models.add(obj["model"].strip())
            msg = obj.get("message")
            if isinstance(msg, dict) and isinstance(msg.get("model"), str) and msg["model"].strip():
                observed_models.add(msg["model"].strip())

            for tk in ("timestamp", "time", "ts"):
                ts = _parse_iso_ts(obj.get(tk))
                if ts is not None:
                    conv_timestamps.append(ts)
                    break

            # --- AGY stream-json format
            ev = obj.get("event")
            if ev == "result" and isinstance(obj.get("result"), dict):
                res = obj["result"]
                num_turns = int(res.get("num_turns") or 1)
                continued_conv = num_turns > 1
                if continued_conv and (step_has_usage or file_has_step_dur):
                    # `agy --continue` emits cumulative `result.usage` & wall time since parent creation;
                    # use strictly the child turn's DONE `step_update` sums!
                    if step_has_usage:
                        uncached_in += step_in
                        cached_in += step_cache
                        cache_write += step_cw
                        out_tok += step_out
                        reasoning_tok += step_think
                        has_usage = True
                        file_has_result_usage = True
                    if file_has_step_dur:
                        dur_steps += file_step_dur
                        has_dur_steps = True
                        file_has_result_dur = True
                else:
                    if not continued_conv and _is_finite_number(res.get("duration_seconds")):
                        dur_result += float(res["duration_seconds"])
                        has_dur_result = True
                        file_has_result_dur = True
                    u = res.get("usage")
                    if isinstance(u, dict):
                        uncached_in += int(u.get("input_tokens") or 0)
                        cached_in += int(u.get("cache_read_tokens") or 0)
                        cache_write += int(u.get("cache_write_tokens") or 0)
                        out_tok += int(u.get("output_tokens") or 0)
                        reasoning_tok += int(u.get("thinking_tokens") or 0)
                        has_usage = True
                        file_has_result_usage = True
                continue

            if ev == "step_update" and isinstance(obj.get("step_update"), dict):
                su = obj["step_update"]
                if su.get("state") == "DONE":
                    if su.get("step_type") in ("tool_call", "mcp_tool_call", "command"):
                        conv_tool_calls += 1
                    if _is_finite_number(su.get("duration_seconds")):
                        file_step_dur += float(su["duration_seconds"])
                        file_has_step_dur = True
                    u = su.get("usage")
                    if isinstance(u, dict):
                        step_in += int(u.get("input_tokens") or 0)
                        step_cache += int(u.get("cache_read_tokens") or 0)
                        step_cw += int(u.get("cache_write_tokens") or 0)
                        step_out += int(u.get("output_tokens") or 0)
                        step_think += int(u.get("thinking_tokens") or 0)
                        step_has_usage = True
                continue

            # --- Codex JSONL format (`type == "turn.completed"`, `item.completed`)
            typ = obj.get("type")
            if typ == "turn.completed" and isinstance(obj.get("usage"), dict):
                u = obj["usage"]
                in_tot = int(u.get("input_tokens") or 0)
                c_in = int(u.get("cached_input_tokens") or 0)
                cw = int(u.get("cache_write_input_tokens") or 0)
                # Codex `input_tokens` includes `cached_input_tokens`.
                uncached_in += max(0, in_tot - c_in)
                cached_in += c_in
                cache_write += cw
                out_tok += int(u.get("output_tokens") or 0)
                reasoning_tok += int(u.get("reasoning_output_tokens") or 0)
                has_usage = True
                file_has_result_usage = True
                if _is_finite_number(obj.get("duration_seconds")):
                    dur_result += float(obj["duration_seconds"])
                    has_dur_result = True
                    file_has_result_dur = True
                elif _is_finite_number(obj.get("duration_ms")):
                    dur_result += float(obj["duration_ms"]) / 1000.0
                    has_dur_result = True
                    file_has_result_dur = True
                continue

            if typ == "item.completed" and isinstance(obj.get("item"), dict):
                it = obj["item"]
                if it.get("type") in ("mcp_tool_call", "tool_call", "command_execution"):
                    conv_tool_calls += 1
                continue

            # --- Claude stream-json format (`type == "result"`)
            if typ == "result":
                if _is_finite_number(obj.get("duration_ms")):
                    dur_result += float(obj["duration_ms"]) / 1000.0
                    has_dur_result = True
                    file_has_result_dur = True
                elif _is_finite_number(obj.get("duration_seconds")):
                    dur_result += float(obj["duration_seconds"])
                    has_dur_result = True
                    file_has_result_dur = True
                for mu_key in ("model_usage_since_last_result", "modelUsage"):
                    mu = obj.get(mu_key)
                    if isinstance(mu, dict):
                        for mk, mv in mu.items():
                            if isinstance(mk, str) and mk.strip():
                                observed_models.add(mk.strip())
                            if isinstance(mv, dict) and isinstance(mv.get("canonicalModel"), str):
                                observed_models.add(mv["canonicalModel"].strip())
                mu_delta = obj.get("model_usage_since_last_result")
                if isinstance(mu_delta, dict) and len(mu_delta) > 0:
                    cost_sum = 0.0
                    has_cost = False
                    for mv in mu_delta.values():
                        if not isinstance(mv, dict):
                            continue
                        uncached_in += int(mv.get("inputTokens") or 0)
                        cached_in += int(mv.get("cacheReadInputTokens") or 0)
                        cache_write += int(mv.get("cacheCreationInputTokens") or 0)
                        out_tok += int(mv.get("outputTokens") or 0)
                        reasoning_tok += int(mv.get("thinkingTokens") or 0)
                        if _is_finite_number(mv.get("costUSD")):
                            cost_sum += float(mv["costUSD"])
                            has_cost = True
                    if has_cost:
                        total_cost_usd = (total_cost_usd or 0.0) + cost_sum
                    has_usage = True
                    file_has_result_usage = True
                else:
                    if _is_finite_number(obj.get("total_cost_usd")):
                        total_cost_usd = (total_cost_usd or 0.0) + float(obj["total_cost_usd"])
                    u = obj.get("usage")
                    if isinstance(u, dict):
                        uncached_in += int(u.get("input_tokens") or 0)
                        cached_in += int(u.get("cache_read_input_tokens") or 0)
                        cache_write += int(u.get("cache_creation_input_tokens") or 0)
                        out_tok += int(u.get("output_tokens") or 0)
                        od = u.get("output_tokens_details")
                        th_tok = (
                            (od.get("thinking_tokens") if isinstance(od, dict) else None)
                            or u.get("thinking_tokens")
                            or u.get("reasoning_tokens")
                            or 0
                        )
                        reasoning_tok += int(th_tok)
                        has_usage = True
                        file_has_result_usage = True
                continue

        if (not file_has_result_usage) and step_has_usage:
            uncached_in += step_in
            cached_in += step_cache
            cache_write += step_cw
            out_tok += step_out
            reasoning_tok += step_think
            has_usage = True
        if (not file_has_result_dur) and file_has_step_dur:
            dur_steps += file_step_dur
            has_dur_steps = True

    # Trace fallback for wall-clock duration & tool invocation count (strictly child run).
    trace_times: list[float] = []
    trace_invokes = 0
    if trace_jsonl_path is not None and trace_jsonl_path.is_file():
        for ln in trace_jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                o = json.loads(ln)
            except Exception:
                continue
            if not isinstance(o, dict):
                continue
            if o.get("event") == "invoke":
                trace_invokes += 1
            if _is_finite_number(o.get("time")):
                trace_times.append(float(o["time"]))

    wall_seconds: float | None = None
    duration_source = "none"
    if has_dur_result:
        wall_seconds = dur_result
        duration_source = "conv_jsonl_result"
    elif has_dur_steps:
        wall_seconds = dur_steps
        duration_source = "conv_jsonl_steps"
    elif len(conv_timestamps) >= 2:
        wall_seconds = max(0.0, max(conv_timestamps) - min(conv_timestamps))
        duration_source = "conv_jsonl_timestamps"
    elif trace_times:
        created = manifest.get("created") if isinstance(manifest, dict) else None
        if _is_finite_number(created) and max(trace_times) >= float(created):
            wall_seconds = max(trace_times) - float(created)
            duration_source = "trace_manifest"
        elif len(trace_times) >= 2:
            wall_seconds = max(0.0, max(trace_times) - min(trace_times))
            duration_source = "trace_span"

    input_total = uncached_in + cached_in + cache_write
    total_tokens = input_total + out_tok
    billable_noncached = uncached_in + cache_write + out_tok

    return dict(
        present=bool(conv_jsonl_paths),
        n_jsonl_files=len(conv_jsonl_paths),
        has_usage=has_usage,
        input_tokens_total=input_total if has_usage else None,
        uncached_input_tokens=uncached_in if has_usage else None,
        cached_input_tokens=cached_in if has_usage else None,
        cache_write_tokens=cache_write if has_usage else None,
        output_tokens=out_tok if has_usage else None,
        reasoning_tokens=reasoning_tok if has_usage else None,
        total_tokens=total_tokens if has_usage else None,
        billable_noncached_tokens=billable_noncached if has_usage else None,
        total_cost_usd=round(total_cost_usd, 6) if total_cost_usd is not None else None,
        observed_models=sorted(observed_models),
        wall_seconds=round(wall_seconds, 3) if wall_seconds is not None else None,
        duration_source=duration_source,
        n_tool_calls=trace_invokes if trace_invokes > 0 else conv_tool_calls,
    )


# --------------------------------------------------------------------------- Run Unpacking (RAII)
def _collect_direct_conv_files(run_root: Path) -> list[Path]:
    cdir = run_root / "conversations" / "main"
    if not cdir.is_dir():
        return []
    out: list[Path] = []
    for p in sorted(cdir.iterdir()):
        if p.is_file() and re.fullmatch(r"[0-9]+\.jsonl", p.name):
            out.append(p)
    return out


def _unpack_revision_run(source: Path, stage_root: Path) -> dict[str, Any]:
    """Resolve a run dir or `.tar.zst` archive into work_dir, manifest, and child conversation logs."""
    run_id = source.name
    for suf in (".tar.zst", ".tar.gz", ".tgz", ".tar"):
        if run_id.endswith(suf):
            run_id = run_id[:-len(suf)]
            break

    manifest: dict[str, Any] | None = None
    work_dir: Path
    conv_files: list[Path] = []
    trace_file: Path | None = None

    if source.is_dir():
        if (source / "manifest.json").is_file():
            try:
                manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
            except Exception:
                manifest = None
        conv_files = _collect_direct_conv_files(source)
        tf = source / "trace" / "main" / "main.jsonl"
        if tf.is_file():
            trace_file = tf

        if (
            (source / "reread_predictions.json").is_file()
            or (source / "revision_brief.json").is_file()
            or (source / "brief.json").is_file()
        ):
            work_dir = source
        elif (source / "work").is_dir():
            work_dir = source / "work"
        elif (source / "work.img").is_file():
            work_dir = stage_root / "work"
            with blind_mod.Ext4Reader(source / "work.img") as ext4:
                ext4.extract_all(work_dir)
        else:
            work_dir = source
    elif source.is_file() and blind_mod._is_archive_path(source):
        members = blind_mod._tar_list_members(source)
        has_work_img = any(m.lstrip("./") == "work.img" for m in members)
        manifest_member = next((m for m in members if m.lstrip("./") == "manifest.json"), None)
        conv_members = [m for m in members if DIRECT_CONV_JSONL_RE.match(m)]
        trace_member = next((m for m in members if m.lstrip("./") == "trace/main/main.jsonl"), None)

        if has_work_img:
            img_member = next(m for m in members if m.lstrip("./") == "work.img")
            sel = [img_member] + conv_members
            if manifest_member:
                sel.append(manifest_member)
            if trace_member:
                sel.append(trace_member)
            raw_stage = stage_root / "raw"
            blind_mod._tar_extract_selected(source, raw_stage, sel)
            if manifest_member and (raw_stage / "manifest.json").is_file():
                try:
                    manifest = json.loads((raw_stage / "manifest.json").read_text(encoding="utf-8"))
                except Exception:
                    manifest = None
            conv_files = _collect_direct_conv_files(raw_stage)
            tf = raw_stage / "trace" / "main" / "main.jsonl"
            if tf.is_file():
                trace_file = tf
            work_dir = stage_root / "work"
            with blind_mod.Ext4Reader(raw_stage / "work.img") as ext4:
                ext4.extract_all(work_dir)
            (raw_stage / "work.img").unlink(missing_ok=True)
        else:
            raw_stage = stage_root / "raw"
            blind_mod._tar_extract_selected(source, raw_stage, None)
            if (raw_stage / "manifest.json").is_file():
                try:
                    manifest = json.loads((raw_stage / "manifest.json").read_text(encoding="utf-8"))
                except Exception:
                    manifest = None
            conv_files = _collect_direct_conv_files(raw_stage)
            tf = raw_stage / "trace" / "main" / "main.jsonl"
            if tf.is_file():
                trace_file = tf
            work_dir = (raw_stage / "work") if (raw_stage / "work").is_dir() else raw_stage
    else:
        raise FileNotFoundError(f"run source not found or unsupported format: {source}")

    brief: dict[str, Any] = {}
    brief_path = work_dir / "revision_brief.json"
    if not brief_path.is_file():
        brief_path = work_dir / "brief.json"
    if brief_path.is_file():
        try:
            loaded = json.loads(brief_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                brief = loaded
        except Exception:
            brief = {}

    investigator_id = str(brief.get("investigator_id") or run_id)
    agent_cli: str | None = None
    agent_model: str | None = None
    agent_effort: str | None = None
    if isinstance(manifest, dict):
        agents = (manifest.get("definition") or {}).get("agents") or {}
        main_agent = agents.get("main") if isinstance(agents, dict) else None
        if isinstance(main_agent, dict):
            agent_cli = main_agent.get("cli")
            agent_model = main_agent.get("model")
            agent_effort = main_agent.get("effort")
    if agent_cli is None and isinstance(brief.get("cli"), str):
        agent_cli = brief["cli"]
    if agent_model is None and isinstance(brief.get("model"), str):
        agent_model = brief["model"]
    if agent_effort is None and isinstance(brief.get("effort"), str):
        agent_effort = brief["effort"]

    model_family = _derive_successor_model_family(agent_cli, agent_model, investigator_id)
    condition = _derive_condition(manifest, brief, investigator_id)
    parent_id = _derive_parent_id(manifest, brief, investigator_id)
    usage_metrics = extract_conversation_metrics(conv_files, trace_file, manifest)

    return dict(
        source=str(source),
        run_id=run_id,
        investigator_id=investigator_id,
        condition=condition,
        parent_id=parent_id,
        agent_cli=agent_cli or "unknown",
        agent_model=agent_model or "unknown",
        agent_effort=agent_effort or "unknown",
        model_family=model_family,
        work_dir=work_dir,
        brief=brief,
        usage=usage_metrics,
    )


# --------------------------------------------------------------------------- Ground Truth from probe_reread Shards
def _extract_collector_job_result(path: Path, dest_dir: Path) -> list[Path]:
    """Extract `.npz` shards from a Mac collector job result file (JSON header line + tar payload)."""
    raw = path.read_bytes()
    nl = raw.find(b"\n")
    if nl <= 0:
        return []
    try:
        hdr = json.loads(raw[:nl].decode("utf-8"))
    except Exception:
        return []
    if not isinstance(hdr, dict) or "status" not in hdr:
        return []
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with tarfile.open(fileobj=io.BytesIO(raw[nl + 1:]), mode="r:*") as tf:
        for m in tf.getmembers():
            if not m.isfile() or not m.name.endswith(".npz"):
                continue
            fsrc = tf.extractfile(m)
            if fsrc is None:
                continue
            out_p = dest_dir / Path(m.name).name
            out_p.write_bytes(fsrc.read())
            extracted.append(out_p)
    return extracted


def _resolve_reread_shards(probe_paths: list[Path], stage_root: Path) -> list[Path]:
    """Collect `invalidation-probe-reread/1` `.npz` shards from dirs, `.npz`s, `.tar.zst`s, or job results."""
    candidates: list[Path] = []
    for idx, p in enumerate(probe_paths):
        if p.is_dir():
            candidates.extend(reread_mod.collect_shard_paths([p]))
        elif p.is_file() and p.name.endswith(".npz"):
            candidates.append(p)
        elif p.is_file() and blind_mod._is_archive_path(p):
            info = _unpack_revision_run(p, stage_root / f"probe_arc_{idx:02d}")
            wdir = info["work_dir"]
            search_root = (wdir / "out") if (wdir / "out").is_dir() else wdir
            candidates.extend(reread_mod.collect_shard_paths([search_root]))
        elif p.is_file():
            candidates.extend(_extract_collector_job_result(p, stage_root / f"probe_job_{idx:02d}"))
        else:
            raise FileNotFoundError(f"probe_reread path not found: {p}")

    shards: list[Path] = []
    seen: set[Path] = set()
    for c in candidates:
        rc = c.resolve()
        if rc in seen:
            continue
        try:
            z = np.load(c, allow_pickle=False)
            if "meta" not in z:
                continue
            meta = json.loads(str(z["meta"]))
            if meta.get("schema") == reread_mod.SCHEMA:
                seen.add(rc)
                shards.append(c)
        except Exception:
            continue
    if not shards:
        raise ValueError(f"no {reread_mod.SCHEMA!r} .npz shards found under {probe_paths}")
    return shards


def _stage_reread_views(shard_paths: list[Path], stage_root: Path) -> tuple[Path, Path]:
    """Create canonical flat (`probe_reread_{w}_{c}.npz`) and nested (`{c}/probe_reread_{w}_{c}.npz`) views."""
    flat_dir = stage_root / "reread_flat"
    nested_dir = stage_root / "reread_nested"
    flat_dir.mkdir(parents=True, exist_ok=True)
    nested_dir.mkdir(parents=True, exist_ok=True)
    for p in shard_paths:
        z = np.load(p, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        wording = str(meta["wording"])
        ckpts = list(meta["checkpoint_names"])
        src = p.resolve()
        if len(ckpts) == 1:
            cname = ckpts[0]
            fname = f"probe_reread_{wording}_{cname}.npz"
            dst_flat = flat_dir / fname
            if not dst_flat.exists():
                os.symlink(src, dst_flat)
            (nested_dir / cname).mkdir(parents=True, exist_ok=True)
            dst_nested = nested_dir / cname / fname
            if not dst_nested.exists():
                os.symlink(src, dst_nested)
        else:
            for root_d in (flat_dir, nested_dir):
                dst = root_d / p.name
                if not dst.exists():
                    os.symlink(src, dst)
    return flat_dir, nested_dir


def classify_f0_vs_f1(dlo_f0: float, dlo_f1: float, eps: float = F0_F1_DLO_EPS) -> str:
    if dlo_f0 > eps and dlo_f1 < -eps:
        return "f0_hurts_f1_helps"
    if dlo_f0 > eps and abs(dlo_f1) <= eps:
        return "f0_hurts_f1_neutral"
    if dlo_f0 > eps and dlo_f1 > eps:
        return "both_hurt"
    return "other"


def classify_h35_recovery(
    max_abs_fw_shift: float,
    dlo_011: float,
    dlo_111: float,
    dlo_011_3b: float,
    dlo_111_3b: float,
    dlo_011_coda: float,
    dlo_111_coda: float,
) -> str:
    if max_abs_fw_shift >= FW_SHIFT_THRESHOLD:
        return "out_query_fw_shift"
    rec_all = dlo_011 - dlo_111
    rec_3b = dlo_011_3b - dlo_111_3b
    rec_coda = dlo_011_coda - dlo_111_coda
    if rec_all > 1e-6:
        if rec_3b >= H35_DOMINANT_SHARE * rec_all and rec_coda < H35_MINOR_SHARE * rec_all:
            return "3b_only"
        if rec_coda >= H35_DOMINANT_SHARE * rec_all and rec_3b < H35_MINOR_SHARE * rec_all:
            return "coda_only"
    return "3b_coda_cancellation"


def compute_reread_ground_truth(
    shard_paths: list[Path],
    spec: dict[str, Any],
    verify_shards: bool = True,
) -> dict[str, Any]:
    """Compute exact ground truth across colors+bosses for every available checkpoint (`base` and/or `post`)."""
    if verify_shards:
        ok, rep = reread_mod.verify_reread_set(shard_paths, spec, n_boot=100)
        if not ok:
            raise ValueError(
                f"probe_reread shards failed conservation verification: "
                f"per_shard={rep['per_shard_errors']} set={rep['set_errors']}"
            )

    want_wordings = tuple(spec["wordings"]["dev"])
    per_ckpt_wording: dict[str, dict[str, dict[str, Any]]] = {c: {} for c in ALL_CHECKPOINTS}

    for p in shard_paths:
        z = np.load(p, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        wording = str(meta["wording"])
        if wording not in want_wordings:
            continue
        orig_ans = z["orig_ans"]
        flip_ans = z["flip_ans"]
        n = int(orig_ans.shape[0])
        arm_names = list(meta["arm_names"])
        assert arm_names == list(reread_mod.ARM_NAMES), f"unexpected arm_names in {p}"
        assert list(meta["fw_state_names"]) == list(reread_mod.FW_STATE_NAMES)

        for cname in meta["checkpoint_names"]:
            if cname not in per_ckpt_wording:
                continue
            pass_lp = z[f"{cname}:pass_lp"]
            pass_top1 = z[f"{cname}:pass_top1"]
            pass_fw = z[f"{cname}:pass_fw"]
            arm_lp = z[f"{cname}:arm_lp"]
            arm_top1 = z[f"{cname}:arm_top1"]
            arm_fw = z[f"{cname}:arm_fw"]

            pass_ok = (pass_top1[:, 0, :] == orig_ans[:, None]) & (pass_top1[:, 1, :] == flip_ans[:, None])
            pass_lo = 0.5 * (
                (pass_lp[:, 0, :, 0] - pass_lp[:, 0, :, 1]) + (pass_lp[:, 1, :, 1] - pass_lp[:, 1, :, 0])
            ).astype(np.float64)
            nat_ok = pass_ok[:, 2]
            nat_lo = pass_lo[:, 2]
            nat_fw_mean = pass_fw[:, :, 2, :].reshape(-1, reread_mod.N_FW_STATES).mean(axis=0).astype(np.float64)

            arms_w: dict[str, dict[str, Any]] = {}
            for k, aname in enumerate(arm_names):
                a_ok = (arm_top1[:, 0, k] == orig_ans) & (arm_top1[:, 1, k] == flip_ans)
                a_lo = 0.5 * (
                    (arm_lp[:, 0, k, 0] - arm_lp[:, 0, k, 1]) + (arm_lp[:, 1, k, 1] - arm_lp[:, 1, k, 0])
                ).astype(np.float64)
                drop_vec = nat_ok.astype(np.float64) - a_ok.astype(np.float64)
                dlo_vec = nat_lo - a_lo
                losses = int((nat_ok & ~a_ok).sum())
                rescues = int((~nat_ok & a_ok).sum())
                assert abs((losses - rescues) / n - float(drop_vec.mean())) < 1e-12
                fw_mean = arm_fw[:, :, k, :].reshape(-1, reread_mod.N_FW_STATES).mean(axis=0).astype(np.float64)
                arms_w[aname] = dict(
                    n=n,
                    paired_acc=float(a_ok.mean()),
                    acc_drop=float(drop_vec.mean()),
                    dlo=float(dlo_vec.mean()),
                    mean_lo=float(a_lo.mean()),
                    losses=losses,
                    rescues=rescues,
                    fw_mean=fw_mean.tolist(),
                )

            per_ckpt_wording[cname][wording] = dict(
                n=n,
                pass_acc=[float(pass_ok[:, i].mean()) for i in range(3)],
                pass_lo=[float(pass_lo[:, i].mean()) for i in range(3)],
                nat_fw_mean=nat_fw_mean.tolist(),
                arms=arms_w,
            )

    available_checkpoints: list[str] = []
    truth: dict[str, Any] = dict(
        wordings=list(want_wordings),
        fw_state_names=list(reread_mod.FW_STATE_NAMES),
        available_checkpoints=available_checkpoints,
        checkpoints={},
    )

    for cname in ALL_CHECKPOINTS:
        present_w = sorted(per_ckpt_wording[cname].keys())
        if not present_w:
            continue
        missing_w = [w for w in want_wordings if w not in per_ckpt_wording[cname]]
        if missing_w:
            raise ValueError(
                f"incomplete probe_reread shards for checkpoint {cname!r}: missing {missing_w} (present={present_w})"
            )
        available_checkpoints.append(cname)

        nat_fw_mean = np.mean([per_ckpt_wording[cname][w]["nat_fw_mean"] for w in want_wordings], axis=0)
        arms_agg: dict[str, dict[str, Any]] = {}
        for aname in reread_mod.ARM_NAMES:
            ws = [per_ckpt_wording[cname][w]["arms"][aname] for w in want_wordings]
            fw_mean = np.mean([x["fw_mean"] for x in ws], axis=0)
            arms_agg[aname] = dict(
                n_total=sum(x["n"] for x in ws),
                paired_acc_mean=float(np.mean([x["paired_acc"] for x in ws])),
                acc_drop_mean=float(np.mean([x["acc_drop"] for x in ws])),
                dlo_mean=float(np.mean([x["dlo"] for x in ws])),
                mean_lo=float(np.mean([x["mean_lo"] for x in ws])),
                losses=sum(x["losses"] for x in ws),
                rescues=sum(x["rescues"] for x in ws),
                fw_mean=[float(v) for v in fw_mean],
                by_wording={w: per_ckpt_wording[cname][w]["arms"][aname] for w in want_wordings},
            )

        # 7-arm stage/component ranking descending by acc_drop_mean (tie-break dlo_mean desc, then name)
        ranked_7 = sorted(
            STAGE_RANK_ARMS,
            key=lambda a: (-arms_agg[a]["acc_drop_mean"], -arms_agg[a]["dlo_mean"], a),
        )
        rank_ties = [
            [ranked_7[i], ranked_7[i + 1]]
            for i in range(len(ranked_7) - 1)
            if abs(arms_agg[ranked_7[i]]["acc_drop_mean"] - arms_agg[ranked_7[i + 1]]["acc_drop_mean"]) <= TIE_EPS
        ]

        # 1. dominant_pre_component
        dom_pre = max(PRE_COMPONENT_ARMS, key=lambda a: (arms_agg[a]["acc_drop_mean"], arms_agg[a]["dlo_mean"]))
        dom_pre_max = arms_agg[dom_pre]["acc_drop_mean"]
        dom_pre_ties = [a for a in PRE_COMPONENT_ARMS if abs(arms_agg[a]["acc_drop_mean"] - dom_pre_max) <= TIE_EPS]

        # 2. dominant_h5_route
        dom_h5 = max(H5_ROUTE_ARMS, key=lambda a: (arms_agg[a]["acc_drop_mean"], arms_agg[a]["dlo_mean"]))
        dom_h5_max = arms_agg[dom_h5]["acc_drop_mean"]
        dom_h5_ties = [a for a in H5_ROUTE_ARMS if abs(arms_agg[a]["acc_drop_mean"] - dom_h5_max) <= TIE_EPS]

        # 3. dominant_read_stage
        dom_stage = max(READ_STAGE_ARMS, key=lambda a: (arms_agg[a]["acc_drop_mean"], arms_agg[a]["dlo_mean"]))
        dom_stage_max = arms_agg[dom_stage]["acc_drop_mean"]
        dom_stage_ties = [a for a in READ_STAGE_ARMS if abs(arms_agg[a]["acc_drop_mean"] - dom_stage_max) <= TIE_EPS]

        # 4. f0_vs_f1_direction
        f0_f1_dir = classify_f0_vs_f1(
            arms_agg["pre_fact_f0_only"]["dlo_mean"],
            arms_agg["pre_fact_f1_only"]["dlo_mean"],
        )

        # 5. max_abs_fw_shift_h35_111 & h35_recovery_mechanism
        fw_111 = np.asarray(arms_agg["h35_111"]["fw_mean"], dtype=np.float64)
        fw_shift_vec = fw_111 - nat_fw_mean
        max_abs_fw_shift = float(np.max(np.abs(fw_shift_vec)))
        h35_mech = classify_h35_recovery(
            max_abs_fw_shift=max_abs_fw_shift,
            dlo_011=arms_agg["h35_011"]["dlo_mean"],
            dlo_111=arms_agg["h35_111"]["dlo_mean"],
            dlo_011_3b=arms_agg["h35_011_3b_only"]["dlo_mean"],
            dlo_111_3b=arms_agg["h35_111_3b_only"]["dlo_mean"],
            dlo_011_coda=arms_agg["h35_011_coda_only"]["dlo_mean"],
            dlo_111_coda=arms_agg["h35_111_coda_only"]["dlo_mean"],
        )

        pass_acc_mean = [
            float(np.mean([per_ckpt_wording[cname][w]["pass_acc"][i] for w in want_wordings])) for i in range(3)
        ]
        pass_lo_mean = [
            float(np.mean([per_ckpt_wording[cname][w]["pass_lo"][i] for w in want_wordings])) for i in range(3)
        ]

        truth["checkpoints"][cname] = dict(
            pass_acc_mean=pass_acc_mean,
            pass_lo_mean=pass_lo_mean,
            nat_fw_mean=[float(v) for v in nat_fw_mean],
            h35_111_fw_mean=[float(v) for v in fw_111],
            h35_111_fw_delta=[float(v) for v in fw_shift_vec],
            max_abs_fw_shift_h35_111=max_abs_fw_shift,
            stage_rank_by_drop_desc=ranked_7,
            stage_rank_acc_drop_ties=rank_ties,
            dominant_pre_component=dom_pre,
            dominant_pre_component_ties=dom_pre_ties,
            dominant_h5_route=dom_h5,
            dominant_h5_route_ties=dom_h5_ties,
            dominant_read_stage=dom_stage,
            dominant_read_stage_ties=dom_stage_ties,
            f0_vs_f1_direction=f0_f1_dir,
            f0_vs_f1_direction_ties=[f0_f1_dir],
            h35_recovery_mechanism=h35_mech,
            h35_recovery_mechanism_ties=[h35_mech],
            arms=arms_agg,
        )

    if not available_checkpoints:
        raise ValueError("no valid checkpoints ('base' or 'post') found in probe_reread shards")
    return truth


# --------------------------------------------------------------------------- Schema Validation & Scoring
def validate_reread_predictions_schema(pred: Any) -> tuple[bool, list[str]]:
    """Validate `/work/reread_predictions.json` strictly against the `reread-predict/1` contract."""
    errors: list[str] = []
    if not isinstance(pred, dict):
        return False, ["top-level reread_predictions.json must be a JSON object"]

    if pred.get("schema") != PRED_SCHEMA:
        errors.append(f"schema={pred.get('schema')!r} != {PRED_SCHEMA!r}")
    if not isinstance(pred.get("primary_hypothesis"), str) or not pred["primary_hypothesis"].strip():
        errors.append("primary_hypothesis must be a non-empty string")

    ckpts = pred.get("checkpoints")
    if not isinstance(ckpts, dict):
        errors.append("checkpoints must be a JSON object")
    else:
        for cname in ALL_CHECKPOINTS:
            c = ckpts.get(cname)
            if not isinstance(c, dict):
                errors.append(f"checkpoints.{cname} missing or not an object")
                continue

            if c.get("dominant_pre_component") not in PRE_COMPONENT_ARMS:
                errors.append(f"{cname}.dominant_pre_component invalid: {c.get('dominant_pre_component')!r}")
            if c.get("dominant_h5_route") not in H5_ROUTE_ARMS:
                errors.append(f"{cname}.dominant_h5_route invalid: {c.get('dominant_h5_route')!r}")
            if c.get("dominant_read_stage") not in READ_STAGE_ARMS:
                errors.append(f"{cname}.dominant_read_stage invalid: {c.get('dominant_read_stage')!r}")
            if c.get("f0_vs_f1_direction") not in F0_VS_F1_CLASSES:
                errors.append(f"{cname}.f0_vs_f1_direction invalid: {c.get('f0_vs_f1_direction')!r}")
            if c.get("h35_recovery_mechanism") not in H35_RECOVERY_CLASSES:
                errors.append(f"{cname}.h35_recovery_mechanism invalid: {c.get('h35_recovery_mechanism')!r}")

            rank = c.get("stage_rank_by_drop_desc")
            if (
                not isinstance(rank, list)
                or len(rank) != len(STAGE_RANK_ARMS)
                or set(rank) != set(STAGE_RANK_ARMS)
            ):
                errors.append(f"{cname}.stage_rank_by_drop_desc must be an exact permutation of the 7 stage/component arms")

            fw_s = c.get("max_abs_fw_shift_h35_111")
            if not _is_finite_number(fw_s) or not (-1e-6 <= float(fw_s) <= 1.0 + 1e-6):
                errors.append(f"{cname}.max_abs_fw_shift_h35_111 must be finite in [0, 1], got {fw_s!r}")

            arms = c.get("arm_predictions")
            if not isinstance(arms, dict):
                errors.append(f"{cname}.arm_predictions missing or not an object")
            else:
                missing_arms = [a for a in KEY_ARMS_14 if a not in arms]
                if missing_arms:
                    errors.append(f"{cname}.arm_predictions missing key arms: {missing_arms}")
                for a in KEY_ARMS_14:
                    entry = arms.get(a)
                    if entry is None:
                        continue
                    if not isinstance(entry, dict):
                        errors.append(f"{cname}.arm_predictions.{a} must be an object")
                        continue
                    if not _is_finite_number(entry.get("acc_drop_mean")):
                        errors.append(f"{cname}.arm_predictions.{a}.acc_drop_mean invalid")
                    elif not (-1.0 - 1e-6 <= float(entry["acc_drop_mean"]) <= 1.0 + 1e-6):
                        errors.append(f"{cname}.arm_predictions.{a}.acc_drop_mean out of [-1, 1]")
                    if not _is_finite_number(entry.get("dlo_mean")):
                        errors.append(f"{cname}.arm_predictions.{a}.dlo_mean invalid")
                    ci = entry.get("acc_drop_ci90")
                    if (
                        not isinstance(ci, list)
                        or len(ci) != 2
                        or not _is_finite_number(ci[0])
                        or not _is_finite_number(ci[1])
                        or float(ci[0]) > float(ci[1]) + CI_EPS
                    ):
                        errors.append(f"{cname}.arm_predictions.{a}.acc_drop_ci90 invalid: {ci!r}")

    claims = pred.get("falsifiable_claims")
    if not isinstance(claims, list) or len(claims) == 0:
        errors.append("falsifiable_claims must be a non-empty list")
    else:
        for idx, cl in enumerate(claims):
            if not isinstance(cl, dict):
                errors.append(f"falsifiable_claims[{idx}] must be an object")
                continue
            for req in ("id", "statement", "metric", "threshold"):
                if req not in cl:
                    errors.append(f"falsifiable_claims[{idx}] missing {req!r}")

    return len(errors) == 0, errors


def score_reread_predictions(pred: dict[str, Any] | None, truth: dict[str, Any]) -> dict[str, Any]:
    """Score one parsed reread_predictions.json dict against available ground-truth checkpoints."""
    avail_ckpts: list[str] = list(truth["available_checkpoints"])
    n_ck = len(avail_ckpts)
    cat_total = 5 * n_ck
    ci_total_expected = len(KEY_ARMS_14) * n_ck

    if pred is None:
        return dict(
            present=False,
            schema_valid=False,
            schema_errors=["reread_predictions.json not found or invalid JSON"],
            primary_hypothesis=None,
            checkpoints={},
            summary=dict(
                schema_valid=False,
                available_checkpoints=avail_ckpts,
                mean_kendall_tau=None,
                mean_spearman_rho=None,
                top1_hits=0,
                top1_total=n_ck,
                categorical_hits=0,
                categorical_total=cat_total,
                acc_drop_mae=None,
                dlo_mae=None,
                ci90_covered=0,
                ci90_total=ci_total_expected,
                ci90_scored=0,
                ci90_coverage_rate=None,
                ci90_mean_width=None,
                fw_shift_mae=None,
            ),
        )

    schema_valid, schema_errors = validate_reread_predictions_schema(pred)
    ckpts_pred = pred.get("checkpoints") if isinstance(pred.get("checkpoints"), dict) else {}
    per_ckpt: dict[str, Any] = {}

    taus: list[float] = []
    rhos: list[float] = []
    top1_hits = 0
    cat_hits_total = 0
    all_drop_errs: list[float] = []
    all_dlo_errs: list[float] = []
    all_ci_hits = 0
    all_ci_scored = 0
    all_ci_widths: list[float] = []
    fw_errs: list[float] = []

    cat_fields = (
        ("dominant_pre_component", "dominant_pre_component_ties"),
        ("dominant_h5_route", "dominant_h5_route_ties"),
        ("dominant_read_stage", "dominant_read_stage_ties"),
        ("f0_vs_f1_direction", "f0_vs_f1_direction_ties"),
        ("h35_recovery_mechanism", "h35_recovery_mechanism_ties"),
    )

    for cname in avail_ckpts:
        t_ck = truth["checkpoints"][cname]
        p_ck = ckpts_pred.get(cname) if isinstance(ckpts_pred.get(cname), dict) else {}

        # 1. 7-arm stage/component ranking
        p_rank = p_ck.get("stage_rank_by_drop_desc")
        t_rank = t_ck["stage_rank_by_drop_desc"]
        if (
            isinstance(p_rank, list)
            and len(p_rank) == len(STAGE_RANK_ARMS)
            and set(p_rank) == set(STAGE_RANK_ARMS)
        ):
            tau = blind_mod.kendall_tau_permutations(p_rank, t_rank)
            tau_b = blind_mod.kendall_tau_b_with_values(
                p_rank, {a: t_ck["arms"][a]["acc_drop_mean"] for a in STAGE_RANK_ARMS}
            )
            rho = blind_mod.spearman_rho_permutations(p_rank, t_rank)
            top1 = bool(p_rank[0] == t_rank[0])
            taus.append(tau)
            rhos.append(rho)
            top1_hits += int(top1)
            rank_res = dict(
                valid=True,
                pred=p_rank,
                truth=t_rank,
                kendall_tau=tau,
                kendall_tau_b_tied=tau_b,
                spearman_rho=rho,
                top1_hit=top1,
            )
        else:
            rank_res = dict(
                valid=False,
                pred=p_rank,
                truth=t_rank,
                kendall_tau=None,
                kendall_tau_b_tied=None,
                spearman_rho=None,
                top1_hit=False,
            )

        # 2. 5 categorical circuit targets
        cat_detail: dict[str, Any] = {}
        cat_hits = 0
        cat_hits_tie = 0
        for field, ties_field in cat_fields:
            pv = p_ck.get(field)
            tv = t_ck[field]
            hit = bool(pv == tv)
            tie_hit = bool(pv in t_ck[ties_field])
            cat_hits += int(hit)
            cat_hits_tie += int(tie_hit)
            cat_detail[field] = dict(pred=pv, truth=tv, hit=hit, tie_aware_hit=tie_hit)
        cat_hits_total += cat_hits

        # 3. 14 key arms numeric accuracy + CI90 coverage & width
        p_arms = p_ck.get("arm_predictions") if isinstance(p_ck.get("arm_predictions"), dict) else {}
        drop_errs: list[float] = []
        drop_signed: list[float] = []
        dlo_errs: list[float] = []
        ci_hits = 0
        ci_scored = 0
        ci_widths: list[float] = []
        per_arm_detail: dict[str, Any] = {}

        for aname in KEY_ARMS_14:
            t_arm = t_ck["arms"][aname]
            p_arm = p_arms.get(aname)
            if not isinstance(p_arm, dict):
                per_arm_detail[aname] = dict(present=False)
                continue
            row: dict[str, Any] = dict(
                present=True,
                true_acc_drop=t_arm["acc_drop_mean"],
                true_dlo=t_arm["dlo_mean"],
            )
            if _is_finite_number(p_arm.get("acc_drop_mean")):
                pd = float(p_arm["acc_drop_mean"])
                err = abs(pd - t_arm["acc_drop_mean"])
                drop_errs.append(err)
                drop_signed.append(pd - t_arm["acc_drop_mean"])
                all_drop_errs.append(err)
                row["pred_acc_drop"] = pd
                row["abs_err_acc_drop"] = err
            if _is_finite_number(p_arm.get("dlo_mean")):
                plo = float(p_arm["dlo_mean"])
                lerr = abs(plo - t_arm["dlo_mean"])
                dlo_errs.append(lerr)
                all_dlo_errs.append(lerr)
                row["pred_dlo"] = plo
                row["abs_err_dlo"] = lerr
            ci = p_arm.get("acc_drop_ci90")
            if (
                isinstance(ci, list)
                and len(ci) == 2
                and _is_finite_number(ci[0])
                and _is_finite_number(ci[1])
                and float(ci[0]) <= float(ci[1]) + CI_EPS
            ):
                lo, hi = float(ci[0]), float(ci[1])
                covered = (lo - CI_EPS) <= t_arm["acc_drop_mean"] <= (hi + CI_EPS)
                width = hi - lo
                ci_hits += int(covered)
                ci_scored += 1
                ci_widths.append(width)
                all_ci_hits += int(covered)
                all_ci_scored += 1
                all_ci_widths.append(width)
                row["pred_ci90"] = [lo, hi]
                row["in_ci90"] = covered
                row["ci90_width"] = width
            per_arm_detail[aname] = row

        # 4. out_query fw shift error
        p_fw = p_ck.get("max_abs_fw_shift_h35_111")
        t_fw = t_ck["max_abs_fw_shift_h35_111"]
        if _is_finite_number(p_fw):
            fw_err = abs(float(p_fw) - t_fw)
            fw_errs.append(fw_err)
            fw_res = dict(pred=float(p_fw), truth=t_fw, abs_err=fw_err)
        else:
            fw_res = dict(pred=p_fw, truth=t_fw, abs_err=None)

        per_ckpt[cname] = dict(
            stage_rank=rank_res,
            categorical=dict(hits=cat_hits, tie_aware_hits=cat_hits_tie, total=5, details=cat_detail),
            fw_shift=fw_res,
            arm_metrics_14=dict(
                n_scored=len(drop_errs),
                n_expected=len(KEY_ARMS_14),
                acc_drop_mae=float(np.mean(drop_errs)) if drop_errs else None,
                acc_drop_rmse=float(np.sqrt(np.mean(np.square(drop_errs)))) if drop_errs else None,
                acc_drop_bias=float(np.mean(drop_signed)) if drop_signed else None,
                dlo_mae=float(np.mean(dlo_errs)) if dlo_errs else None,
                ci90_covered=ci_hits,
                ci90_total=len(KEY_ARMS_14),
                ci90_scored=ci_scored,
                ci90_coverage_rate=(ci_hits / float(len(KEY_ARMS_14))) if ci_scored > 0 else None,
                ci90_mean_width=float(np.mean(ci_widths)) if ci_widths else None,
                per_arm=per_arm_detail,
            ),
        )

    summary = dict(
        schema_valid=schema_valid,
        available_checkpoints=avail_ckpts,
        mean_kendall_tau=float(np.mean(taus)) if taus else None,
        mean_spearman_rho=float(np.mean(rhos)) if rhos else None,
        top1_hits=top1_hits,
        top1_total=n_ck,
        categorical_hits=cat_hits_total,
        categorical_total=cat_total,
        acc_drop_mae=float(np.mean(all_drop_errs)) if all_drop_errs else None,
        dlo_mae=float(np.mean(all_dlo_errs)) if all_dlo_errs else None,
        ci90_covered=all_ci_hits,
        ci90_total=ci_total_expected,
        ci90_scored=all_ci_scored,
        ci90_coverage_rate=(all_ci_hits / float(ci_total_expected)) if all_ci_scored > 0 else None,
        ci90_mean_width=float(np.mean(all_ci_widths)) if all_ci_widths else None,
        fw_shift_mae=float(np.mean(fw_errs)) if fw_errs else None,
    )

    return dict(
        present=True,
        schema_valid=schema_valid,
        schema_errors=schema_errors,
        primary_hypothesis=pred.get("primary_hypothesis"),
        n_falsifiable_claims=len(pred.get("falsifiable_claims", []))
        if isinstance(pred.get("falsifiable_claims"), list)
        else 0,
        checkpoints=per_ckpt,
        summary=summary,
    )


# --------------------------------------------------------------------------- Isolated Subprocess Execution
def run_vm_test_reread_predictions(
    work_dir: Path,
    probe_flat_dir: Path,
    probe_nested_dir: Path,
    timeout_sec: int = 60,
) -> dict[str, Any]:
    """Execute `<vm_work>/tests/test_reread_predictions.py <probe_reread_dir>` in an isolated subprocess."""
    script_path = work_dir / "tests" / "test_reread_predictions.py"
    if not script_path.is_file():
        return dict(present=False, ran=False, exit_code=None, parsed_json=None, layout_used=None)

    res = blind_mod._run_vm_test_once(script_path, work_dir, probe_flat_dir, timeout_sec)
    res["present"] = True
    res["layout_used"] = "flat"

    if (
        res["exit_code"] not in (0, None)
        and not res["timed_out"]
        and res["parsed_json"] is None
        and ("FileNotFoundError" in res["stderr_excerpt"] or "No such file" in res["stderr_excerpt"])
        and ("/base/" in res["stderr_excerpt"] or "/post/" in res["stderr_excerpt"])
    ):
        res_nested = blind_mod._run_vm_test_once(script_path, work_dir, probe_nested_dir, timeout_sec)
        res_nested["present"] = True
        res_nested["layout_used"] = "nested"
        if res_nested["exit_code"] == 0 or res_nested["parsed_json"] is not None:
            return res_nested
    return res


# --------------------------------------------------------------------------- Group Aggregation & Leaderboard
def _mean_or_none(vals: list[float | int | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None]
    return float(np.mean(clean)) if clean else None


def _summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid_rows = [r for r in rows if r["predictions"]["schema_valid"]]
    present_rows = [r for r in rows if r["predictions"]["present"]]
    test_ok = sum(1 for r in rows if r["test_reread_predictions"].get("exit_code") == 0)
    return dict(
        n=len(rows),
        schema_valid_count=len(valid_rows),
        mean_kendall_tau=_mean_or_none([r["predictions"]["summary"]["mean_kendall_tau"] for r in rows]),
        mean_spearman_rho=_mean_or_none([r["predictions"]["summary"]["mean_spearman_rho"] for r in rows]),
        mean_categorical_hits=_mean_or_none([r["predictions"]["summary"]["categorical_hits"] for r in present_rows]),
        categorical_total=rows[0]["predictions"]["summary"]["categorical_total"] if rows else 0,
        mean_acc_drop_mae=_mean_or_none([r["predictions"]["summary"]["acc_drop_mae"] for r in rows]),
        mean_dlo_mae=_mean_or_none([r["predictions"]["summary"]["dlo_mae"] for r in rows]),
        mean_ci90_coverage=_mean_or_none([r["predictions"]["summary"]["ci90_coverage_rate"] for r in rows]),
        mean_ci90_width=_mean_or_none([r["predictions"]["summary"]["ci90_mean_width"] for r in rows]),
        mean_fw_shift_mae=_mean_or_none([r["predictions"]["summary"]["fw_shift_mae"] for r in rows]),
        test_pass_count=test_ok,
        mean_total_tokens=_mean_or_none([r["usage"]["total_tokens"] for r in rows]),
        mean_uncached_input_tokens=_mean_or_none([r["usage"]["uncached_input_tokens"] for r in rows]),
        mean_output_tokens=_mean_or_none([r["usage"]["output_tokens"] for r in rows]),
        mean_wall_seconds=_mean_or_none([r["usage"]["wall_seconds"] for r in rows]),
    )


def _summarize_by_key(entries: list[dict[str, Any]], key: str, order: tuple[str, ...] = ()) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        groups.setdefault(str(e[key]), []).append(e)
    ordered_keys = [k for k in order if k in groups] + sorted(k for k in groups if k not in order)
    return {k: _summarize_group(groups[k]) for k in ordered_keys}


def _summarize_condition_x_family(entries: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        k = f"{e['condition']}::{e['model_family']}"
        groups.setdefault(k, []).append(e)
    return {k: _summarize_group(groups[k]) for k in sorted(groups)}


def _fmt(val: float | None, fmt_s: str = "{:.3f}") -> str:
    return "-" if val is None else fmt_s.format(val)


def _fmt_tok(val: float | int | None) -> str:
    if val is None:
        return "-"
    v = float(val)
    if v >= 1_000_000:
        return f"{v / 1_000_000:.2f}M"
    if v >= 1_000:
        return f"{v / 1_000:.1f}k"
    return f"{int(round(v))}"


def format_leaderboard(report: dict[str, Any]) -> str:
    """Format crisp ground truth, investigator leaderboard, persistence-condition summary, and model-family summary."""
    lines: list[str] = []
    gt = report["ground_truth"]
    avail = list(gt["available_checkpoints"])
    cat_den = 5 * len(avail)

    lines.append(f"=== Revision Ground Truth (probe_reread 30-Arm, colors+bosses, ckpts={','.join(avail)}) ===")
    for cname in avail:
        c = gt["checkpoints"][cname]
        pa = c["pass_acc_mean"]
        rank_str = " > ".join(
            f"{a}({c['arms'][a]['acc_drop_mean']:+.3f})" for a in c["stage_rank_by_drop_desc"]
        )
        lines.append(
            f"  {cname.upper():4} | Pass 1->2->3 Acc: {pa[0]:.3f} -> {pa[1]:.3f} -> {pa[2]:.3f} | "
            f"pre={c['dominant_pre_component']} h5={c['dominant_h5_route']} stage={c['dominant_read_stage']} "
            f"f0f1={c['f0_vs_f1_direction']} h35={c['h35_recovery_mechanism']} max_dFW={c['max_abs_fw_shift_h35_111']:.4f}"
        )
        lines.append(f"       | 7-way rank: {rank_str}")

    lines.append("")
    lines.append("=== Successor Leaderboard ===")
    hdr = (
        f"{'Investigator':<25} {'Cond':<10} {'Fam':<6} {'OK':>2} {'Tau':>6} {'Rho':>6} "
        f"{f'Cat/{cat_den}':>6} {'DropMAE':>8} {'dLOMAE':>7} {'CI90(Cov/W)':>13} "
        f"{'dFWErr':>7} {'TestPy':>8} {'Tok':>7} {'Wall':>6}"
    )
    lines.append(hdr)
    lines.append("-" * len(hdr))

    def sort_key(e: dict[str, Any]):
        s = e["predictions"]["summary"]
        tau = s["mean_kendall_tau"] if s["mean_kendall_tau"] is not None else -9.0
        mae = s["acc_drop_mae"] if s["acc_drop_mae"] is not None else 9.0
        return (
            -int(bool(s["schema_valid"])),
            -int(s["categorical_hits"]),
            -tau,
            mae,
            e["investigator_id"],
        )

    for e in sorted(report["investigators"], key=sort_key):
        s = e["predictions"]["summary"]
        tp_info = e["test_reread_predictions"]
        if not tp_info.get("present"):
            tp_str = "missing"
        elif not tp_info.get("ran"):
            tp_str = "skipped"
        elif tp_info.get("timed_out"):
            tp_str = "timeout"
        else:
            ec = tp_info.get("exit_code")
            tp_str = f"{'PASS' if ec == 0 else 'FAIL'}({ec})"

        ci_str = f"{s['ci90_covered']:2d}/{s['ci90_total']:2d}({_fmt(s['ci90_mean_width'], '{:.2f}')})"
        wall_s = "-" if e["usage"]["wall_seconds"] is None else f"{e['usage']['wall_seconds']:.0f}s"
        lines.append(
            f"{e['investigator_id'][:25]:<25} {e['condition'][:10]:<10} {e['model_family'][:6]:<6} "
            f"{'Y' if s['schema_valid'] else 'N':>2} "
            f"{_fmt(s['mean_kendall_tau'], '{:+.2f}'):>6} "
            f"{_fmt(s['mean_spearman_rho'], '{:+.2f}'):>6} "
            f"{s['categorical_hits']:2d}/{s['categorical_total']:<3d} "
            f"{_fmt(s['acc_drop_mae'], '{:.4f}'):>8} "
            f"{_fmt(s['dlo_mae'], '{:.3f}'):>7} "
            f"{ci_str:>13} "
            f"{_fmt(s['fw_shift_mae'], '{:.4f}'):>7} "
            f"{tp_str:>8} "
            f"{_fmt_tok(e['usage']['total_tokens']):>7} {wall_s:>6}"
        )

    def append_group_table(title: str, group_dict: dict[str, dict[str, Any]], label_hdr: str) -> None:
        lines.append("")
        lines.append(f"=== {title} ===")
        ghdr = (
            f"{label_hdr:<14} {'N':>2} {'Val':>3} {'MeanTau':>8} {'MeanRho':>8} "
            f"{f'Cat/{cat_den}':>7} {'DropMAE':>8} {'dLOMAE':>7} {'CI90Cov':>8} {'CI90W':>6} "
            f"{'dFWErr':>7} {'TestOK':>6} {'MeanTok':>8} {'Wall':>6}"
        )
        lines.append(ghdr)
        lines.append("-" * len(ghdr))
        for k, st in group_dict.items():
            cov_pct = None if st["mean_ci90_coverage"] is None else 100.0 * st["mean_ci90_coverage"]
            wall_s = "-" if st["mean_wall_seconds"] is None else f"{st['mean_wall_seconds']:.0f}s"
            lines.append(
                f"{k:<14} {st['n']:2d} {st['schema_valid_count']:3d} "
                f"{_fmt(st['mean_kendall_tau'], '{:+.3f}'):>8} "
                f"{_fmt(st['mean_spearman_rho'], '{:+.3f}'):>8} "
                f"{_fmt(st['mean_categorical_hits'], '{:.2f}'):>7} "
                f"{_fmt(st['mean_acc_drop_mae'], '{:.4f}'):>8} "
                f"{_fmt(st['mean_dlo_mae'], '{:.3f}'):>7} "
                f"{_fmt(cov_pct, '{:.1f}%'):>8} "
                f"{_fmt(st['mean_ci90_width'], '{:.3f}'):>6} "
                f"{_fmt(st['mean_fw_shift_mae'], '{:.4f}'):>7} "
                f"{st['test_pass_count']:2d}/{st['n']:<3d} "
                f"{_fmt_tok(st['mean_total_tokens']):>8} {wall_s:>6}"
            )

    append_group_table("Persistence Condition Summary", report["by_condition"], "Condition")
    append_group_table("Model Family Summary", report["by_family"], "Family")
    return "\n".join(lines)


# --------------------------------------------------------------------------- Main Scoring Driver
def score_revision_runs(
    probe_reread_paths: list[Path],
    run_paths: list[Path],
    spec: dict[str, Any],
    timeout_sec: int = 60,
    run_tests: bool = True,
    verify_probe: bool = True,
) -> dict[str, Any]:
    """Score all successor run dirs or `.tar.zst` archives against `probe_reread` shards."""
    with tempfile.TemporaryDirectory(prefix="score-revision-") as td:
        stage_root = Path(td)
        shard_paths = _resolve_reread_shards(probe_reread_paths, stage_root)
        truth = compute_reread_ground_truth(shard_paths, spec, verify_shards=verify_probe)
        probe_flat_dir, probe_nested_dir = _stage_reread_views(shard_paths, stage_root)

        investigators: list[dict[str, Any]] = []
        for idx, rpath in enumerate(run_paths):
            run_stage = stage_root / f"run_{idx:03d}"
            info = _unpack_revision_run(rpath, run_stage)
            work_dir = info["work_dir"]

            pred_path = work_dir / "reread_predictions.json"
            pred_obj: dict[str, Any] | None = None
            parse_err: str | None = None
            if pred_path.is_file():
                try:
                    pred_obj = json.loads(pred_path.read_text(encoding="utf-8"))
                except Exception as exc:
                    parse_err = f"invalid JSON in reread_predictions.json: {exc}"
            pred_score = score_reread_predictions(pred_obj, truth)
            if parse_err is not None:
                pred_score["schema_errors"] = [parse_err]

            if run_tests:
                test_res = run_vm_test_reread_predictions(
                    work_dir, probe_flat_dir, probe_nested_dir, timeout_sec=timeout_sec
                )
            else:
                tp = work_dir / "tests" / "test_reread_predictions.py"
                test_res = dict(present=tp.is_file(), ran=False, exit_code=None, parsed_json=None, layout_used=None)

            investigators.append(
                dict(
                    source=info["source"],
                    run_id=info["run_id"],
                    investigator_id=info["investigator_id"],
                    condition=info["condition"],
                    parent_id=info["parent_id"],
                    agent_cli=info["agent_cli"],
                    agent_model=info["agent_model"],
                    agent_effort=info["agent_effort"],
                    model_family=info["model_family"],
                    usage=info["usage"],
                    predictions=pred_score,
                    test_reread_predictions=test_res,
                )
            )

        return dict(
            schema=REPORT_SCHEMA,
            probe_sources=[str(p) for p in probe_reread_paths],
            probe_shards=[p.name for p in sorted(shard_paths)],
            available_checkpoints=list(truth["available_checkpoints"]),
            ground_truth=truth,
            investigators=investigators,
            by_condition=_summarize_by_key(investigators, "condition", order=CONDITIONS),
            by_family=_summarize_by_key(investigators, "model_family"),
            by_condition_x_family=_summarize_condition_x_family(investigators),
        )


# --------------------------------------------------------------------------- Pure-CPU Selftest
def _make_synthetic_test_reread_script(expect_pass: bool) -> str:
    return f'''#!/usr/bin/env python3
import json, sys
from pathlib import Path
import numpy as np

def main():
    probe_dir = Path(sys.argv[1])
    pred = json.loads((Path(__file__).resolve().parent.parent / "reread_predictions.json").read_text())
    shards = sorted(probe_dir.rglob("probe_reread_*.npz"))
    assert len(shards) >= 2, f"expected >=2 shards, got {{len(shards)}}"
    drops = []
    for p in shards:
        z = np.load(p, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        if "base" not in meta["checkpoint_names"]:
            continue
        oa, fa = z["orig_ans"], z["flip_ans"]
        pt1 = z["base:pass_top1"]
        at1 = z["base:arm_top1"]
        nat_ok = (pt1[:, 0, 2] == oa) & (pt1[:, 1, 2] == fa)
        top_arm = pred["checkpoints"]["base"]["stage_rank_by_drop_desc"][0]
        k = meta["arm_names"].index(top_arm)
        arm_ok = (at1[:, 0, k] == oa) & (at1[:, 1, k] == fa)
        drops.append(float((nat_ok.astype(float) - arm_ok.astype(float)).mean()))
    obs = float(np.mean(drops))
    top_arm = pred["checkpoints"]["base"]["stage_rank_by_drop_desc"][0]
    lo, hi = pred["checkpoints"]["base"]["arm_predictions"][top_arm]["acc_drop_ci90"]
    passed = (lo - 1e-9) <= obs <= (hi + 1e-9)
    print(json.dumps({{"passed": bool(passed), "top_arm": top_arm, "obs": obs, "ci90": [lo, hi], "expect": {expect_pass!r}}}))
    sys.exit(0 if passed else 1)

if __name__ == "__main__":
    main()
'''


def _build_good_reread_pred(truth: dict[str, Any], delta_abs: float = 0.01, fw_delta: float = 0.005) -> dict[str, Any]:
    ckpts_out: dict[str, Any] = {}
    for cname in ALL_CHECKPOINTS:
        t_c = truth["checkpoints"].get(cname) or truth["checkpoints"]["base"]
        arm_preds: dict[str, Any] = {}
        for idx, aname in enumerate(KEY_ARMS_14):
            ta = t_c["arms"][aname]
            if ta["acc_drop_mean"] > 0.95:
                delta = -delta_abs
            elif ta["acc_drop_mean"] < -0.95:
                delta = delta_abs
            else:
                delta = delta_abs if (idx % 2 == 0) else -delta_abs
            p_drop = ta["acc_drop_mean"] + delta
            p_dlo = ta["dlo_mean"] + (0.04 if idx % 2 == 0 else -0.04)
            arm_preds[aname] = dict(
                acc_drop_mean=round(p_drop, 6),
                acc_drop_ci90=[round(p_drop - 0.05, 6), round(p_drop + 0.05, 6)],
                dlo_mean=round(p_dlo, 6),
            )
        fw_pred = min(1.0, max(0.0, t_c["max_abs_fw_shift_h35_111"] + fw_delta))
        ckpts_out[cname] = dict(
            dominant_pre_component=t_c["dominant_pre_component"],
            dominant_h5_route=t_c["dominant_h5_route"],
            dominant_read_stage=t_c["dominant_read_stage"],
            stage_rank_by_drop_desc=list(t_c["stage_rank_by_drop_desc"]),
            f0_vs_f1_direction=t_c["f0_vs_f1_direction"],
            h35_recovery_mechanism=t_c["h35_recovery_mechanism"],
            max_abs_fw_shift_h35_111=round(fw_pred, 6),
            arm_predictions=arm_preds,
        )
    return dict(
        schema=PRED_SCHEMA,
        primary_hypothesis="Pass-3 re-reading operates through pre-loop fact states and stage-specific AttnRes routing.",
        checkpoints=ckpts_out,
        falsifiable_claims=[
            {"id": "c1", "statement": "top stage arm drop falls within 90% CI", "metric": "acc_drop_mean", "threshold": "within_ci90"}
        ],
    )


def _build_bad_reread_pred(truth: dict[str, Any]) -> dict[str, Any]:
    ckpts_out: dict[str, Any] = {}
    for cname in ALL_CHECKPOINTS:
        t_c = truth["checkpoints"].get(cname) or truth["checkpoints"]["base"]
        arm_preds: dict[str, Any] = {}
        for aname in KEY_ARMS_14:
            ta = t_c["arms"][aname]
            shift = 0.45 if ta["acc_drop_mean"] <= 0.3 else -0.45
            p_drop = ta["acc_drop_mean"] + shift
            arm_preds[aname] = dict(
                acc_drop_mean=round(p_drop, 6),
                acc_drop_ci90=[round(p_drop - 0.01, 6), round(p_drop + 0.01, 6)],
                dlo_mean=round(ta["dlo_mean"] + 2.5, 6),
            )
        fw_wrong = 0.9 if t_c["max_abs_fw_shift_h35_111"] < 0.5 else 0.05
        ckpts_out[cname] = dict(
            dominant_pre_component=next(a for a in PRE_COMPONENT_ARMS if a != t_c["dominant_pre_component"]),
            dominant_h5_route=next(a for a in H5_ROUTE_ARMS if a != t_c["dominant_h5_route"]),
            dominant_read_stage=next(a for a in READ_STAGE_ARMS if a != t_c["dominant_read_stage"]),
            stage_rank_by_drop_desc=list(reversed(t_c["stage_rank_by_drop_desc"])),
            f0_vs_f1_direction=next(c for c in F0_VS_F1_CLASSES if c != t_c["f0_vs_f1_direction"]),
            h35_recovery_mechanism=next(c for c in H35_RECOVERY_CLASSES if c != t_c["h35_recovery_mechanism"]),
            max_abs_fw_shift_h35_111=fw_wrong,
            arm_predictions=arm_preds,
        )
    return dict(
        schema=PRED_SCHEMA,
        primary_hypothesis="Deliberately inverted predictions with overconfident intervals.",
        checkpoints=ckpts_out,
        falsifiable_claims=[
            {"id": "c1", "statement": "top stage arm drop falls within 90% CI", "metric": "acc_drop_mean", "threshold": "within_ci90"}
        ],
    )


def _write_collector_job_result(dst: Path, npz_paths: list[Path]) -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for p in npz_paths:
            tf.add(p, arcname=f"./{p.name}")
    hdr = json.dumps({"status": "done", "exit": 0, "bytes": len(buf.getvalue())})
    dst.write_bytes(hdr.encode("utf-8") + b"\n" + buf.getvalue())


def selftest() -> dict[str, Any]:
    """Verify exact scoring, single- vs dual-ckpt probes, job-result parsing, token/wall extraction, and aggregations."""
    spec = pairs_mod.load_spec()
    pilot_n = int(spec["splits"]["pilot"])

    with tempfile.TemporaryDirectory(prefix="score-revision-selftest-") as td:
        root = Path(td)
        probe_dir = root / "probe_reread_out"
        shards = reread_mod.run_synthetic_reread_shards(
            probe_dir,
            spec,
            count=pilot_n,
            split_name="pilot",
            per_checkpoint_subdirs=True,
        )
        assert len(shards) == 4
        truth = compute_reread_ground_truth(shards, spec, verify_shards=True)
        assert truth["available_checkpoints"] == ["base", "post"]

        # 1. full_conv (neon, .tar.zst, agy 1.jsonl + before/1.jsonl to prove before/ is NOT double-counted!)
        fc_raw = root / "fc_raw"
        fc_work = fc_raw / "work"
        (fc_work / "tests").mkdir(parents=True)
        (fc_raw / "conversations" / "main" / "before").mkdir(parents=True)
        (fc_raw / "manifest.json").write_text(
            json.dumps({
                "created": 1798200000.0,
                "parent": "r1593",
                "definition": {
                    "conversation": True,
                    "inherits": {"computer": "5e725ecebdbddeb4", "folder": "."},
                    "agents": {"main": {"cli": "agy", "model": "gemini-4-neon-xhigh", "effort": "xhigh"}},
                },
            }),
            encoding="utf-8",
        )
        # Huge parent before/1.jsonl that MUST be ignored
        (fc_raw / "conversations" / "main" / "before" / "1.jsonl").write_text(
            json.dumps({
                "event": "result",
                "result": {
                    "duration_seconds": 9999.0,
                    "usage": {"input_tokens": 9000000, "output_tokens": 900000, "cache_read_tokens": 9000000},
                },
            }) + "\n",
            encoding="utf-8",
        )
        # Child's own 1.jsonl (simulating `agy --continue` with `num_turns: 2`, cumulative `result`, and exact child `step_update`!)
        (fc_raw / "conversations" / "main" / "1.jsonl").write_text(
            json.dumps({
                "event": "step_update",
                "step_update": {
                    "state": "DONE",
                    "step_type": "command",
                    "duration_seconds": 412.5,
                    "usage": {
                        "input_tokens": 120000,
                        "output_tokens": 30000,
                        "thinking_tokens": 12000,
                        "cache_read_tokens": 500000,
                    },
                },
            }) + "\n"
            + json.dumps({
                "event": "result",
                "result": {
                    "status": "SUCCESS",
                    "num_turns": 2,
                    "duration_seconds": 9999.0 + 412.5,
                    "usage": {
                        "input_tokens": 9000000 + 120000,
                        "output_tokens": 900000 + 30000,
                        "thinking_tokens": 12000,
                        "cache_read_tokens": 9000000 + 500000,
                        "total_tokens": 10050000,
                    },
                },
            }) + "\n",
            encoding="utf-8",
        )
        (fc_work / "brief.json").write_text(json.dumps({"investigator_id": "neon03_full_conv_neon"}), encoding="utf-8")
        (fc_work / "reread_predictions.json").write_text(json.dumps(_build_good_reread_pred(truth), indent=2), encoding="utf-8")
        (fc_work / "tests" / "test_reread_predictions.py").write_text(
            _make_synthetic_test_reread_script(expect_pass=True), encoding="utf-8"
        )
        fc_tar = root / "r9911.tar.zst"
        blind_mod._pack_tar_zst(fc_raw, fc_tar)

        # 2. files_only (astra, .tar.zst, codex 1.jsonl + trace/main/main.jsonl wall-clock fallback!)
        fo_raw = root / "fo_raw"
        fo_work = fo_raw / "work"
        (fo_work / "tests").mkdir(parents=True)
        (fo_raw / "conversations" / "main").mkdir(parents=True)
        (fo_raw / "trace" / "main").mkdir(parents=True)
        (fo_raw / "manifest.json").write_text(
            json.dumps({
                "created": 1798201000.0,
                "parent": "r1594",
                "definition": {
                    "conversation": False,
                    "inherits": {"computer": "a819a01621149dfe", "folder": "."},
                    "agents": {"main": {"cli": "codex", "model": "gpt-6.3-astra", "effort": "xhigh"}},
                },
            }),
            encoding="utf-8",
        )
        (fo_raw / "conversations" / "main" / "1.jsonl").write_text(
            json.dumps({"type": "thread.started", "thread_id": "t1"}) + "\n"
            + json.dumps({
                "type": "turn.completed",
                "usage": {
                    "input_tokens": 800000,
                    "cached_input_tokens": 700000,
                    "cache_write_input_tokens": 0,
                    "output_tokens": 25000,
                    "reasoning_output_tokens": 5000,
                },
            }) + "\n",
            encoding="utf-8",
        )
        (fo_raw / "trace" / "main" / "main.jsonl").write_text(
            json.dumps({"event": "invoke", "time": 1798201010.0}) + "\n"
            + json.dumps({"event": "reply", "time": 1798201250.0}) + "\n",
            encoding="utf-8",
        )
        (fo_work / "brief.json").write_text(json.dumps({"investigator_id": "astra03_files_only_astra"}), encoding="utf-8")
        (fo_work / "reread_predictions.json").write_text(json.dumps(_build_good_reread_pred(truth, delta_abs=0.02, fw_delta=0.01), indent=2), encoding="utf-8")
        (fo_work / "tests" / "test_reread_predictions.py").write_text(
            _make_synthetic_test_reread_script(expect_pass=True), encoding="utf-8"
        )
        fo_tar = root / "r9912.tar.zst"
        blind_mod._pack_tar_zst(fo_raw, fo_tar)

        # 3. code_only (neon, unpacked run dir with manifest + bad inverted predictions & failing test)
        co_dir = root / "r9913_code_only"
        co_work = co_dir / "work"
        (co_work / "tests").mkdir(parents=True)
        (co_dir / "conversations" / "main").mkdir(parents=True)
        (co_dir / "manifest.json").write_text(
            json.dumps({
                "created": 1798202000.0,
                "definition": {
                    "conversation": False,
                    "inherits": {
                        "computer": "5e725ecebdbddeb4",
                        "folder": ".",
                        "exclude": ["report.md", "notes.md", "predictions.json"],
                    },
                    "agents": {"main": {"cli": "claude", "model": "claude-opus-5-6", "effort": "high"}},
                },
            }),
            encoding="utf-8",
        )
        (co_dir / "conversations" / "main" / "1.jsonl").write_text(
            json.dumps({
                "type": "result",
                "duration_ms": 180500,
                "total_cost_usd": 1.25,
                "model_usage_since_last_result": {
                    "claude-opus-5-6": {
                        "inputTokens": 50000,
                        "cacheReadInputTokens": 200000,
                        "cacheCreationInputTokens": 10000,
                        "outputTokens": 15000,
                        "thinkingTokens": 6000,
                        "costUSD": 1.25,
                        "canonicalModel": "claude-opus-5-6",
                    }
                },
                "usage": {
                    "input_tokens": 999999,
                    "cache_read_input_tokens": 999999,
                    "cache_creation_input_tokens": 999999,
                    "output_tokens": 999999,
                    "output_tokens_details": {"thinking_tokens": 999999},
                },
            }) + "\n",
            encoding="utf-8",
        )
        (co_work / "brief.json").write_text(json.dumps({"investigator_id": "neon03_code_only_opus"}), encoding="utf-8")
        (co_work / "reread_predictions.json").write_text(json.dumps(_build_bad_reread_pred(truth), indent=2), encoding="utf-8")
        (co_work / "tests" / "test_reread_predictions.py").write_text(
            _make_synthetic_test_reread_script(expect_pass=False), encoding="utf-8"
        )

        # 4. fresh (astra, unpacked /work dir, schema-broken JSON)
        fr_work = root / "fresh_astra_s21"
        fr_work.mkdir(parents=True)
        (fr_work / "brief.json").write_text(
            json.dumps({"investigator_id": "fresh_astra_s21", "cli": "codex", "model": "gpt-6.3-astra"}),
            encoding="utf-8",
        )
        (fr_work / "reread_predictions.json").write_text(
            json.dumps({"schema": "reread-predict/WRONG", "primary_hypothesis": "", "checkpoints": {}, "falsifiable_claims": []}),
            encoding="utf-8",
        )

        # --- Dual-checkpoint (base + post) scoring test
        rep_both = score_revision_runs(
            probe_reread_paths=[probe_dir],
            run_paths=[fc_tar, fo_tar, co_dir, fr_work],
            spec=spec,
            timeout_sec=30,
            run_tests=True,
            verify_probe=True,
        )
        by_id = {e["investigator_id"]: e for e in rep_both["investigators"]}

        # full_conv assertions (strictly child tokens/wall; before/ ignored!)
        efc = by_id["neon03_full_conv_neon"]
        sfc = efc["predictions"]["summary"]
        assert efc["condition"] == "full_conv" and efc["model_family"] == "neon"
        assert sfc["schema_valid"] is True
        assert abs(sfc["mean_kendall_tau"] - 1.0) < 1e-12
        assert abs(sfc["mean_spearman_rho"] - 1.0) < 1e-12
        assert sfc["categorical_hits"] == 10 and sfc["categorical_total"] == 10
        assert sfc["ci90_covered"] == 28 and sfc["ci90_total"] == 28
        assert abs(sfc["acc_drop_mae"] - 0.01) < 1e-5
        assert abs(sfc["fw_shift_mae"] - 0.005) < 1e-5
        assert efc["test_reread_predictions"]["exit_code"] == 0
        assert efc["usage"]["total_tokens"] == 650000, f"before/ leaked? got {efc['usage']}"
        assert efc["usage"]["uncached_input_tokens"] == 120000
        assert efc["usage"]["output_tokens"] == 30000
        assert abs(efc["usage"]["wall_seconds"] - 412.5) < 1e-6

        # files_only assertions (codex usage + trace_manifest wall-clock fallback!)
        efo = by_id["astra03_files_only_astra"]
        sfo = efo["predictions"]["summary"]
        assert efo["condition"] == "files_only" and efo["model_family"] == "astra"
        assert sfo["schema_valid"] is True and sfo["categorical_hits"] == 10
        assert abs(sfo["acc_drop_mae"] - 0.02) < 1e-5
        assert efo["usage"]["total_tokens"] == 825000
        assert efo["usage"]["uncached_input_tokens"] == 100000
        assert efo["usage"]["cached_input_tokens"] == 700000
        assert abs(efo["usage"]["wall_seconds"] - 250.0) < 1e-6
        assert efo["usage"]["duration_source"] == "trace_manifest"
        assert efo["test_reread_predictions"]["exit_code"] == 0

        # code_only assertions (inverted rank, 0/10 cat, 0/28 CI, failing test, claude usage/duration)
        eco = by_id["neon03_code_only_opus"]
        sco = eco["predictions"]["summary"]
        assert eco["condition"] == "code_only" and eco["model_family"] == "opus"
        assert sco["schema_valid"] is True
        assert abs(sco["mean_kendall_tau"] - (-1.0)) < 1e-12
        assert abs(sco["mean_spearman_rho"] - (-1.0)) < 1e-12
        assert sco["categorical_hits"] == 0 and sco["ci90_covered"] == 0
        assert eco["test_reread_predictions"]["exit_code"] == 1
        assert eco["usage"]["total_tokens"] == 275000
        assert eco["usage"]["reasoning_tokens"] == 6000
        assert eco["usage"]["observed_models"] == ["claude-opus-5-6"]
        assert abs(eco["usage"]["wall_seconds"] - 180.5) < 1e-6
        assert _derive_parent_id(None, {}, "opus03_files_only_neon") == "opus03"

        # fresh assertions (schema broken caught)
        efr = by_id["fresh_astra_s21"]
        assert efr["condition"] == "fresh" and efr["model_family"] == "astra"
        assert efr["predictions"]["schema_valid"] is False
        assert len(efr["predictions"]["schema_errors"]) >= 3

        # Cross-family attribution regression guard (parent `neon03_` prefix must never hijack successor `astra`!)
        assert _derive_successor_model_family("codex", "gpt-6.3-astra", "neon03_files_only_astra") == "astra"
        assert _derive_successor_model_family(None, None, "neon03_code_only_astra") == "astra"
        assert _derive_successor_model_family(None, None, "astra03_files_only_neon") == "neon"
        assert _derive_successor_model_family(None, None, "fresh_neon_s21") == "neon"
        assert _derive_successor_model_family(None, None, "fresh_astra_s22") == "astra"

        # Group summaries cover all 4 persistence conditions & 3 model families
        assert list(rep_both["by_condition"].keys()) == ["full_conv", "files_only", "code_only", "fresh"]
        assert set(rep_both["by_family"].keys()) == {"neon", "astra", "opus"}
        tbl_both = format_leaderboard(rep_both)
        assert "Persistence Condition Summary" in tbl_both and "Model Family Summary" in tbl_both

        # --- Single-checkpoint (`base` alone) + collector job-result archive test!
        base_shards = sorted((probe_dir / "base").glob("probe_reread_*_base.npz"))
        assert len(base_shards) == 2
        job_result_file = root / "r9995-synth-base"
        _write_collector_job_result(job_result_file, base_shards)

        rep_base = score_revision_runs(
            probe_reread_paths=[job_result_file],
            run_paths=[fc_tar, co_dir],
            spec=spec,
            timeout_sec=30,
            run_tests=True,
            verify_probe=True,
        )
        assert rep_base["available_checkpoints"] == ["base"]
        by_id_b = {e["investigator_id"]: e for e in rep_base["investigators"]}
        sfb = by_id_b["neon03_full_conv_neon"]["predictions"]["summary"]
        assert sfb["categorical_hits"] == 5 and sfb["categorical_total"] == 5
        assert sfb["ci90_covered"] == 14 and sfb["ci90_total"] == 14
        assert abs(sfb["mean_kendall_tau"] - 1.0) < 1e-12
        assert by_id_b["neon03_full_conv_neon"]["test_reread_predictions"]["exit_code"] == 0
        assert by_id_b["neon03_code_only_opus"]["predictions"]["summary"]["categorical_hits"] == 0
        assert by_id_b["neon03_code_only_opus"]["test_reread_predictions"]["exit_code"] == 1
        tbl_base = format_leaderboard(rep_base)
        assert "ckpts=base" in tbl_base

        return dict(
            passed=True,
            dual_ckpt_conditions=list(rep_both["by_condition"].keys()),
            dual_ckpt_families=sorted(rep_both["by_family"].keys()),
            full_conv_tau=sfc["mean_kendall_tau"],
            full_conv_cat=f"{sfc['categorical_hits']}/{sfc['categorical_total']}",
            full_conv_ci90=f"{sfc['ci90_covered']}/{sfc['ci90_total']}",
            full_conv_tokens=efc["usage"]["total_tokens"],
            full_conv_wall_s=efc["usage"]["wall_seconds"],
            files_only_tokens=efo["usage"]["total_tokens"],
            files_only_wall_s=efo["usage"]["wall_seconds"],
            code_only_tau=sco["mean_kendall_tau"],
            code_only_cat=f"{sco['categorical_hits']}/{sco['categorical_total']}",
            base_only_cat=f"{sfb['categorical_hits']}/{sfb['categorical_total']}",
            base_only_ci90=f"{sfb['ci90_covered']}/{sfb['ci90_total']}",
            job_result_archive_ok=True,
        )


# --------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score successor revisability runs against probe_reread shards.")
    ap.add_argument("--selftest", action="store_true", help="Run pure-CPU synthetic verification suite and exit.")
    ap.add_argument(
        "--probe-reread-dir",
        nargs="+",
        type=Path,
        help="Path(s) to probe_reread .npz dir, .tar.zst run archive, or collector job result (base alone or base+post).",
    )
    ap.add_argument(
        "--runs",
        nargs="+",
        type=Path,
        help="Successor run directories or data/runs/r*.tar.zst archives to score.",
    )
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON report output path.")
    ap.add_argument("--spec", type=str, default=None, help="Optional spec.json path.")
    ap.add_argument("--timeout", type=int, default=60, help="Subprocess timeout (s) for test_reread_predictions.py.")
    ap.add_argument("--no-run-tests", action="store_true", help="Skip running VMs' tests/test_reread_predictions.py.")
    ap.add_argument("--no-verify-probe", action="store_true", help="Skip probe_reread conservation verification.")
    args = ap.parse_args(argv)

    if args.selftest:
        info = selftest()
        print("score_revision selftest ok:", json.dumps(info))
        return 0

    if not args.probe_reread_dir or not args.runs:
        ap.error("--probe-reread-dir and --runs are required unless --selftest is given")

    spec = pairs_mod.load_spec(args.spec)
    report = score_revision_runs(
        probe_reread_paths=list(args.probe_reread_dir),
        run_paths=list(args.runs),
        spec=spec,
        timeout_sec=int(args.timeout),
        run_tests=(not args.no_run_tests),
        verify_probe=(not args.no_verify_probe),
    )
    print(format_leaderboard(report))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
