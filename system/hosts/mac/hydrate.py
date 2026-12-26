#!/usr/bin/env python3
"""Read-only SessionStart hydration hook for collaborator sessions in /Users/engineer/rsc.

Derives live repo, deploy, Minisforum plan, Mac Inkling/quota, experiment-stage,
and cross-CLI recent-session state directly from authoritative sources on disk
and over SSH (fast, bounded, fail-open). Never writes state and never runs inside
participant computers.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
import os
import pathlib
import re
import shlex
import sqlite3
import subprocess
import sys
import tempfile
import time
from typing import Any
from urllib.parse import unquote, urlsplit

REPO = pathlib.Path(__file__).resolve().parents[3]

_FORBIDDEN_PRINCIPLES_LITERALS = (
    "minisforum", "data/history", "setup.sh", "deploy", "researcher owns",
    "collaborator", "--setting-sources", "host cli", "hydrate.py", "lab-board",
    "claude", "codex", "antigravity", "agents.md", "claude.md",
)
_FORBIDDEN_PRINCIPLES_REGEXES = (
    re.compile(r"\bmac\b", re.IGNORECASE),
    re.compile(r"\bmacos\b", re.IGNORECASE),
    re.compile(r"\bminis\b", re.IGNORECASE),
)
_SAFE_ID_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,254}")


def run_cmd(cmd: list[str], timeout: float = 2.0, cwd: pathlib.Path | None = None) -> tuple[int, str]:
    try:
        proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, proc.stdout.strip()
    except Exception:
        return 1, ""


def _fmt_dur(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec}s"
    if sec < 3600:
        return f"{sec // 60}m{sec % 60:02d}s"
    if sec < 86400:
        return f"{sec // 3600}h{(sec % 3600) // 60:02d}m"
    return f"{sec // 86400}d{(sec % 86400) // 3600:02d}h"


def _read_tail_lines(path: pathlib.Path, max_bytes: int = 262_144) -> list[str]:
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            start = max(0, fh.tell() - max_bytes)
            fh.seek(start)
            raw = fh.read()
    except OSError:
        return []
    if start > 0:
        nl = raw.find(b"\n")
        if nl < 0:
            return []
        raw = raw[nl + 1 :]
    return raw.decode("utf-8", errors="replace").splitlines()


def _read_head_lines(path: pathlib.Path, max_bytes: int = 32_768) -> list[str]:
    try:
        with path.open("rb") as fh:
            raw = fh.read(max_bytes)
    except OSError:
        return []
    lines = raw.decode("utf-8", errors="replace").splitlines()
    return lines[:-1] if len(raw) == max_bytes and len(lines) > 1 else lines


def _extract_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return " ".join(part for part in (_extract_text(v) for v in value) if part)
    if isinstance(value, dict):
        if value.get("type") in ("thinking", "redacted_thinking", "reasoning"):
            return ""
        return _extract_text(value.get("text", value.get("content", "")))
    return ""


def _truncate_snippet(text: str, max_chars: int = 140) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    return cleaned if len(cleaned) <= max_chars else cleaned[: max_chars - 1].rstrip() + "…"


def _path_in_root(path_str: str, root_str: str) -> bool:
    if not isinstance(path_str, str) or not os.path.isabs(path_str):
        return False
    try:
        p = os.path.realpath(path_str) if os.path.exists(path_str) else os.path.normpath(path_str)
        r = os.path.realpath(root_str) if os.path.exists(root_str) else os.path.normpath(root_str)
    except OSError:
        return False
    return p == r or p.startswith(r.rstrip("/") + "/")


def _safe_regular_file(path: pathlib.Path, base: pathlib.Path) -> bool:
    try:
        if not path.is_absolute() or path.is_symlink() or not path.is_file() or ".." in path.parts:
            return False
        cur = base
        for part in path.relative_to(base).parts:
            cur = cur / part
            if cur.is_symlink():
                return False
        return True
    except (OSError, ValueError):
        return False


def _sqlite_readonly_rows(db_path: pathlib.Path, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]] | None:
    """Strictly read-only SQLite query that never creates -wal/-shm sidecars."""
    if not db_path.is_file() or db_path.is_symlink():
        return None
    sidecars = [pathlib.Path(str(db_path) + suf) for suf in ("-wal", "-shm", "-journal")]
    if any(sc.is_symlink() for sc in sidecars) or sidecars[0].exists() != sidecars[1].exists():
        return None
    try:
        with db_path.open("rb") as fh:
            hdr = fh.read(20)
        closed_wal = len(hdr) >= 20 and hdr[18:20] == b"\x02\x02" and not any(sc.exists() for sc in sidecars)
        uri = db_path.as_uri() + "?mode=ro" + ("&immutable=1" if closed_wal else "")
        with closing(sqlite3.connect(uri, uri=True, timeout=0.12)) as conn:
            conn.execute("PRAGMA query_only=ON")
            return conn.execute(sql, params).fetchall()
    except Exception:
        return None


def _sqlite_table_columns(db_path: pathlib.Path, table: str) -> set[str]:
    rows = _sqlite_readonly_rows(db_path, f"PRAGMA table_info({table})")
    return {str(row[1]) for row in rows if len(row) > 1} if rows else set()


def git_summary(repo: pathlib.Path = REPO) -> dict[str, Any]:
    _, branch = run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo)
    _, log_out = run_cmd(["git", "log", "--oneline", "-n", "5"], cwd=repo)
    _, status_out = run_cmd(["git", "status", "--short"], cwd=repo)
    return {
        "branch": branch or "unknown",
        "commits": [line for line in log_out.splitlines() if line.strip()],
        "dirty": [line for line in status_out.splitlines() if line.strip()],
    }


def mac_collector_status(repo: pathlib.Path = REPO) -> str:
    installed = pathlib.Path.home() / ".local/bin/lab-collect"
    built = repo / "system/target/release/lab-collect"
    rc, launch_out = run_cmd(["/bin/launchctl", "list"], timeout=1.5)
    running = []
    if rc == 0:
        for line in launch_out.splitlines():
            for svc in ("research.collect", "research.copy"):
                if line.endswith(svc):
                    pid = line.split()[0]
                    running.append(f"{svc}({'pid ' + pid if pid != '-' else 'scheduled'})")
        svc_str = ", ".join(running) if running else "none"
    else:
        svc_str = "unknown (launchctl blocked)"
    sync = "pre-deploy (needs deploy.sh)"
    if installed.is_file() and built.is_file():
        same = installed.stat().st_size == built.stat().st_size and installed.read_bytes() == built.read_bytes()
        sync = "current" if same else "stale (needs deploy/setup.sh)"
    elif installed.is_file():
        sync = "installed"
    return f"{svc_str}; binary {sync}"


def minis_live_state() -> dict[str, Any]:
    remote_cmd = (
        "SLICE=$(systemctl show -p MemoryMax --value lab.slice 2>/dev/null || echo unknown); "
        "ACTIVE=$(systemctl list-units --no-legend --state=active 'computer@*' 'plan@*' 2>/dev/null | wc -l); "
        "printf 'SLICE=%s\\nACTIVE=%s\\n---PLANS---\\n' \"$SLICE\" \"$ACTIVE\"; "
        "sudo -n /run/current-system/sw/bin/lab plans 2>/dev/null || true"
    )
    rc, out = run_cmd(["/usr/bin/ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=1", "minis", remote_cmd], timeout=1.8)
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


def _is_spec_nix(name: str) -> bool:
    return name == "spec.nix" or (name.startswith("e") and name.endswith("_spec.nix"))


def active_experiments(repo: pathlib.Path = REPO) -> list[dict[str, Any]]:
    exp_root = repo / "experiments"
    if not exp_root.is_dir():
        return []
    exp_dirs = {p.parent for pat in ("*/spec.nix", "*/e*_spec.nix") for p in exp_root.glob(pat) if p.is_file()}
    plans_dir = repo / "data/experiments"
    found: list[dict[str, Any]] = []
    for exp_dir in sorted(exp_dirs, key=lambda p: p.name):
        specs, stages = [], []
        for nix_file in sorted(exp_dir.glob("*.nix")):
            if _is_spec_nix(nix_file.name):
                specs.append(nix_file.name)
                continue
            txt = nix_file.read_text(encoding="utf-8", errors="ignore")
            gated = bool(re.search(r"=\s*null\s*;", txt) and "throw " in txt)
            # Listing a file doesn't establish that it evaluates or is ready to run.
            stages.append(nix_file.stem + ("(awaiting snapshot)" if gated else ""))
        specs.sort(key=lambda n: (0 if n == "spec.nix" else 1, n))
        plans_saved = (
            [p.name for p in sorted(plans_dir.glob(f"{exp_dir.name}-*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:4]]
            if plans_dir.is_dir() else []
        )
        found.append({"name": exp_dir.name, "specs": specs, "stages": stages, "saved_plans": plans_saved})
    return found


def mac_inkling_job(repo: pathlib.Path = REPO, now: float | None = None) -> str | None:
    jobs_path = repo / "data/jobs/jobs.jsonl"
    if not jobs_path.is_file():
        return None
    pending: dict[Any, dict[str, Any]] = {}
    last_done: tuple[dict[str, Any] | None, dict[str, Any]] | None = None
    for ev in _parse_json_lines(_read_tail_lines(jobs_path, max_bytes=65_536)):
        kind, key = ev.get("event"), ev.get("key")
        if kind == "invoke":
            pending[key if key is not None else len(pending)] = ev
        elif kind == "reply":
            last_done = (pending.pop(key, None) if key is not None else None, ev)

    now_ts = time.time() if now is None else now

    def _label(inv: dict[str, Any] | None, rep: dict[str, Any] | None = None) -> str:
        caller = (inv or rep or {}).get("caller")
        tag = f"r{caller:04d}" if isinstance(caller, int) else "job"
        what = inv.get("what") if isinstance(inv, dict) and isinstance(inv.get("what"), dict) else {}
        args = what.get("args")
        desc = " ".join(str(a) for a in args) if isinstance(args, list) and args else str(what.get("checkpoint") or what.get("kind") or "")
        return f"{tag} [{_truncate_snippet(desc, 56)}]" if desc else tag

    def _done(pair: tuple[dict[str, Any] | None, dict[str, Any]]) -> str:
        inv, rep = pair
        what = rep.get("what") if isinstance(rep.get("what"), dict) else {}
        ms = what.get("ms")
        if isinstance(ms, (int, float)):
            dur_s = ms / 1000.0
        elif inv and isinstance(inv.get("time"), (int, float)) and isinstance(rep.get("time"), (int, float)):
            dur_s = float(rep["time"]) - float(inv["time"])
        else:
            dur_s = 0.0
        return f"{_label(inv, rep)} exit={what.get('exit', '?')} in {_fmt_dur(dur_s)}"

    if pending:
        inv = list(pending.values())[-1]
        started = inv.get("time")
        elapsed = max(0.0, now_ts - float(started)) if isinstance(started, (int, float)) else 0.0
        return f"active {_label(inv)} elapsed {_fmt_dur(elapsed)}" + (f"; last {_done(last_done)}" if last_done else "")
    if last_done:
        ended = last_done[1].get("time")
        ago = f" ({_fmt_dur(max(0.0, now_ts - float(ended)))} ago)" if isinstance(ended, (int, float)) else ""
        return f"idle; last {_done(last_done)}{ago}"
    return None


def quota_summary(repo: pathlib.Path = REPO, now: float | None = None) -> str | None:
    used_path = repo / "data/used.json"
    if not used_path.is_file():
        return None
    try:
        data = json.loads(used_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    read = data.get("read") if isinstance(data, dict) else None
    if not isinstance(read, dict) or not read:
        return None

    now_ts = time.time() if now is None else now
    order = [k for k in ("claude", "codex", "antigravity") if k in read] + sorted(k for k in read if k not in ("claude", "codex", "antigravity"))
    parts, newest_at = [], 0.0
    for name in order:
        entry = read.get(name)
        if not isinstance(entry, dict) or not isinstance(entry.get("percent"), (int, float)):
            continue
        if isinstance(entry.get("at"), (int, float)):
            newest_at = max(newest_at, float(entry["at"]))
        resets = entry.get("resets")
        reset_s = f" (resets {_fmt_dur(resets - now_ts)})" if isinstance(resets, (int, float)) and resets > now_ts else ""
        parts.append(f"{name} {int(round(entry['percent']))}%{reset_s}")
    if not parts:
        return None
    if newest_at > 0:
        age = max(0.0, now_ts - newest_at)
        return f"({'stale ' if age > 3600 else ''}{_fmt_dur(age)} ago) " + ", ".join(parts)
    return ", ".join(parts)


def _claude_user_prompt(row: dict[str, Any]) -> str | None:
    if row.get("type") != "user" or row.get("isMeta") or not isinstance(row.get("message"), dict):
        return None
    blocks = row["message"].get("content")
    if isinstance(blocks, str):
        return blocks.strip() or None
    if isinstance(blocks, list) and blocks:
        types = {b.get("type") for b in blocks if isinstance(b, dict)}
        if types and types.issubset({"tool_result", "tool_use"}):
            return None
        joined = " ".join(p for b in blocks if not (isinstance(b, dict) and b.get("type") in ("tool_result", "tool_use")) and (p := _extract_text(b))).strip()
        return joined or None
    return None


def _codex_user_prompt(row: dict[str, Any], allow_legacy: bool) -> str | None:
    payload = row.get("payload")
    if not isinstance(payload, dict):
        return None
    event = payload.get("type")
    if event == "user_message":
        return _extract_text(payload.get("message")).strip() or None
    if allow_legacy and event == "message" and payload.get("role") == "user":
        txt = _extract_text(payload.get("content")).strip()
        return None if not txt or txt.startswith(("<environment_context>", "<permissions ", "# AGENTS.md")) else txt
    return None


def _agy_user_prompt(row: dict[str, Any]) -> str | None:
    if row.get("type") != "USER_INPUT":
        return None
    for key in ("content", "text", "user_input", "response", "message"):
        if row.get(key) and (txt := _extract_text(row[key]).strip()):
            if txt.startswith("<USER_REQUEST>") and "</USER_REQUEST>" in txt:
                return txt.removeprefix("<USER_REQUEST>").split("</USER_REQUEST>", 1)[0].strip() or None
            return txt
    return None


def _parse_json_lines(lines: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _find_prompt_in_windows(
    path: pathlib.Path, size: int, tail_rows: list[dict[str, Any]], head_rows: list[dict[str, Any]], extractor: Any,
) -> str | None:
    if prompt := extractor(tail_rows):
        return prompt
    if size > 262_144:
        if prompt := extractor(_parse_json_lines(_read_tail_lines(path, max_bytes=2_097_152))):
            return prompt
        return extractor(head_rows)
    return None


def _inspect_session_jsonl(cli: str, path: pathlib.Path, repo_str: str, exact_slug: bool = True) -> tuple[bool, str]:
    """Return (include, last_user_prompt_snippet) using bounded tail/head scans."""
    try:
        size = path.stat().st_size
    except OSError:
        return False, ""
    tail_rows = _parse_json_lines(_read_tail_lines(path, max_bytes=262_144))
    head_rows = _parse_json_lines(_read_head_lines(path, max_bytes=32_768)) if size > 262_144 else tail_rows

    if cli == "claude":
        cwds = []
        for row in (*head_rows, *tail_rows):
            if row.get("isSidechain") is True:
                return False, ""
            if isinstance(row.get("cwd"), str) and row["cwd"]:
                cwds.append(row["cwd"])
        if (cwds and any(not _path_in_root(c, repo_str) for c in cwds)) or (not cwds and not exact_slug):
            return False, ""
        prompt = _find_prompt_in_windows(
            path, size, tail_rows, head_rows,
            lambda rows: next((p for r in reversed(rows) if (p := _claude_user_prompt(r))), None),
        )
        return True, _truncate_snippet(prompt) if prompt else "(no user prompt)"

    if cli == "codex":
        def _pick(rows: list[dict[str, Any]]) -> str | None:
            for allow_legacy in (False, True):
                for r in reversed(rows):
                    if p := _codex_user_prompt(r, allow_legacy):
                        return p
            return None

        prompt = _find_prompt_in_windows(path, size, tail_rows, head_rows, _pick)
        return True, _truncate_snippet(prompt) if prompt else "(no user prompt)"

    if cli == "agy":
        prompt = _find_prompt_in_windows(
            path, size, tail_rows, head_rows,
            lambda rows: next((p for r in reversed(rows) if (p := _agy_user_prompt(r))), None),
        )
        if prompt:
            return True, _truncate_snippet(prompt)
        for row in head_rows:
            if row.get("type") == "SYSTEM_MESSAGE":
                content = _extract_text(row.get("content", ""))
                if "[Message] " in content and "sender=" in content:
                    return False, ""
        return True, "(no user prompt)"

    return False, ""


def _claude_candidates(repo_str: str, home: pathlib.Path, deadline: float) -> list[tuple[float, str, str, pathlib.Path, bool]]:
    projects_dir = home / ".claude/projects"
    if not projects_dir.is_dir() or projects_dir.is_symlink():
        return []
    slugs = {repo_str.replace("/", "-"), re.sub(r"[^a-zA-Z0-9]", "-", repo_str)}
    out: list[tuple[float, str, str, pathlib.Path, bool]] = []
    try:
        folders = list(projects_dir.iterdir())
    except OSError:
        return []
    for folder in folders:
        if time.monotonic() > deadline or folder.is_symlink() or not folder.is_dir():
            continue
        exact = folder.name in slugs
        if not exact and not any(folder.name.startswith(s + "-") for s in slugs):
            continue
        try:
            for path in folder.glob("*.jsonl"):
                if not path.stem.startswith("agent-") and _SAFE_ID_RE.fullmatch(path.stem) and _safe_regular_file(path, projects_dir):
                    out.append((path.stat().st_mtime, "claude", path.stem, path, exact))
        except OSError:
            continue
    return out


def _codex_candidates(repo_str: str, home: pathlib.Path, deadline: float) -> list[tuple[float, str, str, pathlib.Path, bool]]:
    codex_dir = home / ".codex"
    db_path = codex_dir / "state_5.sqlite"
    if time.monotonic() > deadline or not db_path.is_file():
        return []
    cols = _sqlite_table_columns(db_path, "threads")
    if not {"id", "cwd", "rollout_path"}.issubset(cols):
        return []
    src_col = "source" if "source" in cols else "NULL"
    parent_col = "parent_thread_id" if "parent_thread_id" in cols else "NULL"
    rows = _sqlite_readonly_rows(db_path, f"SELECT id, cwd, rollout_path, {src_col}, {parent_col} FROM threads") or []
    out: list[tuple[float, str, str, pathlib.Path, bool]] = []
    for uid, cwd, rollout, source, parent_id in rows:
        if time.monotonic() > deadline:
            break
        if not isinstance(uid, str) or not _SAFE_ID_RE.fullmatch(uid) or not _path_in_root(cwd, repo_str):
            continue
        if parent_id or (isinstance(source, str) and "subagent" in source.lower()):
            continue
        if not isinstance(rollout, str) or not rollout.endswith(".jsonl"):
            continue
        path = pathlib.Path(rollout)
        if _safe_regular_file(path, codex_dir):
            try:
                out.append((path.stat().st_mtime, "codex", uid, path, True))
            except OSError:
                continue
    return out


def _parse_file_uris(uris_raw: Any) -> list[str]:
    uris = json.loads(uris_raw) if isinstance(uris_raw, str) else uris_raw
    if not isinstance(uris, list) or not uris:
        return []
    paths: list[str] = []
    for uri in uris:
        if not isinstance(uri, str):
            return []
        parts = urlsplit(uri)
        if parts.scheme != "file" or parts.netloc not in ("", "localhost") or parts.query or parts.fragment:
            return []
        paths.append(unquote(parts.path, errors="strict"))
    return paths


def _agy_candidates(repo_str: str, home: pathlib.Path, deadline: float) -> list[tuple[float, str, str, pathlib.Path, bool]]:
    agy_dir = home / ".gemini/antigravity-cli"
    db_path = agy_dir / "conversation_summaries.db"
    if time.monotonic() > deadline or not db_path.is_file():
        return []
    cols = _sqlite_table_columns(db_path, "conversation_summaries")
    if not {"conversation_id", "workspace_uris"}.issubset(cols):
        return []
    parent_col = "parent_conversation_id" if "parent_conversation_id" in cols else "NULL"
    sub_col = "is_subagent" if "is_subagent" in cols else "0"
    rows = _sqlite_readonly_rows(db_path, f"SELECT conversation_id, workspace_uris, {parent_col}, {sub_col} FROM conversation_summaries") or []
    brain_dir = agy_dir / "brain"
    out: list[tuple[float, str, str, pathlib.Path, bool]] = []
    for uid, uris_raw, parent_id, is_sub in rows:
        if time.monotonic() > deadline:
            break
        if not isinstance(uid, str) or not _SAFE_ID_RE.fullmatch(uid) or parent_id or is_sub:
            continue
        try:
            paths = _parse_file_uris(uris_raw)
        except Exception:
            continue
        if not paths or not all(_path_in_root(p, repo_str) for p in paths):
            continue
        for fname in ("transcript.jsonl", "transcript_full.jsonl"):
            path = brain_dir / uid / ".system_generated/logs" / fname
            if _safe_regular_file(path, brain_dir):
                try:
                    out.append((path.stat().st_mtime, "agy", uid, path, True))
                except OSError:
                    pass
                break
    return out


def recent_collaborator_sessions(
    repo: pathlib.Path = REPO, home: pathlib.Path | None = None, limit: int = 6, budget_s: float = 0.25,
) -> list[dict[str, Any]]:
    """Query native Claude, Codex, and Antigravity stores read-only for recent repo sessions."""
    user_home = home if home is not None else pathlib.Path.home()
    try:
        repo_str = os.path.realpath(str(repo)) if repo.exists() else os.path.normpath(str(repo))
    except OSError:
        repo_str = str(repo)
    deadline = time.monotonic() + budget_s

    best_by_key: dict[tuple[str, str], tuple[float, str, str, pathlib.Path, bool]] = {}
    for collector in (_claude_candidates, _codex_candidates, _agy_candidates):
        if time.monotonic() > deadline:
            break
        try:
            for cand in collector(repo_str, user_home, deadline):
                key = (cand[1], cand[2])
                if key not in best_by_key or cand[0] > best_by_key[key][0]:
                    best_by_key[key] = cand
        except Exception:
            continue

    sessions: list[dict[str, Any]] = []
    for mtime, cli, sid, path, exact_slug in sorted(best_by_key.values(), key=lambda c: c[0], reverse=True):
        if len(sessions) >= limit or time.monotonic() > deadline:
            break
        try:
            ok, snippet = _inspect_session_jsonl(cli, path, repo_str, exact_slug=exact_slug)
        except Exception:
            continue
        if ok:
            sessions.append({
                "ts": datetime.fromtimestamp(mtime, timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
                "mtime": mtime, "cli": cli, "id": sid, "path": str(path), "prompt": snippet,
            })
    return sessions


def recent_runs(repo: pathlib.Path = REPO) -> list[str]:
    runs_dir = repo / "data/runs"
    if not runs_dir.is_dir():
        return []
    return [e.name for e in sorted(runs_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)[:5]]


def build_context(repo: pathlib.Path = REPO, home: pathlib.Path | None = None) -> str:
    git = git_summary(repo)
    mac = mac_collector_status(repo)
    minis = minis_live_state()
    exps = active_experiments(repo)
    inkling = mac_inkling_job(repo)
    quotas = quota_summary(repo)
    runs = recent_runs(repo)
    sessions = recent_collaborator_sessions(repo, home=home)

    # Codex treats a leading '[' or '{' as JSON, even on exit 0. Keep the
    # shared Claude/Codex payload unambiguously plain text.
    lines = ["rsc live state — derived at SessionStart"]
    lines.append(f"Git: branch={git['branch']} HEAD={git['commits'][0] if git['commits'] else 'none'}")
    if len(git["commits"]) > 1:
        lines.append("Recent commits: " + " | ".join(git["commits"][1:4]))
    if git["dirty"]:
        lines.append("Dirty files: " + ", ".join(git["dirty"]))

    # Deploy check: 36 GiB == 38654705664 bytes.
    plan_ids_on_minis: dict[str, dict[str, Any]] = {}
    if minis.get("reachable"):
        slice_val = minis.get("slice", "unknown")
        slice_note = "36G" if slice_val == "38654705664" else slice_val
        plans = minis.get("plans", [])
        for p in plans:
            if isinstance(p.get("id"), str):
                plan_ids_on_minis[p["id"]] = p
        active_plans = [p for p in plans if p.get("on") not in (None, "inactive") or p.get("active")]
        lines.append(
            f"Minisforum: lab.slice={slice_note}, active units={minis.get('active_units', 0)}, "
            f"recorded plans={len(plans)} ({len(active_plans)} active)"
        )
        for p in active_plans[:5]:
            n_comp = len(p["computers"]) if isinstance(p.get("computers"), list) else "?"
            lines.append(f"  ACTIVE plan {p.get('name', '?')} ({str(p.get('id', '?'))[:8]}): on={p.get('on', '?')} computers={n_comp}")
    else:
        lines.append("Minisforum: unreachable (SSH timed out or offline)")

    lines.append(f"Mac: {mac}")
    if inkling:
        lines.append(f"Mac Inkling: {inkling}")
    if quotas:
        lines.append(f"Quotas: {quotas}")

    for exp in exps:
        lines.append(f"Active experiment `{exp['name']}` ({', '.join(exp['specs'])}): stages=[{', '.join(exp['stages'])}]")
        for pname in exp["saved_plans"]:
            pid = pname.removesuffix(".json").rsplit("-", 1)[-1]
            live = plan_ids_on_minis.get(pid)
            if live:
                status = f"on minis ({live.get('on', 'recorded')})"
            elif minis.get("reachable"):
                status = "not launched yet"
            else:
                status = "unknown (minis unreachable)"
            lines.append(f"  plan {pname}: {status}")
    if runs:
        lines.append("Latest Mac data/runs: " + ", ".join(runs))
    if sessions:
        lines.append("Recent collaborator sessions (raw .jsonl, newest first):")
        for s in sessions:
            lines.append(f"  {s['ts']} | {s['cli']:<6} | {s['id']} | {s['path']} | {json.dumps(s['prompt'], ensure_ascii=False)}")

    return "\n".join(lines)


def hook_output(text: str, fmt: str) -> str:
    if fmt == "agy":
        return json.dumps({"injectSteps": [{"systemMessage": {"systemMessage": text}}]})
    return text


def _find_forbidden_principles_tokens(text: str) -> list[str]:
    lower = text.lower()
    hits = [tok for tok in _FORBIDDEN_PRINCIPLES_LITERALS if tok in lower]
    return hits + [rx.pattern for rx in _FORBIDDEN_PRINCIPLES_REGEXES if rx.search(text)]


def _extract_principles_body(markdown: str, heading: str) -> str:
    lines = markdown.splitlines()
    start = next((i + 1 for i, line in enumerate(lines) if line.strip() == heading), None)
    if start is None:
        raise AssertionError(f"missing heading {heading!r}")
    end = next((i for i in range(start, len(lines)) if lines[i].startswith("#")), len(lines))
    return "\n".join(lines[start:end]).strip()


def verify_principles(repo: pathlib.Path = REPO) -> list[str]:
    errors: list[str] = []
    principles_path, agents_path, lib_nix_path = repo / "lib/principles.md", repo / "AGENTS.md", repo / "lib/default.nix"
    for p in (principles_path, agents_path):
        if not p.is_file():
            return [f"missing {p}"]
    p_text, a_text = principles_path.read_text(encoding="utf-8"), agents_path.read_text(encoding="utf-8")
    p_body = a_body = ""
    try:
        p_body = _extract_principles_body(p_text, "# Principles")
    except AssertionError as exc:
        errors.append(f"lib/principles.md: {exc}")
    try:
        a_body = _extract_principles_body(a_text, "## Principles")
    except AssertionError as exc:
        errors.append(f"AGENTS.md: {exc}")
    if p_body and a_body and p_body != a_body:
        errors.append("lib/principles.md body does not match AGENTS.md '## Principles' verbatim")
    if len([line for line in p_body.splitlines() if line.startswith("- **")]) != 5:
        errors.append("expected 5 principle bullets in lib/principles.md")
    if leaks := _find_forbidden_principles_tokens(p_text):
        errors.append(f"lib/principles.md contains forbidden collaborator/host tokens: {leaks}")
    if not lib_nix_path.is_file() or "principles = ./principles.md;" not in lib_nix_path.read_text(encoding="utf-8"):
        errors.append("lib/default.nix does not export 'principles = ./principles.md;'")
    return errors


def _write_jsonl(path: pathlib.Path, rows: list[dict[str, Any]], mtime: float) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(json.dumps(r).encode("utf-8") + b"\n" for r in rows))
    os.utime(path, (mtime, mtime))
    return path


def _selftest() -> int:
    errors = verify_principles(REPO)
    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1
    assert _find_forbidden_principles_tokens("Never deploy to Minisforum or copy data/history/ via setup.sh; researcher owns claims.")

    with tempfile.TemporaryDirectory(prefix="rsc-hydrate-selftest-") as tmp:
        root = pathlib.Path(tmp).resolve()
        home, repo, sibling = root / "home", root / "rsc", root / "rsc-other"
        worktree = home / ".gemini/antigravity-cli/worktrees/parent/subagent-x"
        for d in (home, repo, sibling, worktree):
            d.mkdir(parents=True, exist_ok=True)

        # 1. active_experiments(): both spec.nix and e*_spec.nix; specs excluded from stages.
        for rel, body in (
            ("experiments/only_e/e1_spec.nix", "{ version = 1; }\n"),
            ("experiments/only_e/e2_spec.nix", "{ version = 2; }\n"),
            ("experiments/only_e/e1_audit.nix", "{ computers = {}; }\n"),
            ("experiments/both/spec.nix", "{ version = 1; }\n"),
            ("experiments/both/e1_spec.nix", "{ version = 1; }\n"),
            ("experiments/both/gated.nix", 'let snap = null; in if snap == null then throw "need" else {}\n'),
            ("experiments/both/ready.nix", "{ computers = {}; }\n"),
            ("experiments/no_spec/default.nix", "{ computers = {}; }\n"),
        ):
            p = repo / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding="utf-8")
        exps = active_experiments(repo)
        assert [e["name"] for e in exps] == ["both", "only_e"], exps
        assert exps[0]["specs"] == ["spec.nix", "e1_spec.nix"] and exps[0]["stages"] == ["gated(awaiting snapshot)", "ready"]
        assert exps[1]["specs"] == ["e1_spec.nix", "e2_spec.nix"] and exps[1]["stages"] == ["e1_audit"]

        # 2. mac_inkling_job() (active + torn tail, idle) + quota_summary().
        now = 1_800_000_000.0
        jobs_file = repo / "data/jobs/jobs.jsonl"
        jobs_file.parent.mkdir(parents=True, exist_ok=True)
        done_lines = [
            json.dumps({"caller": 1663, "event": "invoke", "key": 10, "time": now - 700, "what": {"args": ["base", "e2_run.py", "base", "s0"]}}),
            json.dumps({"caller": 1663, "event": "reply", "key": 10, "time": now - 100, "what": {"exit": 0, "ms": 600_000}}),
        ]
        jobs_file.write_text("\n".join(done_lines + [
            json.dumps({"caller": 1662, "event": "invoke", "key": 11, "time": now - 95, "what": {"args": ["base", "e1_run.py", "ctrl_middle", "s0"]}}),
            '{"caller": 1662, "event": "truncated',
        ]), encoding="utf-8")
        active_job = mac_inkling_job(repo, now=now)
        assert active_job == "active r1662 [base e1_run.py ctrl_middle s0] elapsed 1m35s; last r1663 [base e2_run.py base s0] exit=0 in 10m00s", active_job
        jobs_file.write_text("\n".join(done_lines) + "\n", encoding="utf-8")
        assert mac_inkling_job(repo, now=now) == "idle; last r1663 [base e2_run.py base s0] exit=0 in 10m00s (1m40s ago)"

        (repo / "data/used.json").write_text(json.dumps({"asked": now - 120, "read": {
            "claude": {"percent": 23, "resets": now + 7200, "at": now - 120},
            "codex": {"percent": 1, "resets": now + 90000, "at": now - 115},
            "antigravity": {"percent": 64, "resets": now + 1800, "at": now - 110},
        }}), encoding="utf-8")
        assert quota_summary(repo, now=now) == "(1m50s ago) claude 23% (resets 2h00m), codex 1% (resets 1d01h), antigravity 64% (resets 30m00s)"

        # 3. recent_collaborator_sessions(): Claude + Codex (live WAL) + Antigravity (closed WAL).
        slug = str(repo).replace("/", "-")
        cdir = home / ".claude/projects" / slug
        _write_jsonl(cdir / "claude-main-1.jsonl", [
            {"type": "user", "cwd": str(repo), "message": {"content": "Earlier prompt"}},
            {"type": "user", "cwd": str(repo), "message": {"content": [{"type": "text", "text": "Audit " + "x" * 180}]}},
            {"type": "user", "cwd": str(repo), "message": {"content": [{"type": "tool_result", "content": "ignored"}]}},
        ], now - 10)
        _write_jsonl(cdir / "claude-main-2.jsonl", [{"type": "user", "cwd": str(repo), "message": {"content": "Second claude session"}}], now - 60)
        _write_jsonl(cdir / "agent-sub1.jsonl", [{"type": "user", "cwd": str(repo), "message": {"content": "Subagent"}}], now - 5)
        _write_jsonl(cdir / "claude-sidechain.jsonl", [{"type": "user", "cwd": str(repo), "isSidechain": True, "message": {"content": "Sidechain"}}], now - 6)
        _write_jsonl(home / ".claude/projects" / (slug + "-other") / "claude-wrong.jsonl", [{"type": "user", "cwd": str(sibling), "message": {"content": "Wrong"}}], now - 4)

        codex_db = home / ".codex/state_5.sqlite"
        codex_db.parent.mkdir(parents=True, exist_ok=True)
        c1 = _write_jsonl(home / ".codex/sessions/2026/rollout-codex-1.jsonl", [
            {"type": "session_meta", "payload": {"id": "codex-1", "cwd": str(repo)}},
            {"type": "event_msg", "payload": {"type": "user_message", "message": "Verify BoardCore proofs"}},
        ], now - 20)
        c2 = _write_jsonl(home / ".codex/sessions/2026/rollout-codex-2.jsonl", [
            {"type": "session_meta", "payload": {"id": "codex-2", "cwd": str(repo)}},
            {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"text": "<environment_context>skip</environment_context>"}]}},
            {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"text": "Legacy codex prompt"}]}},
        ], now - 50)
        c_sub = _write_jsonl(home / ".codex/sessions/2026/rollout-codex-sub.jsonl", [{"type": "event_msg", "payload": {"type": "user_message", "message": "Sub"}}], now - 3)
        c_oth = _write_jsonl(home / ".codex/sessions/2026/rollout-codex-other.jsonl", [{"type": "event_msg", "payload": {"type": "user_message", "message": "Other"}}], now - 2)
        with closing(sqlite3.connect(codex_db)) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("CREATE TABLE threads(id TEXT, cwd TEXT, rollout_path TEXT, source TEXT)")
            conn.executemany("INSERT INTO threads VALUES(?,?,?,?)", [
                ("codex-1", str(repo), str(c1), "cli"),
                ("codex-2", str(repo), str(c2), "cli"),
                ("codex-sub", str(repo), str(c_sub), '{"subagent":"worker"}'),
                ("codex-other", str(sibling), str(c_oth), "cli"),
            ])
            conn.commit()

        agy_db = home / ".gemini/antigravity-cli/conversation_summaries.db"
        agy_db.parent.mkdir(parents=True, exist_ok=True)
        brain = home / ".gemini/antigravity-cli/brain"
        _write_jsonl(brain / "agy-1/.system_generated/logs/transcript.jsonl", [
            {"step_index": 0, "type": "SYSTEM_MESSAGE", "content": "[rsc live state]"},
            {"step_index": 1, "type": "USER_INPUT", "content": "<USER_REQUEST>\nSplit AGENTS.md and lib/principles.md\n</USER_REQUEST>\n<ADDITIONAL_METADATA>"},
        ], now - 15)
        _write_jsonl(brain / "agy-2/.system_generated/logs/transcript_full.jsonl", [{"step_index": 0, "type": "USER_INPUT", "content": "Fallback transcript_full prompt"}], now - 40)
        _write_jsonl(brain / "agy-3/.system_generated/logs/transcript.jsonl", [{"step_index": 0, "type": "USER_INPUT", "content": "Older 7th session"}], now - 120)
        _write_jsonl(brain / "agy-wt-sub/.system_generated/logs/transcript.jsonl", [{"step_index": 0, "type": "USER_INPUT", "content": "Worktree subagent"}], now - 1)
        _write_jsonl(brain / "agy-inherit-sub/.system_generated/logs/transcript.jsonl", [{"step_index": 0, "type": "SYSTEM_MESSAGE", "content": "[Message] timestamp=2026-12-26T01:00Z sender=parent content=work"}], now - 1)
        with closing(sqlite3.connect(agy_db)) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("CREATE TABLE conversation_summaries(conversation_id TEXT, workspace_uris TEXT)")
            conn.executemany("INSERT INTO conversation_summaries VALUES(?,?)", [
                ("agy-1", json.dumps([repo.as_uri()])),
                ("agy-2", json.dumps([repo.as_uri()])),
                ("agy-3", json.dumps([repo.as_uri()])),
                ("agy-wt-sub", json.dumps([worktree.as_uri(), repo.as_uri()])),
                ("agy-inherit-sub", json.dumps([repo.as_uri()])),
            ])
            conn.commit()
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        for suf in ("-wal", "-shm"):
            pathlib.Path(str(agy_db) + suf).unlink(missing_ok=True)

        sessions = recent_collaborator_sessions(repo, home=home, limit=6, budget_s=1.0)
        assert not pathlib.Path(str(agy_db) + "-wal").exists() and not pathlib.Path(str(agy_db) + "-shm").exists()
        assert [(s["cli"], s["id"]) for s in sessions] == [
            ("claude", "claude-main-1"), ("agy", "agy-1"), ("codex", "codex-1"),
            ("agy", "agy-2"), ("codex", "codex-2"), ("claude", "claude-main-2"),
        ], sessions
        assert len(sessions[0]["prompt"]) == 140 and sessions[0]["prompt"].endswith("…")
        assert sessions[1]["prompt"] == "Split AGENTS.md and lib/principles.md"
        assert sessions[2]["prompt"] == "Verify BoardCore proofs"
        assert sessions[3]["path"].endswith("transcript_full.jsonl")
        assert sessions[4]["prompt"] == "Legacy codex prompt"
        assert all(re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}Z", s["ts"]) for s in sessions)

        # 4. Fail-open isolation: corrupt Codex DB must not break Claude or Antigravity.
        codex_db.write_bytes(b"not a sqlite database")
        assert {s["cli"] for s in recent_collaborator_sessions(repo, home=home, limit=6, budget_s=1.0)} == {"claude", "agy"}

        # 5. Check the actual event, working directory and wire format. No
        # SSH, launchctl, or model calls during the fixture test.
        from unittest.mock import patch
        with patch(__name__ + ".run_cmd", return_value=(1, "")):
            context = build_context(repo, home)
        assert "Recent collaborator sessions" in context
        for rel in (".claude/settings.json", ".codex/hooks.json", ".agents/hooks.json"):
            path = REPO / rel
            config = json.loads(path.read_text(encoding="utf-8"))
            agy = rel.startswith(".agents/")
            if agy:
                handler, = config["rsc-hydrate"]["SessionStart"]
            else:
                event, = config["hooks"]["SessionStart"]
                handler, = event["hooks"]
                assert not event.get("matcher")
            assert handler["type"] == "command"
            python, isolate, script, flag, fmt = shlex.split(handler["command"])
            assert (python, isolate, flag) == ("/usr/bin/python3", "-I", "--format")
            assert ((path.parent if agy else REPO) / script).resolve() == pathlib.Path(__file__).resolve()
            assert fmt == ("agy" if agy else "plain")
            out = hook_output(context, fmt)
            if agy:
                step, = json.loads(out)["injectSteps"]
                out = step["systemMessage"]["systemMessage"]
            else:
                assert not out.lstrip().startswith(("[", "{")), "invalid JSON-looking hook text"
            assert out == context, rel

    print("OK: principles parity/leak check + active_experiments + inkling/quota + 3-CLI session hydration + hook wiring passed")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only SessionStart hydration hook for rsc.")
    parser.add_argument("--format", choices=("agy", "plain"), default="plain")
    parser.add_argument("--selftest", action="store_true", help="Run parity, leak, and fixture self-tests.")
    args = parser.parse_args()

    if args.selftest:
        return _selftest()
    if not sys.stdin.isatty():
        try:
            sys.stdin.read()
        except Exception:
            pass

    text = build_context()
    print(hook_output(text, args.format))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
