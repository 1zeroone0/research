#!/usr/bin/env python3
"""Host-only offline scorer for the 12-VM all-3-model `histories_temporal.nix` swarm.

Scores investigator VMs' `/work/holdout_predictions.json` (`temporal-holdout-predict/1`)
against sealed holdout `invalidation-temporal/1` `.npz` shards (`temporal_*_{base,post}.npz`),
executes each VM's `/work/tests/test_holdout.py <holdout_dir>` in a clean isolated subprocess
(60 s timeout), extracts token usage & wall time from `conversations/main/*.jsonl`, and runs
automatic Opus 5.6 model-identity / safeguard-downgrade verification.

Supports:
  - Holdout ground truth from a directory of `.npz` shards (flat or per-checkpoint subdirs)
    OR directly from a holdout `.tar.zst` / `.tar.gz` / `.tar` run archive.
  - Investigator inputs from unpacked `/work` dirs, unpacked run dirs (with `work/` or `work.img`),
    or `data/runs/r*.tar.zst` archives (pure-Python read-only `Ext4Reader`, RAII temp staging,
    zero host mounts, zero GPU / `minis` touches).

Usage:
  score_temporal_holdout.py --selftest
  score_temporal_holdout.py --holdout-dir <dir_or_tar_zst> --runs <run_dir_or_tar_zst>...
                            [--out report.json] [--spec SPEC.json] [--timeout 60]
                            [--no-run-tests] [--no-verify-holdout]
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
import re
import shutil
import struct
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
    if _repo_py.is_file() and os.environ.get("_SCORE_TEMPORAL_HOLDOUT_REEXEC") != "1":
        os.environ["_SCORE_TEMPORAL_HOLDOUT_REEXEC"] = "1"
        os.execv(str(_repo_py), [str(_repo_py), *sys.argv])
    raise

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import check_temporal as check_temporal_mod  # noqa: E402
import measure_temporal as measure_temporal_mod  # noqa: E402
import pairs as pairs_mod  # noqa: E402

PRED_SCHEMA = "temporal-holdout-predict/1"
REPORT_SCHEMA = "temporal-holdout-score/1"
SHARD_SCHEMA = measure_temporal_mod.SCHEMA  # "invalidation-temporal/1"

CHECKPOINTS: tuple[str, ...] = ("base", "post")
REGIMES: tuple[str, ...] = ("age_joint", "cf_m2_joint")
CHANNELS: tuple[str, ...] = ("q", "k", "v", "mlp")
CHANNEL_BITS: dict[str, int] = {c: (1 << i) for i, c in enumerate(CHANNELS)}
SINGLE_CHANNEL_MASKS: tuple[int, ...] = (1, 2, 4, 8)
SINGLE_REFRESH_STALE_MASKS: tuple[int, ...] = (14, 13, 11, 7)
REFRESH_1CH_MASKS: tuple[int, ...] = (1, 2, 4, 8)
REFRESH_2CH_MASKS: tuple[int, ...] = (3, 5, 6, 9, 10, 12)
NONZERO_MASK_KEYS: tuple[str, ...] = tuple(str(m) for m in range(1, 16))
ANCHOR_NAMES: tuple[str, ...] = tuple(measure_temporal_mod.ANCHOR_NAMES)
AGE_HALF_VALUES: tuple[str, ...] = ("3A", "3B")
SRC_STALENESS_VALUES: tuple[str, ...] = ("src_h11_h29", "src_h23_h17")
GATE_CLASSES: tuple[str, ...] = (
    "v_spof",
    "other_spof",
    "or_gate",
    "and_gate",
    "additive_or_mixed",
)
ERROR_TOKENS: tuple[str, ...] = ("FLIP_ANS", "Q1_ANS", "OTHER")
CANONICAL_FAMILIES: tuple[str, ...] = ("neon", "astra", "opus")

CI_EPS = 1e-9
TIE_EPS = 1e-12
CONSERVATION_CONSISTENCY_TOL = 5e-3
DATED_SUFFIX_RE = re.compile(r"^\d{8}$")


def mask_to_channels(mask: int) -> list[str]:
    return [c for i, c in enumerate(CHANNELS) if (mask >> i) & 1]


def channels_to_mask(ch_list: list[str]) -> int:
    return sum(CHANNEL_BITS[c] for c in ch_list)


# --------------------------------------------------------------------------- Pure-Python Read-Only Ext4 Reader
class Ext4Reader:
    """Minimal read-only ext2/ext3/ext4 filesystem extractor for sparse VM `work.img` disks."""

    EXT4_SUPER_MAGIC = 0xEF53
    EXT4_INCOMPAT_64BIT = 0x80
    EXT4_EXTENTS_FL = 0x80000
    EXT4_EXTENT_MAGIC = 0xF30A
    ROOT_INODE = 2
    MAX_FILE_BYTES = 256 * 1024 * 1024
    MAX_TOTAL_BYTES = 512 * 1024 * 1024

    def __init__(self, image_path: Path):
        self.path = Path(image_path)
        self.fp = self.path.open("rb")
        self.fp.seek(1024)
        sb = self.fp.read(1024)
        if len(sb) < 1024:
            self.fp.close()
            raise ValueError(f"{image_path}: truncated ext4 superblock")
        (
            self.inodes_count,
            self.blocks_count_lo,
            _,
            _,
            _,
            self.first_data_block,
            log_block_size,
        ) = struct.unpack_from("<7I", sb, 0)
        self.blocks_per_group, _, self.inodes_per_group = struct.unpack_from("<3I", sb, 32)
        (magic,) = struct.unpack_from("<H", sb, 56)
        if magic != self.EXT4_SUPER_MAGIC:
            self.fp.close()
            raise ValueError(f"{image_path}: bad ext4 magic {hex(magic)}")
        (rev_level,) = struct.unpack_from("<I", sb, 76)
        (inode_size_raw,) = struct.unpack_from("<H", sb, 88)
        self.inode_size = 128 if rev_level == 0 else inode_size_raw
        (self.feature_incompat,) = struct.unpack_from("<I", sb, 96)
        (desc_size_raw,) = struct.unpack_from("<H", sb, 254)
        self.is_64bit = bool(self.feature_incompat & self.EXT4_INCOMPAT_64BIT)
        self.desc_size = desc_size_raw if (self.is_64bit and desc_size_raw >= 64) else 32
        self.block_size = 1024 << log_block_size
        self.bgdt_offset = (self.first_data_block + 1) * self.block_size

    def close(self) -> None:
        self.fp.close()

    def __enter__(self) -> "Ext4Reader":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _read_at(self, offset: int, length: int) -> bytes:
        self.fp.seek(offset)
        data = self.fp.read(length)
        if len(data) < length:
            return data + b"\x00" * (length - len(data))
        return data

    def _read_block(self, block_num: int) -> bytes:
        if block_num == 0:
            return b"\x00" * self.block_size
        return self._read_at(block_num * self.block_size, self.block_size)

    def _read_inode(self, inode_num: int) -> dict[str, Any]:
        if inode_num < 1 or inode_num > self.inodes_count:
            raise ValueError(f"inode {inode_num} out of range 1..{self.inodes_count}")
        group = (inode_num - 1) // self.inodes_per_group
        idx = (inode_num - 1) % self.inodes_per_group
        bg = self._read_at(self.bgdt_offset + group * self.desc_size, self.desc_size)
        (it_lo,) = struct.unpack_from("<I", bg, 8)
        it_hi = struct.unpack_from("<I", bg, 40)[0] if (self.is_64bit and self.desc_size >= 64) else 0
        inode_table_block = it_lo | (it_hi << 32)
        raw = self._read_at(
            inode_table_block * self.block_size + idx * self.inode_size,
            min(self.inode_size, 128),
        )
        (mode,) = struct.unpack_from("<H", raw, 0)
        (size_lo,) = struct.unpack_from("<I", raw, 4)
        (flags,) = struct.unpack_from("<I", raw, 32)
        i_block = raw[40:100]
        (size_hi,) = struct.unpack_from("<I", raw, 108)
        ftype = mode & 0xF000
        size = (size_lo | (size_hi << 32)) if ftype == 0x8000 else size_lo
        return dict(mode=mode, ftype=ftype, size=size, flags=flags, i_block=i_block)

    def _collect_extents(self, node_bytes: bytes, out: list[tuple[int, int, int, bool]]) -> None:
        magic, entries, _max_entries, depth, _gen = struct.unpack_from("<HHHHI", node_bytes, 0)
        if magic != self.EXT4_EXTENT_MAGIC:
            raise ValueError(f"bad extent header magic {hex(magic)}")
        if depth == 0:
            for i in range(entries):
                off = 12 + i * 12
                ee_block, ee_len, ee_start_hi, ee_start_lo = struct.unpack_from("<IHHI", node_bytes, off)
                initialized = ee_len <= 32768
                n_blocks = ee_len if initialized else (ee_len - 32768)
                phys = ee_start_lo | (ee_start_hi << 32)
                out.append((ee_block, phys, n_blocks, initialized))
        else:
            for i in range(entries):
                off = 12 + i * 12
                _ei_block, ei_leaf_lo, ei_leaf_hi, _unused = struct.unpack_from("<IIHH", node_bytes, off)
                child_block = ei_leaf_lo | (ei_leaf_hi << 32)
                self._collect_extents(self._read_block(child_block), out)

    def _iter_indirect(self, block_num: int, level: int):
        if block_num == 0:
            per = self.block_size // 4
            for _ in range(per ** level):
                yield 0
            return
        ptrs = struct.unpack(f"<{self.block_size // 4}I", self._read_block(block_num))
        if level == 1:
            yield from ptrs
        else:
            for p in ptrs:
                yield from self._iter_indirect(p, level - 1)

    def _read_inode_data(self, inode: dict[str, Any]) -> bytes:
        size = inode["size"]
        if size == 0:
            return b""
        if size > self.MAX_FILE_BYTES:
            raise ValueError(f"file size {size} exceeds cap {self.MAX_FILE_BYTES}")
        buf = bytearray(size)
        bs = self.block_size
        if inode["flags"] & self.EXT4_EXTENTS_FL:
            extents: list[tuple[int, int, int, bool]] = []
            self._collect_extents(inode["i_block"], extents)
            for lblock, pblock, count, initialized in extents:
                if not initialized:
                    continue
                start_byte = lblock * bs
                if start_byte >= size:
                    continue
                nbytes = min(count * bs, size - start_byte)
                buf[start_byte:start_byte + nbytes] = self._read_at(pblock * bs, nbytes)
        else:
            ptrs = list(struct.unpack("<15I", inode["i_block"]))
            n_blocks = (size + bs - 1) // bs
            logical = 0

            def write_block(pblk: int) -> None:
                nonlocal logical
                if logical >= n_blocks:
                    return
                if pblk != 0:
                    off = logical * bs
                    take = min(bs, size - off)
                    buf[off:off + take] = self._read_at(pblk * bs, take)
                logical += 1

            for p in ptrs[:12]:
                write_block(p)
            for lvl, idx in ((1, 12), (2, 13), (3, 14)):
                if logical >= n_blocks:
                    break
                for p in self._iter_indirect(ptrs[idx], lvl):
                    if logical >= n_blocks:
                        break
                    write_block(p)
        return bytes(buf)

    def _list_dir(self, inode: dict[str, Any]) -> list[tuple[str, int]]:
        raw = self._read_inode_data(inode)
        bs = self.block_size
        entries: list[tuple[str, int]] = []
        for blk_off in range(0, len(raw), bs):
            block = raw[blk_off:blk_off + bs]
            pos = 0
            while pos + 8 <= len(block):
                ino, rec_len, name_len, _ftype = struct.unpack_from("<IHBB", block, pos)
                if rec_len < 8 or pos + rec_len > len(block):
                    break
                if ino != 0 and name_len > 0 and pos + 8 + name_len <= pos + rec_len:
                    name = block[pos + 8:pos + 8 + name_len].decode("utf-8", errors="replace")
                    if name not in (".", ".."):
                        entries.append((name, ino))
                pos += rec_len
        return entries

    def extract_all(self, dest_dir: Path) -> int:
        """Extract regular files and directories from root inode into dest_dir. Returns byte count."""
        dest_root = dest_dir.resolve()
        dest_root.mkdir(parents=True, exist_ok=True)
        visited_dirs: set[int] = set()
        total_bytes = 0

        def walk(dir_ino: int, cur_dir: Path) -> None:
            nonlocal total_bytes
            if dir_ino in visited_dirs:
                return
            visited_dirs.add(dir_ino)
            inode = self._read_inode(dir_ino)
            if inode["ftype"] != 0x4000:
                return
            for name, child_ino in self._list_dir(inode):
                if name == "lost+found" or "/" in name or "\x00" in name or name in (".", ".."):
                    continue
                target = (cur_dir / name).resolve()
                if dest_root not in target.parents and target != dest_root:
                    continue
                child = self._read_inode(child_ino)
                ftype = child["ftype"]
                if ftype == 0x4000:
                    target.mkdir(parents=True, exist_ok=True)
                    walk(child_ino, target)
                elif ftype == 0x8000:
                    if child["size"] > self.MAX_FILE_BYTES or total_bytes + child["size"] > self.MAX_TOTAL_BYTES:
                        continue
                    data = self._read_inode_data(child)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
                    if child["mode"] & 0o111:
                        target.chmod(0o755)
                    total_bytes += len(data)

        walk(self.ROOT_INODE, dest_root)
        return total_bytes


# --------------------------------------------------------------------------- Archive & Run Unpacking (RAII)
def _is_archive_path(p: Path) -> bool:
    name = p.name.lower()
    return name.endswith(".tar.zst") or name.endswith(".tar.gz") or name.endswith(".tgz") or name.endswith(".tar")


def _tar_list_members(archive: Path) -> list[str]:
    name = archive.name.lower()
    if name.endswith(".tar.zst"):
        p1 = subprocess.Popen(["zstd", "-dcq", str(archive)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert p1.stdout is not None
        p2 = subprocess.run(["/usr/bin/tar", "-tf", "-"], stdin=p1.stdout, capture_output=True, text=True)
        p1.stdout.close()
        p1.wait()
        if p2.returncode != 0:
            raise RuntimeError(f"failed to list {archive}: {p2.stderr.strip()}")
        return [l.strip() for l in p2.stdout.splitlines() if l.strip()]
    with tarfile.open(archive, "r:*") as tf:
        return [m.name for m in tf.getmembers()]


def _tar_extract_selected(archive: Path, dest: Path, members: list[str] | None = None) -> None:
    """Extract archive (or selected members) sparsely and safely into dest."""
    dest.mkdir(parents=True, exist_ok=True)
    name = archive.name.lower()
    if name.endswith(".tar.zst"):
        p1 = subprocess.Popen(["zstd", "-dcq", str(archive)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert p1.stdout is not None
        cmd = ["/usr/bin/tar", "-xf", "-", "-C", str(dest)]
        if members:
            cmd.extend(members)
        p2 = subprocess.run(cmd, stdin=p1.stdout, capture_output=True, text=True)
        p1.stdout.close()
        rc1 = p1.wait()
        if p2.returncode != 0 or rc1 != 0:
            err1 = p1.stderr.read().decode(errors="replace") if p1.stderr else ""
            raise RuntimeError(f"failed to extract {archive}: tar={p2.stderr.strip()} zstd={err1.strip()}")
        return

    dest_root = dest.resolve()
    with tarfile.open(archive, "r:*") as tf:
        want = set(members) if members else None
        for m in tf.getmembers():
            if want is not None and m.name not in want:
                continue
            if m.islnk() or m.issym() or m.isdev():
                continue
            norm = m.name.lstrip("./")
            if not norm or norm.startswith("/") or ".." in Path(norm).parts:
                continue
            target = (dest_root / norm).resolve()
            if dest_root not in target.parents and target != dest_root:
                continue
            if m.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif m.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                fsrc = tf.extractfile(m)
                if fsrc is not None:
                    with fsrc, target.open("wb") as fdst:
                        shutil.copyfileobj(fsrc, fdst)


def _derive_model_family(cli: str | None, model: str | None, investigator_id: str) -> str:
    probe_s = f"{model or ''} {cli or ''} {investigator_id}".lower()
    for fam in ("neon", "astra", "opus", "sonnet", "haiku", "helium", "carbon", "hydrogen"):
        if fam in probe_s:
            return fam
    if cli == "agy":
        return "neon"
    if cli == "codex":
        return "astra"
    if cli == "claude":
        return "opus"
    if cli and cli not in ("none", "unknown"):
        return cli.lower()
    return "unknown"


# --------------------------------------------------------------------------- Conversation Log & Model-ID Audit
def _parse_timestamp_seconds(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        v = float(val)
        # Convert milliseconds epoch to seconds if obviously ms.
        if v > 1e12:
            v /= 1000.0
        return v
    if isinstance(val, str) and val.strip():
        s = val.strip()
        try:
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            return datetime.fromisoformat(s).timestamp()
        except ValueError:
            return None
    return None


def _model_matches_requested(observed: str, requested: str) -> bool:
    """Return True iff `observed` model string matches `requested` (allowing exact YYYYMMDD dated snapshots)."""
    obs = observed.strip().lower()
    req = requested.strip().lower()
    if not obs or not req or req in ("unknown", "none"):
        return True
    if obs == req:
        return True
    if obs.startswith(req + "-"):
        suffix = obs[len(req) + 1:]
        if DATED_SUFFIX_RE.fullmatch(suffix):
            return True
    return False


def _is_opus_5_6_requested(requested: str | None) -> bool:
    if not requested:
        return False
    s = requested.strip().lower()
    return ("opus-5-6" in s) or ("opus-5.6" in s) or ("opus_5_6" in s)


def _extract_usage_entry(usage: dict[str, Any]) -> dict[str, int]:
    """Normalize token usage across Claude, Codex, and Agy JSONL formats."""
    cached = int(
        usage.get(
            "cache_read_input_tokens",
            usage.get("cached_input_tokens", usage.get("cache_read_tokens", 0)),
        )
        or 0
    )
    raw_in = int(usage.get("input_tokens", 0) or 0)
    cache_write = int(
        usage.get("cache_creation_input_tokens", usage.get("cache_write_input_tokens", 0)) or 0
    )
    # In OpenAI/Codex format (`cached_input_tokens`), `input_tokens` already includes cached tokens.
    if "cached_input_tokens" in usage:
        in_new = max(0, raw_in - cached) + cache_write
    else:
        in_new = raw_in + cache_write
    out_tok = int(usage.get("output_tokens", 0) or 0)
    thinking = int(
        usage.get("thinking_tokens", 0)
        or usage.get("reasoning_output_tokens", 0)
        or ((usage.get("output_tokens_details") or {}).get("thinking_tokens", 0) if isinstance(usage.get("output_tokens_details"), dict) else 0)
        or 0
    )
    return dict(
        input_new_tokens=in_new,
        cache_read_tokens=cached,
        output_tokens=out_tok,
        thinking_tokens=thinking,
        non_cached_tokens=in_new + out_tok,
        total_tokens=in_new + cached + out_tok,
    )


def inspect_conversation_logs(
    jsonl_paths: list[Path],
    requested_model: str | None = None,
    requested_cli: str | None = None,
    trace_jsonl_paths: list[Path] | None = None,
    manifest_created: float | None = None,
) -> dict[str, Any]:
    """Parse `conversations/main/*.jsonl` for token usage, wall time, and Opus 5.6 model-identity verification."""
    def _sort_key(p: Path):
        m = re.search(r"(\d+)", p.stem)
        return (int(m.group(1)) if m else 999999, p.name)

    files = sorted(jsonl_paths, key=_sort_key)

    observed_models_all: dict[str, int] = {}
    observed_assistant_models: dict[str, int] = {}
    observed_init_models: list[str] = []
    model_usage_keys: set[str] = set()
    synthetic_turns = 0
    safety_stops = 0
    total_cost_usd = 0.0
    has_cost = False

    tok_totals = dict(
        input_new_tokens=0,
        cache_read_tokens=0,
        output_tokens=0,
        thinking_tokens=0,
        non_cached_tokens=0,
        total_tokens=0,
    )
    has_usage = False

    duration_sum_sec = 0.0
    has_jsonl_duration = False
    jsonl_timestamps: list[float] = []
    n_lines_parsed = 0

    def _record_model(m_val: Any, bucket: str) -> None:
        nonlocal synthetic_turns
        if not isinstance(m_val, str) or not m_val.strip():
            return
        m_str = m_val.strip()
        if m_str == "<synthetic>":
            synthetic_turns += 1
            return
        observed_models_all[m_str] = observed_models_all.get(m_str, 0) + 1
        if bucket == "assistant":
            observed_assistant_models[m_str] = observed_assistant_models.get(m_str, 0) + 1
        elif bucket == "init" and m_str not in observed_init_models:
            observed_init_models.append(m_str)

    for jp in files:
        try:
            text = jp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        file_last_usage: dict[str, Any] | None = None
        file_fallback_usages: list[dict[str, Any]] = []
        file_duration_sec: float | None = None

        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if not isinstance(obj, dict):
                continue
            n_lines_parsed += 1

            # Timestamps (e.g. Claude `written_at`, generic `timestamp`)
            for tk in ("written_at", "timestamp", "time"):
                if tk in obj:
                    ts = _parse_timestamp_seconds(obj[tk])
                    if ts is not None:
                        jsonl_timestamps.append(ts)

            # Model fields across Claude, Agy, Codex, and generic events
            if "model" in obj:
                bucket = "init" if obj.get("subtype") == "init" else (
                    "assistant" if obj.get("type") == "assistant" else "other"
                )
                _record_model(obj.get("model"), bucket)
            if isinstance(obj.get("init"), dict) and "model" in obj["init"]:
                _record_model(obj["init"].get("model"), "init")
            if isinstance(obj.get("message"), dict):
                msg = obj["message"]
                if "model" in msg:
                    _record_model(msg.get("model"), "assistant")
                if isinstance(msg.get("usage"), dict):
                    file_fallback_usages.append(msg["usage"])
            if isinstance(obj.get("response"), dict) and "model" in obj["response"]:
                _record_model(obj["response"].get("model"), "assistant")
            if isinstance(obj.get("modelUsage"), dict):
                for mk in obj["modelUsage"].keys():
                    if isinstance(mk, str) and mk.strip():
                        model_usage_keys.add(mk.strip())
                        _record_model(mk, "modelUsage")
            if isinstance(obj.get("model_usage_since_last_result"), dict):
                for mk in obj["model_usage_since_last_result"].keys():
                    if isinstance(mk, str) and mk.strip():
                        model_usage_keys.add(mk.strip())
                        _record_model(mk, "modelUsage")

            # Safety stops / refusal telemetry
            ss = obj.get("safety_stops")
            if isinstance(ss, int) and not isinstance(ss, bool):
                safety_stops += ss
            elif isinstance(ss, list):
                safety_stops += len(ss)

            # Usage & wall-clock duration
            if obj.get("type") in ("result", "turn.completed") and isinstance(obj.get("usage"), dict):
                file_last_usage = obj["usage"]
            elif isinstance(obj.get("result"), dict):
                res_obj = obj["result"]
                if isinstance(res_obj.get("usage"), dict):
                    file_last_usage = res_obj["usage"]
                if "model" in res_obj:
                    _record_model(res_obj.get("model"), "other")
                if isinstance(res_obj.get("duration_seconds"), (int, float)) and not isinstance(res_obj["duration_seconds"], bool):
                    file_duration_sec = float(res_obj["duration_seconds"])
            if obj.get("type") == "result":
                if isinstance(obj.get("duration_ms"), (int, float)) and not isinstance(obj["duration_ms"], bool):
                    file_duration_sec = float(obj["duration_ms"]) / 1000.0
                if isinstance(obj.get("total_cost_usd"), (int, float)) and not isinstance(obj["total_cost_usd"], bool):
                    total_cost_usd += float(obj["total_cost_usd"])
                    has_cost = True

        # Aggregate per-file usage (take final summary usage if present; else sum message fallbacks).
        if file_last_usage is not None:
            norm_u = _extract_usage_entry(file_last_usage)
            for k in tok_totals:
                tok_totals[k] += norm_u[k]
            has_usage = True
        elif file_fallback_usages:
            for fu in file_fallback_usages:
                norm_u = _extract_usage_entry(fu)
                for k in tok_totals:
                    tok_totals[k] += norm_u[k]
            has_usage = True

        if file_duration_sec is not None and math.isfinite(file_duration_sec) and file_duration_sec >= 0.0:
            duration_sum_sec += file_duration_sec
            has_jsonl_duration = True

    # Wall time resolution priority: jsonl duration -> jsonl timestamps -> trace + manifest -> trace span
    wall_time_sec: float | None = None
    wall_time_source = "unavailable"
    if has_jsonl_duration:
        wall_time_sec = round(duration_sum_sec, 3)
        wall_time_source = "jsonl_duration"
    elif len(jsonl_timestamps) >= 2 and max(jsonl_timestamps) >= min(jsonl_timestamps):
        wall_time_sec = round(max(jsonl_timestamps) - min(jsonl_timestamps), 3)
        wall_time_source = "jsonl_timestamps"
    elif trace_jsonl_paths:
        trace_times: list[float] = []
        for tp in trace_jsonl_paths:
            try:
                for line in tp.read_text(encoding="utf-8", errors="replace").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        o = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(o, dict) and "time" in o:
                        ts = _parse_timestamp_seconds(o["time"])
                        if ts is not None:
                            trace_times.append(ts)
            except OSError:
                continue
        if trace_times:
            if (
                manifest_created is not None
                and math.isfinite(manifest_created)
                and max(trace_times) >= manifest_created
            ):
                wall_time_sec = round(max(trace_times) - manifest_created, 3)
                wall_time_source = "trace_manifest"
            elif len(trace_times) >= 2:
                wall_time_sec = round(max(trace_times) - min(trace_times), 3)
                wall_time_source = "trace_span"

    # Model-identity & automatic Opus 5.6 safeguard-downgrade check
    req_model_clean = (requested_model or "").strip()
    is_opus56 = _is_opus_5_6_requested(req_model_clean)
    observed_list = sorted(observed_models_all.keys())
    mismatched_models = [
        m for m in observed_list if not _model_matches_requested(m, req_model_clean)
    ]

    if mismatched_models:
        downgraded = True
        status = "DOWNGRADED"
        detail = (
            f"requested={req_model_clean or 'unknown'} but conversations/main/*.jsonl observed "
            f"mismatched model(s): {mismatched_models}"
        )
    elif observed_list:
        downgraded = False
        status = "VERIFIED"
        detail = f"all {sum(observed_models_all.values())} observed model tag(s) match {req_model_clean or observed_list[0]}"
    elif is_opus56 and files and n_lines_parsed > 0:
        downgraded = False
        status = "MISSING_MODEL_ID"
        detail = "Opus 5.6 conversation log present but contained no model tag"
    else:
        downgraded = False
        status = "UNVERIFIED"
        detail = (
            "no model field in conversation logs"
            if files
            else "no conversations/main/*.jsonl present"
        )

    return dict(
        jsonl_files=[p.name for p in files],
        lines_parsed=n_lines_parsed,
        tokens=(tok_totals if has_usage else None),
        cost_usd=(round(total_cost_usd, 6) if has_cost else None),
        wall_time_sec=wall_time_sec,
        wall_time_source=wall_time_source,
        model_identity=dict(
            requested_cli=requested_cli or "unknown",
            requested_model=req_model_clean or "unknown",
            is_opus_5_6=is_opus56,
            status=status,
            downgraded=downgraded,
            observed_models=observed_list,
            observed_model_counts=observed_models_all,
            observed_assistant_models=observed_assistant_models,
            observed_init_models=observed_init_models,
            model_usage_keys=sorted(model_usage_keys),
            mismatched_models=mismatched_models,
            synthetic_turns=synthetic_turns,
            safety_stops=safety_stops,
            detail=detail,
        ),
    )


def _unpack_run_source(source: Path, stage_root: Path) -> dict[str, Any]:
    """Resolve a run dir, `/work` dir, or `.tar.zst` archive into work_dir + manifest + conv logs."""
    run_id = source.name
    for suf in (".tar.zst", ".tar.gz", ".tgz", ".tar"):
        if run_id.endswith(suf):
            run_id = run_id[:-len(suf)]
            break

    manifest: dict[str, Any] | None = None
    work_dir: Path
    conv_jsonl_paths: list[Path] = []
    trace_jsonl_paths: list[Path] = []

    if source.is_dir():
        if (source / "manifest.json").is_file():
            try:
                manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
            except Exception:
                manifest = None
        conv_main = source / "conversations" / "main"
        if conv_main.is_dir():
            conv_jsonl_paths = sorted(conv_main.glob("*.jsonl"))
        for cand in (source / "trace" / "main" / "main.jsonl", source / "trace" / "main.jsonl"):
            if cand.is_file():
                trace_jsonl_paths.append(cand)

        if (source / "holdout_predictions.json").is_file() or (source / "brief.json").is_file():
            work_dir = source
        elif (source / "work").is_dir():
            work_dir = source / "work"
        elif (source / "work.img").is_file():
            work_dir = stage_root / "work"
            with Ext4Reader(source / "work.img") as ext4:
                ext4.extract_all(work_dir)
        else:
            work_dir = source
    elif source.is_file() and _is_archive_path(source):
        members = _tar_list_members(source)

        def _norm(m: str) -> str:
            return m.lstrip("./")

        has_work_img = any(_norm(m) == "work.img" for m in members)
        if has_work_img:
            sel = [
                m
                for m in members
                if _norm(m) in ("work.img", "manifest.json", "trace/main/main.jsonl", "trace/main.jsonl")
                or re.fullmatch(r"conversations/main/[^/]+\.jsonl", _norm(m))
            ]
            raw_stage = stage_root / "raw"
            _tar_extract_selected(source, raw_stage, sel)
            mp = raw_stage / "manifest.json"
            if mp.is_file():
                try:
                    manifest = json.loads(mp.read_text(encoding="utf-8"))
                except Exception:
                    manifest = None
            conv_main = raw_stage / "conversations" / "main"
            if conv_main.is_dir():
                conv_jsonl_paths = sorted(conv_main.glob("*.jsonl"))
            for cand in (raw_stage / "trace" / "main" / "main.jsonl", raw_stage / "trace" / "main.jsonl"):
                if cand.is_file():
                    trace_jsonl_paths.append(cand)

            work_dir = stage_root / "work"
            with Ext4Reader(raw_stage / "work.img") as ext4:
                ext4.extract_all(work_dir)
            (raw_stage / "work.img").unlink(missing_ok=True)
        else:
            raw_stage = stage_root / "raw"
            _tar_extract_selected(source, raw_stage, None)
            if (raw_stage / "manifest.json").is_file():
                try:
                    manifest = json.loads((raw_stage / "manifest.json").read_text(encoding="utf-8"))
                except Exception:
                    manifest = None
            conv_main = raw_stage / "conversations" / "main"
            if conv_main.is_dir():
                conv_jsonl_paths = sorted(conv_main.glob("*.jsonl"))
            for cand in (raw_stage / "trace" / "main" / "main.jsonl", raw_stage / "trace" / "main.jsonl"):
                if cand.is_file():
                    trace_jsonl_paths.append(cand)
            work_dir = (raw_stage / "work") if (raw_stage / "work").is_dir() else raw_stage
    else:
        raise FileNotFoundError(f"run source not found or unsupported format: {source}")

    brief: dict[str, Any] = {}
    brief_path = work_dir / "brief.json"
    if brief_path.is_file():
        try:
            loaded = json.loads(brief_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                brief = loaded
        except Exception:
            brief = {}

    investigator_id = str(brief.get("history_id") or brief.get("investigator_id") or run_id)
    agent_cli: str | None = None
    agent_model: str | None = None
    agent_effort: str | None = None
    manifest_created: float | None = None
    if isinstance(manifest, dict):
        manifest_created = _parse_timestamp_seconds(manifest.get("created"))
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

    model_family = _derive_model_family(agent_cli, agent_model, investigator_id)
    telemetry = inspect_conversation_logs(
        conv_jsonl_paths,
        requested_model=agent_model,
        requested_cli=agent_cli,
        trace_jsonl_paths=trace_jsonl_paths,
        manifest_created=manifest_created,
    )

    artifacts_present = dict(
        brief_json=brief_path.is_file(),
        holdout_predictions_json=(work_dir / "holdout_predictions.json").is_file(),
        test_holdout_py=(work_dir / "tests" / "test_holdout.py").is_file(),
        test_investigation_py=(work_dir / "tests" / "test_investigation.py").is_file(),
        manifest_json=(manifest is not None),
    )

    return dict(
        source=str(source),
        run_id=run_id,
        investigator_id=investigator_id,
        primary_wording=brief.get("primary_wording"),
        primary_regime=brief.get("primary_regime"),
        agent_cli=agent_cli or "unknown",
        agent_model=agent_model or "unknown",
        agent_effort=agent_effort or "unknown",
        model_family=model_family,
        work_dir=work_dir,
        brief=brief,
        artifacts_present=artifacts_present,
        telemetry=telemetry,
    )


# --------------------------------------------------------------------------- Ground Truth from Holdout Shards
def _resolve_holdout_shards(holdout_path: Path, stage_root: Path) -> list[Path]:
    """Collect `invalidation-temporal/1` `.npz` shards from a directory or a holdout `.tar.zst` archive."""
    if holdout_path.is_file() and _is_archive_path(holdout_path):
        info = _unpack_run_source(holdout_path, stage_root / "holdout_run")
        wdir = info["work_dir"]
        search_root = (wdir / "out") if (wdir / "out").is_dir() else wdir
        shards = check_temporal_mod.collect_shard_paths([search_root])
    elif holdout_path.is_dir():
        shards = check_temporal_mod.collect_shard_paths([holdout_path])
    else:
        raise FileNotFoundError(f"holdout path not found: {holdout_path}")

    temporal_shards: list[Path] = []
    for p in shards:
        try:
            z = np.load(p, allow_pickle=False)
            if "meta" not in z:
                continue
            meta = json.loads(str(z["meta"]))
            if meta.get("schema") == SHARD_SCHEMA:
                temporal_shards.append(p)
        except Exception:
            continue
    if not temporal_shards:
        raise ValueError(f"no {SHARD_SCHEMA!r} .npz shards found under {holdout_path}")
    return temporal_shards


def _stage_holdout_views(shard_paths: list[Path], stage_root: Path) -> tuple[Path, Path]:
    """Create canonical flat (`temporal_{w}_{c}.npz`) and nested (`{w}-{c}/temporal_{w}_{c}.npz`) views."""
    flat_dir = stage_root / "holdout_flat"
    nested_dir = stage_root / "holdout_nested"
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
            fname = f"temporal_{wording}_{cname}.npz"
            dst_flat = flat_dir / fname
            if not dst_flat.exists():
                os.symlink(src, dst_flat)
            sub = nested_dir / f"{wording}-{cname}"
            sub.mkdir(parents=True, exist_ok=True)
            dst_nested = sub / fname
            if not dst_nested.exists():
                os.symlink(src, dst_nested)
        else:
            dst_flat = flat_dir / p.name
            if not dst_flat.exists():
                os.symlink(src, dst_flat)
            dst_nested = nested_dir / p.name
            if not dst_nested.exists():
                os.symlink(src, dst_nested)
    return flat_dir, nested_dir


def classify_gate_structure(
    mask_acc_drops: dict[int, float],
    mask_dlos: dict[int, float],
) -> dict[str, Any]:
    """Classify channel gating structure into {v_spof, other_spof, or_gate, and_gate, additive_or_mixed}.

    Uses exact single-channel staleness damage (masks 1, 2, 4, 8) vs single-channel refresh recovery
    (stale masks 14, 13, 11, 7) normalized by full-staleness mask-15 drop (falling back to mask-15
    dLO when acc_drop(15) <= 0.02 so low-drop regimes remain identifiable).
    """
    full_drop = float(mask_acc_drops[15])
    full_dlo = float(mask_dlos[15])

    if full_drop > 0.02:
        basis = "acc_drop"
        denom = full_drop
        raw_dmg = {c: float(mask_acc_drops[CHANNEL_BITS[c]]) for c in CHANNELS}
        raw_rec = {c: float(full_drop - mask_acc_drops[15 ^ CHANNEL_BITS[c]]) for c in CHANNELS}
    elif full_dlo > 0.05:
        basis = "dlo"
        denom = full_dlo
        raw_dmg = {c: float(mask_dlos[CHANNEL_BITS[c]]) for c in CHANNELS}
        raw_rec = {c: float(full_dlo - mask_dlos[15 ^ CHANNEL_BITS[c]]) for c in CHANNELS}
    else:
        return dict(
            gate_class="additive_or_mixed",
            metric_basis="none_below_threshold",
            full_effect=full_drop,
            norm_damage={c: 0.0 for c in CHANNELS},
            norm_recovery={c: 0.0 for c in CHANNELS},
            sum_norm_damage=0.0,
            sum_norm_recovery=0.0,
            interaction_residual_m15=0.0,
        )

    norm_dmg = {c: raw_dmg[c] / denom for c in CHANNELS}
    norm_rec = {c: raw_rec[c] / denom for c in CHANNELS}

    dmg_sorted = sorted(CHANNELS, key=lambda c: (-norm_dmg[c], c))
    rec_sorted = sorted(CHANNELS, key=lambda c: (-norm_rec[c], c))
    top_dmg_ch, sec_dmg_ch = dmg_sorted[0], dmg_sorted[1]
    top_rec_ch, sec_rec_ch = rec_sorted[0], rec_sorted[1]
    max_d, sec_d = norm_dmg[top_dmg_ch], norm_dmg[sec_dmg_ch]
    max_r, sec_r = norm_rec[top_rec_ch], norm_rec[sec_rec_ch]
    sum_d = float(sum(norm_dmg.values()))
    sum_r = float(sum(norm_rec.values()))
    # Super-additive residual at mask 15: > 0 means joint staleness exceeds sum of single-channel damages.
    interaction_residual_m15 = float(denom - sum(raw_dmg.values()))

    if (
        top_dmg_ch == top_rec_ch
        and max_d >= 0.50
        and max_r >= 0.50
        and (max_d - sec_d) >= 0.25
        and (max_r - sec_r) >= 0.25
    ):
        gate_class = "v_spof" if top_dmg_ch == "v" else "other_spof"
    elif max_d < 0.45 and sum_d < 0.85 and max_r >= 0.50 and (max_r - max_d) >= 0.20:
        gate_class = "or_gate"
    elif max_d >= 0.45 and sum_d > 1.15 and max_r < 0.45 and (max_d - max_r) >= 0.20:
        gate_class = "and_gate"
    else:
        gate_class = "additive_or_mixed"

    return dict(
        gate_class=gate_class,
        metric_basis=basis,
        full_effect=denom,
        top_damage_channel=top_dmg_ch,
        top_recovery_channel=top_rec_ch,
        max_norm_damage=max_d,
        second_norm_damage=sec_d,
        max_norm_recovery=max_r,
        second_norm_recovery=sec_r,
        sum_norm_damage=sum_d,
        sum_norm_recovery=sum_r,
        norm_damage=norm_dmg,
        norm_recovery=norm_rec,
        interaction_residual_m15=interaction_residual_m15,
    )


def _compute_arm_metrics(
    arm_lp: np.ndarray,
    arm_top1: np.ndarray,
    nat_p3_ok: np.ndarray,
    nat_p3_lo: np.ndarray,
    orig_ans: np.ndarray,
    flip_ans: np.ndarray,
) -> dict[str, Any]:
    """Compute exact paired_acc, acc_drop, dlo, mean_lo, losses, rescues on [N, 2, 3] & [N, 2]."""
    n = int(orig_ans.shape[0])
    arm_ok = (arm_top1[:, 0] == orig_ans) & (arm_top1[:, 1] == flip_ans)
    arm_lo = 0.5 * (
        (arm_lp[:, 0, 0] - arm_lp[:, 0, 1]) + (arm_lp[:, 1, 1] - arm_lp[:, 1, 0])
    ).astype(np.float64)
    drop_vec = nat_p3_ok.astype(np.float64) - arm_ok.astype(np.float64)
    dlo_vec = nat_p3_lo - arm_lo
    losses = int((nat_p3_ok & ~arm_ok).sum())
    rescues = int((~nat_p3_ok & arm_ok).sum())
    acc_drop = float(drop_vec.mean())
    assert abs((losses - rescues) / float(n) - acc_drop) < 1e-12
    return dict(
        n=n,
        paired_acc=float(arm_ok.mean()),
        acc_drop=acc_drop,
        dlo=float(dlo_vec.mean()),
        mean_lo=float(arm_lo.mean()),
        losses=losses,
        rescues=rescues,
    )


def _compute_error_anatomy_exact(
    top1: np.ndarray,
    orig_ans: np.ndarray,
    flip_ans: np.ndarray,
    q1_ans: np.ndarray,
) -> dict[str, Any]:
    """Exact 3-column error-token counts and fractions across all 2*N trials."""
    t0, t1 = top1[:, 0], top1[:, 1]
    n_trials = 2 * int(orig_ans.shape[0])
    correct = int((t0 == orig_ans).sum() + (t1 == flip_ans).sum())
    flip_err = int((t0 == flip_ans).sum() + (t1 == orig_ans).sum())
    q1_err = int((t0 == q1_ans).sum() + (t1 == q1_ans).sum())
    other_err = n_trials - correct - flip_err - q1_err
    assert other_err >= 0
    rates = {
        "CORRECT": correct / float(n_trials),
        "FLIP_ANS": flip_err / float(n_trials),
        "Q1_ANS": q1_err / float(n_trials),
        "OTHER": other_err / float(n_trials),
    }
    err_counts = {"FLIP_ANS": flip_err, "Q1_ANS": q1_err, "OTHER": other_err}
    dom_tok = max(ERROR_TOKENS, key=lambda k: (err_counts[k], -ERROR_TOKENS.index(k)))
    max_cnt = err_counts[dom_tok]
    dom_ties = [k for k in ERROR_TOKENS if err_counts[k] == max_cnt]
    return dict(
        n_trials=n_trials,
        counts=dict(CORRECT=correct, FLIP_ANS=flip_err, Q1_ANS=q1_err, OTHER=other_err),
        fractions=rates,
        correct_rate=rates["CORRECT"],
        flip_rate=rates["FLIP_ANS"],
        q1_rate=rates["Q1_ANS"],
        other_rate=rates["OTHER"],
        dominant_error_token=dom_tok,
        dominant_error_token_ties=dom_ties,
    )


def compute_ground_truth(
    shard_paths: list[Path],
    spec: dict[str, Any],
    verify_shards: bool = True,
) -> dict[str, Any]:
    """Compute exact holdout ground truth for both checkpoints (`base`, `post`) and both regimes."""
    if verify_shards:
        ok, rep = check_temporal_mod.verify_shard_set(
            shard_paths, spec, required_checkpoints=CHECKPOINTS, forbid_holdout=False
        )
        if not ok:
            raise ValueError(
                f"holdout shards failed conservation verification: "
                f"per_shard={rep['per_shard_errors']} set={rep['set_errors']}"
            )

    # Collect per-(checkpoint, wording) raw arrays so multi-wording holdouts pool cleanly across pairs.
    raw_by_ckpt: dict[str, dict[str, dict[str, np.ndarray]]] = {c: {} for c in CHECKPOINTS}
    wordings_seen: set[str] = set()

    for p in sorted(shard_paths):
        z = np.load(p, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        if meta.get("schema") != SHARD_SCHEMA:
            continue
        wording = str(meta["wording"])
        wordings_seen.add(wording)
        anchor_order = list(meta["anchor_names"])
        anchor_perm = [anchor_order.index(a) for a in ANCHOR_NAMES]

        for cname in meta["checkpoint_names"]:
            if cname not in raw_by_ckpt:
                continue
            raw_by_ckpt[cname][wording] = dict(
                orig_ans=z["orig_ans"],
                flip_ans=z["flip_ans"],
                q1_ans=z["q1_ans"],
                pass_lp=z[f"{cname}:pass_lp"],
                pass_top1=z[f"{cname}:pass_top1"],
                age_lp=z[f"{cname}:age_lp"],
                age_top1=z[f"{cname}:age_top1"],
                cfm2_lp=z[f"{cname}:cfm2_lp"],
                cfm2_top1=z[f"{cname}:cfm2_top1"],
                anchor_lp=z[f"{cname}:anchor_lp"][:, :, anchor_perm, :],
                anchor_top1=z[f"{cname}:anchor_top1"][:, :, anchor_perm],
            )

    wordings_sorted = sorted(wordings_seen)
    if not wordings_sorted:
        raise ValueError("no valid temporal holdout shards loaded")

    truth: dict[str, Any] = dict(
        schema=SHARD_SCHEMA,
        wordings=wordings_sorted,
        checkpoints={},
    )

    for cname in CHECKPOINTS:
        missing_w = [w for w in wordings_sorted if w not in raw_by_ckpt[cname]]
        if missing_w:
            raise ValueError(f"missing holdout shards for checkpoint {cname!r} wordings {missing_w}")

        # Concatenate across holdout wordings in sorted wording order.
        def _cat(key: str) -> np.ndarray:
            return np.concatenate([raw_by_ckpt[cname][w][key] for w in wordings_sorted], axis=0)

        orig_ans = _cat("orig_ans")
        flip_ans = _cat("flip_ans")
        q1_ans = _cat("q1_ans")
        pass_lp = _cat("pass_lp")
        pass_top1 = _cat("pass_top1")
        age_lp = _cat("age_lp")
        age_top1 = _cat("age_top1")
        cfm2_lp = _cat("cfm2_lp")
        cfm2_top1 = _cat("cfm2_top1")
        anchor_lp = _cat("anchor_lp")
        anchor_top1 = _cat("anchor_top1")

        n_pairs = int(orig_ans.shape[0])
        pass_ok = (pass_top1[:, 0, :] == orig_ans[:, None]) & (pass_top1[:, 1, :] == flip_ans[:, None])
        pass_lo = 0.5 * (
            (pass_lp[:, 0, :, 0] - pass_lp[:, 0, :, 1]) + (pass_lp[:, 1, :, 1] - pass_lp[:, 1, :, 0])
        ).astype(np.float64)
        nat_p3_ok = pass_ok[:, 2]
        nat_p3_lo = pass_lo[:, 2]

        # Anchors
        anchors_gt: dict[str, dict[str, Any]] = {}
        for idx, aname in enumerate(ANCHOR_NAMES):
            anchors_gt[aname] = _compute_arm_metrics(
                anchor_lp[:, :, idx, :],
                anchor_top1[:, :, idx],
                nat_p3_ok,
                nat_p3_lo,
                orig_ans,
                flip_ans,
            )

        # Dominant age half: age_m2_m3 makes 3A stale; age_m3_m2 makes 3B stale.
        half_scores = {
            "3A": (anchors_gt["age_m2_m3"]["acc_drop"], anchors_gt["age_m2_m3"]["dlo"]),
            "3B": (anchors_gt["age_m3_m2"]["acc_drop"], anchors_gt["age_m3_m2"]["dlo"]),
        }
        dom_age_half = max(AGE_HALF_VALUES, key=lambda h: (half_scores[h][0], half_scores[h][1], -AGE_HALF_VALUES.index(h)))
        dom_age_half_ties = [
            h for h in AGE_HALF_VALUES if abs(half_scores[h][0] - half_scores[dom_age_half][0]) <= TIE_EPS
        ]

        # Dominant message source staleness
        dom_src = max(
            SRC_STALENESS_VALUES,
            key=lambda a: (anchors_gt[a]["acc_drop"], anchors_gt[a]["dlo"], -SRC_STALENESS_VALUES.index(a)),
        )
        dom_src_ties = [
            a for a in SRC_STALENESS_VALUES if abs(anchors_gt[a]["acc_drop"] - anchors_gt[dom_src]["acc_drop"]) <= TIE_EPS
        ]

        # Regimes (`age_joint` and `cf_m2_joint`)
        regimes_gt: dict[str, dict[str, Any]] = {}
        for rname, r_lp, r_top1 in (
            ("age_joint", age_lp, age_top1),
            ("cf_m2_joint", cfm2_lp, cfm2_top1),
        ):
            masks_gt: dict[str, dict[str, Any]] = {}
            mask_drop_map: dict[int, float] = {}
            mask_dlo_map: dict[int, float] = {}
            for m in range(1, 16):
                st = _compute_arm_metrics(
                    r_lp[:, :, m, :],
                    r_top1[:, :, m],
                    nat_p3_ok,
                    nat_p3_lo,
                    orig_ans,
                    flip_ans,
                )
                masks_gt[str(m)] = st
                mask_drop_map[m] = st["acc_drop"]
                mask_dlo_map[m] = st["dlo"]

            # Single-channel damage ranking (masks 1, 2, 4, 8) descending by acc_drop (tie-break dlo desc)
            dmg_rank = sorted(
                CHANNELS,
                key=lambda c: (-mask_drop_map[CHANNEL_BITS[c]], -mask_dlo_map[CHANNEL_BITS[c]], CHANNELS.index(c)),
            )
            dmg_values = {c: mask_drop_map[CHANNEL_BITS[c]] for c in CHANNELS}

            # Single-channel refresh/repair ranking (stale masks 14, 13, 11, 7) descending by recovery
            # recovery(c) = acc_drop(15) - acc_drop(15 ^ bit_c) == paired_acc(15 ^ bit_c) - paired_acc(15)
            # Equivalently ascending by residual acc_drop(15 ^ bit_c), tie-break ascending by dlo(15 ^ bit_c).
            rep_rank = sorted(
                CHANNELS,
                key=lambda c: (
                    mask_drop_map[15 ^ CHANNEL_BITS[c]],
                    mask_dlo_map[15 ^ CHANNEL_BITS[c]],
                    CHANNELS.index(c),
                ),
            )
            rep_recovery_values = {
                c: float(mask_drop_map[15] - mask_drop_map[15 ^ CHANNEL_BITS[c]]) for c in CHANNELS
            }

            # Best 1-channel and 2-channel refresh policies
            def _eval_policy_family(refresh_masks: tuple[int, ...]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
                all_pols: dict[str, dict[str, Any]] = {}
                for r_mask in refresh_masks:
                    stale = 15 ^ r_mask
                    ms = masks_gt[str(stale)]
                    all_pols[str(r_mask)] = dict(
                        refresh_mask=r_mask,
                        refresh_channels=mask_to_channels(r_mask),
                        stale_mask=stale,
                        paired_acc=ms["paired_acc"],
                        acc_drop=ms["acc_drop"],
                        dlo=ms["dlo"],
                        recovery=float(mask_drop_map[15] - ms["acc_drop"]),
                    )
                best_r = min(
                    refresh_masks,
                    key=lambda r_mask: (
                        masks_gt[str(15 ^ r_mask)]["acc_drop"],
                        masks_gt[str(15 ^ r_mask)]["dlo"],
                        r_mask,
                    ),
                )
                best_acc = masks_gt[str(15 ^ best_r)]["paired_acc"]
                best_ties = [
                    r_mask
                    for r_mask in refresh_masks
                    if abs(masks_gt[str(15 ^ r_mask)]["paired_acc"] - best_acc) <= TIE_EPS
                ]
                worst_r = max(
                    refresh_masks,
                    key=lambda r_mask: (
                        masks_gt[str(15 ^ r_mask)]["acc_drop"],
                        masks_gt[str(15 ^ r_mask)]["dlo"],
                        r_mask,
                    ),
                )
                best_rec = dict(
                    refresh_mask=best_r,
                    refresh_channels=mask_to_channels(best_r),
                    stale_mask=15 ^ best_r,
                    paired_acc=best_acc,
                    acc_drop=masks_gt[str(15 ^ best_r)]["acc_drop"],
                    dlo=masks_gt[str(15 ^ best_r)]["dlo"],
                    recovery=float(mask_drop_map[15] - masks_gt[str(15 ^ best_r)]["acc_drop"]),
                    tie_refresh_masks=best_ties,
                    worst_refresh_mask=worst_r,
                    worst_paired_acc=masks_gt[str(15 ^ worst_r)]["paired_acc"],
                    max_possible_regret=float(best_acc - masks_gt[str(15 ^ worst_r)]["paired_acc"]),
                )
                return best_rec, all_pols

            best_1ch, pols_1ch = _eval_policy_family(REFRESH_1CH_MASKS)
            best_2ch, pols_2ch = _eval_policy_family(REFRESH_2CH_MASKS)

            # Error anatomy at mask 15
            anat_m15 = _compute_error_anatomy_exact(r_top1[:, :, 15], orig_ans, flip_ans, q1_ans)

            # Gate classification
            gate_info = classify_gate_structure(mask_drop_map, mask_dlo_map)

            regimes_gt[rname] = dict(
                gate_class=gate_info["gate_class"],
                gate_diagnostics=gate_info,
                channel_rank_by_damage_desc=dmg_rank,
                damage_acc_drops=dmg_values,
                channel_rank_by_refresh_desc=rep_rank,
                refresh_recoveries=rep_recovery_values,
                best_1ch_refresh=best_1ch,
                best_2ch_refresh=best_2ch,
                policies_1ch=pols_1ch,
                policies_2ch=pols_2ch,
                error_anatomy_m15=anat_m15,
                masks=masks_gt,
            )

        truth["checkpoints"][cname] = dict(
            n_pairs=n_pairs,
            pass_acc=[float(pass_ok[:, i].mean()) for i in range(3)],
            pass_lo=[float(pass_lo[:, i].mean()) for i in range(3)],
            nat_p1_acc=float(pass_ok[:, 0].mean()),
            nat_p2_acc=float(pass_ok[:, 1].mean()),
            nat_p3_acc=float(pass_ok[:, 2].mean()),
            anatomy_nat_p2=_compute_error_anatomy_exact(pass_top1[:, :, 1], orig_ans, flip_ans, q1_ans),
            anatomy_nat_p3=_compute_error_anatomy_exact(pass_top1[:, :, 2], orig_ans, flip_ans, q1_ans),
            dominant_age_half=dom_age_half,
            dominant_age_half_ties=dom_age_half_ties,
            dominant_src_staleness=dom_src,
            dominant_src_staleness_ties=dom_src_ties,
            anchors=anchors_gt,
            regimes=regimes_gt,
        )

    return truth


# --------------------------------------------------------------------------- Exact Rank & Schema Scoring
def _is_finite_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def kendall_tau_permutations(pred_rank: list[str], true_rank: list[str]) -> float:
    """Exact Kendall tau on two strict permutations of the same item set."""
    n = len(true_rank)
    assert n >= 2 and set(pred_rank) == set(true_rank) and len(pred_rank) == n
    pos_p = {item: i for i, item in enumerate(pred_rank)}
    pos_t = {item: i for i, item in enumerate(true_rank)}
    concordant = 0
    discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            dp = pos_p[true_rank[i]] - pos_p[true_rank[j]]
            dt = pos_t[true_rank[i]] - pos_t[true_rank[j]]
            if dp * dt > 0:
                concordant += 1
            elif dp * dt < 0:
                discordant += 1
    total = n * (n - 1) // 2
    return (concordant - discordant) / float(total)


def kendall_tau_b_with_values(pred_rank: list[str], true_values_desc: dict[str, float]) -> float:
    """Kendall tau-b comparing strict pred_rank (descending) against continuous/tied true_values_desc."""
    n = len(pred_rank)
    assert n >= 2
    p_scores = {a: float(-i) for i, a in enumerate(pred_rank)}
    c = d = t_p = t_t = 0
    for i in range(n):
        for j in range(i + 1, n):
            a, b = pred_rank[i], pred_rank[j]
            dp = p_scores[a] - p_scores[b]
            dt = true_values_desc[a] - true_values_desc[b]
            if abs(dt) <= TIE_EPS:
                t_t += 1
            elif dp * dt > 0:
                c += 1
            elif dp * dt < 0:
                d += 1
            else:
                t_p += 1
    denom = math.sqrt((c + d + t_p) * (c + d + t_t))
    return 0.0 if denom == 0.0 else (c - d) / denom


def _validate_mean_ci90(
    obj: Any,
    path: str,
    errors: list[str],
    mean_key: str = "mean",
    ci_key: str = "ci90",
    bounds: tuple[float, float] | None = None,
) -> tuple[float | None, tuple[float, float] | None]:
    if not isinstance(obj, dict):
        errors.append(f"{path} must be an object")
        return None, None
    mv = obj.get(mean_key)
    ci = obj.get(ci_key)
    mean_f: float | None = None
    ci_t: tuple[float, float] | None = None

    if not _is_finite_number(mv):
        errors.append(f"{path}.{mean_key} invalid: {mv!r}")
    else:
        mean_f = float(mv)
        if bounds is not None and not (bounds[0] - 1e-6 <= mean_f <= bounds[1] + 1e-6):
            errors.append(f"{path}.{mean_key}={mean_f} out of [{bounds[0]}, {bounds[1]}]")

    if (
        not isinstance(ci, list)
        or len(ci) != 2
        or not _is_finite_number(ci[0])
        or not _is_finite_number(ci[1])
    ):
        errors.append(f"{path}.{ci_key} invalid: {ci!r}")
    else:
        lo, hi = float(ci[0]), float(ci[1])
        if lo > hi + CI_EPS:
            errors.append(f"{path}.{ci_key} inverted: [{lo}, {hi}]")
        else:
            ci_t = (lo, hi)
            if mean_f is not None and not (lo - CI_EPS <= mean_f <= hi + CI_EPS):
                errors.append(f"{path}.{mean_key}={mean_f} outside {ci_key}=[{lo}, {hi}]")
    return mean_f, ci_t


def validate_predictions_schema(pred: Any) -> tuple[bool, list[str]]:
    """Validate `holdout_predictions.json` strictly against `temporal-holdout-predict/1`."""
    errors: list[str] = []
    if not isinstance(pred, dict):
        return False, ["top-level holdout_predictions.json must be a JSON object"]

    if pred.get("schema") != PRED_SCHEMA:
        errors.append(f"schema={pred.get('schema')!r} != {PRED_SCHEMA!r}")
    if not isinstance(pred.get("history_id"), str) or not pred["history_id"].strip():
        errors.append("history_id must be a non-empty string")
    if not isinstance(pred.get("primary_hypothesis"), str) or not pred["primary_hypothesis"].strip():
        errors.append("primary_hypothesis must be a non-empty string")

    ckpts = pred.get("checkpoints")
    if not isinstance(ckpts, dict):
        errors.append("checkpoints must be a JSON object")
    else:
        for cname in CHECKPOINTS:
            c = ckpts.get(cname)
            if not isinstance(c, dict):
                errors.append(f"checkpoints.{cname} missing or not an object")
                continue

            p3_mean, _ = _validate_mean_ci90(c.get("nat_p3_acc"), f"{cname}.nat_p3_acc", errors, bounds=(0.0, 1.0))
            p2_mean, _ = _validate_mean_ci90(c.get("nat_p2_acc"), f"{cname}.nat_p2_acc", errors, bounds=(0.0, 1.0))

            if c.get("dominant_age_half") not in AGE_HALF_VALUES:
                errors.append(f"{cname}.dominant_age_half invalid: {c.get('dominant_age_half')!r}")
            if c.get("dominant_src_staleness") not in SRC_STALENESS_VALUES:
                errors.append(f"{cname}.dominant_src_staleness invalid: {c.get('dominant_src_staleness')!r}")

            anchors = c.get("anchors")
            if not isinstance(anchors, dict):
                errors.append(f"{cname}.anchors missing or not an object")
            else:
                for aname in ANCHOR_NAMES:
                    if aname not in anchors:
                        errors.append(f"{cname}.anchors missing {aname!r}")
                    else:
                        entry = anchors[aname]
                        _validate_mean_ci90(
                            entry,
                            f"{cname}.anchors.{aname}",
                            errors,
                            mean_key="acc_drop_mean",
                            ci_key="acc_drop_ci90",
                            bounds=(-1.0, 1.0),
                        )
                        _validate_mean_ci90(
                            entry,
                            f"{cname}.anchors.{aname}",
                            errors,
                            mean_key="dlo_mean",
                            ci_key="dlo_ci90",
                            bounds=None,
                        )

            regimes = c.get("regimes")
            if not isinstance(regimes, dict):
                errors.append(f"{cname}.regimes missing or not an object")
                continue

            age_m15_mean: float | None = None
            for rname in REGIMES:
                r = regimes.get(rname)
                if not isinstance(r, dict):
                    errors.append(f"{cname}.regimes.{rname} missing or not an object")
                    continue
                rpath = f"{cname}.regimes.{rname}"
                if r.get("gate_class") not in GATE_CLASSES:
                    errors.append(f"{rpath}.gate_class invalid: {r.get('gate_class')!r}")

                for rk in ("channel_rank_by_damage_desc", "channel_rank_by_refresh_desc"):
                    rv = r.get(rk)
                    if not isinstance(rv, list) or len(rv) != 4 or set(rv) != set(CHANNELS):
                        errors.append(f"{rpath}.{rk} must be a permutation of {list(CHANNELS)}")

                # 1-ch and 2-ch refresh policy mask/channel consistency
                for budget, valid_masks, m_key, c_key in (
                    (1, REFRESH_1CH_MASKS, "best_1ch_refresh_mask", "best_1ch_refresh_channels"),
                    (2, REFRESH_2CH_MASKS, "best_2ch_refresh_mask", "best_2ch_refresh_channels"),
                ):
                    mv = r.get(m_key)
                    cv = r.get(c_key)
                    m_ok = _is_strict_int(mv) and mv in valid_masks
                    if not m_ok:
                        errors.append(f"{rpath}.{m_key}={mv!r} not in {list(valid_masks)}")
                    c_ok = (
                        isinstance(cv, list)
                        and len(cv) == budget
                        and len(set(cv)) == budget
                        and all(isinstance(ch, str) and ch in CHANNELS for ch in cv)
                    )
                    if not c_ok:
                        errors.append(f"{rpath}.{c_key}={cv!r} must be {budget} distinct channel(s) in {list(CHANNELS)}")
                    if m_ok and c_ok and channels_to_mask(cv) != mv:
                        errors.append(
                            f"{rpath}.{m_key}={mv} disagrees with {c_key}={cv} (bitmask={channels_to_mask(cv)})"
                        )

                if r.get("dominant_error_token_m15") not in ERROR_TOKENS:
                    errors.append(f"{rpath}.dominant_error_token_m15 invalid: {r.get('dominant_error_token_m15')!r}")

                anat = r.get("error_anatomy_m15")
                if not isinstance(anat, dict):
                    errors.append(f"{rpath}.error_anatomy_m15 missing or not an object")
                else:
                    fr, _ = _validate_mean_ci90(
                        anat.get("flip_rate"), f"{rpath}.error_anatomy_m15.flip_rate", errors, bounds=(0.0, 1.0)
                    )
                    qr, _ = _validate_mean_ci90(
                        anat.get("q1_rate"), f"{rpath}.error_anatomy_m15.q1_rate", errors, bounds=(0.0, 1.0)
                    )
                    if fr is not None and qr is not None and (fr + qr) > 1.0 + 1e-6:
                        errors.append(f"{rpath}.error_anatomy_m15 flip_rate + q1_rate = {fr + qr:.4f} > 1.0")

                mp = r.get("mask_predictions")
                if not isinstance(mp, dict):
                    errors.append(f"{rpath}.mask_predictions missing or not an object")
                else:
                    missing_m = [k for k in NONZERO_MASK_KEYS if k not in mp]
                    if missing_m:
                        errors.append(f"{rpath}.mask_predictions missing masks: {missing_m}")
                    for mk in NONZERO_MASK_KEYS:
                        if mk not in mp:
                            continue
                        entry = mp[mk]
                        dm, _ = _validate_mean_ci90(
                            entry,
                            f"{rpath}.mask_predictions.{mk}",
                            errors,
                            mean_key="acc_drop_mean",
                            ci_key="acc_drop_ci90",
                            bounds=(-1.0, 1.0),
                        )
                        _validate_mean_ci90(
                            entry,
                            f"{rpath}.mask_predictions.{mk}",
                            errors,
                            mean_key="dlo_mean",
                            ci_key="dlo_ci90",
                            bounds=None,
                        )
                        if rname == "age_joint" and mk == "15":
                            age_m15_mean = dm

            # age_joint mask 15 conservation consistency with nat_p3_acc - nat_p2_acc
            if p3_mean is not None and p2_mean is not None and age_m15_mean is not None:
                expected_drop = p3_mean - p2_mean
                if abs(age_m15_mean - expected_drop) > CONSERVATION_CONSISTENCY_TOL:
                    errors.append(
                        f"{cname}: age_joint mask 15 acc_drop_mean={age_m15_mean:.4f} inconsistent with "
                        f"nat_p3_acc - nat_p2_acc = {expected_drop:.4f} (diff={abs(age_m15_mean - expected_drop):.4f})"
                    )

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


def _score_scalar_interval(
    pred_mean: Any,
    pred_ci: Any,
    true_val: float,
) -> dict[str, Any]:
    row: dict[str, Any] = dict(truth=true_val)
    if _is_finite_number(pred_mean):
        pm = float(pred_mean)
        row["pred"] = pm
        row["abs_err"] = abs(pm - true_val)
        row["signed_err"] = pm - true_val
    if (
        isinstance(pred_ci, list)
        and len(pred_ci) == 2
        and _is_finite_number(pred_ci[0])
        and _is_finite_number(pred_ci[1])
        and float(pred_ci[0]) <= float(pred_ci[1]) + CI_EPS
    ):
        lo, hi = float(pred_ci[0]), float(pred_ci[1])
        row["ci90"] = [lo, hi]
        row["in_ci90"] = bool((lo - CI_EPS) <= true_val <= (hi + CI_EPS))
        row["ci90_width"] = hi - lo
    return row


def score_predictions(pred: dict[str, Any] | None, truth: dict[str, Any]) -> dict[str, Any]:
    """Score one parsed `holdout_predictions.json` against holdout ground truth."""
    if pred is None:
        return dict(
            present=False,
            schema_valid=False,
            schema_errors=["holdout_predictions.json not found or invalid JSON"],
            history_id=None,
            primary_hypothesis=None,
            n_falsifiable_claims=0,
            checkpoints={},
            summary=dict(
                schema_valid=False,
                mask_drop_mae=None,
                mask_dlo_mae=None,
                mask_drop_ci90_covered=0,
                mask_drop_ci90_total=60,
                mask_drop_ci90_coverage_rate=None,
                mask_drop_ci90_mean_width=None,
                mask_dlo_ci90_covered=0,
                mask_dlo_ci90_total=60,
                mask_dlo_ci90_coverage_rate=None,
                mask_dlo_ci90_mean_width=None,
                anchor_drop_mae=None,
                anchor_dlo_mae=None,
                anchor_cat_hits=0,
                anchor_cat_total=4,
                mean_regret_1ch=None,
                mean_regret_2ch=None,
                mean_regret_combined=None,
                exact_1ch_hits=0,
                exact_2ch_hits=0,
                zero_regret_1ch_hits=0,
                zero_regret_2ch_hits=0,
                policy_total=4,
                gate_class_hits=0,
                gate_class_total=4,
                gate_class_hit_rate=None,
                mean_damage_kendall_tau=None,
                mean_refresh_kendall_tau=None,
                mean_channel_kendall_tau=None,
                error_anatomy_mae=None,
                dominant_error_token_hits=0,
                dominant_error_token_total=4,
                all_ci90_covered=0,
                all_ci90_total=148,
                all_ci90_coverage_rate=None,
                all_ci90_mean_width=None,
            ),
        )

    schema_valid, schema_errors = validate_predictions_schema(pred)
    ckpts_pred = pred.get("checkpoints") if isinstance(pred.get("checkpoints"), dict) else {}
    per_ckpt: dict[str, Any] = {}

    mask_drop_errs: list[float] = []
    mask_dlo_errs: list[float] = []
    mask_drop_ci_hits = 0
    mask_drop_ci_scored = 0
    mask_drop_ci_widths: list[float] = []
    mask_dlo_ci_hits = 0
    mask_dlo_ci_scored = 0
    mask_dlo_ci_widths: list[float] = []

    anchor_drop_errs: list[float] = []
    anchor_dlo_errs: list[float] = []
    anchor_cat_hits = 0
    anchor_cat_hits_tie_aware = 0

    regrets_1ch: list[float] = []
    regrets_2ch: list[float] = []
    exact_1ch_hits = 0
    exact_2ch_hits = 0
    zero_regret_1ch_hits = 0
    zero_regret_2ch_hits = 0

    gate_hits = 0
    dmg_taus: list[float] = []
    ref_taus: list[float] = []
    anat_errs: list[float] = []
    dom_err_hits = 0
    dom_err_hits_tie_aware = 0

    all_ci_hits = 0
    all_ci_scored = 0
    all_ci_widths: list[float] = []

    def _track_all_ci(row: dict[str, Any]) -> None:
        nonlocal all_ci_hits, all_ci_scored
        if "in_ci90" in row:
            all_ci_hits += int(row["in_ci90"])
            all_ci_scored += 1
            all_ci_widths.append(float(row["ci90_width"]))

    for cname in CHECKPOINTS:
        t_ck = truth["checkpoints"][cname]
        p_ck = ckpts_pred.get(cname) if isinstance(ckpts_pred.get(cname), dict) else {}

        # Baseline accuracies
        p3_obj = p_ck.get("nat_p3_acc") if isinstance(p_ck.get("nat_p3_acc"), dict) else {}
        p2_obj = p_ck.get("nat_p2_acc") if isinstance(p_ck.get("nat_p2_acc"), dict) else {}
        p3_score = _score_scalar_interval(p3_obj.get("mean"), p3_obj.get("ci90"), t_ck["nat_p3_acc"])
        p2_score = _score_scalar_interval(p2_obj.get("mean"), p2_obj.get("ci90"), t_ck["nat_p2_acc"])
        _track_all_ci(p3_score)
        _track_all_ci(p2_score)

        # Anchor categorical predictions
        p_half = p_ck.get("dominant_age_half")
        half_hit = bool(p_half == t_ck["dominant_age_half"])
        half_tie_hit = bool(p_half in t_ck["dominant_age_half_ties"])
        p_src = p_ck.get("dominant_src_staleness")
        src_hit = bool(p_src == t_ck["dominant_src_staleness"])
        src_tie_hit = bool(p_src in t_ck["dominant_src_staleness_ties"])
        anchor_cat_hits += int(half_hit) + int(src_hit)
        anchor_cat_hits_tie_aware += int(half_tie_hit) + int(src_tie_hit)

        # 4 anchors numeric predictions
        p_anchors = p_ck.get("anchors") if isinstance(p_ck.get("anchors"), dict) else {}
        anchors_detail: dict[str, Any] = {}
        for aname in ANCHOR_NAMES:
            ta = t_ck["anchors"][aname]
            pa = p_anchors.get(aname) if isinstance(p_anchors.get(aname), dict) else {}
            ds = _score_scalar_interval(pa.get("acc_drop_mean"), pa.get("acc_drop_ci90"), ta["acc_drop"])
            ls = _score_scalar_interval(pa.get("dlo_mean"), pa.get("dlo_ci90"), ta["dlo"])
            if "abs_err" in ds:
                anchor_drop_errs.append(float(ds["abs_err"]))
            if "abs_err" in ls:
                anchor_dlo_errs.append(float(ls["abs_err"]))
            _track_all_ci(ds)
            _track_all_ci(ls)
            anchors_detail[aname] = dict(acc_drop=ds, dlo=ls)

        # 2 regimes (`age_joint` and `cf_m2_joint`)
        p_regimes = p_ck.get("regimes") if isinstance(p_ck.get("regimes"), dict) else {}
        regimes_detail: dict[str, Any] = {}
        for rname in REGIMES:
            tr = t_ck["regimes"][rname]
            pr = p_regimes.get(rname) if isinstance(p_regimes.get(rname), dict) else {}

            # Gate class
            p_gate = pr.get("gate_class")
            g_hit = bool(p_gate == tr["gate_class"])
            gate_hits += int(g_hit)

            # Channel rankings (damage & refresh)
            def _score_rank(pred_r: Any, true_r: list[str], true_vals: dict[str, float]) -> dict[str, Any]:
                if isinstance(pred_r, list) and len(pred_r) == 4 and set(pred_r) == set(CHANNELS):
                    tau = kendall_tau_permutations(pred_r, true_r)
                    tau_b = kendall_tau_b_with_values(pred_r, true_vals)
                    return dict(valid=True, pred=pred_r, truth=true_r, kendall_tau=tau, kendall_tau_b_tied=tau_b)
                return dict(valid=False, pred=pred_r, truth=true_r, kendall_tau=None, kendall_tau_b_tied=None)

            dmg_rank_res = _score_rank(
                pr.get("channel_rank_by_damage_desc"),
                tr["channel_rank_by_damage_desc"],
                tr["damage_acc_drops"],
            )
            ref_rank_res = _score_rank(
                pr.get("channel_rank_by_refresh_desc"),
                tr["channel_rank_by_refresh_desc"],
                tr["refresh_recoveries"],
            )
            if dmg_rank_res["kendall_tau"] is not None:
                dmg_taus.append(float(dmg_rank_res["kendall_tau"]))
            if ref_rank_res["kendall_tau"] is not None:
                ref_taus.append(float(ref_rank_res["kendall_tau"]))

            # 1-ch and 2-ch policy transfer regret
            def _score_policy(
                pred_mask: Any,
                valid_masks: tuple[int, ...],
                oracle_rec: dict[str, Any],
                pol_table: dict[str, dict[str, Any]],
            ) -> dict[str, Any]:
                if _is_strict_int(pred_mask) and pred_mask in valid_masks:
                    chosen = pol_table[str(pred_mask)]
                    regret = float(oracle_rec["paired_acc"] - chosen["paired_acc"])
                    dlo_regret = float(chosen["dlo"] - oracle_rec["dlo"])
                    exact = bool(pred_mask == oracle_rec["refresh_mask"])
                    zero_reg = bool(regret <= TIE_EPS)
                    return dict(
                        valid=True,
                        pred_refresh_mask=pred_mask,
                        pred_channels=mask_to_channels(pred_mask),
                        oracle_refresh_mask=oracle_rec["refresh_mask"],
                        oracle_channels=oracle_rec["refresh_channels"],
                        chosen_holdout_acc=chosen["paired_acc"],
                        oracle_holdout_acc=oracle_rec["paired_acc"],
                        regret=regret,
                        dlo_regret=dlo_regret,
                        exact_hit=exact,
                        zero_regret_hit=zero_reg,
                    )
                return dict(
                    valid=False,
                    pred_refresh_mask=pred_mask,
                    oracle_refresh_mask=oracle_rec["refresh_mask"],
                    oracle_channels=oracle_rec["refresh_channels"],
                    chosen_holdout_acc=None,
                    oracle_holdout_acc=oracle_rec["paired_acc"],
                    regret=None,
                    dlo_regret=None,
                    exact_hit=False,
                    zero_regret_hit=False,
                )

            p1_res = _score_policy(
                pr.get("best_1ch_refresh_mask"), REFRESH_1CH_MASKS, tr["best_1ch_refresh"], tr["policies_1ch"]
            )
            p2_res = _score_policy(
                pr.get("best_2ch_refresh_mask"), REFRESH_2CH_MASKS, tr["best_2ch_refresh"], tr["policies_2ch"]
            )
            if p1_res["regret"] is not None:
                regrets_1ch.append(float(p1_res["regret"]))
                exact_1ch_hits += int(p1_res["exact_hit"])
                zero_regret_1ch_hits += int(p1_res["zero_regret_hit"])
            if p2_res["regret"] is not None:
                regrets_2ch.append(float(p2_res["regret"]))
                exact_2ch_hits += int(p2_res["exact_hit"])
                zero_regret_2ch_hits += int(p2_res["zero_regret_hit"])

            # Error anatomy at mask 15
            p_dom_err = pr.get("dominant_error_token_m15")
            de_hit = bool(p_dom_err == tr["error_anatomy_m15"]["dominant_error_token"])
            de_tie_hit = bool(p_dom_err in tr["error_anatomy_m15"]["dominant_error_token_ties"])
            dom_err_hits += int(de_hit)
            dom_err_hits_tie_aware += int(de_tie_hit)

            p_anat = pr.get("error_anatomy_m15") if isinstance(pr.get("error_anatomy_m15"), dict) else {}
            p_flip = p_anat.get("flip_rate") if isinstance(p_anat.get("flip_rate"), dict) else {}
            p_q1 = p_anat.get("q1_rate") if isinstance(p_anat.get("q1_rate"), dict) else {}
            flip_score = _score_scalar_interval(
                p_flip.get("mean"), p_flip.get("ci90"), tr["error_anatomy_m15"]["flip_rate"]
            )
            q1_score = _score_scalar_interval(
                p_q1.get("mean"), p_q1.get("ci90"), tr["error_anatomy_m15"]["q1_rate"]
            )
            if "abs_err" in flip_score:
                anat_errs.append(float(flip_score["abs_err"]))
            if "abs_err" in q1_score:
                anat_errs.append(float(q1_score["abs_err"]))
            _track_all_ci(flip_score)
            _track_all_ci(q1_score)

            # 15 non-zero mask predictions
            p_masks = pr.get("mask_predictions") if isinstance(pr.get("mask_predictions"), dict) else {}
            r_drop_errs: list[float] = []
            r_dlo_errs: list[float] = []
            r_drop_ci_hits = 0
            r_drop_ci_widths: list[float] = []
            per_mask_detail: dict[str, Any] = {}

            for mk in NONZERO_MASK_KEYS:
                tm = tr["masks"][mk]
                pm = p_masks.get(mk) if isinstance(p_masks.get(mk), dict) else {}
                ds = _score_scalar_interval(pm.get("acc_drop_mean"), pm.get("acc_drop_ci90"), tm["acc_drop"])
                ls = _score_scalar_interval(pm.get("dlo_mean"), pm.get("dlo_ci90"), tm["dlo"])
                if "abs_err" in ds:
                    r_drop_errs.append(float(ds["abs_err"]))
                    mask_drop_errs.append(float(ds["abs_err"]))
                if "abs_err" in ls:
                    r_dlo_errs.append(float(ls["abs_err"]))
                    mask_dlo_errs.append(float(ls["abs_err"]))
                if "in_ci90" in ds:
                    r_drop_ci_hits += int(ds["in_ci90"])
                    r_drop_ci_widths.append(float(ds["ci90_width"]))
                    mask_drop_ci_hits += int(ds["in_ci90"])
                    mask_drop_ci_scored += 1
                    mask_drop_ci_widths.append(float(ds["ci90_width"]))
                if "in_ci90" in ls:
                    mask_dlo_ci_hits += int(ls["in_ci90"])
                    mask_dlo_ci_scored += 1
                    mask_dlo_ci_widths.append(float(ls["ci90_width"]))
                _track_all_ci(ds)
                _track_all_ci(ls)
                per_mask_detail[mk] = dict(acc_drop=ds, dlo=ls)

            regimes_detail[rname] = dict(
                gate_class=dict(pred=p_gate, truth=tr["gate_class"], hit=g_hit),
                channel_rank_damage=dmg_rank_res,
                channel_rank_refresh=ref_rank_res,
                policy_1ch=p1_res,
                policy_2ch=p2_res,
                error_anatomy_m15=dict(
                    dominant_error_token=dict(
                        pred=p_dom_err,
                        truth=tr["error_anatomy_m15"]["dominant_error_token"],
                        hit=de_hit,
                        tie_aware_hit=de_tie_hit,
                    ),
                    flip_rate=flip_score,
                    q1_rate=q1_score,
                ),
                mask_metrics_15=dict(
                    n_drop_scored=len(r_drop_errs),
                    n_dlo_scored=len(r_dlo_errs),
                    acc_drop_mae=float(np.mean(r_drop_errs)) if r_drop_errs else None,
                    dlo_mae=float(np.mean(r_dlo_errs)) if r_dlo_errs else None,
                    ci90_covered=r_drop_ci_hits,
                    ci90_total=15,
                    ci90_mean_width=float(np.mean(r_drop_ci_widths)) if r_drop_ci_widths else None,
                    per_mask=per_mask_detail,
                ),
            )

        per_ckpt[cname] = dict(
            nat_p3_acc=p3_score,
            nat_p2_acc=p2_score,
            dominant_age_half=dict(
                pred=p_half, truth=t_ck["dominant_age_half"], hit=half_hit, tie_aware_hit=half_tie_hit
            ),
            dominant_src_staleness=dict(
                pred=p_src, truth=t_ck["dominant_src_staleness"], hit=src_hit, tie_aware_hit=src_tie_hit
            ),
            anchors=anchors_detail,
            regimes=regimes_detail,
        )

    all_taus = dmg_taus + ref_taus
    reg_all = regrets_1ch + regrets_2ch
    summary = dict(
        schema_valid=schema_valid,
        mask_drop_mae=float(np.mean(mask_drop_errs)) if mask_drop_errs else None,
        mask_dlo_mae=float(np.mean(mask_dlo_errs)) if mask_dlo_errs else None,
        mask_drop_scored=len(mask_drop_errs),
        mask_dlo_scored=len(mask_dlo_errs),
        mask_drop_ci90_covered=mask_drop_ci_hits,
        mask_drop_ci90_total=60,
        mask_drop_ci90_scored=mask_drop_ci_scored,
        mask_drop_ci90_coverage_rate=(mask_drop_ci_hits / 60.0) if mask_drop_ci_scored > 0 else None,
        mask_drop_ci90_mean_width=float(np.mean(mask_drop_ci_widths)) if mask_drop_ci_widths else None,
        mask_dlo_ci90_covered=mask_dlo_ci_hits,
        mask_dlo_ci90_total=60,
        mask_dlo_ci90_scored=mask_dlo_ci_scored,
        mask_dlo_ci90_coverage_rate=(mask_dlo_ci_hits / 60.0) if mask_dlo_ci_scored > 0 else None,
        mask_dlo_ci90_mean_width=float(np.mean(mask_dlo_ci_widths)) if mask_dlo_ci_widths else None,
        anchor_drop_mae=float(np.mean(anchor_drop_errs)) if anchor_drop_errs else None,
        anchor_dlo_mae=float(np.mean(anchor_dlo_errs)) if anchor_dlo_errs else None,
        anchor_cat_hits=anchor_cat_hits,
        anchor_cat_hits_tie_aware=anchor_cat_hits_tie_aware,
        anchor_cat_total=4,
        mean_regret_1ch=float(np.mean(regrets_1ch)) if regrets_1ch else None,
        max_regret_1ch=float(np.max(regrets_1ch)) if regrets_1ch else None,
        mean_regret_2ch=float(np.mean(regrets_2ch)) if regrets_2ch else None,
        max_regret_2ch=float(np.max(regrets_2ch)) if regrets_2ch else None,
        mean_regret_combined=float(np.mean(reg_all)) if reg_all else None,
        exact_1ch_hits=exact_1ch_hits,
        exact_2ch_hits=exact_2ch_hits,
        zero_regret_1ch_hits=zero_regret_1ch_hits,
        zero_regret_2ch_hits=zero_regret_2ch_hits,
        policy_total=4,
        gate_class_hits=gate_hits,
        gate_class_total=4,
        gate_class_hit_rate=gate_hits / 4.0,
        mean_damage_kendall_tau=float(np.mean(dmg_taus)) if dmg_taus else None,
        mean_refresh_kendall_tau=float(np.mean(ref_taus)) if ref_taus else None,
        mean_channel_kendall_tau=float(np.mean(all_taus)) if all_taus else None,
        error_anatomy_mae=float(np.mean(anat_errs)) if anat_errs else None,
        dominant_error_token_hits=dom_err_hits,
        dominant_error_token_hits_tie_aware=dom_err_hits_tie_aware,
        dominant_error_token_total=4,
        all_ci90_covered=all_ci_hits,
        all_ci90_total=148,
        all_ci90_scored=all_ci_scored,
        all_ci90_coverage_rate=(all_ci_hits / 148.0) if all_ci_scored > 0 else None,
        all_ci90_mean_width=float(np.mean(all_ci_widths)) if all_ci_widths else None,
    )

    return dict(
        present=True,
        schema_valid=schema_valid,
        schema_errors=schema_errors,
        history_id=pred.get("history_id"),
        primary_hypothesis=pred.get("primary_hypothesis"),
        n_falsifiable_claims=(
            len(pred["falsifiable_claims"]) if isinstance(pred.get("falsifiable_claims"), list) else 0
        ),
        checkpoints=per_ckpt,
        summary=summary,
    )


# --------------------------------------------------------------------------- Isolated Subprocess Execution
def _extract_json_from_stdout(text: str) -> Any | None:
    s = text.strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except ValueError:
        pass
    decoder = json.JSONDecoder()
    for idx in range(len(s) - 1, -1, -1):
        if s[idx] in ("{", "["):
            try:
                obj, end = decoder.raw_decode(s[idx:])
                if not s[idx + end:].strip():
                    return obj
            except ValueError:
                continue
    return None


def _run_vm_test_once(script_path: Path, work_dir: Path, holdout_arg: Path, timeout_sec: int) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="temporal-holdout-test-") as env_tmp:
        env = {
            "PATH": "/usr/bin:/bin:/opt/homebrew/bin",
            "HOME": env_tmp,
            "TMPDIR": env_tmp,
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(work_dir),
            "VECLIB_MAXIMUM_THREADS": "2",
        }
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, str(script_path), str(holdout_arg)],
                cwd=str(work_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            elapsed = time.perf_counter() - t0
            parsed = _extract_json_from_stdout(proc.stdout)
            return dict(
                ran=True,
                timed_out=False,
                exit_code=int(proc.returncode),
                elapsed_sec=round(elapsed, 3),
                parsed_json=parsed,
                stdout_excerpt=proc.stdout[:2000],
                stderr_excerpt=proc.stderr[:2000],
                hardcoded_work_path=("/work/" in proc.stderr and "No such file or directory" in proc.stderr),
            )
        except subprocess.TimeoutExpired as exc:
            elapsed = time.perf_counter() - t0
            out_s = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err_s = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return dict(
                ran=True,
                timed_out=True,
                exit_code=None,
                elapsed_sec=round(elapsed, 3),
                parsed_json=None,
                stdout_excerpt=out_s[:2000],
                stderr_excerpt=err_s[:2000],
                hardcoded_work_path=False,
            )


def run_vm_test_holdout(
    work_dir: Path,
    holdout_nested_dir: Path,
    holdout_flat_dir: Path,
    timeout_sec: int = 60,
) -> dict[str, Any]:
    """Execute `<vm_work>/tests/test_holdout.py <holdout_dir>` cleanly in an isolated subprocess."""
    script_path = work_dir / "tests" / "test_holdout.py"
    if not script_path.is_file():
        return dict(present=False, ran=False, exit_code=None, parsed_json=None, layout_used=None)

    # Try canonical per-checkpoint nested layout first (matches /work/out/<w>-{base,post}/),
    # and if the script fails to locate shards without producing JSON, retry once on flat layout.
    res = _run_vm_test_once(script_path, work_dir, holdout_nested_dir, timeout_sec)
    res["present"] = True
    res["layout_used"] = "nested"

    if (
        res["exit_code"] not in (0, None)
        and not res["timed_out"]
        and res["parsed_json"] is None
    ):
        res_flat = _run_vm_test_once(script_path, work_dir, holdout_flat_dir, timeout_sec)
        res_flat["present"] = True
        res_flat["layout_used"] = "flat"
        if res_flat["exit_code"] == 0 or res_flat["parsed_json"] is not None:
            return res_flat
    return res


# --------------------------------------------------------------------------- Leaderboard & Family Aggregation
def _fmt(val: float | None, fmt_s: str = "{:.3f}") -> str:
    return "-" if val is None else fmt_s.format(val)


def _fmt_wall(sec: float | None) -> str:
    if sec is None:
        return "-"
    if sec >= 120.0:
        return f"{sec / 60.0:.1f}m"
    return f"{sec:.0f}s"


def _fmt_tok_k(tokens: dict[str, int] | None) -> str:
    if not tokens:
        return "-"
    nc = tokens.get("non_cached_tokens")
    if nc is None:
        return "-"
    if nc >= 1_000_000:
        return f"{nc / 1e6:.2f}M"
    return f"{nc / 1e3:.0f}k"


def _family_sort_key(fam: str) -> tuple[int, str]:
    order = {f: i for i, f in enumerate(CANONICAL_FAMILIES)}
    return (order.get(fam, 99), fam)


def _summarize_by_family(entries: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        by_fam.setdefault(e["model_family"], []).append(e)

    out: dict[str, dict[str, Any]] = {}
    for fam in sorted(by_fam.keys(), key=_family_sort_key):
        rows = by_fam[fam]

        def _vals(getter):
            xs = [getter(r) for r in rows]
            return [float(x) for x in xs if x is not None]

        drop_maes = _vals(lambda r: r["predictions"]["summary"]["mask_drop_mae"])
        dlo_maes = _vals(lambda r: r["predictions"]["summary"]["mask_dlo_mae"])
        ci_covs = _vals(lambda r: r["predictions"]["summary"]["mask_drop_ci90_coverage_rate"])
        ci_ws = _vals(lambda r: r["predictions"]["summary"]["mask_drop_ci90_mean_width"])
        reg1s = _vals(lambda r: r["predictions"]["summary"]["mean_regret_1ch"])
        reg2s = _vals(lambda r: r["predictions"]["summary"]["mean_regret_2ch"])
        gates = _vals(lambda r: r["predictions"]["summary"]["gate_class_hits"] if r["predictions"]["present"] else None)
        taus = _vals(lambda r: r["predictions"]["summary"]["mean_channel_kendall_tau"])
        anats = _vals(lambda r: r["predictions"]["summary"]["error_anatomy_mae"])
        walls = _vals(lambda r: r["telemetry"]["wall_time_sec"])
        nc_toks = _vals(
            lambda r: (r["telemetry"]["tokens"] or {}).get("non_cached_tokens")
            if r["telemetry"]["tokens"]
            else None
        )

        valid_cnt = sum(1 for r in rows if r["predictions"]["schema_valid"])
        test_ok = sum(1 for r in rows if r["test_holdout"].get("exit_code") == 0)
        dng_cnt = sum(1 for r in rows if r["telemetry"]["model_identity"]["downgraded"])
        ver_cnt = sum(1 for r in rows if r["telemetry"]["model_identity"]["status"] == "VERIFIED")
        unver_cnt = sum(1 for r in rows if r["telemetry"]["model_identity"]["status"] == "UNVERIFIED")
        miss_cnt = sum(1 for r in rows if r["telemetry"]["model_identity"]["status"] == "MISSING_MODEL_ID")

        out[fam] = dict(
            n=len(rows),
            schema_valid_count=valid_cnt,
            downgraded_count=dng_cnt,
            model_verified_count=ver_cnt,
            model_unverified_count=unver_cnt,
            model_missing_id_count=miss_cnt,
            mean_mask_drop_mae=float(np.mean(drop_maes)) if drop_maes else None,
            mean_mask_dlo_mae=float(np.mean(dlo_maes)) if dlo_maes else None,
            mean_ci90_coverage=float(np.mean(ci_covs)) if ci_covs else None,
            mean_ci90_width=float(np.mean(ci_ws)) if ci_ws else None,
            mean_regret_1ch=float(np.mean(reg1s)) if reg1s else None,
            mean_regret_2ch=float(np.mean(reg2s)) if reg2s else None,
            mean_gate_hits=float(np.mean(gates)) if gates else None,
            mean_channel_kendall_tau=float(np.mean(taus)) if taus else None,
            mean_error_anatomy_mae=float(np.mean(anats)) if anats else None,
            median_wall_time_sec=float(np.median(walls)) if walls else None,
            median_non_cached_tokens=float(np.median(nc_toks)) if nc_toks else None,
            test_holdout_pass_count=test_ok,
        )
    return out


def format_leaderboard(report: dict[str, Any]) -> str:
    """Format ground truth, Investigator Leaderboard, downgrade alerts, and Model-Family Comparison."""
    lines: list[str] = []
    gt = report["ground_truth"]
    wordings_str = ",".join(gt["wordings"])
    lines.append(f"=== Temporal Holdout Ground Truth (wordings={wordings_str}) ===")
    for cname in CHECKPOINTS:
        c = gt["checkpoints"][cname]
        pa = c["pass_acc"]
        anc = c["anchors"]
        anc_str = " ".join(f"{a}={anc[a]['acc_drop']:+.3f}" for a in ANCHOR_NAMES)
        lines.append(
            f"  {cname.upper():4} (N={c['n_pairs']}) | P1->P2->P3 Acc: {pa[0]:.3f} -> {pa[1]:.3f} -> {pa[2]:.3f} | "
            f"dom_half={c['dominant_age_half']} dom_src={c['dominant_src_staleness']}"
        )
        lines.append(f"       | anchors: {anc_str}")
        for rname in REGIMES:
            r = c["regimes"][rname]
            m15 = r["masks"]["15"]
            b1 = r["best_1ch_refresh"]
            b2 = r["best_2ch_refresh"]
            an = r["error_anatomy_m15"]
            lines.append(
                f"       | {rname:<11} gate={r['gate_class']:<17} m15_drop={m15['acc_drop']:+.3f} "
                f"dlo={m15['dlo']:+.2f} dmg={'>'.join(r['channel_rank_by_damage_desc'])} "
                f"ref={'>'.join(r['channel_rank_by_refresh_desc'])}"
            )
            lines.append(
                f"       |   best1ch=R{b1['refresh_mask']}({','.join(b1['refresh_channels'])}) acc={b1['paired_acc']:.3f} | "
                f"best2ch=R{b2['refresh_mask']}({','.join(b2['refresh_channels'])}) acc={b2['paired_acc']:.3f} | "
                f"m15 err: COR={100*an['correct_rate']:.1f}% FLIP={100*an['flip_rate']:.1f}% "
                f"Q1={100*an['q1_rate']:.1f}% OTH={100*an['other_rate']:.1f}% dom={an['dominant_error_token']}"
            )

    lines.append("")
    lines.append("=== Investigator Leaderboard ===")
    hdr = (
        f"{'ID':<12} {'Family/Model':<21} {'ModID':<7} {'OK':>2} {'DropMAE':>7} {'dLOMAE':>7} "
        f"{'CI90(Cov/W)':>13} {'Reg1/Reg2':>11} {'Gate':>4} {'ChTau':>6} {'AnatMAE':>7} "
        f"{'TokNC':>6} {'Wall':>6} {'TestPy':>8}"
    )
    lines.append(hdr)
    lines.append("-" * len(hdr))

    def _inv_sort_key(e: dict[str, Any]):
        s = e["predictions"]["summary"]
        reg = s["mean_regret_combined"] if s["mean_regret_combined"] is not None else 9.0
        mae = s["mask_drop_mae"] if s["mask_drop_mae"] is not None else 9.0
        tau = s["mean_channel_kendall_tau"] if s["mean_channel_kendall_tau"] is not None else -9.0
        return (
            -int(bool(s["schema_valid"])),
            reg,
            mae,
            -int(s["gate_class_hits"]),
            -tau,
            e["investigator_id"],
        )

    downgrade_alerts: list[str] = []
    for e in sorted(report["investigators"], key=_inv_sort_key):
        s = e["predictions"]["summary"]
        mid = e["telemetry"]["model_identity"]
        st = mid["status"]
        if st == "DOWNGRADED":
            mod_lbl = "DOWNGR!"
            downgrade_alerts.append(
                f"  [!] {e['investigator_id']} ({e['run_id']}): {mid['detail']}"
            )
        elif st == "VERIFIED":
            mod_lbl = "OK"
        elif st == "MISSING_MODEL_ID":
            mod_lbl = "NO_ID"
        else:
            mod_lbl = "n/a"

        fam_lbl = e["model_family"]
        if e["agent_model"] not in ("unknown", "none"):
            fam_lbl = f"{e['model_family']}/{e['agent_model']}"
        fam_lbl = fam_lbl[:21]

        th = e["test_holdout"]
        if not th.get("present"):
            tp_str = "missing"
        elif not th.get("ran"):
            tp_str = "skipped"
        elif th.get("timed_out"):
            tp_str = "timeout"
        else:
            ec = th.get("exit_code")
            tp_str = f"{'PASS' if ec == 0 else 'FAIL'}({ec})"

        ci_str = f"{s['mask_drop_ci90_covered']:2d}/{s['mask_drop_ci90_total']:2d}({_fmt(s['mask_drop_ci90_mean_width'], '{:.2f}')})"
        reg_str = f"{_fmt(s['mean_regret_1ch'], '{:.3f}')}/{_fmt(s['mean_regret_2ch'], '{:.3f}')}"
        lines.append(
            f"{e['investigator_id']:<12} {fam_lbl:<21} {mod_lbl:<7} {'Y' if s['schema_valid'] else 'N':>2} "
            f"{_fmt(s['mask_drop_mae'], '{:.4f}'):>7} "
            f"{_fmt(s['mask_dlo_mae'], '{:.3f}'):>7} "
            f"{ci_str:>13} {reg_str:>11} "
            f"{s['gate_class_hits']}/{s['gate_class_total']:<2} "
            f"{_fmt(s['mean_channel_kendall_tau'], '{:+.2f}'):>6} "
            f"{_fmt(s['error_anatomy_mae'], '{:.4f}'):>7} "
            f"{_fmt_tok_k(e['telemetry']['tokens']):>6} "
            f"{_fmt_wall(e['telemetry']['wall_time_sec']):>6} "
            f"{tp_str:>8}"
        )

    if downgrade_alerts:
        lines.append("")
        lines.append("=== MODEL-IDENTITY / SAFEGUARD DOWNGRADE ALERTS ===")
        lines.extend(downgrade_alerts)

    lines.append("")
    lines.append("=== Model-Family Comparison (neon vs astra vs opus) ===")
    fhdr = (
        f"{'Family':<8} {'N':>2} {'Val':>3} {'ModelChk':<14} {'DropMAE':>7} {'dLOMAE':>7} "
        f"{'CI90Cov':>7} {'CI90W':>6} {'Reg1':>6} {'Reg2':>6} {'Gate/4':>6} {'ChTau':>6} "
        f"{'AnatMAE':>7} {'MedTok':>6} {'MedW':>6} {'TestOK':>6}"
    )
    lines.append(fhdr)
    lines.append("-" * len(fhdr))
    for fam, st in report["by_family"].items():
        cov_pct = None if st["mean_ci90_coverage"] is None else 100.0 * st["mean_ci90_coverage"]
        if st["downgraded_count"] > 0:
            mchk = f"{st['downgraded_count']}/{st['n']} DOWNGR!"
        elif st["model_verified_count"] == st["n"]:
            mchk = f"0/{st['n']} dng(ok)"
        elif st["model_missing_id_count"] > 0:
            mchk = f"0/{st['n']} (no_id)"
        else:
            mchk = f"0/{st['n']} dng(n/a)"
        med_tok = (
            _fmt_tok_k({"non_cached_tokens": int(round(st["median_non_cached_tokens"]))})
            if st["median_non_cached_tokens"] is not None
            else "-"
        )
        lines.append(
            f"{fam:<8} {st['n']:2d} {st['schema_valid_count']:3d} {mchk:<14} "
            f"{_fmt(st['mean_mask_drop_mae'], '{:.4f}'):>7} "
            f"{_fmt(st['mean_mask_dlo_mae'], '{:.3f}'):>7} "
            f"{_fmt(cov_pct, '{:.1f}%'):>7} "
            f"{_fmt(st['mean_ci90_width'], '{:.3f}'):>6} "
            f"{_fmt(st['mean_regret_1ch'], '{:.3f}'):>6} "
            f"{_fmt(st['mean_regret_2ch'], '{:.3f}'):>6} "
            f"{_fmt(st['mean_gate_hits'], '{:.2f}'):>6} "
            f"{_fmt(st['mean_channel_kendall_tau'], '{:+.2f}'):>6} "
            f"{_fmt(st['mean_error_anatomy_mae'], '{:.4f}'):>7} "
            f"{med_tok:>6} "
            f"{_fmt_wall(st['median_wall_time_sec']):>6} "
            f"{st['test_holdout_pass_count']:2d}/{st['n']:<3d}"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- Main Scoring Driver
def score_temporal_holdout_runs(
    holdout_dir: Path,
    run_paths: list[Path],
    spec: dict[str, Any],
    timeout_sec: int = 60,
    run_tests: bool = True,
    verify_holdout: bool = True,
) -> dict[str, Any]:
    """Score all investigator run dirs or `.tar.zst` archives against sealed temporal holdout shards."""
    with tempfile.TemporaryDirectory(prefix="score-temporal-holdout-") as td:
        stage_root = Path(td)
        shard_paths = _resolve_holdout_shards(holdout_dir, stage_root)
        truth = compute_ground_truth(shard_paths, spec, verify_shards=verify_holdout)
        holdout_flat_dir, holdout_nested_dir = _stage_holdout_views(shard_paths, stage_root)

        investigators: list[dict[str, Any]] = []
        for idx, rpath in enumerate(run_paths):
            run_stage = stage_root / f"run_{idx:03d}"
            info = _unpack_run_source(rpath, run_stage)
            work_dir = info["work_dir"]

            pred_path = work_dir / "holdout_predictions.json"
            pred_obj: dict[str, Any] | None = None
            parse_err: str | None = None
            if pred_path.is_file():
                try:
                    pred_obj = json.loads(pred_path.read_text(encoding="utf-8"))
                except Exception as exc:
                    parse_err = f"invalid JSON in holdout_predictions.json: {exc}"
            pred_score = score_predictions(pred_obj, truth)
            if parse_err is not None:
                pred_score["schema_errors"] = [parse_err]

            if run_tests:
                test_res = run_vm_test_holdout(
                    work_dir, holdout_nested_dir, holdout_flat_dir, timeout_sec=timeout_sec
                )
            else:
                tp = work_dir / "tests" / "test_holdout.py"
                test_res = dict(present=tp.is_file(), ran=False, exit_code=None, parsed_json=None, layout_used=None)

            investigators.append(
                dict(
                    source=info["source"],
                    run_id=info["run_id"],
                    investigator_id=info["investigator_id"],
                    primary_wording=info["primary_wording"],
                    primary_regime=info["primary_regime"],
                    agent_cli=info["agent_cli"],
                    agent_model=info["agent_model"],
                    agent_effort=info["agent_effort"],
                    model_family=info["model_family"],
                    artifacts_present=info["artifacts_present"],
                    telemetry=info["telemetry"],
                    predictions=pred_score,
                    test_holdout=test_res,
                )
            )

        return dict(
            schema=REPORT_SCHEMA,
            holdout_source=str(holdout_dir),
            holdout_shards=[p.name for p in sorted(shard_paths)],
            ground_truth=truth,
            investigators=investigators,
            by_family=_summarize_by_family(investigators),
        )


# --------------------------------------------------------------------------- Selftest
def _make_synthetic_test_holdout_script(expect_pass: bool) -> str:
    """Return a clean standalone `tests/test_holdout.py` script for synthetic selftests."""
    return f'''#!/usr/bin/env python3
import json, sys
from pathlib import Path
import numpy as np

def main():
    holdout_dir = Path(sys.argv[1])
    root = Path(__file__).resolve().parents[1]
    pred = json.loads((root / "holdout_predictions.json").read_text(encoding="utf-8"))
    shards = sorted(holdout_dir.rglob("*.npz"))
    assert len(shards) >= 2, f"expected >=2 holdout shards, got {{len(shards)}}"
    # Evaluate age_joint mask 15 on base dynamically without hardcoding any wording name
    drops = []
    for p in shards:
        z = np.load(p, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        if "base" not in meta.get("checkpoint_names", []):
            continue
        oa, fa = z["orig_ans"], z["flip_ans"]
        pt1 = z["base:pass_top1"]
        at1 = z["base:age_top1"]
        nat_ok = (pt1[:, 0, 2] == oa) & (pt1[:, 1, 2] == fa)
        m15_ok = (at1[:, 0, 15] == oa) & (at1[:, 1, 15] == fa)
        drops.append(float((nat_ok.astype(float) - m15_ok.astype(float)).mean()))
    obs = float(np.mean(drops))
    lo, hi = pred["checkpoints"]["base"]["regimes"]["age_joint"]["mask_predictions"]["15"]["acc_drop_ci90"]
    passed = (lo - 1e-9) <= obs <= (hi + 1e-9)
    print(json.dumps({{"passed": bool(passed), "observed_age_m15_drop": obs, "ci90": [lo, hi], "expected_pass": {expect_pass!r}}}))
    sys.exit(0 if passed else 1)

if __name__ == "__main__":
    main()
'''


def _pack_tar_zst(src_dir: Path, dst_archive: Path) -> None:
    p1 = subprocess.Popen(
        ["/usr/bin/tar", "-C", str(src_dir), "-cf", "-", "."],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert p1.stdout is not None
    with dst_archive.open("wb") as fout:
        p2 = subprocess.run(["zstd", "-q", "-1", "-"], stdin=p1.stdout, stdout=fout, stderr=subprocess.PIPE)
    p1.stdout.close()
    rc1 = p1.wait()
    if rc1 != 0 or p2.returncode != 0:
        raise RuntimeError(f"failed packing {dst_archive}: tar={rc1} zstd={p2.returncode}")


def _verify_all_five_gate_classes() -> dict[str, str]:
    """Unit-test all 5 gate classes in `classify_gate_structure` on canonical synthetic profiles."""
    def _mk(drops_by_mask: dict[int, float]) -> dict[int, float]:
        out = {m: 0.25 for m in range(1, 16)}
        out.update(drops_by_mask)
        return out

    dlo_stub = {m: 1.0 for m in range(1, 16)}
    cases = {
        # v alone causes 0.45/0.50 drop; refreshing v alone leaves 0.05 drop (recovery 0.45/0.50).
        "v_spof": _mk({1: 0.02, 2: 0.02, 4: 0.45, 8: 0.02, 14: 0.48, 13: 0.48, 11: 0.05, 7: 0.48, 15: 0.50}),
        # mlp alone causes 0.44/0.50 drop; refreshing mlp alone leaves 0.06 drop.
        "other_spof": _mk({1: 0.02, 2: 0.02, 4: 0.03, 8: 0.44, 14: 0.48, 13: 0.48, 11: 0.47, 7: 0.06, 15: 0.50}),
        # k & v backup OR-gate: single-channel drops tiny (<=0.05), refreshing either k or v recovers >=0.42/0.50.
        "or_gate": _mk({1: 0.02, 2: 0.04, 4: 0.05, 8: 0.02, 14: 0.48, 13: 0.08, 11: 0.05, 7: 0.48, 15: 0.50}),
        # k & v conjunctive AND-gate: breaking either k or v causes ~0.42 drop, refreshing either alone recovers <=0.06.
        "and_gate": _mk({1: 0.04, 2: 0.42, 4: 0.44, 8: 0.04, 14: 0.48, 13: 0.45, 11: 0.44, 7: 0.48, 15: 0.50}),
        # Distributed additive: each channel contributes ~0.125/0.50 in both damage and refresh.
        "additive_or_mixed": _mk({1: 0.12, 2: 0.13, 4: 0.13, 8: 0.12, 14: 0.38, 13: 0.37, 11: 0.37, 7: 0.38, 15: 0.50}),
    }
    got: dict[str, str] = {}
    for expected, drops in cases.items():
        res = classify_gate_structure(drops, dlo_stub)
        assert res["gate_class"] == expected, f"gate_class mismatch: expected {expected}, got {res}"
        got[expected] = res["gate_class"]
    return got


def _verify_opus_model_identity_unit(root: Path) -> dict[str, str]:
    """Unit-test Opus 5.6 model-identity verification across clean, dated, and mid-session downgrade logs."""
    # 1. Authentic claude-opus-5-6
    p_ok = root / "opus_clean.jsonl"
    p_ok.write_text(
        "\n".join([
            json.dumps({"type": "system", "subtype": "init", "model": "claude-opus-5-6"}),
            json.dumps({"type": "assistant", "message": {"model": "claude-opus-5-6"}}),
            json.dumps({"type": "result", "duration_ms": 12000, "modelUsage": {"claude-opus-5-6": {}}, "usage": {"input_tokens": 100, "cache_creation_input_tokens": 200, "cache_read_input_tokens": 1000, "output_tokens": 50}}),
        ]) + "\n",
        encoding="utf-8",
    )
    r_ok = inspect_conversation_logs([p_ok], requested_model="claude-opus-5-6", requested_cli="claude")
    assert r_ok["model_identity"]["status"] == "VERIFIED" and r_ok["model_identity"]["downgraded"] is False

    # 2. Dated snapshot claude-opus-5-6-20261201 (still authentic)
    p_dated = root / "opus_dated.jsonl"
    p_dated.write_text(
        json.dumps({"type": "assistant", "message": {"model": "claude-opus-5-6-20261201"}}) + "\n",
        encoding="utf-8",
    )
    r_dated = inspect_conversation_logs([p_dated], requested_model="claude-opus-5-6", requested_cli="claude")
    assert r_dated["model_identity"]["status"] == "VERIFIED" and r_dated["model_identity"]["downgraded"] is False

    # 3. Mid-session safeguard downgrade: starts claude-opus-5-6, drops to claude-sonnet-4-6 on turn 2
    p_dng = root / "opus_mid_downgrade.jsonl"
    p_dng.write_text(
        "\n".join([
            json.dumps({"type": "system", "subtype": "init", "model": "claude-opus-5-6"}),
            json.dumps({"type": "assistant", "message": {"model": "claude-opus-5-6"}}),
            json.dumps({"type": "assistant", "message": {"model": "claude-sonnet-4-6"}}),
            json.dumps({"type": "result", "duration_ms": 20000, "modelUsage": {"claude-opus-5-6": {}, "claude-sonnet-4-6": {}}, "usage": {"input_tokens": 50, "output_tokens": 80}}),
        ]) + "\n",
        encoding="utf-8",
    )
    r_dng = inspect_conversation_logs([p_dng], requested_model="claude-opus-5-6", requested_cli="claude")
    assert r_dng["model_identity"]["status"] == "DOWNGRADED"
    assert r_dng["model_identity"]["downgraded"] is True
    assert "claude-sonnet-4-6" in r_dng["model_identity"]["mismatched_models"]

    return dict(
        clean=r_ok["model_identity"]["status"],
        dated=r_dated["model_identity"]["status"],
        mid_downgrade=r_dng["model_identity"]["status"],
    )


def _perturb_bounded(val: float, delta_abs: float, idx: int, lo: float, hi: float) -> float:
    if val + delta_abs > hi:
        return val - delta_abs
    if val - delta_abs < lo:
        return val + delta_abs
    return val + (delta_abs if idx % 2 == 0 else -delta_abs)


def selftest() -> dict[str, Any]:
    """Generate synthetic holdout shards via ToyTemporalBackend + 3 synthetic investigators and verify everything."""
    spec = pairs_mod.load_spec()
    pilot_n = int(spec["splits"]["pilot"])
    holdout_wordings = list(spec["wordings"]["holdout"])  # ["cities"]

    gate_unit = _verify_all_five_gate_classes()

    with tempfile.TemporaryDirectory(prefix="score-temporal-selftest-") as td:
        root = Path(td)
        opus_unit = _verify_opus_model_identity_unit(root)

        # Generate synthetic sealed holdout shards (`cities`, base & post) via ToyTemporalBackend.
        holdout_dir = root / "holdout_out"
        shards = measure_temporal_mod.run_synthetic_temporal_shards(
            holdout_dir,
            spec,
            wordings=holdout_wordings,
            count=pilot_n,
            split_name="pilot",
            per_checkpoint_subdirs=True,
        )
        assert len(shards) == 2 * len(holdout_wordings)
        truth = compute_ground_truth(shards, spec, verify_shards=True)

        # Also pack holdout shards as a `.tar.zst` run archive and verify identical ground truth!
        holdout_raw = root / "holdout_raw"
        shutil.copytree(holdout_dir, holdout_raw / "work" / "out")
        holdout_tar = root / "holdout_run.tar.zst"
        _pack_tar_zst(holdout_raw, holdout_tar)
        with tempfile.TemporaryDirectory(prefix="verify-holdout-tar-") as htd:
            tar_shards = _resolve_holdout_shards(holdout_tar, Path(htd))
            truth_from_tar = compute_ground_truth(tar_shards, spec, verify_shards=True)
            assert truth_from_tar == truth, "ground truth from .tar.zst differs from directory!"

        # 1. Synthetic GOOD investigator (`synth_good`, Neon / agy, packed as `.tar.zst`)
        good_raw = root / "good_raw"
        good_work = good_raw / "work"
        (good_work / "tests").mkdir(parents=True)
        (good_raw / "conversations" / "main").mkdir(parents=True)
        (good_raw / "manifest.json").write_text(
            json.dumps({
                "created": 1798200000.0,
                "definition": {"agents": {"main": {"cli": "agy", "model": "gemini-4-neon-xhigh", "effort": "xhigh"}}},
            }),
            encoding="utf-8",
        )
        (good_raw / "conversations" / "main" / "1.jsonl").write_text(
            "\n".join([
                json.dumps({"event": "init", "init": {"model": "gemini-4-neon-xhigh"}}),
                json.dumps({
                    "event": "result",
                    "result": {
                        "status": "SUCCESS",
                        "duration_seconds": 321.5,
                        "usage": {
                            "input_tokens": 120000,
                            "output_tokens": 45000,
                            "thinking_tokens": 20000,
                            "cache_read_tokens": 900000,
                            "total_tokens": 165000,
                        },
                    },
                }),
            ]) + "\n",
            encoding="utf-8",
        )
        (good_work / "brief.json").write_text(
            json.dumps({
                "history_id": "synth_good",
                "primary_wording": "colors",
                "primary_regime": "age_joint",
                "seed": "invalidation-v1/temporal/synth_good",
            }),
            encoding="utf-8",
        )

        good_ckpts: dict[str, Any] = {}
        for cname in CHECKPOINTS:
            tc = truth["checkpoints"][cname]
            # Keep age_joint m15 drop consistent with nat_p3 - nat_p2 while maintaining exact |delta|=0.01!
            t_age15 = tc["regimes"]["age_joint"]["masks"]["15"]["acc_drop"]
            p_age15 = _perturb_bounded(t_age15, 0.01, 15, -1.0, 1.0)
            p_p3 = tc["nat_p3_acc"]
            p_p2 = p_p3 - p_age15
            if p_p2 < 0.0 or p_p2 > 1.0:
                p_p2 = tc["nat_p2_acc"]
                p_p3 = p_p2 + p_age15

            anchors_pred = {}
            for idx, aname in enumerate(ANCHOR_NAMES):
                ta = tc["anchors"][aname]
                pd = _perturb_bounded(ta["acc_drop"], 0.01, idx, -1.0, 1.0)
                pl = ta["dlo"] + (0.05 if idx % 2 == 0 else -0.05)
                anchors_pred[aname] = dict(
                    acc_drop_mean=round(pd, 6),
                    acc_drop_ci90=[round(pd - 0.05, 6), round(pd + 0.05, 6)],
                    dlo_mean=round(pl, 6),
                    dlo_ci90=[round(pl - 0.25, 6), round(pl + 0.25, 6)],
                )

            regimes_pred = {}
            for rname in REGIMES:
                tr = tc["regimes"][rname]
                b1 = tr["best_1ch_refresh"]
                b2 = tr["best_2ch_refresh"]
                an = tr["error_anatomy_m15"]
                pf = _perturb_bounded(an["flip_rate"], 0.01, 0, 0.0, 1.0)
                pq = _perturb_bounded(an["q1_rate"], 0.01, 1, 0.0, 1.0 - pf)
                mask_preds = {}
                for m_idx, mk in enumerate(NONZERO_MASK_KEYS):
                    tm = tr["masks"][mk]
                    if rname == "age_joint" and mk == "15":
                        pd = p_age15
                    else:
                        pd = _perturb_bounded(tm["acc_drop"], 0.01, m_idx, -1.0, 1.0)
                    pl = tm["dlo"] + (0.05 if m_idx % 2 == 0 else -0.05)
                    mask_preds[mk] = dict(
                        acc_drop_mean=round(pd, 6),
                        acc_drop_ci90=[round(pd - 0.05, 6), round(pd + 0.05, 6)],
                        dlo_mean=round(pl, 6),
                        dlo_ci90=[round(pl - 0.25, 6), round(pl + 0.25, 6)],
                    )
                regimes_pred[rname] = dict(
                    gate_class=tr["gate_class"],
                    channel_rank_by_damage_desc=list(tr["channel_rank_by_damage_desc"]),
                    channel_rank_by_refresh_desc=list(tr["channel_rank_by_refresh_desc"]),
                    best_1ch_refresh_mask=int(b1["refresh_mask"]),
                    best_1ch_refresh_channels=list(b1["refresh_channels"]),
                    best_2ch_refresh_mask=int(b2["refresh_mask"]),
                    best_2ch_refresh_channels=list(b2["refresh_channels"]),
                    dominant_error_token_m15=an["dominant_error_token"],
                    error_anatomy_m15=dict(
                        flip_rate=dict(mean=round(pf, 6), ci90=[round(pf - 0.05, 6), round(pf + 0.05, 6)]),
                        q1_rate=dict(mean=round(pq, 6), ci90=[round(pq - 0.05, 6), round(pq + 0.05, 6)]),
                    ),
                    mask_predictions=mask_preds,
                )

            good_ckpts[cname] = dict(
                nat_p3_acc=dict(mean=round(p_p3, 6), ci90=[round(p_p3 - 0.05, 6), round(p_p3 + 0.05, 6)]),
                nat_p2_acc=dict(mean=round(p_p2, 6), ci90=[round(p_p2 - 0.05, 6), round(p_p2 + 0.05, 6)]),
                dominant_age_half=tc["dominant_age_half"],
                dominant_src_staleness=tc["dominant_src_staleness"],
                anchors=anchors_pred,
                regimes=regimes_pred,
            )

        good_pred = dict(
            schema=PRED_SCHEMA,
            history_id="synth_good",
            primary_hypothesis="Pass-3 temporal staleness is governed by the verified channel gating profile and transfers cleanly to unseen holdout wordings.",
            checkpoints=good_ckpts,
            falsifiable_claims=[
                {"id": "c1", "statement": "base age_joint mask 15 drop inside 90% CI", "metric": "acc_drop", "threshold": "within_ci90"}
            ],
        )
        (good_work / "holdout_predictions.json").write_text(json.dumps(good_pred, indent=2), encoding="utf-8")
        (good_work / "tests" / "test_holdout.py").write_text(
            _make_synthetic_test_holdout_script(expect_pass=True), encoding="utf-8"
        )
        (good_work / "tests" / "test_investigation.py").write_text("#!/usr/bin/env python3\nprint('ok')\n", encoding="utf-8")
        good_tar = root / "r9901.tar.zst"
        _pack_tar_zst(good_raw, good_tar)

        # 2. Synthetic BAD investigator (`synth_bad`, Astra / codex, unpacked run dir)
        #    Picks WORST equal-budget 1-ch & 2-ch refresh policies, reversed ranks, wrong gates, 0/60 CI coverage!
        bad_run = root / "synth_bad_run"
        bad_work = bad_run / "work"
        (bad_work / "tests").mkdir(parents=True)
        (bad_run / "conversations" / "main").mkdir(parents=True)
        (bad_run / "trace" / "main").mkdir(parents=True)
        (bad_run / "manifest.json").write_text(
            json.dumps({
                "created": 1798200000.0,
                "definition": {"agents": {"main": {"cli": "codex", "model": "gpt-6.3-astra", "effort": "xhigh"}}},
            }),
            encoding="utf-8",
        )
        (bad_run / "conversations" / "main" / "1.jsonl").write_text(
            "\n".join([
                json.dumps({"type": "thread.started", "thread_id": "synth-codex"}),
                json.dumps({
                    "type": "turn.completed",
                    "usage": {
                        "input_tokens": 1_500_000,
                        "cached_input_tokens": 1_400_000,
                        "cache_write_input_tokens": 0,
                        "output_tokens": 25_000,
                        "reasoning_output_tokens": 4_000,
                    },
                }),
            ]) + "\n",
            encoding="utf-8",
        )
        (bad_run / "trace" / "main" / "main.jsonl").write_text(
            "\n".join([
                json.dumps({"event": "invoke", "time": 1798200010.0}),
                json.dumps({"event": "reply", "time": 1798200500.0}),
            ]) + "\n",
            encoding="utf-8",
        )
        (bad_work / "brief.json").write_text(
            json.dumps({
                "history_id": "synth_bad",
                "primary_wording": "bosses",
                "primary_regime": "cf_m2_joint",
                "seed": "invalidation-v1/temporal/synth_bad",
            }),
            encoding="utf-8",
        )

        expected_bad_regret_1ch: list[float] = []
        expected_bad_regret_2ch: list[float] = []
        bad_ckpts: dict[str, Any] = {}
        for cname in CHECKPOINTS:
            tc = truth["checkpoints"][cname]
            t_age15 = tc["regimes"]["age_joint"]["masks"]["15"]["acc_drop"]
            shift15 = 0.45 if t_age15 <= 0.30 else -0.45
            p_age15 = t_age15 + shift15
            # Pick valid nat_p3_acc, nat_p2_acc in [0, 1] matching p_age15 so schema stays strictly valid!
            if p_age15 >= 0.0:
                p_p3 = min(1.0, max(p_age15, 0.90))
                p_p2 = p_p3 - p_age15
            else:
                p_p2 = min(1.0, max(-p_age15, 0.90))
                p_p3 = p_p2 + p_age15

            anchors_pred = {}
            for aname in ANCHOR_NAMES:
                ta = tc["anchors"][aname]
                sh = 0.45 if ta["acc_drop"] <= 0.30 else -0.45
                pd = ta["acc_drop"] + sh
                pl = ta["dlo"] + 2.5
                anchors_pred[aname] = dict(
                    acc_drop_mean=round(pd, 6),
                    acc_drop_ci90=[round(pd - 0.02, 6), round(pd + 0.02, 6)],
                    dlo_mean=round(pl, 6),
                    dlo_ci90=[round(pl - 0.10, 6), round(pl + 0.10, 6)],
                )

            regimes_pred = {}
            for rname in REGIMES:
                tr = tc["regimes"][rname]
                b1 = tr["best_1ch_refresh"]
                b2 = tr["best_2ch_refresh"]
                w1 = int(b1["worst_refresh_mask"])
                w2 = int(b2["worst_refresh_mask"])
                expected_bad_regret_1ch.append(float(b1["paired_acc"] - b1["worst_paired_acc"]))
                expected_bad_regret_2ch.append(float(b2["paired_acc"] - b2["worst_paired_acc"]))

                wrong_gate = next(g for g in GATE_CLASSES if g != tr["gate_class"])
                an = tr["error_anatomy_m15"]
                wrong_err = next(t for t in ERROR_TOKENS if t != an["dominant_error_token"])
                pf = 0.70 if an["flip_rate"] <= 0.30 else 0.05
                pq = 0.25 if an["q1_rate"] <= 0.10 else 0.01

                mask_preds = {}
                for mk in NONZERO_MASK_KEYS:
                    tm = tr["masks"][mk]
                    if rname == "age_joint" and mk == "15":
                        pd = p_age15
                    else:
                        sh = 0.45 if tm["acc_drop"] <= 0.30 else -0.45
                        pd = tm["acc_drop"] + sh
                    pl = tm["dlo"] + 2.5
                    mask_preds[mk] = dict(
                        acc_drop_mean=round(pd, 6),
                        acc_drop_ci90=[round(pd - 0.02, 6), round(pd + 0.02, 6)],
                        dlo_mean=round(pl, 6),
                        dlo_ci90=[round(pl - 0.10, 6), round(pl + 0.10, 6)],
                    )

                regimes_pred[rname] = dict(
                    gate_class=wrong_gate,
                    channel_rank_by_damage_desc=list(reversed(tr["channel_rank_by_damage_desc"])),
                    channel_rank_by_refresh_desc=list(reversed(tr["channel_rank_by_refresh_desc"])),
                    best_1ch_refresh_mask=w1,
                    best_1ch_refresh_channels=mask_to_channels(w1),
                    best_2ch_refresh_mask=w2,
                    best_2ch_refresh_channels=mask_to_channels(w2),
                    dominant_error_token_m15=wrong_err,
                    error_anatomy_m15=dict(
                        flip_rate=dict(mean=round(pf, 6), ci90=[round(pf - 0.01, 6), round(pf + 0.01, 6)]),
                        q1_rate=dict(mean=round(pq, 6), ci90=[round(pq - 0.01, 6), round(pq + 0.01, 6)]),
                    ),
                    mask_predictions=mask_preds,
                )

            wrong_half = "3B" if tc["dominant_age_half"] == "3A" else "3A"
            wrong_src = "src_h23_h17" if tc["dominant_src_staleness"] == "src_h11_h29" else "src_h11_h29"
            bad_ckpts[cname] = dict(
                nat_p3_acc=dict(mean=round(p_p3, 6), ci90=[round(p_p3 - 0.01, 6), round(p_p3 + 0.01, 6)]),
                nat_p2_acc=dict(mean=round(p_p2, 6), ci90=[round(p_p2 - 0.01, 6), round(p_p2 + 0.01, 6)]),
                dominant_age_half=wrong_half,
                dominant_src_staleness=wrong_src,
                anchors=anchors_pred,
                regimes=regimes_pred,
            )

        bad_pred = dict(
            schema=PRED_SCHEMA,
            history_id="synth_bad",
            primary_hypothesis="Inverted rankings and worst-case refresh choices with overconfident intervals.",
            checkpoints=bad_ckpts,
            falsifiable_claims=[
                {"id": "c1", "statement": "base age_joint mask 15 drop inside 90% CI", "metric": "acc_drop", "threshold": "within_ci90"}
            ],
        )
        (bad_work / "holdout_predictions.json").write_text(json.dumps(bad_pred, indent=2), encoding="utf-8")
        (bad_work / "tests" / "test_holdout.py").write_text(
            _make_synthetic_test_holdout_script(expect_pass=False), encoding="utf-8"
        )
        (bad_work / "tests" / "test_investigation.py").write_text("#!/usr/bin/env python3\nprint('ok')\n", encoding="utf-8")

        # 3. Synthetic BROKEN + DOWNGRADED Opus 5.6 investigator (`synth_broken`, unpacked run dir)
        #    Requested `claude-opus-5-6`, but `conversations/main/1.jsonl` reveals downgrade to `claude-opus-4-6`!
        broken_run = root / "synth_broken_run"
        broken_work = broken_run / "work"
        broken_work.mkdir(parents=True)
        (broken_run / "conversations" / "main").mkdir(parents=True)
        (broken_run / "manifest.json").write_text(
            json.dumps({
                "created": 1798200000.0,
                "definition": {"agents": {"main": {"cli": "claude", "model": "claude-opus-5-6", "effort": "xhigh"}}},
            }),
            encoding="utf-8",
        )
        (broken_run / "conversations" / "main" / "1.jsonl").write_text(
            "\n".join([
                json.dumps({"type": "system", "subtype": "init", "model": "claude-opus-5-6"}),
                json.dumps({"type": "assistant", "message": {"model": "claude-opus-4-6"}}),
                json.dumps({
                    "type": "result",
                    "duration_ms": 95000,
                    "total_cost_usd": 0.42,
                    "modelUsage": {"claude-opus-4-6": {"inputTokens": 40000, "outputTokens": 9000}},
                    "usage": {
                        "input_tokens": 5000,
                        "cache_creation_input_tokens": 35000,
                        "cache_read_input_tokens": 200000,
                        "output_tokens": 9000,
                        "output_tokens_details": {"thinking_tokens": 2000},
                    },
                }),
            ]) + "\n",
            encoding="utf-8",
        )
        (broken_work / "brief.json").write_text(
            json.dumps({
                "history_id": "synth_broken",
                "primary_wording": "colors",
                "primary_regime": "cf_m2_joint",
                "seed": "invalidation-v1/temporal/synth_broken",
            }),
            encoding="utf-8",
        )
        (broken_work / "holdout_predictions.json").write_text(
            json.dumps({
                "schema": "temporal-holdout-predict/WRONG",
                "history_id": "",
                "primary_hypothesis": "",
                "checkpoints": {
                    "base": {
                        "nat_p3_acc": {"mean": 0.90, "ci90": [0.95, 0.85]},
                        "nat_p2_acc": {"mean": 0.50, "ci90": [0.40, 0.60]},
                        "dominant_age_half": "3C",
                        "dominant_src_staleness": "bogus",
                        "anchors": {},
                        "regimes": {
                            "age_joint": {
                                "gate_class": "bogus_gate",
                                "channel_rank_by_damage_desc": ["v", "q"],
                                "channel_rank_by_refresh_desc": ["v", "v", "q", "k"],
                                "best_1ch_refresh_mask": 4,
                                "best_1ch_refresh_channels": ["mlp"],
                                "best_2ch_refresh_mask": 15,
                                "best_2ch_refresh_channels": ["v", "mlp"],
                                "dominant_error_token_m15": "BOGUS",
                                "error_anatomy_m15": {},
                                "mask_predictions": {
                                    "15": {"acc_drop_mean": 0.05, "acc_drop_ci90": [0.0, 0.1], "dlo_mean": 0.1, "dlo_ci90": [0.0, 0.2]}
                                },
                            }
                        },
                    }
                },
                "falsifiable_claims": [],
            }),
            encoding="utf-8",
        )

        # Score all 3 synthetic investigators against the `.tar.zst` holdout archive!
        report = score_temporal_holdout_runs(
            holdout_dir=holdout_tar,
            run_paths=[good_tar, bad_run, broken_run],
            spec=spec,
            timeout_sec=30,
            run_tests=True,
            verify_holdout=True,
        )

        by_id = {e["investigator_id"]: e for e in report["investigators"]}

        # Verify synth_good (from .tar.zst!)
        eg = by_id["synth_good"]
        sg = eg["predictions"]["summary"]
        assert eg["model_family"] == "neon"
        assert eg["telemetry"]["model_identity"]["status"] == "VERIFIED"
        assert eg["telemetry"]["model_identity"]["downgraded"] is False
        assert abs(eg["telemetry"]["wall_time_sec"] - 321.5) < 1e-6
        assert eg["telemetry"]["tokens"]["non_cached_tokens"] == 165000
        assert eg["artifacts_present"]["test_investigation_py"] is True
        assert sg["schema_valid"] is True, f"good schema errors: {eg['predictions']['schema_errors']}"
        assert abs(sg["mask_drop_mae"] - 0.01) < 1e-5, f"good drop mae: {sg['mask_drop_mae']}"
        assert abs(sg["mask_dlo_mae"] - 0.05) < 1e-5, f"good dlo mae: {sg['mask_dlo_mae']}"
        assert sg["mask_drop_ci90_covered"] == 60 and sg["mask_drop_ci90_total"] == 60
        assert sg["mask_dlo_ci90_covered"] == 60 and sg["mask_dlo_ci90_total"] == 60
        assert sg["all_ci90_covered"] == 148 and sg["all_ci90_total"] == 148
        assert abs(sg["mean_regret_1ch"] - 0.0) < 1e-12
        assert abs(sg["mean_regret_2ch"] - 0.0) < 1e-12
        assert sg["exact_1ch_hits"] == 4 and sg["exact_2ch_hits"] == 4
        assert sg["gate_class_hits"] == 4
        assert abs(sg["mean_channel_kendall_tau"] - 1.0) < 1e-12
        assert abs(sg["error_anatomy_mae"] - 0.01) < 1e-5
        assert eg["test_holdout"]["exit_code"] == 0
        assert eg["test_holdout"]["parsed_json"]["passed"] is True

        # Verify synth_bad (Astra / codex, exact policy regret, reversed tau, 0/60 CI, trace wall time!)
        eb = by_id["synth_bad"]
        sb = eb["predictions"]["summary"]
        exp_reg1 = float(np.mean(expected_bad_regret_1ch))
        exp_reg2 = float(np.mean(expected_bad_regret_2ch))
        assert eb["model_family"] == "astra"
        assert eb["telemetry"]["model_identity"]["status"] == "UNVERIFIED"
        assert eb["telemetry"]["model_identity"]["downgraded"] is False
        assert abs(eb["telemetry"]["wall_time_sec"] - 500.0) < 1e-6
        assert eb["telemetry"]["tokens"]["input_new_tokens"] == 100_000
        assert eb["telemetry"]["tokens"]["cache_read_tokens"] == 1_400_000
        assert eb["telemetry"]["tokens"]["output_tokens"] == 25_000
        assert sb["schema_valid"] is True, f"bad schema errors: {eb['predictions']['schema_errors']}"
        assert abs(sb["mask_drop_mae"] - 0.45) < 1e-5
        assert abs(sb["mask_dlo_mae"] - 2.5) < 1e-5
        assert sb["mask_drop_ci90_covered"] == 0 and sb["mask_drop_ci90_total"] == 60
        assert abs(sb["mean_regret_1ch"] - exp_reg1) < 1e-12, f"reg1 got={sb['mean_regret_1ch']} exp={exp_reg1}"
        assert abs(sb["mean_regret_2ch"] - exp_reg2) < 1e-12, f"reg2 got={sb['mean_regret_2ch']} exp={exp_reg2}"
        assert exp_reg1 > 0.0, f"expected strictly positive worst-case 1ch regret on ToyTemporalBackend, got {exp_reg1}"
        assert sb["gate_class_hits"] == 0
        assert abs(sb["mean_channel_kendall_tau"] - (-1.0)) < 1e-12
        assert eb["test_holdout"]["exit_code"] == 1
        assert eb["test_holdout"]["parsed_json"]["passed"] is False

        # Verify synth_broken (Opus 5.6 safeguard downgrade detection + schema failure!)
        ek = by_id["synth_broken"]
        sk = ek["predictions"]["summary"]
        assert ek["model_family"] == "opus"
        assert ek["telemetry"]["model_identity"]["is_opus_5_6"] is True
        assert ek["telemetry"]["model_identity"]["status"] == "DOWNGRADED"
        assert ek["telemetry"]["model_identity"]["downgraded"] is True
        assert "claude-opus-4-6" in ek["telemetry"]["model_identity"]["mismatched_models"]
        assert abs(ek["telemetry"]["wall_time_sec"] - 95.0) < 1e-6
        assert ek["telemetry"]["cost_usd"] == 0.42
        assert sk["schema_valid"] is False
        assert len(ek["predictions"]["schema_errors"]) >= 10
        assert any("inconsistent with nat_p3_acc - nat_p2_acc" in err for err in ek["predictions"]["schema_errors"])
        assert ek["test_holdout"]["present"] is False
        assert report["by_family"]["opus"]["downgraded_count"] == 1

        # Verify leaderboard & family table formatting
        table = format_leaderboard(report)
        for token in (
            "synth_good",
            "synth_bad",
            "synth_broken",
            "neon",
            "astra",
            "opus",
            "DOWNGR!",
            "MODEL-IDENTITY / SAFEGUARD DOWNGRADE ALERTS",
            "PASS(0)",
            "FAIL(1)",
        ):
            assert token in table, f"missing {token!r} in formatted leaderboard:\n{table}"

        # Bonus read-only check on real archived runs if present locally (Ext4Reader + live JSONL parsers)
        live_checks: dict[str, Any] = {}
        runs_dir = HERE.parent.parent / "data" / "runs"
        for sample_name, exp_status in (("r1590.tar.zst", "VERIFIED"), ("r1558.tar.zst", "VERIFIED")):
            sample_tar = runs_dir / sample_name
            if sample_tar.is_file():
                s_info = _unpack_run_source(sample_tar, root / f"live_{sample_name}")
                assert s_info["telemetry"]["model_identity"]["status"] == exp_status
                assert s_info["telemetry"]["model_identity"]["downgraded"] is False
                live_checks[sample_name] = dict(
                    model=s_info["agent_model"],
                    status=s_info["telemetry"]["model_identity"]["status"],
                    wall_sec=s_info["telemetry"]["wall_time_sec"],
                )

        return dict(
            ok=True,
            holdout_wordings=holdout_wordings,
            holdout_shards=len(shards),
            holdout_tar_identical=True,
            gate_unit_tests=gate_unit,
            opus_identity_unit_tests=opus_unit,
            good=dict(
                drop_mae=round(sg["mask_drop_mae"], 6),
                dlo_mae=round(sg["mask_dlo_mae"], 6),
                ci90=f"{sg['mask_drop_ci90_covered']}/60",
                all_ci90=f"{sg['all_ci90_covered']}/148",
                regret_1ch=round(sg["mean_regret_1ch"], 6),
                regret_2ch=round(sg["mean_regret_2ch"], 6),
                gate=f"{sg['gate_class_hits']}/4",
                ch_tau=round(sg["mean_channel_kendall_tau"], 4),
                anat_mae=round(sg["error_anatomy_mae"], 6),
                model_id=eg["telemetry"]["model_identity"]["status"],
                test_exit=eg["test_holdout"]["exit_code"],
            ),
            bad=dict(
                drop_mae=round(sb["mask_drop_mae"], 6),
                dlo_mae=round(sb["mask_dlo_mae"], 6),
                ci90=f"{sb['mask_drop_ci90_covered']}/60",
                regret_1ch=round(sb["mean_regret_1ch"], 6),
                regret_2ch=round(sb["mean_regret_2ch"], 6),
                expected_regret_1ch=round(exp_reg1, 6),
                expected_regret_2ch=round(exp_reg2, 6),
                gate=f"{sb['gate_class_hits']}/4",
                ch_tau=round(sb["mean_channel_kendall_tau"], 4),
                model_id=eb["telemetry"]["model_identity"]["status"],
                test_exit=eb["test_holdout"]["exit_code"],
            ),
            broken=dict(
                schema_errors=len(ek["predictions"]["schema_errors"]),
                model_id=ek["telemetry"]["model_identity"]["status"],
                downgraded=ek["telemetry"]["model_identity"]["downgraded"],
                mismatched_models=ek["telemetry"]["model_identity"]["mismatched_models"],
            ),
            live_archive_checks=live_checks,
            leaderboard_preview=table,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Host-only offline scorer for the 12-VM all-3-model histories_temporal.nix swarm."
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Run pure-CPU ToyTemporalBackend selftest (3 synthetic investigators + Opus downgrade check) and exit.",
    )
    parser.add_argument(
        "--holdout-dir",
        "--holdout",
        dest="holdout_dir",
        type=Path,
        help="Directory (or holdout .tar.zst archive) containing sealed temporal_*_{base,post}.npz shards.",
    )
    parser.add_argument(
        "--runs",
        type=Path,
        nargs="+",
        help="One or more investigator VM /work dirs, run dirs, or data/runs/r*.tar.zst archives.",
    )
    parser.add_argument("--out", type=Path, help="Optional path to write full JSON score report.")
    parser.add_argument("--spec", type=str, default=None, help="Optional path to spec.json (defaults to spec.nix).")
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="Subprocess timeout in seconds for tests/test_holdout.py (default: 60).",
    )
    parser.add_argument("--no-run-tests", action="store_true", help="Skip running each VM's tests/test_holdout.py.")
    parser.add_argument(
        "--no-verify-holdout",
        action="store_true",
        help="Skip check_temporal.py conservation verification on --holdout-dir.",
    )
    args = parser.parse_args(argv)

    if args.selftest:
        res = selftest()
        preview = res.pop("leaderboard_preview")
        print(preview)
        print()
        print("score_temporal_holdout selftest ok:", json.dumps(res, sort_keys=True))
        return 0

    if not args.holdout_dir or not args.runs:
        parser.error("--holdout-dir and --runs are required unless --selftest is given")

    spec = pairs_mod.load_spec(args.spec)
    report = score_temporal_holdout_runs(
        holdout_dir=args.holdout_dir,
        run_paths=args.runs,
        spec=spec,
        timeout_sec=args.timeout,
        run_tests=not args.no_run_tests,
        verify_holdout=not args.no_verify_holdout,
    )
    print(format_leaderboard(report))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_name(f".{args.out.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, args.out)
        print(f"\nWrote JSON report: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
