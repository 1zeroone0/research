#!/usr/bin/env python3
"""Host-only blind-prediction scorer & verification harness for invalidation follow-up probe.

Scores investigator VMs' `/work/predictions.json` against ground-truth 34-arm probe `.npz` shards
(`probe_{colors,bosses}_{base,post}.npz`) and runs each VM's `/work/tests/test_predictions.py`
in a clean isolated subprocess (60 s timeout).

Supports unpacked `/work` directories, unpacked run directories (containing `work/` or `work.img`),
and direct `data/runs/r*.tar.zst` archives (extracting sparse `work.img` via RAII `TemporaryDirectory`
and reading ext4 files directly in pure Python — read-only, zero host mounts, zero GPU/minis touches).

Usage:
  score_blind.py --selftest
  score_blind.py --probe-dir <dir_or_tar_zst> --runs <run_dir_or_tar_zst>... [--out report.json]
                 [--spec SPEC.json] [--timeout 60] [--no-run-tests] [--no-verify-probe]
"""
from __future__ import annotations

import argparse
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
    if _repo_py.is_file() and os.environ.get("_SCORE_BLIND_REEXEC") != "1":
        os.environ["_SCORE_BLIND_REEXEC"] = "1"
        os.execv(str(_repo_py), [str(_repo_py), *sys.argv])
    raise

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pairs as pairs_mod  # noqa: E402
import probe as probe_mod  # noqa: E402

PRED_SCHEMA = "blind-predict/1"
REPORT_SCHEMA = "blind-predict-score/1"
CHECKPOINTS: tuple[str, ...] = ("base", "post")
CHANNELS: tuple[str, ...] = ("q", "k", "v", "mlp")
MECHANISM_CLASSES: tuple[str, ...] = (
    "pre_loop_reread",
    "cross_half_or_gate",
    "iteration_age_non_counterfactual",
    "h35_bottleneck",
    "hybrid",
)
PATHWAY_RANK_ARMS: tuple[str, ...] = (
    "age_m2_m2",
    "age_m2_m3",
    "age_m3_m2",
    "cf_m3_joint_all",
    "cf_pre_all_fresh_m3",
    "cf_pre_fact_fresh_m3",
    "h35_111",
)
KEY_ARMS_15: tuple[str, ...] = (
    "age_m2_m2",
    "age_m2_m3",
    "age_m3_m2",
    "src_h11_h29",
    "src_h23_h17",
    "cf_m3_joint_all",
    "cf_m2_joint_all",
    "cf_pre_all_fresh_m3",
    "cf_pre_fact_fresh_m3",
    "cf_pre_nonfact_fresh_m3",
    "h35_100",
    "h35_010",
    "h35_001",
    "h35_111",
    "h35_111_stale_3b",
)
MSG_SOURCE_ARMS: tuple[str, ...] = ("src_h11_h29", "src_h23_h17")
H35_SITE_ARMS: tuple[str, ...] = ("h35_100", "h35_010", "h35_001")
CI_EPS = 1e-12
TIE_EPS = 1e-12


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
        magic, = struct.unpack_from("<H", sb, 56)
        if magic != self.EXT4_SUPER_MAGIC:
            self.fp.close()
            raise ValueError(f"{image_path}: bad ext4 magic {hex(magic)}")
        rev_level, = struct.unpack_from("<I", sb, 76)
        inode_size_raw, = struct.unpack_from("<H", sb, 88)
        self.inode_size = 128 if rev_level == 0 else inode_size_raw
        self.feature_incompat, = struct.unpack_from("<I", sb, 96)
        desc_size_raw, = struct.unpack_from("<H", sb, 254)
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
        it_lo, = struct.unpack_from("<I", bg, 8)
        it_hi = struct.unpack_from("<I", bg, 40)[0] if (self.is_64bit and self.desc_size >= 64) else 0
        inode_table_block = it_lo | (it_hi << 32)
        raw = self._read_at(inode_table_block * self.block_size + idx * self.inode_size, min(self.inode_size, 128))
        mode, = struct.unpack_from("<H", raw, 0)
        size_lo, = struct.unpack_from("<I", raw, 4)
        flags, = struct.unpack_from("<I", raw, 32)
        i_block = raw[40:100]
        size_hi, = struct.unpack_from("<I", raw, 108)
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
        """Extract regular files and directories from root inode into dest_dir. Returns extracted byte count."""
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
    if cli and cli not in ("none", "unknown"):
        return cli.lower()
    return "unknown"


def _unpack_run_source(source: Path, stage_root: Path) -> dict[str, Any]:
    """Resolve a run directory or `.tar.zst` archive into a local work_dir + metadata (inside stage_root)."""
    run_id = source.name
    for suf in (".tar.zst", ".tar.gz", ".tgz", ".tar"):
        if run_id.endswith(suf):
            run_id = run_id[:-len(suf)]
            break

    manifest: dict[str, Any] | None = None
    work_dir: Path

    if source.is_dir():
        if (source / "manifest.json").is_file():
            try:
                manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
            except Exception:
                manifest = None
        if (source / "predictions.json").is_file() or (source / "brief.json").is_file():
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
        has_work_img = any(m.lstrip("./") == "work.img" for m in members)
        manifest_member = next((m for m in members if m.lstrip("./") == "manifest.json"), None)
        if has_work_img:
            img_member = next(m for m in members if m.lstrip("./") == "work.img")
            sel = [img_member] + ([manifest_member] if manifest_member else [])
            img_stage = stage_root / "raw"
            _tar_extract_selected(source, img_stage, sel)
            if manifest_member:
                mp = img_stage / "manifest.json"
                if mp.is_file():
                    try:
                        manifest = json.loads(mp.read_text(encoding="utf-8"))
                    except Exception:
                        manifest = None
            work_dir = stage_root / "work"
            with Ext4Reader(img_stage / "work.img") as ext4:
                ext4.extract_all(work_dir)
            # Release sparse image immediately after extracting regular files.
            (img_stage / "work.img").unlink(missing_ok=True)
        else:
            raw_stage = stage_root / "raw"
            _tar_extract_selected(source, raw_stage, None)
            if (raw_stage / "manifest.json").is_file():
                try:
                    manifest = json.loads((raw_stage / "manifest.json").read_text(encoding="utf-8"))
                except Exception:
                    manifest = None
            if (raw_stage / "work").is_dir():
                work_dir = raw_stage / "work"
            else:
                work_dir = raw_stage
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

    model_family = _derive_model_family(agent_cli, agent_model, investigator_id)
    return dict(
        source=str(source),
        run_id=run_id,
        investigator_id=investigator_id,
        agent_cli=agent_cli or "unknown",
        agent_model=agent_model or "unknown",
        agent_effort=agent_effort or "unknown",
        model_family=model_family,
        work_dir=work_dir,
        brief=brief,
    )


# --------------------------------------------------------------------------- Ground Truth from Probe Shards
def _resolve_probe_shards(probe_path: Path, stage_root: Path) -> list[Path]:
    """Collect probe .npz shards from a directory (nested or flat) or a probe run .tar.zst archive."""
    if probe_path.is_file() and _is_archive_path(probe_path):
        info = _unpack_run_source(probe_path, stage_root / "probe_run")
        wdir = info["work_dir"]
        search_root = (wdir / "out") if (wdir / "out").is_dir() else wdir
        shards = probe_mod.collect_shard_paths([search_root])
    elif probe_path.is_dir():
        shards = probe_mod.collect_shard_paths([probe_path])
    else:
        raise FileNotFoundError(f"probe path not found: {probe_path}")
    # Filter to invalidation-probe/1 shards (ignore e.g. pilot shards if a whole work dir was passed).
    probe_shards: list[Path] = []
    for p in shards:
        try:
            z = np.load(p, allow_pickle=False)
            if "meta" not in z:
                continue
            meta = json.loads(str(z["meta"]))
            if meta.get("schema") == probe_mod.SCHEMA:
                probe_shards.append(p)
        except Exception:
            continue
    if not probe_shards:
        raise ValueError(f"no {probe_mod.SCHEMA!r} .npz shards found under {probe_path}")
    return probe_shards


def _stage_probe_views(shard_paths: list[Path], stage_root: Path) -> tuple[Path, Path]:
    """Create canonical flat (`probe_{w}_{c}.npz`) and nested (`{c}/probe_{w}_{c}.npz`) read-only views."""
    flat_dir = stage_root / "probe_flat"
    nested_dir = stage_root / "probe_nested"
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
            fname = f"probe_{wording}_{cname}.npz"
            dst_flat = flat_dir / fname
            if not dst_flat.exists():
                os.symlink(src, dst_flat)
            (nested_dir / cname).mkdir(parents=True, exist_ok=True)
            dst_nested = nested_dir / cname / fname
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


def compute_ground_truth(
    shard_paths: list[Path],
    spec: dict[str, Any],
    verify_shards: bool = True,
) -> dict[str, Any]:
    """Compute exact ground truth across colors+bosses for base and post from verified probe shards."""
    if verify_shards:
        ok, rep = probe_mod.verify_probe_set(shard_paths, spec, n_boot=100)
        if not ok:
            raise ValueError(
                f"probe shards failed conservation verification: "
                f"per_shard={rep['per_shard_errors']} set={rep['set_errors']}"
            )

    want_wordings = tuple(spec["wordings"]["dev"])
    # Gather per-(ckpt, wording) exact arm stats directly from raw arrays.
    per_ckpt_wording: dict[str, dict[str, dict[str, Any]]] = {c: {} for c in CHECKPOINTS}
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
        assert arm_names == list(probe_mod.ARM_NAMES), f"unexpected arm_names in {p}"

        for cname in meta["checkpoint_names"]:
            if cname not in per_ckpt_wording:
                continue
            pass_lp = z[f"{cname}:pass_lp"]
            pass_top1 = z[f"{cname}:pass_top1"]
            arm_lp = z[f"{cname}:arm_lp"]
            arm_top1 = z[f"{cname}:arm_top1"]

            pass_ok = (pass_top1[:, 0, :] == orig_ans[:, None]) & (pass_top1[:, 1, :] == flip_ans[:, None])
            pass_lo = 0.5 * (
                (pass_lp[:, 0, :, 0] - pass_lp[:, 0, :, 1]) + (pass_lp[:, 1, :, 1] - pass_lp[:, 1, :, 0])
            ).astype(np.float64)
            nat_ok = pass_ok[:, 2]
            nat_lo = pass_lo[:, 2]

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
                arms_w[aname] = dict(
                    n=n,
                    paired_acc=float(a_ok.mean()),
                    acc_drop=float(drop_vec.mean()),
                    dlo=float(dlo_vec.mean()),
                    mean_lo=float(a_lo.mean()),
                    losses=losses,
                    rescues=rescues,
                )

            per_ckpt_wording[cname][wording] = dict(
                n=n,
                pass_acc=[float(pass_ok[:, i].mean()) for i in range(3)],
                pass_lo=[float(pass_lo[:, i].mean()) for i in range(3)],
                arms=arms_w,
            )

    truth: dict[str, Any] = dict(wordings=list(want_wordings), checkpoints={})
    for cname in CHECKPOINTS:
        present_w = sorted(per_ckpt_wording[cname].keys())
        missing_w = [w for w in want_wordings if w not in per_ckpt_wording[cname]]
        if missing_w:
            raise ValueError(f"missing probe shards for checkpoint {cname!r} wordings {missing_w} (present={present_w})")

        arms_agg: dict[str, dict[str, Any]] = {}
        for aname in probe_mod.ARM_NAMES:
            ws = [per_ckpt_wording[cname][w]["arms"][aname] for w in want_wordings]
            total_n = sum(x["n"] for x in ws)
            total_losses = sum(x["losses"] for x in ws)
            total_rescues = sum(x["rescues"] for x in ws)
            acc_drop_mean = float(np.mean([x["acc_drop"] for x in ws]))
            dlo_mean = float(np.mean([x["dlo"] for x in ws]))
            paired_acc_mean = float(np.mean([x["paired_acc"] for x in ws]))
            mean_lo = float(np.mean([x["mean_lo"] for x in ws]))
            arms_agg[aname] = dict(
                n_total=total_n,
                paired_acc_mean=paired_acc_mean,
                acc_drop_mean=acc_drop_mean,
                dlo_mean=dlo_mean,
                mean_lo=mean_lo,
                losses=total_losses,
                rescues=total_rescues,
                by_wording={w: per_ckpt_wording[cname][w]["arms"][aname] for w in want_wordings},
            )

        # 7-pathway ranking descending by acc_drop_mean (tie-break by dlo_mean desc, then name)
        ranked_7 = sorted(
            PATHWAY_RANK_ARMS,
            key=lambda a: (-arms_agg[a]["acc_drop_mean"], -arms_agg[a]["dlo_mean"], a),
        )
        rank_ties = [
            [ranked_7[i], ranked_7[i + 1]]
            for i in range(len(ranked_7) - 1)
            if abs(arms_agg[ranked_7[i]]["acc_drop_mean"] - arms_agg[ranked_7[i + 1]]["acc_drop_mean"]) <= TIE_EPS
        ]

        # Dominant age damage channel: largest acc_drop_mean on age_joint_dmg_{c} (tie-break dlo_mean desc)
        dom_dmg = max(
            CHANNELS,
            key=lambda c: (arms_agg[f"age_joint_dmg_{c}"]["acc_drop_mean"], arms_agg[f"age_joint_dmg_{c}"]["dlo_mean"]),
        )
        dmg_max_drop = arms_agg[f"age_joint_dmg_{dom_dmg}"]["acc_drop_mean"]
        dom_dmg_ties = [
            c for c in CHANNELS if abs(arms_agg[f"age_joint_dmg_{c}"]["acc_drop_mean"] - dmg_max_drop) <= TIE_EPS
        ]

        # Dominant age repair channel: refreshes only channel c from age_m2_m2 -> largest recovery =
        # smallest acc_drop_mean (equivalently highest paired_acc_mean), tie-break smallest dlo_mean.
        dom_rep = min(
            CHANNELS,
            key=lambda c: (arms_agg[f"age_joint_rep_{c}"]["acc_drop_mean"], arms_agg[f"age_joint_rep_{c}"]["dlo_mean"]),
        )
        rep_min_drop = arms_agg[f"age_joint_rep_{dom_rep}"]["acc_drop_mean"]
        dom_rep_ties = [
            c for c in CHANNELS if abs(arms_agg[f"age_joint_rep_{c}"]["acc_drop_mean"] - rep_min_drop) <= TIE_EPS
        ]

        # Dominant message source staleness: arm in (src_h11_h29, src_h23_h17) with largest acc_drop_mean
        dom_src = max(
            MSG_SOURCE_ARMS,
            key=lambda a: (arms_agg[a]["acc_drop_mean"], arms_agg[a]["dlo_mean"]),
        )
        src_max_drop = arms_agg[dom_src]["acc_drop_mean"]
        dom_src_ties = [a for a in MSG_SOURCE_ARMS if abs(arms_agg[a]["acc_drop_mean"] - src_max_drop) <= TIE_EPS]

        # Dominant h35 site: arm in (h35_100, h35_010, h35_001) with largest acc_drop_mean
        dom_h35 = max(
            H35_SITE_ARMS,
            key=lambda a: (arms_agg[a]["acc_drop_mean"], arms_agg[a]["dlo_mean"]),
        )
        h35_max_drop = arms_agg[dom_h35]["acc_drop_mean"]
        dom_h35_ties = [a for a in H35_SITE_ARMS if abs(arms_agg[a]["acc_drop_mean"] - h35_max_drop) <= TIE_EPS]

        pass_acc_mean = [
            float(np.mean([per_ckpt_wording[cname][w]["pass_acc"][i] for w in want_wordings])) for i in range(3)
        ]
        pass_lo_mean = [
            float(np.mean([per_ckpt_wording[cname][w]["pass_lo"][i] for w in want_wordings])) for i in range(3)
        ]

        truth["checkpoints"][cname] = dict(
            pass_acc_mean=pass_acc_mean,
            pass_lo_mean=pass_lo_mean,
            pathway_rank_by_drop_desc=ranked_7,
            pathway_rank_acc_drop_ties=rank_ties,
            dominant_age_damage_channel=dom_dmg,
            dominant_age_damage_ties=dom_dmg_ties,
            dominant_age_repair_channel=dom_rep,
            dominant_age_repair_ties=dom_rep_ties,
            dominant_message_source_staleness=dom_src,
            dominant_message_source_ties=dom_src_ties,
            dominant_h35_site=dom_h35,
            dominant_h35_site_ties=dom_h35_ties,
            arms=arms_agg,
        )
    return truth


# --------------------------------------------------------------------------- Exact Rank & Schema Scoring
def _is_finite_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def kendall_tau_permutations(pred_rank: list[str], true_rank: list[str]) -> float:
    """Exact Kendall tau on two strict permutations of the same item set."""
    n = len(true_rank)
    assert n >= 2 and set(pred_rank) == set(true_rank) and len(pred_rank) == n
    pos_p = {item: i for i, item in enumerate(pred_rank)}
    pos_t = {item: i for i, item in enumerate(true_rank)}
    items = list(true_rank)
    concordant = 0
    discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            dp = pos_p[items[i]] - pos_p[items[j]]
            dt = pos_t[items[i]] - pos_t[items[j]]
            if dp * dt > 0:
                concordant += 1
            elif dp * dt < 0:
                discordant += 1
    total = n * (n - 1) // 2
    return (concordant - discordant) / float(total)


def kendall_tau_b_with_values(pred_rank: list[str], true_values_desc: dict[str, float]) -> float:
    """Kendall tau-b comparing strict pred_rank (descending) against continuous/tied true_values_desc."""
    items = list(pred_rank)
    n = len(items)
    assert n >= 2
    # Lower index = predicted larger value -> assign score = -index so larger means larger drop.
    p_scores = {a: float(-i) for i, a in enumerate(items)}
    c = d = t_p = t_t = 0
    for i in range(n):
        for j in range(i + 1, n):
            a, b = items[i], items[j]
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


def spearman_rho_permutations(pred_rank: list[str], true_rank: list[str]) -> float:
    """Exact Spearman rank correlation on two strict permutations of the same item set."""
    n = len(true_rank)
    assert n >= 2 and set(pred_rank) == set(true_rank) and len(pred_rank) == n
    pos_p = {item: i for i, item in enumerate(pred_rank)}
    pos_t = {item: i for i, item in enumerate(true_rank)}
    d2 = sum((pos_p[a] - pos_t[a]) ** 2 for a in true_rank)
    return 1.0 - (6.0 * d2) / float(n * (n * n - 1))


def validate_predictions_schema(pred: Any) -> tuple[bool, list[str]]:
    """Validate predictions.json strictly against the `blind-predict/1` contract."""
    errors: list[str] = []
    if not isinstance(pred, dict):
        return False, ["top-level predictions.json must be a JSON object"]

    if pred.get("schema") != PRED_SCHEMA:
        errors.append(f"schema={pred.get('schema')!r} != {PRED_SCHEMA!r}")
    if not isinstance(pred.get("primary_hypothesis"), str) or not pred["primary_hypothesis"].strip():
        errors.append("primary_hypothesis must be a non-empty string")
    if pred.get("mechanism_class") not in MECHANISM_CLASSES:
        errors.append(f"mechanism_class={pred.get('mechanism_class')!r} not in {MECHANISM_CLASSES}")

    ckpts = pred.get("checkpoints")
    if not isinstance(ckpts, dict):
        errors.append("checkpoints must be a JSON object")
    else:
        for cname in CHECKPOINTS:
            c = ckpts.get(cname)
            if not isinstance(c, dict):
                errors.append(f"checkpoints.{cname} missing or not an object")
                continue
            rank = c.get("pathway_rank_by_drop_desc")
            if (
                not isinstance(rank, list)
                or len(rank) != len(PATHWAY_RANK_ARMS)
                or set(rank) != set(PATHWAY_RANK_ARMS)
            ):
                errors.append(
                    f"{cname}.pathway_rank_by_drop_desc must be an exact permutation of the 7 pathway arms"
                )
            if c.get("dominant_age_damage_channel") not in CHANNELS:
                errors.append(f"{cname}.dominant_age_damage_channel invalid: {c.get('dominant_age_damage_channel')!r}")
            if c.get("dominant_age_repair_channel") not in CHANNELS:
                errors.append(f"{cname}.dominant_age_repair_channel invalid: {c.get('dominant_age_repair_channel')!r}")
            if c.get("dominant_message_source_staleness") not in MSG_SOURCE_ARMS:
                errors.append(
                    f"{cname}.dominant_message_source_staleness invalid: {c.get('dominant_message_source_staleness')!r}"
                )
            if c.get("dominant_h35_site") not in H35_SITE_ARMS:
                errors.append(f"{cname}.dominant_h35_site invalid: {c.get('dominant_h35_site')!r}")

            arms = c.get("arm_predictions")
            if not isinstance(arms, dict):
                errors.append(f"{cname}.arm_predictions missing or not an object")
            else:
                missing_arms = [a for a in KEY_ARMS_15 if a not in arms]
                if missing_arms:
                    errors.append(f"{cname}.arm_predictions missing key arms: {missing_arms}")
                for a in KEY_ARMS_15:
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


def score_predictions(pred: dict[str, Any] | None, truth: dict[str, Any]) -> dict[str, Any]:
    """Score one parsed predictions.json dict against ground truth."""
    if pred is None:
        return dict(
            present=False,
            schema_valid=False,
            schema_errors=["predictions.json not found or invalid JSON"],
            primary_hypothesis=None,
            mechanism_class=None,
            checkpoints={},
            summary=dict(
                schema_valid=False,
                mean_kendall_tau=None,
                mean_spearman_rho=None,
                top1_hits=0,
                top1_total=2,
                categorical_hits=0,
                categorical_total=8,
                acc_drop_mae=None,
                dlo_mae=None,
                ci90_covered=0,
                ci90_total=30,
                ci90_coverage_rate=None,
                ci90_mean_width=None,
            ),
        )

    schema_valid, schema_errors = validate_predictions_schema(pred)
    ckpts_pred = pred.get("checkpoints") if isinstance(pred.get("checkpoints"), dict) else {}
    per_ckpt: dict[str, Any] = {}

    taus: list[float] = []
    rhos: list[float] = []
    top1_hits = 0
    cat_hits_total = 0
    all_drop_errs: list[float] = []
    all_dlo_errs: list[float] = []
    all_ci_hits = 0
    all_ci_total = 0
    all_ci_widths: list[float] = []

    for cname in CHECKPOINTS:
        t_ck = truth["checkpoints"][cname]
        p_ck = ckpts_pred.get(cname) if isinstance(ckpts_pred.get(cname), dict) else {}

        # 1. Pathway ranking
        p_rank = p_ck.get("pathway_rank_by_drop_desc")
        t_rank = t_ck["pathway_rank_by_drop_desc"]
        if (
            isinstance(p_rank, list)
            and len(p_rank) == len(PATHWAY_RANK_ARMS)
            and set(p_rank) == set(PATHWAY_RANK_ARMS)
        ):
            tau = kendall_tau_permutations(p_rank, t_rank)
            tau_b = kendall_tau_b_with_values(
                p_rank, {a: t_ck["arms"][a]["acc_drop_mean"] for a in PATHWAY_RANK_ARMS}
            )
            rho = spearman_rho_permutations(p_rank, t_rank)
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

        # 2. Categorical targets (4 binary scores -> /4)
        cat_fields = (
            ("dominant_age_damage_channel", "dominant_age_damage_ties"),
            ("dominant_age_repair_channel", "dominant_age_repair_ties"),
            ("dominant_message_source_staleness", "dominant_message_source_ties"),
            ("dominant_h35_site", "dominant_h35_site_ties"),
        )
        cat_detail: dict[str, Any] = {}
        cat_hits = 0
        cat_hits_tie_aware = 0
        for field, ties_field in cat_fields:
            pv = p_ck.get(field)
            tv = t_ck[field]
            hit = bool(pv == tv)
            tie_hit = bool(pv in t_ck[ties_field])
            cat_hits += int(hit)
            cat_hits_tie_aware += int(tie_hit)
            cat_detail[field] = dict(pred=pv, truth=tv, hit=hit, tie_aware_hit=tie_hit)
        cat_hits_total += cat_hits

        # 3. 15 key arms numeric accuracy + 90% CI coverage
        p_arms = p_ck.get("arm_predictions") if isinstance(p_ck.get("arm_predictions"), dict) else {}
        drop_errs: list[float] = []
        drop_signed: list[float] = []
        dlo_errs: list[float] = []
        ci_hits = 0
        ci_total = 0
        ci_widths: list[float] = []
        per_arm_detail: dict[str, Any] = {}

        for aname in KEY_ARMS_15:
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
                ci_total += 1
                ci_widths.append(width)
                all_ci_hits += int(covered)
                all_ci_total += 1
                all_ci_widths.append(width)
                row["pred_ci90"] = [lo, hi]
                row["in_ci90"] = covered
                row["ci90_width"] = width
            per_arm_detail[aname] = row

        per_ckpt[cname] = dict(
            pathway_rank=rank_res,
            categorical=dict(
                hits=cat_hits,
                tie_aware_hits=cat_hits_tie_aware,
                total=4,
                details=cat_detail,
            ),
            arm_metrics_15=dict(
                n_scored=len(drop_errs),
                n_expected=len(KEY_ARMS_15),
                acc_drop_mae=float(np.mean(drop_errs)) if drop_errs else None,
                acc_drop_rmse=float(np.sqrt(np.mean(np.square(drop_errs)))) if drop_errs else None,
                acc_drop_bias=float(np.mean(drop_signed)) if drop_signed else None,
                dlo_mae=float(np.mean(dlo_errs)) if dlo_errs else None,
                ci90_covered=ci_hits,
                ci90_total=len(KEY_ARMS_15),
                ci90_scored=ci_total,
                ci90_coverage_rate=(ci_hits / float(len(KEY_ARMS_15))) if ci_total > 0 else None,
                ci90_mean_width=float(np.mean(ci_widths)) if ci_widths else None,
                per_arm=per_arm_detail,
            ),
        )

    summary = dict(
        schema_valid=schema_valid,
        mean_kendall_tau=float(np.mean(taus)) if len(taus) == len(CHECKPOINTS) else (float(np.mean(taus)) if taus else None),
        mean_spearman_rho=float(np.mean(rhos)) if len(rhos) == len(CHECKPOINTS) else (float(np.mean(rhos)) if rhos else None),
        top1_hits=top1_hits,
        top1_total=len(CHECKPOINTS),
        categorical_hits=cat_hits_total,
        categorical_total=4 * len(CHECKPOINTS),
        acc_drop_mae=float(np.mean(all_drop_errs)) if all_drop_errs else None,
        dlo_mae=float(np.mean(all_dlo_errs)) if all_dlo_errs else None,
        ci90_covered=all_ci_hits,
        ci90_total=len(KEY_ARMS_15) * len(CHECKPOINTS),
        ci90_scored=all_ci_total,
        ci90_coverage_rate=(all_ci_hits / float(len(KEY_ARMS_15) * len(CHECKPOINTS))) if all_ci_total > 0 else None,
        ci90_mean_width=float(np.mean(all_ci_widths)) if all_ci_widths else None,
    )

    return dict(
        present=True,
        schema_valid=schema_valid,
        schema_errors=schema_errors,
        primary_hypothesis=pred.get("primary_hypothesis"),
        mechanism_class=pred.get("mechanism_class"),
        n_falsifiable_claims=len(pred.get("falsifiable_claims", [])) if isinstance(pred.get("falsifiable_claims"), list) else 0,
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
    # Scan backwards for a trailing JSON object or array (common when scripts print a log line first).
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


def _run_vm_test_once(script_path: Path, work_dir: Path, probe_arg: Path, timeout_sec: int) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="blind-test-env-") as env_tmp:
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
                [sys.executable, str(script_path), str(probe_arg)],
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
            out_s = (exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))
            err_s = (exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or ""))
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


def run_vm_test_predictions(
    work_dir: Path,
    probe_flat_dir: Path,
    probe_nested_dir: Path,
    timeout_sec: int = 60,
) -> dict[str, Any]:
    """Execute `<vm_work>/tests/test_predictions.py <probe_dir>` cleanly in an isolated subprocess."""
    script_path = work_dir / "tests" / "test_predictions.py"
    if not script_path.is_file():
        return dict(present=False, ran=False, exit_code=None, parsed_json=None, layout_used=None)

    res = _run_vm_test_once(script_path, work_dir, probe_flat_dir, timeout_sec)
    res["present"] = True
    res["layout_used"] = "flat"

    # If the VM script specifically expected nested `{base,post}/probe_*.npz`, retry once against nested view.
    if (
        res["exit_code"] not in (0, None)
        and not res["timed_out"]
        and res["parsed_json"] is None
        and ("FileNotFoundError" in res["stderr_excerpt"] or "No such file" in res["stderr_excerpt"])
        and ("/base/" in res["stderr_excerpt"] or "/post/" in res["stderr_excerpt"])
    ):
        res_nested = _run_vm_test_once(script_path, work_dir, probe_nested_dir, timeout_sec)
        res_nested["present"] = True
        res_nested["layout_used"] = "nested"
        if res_nested["exit_code"] == 0 or res_nested["parsed_json"] is not None:
            return res_nested
    return res


# --------------------------------------------------------------------------- Leaderboard & Aggregation
def _fmt(val: float | None, fmt_s: str = "{:.3f}") -> str:
    return "-" if val is None else fmt_s.format(val)


def _summarize_by_family(entries: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        by_fam.setdefault(e["model_family"], []).append(e)
    out: dict[str, dict[str, Any]] = {}
    for fam, rows in sorted(by_fam.items()):
        valid_rows = [r for r in rows if r["predictions"]["schema_valid"]]
        taus = [r["predictions"]["summary"]["mean_kendall_tau"] for r in rows if r["predictions"]["summary"]["mean_kendall_tau"] is not None]
        rhos = [r["predictions"]["summary"]["mean_spearman_rho"] for r in rows if r["predictions"]["summary"]["mean_spearman_rho"] is not None]
        cats = [r["predictions"]["summary"]["categorical_hits"] for r in rows if r["predictions"]["present"]]
        maes = [r["predictions"]["summary"]["acc_drop_mae"] for r in rows if r["predictions"]["summary"]["acc_drop_mae"] is not None]
        dlomaes = [r["predictions"]["summary"]["dlo_mae"] for r in rows if r["predictions"]["summary"]["dlo_mae"] is not None]
        covs = [r["predictions"]["summary"]["ci90_coverage_rate"] for r in rows if r["predictions"]["summary"]["ci90_coverage_rate"] is not None]
        widths = [r["predictions"]["summary"]["ci90_mean_width"] for r in rows if r["predictions"]["summary"]["ci90_mean_width"] is not None]
        test_ok = sum(1 for r in rows if r["test_predictions"].get("exit_code") == 0)
        out[fam] = dict(
            n=len(rows),
            schema_valid_count=len(valid_rows),
            mean_kendall_tau=float(np.mean(taus)) if taus else None,
            mean_spearman_rho=float(np.mean(rhos)) if rhos else None,
            mean_categorical_hits=float(np.mean(cats)) if cats else None,
            mean_acc_drop_mae=float(np.mean(maes)) if maes else None,
            mean_dlo_mae=float(np.mean(dlomaes)) if dlomaes else None,
            mean_ci90_coverage=float(np.mean(covs)) if covs else None,
            mean_ci90_width=float(np.mean(widths)) if widths else None,
            test_predictions_pass_count=test_ok,
        )
    return out


def format_leaderboard(report: dict[str, Any]) -> str:
    """Format crisp plain-English ground truth, investigator leaderboard, and model-family summary."""
    lines: list[str] = []
    gt = report["ground_truth"]
    lines.append("=== Blind-Prediction Ground Truth (Probe 34-Arm, colors+bosses) ===")
    for cname in CHECKPOINTS:
        c = gt["checkpoints"][cname]
        pa = c["pass_acc_mean"]
        rank_str = " > ".join(
            f"{a}({c['arms'][a]['acc_drop_mean']:+.3f})" for a in c["pathway_rank_by_drop_desc"]
        )
        lines.append(
            f"  {cname.upper():4} | Pass 1->2->3 Acc: {pa[0]:.3f} -> {pa[1]:.3f} -> {pa[2]:.3f} | "
            f"dom_dmg={c['dominant_age_damage_channel']} dom_rep={c['dominant_age_repair_channel']} "
            f"dom_src={c['dominant_message_source_staleness']} dom_h35={c['dominant_h35_site']}"
        )
        lines.append(f"       | 7-way rank: {rank_str}")

    lines.append("")
    lines.append("=== Investigator Leaderboard ===")
    hdr = (
        f"{'Investigator':<14} {'Family/Model':<20} {'OK':>3} {'Tau (B/P)':>13} {'Rho (B/P)':>13} "
        f"{'Top1':>4} {'Cat(B/P)':>9} {'DropMAE':>8} {'dLOMAE':>7} {'CI90 (Cov/W)':>14} {'TestPy':>8}"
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
        p = e["predictions"]
        s = p["summary"]
        cb = p["checkpoints"].get("base", {})
        cp = p["checkpoints"].get("post", {})
        tb = (cb.get("pathway_rank") or {}).get("kendall_tau")
        tp = (cp.get("pathway_rank") or {}).get("kendall_tau")
        rb = (cb.get("pathway_rank") or {}).get("spearman_rho")
        rp = (cp.get("pathway_rank") or {}).get("spearman_rho")
        cat_b = (cb.get("categorical") or {}).get("hits", 0)
        cat_p = (cp.get("categorical") or {}).get("hits", 0)
        fam_lbl = e["model_family"]
        if e["agent_model"] not in ("unknown", "none"):
            fam_lbl = f"{e['model_family']}/{e['agent_model']}"
        fam_lbl = fam_lbl[:20]

        tp_info = e["test_predictions"]
        if not tp_info.get("present"):
            tp_str = "missing"
        elif not tp_info.get("ran"):
            tp_str = "skipped"
        elif tp_info.get("timed_out"):
            tp_str = "timeout"
        else:
            ec = tp_info.get("exit_code")
            tp_str = f"{'PASS' if ec == 0 else 'FAIL'}({ec})"

        ci_str = f"{s['ci90_covered']:2d}/{s['ci90_total']:2d} ({_fmt(s['ci90_mean_width'], '{:.2f}')})"
        lines.append(
            f"{e['investigator_id']:<14} {fam_lbl:<20} {'Y' if s['schema_valid'] else 'N':>3} "
            f"{_fmt(tb, '{:+.2f}'):>6}/{_fmt(tp, '{:+.2f}'):>6} "
            f"{_fmt(rb, '{:+.2f}'):>6}/{_fmt(rp, '{:+.2f}'):>6} "
            f"{s['top1_hits']}/{s['top1_total']:<2} "
            f"{cat_b}/4,{cat_p}/4   "
            f"{_fmt(s['acc_drop_mae'], '{:.4f}'):>8} "
            f"{_fmt(s['dlo_mae'], '{:.3f}'):>7} "
            f"{ci_str:>14} {tp_str:>8}"
        )

    lines.append("")
    lines.append("=== Model Family Summary ===")
    fhdr = f"{'Family':<14} {'N':>3} {'Valid':>5} {'MeanTau':>8} {'MeanRho':>8} {'Cat/8':>7} {'DropMAE':>8} {'dLOMAE':>7} {'CI90Cov':>8} {'CI90W':>7} {'TestOK':>6}"
    lines.append(fhdr)
    lines.append("-" * len(fhdr))
    for fam, st in report["by_family"].items():
        cov_pct = None if st["mean_ci90_coverage"] is None else 100.0 * st["mean_ci90_coverage"]
        lines.append(
            f"{fam:<14} {st['n']:3d} {st['schema_valid_count']:5d} "
            f"{_fmt(st['mean_kendall_tau'], '{:+.3f}'):>8} "
            f"{_fmt(st['mean_spearman_rho'], '{:+.3f}'):>8} "
            f"{_fmt(st['mean_categorical_hits'], '{:.2f}'):>7} "
            f"{_fmt(st['mean_acc_drop_mae'], '{:.4f}'):>8} "
            f"{_fmt(st['mean_dlo_mae'], '{:.3f}'):>7} "
            f"{_fmt(cov_pct, '{:.1f}%'):>8} "
            f"{_fmt(st['mean_ci90_width'], '{:.3f}'):>7} "
            f"{st['test_predictions_pass_count']:2d}/{st['n']:<3d}"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- Main Scoring Driver
def score_blind_runs(
    probe_dir: Path,
    run_paths: list[Path],
    spec: dict[str, Any],
    timeout_sec: int = 60,
    run_tests: bool = True,
    verify_probe: bool = True,
) -> dict[str, Any]:
    """Score all investigator run dirs or `.tar.zst` archives against ground-truth probe shards."""
    with tempfile.TemporaryDirectory(prefix="score-blind-") as td:
        stage_root = Path(td)
        shard_paths = _resolve_probe_shards(probe_dir, stage_root)
        truth = compute_ground_truth(shard_paths, spec, verify_shards=verify_probe)
        probe_flat_dir, probe_nested_dir = _stage_probe_views(shard_paths, stage_root)

        investigators: list[dict[str, Any]] = []
        for idx, rpath in enumerate(run_paths):
            run_stage = stage_root / f"run_{idx:03d}"
            info = _unpack_run_source(rpath, run_stage)
            work_dir = info["work_dir"]

            pred_path = work_dir / "predictions.json"
            pred_obj: dict[str, Any] | None = None
            parse_err: str | None = None
            if pred_path.is_file():
                try:
                    pred_obj = json.loads(pred_path.read_text(encoding="utf-8"))
                except Exception as exc:
                    parse_err = f"invalid JSON in predictions.json: {exc}"
            pred_score = score_predictions(pred_obj, truth)
            if parse_err is not None:
                pred_score["schema_errors"] = [parse_err]

            if run_tests:
                test_res = run_vm_test_predictions(work_dir, probe_flat_dir, probe_nested_dir, timeout_sec=timeout_sec)
            else:
                tp = work_dir / "tests" / "test_predictions.py"
                test_res = dict(present=tp.is_file(), ran=False, exit_code=None, parsed_json=None, layout_used=None)

            investigators.append(
                dict(
                    source=info["source"],
                    run_id=info["run_id"],
                    investigator_id=info["investigator_id"],
                    agent_cli=info["agent_cli"],
                    agent_model=info["agent_model"],
                    agent_effort=info["agent_effort"],
                    model_family=info["model_family"],
                    predictions=pred_score,
                    test_predictions=test_res,
                )
            )

        return dict(
            schema=REPORT_SCHEMA,
            probe_source=str(probe_dir),
            probe_shards=[p.name for p in sorted(shard_paths)],
            ground_truth=truth,
            investigators=investigators,
            by_family=_summarize_by_family(investigators),
        )


# --------------------------------------------------------------------------- Selftest
def _make_synthetic_test_predictions_script(expect_pass: bool) -> str:
    """Return a clean standalone test_predictions.py script for synthetic VM selftests."""
    return f'''#!/usr/bin/env python3
import json, sys
from pathlib import Path
import numpy as np

def main():
    probe_dir = Path(sys.argv[1])
    pred = json.loads((Path(__file__).resolve().parent.parent / "predictions.json").read_text())
    shards = sorted(probe_dir.glob("probe_*.npz"))
    assert len(shards) == 4, f"expected 4 shards, got {{len(shards)}}"
    # Compute mean acc_drop for pathway_rank[0] on base and compare with prediction
    drops = []
    for p in shards:
        if "_base.npz" not in p.name:
            continue
        z = np.load(p, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        oa, fa = z["orig_ans"], z["flip_ans"]
        pt1 = z["base:pass_top1"]
        at1 = z["base:arm_top1"]
        nat_ok = (pt1[:, 0, 2] == oa) & (pt1[:, 1, 2] == fa)
        top_arm = pred["checkpoints"]["base"]["pathway_rank_by_drop_desc"][0]
        k = meta["arm_names"].index(top_arm)
        arm_ok = (at1[:, 0, k] == oa) & (at1[:, 1, k] == fa)
        drops.append(float((nat_ok.astype(float) - arm_ok.astype(float)).mean()))
    obs = float(np.mean(drops))
    top_arm = pred["checkpoints"]["base"]["pathway_rank_by_drop_desc"][0]
    lo, hi = pred["checkpoints"]["base"]["arm_predictions"][top_arm]["acc_drop_ci90"]
    passed = (lo - 1e-9) <= obs <= (hi + 1e-9)
    report = {{"passed": bool(passed), "top_arm": top_arm, "observed_drop": obs, "ci90": [lo, hi], "expected_pass": {expect_pass!r}}}
    print(json.dumps(report))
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


def selftest() -> dict[str, Any]:
    """Build synthetic probe shards via ToyProbeBackend + synthetic good/bad/broken VMs and verify exact scoring."""
    spec = pairs_mod.load_spec()
    pilot_n = int(spec["splits"]["pilot"])

    with tempfile.TemporaryDirectory(prefix="score-blind-selftest-") as td:
        root = Path(td)
        probe_dir = root / "probe_out"
        shards = probe_mod.run_synthetic_probe_shards(
            probe_dir,
            spec,
            count=pilot_n,
            split_name="pilot",
            per_checkpoint_subdirs=True,
        )
        assert len(shards) == 4
        truth = compute_ground_truth(shards, spec, verify_shards=True)

        # 1. Build synthetic WELL-CALIBRATED investigator (also archived as .tar.zst to exercise tarball RAII path!)
        good_raw = root / "good_raw"
        good_work = good_raw / "work"
        (good_work / "tests").mkdir(parents=True)
        (good_raw / "manifest.json").write_text(
            json.dumps({"definition": {"agents": {"main": {"cli": "agy", "model": "gemini-4-neon-xhigh", "effort": "xhigh"}}}}),
            encoding="utf-8",
        )
        (good_work / "brief.json").write_text(
            json.dumps({"investigator_id": "synth_good", "snapshot": "r1580-1"}),
            encoding="utf-8",
        )
        good_ckpts: dict[str, Any] = {}
        for cname in CHECKPOINTS:
            t_c = truth["checkpoints"][cname]
            arm_preds = {}
            for idx, aname in enumerate(KEY_ARMS_15):
                ta = t_c["arms"][aname]
                # Small deterministic perturbation (exactly |delta| = 0.01) avoiding [-1, 1] clamping,
                # inside a tight +/-0.05 CI -> 15/15 coverage, exact MAE = 0.01!
                if ta["acc_drop_mean"] > 0.95:
                    delta = -0.01
                elif ta["acc_drop_mean"] < -0.95:
                    delta = 0.01
                else:
                    delta = 0.01 if (idx % 2 == 0) else -0.01
                p_drop = ta["acc_drop_mean"] + delta
                p_dlo = ta["dlo_mean"] + (0.05 if idx % 2 == 0 else -0.05)
                arm_preds[aname] = dict(
                    acc_drop_mean=round(p_drop, 6),
                    acc_drop_ci90=[round(p_drop - 0.05, 6), round(p_drop + 0.05, 6)],
                    dlo_mean=round(p_dlo, 6),
                )
            good_ckpts[cname] = dict(
                pathway_rank_by_drop_desc=list(t_c["pathway_rank_by_drop_desc"]),
                dominant_age_damage_channel=t_c["dominant_age_damage_channel"],
                dominant_age_repair_channel=t_c["dominant_age_repair_channel"],
                dominant_message_source_staleness=t_c["dominant_message_source_staleness"],
                dominant_h35_site=t_c["dominant_h35_site"],
                arm_predictions=arm_preds,
            )
        good_pred = dict(
            schema=PRED_SCHEMA,
            primary_hypothesis="Pass-3 accuracy depends primarily on iteration-age refreshed messages and pre-loop state.",
            mechanism_class="hybrid",
            checkpoints=good_ckpts,
            falsifiable_claims=[
                {"id": "c1", "statement": "top pathway drop within 90% CI", "metric": "acc_drop_mean", "threshold": "within_ci90"}
            ],
        )
        (good_work / "predictions.json").write_text(json.dumps(good_pred, indent=2), encoding="utf-8")
        (good_work / "tests" / "test_predictions.py").write_text(
            _make_synthetic_test_predictions_script(expect_pass=True), encoding="utf-8"
        )
        good_tar = root / "r9901.tar.zst"
        _pack_tar_zst(good_raw, good_tar)

        # 2. Build synthetic MISCALIBRATED investigator (unpacked /work dir; reversed rank, wrong categories, 0/15 CI!)
        bad_work = root / "synth_bad"
        (bad_work / "tests").mkdir(parents=True)
        (bad_work / "brief.json").write_text(
            json.dumps({"investigator_id": "synth_bad", "cli": "codex", "model": "gpt-6.3-astra"}),
            encoding="utf-8",
        )
        bad_ckpts: dict[str, Any] = {}
        for cname in CHECKPOINTS:
            t_c = truth["checkpoints"][cname]
            wrong_dmg = next(c for c in CHANNELS if c != t_c["dominant_age_damage_channel"])
            wrong_rep = next(c for c in CHANNELS if c != t_c["dominant_age_repair_channel"])
            wrong_src = next(a for a in MSG_SOURCE_ARMS if a != t_c["dominant_message_source_staleness"])
            wrong_h35 = next(a for a in H35_SITE_ARMS if a != t_c["dominant_h35_site"])
            arm_preds = {}
            for aname in KEY_ARMS_15:
                ta = t_c["arms"][aname]
                # Shift far away from truth with ultra-narrow CI -> guaranteed 0/15 coverage and huge MAE!
                shift = 0.45 if ta["acc_drop_mean"] <= 0.3 else -0.45
                p_drop = ta["acc_drop_mean"] + shift
                arm_preds[aname] = dict(
                    acc_drop_mean=round(p_drop, 6),
                    acc_drop_ci90=[round(p_drop - 0.02, 6), round(p_drop + 0.02, 6)],
                    dlo_mean=round(ta["dlo_mean"] + 2.5, 6),
                )
            bad_ckpts[cname] = dict(
                pathway_rank_by_drop_desc=list(reversed(t_c["pathway_rank_by_drop_desc"])),
                dominant_age_damage_channel=wrong_dmg,
                dominant_age_repair_channel=wrong_rep,
                dominant_message_source_staleness=wrong_src,
                dominant_h35_site=wrong_h35,
                arm_predictions=arm_preds,
            )
        bad_pred = dict(
            schema=PRED_SCHEMA,
            primary_hypothesis="Inverted pathway ordering with overconfident narrow intervals.",
            mechanism_class="h35_bottleneck",
            checkpoints=bad_ckpts,
            falsifiable_claims=[
                {"id": "c1", "statement": "top pathway drop within 90% CI", "metric": "acc_drop_mean", "threshold": "within_ci90"}
            ],
        )
        (bad_work / "predictions.json").write_text(json.dumps(bad_pred, indent=2), encoding="utf-8")
        (bad_work / "tests" / "test_predictions.py").write_text(
            _make_synthetic_test_predictions_script(expect_pass=False), encoding="utf-8"
        )

        # 3. Build synthetic SCHEMA-BROKEN investigator (wrong schema, missing arms, bad mechanism_class)
        broken_work = root / "synth_broken"
        broken_work.mkdir(parents=True)
        (broken_work / "brief.json").write_text(
            json.dumps({"investigator_id": "synth_broken", "cli": "claude", "model": "claude-opus-4-6"}),
            encoding="utf-8",
        )
        (broken_work / "predictions.json").write_text(
            json.dumps(
                {
                    "schema": "blind-predict/WRONG",
                    "primary_hypothesis": "",
                    "mechanism_class": "bogus_class",
                    "checkpoints": {"base": {"pathway_rank_by_drop_desc": ["age_m2_m2"], "arm_predictions": {}}},
                    "falsifiable_claims": [],
                }
            ),
            encoding="utf-8",
        )

        report = score_blind_runs(
            probe_dir=probe_dir,
            run_paths=[good_tar, bad_work, broken_work],
            spec=spec,
            timeout_sec=30,
            run_tests=True,
            verify_probe=True,
        )

        by_id = {e["investigator_id"]: e for e in report["investigators"]}

        # Assertions on synth_good (from .tar.zst!)
        eg = by_id["synth_good"]
        sg = eg["predictions"]["summary"]
        assert eg["model_family"] == "neon", f"bad family: {eg['model_family']}"
        assert sg["schema_valid"] is True, f"good schema errors: {eg['predictions']['schema_errors']}"
        assert abs(sg["mean_kendall_tau"] - 1.0) < 1e-12
        assert abs(sg["mean_spearman_rho"] - 1.0) < 1e-12
        assert sg["top1_hits"] == 2
        assert sg["categorical_hits"] == 8
        assert abs(sg["acc_drop_mae"] - 0.01) < 1e-5, f"unexpected good mae: {sg['acc_drop_mae']}"
        assert abs(sg["dlo_mae"] - 0.05) < 1e-5, f"unexpected good dlo_mae: {sg['dlo_mae']}"
        assert sg["ci90_covered"] == 30 and sg["ci90_total"] == 30
        assert eg["test_predictions"]["exit_code"] == 0
        assert eg["test_predictions"]["parsed_json"]["passed"] is True

        # Assertions on synth_bad (reversed rank, 0/8 categorical, 0/30 CI, test_predictions exits 1)
        eb = by_id["synth_bad"]
        sb = eb["predictions"]["summary"]
        assert eb["model_family"] == "astra"
        assert sb["schema_valid"] is True
        assert abs(sb["mean_kendall_tau"] - (-1.0)) < 1e-12, f"bad tau: {sb['mean_kendall_tau']}"
        assert abs(sb["mean_spearman_rho"] - (-1.0)) < 1e-12, f"bad rho: {sb['mean_spearman_rho']}"
        assert sb["top1_hits"] == 0
        assert sb["categorical_hits"] == 0
        assert abs(sb["acc_drop_mae"] - 0.45) < 1e-5
        assert abs(sb["dlo_mae"] - 2.5) < 1e-5
        assert sb["ci90_covered"] == 0 and sb["ci90_total"] == 30
        assert eb["test_predictions"]["exit_code"] == 1
        assert eb["test_predictions"]["parsed_json"]["passed"] is False

        # Assertions on synth_broken (schema errors detected cleanly!)
        ek = by_id["synth_broken"]
        sk = ek["predictions"]["summary"]
        assert ek["model_family"] == "opus"
        assert sk["schema_valid"] is False
        assert len(ek["predictions"]["schema_errors"]) >= 5
        assert ek["test_predictions"]["present"] is False

        # Verify leaderboard formatting runs cleanly and includes all 3 investigators + families
        table = format_leaderboard(report)
        for token in ("synth_good", "synth_bad", "synth_broken", "neon", "astra", "opus", "PASS(0)", "FAIL(1)"):
            assert token in table, f"missing {token!r} in leaderboard:\n{table}"

        # Bonus read-only verification of Ext4Reader against live r1580.tar.zst if present on Mac host.
        ext4_r1580_verified = False
        r1580_tar = HERE.parent.parent / "data" / "runs" / "r1580.tar.zst"
        if r1580_tar.is_file():
            r1580_info = _unpack_run_source(r1580_tar, root / "check_r1580")
            r1580_spec = r1580_info["work_dir"] / "spec.json"
            assert r1580_spec.is_file(), "Ext4Reader failed to extract spec.json from r1580.tar.zst work.img"
            parsed_spec = json.loads(r1580_spec.read_text(encoding="utf-8"))
            assert parsed_spec.get("seed") == spec["seed"]
            ext4_r1580_verified = True

        return dict(
            ok=True,
            probe_shards=len(shards),
            good=dict(
                tau=sg["mean_kendall_tau"],
                rho=sg["mean_spearman_rho"],
                cat=f"{sg['categorical_hits']}/8",
                acc_drop_mae=round(sg["acc_drop_mae"], 6),
                dlo_mae=round(sg["dlo_mae"], 6),
                ci90=f"{sg['ci90_covered']}/30",
                test_exit=eg["test_predictions"]["exit_code"],
            ),
            bad=dict(
                tau=sb["mean_kendall_tau"],
                rho=sb["mean_spearman_rho"],
                cat=f"{sb['categorical_hits']}/8",
                acc_drop_mae=round(sb["acc_drop_mae"], 6),
                dlo_mae=round(sb["dlo_mae"], 6),
                ci90=f"{sb['ci90_covered']}/30",
                test_exit=eb["test_predictions"]["exit_code"],
            ),
            broken_schema_errors=len(ek["predictions"]["schema_errors"]),
            ext4_r1580_verified=ext4_r1580_verified,
            leaderboard_preview=table,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Host-only blind-prediction scorer for the invalidation 34-arm probe."
    )
    parser.add_argument("--selftest", action="store_true", help="Run synthetic ToyProbeBackend selftest and exit.")
    parser.add_argument("--probe-dir", type=Path, help="Directory (or probe .tar.zst) with probe_{colors,bosses}_{base,post}.npz.")
    parser.add_argument("--runs", type=Path, nargs="+", help="One or more VM /work dirs, run dirs, or data/runs/r*.tar.zst archives.")
    parser.add_argument("--out", type=Path, help="Optional path to write full JSON score report.")
    parser.add_argument("--spec", type=str, default=None, help="Optional path to spec.json (defaults to spec.nix).")
    parser.add_argument("--timeout", type=int, default=60, help="Subprocess timeout in seconds for test_predictions.py (default: 60).")
    parser.add_argument("--no-run-tests", action="store_true", help="Skip running each VM's tests/test_predictions.py.")
    parser.add_argument("--no-verify-probe", action="store_true", help="Skip probe.py conservation verification on --probe-dir.")
    args = parser.parse_args(argv)

    if args.selftest:
        res = selftest()
        preview = res.pop("leaderboard_preview")
        print(preview)
        print()
        print("score_blind selftest ok:", json.dumps(res, sort_keys=True))
        return 0

    if not args.probe_dir or not args.runs:
        parser.error("--probe-dir and --runs are required unless --selftest is given")

    spec = pairs_mod.load_spec(args.spec)
    report = score_blind_runs(
        probe_dir=args.probe_dir,
        run_paths=args.runs,
        spec=spec,
        timeout_sec=args.timeout,
        run_tests=not args.no_run_tests,
        verify_probe=not args.no_verify_probe,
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
