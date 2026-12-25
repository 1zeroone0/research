#!/usr/bin/env python3
"""Deterministic offline verifier and Gate 0 evaluator for the invalidation progression.

Reads exact constants from spec.json (or spec.nix fallback) — never hardcodes thresholds.
Supports both per-checkpoint output subdirs (`out/<w>-base/`, `out/<w>-post/`, `out/base/`, `out/post/`)
and flat combined `out/` layouts.

Boundary note: single-runner probe fields (`probe_*`, `h35`, controller probes) catch accidental
implementation bugs and label/channel swaps structurally; detecting a deliberately adversarial runner
that fabricates its own probe outputs requires cross-checking against a second independent runner.

Usage:
  check.py --selftest
  check.py [--spec SPEC.json] [--gate0] PATH [PATH...]
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pairs as pairs_mod  # noqa: E402

SCHEMA = "invalidation-measure/1"
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_CHECKPOINTS = ("base", "post")
H35_MIN_SHIFT_3A = 1e-4

REQUIRED_META_KEYS = (
    "schema",
    "spec_sha256",
    "wording",
    "half",
    "visit_start",
    "visit_end",
    "patched_visits",
    "split",
    "count",
    "channels",
    "controller_kinds",
    "checkpoint_names",
    "checkpoints",
    "probe",
    "script_sha256",
    "pairs_sha256",
)

REQUIRED_INPUT_ARRAYS = (
    "orig_ids",
    "flip_ids",
    "seq_lens",
    "fact_pos",
    "q1_pred_pos",
    "q2_pred_pos",
    "orig_ans",
    "flip_ans",
    "depths",
)

REQUIRED_CKPT_ARRAYS = (
    "pass_lp",
    "pass_top1",
    "self_patch_lp",
    "self_patch_top1",
    "arm_lp",
    "arm_top1",
    "arm_nll",
    "probe_nat_p1_lp",
    "probe_nat_p2_lp",
    "probe_nat_p3_lp",
    "probe_self_lp",
    "probe_cached_m15_lp",
    "probe_p1_lp",
    "probe_p2_lp",
    "probe_p3_lp",
    "probe_cached_single_lp",
    "probe_ctrl_single_lp",
)


def _is_hex64(val) -> bool:
    return isinstance(val, str) and bool(HEX64_RE.fullmatch(val))


def collect_shard_paths(paths: list[str | Path]) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            for cand in sorted(p.rglob("*.npz")):
                rp = cand.resolve()
                if rp not in seen:
                    seen.add(rp)
                    found.append(cand)
        elif p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append(p)
        else:
            raise FileNotFoundError(f"path not found: {p}")
    return found


def _shard_display_keys(shard_paths: list[Path]) -> dict[Path, str]:
    """Produce unique human-readable keys for shards even when subdirectories share basenames."""
    if not shard_paths:
        return {}
    resolved = [p.resolve() for p in shard_paths]
    if len(resolved) == 1:
        return {shard_paths[0]: shard_paths[0].name}
    common = Path(os.path.commonpath([str(p.parent) for p in resolved]))
    out: dict[Path, str] = {}
    for orig, res in zip(shard_paths, resolved):
        try:
            rel = res.relative_to(common).as_posix()
        except ValueError:
            rel = str(orig)
        out[orig] = rel
    return out


def verify_shard(shard_path: Path, spec: dict) -> tuple[list[tuple[str, str]], dict]:
    """Verify every structural, numerical, and provenance invariant on one .npz shard.

    Returns (errors, summary) where each error is (REASON_CODE, detail_message).
    """
    errors: list[tuple[str, str]] = []

    def fail(code: str, msg: str):
        errors.append((code, msg))

    gates = spec["gates"]
    tol = float(gates["parityTol"])
    cross_tol = float(gates.get("crossBatchTol", 1e-4))
    max_bytes = int(gates["maxShardBytes"])
    max_seq = int(gates["maxSeqLen"])
    eot = int(spec["eotTokenId"])
    valid_depths = set(int(d) for d in spec["depths"])
    want_ctrl_order = [spec["controllerKinds"][c] for c in spec["channels"]]
    want_single_masks = [1 << c for c in range(len(spec["channels"]))]

    sz = shard_path.stat().st_size
    if sz > max_bytes:
        fail("SHARD_TOO_LARGE", f"{shard_path.name}: {sz} bytes > maxShardBytes={max_bytes}")

    try:
        z = np.load(shard_path, allow_pickle=False)
    except Exception as exc:
        fail("BAD_NPZ", f"{shard_path.name}: {exc}")
        return errors, {}

    if "meta" not in z:
        fail("MISSING_META", f"{shard_path.name}: missing meta")
        return errors, {}
    try:
        meta = json.loads(str(z["meta"]))
    except Exception as exc:
        fail("MISSING_META", f"{shard_path.name}: invalid meta JSON: {exc}")
        return errors, {}

    for k in REQUIRED_META_KEYS:
        if k not in meta:
            fail("MISSING_META", f"missing meta key {k!r}")
    if errors:
        return errors, {"meta": meta}

    if meta["schema"] != SCHEMA:
        fail("BAD_META", f"unexpected schema {meta['schema']!r} != {SCHEMA!r}")
    want_spec_sha = pairs_mod.spec_sha256(spec)
    if meta["spec_sha256"] != want_spec_sha:
        fail("BAD_SPEC_DIGEST", f"spec_sha256 {meta['spec_sha256']} != {want_spec_sha}")
    if meta["channels"] != list(spec["channels"]):
        fail("BAD_META", f"channels {meta['channels']} != {spec['channels']}")
    if meta["controller_kinds"] != dict(spec["controllerKinds"]):
        fail("BAD_META", f"controller_kinds {meta['controller_kinds']} != {spec['controllerKinds']}")
    for digest_key in ("script_sha256", "pairs_sha256"):
        if not _is_hex64(meta[digest_key]):
            fail("BAD_DIGEST", f"meta[{digest_key!r}] is not 64-hex SHA-256")
    if isinstance(meta.get("spec"), dict) and "assumptionClasses" in meta["spec"]:
        fail("LEAKED_ANSWER_KEY", "shard meta.spec contains forbidden assumptionClasses")

    # Validate half & visit range
    half = meta["half"]
    if half not in spec["halves"]:
        fail("BROKEN_LAYER_VS_VISIT", f"unknown half {half!r}")
    else:
        want_v0 = int(spec["halves"][half]["start"])
        want_v1 = int(spec["halves"][half]["end"])
        want_visits = list(range(want_v0, want_v1 + 1))
        if (
            meta["visit_start"] != want_v0
            or meta["visit_end"] != want_v1
            or meta["patched_visits"] != want_visits
        ):
            fail(
                "BROKEN_LAYER_VS_VISIT",
                f"half {half} patched_visits={meta['patched_visits']} != expected {want_visits}",
            )

    # Validate input arrays present and shapes consistent
    for arr_k in REQUIRED_INPUT_ARRAYS:
        if arr_k not in z:
            fail("MISSING_ARRAY", f"missing input array {arr_k!r}")
    if any(c == "MISSING_ARRAY" for c, _ in errors):
        return errors, {"meta": meta}

    orig_ids = z["orig_ids"]
    flip_ids = z["flip_ids"]
    seq_lens = z["seq_lens"]
    fact_pos = z["fact_pos"]
    q1_pred_pos = z["q1_pred_pos"]
    q2_pred_pos = z["q2_pred_pos"]
    orig_ans = z["orig_ans"]
    flip_ans = z["flip_ans"]
    depths = z["depths"]

    N = int(seq_lens.shape[0])
    if N != int(meta["count"]) or N < 1:
        fail("BAD_SHAPE", f"count mismatch: seq_lens.shape={seq_lens.shape}, meta.count={meta['count']}")
        return errors, {"meta": meta}

    # Exact pair-count enforcement against spec.splits[split]
    split_name = str(meta["split"])
    splits_cfg = spec.get("splits", {})
    if split_name not in ("pilot", "bank") or split_name not in splits_cfg:
        fail("BROKEN_COUNT_MISMATCH", f"invalid split {split_name!r} (expected 'pilot' or 'bank')")
    else:
        want_count = int(splits_cfg[split_name])
        if N != want_count:
            fail(
                "BROKEN_COUNT_MISMATCH",
                f"split {split_name!r} has {N} pairs != spec.splits[{split_name!r}]={want_count}",
            )

    if orig_ids.shape != flip_ids.shape or orig_ids.ndim != 2 or orig_ids.shape[0] != N:
        fail("BAD_SHAPE", f"orig_ids/flip_ids shape mismatch: {orig_ids.shape} vs {flip_ids.shape}")
        return errors, {"meta": meta}
    if fact_pos.shape != (N, 2) or q1_pred_pos.shape != (N,) or q2_pred_pos.shape != (N,):
        fail("BAD_SHAPE", "position array shape mismatch")
        return errors, {"meta": meta}

    # Check paired-passage invariants, EOT, and prediction site coordinate invariants.
    missing_eot_count = 0
    wrong_pred_coord_count = 0
    bad_pair_count = 0
    for i in range(N):
        L = int(seq_lens[i])
        if L < 4 or L >= max_seq or L > orig_ids.shape[1]:
            fail("SEQ_TOO_LONG", f"pair {i}: invalid seq_len {L} (maxSeqLen={max_seq})")
            continue
        if int(orig_ids[i, 0]) != eot or int(flip_ids[i, 0]) != eot:
            missing_eot_count += 1
        p1 = int(q1_pred_pos[i])
        p2 = int(q2_pred_pos[i])
        oa = int(orig_ans[i])
        fa = int(flip_ans[i])
        f0, f1 = int(fact_pos[i, 0]), int(fact_pos[i, 1])

        if (
            p2 < 1
            or p2 + 1 >= L
            or int(orig_ids[i, p2]) != int(flip_ids[i, p2])
            or int(orig_ids[i, p2]) == oa
            or int(orig_ids[i, p2 + 1]) != oa
            or int(flip_ids[i, p2 + 1]) != fa
        ):
            wrong_pred_coord_count += 1
            continue

        if oa == fa or int(depths[i]) not in valid_depths:
            bad_pair_count += 1
            continue

        diffs = np.where(orig_ids[i, :L] != flip_ids[i, :L])[0].tolist()
        if (
            diffs != sorted([f0, f1, p2 + 1])
            or int(orig_ids[i, f0]) != oa
            or int(flip_ids[i, f0]) != fa
            or int(orig_ids[i, f1]) != fa
            or int(flip_ids[i, f1]) != oa
            or not (0 < f0 < p1 and 0 < f1 < p1 and p1 + 1 < p2)
            or int(orig_ids[i, p1 + 1]) != int(flip_ids[i, p1 + 1])
        ):
            bad_pair_count += 1

    if missing_eot_count:
        fail("MISSING_EOT", f"{missing_eot_count}/{N} pairs missing EOT={eot} at index 0")
    if wrong_pred_coord_count:
        fail(
            "BROKEN_WRONG_PRED_SITE",
            f"{wrong_pred_coord_count}/{N} pairs have q2_pred_pos not immediately preceding answer token",
        )
    if bad_pair_count:
        fail("BAD_PAIR_INVARIANT", f"{bad_pair_count}/{N} pairs violate counterfactual diff/Q1 invariants")

    # Per-checkpoint verification
    ckpt_names = list(meta["checkpoint_names"])
    if not ckpt_names:
        fail("BAD_META", "empty checkpoint_names")
        return errors, {"meta": meta}

    ckpt_stats = {}
    for cname in ckpt_names:
        prov = meta["checkpoints"].get(cname)
        if not isinstance(prov, dict):
            fail("MISSING_META", f"missing checkpoint provenance for {cname!r}")
            continue
        for dk in ("weights_header_sha256", "config_sha256", "tokenizer_sha256", "runner_sha256", "lib_sha256"):
            if not _is_hex64(prov.get(dk)):
                fail("BAD_DIGEST", f"{cname}: provenance[{dk!r}] is not 64-hex SHA-256")

        missing_k = [k for k in REQUIRED_CKPT_ARRAYS if f"{cname}:{k}" not in z]
        if missing_k:
            fail("MISSING_ARRAY", f"{cname}: missing arrays {missing_k}")
            continue

        pass_lp = z[f"{cname}:pass_lp"]
        pass_top1 = z[f"{cname}:pass_top1"]
        sp_lp = z[f"{cname}:self_patch_lp"]
        sp_top1 = z[f"{cname}:self_patch_top1"]
        arm_lp = z[f"{cname}:arm_lp"]
        arm_top1 = z[f"{cname}:arm_top1"]
        arm_nll = z[f"{cname}:arm_nll"]
        probe_nat_p1 = z[f"{cname}:probe_nat_p1_lp"]
        probe_nat_p2 = z[f"{cname}:probe_nat_p2_lp"]
        probe_nat_p3 = z[f"{cname}:probe_nat_p3_lp"]
        probe_self = z[f"{cname}:probe_self_lp"]
        probe_cached_m15 = z[f"{cname}:probe_cached_m15_lp"]
        probe_p1 = z[f"{cname}:probe_p1_lp"]
        probe_p2 = z[f"{cname}:probe_p2_lp"]
        probe_p3 = z[f"{cname}:probe_p3_lp"]
        probe_cached_single = z[f"{cname}:probe_cached_single_lp"]
        probe_ctrl_single = z[f"{cname}:probe_ctrl_single_lp"]

        expected_shapes = [
            ("pass_lp", pass_lp.shape, (N, 2, 3, 2)),
            ("pass_top1", pass_top1.shape, (N, 2, 3)),
            ("self_patch_lp", sp_lp.shape, (N, 2, 2)),
            ("self_patch_top1", sp_top1.shape, (N, 2)),
            ("arm_lp", arm_lp.shape, (N, 2, 16, 2)),
            ("arm_top1", arm_top1.shape, (N, 2, 16)),
            ("arm_nll", arm_nll.shape, (N, 2, 16)),
            ("probe_nat_p1_lp", probe_nat_p1.shape, (2, 2)),
            ("probe_nat_p2_lp", probe_nat_p2.shape, (2, 2)),
            ("probe_nat_p3_lp", probe_nat_p3.shape, (2, 2)),
            ("probe_self_lp", probe_self.shape, (2, 2)),
            ("probe_cached_m15_lp", probe_cached_m15.shape, (2, 2)),
            ("probe_p1_lp", probe_p1.shape, (2, 2)),
            ("probe_p2_lp", probe_p2.shape, (2, 2)),
            ("probe_p3_lp", probe_p3.shape, (2, 2)),
            ("probe_cached_single_lp", probe_cached_single.shape, (4, 2, 2)),
            ("probe_ctrl_single_lp", probe_ctrl_single.shape, (4, 2, 2)),
        ]
        shape_bad = False
        for nm, got_s, want_s in expected_shapes:
            if got_s != want_s:
                fail("BAD_SHAPE", f"{cname}:{nm} shape {got_s} != {want_s}")
                shape_bad = True
        if shape_bad:
            continue

        for nm, arr in (
            ("pass_lp", pass_lp), ("self_patch_lp", sp_lp), ("arm_lp", arm_lp), ("arm_nll", arm_nll),
            ("probe_nat_p1_lp", probe_nat_p1), ("probe_nat_p2_lp", probe_nat_p2), ("probe_nat_p3_lp", probe_nat_p3),
            ("probe_self_lp", probe_self), ("probe_cached_m15_lp", probe_cached_m15),
            ("probe_p1_lp", probe_p1), ("probe_p2_lp", probe_p2), ("probe_p3_lp", probe_p3),
            ("probe_cached_single_lp", probe_cached_single), ("probe_ctrl_single_lp", probe_ctrl_single),
        ):
            if not np.isfinite(arr).all():
                fail("NON_FINITE", f"{cname}:{nm} contains NaN/Inf")

        untouched_lp = pass_lp[:, :, 2, :]

        # 1. Hook neutrality: self_patch == untouched within parityTol (full batch AND same-batch probe).
        sp_diff = float(np.max(np.abs(sp_lp - untouched_lp)))
        probe_sp_diff = float(np.max(np.abs(probe_self - probe_nat_p3)))
        if sp_diff > tol or probe_sp_diff > tol:
            fail(
                "PARITY_FAIL",
                f"{cname}: self_patch max diff batch={sp_diff:.3e}, probe={probe_sp_diff:.3e} > parityTol={tol:.1e}",
            )

        # 2. Mask 0 == untouched within parityTol.
        m0_diff = float(np.max(np.abs(arm_lp[:, :, 0, :] - untouched_lp)))
        if m0_diff > tol:
            fail("MASK0_MISMATCH", f"{cname}: mask 0 max diff {m0_diff:.3e} > parityTol={tol:.1e}")

        # 3. NLL consistency with arm_lp.
        nll_err_0 = float(np.max(np.abs(arm_nll[:, 0, :] + arm_lp[:, 0, :, 0])))
        nll_err_1 = float(np.max(np.abs(arm_nll[:, 1, :] + arm_lp[:, 1, :, 1])))
        if max(nll_err_0, nll_err_1) > tol:
            fail("NLL_MISMATCH", f"{cname}: arm_nll disagrees with -arm_lp by {max(nll_err_0, nll_err_1):.3e}")

        # 4. Same-batch (B=2) Pass 1/2 invariance and from-scratch vs cached parity at strict parityTol (1e-5).
        p1_same_diff = float(np.max(np.abs(probe_p1 - probe_nat_p1)))
        p2_same_diff = float(np.max(np.abs(probe_p2 - probe_nat_p2)))
        p3_same_diff = float(np.max(np.abs(probe_p3 - probe_cached_m15)))
        pmeta = meta["probe"].get(cname, {})
        st_p1_diff = float(pmeta.get("probe_p1_state_max_diff", float("inf")))
        st_p2_diff = float(pmeta.get("probe_p2_state_max_diff", float("inf")))
        if p1_same_diff > tol or p2_same_diff > tol or st_p1_diff > tol or st_p2_diff > tol:
            fail(
                "BROKEN_LAYER_VS_VISIT",
                f"{cname}: mask-15 Pass-3 patch altered Pass 1/2 "
                f"(same-batch lp diffs p1={p1_same_diff:.3e}, p2={p2_same_diff:.3e}; "
                f"state diffs p1={st_p1_diff:.3e}, p2={st_p2_diff:.3e})",
            )
        if p3_same_diff > tol:
            fail(
                "PROBE_MISMATCH",
                f"{cname}: same-batch 0..47 probe disagrees with cached mask-15 by {p3_same_diff:.3e} > {tol:.1e}",
            )

        # 5. Cross-batch (B=2 probe vs full-batch row 0) consistency at looser crossBatchTol (1e-4).
        cb_p1 = float(np.max(np.abs(probe_nat_p1 - pass_lp[0, :, 0, :])))
        cb_p2 = float(np.max(np.abs(probe_nat_p2 - pass_lp[0, :, 1, :])))
        cb_p3 = float(np.max(np.abs(probe_nat_p3 - pass_lp[0, :, 2, :])))
        cb_cached_m15 = float(np.max(np.abs(probe_cached_m15 - arm_lp[0, :, 15, :])))
        cb_probe_m15 = float(np.max(np.abs(probe_p3 - arm_lp[0, :, 15, :])))
        cb_max = max(cb_p1, cb_p2, cb_p3, cb_cached_m15, cb_probe_m15)
        if cb_max > cross_tol:
            fail(
                "PROBE_MISMATCH",
                f"{cname}: cross-batch probe-vs-full-batch max diff {cb_max:.3e} > crossBatchTol={cross_tol:.1e} "
                f"(p1={cb_p1:.2e}, p2={cb_p2:.2e}, p3={cb_p3:.2e}, m15_cached={cb_cached_m15:.2e}, m15_full={cb_probe_m15:.2e})",
            )

        # 6. Half-block h35 state verification (structurally catches swapped 3A <-> 3B!).
        h35_nat_sha = pmeta.get("untouched_h35_state_sha256")
        h35_probe_sha = pmeta.get("probe_h35_state_sha256")
        h35_cached_sha = pmeta.get("cached_h35_state_sha256")
        h35_probe_diff = float(pmeta.get("probe_h35_state_max_diff", float("nan")))
        h35_cached_diff = float(pmeta.get("cached_h35_state_max_diff", float("nan")))
        if (
            not _is_hex64(h35_nat_sha)
            or not _is_hex64(h35_probe_sha)
            or not _is_hex64(h35_cached_sha)
            or not np.isfinite(h35_probe_diff)
            or not np.isfinite(h35_cached_diff)
        ):
            fail("BROKEN_HALF_SWAP", f"{cname}: missing or invalid h35 probe metadata")
        elif half == "3B":
            if h35_probe_diff > tol or h35_cached_diff > tol:
                fail(
                    "BROKEN_HALF_SWAP",
                    f"{cname}: 3B patch (visits 36..41) altered h35 "
                    f"(probe_diff={h35_probe_diff:.3e}, cached_diff={h35_cached_diff:.3e} > parityTol={tol:.1e})",
                )
        elif half == "3A":
            if (
                h35_probe_diff <= H35_MIN_SHIFT_3A
                or h35_cached_diff <= H35_MIN_SHIFT_3A
                or h35_probe_sha == h35_nat_sha
                or h35_cached_sha == h35_nat_sha
            ):
                fail(
                    "BROKEN_HALF_SWAP",
                    f"{cname}: 3A patch (visits 30..35) failed to change h35 "
                    f"(probe_diff={h35_probe_diff:.3e}, cached_diff={h35_cached_diff:.3e} <= {H35_MIN_SHIFT_3A:.1e})",
                )

        # 7. Single-channel controller probe check (masks 1, 2, 4, 8 -> controllers attn, k, v, mlp).
        if pmeta.get("controller_probe_order") != want_ctrl_order or pmeta.get("single_channel_masks") != want_single_masks:
            fail(
                "BROKEN_CHANNEL_SWAP",
                f"{cname}: controller probe metadata mismatch: order={pmeta.get('controller_probe_order')}, "
                f"masks={pmeta.get('single_channel_masks')}",
            )
        else:
            chan_errs = []
            for c_idx, m_single in enumerate(want_single_masks):
                d_same = float(np.max(np.abs(probe_ctrl_single[c_idx] - probe_cached_single[c_idx])))
                d_cb_ctrl = float(np.max(np.abs(probe_ctrl_single[c_idx] - arm_lp[0, :, m_single, :])))
                d_cb_cached = float(np.max(np.abs(probe_cached_single[c_idx] - arm_lp[0, :, m_single, :])))
                if d_same > tol or d_cb_ctrl > cross_tol or d_cb_cached > cross_tol:
                    chan_errs.append(
                        f"{spec['channels'][c_idx]}(mask={m_single},ctrl={want_ctrl_order[c_idx]}): "
                        f"same={d_same:.2e}, cb_ctrl={d_cb_ctrl:.2e}, cb_cached={d_cb_cached:.2e}"
                    )
            if chan_errs:
                fail("BROKEN_CHANNEL_SWAP", f"{cname}: single-channel controller probe mismatch: {'; '.join(chan_errs)}")

        # 8. Covert wrong-prediction-site detection: untouched top-1 must not predominantly hit post-answer token.
        after_hits = 0
        after_total = 0
        ans_hits = 0
        for i in range(N):
            L = int(seq_lens[i])
            p2 = int(q2_pred_pos[i])
            if p2 + 2 < L:
                post_tok = int(orig_ids[i, p2 + 2])
                if post_tok != int(orig_ans[i]) and post_tok != int(flip_ans[i]):
                    after_total += 2
                    after_hits += int(int(pass_top1[i, 0, 2]) == post_tok)
                    after_hits += int(int(pass_top1[i, 1, 2]) == post_tok)
            ans_hits += int(int(pass_top1[i, 0, 2]) == int(orig_ans[i]))
            ans_hits += int(int(pass_top1[i, 1, 2]) == int(flip_ans[i]))
        after_rate = after_hits / max(after_total, 1)
        ans_rate = ans_hits / (2 * N)
        if after_total > 0 and after_rate >= 0.5 and after_rate > ans_rate:
            fail(
                "BROKEN_WRONG_PRED_SITE",
                f"{cname}: untouched top-1 hits post-answer token {after_rate:.2%} vs answer {ans_rate:.2%} "
                "(scored pred_pos + 1 instead of pred_pos)",
            )

        # 9. Bidirectional patch activity: check orig<-flip (dir 0) AND flip<-orig (dir 1) SEPARATELY!
        margin_o = untouched_lp[:, 0, 0] - untouched_lp[:, 0, 1]
        margin_f = untouched_lp[:, 1, 1] - untouched_lp[:, 1, 0]
        nontriv_0 = int((margin_o > 0.0).sum())
        nontriv_1 = int((margin_f > 0.0).sum())
        m15_diff_0 = float(np.max(np.abs(arm_lp[:, 0, 15, :] - untouched_lp[:, 0, :])))
        m15_diff_1 = float(np.max(np.abs(arm_lp[:, 1, 15, :] - untouched_lp[:, 1, :])))
        dead_0 = nontriv_0 > 0 and m15_diff_0 <= tol
        dead_1 = nontriv_1 > 0 and m15_diff_1 <= tol
        if dead_0 and dead_1:
            fail(
                "BROKEN_HIDDEN_RECOMPUTE",
                f"{cname}: mask 15 equals untouched in both directions "
                f"(dir0={m15_diff_0:.3e} on {nontriv_0} pairs, dir1={m15_diff_1:.3e} on {nontriv_1} pairs)",
            )
        elif dead_0 or dead_1:
            which = "orig<-flip (dir 0)" if dead_0 else "flip<-orig (dir 1)"
            fail(
                "BROKEN_ASYMMETRIC_PATCH",
                f"{cname}: {which} unpatched under mask 15 "
                f"(dir0={m15_diff_0:.3e}, dir1={m15_diff_1:.3e})",
            )

        distinct_0 = len({tuple(np.round(arm_lp[:, 0, m, :].ravel(), 4).tolist()) for m in range(16)})
        distinct_1 = len({tuple(np.round(arm_lp[:, 1, m, :].ravel(), 4).tolist()) for m in range(16)})
        if distinct_0 < 2 and distinct_1 < 2:
            fail("MASKS_COLLAPSED", f"{cname}: all 16 masks produced identical log-probs in both directions")
        elif distinct_0 < 2 or distinct_1 < 2:
            fail(
                "BROKEN_ASYMMETRIC_PATCH",
                f"{cname}: masks collapsed in one direction (distinct dir0={distinct_0}, dir1={distinct_1})",
            )

        nat_ok = (pass_top1[:, 0, 2] == orig_ans) & (pass_top1[:, 1, 2] == flip_ans)
        stale_ok = (arm_top1[:, 0, 15] == orig_ans) & (arm_top1[:, 1, 15] == flip_ans)
        ckpt_stats[cname] = dict(
            n=N,
            native_paired_acc=float(nat_ok.mean()),
            stale_paired_acc=float(stale_ok.mean()),
            stale_drop=float(nat_ok.mean() - stale_ok.mean()),
            self_patch_max_diff=sp_diff,
            mask0_max_diff=m0_diff,
            mask15_max_diff_dir0=m15_diff_0,
            mask15_max_diff_dir1=m15_diff_1,
            cross_batch_max_diff=cb_max,
            h35_probe_max_diff=h35_probe_diff,
            distinct_masks_dir0=distinct_0,
            distinct_masks_dir1=distinct_1,
        )

    return errors, dict(meta=meta, stats=ckpt_stats)


def verify_shard_set(
    shard_paths: list[Path],
    spec: dict,
    required_checkpoints: tuple[str, ...] = REQUIRED_CHECKPOINTS,
) -> tuple[bool, dict]:
    """Verify every shard individually AND cross-shard coverage (both halves & both checkpoints)."""
    if not shard_paths:
        return False, dict(passed=False, reason="NO_SHARDS", errors={}, set_errors=[("NO_SHARDS", "no .npz shards found")])

    disp = _shard_display_keys(shard_paths)
    per_shard_errors: dict[str, list[tuple[str, str]]] = {}
    set_errors: list[tuple[str, str]] = []
    summaries: list[tuple[str, Path, dict]] = []

    for p in shard_paths:
        key = disp[p]
        errs, summ = verify_shard(p, spec)
        if errs:
            per_shard_errors[key] = errs
        if summ:
            summaries.append((key, p, summ))

    # Cross-shard coverage & input-parity checks
    halves_expected = set(spec["halves"].keys())
    seen_halves: dict[tuple[str, str], set[str]] = {}
    seen_ckpts: dict[tuple[str, str, str], set[str]] = {}
    first_input_shard: dict[tuple[str, str, str], tuple[str, Path]] = {}

    for key, p, summ in summaries:
        meta = summ.get("meta")
        if not isinstance(meta, dict) or not all(k in meta for k in ("split", "wording", "half", "checkpoint_names")):
            continue
        sw = (str(meta["split"]), str(meta["wording"]))
        h = str(meta["half"])
        swh = (sw[0], sw[1], h)
        seen_halves.setdefault(sw, set()).add(h)
        ckset = seen_ckpts.setdefault(swh, set())
        for cname in meta["checkpoint_names"]:
            if cname in ckset:
                set_errors.append(("DUPLICATE_SHARD", f"duplicate checkpoint {cname!r} for {swh} ({key})"))
            ckset.add(cname)

        if swh not in first_input_shard:
            first_input_shard[swh] = (key, p)
        elif key not in per_shard_errors and first_input_shard[swh][0] not in per_shard_errors:
            ref_key, ref_path = first_input_shard[swh]
            z_ref = np.load(ref_path, allow_pickle=False)
            z_cur = np.load(p, allow_pickle=False)
            for arr_k in REQUIRED_INPUT_ARRAYS:
                if not np.array_equal(z_ref[arr_k], z_cur[arr_k]):
                    set_errors.append(
                        ("INPUT_MISMATCH", f"{key} input array {arr_k!r} differs from {ref_key} for {swh}")
                    )
                    break

    for sw, hs in sorted(seen_halves.items()):
        missing_h = sorted(halves_expected - hs)
        if missing_h:
            set_errors.append(("BROKEN_MISSING_HALF", f"{sw}: missing halves {missing_h}"))

    req_set = set(required_checkpoints)
    for swh, ckset in sorted(seen_ckpts.items()):
        missing_c = sorted(req_set - ckset)
        if missing_c:
            set_errors.append(
                ("BROKEN_MISSING_CHECKPOINT", f"{swh}: missing required checkpoints {missing_c} (found {sorted(ckset)})")
            )

    passed = (not per_shard_errors) and (not set_errors)
    return passed, dict(
        passed=passed,
        per_shard_errors=per_shard_errors,
        set_errors=set_errors,
        summaries=[(k, s) for k, _, s in summaries],
    )


def evaluate_gate0(shard_paths: list[Path], spec: dict) -> tuple[bool, dict]:
    """Verify all pilot shards (both halves & both base/post) and evaluate Gate 0 thresholds from spec."""
    ok, vrep = verify_shard_set(shard_paths, spec, required_checkpoints=REQUIRED_CHECKPOINTS)
    if not ok:
        codes = sorted(
            {c for errs in vrep["per_shard_errors"].values() for c, _ in errs}
            | {c for c, _ in vrep["set_errors"]}
        )
        return False, dict(
            passed=False,
            reason=codes[0] if len(codes) == 1 else "INTEGRITY_ERRORS",
            codes=codes,
            errors=vrep["per_shard_errors"],
            set_errors=vrep["set_errors"],
        )

    dev_wordings = set(spec["wordings"]["dev"])
    halves = list(spec["halves"].keys())

    by_ckpt_half: dict[tuple[str, str], list[dict]] = {}
    seen_whc: set[tuple[str, str, str]] = set()
    for _, summ in vrep["summaries"]:
        m = summ["meta"]
        w, h = m["wording"], m["half"]
        if w not in dev_wordings:
            continue
        for cname, st in summ["stats"].items():
            seen_whc.add((w, h, cname))
            by_ckpt_half.setdefault((cname, h), []).append(st)

    missing_whc = [
        (w, h, c)
        for w in sorted(dev_wordings)
        for h in halves
        for c in REQUIRED_CHECKPOINTS
        if (w, h, c) not in seen_whc
    ]
    if missing_whc:
        return False, dict(passed=False, reason="MISSING_DEV_SHARDS", missing=missing_whc)

    report: dict[str, dict] = {}
    for cname in sorted({k[0] for k in by_ckpt_half}):
        report[cname] = {}
        for h in halves:
            rows = by_ckpt_half.get((cname, h), [])
            tot_n = sum(r["n"] for r in rows)
            nat = sum(r["native_paired_acc"] * r["n"] for r in rows) / max(tot_n, 1)
            stale = sum(r["stale_paired_acc"] * r["n"] for r in rows) / max(tot_n, 1)
            report[cname][h] = dict(n=tot_n, native_paired_acc=nat, stale_paired_acc=stale, stale_drop=nat - stale)

    min_acc = float(spec["gates"]["minBaseAcc"])
    min_drop = float(spec["gates"]["minStaleDrop"])
    base_rep = report.get("base", {})
    post_rep = report.get("post", {})
    if not base_rep or not post_rep:
        return False, dict(passed=False, reason="BROKEN_MISSING_CHECKPOINT", report=report)

    base_nat = min(v["native_paired_acc"] for v in base_rep.values())
    base_max_drop = max(v["stale_drop"] for v in base_rep.values())
    passed = (base_nat >= min_acc) and (base_max_drop >= min_drop)
    return passed, dict(
        passed=passed,
        thresholds=dict(minBaseAcc=min_acc, minStaleDrop=min_drop),
        base_native_paired_acc=base_nat,
        base_max_stale_drop=base_max_drop,
        by_checkpoint=report,
    )


# --------------------------------------------------------------------------- Independent valid builder for --selftest
def _write_independent_valid_shards(out_dir: Path, spec: dict) -> list[Path]:
    """Second completely independent synthetic shard builder (does not import measure.py)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    passages = pairs_mod._import_passages()
    wt = pairs_mod.WordTokenizer.from_wordings(passages.WORDINGS)
    w = spec["wordings"]["dev"][0]
    eot = int(spec["eotTokenId"])
    N = int(spec["splits"]["pilot"])
    rows = pairs_mod.generate_pairs(wt.encode_ids, w, N, spec, wordings_map=passages.WORDINGS)
    max_t = max(len(r["orig_ids"]) + 1 for r in rows)

    orig_ids = np.full((N, max_t), -1, dtype=np.int32)
    flip_ids = np.full((N, max_t), -1, dtype=np.int32)
    seq_lens = np.zeros(N, dtype=np.int32)
    fact_pos = np.zeros((N, 2), dtype=np.int32)
    q1_pred_pos = np.zeros(N, dtype=np.int32)
    q2_pred_pos = np.zeros(N, dtype=np.int32)
    orig_ans = np.zeros(N, dtype=np.int32)
    flip_ans = np.zeros(N, dtype=np.int32)
    depths = np.zeros(N, dtype=np.int32)
    for i, r in enumerate(rows):
        o = [eot] + r["orig_ids"]
        f = [eot] + r["flip_ids"]
        orig_ids[i, :len(o)] = o
        flip_ids[i, :len(f)] = f
        seq_lens[i] = len(o)
        fact_pos[i] = [r["fact_pos"][0] + 1, r["fact_pos"][1] + 1]
        q1_pred_pos[i] = r["scored"][0]
        q2_pred_pos[i] = r["scored"][1]
        orig_ans[i] = r["orig_ans"]
        flip_ans[i] = r["flip_ans"]
        depths[i] = r["depth"]

    base_arrays = dict(
        orig_ids=orig_ids, flip_ids=flip_ids, seq_lens=seq_lens,
        fact_pos=fact_pos, q1_pred_pos=q1_pred_pos, q2_pred_pos=q2_pred_pos,
        orig_ans=orig_ans, flip_ans=flip_ans, depths=depths,
    )
    hex64 = lambda s: hashlib.sha256(s.encode()).hexdigest()
    ctrl_order = [spec["controllerKinds"][c] for c in spec["channels"]]
    written: list[Path] = []

    for h, hcfg in spec["halves"].items():
        v0, v1 = int(hcfg["start"]), int(hcfg["end"])
        arrays = dict(base_arrays)
        provs = {}
        probe = {}
        for cname in REQUIRED_CHECKPOINTS:
            pass_lp = np.zeros((N, 2, 3, 2), dtype=np.float32)
            pass_top1 = np.zeros((N, 2, 3), dtype=np.int32)
            arm_lp = np.zeros((N, 2, 16, 2), dtype=np.float32)
            arm_top1 = np.zeros((N, 2, 16), dtype=np.int32)
            arm_nll = np.zeros((N, 2, 16), dtype=np.float32)
            ch_weights = [0.38, 0.14, 0.11, 0.37] if h == "3A" else [0.24, 0.30, 0.26, 0.20]
            for i in range(N):
                pass_lp[i, 0, 0] = [-1.2, -1.5]; pass_lp[i, 1, 0] = [-1.5, -1.2]
                pass_lp[i, 0, 1] = [-0.5, -2.5]; pass_lp[i, 1, 1] = [-2.5, -0.5]
                pass_lp[i, 0, 2] = [-0.15, -3.5]; pass_lp[i, 1, 2] = [-3.5, -0.15]
                pass_top1[i, 0, :] = orig_ans[i]
                pass_top1[i, 1, :] = flip_ans[i]
                for m in range(16):
                    stale_w = sum(ch_weights[c] for c in range(4) if (m >> c) & 1)
                    lp_true = -0.15 - 2.4 * stale_w
                    lp_alt = -3.5 + 3.0 * stale_w
                    arm_lp[i, 0, m] = [lp_true, lp_alt]
                    arm_lp[i, 1, m] = [lp_alt, lp_true]
                    arm_top1[i, 0, m] = orig_ans[i] if lp_true >= lp_alt else flip_ans[i]
                    arm_top1[i, 1, m] = flip_ans[i] if lp_true >= lp_alt else orig_ans[i]
                    arm_nll[i, 0, m] = -lp_true
                    arm_nll[i, 1, m] = -lp_true

            single = np.stack([arm_lp[0, :, 1 << c, :] for c in range(4)], axis=0).astype(np.float32)
            arrays[f"{cname}:pass_lp"] = pass_lp
            arrays[f"{cname}:pass_top1"] = pass_top1
            arrays[f"{cname}:self_patch_lp"] = pass_lp[:, :, 2, :].copy()
            arrays[f"{cname}:self_patch_top1"] = pass_top1[:, :, 2].copy()
            arrays[f"{cname}:arm_lp"] = arm_lp
            arrays[f"{cname}:arm_top1"] = arm_top1
            arrays[f"{cname}:arm_nll"] = arm_nll
            arrays[f"{cname}:probe_nat_p1_lp"] = pass_lp[0, :, 0, :].copy()
            arrays[f"{cname}:probe_nat_p2_lp"] = pass_lp[0, :, 1, :].copy()
            arrays[f"{cname}:probe_nat_p3_lp"] = pass_lp[0, :, 2, :].copy()
            arrays[f"{cname}:probe_self_lp"] = pass_lp[0, :, 2, :].copy()
            arrays[f"{cname}:probe_cached_m15_lp"] = arm_lp[0, :, 15, :].copy()
            arrays[f"{cname}:probe_p1_lp"] = pass_lp[0, :, 0, :].copy()
            arrays[f"{cname}:probe_p2_lp"] = pass_lp[0, :, 1, :].copy()
            arrays[f"{cname}:probe_p3_lp"] = arm_lp[0, :, 15, :].copy()
            arrays[f"{cname}:probe_cached_single_lp"] = single.copy()
            arrays[f"{cname}:probe_ctrl_single_lp"] = single.copy()

            provs[cname] = dict(
                name=cname, mode="independent-selftest",
                weights_header_sha256=hex64(f"ind-w-{cname}"),
                weights_bytes=1024,
                config_sha256=hex64("ind-cfg"),
                tokenizer_sha256=hex64("ind-tok"),
                runner_sha256=hex64("ind-run"),
                lib_sha256=hex64("ind-lib"),
            )
            h35_nat_h = hex64(f"h35-nat-{cname}")
            h35_patched_h = hex64(f"h35-3a-patched-{cname}") if h == "3A" else h35_nat_h
            h35_diff = 0.42 if h == "3A" else 0.0
            probe[cname] = dict(
                untouched_p1_state_sha256=hex64(f"p1-{cname}"),
                untouched_p2_state_sha256=hex64(f"p2-{cname}"),
                untouched_h35_state_sha256=h35_nat_h,
                probe_p1_state_sha256=hex64(f"p1-{cname}"),
                probe_p2_state_sha256=hex64(f"p2-{cname}"),
                probe_h35_state_sha256=h35_patched_h,
                cached_h35_state_sha256=h35_patched_h,
                probe_p1_state_max_diff=0.0,
                probe_p2_state_max_diff=0.0,
                probe_h35_state_max_diff=h35_diff,
                probe_h35_state_l2_diff=h35_diff * 4.0,
                cached_h35_state_max_diff=h35_diff,
                controller_probe_order=ctrl_order,
                single_channel_masks=[1, 2, 4, 8],
            )

        meta = dict(
            schema=SCHEMA,
            spec_sha256=pairs_mod.spec_sha256(spec),
            spec=spec,
            split="pilot",
            wording=w,
            half=h,
            visit_start=v0,
            visit_end=v1,
            patched_visits=list(range(v0, v1 + 1)),
            count=N,
            channels=list(spec["channels"]),
            controller_kinds=dict(spec["controllerKinds"]),
            checkpoint_names=list(REQUIRED_CHECKPOINTS),
            checkpoints=provs,
            probe=probe,
            script_sha256=hex64("ind-script"),
            pairs_sha256=hex64("ind-pairs"),
            elapsed_sec=0.01,
        )
        out_path = out_dir / f"pilot_{w}_{h}.npz"
        np.savez_compressed(out_path, meta=np.array(json.dumps(meta, sort_keys=True)), **arrays)
        written.append(out_path)
    return written


# --------------------------------------------------------------------------- selftest
def selftest() -> dict:
    import measure as measure_mod  # noqa: E402

    spec = pairs_mod.load_spec()
    pilot_n = int(spec["splits"]["pilot"])
    results = {}

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 1. Valid combined-checkpoint shards from measure.py pipeline
        valid_dir = root / "valid_flat"
        valid_shards = measure_mod.run_synthetic_shards(valid_dir, spec, count=pilot_n, split_name="pilot")
        passed, g0 = evaluate_gate0(valid_shards, spec)
        assert passed, f"Gate 0 failed on valid synthetic shards: {g0}"
        results["valid_measure_gate0"] = dict(
            passed=passed,
            base_acc=round(g0["base_native_paired_acc"], 4),
            base_max_drop=round(g0["base_max_stale_drop"], 4),
        )

        # 2. Valid per-checkpoint subdir layout (matching bank.nix & pilot.nix!)
        sub_dir = root / "valid_subdirs"
        sub_shards = measure_mod.run_synthetic_shards(
            sub_dir, spec, count=pilot_n, split_name="pilot", per_checkpoint_subdirs=True
        )
        passed_sub, g0_sub = evaluate_gate0(collect_shard_paths([sub_dir]), spec)
        assert passed_sub, f"Gate 0 failed on valid per-checkpoint subdirs: {g0_sub}"
        results["valid_per_ckpt_subdirs_ok"] = len(sub_shards) == 8

        # 3. Second completely independent valid synthetic implementation
        ind_shards = _write_independent_valid_shards(root / "independent", spec)
        ind_ok, ind_rep = verify_shard_set(ind_shards, spec)
        assert ind_ok, f"independent valid shards rejected: {ind_rep}"
        results["independent_valid_ok"] = True

        # 4. Realistic batch-size FP rounding noise (2.5e-5 > parityTol=1e-5, < crossBatchTol=1e-4) MUST PASS
        noise_dir = root / "batch_noise_ok"
        noise_shards = measure_mod.run_synthetic_shards(
            noise_dir, spec, wordings=[spec["wordings"]["dev"][0]], count=pilot_n,
            split_name="pilot", bug_mode="batch_rounding_noise",
        )
        noise_ok, noise_rep = verify_shard_set(noise_shards, spec)
        assert noise_ok, f"realistic 2.5e-5 batch-rounding noise falsely rejected: {noise_rep}"
        results["batch_rounding_noise_ok"] = True

        # 5. All 12+ broken variants (original 6 + all 6 Opus variants + bad_spec_digest)
        w0 = [spec["wordings"]["dev"][0]]
        mutants = [
            # Original 6
            ("layer_vs_visit", "BROKEN_LAYER_VS_VISIT", pilot_n),
            ("hidden_recompute", "BROKEN_HIDDEN_RECOMPUTE", pilot_n),
            ("wrong_pred_site_coord", "BROKEN_WRONG_PRED_SITE", pilot_n),
            ("wrong_pred_site_slice", "BROKEN_WRONG_PRED_SITE", pilot_n),
            ("missing_eot", "MISSING_EOT", pilot_n),
            ("parity_break", "PARITY_FAIL", pilot_n),
            # 6 Opus-found variants + batch-rounding excess
            ("asymmetric_unpatched_flip", "BROKEN_ASYMMETRIC_PATCH", pilot_n),
            ("swapped_3a_3b", "BROKEN_HALF_SWAP", pilot_n),
            ("swapped_q_mlp", "BROKEN_CHANNEL_SWAP", pilot_n),
            ("short_count", "BROKEN_COUNT_MISMATCH", 4),
            ("missing_post", "BROKEN_MISSING_CHECKPOINT", pilot_n),
            ("cross_batch_excess", "PROBE_MISMATCH", pilot_n),
            ("bad_spec_digest", "BAD_SPEC_DIGEST", pilot_n),
        ]
        caught = {}
        for bug_name, want_code, cnt in mutants:
            mdir = root / f"mut_{bug_name}"
            mode_arg = None if bug_name == "short_count" else bug_name
            mshards = measure_mod.run_synthetic_shards(
                mdir, spec, wordings=w0, count=cnt, split_name="pilot", bug_mode=mode_arg
            )
            ok_m, rep_m = verify_shard_set(mshards, spec)
            codes = sorted(
                {c for errs in rep_m["per_shard_errors"].values() for c, _ in errs}
                | {c for c, _ in rep_m["set_errors"]}
            )
            assert not ok_m and want_code in codes, (
                f"mutant {bug_name!r}: expected {want_code}, got ok={ok_m}, codes={codes} ({rep_m})"
            )
            caught[bug_name] = codes
        results["mutants_caught"] = caught
        results["n_mutants_caught"] = len(caught)

    return results


def main(argv: list[str]):
    if "--selftest" in argv:
        info = selftest()
        print("check selftest ok:", json.dumps(info))
        return

    spec_path = None
    gate0 = False
    pos = []
    i = 0
    while i < len(argv):
        if argv[i] == "--spec":
            spec_path = argv[i + 1]
            i += 2
        elif argv[i] == "--gate0":
            gate0 = True
            i += 1
        else:
            pos.append(argv[i])
            i += 1
    assert pos, __doc__
    spec = pairs_mod.load_spec(spec_path)
    shards = collect_shard_paths(pos)
    assert shards, f"no .npz shards found under {pos}"

    if gate0:
        passed, rep = evaluate_gate0(shards, spec)
        print(json.dumps(rep, indent=2))
        sys.exit(0 if passed else 1)

    ok, rep = verify_shard_set(shards, spec)
    for key, summ in rep["summaries"]:
        errs = rep["per_shard_errors"].get(key)
        if errs:
            print(f"FAIL {key}:", errs)
        else:
            print(f"OK   {key}:", json.dumps(summ["stats"]))
    if rep["set_errors"]:
        print("FAIL SET:", rep["set_errors"])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main(sys.argv[1:])
