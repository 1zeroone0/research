#!/usr/bin/env python3
"""Deterministic offline verifier and Gate 0 evaluator for the invalidation progression.

Reads exact constants from spec.json (or spec.nix fallback) — never hardcodes thresholds.

Usage:
  check.py --selftest
  check.py [--spec SPEC.json] [--gate0] PATH [PATH...]
"""
from __future__ import annotations

import hashlib
import json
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
    "probe_p1_lp",
    "probe_p2_lp",
    "probe_p3_lp",
)


def _is_hex64(val) -> bool:
    return isinstance(val, str) and bool(HEX64_RE.fullmatch(val))


def collect_shard_paths(paths: list[str | Path]) -> list[Path]:
    found: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            found.extend(sorted(p.rglob("*.npz")))
        elif p.is_file():
            found.append(p)
        else:
            raise FileNotFoundError(f"path not found: {p}")
    return found


def verify_shard(shard_path: Path, spec: dict) -> tuple[list[tuple[str, str]], dict]:
    """Verify every structural, numerical, and provenance invariant on one .npz shard.

    Returns (errors, summary) where each error is (REASON_CODE, detail_message).
    """
    errors: list[tuple[str, str]] = []

    def fail(code: str, msg: str):
        errors.append((code, msg))

    gates = spec["gates"]
    tol = float(gates["parityTol"])
    max_bytes = int(gates["maxShardBytes"])
    max_seq = int(gates["maxSeqLen"])
    eot = int(spec["eotTokenId"])
    valid_depths = set(int(d) for d in spec["depths"])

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
    for digest_key in ("script_sha256", "pairs_sha256"):
        if not _is_hex64(meta[digest_key]):
            fail("BAD_DIGEST", f"meta[{digest_key!r}] is not 64-hex SHA-256")

    # Validate half & visit range (physical-layer vs visit guard #1)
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
        probe_p1 = z[f"{cname}:probe_p1_lp"]
        probe_p2 = z[f"{cname}:probe_p2_lp"]
        probe_p3 = z[f"{cname}:probe_p3_lp"]

        expected_shapes = [
            ("pass_lp", pass_lp.shape, (N, 2, 3, 2)),
            ("pass_top1", pass_top1.shape, (N, 2, 3)),
            ("self_patch_lp", sp_lp.shape, (N, 2, 2)),
            ("self_patch_top1", sp_top1.shape, (N, 2)),
            ("arm_lp", arm_lp.shape, (N, 2, 16, 2)),
            ("arm_top1", arm_top1.shape, (N, 2, 16)),
            ("arm_nll", arm_nll.shape, (N, 2, 16)),
            ("probe_p1_lp", probe_p1.shape, (2, 2)),
            ("probe_p2_lp", probe_p2.shape, (2, 2)),
            ("probe_p3_lp", probe_p3.shape, (2, 2)),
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
            ("probe_p1_lp", probe_p1), ("probe_p2_lp", probe_p2), ("probe_p3_lp", probe_p3),
        ):
            if not np.isfinite(arr).all():
                fail("NON_FINITE", f"{cname}:{nm} contains NaN/Inf")

        untouched_lp = pass_lp[:, :, 2, :]

        # 1. Hook neutrality: self_patch == untouched within parityTol (both orig and flip).
        sp_diff = float(np.max(np.abs(sp_lp - untouched_lp)))
        if sp_diff > tol:
            fail("PARITY_FAIL", f"{cname}: self_patch max diff {sp_diff:.3e} > parityTol={tol:.1e}")

        # 2. Mask 0 == untouched within parityTol.
        m0_diff = float(np.max(np.abs(arm_lp[:, :, 0, :] - untouched_lp)))
        if m0_diff > tol:
            fail("MASK0_MISMATCH", f"{cname}: mask 0 max diff {m0_diff:.3e} > parityTol={tol:.1e}")

        # 3. NLL consistency with arm_lp.
        nll_err_0 = float(np.max(np.abs(arm_nll[:, 0, :] + arm_lp[:, 0, :, 0])))
        nll_err_1 = float(np.max(np.abs(arm_nll[:, 1, :] + arm_lp[:, 1, :, 1])))
        if max(nll_err_0, nll_err_1) > tol:
            fail("NLL_MISMATCH", f"{cname}: arm_nll disagrees with -arm_lp by {max(nll_err_0, nll_err_1):.3e}")

        # 4. Physical-layer-vs-visit check via Pass 1 / Pass 2 invariance under mask == 15 probe.
        p1_diff = float(np.max(np.abs(probe_p1 - pass_lp[0, :, 0, :])))
        p2_diff = float(np.max(np.abs(probe_p2 - pass_lp[0, :, 1, :])))
        p3_diff = float(np.max(np.abs(probe_p3 - arm_lp[0, :, 15, :])))
        pmeta = meta["probe"].get(cname, {})
        st_p1_diff = float(pmeta.get("probe_p1_state_max_diff", float("inf")))
        st_p2_diff = float(pmeta.get("probe_p2_state_max_diff", float("inf")))
        if p1_diff > tol or p2_diff > tol or st_p1_diff > tol or st_p2_diff > tol:
            fail(
                "BROKEN_LAYER_VS_VISIT",
                f"{cname}: mask-15 Pass-3 patch altered Pass 1/2 "
                f"(lp diffs p1={p1_diff:.3e}, p2={p2_diff:.3e}; state diffs p1={st_p1_diff:.3e}, p2={st_p2_diff:.3e})",
            )
        if p3_diff > tol:
            fail("PROBE_MISMATCH", f"{cname}: full 0..47 probe disagrees with cached mask-15 by {p3_diff:.3e}")

        # 5. Covert wrong-prediction-site detection: if untouched top-1 predominantly predicts the post-answer
        #    token (seq[q2_pred_pos + 2], e.g. '.') instead of orig_ans / flip_ans, logits were sliced at pred_pos + 1!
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

        # 6. Hidden-recompute & non-vacuity check: on non-trivial separated pairs, mask 15 must differ from untouched.
        margin_o = untouched_lp[:, 0, 0] - untouched_lp[:, 0, 1]
        margin_f = untouched_lp[:, 1, 1] - untouched_lp[:, 1, 0]
        nontrivial = (margin_o > 0.0) & (margin_f > 0.0)
        m15_diff = float(np.max(np.abs(arm_lp[:, :, 15, :] - untouched_lp)))
        if int(nontrivial.sum()) > 0 and m15_diff <= tol:
            fail(
                "BROKEN_HIDDEN_RECOMPUTE",
                f"{cname}: mask 15 equals untouched (max diff {m15_diff:.3e}) on {int(nontrivial.sum())} separated pairs",
            )
        distinct_masks = len({tuple(np.round(arm_lp[:, :, m, :].ravel(), 4).tolist()) for m in range(16)})
        if distinct_masks < 2:
            fail("MASKS_COLLAPSED", f"{cname}: all 16 masks produced identical log-probs")

        # Paired accuracy stats
        nat_ok = (pass_top1[:, 0, 2] == orig_ans) & (pass_top1[:, 1, 2] == flip_ans)
        stale_ok = (arm_top1[:, 0, 15] == orig_ans) & (arm_top1[:, 1, 15] == flip_ans)
        ckpt_stats[cname] = dict(
            n=N,
            native_paired_acc=float(nat_ok.mean()),
            stale_paired_acc=float(stale_ok.mean()),
            stale_drop=float(nat_ok.mean() - stale_ok.mean()),
            self_patch_max_diff=sp_diff,
            mask0_max_diff=m0_diff,
            mask15_max_diff=m15_diff,
            distinct_masks=distinct_masks,
        )

    return errors, dict(meta=meta, stats=ckpt_stats)


def evaluate_gate0(shard_paths: list[Path], spec: dict) -> tuple[bool, dict]:
    """Verify all pilot shards and evaluate Gate 0 acceptance thresholds from spec."""
    all_errors: dict[str, list[tuple[str, str]]] = {}
    summaries = []
    for p in shard_paths:
        errs, summ = verify_shard(p, spec)
        if errs:
            all_errors[p.name] = errs
        if summ:
            summaries.append((p.name, summ))

    if all_errors:
        return False, dict(passed=False, reason="INTEGRITY_ERRORS", errors=all_errors)

    dev_wordings = set(spec["wordings"]["dev"])
    halves = list(spec["halves"].keys())

    # Aggregate paired accuracy & stale drop across dev wordings per (checkpoint, half)
    by_ckpt_half: dict[tuple[str, str], list[dict]] = {}
    seen_pairs: set[tuple[str, str]] = set()
    for fname, summ in summaries:
        m = summ["meta"]
        w, h = m["wording"], m["half"]
        if w not in dev_wordings:
            continue
        seen_pairs.add((w, h))
        for cname, st in summ["stats"].items():
            by_ckpt_half.setdefault((cname, h), []).append(st)

    missing_wh = [(w, h) for w in sorted(dev_wordings) for h in halves if (w, h) not in seen_pairs]
    if missing_wh:
        return False, dict(passed=False, reason="MISSING_DEV_SHARDS", missing=missing_wh)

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
    if not base_rep:
        return False, dict(passed=False, reason="MISSING_BASE", report=report)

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
def _write_independent_valid_shard(out_path: Path, spec: dict):
    """Second completely independent synthetic shard builder (does not import measure.py)."""
    passages = pairs_mod._import_passages()
    wt = pairs_mod.WordTokenizer.from_wordings(passages.WORDINGS)
    w = spec["wordings"]["dev"][0]
    h = "3A"
    v0, v1 = int(spec["halves"][h]["start"]), int(spec["halves"][h]["end"])
    eot = int(spec["eotTokenId"])
    rows = pairs_mod.generate_pairs(wt.encode_ids, w, 6, spec, wordings_map=passages.WORDINGS)
    N = len(rows)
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

    arrays = dict(
        orig_ids=orig_ids, flip_ids=flip_ids, seq_lens=seq_lens,
        fact_pos=fact_pos, q1_pred_pos=q1_pred_pos, q2_pred_pos=q2_pred_pos,
        orig_ans=orig_ans, flip_ans=flip_ans, depths=depths,
    )
    hex64 = lambda s: hashlib.sha256(s.encode()).hexdigest()
    provs = {}
    probe = {}
    for cname in ("base", "post"):
        pass_lp = np.zeros((N, 2, 3, 2), dtype=np.float32)
        pass_top1 = np.zeros((N, 2, 3), dtype=np.int32)
        arm_lp = np.zeros((N, 2, 16, 2), dtype=np.float32)
        arm_top1 = np.zeros((N, 2, 16), dtype=np.int32)
        arm_nll = np.zeros((N, 2, 16), dtype=np.float32)
        for i in range(N):
            # Pass 1 weak, Pass 2 moderate, Pass 3 strong
            pass_lp[i, 0, 0] = [-1.2, -1.5]; pass_lp[i, 1, 0] = [-1.5, -1.2]
            pass_lp[i, 0, 1] = [-0.5, -2.5]; pass_lp[i, 1, 1] = [-2.5, -0.5]
            pass_lp[i, 0, 2] = [-0.15, -3.5]; pass_lp[i, 1, 2] = [-3.5, -0.15]
            pass_top1[i, 0, :] = orig_ans[i]
            pass_top1[i, 1, :] = flip_ans[i]
            for m in range(16):
                stale_frac = bin(m).count("1") / 4.0
                # Smoothly interpolate from native toward stale answer as more bits are stale
                lp_true = -0.15 - 2.4 * stale_frac
                lp_alt = -3.5 + 3.0 * stale_frac
                arm_lp[i, 0, m] = [lp_true, lp_alt]
                arm_lp[i, 1, m] = [lp_alt, lp_true]
                arm_top1[i, 0, m] = orig_ans[i] if lp_true >= lp_alt else flip_ans[i]
                arm_top1[i, 1, m] = flip_ans[i] if lp_true >= lp_alt else orig_ans[i]
                arm_nll[i, 0, m] = -lp_true
                arm_nll[i, 1, m] = -lp_true
        arrays[f"{cname}:pass_lp"] = pass_lp
        arrays[f"{cname}:pass_top1"] = pass_top1
        arrays[f"{cname}:self_patch_lp"] = pass_lp[:, :, 2, :].copy()
        arrays[f"{cname}:self_patch_top1"] = pass_top1[:, :, 2].copy()
        arrays[f"{cname}:arm_lp"] = arm_lp
        arrays[f"{cname}:arm_top1"] = arm_top1
        arrays[f"{cname}:arm_nll"] = arm_nll
        arrays[f"{cname}:probe_p1_lp"] = pass_lp[0, :, 0, :].copy()
        arrays[f"{cname}:probe_p2_lp"] = pass_lp[0, :, 1, :].copy()
        arrays[f"{cname}:probe_p3_lp"] = arm_lp[0, :, 15, :].copy()
        provs[cname] = dict(
            name=cname, mode="independent-selftest",
            weights_header_sha256=hex64(f"ind-w-{cname}"),
            weights_bytes=1024,
            config_sha256=hex64("ind-cfg"),
            tokenizer_sha256=hex64("ind-tok"),
            runner_sha256=hex64("ind-run"),
            lib_sha256=hex64("ind-lib"),
        )
        probe[cname] = dict(
            untouched_p1_state_sha256=hex64(f"p1-{cname}"),
            untouched_p2_state_sha256=hex64(f"p2-{cname}"),
            probe_p1_state_sha256=hex64(f"p1-{cname}"),
            probe_p2_state_sha256=hex64(f"p2-{cname}"),
            probe_p1_state_max_diff=0.0,
            probe_p2_state_max_diff=0.0,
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
        checkpoint_names=["base", "post"],
        checkpoints=provs,
        probe=probe,
        script_sha256=hex64("ind-script"),
        pairs_sha256=hex64("ind-pairs"),
        elapsed_sec=0.01,
    )
    np.savez_compressed(out_path, meta=np.array(json.dumps(meta, sort_keys=True)), **arrays)


# --------------------------------------------------------------------------- selftest
def selftest() -> dict:
    import measure as measure_mod  # noqa: E402

    spec = pairs_mod.load_spec()
    results = {}

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 1. Valid output from measure.py --selftest pipeline
        valid_dir = root / "valid"
        valid_shards = measure_mod.run_synthetic_shards(valid_dir, spec, count=8, split_name="pilot")
        passed, g0 = evaluate_gate0(valid_shards, spec)
        assert passed, f"Gate 0 failed on valid synthetic shards: {g0}"
        results["valid_measure_gate0"] = dict(
            passed=passed,
            base_acc=round(g0["base_native_paired_acc"], 4),
            base_max_drop=round(g0["base_max_stale_drop"], 4),
        )

        # 2. Second completely independent valid synthetic implementation
        ind_path = root / "independent_valid.npz"
        _write_independent_valid_shard(ind_path, spec)
        errs, _ = verify_shard(ind_path, spec)
        assert not errs, f"independent valid shard rejected: {errs}"
        results["independent_valid_ok"] = True

        # 3. All 3 Astra planted broken variants + bonus structural mutants
        mutants = [
            ("layer_vs_visit", "BROKEN_LAYER_VS_VISIT"),
            ("hidden_recompute", "BROKEN_HIDDEN_RECOMPUTE"),
            ("wrong_pred_site_coord", "BROKEN_WRONG_PRED_SITE"),
            ("wrong_pred_site_slice", "BROKEN_WRONG_PRED_SITE"),
            ("missing_eot", "MISSING_EOT"),
            ("parity_break", "PARITY_FAIL"),
        ]
        caught = {}
        for bug_mode, want_code in mutants:
            mdir = root / f"mut_{bug_mode}"
            mshards = measure_mod.run_synthetic_shards(
                mdir, spec, wordings=[spec["wordings"]["dev"][0]], count=6, split_name="pilot", bug_mode=bug_mode
            )
            errs, _ = verify_shard(mshards[0], spec)
            codes = sorted({c for c, _ in errs})
            assert want_code in codes, f"mutant {bug_mode!r}: expected {want_code}, got {codes} ({errs})"
            caught[bug_mode] = codes
        results["mutants_caught"] = caught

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

    any_err = False
    for p in shards:
        errs, summ = verify_shard(p, spec)
        if errs:
            any_err = True
            print(f"FAIL {p.name}:", errs)
        else:
            print(f"OK   {p.name}:", json.dumps(summ["stats"]))
    sys.exit(1 if any_err else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
