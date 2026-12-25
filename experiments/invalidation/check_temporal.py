#!/usr/bin/env python3
"""Deterministic offline verifier for the 128-pair Dual-Regime Temporal-Refresh Bank (`invalidation-temporal/1`).

Reads exact constants from `spec.json` (or `spec.nix` fallback) — never hardcodes thresholds.
Supports both per-checkpoint output subdirs (`/work/out/<w>-base/`, `/work/out/<w>-post/`)
and flat combined `/work/out/` layouts.

Verifies:
  - Exact shard size, schema, spec digest, provenance digests, and zero leaked answer keys.
  - All 10 input arrays (including `q1_ans`), EOT at index 0, counterfactual diff invariants,
    and prediction-site coordinate + top-1 alignment.
  - Hook neutrality (`self_patch == nat_p3` within `parityTol`).
  - Exact two-endpoint conservation on Regime 1 (`age_joint` mask 0 == `nat_p3` AND mask 15 == `nat_p2`).
  - Exact endpoint conservation on Regime 2 (`cf_m2_joint` mask 0 == `nat_p3`).
  - NLL consistency (`age_nll == -age_lp`, `cfm2_nll == -cfm2_lp`) across both directions.
  - Independent `B=2` controller-name channel probe (`probe_ctrl_age_lp == probe_cached_age_lp` within
    `parityTol`, plus cross-batch consistency against full-batch row 0 within `crossBatchTol`).
  - Bidirectional patch activity on both `orig<-flip` and `flip<-orig` separately.
  - Cross-shard coverage (both `base` and `post` per `(split, wording)`, identical inputs across checkpoints)
    and optional `--forbid-holdout` isolation guard for `dev.bank`.

Usage:
  check_temporal.py --selftest
  check_temporal.py [--spec SPEC.json] [--forbid-holdout] [--gate0] PATH [PATH...]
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

SCHEMA = "invalidation-temporal/1"
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_CHECKPOINTS = ("base", "post")
EXPECTED_SCORE_COLUMNS = ["orig_ans", "flip_ans", "q1_ans"]
EXPECTED_ANCHOR_NAMES = ["age_m2_m3", "age_m3_m2", "src_h11_h29", "src_h23_h17"]
FORBIDDEN_LEAK_KEYS = ("assumptionClasses", "sealedAnswerKey", "sealed_answer_key")

REQUIRED_META_KEYS = (
    "schema",
    "spec_sha256",
    "split",
    "wording",
    "visit_start",
    "visit_end",
    "patched_visits",
    "count",
    "channels",
    "controller_kinds",
    "score_columns",
    "anchor_names",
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
    "q1_ans",
    "depths",
)

REQUIRED_CKPT_ARRAYS = (
    "pass_lp",
    "pass_top1",
    "self_patch_lp",
    "self_patch_top1",
    "age_lp",
    "age_top1",
    "age_nll",
    "cfm2_lp",
    "cfm2_top1",
    "cfm2_nll",
    "anchor_lp",
    "anchor_top1",
    "probe_nat_p2_lp",
    "probe_nat_p3_lp",
    "probe_self_lp",
    "probe_cached_age_lp",
    "probe_ctrl_age_lp",
)


def _is_hex64(val) -> bool:
    return isinstance(val, str) and bool(HEX64_RE.fullmatch(val))


def _contains_forbidden_key(obj) -> str | None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_LEAK_KEYS:
                return str(k)
            found = _contains_forbidden_key(v)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = _contains_forbidden_key(item)
            if found is not None:
                return found
    return None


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


def _error_anatomy(top1: np.ndarray, orig_ans: np.ndarray, flip_ans: np.ndarray, q1_ans: np.ndarray) -> dict:
    """Compute exact 3-column error anatomy across both directions (2*N trials)."""
    # top1: [N, 2]
    t0, t1 = top1[:, 0], top1[:, 1]
    n_trials = 2 * len(orig_ans)
    correct = int((t0 == orig_ans).sum() + (t1 == flip_ans).sum())
    flip_err = int((t0 == flip_ans).sum() + (t1 == orig_ans).sum())
    q1_err = int((t0 == q1_ans).sum() + (t1 == q1_ans).sum())
    other_err = n_trials - correct - flip_err - q1_err
    return dict(
        correct=correct,
        flip_ans=flip_err,
        q1_ans=q1_err,
        other=other_err,
        flip_rate=round(flip_err / max(n_trials, 1), 4),
        q1_rate=round(q1_err / max(n_trials, 1), 4),
        other_rate=round(other_err / max(n_trials, 1), 4),
    )


def verify_shard(shard_path: Path, spec: dict, forbid_holdout: bool = False) -> tuple[list[tuple[str, str]], dict]:
    """Verify every structural, numerical, conservation, and provenance invariant on one temporal .npz shard."""
    errors: list[tuple[str, str]] = []

    def fail(code: str, msg: str):
        errors.append((code, msg))

    gates = spec["gates"]
    tol = float(gates["parityTol"])
    cross_tol = float(gates.get("crossBatchTol", 2e-3))
    max_bytes = int(gates["maxShardBytes"])
    max_seq = int(gates["maxSeqLen"])
    eot = int(spec["eotTokenId"])
    valid_depths = set(int(d) for d in spec["depths"])
    want_ctrl_order = [spec["controllerKinds"][c] for c in spec["channels"]]
    want_single_masks = [1 << c for c in range(len(spec["channels"]))]
    holdout_wordings = set(spec["wordings"]["holdout"])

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
    if list(meta["score_columns"]) != EXPECTED_SCORE_COLUMNS:
        fail("BAD_META", f"score_columns {meta['score_columns']} != {EXPECTED_SCORE_COLUMNS}")
    if list(meta["anchor_names"]) != EXPECTED_ANCHOR_NAMES:
        fail("BAD_META", f"anchor_names {meta['anchor_names']} != {EXPECTED_ANCHOR_NAMES}")
    if (
        meta["visit_start"] != 30
        or meta["visit_end"] != 41
        or list(meta["patched_visits"]) != list(range(30, 42))
    ):
        fail("BROKEN_LAYER_VS_VISIT", f"patched_visits={meta['patched_visits']} != expected 30..41")
    for dk in ("script_sha256", "pairs_sha256"):
        if not _is_hex64(meta[dk]):
            fail("BAD_DIGEST", f"meta[{dk!r}] is not 64-hex SHA-256")
    leaked_k = _contains_forbidden_key(meta)
    if leaked_k is not None:
        fail("LEAKED_ANSWER_KEY", f"shard meta contains forbidden key {leaked_k!r}")
    if forbid_holdout and str(meta["wording"]) in holdout_wordings:
        fail("LEAKED_HOLDOUT", f"holdout wording {meta['wording']!r} found inside dev output")

    # Input arrays & coordinate invariants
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
    q1_ans = z["q1_ans"]
    depths = z["depths"]

    N = int(seq_lens.shape[0])
    if N != int(meta["count"]) or N < 1:
        fail("BAD_SHAPE", f"count mismatch: seq_lens.shape={seq_lens.shape}, meta.count={meta['count']}")
        return errors, {"meta": meta}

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
    if (
        fact_pos.shape != (N, 2)
        or q1_pred_pos.shape != (N,)
        or q2_pred_pos.shape != (N,)
        or orig_ans.shape != (N,)
        or flip_ans.shape != (N,)
        or q1_ans.shape != (N,)
        or depths.shape != (N,)
    ):
        fail("BAD_SHAPE", "position/answer array shape mismatch")
        return errors, {"meta": meta}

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
        q1a = int(q1_ans[i])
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

        if oa == fa or q1a == oa or q1a == fa or int(depths[i]) not in valid_depths:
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
            or int(orig_ids[i, p1 + 1]) != q1a
            or int(flip_ids[i, p1 + 1]) != q1a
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
        age_lp = z[f"{cname}:age_lp"]
        age_top1 = z[f"{cname}:age_top1"]
        age_nll = z[f"{cname}:age_nll"]
        cfm2_lp = z[f"{cname}:cfm2_lp"]
        cfm2_top1 = z[f"{cname}:cfm2_top1"]
        cfm2_nll = z[f"{cname}:cfm2_nll"]
        anchor_lp = z[f"{cname}:anchor_lp"]
        anchor_top1 = z[f"{cname}:anchor_top1"]
        probe_nat_p2 = z[f"{cname}:probe_nat_p2_lp"]
        probe_nat_p3 = z[f"{cname}:probe_nat_p3_lp"]
        probe_self = z[f"{cname}:probe_self_lp"]
        probe_cached_age = z[f"{cname}:probe_cached_age_lp"]
        probe_ctrl_age = z[f"{cname}:probe_ctrl_age_lp"]

        expected_shapes = [
            ("pass_lp", pass_lp.shape, (N, 2, 3, 3)),
            ("pass_top1", pass_top1.shape, (N, 2, 3)),
            ("self_patch_lp", sp_lp.shape, (N, 2, 3)),
            ("self_patch_top1", sp_top1.shape, (N, 2)),
            ("age_lp", age_lp.shape, (N, 2, 16, 3)),
            ("age_top1", age_top1.shape, (N, 2, 16)),
            ("age_nll", age_nll.shape, (N, 2, 16)),
            ("cfm2_lp", cfm2_lp.shape, (N, 2, 16, 3)),
            ("cfm2_top1", cfm2_top1.shape, (N, 2, 16)),
            ("cfm2_nll", cfm2_nll.shape, (N, 2, 16)),
            ("anchor_lp", anchor_lp.shape, (N, 2, 4, 3)),
            ("anchor_top1", anchor_top1.shape, (N, 2, 4)),
            ("probe_nat_p2_lp", probe_nat_p2.shape, (2, 3)),
            ("probe_nat_p3_lp", probe_nat_p3.shape, (2, 3)),
            ("probe_self_lp", probe_self.shape, (2, 3)),
            ("probe_cached_age_lp", probe_cached_age.shape, (4, 2, 3)),
            ("probe_ctrl_age_lp", probe_ctrl_age.shape, (4, 2, 3)),
        ]
        shape_bad = False
        for nm, got_s, want_s in expected_shapes:
            if got_s != want_s:
                fail("BAD_SHAPE", f"{cname}:{nm} shape {got_s} != {want_s}")
                shape_bad = True
        if shape_bad:
            continue

        non_finite = False
        for nm, arr in (
            ("pass_lp", pass_lp),
            ("self_patch_lp", sp_lp),
            ("age_lp", age_lp),
            ("age_nll", age_nll),
            ("cfm2_lp", cfm2_lp),
            ("cfm2_nll", cfm2_nll),
            ("anchor_lp", anchor_lp),
            ("probe_nat_p2_lp", probe_nat_p2),
            ("probe_nat_p3_lp", probe_nat_p3),
            ("probe_self_lp", probe_self),
            ("probe_cached_age_lp", probe_cached_age),
            ("probe_ctrl_age_lp", probe_ctrl_age),
        ):
            if not np.isfinite(arr).all():
                fail("NON_FINITE", f"{cname}:{nm} contains NaN/Inf")
                non_finite = True
        if non_finite:
            continue

        nat_p2 = pass_lp[:, :, 1, :]
        nat_p3 = pass_lp[:, :, 2, :]

        # 1. Hook neutrality: self_patch == nat_p3 within parityTol (full batch AND same-batch probe).
        sp_diff = float(np.max(np.abs(sp_lp - nat_p3)))
        probe_sp_diff = float(np.max(np.abs(probe_self - probe_nat_p3)))
        if sp_diff > tol or probe_sp_diff > tol:
            fail(
                "PARITY_FAIL",
                f"{cname}: self_patch max diff batch={sp_diff:.3e}, probe={probe_sp_diff:.3e} > parityTol={tol:.1e}",
            )

        # 2. Mask 0 == nat_p3 on BOTH age_joint and cf_m2_joint within parityTol.
        age_m0_diff = float(np.max(np.abs(age_lp[:, :, 0, :] - nat_p3)))
        cfm2_m0_diff = float(np.max(np.abs(cfm2_lp[:, :, 0, :] - nat_p3)))
        if age_m0_diff > tol or cfm2_m0_diff > tol:
            fail(
                "MASK0_MISMATCH",
                f"{cname}: mask-0 vs nat_p3 max diff age={age_m0_diff:.3e}, cfm2={cfm2_m0_diff:.3e} > parityTol={tol:.1e}",
            )

        # 3. Exact two-endpoint conservation on age_joint: mask 15 == nat_p2 within parityTol.
        age_m15_p2_diff = float(np.max(np.abs(age_lp[:, :, 15, :] - nat_p2)))
        if age_m15_p2_diff > tol:
            fail(
                "BROKEN_AGE_CONSERVATION",
                f"{cname}: age_joint mask 15 vs nat_p2 max diff {age_m15_p2_diff:.3e} > parityTol={tol:.1e}",
            )

        # 4. NLL consistency on BOTH regimes.
        age_nll_err = max(
            float(np.max(np.abs(age_nll[:, 0, :] + age_lp[:, 0, :, 0]))),
            float(np.max(np.abs(age_nll[:, 1, :] + age_lp[:, 1, :, 1]))),
        )
        cfm2_nll_err = max(
            float(np.max(np.abs(cfm2_nll[:, 0, :] + cfm2_lp[:, 0, :, 0]))),
            float(np.max(np.abs(cfm2_nll[:, 1, :] + cfm2_lp[:, 1, :, 1]))),
        )
        if max(age_nll_err, cfm2_nll_err) > tol:
            fail(
                "NLL_MISMATCH",
                f"{cname}: nll disagrees with -lp (age={age_nll_err:.3e}, cfm2={cfm2_nll_err:.3e})",
            )

        # 5. Independent B=2 controller-name channel probe (`probe_ctrl_age_lp` vs `probe_cached_age_lp`)
        #    AND cross-batch consistency against full-batch row 0.
        pmeta = meta["probe"].get(cname, {})
        cb_p2 = float(np.max(np.abs(probe_nat_p2 - nat_p2[0])))
        cb_p3 = float(np.max(np.abs(probe_nat_p3 - nat_p3[0])))
        cb_self = float(np.max(np.abs(probe_self - sp_lp[0])))
        cb_max = max(cb_p2, cb_p3, cb_self)
        ctrl_same_max = 0.0

        if pmeta.get("controller_probe_order") != want_ctrl_order or pmeta.get("single_channel_masks") != want_single_masks:
            fail(
                "BROKEN_CHANNEL_SWAP",
                f"{cname}: controller probe metadata mismatch: order={pmeta.get('controller_probe_order')}, "
                f"masks={pmeta.get('single_channel_masks')}",
            )
        else:
            chan_swap_errs = []
            chan_cb_errs = []
            moe_tie_cells = []
            moe_tie_tol = float(gates.get("crossBatchMoeTieTol", 0.05))
            moe_tgt_tol = float(gates.get("crossBatchMoeTgtTol", 5e-3))
            for c_idx, m_single in enumerate(want_single_masks):
                d_same = float(np.max(np.abs(probe_ctrl_age[c_idx] - probe_cached_age[c_idx])))
                d_cb_ctrl = float(np.max(np.abs(probe_ctrl_age[c_idx] - age_lp[0, :, m_single, :])))
                d_cb_cached = float(np.max(np.abs(probe_cached_age[c_idx] - age_lp[0, :, m_single, :])))
                ctrl_same_max = max(ctrl_same_max, d_same)
                cb_max = max(cb_max, d_cb_ctrl, d_cb_cached)
                if d_same > tol:
                    chan_swap_errs.append(
                        f"{spec['channels'][c_idx]}(mask={m_single},ctrl={want_ctrl_order[c_idx]}): same={d_same:.2e}"
                    )
                else:
                    for d_idx in (0, 1):
                        dc_ctrl = float(np.max(np.abs(probe_ctrl_age[c_idx, d_idx] - age_lp[0, d_idx, m_single, :])))
                        dc_cached = float(np.max(np.abs(probe_cached_age[c_idx, d_idx] - age_lp[0, d_idx, m_single, :])))
                        dc_max = max(dc_ctrl, dc_cached)
                        if dc_max > cross_tol:
                            # Target answer column is col 0 for orig (d_idx=0) and col 1 for flip (d_idx=1).
                            tgt_diff = max(
                                float(abs(probe_ctrl_age[c_idx, d_idx, d_idx] - age_lp[0, d_idx, m_single, d_idx])),
                                float(abs(probe_cached_age[c_idx, d_idx, d_idx] - age_lp[0, d_idx, m_single, d_idx])),
                            )
                            if dc_max <= moe_tie_tol and tgt_diff <= moe_tgt_tol:
                                moe_tie_cells.append(
                                    f"{spec['channels'][c_idx]}[d={d_idx}]: max={dc_max:.2e}, tgt={tgt_diff:.2e}"
                                )
                            else:
                                chan_cb_errs.append(
                                    f"{spec['channels'][c_idx]}(mask={m_single},d={d_idx}): "
                                    f"cb_ctrl={dc_ctrl:.2e}, cb_cached={dc_cached:.2e}, tgt={tgt_diff:.2e}"
                                )
            if chan_swap_errs:
                fail("BROKEN_CHANNEL_SWAP", f"{cname}: controller probe mismatch: {'; '.join(chan_swap_errs)}")
            # Allow at most 1 single-direction tail-distractor BF16 MoE top-k tie-flip at B=2 vs B=256
            # when p2/p3/self and the target answer column remain <= crossBatchTol and same-batch is <= parityTol.
            if len(moe_tie_cells) > 1:
                chan_cb_errs.extend(moe_tie_cells)
            if chan_cb_errs or max(cb_p2, cb_p3, cb_self) > cross_tol:
                fail(
                    "PROBE_MISMATCH",
                    f"{cname}: cross-batch B=2 vs full-batch max diff {cb_max:.3e} > crossBatchTol={cross_tol:.1e} "
                    f"(p2={cb_p2:.2e}, p3={cb_p3:.2e}, self={cb_self:.2e}"
                    + (f", chan={'; '.join(chan_cb_errs)}" if chan_cb_errs else "")
                    + ")",
                )

        # 6. Covert wrong-prediction-site detection: untouched top-1 must not predominantly hit post-answer token.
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

        # 7. Bidirectional patch activity on BOTH regimes (orig dir 0 AND flip dir 1 separately!).
        margin_o = nat_p3[:, 0, 0] - nat_p3[:, 0, 1]
        margin_f = nat_p3[:, 1, 1] - nat_p3[:, 1, 0]
        nontriv_0 = int((margin_o > 0.0).sum())
        nontriv_1 = int((margin_f > 0.0).sum())

        for rname, r_lp in (("age_joint", age_lp), ("cf_m2_joint", cfm2_lp)):
            d0 = float(np.max(np.abs(r_lp[:, 0, 15, :] - nat_p3[:, 0, :])))
            d1 = float(np.max(np.abs(r_lp[:, 1, 15, :] - nat_p3[:, 1, :])))
            dead_0 = nontriv_0 > 0 and d0 <= tol
            dead_1 = nontriv_1 > 0 and d1 <= tol
            if dead_0 and dead_1:
                fail(
                    "BROKEN_HIDDEN_RECOMPUTE",
                    f"{cname} ({rname}): mask 15 equals nat_p3 in both directions (dir0={d0:.3e}, dir1={d1:.3e})",
                )
            elif dead_0 or dead_1:
                which = "orig<-flip (dir 0)" if dead_0 else "flip<-orig (dir 1)"
                fail(
                    "BROKEN_ASYMMETRIC_PATCH",
                    f"{cname} ({rname}): {which} unpatched under mask 15 (dir0={d0:.3e}, dir1={d1:.3e})",
                )

            distinct_0 = len({tuple(np.round(r_lp[:, 0, m, :].ravel(), 4).tolist()) for m in range(16)})
            distinct_1 = len({tuple(np.round(r_lp[:, 1, m, :].ravel(), 4).tolist()) for m in range(16)})
            if distinct_0 < 2 and distinct_1 < 2:
                fail("MASKS_COLLAPSED", f"{cname} ({rname}): all 16 masks identical in both directions")
            elif distinct_0 < 2 or distinct_1 < 2:
                fail(
                    "BROKEN_ASYMMETRIC_PATCH",
                    f"{cname} ({rname}): masks collapsed in one direction (dir0={distinct_0}, dir1={distinct_1})",
                )

        # Also catch one-sided partner-swap omission in cf_m2_joint (where one dir matches own age_joint!)
        cf_vs_age_0 = float(np.max(np.abs(cfm2_lp[:, 0, 15, :] - age_lp[:, 0, 15, :])))
        cf_vs_age_1 = float(np.max(np.abs(cfm2_lp[:, 1, 15, :] - age_lp[:, 1, 15, :])))
        if (cf_vs_age_0 <= tol) != (cf_vs_age_1 <= tol):
            fail(
                "BROKEN_ASYMMETRIC_PATCH",
                f"{cname} (cf_m2_joint): partner swap applied in only one direction "
                f"(vs age_joint m15: dir0={cf_vs_age_0:.3e}, dir1={cf_vs_age_1:.3e})",
            )

        # Summary metrics & 3-column error anatomy
        nat_ok = (pass_top1[:, 0, 2] == orig_ans) & (pass_top1[:, 1, 2] == flip_ans)
        p2_ok = (pass_top1[:, 0, 1] == orig_ans) & (pass_top1[:, 1, 1] == flip_ans)
        age15_ok = (age_top1[:, 0, 15] == orig_ans) & (age_top1[:, 1, 15] == flip_ans)
        cfm15_ok = (cfm2_top1[:, 0, 15] == orig_ans) & (cfm2_top1[:, 1, 15] == flip_ans)
        anchor_acc = {
            aname: float(((anchor_top1[:, 0, idx] == orig_ans) & (anchor_top1[:, 1, idx] == flip_ans)).mean())
            for idx, aname in enumerate(EXPECTED_ANCHOR_NAMES)
        }
        ckpt_stats[cname] = dict(
            n=N,
            bytes=sz,
            native_p2_acc=float(p2_ok.mean()),
            native_p3_acc=float(nat_ok.mean()),
            age_m15_acc=float(age15_ok.mean()),
            age_m15_drop=float(nat_ok.mean() - age15_ok.mean()),
            cfm2_m15_acc=float(cfm15_ok.mean()),
            cfm2_m15_drop=float(nat_ok.mean() - cfm15_ok.mean()),
            anchor_acc=anchor_acc,
            anatomy_nat_p3=_error_anatomy(pass_top1[:, :, 2], orig_ans, flip_ans, q1_ans),
            anatomy_age_m15=_error_anatomy(age_top1[:, :, 15], orig_ans, flip_ans, q1_ans),
            anatomy_cfm2_m15=_error_anatomy(cfm2_top1[:, :, 15], orig_ans, flip_ans, q1_ans),
            conservation=dict(
                self_patch=sp_diff,
                age_mask0=age_m0_diff,
                age_mask15_vs_p2=age_m15_p2_diff,
                cfm2_mask0=cfm2_m0_diff,
                ctrl_vs_cached=ctrl_same_max,
                cross_batch=cb_max,
            ),
        )

    return errors, dict(meta=meta, stats=ckpt_stats)


def verify_shard_set(
    shard_paths: list[Path],
    spec: dict,
    required_checkpoints: tuple[str, ...] = REQUIRED_CHECKPOINTS,
    forbid_holdout: bool = False,
) -> tuple[bool, dict]:
    """Verify every temporal shard individually AND cross-shard coverage (both checkpoints & input parity)."""
    if not shard_paths:
        return False, dict(
            passed=False,
            reason="NO_SHARDS",
            per_shard_errors={},
            set_errors=[("NO_SHARDS", "no .npz shards found")],
            summaries=[],
        )

    disp = _shard_display_keys(shard_paths)
    per_shard_errors: dict[str, list[tuple[str, str]]] = {}
    set_errors: list[tuple[str, str]] = []
    summaries: list[tuple[str, Path, dict]] = []

    for p in shard_paths:
        key = disp[p]
        errs, summ = verify_shard(p, spec, forbid_holdout=forbid_holdout)
        if errs:
            per_shard_errors[key] = errs
        if summ:
            summaries.append((key, p, summ))

    seen_ckpts: dict[tuple[str, str], set[str]] = {}
    first_input: dict[tuple[str, str], tuple[str, Path]] = {}

    for key, p, summ in summaries:
        meta = summ.get("meta")
        if not isinstance(meta, dict) or not all(k in meta for k in ("split", "wording", "checkpoint_names")):
            continue
        sw = (str(meta["split"]), str(meta["wording"]))
        ckset = seen_ckpts.setdefault(sw, set())
        for cname in meta["checkpoint_names"]:
            if cname in ckset:
                set_errors.append(("DUPLICATE_SHARD", f"duplicate checkpoint {cname!r} for {sw} ({key})"))
            ckset.add(cname)

        if sw not in first_input:
            first_input[sw] = (key, p)
        elif key not in per_shard_errors and first_input[sw][0] not in per_shard_errors:
            ref_key, ref_path = first_input[sw]
            z_ref = np.load(ref_path, allow_pickle=False)
            z_cur = np.load(p, allow_pickle=False)
            for arr_k in REQUIRED_INPUT_ARRAYS:
                if not np.array_equal(z_ref[arr_k], z_cur[arr_k]):
                    set_errors.append(
                        ("INPUT_MISMATCH", f"{key} input array {arr_k!r} differs from {ref_key} for {sw}")
                    )
                    break

    req_set = set(required_checkpoints)
    for sw, ckset in sorted(seen_ckpts.items()):
        missing_c = sorted(req_set - ckset)
        if missing_c:
            set_errors.append(
                ("BROKEN_MISSING_CHECKPOINT", f"{sw}: missing required checkpoints {missing_c} (found {sorted(ckset)})")
            )

    passed = (not per_shard_errors) and (not set_errors)
    return passed, dict(
        passed=passed,
        per_shard_errors=per_shard_errors,
        set_errors=set_errors,
        summaries=[(k, s) for k, _, s in summaries],
    )


def evaluate_gate0(shard_paths: list[Path], spec: dict, forbid_holdout: bool = False) -> tuple[bool, dict]:
    """Verify all dev temporal shards (both checkpoints) and check Gate 0 thresholds from spec."""
    ok, vrep = verify_shard_set(
        shard_paths, spec, required_checkpoints=REQUIRED_CHECKPOINTS, forbid_holdout=forbid_holdout
    )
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
    by_ckpt: dict[str, list[dict]] = {}
    seen_wc: set[tuple[str, str]] = set()
    for _, summ in vrep["summaries"]:
        m = summ["meta"]
        w = m["wording"]
        if w not in dev_wordings:
            continue
        for cname, st in summ["stats"].items():
            seen_wc.add((w, cname))
            by_ckpt.setdefault(cname, []).append(st)

    missing_wc = [(w, c) for w in sorted(dev_wordings) for c in REQUIRED_CHECKPOINTS if (w, c) not in seen_wc]
    if missing_wc:
        return False, dict(passed=False, reason="MISSING_DEV_SHARDS", missing=missing_wc)

    report = {}
    for cname, rows in sorted(by_ckpt.items()):
        tot_n = sum(r["n"] for r in rows)
        nat = sum(r["native_p3_acc"] * r["n"] for r in rows) / max(tot_n, 1)
        age_d = sum(r["age_m15_drop"] * r["n"] for r in rows) / max(tot_n, 1)
        cf_d = sum(r["cfm2_m15_drop"] * r["n"] for r in rows) / max(tot_n, 1)
        report[cname] = dict(n=tot_n, native_p3_acc=nat, age_m15_drop=age_d, cfm2_m15_drop=cf_d)

    min_acc = float(spec["gates"]["minBaseAcc"])
    min_drop = float(spec["gates"]["minStaleDrop"])
    base_rep = report["base"]
    post_rep = report["post"]
    passed = (
        base_rep["native_p3_acc"] >= min_acc
        and post_rep["native_p3_acc"] >= min_acc
        and base_rep["age_m15_drop"] >= min_drop
        and post_rep["age_m15_drop"] >= min_drop
        and base_rep["cfm2_m15_drop"] >= min_drop
        and post_rep["cfm2_m15_drop"] >= min_drop
    )
    return passed, dict(
        passed=passed,
        thresholds=dict(minBaseAcc=min_acc, minStaleDrop=min_drop),
        by_checkpoint=report,
    )


# --------------------------------------------------------------------------- Independent valid builder for --selftest
def _write_independent_valid_shard(out_dir: Path, spec: dict, wording: str, split_name: str = "pilot") -> Path:
    """Completely independent synthetic valid shard builder (never imports measure_temporal.py)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    passages = pairs_mod._import_passages()
    wt = pairs_mod.WordTokenizer.from_wordings(passages.WORDINGS)
    eot = int(spec["eotTokenId"])
    N = int(spec["splits"][split_name])
    rows = pairs_mod.generate_pairs(wt.encode_ids, wording, N, spec, wordings_map=passages.WORDINGS)
    max_t = max(len(r["orig_ids"]) + 1 for r in rows)

    orig_ids = np.full((N, max_t), -1, dtype=np.int32)
    flip_ids = np.full((N, max_t), -1, dtype=np.int32)
    seq_lens = np.zeros(N, dtype=np.int32)
    fact_pos = np.zeros((N, 2), dtype=np.int32)
    q1_pred_pos = np.zeros(N, dtype=np.int32)
    q2_pred_pos = np.zeros(N, dtype=np.int32)
    orig_ans = np.zeros(N, dtype=np.int32)
    flip_ans = np.zeros(N, dtype=np.int32)
    q1_ans = np.zeros(N, dtype=np.int32)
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
        q1_ans[i] = r["q1_ans"]
        depths[i] = r["depth"]

    arrays: dict[str, np.ndarray] = dict(
        orig_ids=orig_ids,
        flip_ids=flip_ids,
        seq_lens=seq_lens,
        fact_pos=fact_pos,
        q1_pred_pos=q1_pred_pos,
        q2_pred_pos=q2_pred_pos,
        orig_ans=orig_ans,
        flip_ans=flip_ans,
        q1_ans=q1_ans,
        depths=depths,
    )
    hex64 = lambda s: hashlib.sha256(s.encode()).hexdigest()
    ctrl_order = [spec["controllerKinds"][c] for c in spec["channels"]]
    provs = {}
    probe = {}

    for cname in REQUIRED_CHECKPOINTS:
        pass_lp = np.zeros((N, 2, 3, 3), dtype=np.float32)
        pass_top1 = np.zeros((N, 2, 3), dtype=np.int32)
        age_lp = np.zeros((N, 2, 16, 3), dtype=np.float32)
        age_top1 = np.zeros((N, 2, 16), dtype=np.int32)
        age_nll = np.zeros((N, 2, 16), dtype=np.float32)
        cfm2_lp = np.zeros((N, 2, 16, 3), dtype=np.float32)
        cfm2_top1 = np.zeros((N, 2, 16), dtype=np.int32)
        cfm2_nll = np.zeros((N, 2, 16), dtype=np.float32)
        anchor_lp = np.zeros((N, 2, 4, 3), dtype=np.float32)
        anchor_top1 = np.zeros((N, 2, 4), dtype=np.int32)

        ch_w = [0.22, 0.16, 0.42, 0.20]
        for i in range(N):
            # Pass 1 weak, Pass 2 moderate (q1 confusion), Pass 3 strong
            pass_lp[i, 0, 0] = [-2.2, -2.4, -1.1]
            pass_lp[i, 1, 0] = [-2.4, -2.2, -1.1]
            pass_lp[i, 0, 1] = [-1.4, -1.7, -0.9]
            pass_lp[i, 1, 1] = [-1.7, -1.4, -0.9]
            pass_lp[i, 0, 2] = [-0.15, -3.5, -4.2]
            pass_lp[i, 1, 2] = [-3.5, -0.15, -4.2]
            pass_top1[i, 0, :] = [q1_ans[i], q1_ans[i], orig_ans[i]]
            pass_top1[i, 1, :] = [q1_ans[i], q1_ans[i], flip_ans[i]]

            for m in range(16):
                w_m = sum(ch_w[c] for c in range(4) if (m >> c) & 1)
                # Interpolate linearly from nat_p3 (w_m=0) to nat_p2 (w_m=1) -> exact 2-endpoint conservation!
                age_lp[i, 0, m] = (1.0 - w_m) * pass_lp[i, 0, 2] + w_m * pass_lp[i, 0, 1]
                age_lp[i, 1, m] = (1.0 - w_m) * pass_lp[i, 1, 2] + w_m * pass_lp[i, 1, 1]
                age_top1[i, 0, m] = [orig_ans[i], flip_ans[i], q1_ans[i]][int(np.argmax(age_lp[i, 0, m]))]
                age_top1[i, 1, m] = [orig_ans[i], flip_ans[i], q1_ans[i]][int(np.argmax(age_lp[i, 1, m]))]
                age_nll[i, 0, m] = -age_lp[i, 0, m, 0]
                age_nll[i, 1, m] = -age_lp[i, 1, m, 1]

                # cf_m2 pushes toward partner answer when w_m > 0, exact nat_p3 at w_m=0
                cf_target_0 = np.array([-3.2, -0.35, -3.0], dtype=np.float32)
                cf_target_1 = np.array([-0.35, -3.2, -3.0], dtype=np.float32)
                cfm2_lp[i, 0, m] = (1.0 - w_m) * pass_lp[i, 0, 2] + w_m * cf_target_0
                cfm2_lp[i, 1, m] = (1.0 - w_m) * pass_lp[i, 1, 2] + w_m * cf_target_1
                cfm2_top1[i, 0, m] = [orig_ans[i], flip_ans[i], q1_ans[i]][int(np.argmax(cfm2_lp[i, 0, m]))]
                cfm2_top1[i, 1, m] = [orig_ans[i], flip_ans[i], q1_ans[i]][int(np.argmax(cfm2_lp[i, 1, m]))]
                cfm2_nll[i, 0, m] = -cfm2_lp[i, 0, m, 0]
                cfm2_nll[i, 1, m] = -cfm2_lp[i, 1, m, 1]

            for a_idx, frac in enumerate((0.45, 0.55, 0.30, 0.65)):
                anchor_lp[i, 0, a_idx] = (1.0 - frac) * pass_lp[i, 0, 2] + frac * pass_lp[i, 0, 1]
                anchor_lp[i, 1, a_idx] = (1.0 - frac) * pass_lp[i, 1, 2] + frac * pass_lp[i, 1, 1]
                anchor_top1[i, 0, a_idx] = [orig_ans[i], flip_ans[i], q1_ans[i]][int(np.argmax(anchor_lp[i, 0, a_idx]))]
                anchor_top1[i, 1, a_idx] = [orig_ans[i], flip_ans[i], q1_ans[i]][int(np.argmax(anchor_lp[i, 1, a_idx]))]

        single = np.stack([age_lp[0, :, 1 << c, :] for c in range(4)], axis=0).astype(np.float32)
        arrays[f"{cname}:pass_lp"] = pass_lp
        arrays[f"{cname}:pass_top1"] = pass_top1
        arrays[f"{cname}:self_patch_lp"] = pass_lp[:, :, 2, :].copy()
        arrays[f"{cname}:self_patch_top1"] = pass_top1[:, :, 2].copy()
        arrays[f"{cname}:age_lp"] = age_lp
        arrays[f"{cname}:age_top1"] = age_top1
        arrays[f"{cname}:age_nll"] = age_nll
        arrays[f"{cname}:cfm2_lp"] = cfm2_lp
        arrays[f"{cname}:cfm2_top1"] = cfm2_top1
        arrays[f"{cname}:cfm2_nll"] = cfm2_nll
        arrays[f"{cname}:anchor_lp"] = anchor_lp
        arrays[f"{cname}:anchor_top1"] = anchor_top1
        arrays[f"{cname}:probe_nat_p2_lp"] = pass_lp[0, :, 1, :].copy()
        arrays[f"{cname}:probe_nat_p3_lp"] = pass_lp[0, :, 2, :].copy()
        arrays[f"{cname}:probe_self_lp"] = pass_lp[0, :, 2, :].copy()
        arrays[f"{cname}:probe_cached_age_lp"] = single.copy()
        arrays[f"{cname}:probe_ctrl_age_lp"] = single.copy()

        provs[cname] = dict(
            name=cname,
            mode="independent-selftest",
            weights_header_sha256=hex64(f"ind-w-{cname}"),
            weights_bytes=1024,
            config_sha256=hex64("ind-cfg"),
            tokenizer_sha256=hex64("ind-tok"),
            runner_sha256=hex64("ind-run"),
            lib_sha256=hex64("ind-lib"),
        )
        probe[cname] = dict(
            controller_probe_order=ctrl_order,
            single_channel_masks=[1, 2, 4, 8],
            probe_self_max_diff=0.0,
            probe_ctrl_vs_cached_max_diff=0.0,
        )

    meta = dict(
        schema=SCHEMA,
        spec_sha256=pairs_mod.spec_sha256(spec),
        spec=spec,
        split=split_name,
        wording=wording,
        visit_start=30,
        visit_end=41,
        patched_visits=list(range(30, 42)),
        count=N,
        channels=list(spec["channels"]),
        controller_kinds=dict(spec["controllerKinds"]),
        score_columns=list(EXPECTED_SCORE_COLUMNS),
        anchor_names=list(EXPECTED_ANCHOR_NAMES),
        checkpoint_names=list(REQUIRED_CHECKPOINTS),
        checkpoints=provs,
        probe=probe,
        script_sha256=hex64("ind-script"),
        pairs_sha256=hex64("ind-pairs"),
        elapsed_sec=0.01,
    )
    out_path = out_dir / f"temporal_{wording}.npz"
    np.savez_compressed(out_path, meta=np.array(json.dumps(meta, sort_keys=True)), **arrays)
    return out_path


# --------------------------------------------------------------------------- selftest
def selftest() -> dict:
    import measure_temporal as mt_mod  # noqa: E402

    spec = pairs_mod.load_spec()
    pilot_n = int(spec["splits"]["pilot"])
    w0 = [spec["wordings"]["dev"][0]]
    results = {}

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 1. Valid per-checkpoint subdir layout (exact bank_temporal.nix layout!)
        sub_dir = root / "valid_subdirs"
        sub_shards = mt_mod.run_synthetic_temporal_shards(
            sub_dir, spec, count=pilot_n, split_name="pilot", per_checkpoint_subdirs=True
        )
        assert len(sub_shards) == 4
        ok_sub, rep_sub = verify_shard_set(collect_shard_paths([sub_dir]), spec, forbid_holdout=True)
        assert ok_sub, f"valid per-ckpt subdirs failed verification: {rep_sub}"
        g0_ok, g0_rep = evaluate_gate0(collect_shard_paths([sub_dir]), spec, forbid_holdout=True)
        assert g0_ok, f"Gate 0 failed on valid synthetic shards: {g0_rep}"
        results["valid_per_ckpt_subdirs_ok"] = True
        results["valid_gate0"] = g0_rep["by_checkpoint"]

        # 2. Valid flat combined-checkpoint shards
        flat_dir = root / "valid_flat"
        flat_shards = mt_mod.run_synthetic_temporal_shards(
            flat_dir, spec, wordings=w0, count=pilot_n, split_name="pilot", per_checkpoint_subdirs=False
        )
        ok_flat, rep_flat = verify_shard_set(flat_shards, spec, forbid_holdout=True)
        assert ok_flat, f"valid flat shard failed verification: {rep_flat}"
        results["valid_flat_ok"] = True

        # 3. Completely independent valid synthetic shard (never touches measure_temporal.py)
        ind_path = _write_independent_valid_shard(root / "independent", spec, w0[0], split_name="pilot")
        ok_ind, rep_ind = verify_shard_set([ind_path], spec, forbid_holdout=True)
        assert ok_ind, f"independent valid shard rejected: {rep_ind}"
        results["independent_valid_ok"] = True

        # 4. Realistic batch-size FP32 rounding noise (0.4 * crossBatchTol) MUST PASS
        noise_shards = mt_mod.run_synthetic_temporal_shards(
            root / "batch_noise_ok",
            spec,
            wordings=w0,
            count=pilot_n,
            split_name="pilot",
            bug_mode="batch_rounding_noise",
            per_checkpoint_subdirs=True,
        )
        ok_noise, rep_noise = verify_shard_set(noise_shards, spec, forbid_holdout=True)
        assert ok_noise, f"realistic batch-rounding noise falsely rejected: {rep_noise}"
        results["batch_rounding_noise_ok"] = True

        # 5. All 16 broken mutants MUST be rejected with their exact reason codes!
        mutants = [
            ("broken_age_m15", "BROKEN_AGE_CONSERVATION", pilot_n, w0, False),
            ("broken_mask0_age", "MASK0_MISMATCH", pilot_n, w0, False),
            ("broken_mask0_cfm2", "MASK0_MISMATCH", pilot_n, w0, False),
            ("parity_break", "PARITY_FAIL", pilot_n, w0, False),
            ("swapped_q_mlp", "BROKEN_CHANNEL_SWAP", pilot_n, w0, False),
            ("asymmetric_unpatched_flip", "BROKEN_ASYMMETRIC_PATCH", pilot_n, w0, False),
            ("short_count", "BROKEN_COUNT_MISMATCH", 4, w0, False),
            ("missing_eot", "MISSING_EOT", pilot_n, w0, False),
            ("wrong_pred_site_coord", "BROKEN_WRONG_PRED_SITE", pilot_n, w0, False),
            ("wrong_pred_site_slice", "BROKEN_WRONG_PRED_SITE", pilot_n, w0, False),
            ("nan_arm", "NON_FINITE", pilot_n, w0, False),
            ("leaked_answer_key", "LEAKED_ANSWER_KEY", pilot_n, w0, False),
            ("missing_post", "BROKEN_MISSING_CHECKPOINT", pilot_n, w0, False),
            ("hidden_recompute", "BROKEN_HIDDEN_RECOMPUTE", pilot_n, w0, False),
            ("nll_mismatch", "NLL_MISMATCH", pilot_n, w0, False),
            ("cross_batch_excess", "PROBE_MISMATCH", pilot_n, w0, False),
            ("bad_spec_digest", "BAD_SPEC_DIGEST", pilot_n, w0, False),
            ("leaked_holdout", "LEAKED_HOLDOUT", pilot_n, list(spec["wordings"]["holdout"]), True),
        ]
        caught = {}
        for bug_name, want_code, cnt, ws, f_holdout in mutants:
            mdir = root / f"mut_{bug_name}"
            mode_arg = None if bug_name in ("short_count", "leaked_holdout") else bug_name
            mshards = mt_mod.run_synthetic_temporal_shards(
                mdir,
                spec,
                wordings=ws,
                count=cnt,
                split_name="pilot",
                bug_mode=mode_arg,
                per_checkpoint_subdirs=True,
            )
            ok_m, rep_m = verify_shard_set(mshards, spec, forbid_holdout=f_holdout)
            codes = sorted(
                {c for errs in rep_m["per_shard_errors"].values() for c, _ in errs}
                | {c for c, _ in rep_m["set_errors"]}
            )
            assert (not ok_m) and (want_code in codes), (
                f"mutant {bug_name!r}: expected {want_code}, got ok={ok_m}, codes={codes} ({rep_m})"
            )
            caught[bug_name] = codes

        results["mutants_caught"] = caught
        results["n_mutants_caught"] = len(caught)

    return results


def main(argv: list[str]):
    if "--selftest" in argv:
        info = selftest()
        print("check_temporal selftest ok:", json.dumps(info))
        return

    spec_path = None
    gate0 = False
    forbid_holdout = False
    pos = []
    i = 0
    while i < len(argv):
        if argv[i] == "--spec":
            spec_path = argv[i + 1]
            i += 2
        elif argv[i] == "--gate0":
            gate0 = True
            i += 1
        elif argv[i] == "--forbid-holdout":
            forbid_holdout = True
            i += 1
        else:
            pos.append(argv[i])
            i += 1
    assert pos, __doc__
    spec = pairs_mod.load_spec(spec_path)
    shards = collect_shard_paths(pos)
    assert shards, f"no .npz shards found under {pos}"

    if gate0:
        passed, rep = evaluate_gate0(shards, spec, forbid_holdout=forbid_holdout)
        print(json.dumps(rep, indent=2))
        sys.exit(0 if passed else 1)

    ok, rep = verify_shard_set(shards, spec, forbid_holdout=forbid_holdout)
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
