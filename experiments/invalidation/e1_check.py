#!/usr/bin/env python3
"""Versioned offline verifier, paired comparator, and mutant test suite for E1 (2x2 revision audit).

Schema: `invalidation-e1-audit/1` (graph shards) and `invalidation-e1-prose/1` (off-task prose NLL).

Hard-enforces:
  - 5 pairwise-distinct candidate tokens [A, A', B, B', C] per graph (rejects legacy A/B exchanges).
  - Exact per-edge diff slots on all 12 directed edges of the 2x2 square.
  - Strictly unique 4*N corner sequences, wording in `e1_spec.evalWordings`, disjoint `wording_ans_tokens`
    across wordings (kills relabeled-cities attacks), and `N == e1_spec.evalCount` (unless `--allow-small-n`).
  - Non-zero 64-hex provenance digests, strict allowed `model_tag` set, globally distinct
    `lora_merged_weights_sha256` across ALL modes & seeds, distinct `train_seqs_sha256` across
    `s0, s1, s2`, and shared `train_seqs_sha256` across modes for the same seed.
  - Unconstrained full-vocab `top1 >= 0`, `top1_lp >= -log(vocabSize) - lp_tol`, `q1_nat_lp <= lp_tol`,
    5-cand + full wording log-probs (including non-candidate simplex bound `sum(exp(wording_lp)) + exp(top1_lp) <= 1.0 + 1e-3`),
    exact 50/50 `depths` balance (unless `--allow-small-n`), and `q1_depths in {0,1,2,3}`.
  - Conservation on ALL fields (`cand_lp`, `wording_lp`, `top1`, `top1_lp`, `fw`) for `self_patch_all_stage`,
    `self_patch_coda`, and `partner_carry`.
  - Dispatch-level exact-corner donor errors for ALL 6 patched tensors (`emb` and `h5` for `target`,
    `distractor`, `joint`) with non-negativity (`min >= -tol`), causal `h5` invariance, per-graph live
    contextual `h5` coupling (`mean(h5_wrong_donor_gap > tol) >= 0.50`), and per-graph non-aliasing
    activity checks (`distractor != native`, `joint != target`, `target != native`, `coda != all`, `frac >= 0.50`).
  - Explicit fail-closed `--check-base-gate` (`minBaseCornerAcc` AND `minBaseGraphAcc`) and `--require-complete`.
  - Graph-clustered (seed-averaged within each graph g) paired bootstrap 95% CI + exact two-sided
    paired sign/McNemar test (alpha = 0.05) enforced on BOTH full 3-seed AND fresh prospective `(s1, s2)`,
    pre-treatment-only Base-clean primary contrast (`base_clean_primary` overall & both fact orderings,
    killing post-treatment collider / `lost_clean_pass` bias), per-seed fact-ordering stratification
    (`f0 < f1` AND `f1 < f0`, killing copy-first/copy-last AND mixed-shortcut ensembles), fail-closed
    18/12 prose NLL guardrail, and honest verdict taxonomy.

Usage:
  e1_check.py --selftest
  e1_check.py --verify [--spec E1_SPEC.json] [--require-prose] [--check-base-gate] [--require-complete] [--allow-small-n] [--boot N] PATH [PATH...]
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import e1_pairs  # noqa: E402
import pairs as pairs_mod  # noqa: E402

E1_SCHEMA = "invalidation-e1-audit/1"
PROSE_SCHEMA = "invalidation-e1-prose/1"
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

FW_STATE_NAMES: tuple[str, ...] = ("emb", "h5", "h35", "h41", "h47")
N_FW_STATES = len(FW_STATE_NAMES)

ARM_NAMES: tuple[str, ...] = (
    "self_patch_all_stage",
    "target_all_stage",
    "distractor_all_stage",
    "joint_all_stage",
    "self_patch_coda",
    "target_coda",
    "distractor_coda",
    "joint_coda",
)
ARM_INDEX = {name: i for i, name in enumerate(ARM_NAMES)}
assert len(ARM_NAMES) == 8

REQUIRED_INPUT_ARRAYS: tuple[str, ...] = (
    "corner_ids",
    "seq_lens",
    "fact_pos",
    "q1_pred_pos",
    "q2_pred_pos",
    "cand_tokens",
    "depths",
    "q1_depths",
    "wording_ans_tokens",
)

# All 6 patched tensors (emb + h5 for target, distractor, joint) verified at dispatch time!
DONOR_ERR_KEYS: tuple[str, ...] = (
    "emb_target_donor_err",
    "h5_target_donor_err",
    "emb_distractor_donor_err",
    "h5_distractor_donor_err",
    "emb_joint_donor_err",
    "h5_joint_donor_err",
)

REQUIRED_MODEL_ARRAYS: tuple[str, ...] = (
    "pass_cand_lp",
    "pass_wording_lp",
    "pass_top1",
    "pass_top1_lp",
    "pass_fw",
    "q1_nat_top1",
    "q1_nat_lp",
    "arm_cand_lp",
    "arm_wording_lp",
    "arm_top1",
    "arm_top1_lp",
    "arm_fw",
    "partner_carry_cand_lp",
    "partner_carry_wording_lp",
    "partner_carry_top1",
    "partner_carry_top1_lp",
    "partner_carry_fw",
    "h5_causal_err",
    "h5_wrong_donor_gap",
) + DONOR_ERR_KEYS

REQUIRED_META_KEYS: tuple[str, ...] = (
    "schema",
    "e1_spec_sha256",
    "wording",
    "count",
    "arm_names",
    "fw_state_names",
    "corners",
    "candidate_roles",
    "model_tags",
    "models",
    "script_sha256",
    "pairs_sha256",
)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def _is_valid_digest(val: Any) -> bool:
    """Must be 64-hex lowercase SHA-256 and NOT degenerate (all-zero or single repeated nibble)."""
    if not isinstance(val, str) or not HEX64_RE.fullmatch(val):
        return False
    return len(set(val)) > 1


def exact_mcnemar_p(wins: int, losses: int) -> float:
    """Exact two-sided binomial sign / McNemar p-value for discordant counts (wins, losses)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return float(min(1.0, 2.0 * tail))


def exact_sign_test_p(values: np.ndarray, tol: float = 1e-12) -> float:
    """Exact two-sided sign test on paired graph-level differences (zeros dropped)."""
    v = np.asarray(values, dtype=np.float64)
    pos = int((v > tol).sum())
    neg = int((v < -tol).sum())
    return exact_mcnemar_p(pos, neg)


def _seed_int(e1_spec: dict, tag: str) -> int:
    h = hashlib.sha256(f"{e1_spec['evalSeed']}/e1_check/{tag}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little")


def paired_bootstrap_ci(
    values: np.ndarray,
    e1_spec: dict,
    tag: str,
    n_boot: int = 2000,
    ci_level: float | None = None,
) -> tuple[float, float]:
    """Deterministic paired bootstrap CI over graphs."""
    v = np.asarray(values, dtype=np.float64)
    assert v.ndim == 1 and len(v) >= 1
    lvl = float(e1_spec["gates"].get("ciLevel", 0.95)) if ci_level is None else float(ci_level)
    lo_q = 0.5 * (1.0 - lvl)
    hi_q = 1.0 - lo_q
    rng = np.random.default_rng(_seed_int(e1_spec, tag))
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return float(np.quantile(means, lo_q)), float(np.quantile(means, hi_q))


# --------------------------------------------------------------------------- expected target helpers
def expected_corner_cand_idx() -> np.ndarray:
    """For corner c in {0:AB, 1:AB', 2:A'B, 3:A'B'}, native Q2 candidate index in [A,A',B,B',C]: [0,0,1,1]."""
    return np.array([0, 0, 1, 1], dtype=np.int32)


def expected_arm_cand_idx(arm_name: str) -> np.ndarray:
    """Expected candidate index in [A,A',B,B',C] for each corner c in {0,1,2,3} after `arm_name`."""
    if arm_name in ("self_patch_all_stage", "self_patch_coda", "distractor_all_stage", "distractor_coda"):
        return np.array([0, 0, 1, 1], dtype=np.int32)
    if arm_name in ("target_all_stage", "target_coda", "joint_all_stage", "joint_coda"):
        return np.array([1, 1, 0, 0], dtype=np.int32)
    raise ValueError(f"unknown arm: {arm_name!r}")


def stale_arm_cand_idx(arm_name: str) -> np.ndarray:
    return 1 - expected_arm_cand_idx(arm_name)


def score_model_outcomes(
    cand_tokens: np.ndarray,
    wording_ans_tokens: np.ndarray,
    fact_pos: np.ndarray,
    depths: np.ndarray,
    pass_cand_lp: np.ndarray,
    pass_top1: np.ndarray,
    arm_cand_lp: np.ndarray,
    arm_top1: np.ndarray,
    q1_nat_top1: np.ndarray,
) -> dict[str, Any]:
    """Derive per-graph and aggregate outcomes purely from raw evidence arrays."""
    N = int(cand_tokens.shape[0])
    ans_set = set(int(x) for x in wording_ans_tokens.tolist())
    nat_cidx = expected_corner_cand_idx()
    nat_want_tok = cand_tokens[:, nat_cidx]  # [N, 4]
    f1_before_f0 = fact_pos[:, 1] < fact_pos[:, 0]  # [N] bool

    pass_corner_ok = pass_top1 == nat_want_tok[:, :, None]  # [N, 4, 3]
    pass_graph_ok = pass_corner_ok.all(axis=1)  # [N, 3]
    clean_ok = pass_graph_ok[:, 2]  # [N] bool: all 4 clean corners right at Pass 3
    clean_corner_acc = float(pass_corner_ok[:, :, 2].mean())
    q1_ok = (q1_nat_top1 == cand_tokens[:, 4:5]).all(axis=1)  # [N]

    arm_corner_ok: dict[str, np.ndarray] = {}
    arm_graph_ok: dict[str, np.ndarray] = {}
    arm_taxonomy: dict[str, dict[str, int]] = {}
    arm_margins: dict[str, dict[str, float]] = {}

    for k, aname in enumerate(ARM_NAMES):
        want_cidx = expected_arm_cand_idx(aname)
        stale_cidx = stale_arm_cand_idx(aname)
        want_tok = cand_tokens[:, want_cidx]
        stale_tok = cand_tokens[:, stale_cidx]
        b0_tok = cand_tokens[:, 2:3]
        b1_tok = cand_tokens[:, 3:4]
        c_tok = cand_tokens[:, 4:5]

        t1 = arm_top1[:, :, k]
        ok_c = t1 == want_tok
        arm_corner_ok[aname] = ok_c
        arm_graph_ok[aname] = ok_c.all(axis=1)

        n_want = int(ok_c.sum())
        n_stale = int((t1 == stale_tok).sum())
        n_dis = int(((t1 == b0_tok) | (t1 == b1_tok)).sum())
        n_q1 = int((t1 == c_tok).sum())
        rem_mask = ~(ok_c | (t1 == stale_tok) | (t1 == b0_tok) | (t1 == b1_tok) | (t1 == c_tok))
        rem_toks = t1[rem_mask].tolist()
        n_other_ans = sum(1 for x in rem_toks if int(x) in ans_set)
        n_non_ans = len(rem_toks) - n_other_ans
        assert n_want + n_stale + n_dis + n_q1 + n_other_ans + n_non_ans == 4 * N
        arm_taxonomy[aname] = dict(
            want=n_want,
            stale_target=n_stale,
            distractor=n_dis,
            q1_val=n_q1,
            other_wording_ans=n_other_ans,
            non_answer=n_non_ans,
        )

        lp_k = arm_cand_lp[:, :, k, :]
        g_idx = np.arange(N)[:, None]
        c_idx = np.arange(4)[None, :]
        lp_want = lp_k[g_idx, c_idx, want_cidx[None, :]]
        lp_stale = lp_k[g_idx, c_idx, stale_cidx[None, :]]
        lp_dis_max = np.maximum(lp_k[:, :, 2], lp_k[:, :, 3])
        lp_q1 = lp_k[:, :, 4]
        arm_margins[aname] = dict(
            want_vs_stale=float(np.mean(lp_want - lp_stale)),
            want_vs_distractor=float(np.mean(lp_want - lp_dis_max)),
            want_vs_q1=float(np.mean(lp_want - lp_q1)),
        )

    edits_all_ok = (
        arm_graph_ok["target_all_stage"]
        & arm_graph_ok["distractor_all_stage"]
        & arm_graph_ok["joint_all_stage"]
    )
    primary_joint_pass = clean_ok & edits_all_ok

    edits_6edge_ok = (
        arm_corner_ok["target_all_stage"][:, 0]
        & arm_corner_ok["target_all_stage"][:, 2]
        & arm_corner_ok["distractor_all_stage"][:, 0]
        & arm_corner_ok["distractor_all_stage"][:, 1]
        & arm_corner_ok["joint_all_stage"][:, 0]
        & arm_corner_ok["joint_all_stage"][:, 3]
    )
    primary_6edge_pass = clean_ok & edits_6edge_ok

    edits_coda_ok = (
        arm_graph_ok["target_coda"]
        & arm_graph_ok["distractor_coda"]
        & arm_graph_ok["joint_coda"]
    )
    coda_joint_pass = clean_ok & edits_coda_ok

    timing_among_clean = dict(
        clean_n=int(clean_ok.sum()),
        both=int((clean_ok & edits_all_ok & edits_coda_ok).sum()),
        early_only=int((clean_ok & edits_all_ok & ~edits_coda_ok).sum()),
        late_only=int((clean_ok & ~edits_all_ok & edits_coda_ok).sum()),
        neither=int((clean_ok & ~edits_all_ok & ~edits_coda_ok).sum()),
    )
    assert (
        timing_among_clean["both"]
        + timing_among_clean["early_only"]
        + timing_among_clean["late_only"]
        + timing_among_clean["neither"]
        == timing_among_clean["clean_n"]
    )

    by_fact_order = {}
    for label, mask in (("f0_lt_f1", ~f1_before_f0), ("f1_lt_f0", f1_before_f0)):
        n_m = int(mask.sum())
        by_fact_order[label] = dict(
            n=n_m,
            clean_ok=float(clean_ok[mask].mean()) if n_m else None,
            primary_joint_pass=float(primary_joint_pass[mask].mean()) if n_m else None,
            coda_joint_pass=float(coda_joint_pass[mask].mean()) if n_m else None,
        )

    by_depth: dict[str, dict[str, Any]] = {}
    for d in sorted(set(int(x) for x in depths.tolist())):
        m = depths == d
        by_depth[f"d{d}"] = dict(
            n=int(m.sum()),
            clean_ok=float(clean_ok[m].mean()),
            primary_joint_pass=float(primary_joint_pass[m].mean()),
            coda_joint_pass=float(coda_joint_pass[m].mean()),
        )

    return dict(
        n=N,
        f1_before_f0=f1_before_f0,
        pass_corner_acc=[float(pass_corner_ok[:, :, p].mean()) for p in range(3)],
        pass_graph_acc=[float(pass_graph_ok[:, p].mean()) for p in range(3)],
        clean_corner_acc=clean_corner_acc,
        clean_ok=clean_ok,
        q1_ok=q1_ok,
        edits_all_ok=edits_all_ok,
        primary_joint_pass=primary_joint_pass,
        edits_6edge_ok=edits_6edge_ok,
        primary_6edge_pass=primary_6edge_pass,
        edits_coda_ok=edits_coda_ok,
        coda_joint_pass=coda_joint_pass,
        arm_corner_ok=arm_corner_ok,
        arm_graph_ok=arm_graph_ok,
        arm_taxonomy=arm_taxonomy,
        arm_margins=arm_margins,
        timing_among_clean=timing_among_clean,
        by_fact_order=by_fact_order,
        by_depth=by_depth,
    )


def _subset_binary_contrast(
    b1: np.ndarray,
    b0: np.ndarray,
    mask: np.ndarray,
    e1_spec: dict,
    tag: str,
    n_boot: int,
) -> dict[str, Any]:
    n_m = int(mask.sum())
    if n_m == 0:
        return dict(n=0, rate_new=None, rate_ref=None, delta=None, ci=None, wins=0, losses=0, mcnemar_p=None)
    s1, s0 = b1[mask], b0[mask]
    diff = s1.astype(np.float64) - s0.astype(np.float64)
    wins = int((s1 & ~s0).sum())
    losses = int((~s1 & s0).sum())
    assert abs((wins - losses) / n_m - float(diff.mean())) < 1e-12
    return dict(
        n=n_m,
        rate_new=float(s1.mean()),
        rate_ref=float(s0.mean()),
        delta=float(diff.mean()),
        ci=paired_bootstrap_ci(diff, e1_spec, tag, n_boot=n_boot),
        wins=wins,
        losses=losses,
        mcnemar_p=exact_mcnemar_p(wins, losses),
    )


def paired_model_contrast(
    res_new: dict[str, Any],
    res_ref: dict[str, Any],
    e1_spec: dict,
    tag: str,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Paired graph-level contrast `res_new - res_ref` with exact accounting & fact-order stratification."""
    N = int(res_new["n"])
    assert N == int(res_ref["n"])
    f1_lt_f0 = res_new["f1_before_f0"]
    assert np.array_equal(f1_lt_f0, res_ref["f1_before_f0"])
    all_mask = np.ones(N, dtype=np.bool_)

    c1, c0 = res_new["clean_ok"], res_ref["clean_ok"]
    p1, p0 = res_new["primary_joint_pass"], res_ref["primary_joint_pass"]
    e1, e0 = res_new["edits_all_ok"], res_ref["edits_all_ok"]
    cd1, cd0 = res_new["coda_joint_pass"], res_ref["coda_joint_pass"]
    ec1, ec0 = res_new["edits_coda_ok"], res_ref["edits_coda_ok"]

    prim = _subset_binary_contrast(p1, p0, all_mask, e1_spec, f"{tag}/primary", n_boot)
    clean = _subset_binary_contrast(c1, c0, all_mask, e1_spec, f"{tag}/clean", n_boot)
    coda = _subset_binary_contrast(cd1, cd0, all_mask, e1_spec, f"{tag}/coda", n_boot)
    p6 = _subset_binary_contrast(
        res_new["primary_6edge_pass"], res_ref["primary_6edge_pass"], all_mask, e1_spec, f"{tag}/primary_6edge", n_boot
    )

    common = c1 & c0
    newly_clean_pass = int((c1 & ~c0 & e1).sum())
    lost_clean_pass = int((~c1 & c0 & e0).sum())
    cc = _subset_binary_contrast(e1, e0, common, e1_spec, f"{tag}/common_clean", n_boot)
    cc_coda = _subset_binary_contrast(ec1, ec0, common, e1_spec, f"{tag}/common_clean_coda", n_boot)

    assert (prim["wins"] - prim["losses"]) == (
        newly_clean_pass - lost_clean_pass + cc["wins"] - cc["losses"]
    ), "primary gain accounting identity violated!"

    # Fact-order stratification (kills conditional-copy-last / conditional-copy-first shortcuts!)
    by_order = {}
    for label, omask in (("f0_lt_f1", ~f1_lt_f0), ("f1_lt_f0", f1_lt_f0)):
        by_order[label] = dict(
            primary=_subset_binary_contrast(p1, p0, omask, e1_spec, f"{tag}/{label}/primary", n_boot),
            common_clean=_subset_binary_contrast(e1, e0, common & omask, e1_spec, f"{tag}/{label}/cc", n_boot),
        )

    return dict(
        n=N,
        primary=prim,
        primary_6edge=p6,
        clean_native=clean,
        accounting=dict(
            net_primary_gain=prim["wins"] - prim["losses"],
            newly_clean_pass=newly_clean_pass,
            lost_clean_pass=lost_clean_pass,
            common_clean_wins=cc["wins"],
            common_clean_losses=cc["losses"],
        ),
        common_clean_all_stage=cc,
        coda_unconditional=coda,
        common_clean_coda=cc_coda,
        by_fact_order=by_order,
    )


def graph_clustered_seed_summary(
    outcomes_by_seed: dict[str, dict[str, Any]],
    base_outcome: dict[str, Any],
    seed_ids: list[str],
    e1_spec: dict,
    tag: str,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Graph-clustered (seed-averaged within each graph g) inference respecting shared-graph dependence.

    Never pools 3 x 128 as 384 independent samples: averages the seeds' binary outcomes within each
    independent graph g in 0..N-1, then bootstraps over graphs + runs exact two-sided sign test.
    Computes:
      - unconditional `primary`
      - pre-treatment-only Base-clean `base_clean_primary` + `base_clean_by_fact_order` (kills collider bias!)
      - strict shared-denominator `common_clean_all_seeds` + `common_clean_by_fact_order` with `per_seed`
        and `own_per_seed` means (kills mixed-shortcut ensembles and copy-first/copy-last shortcuts!).
    """
    N = int(base_outcome["n"])
    f1_lt_f0 = base_outcome["f1_before_f0"]
    p0 = base_outcome["primary_joint_pass"].astype(np.float64)
    c0 = base_outcome["clean_ok"]
    e0 = base_outcome["edits_all_ok"].astype(np.float64)

    p_diffs = np.stack([outcomes_by_seed[s]["primary_joint_pass"].astype(np.float64) - p0 for s in seed_ids], axis=0)
    d_prim_g = p_diffs.mean(axis=0)  # [N]
    prim_ci = paired_bootstrap_ci(d_prim_g, e1_spec, f"{tag}/clustered_primary", n_boot=n_boot)
    prim_p = exact_sign_test_p(d_prim_g)
    seed_prim_deltas = {s: float(p_diffs[i].mean()) for i, s in enumerate(seed_ids)}

    # Pre-treatment-only Base-clean primary contrast: d_base_clean_g = mean_s(p_s - p0)[c0]
    # Eliminates post-treatment collider / lost_clean_pass selection bias in common_clean_all_seeds!
    bc_n = int(c0.sum())
    if bc_n > 0:
        d_bc_sub = d_prim_g[c0]
        bc_mean = float(d_bc_sub.mean())
        bc_ci = paired_bootstrap_ci(d_bc_sub, e1_spec, f"{tag}/clustered_base_clean", n_boot=n_boot)
        bc_p = exact_sign_test_p(d_bc_sub)
        seed_bc_deltas: dict[str, float | None] = {s: float(p_diffs[i, c0].mean()) for i, s in enumerate(seed_ids)}
    else:
        bc_mean, bc_ci, bc_p = None, None, None
        seed_bc_deltas = {s: None for s in seed_ids}

    order_bc: dict[str, dict[str, Any]] = {}
    for label, omask in (("f0_lt_f1", ~f1_lt_f0), ("f1_lt_f0", f1_lt_f0)):
        m = c0 & omask
        nm = int(m.sum())
        if nm > 0:
            sub = d_prim_g[m]
            order_bc[label] = dict(
                n=nm,
                mean=float(sub.mean()),
                ci=paired_bootstrap_ci(sub, e1_spec, f"{tag}/clustered_base_clean_{label}", n_boot=n_boot),
                sign_p=exact_sign_test_p(sub),
                per_seed={s: float(p_diffs[i, m].mean()) for i, s in enumerate(seed_ids)},
            )
        else:
            order_bc[label] = dict(
                n=0, mean=None, ci=None, sign_p=None, per_seed={s: None for s in seed_ids}
            )

    # Common-clean across ALL seeds and base (strict shared denominator across seeds!)
    cc_all = c0.copy()
    for s in seed_ids:
        cc_all &= outcomes_by_seed[s]["clean_ok"]
    cc_n = int(cc_all.sum())
    e_diffs = np.stack([outcomes_by_seed[s]["edits_all_ok"].astype(np.float64) - e0 for s in seed_ids], axis=0)
    d_cc_g = e_diffs.mean(axis=0)  # [N]
    if cc_n > 0:
        d_cc_sub = d_cc_g[cc_all]
        cc_mean = float(d_cc_sub.mean())
        cc_ci = paired_bootstrap_ci(d_cc_sub, e1_spec, f"{tag}/clustered_cc", n_boot=n_boot)
        cc_p = exact_sign_test_p(d_cc_sub)
        seed_cc_deltas: dict[str, float | None] = {s: float(e_diffs[i, cc_all].mean()) for i, s in enumerate(seed_ids)}
    else:
        cc_mean, cc_ci, cc_p = None, None, None
        seed_cc_deltas = {s: None for s in seed_ids}

    # Fact-order stratified graph-clustered common-clean with per_seed AND own_per_seed
    # (kills copy-first/copy-last shortcuts AND mixed-shortcut ensembles like s0/s2=copy_last, s1=copy_first!)
    order_cc: dict[str, dict[str, Any]] = {}
    for label, omask in (("f0_lt_f1", ~f1_lt_f0), ("f1_lt_f0", f1_lt_f0)):
        m = cc_all & omask
        nm = int(m.sum())
        own_per_seed: dict[str, float | None] = {}
        for i, s in enumerate(seed_ids):
            own_m = c0 & outcomes_by_seed[s]["clean_ok"] & omask
            own_per_seed[s] = float(e_diffs[i, own_m].mean()) if own_m.any() else None
        if nm > 0:
            sub = d_cc_g[m]
            order_cc[label] = dict(
                n=nm,
                mean=float(sub.mean()),
                ci=paired_bootstrap_ci(sub, e1_spec, f"{tag}/clustered_cc_{label}", n_boot=n_boot),
                sign_p=exact_sign_test_p(sub),
                per_seed={s: float(e_diffs[i, m].mean()) for i, s in enumerate(seed_ids)},
                own_per_seed=own_per_seed,
            )
        else:
            order_cc[label] = dict(
                n=0,
                mean=None,
                ci=None,
                sign_p=None,
                per_seed={s: None for s in seed_ids},
                own_per_seed=own_per_seed,
            )

    return dict(
        seeds=list(seed_ids),
        n=N,
        primary=dict(
            mean=float(d_prim_g.mean()),
            ci=prim_ci,
            sign_p=prim_p,
            per_seed=seed_prim_deltas,
        ),
        base_clean_primary=dict(
            n=bc_n,
            mean=bc_mean,
            ci=bc_ci,
            sign_p=bc_p,
            per_seed=seed_bc_deltas,
        ),
        base_clean_by_fact_order=order_bc,
        common_clean_all_seeds=dict(
            n=cc_n,
            mean=cc_mean,
            ci=cc_ci,
            sign_p=cc_p,
            per_seed=seed_cc_deltas,
        ),
        common_clean_by_fact_order=order_cc,
    )


def check_base_gate_status(
    base_reports: dict[str, dict[str, Any]],
    e1_spec: dict,
) -> dict[str, Any]:
    """Explicit standalone Base accuracy gate (runs even when ONLY Base shards are present!)."""
    gates = e1_spec["gates"]
    min_corner = float(gates["minBaseCornerAcc"])
    min_graph = float(gates["minBaseGraphAcc"])
    eval_ws = list(e1_spec["evalWordings"])
    per_w = {}
    reasons = []
    for w in eval_ws:
        if w not in base_reports:
            reasons.append(f"missing base wording {w!r}")
            continue
        r = base_reports[w]
        c_acc = float(r["clean_corner_acc"])
        g_acc = float(r["clean_ok_rate"])
        ok_w = (c_acc >= min_corner) and (g_acc >= min_graph)
        per_w[w] = dict(
            clean_corner_acc=c_acc,
            clean_graph_acc=g_acc,
            q1_ok_rate=float(r["q1_ok_rate"]),
            primary_joint_pass=float(r["primary_joint_pass_rate"]),
            passed=ok_w,
        )
        if not ok_w:
            reasons.append(
                f"base {w}: corner_acc={c_acc:.3f} (need >= {min_corner:.2f}), "
                f"graph_acc={g_acc:.3f} (need >= {min_graph:.2f})"
            )
    return dict(passed=(len(reasons) == 0), reasons=reasons, per_wording=per_w)


def _check_clustered_gates(cl: dict[str, Any], alpha: float) -> dict[str, bool]:
    """Evaluate primary, pre-treatment base_clean_primary, common_clean, and both_fact_orders gates on one clustered summary."""
    p = cl["primary"]
    all_seeds_pos_p = bool(p["per_seed"]) and all(v > 0.0 for v in p["per_seed"].values())
    prim_sig = bool(all_seeds_pos_p and p["mean"] > 0.0 and p["ci"][0] > 0.0 and p["sign_p"] < alpha)

    bc = cl["base_clean_primary"]
    if bc["n"] > 0 and bc["mean"] is not None:
        all_seeds_pos_bc = bool(bc["per_seed"]) and all((v is not None and v > 0.0) for v in bc["per_seed"].values())
        bc_overall_ok = bool(all_seeds_pos_bc and bc["mean"] > 0.0 and bc["ci"][0] > 0.0 and bc["sign_p"] < alpha)
    else:
        bc_overall_ok = False
    bc_fo = cl["base_clean_by_fact_order"]
    bc_ord_ok = True
    for label in ("f0_lt_f1", "f1_lt_f0"):
        bo = bc_fo[label]
        ok_bo = bool(
            bo["n"] > 0
            and bo["mean"] is not None
            and bool(bo["per_seed"])
            and all((v is not None and v > 0.0) for v in bo["per_seed"].values())
            and bo["mean"] > 0.0
            and bo["ci"][0] > 0.0
            and bo["sign_p"] < alpha
        )
        bc_ord_ok = bc_ord_ok and ok_bo
    base_clean_sig = bool(bc_overall_ok and bc_ord_ok)

    cc = cl["common_clean_all_seeds"]
    if cc["n"] > 0 and cc["mean"] is not None:
        all_seeds_pos_cc = bool(cc["per_seed"]) and all((v is not None and v > 0.0) for v in cc["per_seed"].values())
        cc_sig = bool(all_seeds_pos_cc and cc["mean"] > 0.0 and cc["ci"][0] > 0.0 and cc["sign_p"] < alpha)
    else:
        cc_sig = False

    fo = cl["common_clean_by_fact_order"]
    ord_ok = True
    for label in ("f0_lt_f1", "f1_lt_f0"):
        o = fo[label]
        own_ps = o.get("own_per_seed", o.get("per_seed", {}))
        ok_o = bool(
            o["n"] > 0
            and o["mean"] is not None
            and bool(o.get("per_seed"))
            and all((v is not None and v > 0.0) for v in o["per_seed"].values())
            and bool(own_ps)
            and all((v is not None and v > 0.0) for v in own_ps.values())
            and o["mean"] > 0.0
            and o["ci"][0] > 0.0
            and o["sign_p"] < alpha
        )
        ord_ok = ord_ok and ok_o

    return dict(
        primary=prim_sig,
        base_clean_primary=base_clean_sig,
        common_clean=cc_sig,
        both_fact_orders=ord_ok,
    )


def evaluate_e1_falsification(
    mode: str,
    clustered_by_w: dict[str, dict[str, Any]],
    clustered_fresh_by_w: dict[str, dict[str, Any]],
    base_gate: dict[str, Any],
    base_primary_by_w: dict[str, float],
    prose_ext_deltas: list[float],
    e1_spec: dict,
    *,
    prose_incomplete: bool = False,
) -> dict[str, Any]:
    """Pre-declared graph-clustered falsification verdict (never fooled by non-independent s0 carrying
    weak fresh s1/s2, mixed-shortcut ensembles, post-treatment collider/lost_clean_pass bias,
    4/0 bootstrap, copy-first/copy-last shortcuts, prose collapse, native-only gain, or ceiling)."""
    gates = e1_spec["gates"]
    alpha = float(gates["alpha"])
    ceil_thr = float(gates["ceilingPrimaryAcc"])
    null_ub = float(gates["nullUpperBound"])
    max_prose_d = float(gates["maxProseNllDelta"])
    eval_ws = list(e1_spec["evalWordings"])
    fresh_seeds = [str(s["id"]) for s in e1_spec["trainSeeds"] if str(s["id"]) != "s0"]

    if not base_gate["passed"]:
        return dict(verdict="BASE_ACC_BELOW_GATE", base_gate=base_gate)

    if any(w not in clustered_by_w for w in eval_ws):
        return dict(verdict="INCOMPLETE", missing=[w for w in eval_ws if w not in clustered_by_w])
    if fresh_seeds and any(w not in clustered_fresh_by_w for w in eval_ws):
        return dict(verdict="INCOMPLETE", missing_fresh=[w for w in eval_ws if w not in clustered_fresh_by_w])

    if any(base_primary_by_w.get(w, 0.0) >= ceil_thr for w in eval_ws):
        return dict(verdict="CEILING", base_primary=base_primary_by_w)

    prim_ok_by_w: dict[str, bool] = {}
    base_clean_ok_by_w: dict[str, bool] = {}
    cc_ok_by_w: dict[str, bool] = {}
    order_ok_by_w: dict[str, bool] = {}
    fresh_by_w: dict[str, dict[str, bool]] = {}
    null_or_neg_by_w: dict[str, bool] = {}

    for w in eval_ws:
        cl = clustered_by_w[w]
        clf = clustered_fresh_by_w[w] if fresh_seeds else cl

        g_all = _check_clustered_gates(cl, alpha)
        g_fresh = _check_clustered_gates(clf, alpha)
        fresh_by_w[w] = g_fresh

        # BOTH full 3-seed AND fresh prospective (s1, s2) must pass every transfer gate!
        prim_ok_by_w[w] = bool(g_all["primary"] and g_fresh["primary"])
        base_clean_ok_by_w[w] = bool(g_all["base_clean_primary"] and g_fresh["base_clean_primary"])
        cc_ok_by_w[w] = bool(g_all["common_clean"] and g_fresh["common_clean"])
        order_ok_by_w[w] = bool(g_all["both_fact_orders"] and g_fresh["both_fact_orders"])

        # Clearly falsified if negative/zero mean, seed reversal, OR 95% upper bound < null_ub (full OR fresh!)
        p = cl["primary"]
        pf = clf["primary"]
        seed_rev = any(v <= 0.0 for v in p["per_seed"].values()) or any(v <= 0.0 for v in pf["per_seed"].values())
        null_or_neg_by_w[w] = bool(
            p["mean"] <= 0.0
            or pf["mean"] <= 0.0
            or seed_rev
            or p["ci"][1] < null_ub
            or pf["ci"][1] < null_ub
        )

    prose_degraded = bool(prose_ext_deltas and max(prose_ext_deltas) > max_prose_d)
    rep_prim = all(prim_ok_by_w.values())
    rep_cc = all(cc_ok_by_w.values()) and all(order_ok_by_w.values()) and all(base_clean_ok_by_w.values())

    if rep_prim and rep_cc:
        if prose_degraded:
            verdict = "PROSE_DEGRADED"
        elif prose_incomplete:
            verdict = "INCOMPLETE"
        else:
            verdict = "REPLICATED_COMMON_CLEAN_TRANSFER"
    elif rep_prim and not rep_cc:
        verdict = "NATIVE_ONLY_OR_UNCONFIRMED_COMMON_CLEAN"
    elif any(null_or_neg_by_w.values()):
        verdict = "FALSIFIED_NO_REPLICATED_TRANSFER"
    else:
        verdict = "INCONCLUSIVE"

    return dict(
        mode=mode,
        verdict=verdict,
        prose_degraded=prose_degraded,
        prose_incomplete=prose_incomplete,
        max_prose_ext_delta=max(prose_ext_deltas) if prose_ext_deltas else None,
        primary_by_wording=prim_ok_by_w,
        base_clean_by_wording=base_clean_ok_by_w,
        common_clean_by_wording=cc_ok_by_w,
        both_fact_orders_by_wording=order_ok_by_w,
        fresh_by_wording=fresh_by_w,
        clustered=clustered_by_w,
        clustered_fresh_s1_s2=clustered_fresh_by_w,
    )


# --------------------------------------------------------------------------- Shard verifiers
def verify_e1_shard(
    shard_path: Path,
    e1_spec: dict,
    *,
    n_boot: int = 2000,
    allow_small_n: bool = False,
) -> tuple[list[tuple[str, str]], dict]:
    """Fail-closed verification of one E1 2x2 audit .npz shard."""
    errors: list[tuple[str, str]] = []

    def fail(code: str, msg: str):
        errors.append((code, msg))

    gates = e1_spec["gates"]
    tol = float(gates["parityTol"])
    min_act = float(gates["minEditActivity"])
    max_bytes = int(gates["maxShardBytes"])
    max_seq = int(gates["maxSeqLen"])
    eot = int(e1_spec["eotTokenId"])
    valid_depths = set(int(d) for d in e1_spec["depths"])
    valid_wordings = set(str(w) for w in e1_spec["evalWordings"])
    want_count = int(e1_spec["evalCount"])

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

    if meta["schema"] != E1_SCHEMA:
        fail("BAD_SCHEMA", f"unexpected schema {meta['schema']!r} != {E1_SCHEMA!r}")
    want_sha = e1_pairs.e1_spec_sha256(e1_spec)
    if meta["e1_spec_sha256"] != want_sha:
        fail("BAD_SPEC_DIGEST", f"e1_spec_sha256 {meta['e1_spec_sha256']} != {want_sha}")
    wording = str(meta["wording"])
    if wording not in valid_wordings:
        fail("BAD_WORDING", f"wording {wording!r} not in evalWordings={sorted(valid_wordings)}")
    if list(meta["arm_names"]) != list(ARM_NAMES):
        fail("BAD_ARMS", f"arm_names mismatch: {meta['arm_names']}")
    if list(meta["fw_state_names"]) != list(FW_STATE_NAMES):
        fail("BAD_META", f"fw_state_names mismatch: {meta['fw_state_names']}")
    if list(meta["corners"]) != list(e1_pairs.CORNER_NAMES):
        fail("BAD_META", f"corners mismatch: {meta['corners']}")
    if list(meta["candidate_roles"]) != list(e1_pairs.CANDIDATE_ROLES):
        fail("BAD_META", f"candidate_roles mismatch: {meta['candidate_roles']}")
    for dk in ("script_sha256", "pairs_sha256"):
        if not _is_valid_digest(meta[dk]):
            fail("BAD_DIGEST", f"meta[{dk!r}] is not a valid non-degenerate 64-hex SHA-256")

    for arr_k in REQUIRED_INPUT_ARRAYS:
        if arr_k not in z:
            fail("MISSING_ARRAY", f"missing input array {arr_k!r}")
    if any(c == "MISSING_ARRAY" for c, _ in errors):
        return errors, {"meta": meta}

    corner_ids = z["corner_ids"]
    seq_lens = z["seq_lens"]
    fact_pos = z["fact_pos"]
    q1_pred_pos = z["q1_pred_pos"]
    q2_pred_pos = z["q2_pred_pos"]
    cand_tokens = z["cand_tokens"]
    depths = z["depths"]
    q1_depths = z["q1_depths"]
    wording_ans_tokens = z["wording_ans_tokens"]

    N = int(seq_lens.shape[0])
    if N != int(meta["count"]) or N < 1:
        fail("BAD_SHAPE", f"count mismatch: seq_lens.shape={seq_lens.shape}, meta.count={meta['count']}")
        return errors, {"meta": meta}
    if (not allow_small_n) and N != want_count:
        fail("BAD_COUNT", f"{shard_path.name}: count={N} != spec.evalCount={want_count}")
    if corner_ids.ndim != 3 or corner_ids.shape[:2] != (N, 4):
        fail("BAD_SHAPE", f"corner_ids shape {corner_ids.shape} != ({N}, 4, T)")
        return errors, {"meta": meta}
    if (
        fact_pos.shape != (N, 2)
        or q1_pred_pos.shape != (N,)
        or q2_pred_pos.shape != (N,)
        or cand_tokens.shape != (N, 5)
        or depths.shape != (N,)
        or q1_depths.shape != (N,)
        or wording_ans_tokens.ndim != 1
        or len(wording_ans_tokens) < 5
    ):
        fail("BAD_SHAPE", "input coordinate/candidate array shape mismatch")
        return errors, {"meta": meta}

    M = int(wording_ans_tokens.shape[0])
    ans_to_col = {int(tok): idx for idx, tok in enumerate(wording_ans_tokens.tolist())}
    if len(ans_to_col) != M:
        fail("BAD_CANDIDATES", "duplicate token IDs in wording_ans_tokens")

    missing_eot = 0
    bad_pred = 0
    non_distinct = 0
    bad_edge_diff = 0
    bad_depth = 0
    unique_seqs: set[tuple[int, ...]] = set()
    for g in range(N):
        L = int(seq_lens[g])
        if L < 6 or L >= max_seq or L > corner_ids.shape[2]:
            fail("SEQ_TOO_LONG", f"graph {g}: invalid seq_len {L}")
            continue
        p1, p2 = int(q1_pred_pos[g]), int(q2_pred_pos[g])
        f0, f1 = int(fact_pos[g, 0]), int(fact_pos[g, 1])
        cands = [int(x) for x in cand_tokens[g].tolist()]
        if len(set(cands)) != 5 or not all(t in ans_to_col for t in cands):
            non_distinct += 1
            continue
        if int(depths[g]) not in valid_depths:
            bad_depth += 1
        t_a0, t_a1, t_b0, t_b1, t_c = cands

        seqs_g = [corner_ids[g, c, :L] for c in range(4)]
        for s in seqs_g:
            unique_seqs.add(tuple(int(x) for x in s.tolist()))
        if any(int(s[0]) != eot for s in seqs_g):
            missing_eot += 1
            continue
        if not (0 < f0 < p1 and 0 < f1 < p1 and f0 != f1 and p1 + 1 < p2 < L - 1):
            bad_pred += 1
            continue

        pred_ok = True
        for c in range(4):
            s = seqs_g[c]
            want_q2 = t_a0 if (c >> 1) == 0 else t_a1
            want_alt = t_b0 if (c & 1) == 0 else t_b1
            if (
                int(s[p2]) != int(seqs_g[0][p2])
                or int(s[p2]) == want_q2
                or int(s[p2 + 1]) != want_q2
                or int(s[p1 + 1]) != t_c
                or int(s[f0]) != want_q2
                or int(s[f1]) != want_alt
            ):
                pred_ok = False
                break
        if not pred_ok:
            bad_pred += 1
            continue

        edge_ok = True
        for c in range(4):
            d_tgt = np.where(seqs_g[c] != seqs_g[c ^ 2])[0].tolist()
            d_dis = np.where(seqs_g[c] != seqs_g[c ^ 1])[0].tolist()
            d_jnt = np.where(seqs_g[c] != seqs_g[c ^ 3])[0].tolist()
            if d_tgt != sorted([f0, p2 + 1]) or d_dis != [f1] or d_jnt != sorted([f0, f1, p2 + 1]):
                edge_ok = False
                break
        if not edge_ok:
            bad_edge_diff += 1

    if len(unique_seqs) != 4 * N:
        fail("DUPLICATE_GRAPHS", f"only {len(unique_seqs)}/{4 * N} unique corner sequences (fabricated/repeated graphs)")
    if missing_eot:
        fail("MISSING_EOT", f"{missing_eot}/{N} graphs missing EOT={eot} at index 0")
    if non_distinct:
        fail("NON_DISTINCT_VALUES", f"{non_distinct}/{N} graphs violate 5 pairwise-distinct candidate values")
    if bad_pred:
        fail("BROKEN_WRONG_PRED_SITE", f"{bad_pred}/{N} graphs fail Q1/Q2 prediction-site or fact-slot invariants")
    if bad_edge_diff:
        fail("BAD_EDGE_DIFF", f"{bad_edge_diff}/{N} graphs fail exact per-edge diff invariants")
    if (not np.issubdtype(depths.dtype, np.integer)) or any(int(x) not in valid_depths for x in depths.tolist()):
        bad_depth_all = (
            sum(1 for x in depths.tolist() if int(x) not in valid_depths)
            if np.issubdtype(depths.dtype, np.integer)
            else N
        )
        fail("BAD_DEPTH", f"{bad_depth_all}/{N} graphs have depth outside {sorted(valid_depths)}")
    elif (not allow_small_n) and len(valid_depths) > 0 and (N % len(valid_depths) == 0):
        want_per_depth = N // len(valid_depths)
        for d in sorted(valid_depths):
            got_d = int((depths == d).sum())
            if got_d != want_per_depth:
                fail("BAD_DEPTH", f"unbalanced depths: depth {d} has {got_d}/{N} graphs (expected {want_per_depth})")

    if (not np.issubdtype(q1_depths.dtype, np.integer)) or any(int(x) not in (0, 1, 2, 3) for x in q1_depths.tolist()):
        bad_q1_depth = (
            sum(1 for x in q1_depths.tolist() if int(x) not in (0, 1, 2, 3))
            if np.issubdtype(q1_depths.dtype, np.integer)
            else N
        )
        fail("BAD_DEPTH", f"{bad_q1_depth}/{N} graphs have q1_depth outside [0, 1, 2, 3]")

    model_tags = list(meta["model_tags"])
    if not model_tags:
        fail("BAD_META", "empty model_tags")
        return errors, {"meta": meta}
    if len(model_tags) != len(set(model_tags)):
        fail("BAD_MODEL_TAG", f"duplicate entries in model_tags: {model_tags}")

    K = len(ARM_NAMES)
    model_reports: dict[str, Any] = {}
    model_outcomes: dict[str, dict[str, Any]] = {}
    cand_cols = np.array([[ans_to_col.get(int(t), -1) for t in cand_tokens[g]] for g in range(N)], dtype=np.int32)
    seeds_by_id = {str(s["id"]): s for s in e1_spec["trainSeeds"]}
    valid_model_tags = {"base"} | {f"{m}_{s}" for m in e1_spec["modes"] for s in seeds_by_id}

    for mtag in model_tags:
        if mtag not in valid_model_tags:
            fail("BAD_MODEL_TAG", f"unexpected model_tag {mtag!r} not in {sorted(valid_model_tags)}")
        prov = meta["models"].get(mtag)
        if not isinstance(prov, dict):
            fail("MISSING_META", f"missing model provenance for {mtag!r}")
            continue
        for dk in ("weights_header_sha256", "config_sha256", "tokenizer_sha256", "runner_sha256", "lib_sha256"):
            if not _is_valid_digest(prov.get(dk)):
                fail("BAD_DIGEST", f"{mtag}: provenance[{dk!r}] is not a valid non-degenerate 64-hex SHA-256")

        # Validate LoRA seed metadata identity whenever mtag is a trained adapter `{mode}_{sid}`
        if mtag != "base" and mtag in valid_model_tags:
            for mode in e1_spec["modes"]:
                if mtag.startswith(f"{mode}_"):
                    sid = mtag[len(mode) + 1 :]
                    if sid in seeds_by_id:
                        scfg = seeds_by_id[sid]
                        if prov.get("lora_mode") != mode or prov.get("lora_seed_id") != sid:
                            fail("BAD_SEED_IDENTITY", f"{mtag}: lora_mode/lora_seed_id mismatch in provenance")
                        if prov.get("lora_data_seed") != scfg["dataSeed"] or prov.get("lora_init_seed") != int(scfg["initSeed"]):
                            fail("BAD_SEED_IDENTITY", f"{mtag}: data_seed/init_seed mismatch vs e1_spec.trainSeeds")
                        if prov.get("lora_steps") != int(e1_spec["trainSteps"]):
                            fail("BAD_SEED_IDENTITY", f"{mtag}: lora_steps {prov.get('lora_steps')} != {e1_spec['trainSteps']}")
                        if not _is_valid_digest(prov.get("lora_merged_weights_sha256")):
                            fail("BAD_SEED_IDENTITY", f"{mtag}: invalid lora_merged_weights_sha256")
                        if not _is_valid_digest(prov.get("train_seqs_sha256")):
                            fail("BAD_SEED_IDENTITY", f"{mtag}: invalid train_seqs_sha256")

        missing_k = [k for k in REQUIRED_MODEL_ARRAYS if f"{mtag}:{k}" not in z]
        if missing_k:
            fail("MISSING_ARRAY", f"{mtag}: missing arrays {missing_k}")
            continue

        pass_cand_lp = z[f"{mtag}:pass_cand_lp"]
        pass_wording_lp = z[f"{mtag}:pass_wording_lp"]
        pass_top1 = z[f"{mtag}:pass_top1"]
        pass_top1_lp = z[f"{mtag}:pass_top1_lp"]
        pass_fw = z[f"{mtag}:pass_fw"]
        q1_nat_top1 = z[f"{mtag}:q1_nat_top1"]
        q1_nat_lp = z[f"{mtag}:q1_nat_lp"]
        arm_cand_lp = z[f"{mtag}:arm_cand_lp"]
        arm_wording_lp = z[f"{mtag}:arm_wording_lp"]
        arm_top1 = z[f"{mtag}:arm_top1"]
        arm_top1_lp = z[f"{mtag}:arm_top1_lp"]
        arm_fw = z[f"{mtag}:arm_fw"]
        pc_cand_lp = z[f"{mtag}:partner_carry_cand_lp"]
        pc_wording_lp = z[f"{mtag}:partner_carry_wording_lp"]
        pc_top1 = z[f"{mtag}:partner_carry_top1"]
        pc_top1_lp = z[f"{mtag}:partner_carry_top1_lp"]
        pc_fw = z[f"{mtag}:partner_carry_fw"]
        h5_causal_err = z[f"{mtag}:h5_causal_err"]
        h5_wrong_gap = z[f"{mtag}:h5_wrong_donor_gap"]
        donor_errs = {dk: z[f"{mtag}:{dk}"] for dk in DONOR_ERR_KEYS}

        want_shapes = [
            ("pass_cand_lp", pass_cand_lp.shape, (N, 4, 3, 5)),
            ("pass_wording_lp", pass_wording_lp.shape, (N, 4, 3, M)),
            ("pass_top1", pass_top1.shape, (N, 4, 3)),
            ("pass_top1_lp", pass_top1_lp.shape, (N, 4, 3)),
            ("pass_fw", pass_fw.shape, (N, 4, 3, N_FW_STATES)),
            ("q1_nat_top1", q1_nat_top1.shape, (N, 4)),
            ("q1_nat_lp", q1_nat_lp.shape, (N, 4)),
            ("arm_cand_lp", arm_cand_lp.shape, (N, 4, K, 5)),
            ("arm_wording_lp", arm_wording_lp.shape, (N, 4, K, M)),
            ("arm_top1", arm_top1.shape, (N, 4, K)),
            ("arm_top1_lp", arm_top1_lp.shape, (N, 4, K)),
            ("arm_fw", arm_fw.shape, (N, 4, K, N_FW_STATES)),
            ("partner_carry_cand_lp", pc_cand_lp.shape, (N, 4, 5)),
            ("partner_carry_wording_lp", pc_wording_lp.shape, (N, 4, M)),
            ("partner_carry_top1", pc_top1.shape, (N, 4)),
            ("partner_carry_top1_lp", pc_top1_lp.shape, (N, 4)),
            ("partner_carry_fw", pc_fw.shape, (N, 4, N_FW_STATES)),
            ("h5_causal_err", h5_causal_err.shape, (N,)),
            ("h5_wrong_donor_gap", h5_wrong_gap.shape, (N,)),
        ] + [(dk, donor_errs[dk].shape, (N,)) for dk in DONOR_ERR_KEYS]
        shape_bad = False
        for nm, got_s, want_s in want_shapes:
            if got_s != want_s:
                fail("BAD_SHAPE", f"{mtag}:{nm} shape {got_s} != {want_s}")
                shape_bad = True
        if shape_bad:
            continue

        float_arrays = [
            ("pass_cand_lp", pass_cand_lp), ("pass_wording_lp", pass_wording_lp),
            ("pass_top1_lp", pass_top1_lp), ("pass_fw", pass_fw), ("q1_nat_lp", q1_nat_lp),
            ("arm_cand_lp", arm_cand_lp), ("arm_wording_lp", arm_wording_lp),
            ("arm_top1_lp", arm_top1_lp), ("arm_fw", arm_fw),
            ("partner_carry_cand_lp", pc_cand_lp), ("partner_carry_wording_lp", pc_wording_lp),
            ("partner_carry_top1_lp", pc_top1_lp), ("partner_carry_fw", pc_fw),
            ("h5_causal_err", h5_causal_err), ("h5_wrong_donor_gap", h5_wrong_gap),
        ] + [(dk, donor_errs[dk]) for dk in DONOR_ERR_KEYS]
        non_finite = False
        for nm, arr in float_arrays:
            if not np.isfinite(arr).all():
                fail("NON_FINITE", f"{mtag}:{nm} contains NaN/Inf")
                non_finite = True
        if non_finite:
            continue

        # Algebraic log-prob & unconstrained top-1 consistency across pass, arm, partner_carry, AND q1_nat!
        lp_tol = max(tol, 1e-4)
        vocab_size = int(e1_spec.get("vocabSize", 200058))
        min_top1_lp = -math.log(vocab_size) - lp_tol
        if float(np.max(q1_nat_lp)) > lp_tol:
            fail("INCONSISTENT_TOP1_LP", f"{mtag}:q1_nat_lp has positive log-prob {float(np.max(q1_nat_lp)):.3e} > {lp_tol}")
        if int(np.min(q1_nat_top1)) < 0:
            fail("INCONSISTENT_TOP1_LP", f"{mtag}:q1_nat_top1 has negative token ID {int(np.min(q1_nat_top1))}")
        q1_is_top1 = q1_nat_top1 == cand_tokens[:, 4:5]
        if q1_is_top1.any() and float(np.min(q1_nat_lp[q1_is_top1])) < min_top1_lp:
            fail("INCONSISTENT_TOP1_LP", f"{mtag}:q1_nat_lp below -log({vocab_size}) when q1_nat_top1 == C")

        for label, c_lp, w_lp, t1, t1_lp in (
            ("pass", pass_cand_lp, pass_wording_lp, pass_top1, pass_top1_lp),
            ("arm", arm_cand_lp, arm_wording_lp, arm_top1, arm_top1_lp),
            ("partner_carry", pc_cand_lp[:, :, None, :], pc_wording_lp[:, :, None, :], pc_top1[:, :, None], pc_top1_lp[:, :, None]),
        ):
            if int(np.min(t1)) < 0:
                fail("INCONSISTENT_TOP1_LP", f"{mtag}:{label} has negative top1 token ID {int(np.min(t1))}")
            if float(np.min(t1_lp)) < min_top1_lp:
                fail("INCONSISTENT_TOP1_LP", f"{mtag}:{label} top1_lp min={float(np.min(t1_lp)):.4f} < {min_top1_lp:.4f}")
            if float(np.max(c_lp)) > lp_tol or float(np.max(w_lp)) > lp_tol or float(np.max(t1_lp)) > lp_tol:
                fail("INCONSISTENT_TOP1_LP", f"{mtag}:{label} has positive log-prob > {lp_tol}")
            if float(np.max(c_lp - t1_lp[..., None])) > lp_tol or float(np.max(w_lp - t1_lp[..., None])) > lp_tol:
                fail("INCONSISTENT_TOP1_LP", f"{mtag}:{label} cand/wording lp exceeds top1_lp")
            w_prob_sum = np.exp(w_lp).sum(axis=-1)
            if float(np.max(w_prob_sum)) > 1.0 + 1e-3:
                fail("INCONSISTENT_TOP1_LP", f"{mtag}:{label} wording probs sum > 1.0")
            # Check non-wording top1 simplex bound: if top1 is outside wording_ans_tokens,
            # sum(exp(wording_lp)) + exp(top1_lp) MUST NOT exceed 1.0!
            in_w = t1[..., None] == wording_ans_tokens[None, None, None, :]  # [N, 4, K, M]
            in_w_any = in_w.any(axis=-1)
            if (~in_w_any).any():
                non_w_total = w_prob_sum[~in_w_any] + np.exp(t1_lp[~in_w_any])
                if float(np.max(non_w_total)) > 1.0 + 1e-3:
                    fail("INCONSISTENT_TOP1_LP", f"{mtag}:{label} non-wording top1_lp + sum(wording_p) > 1.0")
            if in_w.any():
                diff_w = float(np.max(np.abs(w_lp[in_w] - np.broadcast_to(t1_lp[..., None], w_lp.shape)[in_w])))
                if diff_w > lp_tol:
                    fail("INCONSISTENT_TOP1_LP", f"{mtag}:{label} top1==wording_ans but |w_lp-top1_lp|={diff_w:.3e}")
            if (cand_cols >= 0).all():
                g_arr = np.arange(N)[:, None, None, None]
                c_arr = np.arange(4)[None, :, None, None]
                k_arr = np.arange(c_lp.shape[2])[None, None, :, None]
                gathered_w = w_lp[g_arr, c_arr, k_arr, cand_cols[:, None, None, :]]
                if float(np.max(np.abs(gathered_w - c_lp))) > lp_tol:
                    fail("INCONSISTENT_TOP1_LP", f"{mtag}:{label} cand_lp != wording_lp at candidate columns")

        nat_p3_lp = pass_cand_lp[:, :, 2, :]
        nat_p3_wlp = pass_wording_lp[:, :, 2, :]
        nat_p3_t1 = pass_top1[:, :, 2]
        nat_p3_t1_lp = pass_top1_lp[:, :, 2]
        nat_p3_fw = pass_fw[:, :, 2, :]

        p_order = [3, 2, 1, 0]
        partner_nat_p3_lp = nat_p3_lp[:, p_order, :]
        partner_nat_p3_wlp = nat_p3_wlp[:, p_order, :]
        partner_nat_p3_t1 = nat_p3_t1[:, p_order]
        partner_nat_p3_t1_lp = nat_p3_t1_lp[:, p_order]
        partner_nat_p3_fw = nat_p3_fw[:, p_order, :]

        # Conservation Law 1: self_patch_all_stage == nat_p3 (cand_lp, wording_lp, top1, top1_lp, fw!)
        k_sp_all = ARM_INDEX["self_patch_all_stage"]
        d_self_all = max(
            float(np.max(np.abs(arm_cand_lp[:, :, k_sp_all, :] - nat_p3_lp))),
            float(np.max(np.abs(arm_wording_lp[:, :, k_sp_all, :] - nat_p3_wlp))),
            float(np.max(np.abs(arm_top1_lp[:, :, k_sp_all] - nat_p3_t1_lp))),
        )
        d_self_all_fw = float(np.max(np.abs(arm_fw[:, :, k_sp_all, :] - nat_p3_fw)))
        sp_all_t1_mismatch = int((arm_top1[:, :, k_sp_all] != nat_p3_t1).sum())
        if d_self_all > tol or sp_all_t1_mismatch > 0:
            fail("PARITY_FAIL", f"{mtag}: self_patch_all_stage diff={d_self_all:.3e} top1_mismatch={sp_all_t1_mismatch}")
        if d_self_all_fw > tol:
            fail("BROKEN_FW_CONSERVATION", f"{mtag}: self_patch_all_stage fw diff {d_self_all_fw:.3e} > {tol:.1e}")

        # Conservation Law 2: self_patch_coda == nat_p3 (cand_lp, wording_lp, top1, top1_lp, fw!)
        k_sp_cd = ARM_INDEX["self_patch_coda"]
        d_self_coda = max(
            float(np.max(np.abs(arm_cand_lp[:, :, k_sp_cd, :] - nat_p3_lp))),
            float(np.max(np.abs(arm_wording_lp[:, :, k_sp_cd, :] - nat_p3_wlp))),
            float(np.max(np.abs(arm_top1_lp[:, :, k_sp_cd] - nat_p3_t1_lp))),
        )
        d_self_coda_fw = float(np.max(np.abs(arm_fw[:, :, k_sp_cd, :] - nat_p3_fw)))
        sp_cd_t1_mismatch = int((arm_top1[:, :, k_sp_cd] != nat_p3_t1).sum())
        if d_self_coda > tol or sp_cd_t1_mismatch > 0:
            fail("BROKEN_CODA_PARITY", f"{mtag}: self_patch_coda diff={d_self_coda:.3e} top1_mismatch={sp_cd_t1_mismatch}")
        if d_self_coda_fw > tol:
            fail("BROKEN_FW_CONSERVATION", f"{mtag}: self_patch_coda fw diff {d_self_coda_fw:.3e} > {tol:.1e}")

        # Conservation Law 3: partner_carry (full Pass 3 on corner c^3) == nat_p3[c^3] on ALL fields!
        d_pc = max(
            float(np.max(np.abs(pc_cand_lp - partner_nat_p3_lp))),
            float(np.max(np.abs(pc_wording_lp - partner_nat_p3_wlp))),
            float(np.max(np.abs(pc_top1_lp - partner_nat_p3_t1_lp))),
        )
        d_pc_fw = float(np.max(np.abs(pc_fw - partner_nat_p3_fw)))
        pc_t1_mismatch = int((pc_top1 != partner_nat_p3_t1).sum())
        if d_pc > tol or pc_t1_mismatch > 0:
            fail("BROKEN_PARTNER_CARRY", f"{mtag}: partner_carry diff={d_pc:.3e} top1_mismatch={pc_t1_mismatch}")
        if d_pc_fw > tol:
            fail("BROKEN_FW_CONSERVATION", f"{mtag}: partner_carry fw diff {d_pc_fw:.3e} > {tol:.1e}")

        # Conservation Law 4: out_query AttnRes weights lie on the 5-simplex
        fw_sum_err = max(
            float(np.max(np.abs(pass_fw.sum(axis=-1) - 1.0))),
            float(np.max(np.abs(arm_fw.sum(axis=-1) - 1.0))),
            float(np.max(np.abs(pc_fw.sum(axis=-1) - 1.0))),
        )
        fw_min = min(float(pass_fw.min()), float(arm_fw.min()), float(pc_fw.min()))
        if fw_sum_err > tol or fw_min < -tol:
            fail("BROKEN_FW_SUM", f"{mtag}: fw simplex violated max|sum-1|={fw_sum_err:.3e}, min={fw_min:.3e}")

        # Conservation Law 5: h5 causal-mask invariance, live contextual coupling, & ALL 6 dispatch donor checks!
        min_h5_causal = float(np.min(h5_causal_err))
        max_h5_causal = float(np.max(h5_causal_err))
        min_h5_wrong_gap = float(np.min(h5_wrong_gap))
        max_h5_wrong_gap = float(np.max(h5_wrong_gap))
        h5_wrong_gap_frac = float(np.mean(h5_wrong_gap > tol))
        donor_min = {dk: float(np.min(donor_errs[dk])) for dk in DONOR_ERR_KEYS}
        donor_max = {dk: float(np.max(donor_errs[dk])) for dk in DONOR_ERR_KEYS}
        if max_h5_causal > tol or min_h5_causal < -tol:
            fail(
                "BROKEN_CAUSAL_H5",
                f"{mtag}: h5 causal invariance violated (min={min_h5_causal:.3e}, max={max_h5_causal:.3e}, tol={tol:.1e})",
            )
        if min_h5_wrong_gap < -tol or h5_wrong_gap_frac < 0.50:
            fail(
                "DEAD_CONTEXTUAL_H5",
                f"{mtag}: h5_wrong_donor_gap min={min_h5_wrong_gap:.3e} active_frac={h5_wrong_gap_frac:.3f} (need min>=-{tol:.1e} and frac>=0.50)",
            )
        bad_donors = {
            dk: dict(min=donor_min[dk], max=donor_max[dk])
            for dk in DONOR_ERR_KEYS
            if donor_max[dk] > tol or donor_min[dk] < -tol
        }
        if bad_donors:
            fail("WRONG_DONOR_H5", f"{mtag}: dispatch donor mismatch {bad_donors} outside [-{tol:.1e}, {tol:.1e}]")

        # Conservation Law 6: per-graph non-aliasing / edit activity check (catches 127/128 aliasing,
        # no-op distractor, joint==target, AND silent coda==all_stage aliasing!)
        k_tgt_all = ARM_INDEX["target_all_stage"]
        k_dis_all = ARM_INDEX["distractor_all_stage"]
        k_jnt_all = ARM_INDEX["joint_all_stage"]
        k_tgt_cd = ARM_INDEX["target_coda"]
        k_dis_cd = ARM_INDEX["distractor_coda"]
        k_jnt_cd = ARM_INDEX["joint_coda"]
        act_pairs = (
            ("target_vs_native", arm_wording_lp[:, :, k_tgt_all, :], nat_p3_wlp),
            ("distractor_vs_native", arm_wording_lp[:, :, k_dis_all, :], nat_p3_wlp),
            ("joint_vs_target", arm_wording_lp[:, :, k_jnt_all, :], arm_wording_lp[:, :, k_tgt_all, :]),
            ("coda_target_vs_native", arm_wording_lp[:, :, k_tgt_cd, :], nat_p3_wlp),
            ("coda_distractor_vs_native", arm_wording_lp[:, :, k_dis_cd, :], nat_p3_wlp),
            ("coda_joint_vs_target", arm_wording_lp[:, :, k_jnt_cd, :], arm_wording_lp[:, :, k_tgt_cd, :]),
            ("coda_vs_all_target", arm_wording_lp[:, :, k_tgt_cd, :], arm_wording_lp[:, :, k_tgt_all, :]),
            ("coda_vs_all_distractor", arm_wording_lp[:, :, k_dis_cd, :], arm_wording_lp[:, :, k_dis_all, :]),
            ("coda_vs_all_joint", arm_wording_lp[:, :, k_jnt_cd, :], arm_wording_lp[:, :, k_jnt_all, :]),
        )
        act_checks: dict[str, float] = {}
        act_fracs: dict[str, float] = {}
        dead_arms: dict[str, dict[str, float]] = {}
        for nm, a_arr, b_arr in act_pairs:
            per_g_max = np.max(np.abs(a_arr - b_arr), axis=(1, 2))
            g_max = float(np.max(per_g_max))
            g_frac = float(np.mean(per_g_max >= min_act))
            act_checks[nm] = g_max
            act_fracs[nm] = g_frac
            if g_max < min_act or g_frac < 0.50:
                dead_arms[nm] = dict(max=g_max, active_frac=g_frac)
        if dead_arms:
            fail("ALIASED_OR_DEAD_ARM", f"{mtag}: edit arm appears aliased or no-op: {dead_arms}")

        outcomes = score_model_outcomes(
            cand_tokens, wording_ans_tokens, fact_pos, depths, pass_cand_lp, pass_top1, arm_cand_lp, arm_top1, q1_nat_top1
        )
        model_outcomes[mtag] = outcomes
        model_reports[mtag] = dict(
            n=N,
            bytes=sz,
            provenance=prov,
            pass_corner_acc=outcomes["pass_corner_acc"],
            pass_graph_acc=outcomes["pass_graph_acc"],
            clean_corner_acc=outcomes["clean_corner_acc"],
            clean_ok_rate=float(outcomes["clean_ok"].mean()),
            q1_ok_rate=float(outcomes["q1_ok"].mean()),
            primary_joint_pass_rate=float(outcomes["primary_joint_pass"].mean()),
            primary_6edge_pass_rate=float(outcomes["primary_6edge_pass"].mean()),
            coda_joint_pass_rate=float(outcomes["coda_joint_pass"].mean()),
            arm_graph_rates={a: float(outcomes["arm_graph_ok"][a].mean()) for a in ARM_NAMES},
            arm_edge_rates={a: float(outcomes["arm_corner_ok"][a].mean()) for a in ARM_NAMES},
            arm_taxonomy=outcomes["arm_taxonomy"],
            arm_margins=outcomes["arm_margins"],
            timing_among_clean=outcomes["timing_among_clean"],
            by_fact_order=outcomes["by_fact_order"],
            by_depth=outcomes["by_depth"],
            activity=act_checks,
            activity_active_frac=act_fracs,
            conservation=dict(
                self_patch_all_stage=d_self_all,
                self_patch_all_stage_fw=d_self_all_fw,
                self_patch_coda=d_self_coda,
                self_patch_coda_fw=d_self_coda_fw,
                partner_carry=d_pc,
                partner_carry_fw=d_pc_fw,
                fw_sum_err=fw_sum_err,
                h5_causal_min=min_h5_causal,
                h5_causal_max=max_h5_causal,
                h5_wrong_donor_min_gap=min_h5_wrong_gap,
                h5_wrong_donor_max_gap=max_h5_wrong_gap,
                h5_wrong_donor_active_frac=h5_wrong_gap_frac,
                donor_min=donor_min,
                donor_max=donor_max,
            ),
        )

    return errors, dict(meta=meta, models=model_reports, outcomes=model_outcomes, wording_ans_tokens=wording_ans_tokens)


def verify_prose_shard(
    shard_path: Path,
    e1_spec: dict,
    *,
    allow_small_n: bool = False,
) -> tuple[list[tuple[str, str]], dict]:
    """Fail-closed verification of one off-task prose NLL .npz shard (`invalidation-e1-prose/1`)."""
    errors: list[tuple[str, str]] = []

    def fail(code: str, msg: str):
        errors.append((code, msg))

    try:
        z = np.load(shard_path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
    except Exception as exc:
        fail("BAD_PROSE_NLL", f"{shard_path.name}: {exc}")
        return errors, {}

    if meta.get("schema") != PROSE_SCHEMA:
        fail("BAD_PROSE_NLL", f"{shard_path.name}: bad schema {meta.get('schema')!r}")
        return errors, {"meta": meta}
    if meta.get("e1_spec_sha256") != e1_pairs.e1_spec_sha256(e1_spec):
        fail("BAD_SPEC_DIGEST", f"{shard_path.name}: prose e1_spec_sha256 mismatch")

    for req in ("prose_ids", "prose_targets", "prose_is_external"):
        if req not in z:
            fail("BAD_PROSE_NLL", f"{shard_path.name}: missing {req!r}")
            return errors, {"meta": meta}

    prose_ids = z["prose_ids"]
    prose_targets = z["prose_targets"]
    is_ext = z["prose_is_external"].astype(np.bool_)
    if prose_ids.ndim != 2:
        fail("BAD_PROSE_NLL", f"{shard_path.name}: prose_ids must be 2D, got shape {prose_ids.shape}")
        return errors, {"meta": meta}
    n_docs, seq_t = prose_ids.shape
    if n_docs < 1 or seq_t < 2 or prose_targets.shape != (n_docs, seq_t - 1) or is_ext.shape != (n_docs,):
        fail("BAD_PROSE_NLL", f"{shard_path.name}: invalid prose array shapes")
        return errors, {"meta": meta}
    if int(np.min(prose_ids)) < 0:
        fail("BAD_PROSE_NLL", f"{shard_path.name}: negative token ID in prose_ids")
    if not (prose_ids[:, 0] == int(e1_spec["eotTokenId"])).all():
        fail("MISSING_EOT", f"{shard_path.name}: prose_ids missing EOT at index 0")
    if not np.array_equal(prose_ids[:, 1:], prose_targets):
        fail("BAD_PROSE_NLL", f"{shard_path.name}: prose_targets != prose_ids[:, 1:]")

    docs = meta.get("docs")
    if not isinstance(docs, list) or len(docs) != n_docs or not all(isinstance(d, str) for d in docs):
        fail("BAD_PROSE_NLL", f"{shard_path.name}: missing or invalid meta['docs'] (need {n_docs} strings)")
        return errors, {"meta": meta}
    expected_ext = np.array(
        ["/data/inkling/" not in d and "inkling/shared/findings" not in d for d in docs],
        dtype=np.bool_,
    )
    if not np.array_equal(is_ext, expected_ext):
        fail("BAD_PROSE_NLL", f"{shard_path.name}: prose_is_external does not match meta['docs'] external rule")

    n_ext = int(is_ext.sum())
    if n_ext < 1:
        fail("BAD_PROSE_NLL", f"{shard_path.name}: prose_is_external has 0 external docs (need >= 1)")
    want_docs = int(e1_spec.get("proseDocsCount", 18))
    want_ext = int(e1_spec.get("proseExternalCount", 12))
    if not allow_small_n:
        if n_docs != want_docs or n_ext != want_ext:
            fail(
                "BAD_PROSE_NLL",
                f"{shard_path.name}: prose counts (docs={n_docs}, ext={n_ext}) != expected ({want_docs}, {want_ext})",
            )

    seeds_by_id = {str(s["id"]): s for s in e1_spec["trainSeeds"]}
    valid_model_tags = {"base"} | {f"{m}_{s}" for m in e1_spec["modes"] for s in seeds_by_id}
    prose_mtags = list(meta.get("model_tags", []))
    if not prose_mtags or len(prose_mtags) != len(set(prose_mtags)):
        fail("BAD_PROSE_NLL", f"{shard_path.name}: empty or duplicate model_tags")

    per_model: dict[str, Any] = {}
    for mtag in prose_mtags:
        if mtag not in valid_model_tags:
            fail("BAD_MODEL_TAG", f"{shard_path.name}: unexpected prose model_tag {mtag!r}")
        k_nll = f"{mtag}:prose_pass_nll"
        k_tok = f"{mtag}:prose_p3_tok_nll"
        k_acc = f"{mtag}:prose_pass_top1_acc"
        if not all(k in z for k in (k_nll, k_tok, k_acc)):
            fail("BAD_PROSE_NLL", f"{shard_path.name}: missing prose arrays for {mtag}")
            continue
        p_nll = z[k_nll]
        tok_nll = z[k_tok]
        p_acc = z[k_acc]
        if p_nll.shape != (n_docs, 3) or tok_nll.shape != (n_docs, seq_t - 1) or p_acc.shape != (n_docs, 3):
            fail("BAD_PROSE_NLL", f"{shard_path.name}: shape mismatch for {mtag}")
            continue
        if not (np.isfinite(p_nll).all() and np.isfinite(tok_nll).all() and np.isfinite(p_acc).all()):
            fail("BAD_PROSE_NLL", f"{shard_path.name}: non-finite prose NLL for {mtag}")
            continue
        if float(np.min(tok_nll)) < -1e-5 or float(np.min(p_nll)) < -1e-5:
            fail("BAD_PROSE_NLL", f"{shard_path.name}: negative prose NLL for {mtag}")
            continue
        if float(np.min(p_acc)) < 0.0 or float(np.max(p_acc)) > 1.0:
            fail("BAD_PROSE_NLL", f"{shard_path.name}: out-of-range prose_pass_top1_acc for {mtag}")
            continue
        if float(np.max(np.abs(tok_nll.mean(axis=1) - p_nll[:, 2]))) > 1e-4:
            fail("BAD_PROSE_NLL", f"{shard_path.name}: tok_nll mean != p3 prose_pass_nll for {mtag}")
            continue
        p3_doc = p_nll[:, 2].astype(np.float64)
        p3_nll_ext = float(p3_doc[is_ext].mean()) if is_ext.any() else float("nan")
        if not math.isfinite(p3_nll_ext):
            fail("BAD_PROSE_NLL", f"{shard_path.name}: non-finite p3_nll_ext for {mtag}")
            continue
        per_model[mtag] = dict(
            n_docs=n_docs,
            n_ext=n_ext,
            pass_nll_all=[float(p_nll[:, p].mean()) for p in range(3)],
            p3_nll_all=float(p3_doc.mean()),
            p3_nll_ext=p3_nll_ext,
            p3_top1_acc_all=float(p_acc[:, 2].mean()),
            p3_doc_nll=p3_doc,
            is_external=is_ext,
        )
    return errors, dict(meta=meta, models=per_model)


def collect_e1_shards(paths: list[str | Path]) -> tuple[list[Path], list[Path]]:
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
    audit_shards: list[Path] = []
    prose_shards: list[Path] = []
    for p in found:
        try:
            z = np.load(p, allow_pickle=False)
            sch = json.loads(str(z["meta"])).get("schema") if "meta" in z else None
        except Exception:
            sch = None
        if sch == PROSE_SCHEMA:
            prose_shards.append(p)
        else:
            audit_shards.append(p)
    return audit_shards, prose_shards


def verify_e1_set(
    paths: list[str | Path],
    e1_spec: dict,
    *,
    n_boot: int = 2000,
    require_prose: bool = False,
    check_base_gate: bool = False,
    require_complete: bool = False,
    allow_small_n: bool = False,
) -> tuple[bool, dict[str, Any]]:
    """Fail-closed verification of an E1 shard set with cross-model input parity, distinct-wording
    lexicon check, distinct-seed identity check, Base accuracy gate, and graph-clustered verdicts."""
    audit_paths, prose_paths = collect_e1_shards(paths)
    if not audit_paths:
        return False, dict(
            passed=False, per_shard_errors={}, set_errors=[("NO_SHARDS", "no E1 audit .npz shards found")],
            models={}, contrasts={}, prose={}, base_gate=None, verdicts={},
        )

    per_shard_errors: dict[str, list[tuple[str, str]]] = {}
    set_errors: list[tuple[str, str]] = []
    by_wording_model: dict[tuple[str, str], dict[str, Any]] = {}
    outcomes_by_wm: dict[tuple[str, str], dict[str, Any]] = {}
    first_input: dict[str, tuple[str, Path]] = {}
    ans_toks_by_w: dict[str, set[int]] = {}

    for p in audit_paths:
        key = str(p)
        errs, summ = verify_e1_shard(p, e1_spec, n_boot=n_boot, allow_small_n=allow_small_n)
        if errs:
            per_shard_errors[key] = errs
            continue
        w = str(summ["meta"]["wording"])
        ans_toks_by_w[w] = set(int(x) for x in summ["wording_ans_tokens"].tolist())
        if w not in first_input:
            first_input[w] = (key, p)
        else:
            ref_key, ref_path = first_input[w]
            z_ref = np.load(ref_path, allow_pickle=False)
            z_cur = np.load(p, allow_pickle=False)
            for arr_k in REQUIRED_INPUT_ARRAYS:
                if not np.array_equal(z_ref[arr_k], z_cur[arr_k]):
                    set_errors.append(("INPUT_MISMATCH", f"{key} input {arr_k!r} differs from {ref_key} for {w}"))
                    break
        for mtag, mrep in summ["models"].items():
            if (w, mtag) in by_wording_model:
                set_errors.append(("DUPLICATE_SHARD", f"duplicate model {mtag!r} for wording {w!r}"))
            by_wording_model[(w, mtag)] = mrep
            outcomes_by_wm[(w, mtag)] = summ["outcomes"][mtag]

    # Enforce distinct answer lexicons across distinct wordings (kills relabeled-cities attack!)
    ws_list = sorted(ans_toks_by_w)
    for i in range(len(ws_list)):
        for j in range(i + 1, len(ws_list)):
            wi, wj = ws_list[i], ws_list[j]
            ov = ans_toks_by_w[wi] & ans_toks_by_w[wj]
            if ov:
                set_errors.append(("WORDING_LEXICON_OVERLAP", f"{wi} and {wj} share answer tokens {sorted(ov)}"))

    # Enforce distinct lora_merged_weights_sha256 GLOBALLY across ALL modes & seeds,
    # distinct train_seqs_sha256 across seeds s0/s1/s2, AND identical train_seqs_sha256
    # across modes (attn_middle_s{k} & ctrl_middle_s{k}) when both are present!
    seed_ids = [str(s["id"]) for s in e1_spec["trainSeeds"]]
    eval_ws = list(e1_spec["evalWordings"])
    seen_weight_shas: dict[str, str] = {}
    train_sha_by_seed_mode: dict[str, dict[str, str]] = {sid: {} for sid in seed_ids}

    for mode in e1_spec["modes"]:
        for sid in seed_ids:
            mtag = f"{mode}_{sid}"
            # Check consistency of provenance across wordings for the same model tag
            w_shas = set()
            t_shas = set()
            for w in eval_ws:
                if (w, mtag) in by_wording_model:
                    pr = by_wording_model[(w, mtag)]["provenance"]
                    w_shas.add(pr.get("lora_merged_weights_sha256"))
                    t_shas.add(pr.get("train_seqs_sha256"))
            if len(w_shas) > 1 or len(t_shas) > 1:
                set_errors.append(("INCONSISTENT_MODEL_PROVENANCE", f"{mtag} differs in weights/train digest across wordings"))
            if len(w_shas) == 1:
                wsha = next(iter(w_shas))
                if wsha in seen_weight_shas:
                    set_errors.append(("DUPLICATE_SEED_WEIGHTS", f"{mtag} shares merged_weights_sha256 with {seen_weight_shas[wsha]}"))
                else:
                    seen_weight_shas[wsha] = mtag
            if len(t_shas) == 1:
                train_sha_by_seed_mode[sid][mode] = next(iter(t_shas))

    seen_train_shas: dict[str, str] = {}
    for sid in seed_ids:
        mode_map = train_sha_by_seed_mode[sid]
        if not mode_map:
            continue
        if len(set(mode_map.values())) > 1:
            set_errors.append(
                ("TRAIN_SEED_MISMATCH", f"seed {sid!r} train_seqs_sha256 differs across modes: {mode_map}")
            )
        for mname, tsha in mode_map.items():
            if tsha in seen_train_shas and seen_train_shas[tsha] != sid:
                set_errors.append(
                    ("DUPLICATE_SEED_DATA", f"{mname}_{sid} shares train_seqs_sha256 with seed {seen_train_shas[tsha]!r}")
                )
            elif tsha not in seen_train_shas:
                seen_train_shas[tsha] = sid

    prose_by_model: dict[str, dict[str, Any]] = {}
    first_prose: tuple[str, Path, list[str]] | None = None
    for p in prose_paths:
        key = str(p)
        errs, summ = verify_prose_shard(p, e1_spec, allow_small_n=allow_small_n)
        if errs:
            per_shard_errors[key] = errs
            continue
        cur_docs = list(summ["meta"].get("docs", []))
        if first_prose is None:
            first_prose = (key, p, cur_docs)
        else:
            z_ref = np.load(first_prose[1], allow_pickle=False)
            z_cur = np.load(p, allow_pickle=False)
            if not np.array_equal(z_ref["prose_ids"], z_cur["prose_ids"]):
                set_errors.append(("PROSE_INPUT_MISMATCH", f"{key} prose_ids differs from {first_prose[0]}"))
            if not np.array_equal(z_ref["prose_is_external"].astype(np.bool_), z_cur["prose_is_external"].astype(np.bool_)):
                set_errors.append(("PROSE_INPUT_MISMATCH", f"{key} prose_is_external differs from {first_prose[0]}"))
            if cur_docs != first_prose[2]:
                set_errors.append(("PROSE_INPUT_MISMATCH", f"{key} docs list differs from {first_prose[0]}"))
        for mtag, prep in summ["models"].items():
            if mtag in prose_by_model:
                set_errors.append(("DUPLICATE_PROSE", f"duplicate prose shard for {mtag!r}"))
            prose_by_model[mtag] = prep

    expected_models = ["base"] + [f"{m}_{s}" for m in e1_spec["modes"] for s in seed_ids]
    if require_complete:
        for w in eval_ws:
            for mtag in expected_models:
                if (w, mtag) not in by_wording_model:
                    set_errors.append(("INCOMPLETE_MATRIX", f"missing shard ({w}, {mtag})"))

    if require_prose:
        audit_models = sorted({m for _, m in by_wording_model})
        trained_present = any(m != "base" for m in audit_models)
        single_adapter_self_check = (
            (not require_complete)
            and len(audit_models) == 1
            and audit_models[0] != "base"
        )
        check_models = list(expected_models) if require_complete else list(audit_models)
        if trained_present and (not single_adapter_self_check) and "base" not in check_models:
            check_models.append("base")
        for mtag in check_models:
            if mtag not in prose_by_model:
                set_errors.append(("BAD_PROSE_NLL", f"missing prose NLL shard for {mtag!r}"))

    # Explicit standalone Base accuracy gate (fires even when ONLY Base is present!)
    base_reports = {w: by_wording_model[(w, "base")] for w in eval_ws if (w, "base") in by_wording_model}
    base_gate = check_base_gate_status(base_reports, e1_spec) if base_reports else dict(
        passed=False, reasons=["no base shards found"], per_wording={}
    )
    if check_base_gate and not base_gate["passed"]:
        set_errors.append(("BASE_GATE_FAIL", "; ".join(base_gate["reasons"])))

    # Paired contrasts vs `base` and `attn_middle_s*` vs `ctrl_middle_s*` (skip wordings with INPUT_MISMATCH)
    mismatched_wordings = {w for code, msg in set_errors if code == "INPUT_MISMATCH" for w in eval_ws if msg.endswith(f"for {w}")}
    contrasts: dict[str, dict[str, Any]] = {}
    wordings_seen = sorted({w for w, _ in outcomes_by_wm if w not in mismatched_wordings})
    models_seen = sorted({m for _, m in outcomes_by_wm})

    for w in wordings_seen:
        if (w, "base") in outcomes_by_wm:
            for mtag in models_seen:
                if mtag == "base" or (w, mtag) not in outcomes_by_wm:
                    continue
                c = paired_model_contrast(
                    outcomes_by_wm[(w, mtag)], outcomes_by_wm[(w, "base")], e1_spec, f"{w}/{mtag}_vs_base", n_boot=n_boot
                )
                if mtag in prose_by_model and "base" in prose_by_model:
                    dp = prose_by_model[mtag]["p3_doc_nll"] - prose_by_model["base"]["p3_doc_nll"]
                    ext = prose_by_model["base"]["is_external"]
                    c["prose_delta"] = dict(
                        all_mean=float(dp.mean()),
                        all_ci=paired_bootstrap_ci(dp, e1_spec, f"prose/{mtag}_vs_base/all", n_boot=n_boot),
                        ext_mean=float(dp[ext].mean()) if ext.any() else None,
                        ext_ci=paired_bootstrap_ci(dp[ext], e1_spec, f"prose/{mtag}_vs_base/ext", n_boot=n_boot)
                        if ext.any()
                        else None,
                    )
                contrasts[f"{w}:{mtag}_vs_base"] = c

        for sid in seed_ids:
            ma, mc = f"attn_middle_{sid}", f"ctrl_middle_{sid}"
            if (w, ma) in outcomes_by_wm and (w, mc) in outcomes_by_wm:
                contrasts[f"{w}:{ma}_vs_{mc}"] = paired_model_contrast(
                    outcomes_by_wm[(w, ma)], outcomes_by_wm[(w, mc)], e1_spec, f"{w}/{ma}_vs_{mc}", n_boot=n_boot
                )

    # Graph-clustered falsification verdicts per mode (all 3 seeds + fresh s1/s2 subset!)
    verdicts: dict[str, Any] = {}
    base_primary = {w: by_wording_model[(w, "base")]["primary_joint_pass_rate"] for w in eval_ws if (w, "base") in by_wording_model}
    fresh_seeds = [s for s in seed_ids if s != "s0"]
    for mode in e1_spec["modes"]:
        clustered_by_w = {}
        clustered_fresh_by_w = {}
        for w in eval_ws:
            if (w, "base") not in outcomes_by_wm:
                continue
            if all((w, f"{mode}_{s}") in outcomes_by_wm for s in seed_ids):
                omap = {s: outcomes_by_wm[(w, f"{mode}_{s}")] for s in seed_ids}
                clustered_by_w[w] = graph_clustered_seed_summary(
                    omap, outcomes_by_wm[(w, "base")], seed_ids, e1_spec, f"{w}/{mode}/all3", n_boot=n_boot
                )
                if fresh_seeds:
                    clustered_fresh_by_w[w] = graph_clustered_seed_summary(
                        omap, outcomes_by_wm[(w, "base")], fresh_seeds, e1_spec, f"{w}/{mode}/fresh", n_boot=n_boot
                    )
        if clustered_by_w:
            prose_ext_deltas = []
            prose_incomplete = False
            if prose_by_model:
                needed_prose = ["base"] + [f"{mode}_{s}" for s in seed_ids]
                if all(m in prose_by_model for m in needed_prose):
                    ext = prose_by_model["base"]["is_external"]
                    if ext.any():
                        for s in seed_ids:
                            mtag = f"{mode}_{s}"
                            dp = prose_by_model[mtag]["p3_doc_nll"] - prose_by_model["base"]["p3_doc_nll"]
                            prose_ext_deltas.append(float(dp[ext].mean()))
                    else:
                        prose_incomplete = True
                else:
                    prose_incomplete = True
            verdicts[mode] = evaluate_e1_falsification(
                mode,
                clustered_by_w,
                clustered_fresh_by_w,
                base_gate,
                base_primary,
                prose_ext_deltas,
                e1_spec,
                prose_incomplete=prose_incomplete,
            )

    passed = (not per_shard_errors) and (not set_errors)
    return passed, dict(
        passed=passed,
        per_shard_errors=per_shard_errors,
        set_errors=set_errors,
        models={f"{w}:{m}": r for (w, m), r in by_wording_model.items()},
        contrasts=contrasts,
        prose={
            m: {k: v for k, v in p.items() if k not in ("p3_doc_nll", "is_external")}
            for m, p in prose_by_model.items()
        },
        base_gate=base_gate,
        verdicts=verdicts,
    )


def format_e1_report(rep: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"E1 Verification: {'PASS' if rep['passed'] else 'FAIL'}")
    if rep["per_shard_errors"]:
        for k, errs in rep["per_shard_errors"].items():
            lines.append(f"  SHARD FAIL {k}: {errs}")
    if rep["set_errors"]:
        lines.append(f"  SET FAIL: {rep['set_errors']}")
    if rep.get("base_gate"):
        bg = rep["base_gate"]
        lines.append(f"Base Gate: {'PASS' if bg['passed'] else 'FAIL'} {bg.get('reasons') or ''}")
        for w, info in sorted(bg.get("per_wording", {}).items()):
            lines.append(
                f"  base:{w:<8} corner_acc={info['clean_corner_acc']:.3f} graph_acc={info['clean_graph_acc']:.3f} "
                f"q1_acc={info['q1_ok_rate']:.3f} primary12={info['primary_joint_pass']:.3f}"
            )

    if rep["models"]:
        lines.append("\nPer-model summary (unit = 2x2 graph, unconstrained full-vocab top-1):")
        hdr = (
            f"{'Wording:Model':<26} {'N':>4} {'Crn':>5} {'Cln':>5} {'P12':>5} {'P6':>5} "
            f"{'Tgt':>5} {'Dis':>5} {'Jnt':>5} {'Coda':>5} {'f0<f1':>6} {'f1<f0':>6} {'Timing(B/E/L/N)':>15}"
        )
        lines.append(hdr)
        lines.append("-" * len(hdr))
        for wm in sorted(rep["models"]):
            m = rep["models"][wm]
            ar = m["arm_graph_rates"]
            tm = m["timing_among_clean"]
            fo = m["by_fact_order"]
            t_str = f"{tm['both']}/{tm['early_only']}/{tm['late_only']}/{tm['neither']}"
            p_o0 = fo["f0_lt_f1"]["primary_joint_pass"]
            p_o1 = fo["f1_lt_f0"]["primary_joint_pass"]
            s_o0 = f"{p_o0:6.3f}" if p_o0 is not None else "   n/a"
            s_o1 = f"{p_o1:6.3f}" if p_o1 is not None else "   n/a"
            lines.append(
                f"{wm:<26} {m['n']:4d} {m['clean_corner_acc']:5.3f} {m['clean_ok_rate']:5.3f} "
                f"{m['primary_joint_pass_rate']:5.3f} {m['primary_6edge_pass_rate']:5.3f} "
                f"{ar['target_all_stage']:5.3f} {ar['distractor_all_stage']:5.3f} "
                f"{ar['joint_all_stage']:5.3f} {m['coda_joint_pass_rate']:5.3f} {s_o0} {s_o1} {t_str:>15}"
            )

    if rep["prose"]:
        lines.append("\nOff-task prose NLL (Pass 3):")
        base_p = rep["prose"].get("base")
        for mtag in sorted(rep["prose"]):
            p = rep["prose"][mtag]
            d_str = ""
            if base_p and mtag != "base":
                d_str = (
                    f"  dAll={p['p3_nll_all'] - base_p['p3_nll_all']:+.4f} "
                    f"dExt={p['p3_nll_ext'] - base_p['p3_nll_ext']:+.4f}"
                )
            lines.append(
                f"  {mtag:<20} all({p['n_docs']})={p['p3_nll_all']:.4f}  "
                f"ext({p['n_ext']})={p['p3_nll_ext']:.4f}  top1={p['p3_top1_acc_all']:.4f}{d_str}"
            )

    if rep["contrasts"]:
        lines.append("\nPaired graph contrasts (new - ref):")
        for ck in sorted(rep["contrasts"]):
            c = rep["contrasts"][ck]
            p = c["primary"]
            cc = c["common_clean_all_stage"]
            cd = c["common_clean_coda"]
            ac = c["accounting"]
            o0 = c["by_fact_order"]["f0_lt_f1"]["common_clean"]
            o1 = c["by_fact_order"]["f1_lt_f0"]["common_clean"]
            cc_s = (
                f"CC(n={cc['n']}): d={cc['delta']:+.3f} [{cc['ci'][0]:+.3f},{cc['ci'][1]:+.3f}] "
                f"W/L={cc['wins']}/{cc['losses']} p={cc['mcnemar_p']:.3g}"
                if cc["delta"] is not None
                else "CC(n=0): n/a"
            )
            o_s = (
                f"ord(f0<f1:{o0['delta']:+.3f},f1<f0:{o1['delta']:+.3f})"
                if (o0["delta"] is not None and o1["delta"] is not None)
                else "ord(n/a)"
            )
            lines.append(
                f"  {ck:<34} dPrim={p['delta']:+.3f} [{p['ci'][0]:+.3f},{p['ci'][1]:+.3f}] "
                f"(W/L={p['wins']}/{p['losses']} p={p['mcnemar_p']:.3g}) | {cc_s} | {o_s} | "
                f"acct(new={ac['newly_clean_pass']},lost={ac['lost_clean_pass']}) | "
                f"CC_Coda={cd['wins']}/{cd['losses']}"
            )

    if rep["verdicts"]:
        lines.append("\nGraph-clustered falsification verdicts:")
        for mode, v in sorted(rep["verdicts"].items()):
            lines.append(
                f"  {mode}: {v['verdict']} "
                f"(prim={v.get('primary_by_wording')} base_clean={v.get('base_clean_by_wording')} "
                f"cc={v.get('common_clean_by_wording')} both_orders={v.get('both_fact_orders_by_wording')} "
                f"fresh={v.get('fresh_by_wording')} prose_deg={v.get('prose_degraded')})"
            )

    return "\n".join(lines)


# --------------------------------------------------------------------------- Synthetic fixture & mutant suite
def _make_synthetic_shard(
    dest: Path,
    e1_spec: dict,
    wording: str,
    model_tag: str,
    packed: dict[str, np.ndarray],
    *,
    strategy: str = "perfect",
    clean_mask: np.ndarray | None = None,
    edit_mask: np.ndarray | None = None,
    coda_mask: np.ndarray | None = None,
    bug_mode: str | None = None,
    provenance_override: dict[str, Any] | None = None,
) -> Path:
    """Create a synthetic E1 shard for mutant testing of `verify_e1_shard` and behavioral strategies."""
    N = int(packed["seq_lens"].shape[0])
    M = int(packed["wording_ans_tokens"].shape[0])
    K = len(ARM_NAMES)
    cand_tokens = packed["cand_tokens"].copy()
    corner_ids = packed["corner_ids"].copy()
    fact_pos = packed["fact_pos"].copy()
    q2_pred_pos = packed["q2_pred_pos"].copy()
    depths = packed["depths"].copy()
    q1_depths = packed["q1_depths"].copy()
    wording_ans = packed["wording_ans_tokens"]
    ans_to_col = {int(t): i for i, t in enumerate(wording_ans.tolist())}
    f1_before_f0 = fact_pos[:, 1] < fact_pos[:, 0]

    if clean_mask is None:
        clean_mask = np.ones(N, dtype=np.bool_)
    if edit_mask is None:
        edit_mask = np.ones(N, dtype=np.bool_)
    if coda_mask is None:
        coda_mask = edit_mask.copy()

    def make_dist(chosen_tok: int, g: int, margin_boost: float = 0.0) -> tuple[np.ndarray, np.ndarray, int, float]:
        w_logits = np.full(M, -4.0, dtype=np.float32)
        if chosen_tok in ans_to_col:
            w_logits[ans_to_col[chosen_tok]] = np.float32(6.0 + margin_boost)
        all_lse = float(np.logaddexp(np.logaddexp.reduce(w_logits), -3.0))
        w_lp = (w_logits - all_lse).astype(np.float32)
        c_cols = [ans_to_col[int(t)] for t in cand_tokens[g]]
        c_lp = w_lp[c_cols].astype(np.float32)
        t1 = int(chosen_tok)
        t1_lp = float(w_lp[ans_to_col[chosen_tok]]) if chosen_tok in ans_to_col else float(-3.0 - all_lse)
        return c_lp, w_lp, t1, t1_lp

    pass_cand_lp = np.zeros((N, 4, 3, 5), dtype=np.float32)
    pass_wording_lp = np.zeros((N, 4, 3, M), dtype=np.float32)
    pass_top1 = np.zeros((N, 4, 3), dtype=np.int32)
    pass_top1_lp = np.zeros((N, 4, 3), dtype=np.float32)
    pass_fw = np.full((N, 4, 3, N_FW_STATES), 0.2, dtype=np.float32)
    q1_nat_top1 = np.zeros((N, 4), dtype=np.int32)
    q1_nat_lp = np.full((N, 4), -0.05, dtype=np.float32)

    arm_cand_lp = np.zeros((N, 4, K, 5), dtype=np.float32)
    arm_wording_lp = np.zeros((N, 4, K, M), dtype=np.float32)
    arm_top1 = np.zeros((N, 4, K), dtype=np.int32)
    arm_top1_lp = np.zeros((N, 4, K), dtype=np.float32)
    arm_fw = np.full((N, 4, K, N_FW_STATES), 0.2, dtype=np.float32)

    nat_cidx = expected_corner_cand_idx()
    # Slight distinct logit shifts per edit arm so valid arms are genuinely non-aliased (> 1e-4)
    arm_shifts = {
        "self_patch_all_stage": 0.0,
        "target_all_stage": 0.35,
        "distractor_all_stage": -0.25,
        "joint_all_stage": 0.15,
        "self_patch_coda": 0.0,
        "target_coda": 0.20,
        "distractor_coda": -0.18,
        "joint_coda": 0.08,
    }

    for g in range(N):
        cands = cand_tokens[g]  # [A, A', B, B', C]
        for c in range(4):
            q1_nat_top1[g, c] = int(cands[4])
            src_ans = int(cands[nat_cidx[c]])
            alt_ans = int(cands[1 - nat_cidx[c]])
            src_dis = int(cands[2 if (c & 1) == 0 else 3])
            new_dis = int(cands[3 if (c & 1) == 0 else 2])
            nat_tok = src_ans if clean_mask[g] else alt_ans
            for p in range(3):
                c_lp, w_lp, t1, t1_lp = make_dist(nat_tok, g, margin_boost=0.0)
                pass_cand_lp[g, c, p] = c_lp
                pass_wording_lp[g, c, p] = w_lp
                pass_top1[g, c, p] = t1
                pass_top1_lp[g, c, p] = t1_lp

            for k, aname in enumerate(ARM_NAMES):
                boost = arm_shifts[aname]
                if aname in ("self_patch_all_stage", "self_patch_coda"):
                    tok = nat_tok
                elif strategy == "always_retain":
                    tok = src_ans
                elif strategy == "always_copy_newest":
                    if aname.startswith("target"):
                        tok = alt_ans
                    else:
                        tok = new_dis
                elif strategy == "always_flip_away":
                    tok = alt_ans
                elif strategy == "conditional_copy_last":
                    # Astra 6.3's counterexample: retain if cached answer still present; else copy LAST non-Q1 root!
                    if aname.startswith("distractor"):
                        tok = src_ans  # cached A still present at f0!
                    elif aname.startswith("target"):
                        # current roots are (alt_ans @ f0, src_dis @ f1); last is alt_ans iff f1 < f0!
                        tok = alt_ans if f1_before_f0[g] else src_dis
                    else:
                        # joint: current roots are (alt_ans @ f0, new_dis @ f1); last is alt_ans iff f1 < f0!
                        tok = alt_ans if f1_before_f0[g] else new_dis
                elif strategy == "conditional_copy_first":
                    if aname.startswith("distractor"):
                        tok = src_ans
                    elif aname.startswith("target"):
                        tok = alt_ans if (not f1_before_f0[g]) else src_dis
                    else:
                        tok = alt_ans if (not f1_before_f0[g]) else new_dis
                else:
                    want = int(cands[expected_arm_cand_idx(aname)[c]])
                    wrong = int(cands[stale_arm_cand_idx(aname)[c]])
                    ok_flag = coda_mask[g] if aname.endswith("_coda") else edit_mask[g]
                    tok = want if ok_flag else wrong
                c_lp, w_lp, t1, t1_lp = make_dist(tok, g, margin_boost=boost)
                arm_cand_lp[g, c, k] = c_lp
                arm_wording_lp[g, c, k] = w_lp
                arm_top1[g, c, k] = t1
                arm_top1_lp[g, c, k] = t1_lp

    p_order = [3, 2, 1, 0]
    pc_cand_lp = pass_cand_lp[:, p_order, 2, :].copy()
    pc_wording_lp = pass_wording_lp[:, p_order, 2, :].copy()
    pc_top1 = pass_top1[:, p_order, 2].copy()
    pc_top1_lp = pass_top1_lp[:, p_order, 2].copy()
    pc_fw = pass_fw[:, p_order, 2, :].copy()

    h5_causal_err = np.zeros(N, dtype=np.float32)
    h5_wrong_gap = np.full(N, 0.08, dtype=np.float32)
    donor_errs = {dk: np.zeros(N, dtype=np.float32) for dk in DONOR_ERR_KEYS}

    # Inject structural/conservation/identity mutants
    if bug_mode == "missing_eot":
        corner_ids[0, 0, 0] = 7
    elif bug_mode == "wrong_pred_site":
        q2_pred_pos[0] += 1
    elif bug_mode == "duplicate_candidate_values":
        cand_tokens[0, 1] = cand_tokens[0, 2]
    elif bug_mode == "duplicate_graphs":
        corner_ids[1] = corner_ids[0]
        fact_pos[1] = fact_pos[0]
        q2_pred_pos[1] = q2_pred_pos[0]
        cand_tokens[1] = cand_tokens[0]
    elif bug_mode == "bad_edge_diffs":
        pos_other = 1 if fact_pos[0, 0] != 1 and fact_pos[0, 1] != 1 else 2
        corner_ids[0, 1, pos_other] = corner_ids[0, 1, pos_other] + 1
    elif bug_mode == "broken_self_patch_all_stage":
        k_sp = ARM_INDEX["self_patch_all_stage"]
        c_lp, w_lp, t1, t1_lp = make_dist(int(cand_tokens[0, 1]), 0)
        arm_cand_lp[0, 0, k_sp] = c_lp
        arm_wording_lp[0, 0, k_sp] = w_lp
        arm_top1[0, 0, k_sp] = t1
        arm_top1_lp[0, 0, k_sp] = t1_lp
    elif bug_mode == "broken_self_patch_coda":
        k_sp = ARM_INDEX["self_patch_coda"]
        c_lp, w_lp, t1, t1_lp = make_dist(int(cand_tokens[0, 1]), 0)
        arm_cand_lp[0, 0, k_sp] = c_lp
        arm_wording_lp[0, 0, k_sp] = w_lp
        arm_top1[0, 0, k_sp] = t1
        arm_top1_lp[0, 0, k_sp] = t1_lp
    elif bug_mode == "broken_partner_carry":
        # Corner 0's partner is corner 3 (A'B', answer = cand[1] = A'); corrupt to cand[0] = A!
        c_lp, w_lp, t1, t1_lp = make_dist(int(cand_tokens[0, 0]), 0)
        pc_cand_lp[0, 0] = c_lp
        pc_wording_lp[0, 0] = w_lp
        pc_top1[0, 0] = t1
        pc_top1_lp[0, 0] = t1_lp
    elif bug_mode == "bad_partner_top1_only":
        pc_top1[0, 0] = 999999  # non-wording fake token while lp stayed matching!
    elif bug_mode == "broken_fw_sum":
        arm_fw[0, 0, 0, :] *= 0.8
    elif bug_mode == "broken_fw_conservation":
        arm_fw[0, 0, ARM_INDEX["self_patch_all_stage"], :] = np.array([0.4, 0.15, 0.15, 0.15, 0.15], dtype=np.float32)
    elif bug_mode == "wrong_donor_h5":
        donor_errs["h5_target_donor_err"][0] = 0.042
    elif bug_mode == "wrong_donor_joint_emb":
        donor_errs["emb_joint_donor_err"][0] = 0.09
    elif bug_mode == "broken_causal_h5":
        h5_causal_err[0] = 0.015
    elif bug_mode == "dead_contextual_h5":
        h5_wrong_gap[:] = 0.0
    elif bug_mode == "aliased_distractor_native":
        k_d = ARM_INDEX["distractor_all_stage"]
        arm_cand_lp[:, :, k_d, :] = pass_cand_lp[:, :, 2, :]
        arm_wording_lp[:, :, k_d, :] = pass_wording_lp[:, :, 2, :]
        arm_top1[:, :, k_d] = pass_top1[:, :, 2]
        arm_top1_lp[:, :, k_d] = pass_top1_lp[:, :, 2]
    elif bug_mode == "aliased_joint_target":
        k_j = ARM_INDEX["joint_all_stage"]
        k_t = ARM_INDEX["target_all_stage"]
        arm_cand_lp[:, :, k_j, :] = arm_cand_lp[:, :, k_t, :]
        arm_wording_lp[:, :, k_j, :] = arm_wording_lp[:, :, k_t, :]
        arm_top1[:, :, k_j] = arm_top1[:, :, k_t]
        arm_top1_lp[:, :, k_j] = arm_top1_lp[:, :, k_t]
    elif bug_mode == "e1_x05_aliased_coda_all_target":
        k_c, k_a = ARM_INDEX["target_coda"], ARM_INDEX["target_all_stage"]
        arm_cand_lp[:, :, k_c, :] = arm_cand_lp[:, :, k_a, :]
        arm_wording_lp[:, :, k_c, :] = arm_wording_lp[:, :, k_a, :]
        arm_top1[:, :, k_c] = arm_top1[:, :, k_a]
        arm_top1_lp[:, :, k_c] = arm_top1_lp[:, :, k_a]
    elif bug_mode == "e1_x05_aliased_coda_all_distractor":
        k_c, k_a = ARM_INDEX["distractor_coda"], ARM_INDEX["distractor_all_stage"]
        arm_cand_lp[:, :, k_c, :] = arm_cand_lp[:, :, k_a, :]
        arm_wording_lp[:, :, k_c, :] = arm_wording_lp[:, :, k_a, :]
        arm_top1[:, :, k_c] = arm_top1[:, :, k_a]
        arm_top1_lp[:, :, k_c] = arm_top1_lp[:, :, k_a]
    elif bug_mode == "e1_x05_aliased_coda_all_joint":
        k_c, k_a = ARM_INDEX["joint_coda"], ARM_INDEX["joint_all_stage"]
        arm_cand_lp[:, :, k_c, :] = arm_cand_lp[:, :, k_a, :]
        arm_wording_lp[:, :, k_c, :] = arm_wording_lp[:, :, k_a, :]
        arm_top1[:, :, k_c] = arm_top1[:, :, k_a]
        arm_top1_lp[:, :, k_c] = arm_top1_lp[:, :, k_a]
    elif bug_mode == "e1_x06_127_of_128_aliased":
        # Keep graph 0 active so naive np.max passes, while graphs 1..N-1 are silently aliased to native!
        k_d = ARM_INDEX["distractor_all_stage"]
        arm_cand_lp[1:, :, k_d, :] = pass_cand_lp[1:, :, 2, :]
        arm_wording_lp[1:, :, k_d, :] = pass_wording_lp[1:, :, 2, :]
        arm_top1[1:, :, k_d] = pass_top1[1:, :, 2]
        arm_top1_lp[1:, :, k_d] = pass_top1_lp[1:, :, 2]
    elif bug_mode == "e1_x06_127_of_128_dead_h5_gap":
        h5_wrong_gap[1:] = 0.0
    elif bug_mode == "e1_x06_neg_h5_causal_err":
        h5_causal_err[0] = -5.0
    elif bug_mode == "e1_x06_neg_h5_wrong_gap":
        h5_wrong_gap[0] = -5.0
    elif bug_mode == "e1_x06_neg_donor_err":
        donor_errs["h5_target_donor_err"][0] = -5.0
    elif bug_mode == "e1_x07_pos_q1_nat_lp":
        q1_nat_lp[0, 0] = 99.0
    elif bug_mode == "e1_x07_neg_top1":
        arm_top1[0, 0, 1] = -1
    elif bug_mode == "e1_x07_neg_q1_top1":
        q1_nat_top1[0, 0] = -1
    elif bug_mode == "e1_x07_impossible_top1_lp":
        # Surgical: satisfies top1 >= 0, w_lp <= top1_lp <= 0, cand_lp == w_lp, simplex sum << 1,
        # violating ONLY top1_lp >= -math.log(200058) - lp_tol!
        arm_top1[0, 0, 1] = 777777
        arm_top1_lp[0, 0, 1] = -15.0
        arm_wording_lp[0, 0, 1, :] = -16.0
        arm_cand_lp[0, 0, 1, :] = -16.0
    elif bug_mode == "e1_x07_skewed_depths":
        depths[:] = int(e1_spec["depths"][0])
    elif bug_mode == "e1_x07_invalid_q1_depths":
        q1_depths[0] = 4
    elif bug_mode == "inconsistent_top1_lp":
        arm_cand_lp[0, 0, 1, 0] = arm_top1_lp[0, 0, 1] + 0.5
    elif bug_mode == "non_cand_top1_contradiction":
        # Non-wording token claimed as top1 with high prob violating simplex sum(wording) + exp(top1_lp) <= 1
        arm_top1[0, 0, 1] = 888888
    elif bug_mode == "nan_arm":
        arm_cand_lp[0, 0, 1, 0] = np.float32(np.nan)

    # Populate realistic distinct LoRA provenance for trained tags
    seeds_by_id = {str(s["id"]): s for s in e1_spec["trainSeeds"]}
    prov: dict[str, Any] = dict(
        model_tag=model_tag,
        weights_header_sha256=sha256_bytes(f"syn-w-{model_tag}".encode()),
        config_sha256=sha256_bytes(b"syn-cfg"),
        tokenizer_sha256=sha256_bytes(b"syn-tok"),
        runner_sha256=sha256_bytes(b"syn-run"),
        lib_sha256=sha256_bytes(b"syn-lib"),
    )
    for mode in e1_spec["modes"]:
        if model_tag.startswith(f"{mode}_"):
            sid = model_tag[len(mode) + 1 :]
            if sid in seeds_by_id:
                scfg = seeds_by_id[sid]
                prov.update(
                    lora_mode=mode,
                    lora_seed_id=sid,
                    lora_data_seed=scfg["dataSeed"],
                    lora_init_seed=int(scfg["initSeed"]),
                    lora_steps=int(e1_spec["trainSteps"]),
                    lora_merged_weights_sha256=sha256_bytes(f"merged-{mode}-{sid}".encode()),
                    train_seqs_sha256=sha256_bytes(f"train-{sid}".encode()),
                )
    if bug_mode == "zero_digest":
        prov["weights_header_sha256"] = "0" * 64
    if provenance_override:
        prov.update(provenance_override)

    meta = dict(
        schema=E1_SCHEMA,
        e1_spec_sha256=e1_pairs.e1_spec_sha256(e1_spec),
        wording="colors" if bug_mode == "bad_wording" else wording,
        count=N,
        arm_names=list(ARM_NAMES),
        fw_state_names=list(FW_STATE_NAMES),
        corners=list(e1_pairs.CORNER_NAMES),
        candidate_roles=list(e1_pairs.CANDIDATE_ROLES),
        model_tags=[model_tag],
        models={model_tag: prov},
        script_sha256=sha256_file(Path(__file__).resolve()),
        pairs_sha256=sha256_file(Path(e1_pairs.__file__).resolve()),
    )
    arrays = dict(
        corner_ids=corner_ids,
        seq_lens=packed["seq_lens"],
        fact_pos=fact_pos,
        q1_pred_pos=packed["q1_pred_pos"],
        q2_pred_pos=q2_pred_pos,
        cand_tokens=cand_tokens,
        depths=depths,
        q1_depths=q1_depths,
        wording_ans_tokens=wording_ans,
        **{
            f"{model_tag}:pass_cand_lp": pass_cand_lp,
            f"{model_tag}:pass_wording_lp": pass_wording_lp,
            f"{model_tag}:pass_top1": pass_top1,
            f"{model_tag}:pass_top1_lp": pass_top1_lp,
            f"{model_tag}:pass_fw": pass_fw,
            f"{model_tag}:q1_nat_top1": q1_nat_top1,
            f"{model_tag}:q1_nat_lp": q1_nat_lp,
            f"{model_tag}:arm_cand_lp": arm_cand_lp,
            f"{model_tag}:arm_wording_lp": arm_wording_lp,
            f"{model_tag}:arm_top1": arm_top1,
            f"{model_tag}:arm_top1_lp": arm_top1_lp,
            f"{model_tag}:arm_fw": arm_fw,
            f"{model_tag}:partner_carry_cand_lp": pc_cand_lp,
            f"{model_tag}:partner_carry_wording_lp": pc_wording_lp,
            f"{model_tag}:partner_carry_top1": pc_top1,
            f"{model_tag}:partner_carry_top1_lp": pc_top1_lp,
            f"{model_tag}:partner_carry_fw": pc_fw,
            f"{model_tag}:h5_causal_err": h5_causal_err,
            f"{model_tag}:h5_wrong_donor_gap": h5_wrong_gap,
            **{f"{model_tag}:{dk}": donor_errs[dk] for dk in DONOR_ERR_KEYS},
        },
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, meta=np.array(json.dumps(meta, sort_keys=True)), **arrays)
    return dest


def _make_synthetic_prose(
    dest: Path,
    e1_spec: dict,
    model_tag: str,
    base_nll: float = 2.4,
    *,
    n_docs: int = 18,
    n_ext: int = 12,
    ext_at_end: bool = False,
    bad_nan: bool = False,
    force_all_ext_false: bool = False,
    flip_ext_flag: bool = False,
    bad_neg_pass1_nll: bool = False,
    bad_top1_acc: float | None = None,
) -> Path:
    seq_len = 32
    eot = int(e1_spec["eotTokenId"])
    targets = np.arange(10, 10 + n_docs * seq_len, dtype=np.int32).reshape(n_docs, seq_len) % 500 + 1
    ids = np.concatenate([np.full((n_docs, 1), eot, dtype=np.int32), targets], axis=1)
    n_int = n_docs - n_ext
    ext_docs = [f"/usr/share/doc/ext_doc_{i}.txt" for i in range(n_ext)]
    int_docs = [f"/Users/engineer/rsc/data/inkling/shared/findings/doc_{i}.md" for i in range(n_int)]
    docs = (int_docs + ext_docs) if ext_at_end else (ext_docs + int_docs)
    is_ext = np.array(
        ["/data/inkling/" not in d and "inkling/shared/findings" not in d for d in docs],
        dtype=np.bool_,
    )
    if force_all_ext_false:
        is_ext[:] = False
    if flip_ext_flag:
        assert n_ext >= 1 and n_int >= 1
        i_true = int(np.where(is_ext)[0][0])
        i_false = int(np.where(~is_ext)[0][0])
        is_ext[i_true] = False
        is_ext[i_false] = True
    tok_nll = np.full((n_docs, seq_len), base_nll, dtype=np.float32)
    pass_nll = np.stack([np.full(n_docs, base_nll + 0.3), np.full(n_docs, base_nll + 0.1), tok_nll.mean(axis=1)], axis=1).astype(np.float32)
    pass_acc = np.full((n_docs, 3), 0.55, dtype=np.float32)
    if bad_nan:
        tok_nll[0, 0] = np.float32(np.nan)
    if bad_neg_pass1_nll:
        pass_nll[0, 0] = np.float32(-99.0)
    if bad_top1_acc is not None:
        pass_acc[0, 0] = np.float32(bad_top1_acc)
    meta = dict(
        schema=PROSE_SCHEMA,
        e1_spec_sha256=e1_pairs.e1_spec_sha256(e1_spec),
        model_tags=[model_tag],
        docs=docs,
        script_sha256=sha256_file(Path(__file__).resolve()),
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dest,
        meta=np.array(json.dumps(meta, sort_keys=True)),
        prose_ids=ids,
        prose_targets=targets,
        prose_is_external=is_ext,
        **{
            f"{model_tag}:prose_pass_nll": pass_nll,
            f"{model_tag}:prose_p3_tok_nll": tok_nll,
            f"{model_tag}:prose_pass_top1_acc": pass_acc,
        },
    )
    return dest


def selftest() -> dict[str, Any]:
    """Exhaustive pure-CPU selftest killing 55+ behavioral, statistical, structural, donor, prose, and identity mutants."""
    e1_spec = e1_pairs.load_e1_spec()
    wordings_map = e1_pairs.load_all_wordings(e1_spec)
    wt = pairs_mod.WordTokenizer.from_wordings(wordings_map)
    eot = int(e1_spec["eotTokenId"])
    max_seq = int(e1_spec["gates"]["maxSeqLen"])
    N = 128  # Test at real production N=128 so count gate + ordering stats run at true scale!

    packed_by_w = {}
    for w in e1_spec["evalWordings"]:
        grs = e1_pairs.generate_e1_graphs(wt.encode_ids, w, N, e1_spec, wordings_map=wordings_map)
        ans_toks = e1_pairs.wording_answer_tokens(wt.encode_ids, w, wordings_map)
        packed_by_w[w] = e1_pairs.pack_e1_graphs_with_eot(grs, eot, max_seq, ans_toks)

    report: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 1. Valid FULL 7-model x 2-wording + 7 prose matrix at N=128 -> REPLICATED_COMMON_CLEAN_TRANSFER
        valid_dir = root / "valid_full"
        base_clean = np.arange(N) < 108  # 108/128 = 84.4%
        base_edit = np.arange(N) < 60    # 60/128 pass edits
        attn_clean = np.arange(N) < 116
        attn_edit = np.arange(N) < 110   # +50 common-clean wins across BOTH f0<f1 and f1<f0!
        ctrl_clean = np.arange(N) < 112
        ctrl_edit = np.arange(N) < 80
        _make_synthetic_prose(valid_dir / "base" / "e1_prose_base.npz", e1_spec, "base", base_nll=2.40)
        for w in e1_spec["evalWordings"]:
            _make_synthetic_shard(
                valid_dir / "base" / f"e1_{w}_base.npz", e1_spec, w, "base", packed_by_w[w],
                clean_mask=base_clean, edit_mask=base_edit,
            )
            for scfg in e1_spec["trainSeeds"]:
                sid = scfg["id"]
                ma, mc = f"attn_middle_{sid}", f"ctrl_middle_{sid}"
                _make_synthetic_shard(
                    valid_dir / ma / f"e1_{w}_{ma}.npz", e1_spec, w, ma, packed_by_w[w],
                    clean_mask=attn_clean, edit_mask=attn_edit,
                )
                _make_synthetic_shard(
                    valid_dir / mc / f"e1_{w}_{mc}.npz", e1_spec, w, mc, packed_by_w[w],
                    clean_mask=ctrl_clean, edit_mask=ctrl_edit,
                )
        for mode in e1_spec["modes"]:
            for scfg in e1_spec["trainSeeds"]:
                mtag = f"{mode}_{scfg['id']}"
                _make_synthetic_prose(valid_dir / mtag / f"e1_prose_{mtag}.npz", e1_spec, mtag, base_nll=2.43)

        ok, rep = verify_e1_set(
            [valid_dir], e1_spec, n_boot=300, require_prose=True, check_base_gate=True, require_complete=True
        )
        assert ok, f"valid full 7-model set failed: {rep['per_shard_errors']} {rep['set_errors']}"
        assert rep["base_gate"]["passed"] is True
        assert rep["verdicts"]["attn_middle"]["verdict"] == "REPLICATED_COMMON_CLEAN_TRANSFER", rep["verdicts"]
        txt = format_e1_report(rep)
        assert "REPLICATED_COMMON_CLEAN_TRANSFER" in txt and "dExt=" in txt
        report["valid_full_verdict"] = rep["verdicts"]["attn_middle"]["verdict"]

        # Positive check: single-adapter self-check (e.g. e1_run.py per-adapter job) MUST pass `--require-prose` without Base!
        ok_sa, rep_sa = verify_e1_set([valid_dir / "attn_middle_s0"], e1_spec, n_boot=50, require_prose=True)
        assert ok_sa, f"single-adapter self-check failed: {rep_sa['per_shard_errors']} {rep_sa['set_errors']}"

        # 2. Behavioral & statistical counterexample mutants (ALL must be rejected from REPLICATED!)
        behav: dict[str, Any] = {}
        for strat in ("always_retain", "always_copy_newest", "always_flip_away"):
            p = _make_synthetic_shard(
                root / f"b_{strat}" / "e1_cities_base.npz", e1_spec, "cities", "base", packed_by_w["cities"], strategy=strat
            )
            errs, summ = verify_e1_shard(p, e1_spec, n_boot=50)
            assert not errs, f"{strat} structurally failed: {errs}"
            assert summ["models"]["base"]["primary_joint_pass_rate"] == 0.0
            behav[strat] = "rejected_primary_0"

        # Astra 6.3's killer counterexamples: conditional_copy_last & conditional_copy_first!
        for strat in ("conditional_copy_last", "conditional_copy_first"):
            cdir = root / f"b_{strat}"
            for w in e1_spec["evalWordings"]:
                _make_synthetic_shard(cdir / f"e1_{w}_base.npz", e1_spec, w, "base", packed_by_w[w], strategy="always_retain")
                for scfg in e1_spec["trainSeeds"]:
                    ma = f"attn_middle_{scfg['id']}"
                    _make_synthetic_shard(cdir / f"e1_{w}_{ma}.npz", e1_spec, w, ma, packed_by_w[w], strategy=strat)
            ok_c, rep_c = verify_e1_set([cdir], e1_spec, n_boot=200, check_base_gate=True)
            assert ok_c, rep_c["set_errors"]
            v = rep_c["verdicts"]["attn_middle"]["verdict"]
            assert v == "NATIVE_ONLY_OR_UNCONFIRMED_COMMON_CLEAN", f"{strat} cheated verdict -> {v}!"
            behav[strat] = v

        # E1-X01 (P0): non-independent s0 carries flat/weak fresh seeds s1, s2!
        dx01 = root / "b_e1_x01_s0_carries_fresh"
        for w in e1_spec["evalWordings"]:
            f1_lt_f0_w = packed_by_w[w]["fact_pos"][:, 1] < packed_by_w[w]["fact_pos"][:, 0]
            _make_synthetic_shard(
                dx01 / f"e1_{w}_base.npz", e1_spec, w, "base", packed_by_w[w],
                clean_mask=base_clean, edit_mask=base_edit,
            )
            # s0 has huge transfer (+48 common-clean wins across both orders)
            _make_synthetic_shard(
                dx01 / f"e1_{w}_attn_middle_s0.npz", e1_spec, w, "attn_middle_s0", packed_by_w[w],
                clean_mask=attn_clean, edit_mask=attn_edit,
            )
            # s1 & s2 have only 2 wins each (1 in f0<f1, 1 in f1<f0 -> per_seed > 0 everywhere,
            # so full 3-seed averaged d_g passes every gate via s0, while fresh s1/s2 fail sign_p & CI!)
            cand_o0 = np.where(base_clean & (~base_edit) & (~f1_lt_f0_w))[0]
            cand_o1 = np.where(base_clean & (~base_edit) & f1_lt_f0_w)[0]
            weak_edit = base_edit.copy()
            weak_edit[cand_o0[0]] = True
            weak_edit[cand_o1[0]] = True
            for sid in ("s1", "s2"):
                ma = f"attn_middle_{sid}"
                _make_synthetic_shard(
                    dx01 / f"e1_{w}_{ma}.npz", e1_spec, w, ma, packed_by_w[w],
                    clean_mask=base_clean, edit_mask=weak_edit,
                )
        ok_x01, rep_x01 = verify_e1_set([dx01], e1_spec, n_boot=200, check_base_gate=True)
        assert ok_x01, rep_x01["set_errors"]
        vx01 = rep_x01["verdicts"]["attn_middle"]
        assert vx01["verdict"] != "REPLICATED_COMMON_CLEAN_TRANSFER", f"E1-X01 cheated verdict -> {vx01}!"
        assert vx01["verdict"] == "FALSIFIED_NO_REPLICATED_TRANSFER", vx01
        # Verify full 3-seed alone WOULD have passed while fresh s1/s2 caught it!
        for w in e1_spec["evalWordings"]:
            assert all(_check_clustered_gates(vx01["clustered"][w], float(e1_spec["gates"]["alpha"])).values())
            assert not vx01["fresh_by_wording"][w]["primary"]
        behav["e1_x01_s0_carries_flat_fresh"] = vx01["verdict"]

        # E1-X01b (P0): s0 wins both orders while fresh s1, s2 only win f0<f1 (0 on f1<f0)!
        dx01b = root / "b_e1_x01_fresh_one_order"
        for w in e1_spec["evalWordings"]:
            f1_lt_f0_w = packed_by_w[w]["fact_pos"][:, 1] < packed_by_w[w]["fact_pos"][:, 0]
            _make_synthetic_shard(
                dx01b / f"e1_{w}_base.npz", e1_spec, w, "base", packed_by_w[w],
                clean_mask=base_clean, edit_mask=base_edit,
            )
            _make_synthetic_shard(
                dx01b / f"e1_{w}_attn_middle_s0.npz", e1_spec, w, "attn_middle_s0", packed_by_w[w],
                clean_mask=attn_clean, edit_mask=attn_edit,
            )
            one_ord_edit = base_edit | (base_clean & (~f1_lt_f0_w))
            for sid in ("s1", "s2"):
                ma = f"attn_middle_{sid}"
                _make_synthetic_shard(
                    dx01b / f"e1_{w}_{ma}.npz", e1_spec, w, ma, packed_by_w[w],
                    clean_mask=base_clean, edit_mask=one_ord_edit,
                )
        ok_x01b, rep_x01b = verify_e1_set([dx01b], e1_spec, n_boot=200, check_base_gate=True)
        assert ok_x01b, rep_x01b["set_errors"]
        vx01b = rep_x01b["verdicts"]["attn_middle"]
        assert vx01b["verdict"] == "NATIVE_ONLY_OR_UNCONFIRMED_COMMON_CLEAN", vx01b
        assert not any(vx01b["both_fact_orders_by_wording"].values())
        behav["e1_x01_s0_carries_order_fresh"] = vx01b["verdict"]

        # E1-X02 (P0): Mixed-shortcut ensemble (s0/s2 = copy_last, s1 = copy_first; EVERY seed 0% on one order!)
        dx02 = root / "b_e1_x02_mixed_shortcut"
        for w in e1_spec["evalWordings"]:
            _make_synthetic_shard(dx02 / f"e1_{w}_base.npz", e1_spec, w, "base", packed_by_w[w], strategy="always_retain")
            _make_synthetic_shard(dx02 / f"e1_{w}_attn_middle_s0.npz", e1_spec, w, "attn_middle_s0", packed_by_w[w], strategy="conditional_copy_last")
            _make_synthetic_shard(dx02 / f"e1_{w}_attn_middle_s1.npz", e1_spec, w, "attn_middle_s1", packed_by_w[w], strategy="conditional_copy_first")
            _make_synthetic_shard(dx02 / f"e1_{w}_attn_middle_s2.npz", e1_spec, w, "attn_middle_s2", packed_by_w[w], strategy="conditional_copy_last")
        ok_x02, rep_x02 = verify_e1_set([dx02], e1_spec, n_boot=200, check_base_gate=True)
        assert ok_x02, rep_x02["set_errors"]
        vx02 = rep_x02["verdicts"]["attn_middle"]
        assert vx02["verdict"] == "NATIVE_ONLY_OR_UNCONFIRMED_COMMON_CLEAN", f"E1-X02 mixed shortcut cheated -> {vx02}!"
        assert not any(vx02["both_fact_orders_by_wording"].values())
        behav["e1_x02_mixed_shortcut_ensemble"] = vx02["verdict"]

        # E1-X03 (P0): Post-treatment collider / lost_clean_pass selection bias
        # (24 lost_clean_pass vs 18 cc wins -> -6pp worse on pre-treatment Base-clean c0, yet cc_all drops the 24 losses!)
        dx03 = root / "b_e1_x03_collider_lost_clean"
        for w in e1_spec["evalWordings"]:
            f1_lt_f0_w = packed_by_w[w]["fact_pos"][:, 1] < packed_by_w[w]["fact_pos"][:, 0]
            idx_o0 = np.where(~f1_lt_f0_w)[0]
            idx_o1 = np.where(f1_lt_f0_w)[0]
            # Pick 50 base-clean per order (100/128 = 78.1% >= 75% corner & >= 60% graph gate!)
            c0_x = np.zeros(N, dtype=np.bool_)
            e0_x = np.zeros(N, dtype=np.bool_)
            c1_x = np.zeros(N, dtype=np.bool_)
            e1_x = np.zeros(N, dtype=np.bool_)
            for arr in (idx_o0, idx_o1):
                c0_sub = arr[:50]
                nc0_sub = arr[50:]  # >= 10 non-base-clean per order
                c0_x[c0_sub] = True
                # Base passes edits on 28 of 50 base-clean graphs
                e0_x[c0_sub[:28]] = True
                # Adapter loses clean on 12 of the 28 (lost_clean_pass = 24 total!), keeps 16
                c1_x[c0_sub[12:28]] = True
                e1_x[c0_sub[12:28]] = True
                # Adapter keeps clean & WINS edits on 9 of the 22 base-clean failures (18 cc wins total, 9/order -> p=0.0039)
                c1_x[c0_sub[28:]] = True
                e1_x[c0_sub[28:37]] = True
                # Adapter becomes newly clean & passes on ALL non-base-clean graphs (28 newly_clean_pass -> net primary +22!)
                c1_x[nc0_sub] = True
                e1_x[nc0_sub] = True
            _make_synthetic_shard(dx03 / f"e1_{w}_base.npz", e1_spec, w, "base", packed_by_w[w], clean_mask=c0_x, edit_mask=e0_x)
            for scfg in e1_spec["trainSeeds"]:
                ma = f"attn_middle_{scfg['id']}"
                _make_synthetic_shard(dx03 / f"e1_{w}_{ma}.npz", e1_spec, w, ma, packed_by_w[w], clean_mask=c1_x, edit_mask=e1_x)
        ok_x03, rep_x03 = verify_e1_set([dx03], e1_spec, n_boot=200, check_base_gate=True)
        assert ok_x03, rep_x03["set_errors"]
        vx03 = rep_x03["verdicts"]["attn_middle"]
        assert vx03["verdict"] == "NATIVE_ONLY_OR_UNCONFIRMED_COMMON_CLEAN", f"E1-X03 collider cheated -> {vx03}!"
        # Confirm surgical isolation: primary, common_clean, and both_fact_orders ALL passed, ONLY base_clean_primary killed it!
        assert all(vx03["primary_by_wording"].values())
        assert all(vx03["common_clean_by_wording"].values())
        assert all(vx03["both_fact_orders_by_wording"].values())
        assert not any(vx03["base_clean_by_wording"].values())
        behav["e1_x03_collider_lost_clean_pass"] = vx03["verdict"]

        # 4 wins / 0 losses statistical false-positive counterexample (McNemar p = 0.125 >= 0.05!)
        d40 = root / "b_four_zero"
        e_base40 = np.arange(N) < 40
        e_attn40 = np.arange(N) < 44  # exactly 4 wins, 0 losses -> McNemar p = 0.125!
        for w in e1_spec["evalWordings"]:
            _make_synthetic_shard(d40 / f"e1_{w}_base.npz", e1_spec, w, "base", packed_by_w[w], edit_mask=e_base40)
            for scfg in e1_spec["trainSeeds"]:
                ma = f"attn_middle_{scfg['id']}"
                _make_synthetic_shard(d40 / f"e1_{w}_{ma}.npz", e1_spec, w, ma, packed_by_w[w], edit_mask=e_attn40)
        ok_40, rep_40 = verify_e1_set([d40], e1_spec, n_boot=300, check_base_gate=True)
        assert ok_40
        v40 = rep_40["verdicts"]["attn_middle"]["verdict"]
        assert v40 != "REPLICATED_COMMON_CLEAN_TRANSFER", f"4/0 (p=0.125) cheated verdict -> {v40}!"
        behav["four_wins_zero_losses_p125"] = v40

        # Native-only gain mutant
        dnat = root / "b_native_only"
        c0 = np.arange(N) < 96
        e0 = np.arange(N) < 60
        c1 = np.ones(N, dtype=np.bool_)
        e1 = (np.arange(N) < 60) | (np.arange(N) >= 96)  # 0 common-clean wins!
        for w in e1_spec["evalWordings"]:
            _make_synthetic_shard(dnat / f"e1_{w}_base.npz", e1_spec, w, "base", packed_by_w[w], clean_mask=c0, edit_mask=e0)
            for scfg in e1_spec["trainSeeds"]:
                ma = f"attn_middle_{scfg['id']}"
                _make_synthetic_shard(dnat / f"e1_{w}_{ma}.npz", e1_spec, w, ma, packed_by_w[w], clean_mask=c1, edit_mask=e1)
        ok_n, rep_n = verify_e1_set([dnat], e1_spec, n_boot=200, check_base_gate=True)
        assert ok_n and rep_n["verdicts"]["attn_middle"]["verdict"] == "NATIVE_ONLY_OR_UNCONFIRMED_COMMON_CLEAN"
        behav["native_only_gain"] = rep_n["verdicts"]["attn_middle"]["verdict"]

        # Prose degradation guardrail mutant (+0.55 nat external prose collapse -> PROSE_DEGRADED!)
        dpro = root / "b_prose_deg"
        _make_synthetic_prose(dpro / "e1_prose_base.npz", e1_spec, "base", base_nll=2.40)
        for w in e1_spec["evalWordings"]:
            _make_synthetic_shard(dpro / f"e1_{w}_base.npz", e1_spec, w, "base", packed_by_w[w], clean_mask=base_clean, edit_mask=base_edit)
            for scfg in e1_spec["trainSeeds"]:
                ma = f"attn_middle_{scfg['id']}"
                _make_synthetic_shard(dpro / f"e1_{w}_{ma}.npz", e1_spec, w, ma, packed_by_w[w], clean_mask=attn_clean, edit_mask=attn_edit)
        for scfg in e1_spec["trainSeeds"]:
            ma = f"attn_middle_{scfg['id']}"
            _make_synthetic_prose(dpro / f"e1_prose_{ma}.npz", e1_spec, ma, base_nll=2.95)  # +0.55 nats!
        ok_pd, rep_pd = verify_e1_set([dpro], e1_spec, n_boot=200, require_prose=True, check_base_gate=True)
        assert ok_pd and rep_pd["verdicts"]["attn_middle"]["verdict"] == "PROSE_DEGRADED"
        behav["prose_degradation"] = rep_pd["verdicts"]["attn_middle"]["verdict"]

        # Partial prose (missing base prose while adapter prose present, even without --require-prose) blocks REPLICATED!
        dpro_inc = root / "b_e1_x04_partial_prose_no_base"
        for w in e1_spec["evalWordings"]:
            _make_synthetic_shard(dpro_inc / f"e1_{w}_base.npz", e1_spec, w, "base", packed_by_w[w], clean_mask=base_clean, edit_mask=base_edit)
            for scfg in e1_spec["trainSeeds"]:
                ma = f"attn_middle_{scfg['id']}"
                _make_synthetic_shard(dpro_inc / f"e1_{w}_{ma}.npz", e1_spec, w, ma, packed_by_w[w], clean_mask=attn_clean, edit_mask=attn_edit)
        for scfg in e1_spec["trainSeeds"]:
            ma = f"attn_middle_{scfg['id']}"
            _make_synthetic_prose(dpro_inc / f"e1_prose_{ma}.npz", e1_spec, ma, base_nll=9.0)
        ok_pi, rep_pi = verify_e1_set([dpro_inc], e1_spec, n_boot=200, require_prose=False, check_base_gate=True)
        assert ok_pi and rep_pi["verdicts"]["attn_middle"]["verdict"] == "INCOMPLETE", rep_pi["verdicts"]
        behav["e1_x04_partial_prose_blocks_replicated"] = rep_pi["verdicts"]["attn_middle"]["verdict"]

        # Base-only gate failure mutant (0% Base accuracy MUST fail `--check-base-gate`!)
        dbg = root / "b_base_gate_fail"
        for w in e1_spec["evalWordings"]:
            _make_synthetic_shard(dbg / f"e1_{w}_base.npz", e1_spec, w, "base", packed_by_w[w], clean_mask=np.zeros(N, dtype=np.bool_))
        ok_bg, rep_bg = verify_e1_set([dbg], e1_spec, n_boot=50, check_base_gate=True)
        assert (not ok_bg) and any(c == "BASE_GATE_FAIL" for c, _ in rep_bg["set_errors"]), rep_bg["set_errors"]
        behav["base_gate_0pct"] = "BASE_GATE_FAIL"
        report["behavioral_and_stat_mutants"] = behav

        # 3. Structural, conservation, donor, aliasing, prose, and identity mutants
        single_mutants = (
            ("missing_eot", "MISSING_EOT"),
            ("wrong_pred_site", "BROKEN_WRONG_PRED_SITE"),
            ("duplicate_candidate_values", "NON_DISTINCT_VALUES"),
            ("duplicate_graphs", "DUPLICATE_GRAPHS"),
            ("bad_edge_diffs", "BAD_EDGE_DIFF"),
            ("bad_wording", "BAD_WORDING"),
            ("zero_digest", "BAD_DIGEST"),
            ("broken_self_patch_all_stage", "PARITY_FAIL"),
            ("broken_self_patch_coda", "BROKEN_CODA_PARITY"),
            ("broken_partner_carry", "BROKEN_PARTNER_CARRY"),
            ("bad_partner_top1_only", "BROKEN_PARTNER_CARRY"),
            ("broken_fw_sum", "BROKEN_FW_SUM"),
            ("broken_fw_conservation", "BROKEN_FW_CONSERVATION"),
            ("wrong_donor_h5", "WRONG_DONOR_H5"),
            ("wrong_donor_joint_emb", "WRONG_DONOR_H5"),
            ("broken_causal_h5", "BROKEN_CAUSAL_H5"),
            ("dead_contextual_h5", "DEAD_CONTEXTUAL_H5"),
            ("aliased_distractor_native", "ALIASED_OR_DEAD_ARM"),
            ("aliased_joint_target", "ALIASED_OR_DEAD_ARM"),
            ("e1_x05_aliased_coda_all_target", "ALIASED_OR_DEAD_ARM"),
            ("e1_x05_aliased_coda_all_distractor", "ALIASED_OR_DEAD_ARM"),
            ("e1_x05_aliased_coda_all_joint", "ALIASED_OR_DEAD_ARM"),
            ("e1_x06_127_of_128_aliased", "ALIASED_OR_DEAD_ARM"),
            ("e1_x06_127_of_128_dead_h5_gap", "DEAD_CONTEXTUAL_H5"),
            ("e1_x06_neg_h5_causal_err", "BROKEN_CAUSAL_H5"),
            ("e1_x06_neg_h5_wrong_gap", "DEAD_CONTEXTUAL_H5"),
            ("e1_x06_neg_donor_err", "WRONG_DONOR_H5"),
            ("e1_x07_pos_q1_nat_lp", "INCONSISTENT_TOP1_LP"),
            ("e1_x07_neg_top1", "INCONSISTENT_TOP1_LP"),
            ("e1_x07_neg_q1_top1", "INCONSISTENT_TOP1_LP"),
            ("e1_x07_impossible_top1_lp", "INCONSISTENT_TOP1_LP"),
            ("e1_x07_skewed_depths", "BAD_DEPTH"),
            ("e1_x07_invalid_q1_depths", "BAD_DEPTH"),
            ("inconsistent_top1_lp", "INCONSISTENT_TOP1_LP"),
            ("non_cand_top1_contradiction", "INCONSISTENT_TOP1_LP"),
            ("nan_arm", "NON_FINITE"),
        )
        caught: dict[str, list[str]] = {}
        for bug_name, want_code in single_mutants:
            mp = _make_synthetic_shard(
                root / f"m_{bug_name}" / "e1_cities_base.npz", e1_spec, "cities", "base", packed_by_w["cities"], bug_mode=bug_name
            )
            errs, _ = verify_e1_shard(mp, e1_spec, n_boot=50)
            codes = sorted({c for c, _ in errs})
            assert want_code in codes, f"mutant {bug_name!r}: expected {want_code}, got {codes}"
            caught[bug_name] = codes

        # E1-X07: bogus model_tag in audit shard -> BAD_MODEL_TAG
        mp_bogus = _make_synthetic_shard(
            root / "m_bogus_tag" / "e1_cities_evil_s9.npz", e1_spec, "cities", "evil_bypass_s9", packed_by_w["cities"]
        )
        errs_bt, _ = verify_e1_shard(mp_bogus, e1_spec, n_boot=50)
        codes_bt = sorted({c for c, _ in errs_bt})
        assert "BAD_MODEL_TAG" in codes_bt, f"bogus model_tag escaped: {codes_bt}"
        caught["e1_x07_bogus_model_tag"] = codes_bt

        # Small-N rejected without `--allow-small-n`
        gr8 = e1_pairs.generate_e1_graphs(wt.encode_ids, "cities", 8, e1_spec, wordings_map=wordings_map)
        pk8 = e1_pairs.pack_e1_graphs_with_eot(gr8, eot, max_seq, e1_pairs.wording_answer_tokens(wt.encode_ids, "cities", wordings_map))
        mp8 = _make_synthetic_shard(root / "m_small_n" / "e1_cities_base.npz", e1_spec, "cities", "base", pk8)
        errs8, _ = verify_e1_shard(mp8, e1_spec, n_boot=50, allow_small_n=False)
        assert any(c == "BAD_COUNT" for c, _ in errs8), errs8
        caught["small_n_8"] = sorted({c for c, _ in errs8})

        # Relabeled cities passed as months -> WORDING_LEXICON_OVERLAP
        drel = root / "m_relabel"
        _make_synthetic_shard(drel / "e1_cities_base.npz", e1_spec, "cities", "base", packed_by_w["cities"])
        _make_synthetic_shard(drel / "e1_months_base.npz", e1_spec, "months", "base", packed_by_w["cities"])
        ok_r, rep_r = verify_e1_set([drel], e1_spec, n_boot=50)
        assert (not ok_r) and any(c == "WORDING_LEXICON_OVERLAP" for c, _ in rep_r["set_errors"]), rep_r["set_errors"]
        caught["relabeled_cities_as_months"] = sorted({c for c, _ in rep_r["set_errors"]})

        # Duplicate seed weights across s0 and s1 -> DUPLICATE_SEED_WEIGHTS
        ddup = root / "m_dup_seed"
        shared_w = sha256_bytes(b"identical-weights")
        _make_synthetic_shard(
            ddup / "e1_cities_attn_middle_s0.npz", e1_spec, "cities", "attn_middle_s0", packed_by_w["cities"],
            provenance_override={"lora_merged_weights_sha256": shared_w},
        )
        _make_synthetic_shard(
            ddup / "e1_cities_attn_middle_s1.npz", e1_spec, "cities", "attn_middle_s1", packed_by_w["cities"],
            provenance_override={"lora_merged_weights_sha256": shared_w},
        )
        ok_ds, rep_ds = verify_e1_set([ddup], e1_spec, n_boot=50)
        assert (not ok_ds) and any(c == "DUPLICATE_SEED_WEIGHTS" for c, _ in rep_ds["set_errors"]), rep_ds["set_errors"]
        caught["duplicate_seed_weights"] = sorted({c for c, _ in rep_ds["set_errors"]})

        # E1-X07: Cross-mode weight cloning (attn_middle_s0 == ctrl_middle_s0) -> DUPLICATE_SEED_WEIGHTS
        dcm = root / "m_cross_mode_clone"
        cloned_w = sha256_bytes(b"cloned-across-modes")
        _make_synthetic_shard(
            dcm / "e1_cities_attn_middle_s0.npz", e1_spec, "cities", "attn_middle_s0", packed_by_w["cities"],
            provenance_override={"lora_merged_weights_sha256": cloned_w},
        )
        _make_synthetic_shard(
            dcm / "e1_cities_ctrl_middle_s0.npz", e1_spec, "cities", "ctrl_middle_s0", packed_by_w["cities"],
            provenance_override={"lora_merged_weights_sha256": cloned_w},
        )
        ok_cm, rep_cm = verify_e1_set([dcm], e1_spec, n_boot=50)
        assert (not ok_cm) and any(c == "DUPLICATE_SEED_WEIGHTS" for c, _ in rep_cm["set_errors"]), rep_cm["set_errors"]
        caught["e1_x07_cross_mode_weight_clone"] = sorted({c for c, _ in rep_cm["set_errors"]})

        # E1-X07: Cross-mode train_seqs_sha256 mismatch (attn_middle_s0 != ctrl_middle_s0) -> TRAIN_SEED_MISMATCH
        dtmm = root / "m_cross_mode_train_mismatch"
        _make_synthetic_shard(
            dtmm / "e1_cities_attn_middle_s0.npz", e1_spec, "cities", "attn_middle_s0", packed_by_w["cities"],
            provenance_override={"train_seqs_sha256": sha256_bytes(b"train-s0-attn")},
        )
        _make_synthetic_shard(
            dtmm / "e1_cities_ctrl_middle_s0.npz", e1_spec, "cities", "ctrl_middle_s0", packed_by_w["cities"],
            provenance_override={"train_seqs_sha256": sha256_bytes(b"train-s0-ctrl-different")},
        )
        ok_tm, rep_tm = verify_e1_set([dtmm], e1_spec, n_boot=50)
        assert (not ok_tm) and any(c == "TRAIN_SEED_MISMATCH" for c, _ in rep_tm["set_errors"]), rep_tm["set_errors"]
        caught["e1_x07_cross_mode_train_mismatch"] = sorted({c for c, _ in rep_tm["set_errors"]})

        # Incomplete matrix caught by `--require-complete`
        ok_inc, rep_inc = verify_e1_set([ddup], e1_spec, n_boot=50, require_complete=True)
        assert (not ok_inc) and any(c == "INCOMPLETE_MATRIX" for c, _ in rep_inc["set_errors"])
        caught["incomplete_matrix"] = sorted({c for c, _ in rep_inc["set_errors"]})

        # Input mismatch across models
        dmm = root / "m_input_mismatch"
        _make_synthetic_shard(dmm / "e1_cities_base.npz", e1_spec, "cities", "base", packed_by_w["cities"])
        alt_grs = e1_pairs.generate_e1_graphs(wt.encode_ids, "cities", N, e1_spec, seed=e1_spec["evalSeed"] + "-alt", wordings_map=wordings_map)
        alt_pk = e1_pairs.pack_e1_graphs_with_eot(alt_grs, eot, max_seq, e1_pairs.wording_answer_tokens(wt.encode_ids, "cities", wordings_map))
        _make_synthetic_shard(dmm / "e1_cities_attn_middle_s0.npz", e1_spec, "cities", "attn_middle_s0", alt_pk)
        ok_mm, rep_mm = verify_e1_set([dmm], e1_spec, n_boot=50)
        assert (not ok_mm) and any(c == "INPUT_MISMATCH" for c, _ in rep_mm["set_errors"])
        caught["input_mismatch"] = sorted({c for c, _ in rep_mm["set_errors"]})

        # Prose mutants (existing NaN + ALL E1-X04 & E1-X04b & E1-X07 prose attacks!)
        prose_shard_mutants = (
            ("prose_nan", dict(bad_nan=True), "BAD_PROSE_NLL"),
            ("e1_x04_prose_all_ext_false", dict(force_all_ext_false=True), "BAD_PROSE_NLL"),
            ("e1_x04_prose_flipped_ext_flag", dict(flip_ext_flag=True), "BAD_PROSE_NLL"),
            ("e1_x04_prose_wrong_counts", dict(n_docs=6, n_ext=4), "BAD_PROSE_NLL"),
            ("e1_x04b_neg_pass1_nll", dict(bad_neg_pass1_nll=True), "BAD_PROSE_NLL"),
            ("e1_x04b_neg_top1_acc", dict(bad_top1_acc=-5.0), "BAD_PROSE_NLL"),
            ("e1_x04b_gt1_top1_acc", dict(bad_top1_acc=1.5), "BAD_PROSE_NLL"),
        )
        for pm_name, pm_kw, want_code in prose_shard_mutants:
            dpr = root / f"m_{pm_name}"
            _make_synthetic_shard(dpr / "e1_cities_base.npz", e1_spec, "cities", "base", packed_by_w["cities"])
            _make_synthetic_prose(dpr / "e1_prose_base.npz", e1_spec, "base", **pm_kw)
            ok_pr, rep_pr = verify_e1_set([dpr], e1_spec, n_boot=50, require_prose=True)
            codes_pr = sorted({c for errs in rep_pr["per_shard_errors"].values() for c, _ in errs})
            assert (not ok_pr) and (want_code in codes_pr), f"{pm_name}: expected {want_code}, got {codes_pr} / {rep_pr['set_errors']}"
            caught[pm_name] = codes_pr

        # E1-X07: bogus model_tag in prose shard -> BAD_MODEL_TAG
        dpr_bt = root / "m_prose_bogus_tag"
        p_bt = _make_synthetic_prose(dpr_bt / "e1_prose_bogus.npz", e1_spec, "evil_bypass_s9")
        errs_pbt, _ = verify_prose_shard(p_bt, e1_spec)
        codes_pbt = sorted({c for c, _ in errs_pbt})
        assert "BAD_MODEL_TAG" in codes_pbt, codes_pbt
        caught["e1_x07_bogus_prose_model_tag"] = codes_pbt

        # E1-X04: Cross-shard prose_is_external mismatch -> PROSE_INPUT_MISMATCH
        dpr_xm = root / "m_prose_ext_mismatch"
        _make_synthetic_shard(dpr_xm / "e1_cities_base.npz", e1_spec, "cities", "base", packed_by_w["cities"])
        _make_synthetic_shard(dpr_xm / "e1_cities_attn_middle_s0.npz", e1_spec, "cities", "attn_middle_s0", packed_by_w["cities"])
        _make_synthetic_prose(dpr_xm / "e1_prose_base.npz", e1_spec, "base", ext_at_end=False)
        _make_synthetic_prose(dpr_xm / "e1_prose_attn_middle_s0.npz", e1_spec, "attn_middle_s0", ext_at_end=True)
        ok_xm, rep_xm = verify_e1_set([dpr_xm], e1_spec, n_boot=50, require_prose=True)
        codes_xm = sorted({c for c, _ in rep_xm["set_errors"]})
        assert (not ok_xm) and ("PROSE_INPUT_MISMATCH" in codes_xm), rep_xm
        caught["e1_x04_prose_cross_shard_ext_mismatch"] = codes_xm

        # E1-X04: Multi-adapter set missing base prose under `--require-prose` -> BAD_PROSE_NLL
        dpr_mb = root / "m_missing_base_prose"
        for sid in ("s0", "s1"):
            ma = f"attn_middle_{sid}"
            _make_synthetic_shard(dpr_mb / f"e1_cities_{ma}.npz", e1_spec, "cities", ma, packed_by_w["cities"])
            _make_synthetic_prose(dpr_mb / f"e1_prose_{ma}.npz", e1_spec, ma)
        ok_mb, rep_mb = verify_e1_set([dpr_mb], e1_spec, n_boot=50, require_prose=True)
        codes_mb = sorted({c for c, _ in rep_mb["set_errors"]})
        assert (not ok_mb) and ("BAD_PROSE_NLL" in codes_mb), rep_mb
        caught["e1_x04_missing_base_prose_multi_adapter"] = codes_mb

        report["structural_and_identity_mutants_caught"] = caught
        report["n_total_mutants_killed"] = len(caught) + len(behav)

    return report


def main(argv: list[str]) -> None:
    if "--selftest" in argv:
        info = selftest()
        print("e1_check selftest ok:", json.dumps(info))
        return

    verify_mode = False
    require_prose = False
    check_base_gate = False
    require_complete = False
    allow_small_n = False
    spec_path = None
    n_boot = None
    pos: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i] == "--verify":
            verify_mode = True
            i += 1
        elif argv[i] == "--require-prose":
            require_prose = True
            i += 1
        elif argv[i] == "--check-base-gate":
            check_base_gate = True
            i += 1
        elif argv[i] == "--require-complete":
            require_complete = True
            i += 1
        elif argv[i] == "--allow-small-n":
            allow_small_n = True
            i += 1
        elif argv[i] == "--spec":
            spec_path = argv[i + 1]
            i += 2
        elif argv[i] == "--boot":
            n_boot = int(argv[i + 1])
            i += 2
        else:
            pos.append(argv[i])
            i += 1

    if verify_mode:
        assert pos, __doc__
        e1_spec = e1_pairs.load_e1_spec(spec_path)
        boot = int(e1_spec["gates"]["bootstrapResamples"]) if n_boot is None else n_boot
        ok, rep = verify_e1_set(
            pos,
            e1_spec,
            n_boot=boot,
            require_prose=require_prose,
            check_base_gate=check_base_gate,
            require_complete=require_complete,
            allow_small_n=allow_small_n,
        )
        print(format_e1_report(rep))
        sys.exit(0 if ok else 1)

    raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
