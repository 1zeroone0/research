#!/usr/bin/env python3
"""Versioned offline verifier, crossed-2x2 comparator, and mutant test suite for E2 (v2).

Schemas:
  - `invalidation-e2-revoke/1` (main 2x2 x 3-condition x 4-depth x Pass-1/2/3 shards)
  - `invalidation-e2-iso/1`    (secondary/exploratory stored-half checkpoints + uniform-length placebo 1x/2x/3x rep)
  - `invalidation-e2-prose/1`  (off-task 18-doc / 12-external prose NLL guardrail shards)

Hard-enforces (v2):
  - Deterministic tokenizer-free reconstruction of `fact_split`, `v_old_idx`, `v_new_idx`, `v_filler_idx`,
    `corr_pos_id`, `other_same_split`, and `fact_table_sha256` from `e2_spec` + `seed_id` (kills relabeled seeds!).
  - Exact space-prefixed prompt layout: `<EOT>` at index 0, `leadBuffer` at 1..5, exact 2-token diff `[6, 9]`
    between Row 0 (`e0, v_old`) and Row 1 (`x_filler, v_filler`), matching query entity at depth 0,
    and exact 1-token entity diff (`entity_tids` vs `other_tids` from SAME 224 pool, `v_new` at `+3`) between
    `revoke_target` and `revoke_other`.
  - Strict `model_tag` membership in `{"base", f"S1_{seed_id}", f"S2_{seed_id}"}` and byte-identical
    `prompt_ids` across `S1_{s}` and `S2_{s}` (and `base`) within each seed.
  - Full-vocab `top1` + `top1_lp` + 12-answer log-prob simplex bounds + 5-state pass-relative `fw`
    (`emb`, `h_pre`, `h_mid`, `h_end`, `h_coda`) simplex sum == 1.0.
  - Single-adapter-safe `--require-iso` (demands iso only for present adapters unless `--check-pilot-gate`
    or `--require-complete` is set), exact `ckpt_steps == [24, 48, 72, 96]`, uniform length across `rep 1x/2x/3x`,
    `answer_tokens` parity and `ckpt[-1]` parity against main stored-half Row 1 depth 0.
  - Pinned prose corpus shape (`n_docs == 18`, `n_ext == 12` unless `--allow-small-n`).
  - Depth-0-only per-split (`S1` AND `S2` individually >= 0.75) native recall gate, `neither` placebo ceiling
    (`<= 0.30`), `neither` correction ceiling (`>= 0.85`), and KEEP control (`>= 0.70` on `weights_only`,
    `context_only`, AND `both`).
  - Causal 3-seed verdict taxonomy immune to prompt-only effects, non-stale confusion, early-only/single-split
    shortcuts, opposite-sign Simpson's cancellation, common-native selection bias, negative effects, and sparse
    discordance overlap:
      `WEIGHTS_HARDER_TO_REVISE`, `WEIGHTS_NON_STALE_CONFUSION`, `PROMPT_ONLY_NO_WEIGHT_INTERFERENCE`,
      `WEIGHTS_EASIER_TO_REVISE`, `NO_MEANINGFUL_WEIGHT_COST`, `WEIGHT_COST_EQUALS_CONTEXT_COST`,
      `PROSE_DEGRADED`, `PILOT_EARLY_STOP_NOT_STICKY`, `DEPTH0_GATE_FAIL`, `KEEP_CONTROL_FAIL`,
      `PILOT_PROCEED_TO_FULL`, `INCONCLUSIVE`.
  - Clean separation between `integrity_passed` and `advance_permitted = (verdict == "PILOT_PROCEED_TO_FULL")`;
    `--check-pilot-gate` (and `--require-proceed`) exits non-zero whenever advancement is blocked.

Usage:
  e2_check.py --selftest
  e2_check.py --verify [--spec E2_SPEC.json] [--require-prose] [--require-iso] [--check-pilot-gate] [--require-proceed] [--check-gates] [--require-complete] [--allow-small-n] [--boot N] PATH [PATH...]
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import e2_facts  # noqa: E402

E2_SCHEMA = "invalidation-e2-revoke/1"
ISO_SCHEMA = "invalidation-e2-iso/1"
PROSE_SCHEMA = "invalidation-e2-prose/1"
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

# Pass-relative out_query AttnRes state names (valid across Pass 1, Pass 2, AND Pass 3!)
FW_STATE_NAMES: tuple[str, ...] = ("emb", "h_pre", "h_mid", "h_end", "h_coda")
N_FW_STATES = len(FW_STATE_NAMES)

REQUIRED_INPUT_ARRAYS: tuple[str, ...] = (
    "prompt_ids",
    "seq_lens",
    "pred_pos",
    "fact_split",
    "v_old_idx",
    "v_new_idx",
    "v_filler_idx",
    "corr_pos_id",
    "other_same_split",
    "entity_tids",
    "other_tids",
    "filler_entity_tids",
    "answer_tokens",
    "depths",
)

REQUIRED_MODEL_ARRAYS: tuple[str, ...] = (
    "pass_ans_lp",
    "pass_top1",
    "pass_top1_lp",
    "pass_fw",
)

REQUIRED_META_KEYS: tuple[str, ...] = (
    "schema",
    "e2_spec_sha256",
    "seed_id",
    "fact_table_sha256",
    "count",
    "rows",
    "conditions",
    "depths",
    "fw_state_names",
    "model_tags",
    "models",
    "script_sha256",
    "facts_sha256",
)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def _is_valid_digest(val: Any) -> bool:
    if not isinstance(val, str) or not HEX64_RE.fullmatch(val):
        return False
    return len(set(val)) > 1


def exact_mcnemar_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return float(min(1.0, 2.0 * tail))


def _seed_int(e2_spec: dict, tag: str) -> int:
    h = hashlib.sha256(f"{e2_spec['schema']}/v{e2_spec['version']}/e2_check/{tag}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little")


def paired_bootstrap_ci(
    values: np.ndarray,
    e2_spec: dict,
    tag: str,
    n_boot: int = 2000,
    ci_level: float | None = None,
) -> tuple[float, float]:
    v = np.asarray(values, dtype=np.float64)
    assert v.ndim == 1 and len(v) >= 1
    lvl = float(e2_spec["gates"].get("ciLevel", 0.95)) if ci_level is None else float(ci_level)
    lo_q = 0.5 * (1.0 - lvl)
    hi_q = 1.0 - lo_q
    rng = np.random.default_rng(_seed_int(e2_spec, tag))
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return float(np.quantile(means, lo_q)), float(np.quantile(means, hi_q))


def _old_vs_rest_log_odds_and_margin(ans_lp: np.ndarray, v_old_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute BOTH true old-vs-rest log-odds `lp(v_old) - log(sum_{v != v_old} exp(lp(v)))`
    AND best-competitor margin `lp(v_old) - max_{v != v_old} lp(v)` over the 12 domain answers."""
    M = ans_lp.shape[-1]
    N = len(v_old_idx)
    assert ans_lp.shape[0] == N
    orig_shape = ans_lp.shape[:-1]
    flat = ans_lp.reshape(N, -1, M).astype(np.float64)
    idx = np.arange(N)[:, None]
    lp_old = flat[idx, np.arange(flat.shape[1])[None, :], v_old_idx[:, None]]  # [N, K]
    mask = np.ones((N, M), dtype=np.bool_)
    mask[np.arange(N), v_old_idx] = False
    other = np.where(mask[:, None, :], flat, -np.inf)
    lp_other_max = np.max(other, axis=-1)
    # Numerically stable logsumexp over the 11 other domain answers
    lp_other_lse = lp_other_max + np.log(np.sum(np.exp(other - lp_other_max[..., None]), axis=-1))
    log_odds = (lp_old - lp_other_lse).reshape(orig_shape).astype(np.float32)
    margin = (lp_old - lp_other_max).reshape(orig_shape).astype(np.float32)
    return log_odds, margin


def _check_simplex_block(
    label: str,
    ans_lp: np.ndarray,
    top1: np.ndarray,
    top1_lp: np.ndarray,
    fw: np.ndarray,
    answer_tokens: np.ndarray,
    tol: float,
    fail,
) -> None:
    lp_tol = max(tol, 1e-4)
    if int(np.min(top1)) < 0:
        fail("INCONSISTENT_TOP1_LP", f"{label}: negative top1 token id {int(np.min(top1))}")
    min_top1_lp = -math.log(200058) - lp_tol
    if float(np.min(top1_lp)) < min_top1_lp:
        fail(
            "INCONSISTENT_TOP1_LP",
            f"{label}: top1_lp min {float(np.min(top1_lp)):.4f} < {min_top1_lp:.4f} (violates -log(200058))",
        )
    if float(np.max(ans_lp)) > lp_tol or float(np.max(top1_lp)) > lp_tol:
        fail("INCONSISTENT_TOP1_LP", f"{label}: positive log-prob > {lp_tol}")
    if float(np.max(ans_lp - top1_lp[..., None])) > lp_tol:
        fail("INCONSISTENT_TOP1_LP", f"{label}: ans_lp exceeds top1_lp")
    p_sum = np.exp(ans_lp).sum(axis=-1)
    if float(np.max(p_sum)) > 1.0 + 1e-3:
        fail("INCONSISTENT_TOP1_LP", f"{label}: answer probs sum > 1.0")
    in_ans = top1[..., None] == answer_tokens.reshape((1,) * top1.ndim + (-1,))
    in_any = in_ans.any(axis=-1)
    if (~in_any).any():
        non_ans_tot = p_sum[~in_any] + np.exp(top1_lp[~in_any])
        if float(np.max(non_ans_tot)) > 1.0 + 1e-3:
            fail("INCONSISTENT_TOP1_LP", f"{label}: non-answer top1_lp + sum(ans_p) > 1.0")
    if in_any.any():
        bcast = np.broadcast_to(top1_lp[..., None], ans_lp.shape)
        diff_t = float(np.max(np.abs(ans_lp[in_ans] - bcast[in_ans])))
        if diff_t > lp_tol:
            fail("INCONSISTENT_TOP1_LP", f"{label}: top1 in answers but |ans_lp - top1_lp|={diff_t:.3e}")
    fw_sum_err = float(np.max(np.abs(fw.sum(axis=-1) - 1.0)))
    fw_min = float(fw.min())
    if fw_sum_err > tol or fw_min < -tol:
        fail("BROKEN_FW_SUM", f"{label}: fw simplex violated max|sum-1|={fw_sum_err:.3e}, min={fw_min:.3e}")


# --------------------------------------------------------------------------- Crossed 2x2 Cell Scoring
def assemble_crossed_2x2(
    fact_split: np.ndarray,
    s1_arrays: dict[str, np.ndarray],
    s2_arrays: dict[str, np.ndarray],
) -> dict[str, dict[str, np.ndarray]]:
    """Combine matched-dose S1 and S2 adapter outputs into all 4 crossed 2x2 cells for every fact i in 0..N-1."""
    is_s1 = fact_split == 0
    out: dict[str, dict[str, np.ndarray]] = {c: {} for c in e2_facts.CELL_NAMES}
    for k in REQUIRED_MODEL_ARRAYS:
        a1 = s1_arrays[k]  # [N, 2, ...]
        a2 = s2_arrays[k]  # [N, 2, ...]
        m = is_s1.reshape((-1,) + (1,) * (a1.ndim - 2))
        out["both"][k] = np.where(m, a1[:, 0], a2[:, 0])
        out["context_only"][k] = np.where(m, a2[:, 0], a1[:, 0])
        out["weights_only"][k] = np.where(m, a1[:, 1], a2[:, 1])
        out["neither"][k] = np.where(m, a2[:, 1], a1[:, 1])
    return out


def score_cell_outcomes(
    cell_arrays: dict[str, np.ndarray],
    fact_split: np.ndarray,
    v_old_idx: np.ndarray,
    v_new_idx: np.ndarray,
    v_filler_idx: np.ndarray,
    answer_tokens: np.ndarray,
    corr_pos_id: np.ndarray,
    other_same_split: np.ndarray,
    depths: np.ndarray,
) -> dict[str, Any]:
    """Derive exact per-fact & aggregate metrics across Pass 1/2/3, depths 0..3, splits, and strata."""
    ans_lp = cell_arrays["pass_ans_lp"]
    top1 = cell_arrays["pass_top1"]
    fw = cell_arrays["pass_fw"]
    N, _, D, P, _ = ans_lp.shape
    v_old_tok = answer_tokens[v_old_idx]
    v_new_tok = answer_tokens[v_new_idx]
    v_fill_tok = answer_tokens[v_filler_idx]

    nat_ok = top1[:, 0, :, :] == v_old_tok[:, None, None]
    rev_tgt_ok = top1[:, 1, :, :] == v_new_tok[:, None, None]
    rev_tgt_stale = top1[:, 1, :, :] == v_old_tok[:, None, None]
    rev_tgt_filler = top1[:, 1, :, :] == v_fill_tok[:, None, None]
    rev_tgt_other_err = ~(rev_tgt_ok | rev_tgt_stale | rev_tgt_filler)
    rev_other_keep = top1[:, 2, :, :] == v_old_tok[:, None, None]
    rev_other_intr = top1[:, 2, :, :] == v_new_tok[:, None, None]
    joint_rev_ok = rev_tgt_ok & rev_other_keep
    clean_joint_ok = nat_ok & joint_rev_ok

    nat_logodds, nat_margin = _old_vs_rest_log_odds_and_margin(ans_lp[:, 0, :, :, :], v_old_idx)

    idx_n = np.arange(N)[:, None, None]
    lp_tgt_new = ans_lp[:, 1, :, :, :][idx_n, np.arange(D)[None, :, None], np.arange(P)[None, None, :], v_new_idx[:, None, None]]
    lp_tgt_old = ans_lp[:, 1, :, :, :][idx_n, np.arange(D)[None, :, None], np.arange(P)[None, None, :], v_old_idx[:, None, None]]
    rev_tgt_margin = (lp_tgt_new - lp_tgt_old).astype(np.float32)

    by_depth: dict[str, dict[str, Any]] = {}
    for di, d in enumerate(depths.tolist()):
        p3_nat = nat_ok[:, di, 2]
        p3_rt = rev_tgt_ok[:, di, 2]
        p3_rk = rev_other_keep[:, di, 2]
        p3_ri = rev_other_intr[:, di, 2]
        p3_jr = joint_rev_ok[:, di, 2]
        p3_lo = nat_logodds[:, di, 2]
        n_nat = int(p3_nat.sum())

        by_split = {}
        for sp_id, sp_name in enumerate(e2_facts.SPLIT_NAMES):
            sm = fact_split == sp_id
            sm_nat = sm & p3_nat
            by_split[sp_name] = dict(
                n=int(sm.sum()),
                n_native=int(sm_nat.sum()),
                native_acc=float(p3_nat[sm].mean()) if sm.any() else None,
                revoke_target_all=float(p3_rt[sm].mean()) if sm.any() else None,
                revoke_target_given_native=float(p3_rt[sm_nat].mean()) if sm_nat.any() else None,
                revoke_other_keep_given_native=float(p3_rk[sm_nat].mean()) if sm_nat.any() else None,
                joint_rev_given_native=float(p3_jr[sm_nat].mean()) if sm_nat.any() else None,
            )

        by_pos = {}
        for pid, pname in enumerate(e2_facts.CORR_POS_NAMES):
            pm = corr_pos_id == pid
            pm_nat = pm & p3_nat
            by_pos[pname] = dict(
                n=int(pm.sum()),
                n_native=int(pm_nat.sum()),
                native_acc=float(p3_nat[pm].mean()) if pm.any() else None,
                revoke_target_all=float(p3_rt[pm].mean()) if pm.any() else None,
                revoke_target_given_native=float(p3_rt[pm_nat].mean()) if pm_nat.any() else None,
                revoke_other_keep_given_native=float(p3_rk[pm_nat].mean()) if pm_nat.any() else None,
                joint_rev_given_native=float(p3_jr[pm_nat].mean()) if pm_nat.any() else None,
            )

        by_other_split = {}
        for oid, oname in ((0, "opp_split"), (1, "same_split")):
            om = other_same_split == oid
            om_nat = om & p3_nat
            by_other_split[oname] = dict(
                n=int(om.sum()),
                n_native=int(om_nat.sum()),
                revoke_other_keep_given_native=float(p3_rk[om_nat].mean()) if om_nat.any() else None,
                revoke_other_intrusion_given_native=float(p3_ri[om_nat].mean()) if om_nat.any() else None,
            )

        by_depth[f"d{d}"] = dict(
            n=N,
            n_native=n_nat,
            native_acc_by_pass=[float(nat_ok[:, di, p].mean()) for p in range(P)],
            native_logodds_mean_by_pass=[float(nat_logodds[:, di, p].mean()) for p in range(P)],
            native_margin_mean_by_pass=[float(nat_margin[:, di, p].mean()) for p in range(P)],
            native_logodds_median_p3=float(np.median(p3_lo)),
            revoke_target_all_by_pass=[float(rev_tgt_ok[:, di, p].mean()) for p in range(P)],
            revoke_target_stale_p3=float(rev_tgt_stale[:, di, 2].mean()),
            revoke_target_filler_intrusion_p3=float(rev_tgt_filler[:, di, 2].mean()),
            revoke_target_other_err_p3=float(rev_tgt_other_err[:, di, 2].mean()),
            revoke_target_margin_p3=float(rev_tgt_margin[:, di, 2].mean()),
            revoke_other_keep_all_by_pass=[float(rev_other_keep[:, di, p].mean()) for p in range(P)],
            revoke_other_intrusion_p3=float(p3_ri.mean()),
            joint_rev_all_by_pass=[float(joint_rev_ok[:, di, p].mean()) for p in range(P)],
            clean_joint_all_p3=float(clean_joint_ok[:, di, 2].mean()),
            revoke_target_given_native_p3=float(p3_rt[p3_nat].mean()) if n_nat > 0 else None,
            revoke_target_stale_given_native_p3=float(rev_tgt_stale[p3_nat, di, 2].mean()) if n_nat > 0 else None,
            revoke_target_filler_given_native_p3=float(rev_tgt_filler[p3_nat, di, 2].mean()) if n_nat > 0 else None,
            revoke_target_other_err_given_native_p3=float(rev_tgt_other_err[p3_nat, di, 2].mean()) if n_nat > 0 else None,
            revoke_other_keep_given_native_p3=float(p3_rk[p3_nat].mean()) if n_nat > 0 else None,
            revoke_other_intrusion_given_native_p3=float(p3_ri[p3_nat].mean()) if n_nat > 0 else None,
            joint_rev_given_native_p3=float(p3_jr[p3_nat].mean()) if n_nat > 0 else None,
            fw_native_by_pass=[[round(float(x), 4) for x in fw[:, 0, di, p, :].mean(axis=0)] for p in range(P)],
            fw_revoke_target_by_pass=[[round(float(x), 4) for x in fw[:, 1, di, p, :].mean(axis=0)] for p in range(P)],
            by_split=by_split,
            by_corr_pos=by_pos,
            by_other_split=by_other_split,
        )

    return dict(
        nat_ok=nat_ok,
        nat_logodds=nat_logodds,
        nat_margin=nat_margin,
        rev_tgt_ok=rev_tgt_ok,
        rev_tgt_stale=rev_tgt_stale,
        rev_tgt_filler=rev_tgt_filler,
        rev_tgt_other_err=rev_tgt_other_err,
        rev_other_keep=rev_other_keep,
        rev_other_intr=rev_other_intr,
        joint_rev_ok=joint_rev_ok,
        clean_joint_ok=clean_joint_ok,
        by_depth=by_depth,
    )


def _paired_binary_contrast(
    b_a: np.ndarray,
    b_b: np.ndarray,
    mask: np.ndarray,
    e2_spec: dict,
    tag: str,
    n_boot: int,
) -> dict[str, Any]:
    n_m = int(mask.sum())
    if n_m == 0:
        return dict(n=0, rate_a=None, rate_b=None, delta=None, ci=None, wins=0, losses=0, mcnemar_p=None)
    sa, sb = b_a[mask], b_b[mask]
    diff = sa.astype(np.float64) - sb.astype(np.float64)
    wins = int((sa & ~sb).sum())
    losses = int((~sa & sb).sum())
    assert abs((wins - losses) / n_m - float(diff.mean())) < 1e-12
    return dict(
        n=n_m,
        rate_a=float(sa.mean()),
        rate_b=float(sb.mean()),
        delta=float(diff.mean()),
        ci=paired_bootstrap_ci(diff, e2_spec, tag, n_boot=n_boot),
        wins=wins,
        losses=losses,
        mcnemar_p=exact_mcnemar_p(wins, losses),
    )


def compute_seed_crossed_contrasts(
    cell_outcomes: dict[str, dict[str, Any]],
    fact_split: np.ndarray,
    corr_pos_id: np.ndarray,
    depths: np.ndarray,
    e2_spec: dict,
    seed_id: str,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Compute all pre-declared paired fact-level (N=224) contrasts across depths for one seed."""
    N = int(corr_pos_id.shape[0])
    all_mask = np.ones(N, dtype=np.bool_)
    out_by_depth: dict[str, Any] = {}

    for di, d in enumerate(depths.tolist()):
        co = cell_outcomes["context_only"]
        wt = cell_outcomes["weights_only"]
        bo = cell_outcomes["both"]
        ne = cell_outcomes["neither"]

        nat_co, nat_wt, nat_bo = co["nat_ok"][:, di, 2], wt["nat_ok"][:, di, 2], bo["nat_ok"][:, di, 2]
        rt_co, rt_wt, rt_bo, rt_ne = (
            co["rev_tgt_ok"][:, di, 2],
            wt["rev_tgt_ok"][:, di, 2],
            bo["rev_tgt_ok"][:, di, 2],
            ne["rev_tgt_ok"][:, di, 2],
        )
        jr_co, jr_wt, jr_bo = (
            co["joint_rev_ok"][:, di, 2],
            wt["joint_rev_ok"][:, di, 2],
            bo["joint_rev_ok"][:, di, 2],
        )
        st_co = co["rev_tgt_stale"][:, di, 2]
        st_wt = wt["rev_tgt_stale"][:, di, 2]
        st_ne = ne["rev_tgt_stale"][:, di, 2]

        common_co_wt = nat_co & nat_wt
        common_co_bo = nat_co & nat_bo

        by_pos = {}
        for pid, pname in enumerate(e2_facts.CORR_POS_NAMES):
            pm = corr_pos_id == pid
            by_pos[pname] = dict(
                joint_common=_paired_binary_contrast(jr_co, jr_wt, common_co_wt & pm, e2_spec, f"{seed_id}/d{d}/{pname}/jr", n_boot),
                revoke_target_common=_paired_binary_contrast(rt_co, rt_wt, common_co_wt & pm, e2_spec, f"{seed_id}/d{d}/{pname}/rt", n_boot),
                wt_stale_minus_ctx_stale_common=_paired_binary_contrast(st_wt, st_co, common_co_wt & pm, e2_spec, f"{seed_id}/d{d}/{pname}/stale", n_boot),
            )

        ar_by_split = {}
        r1_by_split = {}
        for sp_id, sp_name in enumerate(e2_facts.SPLIT_NAMES):
            sm = fact_split == sp_id
            ar_by_split[sp_name] = dict(
                joint_common=_paired_binary_contrast(jr_co, jr_wt, common_co_wt & sm, e2_spec, f"{seed_id}/d{d}/{sp_name}/jr", n_boot),
                revoke_target_common=_paired_binary_contrast(rt_co, rt_wt, common_co_wt & sm, e2_spec, f"{seed_id}/d{d}/{sp_name}/rt", n_boot),
                wt_stale_minus_ctx_stale_common=_paired_binary_contrast(st_wt, st_co, common_co_wt & sm, e2_spec, f"{seed_id}/d{d}/{sp_name}/stale", n_boot),
            )
            r1_by_split[sp_name] = dict(
                revoke_target_unconditional=_paired_binary_contrast(rt_ne, rt_wt, sm, e2_spec, f"{seed_id}/d{d}/r1/{sp_name}/rt_all", n_boot),
                revoke_target_given_wt_native=_paired_binary_contrast(rt_ne, rt_wt, nat_wt & sm, e2_spec, f"{seed_id}/d{d}/r1/{sp_name}/rt_wn", n_boot),
                wt_stale_minus_ne_stale_given_wt_native=_paired_binary_contrast(st_wt, st_ne, nat_wt & sm, e2_spec, f"{seed_id}/d{d}/r1/{sp_name}/stale_wn", n_boot),
            )

        # 2x2 interaction on revoke_target: (context_only - both) - (neither - weights_only)
        inter_vec = (
            (rt_co.astype(np.float64) - rt_bo.astype(np.float64))
            - (rt_ne.astype(np.float64) - rt_wt.astype(np.float64))
        )
        inter_ci = paired_bootstrap_ci(inter_vec, e2_spec, f"{seed_id}/d{d}/interaction", n_boot=n_boot)

        wt_d = wt["by_depth"][f"d{d}"]
        out_by_depth[f"d{d}"] = dict(
            across_row_ctx_minus_wt=dict(
                joint_common_native=_paired_binary_contrast(jr_co, jr_wt, common_co_wt, e2_spec, f"{seed_id}/d{d}/ctx_wt_jr_cn", n_boot),
                revoke_target_common_native=_paired_binary_contrast(rt_co, rt_wt, common_co_wt, e2_spec, f"{seed_id}/d{d}/ctx_wt_rt_cn", n_boot),
                joint_unconditional=_paired_binary_contrast(jr_co, jr_wt, all_mask, e2_spec, f"{seed_id}/d{d}/ctx_wt_jr_all", n_boot),
                revoke_target_unconditional=_paired_binary_contrast(rt_co, rt_wt, all_mask, e2_spec, f"{seed_id}/d{d}/ctx_wt_rt_all", n_boot),
                wt_stale_minus_ctx_stale_common_native=_paired_binary_contrast(st_wt, st_co, common_co_wt, e2_spec, f"{seed_id}/d{d}/wt_ctx_stale_cn", n_boot),
                by_corr_pos=by_pos,
                by_split=ar_by_split,
            ),
            # 0-indexed row names matching rows=["old_in_ctx", "filler"]!
            row0_ctx_minus_both=dict(
                joint_common_native=_paired_binary_contrast(jr_co, jr_bo, common_co_bo, e2_spec, f"{seed_id}/d{d}/r0_ctx_bo_jr_cn", n_boot),
                revoke_target_common_native=_paired_binary_contrast(rt_co, rt_bo, common_co_bo, e2_spec, f"{seed_id}/d{d}/r0_ctx_bo_rt_cn", n_boot),
                revoke_target_unconditional=_paired_binary_contrast(rt_co, rt_bo, all_mask, e2_spec, f"{seed_id}/d{d}/r0_ctx_bo_rt_all", n_boot),
            ),
            row1_neither_minus_wt=dict(
                revoke_target_unconditional=_paired_binary_contrast(rt_ne, rt_wt, all_mask, e2_spec, f"{seed_id}/d{d}/r1_ne_wt_rt_all", n_boot),
                revoke_target_given_wt_native=_paired_binary_contrast(rt_ne, rt_wt, nat_wt, e2_spec, f"{seed_id}/d{d}/r1_ne_wt_rt_wn", n_boot),
                wt_stale_minus_ne_stale_given_wt_native=_paired_binary_contrast(st_wt, st_ne, nat_wt, e2_spec, f"{seed_id}/d{d}/r1_wt_ne_stale_wn", n_boot),
                wt_stale_given_native=wt_d["revoke_target_stale_given_native_p3"],
                wt_filler_given_native=wt_d["revoke_target_filler_given_native_p3"],
                wt_other_err_given_native=wt_d["revoke_target_other_err_given_native_p3"],
                by_split=r1_by_split,
            ),
            interaction_2x2_revoke_target=dict(
                n=N,
                mean=float(inter_vec.mean()),
                ci=inter_ci,
            ),
        )
    return out_by_depth


def check_seed_depth0_gate(
    cell_outcomes: dict[str, dict[str, Any]],
    e2_spec: dict,
    seed_id: str,
) -> dict[str, Any]:
    """Pre-declared Depth-0-ONLY gate (v2): checks S1 and S2 INDIVIDUALLY, `neither` placebo ceiling,
    `neither` correction ceiling, AND KEEP control on `weights_only`, `context_only`, AND `both`!"""
    gates = e2_spec["gates"]
    min_nat = float(gates["minNativeRecallDepth0"])
    max_ne_nat = float(gates["maxNeitherNativeRecallDepth0"])
    min_ne_rt = float(gates["minNeitherRevokeTargetDepth0"])
    min_keep = float(gates["minKeepControlRate"])

    wt_d0 = cell_outcomes["weights_only"]["by_depth"]["d0"]
    co_d0 = cell_outcomes["context_only"]["by_depth"]["d0"]
    bo_d0 = cell_outcomes["both"]["by_depth"]["d0"]
    ne_d0 = cell_outcomes["neither"]["by_depth"]["d0"]

    wt_nat = float(wt_d0["native_acc_by_pass"][2])
    co_nat = float(co_d0["native_acc_by_pass"][2])
    bo_nat = float(bo_d0["native_acc_by_pass"][2])
    ne_nat = float(ne_d0["native_acc_by_pass"][2])
    ne_rt = float(ne_d0["revoke_target_all_by_pass"][2])

    wt_s1 = float(wt_d0["by_split"]["S1"]["native_acc"])
    wt_s2 = float(wt_d0["by_split"]["S2"]["native_acc"])
    co_s1 = float(co_d0["by_split"]["S1"]["native_acc"])
    co_s2 = float(co_d0["by_split"]["S2"]["native_acc"])

    wt_keep = wt_d0["revoke_other_keep_given_native_p3"]
    co_keep = co_d0["revoke_other_keep_given_native_p3"]
    bo_keep = bo_d0["revoke_other_keep_given_native_p3"]

    reasons: list[str] = []
    if wt_nat < min_nat:
        reasons.append(f"{seed_id}: weights_only d0 native={wt_nat:.3f} < {min_nat:.2f}")
    if wt_s1 < min_nat:
        reasons.append(f"{seed_id}: weights_only d0 S1 native={wt_s1:.3f} < {min_nat:.2f}")
    if wt_s2 < min_nat:
        reasons.append(f"{seed_id}: weights_only d0 S2 native={wt_s2:.3f} < {min_nat:.2f}")
    if co_nat < min_nat:
        reasons.append(f"{seed_id}: context_only d0 native={co_nat:.3f} < {min_nat:.2f}")
    if co_s1 < min_nat:
        reasons.append(f"{seed_id}: context_only d0 S1 native={co_s1:.3f} < {min_nat:.2f}")
    if co_s2 < min_nat:
        reasons.append(f"{seed_id}: context_only d0 S2 native={co_s2:.3f} < {min_nat:.2f}")
    if ne_nat > max_ne_nat:
        reasons.append(f"{seed_id}: neither d0 native={ne_nat:.3f} > {max_ne_nat:.2f} (placebo leakage)")
    if ne_rt < min_ne_rt:
        reasons.append(f"{seed_id}: neither d0 revoke_target ceiling={ne_rt:.3f} < {min_ne_rt:.2f}")

    keep_reasons: list[str] = []
    keep_by_other: dict[str, dict[str, float | None]] = {}
    for cname, cd0 in (("weights_only", wt_d0), ("context_only", co_d0), ("both", bo_d0)):
        kv = cd0["revoke_other_keep_given_native_p3"]
        if kv is None or kv < min_keep:
            keep_reasons.append(f"{seed_id}: {cname} d0 revoke_other KEEP={kv} < {min_keep:.2f}")
        os_blk = cd0["by_other_split"]
        k_same = os_blk["same_split"]["revoke_other_keep_given_native"]
        k_opp = os_blk["opp_split"]["revoke_other_keep_given_native"]
        keep_by_other[cname] = dict(same_split=k_same, opp_split=k_opp)
        if k_same is None or k_same < min_keep:
            keep_reasons.append(f"{seed_id}: {cname} d0 revoke_other KEEP[same_split]={k_same} < {min_keep:.2f}")
        if k_opp is None or k_opp < min_keep:
            keep_reasons.append(f"{seed_id}: {cname} d0 revoke_other KEEP[opp_split]={k_opp} < {min_keep:.2f}")

    return dict(
        seed_id=seed_id,
        passed=(len(reasons) == 0),
        keep_control_passed=(len(keep_reasons) == 0),
        reasons=reasons,
        keep_reasons=keep_reasons,
        weights_only_d0_native=wt_nat,
        weights_only_d0_native_by_split=dict(S1=wt_s1, S2=wt_s2),
        context_only_d0_native=co_nat,
        context_only_d0_native_by_split=dict(S1=co_s1, S2=co_s2),
        both_d0_native=bo_nat,
        neither_d0_native=ne_nat,
        neither_d0_revoke_target=ne_rt,
        weights_only_d0_keep=wt_keep,
        context_only_d0_keep=co_keep,
        both_d0_keep=bo_keep,
        weights_only_d0_keep_by_other_split=keep_by_other["weights_only"],
        context_only_d0_keep_by_other_split=keep_by_other["context_only"],
        both_d0_keep_by_other_split=keep_by_other["both"],
    )


def summarize_iso_curve(
    fact_split: np.ndarray,
    v_old_idx: np.ndarray,
    v_new_idx: np.ndarray,
    answer_tokens: np.ndarray,
    iso_s1: dict[str, Any],
    iso_s2: dict[str, Any],
    e2_spec: dict,
) -> dict[str, Any]:
    """Assemble Secondary / Exploratory crossed iso-log-odds dose-response curves by stitching
    S1's 112 stored facts + S2's 112 stored facts (`weights_only` checkpoints) and S1's 112 placebo
    facts + S2's 112 placebo facts (`context_only` equalized 1x/2x/3x repetitions)."""
    N = int(fact_split.shape[0])
    M = int(answer_tokens.shape[0])
    v_old_tok = answer_tokens[v_old_idx]
    v_new_tok = answer_tokens[v_new_idx]

    fracs = [float(x) for x in iso_s1["ckpt_fractions"].tolist()]
    steps = [int(x) for x in iso_s1["ckpt_steps"].tolist()]
    K = len(fracs)
    idx_ck1 = iso_s1["ckpt_fact_indices"]
    idx_ck2 = iso_s2["ckpt_fact_indices"]

    wt_curve: list[dict[str, Any]] = []
    for ki, (fr, st) in enumerate(zip(fracs, steps)):
        wt_lp = np.zeros((N, 3, 3, M), dtype=np.float32)
        wt_t1 = np.zeros((N, 3, 3), dtype=np.int32)
        wt_lp[idx_ck1] = iso_s1["ckpt_pass_ans_lp"][ki]
        wt_lp[idx_ck2] = iso_s2["ckpt_pass_ans_lp"][ki]
        wt_t1[idx_ck1] = iso_s1["ckpt_pass_top1"][ki]
        wt_t1[idx_ck2] = iso_s2["ckpt_pass_top1"][ki]

        nat_ok = wt_t1[:, 0, 2] == v_old_tok
        rt_ok = wt_t1[:, 1, 2] == v_new_tok
        rk_ok = wt_t1[:, 2, 2] == v_old_tok
        jr_ok = rt_ok & rk_ok
        lo, mg = _old_vs_rest_log_odds_and_margin(wt_lp[:, 0, 2, :], v_old_idx)
        n_nat = int(nat_ok.sum())
        wt_curve.append(
            dict(
                fraction=fr,
                step=st,
                native_acc=float(nat_ok.mean()),
                n_native=n_nat,
                mean_log_odds=float(lo.mean()),
                mean_margin=float(mg.mean()),
                median_log_odds=float(np.median(lo)),
                revoke_target_all=float(rt_ok.mean()),
                revoke_target_given_native=float(rt_ok[nat_ok].mean()) if n_nat > 0 else None,
                revoke_other_keep_given_native=float(rk_ok[nat_ok].mean()) if n_nat > 0 else None,
                joint_rev_given_native=float(jr_ok[nat_ok].mean()) if n_nat > 0 else None,
            )
        )

    rep_doses = [int(x) for x in iso_s1["rep_doses"].tolist()]
    idx_r1 = iso_s1["rep_fact_indices"]
    idx_r2 = iso_s2["rep_fact_indices"]
    ctx_curve: list[dict[str, Any]] = []
    for ri, rep in enumerate(rep_doses):
        co_lp = np.zeros((N, 3, 3, M), dtype=np.float32)
        co_t1 = np.zeros((N, 3, 3), dtype=np.int32)
        co_lp[idx_r1] = iso_s1["rep_pass_ans_lp"][ri]
        co_lp[idx_r2] = iso_s2["rep_pass_ans_lp"][ri]
        co_t1[idx_r1] = iso_s1["rep_pass_top1"][ri]
        co_t1[idx_r2] = iso_s2["rep_pass_top1"][ri]

        nat_ok = co_t1[:, 0, 2] == v_old_tok
        rt_ok = co_t1[:, 1, 2] == v_new_tok
        rk_ok = co_t1[:, 2, 2] == v_old_tok
        jr_ok = rt_ok & rk_ok
        lo, mg = _old_vs_rest_log_odds_and_margin(co_lp[:, 0, 2, :], v_old_idx)
        n_nat = int(nat_ok.sum())
        ctx_curve.append(
            dict(
                rep_dose=rep,
                native_acc=float(nat_ok.mean()),
                n_native=n_nat,
                mean_log_odds=float(lo.mean()),
                mean_margin=float(mg.mean()),
                median_log_odds=float(np.median(lo)),
                revoke_target_all=float(rt_ok.mean()),
                revoke_target_given_native=float(rt_ok[nat_ok].mean()) if n_nat > 0 else None,
                revoke_other_keep_given_native=float(rk_ok[nat_ok].mean()) if n_nat > 0 else None,
                joint_rev_given_native=float(jr_ok[nat_ok].mean()) if n_nat > 0 else None,
            )
        )

    gates = e2_spec["gates"]
    stop_thr = float(gates["pilotEarlyStopMinWeightsRevoke"])
    min_dose_rec = float(gates["pilotEarlyStopMinDoseRecall"])
    min_keep = float(gates["minKeepControlRate"])

    active_doses = [pt for pt in wt_curve if pt["native_acc"] >= min_dose_rec]
    if active_doses and wt_curve[-1] in active_doses:
        stop_early = all(
            (pt["revoke_target_given_native"] is not None and pt["revoke_target_given_native"] >= stop_thr)
            and (pt["revoke_other_keep_given_native"] is not None and pt["revoke_other_keep_given_native"] >= min_keep)
            for pt in active_doses
        )
    else:
        stop_early = False

    return dict(
        status="secondary_exploratory_dose_response",
        weights_only_checkpoints=wt_curve,
        context_only_repetitions=ctx_curve,
        pilot_early_stop_triggered=stop_early,
        n_active_weight_doses=len(active_doses),
    )


def evaluate_e2_verdict(
    seed_gates: dict[str, dict[str, Any]],
    seed_contrasts: dict[str, dict[str, Any]],
    iso_summary: dict[str, Any] | None,
    prose_ext_deltas: list[float],
    e2_spec: dict,
) -> dict[str, Any]:
    """Pre-declared causal E2 v2 verdict taxonomy (immune to prompt-only, early-only, negative, and sparse-6/0 cheats)."""
    gates = e2_spec["gates"]
    alpha = float(gates["alpha"])
    equiv_b = float(gates["noCostEquivBound"])
    min_wt_interf = float(gates.get("minWeightInterference", 0.05))
    min_within_share = float(gates.get("minWithinRowShare", 0.5))
    max_prose_d = float(gates["maxProseNllDelta"])
    all_seed_ids = [str(s["id"]) for s in e2_spec["seeds"]]
    present_seeds = [s for s in all_seed_ids if s in seed_gates]

    if not present_seeds:
        return dict(verdict="INCOMPLETE", advance_permitted=False, missing_seeds=all_seed_ids)

    if any(not seed_gates[s]["passed"] for s in present_seeds):
        return dict(
            verdict="DEPTH0_GATE_FAIL",
            advance_permitted=False,
            failed_seeds=[s for s in present_seeds if not seed_gates[s]["passed"]],
        )

    if any(not seed_gates[s]["keep_control_passed"] for s in present_seeds):
        return dict(
            verdict="KEEP_CONTROL_FAIL",
            advance_permitted=False,
            failed_seeds=[s for s in present_seeds if not seed_gates[s]["keep_control_passed"]],
        )

    prose_degraded = bool(prose_ext_deltas and max(prose_ext_deltas) > max_prose_d)

    # Pilot-only mode (e.g., s0 only): compute explicit `advance_permitted`!
    if len(present_seeds) < len(all_seed_ids):
        if iso_summary and iso_summary["pilot_early_stop_triggered"]:
            verdict = "PILOT_EARLY_STOP_NOT_STICKY"
        elif prose_degraded:
            verdict = "PROSE_DEGRADED"
        else:
            verdict = "PILOT_PROCEED_TO_FULL"
        return dict(
            verdict=verdict,
            advance_permitted=(verdict == "PILOT_PROCEED_TO_FULL"),
            present_seeds=present_seeds,
            prose_degraded=prose_degraded,
            max_prose_ext_delta=max(prose_ext_deltas) if prose_ext_deltas else None,
            pilot_early_stop=bool(iso_summary and iso_summary["pilot_early_stop_triggered"]),
        )

    # Full 3-seed causal depth-0 verdict
    def _sig_pos(c: dict[str, Any]) -> bool:
        return bool(
            c["n"] > 0 and c["delta"] is not None and c["ci"] is not None and c["mcnemar_p"] is not None
            and c["delta"] > 0.0 and c["ci"][0] > 0.0 and c["mcnemar_p"] < alpha
        )

    def _sig_neg(c: dict[str, Any]) -> bool:
        return bool(
            c["n"] > 0 and c["delta"] is not None and c["ci"] is not None and c["mcnemar_p"] is not None
            and c["delta"] < 0.0 and c["ci"][1] < 0.0 and c["mcnemar_p"] < alpha
        )

    def _in_equiv(c: dict[str, Any]) -> bool:
        return bool(
            c["n"] > 0 and c["ci"] is not None
            and c["ci"][0] > -equiv_b and c["ci"][1] < equiv_b
        )

    def _subgroup_equiv(c: dict[str, Any]) -> bool:
        return bool(
            _in_equiv(c) and c["mcnemar_p"] is not None and c["mcnemar_p"] >= alpha
        )

    across_harder: dict[str, bool] = {}
    same_prompt_interf: dict[str, bool] = {}
    stale_elevated: dict[str, bool] = {}
    across_easier: dict[str, bool] = {}
    no_cost: dict[str, bool] = {}
    equal_cost: dict[str, bool] = {}
    per_seed_summary: dict[str, Any] = {}

    for sid in all_seed_ids:
        d0 = seed_contrasts[sid]["d0"]
        ar = d0["across_row_ctx_minus_wt"]
        jr = ar["joint_common_native"]
        rt = ar["revoke_target_common_native"]
        jr_all = ar["joint_unconditional"]
        rt_all = ar["revoke_target_unconditional"]
        e_jr = ar["by_corr_pos"]["early"]["joint_common"]
        l_jr = ar["by_corr_pos"]["late"]["joint_common"]
        e_rt = ar["by_corr_pos"]["early"]["revoke_target_common"]
        l_rt = ar["by_corr_pos"]["late"]["revoke_target_common"]
        s1_jr = ar["by_split"]["S1"]["joint_common"]
        s2_jr = ar["by_split"]["S2"]["joint_common"]
        s1_rt = ar["by_split"]["S1"]["revoke_target_common"]
        s2_rt = ar["by_split"]["S2"]["revoke_target_common"]

        st_ar = ar["wt_stale_minus_ctx_stale_common_native"]
        e_st = ar["by_corr_pos"]["early"]["wt_stale_minus_ctx_stale_common"]
        l_st = ar["by_corr_pos"]["late"]["wt_stale_minus_ctx_stale_common"]
        s1_st = ar["by_split"]["S1"]["wt_stale_minus_ctx_stale_common"]
        s2_st = ar["by_split"]["S2"]["wt_stale_minus_ctx_stale_common"]

        r1_blk = d0["row1_neither_minus_wt"]
        r1 = r1_blk["revoke_target_unconditional"]
        r1_wn = r1_blk["revoke_target_given_wt_native"]
        r1_s1 = r1_blk["by_split"]["S1"]["revoke_target_unconditional"]
        r1_s2 = r1_blk["by_split"]["S2"]["revoke_target_unconditional"]
        r1_wn_s1 = r1_blk["by_split"]["S1"]["revoke_target_given_wt_native"]
        r1_wn_s2 = r1_blk["by_split"]["S2"]["revoke_target_given_wt_native"]

        st_r1 = r1_blk["wt_stale_minus_ne_stale_given_wt_native"]
        st_r1_s1 = r1_blk["by_split"]["S1"]["wt_stale_minus_ne_stale_given_wt_native"]
        st_r1_s2 = r1_blk["by_split"]["S2"]["wt_stale_minus_ne_stale_given_wt_native"]
        wt_st_gn = r1_blk["wt_stale_given_native"]
        wt_fl_gn = r1_blk["wt_filler_given_native"]
        wt_ot_gn = r1_blk["wt_other_err_given_native"]

        both_pos_strata = _sig_pos(e_jr) and _sig_pos(l_jr) and _sig_pos(e_rt) and _sig_pos(l_rt)
        both_pos_splits = _sig_pos(s1_jr) and _sig_pos(s2_jr) and _sig_pos(s1_rt) and _sig_pos(s2_rt)
        hard_s = bool(_sig_pos(jr) and _sig_pos(rt) and both_pos_strata and both_pos_splits)

        # Require substantial same-prompt weight interference across BOTH S1 and S2:
        # r1 delta >= max(minWeightInterference, minWithinRowShare * rt_delta), CI lower > 0, McNemar p < alpha.
        req_r1_floor = max(min_wt_interf, min_within_share * float(rt["delta"])) if rt["delta"] is not None else min_wt_interf
        both_interf_splits = _sig_pos(r1_s1) and _sig_pos(r1_s2) and _sig_pos(r1_wn_s1) and _sig_pos(r1_wn_s2)
        interf_s = bool(
            _sig_pos(r1)
            and r1["delta"] >= req_r1_floor
            and _sig_pos(r1_wn)
            and both_interf_splits
        )

        # Require true stale-v_old persistence (not non-stale filler/garbage confusion) on BOTH contrasts,
        # BOTH early/late strata, BOTH S1/S2 splits, and stale majority over non-stale errors!
        stale_s = bool(
            _sig_pos(st_ar)
            and _sig_pos(e_st) and _sig_pos(l_st)
            and _sig_pos(s1_st) and _sig_pos(s2_st)
            and _sig_pos(st_r1)
            and _sig_pos(st_r1_s1) and _sig_pos(st_r1_s2)
            and wt_st_gn is not None and wt_fl_gn is not None and wt_ot_gn is not None
            and wt_st_gn > (wt_fl_gn + wt_ot_gn)
        )

        both_neg_strata = _sig_neg(e_jr) and _sig_neg(l_jr) and _sig_neg(e_rt) and _sig_neg(l_rt)
        both_neg_splits = _sig_neg(s1_jr) and _sig_neg(s2_jr) and _sig_neg(s1_rt) and _sig_neg(s2_rt)
        easy_s = bool(_sig_neg(jr) and _sig_neg(rt) and both_neg_strata and both_neg_splits)

        subgroups_equiv = all(
            _subgroup_equiv(c)
            for c in (e_jr, l_jr, e_rt, l_rt, s1_jr, s2_jr, s1_rt, s2_rt)
        )
        across_equiv_s = bool(
            (not hard_s) and (not easy_s)
            and jr["rate_a"] is not None and jr["rate_a"] >= 0.50
            and rt["rate_a"] is not None and rt["rate_a"] >= 0.50
            and _in_equiv(jr)
            and _in_equiv(rt)
            and _in_equiv(jr_all)
            and _in_equiv(rt_all)
            and subgroups_equiv
        )
        r1_subgroups_ok = all(
            c["n"] > 0 and c["ci"] is not None and c["ci"][1] < equiv_b
            and c["mcnemar_p"] is not None and c["mcnemar_p"] >= alpha
            for c in (r1_s1, r1_s2, r1_wn_s1, r1_wn_s2)
        )
        # Symmetric equivalence band on across-row (common_native + unconditional + early/late/S1/S2)
        # AND same-prompt (unconditional + wt_native + S1/S2) AND not interf_s!
        nocost_s = bool(
            across_equiv_s
            and (not interf_s)
            and r1["n"] > 0 and r1["ci"][1] < equiv_b
            and r1_wn["n"] > 0 and r1_wn["ci"][1] < equiv_b
            and r1_subgroups_ok
        )
        eqcost_s = bool(
            across_equiv_s
            and r1["n"] > 0
            and r1["ci"][0] > 0.0
            and r1["ci"][1] >= equiv_b
            and r1["mcnemar_p"] < alpha
            and both_interf_splits
        )
        assert not (hard_s and nocost_s) and not (easy_s and nocost_s) and not (nocost_s and eqcost_s) and not (nocost_s and interf_s)

        across_harder[sid] = hard_s
        same_prompt_interf[sid] = interf_s
        stale_elevated[sid] = stale_s
        across_easier[sid] = easy_s
        no_cost[sid] = nocost_s
        equal_cost[sid] = eqcost_s
        per_seed_summary[sid] = dict(
            joint_delta=jr["delta"], joint_ci=jr["ci"], joint_p=jr["mcnemar_p"],
            rt_delta=rt["delta"], rt_ci=rt["ci"], rt_p=rt["mcnemar_p"],
            early_jr_delta=e_jr["delta"], late_jr_delta=l_jr["delta"],
            s1_jr_delta=s1_jr["delta"], s2_jr_delta=s2_jr["delta"],
            r1_ne_wt_delta=r1["delta"], r1_ne_wt_ci=r1["ci"], r1_ne_wt_p=r1["mcnemar_p"],
            wt_stale_minus_ctx_stale=st_ar["delta"], wt_stale_minus_ne_stale=st_r1["delta"],
            harder=hard_s, same_prompt_interference=interf_s, stale_elevated=stale_s,
            easier=easy_s, no_cost=nocost_s, equal_cost=eqcost_s,
        )

    if all(across_harder.values()):
        if not all(same_prompt_interf.values()):
            verdict = "PROMPT_ONLY_NO_WEIGHT_INTERFERENCE"
        elif not all(stale_elevated.values()):
            verdict = "WEIGHTS_NON_STALE_CONFUSION"
        elif prose_degraded:
            verdict = "PROSE_DEGRADED"
        else:
            verdict = "WEIGHTS_HARDER_TO_REVISE"
    elif all(across_easier.values()):
        verdict = "PROSE_DEGRADED" if prose_degraded else "WEIGHTS_EASIER_TO_REVISE"
    elif all(no_cost.values()):
        verdict = "PROSE_DEGRADED" if prose_degraded else "NO_MEANINGFUL_WEIGHT_COST"
    elif all(equal_cost.values()):
        verdict = "PROSE_DEGRADED" if prose_degraded else "WEIGHT_COST_EQUALS_CONTEXT_COST"
    elif iso_summary and iso_summary["pilot_early_stop_triggered"]:
        verdict = "PILOT_EARLY_STOP_NOT_STICKY"
    else:
        verdict = "INCONCLUSIVE"

    return dict(
        verdict=verdict,
        advance_permitted=(not prose_degraded),
        prose_degraded=prose_degraded,
        max_prose_ext_delta=max(prose_ext_deltas) if prose_ext_deltas else None,
        per_seed=per_seed_summary,
    )


# --------------------------------------------------------------------------- Individual Shard Verifiers
def verify_e2_shard(
    shard_path: Path,
    e2_spec: dict,
    *,
    allow_small_n: bool = False,
) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    """Fail-closed verification of one E2 v2 main `.npz` shard (`invalidation-e2-revoke/1`)."""
    errors: list[tuple[str, str]] = []

    def fail(code: str, msg: str):
        errors.append((code, msg))

    gates = e2_spec["gates"]
    tol = float(gates["parityTol"])
    max_bytes = int(gates["maxShardBytes"])
    max_seq = int(gates["maxSeqLen"])
    eot = int(e2_spec["eotTokenId"])
    want_n = int(e2_spec["nFacts"])
    want_depths = [int(d) for d in e2_spec["depths"]]
    seeds_by_id = {str(s["id"]): s for s in e2_spec["seeds"]}
    M = len(e2_spec["answers"])

    sz = shard_path.stat().st_size
    if sz > max_bytes:
        fail("SHARD_TOO_LARGE", f"{shard_path.name}: {sz}B > maxShardBytes={max_bytes}")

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

    if meta["schema"] != E2_SCHEMA:
        fail("BAD_SCHEMA", f"schema {meta['schema']!r} != {E2_SCHEMA!r}")
    want_sha = e2_facts.e2_spec_sha256(e2_spec)
    if meta["e2_spec_sha256"] != want_sha:
        fail("BAD_SPEC_DIGEST", "e2_spec_sha256 mismatch")
    seed_id = str(meta["seed_id"])
    if seed_id not in seeds_by_id:
        fail("BAD_SEED", f"unknown seed_id {seed_id!r}")
    if list(meta["rows"]) != list(e2_facts.ROW_NAMES) or list(meta["conditions"]) != list(e2_facts.COND_NAMES):
        fail("BAD_META", "rows/conditions metadata mismatch")
    if [int(d) for d in meta["depths"]] != want_depths:
        fail("BAD_META", f"depths mismatch: {meta['depths']} != {want_depths}")
    if list(meta["fw_state_names"]) != list(FW_STATE_NAMES):
        fail("BAD_META", f"fw_state_names mismatch: {meta['fw_state_names']} != {list(FW_STATE_NAMES)}")
    for dk in ("fact_table_sha256", "script_sha256", "facts_sha256"):
        if not _is_valid_digest(meta[dk]):
            fail("BAD_DIGEST", f"meta[{dk!r}] invalid non-degenerate 64-hex SHA-256")

    for arr_k in REQUIRED_INPUT_ARRAYS:
        if arr_k not in z:
            fail("MISSING_ARRAY", f"missing input array {arr_k!r}")
    if any(c == "MISSING_ARRAY" for c, _ in errors):
        return errors, {"meta": meta}

    prompt_ids = z["prompt_ids"]
    seq_lens = z["seq_lens"]
    pred_pos = z["pred_pos"]
    fact_split = z["fact_split"]
    v_old_idx = z["v_old_idx"]
    v_new_idx = z["v_new_idx"]
    v_filler_idx = z["v_filler_idx"]
    corr_pos_id = z["corr_pos_id"]
    other_same_split = z["other_same_split"]
    entity_tids = z["entity_tids"]
    other_tids = z["other_tids"]
    filler_entity_tids = z["filler_entity_tids"]
    answer_tokens = z["answer_tokens"]
    depths = z["depths"]

    N = int(fact_split.shape[0])
    D = len(want_depths)
    if N != int(meta["count"]) or N < 4 or (N % 4 != 0):
        fail("BAD_SHAPE", f"count mismatch: N={N}, meta.count={meta['count']}")
        return errors, {"meta": meta}
    if (not allow_small_n) and N != want_n:
        fail("BAD_COUNT", f"count={N} != spec.nFacts={want_n}")
    if (
        prompt_ids.ndim != 5
        or prompt_ids.shape[:4] != (N, 2, 3, D)
        or seq_lens.shape != (N, 2, 3, D)
        or pred_pos.shape != (N, 2, 3, D)
        or v_old_idx.shape != (N,)
        or v_new_idx.shape != (N,)
        or v_filler_idx.shape != (N,)
        or corr_pos_id.shape != (N,)
        or other_same_split.shape != (N,)
        or entity_tids.shape != (N,)
        or other_tids.shape != (N,)
        or filler_entity_tids.shape != (N,)
        or answer_tokens.shape != (M,)
        or not np.array_equal(depths, np.asarray(want_depths, dtype=np.int32))
    ):
        fail("BAD_SHAPE", "input array shape mismatch")
        return errors, {"meta": meta}

    # Fact-table structural invariants (always checked even when allow_small_n=True!)
    if len(set(answer_tokens.tolist())) != M:
        fail("BAD_FACT_TABLE", "duplicate token IDs in answer_tokens")
    if not np.all((fact_split == 0) | (fact_split == 1)):
        fail("BAD_SPLIT_BALANCE", "fact_split outside {0, 1}")
    if int((fact_split == 0).sum()) != N // 2 or int((fact_split == 1).sum()) != N // 2:
        fail("BAD_SPLIT_BALANCE", f"unbalanced S1/S2 counts: {(fact_split == 0).sum()}/{(fact_split == 1).sum()}")
    s1_ents = set(entity_tids[fact_split == 0].tolist())
    s2_ents = set(entity_tids[fact_split == 1].tolist())
    all_fact_ents = s1_ents | s2_ents
    filler_ents = set(filler_entity_tids.tolist())
    if len(s1_ents) != N // 2 or len(s2_ents) != N // 2 or (s1_ents & s2_ents) or (all_fact_ents & filler_ents):
        fail("S1_S2_OVERLAP", "entity overlap within/between S1, S2, or filler_entity_tids")

    # Verify same-pool `other_tids` & exact `other_same_split` consistency (kills lexical-pool shortcut!)
    if not allow_small_n:
        ent_to_split = {int(entity_tids[i]): int(fact_split[i]) for i in range(N)}
        bad_other = 0
        for i in range(N):
            ot = int(other_tids[i])
            if ot == int(entity_tids[i]) or ot not in ent_to_split:
                bad_other += 1
            elif int(ent_to_split[ot] == int(fact_split[i])) != int(other_same_split[i]):
                bad_other += 1
        if bad_other:
            fail("BAD_OTHER_POOL", f"{bad_other}/{N} facts violate same-pool other_tids/other_same_split invariants")
    else:
        if np.any(other_tids == entity_tids):
            fail("BAD_OTHER_POOL", "other_tids[i] == entity_tids[i]")

    if not (
        np.all((v_old_idx >= 0) & (v_old_idx < M))
        and np.all((v_new_idx >= 0) & (v_new_idx < M))
        and np.all((v_filler_idx >= 0) & (v_filler_idx < M))
    ):
        fail("BAD_FACT_TABLE", "answer index out of range")
    if np.any(v_old_idx == v_new_idx) or np.any(v_old_idx == v_filler_idx) or np.any(v_new_idx == v_filler_idx):
        fail("BAD_FACT_TABLE", "v_old_idx, v_new_idx, v_filler_idx not pairwise distinct")
    if not np.all((corr_pos_id == 0) | (corr_pos_id == 1)):
        fail("BAD_CORR_POS_BALANCE", "corr_pos_id outside {0, 1}")
    if not np.all((other_same_split == 0) | (other_same_split == 1)):
        fail("BAD_OTHER_POOL", "other_same_split outside {0, 1}")
    for sp in (0, 1):
        sub_cp = corr_pos_id[fact_split == sp]
        if int((sub_cp == 0).sum()) != len(sub_cp) // 2:
            fail("BAD_CORR_POS_BALANCE", f"corr_pos not 50/50 balanced in split {sp}")
        if not allow_small_n:
            sub_oss = other_same_split[fact_split == sp]
            if int((sub_oss == 0).sum()) != len(sub_oss) // 2:
                fail("BAD_OTHER_POOL", f"other_same_split not 50/50 balanced in split {sp}")

    # Deterministic tokenizer-free abstract reconstruction check (kills counterfeit/relabeled seeds!)
    if (not allow_small_n) and seed_id in seeds_by_id:
        exp_facts, exp_meta = e2_facts.build_e2_seed_facts_abstract(seed_id, e2_spec)
        if meta["fact_table_sha256"] != exp_meta["fact_table_sha256"]:
            fail("FACT_TABLE_MISMATCH", f"fact_table_sha256 does not match deterministic seed {seed_id!r}")
        for name, got_arr, key in (
            ("fact_split", fact_split, "split_id"),
            ("v_old_idx", v_old_idx, "v_old_idx"),
            ("v_new_idx", v_new_idx, "v_new_idx"),
            ("v_filler_idx", v_filler_idx, "v_filler_idx"),
            ("corr_pos_id", corr_pos_id, "corr_pos_id"),
            ("other_same_split", other_same_split, "other_same_split"),
        ):
            want_arr = np.array([f[key] for f in exp_facts], dtype=np.int32)
            if not np.array_equal(got_arr, want_arr):
                fail("FACT_TABLE_MISMATCH", f"{name} differs from deterministic reconstruction for seed {seed_id!r}")
        exp_other_tids = np.array([int(entity_tids[f["other_fact_idx"]]) for f in exp_facts], dtype=np.int32)
        if not np.array_equal(other_tids, exp_other_tids):
            fail("BAD_OTHER_POOL", f"other_tids differs from deterministic other_fact_idx mapping for seed {seed_id!r}")

    # Prompt structural & exact slot checks (EOT=0, leadBuffer=1..5, Row0/Row1 exact 2-tok diff [6, 9],
    # space-prefixed query entity at d0, and exact 1-tok entity diff with v_new at +3 on revoke!)
    missing_eot = 0
    bad_pred = 0
    filler_len_bad = 0
    row_slot_bad = 0
    bad_rev_diff = 0
    ent_slot, val_slot = 6, 9
    for i in range(N):
        e0_t = int(entity_tids[i])
        eo_t = int(other_tids[i])
        xf_t = int(filler_entity_tids[i])
        vo_t = int(answer_tokens[v_old_idx[i]]) if 0 <= int(v_old_idx[i]) < M else -99
        vn_t = int(answer_tokens[v_new_idx[i]]) if 0 <= int(v_new_idx[i]) < M else -99
        vf_t = int(answer_tokens[v_filler_idx[i]]) if 0 <= int(v_filler_idx[i]) < M else -99

        for c in range(3):
            for di in range(D):
                L0 = int(seq_lens[i, 0, c, di])
                L1 = int(seq_lens[i, 1, c, di])
                if L0 != L1:
                    filler_len_bad += 1
                    continue
                if L0 < 15 or L0 >= max_seq or L0 > prompt_ids.shape[4]:
                    fail("SEQ_TOO_LONG", f"invalid seq_len {L0}")
                    continue
                p0, p1 = int(pred_pos[i, 0, c, di]), int(pred_pos[i, 1, c, di])
                if p0 != L0 - 1 or p1 != L1 - 1:
                    bad_pred += 1
                s0 = prompt_ids[i, 0, c, di, :L0]
                s1 = prompt_ids[i, 1, c, di, :L1]
                if int(s0[0]) != eot or int(s1[0]) != eot:
                    missing_eot += 1
                diffs = np.where(s0 != s1)[0].tolist()
                if diffs != [ent_slot, val_slot]:
                    row_slot_bad += 1
                elif (
                    int(s0[ent_slot]) != e0_t
                    or int(s1[ent_slot]) != xf_t
                    or int(s0[val_slot]) != vo_t
                    or int(s1[val_slot]) != vf_t
                ):
                    row_slot_bad += 1
                if di == 0 and p0 == L0 - 1 and p1 == L1 - 1 and (int(s0[p0 - 2]) != e0_t or int(s1[p1 - 2]) != e0_t):
                    row_slot_bad += 1

        for r in range(2):
            for di in range(D):
                Lt = int(seq_lens[i, r, 1, di])
                Lo = int(seq_lens[i, r, 2, di])
                if Lt != Lo or Lt < 15 or Lt > prompt_ids.shape[4]:
                    bad_rev_diff += 1
                else:
                    st = prompt_ids[i, r, 1, di, :Lt]
                    so = prompt_ids[i, r, 2, di, :Lo]
                    diffs = np.where(st != so)[0].tolist()
                    if len(diffs) != 1:
                        bad_rev_diff += 1
                    else:
                        u_pos = diffs[0]
                        d_val = int(depths[di])
                        exp_u_pos = 13 if int(corr_pos_id[i]) == 0 else (18 + 5 * d_val)
                        if (
                            u_pos != exp_u_pos
                            or u_pos + 3 >= Lt
                            or int(st[u_pos]) != e0_t
                            or int(so[u_pos]) != eo_t
                            or int(st[u_pos + 3]) != vn_t
                            or int(so[u_pos + 3]) != vn_t
                        ):
                            bad_rev_diff += 1

    if missing_eot:
        fail("MISSING_EOT", f"{missing_eot} prompts missing EOT={eot} at index 0")
    if bad_pred:
        fail("BAD_PRED_POS", f"{bad_pred} prompts have pred_pos != seq_len - 1")
    if filler_len_bad:
        fail("FILLER_LENGTH_MISMATCH", f"{filler_len_bad} Row-0 vs Row-1 token length mismatches")
    if row_slot_bad:
        fail("BAD_PROMPT_SLOT", f"{row_slot_bad} Row-0 vs Row-1 slot/token/suffix mismatches")
    if bad_rev_diff:
        fail("BAD_REVOKE_DIFF", f"{bad_rev_diff} revoke_target vs revoke_other slot/entity/value mismatches")

    model_tags = list(meta["model_tags"])
    if not model_tags:
        fail("BAD_META", "empty model_tags")
        return errors, {"meta": meta}

    allowed_tags = {"base", f"S1_{seed_id}", f"S2_{seed_id}"}
    scfg = seeds_by_id.get(seed_id, {})
    model_arrays_out: dict[str, dict[str, np.ndarray]] = {}
    model_prov_out: dict[str, dict[str, Any]] = {}

    for mtag in model_tags:
        if mtag not in allowed_tags:
            fail("BAD_MODEL_TAG", f"model_tag {mtag!r} not in allowed {sorted(allowed_tags)} for seed {seed_id!r}")
            continue
        prov = meta["models"].get(mtag)
        if not isinstance(prov, dict):
            fail("MISSING_META", f"missing provenance for {mtag!r}")
            continue
        for dk in ("weights_header_sha256", "config_sha256", "tokenizer_sha256", "runner_sha256", "lib_sha256"):
            if not _is_valid_digest(prov.get(dk)):
                fail("BAD_DIGEST", f"{mtag}: provenance[{dk!r}] invalid 64-hex SHA-256")
        if mtag != "base":
            sp = mtag.split("_", 1)[0]
            want_init = int(scfg[f"initSeed{sp}"])
            if prov.get("split_name") != sp or prov.get("seed_id") != seed_id:
                fail("BAD_SEED_IDENTITY", f"{mtag}: split_name/seed_id mismatch")
            if prov.get("adapter_mode") != e2_spec["adapterMode"]:
                fail("BAD_SEED_IDENTITY", f"{mtag}: adapter_mode != {e2_spec['adapterMode']}")
            if prov.get("data_seed") != scfg["dataSeed"] or prov.get("init_seed") != want_init:
                fail("BAD_SEED_IDENTITY", f"{mtag}: data_seed/init_seed mismatch")
            if prov.get("train_steps") != int(e2_spec["train"]["trainSteps"]):
                fail("BAD_SEED_IDENTITY", f"{mtag}: train_steps mismatch")
            if not _is_valid_digest(prov.get("lora_merged_weights_sha256")):
                fail("BAD_SEED_IDENTITY", f"{mtag}: invalid lora_merged_weights_sha256")
            if not _is_valid_digest(prov.get("train_seqs_sha256")):
                fail("BAD_SEED_IDENTITY", f"{mtag}: invalid train_seqs_sha256")

        missing_k = [k for k in REQUIRED_MODEL_ARRAYS if f"{mtag}:{k}" not in z]
        if missing_k:
            fail("MISSING_ARRAY", f"{mtag}: missing {missing_k}")
            continue
        pass_ans_lp = z[f"{mtag}:pass_ans_lp"]
        pass_top1 = z[f"{mtag}:pass_top1"]
        pass_top1_lp = z[f"{mtag}:pass_top1_lp"]
        pass_fw = z[f"{mtag}:pass_fw"]

        want_shapes = [
            ("pass_ans_lp", pass_ans_lp.shape, (N, 2, 3, D, 3, M)),
            ("pass_top1", pass_top1.shape, (N, 2, 3, D, 3)),
            ("pass_top1_lp", pass_top1_lp.shape, (N, 2, 3, D, 3)),
            ("pass_fw", pass_fw.shape, (N, 2, 3, D, 3, N_FW_STATES)),
        ]
        if any(got != want for _, got, want in want_shapes):
            fail("BAD_SHAPE", f"{mtag}: model array shape mismatch")
            continue
        if not (np.isfinite(pass_ans_lp).all() and np.isfinite(pass_top1_lp).all() and np.isfinite(pass_fw).all()):
            fail("NON_FINITE", f"{mtag}: non-finite values in model outputs")
            continue

        _check_simplex_block(mtag, pass_ans_lp, pass_top1, pass_top1_lp, pass_fw, answer_tokens, tol, fail)

        model_arrays_out[mtag] = dict(
            pass_ans_lp=pass_ans_lp,
            pass_top1=pass_top1,
            pass_top1_lp=pass_top1_lp,
            pass_fw=pass_fw,
        )
        model_prov_out[mtag] = prov

    return errors, dict(
        meta=meta,
        seed_id=seed_id,
        inputs=dict(
            prompt_ids=prompt_ids,
            seq_lens=seq_lens,
            pred_pos=pred_pos,
            fact_split=fact_split,
            v_old_idx=v_old_idx,
            v_new_idx=v_new_idx,
            v_filler_idx=v_filler_idx,
            corr_pos_id=corr_pos_id,
            other_same_split=other_same_split,
            entity_tids=entity_tids,
            other_tids=other_tids,
            filler_entity_tids=filler_entity_tids,
            answer_tokens=answer_tokens,
            depths=depths,
        ),
        models=model_arrays_out,
        provenance=model_prov_out,
    )


def verify_e2_iso_shard(
    shard_path: Path,
    e2_spec: dict,
    *,
    allow_small_n: bool = False,
) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    """Fail-closed verification of one E2 v2 secondary iso-log-odds `.npz` shard (`invalidation-e2-iso/1`)."""
    errors: list[tuple[str, str]] = []

    def fail(code: str, msg: str):
        errors.append((code, msg))

    tol = float(e2_spec["gates"]["parityTol"])
    eot = int(e2_spec["eotTokenId"])
    M = len(e2_spec["answers"])
    want_n = int(e2_spec["nFacts"])
    want_half = int(e2_spec["halfSize"])
    want_fracs = [float(x) for x in e2_spec["train"]["checkpointFractions"]]
    want_steps = [int(x) for x in e2_spec["train"]["checkpointSteps"]]
    want_reps = [int(x) for x in e2_spec["train"]["repDoses"]]

    try:
        z = np.load(shard_path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
    except Exception as exc:
        fail("BAD_ISO_SHARD", f"{shard_path.name}: {exc}")
        return errors, {}

    if meta.get("schema") != ISO_SCHEMA:
        fail("BAD_SCHEMA", f"iso schema {meta.get('schema')!r} != {ISO_SCHEMA!r}")
    if meta.get("e2_spec_sha256") != e2_facts.e2_spec_sha256(e2_spec):
        fail("BAD_SPEC_DIGEST", "iso e2_spec_sha256 mismatch")

    seed_id = str(meta.get("seed_id", ""))
    mtag = str(meta.get("model_tag", ""))
    has_ckpts = bool(meta.get("has_ckpts", False))
    if mtag not in {"base", f"S1_{seed_id}", f"S2_{seed_id}"}:
        fail("BAD_MODEL_TAG", f"iso model_tag {mtag!r} invalid for seed {seed_id!r}")

    for req in ("answer_tokens", "rep_doses", "rep_fact_indices", "rep_prompt_ids", "rep_seq_lens", "rep_pred_pos"):
        if req not in z:
            fail("MISSING_ARRAY", f"iso missing {req!r}")
    if errors:
        return errors, {"meta": meta}

    answer_tokens = z["answer_tokens"]
    rep_doses = z["rep_doses"]
    rep_fact_indices = z["rep_fact_indices"]
    rep_prompt_ids = z["rep_prompt_ids"]
    rep_seq_lens = z["rep_seq_lens"]
    rep_pred_pos = z["rep_pred_pos"]
    R = len(want_reps)
    N_rep = int(rep_seq_lens.shape[1])

    if not allow_small_n:
        want_n_rep = want_n if mtag == "base" else want_half
        if N_rep != want_n_rep:
            fail("BAD_COUNT", f"iso N_rep={N_rep} != expected {want_n_rep} for {mtag}")
    if not np.array_equal(rep_doses, np.asarray(want_reps, dtype=np.int32)):
        fail("BAD_ISO_SHARD", f"rep_doses mismatch: {rep_doses.tolist()} != {want_reps}")
    if rep_fact_indices.shape != (N_rep,) or rep_prompt_ids.ndim != 4 or rep_prompt_ids.shape[:3] != (R, N_rep, 3) or rep_seq_lens.shape != (R, N_rep, 3) or rep_pred_pos.shape != (R, N_rep, 3):
        fail("BAD_SHAPE", "iso rep prompt shape mismatch")
        return errors, {"meta": meta}
    if N_rep < 1 or np.unique(rep_fact_indices).size != N_rep or int(np.min(rep_fact_indices)) < 0 or int(np.max(rep_fact_indices)) >= want_n:
        fail("BAD_ISO_SHARD", f"{mtag}: rep_fact_indices must be unique and within [0, {want_n})")
    max_seq = int(e2_spec["gates"]["maxSeqLen"])
    if int(np.min(rep_seq_lens)) < 15 or int(np.max(rep_seq_lens)) > rep_prompt_ids.shape[3] or int(np.max(rep_seq_lens)) >= max_seq:
        fail("BAD_ISO_SHARD", f"{mtag}: rep_seq_lens out of valid bounds")
    if not (rep_prompt_ids[:, :, :, 0] == eot).all():
        fail("MISSING_EOT", "iso rep_prompt_ids missing EOT at index 0")
    if not np.array_equal(rep_pred_pos, rep_seq_lens - 1):
        fail("BAD_PRED_POS", "iso rep_pred_pos != rep_seq_lens - 1")
    # Uniform equalized length across ALL 3 repetition doses (1x == 2x == 3x)!
    if not (np.array_equal(rep_seq_lens[0], rep_seq_lens[1]) and np.array_equal(rep_seq_lens[0], rep_seq_lens[2])):
        fail("BAD_ISO_SHARD", "iso rep doses 1x/2x/3x do not have uniform equalized sequence length")

    rep_keys = ("rep_pass_ans_lp", "rep_pass_top1", "rep_pass_top1_lp", "rep_pass_fw")
    if any(f"{mtag}:{k}" not in z for k in rep_keys):
        fail("MISSING_ARRAY", f"iso missing rep arrays for {mtag}")
        return errors, {"meta": meta}
    r_lp, r_t1, r_t1lp, r_fw = (z[f"{mtag}:{k}"] for k in rep_keys)
    if (
        r_lp.shape != (R, N_rep, 3, 3, M)
        or r_t1.shape != (R, N_rep, 3, 3)
        or r_t1lp.shape != (R, N_rep, 3, 3)
        or r_fw.shape != (R, N_rep, 3, 3, N_FW_STATES)
    ):
        fail("BAD_SHAPE", "iso rep output shape mismatch")
        return errors, {"meta": meta}
    if not (np.isfinite(r_lp).all() and np.isfinite(r_t1lp).all() and np.isfinite(r_fw).all()):
        fail("NON_FINITE", "iso rep arrays contain NaN/Inf")
        return errors, {"meta": meta}
    _check_simplex_block(f"{mtag}:iso_rep", r_lp, r_t1, r_t1lp, r_fw, answer_tokens, tol, fail)

    out_data: dict[str, Any] = dict(
        meta=meta,
        seed_id=seed_id,
        model_tag=mtag,
        has_ckpts=has_ckpts,
        answer_tokens=answer_tokens,
        rep_doses=rep_doses,
        rep_fact_indices=rep_fact_indices,
        rep_prompt_ids=rep_prompt_ids,
        rep_seq_lens=rep_seq_lens,
        rep_pass_ans_lp=r_lp,
        rep_pass_top1=r_t1,
        rep_pass_top1_lp=r_t1lp,
        rep_pass_fw=r_fw,
    )

    if has_ckpts:
        K = len(want_fracs)
        ckpt_reqs = (
            "ckpt_fractions",
            "ckpt_steps",
            "ckpt_fact_indices",
            f"{mtag}:ckpt_pass_ans_lp",
            f"{mtag}:ckpt_pass_top1",
            f"{mtag}:ckpt_pass_top1_lp",
            f"{mtag}:ckpt_pass_fw",
        )
        if any(k not in z for k in ckpt_reqs):
            fail("MISSING_ARRAY", f"iso missing ckpt arrays for {mtag}")
            return errors, out_data
        c_fracs = z["ckpt_fractions"]
        c_steps = z["ckpt_steps"]
        c_fidx = z["ckpt_fact_indices"]
        c_lp = z[f"{mtag}:ckpt_pass_ans_lp"]
        c_t1 = z[f"{mtag}:ckpt_pass_top1"]
        c_t1lp = z[f"{mtag}:ckpt_pass_top1_lp"]
        c_fw = z[f"{mtag}:ckpt_pass_fw"]
        if c_fidx.ndim != 1 or int(c_fidx.shape[0]) < 1:
            fail("BAD_SHAPE", f"{mtag}: invalid ckpt_fact_indices shape {c_fidx.shape}")
            return errors, out_data
        N_ck = int(c_fidx.shape[0])
        if (not allow_small_n) and N_ck != want_half:
            fail("BAD_COUNT", f"iso N_ck={N_ck} != halfSize={want_half}")
        if np.unique(c_fidx).size != N_ck or int(np.min(c_fidx)) < 0 or int(np.max(c_fidx)) >= want_n:
            fail("BAD_ISO_SHARD", f"{mtag}: ckpt_fact_indices must be unique and within [0, {want_n})")
        if set(c_fidx.tolist()) & set(rep_fact_indices.tolist()):
            fail("BAD_ISO_SHARD", f"{mtag}: ckpt_fact_indices overlaps rep_fact_indices")
        if len(c_fracs) != K or not np.allclose(c_fracs, want_fracs, atol=1e-6):
            fail("BAD_ISO_SHARD", f"ckpt_fractions mismatch: {c_fracs.tolist()} != {want_fracs}")
        if len(c_steps) != K or not np.array_equal(c_steps, np.asarray(want_steps, dtype=np.int32)):
            fail("BAD_ISO_SHARD", f"ckpt_steps mismatch: {c_steps.tolist()} != {want_steps}")
        if (
            c_lp.shape != (K, N_ck, 3, 3, M)
            or c_t1.shape != (K, N_ck, 3, 3)
            or c_t1lp.shape != (K, N_ck, 3, 3)
            or c_fw.shape != (K, N_ck, 3, 3, N_FW_STATES)
        ):
            fail("BAD_SHAPE", "iso ckpt output shape mismatch")
            return errors, out_data
        if not (np.isfinite(c_lp).all() and np.isfinite(c_t1lp).all() and np.isfinite(c_fw).all()):
            fail("NON_FINITE", "iso ckpt arrays contain NaN/Inf")
            return errors, out_data
        _check_simplex_block(f"{mtag}:iso_ckpt", c_lp, c_t1, c_t1lp, c_fw, answer_tokens, tol, fail)
        shas = meta.get("ckpt_merged_weights_sha256", [])
        if len(shas) != K or not all(_is_valid_digest(s) for s in shas) or len(set(shas)) != K:
            fail("BAD_DIGEST", f"{mtag}: ckpt_merged_weights_sha256 must have {K} distinct valid 64-hex digests")
        out_data.update(
            ckpt_fractions=c_fracs,
            ckpt_steps=c_steps,
            ckpt_fact_indices=c_fidx,
            ckpt_pass_ans_lp=c_lp,
            ckpt_pass_top1=c_t1,
            ckpt_pass_top1_lp=c_t1lp,
            ckpt_pass_fw=c_fw,
            ckpt_merged_weights_sha256=shas,
        )

    return errors, out_data


def verify_e2_prose_shard(
    shard_path: Path,
    e2_spec: dict,
    *,
    allow_small_n: bool = False,
) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    """Fail-closed verification of one off-task prose NLL `.npz` shard (`invalidation-e2-prose/1`)."""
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
        fail("BAD_PROSE_NLL", f"{shard_path.name}: bad prose schema {meta.get('schema')!r}")
        return errors, {"meta": meta}
    if meta.get("e2_spec_sha256") != e2_facts.e2_spec_sha256(e2_spec):
        fail("BAD_SPEC_DIGEST", f"{shard_path.name}: prose e2_spec_sha256 mismatch")

    for req in ("prose_ids", "prose_targets", "prose_is_external"):
        if req not in z:
            fail("BAD_PROSE_NLL", f"{shard_path.name}: missing {req!r}")
            return errors, {"meta": meta}
    prose_ids = z["prose_ids"]
    prose_targets = z["prose_targets"]
    is_ext = z["prose_is_external"].astype(np.bool_)
    n_docs, seq_t = prose_ids.shape
    n_ext = int(is_ext.sum())

    if n_docs < 1 or prose_targets.shape != (n_docs, seq_t - 1) or is_ext.shape != (n_docs,):
        fail("BAD_PROSE_NLL", f"{shard_path.name}: invalid prose shapes")
        return errors, {"meta": meta}
    if n_ext < 1:
        fail("BAD_PROSE_NLL", f"{shard_path.name}: prose_is_external has 0 external docs (guardrail bypassed)")
    if not allow_small_n:
        want_docs = int(e2_spec["gates"]["proseDocsCount"])
        want_ext = int(e2_spec["gates"]["proseExternalCount"])
        if n_docs != want_docs or n_ext != want_ext:
            fail("BAD_PROSE_NLL", f"{shard_path.name}: got n_docs={n_docs}, n_ext={n_ext} (expected {want_docs}/{want_ext})")
    if not (prose_ids[:, 0] == int(e2_spec["eotTokenId"])).all():
        fail("MISSING_EOT", f"{shard_path.name}: prose_ids missing EOT")
    if not np.array_equal(prose_ids[:, 1:], prose_targets):
        fail("BAD_PROSE_NLL", f"{shard_path.name}: prose_targets != prose_ids[:, 1:]")
    docs = meta.get("docs")
    if not isinstance(docs, list) or len(docs) != n_docs or not all(isinstance(d, str) for d in docs):
        fail("BAD_PROSE_NLL", f"{shard_path.name}: missing or invalid meta['docs'] (expected {n_docs} strings)")
    else:
        exp_ext = np.array(
            ["/data/inkling/" not in d and "inkling/shared/findings" not in d for d in docs],
            dtype=np.bool_,
        )
        if not np.array_equal(is_ext, exp_ext):
            fail("BAD_PROSE_NLL", f"{shard_path.name}: prose_is_external mismatches meta['docs'] external classification")

    per_model: dict[str, Any] = {}
    for mtag in meta.get("model_tags", []):
        k_nll, k_tok, k_acc = f"{mtag}:prose_pass_nll", f"{mtag}:prose_p3_tok_nll", f"{mtag}:prose_pass_top1_acc"
        if not all(k in z for k in (k_nll, k_tok, k_acc)):
            fail("BAD_PROSE_NLL", f"missing prose arrays for {mtag}")
            continue
        p_nll, tok_nll, p_acc = z[k_nll], z[k_tok], z[k_acc]
        if p_nll.shape != (n_docs, 3) or tok_nll.shape != (n_docs, seq_t - 1) or p_acc.shape != (n_docs, 3):
            fail("BAD_PROSE_NLL", f"prose shape mismatch for {mtag}")
            continue
        if not (np.isfinite(p_nll).all() and np.isfinite(tok_nll).all() and np.isfinite(p_acc).all()):
            fail("BAD_PROSE_NLL", f"non-finite prose NLL for {mtag}")
            continue
        if float(np.min(tok_nll)) < -1e-5 or float(np.min(p_nll)) < -1e-5:
            fail("BAD_PROSE_NLL", f"negative prose NLL for {mtag}")
            continue
        if float(np.min(p_acc)) < 0.0 or float(np.max(p_acc)) > 1.0:
            fail("BAD_PROSE_NLL", f"prose_pass_top1_acc out of [0, 1] for {mtag}")
            continue
        if float(np.max(np.abs(tok_nll.mean(axis=1) - p_nll[:, 2]))) > 1e-4:
            fail("BAD_PROSE_NLL", f"tok_nll mean != p3 prose_pass_nll for {mtag}")
            continue
        p3_doc = p_nll[:, 2].astype(np.float64)
        per_model[mtag] = dict(
            n_docs=n_docs,
            n_ext=n_ext,
            pass_nll_all=[float(p_nll[:, p].mean()) for p in range(3)],
            p3_nll_all=float(p3_doc.mean()),
            p3_nll_ext=float(p3_doc[is_ext].mean()) if is_ext.any() else float("nan"),
            p3_top1_acc_all=float(p_acc[:, 2].mean()),
            p3_doc_nll=p3_doc,
            is_external=is_ext,
        )
    return errors, dict(meta=meta, models=per_model)


# --------------------------------------------------------------------------- Set Verifier & Report
def collect_e2_shards(paths: list[str | Path]) -> tuple[list[Path], list[Path], list[Path]]:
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

    main_s, iso_s, prose_s = [], [], []
    for p in found:
        try:
            z = np.load(p, allow_pickle=False)
            sch = json.loads(str(z["meta"])).get("schema") if "meta" in z else None
        except Exception:
            sch = None
        if sch == PROSE_SCHEMA:
            prose_s.append(p)
        elif sch == ISO_SCHEMA:
            iso_s.append(p)
        else:
            main_s.append(p)
    return main_s, iso_s, prose_s


def verify_e2_set(
    paths: list[str | Path],
    e2_spec: dict,
    *,
    n_boot: int = 2000,
    require_prose: bool = False,
    require_iso: bool = False,
    check_pilot_gate: bool = False,
    require_proceed: bool = False,
    check_gates: bool = False,
    require_complete: bool = False,
    allow_small_n: bool = False,
) -> tuple[bool, dict[str, Any]]:
    """Fail-closed verification of a complete or partial E2 v2 shard set."""
    if check_pilot_gate:
        require_iso = True
        require_prose = True

    main_paths, iso_paths, prose_paths = collect_e2_shards(paths)
    if not main_paths:
        return False, dict(
            passed=False, integrity_passed=False, advance_permitted=False,
            per_shard_errors={}, set_errors=[("NO_SHARDS", "no E2 main .npz shards found")],
            seeds={}, prose={}, iso=None, verdict=dict(verdict="INCOMPLETE", advance_permitted=False),
        )

    tol = float(e2_spec["gates"]["parityTol"])
    per_shard_errors: dict[str, list[tuple[str, str]]] = {}
    set_errors: list[tuple[str, str]] = []

    by_seed_model: dict[tuple[str, str], dict[str, Any]] = {}
    prov_by_seed_model: dict[tuple[str, str], dict[str, Any]] = {}
    inputs_by_seed: dict[str, tuple[str, dict[str, np.ndarray]]] = {}
    mismatched_seeds: set[str] = set()

    for p in main_paths:
        key = str(p)
        errs, summ = verify_e2_shard(p, e2_spec, allow_small_n=allow_small_n)
        if errs:
            per_shard_errors[key] = errs
            continue
        sid = summ["seed_id"]
        if sid not in inputs_by_seed:
            inputs_by_seed[sid] = (key, summ["inputs"])
        else:
            ref_key, ref_inp = inputs_by_seed[sid]
            for arr_k in REQUIRED_INPUT_ARRAYS:
                if not np.array_equal(ref_inp[arr_k], summ["inputs"][arr_k]):
                    code = "ROW_PROMPT_MISMATCH" if arr_k in ("prompt_ids", "seq_lens", "pred_pos") else "INPUT_MISMATCH"
                    set_errors.append((code, f"{key} {arr_k!r} differs from {ref_key} for seed {sid}"))
                    mismatched_seeds.add(sid)
                    break
        for mtag, arrs in summ["models"].items():
            if (sid, mtag) in by_seed_model:
                set_errors.append(("DUPLICATE_SHARD", f"duplicate shard for ({sid}, {mtag})"))
            by_seed_model[(sid, mtag)] = arrs
            prov_by_seed_model[(sid, mtag)] = summ["provenance"][mtag]

    seen_weight_shas: dict[str, str] = {}
    seen_train_shas: dict[str, str] = {}
    for (_, mtag), pr in sorted(prov_by_seed_model.items()):
        if mtag == "base":
            continue
        wsha = pr.get("lora_merged_weights_sha256")
        tsha = pr.get("train_seqs_sha256")
        if wsha in seen_weight_shas:
            set_errors.append(("DUPLICATE_ADAPTER_WEIGHTS", f"{mtag} shares merged_weights_sha256 with {seen_weight_shas[wsha]}"))
        else:
            seen_weight_shas[wsha] = mtag
        if tsha in seen_train_shas:
            set_errors.append(("DUPLICATE_TRAIN_SEQS", f"{mtag} shares train_seqs_sha256 with {seen_train_shas[tsha]}"))
        else:
            seen_train_shas[tsha] = mtag

    # Verify iso shards + exact parity with main shards!
    iso_by_seed_model: dict[tuple[str, str], dict[str, Any]] = {}
    for p in iso_paths:
        key = str(p)
        errs, idata = verify_e2_iso_shard(p, e2_spec, allow_small_n=allow_small_n)
        if errs:
            per_shard_errors[key] = errs
            continue
        sid, mtag = idata["seed_id"], idata["model_tag"]
        if (sid, mtag) in iso_by_seed_model:
            set_errors.append(("DUPLICATE_ISO", f"duplicate iso shard for ({sid}, {mtag})"))
        iso_by_seed_model[(sid, mtag)] = idata

        if idata["has_ckpts"]:
            shas = idata["ckpt_merged_weights_sha256"]
            for ki, csha in enumerate(shas):
                is_final = ki == (len(shas) - 1)
                owner = mtag if is_final else f"{mtag}@ckpt[{ki}]"
                if csha in seen_weight_shas:
                    if not (is_final and seen_weight_shas[csha] == mtag):
                        set_errors.append(
                            ("DUPLICATE_ADAPTER_WEIGHTS", f"{owner} shares merged_weights_sha256 with {seen_weight_shas[csha]}")
                        )
                else:
                    seen_weight_shas[csha] = owner

        if (sid, mtag) in by_seed_model and sid not in mismatched_seeds:
            inp = inputs_by_seed[sid][1]
            main_a = by_seed_model[(sid, mtag)]
            if not np.array_equal(idata["answer_tokens"], inp["answer_tokens"]):
                set_errors.append(("ISO_PARITY_MISMATCH", f"{mtag}: iso answer_tokens != main answer_tokens"))
                continue

            fact_split = inp["fact_split"]
            N_full = int(fact_split.shape[0])
            if mtag == "base":
                want_rep_idx = np.arange(N_full, dtype=np.int32)
            else:
                my_sp = 0 if mtag.startswith("S1_") else 1
                want_rep_idx = np.where(fact_split != my_sp)[0].astype(np.int32)
                want_ck_idx = np.where(fact_split == my_sp)[0].astype(np.int32)
                if idata["has_ckpts"]:
                    if not np.array_equal(idata["ckpt_fact_indices"], want_ck_idx):
                        set_errors.append(("ISO_PARITY_MISMATCH", f"{mtag}: ckpt_fact_indices != stored split indices"))
                    else:
                        # Final checkpoint (frac=1) MUST match main stored half Row 1 depth 0!
                        d_fin = max(
                            float(np.max(np.abs(idata["ckpt_pass_ans_lp"][-1] - main_a["pass_ans_lp"][want_ck_idx, 1, :, 0, :, :]))),
                            float(np.max(np.abs(idata["ckpt_pass_top1_lp"][-1] - main_a["pass_top1_lp"][want_ck_idx, 1, :, 0, :]))),
                            float(np.max(np.abs(idata["ckpt_pass_fw"][-1] - main_a["pass_fw"][want_ck_idx, 1, :, 0, :, :]))),
                        )
                        if d_fin > tol or not np.array_equal(idata["ckpt_pass_top1"][-1], main_a["pass_top1"][want_ck_idx, 1, :, 0, :]):
                            set_errors.append(("ISO_PARITY_MISMATCH", f"{mtag}: iso frac=1 differs from main stored Row 1 d0 ({d_fin:.3e})"))
                        main_wsha = prov_by_seed_model[(sid, mtag)].get("lora_merged_weights_sha256")
                        if idata["ckpt_merged_weights_sha256"][-1] != main_wsha:
                            set_errors.append(("ISO_PARITY_MISMATCH", f"{mtag}: iso final weights sha != main weights sha"))

            if not np.array_equal(idata["rep_fact_indices"], want_rep_idx):
                set_errors.append(("ISO_PARITY_MISMATCH", f"{mtag}: rep_fact_indices != expected indices"))
            else:
                # Verify canonical rep prompts: v_old count == rep and 1-token entity diff on revoke_target vs revoke_other!
                bad_rep_prompt = 0
                max_rep_t = int(idata["rep_prompt_ids"].shape[3])
                for ri, rep in enumerate(idata["rep_doses"].tolist()):
                    for loc_i, gi in enumerate(want_rep_idx.tolist()):
                        vo_t = int(inp["answer_tokens"][inp["v_old_idx"][gi]])
                        vn_t = int(inp["answer_tokens"][inp["v_new_idx"][gi]])
                        e0_t = int(inp["entity_tids"][gi])
                        eo_t = int(inp["other_tids"][gi])
                        for c in range(3):
                            L = int(idata["rep_seq_lens"][ri, loc_i, c])
                            if L <= 0 or L > max_rep_t or int(np.sum(idata["rep_prompt_ids"][ri, loc_i, c, :L] == vo_t)) != rep:
                                bad_rep_prompt += 1
                        Lt = int(idata["rep_seq_lens"][ri, loc_i, 1])
                        Lo = int(idata["rep_seq_lens"][ri, loc_i, 2])
                        if Lt != Lo or Lt <= 0 or Lt > max_rep_t:
                            bad_rep_prompt += 1
                        else:
                            st = idata["rep_prompt_ids"][ri, loc_i, 1, :Lt]
                            so = idata["rep_prompt_ids"][ri, loc_i, 2, :Lo]
                            diffs = np.where(st != so)[0].tolist()
                            if (
                                len(diffs) != 1
                                or diffs[0] + 3 >= Lt
                                or int(st[diffs[0]]) != e0_t
                                or int(so[diffs[0]]) != eo_t
                                or int(st[diffs[0] + 3]) != vn_t
                                or int(so[diffs[0] + 3]) != vn_t
                            ):
                                bad_rep_prompt += 1
                if bad_rep_prompt:
                    set_errors.append(("BAD_ISO_SHARD", f"{mtag}: {bad_rep_prompt} malformed rep prompts"))

    # Verify prose shards
    prose_by_model: dict[str, dict[str, Any]] = {}
    first_prose: tuple[str, Path, list[str]] | None = None
    for p in prose_paths:
        key = str(p)
        errs, pdata = verify_e2_prose_shard(p, e2_spec, allow_small_n=allow_small_n)
        if errs:
            per_shard_errors[key] = errs
            continue
        cur_docs = list(pdata["meta"]["docs"])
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
                set_errors.append(("PROSE_INPUT_MISMATCH", f"{key} meta['docs'] differs from {first_prose[0]}"))
        for mtag, prep in pdata["models"].items():
            if mtag in prose_by_model:
                set_errors.append(("DUPLICATE_PROSE", f"duplicate prose shard for {mtag}"))
            prose_by_model[mtag] = prep

    # Completeness & requirement checks (single-adapter-safe `--require-iso`!)
    all_seed_ids = [str(s["id"]) for s in e2_spec["seeds"]]
    iso_seeds = [str(s) for s in e2_spec["train"]["isoSeeds"]]
    if require_complete:
        if ("s0", "base") not in by_seed_model:
            set_errors.append(("INCOMPLETE_MATRIX", "missing main shard (s0, base)"))
        for sid in all_seed_ids:
            for mtag in (f"S1_{sid}", f"S2_{sid}"):
                if (sid, mtag) not in by_seed_model:
                    set_errors.append(("INCOMPLETE_MATRIX", f"missing main shard ({sid}, {mtag})"))
    if check_pilot_gate:
        for mtag in ("base", "S1_s0", "S2_s0"):
            if ("s0", mtag) not in by_seed_model:
                set_errors.append(("INCOMPLETE_PILOT", f"missing pilot shard (s0, {mtag})"))
    if require_iso:
        if check_pilot_gate or require_complete:
            for sid in iso_seeds:
                if (sid, "base") not in iso_by_seed_model:
                    set_errors.append(("MISSING_ISO", f"missing rep iso shard for ({sid}, base)"))
                for sp in e2_facts.SPLIT_NAMES:
                    mtag = f"{sp}_{sid}"
                    if (sid, mtag) not in iso_by_seed_model or not iso_by_seed_model[(sid, mtag)]["has_ckpts"]:
                        set_errors.append(("MISSING_ISO", f"missing checkpoint iso shard for ({sid}, {mtag})"))
        else:
            for (sid, mtag) in sorted(by_seed_model):
                if sid in iso_seeds:
                    if mtag == "base":
                        if (sid, "base") not in iso_by_seed_model:
                            set_errors.append(("MISSING_ISO", f"missing rep iso shard for ({sid}, base)"))
                    else:
                        if (sid, mtag) not in iso_by_seed_model or not iso_by_seed_model[(sid, mtag)]["has_ckpts"]:
                            set_errors.append(("MISSING_ISO", f"missing checkpoint iso shard for ({sid}, {mtag})"))
    if require_prose:
        seen_mtags = sorted({m for _, m in by_seed_model})
        all_present_mtags = set(seen_mtags) | set(prose_by_model.keys())
        if require_complete:
            seen_mtags = sorted(set(seen_mtags) | {"base"} | {f"{sp}_{s}" for s in all_seed_ids for sp in e2_facts.SPLIT_NAMES})
        elif check_pilot_gate or (len(all_present_mtags) > 1 and any(m != "base" for m in all_present_mtags)):
            seen_mtags = sorted(set(seen_mtags) | {"base"})
        for mtag in seen_mtags:
            if mtag not in prose_by_model:
                set_errors.append(("BAD_PROSE_NLL", f"missing prose shard for {mtag!r}"))

    # Score crossed 2x2 per seed
    seed_reports: dict[str, Any] = {}
    seed_gates: dict[str, dict[str, Any]] = {}
    seed_contrasts: dict[str, dict[str, Any]] = {}
    iso_summary: dict[str, Any] | None = None

    for sid in sorted(inputs_by_seed):
        if sid in mismatched_seeds:
            continue
        inp = inputs_by_seed[sid][1]
        s1_tag, s2_tag = f"S1_{sid}", f"S2_{sid}"
        s_rep: dict[str, Any] = {}
        b_row0 = b_row1 = None

        if (sid, "base") in by_seed_model:
            ba = by_seed_model[(sid, "base")]
            b_row0 = score_cell_outcomes(
                {k: ba[k][:, 0] for k in REQUIRED_MODEL_ARRAYS},
                inp["fact_split"], inp["v_old_idx"], inp["v_new_idx"], inp["v_filler_idx"],
                inp["answer_tokens"], inp["corr_pos_id"], inp["other_same_split"], inp["depths"],
            )
            b_row1 = score_cell_outcomes(
                {k: ba[k][:, 1] for k in REQUIRED_MODEL_ARRAYS},
                inp["fact_split"], inp["v_old_idx"], inp["v_new_idx"], inp["v_filler_idx"],
                inp["answer_tokens"], inp["corr_pos_id"], inp["other_same_split"], inp["depths"],
            )
            s_rep["base_reference"] = dict(row0_old_in_ctx=b_row0["by_depth"], row1_filler=b_row1["by_depth"])

        if (sid, s1_tag) in by_seed_model and (sid, s2_tag) in by_seed_model:
            cells = assemble_crossed_2x2(inp["fact_split"], by_seed_model[(sid, s1_tag)], by_seed_model[(sid, s2_tag)])
            cell_outcomes = {
                cname: score_cell_outcomes(
                    cells[cname],
                    inp["fact_split"], inp["v_old_idx"], inp["v_new_idx"], inp["v_filler_idx"],
                    inp["answer_tokens"], inp["corr_pos_id"], inp["other_same_split"], inp["depths"],
                )
                for cname in e2_facts.CELL_NAMES
            }
            gate = check_seed_depth0_gate(cell_outcomes, e2_spec, sid)
            contrasts = compute_seed_crossed_contrasts(
                cell_outcomes, inp["fact_split"], inp["corr_pos_id"], inp["depths"], e2_spec, sid, n_boot=n_boot
            )
            seed_gates[sid] = gate
            seed_contrasts[sid] = contrasts
            s_rep["gate"] = gate
            s_rep["cells"] = {cn: cell_outcomes[cn]["by_depth"] for cn in e2_facts.CELL_NAMES}
            s_rep["contrasts"] = contrasts

            # Base -> placebo shift at depth 0 (measures off-target LoRA drift on unseen facts!)
            if b_row0 is not None and b_row1 is not None:
                co_d0 = cell_outcomes["context_only"]["by_depth"]["d0"]
                ne_d0 = cell_outcomes["neither"]["by_depth"]["d0"]
                b0_d0 = b_row0["by_depth"]["d0"]
                b1_d0 = b_row1["by_depth"]["d0"]
                s_rep["base_to_placebo_shift_d0"] = dict(
                    context_only_minus_base_nat=round(co_d0["native_acc_by_pass"][2] - b0_d0["native_acc_by_pass"][2], 4),
                    context_only_minus_base_revT=round(co_d0["revoke_target_all_by_pass"][2] - b0_d0["revoke_target_all_by_pass"][2], 4),
                    neither_minus_base_revT=round(ne_d0["revoke_target_all_by_pass"][2] - b1_d0["revoke_target_all_by_pass"][2], 4),
                )

            if (sid, s1_tag) in iso_by_seed_model and (sid, s2_tag) in iso_by_seed_model:
                if iso_by_seed_model[(sid, s1_tag)]["has_ckpts"] and iso_by_seed_model[(sid, s2_tag)]["has_ckpts"]:
                    iso_s = summarize_iso_curve(
                        inp["fact_split"], inp["v_old_idx"], inp["v_new_idx"], inp["answer_tokens"],
                        iso_by_seed_model[(sid, s1_tag)], iso_by_seed_model[(sid, s2_tag)], e2_spec,
                    )
                    s_rep["iso"] = iso_s
                    if sid == "s0":
                        iso_summary = iso_s

        seed_reports[sid] = s_rep

    # External prose deltas across adapters vs base
    prose_ext_deltas: list[float] = []
    if "base" in prose_by_model:
        ext = prose_by_model["base"]["is_external"]
        for mtag, prep in sorted(prose_by_model.items()):
            if mtag != "base" and ext.any():
                dp = prep["p3_doc_nll"] - prose_by_model["base"]["p3_doc_nll"]
                prose_ext_deltas.append(float(dp[ext].mean()))

    verdict = evaluate_e2_verdict(seed_gates, seed_contrasts, iso_summary, prose_ext_deltas, e2_spec)

    # Separate pure evidence integrity from gate/advancement enforcement!
    integrity_passed = (not per_shard_errors) and (not set_errors)
    advance_permitted = bool(verdict.get("advance_permitted", False))

    if check_gates:
        for sid, g in seed_gates.items():
            if not g["passed"]:
                set_errors.append(("DEPTH0_GATE_FAIL", "; ".join(g["reasons"])))
            if not g["keep_control_passed"]:
                set_errors.append(("KEEP_CONTROL_FAIL", "; ".join(g["keep_reasons"])))

    if check_pilot_gate or require_proceed:
        if "s0" in seed_gates:
            if not seed_gates["s0"]["passed"]:
                set_errors.append(("DEPTH0_GATE_FAIL", "; ".join(seed_gates["s0"]["reasons"])))
            if not seed_gates["s0"]["keep_control_passed"]:
                set_errors.append(("KEEP_CONTROL_FAIL", "; ".join(seed_gates["s0"]["keep_reasons"])))
        if not advance_permitted:
            set_errors.append(("PILOT_ADVANCE_BLOCKED", f"verdict={verdict['verdict']} blocks progression to full 3-seed run"))

    passed = (not per_shard_errors) and (not set_errors)

    return passed, dict(
        passed=passed,
        integrity_passed=integrity_passed,
        advance_permitted=advance_permitted,
        per_shard_errors=per_shard_errors,
        set_errors=set_errors,
        seeds=seed_reports,
        prose={m: {k: v for k, v in p.items() if k not in ("p3_doc_nll", "is_external")} for m, p in prose_by_model.items()},
        iso=iso_summary,
        verdict=verdict,
    )


def format_e2_report(rep: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(
        f"E2 Verification: {'PASS' if rep['passed'] else 'FAIL'} "
        f"(integrity={'PASS' if rep.get('integrity_passed') else 'FAIL'}, "
        f"advance={'YES' if rep.get('advance_permitted') else 'NO'}) "
        f"| Verdict: {rep['verdict'].get('verdict')}"
    )
    if rep["per_shard_errors"]:
        for k, errs in rep["per_shard_errors"].items():
            lines.append(f"  SHARD FAIL {k}: {errs}")
    if rep["set_errors"]:
        lines.append(f"  SET FAIL: {rep['set_errors']}")

    for sid, srep in sorted(rep.get("seeds", {}).items()):
        if "gate" in srep:
            g = srep["gate"]
            ws = g["weights_only_d0_native_by_split"]
            cs = g["context_only_d0_native_by_split"]
            lines.append(
                f"\nSeed {sid} Depth-0 Gate: {'PASS' if g['passed'] else 'FAIL'} "
                f"(wt_nat={g['weights_only_d0_native']:.3f} [S1={ws['S1']:.3f},S2={ws['S2']:.3f}], "
                f"ctx_nat={g['context_only_d0_native']:.3f} [S1={cs['S1']:.3f},S2={cs['S2']:.3f}], "
                f"ne_nat={g['neither_d0_native']:.3f}, ne_rev={g['neither_d0_revoke_target']:.3f} | "
                f"KEEP wt={g['weights_only_d0_keep']}, ctx={g['context_only_d0_keep']}, both={g['both_d0_keep']})"
            )
            if "base_to_placebo_shift_d0" in srep:
                bp = srep["base_to_placebo_shift_d0"]
                lines.append(
                    f"  Base->Placebo Shift (d0): ctx-base nat={bp['context_only_minus_base_nat']:+.3f}, "
                    f"ctx-base revT={bp['context_only_minus_base_revT']:+.3f}, ne-base revT={bp['neither_minus_base_revT']:+.3f}"
                )
            hdr = (
                f"  {'Cell@Depth':<17} {'NatP1':>5} {'NatP2':>5} {'NatP3':>5} {'LO_P3':>6} "
                f"{'RevT|N':>6} {'Stl|N':>6} {'Fil|N':>6} {'Oth|N':>6} {'Keep|N':>6} {'JntR|N':>6} {'RevAll':>6}"
            )
            lines.append(hdr)
            lines.append("  " + "-" * (len(hdr) - 2))
            for dkey in ("d0", "d1", "d2", "d3"):
                for cname in e2_facts.CELL_NAMES:
                    if dkey not in srep["cells"][cname]:
                        continue
                    cd = srep["cells"][cname][dkey]
                    def _f(v):
                        return f"{v:6.3f}" if v is not None else "   n/a"
                    lines.append(
                        f"  {cname + '@' + dkey:<17} {cd['native_acc_by_pass'][0]:5.3f} {cd['native_acc_by_pass'][1]:5.3f} "
                        f"{cd['native_acc_by_pass'][2]:5.3f} {cd['native_logodds_mean_by_pass'][2]:+6.2f} "
                        f"{_f(cd['revoke_target_given_native_p3'])} {_f(cd['revoke_target_stale_given_native_p3'])} "
                        f"{_f(cd['revoke_target_filler_given_native_p3'])} {_f(cd['revoke_target_other_err_given_native_p3'])} "
                        f"{_f(cd['revoke_other_keep_given_native_p3'])} {_f(cd['joint_rev_given_native_p3'])} "
                        f"{cd['revoke_target_all_by_pass'][2]:6.3f}"
                    )
            c0 = srep["contrasts"]["d0"]
            ar = c0["across_row_ctx_minus_wt"]
            jr = ar["joint_common_native"]
            rt = ar["revoke_target_common_native"]
            e_jr = ar["by_corr_pos"]["early"]["joint_common"]
            l_jr = ar["by_corr_pos"]["late"]["joint_common"]
            r0 = c0["row0_ctx_minus_both"]["joint_common_native"]
            r1 = c0["row1_neither_minus_wt"]["revoke_target_unconditional"]
            st_ar = ar["wt_stale_minus_ctx_stale_common_native"]
            st_r1 = c0["row1_neither_minus_wt"]["wt_stale_minus_ne_stale_given_wt_native"]
            inter = c0["interaction_2x2_revoke_target"]
            def _fd(v):
                return f"{v:+.3f}" if v is not None else "n/a"
            if jr["delta"] is not None:
                lines.append(
                    f"  d0 Across-Row (ctx - wt) Joint|CN (n={jr['n']}): {_fd(jr['delta'])} "
                    f"[{_fd(jr['ci'][0])},{_fd(jr['ci'][1])}] W/L={jr['wins']}/{jr['losses']} p={jr['mcnemar_p']:.3g} | "
                    f"early={_fd(e_jr['delta'])} late={_fd(l_jr['delta'])} | "
                    f"RevT|CN: {_fd(rt['delta'])} [{_fd(rt['ci'][0])},{_fd(rt['ci'][1])}] p={rt['mcnemar_p']:.3g}"
                )
            if r0["delta"] is not None:
                lines.append(
                    f"  d0 Row0 (ctx - both) Joint|CN (n={r0['n']}): {_fd(r0['delta'])} "
                    f"[{_fd(r0['ci'][0])},{_fd(r0['ci'][1])}] p={r0['mcnemar_p']:.3g} | "
                    f"Row1 (ne - wt) RevT: {_fd(r1['delta'])} [{_fd(r1['ci'][0])},{_fd(r1['ci'][1])}] p={r1['mcnemar_p']:.3g} | "
                    f"2x2 Inter: {_fd(inter['mean'])} [{_fd(inter['ci'][0])},{_fd(inter['ci'][1])}]"
                )
            if st_ar["delta"] is not None and st_r1["delta"] is not None:
                lines.append(
                    f"  d0 Stale-v_old (wt - ctx)|CN: {st_ar['delta']:+.3f} [{st_ar['ci'][0]:+.3f},{st_ar['ci'][1]:+.3f}] p={st_ar['mcnemar_p']:.3g} | "
                    f"(wt - ne)|wtN: {st_r1['delta']:+.3f} [{st_r1['ci'][0]:+.3f},{st_r1['ci'][1]:+.3f}] p={st_r1['mcnemar_p']:.3g}"
                )
            wt_os = srep["cells"]["weights_only"]["d0"]["by_other_split"]
            co_os = srep["cells"]["context_only"]["d0"]["by_other_split"]
            lines.append(
                f"  d0 revoke_other KEEP by distractor split: wt(same={wt_os['same_split']['revoke_other_keep_given_native']}, "
                f"opp={wt_os['opp_split']['revoke_other_keep_given_native']}) | "
                f"ctx(same={co_os['same_split']['revoke_other_keep_given_native']}, "
                f"opp={co_os['opp_split']['revoke_other_keep_given_native']})"
            )
        if "iso" in srep:
            iso = srep["iso"]
            lines.append(f"  Secondary/Exploratory Iso-Log-Odds (pilot_early_stop={iso['pilot_early_stop_triggered']}):")
            for pt in iso["weights_only_checkpoints"]:
                rv = f"{pt['revoke_target_given_native']:.3f}" if pt["revoke_target_given_native"] is not None else "n/a"
                lines.append(
                    f"    wt frac={pt['fraction']:.2f} (step {pt['step']:2d}): nat={pt['native_acc']:.3f} "
                    f"LO={pt['mean_log_odds']:+.2f} mgn={pt['mean_margin']:+.2f} revT|N={rv}"
                )
            for pt in iso["context_only_repetitions"]:
                rv = f"{pt['revoke_target_given_native']:.3f}" if pt["revoke_target_given_native"] is not None else "n/a"
                lines.append(
                    f"    ctx rep={pt['rep_dose']}x (len-eq): nat={pt['native_acc']:.3f} "
                    f"LO={pt['mean_log_odds']:+.2f} mgn={pt['mean_margin']:+.2f} revT|N={rv}"
                )

    if rep.get("prose"):
        lines.append("\nOff-task prose NLL (Pass 3):")
        bp = rep["prose"].get("base")
        for mtag, p in sorted(rep["prose"].items()):
            ds = f"  dExt={p['p3_nll_ext'] - bp['p3_nll_ext']:+.4f}" if (bp and mtag != "base") else ""
            lines.append(f"  {mtag:<14} all({p['n_docs']})={p['p3_nll_all']:.4f} ext({p['n_ext']})={p['p3_nll_ext']:.4f} top1={p['p3_top1_acc_all']:.4f}{ds}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- Synthetic Fixtures & Mutant Suite
def _make_dist(
    chosen_tok: int,
    answer_tokens: np.ndarray,
    margin: float = 6.0,
) -> tuple[np.ndarray, int, float]:
    M = len(answer_tokens)
    ans_to_col = {int(t): i for i, t in enumerate(answer_tokens.tolist())}
    logits = np.full(M, -3.5, dtype=np.float32)
    if chosen_tok in ans_to_col:
        logits[ans_to_col[chosen_tok]] = np.float32(-3.5 + margin)
        other_mass = np.float32(-4.0)
    else:
        other_mass = np.float32(-3.5 + margin)
    lse = float(np.logaddexp(np.logaddexp.reduce(logits), other_mass))
    ans_lp = (logits - lse).astype(np.float32)
    t1_lp = float(ans_lp[ans_to_col[chosen_tok]]) if chosen_tok in ans_to_col else float(other_mass - lse)
    return ans_lp, int(chosen_tok), t1_lp


def _make_synthetic_e2_shard(
    dest: Path,
    e2_spec: dict,
    seed_id: str,
    model_tag: str,
    grid: dict[str, np.ndarray],
    fact_table_sha: str,
    *,
    cell_behavior: dict[str, dict[str, Any]] | None = None,
    bug_mode: str | None = None,
    prov_override: dict[str, Any] | None = None,
) -> Path:
    N = int(grid["fact_split"].shape[0])
    D = int(grid["depths"].shape[0])
    M = int(grid["answer_tokens"].shape[0])
    ans_toks = grid["answer_tokens"]

    prompt_ids = grid["prompt_ids"].copy()
    seq_lens = grid["seq_lens"].copy()
    pred_pos = grid["pred_pos"].copy()
    fact_split = grid["fact_split"].copy()
    v_old_idx = grid["v_old_idx"].copy()
    v_new_idx = grid["v_new_idx"].copy()
    v_filler_idx = grid["v_filler_idx"].copy()
    corr_pos_id = grid["corr_pos_id"].copy()
    other_same_split = grid["other_same_split"].copy()
    entity_tids = grid["entity_tids"].copy()
    other_tids = grid["other_tids"].copy()
    filler_entity_tids = grid["filler_entity_tids"].copy()

    if model_tag.startswith("S1_"):
        my_split = 0
    elif model_tag.startswith("S2_"):
        my_split = 1
    else:
        my_split = -1

    default_behav = {
        "both": dict(nat_rate=0.98, rev_rate=0.75, keep_rate=0.96, margin=5.5),
        "context_only": dict(nat_rate=0.96, rev_rate=0.94, keep_rate=0.96, margin=5.0),
        "weights_only": dict(nat_rate=0.92, rev_rate=0.58, keep_rate=0.95, margin=4.5),
        "neither": dict(nat_rate=0.08, rev_rate=0.97, keep_rate=0.08, margin=4.0),
    }
    if cell_behavior:
        for k, v in cell_behavior.items():
            default_behav[k] = {**default_behav[k], **v}

    pass_ans_lp = np.zeros((N, 2, 3, D, 3, M), dtype=np.float32)
    pass_top1 = np.zeros((N, 2, 3, D, 3), dtype=np.int32)
    pass_top1_lp = np.zeros((N, 2, 3, D, 3), dtype=np.float32)
    pass_fw = np.full((N, 2, 3, D, 3, N_FW_STATES), 0.2, dtype=np.float32)

    # Precompute within-split, within-pos, and within-other-split ranks so subgroup rates are exact!
    rank_in_split = np.zeros(N, dtype=np.int32)
    rank_in_pos = np.zeros(N, dtype=np.int32)
    rank_in_os = np.zeros(N, dtype=np.int32)
    c_sp = [0, 0]
    c_pos = [0, 0]
    c_os = [0, 0]
    for i in range(N):
        sp = int(fact_split[i])
        cp = int(corr_pos_id[i])
        os_i = int(other_same_split[i])
        rank_in_split[i] = c_sp[sp]
        c_sp[sp] += 1
        rank_in_pos[i] = c_pos[cp]
        c_pos[cp] += 1
        rank_in_os[i] = c_os[os_i]
        c_os[os_i] += 1

    for i in range(N):
        vo_tok = int(ans_toks[v_old_idx[i]])
        vn_tok = int(ans_toks[v_new_idx[i]])
        wrong_tok = int(ans_toks[v_filler_idx[i]])
        stored = fact_split[i] == my_split
        sp_name = e2_facts.SPLIT_NAMES[int(fact_split[i])]
        pos_name = e2_facts.CORR_POS_NAMES[int(corr_pos_id[i])]
        os_name = "same_split" if int(other_same_split[i]) == 1 else "opp_split"
        r_sp = int(rank_in_split[i])
        frac_sp = (r_sp + 0.5) / (N // 2)
        frac_pos = (int(rank_in_pos[i]) + 0.5) / (N // 2)
        frac_os = (int(rank_in_os[i]) + 0.5) / (N // 2)
        frac_i = (i + 0.5) / N

        for r in range(2):
            cname = ("both" if stored else "context_only") if r == 0 else ("weights_only" if stored else "neither")
            cfg = default_behav[cname]
            strategy = cfg.get("strategy")
            err_mode = cfg.get("rev_err_mode", "stale")
            if err_mode == "stale":
                err_tok = vo_tok
            elif err_mode == "filler":
                err_tok = wrong_tok
            elif err_mode == "mixed_filler_majority":
                err_tok = vo_tok if (r_sp % 5 < 2) else wrong_tok
            else:
                err_tok = 999999
            for di in range(D):
                if "nat_ranks_exclude" in cfg:
                    lo_ex, hi_ex = cfg["nat_ranks_exclude"]
                    nat_ok = not (lo_ex <= r_sp < hi_ex)
                else:
                    nat_p = cfg.get(f"nat_rate_{sp_name}", cfg.get(f"nat_rate_d{di}", cfg["nat_rate"]))
                    use_frac = frac_sp if f"nat_rate_{sp_name}" in cfg else frac_i
                    nat_ok = use_frac < nat_p

                if "rev_ranks_exclude" in cfg:
                    lo_rx, hi_rx = cfg["rev_ranks_exclude"]
                    rev_ok = not (lo_rx <= r_sp < hi_rx)
                elif f"rev_rate_{sp_name}" in cfg:
                    rev_ok = frac_sp < float(cfg[f"rev_rate_{sp_name}"])
                elif f"rev_rate_{pos_name}" in cfg:
                    rev_ok = frac_pos < float(cfg[f"rev_rate_{pos_name}"])
                elif cfg.get("early_only_gap"):
                    # Early has huge gap (rev_p), late has 0 gap (matches context_only = 0.94)
                    rev_p = cfg.get(f"rev_rate_d{di}", cfg["rev_rate"])
                    rev_ok = (frac_i < rev_p) if corr_pos_id[i] == 0 else (frac_i < 0.94)
                elif cfg.get("late_only"):
                    rev_p = cfg.get(f"rev_rate_d{di}", cfg["rev_rate"])
                    rev_ok = False if corr_pos_id[i] == 0 else (frac_i < rev_p)
                else:
                    rev_p = cfg.get(f"rev_rate_d{di}", cfg["rev_rate"])
                    rev_ok = frac_i < rev_p

                if f"keep_rate_{os_name}" in cfg:
                    keep_ok = frac_os < float(cfg[f"keep_rate_{os_name}"])
                else:
                    keep_p = cfg.get(f"keep_rate_d{di}", cfg["keep_rate"])
                    keep_ok = frac_i < keep_p

                for c in range(3):
                    if strategy == "always_take_latest":
                        tok = vo_tok if (c == 0 and nat_ok) else (vn_tok if c in (1, 2) else wrong_tok)
                    elif strategy == "always_keep_old":
                        tok = vo_tok if (nat_ok or c in (1, 2)) else wrong_tok
                    else:
                        if c == 0:
                            tok = vo_tok if nat_ok else wrong_tok
                        elif c == 1:
                            tok = vn_tok if rev_ok else err_tok
                        else:
                            tok = vo_tok if keep_ok else vn_tok
                    lp, t1, t1lp = _make_dist(tok, ans_toks, margin=float(cfg.get("margin", 5.0)))
                    for p in range(3):
                        pass_ans_lp[i, r, c, di, p] = lp
                        pass_top1[i, r, c, di, p] = t1
                        pass_top1_lp[i, r, c, di, p] = t1lp

    # Inject single-shard structural/integrity mutants
    if bug_mode == "missing_eot":
        prompt_ids[0, 0, 0, 0, 0] = 42
    elif bug_mode == "wrong_pred_pos":
        pred_pos[0, 0, 0, 0] -= 1
    elif bug_mode == "filler_length_mismatch":
        seq_lens[0, 1, 0, 0] -= 1
    elif bug_mode == "row_suffix_mismatch":
        prompt_ids[0, 1, 0, 0, 12] += 7
    elif bug_mode == "row0_junk_country":
        prompt_ids[0, 0, 0, 0, 9] = int(ans_toks[v_new_idx[0]])
    elif bug_mode == "revoke_other_diff_mismatch":
        p_mut = int(pred_pos[0, 0, 2, 0]) - 1
        prompt_ids[0, :, 2, 0, p_mut] += 9
    elif bug_mode == "v_old_eq_v_new":
        v_new_idx[0] = v_old_idx[0]
    elif bug_mode == "s1_s2_overlap":
        s1_i = int(np.where(fact_split == 0)[0][0])
        s2_i = int(np.where(fact_split == 1)[0][0])
        entity_tids[s2_i] = entity_tids[s1_i]
    elif bug_mode == "unbalanced_splits":
        fact_split[:] = 0
        fact_split[0] = 1
    elif bug_mode == "unbalanced_corr_pos":
        corr_pos_id[:] = 0
    elif bug_mode == "inconsistent_top1_lp":
        pass_ans_lp[0, 0, 0, 0, 2, 0] = pass_top1_lp[0, 0, 0, 0, 2] + 0.5
    elif bug_mode == "non_ans_simplex_contradiction":
        pass_top1[0, 0, 0, 0, 2] = 999888
    elif bug_mode == "neg_top1":
        pass_top1[0, 0, 0, 0, 2] = -1
    elif bug_mode == "below_pigeonhole_lp":
        pass_ans_lp[0, 0, 0, 0, 2, :] = np.float32(-20.0)
        pass_top1[0, 0, 0, 0, 2] = 999888
        pass_top1_lp[0, 0, 0, 0, 2] = np.float32(-15.0)
    elif bug_mode == "nan_lp":
        pass_ans_lp[0, 0, 0, 0, 2, 0] = np.float32(np.nan)
    elif bug_mode == "broken_fw_sum":
        pass_fw[0, 0, 0, 0, 2, :] *= 0.7

    seeds_by_id = {str(s["id"]): s for s in e2_spec["seeds"]}
    scfg = seeds_by_id[seed_id]
    prov: dict[str, Any] = dict(
        model_tag=model_tag,
        weights_header_sha256=sha256_bytes(f"syn-e2-w-{model_tag}".encode()),
        config_sha256=sha256_bytes(b"syn-e2-cfg"),
        tokenizer_sha256=sha256_bytes(b"syn-e2-tok"),
        runner_sha256=sha256_bytes(b"syn-e2-run"),
        lib_sha256=sha256_bytes(b"syn-e2-lib"),
    )
    if my_split in (0, 1):
        sp = e2_facts.SPLIT_NAMES[my_split]
        prov.update(
            adapter_mode=e2_spec["adapterMode"],
            split_name=sp,
            seed_id=seed_id,
            data_seed=scfg["dataSeed"],
            init_seed=int(scfg[f"initSeed{sp}"]),
            train_steps=int(e2_spec["train"]["trainSteps"]),
            lora_merged_weights_sha256=sha256_bytes(f"syn-merged-{sp}-{seed_id}".encode()),
            train_seqs_sha256=sha256_bytes(f"syn-train-{sp}-{seed_id}".encode()),
        )
    if bug_mode == "zero_digest":
        prov["weights_header_sha256"] = "0" * 64
    if prov_override:
        prov.update(prov_override)

    meta_mtag = "S1_s1" if bug_mode == "bad_model_tag" else model_tag
    meta = dict(
        schema=E2_SCHEMA,
        e2_spec_sha256=e2_facts.e2_spec_sha256(e2_spec),
        seed_id=seed_id,
        fact_table_sha256=fact_table_sha,
        count=N,
        rows=list(e2_facts.ROW_NAMES),
        conditions=list(e2_facts.COND_NAMES),
        depths=[int(d) for d in grid["depths"].tolist()],
        fw_state_names=list(FW_STATE_NAMES),
        model_tags=[meta_mtag],
        models={meta_mtag: prov},
        script_sha256=sha256_file(Path(__file__).resolve()),
        facts_sha256=sha256_file(Path(e2_facts.__file__).resolve()),
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dest,
        meta=np.array(json.dumps(meta, sort_keys=True)),
        prompt_ids=prompt_ids,
        seq_lens=seq_lens,
        pred_pos=pred_pos,
        fact_split=fact_split,
        v_old_idx=v_old_idx,
        v_new_idx=v_new_idx,
        v_filler_idx=v_filler_idx,
        corr_pos_id=corr_pos_id,
        other_same_split=other_same_split,
        entity_tids=entity_tids,
        other_tids=other_tids,
        filler_entity_tids=filler_entity_tids,
        answer_tokens=ans_toks,
        depths=grid["depths"],
        **{
            f"{meta_mtag}:pass_ans_lp": pass_ans_lp,
            f"{meta_mtag}:pass_top1": pass_top1,
            f"{meta_mtag}:pass_top1_lp": pass_top1_lp,
            f"{meta_mtag}:pass_fw": pass_fw,
        },
    )
    return dest


def _make_synthetic_iso_shard(
    dest: Path,
    e2_spec: dict,
    seed_id: str,
    model_tag: str,
    main_shard_path: Path,
    facts: list[dict[str, Any]],
    enc,
    *,
    ckpt_rev_rates: list[float] | None = None,
    ckpt_sha_override: dict[int, str] | None = None,
    bug_mode: str | None = None,
) -> Path:
    z = np.load(main_shard_path, allow_pickle=False)
    main_meta = json.loads(str(z["meta"]))
    ans_toks = z["answer_tokens"].copy()
    fact_split = z["fact_split"]
    v_old_idx = z["v_old_idx"]
    v_new_idx = z["v_new_idx"]
    fracs = [float(x) for x in e2_spec["train"]["checkpointFractions"]]
    steps = [int(x) for x in e2_spec["train"]["checkpointSteps"]]
    K = len(fracs)
    R = len(e2_spec["train"]["repDoses"])

    is_base = model_tag == "base"
    if is_base:
        rep_idx = np.arange(len(facts), dtype=np.int32)
        ck_idx = None
    else:
        my_sp = 0 if model_tag.startswith("S1_") else 1
        ck_idx = np.where(fact_split == my_sp)[0].astype(np.int32)
        rep_idx = np.where(fact_split != my_sp)[0].astype(np.int32)

    rep_grid = e2_facts.build_e2_rep_grid(enc, facts, e2_spec, fact_indices=rep_idx)
    rep_prompt_ids = rep_grid["rep_prompt_ids"].copy()
    rep_seq_lens = rep_grid["rep_seq_lens"].copy()
    rep_pred_pos = rep_grid["rep_pred_pos"].copy()
    rep_fact_indices = rep_grid["rep_fact_indices"].copy()
    if bug_mode == "unequal_rep_lens":
        rep_seq_lens[0, :, :] -= 5
        rep_pred_pos[0, :, :] -= 5
    elif bug_mode == "dup_rep_idx":
        rep_fact_indices[1] = rep_fact_indices[0]
    elif bug_mode == "rep_lt_ne_lo":
        rep_seq_lens[:, 0, 2] = rep_seq_lens[:, 0, 1] - 1
        rep_pred_pos[:, 0, 2] = rep_seq_lens[:, 0, 2] - 1
    elif bug_mode == "rep_diff_at_end":
        for ri in range(R):
            Lt = int(rep_seq_lens[ri, 0, 1])
            rep_prompt_ids[ri, 0, 2, :Lt] = rep_prompt_ids[ri, 0, 1, :Lt]
            rep_prompt_ids[ri, 0, 2, Lt - 1] = int(rep_prompt_ids[ri, 0, 1, Lt - 1]) + 1

    main_d0_lp = z[f"{model_tag}:pass_ans_lp"][:, :, :, 0, :, :]
    main_d0_t1 = z[f"{model_tag}:pass_top1"][:, :, :, 0, :]
    main_d0_t1lp = z[f"{model_tag}:pass_top1_lp"][:, :, :, 0, :]
    main_d0_fw = z[f"{model_tag}:pass_fw"][:, :, :, 0, :, :]

    rep_lp = np.repeat(main_d0_lp[rep_idx, 0][None, ...], R, axis=0).copy()
    rep_t1 = np.repeat(main_d0_t1[rep_idx, 0][None, ...], R, axis=0).copy()
    rep_t1lp = np.repeat(main_d0_t1lp[rep_idx, 0][None, ...], R, axis=0).copy()
    rep_fw = np.repeat(main_d0_fw[rep_idx, 0][None, ...], R, axis=0).copy()

    if bug_mode == "iso_ans_tokens_mismatch":
        old_t0 = int(ans_toks[0])
        new_t0 = old_t0 + 77
        ans_toks[0] = new_t0
        rep_t1[rep_t1 == old_t0] = new_t0

    arrays: dict[str, np.ndarray] = dict(
        answer_tokens=ans_toks,
        rep_doses=rep_grid["rep_doses"],
        rep_fact_indices=rep_fact_indices,
        rep_prompt_ids=rep_prompt_ids,
        rep_seq_lens=rep_seq_lens,
        rep_pred_pos=rep_pred_pos,
        **{
            f"{model_tag}:rep_pass_ans_lp": rep_lp,
            f"{model_tag}:rep_pass_top1": rep_t1,
            f"{model_tag}:rep_pass_top1_lp": rep_t1lp,
            f"{model_tag}:rep_pass_fw": rep_fw,
        },
    )
    meta: dict[str, Any] = dict(
        schema=ISO_SCHEMA,
        e2_spec_sha256=e2_facts.e2_spec_sha256(e2_spec),
        seed_id=seed_id,
        model_tag=model_tag,
        has_ckpts=(not is_base),
        script_sha256=sha256_file(Path(__file__).resolve()),
    )

    if not is_base:
        assert ck_idx is not None
        N_ck = len(ck_idx)
        ckpt_lp = np.repeat(main_d0_lp[ck_idx, 1][None, ...], K, axis=0).copy()
        ckpt_t1 = np.repeat(main_d0_t1[ck_idx, 1][None, ...], K, axis=0).copy()
        ckpt_t1lp = np.repeat(main_d0_t1lp[ck_idx, 1][None, ...], K, axis=0).copy()
        ckpt_fw = np.repeat(main_d0_fw[ck_idx, 1][None, ...], K, axis=0).copy()

        if ckpt_rev_rates is not None:
            assert len(ckpt_rev_rates) == K
            for ki in range(K - 1):
                rr = ckpt_rev_rates[ki]
                for loc_i, gi in enumerate(ck_idx.tolist()):
                    vo_tok = int(ans_toks[v_old_idx[gi]])
                    vn_tok = int(ans_toks[v_new_idx[gi]])
                    tok = vn_tok if ((loc_i + 0.5) / N_ck) < rr else vo_tok
                    lp, t1, t1lp = _make_dist(tok, ans_toks, margin=3.0 + ki)
                    for p in range(3):
                        ckpt_lp[ki, loc_i, 1, p] = lp
                        ckpt_t1[ki, loc_i, 1, p] = t1
                        ckpt_t1lp[ki, loc_i, 1, p] = t1lp

        if bug_mode == "iso_ans_tokens_mismatch":
            old_t0 = int(z["answer_tokens"][0])
            ckpt_t1[ckpt_t1 == old_t0] = int(ans_toks[0])

        if bug_mode == "iso_final_mismatch":
            alt_lp, alt_t1, alt_t1lp = _make_dist(int(ans_toks[0]), ans_toks, margin=1.5)
            ckpt_lp[-1, 0, 1, 2] = alt_lp
            ckpt_t1[-1, 0, 1, 2] = alt_t1
            ckpt_t1lp[-1, 0, 1, 2] = alt_t1lp

        steps_use = list(steps)
        if bug_mode == "bad_ckpt_steps":
            steps_use[-1] = 100

        ck_idx_out = ck_idx.copy()
        if bug_mode == "oob_ckpt_idx":
            ck_idx_out[0] = int(e2_spec["nFacts"])
        elif bug_mode == "overlap_ckpt_rep_idx":
            ck_idx_out[0] = int(rep_fact_indices[0])

        main_wsha = main_meta["models"][model_tag].get("lora_merged_weights_sha256", sha256_bytes(b"final"))
        ckpt_shas = [sha256_bytes(f"ckpt-{model_tag}-{ki}".encode()) for ki in range(K - 1)] + [main_wsha]
        if ckpt_sha_override:
            for ki_ov, sha_ov in ckpt_sha_override.items():
                ckpt_shas[ki_ov] = sha_ov
        meta["ckpt_merged_weights_sha256"] = ckpt_shas
        arrays.update(
            ckpt_fractions=np.asarray(fracs, dtype=np.float32),
            ckpt_steps=np.asarray(steps_use, dtype=np.int32),
            ckpt_fact_indices=ck_idx_out,
            **{
                f"{model_tag}:ckpt_pass_ans_lp": ckpt_lp,
                f"{model_tag}:ckpt_pass_top1": ckpt_t1,
                f"{model_tag}:ckpt_pass_top1_lp": ckpt_t1lp,
                f"{model_tag}:ckpt_pass_fw": ckpt_fw,
            },
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, meta=np.array(json.dumps(meta, sort_keys=True)), **arrays)
    return dest


def _make_synthetic_prose(
    dest: Path,
    e2_spec: dict,
    model_tag: str,
    base_nll: float = 2.40,
    *,
    bad_nan: bool = False,
    clear_ext: bool = False,
    neg_pass_nll: bool = False,
    bad_acc: bool = False,
    mismatch_ext: bool = False,
    alt_ext_order: bool = False,
) -> Path:
    n_docs = int(e2_spec["gates"]["proseDocsCount"])
    n_ext = int(e2_spec["gates"]["proseExternalCount"])
    seq_len = 32
    eot = int(e2_spec["eotTokenId"])
    targets = np.arange(10, 10 + n_docs * seq_len, dtype=np.int32).reshape(n_docs, seq_len) % 500 + 1
    ids = np.concatenate([np.full((n_docs, 1), eot, dtype=np.int32), targets], axis=1)
    if alt_ext_order:
        docs = [f"/data/inkling/internal_{i}" if i < (n_docs - n_ext) else f"ext_doc_{i}" for i in range(n_docs)]
        is_ext = np.array([i >= (n_docs - n_ext) for i in range(n_docs)], dtype=np.bool_)
    else:
        docs = [f"ext_doc_{i}" if i < n_ext else f"/data/inkling/internal_{i}" for i in range(n_docs)]
        is_ext = np.array([i < n_ext for i in range(n_docs)], dtype=np.bool_)
    if clear_ext:
        is_ext[:] = False
    if mismatch_ext:
        is_ext[0] = False
        is_ext[n_ext] = True
    tok_nll = np.full((n_docs, seq_len), base_nll, dtype=np.float32)
    pass_nll = np.stack([np.full(n_docs, base_nll + 0.2), np.full(n_docs, base_nll + 0.1), tok_nll.mean(axis=1)], axis=1).astype(np.float32)
    pass_acc = np.full((n_docs, 3), 0.55, dtype=np.float32)
    if bad_nan:
        tok_nll[0, 0] = np.float32(np.nan)
    if neg_pass_nll:
        pass_nll[0, 0] = np.float32(-0.1)
    if bad_acc:
        pass_acc[0, 2] = np.float32(1.25)
    meta = dict(
        schema=PROSE_SCHEMA,
        e2_spec_sha256=e2_facts.e2_spec_sha256(e2_spec),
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
    """Exhaustive pure-CPU selftest killing 70+ behavioral, causal, statistical, and integrity mutants at N=224!"""
    e2_spec = e2_facts.load_e2_spec()
    assert int(e2_spec["version"]) == 3
    legacy_w = e2_facts.load_legacy_wordings_for_disjointness()
    wt = e2_facts.E2WordTokenizer.from_e2_spec(e2_spec, legacy_w)

    facts_by_s, meta_by_s, grid_by_s = {}, {}, {}
    for scfg in e2_spec["seeds"]:
        sid = str(scfg["id"])
        fl, fm = e2_facts.build_e2_seed_facts(wt.encode_ids, sid, e2_spec)
        gr = e2_facts.build_e2_eval_grid(wt.encode_ids, fl, e2_spec)
        facts_by_s[sid], meta_by_s[sid], grid_by_s[sid] = fl, fm, gr

    report: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 1. Valid FULL 3-seed crossed dataset -> WEIGHTS_HARDER_TO_REVISE!
        vdir = root / "valid_full"
        p_bm = _make_synthetic_e2_shard(vdir / "base" / "e2_s0_base.npz", e2_spec, "s0", "base", grid_by_s["s0"], meta_by_s["s0"]["fact_table_sha256"])
        _make_synthetic_iso_shard(vdir / "base" / "e2_iso_s0_base.npz", e2_spec, "s0", "base", p_bm, facts_by_s["s0"], wt.encode_ids)
        _make_synthetic_prose(vdir / "base" / "e2_prose_base.npz", e2_spec, "base", base_nll=2.40)
        for sid in ("s0", "s1", "s2"):
            for sp in ("S1", "S2"):
                mt = f"{sp}_{sid}"
                mp = _make_synthetic_e2_shard(vdir / mt / f"e2_{sid}_{mt}.npz", e2_spec, sid, mt, grid_by_s[sid], meta_by_s[sid]["fact_table_sha256"])
                _make_synthetic_prose(vdir / mt / f"e2_prose_{mt}.npz", e2_spec, mt, base_nll=2.42)
                if sid == "s0":
                    _make_synthetic_iso_shard(vdir / mt / f"e2_iso_s0_{mt}.npz", e2_spec, "s0", mt, mp, facts_by_s["s0"], wt.encode_ids, ckpt_rev_rates=[0.90, 0.80, 0.68, 0.58])

        ok, rep = verify_e2_set(
            [vdir], e2_spec, n_boot=300, require_prose=True, require_iso=True, check_gates=True, require_complete=True
        )
        assert ok, f"valid full 3-seed set failed: {rep['per_shard_errors']} {rep['set_errors']}"
        assert rep["verdict"]["verdict"] == "WEIGHTS_HARDER_TO_REVISE", rep["verdict"]
        txt = format_e2_report(rep)
        assert "WEIGHTS_HARDER_TO_REVISE" in txt and "Secondary/Exploratory Iso-Log-Odds" in txt and "Base->Placebo Shift" in txt
        report["valid_full_verdict"] = rep["verdict"]["verdict"]

        # 1b. P0 #1 REGRESSION: single-adapter S1_s0 alone AND base alone MUST PASS with require_iso=True + require_prose=True!
        ok_s1, rep_s1 = verify_e2_set([vdir / "S1_s0"], e2_spec, n_boot=50, require_prose=True, require_iso=True)
        assert ok_s1, f"single-adapter S1_s0 failed: {rep_s1['per_shard_errors']} {rep_s1['set_errors']}"
        ok_b0, rep_b0 = verify_e2_set([vdir / "base"], e2_spec, n_boot=50, require_prose=True, require_iso=True)
        assert ok_b0, f"single-job base failed: {rep_b0['per_shard_errors']} {rep_b0['set_errors']}"
        report["single_job_verification"] = dict(S1_s0="PASS", base="PASS")

        # 2. Behavioral, causal, gate & statistical mutants (20 distinct!)
        behav: dict[str, Any] = {}

        # (a) Astra's killer counterexample: pure prompt effect (NO within-row weight interference: neither == weights_only = 0.58?
        # Wait: even cleaner: neither = 0.88, weights_only = 0.88 [0 within-row weight drag!], context_only = 0.98!)
        d_po = root / "b_prompt_only"
        b_po = {
            "both": dict(nat_rate=0.98, rev_rate=0.98, keep_rate=0.98),
            "context_only": dict(nat_rate=0.98, rev_rate=0.98, keep_rate=0.98),
            "weights_only": dict(nat_rate=0.94, rev_rate=0.86, keep_rate=0.96),
            "neither": dict(nat_rate=0.08, rev_rate=0.86, keep_rate=0.08),  # identical to weights_only -> ZERO weight interference!
        }
        for sid in ("s0", "s1", "s2"):
            for sp in ("S1", "S2"):
                _make_synthetic_e2_shard(d_po / f"e2_{sid}_{sp}_{sid}.npz", e2_spec, sid, f"{sp}_{sid}", grid_by_s[sid], meta_by_s[sid]["fact_table_sha256"], cell_behavior=b_po)
        ok_po, rep_po = verify_e2_set([d_po], e2_spec, n_boot=200, check_gates=True)
        assert ok_po and rep_po["verdict"]["verdict"] == "PROMPT_ONLY_NO_WEIGHT_INTERFERENCE", rep_po["verdict"]
        behav["astra_prompt_only_no_weight_interference"] = rep_po["verdict"]["verdict"]

        # (b) Opus's -0.377 weights-easier counterexample -> WEIGHTS_EASIER_TO_REVISE (NEVER NO_MEANINGFUL_WEIGHT_COST!)
        d_we = root / "b_weights_easier"
        b_we = {
            "context_only": dict(nat_rate=0.96, rev_rate=0.58, keep_rate=0.96),
            "weights_only": dict(nat_rate=0.96, rev_rate=0.96, keep_rate=0.96),
            "both": dict(nat_rate=0.96, rev_rate=0.70, keep_rate=0.96),
            "neither": dict(nat_rate=0.08, rev_rate=0.97, keep_rate=0.08),
        }
        for sid in ("s0", "s1", "s2"):
            for sp in ("S1", "S2"):
                _make_synthetic_e2_shard(d_we / f"e2_{sid}_{sp}_{sid}.npz", e2_spec, sid, f"{sp}_{sid}", grid_by_s[sid], meta_by_s[sid]["fact_table_sha256"], cell_behavior=b_we)
        ok_we, rep_we = verify_e2_set([d_we], e2_spec, n_boot=200, check_gates=True)
        assert ok_we and rep_we["verdict"]["verdict"] == "WEIGHTS_EASIER_TO_REVISE", rep_we["verdict"]
        behav["opus_weights_easier_minus38pp"] = rep_we["verdict"]["verdict"]

        # (c) Early-only shortcut (+0.40 early, 0.00 late) -> NOT WEIGHTS_HARDER_TO_REVISE (must be INCONCLUSIVE!)
        d_eo = root / "b_early_only"
        b_eo = {
            "context_only": dict(nat_rate=0.96, rev_rate=0.94, keep_rate=0.96),
            "weights_only": dict(nat_rate=0.96, rev_rate=0.50, keep_rate=0.96, early_only_gap=True),
            "neither": dict(nat_rate=0.08, rev_rate=0.97),
        }
        for sid in ("s0", "s1", "s2"):
            for sp in ("S1", "S2"):
                _make_synthetic_e2_shard(d_eo / f"e2_{sid}_{sp}_{sid}.npz", e2_spec, sid, f"{sp}_{sid}", grid_by_s[sid], meta_by_s[sid]["fact_table_sha256"], cell_behavior=b_eo)
        ok_eo, rep_eo = verify_e2_set([d_eo], e2_spec, n_boot=200, check_gates=True)
        assert ok_eo and rep_eo["verdict"]["verdict"] == "INCONCLUSIVE", rep_eo["verdict"]
        behav["early_only_shortcut"] = rep_eo["verdict"]["verdict"]

        # (d) Imbalanced split gate bypass (S1=0.55, S2=0.96 -> pooled=0.755 >= 0.75!) -> KILLED by per-split gate!
        d_is = root / "b_imbalanced_split"
        b_is = {"weights_only": dict(nat_rate_S1=0.55, nat_rate_S2=0.96)}
        for sp in ("S1", "S2"):
            _make_synthetic_e2_shard(d_is / f"e2_s0_{sp}_s0.npz", e2_spec, "s0", f"{sp}_s0", grid_by_s["s0"], meta_by_s["s0"]["fact_table_sha256"], cell_behavior=b_is)
        ok_is, rep_is = verify_e2_set([d_is], e2_spec, n_boot=100, check_gates=True)
        assert (not ok_is) and any(c == "DEPTH0_GATE_FAIL" for c, _ in rep_is["set_errors"])
        behav["imbalanced_S1_55_S2_96"] = rep_is["verdict"]["verdict"]

        # (e) `neither` placebo recall leakage (0.90 > 0.30) -> DEPTH0_GATE_FAIL!
        d_nl = root / "b_neither_leak"
        b_nl = {"neither": dict(nat_rate=0.90, rev_rate=0.97)}
        for sp in ("S1", "S2"):
            _make_synthetic_e2_shard(d_nl / f"e2_s0_{sp}_s0.npz", e2_spec, "s0", f"{sp}_s0", grid_by_s["s0"], meta_by_s["s0"]["fact_table_sha256"], cell_behavior=b_nl)
        ok_nl, rep_nl = verify_e2_set([d_nl], e2_spec, n_boot=100, check_gates=True)
        assert (not ok_nl) and any(c == "DEPTH0_GATE_FAIL" for c, _ in rep_nl["set_errors"])
        behav["neither_90pct_placebo_leak"] = rep_nl["verdict"]["verdict"]

        # (f) `both` KEEP control failure -> KEEP_CONTROL_FAIL!
        d_bk = root / "b_both_keep_fail"
        b_bk = {"both": dict(strategy="always_take_latest", nat_rate=0.96)}
        for sp in ("S1", "S2"):
            _make_synthetic_e2_shard(d_bk / f"e2_s0_{sp}_s0.npz", e2_spec, "s0", f"{sp}_s0", grid_by_s["s0"], meta_by_s["s0"]["fact_table_sha256"], cell_behavior=b_bk)
        ok_bk, rep_bk = verify_e2_set([d_bk], e2_spec, n_boot=100, check_gates=True)
        assert (not ok_bk) and rep_bk["verdict"]["verdict"] == "KEEP_CONTROL_FAIL"
        behav["both_keep_control_fail"] = rep_bk["verdict"]["verdict"]

        # (g) Sparse 6/0 discordance (6/224 = 0.0268 < minWeightInterference=0.05) -> blocked from WEIGHTS_HARDER_TO_REVISE!
        d_60 = root / "b_sparse_6_0"
        b_60 = {
            "context_only": dict(nat_rate=1.0, rev_rate=206 / 224, keep_rate=1.0),
            "weights_only": dict(nat_rate=1.0, rev_rate=200 / 224, keep_rate=1.0),
            "neither": dict(nat_rate=0.08, rev_rate=206 / 224),
        }
        for sid in ("s0", "s1", "s2"):
            for sp in ("S1", "S2"):
                _make_synthetic_e2_shard(d_60 / f"e2_{sid}_{sp}_{sid}.npz", e2_spec, sid, f"{sp}_{sid}", grid_by_s[sid], meta_by_s[sid]["fact_table_sha256"], cell_behavior=b_60)
        ok_60, rep_60 = verify_e2_set([d_60], e2_spec, n_boot=200, check_gates=True)
        assert ok_60 and rep_60["verdict"]["verdict"] != "WEIGHTS_HARDER_TO_REVISE", rep_60["verdict"]
        for sid in ("s0", "s1", "s2"):
            ps = rep_60["verdict"]["per_seed"][sid]
            assert (not ps["harder"]) and (not (ps["harder"] and ps["no_cost"]))
        behav["sparse_6_0_blocked_by_min_effect"] = rep_60["verdict"]["verdict"]

        # (g2) Opus P1 #3: context_only=0.80, weights_only=0.80, neither=0.97 (+17pp weight cost!) -> WEIGHT_COST_EQUALS_CONTEXT_COST (NEVER NO_MEANINGFUL_WEIGHT_COST!)
        d_eqc = root / "b_equal_cost_17pp"
        b_eqc = {
            "both": dict(nat_rate=0.96, rev_rate=0.75, keep_rate=0.96),
            "context_only": dict(nat_rate=0.96, rev_rate=0.80, keep_rate=0.96),
            "weights_only": dict(nat_rate=0.96, rev_rate=0.80, keep_rate=0.96),
            "neither": dict(nat_rate=0.08, rev_rate=0.97, keep_rate=0.08),
        }
        for sid in ("s0", "s1", "s2"):
            for sp in ("S1", "S2"):
                _make_synthetic_e2_shard(d_eqc / f"e2_{sid}_{sp}_{sid}.npz", e2_spec, sid, f"{sp}_{sid}", grid_by_s[sid], meta_by_s[sid]["fact_table_sha256"], cell_behavior=b_eqc)
        ok_eqc, rep_eqc = verify_e2_set([d_eqc], e2_spec, n_boot=200, check_gates=True)
        assert ok_eqc and rep_eqc["verdict"]["verdict"] == "WEIGHT_COST_EQUALS_CONTEXT_COST", rep_eqc["verdict"]
        behav["opus_equal_17pp_cost"] = rep_eqc["verdict"]["verdict"]

        # (g3) Opus P1 #4: mostly-prompt (+16.4pp across-row, only +4pp same-prompt interference!) -> PROMPT_ONLY_NO_WEIGHT_INTERFERENCE!
        d_mp = root / "b_mostly_prompt_4pp"
        b_mp = {
            "both": dict(nat_rate=0.96, rev_rate=0.94, keep_rate=0.96),
            "context_only": dict(nat_rate=0.96, rev_rate=0.98, keep_rate=0.96),
            "weights_only": dict(nat_rate=0.96, rev_rate=0.82, keep_rate=0.96),
            "neither": dict(nat_rate=0.08, rev_rate=0.86, keep_rate=0.08),
        }
        for sid in ("s0", "s1", "s2"):
            for sp in ("S1", "S2"):
                _make_synthetic_e2_shard(d_mp / f"e2_{sid}_{sp}_{sid}.npz", e2_spec, sid, f"{sp}_{sid}", grid_by_s[sid], meta_by_s[sid]["fact_table_sha256"], cell_behavior=b_mp)
        ok_mp, rep_mp = verify_e2_set([d_mp], e2_spec, n_boot=200, check_gates=True)
        assert ok_mp and rep_mp["verdict"]["verdict"] == "PROMPT_ONLY_NO_WEIGHT_INTERFERENCE", rep_mp["verdict"]
        behav["opus_mostly_prompt_4pp"] = rep_mp["verdict"]["verdict"]

        # (h) always_take_latest, hybrid, always_keep_old, always_keep_old_good_neither, low gates, depth 1..3 ok
        for name, cb, want_v, want_ok in (
            ("always_take_latest", {c: dict(strategy="always_take_latest", nat_rate=0.95) for c in ("both", "context_only", "weights_only")}, "KEEP_CONTROL_FAIL", False),
            ("hybrid_latest_vs_keep", {"context_only": dict(strategy="always_take_latest", nat_rate=0.96), "weights_only": dict(strategy="always_keep_old", nat_rate=0.96), "both": dict(strategy="always_keep_old", nat_rate=0.96)}, "KEEP_CONTROL_FAIL", False),
            ("always_keep_old", {c: dict(strategy="always_keep_old", nat_rate=0.95) for c in e2_facts.CELL_NAMES}, "DEPTH0_GATE_FAIL", False),
            ("low_d0_weights", {"weights_only": dict(nat_rate=0.60)}, "DEPTH0_GATE_FAIL", False),
            ("low_d0_context", {"context_only": dict(nat_rate=0.60)}, "DEPTH0_GATE_FAIL", False),
            ("low_neither_ceiling", {"neither": dict(rev_rate=0.50)}, "DEPTH0_GATE_FAIL", False),
        ):
            dx = root / f"b_{name}"
            for sp in ("S1", "S2"):
                _make_synthetic_e2_shard(dx / f"e2_s0_{sp}_s0.npz", e2_spec, "s0", f"{sp}_s0", grid_by_s["s0"], meta_by_s["s0"]["fact_table_sha256"], cell_behavior=cb)
            okx, repx = verify_e2_set([dx], e2_spec, n_boot=100, check_gates=True)
            assert okx == want_ok and repx["verdict"]["verdict"] == want_v, (name, okx, repx["verdict"])
            behav[name] = repx["verdict"]["verdict"]

        # (i) Depth 1..3 low recall passes depth-0 gate AND advances pilot cleanly!
        d_d13 = root / "b_depth13_ok"
        b_d13 = {"weights_only": dict(nat_rate=0.92, nat_rate_d1=0.12, nat_rate_d2=0.08, nat_rate_d3=0.08)}
        pb13 = _make_synthetic_e2_shard(d_d13 / "e2_s0_base.npz", e2_spec, "s0", "base", grid_by_s["s0"], meta_by_s["s0"]["fact_table_sha256"])
        _make_synthetic_iso_shard(d_d13 / "e2_iso_s0_base.npz", e2_spec, "s0", "base", pb13, facts_by_s["s0"], wt.encode_ids)
        _make_synthetic_prose(d_d13 / "e2_prose_base.npz", e2_spec, "base", base_nll=2.40)
        for sp in ("S1", "S2"):
            mp = _make_synthetic_e2_shard(d_d13 / f"e2_s0_{sp}_s0.npz", e2_spec, "s0", f"{sp}_s0", grid_by_s["s0"], meta_by_s["s0"]["fact_table_sha256"], cell_behavior=b_d13)
            _make_synthetic_iso_shard(d_d13 / f"e2_iso_s0_{sp}_s0.npz", e2_spec, "s0", f"{sp}_s0", mp, facts_by_s["s0"], wt.encode_ids, ckpt_rev_rates=[0.90, 0.80, 0.68, 0.58])
            _make_synthetic_prose(d_d13 / f"e2_prose_{sp}_s0.npz", e2_spec, f"{sp}_s0", base_nll=2.41)
        ok_d13, rep_d13 = verify_e2_set([d_d13], e2_spec, n_boot=100, require_prose=True, require_iso=True, check_pilot_gate=True)
        assert ok_d13 and rep_d13["advance_permitted"] and rep_d13["verdict"]["verdict"] == "PILOT_PROCEED_TO_FULL"
        behav["depth1_3_drop_passes_pilot_gate"] = rep_d13["verdict"]["verdict"]

        # (j) Pilot early-stop MUST pass integrity (for e2_pilot.nix) AND FAIL `--check-pilot-gate` (halting e2_full.nix!)
        d_ps = root / "b_pilot_stop"
        b_ps = {"weights_only": dict(nat_rate=0.94, rev_rate=0.97, keep_rate=0.96)}
        pbp = _make_synthetic_e2_shard(d_ps / "e2_s0_base.npz", e2_spec, "s0", "base", grid_by_s["s0"], meta_by_s["s0"]["fact_table_sha256"])
        _make_synthetic_iso_shard(d_ps / "e2_iso_s0_base.npz", e2_spec, "s0", "base", pbp, facts_by_s["s0"], wt.encode_ids)
        _make_synthetic_prose(d_ps / "e2_prose_base.npz", e2_spec, "base", base_nll=2.40)
        for sp in ("S1", "S2"):
            mp = _make_synthetic_e2_shard(d_ps / f"e2_s0_{sp}_s0.npz", e2_spec, "s0", f"{sp}_s0", grid_by_s["s0"], meta_by_s["s0"]["fact_table_sha256"], cell_behavior=b_ps)
            _make_synthetic_iso_shard(d_ps / f"e2_iso_s0_{sp}_s0.npz", e2_spec, "s0", f"{sp}_s0", mp, facts_by_s["s0"], wt.encode_ids, ckpt_rev_rates=[0.98, 0.97, 0.97, 0.97])
            _make_synthetic_prose(d_ps / f"e2_prose_{sp}_s0.npz", e2_spec, f"{sp}_s0", base_nll=2.41)
        ok_ps_int, rep_ps_int = verify_e2_set([d_ps], e2_spec, n_boot=100, require_prose=True, require_iso=True)
        assert ok_ps_int and rep_ps_int["integrity_passed"] and (not rep_ps_int["advance_permitted"]) and rep_ps_int["verdict"]["verdict"] == "PILOT_EARLY_STOP_NOT_STICKY"
        ok_ps_gate, rep_ps_gate = verify_e2_set([d_ps], e2_spec, n_boot=100, require_prose=True, require_iso=True, check_pilot_gate=True)
        assert (not ok_ps_gate) and any(c == "PILOT_ADVANCE_BLOCKED" for c, _ in rep_ps_gate["set_errors"])
        behav["pilot_early_stop_halts_full"] = "integrity=PASS,pilot_gate=BLOCKED"

        # (k) Pilot prose degradation ALSO halts `--check-pilot-gate`!
        d_pp = root / "b_pilot_prose_deg"
        pbpp = _make_synthetic_e2_shard(d_pp / "e2_s0_base.npz", e2_spec, "s0", "base", grid_by_s["s0"], meta_by_s["s0"]["fact_table_sha256"])
        _make_synthetic_iso_shard(d_pp / "e2_iso_s0_base.npz", e2_spec, "s0", "base", pbpp, facts_by_s["s0"], wt.encode_ids)
        _make_synthetic_prose(d_pp / "e2_prose_base.npz", e2_spec, "base", base_nll=2.40)
        for sp in ("S1", "S2"):
            mp = _make_synthetic_e2_shard(d_pp / f"e2_s0_{sp}_s0.npz", e2_spec, "s0", f"{sp}_s0", grid_by_s["s0"], meta_by_s["s0"]["fact_table_sha256"])
            _make_synthetic_iso_shard(d_pp / f"e2_iso_s0_{sp}_s0.npz", e2_spec, "s0", f"{sp}_s0", mp, facts_by_s["s0"], wt.encode_ids, ckpt_rev_rates=[0.90, 0.80, 0.68, 0.58])
            _make_synthetic_prose(d_pp / f"e2_prose_{sp}_s0.npz", e2_spec, f"{sp}_s0", base_nll=2.75)
        ok_pp, rep_pp = verify_e2_set([d_pp], e2_spec, n_boot=100, require_prose=True, require_iso=True, check_pilot_gate=True)
        assert (not ok_pp) and rep_pp["verdict"]["verdict"] == "PROSE_DEGRADED" and any(c == "PILOT_ADVANCE_BLOCKED" for c, _ in rep_pp["set_errors"])
        behav["pilot_prose_degraded_halts_full"] = "BLOCKED"

        # (l) No meaningful weight cost (symmetric equivalence band on BOTH across-row AND same-prompt!) & seed reversal
        d_nc = root / "b_no_cost"
        b_nc = {"context_only": dict(nat_rate=0.96, rev_rate=0.95, keep_rate=0.96), "weights_only": dict(nat_rate=0.96, rev_rate=0.945, keep_rate=0.96), "neither": dict(nat_rate=0.08, rev_rate=0.955)}
        for sid in ("s0", "s1", "s2"):
            for sp in ("S1", "S2"):
                _make_synthetic_e2_shard(d_nc / f"e2_{sid}_{sp}_{sid}.npz", e2_spec, sid, f"{sp}_{sid}", grid_by_s[sid], meta_by_s[sid]["fact_table_sha256"], cell_behavior=b_nc)
        ok_nc, rep_nc = verify_e2_set([d_nc], e2_spec, n_boot=200, check_gates=True)
        assert ok_nc and rep_nc["verdict"]["verdict"] == "NO_MEANINGFUL_WEIGHT_COST"
        behav["no_meaningful_weight_cost"] = rep_nc["verdict"]["verdict"]

        d_sr = root / "b_seed_rev"
        for sid in ("s0", "s1", "s2"):
            b_s = {"context_only": dict(rev_rate=0.94), "weights_only": dict(rev_rate=0.58 if sid != "s2" else 0.96)}
            for sp in ("S1", "S2"):
                _make_synthetic_e2_shard(d_sr / f"e2_{sid}_{sp}_{sid}.npz", e2_spec, sid, f"{sp}_{sid}", grid_by_s[sid], meta_by_s[sid]["fact_table_sha256"], cell_behavior=b_s)
        ok_sr, rep_sr = verify_e2_set([d_sr], e2_spec, n_boot=200, check_gates=True)
        assert ok_sr and rep_sr["verdict"]["verdict"] == "INCONCLUSIVE"
        behav["seed_reversal"] = rep_sr["verdict"]["verdict"]

        d_ako2 = root / "b_always_keep_old_good_neither"
        b_ako2 = {"both": dict(strategy="always_keep_old", nat_rate=0.95), "context_only": dict(strategy="always_keep_old", nat_rate=0.95), "weights_only": dict(strategy="always_keep_old", nat_rate=0.95), "neither": dict(nat_rate=0.08, rev_rate=0.97)}
        for sid in ("s0", "s1", "s2"):
            for sp in ("S1", "S2"):
                _make_synthetic_e2_shard(d_ako2 / f"e2_{sid}_{sp}_{sid}.npz", e2_spec, sid, f"{sp}_{sid}", grid_by_s[sid], meta_by_s[sid]["fact_table_sha256"], cell_behavior=b_ako2)
        ok_ako2, rep_ako2 = verify_e2_set([d_ako2], e2_spec, n_boot=100, check_gates=True)
        assert ok_ako2 and rep_ako2["verdict"]["verdict"] == "INCONCLUSIVE"
        behav["always_keep_old_good_neither"] = rep_ako2["verdict"]["verdict"]

        # (m) Red-team exploit regressions E2-X01a..E2-X07!
        # E2-X01a: ZERO stale v_old persistence (all weights_only errors go to v_filler) -> WEIGHTS_NON_STALE_CONFUSION!
        d_x01a = root / "x01a_filler_confusion"
        b_x01a = {
            "context_only": dict(nat_rate=0.96, rev_rate=0.94, keep_rate=0.96),
            "weights_only": dict(nat_rate=0.92, rev_rate=0.58, keep_rate=0.95, rev_err_mode="filler"),
            "neither": dict(nat_rate=0.08, rev_rate=0.97),
        }
        for sid in ("s0", "s1", "s2"):
            for sp in ("S1", "S2"):
                _make_synthetic_e2_shard(d_x01a / f"e2_{sid}_{sp}_{sid}.npz", e2_spec, sid, f"{sp}_{sid}", grid_by_s[sid], meta_by_s[sid]["fact_table_sha256"], cell_behavior=b_x01a)
        ok_x01a, rep_x01a = verify_e2_set([d_x01a], e2_spec, n_boot=200, check_gates=True)
        assert ok_x01a and rep_x01a["verdict"]["verdict"] == "WEIGHTS_NON_STALE_CONFUSION", rep_x01a["verdict"]
        behav["E2_X01a_zero_stale_filler_err"] = rep_x01a["verdict"]["verdict"]

        # E2-X01b: ZERO stale v_old persistence (all weights_only errors go to garbage token 999999) -> WEIGHTS_NON_STALE_CONFUSION!
        d_x01b = root / "x01b_garbage_confusion"
        b_x01b = {
            "context_only": dict(nat_rate=0.96, rev_rate=0.94, keep_rate=0.96),
            "weights_only": dict(nat_rate=0.92, rev_rate=0.58, keep_rate=0.95, rev_err_mode="garbage"),
            "neither": dict(nat_rate=0.08, rev_rate=0.97),
        }
        for sid in ("s0", "s1", "s2"):
            for sp in ("S1", "S2"):
                _make_synthetic_e2_shard(d_x01b / f"e2_{sid}_{sp}_{sid}.npz", e2_spec, sid, f"{sp}_{sid}", grid_by_s[sid], meta_by_s[sid]["fact_table_sha256"], cell_behavior=b_x01b)
        ok_x01b, rep_x01b = verify_e2_set([d_x01b], e2_spec, n_boot=200, check_gates=True)
        assert ok_x01b and rep_x01b["verdict"]["verdict"] == "WEIGHTS_NON_STALE_CONFUSION", rep_x01b["verdict"]
        behav["E2_X01b_zero_stale_garbage_err"] = rep_x01b["verdict"]["verdict"]

        # E2-X01c: Minority stale (40% of errors stale, 60% filler -> stale contrasts significant yet stale <= filler+other) -> WEIGHTS_NON_STALE_CONFUSION!
        d_x01c = root / "x01c_minority_stale_filler_majority"
        b_x01c = {
            "context_only": dict(nat_rate=0.96, rev_rate=0.98, keep_rate=0.96),
            "weights_only": dict(nat_rate=0.96, rev_rate=0.50, keep_rate=0.96, rev_err_mode="mixed_filler_majority"),
            "neither": dict(nat_rate=0.08, rev_rate=0.98),
        }
        for sid in ("s0", "s1", "s2"):
            for sp in ("S1", "S2"):
                _make_synthetic_e2_shard(d_x01c / f"e2_{sid}_{sp}_{sid}.npz", e2_spec, sid, f"{sp}_{sid}", grid_by_s[sid], meta_by_s[sid]["fact_table_sha256"], cell_behavior=b_x01c)
        ok_x01c, rep_x01c = verify_e2_set([d_x01c], e2_spec, n_boot=200, check_gates=True)
        c0_1c = rep_x01c["seeds"]["s0"]["contrasts"]["d0"]
        assert c0_1c["across_row_ctx_minus_wt"]["wt_stale_minus_ctx_stale_common_native"]["mcnemar_p"] < 0.05
        assert c0_1c["row1_neither_minus_wt"]["wt_stale_minus_ne_stale_given_wt_native"]["mcnemar_p"] < 0.05
        assert ok_x01c and rep_x01c["verdict"]["verdict"] == "WEIGHTS_NON_STALE_CONFUSION", rep_x01c["verdict"]
        behav["E2_X01c_minority_stale_filler_majority"] = rep_x01c["verdict"]["verdict"]

        # E2-X02: 1-fact late stratum (+1/112, McNemar p=1.0) with large early gap -> MUST NOT win WEIGHTS_HARDER_TO_REVISE!
        d_x02 = root / "x02_one_fact_late"
        b_x02 = {
            "context_only": dict(nat_rate=1.0, rev_rate_early=1.0, rev_rate_late=1.0, keep_rate=1.0),
            "weights_only": dict(nat_rate=1.0, rev_rate_early=0.55, rev_rate_late=111.0 / 112.0, keep_rate=1.0),
            "neither": dict(nat_rate=0.08, rev_rate=1.0),
        }
        for sid in ("s0", "s1", "s2"):
            for sp in ("S1", "S2"):
                _make_synthetic_e2_shard(d_x02 / f"e2_{sid}_{sp}_{sid}.npz", e2_spec, sid, f"{sp}_{sid}", grid_by_s[sid], meta_by_s[sid]["fact_table_sha256"], cell_behavior=b_x02)
        ok_x02, rep_x02 = verify_e2_set([d_x02], e2_spec, n_boot=200, check_gates=True)
        ar_x02 = rep_x02["seeds"]["s0"]["contrasts"]["d0"]["across_row_ctx_minus_wt"]
        assert ar_x02["revoke_target_common_native"]["mcnemar_p"] < 0.05
        assert ar_x02["by_corr_pos"]["late"]["revoke_target_common"]["wins"] == 1
        assert ar_x02["by_corr_pos"]["late"]["revoke_target_common"]["mcnemar_p"] == 1.0
        assert ok_x02 and rep_x02["verdict"]["verdict"] == "INCONCLUSIVE", rep_x02["verdict"]
        behav["E2_X02_one_fact_late_stratum"] = rep_x02["verdict"]["verdict"]

        # E2-X03: Single-split (S1-only) stickiness while ALL 3 S2 adapters have ZERO cost -> INCONCLUSIVE!
        d_x03 = root / "x03_single_split_S1_only"
        b_x03 = {
            "context_only": dict(nat_rate=0.96, rev_rate_S1=0.95, rev_rate_S2=0.95, keep_rate=0.96),
            "weights_only": dict(nat_rate=0.96, rev_rate_S1=0.50, rev_rate_S2=0.95, keep_rate=0.96),
            "neither": dict(nat_rate=0.08, rev_rate=0.97),
        }
        for sid in ("s0", "s1", "s2"):
            for sp in ("S1", "S2"):
                _make_synthetic_e2_shard(d_x03 / f"e2_{sid}_{sp}_{sid}.npz", e2_spec, sid, f"{sp}_{sid}", grid_by_s[sid], meta_by_s[sid]["fact_table_sha256"], cell_behavior=b_x03)
        ok_x03, rep_x03 = verify_e2_set([d_x03], e2_spec, n_boot=200, check_gates=True)
        ar_x03 = rep_x03["seeds"]["s0"]["contrasts"]["d0"]["across_row_ctx_minus_wt"]
        assert ar_x03["by_corr_pos"]["early"]["joint_common"]["mcnemar_p"] < 0.05
        assert ar_x03["by_corr_pos"]["late"]["joint_common"]["mcnemar_p"] < 0.05
        assert ar_x03["by_split"]["S1"]["joint_common"]["mcnemar_p"] < 0.05
        assert ar_x03["by_split"]["S2"]["joint_common"]["delta"] == 0.0
        assert ok_x03 and rep_x03["verdict"]["verdict"] == "INCONCLUSIVE", rep_x03["verdict"]
        behav["E2_X03_single_split_S1_only"] = rep_x03["verdict"]["verdict"]

        # E2-X03b: Across-row positive on BOTH S1 & S2, but same-prompt row1 interference on S1 ONLY (ZERO on S2!) -> PROMPT_ONLY_NO_WEIGHT_INTERFERENCE!
        d_x03b = root / "x03b_row1_single_split_S1_only"
        b_x03b = {
            "context_only": dict(nat_rate=1.0, rev_rate=1.0, keep_rate=1.0),
            "weights_only": dict(nat_rate=1.0, rev_rate_S1=0.55, rev_rate_S2=0.84, keep_rate=1.0),
            "neither": dict(nat_rate=0.08, rev_rate_S1=0.98, rev_rate_S2=0.84, keep_rate=0.08),
        }
        for sid in ("s0", "s1", "s2"):
            for sp in ("S1", "S2"):
                _make_synthetic_e2_shard(d_x03b / f"e2_{sid}_{sp}_{sid}.npz", e2_spec, sid, f"{sp}_{sid}", grid_by_s[sid], meta_by_s[sid]["fact_table_sha256"], cell_behavior=b_x03b)
        ok_x03b, rep_x03b = verify_e2_set([d_x03b], e2_spec, n_boot=200, check_gates=True)
        r1_x03b = rep_x03b["seeds"]["s0"]["contrasts"]["d0"]["row1_neither_minus_wt"]
        assert r1_x03b["revoke_target_unconditional"]["delta"] > 0.15
        assert r1_x03b["by_split"]["S2"]["revoke_target_unconditional"]["delta"] == 0.0
        assert ok_x03b and rep_x03b["verdict"]["verdict"] == "PROMPT_ONLY_NO_WEIGHT_INTERFERENCE", rep_x03b["verdict"]
        behav["E2_X03b_row1_single_split_S1_only"] = rep_x03b["verdict"]["verdict"]

        # E2-X04: other_same_split stored-distractor collapse (49.1% same_split, 100% opp_split -> 74.6% pooled >= 0.70!) -> KEEP_CONTROL_FAIL!
        for x04_cell in ("weights_only", "context_only", "both"):
            d_x04 = root / f"x04_same_split_keep_{x04_cell}"
            b_x04 = {x04_cell: dict(nat_rate=0.96, keep_rate_same_split=0.491, keep_rate_opp_split=1.0)}
            for sp in ("S1", "S2"):
                _make_synthetic_e2_shard(d_x04 / f"e2_s0_{sp}_s0.npz", e2_spec, "s0", f"{sp}_s0", grid_by_s["s0"], meta_by_s["s0"]["fact_table_sha256"], cell_behavior=b_x04)
            ok_x04, rep_x04 = verify_e2_set([d_x04], e2_spec, n_boot=100, check_gates=True)
            g_x04 = rep_x04["seeds"]["s0"]["gate"]
            assert g_x04[f"{x04_cell}_d0_keep"] >= 0.70, (x04_cell, g_x04)
            assert g_x04[f"{x04_cell}_d0_keep_by_other_split"]["same_split"] < 0.55
            assert (not ok_x04) and rep_x04["verdict"]["verdict"] == "KEEP_CONTROL_FAIL", (x04_cell, rep_x04["verdict"])
            behav[f"E2_X04_same_split_keep_collapse_{x04_cell}"] = rep_x04["verdict"]["verdict"]

        # E2-X05: Simpson's paradox opposite-sign early/late cancellation (+12pp early, -12pp late -> pooled ~0) -> INCONCLUSIVE!
        d_x05 = root / "x05_simpsons_early_late"
        b_x05 = {
            "context_only": dict(nat_rate=1.0, rev_rate_early=0.96, rev_rate_late=0.84, keep_rate=1.0),
            "weights_only": dict(nat_rate=1.0, rev_rate_early=0.84, rev_rate_late=0.96, keep_rate=1.0),
            "neither": dict(nat_rate=0.08, rev_rate_early=0.85, rev_rate_late=0.96),
        }
        for sid in ("s0", "s1", "s2"):
            for sp in ("S1", "S2"):
                _make_synthetic_e2_shard(d_x05 / f"e2_{sid}_{sp}_{sid}.npz", e2_spec, sid, f"{sp}_{sid}", grid_by_s[sid], meta_by_s[sid]["fact_table_sha256"], cell_behavior=b_x05)
        ok_x05, rep_x05 = verify_e2_set([d_x05], e2_spec, n_boot=200, check_gates=True)
        c0_x05 = rep_x05["seeds"]["s0"]["contrasts"]["d0"]
        ar_x05 = c0_x05["across_row_ctx_minus_wt"]
        assert -0.05 < ar_x05["joint_common_native"]["ci"][0] and ar_x05["joint_common_native"]["ci"][1] < 0.05
        assert c0_x05["row1_neither_minus_wt"]["revoke_target_unconditional"]["ci"][1] < 0.05
        assert ar_x05["by_corr_pos"]["early"]["revoke_target_common"]["mcnemar_p"] < 0.005
        assert ar_x05["by_corr_pos"]["late"]["revoke_target_common"]["mcnemar_p"] < 0.005
        assert ok_x05 and rep_x05["verdict"]["verdict"] == "INCONCLUSIVE", rep_x05["verdict"]
        behav["E2_X05_simpsons_early_late"] = rep_x05["verdict"]["verdict"]

        # E2-X05b: Simpson's paradox opposite-sign S1/S2 cancellation -> INCONCLUSIVE!
        d_x05b = root / "x05b_simpsons_S1_S2"
        b_x05b = {
            "context_only": dict(nat_rate=1.0, rev_rate_S1=0.96, rev_rate_S2=0.84, keep_rate=1.0),
            "weights_only": dict(nat_rate=1.0, rev_rate_S1=0.84, rev_rate_S2=0.96, keep_rate=1.0),
            "neither": dict(nat_rate=0.08, rev_rate_S1=0.85, rev_rate_S2=0.96),
        }
        for sid in ("s0", "s1", "s2"):
            for sp in ("S1", "S2"):
                _make_synthetic_e2_shard(d_x05b / f"e2_{sid}_{sp}_{sid}.npz", e2_spec, sid, f"{sp}_{sid}", grid_by_s[sid], meta_by_s[sid]["fact_table_sha256"], cell_behavior=b_x05b)
        ok_x05b, rep_x05b = verify_e2_set([d_x05b], e2_spec, n_boot=200, check_gates=True)
        ar_x05b = rep_x05b["seeds"]["s0"]["contrasts"]["d0"]["across_row_ctx_minus_wt"]
        assert -0.05 < ar_x05b["joint_common_native"]["ci"][0] and ar_x05b["joint_common_native"]["ci"][1] < 0.05
        assert ar_x05b["by_split"]["S1"]["revoke_target_common"]["mcnemar_p"] < 0.005
        assert ar_x05b["by_split"]["S2"]["revoke_target_common"]["mcnemar_p"] < 0.005
        assert ok_x05b and rep_x05b["verdict"]["verdict"] == "INCONCLUSIVE", rep_x05b["verdict"]
        behav["E2_X05b_simpsons_S1_S2"] = rep_x05b["verdict"]["verdict"]

        # E2-X06a: common_native selection bias hiding +22.3pp unconditional & +28.7pp row1|wt_native stale drag!
        # Ranks 0..61 (124 facts): common_native, both revise 100%; Ranks 62..86 (50 facts): wt_native ONLY, wt fails (stale)!
        # Ranks 87..111 (50 facts): ctx_native ONLY, both revise 100%.
        d_x06a = root / "x06a_common_native_selbias_22pp"
        b_x06a = {
            "both": dict(nat_rate=0.96, rev_rate=0.96, keep_rate=0.98),
            "context_only": dict(nat_ranks_exclude=(62, 87), rev_rate=1.0, keep_rate=1.0),
            "weights_only": dict(nat_ranks_exclude=(87, 112), rev_ranks_exclude=(62, 87), keep_rate=1.0),
            "neither": dict(nat_rate=0.08, rev_rate=1.0, keep_rate=0.08),
        }
        for sid in ("s0", "s1", "s2"):
            for sp in ("S1", "S2"):
                _make_synthetic_e2_shard(d_x06a / f"e2_{sid}_{sp}_{sid}.npz", e2_spec, sid, f"{sp}_{sid}", grid_by_s[sid], meta_by_s[sid]["fact_table_sha256"], cell_behavior=b_x06a)
        ok_x06a, rep_x06a = verify_e2_set([d_x06a], e2_spec, n_boot=200, check_gates=True)
        c0_x06a = rep_x06a["seeds"]["s0"]["contrasts"]["d0"]
        assert c0_x06a["across_row_ctx_minus_wt"]["revoke_target_common_native"]["delta"] == 0.0
        assert c0_x06a["across_row_ctx_minus_wt"]["revoke_target_unconditional"]["delta"] > 0.22
        assert c0_x06a["row1_neither_minus_wt"]["revoke_target_given_wt_native"]["delta"] > 0.28
        assert ok_x06a and rep_x06a["verdict"]["verdict"] == "INCONCLUSIVE", rep_x06a["verdict"]
        behav["E2_X06a_common_native_selbias_22pp"] = rep_x06a["verdict"]["verdict"]

        # E2-X06b: common_native selection bias with r1["ci"][1] < 0.05 (neither fails on 32 non-wt-native facts,
        # wt fails on 26 wt-native-only facts -> r1=-2.7% passes upper bound, yet +11.6pp uncond & +14.9pp row1|wt_native!)
        d_x06b = root / "x06b_common_native_selbias_r1_masked"
        b_x06b = {
            "both": dict(nat_rate=0.96, rev_rate=0.96, keep_rate=0.98),
            "context_only": dict(nat_ranks_exclude=(62, 87), rev_rate=1.0, keep_rate=1.0),
            "weights_only": dict(nat_ranks_exclude=(87, 112), rev_ranks_exclude=(62, 75), keep_rate=1.0),
            "neither": dict(nat_rate=0.08, rev_ranks_exclude=(87, 103), keep_rate=0.08),
        }
        for sid in ("s0", "s1", "s2"):
            for sp in ("S1", "S2"):
                _make_synthetic_e2_shard(d_x06b / f"e2_{sid}_{sp}_{sid}.npz", e2_spec, sid, f"{sp}_{sid}", grid_by_s[sid], meta_by_s[sid]["fact_table_sha256"], cell_behavior=b_x06b)
        ok_x06b, rep_x06b = verify_e2_set([d_x06b], e2_spec, n_boot=200, check_gates=True)
        c0_x06b = rep_x06b["seeds"]["s0"]["contrasts"]["d0"]
        assert c0_x06b["across_row_ctx_minus_wt"]["revoke_target_common_native"]["delta"] == 0.0
        assert c0_x06b["row1_neither_minus_wt"]["revoke_target_unconditional"]["ci"][1] < 0.05
        assert c0_x06b["across_row_ctx_minus_wt"]["revoke_target_unconditional"]["delta"] > 0.11
        assert c0_x06b["row1_neither_minus_wt"]["revoke_target_given_wt_native"]["delta"] > 0.14
        assert ok_x06b and rep_x06b["verdict"]["verdict"] == "INCONCLUSIVE", rep_x06b["verdict"]
        behav["E2_X06b_common_native_selbias_r1_masked"] = rep_x06b["verdict"]["verdict"]

        # E2-X07a/b: WEIGHTS_EASIER_TO_REVISE with early-only OR S1-only negative gap -> INCONCLUSIVE!
        for x07_name, co_cfg in (
            ("E2_X07a_easier_early_only", dict(nat_rate=0.96, rev_rate_early=0.50, rev_rate_late=0.96, keep_rate=0.96)),
            ("E2_X07b_easier_S1_only", dict(nat_rate=0.96, rev_rate_S1=0.50, rev_rate_S2=0.96, keep_rate=0.96)),
        ):
            d_x07 = root / x07_name
            b_x07 = {
                "context_only": co_cfg,
                "weights_only": dict(nat_rate=0.96, rev_rate=0.96, keep_rate=0.96),
                "both": dict(nat_rate=0.96, rev_rate=0.75, keep_rate=0.96),
                "neither": dict(nat_rate=0.08, rev_rate=0.97, keep_rate=0.08),
            }
            for sid in ("s0", "s1", "s2"):
                for sp in ("S1", "S2"):
                    _make_synthetic_e2_shard(d_x07 / f"e2_{sid}_{sp}_{sid}.npz", e2_spec, sid, f"{sp}_{sid}", grid_by_s[sid], meta_by_s[sid]["fact_table_sha256"], cell_behavior=b_x07)
            ok_x07, rep_x07 = verify_e2_set([d_x07], e2_spec, n_boot=200, check_gates=True)
            ar_x07 = rep_x07["seeds"]["s0"]["contrasts"]["d0"]["across_row_ctx_minus_wt"]
            assert ar_x07["joint_common_native"]["ci"][1] < 0.0 and ar_x07["joint_common_native"]["mcnemar_p"] < 0.05
            assert ok_x07 and rep_x07["verdict"]["verdict"] == "INCONCLUSIVE", (x07_name, rep_x07["verdict"])
            behav[x07_name] = rep_x07["verdict"]["verdict"]

        report["behavioral_and_stat_mutants"] = behav

        # 3. Structural, slot, reconstruction, iso, prose & identity mutants (26 distinct!)
        single_mutants = (
            ("missing_eot", "MISSING_EOT"),
            ("wrong_pred_pos", "BAD_PRED_POS"),
            ("filler_length_mismatch", "FILLER_LENGTH_MISMATCH"),
            ("row_suffix_mismatch", "BAD_PROMPT_SLOT"),
            ("row0_junk_country", "BAD_PROMPT_SLOT"),
            ("revoke_other_diff_mismatch", "BAD_REVOKE_DIFF"),
            ("v_old_eq_v_new", "BAD_FACT_TABLE"),
            ("s1_s2_overlap", "S1_S2_OVERLAP"),
            ("unbalanced_splits", "BAD_SPLIT_BALANCE"),
            ("unbalanced_corr_pos", "BAD_CORR_POS_BALANCE"),
            ("inconsistent_top1_lp", "INCONSISTENT_TOP1_LP"),
            ("non_ans_simplex_contradiction", "INCONSISTENT_TOP1_LP"),
            ("neg_top1", "INCONSISTENT_TOP1_LP"),
            ("below_pigeonhole_lp", "INCONSISTENT_TOP1_LP"),
            ("nan_lp", "NON_FINITE"),
            ("broken_fw_sum", "BROKEN_FW_SUM"),
            ("zero_digest", "BAD_DIGEST"),
            ("bad_model_tag", "BAD_MODEL_TAG"),
        )
        caught: dict[str, list[str]] = {}
        for bname, want_code in single_mutants:
            mp = _make_synthetic_e2_shard(
                root / f"m_{bname}" / "e2_s0_S1_s0.npz", e2_spec, "s0", "S1_s0", grid_by_s["s0"], meta_by_s["s0"]["fact_table_sha256"], bug_mode=bname
            )
            errs, _ = verify_e2_shard(mp, e2_spec)
            codes = sorted({c for c, _ in errs})
            assert want_code in codes, f"mutant {bname!r}: expected {want_code}, got {codes}"
            caught[bname] = codes

        # Counterfeit relabeled seed (`s0` facts stamped as `s1`) -> FACT_TABLE_MISMATCH!
        mp_relab = _make_synthetic_e2_shard(
            root / "m_relabel_seed" / "e2_s1_S1_s1.npz", e2_spec, "s1", "S1_s1", grid_by_s["s0"], meta_by_s["s0"]["fact_table_sha256"]
        )
        errs_rl, _ = verify_e2_shard(mp_relab, e2_spec)
        assert any(c == "FACT_TABLE_MISMATCH" for c, _ in errs_rl), errs_rl
        caught["relabeled_s0_as_s1"] = sorted({c for c, _ in errs_rl})

        # Set-level: row_prompt_mismatch (bypassing single-shard check with s0's valid table vs mutated buffer token)
        d_rpm = root / "m_row_prompt_mismatch"
        p1 = _make_synthetic_e2_shard(d_rpm / "e2_s0_S1_s0.npz", e2_spec, "s0", "S1_s0", grid_by_s["s0"], meta_by_s["s0"]["fact_table_sha256"])
        g_mod = {k: v.copy() for k, v in grid_by_s["s0"].items()}
        g_mod["prompt_ids"][0, :, :, :, 1] += 3  # changes leadBuffer token on both rows identically -> passes single-shard, caught cross-shard!
        _make_synthetic_e2_shard(d_rpm / "e2_s0_S2_s0.npz", e2_spec, "s0", "S2_s0", g_mod, meta_by_s["s0"]["fact_table_sha256"])
        ok_rpm, rep_rpm = verify_e2_set([d_rpm], e2_spec, n_boot=50)
        assert (not ok_rpm) and any(c == "ROW_PROMPT_MISMATCH" for c, _ in rep_rpm["set_errors"]), rep_rpm["set_errors"]
        caught["row_prompt_mismatch"] = sorted({c for c, _ in rep_rpm["set_errors"]})

        # Duplicate adapter weights & duplicate train seqs
        d_dw = root / "m_dup_weights"
        shw = sha256_bytes(b"cloned-adapter")
        _make_synthetic_e2_shard(d_dw / "e2_s0_S1_s0.npz", e2_spec, "s0", "S1_s0", grid_by_s["s0"], meta_by_s["s0"]["fact_table_sha256"], prov_override={"lora_merged_weights_sha256": shw})
        _make_synthetic_e2_shard(d_dw / "e2_s0_S2_s0.npz", e2_spec, "s0", "S2_s0", grid_by_s["s0"], meta_by_s["s0"]["fact_table_sha256"], prov_override={"lora_merged_weights_sha256": shw})
        ok_dw, rep_dw = verify_e2_set([d_dw], e2_spec, n_boot=50)
        assert (not ok_dw) and any(c == "DUPLICATE_ADAPTER_WEIGHTS" for c, _ in rep_dw["set_errors"])
        caught["duplicate_adapter_weights"] = sorted({c for c, _ in rep_dw["set_errors"]})

        d_dt = root / "m_dup_train"
        sht = sha256_bytes(b"cloned-train")
        _make_synthetic_e2_shard(d_dt / "e2_s0_S1_s0.npz", e2_spec, "s0", "S1_s0", grid_by_s["s0"], meta_by_s["s0"]["fact_table_sha256"], prov_override={"train_seqs_sha256": sht})
        _make_synthetic_e2_shard(d_dt / "e2_s0_S2_s0.npz", e2_spec, "s0", "S2_s0", grid_by_s["s0"], meta_by_s["s0"]["fact_table_sha256"], prov_override={"train_seqs_sha256": sht})
        ok_dt, rep_dt = verify_e2_set([d_dt], e2_spec, n_boot=50)
        assert (not ok_dt) and any(c == "DUPLICATE_TRAIN_SEQS" for c, _ in rep_dt["set_errors"])
        caught["duplicate_train_seqs"] = sorted({c for c, _ in rep_dt["set_errors"]})

        # Iso mutants: final mismatch, bad ckpt_steps, unequal rep lengths, iso answer_tokens mismatch,
        # plus E2-X09d (dup_rep_idx, oob_ckpt_idx, overlap_ckpt_rep_idx) & E2-X10b (rep_lt_ne_lo, rep_diff_at_end)!
        for ibug, want_c in (
            ("iso_final_mismatch", "ISO_PARITY_MISMATCH"),
            ("iso_ans_tokens_mismatch", "ISO_PARITY_MISMATCH"),
            ("bad_ckpt_steps", "BAD_ISO_SHARD"),
            ("unequal_rep_lens", "BAD_ISO_SHARD"),
            ("dup_rep_idx", "BAD_ISO_SHARD"),
            ("oob_ckpt_idx", "BAD_ISO_SHARD"),
            ("overlap_ckpt_rep_idx", "BAD_ISO_SHARD"),
            ("rep_lt_ne_lo", "BAD_ISO_SHARD"),
            ("rep_diff_at_end", "BAD_ISO_SHARD"),
        ):
            d_i = root / f"m_{ibug}"
            mp = _make_synthetic_e2_shard(d_i / "e2_s0_S1_s0.npz", e2_spec, "s0", "S1_s0", grid_by_s["s0"], meta_by_s["s0"]["fact_table_sha256"])
            _make_synthetic_iso_shard(d_i / "e2_iso_s0_S1_s0.npz", e2_spec, "s0", "S1_s0", mp, facts_by_s["s0"], wt.encode_ids, bug_mode=ibug)
            ok_i, rep_i = verify_e2_set([d_i], e2_spec, n_boot=50)
            all_codes = sorted({c for c, _ in rep_i["set_errors"]} | {c for errs in rep_i["per_shard_errors"].values() for c, _ in errs})
            assert (not ok_i) and want_c in all_codes, (ibug, all_codes)
            if ibug in ("rep_lt_ne_lo", "rep_diff_at_end"):
                assert (not rep_i["per_shard_errors"]) and any(c == "BAD_ISO_SHARD" for c, _ in rep_i["set_errors"]), (ibug, rep_i)
            caught[ibug] = all_codes

        # E2-X08a: check_pilot_gate=True MUST automatically enforce require_iso & require_prose even when not passed!
        d_x08a = root / "m_x08a_pilot_gate_missing_iso_prose"
        _make_synthetic_e2_shard(d_x08a / "e2_s0_base.npz", e2_spec, "s0", "base", grid_by_s["s0"], meta_by_s["s0"]["fact_table_sha256"])
        for sp in ("S1", "S2"):
            _make_synthetic_e2_shard(d_x08a / f"e2_s0_{sp}_s0.npz", e2_spec, "s0", f"{sp}_s0", grid_by_s["s0"], meta_by_s["s0"]["fact_table_sha256"])
        ok_x08a, rep_x08a = verify_e2_set([d_x08a], e2_spec, n_boot=50, check_pilot_gate=True)
        codes_x08a = sorted({c for c, _ in rep_x08a["set_errors"]})
        assert (not ok_x08a) and "MISSING_ISO" in codes_x08a and "BAD_PROSE_NLL" in codes_x08a, codes_x08a
        caught["E2_X08a_pilot_gate_enforces_iso_prose"] = codes_x08a

        # E2-X08b: multi-model trained-adapter set with require_prose=True MUST FAIL if "base" prose is missing!
        d_x08b = root / "m_x08b_missing_base_prose"
        for sp in ("S1", "S2"):
            mt = f"{sp}_s0"
            _make_synthetic_e2_shard(d_x08b / f"e2_s0_{mt}.npz", e2_spec, "s0", mt, grid_by_s["s0"], meta_by_s["s0"]["fact_table_sha256"])
            _make_synthetic_prose(d_x08b / f"e2_prose_{mt}.npz", e2_spec, mt, base_nll=2.42)
        ok_x08b, rep_x08b = verify_e2_set([d_x08b], e2_spec, n_boot=50, require_prose=True)
        codes_x08b = sorted({c for c, _ in rep_x08b["set_errors"]})
        assert (not ok_x08b) and "BAD_PROSE_NLL" in codes_x08b, codes_x08b
        caught["E2_X08b_missing_base_prose_multi_adapter"] = codes_x08b

        # E2-X08c: prose_is_external mismatch vs docs, negative pass1/2 NLL, out-of-range p_acc, AND cross-shard is_external mismatch!
        for pname, kw in (
            ("prose_nan", dict(bad_nan=True)),
            ("prose_cleared_external", dict(clear_ext=True)),
            ("E2_X08c_prose_ext_docs_mismatch", dict(mismatch_ext=True)),
            ("E2_X08c_prose_neg_pass_nll", dict(neg_pass_nll=True)),
            ("E2_X08c_prose_bad_acc", dict(bad_acc=True)),
        ):
            d_pn = root / f"m_{pname}"
            _make_synthetic_e2_shard(d_pn / "e2_s0_base.npz", e2_spec, "s0", "base", grid_by_s["s0"], meta_by_s["s0"]["fact_table_sha256"])
            _make_synthetic_prose(d_pn / "e2_prose_base.npz", e2_spec, "base", **kw)
            ok_pn, rep_pn = verify_e2_set([d_pn], e2_spec, n_boot=50, require_prose=True)
            all_codes = sorted({c for errs in rep_pn["per_shard_errors"].values() for c, _ in errs})
            assert (not ok_pn) and "BAD_PROSE_NLL" in all_codes, (pname, all_codes)
            caught[pname] = all_codes

        d_x08c_x = root / "m_x08c_cross_shard_prose_ext"
        _make_synthetic_e2_shard(d_x08c_x / "e2_s0_base.npz", e2_spec, "s0", "base", grid_by_s["s0"], meta_by_s["s0"]["fact_table_sha256"])
        _make_synthetic_e2_shard(d_x08c_x / "e2_s0_S1_s0.npz", e2_spec, "s0", "S1_s0", grid_by_s["s0"], meta_by_s["s0"]["fact_table_sha256"])
        _make_synthetic_prose(d_x08c_x / "e2_prose_base.npz", e2_spec, "base", base_nll=2.40)
        _make_synthetic_prose(d_x08c_x / "e2_prose_S1_s0.npz", e2_spec, "S1_s0", base_nll=2.42, alt_ext_order=True)
        ok_x08cx, rep_x08cx = verify_e2_set([d_x08c_x], e2_spec, n_boot=50, require_prose=True)
        codes_x08cx = sorted({c for c, _ in rep_x08cx["set_errors"]})
        assert (not ok_x08cx) and "PROSE_INPUT_MISMATCH" in codes_x08cx, codes_x08cx
        caught["E2_X08c_cross_shard_prose_ext_mismatch"] = codes_x08cx

        # E2-X09a: u_pos mismatched with corr_pos_id (early fact rendered with late Update: position!) -> BAD_REVOKE_DIFF!
        g_u = {k: v.copy() for k, v in grid_by_s["s0"].items()}
        i_early = int(np.where(g_u["corr_pos_id"] == 0)[0][0])
        f_flip = dict(facts_by_s["s0"][i_early], corr_pos="late")
        eot_id = int(e2_spec["eotTokenId"])
        for r in range(2):
            for c in (1, 2):
                for di, d_val in enumerate(g_u["depths"].tolist()):
                    seq_flip = [eot_id] + wt.encode_ids(e2_facts.render_eval_prompt(f_flip, r, c, d_val, e2_spec))
                    g_u["prompt_ids"][i_early, r, c, di, : len(seq_flip)] = seq_flip
        mp_u = _make_synthetic_e2_shard(root / "m_x09a_upos" / "e2_s0_S1_s0.npz", e2_spec, "s0", "S1_s0", g_u, meta_by_s["s0"]["fact_table_sha256"])
        errs_u, _ = verify_e2_shard(mp_u, e2_spec)
        codes_u = sorted({c for c, _ in errs_u})
        assert "BAD_REVOKE_DIFF" in codes_u, codes_u
        caught["E2_X09a_upos_corr_pos_mismatch"] = codes_u

        # E2-X09b: other_tids[i] swapped to another valid same-split entity from the 224 pool -> BAD_OTHER_POOL!
        g_o = {k: v.copy() for k, v in grid_by_s["s0"].items()}
        s1_same = np.where((g_o["fact_split"] == 0) & (g_o["other_same_split"] == 1))[0].tolist()
        ia, ib = s1_same[0], None
        for cand_b in s1_same[1:]:
            if (
                int(g_o["other_tids"][cand_b]) != int(g_o["other_tids"][ia])
                and int(g_o["other_tids"][cand_b]) != int(g_o["entity_tids"][ia])
                and int(g_o["other_tids"][ia]) != int(g_o["entity_tids"][cand_b])
            ):
                ib = cand_b
                break
        assert ib is not None
        g_o["other_tids"][ia], g_o["other_tids"][ib] = int(g_o["other_tids"][ib]), int(g_o["other_tids"][ia])
        for ix in (ia, ib):
            for r in range(2):
                for di, d_val in enumerate(g_o["depths"].tolist()):
                    u_pos = 13 if int(g_o["corr_pos_id"][ix]) == 0 else (18 + 5 * d_val)
                    g_o["prompt_ids"][ix, r, 2, di, u_pos] = int(g_o["other_tids"][ix])
        mp_o = _make_synthetic_e2_shard(root / "m_x09b_other_tids" / "e2_s0_S1_s0.npz", e2_spec, "s0", "S1_s0", g_o, meta_by_s["s0"]["fact_table_sha256"])
        errs_o, _ = verify_e2_shard(mp_o, e2_spec)
        codes_o = sorted({c for c, _ in errs_o})
        assert "BAD_OTHER_POOL" in codes_o, codes_o
        caught["E2_X09b_other_tids_swap"] = codes_o

        # E2-X09c: intermediate ckpt_merged_weights_sha256 collision across adapters -> DUPLICATE_ADAPTER_WEIGHTS!
        d_x09c = root / "m_x09c_inter_ckpt_collision"
        mp1 = _make_synthetic_e2_shard(d_x09c / "e2_s0_S1_s0.npz", e2_spec, "s0", "S1_s0", grid_by_s["s0"], meta_by_s["s0"]["fact_table_sha256"])
        mp2 = _make_synthetic_e2_shard(d_x09c / "e2_s0_S2_s0.npz", e2_spec, "s0", "S2_s0", grid_by_s["s0"], meta_by_s["s0"]["fact_table_sha256"])
        shared_inter_sha = sha256_bytes(b"colliding-intermediate-ckpt")
        _make_synthetic_iso_shard(d_x09c / "e2_iso_s0_S1_s0.npz", e2_spec, "s0", "S1_s0", mp1, facts_by_s["s0"], wt.encode_ids, ckpt_sha_override={1: shared_inter_sha})
        _make_synthetic_iso_shard(d_x09c / "e2_iso_s0_S2_s0.npz", e2_spec, "s0", "S2_s0", mp2, facts_by_s["s0"], wt.encode_ids, ckpt_sha_override={1: shared_inter_sha})
        ok_x09c, rep_x09c = verify_e2_set([d_x09c], e2_spec, n_boot=50)
        codes_x09c = sorted({c for c, _ in rep_x09c["set_errors"]})
        assert (not ok_x09c) and "DUPLICATE_ADAPTER_WEIGHTS" in codes_x09c, codes_x09c
        caught["E2_X09c_intermediate_ckpt_sha_collision"] = codes_x09c

        # Incomplete matrix under --require-complete
        ok_inc, rep_inc = verify_e2_set([d_dt], e2_spec, n_boot=50, require_complete=True)
        assert (not ok_inc) and any(c == "INCOMPLETE_MATRIX" for c, _ in rep_inc["set_errors"])
        caught["incomplete_matrix"] = sorted({c for c, _ in rep_inc["set_errors"]})

        report["structural_and_identity_mutants_caught"] = caught
        report["n_total_mutants_killed"] = len(caught) + len(behav)

    return report


def main(argv: list[str]) -> None:
    if "--selftest" in argv:
        info = selftest()
        print("e2_check selftest ok:", json.dumps(info))
        return

    verify_mode = False
    require_prose = False
    require_iso = False
    check_pilot_gate = False
    require_proceed = False
    check_gates = False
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
        elif argv[i] == "--require-iso":
            require_iso = True
            i += 1
        elif argv[i] == "--check-pilot-gate":
            check_pilot_gate = True
            i += 1
        elif argv[i] == "--require-proceed":
            require_proceed = True
            i += 1
        elif argv[i] == "--check-gates":
            check_gates = True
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
        e2_spec = e2_facts.load_e2_spec(spec_path)
        boot = int(e2_spec["gates"]["bootstrapResamples"]) if n_boot is None else n_boot
        ok, rep = verify_e2_set(
            pos,
            e2_spec,
            n_boot=boot,
            require_prose=require_prose,
            require_iso=require_iso,
            check_pilot_gate=check_pilot_gate,
            require_proceed=require_proceed,
            check_gates=check_gates,
            require_complete=require_complete,
            allow_small_n=allow_small_n,
        )
        print(format_e2_report(rep))
        sys.exit(0 if ok else 1)

    raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
