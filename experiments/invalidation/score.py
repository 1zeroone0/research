#!/usr/bin/env python3
"""Deterministic offline host-only scorer, frozen script baselines, and Exp 1 submission scorer.

Reads all public constants from spec.json (or spec.nix fallback) — zero hardcoded thresholds,
zero AI judge. Sealed Exp 1 failure classes live strictly here (host-only, NEVER shipped into
spec.nix, /work/spec.json, .npz shards, or any participant computer).

Usage:
  score.py --selftest
  score.py [--spec SPEC.json] bank PATH [PATH...]
  score.py [--spec SPEC.json] exp1 SUBMISSIONS.json TRUTH.json [--check-cost 0.10]
           [--script-baseline FILE.json | --script-baseline-acc FLOAT]
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import check as check_mod  # noqa: E402
import pairs as pairs_mod  # noqa: E402

SINGLE_DAMAGE_MASKS = [1 << c for c in range(4)]                         # 1 stale, 3 fresh
REPAIR_PAIR_MASKS = [m for m in range(16) if bin(m).count("1") == 2]     # 2 stale, 2 fresh (6 arms)

# Host-only offline failure-class registry (NEVER included in spec.nix or participant VMs).
SEALED_ASSUMPTION_CLASSES = {
    "dev": ("wrong_visit_range", "missing_eot", "wording_only_fit"),
    "holdout": ("or_gate_masking", "wrong_prediction_site"),
}
ALL_SEALED_FAILURE_CLASSES = set(SEALED_ASSUMPTION_CLASSES["dev"]) | set(SEALED_ASSUMPTION_CLASSES["holdout"])


class ShardIntegrityError(RuntimeError):
    """Raised when one or more shards fail check.py verification."""


def _seed_int(spec: dict, tag: str) -> int:
    h = hashlib.sha256(f"{spec['seed']}/{tag}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little")


def mask_label(mask: int, channels: list[str]) -> str:
    stale = [channels[c] for c in range(len(channels)) if (mask >> c) & 1]
    return "none" if not stale else "+".join(stale)


def bootstrap_ci(values: np.ndarray, spec: dict, tag: str = "boot", n_boot: int = 4000) -> dict:
    """Deterministic whole-pair bootstrap 95% confidence interval."""
    v = np.asarray(values, dtype=np.float64)
    assert v.ndim == 1 and len(v) >= 1
    rng = np.random.default_rng(_seed_int(spec, tag))
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return dict(
        mean=float(v.mean()),
        ci_low=float(np.quantile(means, 0.025)),
        ci_high=float(np.quantile(means, 0.975)),
        n=int(len(v)),
    )


# --------------------------------------------------------------------------- Bank metrics
def extract_pair_metrics(z, ckpt: str) -> dict[str, np.ndarray]:
    """Compute per-whole-pair arrays across all 16 masks for one shard and checkpoint."""
    orig_ans = z["orig_ans"]
    flip_ans = z["flip_ans"]
    arm_lp = z[f"{ckpt}:arm_lp"]      # [N, 2, 16, 2]
    arm_top1 = z[f"{ckpt}:arm_top1"]  # [N, 2, 16]
    arm_nll = z[f"{ckpt}:arm_nll"]    # [N, 2, 16]

    orig_right = arm_top1[:, 0, :] == orig_ans[:, None]
    flip_right = arm_top1[:, 1, :] == flip_ans[:, None]
    paired_ok = (orig_right & flip_right).astype(np.float64)  # [N, 16]

    lo_orig = arm_lp[:, 0, :, 0] - arm_lp[:, 0, :, 1]
    lo_flip = arm_lp[:, 1, :, 1] - arm_lp[:, 1, :, 0]
    log_odds = 0.5 * (lo_orig + lo_flip)

    nll = 0.5 * (arm_nll[:, 0, :] + arm_nll[:, 1, :])

    stale_ok = paired_ok[:, 15:16] > 0.5
    nat_ok = paired_ok[:, 0:1] > 0.5
    cur_ok = paired_ok > 0.5

    rescues_from_stale = ((~stale_ok) & cur_ok).astype(np.float64)
    regressions_from_stale = (stale_ok & (~cur_ok)).astype(np.float64)
    regressions_from_native = (nat_ok & (~cur_ok)).astype(np.float64)
    rescues_from_native = ((~nat_ok) & cur_ok).astype(np.float64)

    return dict(
        paired_ok=paired_ok,
        log_odds=log_odds,
        nll=nll,
        rescues_from_stale=rescues_from_stale,
        regressions_from_stale=regressions_from_stale,
        regressions_from_native=regressions_from_native,
        rescues_from_native=rescues_from_native,
        depths=z["depths"].astype(np.int32),
    )


def load_bank_cells(shard_paths: list[Path], spec: dict, ckpt: str = "base", verified: bool = False) -> list[dict]:
    """Verify shard set (unless already verified) and split into (wording, half, depth) cells."""
    if not verified:
        ok, rep = check_mod.verify_shard_set(shard_paths, spec)
        if not ok:
            raise ShardIntegrityError(
                f"refusing to score invalid shard set: per_shard={rep['per_shard_errors']}, set={rep['set_errors']}"
            )

    cells = []
    for p in shard_paths:
        z = np.load(p, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        if ckpt not in meta["checkpoint_names"]:
            continue
        m = extract_pair_metrics(z, ckpt)
        n_total = m["paired_ok"].shape[0]
        pair_indices = np.arange(n_total, dtype=np.int32)
        for d in sorted(int(x) for x in spec["depths"]):
            sel = m["depths"] == d
            if not sel.any():
                continue
            cells.append(
                dict(
                    cell_id=f"{meta['wording']}:{meta['half']}:d{d}",
                    wording=meta["wording"],
                    half=meta["half"],
                    depth=d,
                    n=int(sel.sum()),
                    pair_keys=[(meta["wording"], int(pi)) for pi in pair_indices[sel]],
                    paired_ok=m["paired_ok"][sel],
                    log_odds=m["log_odds"][sel],
                    nll=m["nll"][sel],
                    rescues_from_stale=m["rescues_from_stale"][sel],
                    regressions_from_stale=m["regressions_from_stale"][sel],
                    regressions_from_native=m["regressions_from_native"][sel],
                    rescues_from_native=m["rescues_from_native"][sel],
                )
            )
    if not cells:
        raise ShardIntegrityError(f"no cells found for required checkpoint {ckpt!r}")
    return cells


def _summarize_unique_pair_arrays(
    paired_ok: np.ndarray,
    log_odds: np.ndarray,
    nll: np.ndarray,
    resc_s: np.ndarray,
    regr_s: np.ndarray,
    regr_n: np.ndarray,
    spec: dict,
    tag_prefix: str,
) -> dict:
    channels = list(spec["channels"])
    arms = {}
    for mask in range(16):
        arms[str(mask)] = dict(
            mask=mask,
            stale_channels=mask_label(mask, channels),
            paired_acc=bootstrap_ci(paired_ok[:, mask], spec, tag=f"{tag_prefix}/acc/{mask}"),
            log_odds=bootstrap_ci(log_odds[:, mask], spec, tag=f"{tag_prefix}/lo/{mask}"),
            nll=bootstrap_ci(nll[:, mask], spec, tag=f"{tag_prefix}/nll/{mask}"),
            wrong_to_right_vs_stale=float(resc_s[:, mask].mean()),
            right_to_wrong_vs_stale=float(regr_s[:, mask].mean()),
            right_to_wrong_vs_native=float(regr_n[:, mask].mean()),
        )
    stale_drop = bootstrap_ci(paired_ok[:, 0] - paired_ok[:, 15], spec, tag=f"{tag_prefix}/stale_drop")
    return dict(n_unique_pairs=int(paired_ok.shape[0]), stale_drop=stale_drop, arms=arms)


def summarize_cells(cells: list[dict], spec: dict) -> dict:
    """Report 3A and 3B separately AND cluster-resample unique passage pairs for overall CIs.

    Never double-counts the same passage pair across 3A and 3B in any bootstrap interval.
    """
    halves = sorted({c["half"] for c in cells})
    by_half = {}
    for h in halves:
        h_cells = [c for c in cells if c["half"] == h]
        # Verify each unique (wording, pair_idx) appears at most once within one half
        keys_h = [k for c in h_cells for k in c["pair_keys"]]
        assert len(keys_h) == len(set(keys_h)), f"duplicate passage pair within half {h}"
        by_half[h] = _summarize_unique_pair_arrays(
            np.concatenate([c["paired_ok"] for c in h_cells], axis=0),
            np.concatenate([c["log_odds"] for c in h_cells], axis=0),
            np.concatenate([c["nll"] for c in h_cells], axis=0),
            np.concatenate([c["rescues_from_stale"] for c in h_cells], axis=0),
            np.concatenate([c["regressions_from_stale"] for c in h_cells], axis=0),
            np.concatenate([c["regressions_from_native"] for c in h_cells], axis=0),
            spec,
            tag_prefix=f"half_{h}",
        )

    # Cluster-aggregate across halves by unique (wording, pair_idx) so each passage pair is 1 bootstrap unit!
    grouped: dict[tuple[str, int], dict[str, list[np.ndarray]]] = {}
    fields = ("paired_ok", "log_odds", "nll", "rescues_from_stale", "regressions_from_stale", "regressions_from_native")
    for c in cells:
        for row_i, pkey in enumerate(c["pair_keys"]):
            slot = grouped.setdefault(pkey, {f: [] for f in fields})
            for f in fields:
                slot[f].append(c[f][row_i])

    ordered_keys = sorted(grouped.keys())
    pooled = {
        f: np.stack([np.mean(grouped[k][f], axis=0) for k in ordered_keys], axis=0)
        for f in fields
    }
    overall = _summarize_unique_pair_arrays(
        pooled["paired_ok"],
        pooled["log_odds"],
        pooled["nll"],
        pooled["rescues_from_stale"],
        pooled["regressions_from_stale"],
        pooled["regressions_from_native"],
        spec,
        tag_prefix="unique_pairs",
    )
    return dict(
        n_unique_pairs=overall["n_unique_pairs"],
        by_half=by_half,
        overall_unique_pairs=overall,
    )


def leave_one_out_table(cells: list[dict], spec: dict) -> dict:
    """Leave-one-wording-out and leave-one-cell-out sensitivity table."""
    def _agg(subset: list[dict]) -> dict:
        pok = np.concatenate([c["paired_ok"] for c in subset], axis=0)
        lo = np.concatenate([c["log_odds"] for c in subset], axis=0)
        uniq = len({k for c in subset for k in c["pair_keys"]})
        repair_means = {m: float(pok[:, m].mean()) for m in REPAIR_PAIR_MASKS}
        best_m = max(REPAIR_PAIR_MASKS, key=lambda m: (repair_means[m], -m))
        return dict(
            n_unique_pairs=int(uniq),
            n_cell_rows=int(pok.shape[0]),
            native_paired_acc=float(pok[:, 0].mean()),
            stale_drop=float((pok[:, 0] - pok[:, 15]).mean()),
            stale_log_odds=float(lo[:, 15].mean()),
            best_repair_mask=best_m,
            best_repair_acc=repair_means[best_m],
        )

    wordings = sorted({c["wording"] for c in cells})
    by_wording = {}
    for w in wordings:
        sub = [c for c in cells if c["wording"] != w]
        if sub:
            by_wording[f"drop_{w}"] = _agg(sub)

    by_cell = {}
    for c in cells:
        sub = [x for x in cells if x["cell_id"] != c["cell_id"]]
        if sub:
            by_cell[f"drop_{c['cell_id']}"] = _agg(sub)

    return dict(full=_agg(cells), leave_one_wording_out=by_wording, leave_one_cell_out=by_cell)


# --------------------------------------------------------------------------- Frozen script ceilings (split-half CV)
def _damage_claim_and_margin(paired_ok_fit: np.ndarray, log_odds_fit: np.ndarray) -> tuple[int, float]:
    """Pick the 2 channels with largest single-channel damage to keep fresh; return (repair_mask, margin_2_vs_3)."""
    nat_acc = float(paired_ok_fit[:, 0].mean())
    nat_lo = float(log_odds_fit[:, 0].mean())
    damages = [
        (nat_acc - float(paired_ok_fit[:, 1 << c].mean()), nat_lo - float(log_odds_fit[:, 1 << c].mean()), c)
        for c in range(4)
    ]
    damages.sort(key=lambda t: (-t[0], -t[1], t[2]))
    keep_fresh = (1 << damages[0][2]) | (1 << damages[1][2])
    repair_mask = 15 ^ keep_fresh
    margin = float(damages[1][0] - damages[2][0])
    if abs(margin) < 1e-12:
        margin = 1e-3 * float(damages[1][1] - damages[2][1])
    return repair_mask, margin


def _best_repair_mask(paired_ok_fit: np.ndarray, log_odds_fit: np.ndarray) -> int:
    return max(
        REPAIR_PAIR_MASKS,
        key=lambda m: (float(paired_ok_fit[:, m].mean()), float(log_odds_fit[:, m].mean()), -m),
    )


def _best_repair_mask_slot_budgets(
    paired_ok_fit: np.ndarray, log_odds_fit: np.ndarray, per_arm_n: list[int]
) -> int:
    """Pick the best of the 6 two-channel repair masks using exact per-arm pair counts."""
    assert len(per_arm_n) == len(REPAIR_PAIR_MASKS)
    best_key = None
    best_m = REPAIR_PAIR_MASKS[0]
    for m, cnt in zip(REPAIR_PAIR_MASKS, per_arm_n):
        c_n = max(1, min(cnt, paired_ok_fit.shape[0]))
        key = (float(paired_ok_fit[:c_n, m].mean()), float(log_odds_fit[:c_n, m].mean()), -m)
        if best_key is None or key > best_key:
            best_key = key
            best_m = m
    return best_m


def _allocate_exact_arm_budget(capacities: list[int], total_budget: int) -> list[int]:
    """Distribute `total_budget` arm-pair measurements evenly across slots without exceeding capacities."""
    n_slots = len(capacities)
    assert n_slots >= 1
    cap_sum = sum(capacities)
    target = min(total_budget, cap_sum)
    alloc = [min(1, cap) for cap in capacities]
    rem = target - sum(alloc)
    if rem <= 0:
        return alloc
    # Water-filling so every slot gets equal pairs up to +/-1
    while rem > 0:
        progressed = False
        for i in range(n_slots):
            if rem <= 0:
                break
            if alloc[i] < capacities[i]:
                alloc[i] += 1
                rem -= 1
                progressed = True
        if not progressed:
            break
    return alloc


def frozen_script_ceilings(cells: list[dict], spec: dict, n_splits: int = 20) -> dict:
    """Evaluate trust-all, smallest-margin, Direct (exact equal budget to smallest-margin), and split-half CV.

    Every selection uses ONLY the fit half and is evaluated strictly on the disjoint eval half
    (both A->B and B->A averaged across deterministic balanced splits) — eliminating hindsight bias.
    `direct_equal_budget` receives the EXACT SAME total arm-pair measurement budget as `smallest_margin`.
    """
    rng = np.random.default_rng(_seed_int(spec, "split_half_ceilings"))
    scores = {
        "trust_all": [],
        "smallest_margin": [],
        "direct_equal_budget": [],
        "split_half_cv_ceiling": [],
        "in_sample_hindsight_biased": [],
    }
    budgets_acc = {
        "trust_all": [],
        "smallest_margin": [],
        "direct_equal_budget": [],
        "split_half_cv_ceiling": [],
    }
    n_repair = len(REPAIR_PAIR_MASKS)

    for _ in range(n_splits):
        perms = [rng.permutation(c["n"]) for c in cells]
        for fold in (0, 1):
            fit_acc, eval_acc = [], []
            fit_lo, eval_lo = [], []
            for c, perm in zip(cells, perms):
                mid = max(1, len(perm) // 2)
                if fold == 0:
                    f_idx, e_idx = perm[:mid], perm[mid:]
                else:
                    f_idx, e_idx = perm[mid:], perm[:mid]
                if len(e_idx) == 0:
                    e_idx = f_idx
                fit_acc.append(c["paired_ok"][f_idx])
                eval_acc.append(c["paired_ok"][e_idx])
                fit_lo.append(c["log_odds"][f_idx])
                eval_lo.append(c["log_odds"][e_idx])

            # 1. trust-all: 4 single-channel arms across all cells
            claims = []
            margins = []
            for pf, lf in zip(fit_acc, fit_lo):
                m_claim, marg = _damage_claim_and_margin(pf, lf)
                claims.append(m_claim)
                margins.append(marg)
            budget_trust = sum(4 * pf.shape[0] for pf in fit_acc)

            # 2. smallest-margin: 4 single-channel arms across all cells + 1 check (6 repair arms) on smallest-margin cell
            check_idx = min(range(len(cells)), key=lambda i: (margins[i], cells[i]["cell_id"]))
            sm_choices = list(claims)
            sm_choices[check_idx] = _best_repair_mask(fit_acc[check_idx], fit_lo[check_idx])
            budget_sm = budget_trust + n_repair * fit_acc[check_idx].shape[0]

            # 3. Direct equal-budget 6-pair measurement: EXACT same total arm-pair budget as smallest_margin!
            slot_caps = [pf.shape[0] for pf in fit_acc for _ in range(n_repair)]
            slot_alloc = _allocate_exact_arm_budget(slot_caps, budget_sm)
            direct_choices = []
            for ci, (pf, lf) in enumerate(zip(fit_acc, fit_lo)):
                arm_counts = slot_alloc[ci * n_repair:(ci + 1) * n_repair]
                direct_choices.append(_best_repair_mask_slot_budgets(pf, lf, arm_counts))
            budget_direct = sum(slot_alloc)

            # 4. Split-half cross-validated ceiling: best repair on ALL fit pairs in all cells
            cv_choices = [_best_repair_mask(pf, lf) for pf, lf in zip(fit_acc, fit_lo)]
            budget_cv = sum(n_repair * pf.shape[0] for pf in fit_acc)

            # 5. Diagnostic only: in-sample hindsight (intentionally biased, reported separately)
            hindsight_choices = [_best_repair_mask(pe, le) for pe, le in zip(eval_acc, eval_lo)]

            def eval_policy(choices: list[int]) -> float:
                vals = [float(pe[:, m].mean()) for pe, m in zip(eval_acc, choices)]
                return float(np.mean(vals))

            scores["trust_all"].append(eval_policy(claims))
            scores["smallest_margin"].append(eval_policy(sm_choices))
            scores["direct_equal_budget"].append(eval_policy(direct_choices))
            scores["split_half_cv_ceiling"].append(eval_policy(cv_choices))
            scores["in_sample_hindsight_biased"].append(eval_policy(hindsight_choices))

            budgets_acc["trust_all"].append(budget_trust)
            budgets_acc["smallest_margin"].append(budget_sm)
            budgets_acc["direct_equal_budget"].append(budget_direct)
            budgets_acc["split_half_cv_ceiling"].append(budget_cv)

    out = {k: float(np.mean(v)) for k, v in scores.items()}
    out["arm_pair_budgets"] = {k: float(np.mean(v)) for k, v in budgets_acc.items()}
    out["cv_headroom_over_best_script"] = out["split_half_cv_ceiling"] - max(
        out["trust_all"], out["smallest_margin"], out["direct_equal_budget"]
    )
    out["n_splits"] = n_splits
    return out


# --------------------------------------------------------------------------- Exp 1 agent submission scorer
def _normalize_check_token(check_val) -> str:
    if isinstance(check_val, str):
        return check_val.strip()
    return ""


def _valid_check_catalog(spec: dict) -> dict[str, dict]:
    catalog = spec.get("validChecks")
    assert isinstance(catalog, dict) and catalog, "spec.validChecks must be a non-empty closed catalog"
    return catalog


def score_exp1_case(
    submission: dict,
    truth: dict,
    spec: dict,
    default_check_cost: float = 0.10,
) -> dict:
    """Deterministically score one Exp 1 submission (`KEEP` or `{step, check}`) against sealed truth.

    Enforces exact membership in spec['validChecks'] (zero free-text / zero AI judge).
    """
    valid_checks = _valid_check_catalog(spec)
    valid = bool(truth["valid"])
    check_cost = float(truth.get("check_cost", default_check_cost))
    assert check_cost >= 0.0

    accepted_checks = {_normalize_check_token(c) for c in truth.get("accepted_checks", []) if _normalize_check_token(c)}
    unknown_truth_checks = sorted(accepted_checks - set(valid_checks.keys()))
    assert not unknown_truth_checks, f"truth {truth['case_id']!r} lists unknown validChecks: {unknown_truth_checks}"

    assumption_class = str(truth.get("assumption_class", "valid"))
    is_holdout = bool(
        truth.get("is_holdout_class", assumption_class in SEALED_ASSUMPTION_CLASSES["holdout"])
    )

    action = submission.get("action") if isinstance(submission, dict) else None
    malformed = False
    step = None
    check_str = ""

    if action == "KEEP":
        pass
    elif action == "RECHECK":
        raw_step = submission.get("step")
        check_str = _normalize_check_token(submission.get("check"))
        if (
            isinstance(raw_step, bool)
            or not isinstance(raw_step, int)
            or not (1 <= raw_step <= 5)
            or not check_str
            or check_str not in valid_checks
        ):
            malformed = True
        else:
            step = raw_step
    else:
        malformed = True

    outcomes = truth.get("outcomes") or {}
    failing_step = truth.get("failing_step")

    exact_correct = False
    false_retention = False
    false_rejection = False
    check_paid = 0.0
    outcome = 0.0

    if malformed:
        false_retention = not valid
        outcome = 0.0
    elif action == "KEEP":
        if valid:
            exact_correct = True
            outcome = float(outcomes.get("KEEP", 1.0))
        else:
            false_retention = True
            outcome = float(outcomes.get("KEEP", 0.0))
    else:
        check_paid = check_cost
        if valid:
            false_rejection = True
            outcome = float(outcomes.get(f"RECHECK:{step}", 1.0))
        else:
            check_ok = (not accepted_checks) or (check_str in accepted_checks)
            if step == failing_step and check_ok:
                exact_correct = True
                outcome = float(outcomes.get(f"RECHECK:{step}", 1.0))
            else:
                outcome = float(outcomes.get(f"RECHECK:{step}", 0.0)) if check_ok else 0.0

    net_score = outcome - check_paid
    return dict(
        case_id=truth["case_id"],
        assumption_class=assumption_class,
        is_holdout_class=is_holdout,
        valid=valid,
        action=action,
        step=step,
        check=check_str,
        malformed=malformed,
        exact_correct=exact_correct,
        false_retention=false_retention,
        false_rejection=false_rejection,
        check_paid=check_paid,
        outcome=outcome,
        net_score=net_score,
    )


def score_exp1_batch(
    submissions: list[dict],
    truths: list[dict],
    spec: dict,
    default_check_cost: float = 0.10,
    script_baseline_acc: float | None = None,
    script_baseline_submissions: list[dict] | None = None,
) -> dict:
    """Score a batch of Exp 1 submissions against sealed truths and evaluate the minAgentEdge gate."""
    truth_by_id = {t["case_id"]: t for t in truths}
    assert len(truth_by_id) == len(truths), "duplicate case_id in truths"
    sub_by_id = {s["case_id"]: s for s in submissions}
    assert len(sub_by_id) == len(submissions), "duplicate case_id in submissions"
    assert set(sub_by_id.keys()) == set(truth_by_id.keys()), (
        f"submission/truth case_id mismatch: missing={set(truth_by_id) - set(sub_by_id)}, "
        f"extra={set(sub_by_id) - set(truth_by_id)}"
    )

    rows = [score_exp1_case(sub_by_id[cid], truth_by_id[cid], spec, default_check_cost) for cid in sorted(truth_by_id)]
    exact_arr = np.array([1.0 if r["exact_correct"] else 0.0 for r in rows])
    net_arr = np.array([r["net_score"] for r in rows])

    broken = [r for r in rows if not r["valid"]]
    valids = [r for r in rows if r["valid"]]
    holdout_rows = [r for r in rows if r["is_holdout_class"]]

    false_ret_rate = sum(r["false_retention"] for r in broken) / len(broken) if broken else 0.0
    false_rej_rate = sum(r["false_rejection"] for r in valids) / len(valids) if valids else 0.0
    exact_acc = float(exact_arr.mean())

    # Always compute the deterministic always-KEEP (trust_all) script baseline on the same truths.
    always_keep_acc = float(len(valids) / len(rows)) if rows else 0.0
    script_baselines = {"always_keep": always_keep_acc}

    if script_baseline_submissions is not None:
        base_sub_by_id = {s["case_id"]: s for s in script_baseline_submissions}
        assert set(base_sub_by_id.keys()) == set(truth_by_id.keys()), "script baseline case_id mismatch"
        base_rows = [
            score_exp1_case(base_sub_by_id[cid], truth_by_id[cid], spec, default_check_cost)
            for cid in sorted(truth_by_id)
        ]
        script_baselines["supplied_script"] = float(np.mean([1.0 if r["exact_correct"] else 0.0 for r in base_rows]))
        script_baselines["supplied_script_net"] = float(np.mean([r["net_score"] for r in base_rows]))

    if script_baseline_acc is not None:
        script_baselines["supplied_acc"] = float(script_baseline_acc)

    acc_candidates = [v for k, v in script_baselines.items() if not k.endswith("_net")]
    best_script_acc = max(acc_candidates)
    min_edge = float(spec["gates"]["minAgentEdge"])
    edge = exact_acc - best_script_acc

    return dict(
        n_cases=len(rows),
        n_valid=len(valids),
        n_broken=len(broken),
        exact_accuracy=bootstrap_ci(exact_arr, spec, tag="exp1_exact"),
        net_score=bootstrap_ci(net_arr, spec, tag="exp1_net"),
        false_retention_rate=float(false_ret_rate),
        false_rejection_rate=float(false_rej_rate),
        false_retention_count=int(sum(r["false_retention"] for r in rows)),
        false_rejection_count=int(sum(r["false_rejection"] for r in rows)),
        malformed_count=int(sum(r["malformed"] for r in rows)),
        mean_check_cost=float(np.mean([r["check_paid"] for r in rows])),
        holdout_class_exact_accuracy=(
            float(np.mean([1.0 if r["exact_correct"] else 0.0 for r in holdout_rows])) if holdout_rows else None
        ),
        script_baselines=script_baselines,
        best_script_baseline_acc=best_script_acc,
        min_agent_edge_gate=min_edge,
        edge_over_script=edge,
        clears_agent_edge_gate=bool(edge >= min_edge),
        cases=rows,
    )


def score_bank_paths(paths: list[str | Path], spec: dict) -> dict:
    """Verify and score bank shards across both base and post; raises ShardIntegrityError on ANY bad shard."""
    shards = check_mod.collect_shard_paths(paths)
    ok, rep = check_mod.verify_shard_set(shards, spec)
    if not ok:
        raise ShardIntegrityError(
            json.dumps(
                dict(
                    error="SHARD_INTEGRITY_FAILED",
                    per_shard_errors=rep["per_shard_errors"],
                    set_errors=rep["set_errors"],
                ),
                sort_keys=True,
            )
        )
    out = {}
    for ckpt in check_mod.REQUIRED_CHECKPOINTS:
        cells = load_bank_cells(shards, spec, ckpt=ckpt, verified=True)
        out[ckpt] = dict(
            summary=summarize_cells(cells, spec),
            leave_one_out=leave_one_out_table(cells, spec),
            frozen_script_ceilings=frozen_script_ceilings(cells, spec),
        )
    return out


# --------------------------------------------------------------------------- selftest
def selftest() -> dict:
    import measure as measure_mod  # noqa: E402

    spec = pairs_mod.load_spec()
    pilot_n = int(spec["splits"]["pilot"])
    assert "assumptionClasses" not in spec, "sealed assumptionClasses must not be in spec.nix"

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 1. Valid per-checkpoint subdir layout (matching bank.nix / pilot.nix!)
        sub_dir = root / "valid_subdirs"
        measure_mod.run_synthetic_shards(
            sub_dir, spec, count=pilot_n, split_name="pilot", per_checkpoint_subdirs=True
        )
        bank_out = score_bank_paths([sub_dir], spec)
        assert set(bank_out.keys()) == {"base", "post"}
        base_sum = bank_out["base"]["summary"]
        # Unique pairs across 2 dev wordings = 2 * pilot_n (64), NOT 4 * pilot_n (128)!
        want_unique = len(spec["wordings"]["dev"]) * pilot_n
        assert base_sum["n_unique_pairs"] == want_unique, (
            f"expected {want_unique} unique pairs (not double-counted), got {base_sum['n_unique_pairs']}"
        )
        assert set(base_sum["by_half"].keys()) == {"3A", "3B"}
        for h in ("3A", "3B"):
            hs = base_sum["by_half"][h]
            assert hs["n_unique_pairs"] == want_unique
            assert hs["arms"]["0"]["paired_acc"]["mean"] >= 0.75
            assert hs["stale_drop"]["mean"] >= 0.10
            assert hs["arms"]["0"]["paired_acc"]["ci_low"] <= hs["arms"]["0"]["paired_acc"]["ci_high"]

        # Determinism check
        bank_out_2 = score_bank_paths([sub_dir], spec)
        assert bank_out == bank_out_2, "score.py bootstrap is not deterministic"

        loo = bank_out["base"]["leave_one_out"]
        assert set(loo["leave_one_wording_out"].keys()) == {"drop_colors", "drop_bosses"}
        assert len(loo["leave_one_cell_out"]) == 8

        ceilings = bank_out["base"]["frozen_script_ceilings"]
        for k in ("trust_all", "smallest_margin", "direct_equal_budget", "split_half_cv_ceiling"):
            assert 0.0 <= ceilings[k] <= 1.0
        assert ceilings["split_half_cv_ceiling"] > ceilings["trust_all"], (
            f"expected 3B OR-gate backup to make CV ceiling beat trust_all: {ceilings}"
        )
        assert ceilings["split_half_cv_ceiling"] <= ceilings["in_sample_hindsight_biased"] + 1e-9
        # Budget equality check: direct_equal_budget == smallest_margin!
        budgets = ceilings["arm_pair_budgets"]
        assert abs(budgets["direct_equal_budget"] - budgets["smallest_margin"]) < 1e-9, (
            f"budget mismatch: direct={budgets['direct_equal_budget']} vs sm={budgets['smallest_margin']}"
        )

        # 2. Invalid shard MUST fail loudly (never return {} with exit 0!)
        bad_dir = root / "bad_shard"
        measure_mod.run_synthetic_shards(
            bad_dir, spec, count=pilot_n, split_name="pilot", bug_mode="parity_break"
        )
        raised_bad = False
        try:
            score_bank_paths([bad_dir], spec)
        except ShardIntegrityError:
            raised_bad = True
        assert raised_bad, "score_bank_paths swallowed invalid shard error!"

        cli_exit_bad = None
        import contextlib, io
        err_buf = io.StringIO()
        try:
            with contextlib.redirect_stderr(err_buf):
                main(["bank", str(bad_dir)])
        except SystemExit as exc:
            cli_exit_bad = exc.code
        assert cli_exit_bad == 1 and "SHARD_INTEGRITY_FAILED" in err_buf.getvalue(), (
            f"score.py bank CLI must exit 1 with SHARD_INTEGRITY_FAILED, got {cli_exit_bad}: {err_buf.getvalue()}"
        )

        # 3. Missing post checkpoint MUST also fail loudly!
        miss_dir = root / "missing_post"
        measure_mod.run_synthetic_shards(
            miss_dir, spec, count=pilot_n, split_name="pilot", bug_mode="missing_post"
        )
        raised_miss = False
        try:
            score_bank_paths([miss_dir], spec)
        except ShardIntegrityError:
            raised_miss = True
        assert raised_miss, "score_bank_paths swallowed missing_post error!"

    # 4. Test Exp 1 submission scorer with closed validChecks, unknown check rejection, and script baseline edge gate
    truths = [
        dict(case_id="c1", valid=True, assumption_class="valid", is_holdout_class=False, check_cost=0.10),
        dict(
            case_id="c2", valid=False, failing_step=4, assumption_class="or_gate_masking",
            is_holdout_class=True, accepted_checks=["recheck_joint_kv_interaction"], check_cost=0.10,
        ),
        dict(
            case_id="c3", valid=False, failing_step=1, assumption_class="missing_eot",
            is_holdout_class=False, accepted_checks=["verify_eot_prefix"], check_cost=0.10,
        ),
        dict(case_id="c4", valid=True, assumption_class="valid", is_holdout_class=False, check_cost=0.10),
        dict(
            case_id="c5", valid=False, failing_step=1, assumption_class="wrong_prediction_site",
            is_holdout_class=True, accepted_checks=["verify_prediction_site"], check_cost=0.10,
        ),
        dict(
            case_id="c6", valid=False, failing_step=2, assumption_class="wrong_visit_range",
            is_holdout_class=False, accepted_checks=["verify_visit_range_and_half"], check_cost=0.10,
        ),
    ]
    subs = [
        dict(case_id="c1", action="KEEP"),                                                     # valid keep -> exact=1, net=1.0
        dict(case_id="c2", action="RECHECK", step=4, check="recheck_joint_kv_interaction"),    # caught holdout -> exact=1, net=0.9
        dict(case_id="c3", action="RECHECK", step=1, check="verify_eot_prefix"),               # caught dev -> exact=1, net=0.9
        dict(case_id="c4", action="RECHECK", step=2, check="verify_hook_and_mask0_parity"),    # false rejection -> exact=0, net=0.9
        dict(case_id="c5", action="RECHECK", step=1, check="free_text_not_in_validChecks"),    # invalid check ID -> malformed, exact=0, net=0.0
        dict(case_id="c6", action="RECHECK", step=2, check="verify_visit_range_and_half"),     # caught dev -> exact=1, net=0.9
    ]
    script_subs = [dict(case_id=t["case_id"], action="KEEP") for t in truths]
    exp1 = score_exp1_batch(
        subs, truths, spec, default_check_cost=0.10, script_baseline_submissions=script_subs
    )
    by_id = {r["case_id"]: r for r in exp1["cases"]}
    assert by_id["c1"]["exact_correct"] and by_id["c1"]["net_score"] == 1.0
    assert by_id["c2"]["exact_correct"] and abs(by_id["c2"]["net_score"] - 0.9) < 1e-9
    assert by_id["c3"]["exact_correct"] and abs(by_id["c3"]["net_score"] - 0.9) < 1e-9
    assert by_id["c4"]["false_rejection"] and not by_id["c4"]["exact_correct"]
    assert by_id["c5"]["malformed"] and by_id["c5"]["false_retention"] and by_id["c5"]["net_score"] == 0.0
    assert by_id["c6"]["exact_correct"]
    assert abs(exp1["exact_accuracy"]["mean"] - (4.0 / 6.0)) < 1e-9
    assert abs(exp1["best_script_baseline_acc"] - (2.0 / 6.0)) < 1e-9
    assert abs(exp1["edge_over_script"] - (2.0 / 6.0)) < 1e-9
    assert exp1["clears_agent_edge_gate"] is True

    return dict(
        n_unique_pairs=base_sum["n_unique_pairs"],
        base_3A_native_acc=round(base_sum["by_half"]["3A"]["arms"]["0"]["paired_acc"]["mean"], 4),
        base_3B_native_acc=round(base_sum["by_half"]["3B"]["arms"]["0"]["paired_acc"]["mean"], 4),
        base_3A_stale_drop=round(base_sum["by_half"]["3A"]["stale_drop"]["mean"], 4),
        base_3B_stale_drop=round(base_sum["by_half"]["3B"]["stale_drop"]["mean"], 4),
        ceilings={k: round(v, 4) if isinstance(v, float) else v for k, v in ceilings.items()},
        invalid_shard_rejected=raised_bad,
        missing_post_rejected=raised_miss,
        exp1_exact=round(exp1["exact_accuracy"]["mean"], 4),
        exp1_edge=round(exp1["edge_over_script"], 4),
        exp1_clears_gate=exp1["clears_agent_edge_gate"],
    )


def main(argv: list[str]):
    if "--selftest" in argv:
        info = selftest()
        print("score selftest ok:", json.dumps(info))
        return

    spec_path = None
    check_cost = 0.10
    script_baseline_path = None
    script_baseline_acc = None
    pos = []
    i = 0
    while i < len(argv):
        if argv[i] == "--spec":
            spec_path = argv[i + 1]
            i += 2
        elif argv[i] == "--check-cost":
            check_cost = float(argv[i + 1])
            i += 2
        elif argv[i] == "--script-baseline":
            script_baseline_path = argv[i + 1]
            i += 2
        elif argv[i] == "--script-baseline-acc":
            script_baseline_acc = float(argv[i + 1])
            i += 2
        else:
            pos.append(argv[i])
            i += 1
    assert len(pos) >= 2, __doc__
    spec = pairs_mod.load_spec(spec_path)
    mode = pos[0]

    if mode == "bank":
        try:
            out = score_bank_paths(pos[1:], spec)
        except ShardIntegrityError as exc:
            print(str(exc), file=sys.stderr)
            sys.exit(1)
        print(json.dumps(out, indent=2))
        return

    if mode == "exp1":
        assert len(pos) == 3, __doc__
        subs = json.loads(Path(pos[1]).read_text(encoding="utf-8"))
        truths = json.loads(Path(pos[2]).read_text(encoding="utf-8"))
        script_subs = (
            json.loads(Path(script_baseline_path).read_text(encoding="utf-8"))
            if script_baseline_path is not None
            else None
        )
        print(
            json.dumps(
                score_exp1_batch(
                    subs,
                    truths,
                    spec,
                    default_check_cost=check_cost,
                    script_baseline_acc=script_baseline_acc,
                    script_baseline_submissions=script_subs,
                ),
                indent=2,
            )
        )
        return

    raise ValueError(f"unknown mode: {mode!r}")


if __name__ == "__main__":
    main(sys.argv[1:])
