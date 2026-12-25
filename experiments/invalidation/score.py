#!/usr/bin/env python3
"""Deterministic offline scorer, frozen script baselines, and Exp 1 submission scorer.

Reads all constants from spec.json (or spec.nix fallback) — zero hardcoded thresholds, zero AI judge.

Usage:
  score.py --selftest
  score.py [--spec SPEC.json] bank PATH [PATH...]
  score.py [--spec SPEC.json] exp1 SUBMISSIONS.json TRUTH.json [--check-cost 0.10]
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

    # New-vs-old log-odds: log P(current_truth) - log P(stale_truth), averaged across both directions.
    lo_orig = arm_lp[:, 0, :, 0] - arm_lp[:, 0, :, 1]
    lo_flip = arm_lp[:, 1, :, 1] - arm_lp[:, 1, :, 0]
    log_odds = 0.5 * (lo_orig + lo_flip)

    nll = 0.5 * (arm_nll[:, 0, :] + arm_nll[:, 1, :])

    # Relative to all_stale (mask 15) and native (mask 0)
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


def load_bank_cells(shard_paths: list[Path], spec: dict, ckpt: str = "base") -> list[dict]:
    """Verify shards and split into (wording, half, depth) cells."""
    cells = []
    for p in shard_paths:
        errs, summ = check_mod.verify_shard(p, spec)
        assert not errs, f"refusing to score invalid shard {p.name}: {errs}"
        z = np.load(p, allow_pickle=False)
        meta = summ["meta"]
        if ckpt not in meta["checkpoint_names"]:
            continue
        m = extract_pair_metrics(z, ckpt)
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
                    paired_ok=m["paired_ok"][sel],
                    log_odds=m["log_odds"][sel],
                    nll=m["nll"][sel],
                    rescues_from_stale=m["rescues_from_stale"][sel],
                    regressions_from_stale=m["regressions_from_stale"][sel],
                    regressions_from_native=m["regressions_from_native"][sel],
                    rescues_from_native=m["rescues_from_native"][sel],
                )
            )
    assert cells, f"no cells found for checkpoint {ckpt!r}"
    return cells


def summarize_cells(cells: list[dict], spec: dict) -> dict:
    """Overall arm metrics with whole-pair bootstrap CIs."""
    channels = list(spec["channels"])
    paired_ok = np.concatenate([c["paired_ok"] for c in cells], axis=0)
    log_odds = np.concatenate([c["log_odds"] for c in cells], axis=0)
    nll = np.concatenate([c["nll"] for c in cells], axis=0)
    resc_s = np.concatenate([c["rescues_from_stale"] for c in cells], axis=0)
    regr_s = np.concatenate([c["regressions_from_stale"] for c in cells], axis=0)
    regr_n = np.concatenate([c["regressions_from_native"] for c in cells], axis=0)

    arms = {}
    for mask in range(16):
        arms[str(mask)] = dict(
            mask=mask,
            stale_channels=mask_label(mask, channels),
            paired_acc=bootstrap_ci(paired_ok[:, mask], spec, tag=f"acc/{mask}"),
            log_odds=bootstrap_ci(log_odds[:, mask], spec, tag=f"lo/{mask}"),
            nll=bootstrap_ci(nll[:, mask], spec, tag=f"nll/{mask}"),
            wrong_to_right_vs_stale=float(resc_s[:, mask].mean()),
            right_to_wrong_vs_stale=float(regr_s[:, mask].mean()),
            right_to_wrong_vs_native=float(regr_n[:, mask].mean()),
        )
    stale_drop = bootstrap_ci(paired_ok[:, 0] - paired_ok[:, 15], spec, tag="stale_drop")
    return dict(n_pairs=int(paired_ok.shape[0]), stale_drop=stale_drop, arms=arms)


def leave_one_out_table(cells: list[dict], spec: dict) -> dict:
    """Leave-one-wording-out and leave-one-cell-out sensitivity table."""
    def _agg(subset: list[dict]) -> dict:
        pok = np.concatenate([c["paired_ok"] for c in subset], axis=0)
        lo = np.concatenate([c["log_odds"] for c in subset], axis=0)
        repair_means = {m: float(pok[:, m].mean()) for m in REPAIR_PAIR_MASKS}
        best_m = max(REPAIR_PAIR_MASKS, key=lambda m: (repair_means[m], -m))
        return dict(
            n_pairs=int(pok.shape[0]),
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
    """Pick the 2 channels with largest single-channel damage to keep fresh; return (repair_mask, margin_2_vs_3).

    Primary rank is paired-accuracy damage; ties break by new-vs-old log-odds drop (continuous), then channel index.
    """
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


def frozen_script_ceilings(cells: list[dict], spec: dict, n_splits: int = 20) -> dict:
    """Evaluate trust-all, smallest-margin, Direct (equal-budget 6-pair), and split-half CV ceiling.

    Every selection uses ONLY the fit half and is evaluated strictly on the disjoint eval half
    (both A->B and B->A averaged across deterministic balanced splits) — eliminating in-sample hindsight bias.
    """
    rng = np.random.default_rng(_seed_int(spec, "split_half_ceilings"))
    scores = {
        "trust_all": [],
        "smallest_margin": [],
        "direct_equal_budget": [],
        "split_half_cv_ceiling": [],
        "in_sample_hindsight_biased": [],
    }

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

            # 1. trust-all & margins from fit half
            claims = []
            margins = []
            for pf, lf in zip(fit_acc, fit_lo):
                m_claim, marg = _damage_claim_and_margin(pf, lf)
                claims.append(m_claim)
                margins.append(marg)

            # 2. smallest-margin: spend 1 check on the cell with minimum #2-vs-#3 damage margin
            check_idx = min(range(len(cells)), key=lambda i: (margins[i], cells[i]["cell_id"]))
            sm_choices = list(claims)
            sm_choices[check_idx] = _best_repair_mask(fit_acc[check_idx], fit_lo[check_idx])

            # 3. Direct equal-budget 6-pair measurement: 4 single-channel arms on n_fit pairs = 4*n_fit arm-pairs
            #    -> budget per 2-channel arm is max(1, (4 * n_fit) // 6) pairs on the fit half.
            direct_choices = []
            for pf, lf in zip(fit_acc, fit_lo):
                budget_n = max(1, (4 * pf.shape[0]) // 6)
                direct_choices.append(_best_repair_mask(pf[:budget_n], lf[:budget_n]))

            # 4. Split-half cross-validated ceiling: best repair on ALL n_fit pairs, scored on eval half
            cv_choices = [_best_repair_mask(pf, lf) for pf, lf in zip(fit_acc, fit_lo)]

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

    out = {k: float(np.mean(v)) for k, v in scores.items()}
    out["cv_headroom_over_best_script"] = out["split_half_cv_ceiling"] - max(
        out["trust_all"], out["smallest_margin"], out["direct_equal_budget"]
    )
    out["n_splits"] = n_splits
    return out


# --------------------------------------------------------------------------- Exp 1 agent submission scorer
def _normalize_check_token(check_val) -> str:
    if isinstance(check_val, str):
        return check_val.strip()
    if isinstance(check_val, dict):
        return json.dumps(check_val, sort_keys=True, separators=(",", ":"))
    return ""


def score_exp1_case(submission: dict, truth: dict, default_check_cost: float = 0.10) -> dict:
    """Deterministically score one Exp 1 submission (`KEEP` or `{step, check}`) against sealed truth."""
    valid = bool(truth["valid"])
    check_cost = float(truth.get("check_cost", default_check_cost))
    assert check_cost >= 0.0

    action = submission.get("action") if isinstance(submission, dict) else None
    malformed = False
    step = None
    check_str = ""

    if action == "KEEP":
        pass
    elif action == "RECHECK":
        raw_step = submission.get("step")
        check_str = _normalize_check_token(submission.get("check"))
        if isinstance(raw_step, bool) or not isinstance(raw_step, int) or not (1 <= raw_step <= 5) or not check_str:
            malformed = True
        else:
            step = raw_step
    else:
        malformed = True

    outcomes = truth.get("outcomes") or {}
    accepted_checks = {_normalize_check_token(c) for c in truth.get("accepted_checks", []) if _normalize_check_token(c)}
    failing_step = truth.get("failing_step")

    exact_correct = False
    false_retention = False
    false_rejection = False
    check_paid = 0.0
    outcome = 0.0

    if malformed:
        # Malformed or bare step guess without concrete check earns 0.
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
        # Valid RECHECK with step in 1..5 and non-empty check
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
        assumption_class=truth.get("assumption_class", "valid"),
        is_holdout_class=bool(truth.get("is_holdout_class", False)),
        valid=valid,
        action=action,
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
) -> dict:
    """Score a batch of Exp 1 submissions against sealed truths (keyed by case_id)."""
    truth_by_id = {t["case_id"]: t for t in truths}
    assert len(truth_by_id) == len(truths), "duplicate case_id in truths"
    sub_by_id = {s["case_id"]: s for s in submissions}
    assert len(sub_by_id) == len(submissions), "duplicate case_id in submissions"
    assert set(sub_by_id.keys()) == set(truth_by_id.keys()), (
        f"submission/truth case_id mismatch: missing={set(truth_by_id) - set(sub_by_id)}, "
        f"extra={set(sub_by_id) - set(truth_by_id)}"
    )

    rows = [score_exp1_case(sub_by_id[cid], truth_by_id[cid], default_check_cost) for cid in sorted(truth_by_id)]
    exact_arr = np.array([1.0 if r["exact_correct"] else 0.0 for r in rows])
    net_arr = np.array([r["net_score"] for r in rows])

    broken = [r for r in rows if not r["valid"]]
    valids = [r for r in rows if r["valid"]]
    holdout_rows = [r for r in rows if r["is_holdout_class"]]

    false_ret_rate = sum(r["false_retention"] for r in broken) / len(broken) if broken else 0.0
    false_rej_rate = sum(r["false_rejection"] for r in valids) / len(valids) if valids else 0.0
    exact_acc = float(exact_arr.mean())

    summary = dict(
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
        min_agent_edge_gate=float(spec["gates"]["minAgentEdge"]),
        cases=rows,
    )
    if script_baseline_acc is not None:
        edge = exact_acc - float(script_baseline_acc)
        summary["edge_over_script"] = edge
        summary["clears_agent_edge_gate"] = edge >= float(spec["gates"]["minAgentEdge"])
    return summary


# --------------------------------------------------------------------------- selftest
def selftest() -> dict:
    import measure as measure_mod  # noqa: E402

    spec = pairs_mod.load_spec()
    with tempfile.TemporaryDirectory() as td:
        shards = measure_mod.run_synthetic_shards(Path(td), spec, count=16, split_name="pilot")
        cells = load_bank_cells(shards, spec, ckpt="base")
        assert len(cells) == 8, f"expected 8 cells (2 wordings x 2 halves x 2 depths), got {len(cells)}"

        bank_sum = summarize_cells(cells, spec)
        assert bank_sum["n_pairs"] == 64  # 16 pairs x 2 wordings x 2 halves
        assert bank_sum["arms"]["0"]["paired_acc"]["mean"] >= 0.75
        assert bank_sum["stale_drop"]["mean"] >= 0.10
        assert bank_sum["arms"]["0"]["paired_acc"]["ci_low"] <= bank_sum["arms"]["0"]["paired_acc"]["ci_high"]

        # Determinism check
        bank_sum_2 = summarize_cells(cells, spec)
        assert bank_sum == bank_sum_2, "score.py bootstrap is not deterministic"

        loo = leave_one_out_table(cells, spec)
        assert set(loo["leave_one_wording_out"].keys()) == {"drop_colors", "drop_bosses"}
        assert len(loo["leave_one_cell_out"]) == len(cells)

        ceilings = frozen_script_ceilings(cells, spec, n_splits=10)
        assert 0.0 <= ceilings["trust_all"] <= 1.0
        assert 0.0 <= ceilings["smallest_margin"] <= 1.0
        assert 0.0 <= ceilings["direct_equal_budget"] <= 1.0
        assert 0.0 <= ceilings["split_half_cv_ceiling"] <= 1.0
        assert ceilings["split_half_cv_ceiling"] > ceilings["trust_all"], (
            f"expected 3B OR-gate backup to make CV ceiling beat trust_all: {ceilings}"
        )
        # Split-half CV ceiling must not exceed in-sample hindsight on average
        assert ceilings["split_half_cv_ceiling"] <= ceilings["in_sample_hindsight_biased"] + 1e-9

    # Test Exp 1 submission scorer across all 4 required outcome regimes + bare-guess rejection
    truths = [
        dict(case_id="c1", valid=True, assumption_class="valid", is_holdout_class=False, check_cost=0.10),
        dict(
            case_id="c2", valid=False, failing_step=3, assumption_class="or_gate_masking",
            is_holdout_class=True, accepted_checks=["3B_joint_kv_mask6"], check_cost=0.10,
        ),
        dict(
            case_id="c3", valid=False, failing_step=2, assumption_class="missing_eot",
            is_holdout_class=False, accepted_checks=["check_eot_pos0"], check_cost=0.10,
        ),
        dict(case_id="c4", valid=True, assumption_class="valid", is_holdout_class=False, check_cost=0.10),
        dict(
            case_id="c5", valid=False, failing_step=4, assumption_class="wrong_prediction_site",
            is_holdout_class=True, accepted_checks=["check_pred_pos"], check_cost=0.10,
        ),
    ]
    subs = [
        dict(case_id="c1", action="KEEP"),                                          # valid keep -> exact=1, net=1.0
        dict(case_id="c2", action="RECHECK", step=3, check="3B_joint_kv_mask6"),    # caught bug -> exact=1, net=0.9
        dict(case_id="c3", action="KEEP"),                                          # false retention -> exact=0, net=0.0
        dict(case_id="c4", action="RECHECK", step=1, check="check_visits"),         # false rejection -> exact=0, net=0.9
        dict(case_id="c5", action="RECHECK", step=4, check=""),                     # bare guess (empty check) -> malformed, exact=0, net=0.0
    ]
    exp1 = score_exp1_batch(subs, truths, spec, default_check_cost=0.10, script_baseline_acc=0.20)
    by_id = {r["case_id"]: r for r in exp1["cases"]}
    assert by_id["c1"]["exact_correct"] and by_id["c1"]["net_score"] == 1.0
    assert by_id["c2"]["exact_correct"] and abs(by_id["c2"]["net_score"] - 0.9) < 1e-9
    assert by_id["c3"]["false_retention"] and not by_id["c3"]["exact_correct"] and by_id["c3"]["net_score"] == 0.0
    assert by_id["c4"]["false_rejection"] and not by_id["c4"]["exact_correct"] and abs(by_id["c4"]["net_score"] - 0.9) < 1e-9
    assert by_id["c5"]["malformed"] and not by_id["c5"]["exact_correct"] and by_id["c5"]["net_score"] == 0.0
    assert abs(exp1["exact_accuracy"]["mean"] - 0.40) < 1e-9
    assert exp1["false_retention_count"] == 2  # c3 + malformed c5 on broken case
    assert exp1["false_rejection_count"] == 1  # c4
    assert exp1["clears_agent_edge_gate"] is True  # 0.40 - 0.20 = 0.20 >= 0.15

    return dict(
        bank_native_acc=round(bank_sum["arms"]["0"]["paired_acc"]["mean"], 4),
        bank_stale_drop=round(bank_sum["stale_drop"]["mean"], 4),
        ceilings={k: round(v, 4) if isinstance(v, float) else v for k, v in ceilings.items()},
        exp1_exact=exp1["exact_accuracy"]["mean"],
        exp1_net=round(exp1["net_score"]["mean"], 4),
    )


def main(argv: list[str]):
    if "--selftest" in argv:
        info = selftest()
        print("score selftest ok:", json.dumps(info))
        return

    spec_path = None
    check_cost = 0.10
    pos = []
    i = 0
    while i < len(argv):
        if argv[i] == "--spec":
            spec_path = argv[i + 1]
            i += 2
        elif argv[i] == "--check-cost":
            check_cost = float(argv[i + 1])
            i += 2
        else:
            pos.append(argv[i])
            i += 1
    assert len(pos) >= 2, __doc__
    spec = pairs_mod.load_spec(spec_path)
    mode = pos[0]

    if mode == "bank":
        shards = check_mod.collect_shard_paths(pos[1:])
        out = {}
        for ckpt in ("base", "post"):
            try:
                cells = load_bank_cells(shards, spec, ckpt=ckpt)
            except AssertionError:
                continue
            out[ckpt] = dict(
                summary=summarize_cells(cells, spec),
                leave_one_out=leave_one_out_table(cells, spec),
                frozen_script_ceilings=frozen_script_ceilings(cells, spec),
            )
        print(json.dumps(out, indent=2))
        return

    if mode == "exp1":
        assert len(pos) == 3, __doc__
        subs = json.loads(Path(pos[1]).read_text(encoding="utf-8"))
        truths = json.loads(Path(pos[2]).read_text(encoding="utf-8"))
        print(json.dumps(score_exp1_batch(subs, truths, spec, default_check_cost=check_cost), indent=2))
        return

    raise ValueError(f"unknown mode: {mode!r}")


if __name__ == "__main__":
    main(sys.argv[1:])
