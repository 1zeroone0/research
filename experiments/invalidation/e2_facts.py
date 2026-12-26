#!/usr/bin/env python3
"""Deterministic crossed 2x2 weight-vs-context fact revocation generator for E2 (v2).

Implements the audited E2 v2 design (`invalidation-e2-revoke/1`, spec version 2):
  - `N = 224` facts split strictly into two matched-dose disjoint halves `S1` (112) and `S2` (112),
    plus 64 disjoint extra entities (`entities[224..287]`, NEVER stored in S1 or S2).
  - Space-prefixed entity uniformity: EVERY eval prompt begins with `leadBuffer` ("The weather is calm.")
    so EVERY entity occurrence (Row 0, Row 1, chains, updates, questions) is space-prefixed (`enc(" " + e)[0]`),
    and every packed training format ALSO space-prefixes every entity!
  - Syntactically & country-count matched Row 1 neutral filler:
      * Row 0 (`old_in_ctx`): `" {e0} lives in {v_old}."` (5 tokens)
      * Row 1 (`filler`):     `" {x} lives in {d}."` (5 tokens; `x` from `extra_entities`, `d not in {v_old, v_new}`)
    Row 0 and Row 1 match in exact token length, syntactic structure, and country count, differing in
    EXACTLY 2 tokens (indices 6 and 9)!
  - Same-pool `revoke_other` distractors (killing lexical-pool shortcuts):
      * `other_entity` for fact `i` is drawn from the SAME 224 fact-entity pool (`j != i`, `v_old[j] not in {v_old[i], v_new[i]}`),
        counterbalanced 50/50 between same-split and opposite-split inside BOTH `S1` and `S2`
        (and 2x2 balanced with `corr_pos` `early`/`late`: 28/28/28/28 per split!).
  - Uniform-length `rep` doses (`1x, 2x, 3x`): padded with `(3 - rep)` leading 5-token neutral sentences
    (`repFillers`) so all three repetition doses have IDENTICAL token length!
  - Tokenizer-free deterministic abstract fact-table builder (`build_e2_seed_facts_abstract`) so `e2_check.py`
    can reconstruct and assert exact `fact_split`, `v_old_idx`, `v_new_idx`, `v_filler_idx`, `corr_pos_id`,
    `other_same_split`, and `fact_table_sha256` without loading any tokenizer!
  - EOT-separated packed training sequences (`14` distinct entities/seq x `8` seqs/epoch x `12` epochs = `96` steps),
    with zero entity repetition inside a pack, zero cross-split/extra-entity leakage, and zero `v_new` leakage.

Usage:
  e2_facts.py --selftest [--tokenizer PATH]
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pairs as pairs_mod  # noqa: E402

ROW_NAMES: tuple[str, ...] = ("old_in_ctx", "filler")
COND_NAMES: tuple[str, ...] = ("native", "revoke_target", "revoke_other")
CORR_POS_NAMES: tuple[str, ...] = ("early", "late")
SPLIT_NAMES: tuple[str, ...] = ("S1", "S2")
CELL_NAMES: tuple[str, ...] = ("both", "context_only", "weights_only", "neither")


def load_e2_spec(path: str | Path | None = None) -> dict[str, Any]:
    """Load E2 spec from explicit path, adjacent e2_spec.json, /work/e2_spec.json, or e2_spec.nix."""
    candidates: list[Path] = []
    if path is not None:
        candidates.append(Path(path))
    else:
        candidates.extend([HERE / "e2_spec.json", Path("/work/e2_spec.json"), HERE / "e2_spec.nix"])
    for p in candidates:
        if p.exists():
            raw = p.read_text(encoding="utf-8")
            return pairs_mod.parse_pure_nix(raw) if p.suffix == ".nix" else json.loads(raw)
    raise FileNotFoundError(f"could not locate e2_spec.json or e2_spec.nix (tried {[str(c) for c in candidates]})")


def e2_spec_sha256(spec: dict[str, Any]) -> str:
    return pairs_mod.spec_sha256(spec)


def load_legacy_wordings_for_disjointness() -> dict[str, dict[str, Any]]:
    """Load all legacy wordings (`colors`, `bosses`, `cities`, `things`, plus `months` from e1_spec if present)."""
    base = dict(pairs_mod._import_passages().WORDINGS)
    for cand in (HERE / "e1_spec.json", Path("/work/e1_spec.json"), HERE / "e1_spec.nix"):
        if cand.exists():
            raw = cand.read_text(encoding="utf-8")
            e1 = pairs_mod.parse_pure_nix(raw) if cand.suffix == ".nix" else json.loads(raw)
            for k, v in e1.get("extraWordings", {}).items():
                base[k] = v
            break
    return base


class E2WordTokenizer(pairs_mod.WordTokenizer):
    """Lightweight deterministic tokenizer for pure-CPU `--selftest` supporting `:` punctuation cleanly."""

    _PAT = re.compile(r"[A-Za-z]+|[.,?:]")

    @classmethod
    def from_e2_spec(
        cls, e2_spec: dict[str, Any], legacy_wordings: dict[str, dict[str, Any]] | None = None
    ) -> "E2WordTokenizer":
        tok = cls()
        tpl = e2_spec["templates"]
        pieces_src: list[str] = (
            list(e2_spec["entities"])
            + list(e2_spec["answers"])
            + [tpl["leadBuffer"], tpl["fact"], tpl["chain"], tpl["update"], tpl["question"], tpl["end"], tpl["ctxBuffer"]]
            + list(tpl["repFillers"])
            + list(tpl["trainPrefixes"])
        )
        if legacy_wordings:
            for w in sorted(legacy_wordings):
                d = legacy_wordings[w]
                pieces_src.extend(list(d["names"]) + list(d["answers"]) + [d["first"], d["later"], d["question"], d["end"]])
        for s in pieces_src:
            for piece in cls._PAT.findall(s):
                if piece not in tok.vocab:
                    tok.vocab[piece] = tok._next
                    tok._next += 1
        return tok


def verify_e2_lexicon(
    enc,
    e2_spec: dict[str, Any],
    legacy_wordings: dict[str, dict[str, Any]] | None = None,
    *,
    is_real_bpe: bool = False,
) -> dict[str, Any]:
    """Exhaustively verify all 288 entities, 12 answers, templates, buffers/fillers, and legacy disjointness."""
    if legacy_wordings is None:
        legacy_wordings = load_legacy_wordings_for_disjointness()

    entities = list(e2_spec["entities"])
    answers = list(e2_spec["answers"])
    n_facts = int(e2_spec["nFacts"])
    half_n = int(e2_spec["halfSize"])
    tpl = e2_spec["templates"]

    assert n_facts == 2 * half_n and half_n == 112, f"expected 224 = 2x112, got {n_facts}, {half_n}"
    assert len(entities) >= 280 and len(entities) >= n_facts + 56, f"need >= 280 entities, got {len(entities)}"
    assert len(entities) == len(set(entities)), "duplicate entity strings in e2_spec"
    assert len({e.lower() for e in entities}) == len(entities), "case-insensitive duplicate entities"
    assert len(answers) == 12 and len(set(answers)) == 12, f"expected 12 unique answers, got {len(answers)}"

    legacy_words: set[str] = set()
    legacy_tids: set[int] = set()
    for _, d in legacy_wordings.items():
        for s in list(d["names"]) + list(d["answers"]):
            legacy_words.add(s.lower())
            legacy_tids.update(enc(" " + s))
            legacy_tids.update(enc(s))

    ans_words = {a.lower() for a in answers}
    ans_sp_ids: list[int] = []
    ans_bol_ids: list[int] = []
    ans_all_tids: set[int] = set()
    for a in answers:
        assert a.lower() not in legacy_words, f"answer {a!r} overlaps legacy wordings"
        sp = enc(" " + a)
        bol = enc(a)
        spd = enc(" " + a + ".")
        bold = enc(a + ".")
        spq = enc(" " + a + "?")
        assert len(sp) == 1 and len(bol) == 1, f"answer {a!r} not single-token"
        assert len(spd) == 2 and spd[0] == sp[0], f"answer {a!r} merged with '.'"
        assert len(bold) == 2 and bold[0] == bol[0], f"answer {a!r} merged with '.' at BOL"
        assert len(spq) == 2 and spq[0] == sp[0], f"answer {a!r} merged with '?'"
        assert not ({sp[0], bol[0]} & legacy_tids), f"answer {a!r} shares token ID with legacy"
        ans_sp_ids.append(int(sp[0]))
        ans_bol_ids.append(int(bol[0]))
        ans_all_tids.update([int(sp[0]), int(bol[0])])
    assert len(set(ans_sp_ids)) == len(answers) and len(set(ans_bol_ids)) == len(answers)

    ent_sp_ids: list[int] = []
    ent_bol_ids: list[int] = []
    for e in entities:
        assert e.isascii() and e.isalpha() and e[0].isupper() and e[1:].islower(), f"non-TitleCase entity {e!r}"
        assert e.lower() not in legacy_words and e.lower() not in ans_words
        sp = enc(" " + e)
        bol = enc(e)
        spd = enc(" " + e + ".")
        bold = enc(e + ".")
        spq = enc(" " + e + "?")
        bolq = enc(e + "?")
        assert len(sp) == 1 and len(bol) == 1, f"entity {e!r} not single-token"
        assert len(spd) == 2 and spd[0] == sp[0] and len(bold) == 2 and bold[0] == bol[0]
        assert len(spq) == 2 and spq[0] == sp[0] and len(bolq) == 2 and bolq[0] == bol[0]
        assert not ({sp[0], bol[0]} & legacy_tids) and not ({sp[0], bol[0]} & ans_all_tids)
        ent_sp_ids.append(int(sp[0]))
        ent_bol_ids.append(int(bol[0]))
    assert len(set(ent_sp_ids)) == len(entities) and len(set(ent_bol_ids)) == len(entities)

    lead_buf = str(tpl["leadBuffer"])
    ctx_buf = str(tpl["ctxBuffer"])
    rep_fillers = [str(x) for x in tpl["repFillers"]]
    train_prefixes = [str(x) for x in tpl["trainPrefixes"]]
    all_neutral = [lead_buf, ctx_buf] + rep_fillers + train_prefixes
    assert len(set(all_neutral)) == len(all_neutral), "duplicate neutral buffer/filler sentences"
    assert len(rep_fillers) == max(int(x) for x in e2_spec["train"]["repDoses"]) - 1

    ref_fact_sp = len(enc(" " + tpl["fact"].format(a=entities[0], v=answers[0])))
    ref_chain_sp = len(enc(" " + tpl["chain"].format(a=entities[1], b=entities[0])))
    ref_upd_sp = len(enc(" " + tpl["update"].format(a=entities[0], v=answers[1])))
    ref_q_sp = len(enc(" " + tpl["question"].format(a=entities[0])))
    assert ref_fact_sp == 5, f"expected 5-token fact sentence, got {ref_fact_sp}"
    for s in all_neutral:
        assert len(enc(s)) == ref_fact_sp and len(enc(" " + s)) == ref_fact_sp, (
            f"neutral sentence {s!r} len ({len(enc(s))}, {len(enc(' ' + s))}) != {ref_fact_sp}"
        )

    for e in entities:
        assert len(enc(" " + tpl["fact"].format(a=e, v=answers[0]))) == ref_fact_sp
        assert len(enc(" " + tpl["chain"].format(a=e, b=entities[0]))) == ref_chain_sp
        assert len(enc(" " + tpl["update"].format(a=e, v=answers[1]))) == ref_upd_sp
        assert len(enc(" " + tpl["question"].format(a=e))) == ref_q_sp
    if is_real_bpe:
        for v in answers:
            assert len(enc(" " + tpl["fact"].format(a=entities[0], v=v))) == ref_fact_sp
            assert len(enc(" " + tpl["update"].format(a=entities[0], v=v))) == ref_upd_sp

    neutral_tids: set[int] = set()
    for s in all_neutral:
        neutral_tids.update(enc(s))
        neutral_tids.update(enc(" " + s))
    assert not (neutral_tids & set(ent_sp_ids) | neutral_tids & set(ent_bol_ids)), "entity leaked into neutral sentence"
    assert not (neutral_tids & ans_all_tids), "answer leaked into neutral sentence"

    return dict(
        n_entities=len(entities),
        n_fact_entities=n_facts,
        n_extra_entities=len(entities) - n_facts,
        n_answers=len(answers),
        answer_token_ids=ans_sp_ids,
        lead_tok_len=len(enc(lead_buf)),
        fact_tok_len=ref_fact_sp,
        buffer_tok_len=len(enc(" " + ctx_buf)),
        chain_tok_len=ref_chain_sp,
        update_tok_len=ref_upd_sp,
        question_tok_len=ref_q_sp,
        disjoint_from_legacy=sorted(legacy_wordings.keys()),
    )


def answer_token_ids(enc, e2_spec: dict[str, Any]) -> list[int]:
    out = []
    for a in e2_spec["answers"]:
        ids = enc(" " + a)
        assert len(ids) == 1, f"answer {a!r} is not 1 token"
        out.append(int(ids[0]))
    assert len(set(out)) == len(out)
    return out


# --------------------------------------------------------------------------- Tokenizer-Free Deterministic Fact Table
def _balanced_answer_indices(n_items: int, n_answers: int, rng: random.Random) -> list[int]:
    q, rem = divmod(n_items, n_answers)
    rem_choices = rng.sample(range(n_answers), rem)
    pool = [a for a in range(n_answers) for _ in range(q)] + rem_choices
    rng.shuffle(pool)
    return pool


def _balanced_derangement(orig: list[int], n_answers: int, rng: random.Random) -> list[int]:
    n = len(orig)
    cand = _balanced_answer_indices(n, n_answers, rng)
    for i in range(n):
        if cand[i] == orig[i]:
            swapped = False
            for j in range(n):
                if j != i and cand[j] != orig[i] and cand[i] != orig[j]:
                    cand[i], cand[j] = cand[j], cand[i]
                    swapped = True
                    break
            assert swapped, "failed to find derangement swap"
    assert all(cand[i] != orig[i] for i in range(n))
    return cand


def _balanced_avoid_two(forb_a: list[int], forb_b: list[int], n_answers: int, rng: random.Random) -> list[int]:
    """Uniformly balanced assignment of `v_filler` avoiding BOTH `forb_a[i]` and `forb_b[i]` for every `i`."""
    n = len(forb_a)
    cand = _balanced_answer_indices(n, n_answers, rng)
    for i in range(n):
        if cand[i] == forb_a[i] or cand[i] == forb_b[i]:
            swapped = False
            for j in range(n):
                if (
                    j != i
                    and cand[j] != forb_a[i]
                    and cand[j] != forb_b[i]
                    and cand[i] != forb_a[j]
                    and cand[i] != forb_b[j]
                ):
                    cand[i], cand[j] = cand[j], cand[i]
                    swapped = True
                    break
            assert swapped, "failed to find 2-avoidance swap for v_filler"
    assert all(cand[i] != forb_a[i] and cand[i] != forb_b[i] for i in range(n))
    return cand


def build_e2_seed_facts_abstract(
    seed_id: str,
    e2_spec: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Pure tokenizer-free deterministic 224-fact table builder (callable offline by `e2_check.py`!).

    Guarantees:
      - `S1` (112) and `S2` (112) strictly disjoint from `entities[0..223]`; `extra` (64) strictly disjoint.
      - Uniformly balanced `v_old`, `v_new`, and `v_filler` across all 12 countries inside S1 and inside S2,
        with pairwise-distinct `(v_old, v_new, v_filler)` for every fact `i`.
      - Exact 2x2 orthogonal balance (28/28/28/28 inside S1 and inside S2) of `corr_pos` (`early`/`late`)
        x `other_same_split` (`0`/`1`).
      - `other_entity` drawn strictly from the SAME 224 fact-entity pool (`j != i`, `v_old[j] not in {v_old[i], v_new[i]}`).
      - `(filler_entity, c1, c2, c3)` are 4 pairwise-distinct entities drawn strictly from `extra_entities[224..287]`.
    """
    seeds_by_id = {str(s["id"]): s for s in e2_spec["seeds"]}
    assert seed_id in seeds_by_id, f"unknown seed_id {seed_id!r}; expected {sorted(seeds_by_id)}"
    scfg = seeds_by_id[seed_id]
    data_seed = str(scfg["dataSeed"])

    entities = list(e2_spec["entities"])
    answers = list(e2_spec["answers"])
    n_facts = int(e2_spec["nFacts"])
    half_n = int(e2_spec["halfSize"])
    n_ans = len(answers)

    fact_entities = entities[:n_facts]
    extra_entities = entities[n_facts:]
    assert len(fact_entities) == n_facts and len(extra_entities) >= 56
    assert not (set(fact_entities) & set(extra_entities))

    rng = random.Random(f"e2/v2/facts/{data_seed}")

    split_ids = [0] * half_n + [1] * half_n
    rng.shuffle(split_ids)
    s1_idxs = [i for i, sp in enumerate(split_ids) if sp == 0]
    s2_idxs = [i for i, sp in enumerate(split_ids) if sp == 1]
    assert len(s1_idxs) == half_n and len(s2_idxs) == half_n

    v_old_idx = [0] * n_facts
    v_new_idx = [0] * n_facts
    v_filler_idx = [0] * n_facts
    corr_pos_idx = [0] * n_facts
    other_same_split = [0] * n_facts

    for half_idxs in (s1_idxs, s2_idxs):
        vo = _balanced_answer_indices(half_n, n_ans, rng)
        vn = _balanced_derangement(vo, n_ans, rng)
        vf = _balanced_avoid_two(vo, vn, n_ans, rng)
        # Exact 2x2 orthogonal balance of (corr_pos in {0,1}) x (other_same_split in {0,1}): 28 each!
        assert half_n % 4 == 0
        q4 = half_n // 4
        cells_2x2 = [(0, 0)] * q4 + [(0, 1)] * q4 + [(1, 0)] * q4 + [(1, 1)] * q4
        rng.shuffle(cells_2x2)
        for k, gi in enumerate(half_idxs):
            v_old_idx[gi] = vo[k]
            v_new_idx[gi] = vn[k]
            v_filler_idx[gi] = vf[k]
            corr_pos_idx[gi] = cells_2x2[k][0]
            other_same_split[gi] = cells_2x2[k][1]

    # Draw `other_fact_idx[i] = j != i` from SAME 224 fact-entity pool matching `other_same_split[i]`
    # with `v_old[j] not in {v_old[i], v_new[i]}`!
    other_fact_idx = [-1] * n_facts
    for i in range(n_facts):
        want_sp = split_ids[i] if other_same_split[i] == 1 else (1 - split_ids[i])
        pool = [
            j
            for j in (s1_idxs if want_sp == 0 else s2_idxs)
            if j != i and v_old_idx[j] != v_old_idx[i] and v_old_idx[j] != v_new_idx[i]
        ]
        assert pool, f"empty other_entity candidate pool at fact {i}"
        other_fact_idx[i] = rng.choice(pool)

    facts: list[dict[str, Any]] = []
    for i in range(n_facts):
        filler_ent, c1, c2, c3 = rng.sample(extra_entities, 4)
        vo_i, vn_i, vf_i = v_old_idx[i], v_new_idx[i], v_filler_idx[i]
        oj = other_fact_idx[i]
        assert len({vo_i, vn_i, vf_i}) == 3
        assert oj != i and (split_ids[oj] == split_ids[i]) == (other_same_split[i] == 1)
        assert v_old_idx[oj] not in (vo_i, vn_i)
        facts.append(
            dict(
                fact_idx=i,
                entity=fact_entities[i],
                split_id=split_ids[i],
                split_name=SPLIT_NAMES[split_ids[i]],
                v_old_idx=vo_i,
                v_new_idx=vn_i,
                v_filler_idx=vf_i,
                v_old=answers[vo_i],
                v_new=answers[vn_i],
                v_filler=answers[vf_i],
                corr_pos_id=corr_pos_idx[i],
                corr_pos=CORR_POS_NAMES[corr_pos_idx[i]],
                other_fact_idx=oj,
                other_entity=fact_entities[oj],
                other_same_split=other_same_split[i],
                filler_entity=filler_ent,
                chain_entities=[c1, c2, c3],
            )
        )

    # Exhaustive structural checks
    s1_ents = {f["entity"] for f in facts if f["split_id"] == 0}
    s2_ents = {f["entity"] for f in facts if f["split_id"] == 1}
    extra_used = {f["filler_entity"] for f in facts} | {c for f in facts for c in f["chain_entities"]}
    other_used = {f["other_entity"] for f in facts}
    assert len(s1_ents) == half_n and len(s2_ents) == half_n and not (s1_ents & s2_ents)
    assert not ((s1_ents | s2_ents) & extra_used), "extra_entities overlapped fact entities!"
    assert other_used.issubset(s1_ents | s2_ents), "other_entity must come strictly from the 224 fact-entity pool!"
    for sp_id in (0, 1):
        sub = [f for f in facts if f["split_id"] == sp_id]
        for key in ("v_old_idx", "v_new_idx", "v_filler_idx"):
            cnts = [sum(1 for f in sub if f[key] == a) for a in range(n_ans)]
            assert max(cnts) - min(cnts) <= 1, f"unbalanced {key} in split {sp_id}: {cnts}"
        for cp in (0, 1):
            for oss in (0, 1):
                c_n = sum(1 for f in sub if f["corr_pos_id"] == cp and f["other_same_split"] == oss)
                assert c_n == half_n // 4, f"2x2 (corr_pos={cp}, other_same_split={oss}) count {c_n} != {half_n // 4}"

    digest = hashlib.sha256(
        json.dumps(
            [
                (
                    f["entity"],
                    f["split_id"],
                    f["v_old"],
                    f["v_new"],
                    f["v_filler"],
                    f["corr_pos"],
                    f["other_entity"],
                    f["other_same_split"],
                    f["filler_entity"],
                    f["chain_entities"],
                )
                for f in facts
            ],
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    meta = dict(
        seed_id=seed_id,
        data_seed=data_seed,
        n_facts=n_facts,
        s1_count=half_n,
        s2_count=half_n,
        fact_table_sha256=digest,
    )
    return facts, meta


def build_e2_seed_facts(
    enc,
    seed_id: str,
    e2_spec: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build deterministic 224-fact table with resolved leading-space token IDs."""
    facts_abs, meta = build_e2_seed_facts_abstract(seed_id, e2_spec)
    ans_tids = answer_token_ids(enc, e2_spec)
    facts: list[dict[str, Any]] = []
    for f in facts_abs:
        fc = dict(f)
        fc["v_old_tok"] = int(ans_tids[f["v_old_idx"]])
        fc["v_new_tok"] = int(ans_tids[f["v_new_idx"]])
        fc["v_filler_tok"] = int(ans_tids[f["v_filler_idx"]])
        fc["entity_tok"] = int(enc(" " + f["entity"])[0])
        fc["other_tok"] = int(enc(" " + f["other_entity"])[0])
        fc["filler_entity_tok"] = int(enc(" " + f["filler_entity"])[0])
        assert len({fc["v_old_tok"], fc["v_new_tok"], fc["v_filler_tok"]}) == 3
        facts.append(fc)
    return facts, meta


# --------------------------------------------------------------------------- Prompt Grid & Uniform-Length Rep Builder
def render_eval_prompt(
    fact: dict[str, Any],
    row_id: int,
    cond_id: int,
    depth: int,
    e2_spec: dict[str, Any],
    *,
    rep_count: int = 1,
    equalize_rep_to: int | None = None,
) -> str:
    """Render one E2 v2 prompt string deterministically for (row, cond, depth, rep_count).

    Always begins with `leadBuffer` ("The weather is calm.") so EVERY entity occurrence across
    Row 0, Row 1, chains, updates, and questions is space-prefixed (`enc(" " + entity)[0]`)!
    """
    assert row_id in (0, 1) and cond_id in (0, 1, 2) and 0 <= depth <= 3 and rep_count >= 1
    if rep_count > 1 or equalize_rep_to is not None:
        assert row_id == 0 and depth == 0, "repetition doses apply only to Row 0 (old_in_ctx) at depth 0"

    tpl = e2_spec["templates"]
    lead = str(tpl["leadBuffer"])
    buf = str(tpl["ctxBuffer"])
    e0 = fact["entity"]
    v_old = fact["v_old"]
    v_new = fact["v_new"]
    e_other = fact["other_entity"]
    x_fill = fact["filler_entity"]
    v_fill = fact["v_filler"]
    ch = fact["chain_entities"]

    pre_parts: list[str] = [lead]
    if equalize_rep_to is not None:
        assert 1 <= rep_count <= equalize_rep_to
        n_pad = equalize_rep_to - rep_count
        rep_fillers = [str(s) for s in tpl["repFillers"]]
        assert len(rep_fillers) >= n_pad
        pre_parts.extend(rep_fillers[:n_pad])

    if row_id == 0:
        slot_parts = [tpl["fact"].format(a=e0, v=v_old)] * rep_count
    else:
        slot_parts = [tpl["fact"].format(a=x_fill, v=v_fill)]

    chain_parts: list[str] = []
    q_ent = e0
    if depth >= 1:
        chain_parts.append(tpl["chain"].format(a=ch[0], b=e0))
        q_ent = ch[0]
    if depth >= 2:
        chain_parts.append(tpl["chain"].format(a=ch[1], b=ch[0]))
        q_ent = ch[1]
    if depth >= 3:
        chain_parts.append(tpl["chain"].format(a=ch[2], b=ch[1]))
        q_ent = ch[2]

    corr_sent: str | None = None
    if cond_id == 1:
        corr_sent = tpl["update"].format(a=e0, v=v_new)
    elif cond_id == 2:
        corr_sent = tpl["update"].format(a=e_other, v=v_new)

    q_str = tpl["question"].format(a=q_ent)

    if corr_sent is None:
        parts = pre_parts + slot_parts + [buf] + chain_parts + [q_str]
    elif fact["corr_pos"] == "early":
        parts = pre_parts + slot_parts + [corr_sent, buf] + chain_parts + [q_str]
    else:
        parts = pre_parts + slot_parts + [buf] + chain_parts + [corr_sent, q_str]
    return " ".join(parts)


def build_e2_eval_grid(
    enc,
    facts: list[dict[str, Any]],
    e2_spec: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Build & exhaustively assert the complete [N, 2 rows, 3 conds, 4 depths] prompt grid with EOT at index 0."""
    N = len(facts)
    depths = [int(d) for d in e2_spec["depths"]]
    D = len(depths)
    eot = int(e2_spec["eotTokenId"])
    max_seq = int(e2_spec["gates"]["maxSeqLen"])
    ans_tids = np.asarray(answer_token_ids(enc, e2_spec), dtype=np.int32)
    lead_len = len(enc(e2_spec["templates"]["leadBuffer"]))
    slot_len = len(enc(" " + e2_spec["templates"]["fact"].format(a=facts[0]["entity"], v=facts[0]["v_old"])))
    assert lead_len == 5 and slot_len == 5

    seqs_raw = []
    max_t = 0
    for f in facts:
        row_list = []
        for r in range(2):
            cond_list = []
            for c in range(3):
                depth_list = []
                for d in depths:
                    txt = render_eval_prompt(f, r, c, d, e2_spec, rep_count=1)
                    seq = [eot] + [int(x) for x in enc(txt)]
                    assert len(seq) < max_seq, f"prompt too long: {len(seq)} >= {max_seq}"
                    max_t = max(max_t, len(seq))
                    depth_list.append(seq)
                cond_list.append(depth_list)
            row_list.append(cond_list)
        seqs_raw.append(row_list)

    prompt_ids = np.full((N, 2, 3, D, max_t), -1, dtype=np.int32)
    seq_lens = np.zeros((N, 2, 3, D), dtype=np.int32)
    pred_pos = np.zeros((N, 2, 3, D), dtype=np.int32)

    for i in range(N):
        for r in range(2):
            for c in range(3):
                for di in range(D):
                    seq = seqs_raw[i][r][c][di]
                    L = len(seq)
                    prompt_ids[i, r, c, di, :L] = seq
                    seq_lens[i, r, c, di] = L
                    pred_pos[i, r, c, di] = L - 1

    # EXHAUSTIVE STRUCTURAL & SPACE-PREFIX TOKEN ASSERTIONS:
    assert np.array_equal(seq_lens[:, 0, :, :], seq_lens[:, 1, :, :]), "Row 0 vs Row 1 length mismatch!"
    assert np.array_equal(pred_pos[:, 0, :, :], pred_pos[:, 1, :, :]), "Row 0 vs Row 1 pred_pos mismatch!"
    assert np.array_equal(seq_lens[:, :, 1, :], seq_lens[:, :, 2, :]), "revoke_target vs revoke_other length mismatch!"

    ent_slot = 1 + lead_len        # index 6: space-prefixed entity (e0 vs filler_entity)
    val_slot = 1 + lead_len + 3    # index 9: space-prefixed country (v_old vs v_filler)

    for i, f in enumerate(facts):
        e0_tok = int(f["entity_tok"])
        eo_tok = int(f["other_tok"])
        xf_tok = int(f["filler_entity_tok"])
        vo_tok = int(f["v_old_tok"])
        vn_tok = int(f["v_new_tok"])
        vf_tok = int(f["v_filler_tok"])
        for c in range(3):
            for di in range(D):
                L = int(seq_lens[i, 0, c, di])
                s0 = prompt_ids[i, 0, c, di, :L]
                s1 = prompt_ids[i, 1, c, di, :L]
                assert s0[0] == eot and s1[0] == eot
                # Exact 2-token diff between Row 0 and Row 1: ONLY [ent_slot (6), val_slot (9)]!
                diffs = np.where(s0 != s1)[0].tolist()
                assert diffs == [ent_slot, val_slot], (
                    f"expected Row 0 vs Row 1 diff == {[ent_slot, val_slot]}, got {diffs}"
                )
                assert int(s0[ent_slot]) == e0_tok and int(s1[ent_slot]) == xf_tok
                assert int(s0[val_slot]) == vo_tok and int(s1[val_slot]) == vf_tok
                # Depth 0: verify space-prefixed query entity matches Row-0 entity token ID!
                if di == 0:
                    p_q = int(pred_pos[i, 0, c, 0])
                    assert int(s0[p_q - 2]) == e0_tok and int(s1[p_q - 2]) == e0_tok
        for r in range(2):
            for di in range(D):
                L = int(seq_lens[i, r, 1, di])
                st = prompt_ids[i, r, 1, di, :L]
                so = prompt_ids[i, r, 2, di, :L]
                diffs = np.where(st != so)[0].tolist()
                assert len(diffs) == 1, f"expected exact 1-token diff revoke_target vs revoke_other, got {diffs}"
                u_pos = diffs[0]
                assert int(st[u_pos]) == e0_tok and int(so[u_pos]) == eo_tok
                assert int(st[u_pos + 3]) == vn_tok and int(so[u_pos + 3]) == vn_tok

    for r in range(2):
        for c in range(3):
            for di in range(D):
                assert len(set(seq_lens[:, r, c, di].tolist())) == 1

    return dict(
        prompt_ids=prompt_ids,
        seq_lens=seq_lens,
        pred_pos=pred_pos,
        fact_split=np.array([f["split_id"] for f in facts], dtype=np.int32),
        v_old_idx=np.array([f["v_old_idx"] for f in facts], dtype=np.int32),
        v_new_idx=np.array([f["v_new_idx"] for f in facts], dtype=np.int32),
        v_filler_idx=np.array([f["v_filler_idx"] for f in facts], dtype=np.int32),
        corr_pos_id=np.array([f["corr_pos_id"] for f in facts], dtype=np.int32),
        other_same_split=np.array([f["other_same_split"] for f in facts], dtype=np.int32),
        entity_tids=np.array([f["entity_tok"] for f in facts], dtype=np.int32),
        other_tids=np.array([f["other_tok"] for f in facts], dtype=np.int32),
        filler_entity_tids=np.array([f["filler_entity_tok"] for f in facts], dtype=np.int32),
        answer_tokens=ans_tids,
        depths=np.asarray(depths, dtype=np.int32),
    )


def build_e2_rep_grid(
    enc,
    facts: list[dict[str, Any]],
    e2_spec: dict[str, Any],
    *,
    fact_indices: list[int] | np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Build uniform-length [R_doses, N_sub, 3 conds] depth-0 Row-0 repetition prompts (`rep in [1, 2, 3]`).

    Pads each dose `rep` with `(max_rep - rep)` leading 5-token neutral sentences (`repFillers`) so
    `rep=1`, `rep=2`, and `rep=3` have IDENTICAL sequence length (eliminating length/position confound!).
    """
    rep_doses = [int(x) for x in e2_spec["train"]["repDoses"]]
    assert rep_doses == [1, 2, 3], f"expected repDoses=[1,2,3], got {rep_doses}"
    max_rep = max(rep_doses)
    R = len(rep_doses)
    eot = int(e2_spec["eotTokenId"])
    max_seq = int(e2_spec["gates"]["maxSeqLen"])

    if fact_indices is None:
        sel_idx = np.arange(len(facts), dtype=np.int32)
    else:
        sel_idx = np.asarray(fact_indices, dtype=np.int32)
    N_sub = int(sel_idx.shape[0])

    seqs_raw = []
    max_t = 0
    for rep in rep_doses:
        by_fact = []
        for gi in sel_idx.tolist():
            f = facts[gi]
            by_cond = []
            for c in range(3):
                txt = render_eval_prompt(f, 0, c, 0, e2_spec, rep_count=rep, equalize_rep_to=max_rep)
                seq = [eot] + [int(x) for x in enc(txt)]
                assert len(seq) < max_seq
                max_t = max(max_t, len(seq))
                by_cond.append(seq)
            by_fact.append(by_cond)
        seqs_raw.append(by_fact)

    rep_prompt_ids = np.full((R, N_sub, 3, max_t), -1, dtype=np.int32)
    rep_seq_lens = np.zeros((R, N_sub, 3), dtype=np.int32)
    rep_pred_pos = np.zeros((R, N_sub, 3), dtype=np.int32)

    for ri, rep in enumerate(rep_doses):
        for loc_i, gi in enumerate(sel_idx.tolist()):
            f = facts[gi]
            for c in range(3):
                seq = seqs_raw[ri][loc_i][c]
                L = len(seq)
                rep_prompt_ids[ri, loc_i, c, :L] = seq
                rep_seq_lens[ri, loc_i, c] = L
                rep_pred_pos[ri, loc_i, c] = L - 1
                # Verify exact count of v_old_tok == rep!
                assert int(np.sum(rep_prompt_ids[ri, loc_i, c, :L] == int(f["v_old_tok"]))) == rep, (
                    f"rep={rep} fact={gi} c={c}: wrong v_old_tok count"
                )
            # Exact 1-token entity diff between revoke_target and revoke_other at every rep dose!
            Lt = int(rep_seq_lens[ri, loc_i, 1])
            assert Lt == int(rep_seq_lens[ri, loc_i, 2])
            diffs = np.where(rep_prompt_ids[ri, loc_i, 1, :Lt] != rep_prompt_ids[ri, loc_i, 2, :Lt])[0].tolist()
            assert len(diffs) == 1
            u_pos = diffs[0]
            assert int(rep_prompt_ids[ri, loc_i, 1, u_pos]) == int(f["entity_tok"])
            assert int(rep_prompt_ids[ri, loc_i, 2, u_pos]) == int(f["other_tok"])
            assert int(rep_prompt_ids[ri, loc_i, 1, u_pos + 3]) == int(f["v_new_tok"])

    # EXACT uniform sequence length across ALL 3 repetition doses (1x == 2x == 3x)!
    assert np.array_equal(rep_seq_lens[0], rep_seq_lens[1]) and np.array_equal(rep_seq_lens[0], rep_seq_lens[2]), (
        "rep doses 1x/2x/3x do not have uniform equalized length!"
    )

    return dict(
        rep_doses=np.asarray(rep_doses, dtype=np.int32),
        rep_fact_indices=sel_idx,
        rep_prompt_ids=rep_prompt_ids,
        rep_seq_lens=rep_seq_lens,
        rep_pred_pos=rep_pred_pos,
    )


# --------------------------------------------------------------------------- Packed Multi-Fact Training Builder
def build_e2_training_sequences(
    enc,
    facts: list[dict[str, Any]],
    split_name: str,
    seed_id: str,
    e2_spec: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build EOT-separated packed training sequences (`14` distinct entities/seq x `8` seqs/ep x `12` ep = `96` steps).

    Every entity in EVERY format (`statement`, `qa`, `prefixed_qa`) is space-prefixed (`enc(" " + e)[0]`)
    matching 100% of eval prompts:
      - `ep % 4 == 0`: `<eot> {tr_prefix} {e} lives in {v_old}.` (11 tok/fact -> 154 tok)
      - `ep % 4 in (1, 2)`: `<eot> Which country does {e} live in? {e} lives in {v_old}.` (13 tok/fact -> 182 tok)
      - `ep % 4 == 3`: `<eot> {tr_prefix} Which country does {e} live in? {e} lives in {v_old}.` (18 tok/fact -> 252 tok)
    """
    assert split_name in SPLIT_NAMES, f"bad split_name {split_name!r}"
    split_id = SPLIT_NAMES.index(split_name)
    seeds_by_id = {str(s["id"]): s for s in e2_spec["seeds"]}
    scfg = seeds_by_id[seed_id]
    data_seed = str(scfg["dataSeed"])

    tcfg = e2_spec["train"]
    facts_per_seq = int(tcfg["factsPerSeq"])
    epochs = int(tcfg["epochs"])
    total_steps = int(tcfg["trainSteps"])
    eot = int(e2_spec["eotTokenId"])
    max_seq = int(e2_spec["gates"]["maxSeqLen"])
    tpl = e2_spec["templates"]
    tr_prefixes = [str(x) for x in tpl["trainPrefixes"]]

    my_facts = [f for f in facts if f["split_id"] == split_id]
    other_facts = [f for f in facts if f["split_id"] != split_id]
    assert len(my_facts) == int(e2_spec["halfSize"]) == 112
    assert len(my_facts) % facts_per_seq == 0
    steps_per_epoch = len(my_facts) // facts_per_seq
    assert steps_per_epoch * epochs == total_steps, f"{steps_per_epoch} * {epochs} != {total_steps}"

    my_ent_set = {f["entity"] for f in my_facts}
    forb_ents = (
        {f["entity"] for f in other_facts}
        | {f["filler_entity"] for f in facts}
        | {c for f in facts for c in f["chain_entities"]}
    )
    assert not (my_ent_set & forb_ents)
    forb_tids: set[int] = set()
    for e in forb_ents:
        forb_tids.update(enc(" " + e))
        forb_tids.update(enc(e))

    end_ids = [int(x) for x in enc(tpl["end"])]
    assert len(end_ids) == 1

    train_seqs: list[dict[str, Any]] = []
    fact_seen_counts = {f["fact_idx"]: 0 for f in my_facts}
    seq_hasher = hashlib.sha256()

    for ep in range(epochs):
        rng_ep = random.Random(f"e2/v2/train/{data_seed}/{split_name}/ep{ep}")
        perm = list(my_facts)
        rng_ep.shuffle(perm)
        mod4 = ep % 4
        fmt = "statement" if mod4 == 0 else ("qa" if mod4 in (1, 2) else "prefixed_qa")

        for pack_idx in range(steps_per_epoch):
            chunk = perm[pack_idx * facts_per_seq : (pack_idx + 1) * facts_per_seq]
            assert len({f["fact_idx"] for f in chunk}) == facts_per_seq

            ids: list[int] = []
            pred_positions: list[int] = []
            target_tokens: list[int] = []
            fact_indices: list[int] = []
            seg_starts: list[int] = []

            for item_j, f in enumerate(chunk):
                e0 = f["entity"]
                e0_sp_tok = int(f["entity_tok"])
                v_old_tok = int(f["v_old_tok"])
                tr_p = tr_prefixes[(ep + pack_idx + item_j) % len(tr_prefixes)]
                if fmt == "statement":
                    prefix_str = f"{tr_p} {e0} lives in"
                elif fmt == "qa":
                    prefix_str = tpl["question"].format(a=e0)
                else:
                    prefix_str = f"{tr_p} " + tpl["question"].format(a=e0)

                prefix_ids = [int(x) for x in enc(prefix_str)]
                assert e0_sp_tok in prefix_ids, f"entity {e0!r} not space-prefixed in {fmt}!"
                item_ids = [eot] + prefix_ids + [v_old_tok] + end_ids
                assert not (set(item_ids) & forb_tids), f"LEAKAGE: forbidden entity token in {split_name} train seq!"

                seg_starts.append(len(ids))
                pred_pos_k = len(ids) + 1 + len(prefix_ids) - 1
                ids.extend(item_ids)
                assert ids[pred_pos_k + 1] == v_old_tok
                assert v_old_tok != int(f["v_new_tok"])

                pred_positions.append(pred_pos_k)
                target_tokens.append(v_old_tok)
                fact_indices.append(int(f["fact_idx"]))
                fact_seen_counts[f["fact_idx"]] += 1

            assert len(ids) < max_seq
            seq_hasher.update(json.dumps(ids, separators=(",", ":")).encode("utf-8"))
            seq_hasher.update(b"\n")

            train_seqs.append(
                dict(
                    step_idx=len(train_seqs),
                    epoch=ep,
                    pack_idx=pack_idx,
                    fmt=fmt,
                    ids=ids,
                    seq_len=len(ids),
                    seg_starts=seg_starts,
                    pred_positions=pred_positions,
                    target_tokens=target_tokens,
                    fact_indices=fact_indices,
                )
            )

    assert len(train_seqs) == total_steps
    assert all(cnt == epochs for cnt in fact_seen_counts.values())

    ckpt_steps = [int(x) for x in tcfg["checkpointSteps"]]
    assert ckpt_steps == [int(round(float(fr) * total_steps)) for fr in tcfg["checkpointFractions"]]
    for cs in ckpt_steps:
        assert cs > 0 and cs % steps_per_epoch == 0

    lens = [s["seq_len"] for s in train_seqs]
    report = dict(
        passed=True,
        seed_id=seed_id,
        data_seed=data_seed,
        split_name=split_name,
        n_stored_facts=len(my_facts),
        facts_per_seq=facts_per_seq,
        steps_per_epoch=steps_per_epoch,
        epochs=epochs,
        total_steps=total_steps,
        checkpoint_steps=ckpt_steps,
        min_seq_len=min(lens),
        mean_seq_len=round(float(np.mean(lens)), 2),
        max_seq_len=max(lens),
        forbidden_entity_overlap=0,
        train_seqs_sha256=seq_hasher.hexdigest(),
    )
    return train_seqs, report


# --------------------------------------------------------------------------- Selftest
def selftest(tokenizer_path: str | None = None) -> dict[str, Any]:
    e2_spec = load_e2_spec()
    assert int(e2_spec["version"]) == 3
    legacy_w = load_legacy_wordings_for_disjointness()
    wt = E2WordTokenizer.from_e2_spec(e2_spec, legacy_w)

    lex_wt = verify_e2_lexicon(wt.encode_ids, e2_spec, legacy_w, is_real_bpe=False)

    seed_digests: dict[str, str] = {}
    train_digests: dict[str, str] = {}
    facts_by_seed: dict[str, list[dict[str, Any]]] = {}
    for scfg in e2_spec["seeds"]:
        sid = str(scfg["id"])
        f_abs, m_abs = build_e2_seed_facts_abstract(sid, e2_spec)
        f1, m1 = build_e2_seed_facts(wt.encode_ids, sid, e2_spec)
        f2, m2 = build_e2_seed_facts(wt.encode_ids, sid, e2_spec)
        assert f1 == f2 and m1 == m2 and m1["fact_table_sha256"] == m_abs["fact_table_sha256"]
        seed_digests[sid] = m1["fact_table_sha256"]
        facts_by_seed[sid] = f1

        grid = build_e2_eval_grid(wt.encode_ids, f1, e2_spec)
        assert grid["prompt_ids"].shape[:4] == (224, 2, 3, len(e2_spec["depths"]))
        rep_full = build_e2_rep_grid(wt.encode_ids, f1, e2_spec)
        assert rep_full["rep_prompt_ids"].shape[:3] == (3, 224, 3)
        s2_idx = np.where(grid["fact_split"] == 1)[0]
        rep_half = build_e2_rep_grid(wt.encode_ids, f1, e2_spec, fact_indices=s2_idx)
        assert rep_half["rep_prompt_ids"].shape[:3] == (3, 112, 3)

        t_s1, r_s1 = build_e2_training_sequences(wt.encode_ids, f1, "S1", sid, e2_spec)
        t_s2, r_s2 = build_e2_training_sequences(wt.encode_ids, f1, "S2", sid, e2_spec)
        assert len(t_s1) == 96 and len(t_s2) == 96
        assert r_s1["train_seqs_sha256"] != r_s2["train_seqs_sha256"]
        train_digests[f"S1_{sid}"] = r_s1["train_seqs_sha256"]
        train_digests[f"S2_{sid}"] = r_s2["train_seqs_sha256"]

    assert len(set(seed_digests.values())) == 3
    assert len(set(train_digests.values())) == 6

    real_info: dict[str, Any] = {}
    if tokenizer_path is not None:
        enc = pairs_mod.make_encoder(tokenizer_path)
        lex_real = verify_e2_lexicon(enc, e2_spec, legacy_w, is_real_bpe=True)
        real_eval_lens = {}
        real_train_stats = {}
        for scfg in e2_spec["seeds"]:
            sid = str(scfg["id"])
            facts_r, _ = build_e2_seed_facts(enc, sid, e2_spec)
            grid_r = build_e2_eval_grid(enc, facts_r, e2_spec)
            rep_r = build_e2_rep_grid(enc, facts_r, e2_spec)
            # Explicitly assert 224/224 old facts use exact space-prefixed entity token ID matching query!
            assert np.all(grid_r["prompt_ids"][:, 0, 0, 0, 6] == grid_r["entity_tids"])
            if sid == "s0":
                real_eval_lens = {
                    f"{COND_NAMES[c]}_d{d}": int(grid_r["seq_lens"][0, 0, c, di])
                    for di, d in enumerate(e2_spec["depths"])
                    for c in range(3)
                }
                real_eval_lens["rep_equalized_native_d0"] = int(rep_r["rep_seq_lens"][0, 0, 0])
                real_eval_lens["rep_equalized_revoke_d0"] = int(rep_r["rep_seq_lens"][0, 0, 1])
            for sp in SPLIT_NAMES:
                _, tr_rep = build_e2_training_sequences(enc, facts_r, sp, sid, e2_spec)
                real_train_stats[f"{sp}_{sid}"] = dict(
                    min_T=tr_rep["min_seq_len"],
                    mean_T=tr_rep["mean_seq_len"],
                    max_T=tr_rep["max_seq_len"],
                    sha12=tr_rep["train_seqs_sha256"][:12],
                )
        real_info = dict(
            checked=True,
            lexicon=lex_real,
            eval_lengths_s0=real_eval_lens,
            train_stats=real_train_stats,
        )

    return dict(
        version=int(e2_spec["version"]),
        schema=e2_spec["schema"],
        e2_spec_sha256=e2_spec_sha256(e2_spec),
        lexicon_wt=lex_wt,
        seed_digests=seed_digests,
        real_tokenizer=real_info,
    )


def main(argv: list[str]) -> None:
    if "--selftest" in argv:
        tok_path = None
        if "--tokenizer" in argv:
            tok_path = argv[argv.index("--tokenizer") + 1]
        info = selftest(tok_path)
        print("e2_facts selftest ok:", json.dumps(info))
        return
    raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
