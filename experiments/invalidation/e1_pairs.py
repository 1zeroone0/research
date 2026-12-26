#!/usr/bin/env python3
"""Clean 2x2 distinct-value (A/A' x B/B' + fixed Q1 C) graph generator for E1 revision audit.

Fixes both confounders in legacy `pairs.py` / `probe_reread.py`:
  1. Distinct values: every graph draws 5 pairwise-distinct single-token answers (A, A', B, B', C),
     building all 4 clean corners in canonical order `c = 2 * a_bit + b_bit`:
       0: AB   (c_q2=A,  c_alt=B,  c_q1=C) -> Q2 answer = A
       1: AB'  (c_q2=A,  c_alt=B', c_q1=C) -> Q2 answer = A
       2: A'B  (c_q2=A', c_alt=B,  c_q1=C) -> Q2 answer = A'
       3: A'B' (c_q2=A', c_alt=B', c_q1=C) -> Q2 answer = A'
     Never reuses `B` as `A'` or `A` as `B'`, eliminating same-multiset exchange and copy-newest shortcuts.
  2. Exact-corner donors: every directed edit uses its exact destination corner in `{0, 1, 2, 3}`:
       - target     (c -> c ^ 2): only {f0} changes in body (and q2_pos in full seq); Q2 flips A <-> A'
       - distractor (c -> c ^ 1): only {f1} changes in body AND full seq; Q2 stays unchanged
       - joint      (c -> c ^ 3): exact {f0, f1} change in body (and q2_pos in full seq); Q2 flips A <-> A'
     Providing all 4 clean corners guarantees contextual `h5` donors never leak the unedited chain's value.

Also builds and verifies the 3 strictly disjoint `colors` 16-pair (32-step) training draws (`s0, s1, s2`),
enforcing zero overlap among training draws, legacy `pilot`/`bank`, and E1 `cities`/`months` eval graphs.

Usage:
  e1_pairs.py --selftest [--tokenizer PATH]
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pairs as pairs_mod  # noqa: E402

CORNER_NAMES: tuple[str, ...] = ("AB", "AB'", "A'B", "A'B'")
CANDIDATE_ROLES: tuple[str, ...] = ("A", "A'", "B", "B'", "C")
EDGE_SPECS: dict[str, dict[str, Any]] = {
    "target": {"xor": 2, "slots": (0,), "flips_q2": True},
    "distractor": {"xor": 1, "slots": (1,), "flips_q2": False},
    "joint": {"xor": 3, "slots": (0, 1), "flips_q2": True},
}


def load_e1_spec(path: str | Path | None = None) -> dict:
    """Load E1 spec from explicit path, adjacent e1_spec.json, /work/e1_spec.json, or e1_spec.nix."""
    candidates: list[Path] = []
    if path is not None:
        candidates.append(Path(path))
    else:
        candidates.extend([HERE / "e1_spec.json", Path("/work/e1_spec.json"), HERE / "e1_spec.nix"])
    for p in candidates:
        if p.exists():
            raw = p.read_text(encoding="utf-8")
            return pairs_mod.parse_pure_nix(raw) if p.suffix == ".nix" else json.loads(raw)
    raise FileNotFoundError(f"could not locate e1_spec.json or e1_spec.nix (tried {[str(c) for c in candidates]})")


def e1_spec_sha256(spec: dict) -> str:
    return pairs_mod.spec_sha256(spec)


def load_all_wordings(e1_spec: dict) -> dict[str, dict[str, Any]]:
    """Merge base wordings.json with e1_spec.extraWordings and verify disjointness of extra lexicons."""
    base_wordings = dict(pairs_mod._import_passages().WORDINGS)
    extra = dict(e1_spec.get("extraWordings", {}))
    merged = dict(base_wordings)
    for wname, wdef in extra.items():
        assert wname not in base_wordings, f"extra wording {wname!r} collides with base wordings.json"
        merged[wname] = wdef
    return merged


def verify_lexicon_disjointness(enc, e1_spec: dict, wordings_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Verify every eval wording is string- and token-ID-disjoint from training wording `colors`,
    and every extra wording (`months`) is disjoint from ALL legacy wordings (`colors`, `bosses`, `cities`, `things`).
    Also verifies every answer token in every eval wording encodes to exactly 1 token (`' ' + ans`)."""
    train_w = str(e1_spec["trainWording"])
    eval_ws = list(e1_spec["evalWordings"])
    extra_ws = set(e1_spec.get("extraWordings", {}).keys())

    def token_set(wname: str) -> tuple[set[str], set[int]]:
        d = wordings_map[wname]
        words = {s.lower() for s in list(d["names"]) + list(d["answers"])}
        tids: set[int] = set()
        for s in list(d["names"]) + list(d["answers"]):
            tids.update(enc(" " + s))
            tids.update(enc(s))
        return words, tids

    train_words, train_tids = token_set(train_w)
    legacy_names = [w for w in ("colors", "bosses", "cities", "things") if w in wordings_map]
    legacy_words: set[str] = set()
    legacy_tids: set[int] = set()
    for lw in legacy_names:
        lw_s, lw_t = token_set(lw)
        legacy_words |= lw_s
        legacy_tids |= lw_t

    per_wording: dict[str, Any] = {}
    for w in eval_ws:
        assert w in wordings_map, f"unknown eval wording {w!r}"
        d = wordings_map[w]
        names = list(d["names"])
        answers = list(d["answers"])
        assert len(names) == len(set(names)) >= 4 * int(e1_spec["chains"]), f"{w}: insufficient unique names"
        assert len(answers) == len(set(answers)) >= 5, f"{w}: need >= 5 distinct answers for A, A', B, B', C"

        ans_tok_ids: list[int] = []
        for a in answers:
            ids_a = enc(" " + a)
            assert len(ids_a) == 1, f"{w}: answer {a!r} is not 1 token ({ids_a})"
            ans_tok_ids.append(int(ids_a[0]))
        assert len(set(ans_tok_ids)) == len(answers), f"{w}: duplicate answer token IDs"

        w_words, w_tids = token_set(w)
        assert not (w_words & train_words), f"{w} shares words with train wording {train_w}: {w_words & train_words}"
        assert not (w_tids & train_tids), f"{w} shares token IDs with train wording {train_w}: {w_tids & train_tids}"

        # Extra wordings (e.g. `months`) must be completely disjoint from ALL 4 legacy wordings AND 1-token names.
        if w in extra_ws:
            assert not (w_words & legacy_words), f"extra wording {w} overlaps legacy words: {w_words & legacy_words}"
            assert not (w_tids & legacy_tids), f"extra wording {w} overlaps legacy token IDs: {w_tids & legacy_tids}"
            name_tok_ids = []
            for nm in names:
                sp_ids = enc(" " + nm)
                bol_ids = enc(nm)
                assert len(sp_ids) == 1 and len(bol_ids) == 1, (
                    f"extra wording {w}: name {nm!r} is not single-token (sp={sp_ids}, bol={bol_ids})"
                )
                name_tok_ids.append(int(sp_ids[0]))
            assert len(set(name_tok_ids)) == len(names), f"{w}: duplicate name token IDs"
            assert not (set(name_tok_ids) & set(ans_tok_ids)), f"{w}: name/answer token ID collision"

        per_wording[w] = dict(
            n_names=len(names),
            n_answers=len(answers),
            answer_token_ids=ans_tok_ids,
            disjoint_from_train=True,
            disjoint_from_all_legacy=(w in extra_ws),
        )
    return per_wording


def wording_answer_tokens(enc, wording: str, wordings_map: dict[str, dict[str, Any]]) -> list[int]:
    """Return canonical ordered list of single-token IDs for all answers in `wording`."""
    out: list[int] = []
    for ans in wordings_map[wording]["answers"]:
        ids = enc(" " + ans)
        assert len(ids) == 1, f"{wording}: answer {ans!r} is not 1 token"
        out.append(int(ids[0]))
    assert len(set(out)) == len(out)
    return out


# --------------------------------------------------------------------------- 2x2 graph builder
def build_graph_2x2(
    rng: random.Random,
    enc,
    wording: str,
    chains: int,
    order: str,
    depths: list[int],
    graph_idx: int,
    max_seq_len: int,
    wordings_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build one clean 2x2 distinct-value graph (4 corners: AB, AB', A'B, A'B') and assert all invariants."""
    assert chains == 3, f"E1 2x2 graph expects chains=3, got {chains}"
    assert order in ("mixed", "grouped"), f"invalid order: {order!r}"
    assert len(depths) >= 1 and all(0 <= d <= 3 for d in depths), f"bad depths: {depths!r}"

    d_w = wordings_map[wording]
    names = d_w["names"]
    answers = d_w["answers"]
    first = d_w["first"]
    later = d_w["later"]
    question = d_w["question"]
    end = d_w["end"]

    assert len(names) >= 4 * chains
    assert len(answers) >= 5, f"wording {wording!r} needs >= 5 answers for A, A', B, B', C"

    n = rng.sample(names, 4 * chains)
    # Draw 5 pairwise-distinct answer strings: [A, A', B, B', C]
    a0, a1, b0, b1, c_val = rng.sample(answers, 5)
    c_q1, c_q2, c_alt = rng.sample(range(chains), 3)
    d_q1 = (graph_idx // len(depths)) % 4
    d_q2 = depths[graph_idx % len(depths)]

    turns = [c for c in range(chains) for _ in range(4)]
    if order == "mixed":
        rng.shuffle(turns)

    def render_body(v_q2: str, v_alt: str) -> str:
        vals = {c_q1: c_val, c_q2: v_q2, c_alt: v_alt}
        said = {
            c: [(first if d == 0 else later).format(a=n[4 * c + d], b=n[4 * c + d - 1], v=vals[c]) for d in range(4)]
            for c in range(chains)
        }
        at = [0] * chains
        body = []
        for c in turns:
            body.append(said[c][at[c]])
            at[c] += 1
        return " ".join(body)

    # Encode all 5 distinct candidate answer tokens and assert 1-token + pairwise distinct.
    cand_strs = [a0, a1, b0, b1, c_val]
    cand_ids: list[int] = []
    for s in cand_strs:
        toks = enc(" " + s)
        assert len(toks) == 1, f"{wording}: candidate answer {s!r} is not 1 token ({toks})"
        cand_ids.append(int(toks[0]))
    assert len(set(cand_ids)) == 5, f"non-distinct candidate token IDs: {list(zip(cand_strs, cand_ids))}"
    tok_a0, tok_a1, tok_b0, tok_b1, tok_c = cand_ids

    q1_str = " " + question.format(a=n[4 * c_q1 + d_q1])
    q2_str = " " + question.format(a=n[4 * c_q2 + d_q2])
    q1_ids = enc(q1_str)
    q2_ids = enc(q2_str)
    end_ids = enc(end)

    # Build all 4 corners: c = 2 * a_bit + b_bit -> (AB, AB', A'B, A'B')
    corner_specs = [
        (a0, b0, tok_a0, tok_b0),  # 0: AB
        (a0, b1, tok_a0, tok_b1),  # 1: AB'
        (a1, b0, tok_a1, tok_b0),  # 2: A'B
        (a1, b1, tok_a1, tok_b1),  # 3: A'B'
    ]
    body_strs: list[str] = []
    body_ids_list: list[list[int]] = []
    corner_ids: list[list[int]] = []
    corner_texts: list[str] = []

    for v_q2, v_alt, tok_q2, _ in corner_specs:
        b_str = render_body(v_q2, v_alt)
        b_ids = enc(b_str)
        body_strs.append(b_str)
        body_ids_list.append(b_ids)
        full_ids = b_ids + q1_ids + [tok_c] + end_ids + q2_ids + [tok_q2] + end_ids
        corner_ids.append([int(x) for x in full_ids])
        corner_texts.append(b_str + q1_str + " " + c_val + end + q2_str + " " + v_q2 + end)

    body_len = len(body_ids_list[0])
    full_len = len(corner_ids[0])
    assert all(len(b) == body_len for b in body_ids_list), f"body length mismatch across 4 corners in {wording} g={graph_idx}"
    assert all(len(x) == full_len for x in corner_ids), f"full length mismatch across 4 corners in {wording} g={graph_idx}"
    assert full_len + 1 < max_seq_len, f"sequence too long with EOT: {full_len + 1} >= {max_seq_len}"

    # Locate exact f0 (c_q2 initial fact slot) from AB vs A'B and exact f1 (c_alt slot) from AB vs AB'.
    tgt_body_diffs = [i for i in range(body_len) if body_ids_list[0][i] != body_ids_list[2][i]]
    dis_body_diffs = [i for i in range(body_len) if body_ids_list[0][i] != body_ids_list[1][i]]
    assert len(tgt_body_diffs) == 1, f"expected 1 body diff on AB vs A'B, got {tgt_body_diffs}"
    assert len(dis_body_diffs) == 1, f"expected 1 body diff on AB vs AB', got {dis_body_diffs}"
    f0 = tgt_body_diffs[0]
    f1 = dis_body_diffs[0]
    assert f0 != f1, f"f0 and f1 collided at {f0}"

    q1_start = body_len
    q1_pos = q1_start + len(q1_ids)
    q2_start = q1_pos + 1 + len(end_ids)
    q2_pos = q2_start + len(q2_ids)

    # Exhaustive structural assertions across ALL 4 corners and ALL 12 directed edges!
    for c, (_, _, tok_q2, tok_alt) in enumerate(corner_specs):
        ids = corner_ids[c]
        assert ids[f0] == tok_q2, f"corner {c}: ids[f0]={ids[f0]} != {tok_q2}"
        assert ids[f1] == tok_alt, f"corner {c}: ids[f1]={ids[f1]} != {tok_alt}"
        assert ids[q1_pos] == tok_c, f"corner {c}: Q1 answer mismatch"
        assert ids[q2_pos] == tok_q2, f"corner {c}: Q2 answer mismatch"
        assert ids[q1_start:q2_pos] == corner_ids[0][q1_start:q2_pos], "Q1 or Q2 prompt differs across corners"
        assert ids[q2_pos + 1 :] == corner_ids[0][q2_pos + 1 :], "trailing end tokens differ across corners"

        # Target edge (c -> c ^ 2): exact diffs = sorted([f0, q2_pos])
        d_tgt = [i for i in range(full_len) if ids[i] != corner_ids[c ^ 2][i]]
        assert d_tgt == sorted([f0, q2_pos]), f"corner {c} target edge diffs {d_tgt} != {[f0, q2_pos]}"
        # Distractor edge (c -> c ^ 1): exact diffs = [f1] (Q2 answer UNCHANGED!)
        d_dis = [i for i in range(full_len) if ids[i] != corner_ids[c ^ 1][i]]
        assert d_dis == [f1], f"corner {c} distractor edge diffs {d_dis} != {[f1]}"
        # Joint edge (c -> c ^ 3): exact diffs = sorted([f0, f1, q2_pos])
        d_jnt = [i for i in range(full_len) if ids[i] != corner_ids[c ^ 3][i]]
        assert d_jnt == sorted([f0, f1, q2_pos]), f"corner {c} joint edge diffs {d_jnt} != {[f0, f1, q2_pos]}"

    return dict(
        graph_idx=int(graph_idx),
        wording=wording,
        corner_ids=corner_ids,
        corner_texts=corner_texts,
        body_texts=body_strs,
        scored=[int(q1_pos), int(q2_pos)],
        fact_pos=[int(f0), int(f1)],
        cand_tokens=cand_ids,  # [A, A', B, B', C]
        cand_strs=cand_strs,
        depth=int(d_q2),
        q1_depth=int(d_q1),
        f1_before_f0=bool(f1 < f0),
    )


def generate_e1_graphs(
    enc,
    wording: str,
    count: int,
    e1_spec: dict,
    *,
    seed: str | None = None,
    wordings_map: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Generate `count` deterministic 2x2 graphs for `wording`."""
    if wordings_map is None:
        wordings_map = load_all_wordings(e1_spec)
    base_seed = str(e1_spec["evalSeed"]) if seed is None else seed
    assert base_seed != str(e1_spec["legacySpecSeed"]), (
        f"E1 eval seed {base_seed!r} must be disjoint from legacySpecSeed"
    )
    chains = int(e1_spec["chains"])
    order = str(e1_spec["order"])
    depths = [int(d) for d in e1_spec["depths"]]
    max_seq_len = int(e1_spec["gates"]["maxSeqLen"])
    assert wording in wordings_map, f"unknown wording: {wording!r}"
    assert count >= 1

    graphs: list[dict[str, Any]] = []
    for g in range(count):
        rng = random.Random(f"e1/{wording}/{base_seed}/{g}")
        graphs.append(build_graph_2x2(rng, enc, wording, chains, order, depths, g, max_seq_len, wordings_map))

    # Verify depth balance and zero duplicate graphs within the split.
    depths_seen = [gr["depth"] for gr in graphs]
    if count % len(depths) == 0:
        for d in depths:
            assert depths_seen.count(d) == count // len(depths), f"unbalanced depths for {wording}"
    all_seq_tuples = {tuple(ids) for gr in graphs for ids in gr["corner_ids"]}
    assert len(all_seq_tuples) == 4 * count, f"duplicate corner sequence inside {wording} E1 split"
    return graphs


def pack_e1_graphs_with_eot(
    graphs: list[dict[str, Any]],
    eot: int,
    max_seq_len: int,
    wording_ans_tokens: list[int],
) -> dict[str, np.ndarray]:
    """Pack N 2x2 graphs (4 corners each) with EOT at index 0 and validate every coordinate invariant."""
    N = len(graphs)
    assert N >= 1
    max_t = max(len(gr["corner_ids"][0]) + 1 for gr in graphs)
    assert max_t < max_seq_len, f"max_t={max_t} >= maxSeqLen={max_seq_len}"

    corner_ids = np.full((N, 4, max_t), -1, dtype=np.int32)
    seq_lens = np.zeros(N, dtype=np.int32)
    fact_pos = np.zeros((N, 2), dtype=np.int32)
    q1_pred_pos = np.zeros(N, dtype=np.int32)
    q2_pred_pos = np.zeros(N, dtype=np.int32)
    cand_tokens = np.zeros((N, 5), dtype=np.int32)
    depths = np.zeros(N, dtype=np.int32)
    q1_depths = np.zeros(N, dtype=np.int32)
    ans_set = set(int(x) for x in wording_ans_tokens)

    for g, gr in enumerate(graphs):
        L = len(gr["corner_ids"][0]) + 1
        assert L < max_seq_len
        seq_lens[g] = L
        f0 = int(gr["fact_pos"][0]) + 1
        f1 = int(gr["fact_pos"][1]) + 1
        p1 = int(gr["scored"][0])
        p2 = int(gr["scored"][1])
        cands = [int(x) for x in gr["cand_tokens"]]
        assert len(cands) == 5 and len(set(cands)) == 5
        assert all(tok in ans_set for tok in cands), "candidate token not in wording answer set"
        t_a0, t_a1, t_b0, t_b1, t_c = cands

        for c in range(4):
            seq = [eot] + list(gr["corner_ids"][c])
            assert len(seq) == L and seq[0] == eot
            corner_ids[g, c, :L] = seq
            want_q2 = t_a0 if (c >> 1) == 0 else t_a1
            want_alt = t_b0 if (c & 1) == 0 else t_b1
            assert seq[f0] == want_q2 and seq[f1] == want_alt
            assert seq[p1 + 1] == t_c and seq[p2 + 1] == want_q2
            assert seq[p2] == corner_ids[g, 0, p2] and seq[p2] != want_q2

        assert 0 < f0 < p1 and 0 < f1 < p1 and f0 != f1 and p1 + 1 < p2 < L - 1
        fact_pos[g] = [f0, f1]
        q1_pred_pos[g] = p1
        q2_pred_pos[g] = p2
        cand_tokens[g] = cands
        depths[g] = int(gr["depth"])
        q1_depths[g] = int(gr["q1_depth"])

    return dict(
        corner_ids=corner_ids,
        seq_lens=seq_lens,
        fact_pos=fact_pos,
        q1_pred_pos=q1_pred_pos,
        q2_pred_pos=q2_pred_pos,
        cand_tokens=cand_tokens,
        depths=depths,
        q1_depths=q1_depths,
        wording_ans_tokens=np.asarray(wording_ans_tokens, dtype=np.int32),
    )


# --------------------------------------------------------------------------- 3-seed training draw builder & disjointness
def _body_before_q1(text: str) -> str:
    q_idx = text.find("?")
    assert q_idx > 0
    prefix = text[:q_idx]
    last_dot = prefix.rfind(".")
    assert last_dot > 0
    return prefix[: last_dot + 1]


def build_e1_training_draw(
    enc,
    seed_id: str,
    e1_spec: dict,
    legacy_spec: dict | None = None,
    wordings_map: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build one E1 training draw (`trainPairs=16` colors pairs -> 32 seqs, preserving r1653 exact dose)
    and programmatically verify ZERO overlap against:
      (a) all other E1 training seeds (`s0, s1, s2`),
      (b) all legacy `pilot` and `bank` pairs (colors, bosses, cities), and
      (c) all E1 `cities` and `months` 2x2 eval graphs (all 4 corners)."""
    if legacy_spec is None:
        legacy_spec = pairs_mod.load_spec()
    if wordings_map is None:
        wordings_map = load_all_wordings(e1_spec)

    seeds_by_id = {str(s["id"]): s for s in e1_spec["trainSeeds"]}
    assert seed_id in seeds_by_id, f"unknown E1 seed_id {seed_id!r}; expected {sorted(seeds_by_id)}"
    seed_cfg = seeds_by_id[seed_id]
    data_seed = str(seed_cfg["dataSeed"])
    init_seed = int(seed_cfg["initSeed"])

    train_w = str(e1_spec["trainWording"])
    n_pairs = int(e1_spec["trainPairs"])
    steps = int(e1_spec["trainSteps"])
    assert steps == 2 * n_pairs, f"expected exact 1-epoch 2*n_pairs dose ({steps} vs 2*{n_pairs})"
    assert data_seed != str(legacy_spec["seed"]) and data_seed != str(e1_spec["evalSeed"])

    eot = int(e1_spec["eotTokenId"])
    max_seq = int(e1_spec["gates"]["maxSeqLen"])

    # Generate using legacy `pairs.generate_pairs` with exact `legacy_spec` structure so s0 reproduces
    # r1653's exact pairs[0..15] (32 sequences) bit-for-bit!
    train_pairs = pairs_mod.generate_pairs(
        enc, train_w, n_pairs, legacy_spec, seed=data_seed, wordings_map=wordings_map
    )
    assert len(train_pairs) == n_pairs

    my_seqs: set[tuple[int, ...]] = set()
    my_bodies: set[str] = set()
    train_seqs: list[dict[str, Any]] = []
    for pair_idx, p in enumerate(train_pairs):
        for direction, raw_key, ans_key, txt_key in (
            ("orig", "orig_ids", "orig_ans", "orig_text"),
            ("flip", "flip_ids", "flip_ans", "flip_text"),
        ):
            raw = list(p[raw_key])
            ids = [eot] + raw
            L = len(ids)
            assert L < max_seq
            p1, p2 = int(p["scored"][0]), int(p["scored"][1])
            q1_ans, q2_ans = int(p["q1_ans"]), int(p[ans_key])
            assert ids[0] == eot and ids[p1 + 1] == q1_ans and ids[p2 + 1] == q2_ans
            my_seqs.add(tuple(raw))
            my_bodies.add(_body_before_q1(p[txt_key]))
            train_seqs.append(
                dict(
                    seq_idx=len(train_seqs),
                    pair_idx=pair_idx,
                    direction=direction,
                    ids=ids,
                    seq_len=L,
                    q1_pred_pos=p1,
                    q2_pred_pos=p2,
                    q1_ans=q1_ans,
                    q2_ans=q2_ans,
                    depth=int(p["depth"]),
                    q1_depth=int(p["q1_depth"]),
                )
            )
    assert len(my_seqs) == 2 * n_pairs, "duplicate sequence inside training draw"

    # Cross-seed disjointness check across ALL seeds in e1_spec.trainSeeds
    other_seed_seqs: set[tuple[int, ...]] = set()
    other_seed_bodies: set[str] = set()
    for other_id, other_cfg in seeds_by_id.items():
        if other_id == seed_id:
            continue
        assert str(other_cfg["dataSeed"]) != data_seed, "duplicate dataSeed across trainSeeds"
        assert int(other_cfg["initSeed"]) != init_seed, "duplicate initSeed across trainSeeds"
        for p in pairs_mod.generate_pairs(
            enc, train_w, n_pairs, legacy_spec, seed=str(other_cfg["dataSeed"]), wordings_map=wordings_map
        ):
            other_seed_seqs.add(tuple(p["orig_ids"]))
            other_seed_seqs.add(tuple(p["flip_ids"]))
            other_seed_bodies.add(_body_before_q1(p["orig_text"]))
            other_seed_bodies.add(_body_before_q1(p["flip_text"]))
    assert not (my_seqs & other_seed_seqs), "DATA LEAKAGE across E1 training seeds (seq overlap)"
    assert not (my_bodies & other_seed_bodies), "DATA LEAKAGE across E1 training seeds (body overlap)"

    # Legacy pilot/bank disjointness check
    legacy_seqs: set[tuple[int, ...]] = set()
    legacy_bodies: set[str] = set()
    bank_n = int(legacy_spec["splits"]["bank"])
    for w in list(legacy_spec["wordings"]["dev"]) + list(legacy_spec["wordings"]["holdout"]):
        for p in pairs_mod.generate_pairs(
            enc, w, bank_n, legacy_spec, seed=str(legacy_spec["seed"]), wordings_map=wordings_map
        ):
            legacy_seqs.add(tuple(p["orig_ids"]))
            legacy_seqs.add(tuple(p["flip_ids"]))
            legacy_bodies.add(_body_before_q1(p["orig_text"]))
            legacy_bodies.add(_body_before_q1(p["flip_text"]))
    assert not (my_seqs & legacy_seqs), "DATA LEAKAGE against legacy pilot/bank sequences"
    assert not (my_bodies & legacy_bodies), "DATA LEAKAGE against legacy pilot/bank bodies"

    # E1 eval disjointness check (and verify E1 eval cities is disjoint from legacy bank cities!)
    eval_seqs: set[tuple[int, ...]] = set()
    eval_bodies: set[str] = set()
    eval_n = int(e1_spec["evalCount"])
    for w in list(e1_spec["evalWordings"]):
        for gr in generate_e1_graphs(enc, w, eval_n, e1_spec, wordings_map=wordings_map):
            for c in range(4):
                eval_seqs.add(tuple(gr["corner_ids"][c]))
                eval_bodies.add(gr["body_texts"][c])
    assert not (my_seqs & eval_seqs), "DATA LEAKAGE between training draw and E1 eval graphs"
    assert not (my_bodies & eval_bodies), "DATA LEAKAGE between training bodies and E1 eval bodies"
    assert not (eval_seqs & legacy_seqs), "E1 eval graphs overlap legacy bank sequences!"
    assert not (eval_bodies & legacy_bodies), "E1 eval bodies overlap legacy bank bodies!"

    # Deterministic digest of the 32 training sequences for provenance
    seq_hasher = hashlib.sha256()
    for s in train_seqs:
        seq_hasher.update(json.dumps(s["ids"], separators=(",", ":")).encode("utf-8"))
        seq_hasher.update(b"\n")

    report = dict(
        passed=True,
        seed_id=seed_id,
        data_seed=data_seed,
        init_seed=init_seed,
        train_wording=train_w,
        n_train_pairs=n_pairs,
        n_train_seqs=len(train_seqs),
        train_seqs_sha256=seq_hasher.hexdigest(),
        other_train_seq_overlap=0,
        legacy_eval_seq_overlap=0,
        e1_eval_seq_overlap=0,
        e1_vs_legacy_eval_overlap=0,
    )
    return train_pairs, train_seqs, report


# --------------------------------------------------------------------------- selftest
def selftest(tokenizer_path: str | None = None) -> dict[str, Any]:
    e1_spec = load_e1_spec()
    legacy_spec = pairs_mod.load_spec()
    wordings_map = load_all_wordings(e1_spec)

    assert len(e1_spec["trainSeeds"]) == 3
    assert int(e1_spec["trainPairs"]) == 16 and int(e1_spec["trainSteps"]) == 32
    assert list(e1_spec["evalWordings"]) == ["cities", "months"]
    assert int(e1_spec["evalCount"]) == 128

    wt = pairs_mod.WordTokenizer.from_wordings(wordings_map)
    lex_wt = verify_lexicon_disjointness(wt.encode_ids, e1_spec, wordings_map)

    for w in e1_spec["evalWordings"]:
        g1 = generate_e1_graphs(wt.encode_ids, w, 16, e1_spec, wordings_map=wordings_map)
        g2 = generate_e1_graphs(wt.encode_ids, w, 16, e1_spec, wordings_map=wordings_map)
        g3 = generate_e1_graphs(wt.encode_ids, w, 16, e1_spec, seed=e1_spec["evalSeed"] + "-alt", wordings_map=wordings_map)
        assert g1 == g2, f"non-deterministic 2x2 graph generation for {w}"
        assert g1 != g3, f"different seed produced identical graphs for {w}"
        ans_toks = wording_answer_tokens(wt.encode_ids, w, wordings_map)
        packed = pack_e1_graphs_with_eot(g1, int(e1_spec["eotTokenId"]), int(e1_spec["gates"]["maxSeqLen"]), ans_toks)
        assert packed["corner_ids"].shape[0] == 16 and packed["corner_ids"].shape[1] == 4
        # Verify both f0 < f1 and f1 < f0 occur so contextual h5 is genuinely exercised!
        n_f1_before_f0 = sum(1 for gr in g1 if gr["f1_before_f0"])
        assert 0 < n_f1_before_f0 < 16, f"expected mix of f0<f1 and f1<f0, got {n_f1_before_f0}/16"

    # Verify all 3 training seeds are pairwise disjoint and s0 matches legacy train_lora_probe draw!
    s_reps = {}
    for scfg in e1_spec["trainSeeds"]:
        sid = str(scfg["id"])
        _, tseqs, rep = build_e1_training_draw(wt.encode_ids, sid, e1_spec, legacy_spec, wordings_map)
        assert len(tseqs) == 32
        s_reps[sid] = rep["train_seqs_sha256"]
    assert len(set(s_reps.values())) == 3, "two E1 training seeds produced identical sequences"

    # Verify s0 reproduces legacy pairs.generate_pairs("invalidation-lora-train-v1", 48)[:16] bit-for-bit!
    legacy_48 = pairs_mod.generate_pairs(
        wt.encode_ids, "colors", 48, legacy_spec, seed="invalidation-lora-train-v1", wordings_map=wordings_map
    )
    s0_pairs, _, _ = build_e1_training_draw(wt.encode_ids, "s0", e1_spec, legacy_spec, wordings_map)
    assert s0_pairs == legacy_48[:16], "s0 draw diverged from r1653's first 16 pairs!"

    real_info: dict[str, Any] = {}
    if tokenizer_path is not None:
        enc = pairs_mod.make_encoder(tokenizer_path)
        lex_real = verify_lexicon_disjointness(enc, e1_spec, wordings_map)
        real_lengths = {}
        for w in e1_spec["evalWordings"]:
            grs = generate_e1_graphs(enc, w, int(e1_spec["evalCount"]), e1_spec, wordings_map=wordings_map)
            ans_toks = wording_answer_tokens(enc, w, wordings_map)
            packed = pack_e1_graphs_with_eot(grs, int(e1_spec["eotTokenId"]), int(e1_spec["gates"]["maxSeqLen"]), ans_toks)
            lens = packed["seq_lens"].tolist()
            n_f1_lt_f0 = int((packed["fact_pos"][:, 1] < packed["fact_pos"][:, 0]).sum())
            real_lengths[w] = dict(
                count=len(grs),
                min_T=min(lens),
                max_T=max(lens),
                n_f1_before_f0=n_f1_lt_f0,
                n_answers=len(ans_toks),
            )
        real_seeds = {}
        for scfg in e1_spec["trainSeeds"]:
            sid = str(scfg["id"])
            _, _, rep = build_e1_training_draw(enc, sid, e1_spec, legacy_spec, wordings_map)
            real_seeds[sid] = rep["train_seqs_sha256"]
        assert len(set(real_seeds.values())) == 3
        real_info = dict(
            checked=True,
            lexicon=lex_real,
            lengths=real_lengths,
            train_seed_digests=real_seeds,
        )

    return dict(
        schema=e1_spec["schema"],
        e1_spec_sha256=e1_spec_sha256(e1_spec),
        lexicon_wt=lex_wt,
        train_seed_digests_wt=s_reps,
        real_tokenizer=real_info,
    )


def main(argv: list[str]) -> None:
    if "--selftest" in argv:
        tok_path = None
        if "--tokenizer" in argv:
            tok_path = argv[argv.index("--tokenizer") + 1]
        info = selftest(tok_path)
        print("e1_pairs selftest ok:", json.dumps(info))
        return
    raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
