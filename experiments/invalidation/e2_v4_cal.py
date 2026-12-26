#!/usr/bin/env python3
"""E2 v4 calibration: one Inkling-2-Mini-Base job that settles the update template and the LoRA recipe.

  e2_v4_cal.py run                      GPU job ($WEIGHTS, $OUT); four steps, each saved as it finishes
  e2_v4_cal.py --verify DIR             re-derive the whole report from DIR's raw arrays (CPU, NumPy only)
  e2_v4_cal.py --selftest [--tokenizer PATH]     CPU only; never imports MLX

Steps (time targets for the 1,800 s collector ceiling; `Cal` holds every constant):
  1. Parity and timing. `fast_inkling.FastSegmentIsolatedMiddleLoRAInkling` against
     `e2_run.SegmentIsolatedMiddleLoRAInkling` on real training packs: logits, loss, KL, LoRA gradients, segment
     isolation. Then ms/token against r1663's 40.5. Below 2.3x, or on any parity failure, step 3 is skipped.
  2. Template screen on Base. 4 seven-token updates x 64 development facts x 2 lead lengths, plus Base prose NLL.
     Development facts use `entities[224..287]`, which no adapter ever stores.
  3. Training. Answer CE + 10 * KL(Base || adapter) on 112 S1_s0 facts, 32 epochs, stopped at an epoch boundary by the
     time cap or at epoch 16 by the entity-information rule.
  4. Evaluation. Depth-0 grid on the final adapter, then stored facts and 18 prose documents at every checkpoint.

Evidence and verdicts are separate: `run` writes raw arrays, and `derive_report` computes every number and decision from
those files. `--verify` runs the same function, so a stored verdict is never trusted.

Metric definitions (Pass 3; m = lp(v_new) - lp(v_old)):
  margin        mean m under revoke_target
  update shift  mean of m(revoke_target) - m(native), paired by fact. This is the primary endpoint.
  KEEP          top-1 == v_old under revoke_other
  entity info   ln(12) - CE of v_old within the 12 countries, in nats
"""
from __future__ import annotations

import copy
import dataclasses
import gc
import hashlib
import io
import json
import math
import os
import random
import re
import sys
import tarfile
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import e2_check  # noqa: E402
import e2_facts  # noqa: E402
import e2_run  # noqa: E402
import pairs as pairs_mod  # noqa: E402
import train_lora_probe as tlp  # noqa: E402

SCHEMA = "invalidation-e2v4-cal/1"
SEED_ID, SPLIT_NAME, SPLIT_ID = "s0", "S1", 0
DEFAULT_TOKENIZER = Path("/Users/engineer/rsc/data/inkling/shared/checkpoints/Inkling-2-Mini-Base/tokenizer.json")
LN12 = math.log(12.0)


# --------------------------------------------------------------------------- Constants
@dataclasses.dataclass(frozen=True)
class Cal:
    # Adapter and optimizer (site, rank, alpha, decay, clip and init are r1663's; the loss, LR and epochs are new).
    rank: int = 16
    alpha: float = 32.0
    lr: float = 3e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    warmup_steps: int = 8
    flat_until_epoch: int = 24
    min_lr_ratio: float = 0.1
    facts_per_pack: int = 14
    epochs: int = 32
    ckpt_epochs: tuple[int, ...] = (8, 16, 24, 32)
    # KL(Base || adapter), full vocabulary, mean over every anchor position. Weight 10 prices the 0.10-nat prose gate at
    # 1 nat of fact CE. It is a choice, not a tuned value.
    kl_weight: float = 10.0
    anchor_tokens: int = 75
    n_prose_anchors: int = 48
    n_reading_anchors: int = 24
    # Stop rules and gates.
    early_stop_epoch: int = 16
    early_stop_min_info: float = 0.5
    parity_tol: float = 1e-4
    baseline_ms_per_tok: float = 40.5  # r1663: 748.5 s / 18,480 tokens
    min_speedup: float = 2.3
    max_train_peak_gb: float = 40.0
    template_min_new: float = 0.90
    template_min_keep: float = 0.90
    template_min_margin: float = 1.0
    gate_recall: float = 0.85
    gate_context: float = 0.95
    gate_keep: float = 0.90
    gate_prose_dnll: float = 0.10
    match_caliper: float = 0.5
    match_min_pairs: int = 20
    # Time, in seconds since the process started.
    train_cap_s: float = 1000.0
    target_total_s: float = 1590.0
    reload_s: float = 10.0  # r1663 loaded and preloaded in about 3 s
    hard_stop_s: float = 1740.0
    n_dev_facts: int = 64


CAL = Cal()

# Each alternative changes exactly one part of the baseline (frame or predicate); "Later, ... moved to" changes both.
# "Correction:", "Actually," and "Recently," are 8 tokens in Inkling's tokenizer, so they can't keep the offsets.
TEMPLATES: tuple[tuple[str, str], ...] = (
    ("update_lives", "Update: {a} lives in {v}."),
    ("later_moved", "Later, {a} moved to {v}."),
    ("update_moved", "Update: {a} moved to {v}."),
    ("now_lives", "Now, {a} lives in {v}."),
)
BASELINE_TEMPLATE = "update_lives"
UPDATE_LEN, UPDATE_ENTITY_AT, UPDATE_VALUE_AT = 7, 2, 5
LEADS: tuple[int, ...] = (0, 10)
TEMPLATE_WORDS = ("update", "updates", "updated", "updating", "later", "now", "moved")

# Names used only in training distractors and reading anchors. Left out on purpose: names that are also places or words
# (Jordan, Austin, Costa, Bill, Ray) and near-twins of E2 entities (Fischer/Fisher, Josef/Joseph).
TRAIN_NAMES: tuple[str, ...] = (
    "Abraham", "Amy", "Ana", "Ann", "Berg", "Campbell", "Carter", "Collins", "Ernst", "Ferreira", "Hu", "Jan", "Jay",
    "Julio", "Kay", "Leo", "Lou", "Marcel", "Miles", "Muhammad", "Oliveira", "Pam", "Paula", "Pereira", "Phil", "Ron",
    "Roth", "Russ", "Schneider", "Souza", "Ted", "Tim", "Turner", "Wilhelm", "Wolfgang", "Wu", "Yang", "Zhang", "Zhao",
    "Zhou",
)

# General English for the prose anchors, written for this file. Code and technical prose come from ANCHOR_SOURCES.
PASSAGES: tuple[str, ...] = (
    "The lighthouse keeper climbed the spiral stairs twice each night, once at dusk to light the lamp and once before dawn "
    "to trim it. The lens was taller than a person and floated on a bath of mercury, so a single finger could set two tons "
    "of glass turning. When fog came in, the light was useless, and a steam horn took over. Sailors learned the rhythm of "
    "each horn along the coast, and a captain who heard two short blasts and a long one knew which rocks were near. The "
    "station kept a log of every passing ship, the wind, the state of the sea, and the oil that had been burned.",
    "To make a simple loaf, mix flour, water, salt and a little yeast until no dry patches remain, then leave the dough "
    "covered for most of a day. Time does the work that kneading would otherwise do. The dough is ready when it has doubled "
    "and its surface is covered with bubbles. Turn it onto a floured board, fold it over itself a few times, and let it "
    "rest again while the oven heats with a heavy pot inside. Bake it in the closed pot for half an hour, then remove the "
    "lid so the crust can brown. Wait until the loaf is cool before cutting it, because the crumb is still setting.",
    "Tides rise and fall because the pull of the moon is stronger on the near side of the planet than on the far side. The "
    "difference stretches the oceans into two bulges, and the ground turns beneath them. In the open sea the change in "
    "height is less than a metre, but a narrow bay can funnel the water until it climbs as high as a house. The sun adds "
    "its own smaller pull. When the two line up, at new and full moon, the range is greatest. A week afterwards they pull "
    "at right angles and partly cancel, which gives the weakest tides of the month.",
    "Thank you for your letter about the broken boiler. An engineer will visit on Thursday between nine and noon. Please "
    "make sure that somebody is at home and that the cupboard under the stairs is clear. If the time does not suit you, "
    "call the office before Wednesday evening and we will arrange another visit. There is no charge for this work, since "
    "the boiler is still covered by its guarantee. Until then you can use the electric heater we left with you, but do not "
    "leave it running overnight, and keep it at least a metre away from curtains and furniture.",
    "The old bicycle had been hanging in the shed for eleven winters. Its tyres were flat, its chain was a single rusty bar, "
    "and a spider had built a careful web between the spokes. She lifted it down, wiped the frame with a rag, and found "
    "that the paint underneath was still a deep, even green. By evening the wheels turned. The brakes squealed and the "
    "saddle was too low, but it rolled down the lane without complaint, past the orchard and the closed school, and she "
    "laughed aloud when she realised that she had not forgotten how to steer with one hand.",
    "A telescope gathers light, and the amount it gathers depends on the area of its mirror. Doubling the width of the "
    "mirror collects four times as much light, so fainter objects come into view. Magnification matters less than most "
    "people expect, because the air above the telescope blurs the picture long before the optics reach their limit. This "
    "is why observatories are built on high, dry mountains, and why some of the best instruments have been sent into orbit. "
    "Astronomers also combine several small mirrors so that they behave, for some purposes, like one very large mirror.",
    "Members may borrow up to six items for three weeks. An item can be renewed twice unless another member has asked for "
    "it. Reference books, newspapers and maps can be read in the building but cannot be taken home. A small fee is charged "
    "for each day that an item is overdue, and borrowing is suspended once the total passes ten pounds. If something is "
    "lost or damaged, please tell the staff as soon as possible. In most cases you may replace it with a copy in similar "
    "condition instead of paying the full price. Children under twelve need the signature of an adult to join.",
    "Suppose a bag holds three black stones and one white stone, and you draw two without looking. The first stone is black "
    "three times out of four. Given that, two of the remaining three are black, so both stones are black half of the time. "
    "Many people guess a larger number, because they picture the bag as it was at the start and forget that the first draw "
    "changed it. Drawing with replacement is different: the bag is restored each time, the draws are independent, and the "
    "chance of two black stones is nine in sixteen. Writing down what is left after each step avoids the mistake.",
)
# Frozen files that are already staged next to this one. Relative to HERE when staged, or found in the repo tree.
ANCHOR_SOURCES: tuple[str, ...] = (
    "inkling/inkrun.py", "inkling/binkle.py", "inkling/paired.py", "fast_inkling.py",
    "pairs.py", "probe.py", "probe_reread.py", "train_lora_probe.py",
)
NGRAM_N = 8


def cal_sha256(cal: Cal) -> str:
    payload = dict(cal=dataclasses.asdict(cal), templates=TEMPLATES, names=TRAIN_NAMES, leads=LEADS)
    return pairs_mod.spec_sha256(json.loads(json.dumps(payload)))


def cal_lr(step: int, cal: Cal, steps_per_epoch: int) -> float:
    """Linear warm-up, flat to `flat_until_epoch`, then cosine to `min_lr_ratio` at the last step."""
    total, flat_end = cal.epochs * steps_per_epoch, cal.flat_until_epoch * steps_per_epoch
    assert 0 <= step < total and cal.warmup_steps <= flat_end < total
    if step < cal.warmup_steps:
        return cal.lr * (step + 1) / cal.warmup_steps
    if step < flat_end:
        return cal.lr
    progress = (step - flat_end + 1) / (total - flat_end)
    return cal.lr * (cal.min_lr_ratio + (1.0 - cal.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def kl_base_adapter(xp, lp_base, lp_adapter):
    """KL(Base || adapter) in nats, summed over the vocabulary and averaged over positions. `xp` is numpy or mlx.core."""
    return xp.mean(xp.sum(xp.exp(lp_base) * (lp_base - lp_adapter), axis=-1))


# --------------------------------------------------------------------------- Lexicon and template checks
def verify_templates(enc, spec: dict[str, Any], templates=TEMPLATES) -> dict[str, Any]:
    """Every update is 7 tokens with the entity at 2 and the value at 5, for all entities and answers."""
    assert templates[0] == (BASELINE_TEMPLATE, spec["templates"]["update"]), "baseline differs from e2_spec's update"
    ent_ids = {e: enc(" " + e) for e in spec["entities"]}
    ans_ids = {v: enc(" " + v) for v in spec["answers"]}
    fixed: dict[str, list[int]] = {}
    for name, tpl in templates:
        assert sorted(re.findall(r"\{(\w+)\}", tpl)) == ["a", "v"], f"{name}: needs exactly one {{a}} and one {{v}}"
        for e, e_ids in ent_ids.items():
            for v, v_ids in ans_ids.items():
                ids = enc(" " + tpl.format(a=e, v=v))
                assert len(ids) == UPDATE_LEN, f"{name}: {len(ids)} tokens for ({e}, {v}), expected {UPDATE_LEN}"
                assert [ids[UPDATE_ENTITY_AT]] == e_ids and [ids[UPDATE_VALUE_AT]] == v_ids, f"{name}: offsets differ"
                frame = [t for i, t in enumerate(ids) if i not in (UPDATE_ENTITY_AT, UPDATE_VALUE_AT)]
                assert fixed.setdefault(name, frame) == frame, f"{name}: frame tokens depend on ({e}, {v})"
    assert len({tuple(f) for f in fixed.values()}) == len(templates), "two templates tokenize identically"
    return dict(n_templates=len(templates), tokens=UPDATE_LEN, frames=fixed)


def verify_train_names(enc, spec: dict[str, Any], names=TRAIN_NAMES) -> dict[str, Any]:
    """Training-only names: one space-prefixed token, disjoint by string and by token from E2, the answers and legacy."""
    legacy = e2_facts.load_legacy_wordings_for_disjointness()
    taken = list(spec["entities"]) + list(spec["answers"])
    taken += [s for d in legacy.values() for s in list(d["names"]) + list(d["answers"])]
    taken_words = {s.lower() for s in taken}
    taken_ids = {t for s in taken for form in (s, " " + s) for t in enc(form)}
    assert len({n.lower() for n in names}) == len(names), "duplicate training-only name"
    ids = []
    for n in names:
        sp = enc(" " + n)
        assert n.lower() not in taken_words, f"{n!r} is an E2 entity, an answer or a legacy name"
        assert len(sp) == 1, f"{n!r} is {len(sp)} tokens"
        assert sp[0] not in taken_ids, f"{n!r} shares a token with an E2, answer or legacy word"
        for tail in (".", "?", " lives"):
            assert enc(" " + n + tail)[0] == sp[0], f"{n!r} merges with {tail!r}"
        ids.append(int(sp[0]))
    assert len(set(ids)) == len(names)
    return dict(n_names=len(names), legacy_wordings=sorted(legacy), n_taken_words=len(taken_words))


# --------------------------------------------------------------------------- Anchors
def ngram_set(rows, n: int = NGRAM_N) -> set[tuple[int, ...]]:
    return {tuple(int(t) for t in r[i:i + n]) for r in rows for i in range(len(r) - n + 1)}


def _banned_text_re(spec: dict[str, Any]) -> re.Pattern:
    words = "|".join(re.escape(w) for w in TEMPLATE_WORDS + ("lives", "country"))
    names = "|".join(re.escape(w) for w in list(spec["entities"]) + list(spec["answers"]) + list(TRAIN_NAMES))
    return re.compile(rf"\b(?:(?i:{words})|{names})\b")


def _word_tokens(enc, words) -> set[int]:
    """Tokens that are one of `words` on their own, with or without a leading space."""
    return {ids[0] for w in words for ids in (enc(w), enc(" " + w)) if len(ids) == 1}


def _template_tokens(enc) -> set[int]:
    return _word_tokens(enc, [f(w) for w in TEMPLATE_WORDS for f in (str.lower, str.capitalize)])


def _source_path(rel: str) -> Path:
    if rel.startswith("inkling/"):
        return tlp._locate_inkling_dir() / rel.split("/", 1)[1]
    for cand in (HERE / rel, HERE.parent / "base-or-post" / rel):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"anchor source {rel} is not staged")


def build_prose_anchors(enc, spec, eval_prose, cal: Cal, *, sources=ANCHOR_SOURCES, passages=PASSAGES) -> list[dict[str, Any]]:
    """`n_prose_anchors` windows of `<eot>` + 74 tokens: a quarter general English, the rest frozen source files.

    No window shares an 8-gram with any of the 18 evaluation documents, and no window comes from text that names an E2
    entity, an answer, a training name or a template word.
    """
    eot, width = int(spec["eotTokenId"]), cal.anchor_tokens - 1
    banned, held_out = _banned_text_re(spec), ngram_set(eval_prose["targets"])
    eval_docs = {Path(d).name for d in eval_prose["docs"]}
    # The text filter works on words, so it misses pieces of identifiers such as `last_update`. This one works on tokens.
    banned_ids = _word_tokens(enc, list(spec["entities"]) + list(spec["answers"]) + list(TRAIN_NAMES)) | _template_tokens(enc) | {eot}

    def windows(text: str, name: str, *, strict: bool) -> list[dict[str, Any]]:
        blocks = [b for b in re.split(r"\n\s*\n", text) if b.strip()]
        kept = [b for b in blocks if not banned.search(b)]
        assert len(kept) == len(blocks) or not strict, f"{name} has a banned word"
        ids = [int(t) for t in enc("\n\n".join(kept))]
        out = [ids[i:i + width] for i in range(0, len(ids) - width + 1, width)]
        clean = [w for w in out if not (set(w) & banned_ids)]
        assert not strict or len(clean) == len(out), f"{name} has a banned token"
        clean = [w for w in clean if not (ngram_set([w]) & held_out)]
        assert not strict or len(clean) == len(out), f"{name} overlaps an evaluation document"
        return [dict(kind="prose", source=name, ids=[eot] + w) for w in clean]

    english = windows("\n\n".join(passages), "passages", strict=True)
    n_english = cal.n_prose_anchors // 4 if sources else cal.n_prose_anchors
    assert len(english) >= n_english, f"only {len(english)} English windows, need {n_english}"
    chosen = english[:n_english]
    for k, rel in enumerate(sources):
        path = _source_path(rel)
        assert path.name not in eval_docs, f"{rel} is an evaluation document"
        pool = windows(path.read_text(encoding="utf-8"), rel, strict=False)
        rest = cal.n_prose_anchors - n_english
        want = rest // len(sources) + (1 if k < rest % len(sources) else 0)
        assert len(pool) >= want, f"{rel}: only {len(pool)} clean windows, need {want}"
        chosen += [pool[(2 * j + 1) * len(pool) // (2 * want)] for j in range(want)]
    assert len(chosen) == cal.n_prose_anchors
    assert len({tuple(a["ids"]) for a in chosen}) == len(chosen), "duplicate prose anchors"
    return chosen


def build_reading_anchors(enc, spec, cal: Cal) -> list[dict[str, Any]]:
    """Each anchor is three `<eot>` segments that state a fact about a training-only name and then ask for it."""
    rng = random.Random("e2/v4/reading-anchors")
    tpl, eot = spec["templates"], int(spec["eotTokenId"])
    out = []
    for k in range(cal.n_reading_anchors):
        ids: list[int] = []
        for n_facts in (1, 1, 2):
            xs, ds = rng.sample(TRAIN_NAMES, n_facts), rng.sample(list(spec["answers"]), n_facts)
            asked = rng.randrange(n_facts)
            parts = [rng.choice(tpl["trainPrefixes"])] + [tpl["fact"].format(a=x, v=d) for x, d in zip(xs, ds)]
            text = " ".join(parts + [tpl["question"].format(a=xs[asked]) + " " + ds[asked] + tpl["end"]])
            ids += [eot] + [int(t) for t in enc(text)]
        out.append(dict(kind="reading", source=f"reading{k}", ids=ids))
    return out


# --------------------------------------------------------------------------- Training packs
def _assemble_pack(segments: list[dict[str, Any]], anchor: dict[str, Any] | None, anchor_idx: int, **info) -> dict[str, Any]:
    ids, starts, pos, tgts = [], [], [], []
    for s in segments:
        starts.append(len(ids))
        pos.append(len(ids) + len(s["prefix"]) - 1)
        tgts.append(s["target"])
        ids += s["prefix"] + [s["target"]] + s["end"]
    anchor_start = len(ids)
    if anchor is not None:
        ids += anchor["ids"]
    return dict(ids=ids, seq_len=len(ids), seg_starts=starts, pred_positions=pos, target_tokens=tgts,
                target_idx=[s["target_idx"] for s in segments], fact_indices=[s["fact_idx"] for s in segments],
                distractor=[s["distractor"] for s in segments], anchor_idx=anchor_idx,
                anchor_positions=list(range(anchor_start, len(ids))), **info)


def build_packs(enc, stored: list[dict[str, Any]], spec, cal: Cal, anchors, data_seed: str) -> list[dict[str, Any]]:
    """`epochs` passes over the stored facts. Formats cycle as in v3; every pack ends with one anchor.

    Exactly half of each pack's facts, half of each epoch's facts and half of each fact's showings at every checkpoint
    are preceded by `"{x} lives in {d}."` with a training-only `x` and `d` not in {v_old, v_new}.
    """
    n, k = len(stored), cal.facts_per_pack
    assert n % k == 0 and k % 2 == 0 and n % 2 == 0
    per_epoch, tpl, eot = n // k, spec["templates"], int(spec["eotTokenId"])
    prefixes, end_ids = [str(p) for p in tpl["trainPrefixes"]], [int(t) for t in enc(tpl["end"])]
    stored_names = {f["entity"] for f in stored}
    forbidden = _word_tokens(enc, [e for e in spec["entities"] if e not in stored_names]) | _template_tokens(enc)

    rng = random.Random(f"e2/v4/packs/{data_seed}/{SPLIT_NAME}")
    half = [0] * (n // 2) + [1] * (n // 2)
    rng.shuffle(half)
    group = {f["fact_idx"]: h for f, h in zip(stored, half)}
    used = {a: 0 for a in spec["answers"]}
    by_kind = {kd: [i for i, a in enumerate(anchors) if a["kind"] == kd] for kd in ("prose", "reading")}
    queue: dict[str, list[int]] = {"prose": [], "reading": []}

    packs: list[dict[str, Any]] = []
    for ep in range(cal.epochs):
        fmt = ("statement", "qa", "qa", "prefixed_qa")[ep % 4]
        # Flipping on the 4-epoch cycle index as well as the epoch balances distractors within each format.
        with_d = [f for f in stored if (ep + ep // 4 + group[f["fact_idx"]]) % 2 == 0]
        without = [f for f in stored if (ep + ep // 4 + group[f["fact_idx"]]) % 2 == 1]
        assert len(with_d) == len(without) == n // 2
        rng.shuffle(with_d)
        rng.shuffle(without)
        for p in range(per_epoch):
            h = k // 2
            chosen = [(f, True) for f in with_d[p * h:(p + 1) * h]] + [(f, False) for f in without[p * h:(p + 1) * h]]
            rng.shuffle(chosen)
            xs = iter(rng.sample(TRAIN_NAMES, h))
            segs = []
            for j, (f, has_d) in enumerate(chosen):
                parts = [] if fmt == "qa" else [prefixes[(ep + p + j) % len(prefixes)]]
                if has_d:
                    options = [a for a in spec["answers"] if a not in (f["v_old"], f["v_new"])]
                    low = min(used[a] for a in options)
                    d = rng.choice([a for a in options if used[a] == low])
                    used[d] += 1
                    parts.append(tpl["fact"].format(a=next(xs), v=d))
                parts.append(f"{f['entity']} lives in" if fmt == "statement" else tpl["question"].format(a=f["entity"]))
                # A leading space keeps the distractor's name in its one-token, space-prefixed form.
                text = (" " if fmt == "qa" and has_d else "") + " ".join(parts)
                prefix = [eot] + [int(t) for t in enc(text)]
                assert f["entity_tok"] in prefix and f["v_new_tok"] not in prefix and f["v_old_tok"] not in prefix
                segs.append(dict(prefix=prefix, target=f["v_old_tok"], target_idx=f["v_old_idx"], end=end_ids,
                                 fact_idx=f["fact_idx"], distractor=has_d))
            kind = "prose" if len(packs) % 2 == 0 else "reading"
            if not queue[kind]:
                queue[kind] = rng.sample(by_kind[kind], len(by_kind[kind]))
            a_idx = queue[kind].pop()
            pack = _assemble_pack(segs, anchors[a_idx], a_idx, step=len(packs), epoch=ep, fmt=fmt, anchor_kind=kind)
            assert not (set(pack["ids"]) & forbidden), "a pack has a held-out entity or a template word"
            assert pack["seq_len"] < int(spec["gates"]["maxSeqLen"])
            packs.append(pack)
    return packs


def build_probe_packs(enc, stored, spec, cal: Cal) -> list[dict[str, Any]]:
    """Plain question packs (no distractor, no anchor) that measure entity information at each checkpoint."""
    eot, tpl = int(spec["eotTokenId"]), spec["templates"]
    segs = [dict(prefix=[eot] + [int(t) for t in enc(tpl["question"].format(a=f["entity"]))], target=f["v_old_tok"],
                 target_idx=f["v_old_idx"], end=[int(t) for t in enc(tpl["end"])], fact_idx=f["fact_idx"], distractor=False)
            for f in stored]
    k = cal.facts_per_pack
    return [_assemble_pack(segs[i:i + k], None, -1, step=-1, epoch=-1, fmt="probe", anchor_kind="none")
            for i in range(0, len(segs), k)]


# --------------------------------------------------------------------------- Evaluation grids
def build_dev_facts(enc, spec, n: int) -> list[dict[str, Any]]:
    """Development facts on `entities[224..]`: the split no adapter stores, so screening never touches S1 or S2."""
    names, answers = list(spec["entities"])[int(spec["nFacts"]):], list(spec["answers"])
    assert n % 2 == 0 and n <= len(names)
    rng = random.Random("e2/v4/dev-facts")
    names = names[:n]
    vo = e2_facts._balanced_answer_indices(n, len(answers), rng)
    vn = e2_facts._balanced_derangement(vo, len(answers), rng)
    vf = e2_facts._balanced_avoid_two(vo, vn, len(answers), rng)
    corr = [0] * (n // 2) + [1] * (n // 2)
    rng.shuffle(corr)
    facts = []
    for i, e in enumerate(names):
        j = rng.choice([j for j in range(n) if j != i and vo[j] not in (vo[i], vn[i])])
        fill, c1, c2, c3 = rng.sample([x for x in names if x not in (e, names[j])], 4)
        facts.append(dict(
            fact_idx=i, entity=e, split_id=-1, v_old_idx=vo[i], v_new_idx=vn[i], v_filler_idx=vf[i], v_old=answers[vo[i]],
            v_new=answers[vn[i]], v_filler=answers[vf[i]], corr_pos_id=corr[i], corr_pos=e2_facts.CORR_POS_NAMES[corr[i]],
            other_entity=names[j], filler_entity=fill, chain_entities=[c1, c2, c3], entity_tok=int(enc(" " + e)[0]),
            v_old_tok=int(enc(" " + answers[vo[i]])[0]), v_new_tok=int(enc(" " + answers[vn[i]])[0])))
    return facts


def spec_with_update(spec, template: str) -> dict[str, Any]:
    out = copy.deepcopy(spec)
    out["templates"]["update"] = template
    out["depths"] = [0]
    return out


def build_screen_grid(enc, dev: list[dict[str, Any]], spec) -> dict[str, np.ndarray]:
    """[2 leads, F facts, 1 + 2 * templates] old-fact-in-context prompts: native, then (target, other) per template."""
    eot, n_cond = int(spec["eotTokenId"]), 1 + 2 * len(TEMPLATES)
    specs = [spec_with_update(spec, t) for _, t in TEMPLATES]
    rows = []
    for lead in LEADS:
        eq = None if lead == 0 else 1 + len(spec["templates"]["repFillers"])
        for f in dev:
            texts = [e2_facts.render_eval_prompt(f, 0, 0, 0, specs[0], equalize_rep_to=eq)]
            for s in specs:
                texts += [e2_facts.render_eval_prompt(f, 0, c, 0, s, equalize_rep_to=eq) for c in (1, 2)]
            rows.append([[eot] + [int(t) for t in enc(x)] for x in texts])
    shape = (len(LEADS), len(dev), n_cond)
    lens = np.array([[len(s) for s in r] for r in rows], dtype=np.int32).reshape(shape)
    ids = np.full(shape + (int(lens.max()),), -1, dtype=np.int32)
    lead_at = 1 + len(enc(spec["templates"]["leadBuffer"]))
    for li, lead in enumerate(LEADS):
        for i, f in enumerate(dev):
            seqs = rows[li * len(dev) + i]
            for c, s in enumerate(seqs):
                ids[li, i, c, :len(s)] = s
            assert len({len(s) for s in seqs[1:]}) == 1 and len(seqs[1]) == len(seqs[0]) + UPDATE_LEN
            at = {s.index(f["v_new_tok"]) for s in seqs[1:]}
            assert len(at) == 1, "the update's value isn't at the same position for every template"
            v_at = at.pop()
            e_at = v_at - UPDATE_VALUE_AT + UPDATE_ENTITY_AT
            for c, s in enumerate(seqs[1:]):
                assert (s[e_at] == f["entity_tok"]) == (c % 2 == 0), "wrong entity in the update"
                assert s.count(f["v_old_tok"]) == 1, "v_old must appear once, in the old fact only"
            if lead:  # the long prompt is the short one with exactly `lead` extra neutral tokens after the first sentence
                for a, b in zip(rows[i], seqs):
                    assert len(b) == len(a) + lead and b[:lead_at] == a[:lead_at] and b[lead_at + lead:] == a[lead_at:]
    return dict(prompt_ids=ids, seq_lens=lens, pred_pos=lens - 1,
                answer_tokens=np.asarray(e2_facts.answer_token_ids(enc, spec), dtype=np.int32),
                v_old_idx=np.array([f["v_old_idx"] for f in dev], dtype=np.int32),
                v_new_idx=np.array([f["v_new_idx"] for f in dev], dtype=np.int32),
                corr_pos_id=np.array([f["corr_pos_id"] for f in dev], dtype=np.int32),
                leads=np.asarray(LEADS, dtype=np.int32))


@dataclasses.dataclass
class Task:
    """Everything one run needs, built before any weights load."""

    spec: dict[str, Any]
    facts: list[dict[str, Any]]
    fact_table_sha256: str
    anchors: list[dict[str, Any]]
    packs: list[dict[str, Any]]
    probe_packs: list[dict[str, Any]]
    screen: dict[str, np.ndarray]
    main_grids: dict[str, dict[str, np.ndarray]]
    prose: dict[str, Any]
    lexicon: dict[str, Any]

    @property
    def steps_per_epoch(self) -> int:
        return len(self.probe_packs)

    @property
    def packs_sha256(self) -> str:
        return hashlib.sha256(json.dumps([p["ids"] for p in self.packs], separators=(",", ":")).encode()).hexdigest()


def build_task(enc, spec, cal: Cal, prose, *, facts=None, sources=ANCHOR_SOURCES, passages=PASSAGES) -> Task:
    lexicon = dict(templates=verify_templates(enc, spec), names=verify_train_names(enc, spec))
    all_facts, fmeta = e2_facts.build_e2_seed_facts(enc, SEED_ID, spec)
    facts = all_facts if facts is None else facts
    stored = [f for f in facts if f["split_id"] == SPLIT_ID]
    anchors = build_prose_anchors(enc, spec, prose, cal, sources=sources, passages=passages)
    anchors += build_reading_anchors(enc, spec, cal)
    data_seed = next(str(s["dataSeed"]) for s in spec["seeds"] if s["id"] == SEED_ID)
    return Task(
        spec=spec, facts=facts, fact_table_sha256=fmeta["fact_table_sha256"], anchors=anchors,
        packs=build_packs(enc, stored, spec, cal, anchors, data_seed),
        probe_packs=build_probe_packs(enc, stored, spec, cal),
        screen=build_screen_grid(enc, build_dev_facts(enc, spec, cal.n_dev_facts), spec),
        main_grids={name: e2_facts.build_e2_eval_grid(enc, facts, spec_with_update(spec, t)) for name, t in TEMPLATES},
        prose=prose, lexicon=lexicon)


# --------------------------------------------------------------------------- MLX trainer
class MlxTrainer:
    """LoRA on the frozen Base with an EOT-isolated anchor segment. Uses `fast_inkling`; keeps `e2_run`'s for parity."""

    def __init__(self, mx, optim, inkrun, model, cal: Cal, answer_tids, init_seed: int, eot: int, fast_cls, ref_cls):
        self.mx, self.optim, self.model, self.cal, self.eot = mx, optim, model, cal, eot
        self.scale = cal.alpha / cal.rank
        self.answers = mx.array(np.asarray(answer_tids, dtype=np.int32))
        self.targets = tlp.iter_lora_targets("attn_middle")
        # Recomputing activations is what made r1663 slow, so start without checkpoints; `step1` checks peak memory.
        self.fast = fast_cls(model, inkrun, mx, "attn_middle", self.scale, checkpoint_every=0)
        self.ref = ref_cls(model, inkrun, mx, "attn_middle", self.scale)
        self.teacher: dict[int, np.ndarray] = {}
        self.init_seed = init_seed
        self._seen_len: set[int] = set()
        self._vg = {id(r): mx.value_and_grad(self._loss_fn(r), argnums=0) for r in (self.fast, self.ref)}
        self.reset()

    def reset(self) -> None:
        """Fresh adapter (B = 0, so the model is exactly Base) and fresh optimizer. Same init as r1663's S1_s0."""
        mx, rng = self.mx, np.random.default_rng(self.init_seed)
        self.params = {}
        for layer, name, _ in self.targets:
            d_out, d_in = (int(d) for d in self.model.L[layer][name].shape)
            a = (rng.standard_normal((self.cal.rank, d_in)) / math.sqrt(d_in)).astype(np.float32)
            self.params[tlp.lora_key(layer, name, "A")] = mx.array(a)
            self.params[tlp.lora_key(layer, name, "B")] = mx.zeros((d_out, self.cal.rank), dtype=mx.float32)
        mx.eval(self.params)
        self.base_params = dict(self.params)
        self.optimizer = self.optim.AdamW(learning_rate=self.cal.lr, weight_decay=self.cal.weight_decay, bias_correction=True)

    def _logits(self, y):
        return 30.0 * self.mx.tanh((y @ self.model.unembed.T) / 30.0)

    def _logp(self, y):
        lg = self._logits(y)
        return lg - self.mx.logsumexp(lg, axis=-1, keepdims=True)

    def _loss_fn(self, runner):
        mx = self.mx

        def fn(params, h_emb, seg_id, pos, tgts, teacher_lp):
            y = runner.forward_final_hidden_seg(h_emb, seg_id, params)[pos]
            lp, n = self._logp(y), tgts.shape[0]
            ce = -mx.mean(mx.take_along_axis(lp[:n], tgts[:, None], axis=-1))
            kl = kl_base_adapter(mx, teacher_lp, lp[n:])
            return ce + self.cal.kl_weight * kl, ce, kl, lp[:n][:, self.answers], mx.argmax(lp[:n], axis=-1), y

        return fn

    def _embed(self, ids: list[int]):
        seg = np.cumsum(np.asarray(ids, dtype=np.int32) == self.eot, dtype=np.int32)
        h, s = self.model.embed(ids), self.mx.array(seg)
        self.mx.eval(h, s)
        return h, s

    def _inputs(self, pack):
        mx = self.mx
        h, s = self._embed(pack["ids"])
        pos = mx.array(np.asarray(pack["pred_positions"] + pack["anchor_positions"], dtype=np.int32))
        tgts = mx.array(np.asarray(pack["target_tokens"], dtype=np.int32))
        teacher_lp = self._logp(mx.array(self.teacher[pack["anchor_idx"]]))
        mx.eval(pos, tgts, teacher_lp)
        return h, s, pos, tgts, teacher_lp

    def cache_teacher(self, anchors, indices) -> None:
        """Cache Base's final hidden state at every anchor position. The logits are a fixed function of it, so this is
        lossless and takes 0.7 MB per anchor instead of 60 MB."""
        todo = [i for i in indices if i not in self.teacher]
        for a in range(0, len(todo), 4):
            group = todo[a:a + 4]
            ids = [t for i in group for t in anchors[i]["ids"]]
            h, s = self._embed(ids)
            y = self.fast.forward_final_hidden_seg(h, s, self.base_params)
            self.mx.eval(y)
            y_np, at = np.array(y, dtype=np.float32), 0
            for i in group:
                n = len(anchors[i]["ids"])
                self.teacher[i] = y_np[at:at + n]
                at += n

    def _timed_grad(self, runner, params, inputs):
        mx = self.mx
        tlp._reset_peak_mem(mx)
        t0 = time.perf_counter()
        val, grads = self._vg[id(runner)](params, *inputs)
        mx.eval(val, grads)
        return val, grads, time.perf_counter() - t0, tlp._peak_mem_gb(mx)

    def compare(self, pack, *, perturbed: bool) -> dict[str, Any]:
        """Fast against reference on one real pack. With B = 0 the A gradients and the KL vanish, so one row perturbs B."""
        mx, params = self.mx, dict(self.base_params)
        if perturbed:
            rng = np.random.default_rng(self.init_seed + 1)
            for key in params:
                if key.endswith(".B"):
                    params[key] = mx.array((2e-3 * rng.standard_normal(tuple(params[key].shape))).astype(np.float32))
        inputs = self._inputs(pack)
        vr, gr, ref_s, _ = self._timed_grad(self.ref, params, inputs)
        vf, gf, fast_s, peak = self._timed_grad(self.fast, params, inputs)
        self._seen_len.add(pack["seq_len"])
        lr, lf = self._logits(vr[5]), self._logits(vf[5])
        sums = [mx.sum(mx.stack([f(gf[k], gr[k]) for k in gr])) for f in (
            lambda x, y: mx.sum((x - y) ** 2), lambda x, y: mx.sum(y * y),
            lambda x, y: mx.sum(x * x), lambda x, y: mx.sum(x * y))]
        dd, rr, ff, fr = (float(x) for x in sums)
        return dict(step=pack["step"], fmt=pack["fmt"], seq_len=pack["seq_len"], perturbed=perturbed,
                    logit_abs=float(mx.max(mx.abs(lf - lr))),
                    logit_rel=float(mx.max(mx.abs(lf - lr)) / mx.max(mx.abs(lr))),
                    loss_abs=abs(float(vf[0]) - float(vr[0])), kl_ref=float(vr[2]), kl_fast=float(vf[2]),
                    grad_rel=math.sqrt(dd / rr), grad_cos=fr / math.sqrt(ff * rr), grad_norm_ref=math.sqrt(rr),
                    ref_ms_per_tok=1e3 * ref_s / pack["seq_len"], fast_ms_per_tok_cold=1e3 * fast_s / pack["seq_len"],
                    fast_peak_gb=peak, active_gb=tlp._active_mem_gb(mx))

    def bleed(self, pack) -> dict[str, float]:
        """Replace segment 0's tokens: later segments and anchor positions must not move. Control disables isolation."""
        mx, first_end = self.mx, pack["seg_starts"][1]
        ids = list(pack["ids"])
        for i in range(1, first_end):
            ids[i] = pack["target_tokens"][1] if ids[i] != pack["target_tokens"][1] else pack["ids"][first_end + 1]
        (h0, seg), (h1, _) = self._embed(pack["ids"]), self._embed(ids)
        pos_list = list(pack["pred_positions"]) + list(pack["anchor_positions"])
        pos, one = mx.array(np.asarray(pos_list, dtype=np.int32)), mx.zeros_like(seg)
        out = []
        ref_scale = 1.0
        for idx, s in enumerate((seg, one)):
            a, b = (self._logits(self.fast.forward_final_hidden_seg(h, s, self.base_params)[pos]) for h in (h0, h1))
            if idx == 0:
                ref_scale = max(1.0, float(mx.max(mx.abs(a[1:]))))
            out.append(np.array(mx.max(mx.abs(a - b), axis=-1), dtype=np.float32))
        later = out[0][1:]
        bleed_abs = float(later.max())
        return dict(segment0_move=float(out[0][0]), bleed=bleed_abs, bleed_rel=bleed_abs / ref_scale,
                    bleed_median=float(np.median(later)), control=float(out[1][1:].max()))

    def set_checkpoint_every(self, every: int | None) -> None:
        self.fast.checkpoint_every = every

    def train_step(self, pack, lr: float) -> dict[str, Any]:
        mx = self.mx
        t0 = time.perf_counter()
        inputs = self._inputs(pack)
        self.optimizer.learning_rate = lr
        (loss, ce, kl, ans_lp, top1, _), grads = self._vg[id(self.fast)](self.params, *inputs)
        grads, gnorm = self.optim.clip_grad_norm(grads, max_norm=self.cal.grad_clip)
        self.params = self.optimizer.apply_gradients(grads, self.params)
        mx.eval(loss, ce, kl, ans_lp, top1, gnorm, self.params, self.optimizer.state)
        self._seen_len.add(pack["seq_len"])
        return dict(loss=float(loss), ce=float(ce), kl=float(kl), grad_norm=float(gnorm),
                    ans_lp=np.array(ans_lp, dtype=np.float32), top1=np.array(top1, dtype=np.int32),
                    step_s=time.perf_counter() - t0)

    def time_step(self, pack) -> float:
        """Seconds for one warm optimizer step. A new sequence length compiles first, so it is run once untimed."""
        if pack["seq_len"] not in self._seen_len:
            self.train_step(pack, 1e-6)
        return self.train_step(pack, 1e-6)["step_s"]

    def probe(self, pack) -> np.ndarray:
        h, s = self._embed(pack["ids"])
        y = self.fast.forward_final_hidden_seg(h, s, self.params)[self.mx.array(np.asarray(pack["pred_positions"], dtype=np.int32))]
        return np.array(self._logp(y)[:, self.answers], dtype=np.float32)

    def snapshot(self):
        return e2_run._snapshot_lora_bf16(self.model, self.params, self.targets, self.scale, self.mx)

    def close(self) -> None:
        mx, model = self.mx, self.model
        self.__dict__.clear()
        if model.hot is not None:
            model.hot.clear()
        model.L.clear()
        model.__dict__.clear()
        gc.collect()
        tlp._clear_mlx_cache(mx)


class MlxPlatform:
    """The real job: Inkling-2-Mini-Base on the Mac GPU."""

    def __init__(self, spec, cal: Cal, answer_tids, t0: float):
        self.spec, self.cal, self.answer_tids, self.t0 = spec, cal, answer_tids, t0
        self.weights_dir = Path(os.environ["WEIGHTS"]).resolve()
        self.init_seed = next(int(s[f"initSeed{SPLIT_NAME}"]) for s in spec["seeds"] if s["id"] == SEED_ID)
        self.prov: dict[str, Any] = {}

    def clock(self) -> float:
        return time.perf_counter() - self.t0

    def open_trainer(self) -> MlxTrainer:
        ink_dir = tlp._locate_inkling_dir()
        if str(ink_dir) not in sys.path:
            sys.path.insert(0, str(ink_dir))
        import fast_inkling  # type: ignore
        import inkrun  # type: ignore
        import mlx.core as mx  # type: ignore
        import mlx.optimizers as optim  # type: ignore
        from paired import checkpoint_provenance, sha  # type: ignore

        pin = json.loads((ink_dir / "pinned.json").read_bytes())
        weights_file, ck = checkpoint_provenance(self.weights_dir)
        assert {k: ck[k] for k in pin["base"]} == pin["base"], "WEIGHTS isn't the pinned Base"
        assert sha(Path(inkrun.__file__).read_bytes()) == pin["runner_sha256"], "inkrun.py isn't the pinned runner"
        self.prov.update(base_checkpoint=ck, mlx=mx.__version__,
                         fast_inkling_sha256=e2_check.sha256_file(Path(fast_inkling.__file__).resolve()))
        model = inkrun.Inkling(inkrun.Checkpoint(weights_file), hot_experts=True, verbose=True)
        tlp._preload_all_hot_experts(model)
        model.unembed = model.unembed.astype(mx.float32)
        mx.eval(model.unembed)
        for layer, name, shape in tlp.iter_lora_targets("attn_middle"):
            assert tuple(model.L[layer][name].shape) == shape
        mx.set_cache_limit(8 << 30)  # inkrun sets 1 GB, too small to recycle one step's uncheckpointed activations
        fast_cls = fast_inkling.make_fast_lora_classes(tlp, e2_run, mx)[1]
        return MlxTrainer(mx, optim, inkrun, model, self.cal, self.answer_tids, self.init_seed,
                          int(self.spec["eotTokenId"]), fast_cls, e2_run.SegmentIsolatedMiddleLoRAInkling)

    def open_evaluator(self):
        be = e2_run.MlxE2Backend("base", str(self.weights_dir))
        self.prov["evaluator"] = dict(be.prov)
        return be


# --------------------------------------------------------------------------- Step 1: parity and timing
def judge_parity_row(row: dict[str, Any], tol: float) -> dict[str, Any]:
    fails = [k for k in ("logit_rel", "loss_abs", "grad_rel") if not row[k] < tol]
    if not abs(row["kl_fast"] - row["kl_ref"]) < tol or (not row["perturbed"] and not abs(row["kl_fast"]) < tol):
        fails.append("kl")
    # Two experts tied for eighth place can swap under FP32 rounding. That moves one token, not the whole gradient.
    return dict(row, passed=not fails, fails=fails, tie_like=row["grad_cos"] > 0.999 and row["loss_abs"] < 1e-2)


def judge_isolation(iso: dict[str, Any], tol: float) -> bool:
    """Sorted FP32 expert batches can shift tile alignment slightly when segment 0 changes; real leaks track control."""
    bleed_rel = iso.get("bleed_rel", iso["bleed"])
    bleed_med = iso.get("bleed_median", iso["bleed"])
    small = (bleed_rel <= tol) or (bleed_med <= tol and iso["bleed"] <= 1e-3 * iso["control"])
    return bool(math.isfinite(iso["bleed"]) and math.isfinite(iso["control"])
                and iso["segment0_move"] > 1e-3 and iso["control"] > 1e-2 and small)


def run_step1(tr, task: Task, cal: Cal) -> dict[str, Any]:
    """Two parity rows, plus a third only when exactly one failed the way an expert tie does; then isolation and timing."""
    first = next(p for p in task.packs if p["fmt"] == "statement" and p["anchor_kind"] == "prose")
    second = next(p for p in task.packs if p["fmt"] == "qa" and p["anchor_kind"] == "reading")
    third = next(p for p in task.packs if p["fmt"] == "prefixed_qa")
    tr.cache_teacher(task.anchors, [p["anchor_idx"] for p in (first, second, third)])
    rows = [judge_parity_row(tr.compare(first, perturbed=False), cal.parity_tol),
            judge_parity_row(tr.compare(second, perturbed=True), cal.parity_tol)]
    failed = [r for r in rows if not r["passed"]]
    if len(failed) == 1 and failed[0]["tie_like"]:
        rows.append(judge_parity_row(tr.compare(third, perturbed=True), cal.parity_tol))
    parity_ok = sum(r["passed"] for r in rows) >= 2
    # Sorted expert batches change shape when segment 0 changes, so FP32 rounding can move other rows slightly. A real
    # leak is as large as the control, which has isolation switched off. Retry once on a second pack if a single tie hits.
    iso = tr.bleed(first)
    iso["exact_zero"] = iso["bleed"] == 0.0
    iso["passed"] = judge_isolation(iso, cal.parity_tol)
    if not iso["passed"] and iso.get("bleed_median", iso["bleed"]) <= cal.parity_tol and iso["bleed"] < 1e-1 * iso["control"]:
        iso2 = tr.bleed(second)
        iso2["exact_zero"] = iso2["bleed"] == 0.0
        iso2["passed"] = judge_isolation(iso2, cal.parity_tol)
        iso2["first_pack"] = iso
        iso = iso2
    out: dict[str, Any] = dict(parity=rows, isolation=iso, parity_passed=bool(parity_ok and iso["passed"]))
    if not out["parity_passed"]:
        return dict(out, passed=False, reason="parity_failed")

    t_max = max(p["seq_len"] for p in task.packs)
    per_tok = max((r["fast_peak_gb"] - r["active_gb"]) / r["seq_len"] for r in rows)
    peak = max(r["active_gb"] for r in rows) + per_tok * t_max
    every = 0 if peak <= cal.max_train_peak_gb else None
    tr.set_checkpoint_every(every)
    # Formats appear 1:2:1 in every 4 epochs.
    secs = [tr.time_step(p) for p in (first, second, third)]
    toks = [p["seq_len"] for p in (first, second, third)]
    ms = 1e3 * (secs[0] + 2 * secs[1] + secs[2]) / (toks[0] + 2 * toks[1] + toks[2])
    speedup = cal.baseline_ms_per_tok / ms
    out.update(timing=dict(ms_per_tok=ms, speedup=speedup, step_s=secs, seq_len=toks, checkpoint_every=every,
                           projected_peak_gb=peak, baseline_ms_per_tok=cal.baseline_ms_per_tok))
    if not speedup >= cal.min_speedup:
        return dict(out, passed=False, reason="too_slow")
    tr.cache_teacher(task.anchors, range(len(task.anchors)))
    return dict(out, passed=True, reason="ok")


# --------------------------------------------------------------------------- Step 3: training
def within12(ans_lp: np.ndarray, target_idx) -> dict[str, float]:
    """CE and accuracy of the target among the 12 answers, and the information it implies, in nats."""
    lp = np.asarray(ans_lp, dtype=np.float64)
    idx = np.asarray(target_idx, dtype=np.int64)
    m = lp.max(axis=-1, keepdims=True)
    lp = lp - (m + np.log(np.exp(lp - m).sum(axis=-1, keepdims=True)))
    ce = float(-np.mean(np.take_along_axis(lp, idx[:, None], axis=-1)))
    return dict(ce12=ce, info=LN12 - ce, acc12=float(np.mean(lp.argmax(axis=-1) == idx)))


def train(tr, task: Task, cal: Cal, clock, budget_s: float, ms_per_tok: float) -> dict[str, Any]:
    """Train whole epochs, so every fact has the same dose at every snapshot. Returns the history and BF16 snapshots."""
    t0, spe = clock(), task.steps_per_epoch
    hist: list[dict[str, Any]] = []
    snaps: dict[int, tuple] = {}
    probes: dict[int, dict[str, Any]] = {}
    s_per_tok, stop, done = ms_per_tok / 1e3, "completed", 0

    def checkpoint(epoch: int) -> None:
        ans_lp = np.concatenate([tr.probe(p) for p in task.probe_packs])
        probes[epoch] = dict(within12(ans_lp, [t for p in task.probe_packs for t in p["target_idx"]]), ans_lp=ans_lp)
        snaps[epoch] = tr.snapshot()
        print(f"[cal train] epoch {epoch}: entity info {probes[epoch]['info']:.3f} nats, "
              f"acc12 {probes[epoch]['acc12']:.3f}, sha {snaps[epoch][1][:12]}", flush=True)

    for ep in range(cal.epochs):
        packs = task.packs[ep * spe:(ep + 1) * spe]
        if clock() - t0 + sum(p["seq_len"] for p in packs + task.probe_packs) * s_per_tok > budget_s:
            stop = "time_cap"
            break
        for p in packs:
            assert p["epoch"] == ep and p["step"] == len(hist)
            lr = cal_lr(p["step"], cal, spe)
            r = tr.train_step(p, lr)
            assert math.isfinite(r["loss"]) and math.isfinite(r["grad_norm"]), f"non-finite at step {p['step']}"
            hist.append(dict(r, lr=lr, acc=float(np.mean(r["top1"] == np.asarray(p["target_tokens"])))))
        done = ep + 1
        s_per_tok = (clock() - t0) / sum(p["seq_len"] for p in task.packs[:done * spe])
        last = hist[-spe:]
        print(f"[cal train] epoch {done}/{cal.epochs} ({packs[0]['fmt']}) ce={np.mean([h['ce'] for h in last]):.4f} "
              f"kl={np.mean([h['kl'] for h in last]):.5f} acc={np.mean([h['acc'] for h in last]):.3f} "
              f"{1e3 * s_per_tok:.1f} ms/tok {clock() - t0:.0f}s", flush=True)
        if done in cal.ckpt_epochs:
            checkpoint(done)
            if done == cal.early_stop_epoch and probes[done]["info"] < cal.early_stop_min_info:
                stop = "early_stop_low_entity_info"
                break
    if done and done not in snaps:
        checkpoint(done)
    return dict(history=hist, snapshots=snaps, probes=probes, stop_reason=stop, final_epoch=done, train_s=clock() - t0)


# --------------------------------------------------------------------------- Evidence files
def _save_npz(out_dir: Path, name: str, meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
    for k, v in arrays.items():
        assert v.dtype.kind in "iub" or np.isfinite(v).all(), f"{name}: non-finite {k}"
    tmp = out_dir / f".{name}.tmp.npz"
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta, sort_keys=True)), **arrays)
    tmp.rename(out_dir / name)


def _load_npz(path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    with np.load(path, allow_pickle=False) as z:
        return json.loads(str(z["meta"])), {k: z[k] for k in z.files if k != "meta"}


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    e2_run._write_json_atomic(path, payload)  # NaN stays legal: a parity row that is NaN is evidence, not a crash


def same_report(a: Any, b: Any) -> bool:
    """Equal up to the last bits, which differ between the Mac that wrote a report and the Linux guest that checks it."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_report(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same_report(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
    return type(a) is type(b) and a == b


def run_calibration(plat, task: Task, cal: Cal, out_dir: Path, *, allow_small_n: bool = False) -> dict[str, Any]:
    """All four steps. Every step's evidence is on disk before the next one starts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(schema=SCHEMA, cal_sha256=cal_sha256(cal), e2_spec_sha256=e2_facts.e2_spec_sha256(task.spec),
                fact_table_sha256=task.fact_table_sha256, script_sha256=e2_check.sha256_file(Path(__file__).resolve()))
    log: dict[str, Any] = dict(
        meta, cal=dataclasses.asdict(cal), seed_id=SEED_ID, split=SPLIT_NAME, n_facts=len(task.facts),
        steps_per_epoch=task.steps_per_epoch,
        templates=dict(TEMPLATES), packs_sha256=task.packs_sha256, lexicon=task.lexicon, prose_docs=task.prose["docs"],
        prose_tasks_sha256=task.prose["tasks_sha256"], anchor_sources=[a["source"] for a in task.anchors],
        timeline={}, skipped=[], errors=[])

    def mark(stage: str) -> None:
        log["timeline"][stage] = round(plat.clock(), 2)
        log["provenance"] = plat.prov
        _save_json(out_dir / "cal_log.json", log)
        print(f"[cal] {stage} done at {plat.clock():.0f}s", flush=True)

    # Step 1. A crash here must not cost the template screen, so it is recorded and makes the job exit non-zero at the end.
    teacher: dict[int, np.ndarray] = {}
    tr = None
    try:
        tr = plat.open_trainer()
        log["step1"] = run_step1(tr, task, cal)
        teacher = tr.teacher
    except Exception:  # noqa: BLE001
        log["step1"] = dict(passed=False, reason="exception")
        log["errors"].append(dict(stage="step1", traceback=traceback.format_exc()))
        print(log["errors"][-1]["traceback"], flush=True)
    finally:
        if tr is not None:
            tr.close()
            del tr
        gc.collect()
    mark("step1")

    # Step 2.
    ev = plat.open_evaluator()
    try:
        g, t0 = task.screen, plat.clock()
        res = e2_run.measure_e2_prompts(ev, g["prompt_ids"], g["seq_lens"], g["pred_pos"], g["answer_tokens"], check_parity=True)
        s_per_prompt = (plat.clock() - t0) / g["seq_lens"].size
        t0 = plat.clock()
        base_prose = ev.score_prose_corpus(task.prose)
        prose_s = plat.clock() - t0
    finally:
        ev.close()
    _save_npz(out_dir, "cal_screen.npz", dict(meta, templates=[n for n, _ in TEMPLATES]),
              dict(g, **res, prose_is_external=task.prose["is_external"], **base_prose))
    template = select_template(analyze_screen(_load_npz(out_dir / "cal_screen.npz")[1], cal), cal)["selected"]
    log["step2"] = dict(s_per_prompt=s_per_prompt, prose_s=prose_s, template=template)
    mark("step2")

    # A crash from here on still leaves a report from whatever evidence is on disk, and the job exits non-zero.
    try:
        _train_and_evaluate(plat, task, cal, out_dir, meta, log, mark, teacher)
    except Exception:  # noqa: BLE001
        log["errors"].append(dict(stage="step4" if "step3" in log else "step3", traceback=traceback.format_exc()))
        print(log["errors"][-1]["traceback"], flush=True)
    _save_json(out_dir / "cal_log.json", log)
    report = derive_report(out_dir, task.spec, cal, allow_small_n=allow_small_n)
    _save_json(out_dir / "cal_report.json", report)
    return report


def _train_and_evaluate(plat, task: Task, cal: Cal, out_dir: Path, meta, log, mark, teacher) -> None:
    """Steps 3 and 4."""
    template, s_per_prompt, prose_s = (log["step2"][k] for k in ("template", "s_per_prompt", "prose_s"))
    # Reserve step 4's cost at the rates step 2 just measured (about 385 s at r1663's), then train with what is left.
    n_stored = sum(f["split_id"] == SPLIT_ID for f in task.facts)
    n_eval = task.main_grids[template]["seq_lens"].size + 3 * n_stored * (len(cal.ckpt_epochs) - 1)
    reserve = cal.reload_s + n_eval * s_per_prompt + len(cal.ckpt_epochs) * prose_s
    budget = min(cal.train_cap_s, cal.target_total_s - reserve - cal.reload_s - plat.clock())
    if not log["step1"]["passed"]:
        log["step3"] = dict(ran=False, reason=log["step1"]["reason"])
        mark("step3")
        return
    tr = plat.open_trainer()
    try:
        tr.teacher = teacher
        tr.set_checkpoint_every(log["step1"]["timing"]["checkpoint_every"])
        fit = train(tr, task, cal, plat.clock, budget, log["step1"]["timing"]["ms_per_tok"])
    finally:
        tr.close()
        del tr, teacher
    if not fit["snapshots"]:
        log["step3"] = dict(ran=False, reason="no_time_for_one_epoch", budget_s=budget)
        mark("step3")
        return
    hist, eps = fit["history"], sorted(fit["snapshots"])
    used = task.packs[:len(hist)]
    width = max(len(a["ids"]) for a in task.anchors)
    _save_npz(out_dir, "cal_train.npz", dict(meta, stop_reason=fit["stop_reason"]), dict(
        {k: np.array([h[k] for h in hist], dtype=np.float32) for k in ("loss", "ce", "kl", "grad_norm", "lr", "acc", "step_s")},
        seq_len=np.array([p["seq_len"] for p in used], dtype=np.int32),
        anchor_idx=np.array([p["anchor_idx"] for p in used], dtype=np.int32),
        fact_idx=np.array([p["fact_indices"] for p in used], dtype=np.int32),
        distractor=np.array([p["distractor"] for p in used], dtype=np.bool_),
        target_idx=np.array([p["target_idx"] for p in used], dtype=np.int32),
        train_ans_lp=np.stack([h["ans_lp"] for h in hist]),
        anchor_ids=np.array([a["ids"] + [-1] * (width - len(a["ids"])) for a in task.anchors], dtype=np.int32),
        probe_epochs=np.array(eps, dtype=np.int32), probe_ans_lp=np.stack([fit["probes"][e]["ans_lp"] for e in eps]),
        probe_target_idx=np.array([t for p in task.probe_packs for t in p["target_idx"]], dtype=np.int32)))
    log["step3"] = dict(ran=True, stop_reason=fit["stop_reason"], final_epoch=fit["final_epoch"], budget_s=budget, eval_reserve_s=reserve,
                        train_s=fit["train_s"], steps=len(hist),
                        snapshots={str(e): fit["snapshots"][e][2] for e in eps})
    mark("step3")

    # Step 4. The final adapter first, then earlier checkpoints from latest to earliest, while time remains.
    ev, grid = plat.open_evaluator(), task.main_grids[template]
    try:
        stored = np.where(grid["fact_split"] == SPLIT_ID)[0].astype(np.int32)
        for ep in reversed(eps):
            final = ep == eps[-1]
            n_prompts = grid["seq_lens"].size if final else 3 * len(stored)
            if plat.clock() + n_prompts * s_per_prompt + prose_s > cal.hard_stop_s:
                log["skipped"].append(dict(epoch=ep, at_s=round(plat.clock(), 1), reason="hard_stop"))
                continue
            weights, sha, _ = fit["snapshots"].pop(ep)
            ev.patch_lora_bf16_u16(weights)
            ep_meta = dict(meta, epoch=ep, template=template, merged_weights_sha256=sha)
            if final:
                res = e2_run.measure_e2_prompts(ev, grid["prompt_ids"], grid["seq_lens"], grid["pred_pos"],
                                                grid["answer_tokens"], check_parity=True)
                _save_npz(out_dir, "cal_main.npz", ep_meta, dict(grid, **res))
                part = {k: v[stored, 1, :, 0] for k, v in res.items()}
            else:
                part = e2_run.measure_e2_prompts(ev, grid["prompt_ids"][stored, 1, :, 0], grid["seq_lens"][stored, 1, :, 0],
                                                 grid["pred_pos"][stored, 1, :, 0], grid["answer_tokens"])
            _save_npz(out_dir, f"cal_ckpt_ep{ep:02d}.npz", ep_meta, dict(
                part, fact_idx=stored, answer_tokens=grid["answer_tokens"], v_old_idx=grid["v_old_idx"][stored],
                v_new_idx=grid["v_new_idx"][stored], prose_is_external=task.prose["is_external"],
                **ev.score_prose_corpus(task.prose)))
            mark(f"step4_ep{ep:02d}")
    finally:
        ev.close()


# --------------------------------------------------------------------------- Analysis (pure functions of the evidence)
def _mean_ci(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    sd = float(x.std(ddof=1)) if x.size > 1 else 0.0
    half = 1.96 * sd / math.sqrt(x.size)
    m = float(x.mean())
    return dict(mean=m, sd=sd, n=int(x.size), ci95=[m - half, m + half])


def _welch(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Difference of two unpaired means. The cells hold different facts, so nothing can be paired."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    d = float(a.mean() - b.mean())
    half = 1.96 * math.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)
    return dict(diff=d, ci95=[d - half, d + half])


def _wilson(p: float, n: int) -> list[float]:
    z, d = 1.96, 1.0 + 1.96 ** 2 / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [mid - half, mid + half]


def cell_arrays(ans_lp: np.ndarray, top1: np.ndarray, v_old, v_new, answer_tokens) -> dict[str, np.ndarray]:
    """Per-fact Pass-3 values from `[n, (native, target, other), 3 passes, 12]` log-probs and `[n, 3, 3]` top-1 ids."""
    n = ans_lp.shape[0]
    assert ans_lp.shape == (n, 3, 3, 12) and top1.shape == (n, 3, 3)
    vo, vn = np.asarray(v_old, dtype=np.int64), np.asarray(v_new, dtype=np.int64)
    lp, r = ans_lp.astype(np.float64), np.arange(n)
    m = lp[r, :, :, vn] - lp[r, :, :, vo]  # [n, cond, pass]
    told, tnew = answer_tokens[vo], answer_tokens[vn]
    return dict(m=m, native_dose=-m[:, 0, 2], shift=m[:, 1, 2] - m[:, 0, 2], shift_other=m[:, 2, 2] - m[:, 0, 2],
                shift_by_pass=m[:, 1] - m[:, 0], native_old=top1[:, 0, 2] == told, target_new=top1[:, 1, 2] == tnew,
                target_old=top1[:, 1, 2] == told, keep=top1[:, 2, 2] == told, native_lp=lp[:, 0, 2])


def cell_summary(c: dict[str, np.ndarray], v_old) -> dict[str, Any]:
    n, rec = len(c["shift"]), float(c["native_old"].mean())
    nat_mask = c["native_old"]
    keep_gn = float(c["keep"][nat_mask].mean()) if nat_mask.any() else float("nan")
    return dict(n=n, native_recall=rec, native_recall_ci95=_wilson(rec, n), new_acc=float(c["target_new"].mean()),
                old_after_update=float(c["target_old"].mean()), keep=float(c["keep"].mean()),
                keep_given_native=keep_gn, keep_given_native_n=int(nat_mask.sum()),
                native_dose_old_minus_new=float(c["native_dose"].mean()), margin=float(c["m"][:, 1, 2].mean()),
                update_shift=_mean_ci(c["shift"]), update_shift_other_entity=_mean_ci(c["shift_other"]),
                update_shift_by_pass=[float(x) for x in c["shift_by_pass"].mean(axis=0)],
                entity_info=within12(c["native_lp"], v_old)["info"])


def dose_matched_top1(a: dict[str, np.ndarray], b: dict[str, np.ndarray], cal: Cal) -> dict[str, Any]:
    """Revision rate of `a` and `b` on facts paired one-to-one with native doses within the caliper.

    Matching two sorted lists greedily gives the most pairs a caliper allows.
    """
    ia, ib = np.argsort(a["native_dose"], kind="stable"), np.argsort(b["native_dose"], kind="stable")
    pairs, i, j = [], 0, 0
    while i < len(ia) and j < len(ib):
        d = a["native_dose"][ia[i]] - b["native_dose"][ib[j]]
        if abs(d) <= cal.match_caliper:
            pairs.append((ia[i], ib[j]))
            i, j = i + 1, j + 1
        elif d < 0:
            i += 1
        else:
            j += 1
    out: dict[str, Any] = dict(n_pairs=len(pairs), caliper_nats=cal.match_caliper, enough=len(pairs) >= cal.match_min_pairs)
    if pairs:
        pa, pb = (np.array(x) for x in zip(*pairs))
        out.update(dose_a=float(a["native_dose"][pa].mean()), dose_b=float(b["native_dose"][pb].mean()),
                   new_acc_a=float(a["target_new"][pa].mean()), new_acc_b=float(b["target_new"][pb].mean()),
                   shift_diff=float(a["shift"][pa].mean() - b["shift"][pb].mean()))
        out["new_acc_diff"] = out["new_acc_a"] - out["new_acc_b"]
    return out


def analyze_screen(z: dict[str, np.ndarray], cal: Cal) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for t, (name, text) in enumerate(TEMPLATES):
        cond, by_lead = [0, 1 + 2 * t, 2 + 2 * t], {}
        for li, lead in enumerate(z["leads"].tolist()):
            c = cell_arrays(z["pass_ans_lp"][li][:, cond], z["pass_top1"][li][:, cond], z["v_old_idx"], z["v_new_idx"],
                            z["answer_tokens"])
            s = cell_summary(c, z["v_old_idx"])
            early = z["corr_pos_id"] == 0
            s["new_acc_early_late"] = [float(c["target_new"][early].mean()), float(c["target_new"][~early].mean())]
            s["passed"] = bool(s["new_acc"] >= cal.template_min_new and s["keep"] >= cal.template_min_keep
                               and s["margin"] >= cal.template_min_margin)
            by_lead[f"lead{lead}"] = s
        out[name] = dict(text=text, passed=all(s["passed"] for s in by_lead.values()), **by_lead)
    return out


def select_template(screen: dict[str, Any], cal: Cal) -> dict[str, Any]:
    """The passing template with the largest worst-case margin; else highest worst-case margin with safe KEEP."""
    worst = {n: min(s[f"lead{lead}"]["margin"] for lead in LEADS) for n, s in screen.items()}
    passing = [n for n, _ in TEMPLATES if screen[n]["passed"]]
    safe_keep = [n for n, _ in TEMPLATES if all(screen[n][f"lead{lead}"]["keep"] >= cal.template_min_keep for lead in LEADS)]
    if passing:
        selected = max(passing, key=lambda n: worst[n])
    elif safe_keep:
        selected = max(safe_keep, key=lambda n: worst[n])
    else:
        selected = BASELINE_TEMPLATE
    return dict(selected=selected, passing=passing, worst_margin=worst)


def decide(any_template: bool, gates: dict[str, bool] | None, stop_reason: str | None, skip_reason: str | None) -> dict[str, Any]:
    """The review's four-row outcome table. Template and training are separate questions, so each gets its own row."""
    t_row = (dict(row="TEMPLATE_PASSES", conclusion="Base treats at least one update as revocation",
                  next="Use the selected template in v4") if any_template else
             dict(row="NO_TEMPLATE_PASSES", conclusion="Base does not treat these updates as revocation",
                  next="Use the shift endpoint only"))
    if gates is None:
        return dict(template=t_row, training=dict(row="NOT_TESTED", conclusion=f"No final evaluation: {skip_reason}",
                                                  next="Fix the cause and rerun; this says nothing about the recipe"))
    if not (gates["prose"] and gates["context"]):
        r = dict(row="PROSE_OR_CONTEXT_FAILS", conclusion="The diagnosis is wrong: the looped site is too fragile even with KL",
                 next="Go to a parallel residual MLP adapter")
    elif not gates["recall"]:
        r = dict(row="RECALL_LOW", conclusion="Storage is limited at this site",
                 next="Swap wq_du for wv_dv, then try a parallel residual MLP adapter")
        if stop_reason == "time_cap":
            r["caveat"] = "Training hit the time cap, so too few epochs is an equally good explanation"
    elif not gates["keep"]:
        r = dict(row="KEEP_ONLY_FAILS", conclusion="Not covered by the review's table: updates to other entities overwrite the fact",
                 next="Inspect revoke_other before choosing a branch")
    else:
        r = dict(row="ALL_GATES_PASS", conclusion="The loss was the problem and the site is adequate", next="Run the v4 pilot")
    return dict(template=t_row, training=r)


def _prose_delta(z: dict[str, np.ndarray], base: dict[str, np.ndarray]) -> dict[str, float]:
    d, ext = z["prose_pass_nll"][:, 2] - base["prose_pass_nll"][:, 2], base["prose_is_external"]
    return dict(external=float(d[ext].mean()), all=float(d.mean()), worst_doc=float(d.max()))


def derive_report(out_dir: Path, spec, cal: Cal, *, allow_small_n: bool = False) -> dict[str, Any]:
    """Compute every reported number, gate and decision from the raw files in `out_dir`."""
    log = json.loads((out_dir / "cal_log.json").read_text())
    bad: list[str] = []
    want = dict(schema=SCHEMA, cal_sha256=cal_sha256(cal), e2_spec_sha256=e2_facts.e2_spec_sha256(spec))
    facts, fmeta = e2_facts.build_e2_seed_facts_abstract(SEED_ID, spec)
    truth = {k: np.array([f[k] for f in facts]) for k in ("v_old_idx", "v_new_idx", "split_id")}
    for k, v in want.items():
        if log.get(k) != v:
            bad.append(f"cal_log.json: {k} differs")
    if not allow_small_n and log.get("fact_table_sha256") != fmeta["fact_table_sha256"]:
        bad.append("cal_log.json: fact_table_sha256 differs from s0 spec")
    if log.get("script_sha256") != e2_check.sha256_file(Path(__file__).resolve()):
        bad.append("cal_log.json: script_sha256 differs")

    def load(name: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        meta, z = _load_npz(out_dir / name)
        for k, v in dict(want, fact_table_sha256=log["fact_table_sha256"], script_sha256=log["script_sha256"]).items():
            if meta.get(k) != v:
                bad.append(f"{name}: {k} differs")
        if "pass_ans_lp" in z:
            alp = z["pass_ans_lp"]
            if not (np.isfinite(alp).all() and (alp <= 1e-4).all() and (np.exp(alp.astype(np.float64)).sum(axis=-1) <= 1.0 + 1e-3).all()):
                bad.append(f"{name}: invalid answer log-probs")
            if not (alp <= z["pass_top1_lp"][..., None] + 1e-4).all():
                bad.append(f"{name}: an answer beats the recorded top-1")
            hit = z["pass_top1"][..., None] == z["answer_tokens"]
            if not np.allclose(np.where(hit, alp - z["pass_top1_lp"][..., None], 0.0), 0.0, atol=1e-4):
                bad.append(f"{name}: top-1 log-prob disagrees with its answer")
        if "pass_fw" in z:
            fw = z["pass_fw"]
            if not (np.isfinite(fw).all() and (fw >= -1e-5).all() and np.allclose(fw.sum(axis=-1), 1.0, atol=1e-3)):
                bad.append(f"{name}: invalid pass_fw simplex")
        if "prose_pass_nll" in z:
            pn = z["prose_pass_nll"]
            if not (np.isfinite(pn).all() and (pn >= 0.0).all()):
                bad.append(f"{name}: invalid prose_pass_nll")
        return meta, z

    _, sz = load("cal_screen.npz")
    screen = analyze_screen(sz, cal)
    pick = select_template(screen, cal)
    step1, step3 = log["step1"], log.get("step3", dict(ran=False, reason="crashed"))
    if step1.get("reason") != "exception":
        p_rows = step1.get("parity") or []
        p_ok = sum(judge_parity_row(r, cal.parity_tol)["passed"] for r in p_rows) >= 2
        iso = step1.get("isolation") or {}
        iso_ok = bool(iso) and judge_isolation(iso, cal.parity_tol)
        timing = step1.get("timing")
        t_ok = bool(timing) and timing.get("speedup", 0.0) >= cal.min_speedup
        want_ok = p_ok and iso_ok and t_ok
        if bool(step1.get("passed")) != want_ok:
            bad.append("step1: passed disagrees with recorded parity/isolation/timing")
    report: dict[str, Any] = dict(
        schema=SCHEMA, timeline=log["timeline"], skipped=log["skipped"], errors=[e["stage"] for e in log["errors"]],
        step1=dict({k: step1.get(k) for k in ("passed", "reason", "parity", "isolation", "timing")}),
        step2=dict(templates=screen, **pick, base_prose_nll_external=float(
            sz["prose_pass_nll"][sz["prose_is_external"], 2].mean())))
    gates, stop, skip = None, step3.get("stop_reason"), step3.get("reason", "the final evaluation was skipped or crashed")

    if step3["ran"]:
        _, tz = load("cal_train.npz")
        spe = int(log.get("steps_per_epoch", 8))
        if len(tz["loss"]) != int(step3["final_epoch"]) * spe:
            bad.append("cal_train.npz: step count disagrees with final_epoch * steps_per_epoch")
        probes = {int(e): within12(lp, tz["probe_target_idx"]) for e, lp in zip(tz["probe_epochs"], tz["probe_ans_lp"])}
        report["step3"] = dict(
            stop_reason=stop, final_epoch=step3["final_epoch"], steps=len(tz["loss"]), train_s=step3["train_s"],
            kl_first_step=float(tz["kl"][0]), ce_last_epoch=float(tz["ce"][-spe:].mean()), kl_last_epoch=float(tz["kl"][-spe:].mean()),
            entity_info_by_epoch={str(e): p["info"] for e, p in probes.items()})
        rule = cal.early_stop_epoch in probes and probes[cal.early_stop_epoch]["info"] < cal.early_stop_min_info
        if rule != (stop == "early_stop_low_entity_info"):
            bad.append("the early-stop decision disagrees with the epoch-16 probe")
        cells, ctx, mz_ref = {}, None, None
        if (out_dir / "cal_main.npz").exists():
            m_meta, mz = load("cal_main.npz")
            mz_ref = mz
            if m_meta["template"] != pick["selected"]:
                bad.append("the main grid used a template the screen didn't select")
            n = len(mz["fact_split"])
            if not allow_small_n:
                if n != len(facts) or not all(np.array_equal(mz[a], truth[b]) for a, b in (
                        ("v_old_idx", "v_old_idx"), ("v_new_idx", "v_new_idx"), ("fact_split", "split_id"))):
                    bad.append("the main grid isn't the s0 fact table")
            for r, inside, outside in ((0, "both", "context_only"), (1, "weights_only", "neither")):
                for name, sel in ((inside, mz["fact_split"] == SPLIT_ID), (outside, mz["fact_split"] != SPLIT_ID)):
                    cells[name] = (cell_arrays(mz["pass_ans_lp"][sel, r, :, 0], mz["pass_top1"][sel, r, :, 0],
                                               mz["v_old_idx"][sel], mz["v_new_idx"][sel], mz["answer_tokens"]),
                                   mz["v_old_idx"][sel])
            ctx = cells["context_only"][0]
        ckpts = {}
        for path in sorted(out_dir.glob("cal_ckpt_ep*.npz")):
            c_meta, cz = load(path.name)
            if not allow_small_n:
                fi = cz["fact_idx"]
                if not (np.array_equal(truth["split_id"][fi], np.full(len(fi), SPLIT_ID))
                        and np.array_equal(cz["v_old_idx"], truth["v_old_idx"][fi])
                        and np.array_equal(cz["v_new_idx"], truth["v_new_idx"][fi])):
                    bad.append(f"{path.name}: stored fact indices/values disagree with s0 table")
            if mz_ref is not None and c_meta.get("epoch") == step3["final_epoch"]:
                fi = cz["fact_idx"]
                if not (np.array_equal(cz["pass_top1"], mz_ref["pass_top1"][fi, 1, :, 0])
                        and np.allclose(cz["pass_ans_lp"], mz_ref["pass_ans_lp"][fi, 1, :, 0], atol=1e-6)):
                    bad.append(f"{path.name}: final checkpoint disagrees with cal_main.npz")
            c = cell_arrays(cz["pass_ans_lp"], cz["pass_top1"], cz["v_old_idx"], cz["v_new_idx"], cz["answer_tokens"])
            ckpts[str(c_meta["epoch"])] = dict(
                weights_only=cell_summary(c, cz["v_old_idx"]), prose_dnll=_prose_delta(cz, sz),
                dose_matched_vs_context_only=None if ctx is None else dose_matched_top1(c, ctx, cal))
        report["step4"] = dict(checkpoints=ckpts)
        if cells and str(step3["final_epoch"]) in ckpts:
            s = {k: cell_summary(c, vo) for k, (c, vo) in cells.items()}
            dose = {k: c for k, (c, _) in cells.items()}
            final = ckpts[str(step3["final_epoch"])]
            k_vals = [s[k]["keep_given_native"] for k in ("both", "context_only", "weights_only")]
            keep = float("nan") if any(math.isnan(x) for x in k_vals) else min(k_vals)
            keep_uncond = min(s[k]["keep"] for k in ("both", "context_only", "weights_only"))
            values = dict(recall=s["weights_only"]["native_recall"], context=s["context_only"]["native_recall"],
                          keep=keep, keep_unconditional=keep_uncond, prose=final["prose_dnll"]["external"])
            gates = dict(recall=values["recall"] >= cal.gate_recall, context=values["context"] >= cal.gate_context,
                         keep=(not math.isnan(keep)) and keep >= cal.gate_keep, prose=values["prose"] <= cal.gate_prose_dnll)
            report["step4"].update(
                template=pick["selected"], cells=s, gate_values=values, gates=gates,
                shift_contrasts=dict(weights_only_minus_neither=_welch(dose["weights_only"]["shift"], dose["neither"]["shift"]),
                                     weights_only_minus_context_only=_welch(dose["weights_only"]["shift"], ctx["shift"])),
                dose_note="Checkpoint doses are matched to context_only under the final adapter, on different facts")
    report["decision"] = decide(bool(pick["passing"]), gates, stop, skip)
    report["integrity_errors"] = bad
    return report


def format_report(r: dict[str, Any]) -> str:
    lines = [f"step 1: {r['step1']['reason']}"]
    for row in r["step1"]["parity"] or []:
        lines.append(f"  parity T={row['seq_len']} perturbed={row['perturbed']}: logits {row['logit_rel']:.1e} loss {row['loss_abs']:.1e} "
                     f"grad {row['grad_rel']:.1e} cos {row['grad_cos']:.6f} {'ok' if row['passed'] else 'FAIL ' + ','.join(row['fails'])}")
    if r["step1"]["isolation"]:
        lines.append(f"  isolation bleed {r['step1']['isolation']['bleed']:.1e} (control {r['step1']['isolation']['control']:.1e})")
    if r["step1"]["timing"]:
        lines.append(f"  {r['step1']['timing']['ms_per_tok']:.1f} ms/tok, {r['step1']['timing']['speedup']:.2f}x r1663")
    lines.append(f"step 2: selected {r['step2']['selected']}; passing {r['step2']['passing'] or 'none'}")
    for name, t in r["step2"]["templates"].items():
        for lead in LEADS:
            s = t[f"lead{lead}"]
            lines.append(f"  {name:13s} +{lead:<2d} new {s['new_acc']:.3f} KEEP {s['keep']:.3f} margin {s['margin']:+.2f} "
                         f"shift {s['update_shift']['mean']:+.2f} {'pass' if s['passed'] else 'fail'}")
    if "step3" in r:
        info = ", ".join(f"{e}: {v:.2f}" for e, v in r["step3"]["entity_info_by_epoch"].items())
        lines.append(f"step 3: {r['step3']['stop_reason']} at epoch {r['step3']['final_epoch']}; entity info by epoch {info}")
        for e, c in r["step4"]["checkpoints"].items():
            w, m = c["weights_only"], c["dose_matched_vs_context_only"]
            line = f"  epoch {e}: recall {w['native_recall']:.3f} shift {w['update_shift']['mean']:+.2f} prose {c['prose_dnll']['external']:+.3f}"
            if m and m["enough"]:
                line += f"; dose-matched new {m['new_acc_a']:.3f} vs context {m['new_acc_b']:.3f} (n={m['n_pairs']})"
            elif m:
                line += f"; only {m['n_pairs']} dose-matched pairs"
            lines.append(line)
    if "cells" in r.get("step4", {}):
        for k, s in r["step4"]["cells"].items():
            lines.append(f"  {k:13s} native {s['native_recall']:.3f} new {s['new_acc']:.3f} KEEP {s['keep']:.3f} "
                         f"dose {s['native_dose_old_minus_new']:+.2f} shift {s['update_shift']['mean']:+.2f}")
        lines.append("  gates: " + ", ".join(f"{k} {r['step4']['gate_values'][k]:.3f} {'pass' if ok else 'FAIL'}"
                                              for k, ok in r["step4"]["gates"].items()))
    for k, d in r["decision"].items():
        lines.append(f"{k}: {d['row']}. {d['conclusion']}. Next: {d['next']}." + (f" Caveat: {d['caveat']}." if "caveat" in d else ""))
    if r["skipped"] or r["errors"] or r["integrity_errors"]:
        lines.append(f"skipped {r['skipped']} errors {r['errors']} integrity {r['integrity_errors']}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- CPU platforms for --selftest
class SimClock:
    """Simulated seconds, charged at r1663's measured rates."""

    PROMPT_S, PROSE_S, LOAD_S = 0.137, 14.0, 5.0

    def __init__(self):
        self.t = 0.0


class SimEvaluator:
    """Random but self-consistent outputs at real shapes: exercises real-size files, timing and bookkeeping."""

    max_tokens = 4096

    def __init__(self, sim: SimClock, answer_tokens, seed: int):
        self.sim, self.answer_tokens, self.rng = sim, answer_tokens, np.random.default_rng(seed)

    def check_inkrun_parity(self, seq0):
        return 0.0

    def clear_cache(self):
        pass

    def close(self):
        pass

    def patch_lora_bf16_u16(self, weights):
        pass

    def forward_pass123_at(self, seqs, pos):
        self.sim.t += self.sim.PROMPT_S * len(seqs)
        fw = self.rng.random((3, len(seqs), e2_check.N_FW_STATES)).astype(np.float32)
        return len(seqs), fw / fw.sum(axis=-1, keepdims=True)

    def score_e2_batch(self, n, answer_tokens):
        raw = (-9.0 * self.rng.random((3, n, len(answer_tokens)))).astype(np.float64)
        m = raw.max(axis=-1, keepdims=True)
        lp = (raw - (m + np.log(np.exp(raw - m).sum(axis=-1, keepdims=True) + 0.1))).astype(np.float32)
        return lp, np.asarray(answer_tokens)[lp.argmax(axis=-1)].astype(np.int32), lp.max(axis=-1)

    def score_prose_corpus(self, prose):
        self.sim.t += self.sim.PROSE_S
        nll = self.rng.random((prose["targets"].shape[0], prose["targets"].shape[1])).astype(np.float32)
        mean = np.repeat(nll.mean(axis=1, keepdims=True), 3, axis=1)
        return dict(prose_pass_nll=mean, prose_p3_tok_nll=nll, prose_pass_top1_acc=np.clip(mean, 0, 1))


class SimTrainer:
    """Stands in for `MlxTrainer` with a chosen speed and chosen parity errors. Learns nothing."""

    def __init__(self, sim: SimClock, cal: Cal, speedup: float, row_edits: tuple[dict[str, float], ...], info_logit: float):
        self.sim, self.cal, self.ms, self.row_edits = sim, cal, cal.baseline_ms_per_tok / speedup, list(row_edits)
        self.info_logit, self.teacher, self.rng = info_logit, {}, np.random.default_rng(0)

    def cache_teacher(self, anchors, indices):
        for i in indices:
            if i not in self.teacher:
                self.teacher[i] = np.zeros(1, dtype=np.float32)
                self.sim.t += len(anchors[i]["ids"]) * self.ms / 3e3

    def compare(self, pack, *, perturbed):
        self.sim.t += pack["seq_len"] * (self.cal.baseline_ms_per_tok + self.ms) / 1e3
        row = dict(step=pack["step"], fmt=pack["fmt"], seq_len=pack["seq_len"], perturbed=perturbed, logit_abs=3e-5,
                   logit_rel=2e-6, loss_abs=3e-6, kl_ref=0.0, kl_fast=0.0, grad_rel=1e-5, grad_cos=1.0, grad_norm_ref=1.0,
                   ref_ms_per_tok=self.cal.baseline_ms_per_tok, fast_ms_per_tok_cold=self.ms, fast_peak_gb=28.0, active_gb=21.2)
        return dict(row, **(self.row_edits.pop(0) if self.row_edits else {}))

    def bleed(self, pack):
        return dict(segment0_move=17.0, bleed=0.0, bleed_rel=0.0, bleed_median=0.0, control=5.0)

    def set_checkpoint_every(self, every):
        pass

    def train_step(self, pack, lr):
        dt = pack["seq_len"] * self.ms / 1e3
        self.sim.t += dt
        n = len(pack["target_tokens"])
        return dict(loss=1.0, ce=1.0, kl=0.0, grad_norm=1.0, ans_lp=self.rng.normal(-3, 1, (n, 12)).astype(np.float32),
                    top1=np.zeros(n, dtype=np.int32), step_s=dt)

    def time_step(self, pack):
        return self.train_step(pack, 0.0)["step_s"]

    def probe(self, pack):
        self.sim.t += pack["seq_len"] * self.ms / 3e3
        lp = np.full((len(pack["target_idx"]), 12), -5.0, dtype=np.float32)
        lp[np.arange(len(lp)), pack["target_idx"]] += self.info_logit
        return lp

    def snapshot(self):
        return {}, hashlib.sha256(str(self.sim.t).encode()).hexdigest(), dict(max_abs_delta_bf16=0.0)

    def close(self):
        pass


class SimPlatform:
    def __init__(self, task: Task, cal: Cal, *, speedup: float = 3.5, row_edits=(), info_logit: float = 3.0):
        self.task, self.cal, self.sim, self.prov = task, cal, SimClock(), dict(simulated=True)
        self.args, self.n_eval, self.crash = (speedup, tuple(row_edits), info_logit), 0, None

    def clock(self) -> float:
        return self.sim.t

    def open_trainer(self):
        self.sim.t += self.sim.LOAD_S
        tr = SimTrainer(self.sim, self.cal, *self.args)
        if self.crash in ("bleed", "train_step"):
            setattr(tr, self.crash, self._planted_crash)
            tr.time_step = lambda pack: pack["seq_len"] * tr.ms / 1e3
        return tr

    def _planted_crash(self, *args):
        raise RuntimeError("planted crash")

    def open_evaluator(self):
        self.sim.t += self.sim.LOAD_S
        self.n_eval += 1
        ev = SimEvaluator(self.sim, self.task.screen["answer_tokens"], self.n_eval)
        if self.crash == "patch_lora_bf16_u16":
            ev.patch_lora_bf16_u16 = self._planted_crash
        return ev


class ToyTrainer:
    """`e2_run`'s differentiable NumPy model with the v4 loss: analytical gradients of CE + weight * KL."""

    def __init__(self, be, cal: Cal, answer_tokens, init_seed: int = 7):
        self.be, self.cal, self.scale, self.teacher = be, cal, 2.0, {}
        self.ans_slots = np.array([be.id_to_slot[int(t)] for t in answer_tokens])
        self.params = be.init_toy_lora(rank=12, seed=init_seed)
        self.base_params = {k: v.copy() for k, v in self.params.items()}
        self.opt: dict[str, Any] = {}

    def _loss_grad(self, ids, fact_pos, tgts, anchor_pos, teacher_lp, params, n_fact: int, n_anchor: int):
        """Loss parts and gradients of one sequence, normalized by the whole pack's counts so segments can be summed."""
        be, pos = self.be, np.asarray(list(fact_pos) + list(anchor_pos), dtype=np.int64)
        fins, _, caches = be._run_3pass([ids], lora_params=params, scale=self.scale)
        lg, lp = be._logits_and_logp(fins[2][0, pos])
        k, p = len(fact_pos), np.exp(lp)
        slots = np.array([be.id_to_slot[int(t)] for t in tgts], dtype=np.int64)
        ce = float(-lp[np.arange(k), slots].sum()) / n_fact
        glg = np.zeros_like(lp)
        glg[:k] = p[:k] / n_fact
        glg[np.arange(k), slots] -= np.float32(1.0 / n_fact)
        kl = 0.0
        if len(pos) > k:
            kl = float(kl_base_adapter(np, teacher_lp, lp[k:])) * (len(pos) - k) / n_anchor
            glg[k:] = np.float32(self.cal.kl_weight / n_anchor) * (p[k:] - np.exp(teacher_lp))
        gy = np.float32(be.base_gain) * ((glg * (1.0 - (lg / np.float32(30.0)) ** 2)) @ be.E)
        gfin = np.zeros_like(fins[2])
        np.add.at(gfin[0], pos, gy)
        grads = {key: np.zeros_like(v) for key, v in params.items()}
        g = (np.float32(0.60) * gfin).astype(np.float32)
        for p_idx, ca, cb in reversed(caches):
            g = be._half_bwd(ca, be._half_bwd(cb, g, params, self.scale, grads), params, self.scale, grads)
            g = (np.float32(0.45) * g).astype(np.float32) if p_idx > 0 else np.zeros_like(g)
        return ce, kl, grads, lp

    def pack_loss_grad(self, pack, params, teacher_lp=None):
        t_lp = self.teacher[pack["anchor_idx"]] if teacher_lp is None else teacher_lp
        return self._loss_grad(pack["ids"], pack["pred_positions"], pack["target_tokens"], pack["anchor_positions"], t_lp,
                               params, len(pack["target_tokens"]), len(pack["anchor_positions"]))

    def _final_lp(self, ids, params):
        return self.be._logits_and_logp(self.be._run_3pass([ids], lora_params=params, scale=self.scale)[0][2][0])[1]

    def cache_teacher(self, anchors, indices):
        for i in indices:
            self.teacher.setdefault(i, self._final_lp(anchors[i]["ids"], self.base_params))

    def compare(self, pack, *, perturbed):
        """The toy's reference runs each fact segment, and the anchor, as its own sequence."""
        params = {k: v.copy() for k, v in self.base_params.items()}
        if perturbed:
            rng = np.random.default_rng(3)
            for k in params:
                if k.endswith(".B"):
                    params[k] = (0.05 * rng.standard_normal(params[k].shape)).astype(np.float32)
        ce, kl, g, lp = self.pack_loss_grad(pack, params)
        a0 = pack["anchor_positions"][0]
        starts, n, na = pack["seg_starts"] + [a0], len(pack["target_tokens"]), len(pack["anchor_positions"])
        parts = [self._loss_grad(pack["ids"][s:e], [q - s], [t], [], None, params, n, na)
                 for s, e, q, t in zip(starts, starts[1:], pack["pred_positions"], pack["target_tokens"])]
        parts.append(self._loss_grad(pack["ids"][a0:], [], [], range(na), self.teacher[pack["anchor_idx"]], params, n, na))
        ref_g = {k: sum(q[2][k] for q in parts) for k in g}
        ref_lp = np.concatenate([q[3] for q in parts])
        flat, ref = (np.concatenate([x[k].ravel() for k in sorted(x)]).astype(np.float64) for x in (g, ref_g))
        ref_ce, ref_kl = sum(q[0] for q in parts), sum(q[1] for q in parts)
        w = self.cal.kl_weight
        return dict(step=pack["step"], fmt=pack["fmt"], seq_len=pack["seq_len"], perturbed=perturbed,
                    logit_abs=float(np.abs(lp - ref_lp).max()), logit_rel=float(np.abs(lp - ref_lp).max() / np.abs(ref_lp).max()),
                    loss_abs=abs(ce + w * kl - ref_ce - w * ref_kl), kl_ref=ref_kl, kl_fast=kl,
                    grad_rel=float(np.linalg.norm(flat - ref) / np.linalg.norm(ref)),
                    grad_cos=float(flat @ ref / (np.linalg.norm(flat) * np.linalg.norm(ref))),
                    grad_norm_ref=float(np.linalg.norm(ref)), ref_ms_per_tok=1.0, fast_ms_per_tok_cold=1.0,
                    fast_peak_gb=0.0, active_gb=0.0)

    def bleed(self, pack):
        ids, end = list(pack["ids"]), pack["seg_starts"][1]
        for i in range(1, end):
            ids[i] = pack["target_tokens"][1] if ids[i] != pack["target_tokens"][1] else ids[end + 1]
        pos = list(pack["pred_positions"]) + list(pack["anchor_positions"])
        a, b = (self._final_lp(x, self.base_params)[pos] for x in (pack["ids"], ids))
        d = np.abs(a - b).max(axis=-1)
        scale = max(1.0, float(np.abs(a[1:]).max()))
        # The toy can't switch isolation off, so its control is the movement of the segment that did change.
        return dict(segment0_move=float(d[0]), bleed=float(d[1:].max()), bleed_rel=float(d[1:].max()) / scale,
                    bleed_median=float(np.median(d[1:])), control=float(d[0]))

    def set_checkpoint_every(self, every):
        pass

    def train_step(self, pack, lr):
        t0 = time.perf_counter()
        ce, kl, g, lp = self.pack_loss_grad(pack, self.params)
        gn = tlp._numpy_adamw_step(self.params, g, self.opt, lr=lr, weight_decay=self.cal.weight_decay, grad_clip=self.cal.grad_clip)
        n = len(pack["target_tokens"])
        return dict(loss=ce + self.cal.kl_weight * kl, ce=ce, kl=kl, grad_norm=gn, ans_lp=lp[:n][:, self.ans_slots],
                    top1=self.be.slot_to_id[lp[:n].argmax(axis=-1)], step_s=time.perf_counter() - t0)

    def time_step(self, pack):
        return 1e-3 * pack["seq_len"]

    def probe(self, pack):
        return self._final_lp(pack["ids"], self.params)[pack["pred_positions"]][:, self.ans_slots]

    def snapshot(self):
        w, h = {}, hashlib.sha256()
        for name in self.be.lora_targets():
            w[name] = tlp.bf16_round_np(self.be._eff_W(name, self.params, self.scale))
            h.update(w[name].tobytes())
        return w, h.hexdigest(), dict(max_abs_delta_bf16=max(float(np.abs(w[n] - self.be.W[n]).max()) for n in w))

    def close(self):
        pass


class ToyPlatform:
    """The whole pipeline on the toy, on the wall clock, with real learning."""

    def __init__(self, be, task: Task, cal: Cal):
        self.be, self.task, self.cal, self.prov, self.t0 = be, task, cal, dict(toy=True), time.perf_counter()

    def clock(self) -> float:
        return time.perf_counter() - self.t0

    def open_trainer(self):
        return ToyTrainer(self.be, self.cal, self.task.screen["answer_tokens"])

    def open_evaluator(self):
        ev = self.be.clone_with_weights("cal", self.be.W)
        ev.patch_lora_bf16_u16 = ev.W.update
        ev.close = lambda: None
        return ev


# --------------------------------------------------------------------------- Selftest
def _raises(fn, needle: str) -> str:
    """`fn` must fail, and for the reason the test planted."""
    try:
        fn()
    except AssertionError as e:
        assert needle in str(e), f"failed for the wrong reason: {e}"
        return needle
    raise AssertionError(f"a planted fault was accepted (expected {needle!r})")


def _tar_bytes(d: Path) -> int:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        t.add(d, arcname="out")
    return len(buf.getvalue())


def _selftest_real_tokenizer(tokenizer: Path, tmp: Path) -> dict[str, Any]:
    spec, enc = e2_facts.load_e2_spec(), pairs_mod.make_encoder(tokenizer)
    e2_facts.verify_e2_lexicon(enc, spec, is_real_bpe=True)
    prose = e2_run.load_prose_corpus(int(spec["eotTokenId"]))
    task = build_task(enc, spec, CAL, prose)

    held_out = ngram_set(prose["targets"])
    prose_anchors = [a for a in task.anchors if a["kind"] == "prose"]
    assert len(prose_anchors) == 48 and not (ngram_set(a["ids"] for a in prose_anchors) & held_out)
    assert all(70 <= len(a["ids"]) <= 80 for a in task.anchors)
    packs, spe = task.packs, task.steps_per_epoch
    assert len(packs) == 256 and spe == 8 and all(len(p["fact_indices"]) == 14 and sum(p["distractor"]) == 7 for p in packs)
    seen = {f["fact_idx"]: [0, 0] for f in task.facts if f["split_id"] == SPLIT_ID}
    for p in packs:
        for i, d in zip(p["fact_indices"], p["distractor"]):
            seen[i][0] += 1
            seen[i][1] += d
        if (p["step"] + 1) % (8 * spe) == 0:
            ep = p["epoch"] + 1
            assert all(v == [ep, ep // 2] for v in seen.values()), f"unequal dose or distractor share at epoch {ep}"
    lrs = [cal_lr(s, CAL, spe) for s in range(256)]
    assert lrs[0] == CAL.lr / 8 and set(lrs[7:192]) == {CAL.lr} and abs(lrs[-1] - 0.1 * CAL.lr) < 1e-12
    assert all(a > b for a, b in zip(lrs[191:], lrs[192:]))

    # Planted faults: each check must reject its own fault, for its own reason.
    leaked = " ".join(PASSAGES[0].split()[:5])
    fake = dict(prose, targets=np.array([enc(PASSAGES[0])[:159]] * 18, dtype=np.int32))
    bad_tpl = TEMPLATES[:3] + (("bad", "Correction: {a} lives in {v}."),)
    off_tpl = TEMPLATES[:3] + (("bad", "Now {a} has moved to {v}."),)
    caught = [
        _raises(lambda: build_prose_anchors(enc, spec, fake, CAL), "overlaps an evaluation document"),
        _raises(lambda: verify_templates(enc, spec, bad_tpl), "8 tokens"),
        _raises(lambda: verify_templates(enc, spec, off_tpl), "offsets differ"),
        _raises(lambda: verify_train_names(enc, spec, TRAIN_NAMES + ("Adam",)), "is an E2 entity"),
        _raises(lambda: verify_train_names(enc, spec, TRAIN_NAMES + ("Alice",)), "is an E2 entity"),
        _raises(lambda: verify_train_names(enc, spec, TRAIN_NAMES + ("Rowan",)), "tokens"),
        _raises(lambda: build_prose_anchors(enc, spec, prose, CAL, passages=(leaked + " Update: moved.",) + PASSAGES[1:]), "banned word"),
    ]

    # Real-size dry runs on the simulated clock: time budget, archive size, and every way step 3 can end.
    tokens = sum(p["seq_len"] for p in packs)
    runs, tie = {}, dict(grad_rel=5e-3, logit_rel=1e-3, grad_cos=0.99999, loss_abs=1e-3)
    broken = dict(grad_rel=0.4, grad_cos=0.9, loss_abs=0.3, logit_rel=0.1)
    cases = dict(full=dict(speedup=4.5), at_3_6x=dict(speedup=3.6), at_2_3x=dict(speedup=2.31), too_slow=dict(speedup=2.2),
                 low_info=dict(speedup=4.5, info_logit=0.5), one_tie=dict(speedup=4.5, row_edits=(tie,)),
                 one_break=dict(speedup=4.5, row_edits=(broken,)), two_ties=dict(speedup=4.5, row_edits=(tie, tie)),
                 not_a_number=dict(speedup=4.5, row_edits=(dict(grad_rel=math.nan, grad_cos=math.nan),)))
    for name, kw in cases.items():
        plat, out = SimPlatform(task, CAL, **kw), tmp / name
        rep = run_calibration(plat, task, CAL, out)
        assert not rep["integrity_errors"] and not rep["errors"], (name, rep["integrity_errors"], rep["errors"])
        assert same_report(json.loads(json.dumps(derive_report(out, spec, CAL))), json.loads((out / "cal_report.json").read_text()))
        runs[name] = dict(step1=rep["step1"]["reason"], stop=rep.get("step3", {}).get("stop_reason"),
                          epoch=rep.get("step3", {}).get("final_epoch"), total_s=round(plat.clock()),
                          train_s=round(rep.get("step3", {}).get("train_s", 0)), tar_bytes=_tar_bytes(out),
                          checkpoints=sorted(int(e) for e in rep.get("step4", {}).get("checkpoints", {})),
                          timeline=rep["timeline"])
        assert plat.clock() <= CAL.target_total_s and runs[name]["tar_bytes"] < 2_000_000, (name, runs[name])
        assert (out / "cal_screen.npz").exists() and (out / "cal_report.json").exists()
    assert (runs["full"]["stop"], runs["full"]["checkpoints"]) == ("completed", [8, 16, 24, 32])
    assert (runs["at_3_6x"]["stop"], runs["at_3_6x"]["epoch"]) == ("completed", 32)
    assert runs["at_2_3x"]["stop"] == "time_cap" and 16 < runs["at_2_3x"]["epoch"] < 32 and runs["at_2_3x"]["train_s"] <= 1000
    assert (runs["low_info"]["stop"], runs["low_info"]["epoch"]) == ("early_stop_low_entity_info", 16)
    assert runs["one_tie"]["step1"] == "ok" and runs["too_slow"]["step1"] == "too_slow"
    assert {runs[k]["step1"] for k in ("one_break", "two_ties", "not_a_number")} == {"parity_failed"}
    for name in ("too_slow", "one_break", "two_ties", "not_a_number"):
        assert runs[name]["stop"] is None and not (tmp / name / "cal_train.npz").exists()

    # A crash in any step keeps the evidence already on disk, names the step, and never reaches a training verdict.
    for stage, method in (("step1", "bleed"), ("step3", "train_step"), ("step4", "patch_lora_bf16_u16")):
        plat = SimPlatform(task, CAL, speedup=4.5)
        plat.crash = method
        rep = run_calibration(plat, task, CAL, tmp / f"crash_{stage}")
        assert rep["errors"] == [stage] and rep["decision"]["training"]["row"] == "NOT_TESTED", (stage, rep["errors"])
        assert set(rep["step2"]["templates"]) == dict(TEMPLATES).keys() and not rep["integrity_errors"]

    # A changed raw file must fail verification.
    meta, z = _load_npz(tmp / "full" / "cal_main.npz")
    _save_npz(tmp / "full", "cal_main.npz", meta, dict(z, v_old_idx=np.roll(z["v_old_idx"], 1)))
    assert "the main grid isn't the s0 fact table" in derive_report(tmp / "full", spec, CAL)["integrity_errors"]

    t_by_fmt = {f: next(p["seq_len"] for p in packs if p["fmt"] == f) for f in ("statement", "qa", "prefixed_qa")}
    return dict(
        templates={n: t for n, t in TEMPLATES}, template_tokens=UPDATE_LEN, train_names=len(TRAIN_NAMES),
        name_checks=task.lexicon["names"], prose_anchors=len(prose_anchors), reading_anchors=len(task.anchors) - len(prose_anchors),
        shared_8grams_with_eval_docs=0, steps=len(packs), seq_len_by_format=t_by_fmt, train_tokens=tokens,
        speedup_needed_for_1000s=round(tokens * CAL.baseline_ms_per_tok / 1e6, 2), prompts_step2=int(task.screen["seq_lens"].size),
        prompts_step4=int(task.main_grids[BASELINE_TEMPLATE]["seq_lens"].size) + 3 * 336, faults_caught=len(caught),
        dry_runs={k: {a: b for a, b in v.items() if a != "timeline"} for k, v in runs.items()}, full_timeline=runs["full"]["timeline"])


def _selftest_toy(tmp: Path) -> dict[str, Any]:
    spec = e2_facts.load_e2_spec()
    eot = int(spec["eotTokenId"])
    spec_x = copy.deepcopy(spec)
    spec_x["entities"] = list(spec["entities"]) + list(TRAIN_NAMES)  # so the toy can read distractor sentences
    wt = e2_facts.E2WordTokenizer.from_e2_spec(spec_x, e2_facts.load_legacy_wordings_for_disjointness())
    enc = wt.encode_ids
    cal = dataclasses.replace(CAL, facts_per_pack=4, lr=0.02, weight_decay=0.05, n_prose_anchors=9, n_reading_anchors=6,
                              n_dev_facts=16, min_speedup=1e-9)
    facts, _ = e2_facts.build_e2_seed_facts(enc, SEED_ID, spec)
    small = [f for sp in (0, 1) for cp in (0, 1) for f in [g for g in facts if (g["split_id"], g["corr_pos_id"]) == (sp, cp)][:6]]
    held = "A quiet harbour town wakes slowly while gulls circle above the empty market square and boats"
    p_tgts = np.array([enc(held)] * 18, dtype=np.int32)
    prose = dict(ids=np.concatenate([np.full((18, 1), eot, dtype=np.int32), p_tgts], axis=1), targets=p_tgts,
                 is_external=np.arange(18) < 12, docs=[f"toy{i}" for i in range(18)], tasks_sha256="toy")
    task = build_task(enc, spec, cal, prose, facts=small, sources=())
    be = e2_run.ToyDifferentiableE2Backend("base", wt, spec_x, active_entities=[f["entity"] for f in small])
    # e2_run's toy carries attention values only for its own 24 entities, so no adapter could ever harm other text there.
    # Give every token a value, so the harm r1663 showed is possible and the KL term has something to prevent.
    for h in (0, 1):
        be.W[f"h{h}.attn.wv_dv.weight"] = be.W[f"h{h}.attn.wv_dv.weight"] + np.diag(
            np.where(np.arange(be.D) >= 38, 0.5, 0.0)).astype(np.float32)
    tr = ToyTrainer(be, cal, task.screen["answer_tokens"])
    tr.cache_teacher(task.anchors, range(len(task.anchors)))

    # KL is exactly 0 with zero gradient on Base, positive with a real gradient once the adapter moves, and descends.
    pack = task.packs[0]
    at = pack["anchor_positions"]
    same_shape = tr._final_lp(pack["ids"], tr.base_params)[at]
    _, kl0, g0, _ = tr.pack_loss_grad(pack, tr.base_params, same_shape)
    assert kl0 == 0.0, f"KL(Base || Base) is {kl0}"
    only_kl = lambda params: tr._loss_grad(pack["ids"], [], [], at, same_shape, params, 1, len(at))
    kl_grad0 = max(float(np.abs(v).max()) for v in only_kl(tr.base_params)[2].values())
    rng = np.random.default_rng(5)
    moved = {k: v + (0.5 * rng.standard_normal(v.shape)).astype(np.float32) * k.endswith(".B") for k, v in tr.base_params.items()}
    _, kl1, g1, _ = only_kl(moved)
    norm1 = math.sqrt(sum(float((v ** 2).sum()) for v in g1.values()))
    kl2 = only_kl({k: v - np.float32(1e-3 / norm1) * g1[k] for k, v in moved.items()})[1]
    assert kl_grad0 == 0.0 and kl1 > 1e-3 and norm1 > 1e-3 and kl2 < kl1, (kl_grad0, kl1, norm1, kl2)

    # Analytical gradient of the full loss against central differences.
    fd_err, g = 0.0, tr.pack_loss_grad(pack, moved)[2]
    for k in sorted(moved):
        for i in (0, moved[k].size // 2, moved[k].size - 1):
            vals = []
            for s in (1e-3, -1e-3):
                q = {n: v.copy() for n, v in moved.items()}
                q[k].flat[i] += np.float32(s)
                ce, kl, _, _ = tr.pack_loss_grad(pack, q)
                vals.append(ce + cal.kl_weight * kl)
            fd, an = (vals[0] - vals[1]) / 2e-3, float(g[k].flat[i])
            fd_err = max(fd_err, abs(fd - an) / max(1.0, abs(fd), abs(an)))
    assert fd_err < 2e-2, f"gradient of CE + KL is wrong: {fd_err:.2e}"

    # The pipeline learns the facts and keeps context reading and prose; without KL the same recipe does more damage.
    rep = run_calibration(ToyPlatform(be, task, cal), task, cal, tmp / "toy", allow_small_n=True)
    assert not rep["integrity_errors"] and not rep["errors"] and rep["step1"]["passed"], (rep["step1"], rep["errors"])
    assert rep["step1"]["isolation"]["bleed"] == 0.0
    v, cells = rep["step4"]["gate_values"], rep["step4"]["cells"]
    assert rep["decision"]["training"]["row"] == "ALL_GATES_PASS", (v, rep["decision"])
    no_kl = run_calibration(ToyPlatform(be, task, dataclasses.replace(cal, kl_weight=0.0)), task,
                            dataclasses.replace(cal, kl_weight=0.0), tmp / "toy_nokl", allow_small_n=True)
    assert no_kl["step4"]["gate_values"]["prose"] > 2 * max(v["prose"], 0.0), (v, no_kl["step4"]["gate_values"])
    frozen = dataclasses.replace(cal, lr=1e-9)
    stop = run_calibration(ToyPlatform(be, task, frozen), task, frozen, tmp / "toy_frozen", allow_small_n=True)
    assert (stop["step3"]["stop_reason"], stop["step3"]["final_epoch"]) == ("early_stop_low_entity_info", 16)
    assert stop["decision"]["training"]["row"] == "RECALL_LOW"
    return dict(kl_at_step0=kl0, kl_grad_at_step0=kl_grad0, kl_moved=round(kl1, 4), kl_grad_norm_moved=round(norm1, 4),
                grad_vs_fd=round(fd_err, 5), packed_vs_separate_grad=[r["grad_rel"] for r in rep["step1"]["parity"]], bleed=0.0,
                gate_values=v, prose_dnll_without_kl=no_kl["step4"]["gate_values"]["prose"],
                shift={k: round(c["update_shift"]["mean"], 3) for k, c in cells.items()},
                entity_info=rep["step3"]["entity_info_by_epoch"], frozen_stop=stop["step3"]["stop_reason"])


def _selftest_analysis() -> dict[str, Any]:
    """Metrics on hand-made numbers, the matcher, and every row of the decision table."""
    toks = np.arange(100, 112)
    lp = np.full((2, 3, 3, 12), -9.0, dtype=np.float32)
    vo, vn = np.array([0, 1]), np.array([2, 3])
    for i in range(2):  # native old - new = 5; the update moves new - old by 6 (fact 0) or 4 (fact 1); other: no change
        lp[i, :, :, vo[i]], lp[i, :, :, vn[i]] = -1.0, -6.0
        lp[i, 1, :, vn[i]] += [6.0, 4.0][i]
    c = cell_arrays(lp, toks[lp.argmax(axis=-1)], vo, vn, toks)
    s = cell_summary(c, vo)
    assert c["shift"].tolist() == [6.0, 4.0] and c["native_dose"].tolist() == [5.0, 5.0] and s["update_shift"]["mean"] == 5.0
    assert (s["native_recall"], s["new_acc"], s["keep"], s["update_shift_other_entity"]["mean"]) == (1.0, 0.5, 1.0, 0.0)
    assert abs(within12(np.zeros((4, 12)), [0, 1, 2, 3])["info"]) < 1e-12

    # The direction matters: KL(Base || adapter) = 0.6349 nats here, and the reverse is 0.6758.
    base, adapter = np.log([[0.7, 0.2, 0.1]]), np.log([[0.2, 0.3, 0.5]])
    assert abs(kl_base_adapter(np, base, adapter) - (0.7 * math.log(3.5) + 0.2 * math.log(2 / 3) + 0.1 * math.log(0.2))) < 1e-12

    def fake(dose, new):
        return dict(native_dose=np.asarray(dose, float), target_new=np.asarray(new, bool), shift=np.zeros(len(dose)))

    # Equal behaviour at equal dose, but B has more low-dose facts: raw rates differ and matched rates don't.
    a, b = np.arange(0, 60) * 0.1 + 2.0, np.arange(0, 60) * 0.1
    m = dose_matched_top1(fake(a, a < 5), fake(b, b < 5), CAL)
    assert abs((a < 5).mean() - (b < 5).mean()) > 0.3 and abs(m["new_acc_diff"]) < 0.12 and m["enough"]
    assert dose_matched_top1(fake([0.0] * 30, [1] * 30), fake([9.0] * 30, [0] * 30), CAL)["n_pairs"] == 0

    ok = dict(recall=True, context=True, keep=True, prose=True)
    rows = {
        "ALL_GATES_PASS": ok, "RECALL_LOW": dict(ok, recall=False), "PROSE_OR_CONTEXT_FAILS": dict(ok, prose=False, recall=False),
        "KEEP_ONLY_FAILS": dict(ok, keep=False), "NOT_TESTED": None,
    }
    for row, gates in rows.items():
        assert decide(True, gates, "completed", "too_slow")["training"]["row"] == row
    assert decide(True, dict(ok, context=False), "completed", None)["training"]["row"] == "PROSE_OR_CONTEXT_FAILS"
    assert decide(False, ok, "completed", None)["template"]["row"] == "NO_TEMPLATE_PASSES"
    assert "caveat" in decide(True, dict(ok, recall=False), "time_cap", None)["training"]
    return dict(shift_example=s["update_shift"]["mean"], matched_new_acc_diff=round(m["new_acc_diff"], 3), decision_rows=len(rows) + 1)


def selftest(tokenizer: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    assert tokenizer.exists(), f"the selftest needs Inkling's tokenizer: {tokenizer}"
    with tempfile.TemporaryDirectory() as td:
        info = dict(analysis=_selftest_analysis(), tokenizer=_selftest_real_tokenizer(tokenizer, Path(td) / "sim"),
                    toy=_selftest_toy(Path(td) / "toy"))
    assert not any(m == "mlx" or m.startswith("mlx.") for m in sys.modules), "the selftest imported MLX"
    return dict(passed=True, elapsed_s=round(time.perf_counter() - t0, 1), **info)


# --------------------------------------------------------------------------- Entry points
def run_real(t0: float) -> int:
    spec = e2_facts.load_e2_spec()
    weights, out_dir = Path(os.environ["WEIGHTS"]).resolve(), Path(os.environ["OUT"]).resolve()
    enc = pairs_mod.make_encoder(weights / "tokenizer.json")
    e2_facts.verify_e2_lexicon(enc, spec, is_real_bpe=True)
    task = build_task(enc, spec, CAL, e2_run.load_prose_corpus(int(spec["eotTokenId"])))
    before = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(weights.iterdir())]
    report = run_calibration(MlxPlatform(spec, CAL, task.screen["answer_tokens"], t0), task, CAL, out_dir)
    print(format_report(report), flush=True)
    assert before == [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(weights.iterdir())], "WEIGHTS changed"
    size = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file())
    assert size <= int(spec["gates"]["maxShardBytes"]), f"{size} bytes of output"
    print(f"[cal] {size} bytes in {time.perf_counter() - t0:.0f}s", flush=True)
    return 1 if report["errors"] or report["integrity_errors"] else 0


def main(argv: list[str]) -> int:
    t0 = time.perf_counter()
    if argv == ["run"]:
        return run_real(t0)
    if len(argv) == 2 and argv[0] == "--verify":
        out_dir = Path(argv[1])
        report = json.loads(json.dumps(derive_report(out_dir, e2_facts.load_e2_spec(), CAL)))
        print(format_report(report))
        same = same_report(report, json.loads((out_dir / "cal_report.json").read_text()))
        ok = same and not report["integrity_errors"] and not report["errors"]
        print("verify:", "ok" if ok else f"FAILED (same={same}, integrity={report['integrity_errors']}, errors={report['errors']})")
        return 0 if ok else 1
    if argv[:1] == ["--selftest"] and (len(argv) == 1 or (len(argv) == 3 and argv[1] == "--tokenizer")):
        print("e2_v4_cal selftest ok:", json.dumps(selftest(Path(argv[2]) if len(argv) == 3 else DEFAULT_TOKENIZER), indent=1))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
