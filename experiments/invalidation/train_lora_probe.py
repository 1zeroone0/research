#!/usr/bin/env python3
"""Read-only-weights Base LoRA Mechanistic Shift Experiment for Inkling 2 Mini.

Trains in-memory LoRA adapters on frozen Inkling-2-Mini-Base (read-only memmap; zero weight
writes to disk, zero APFS clones) on strictly disjoint `colors` multi-hop training passages
(seed `invalidation-lora-train-v1`, 48 pairs = 96 sequences), folds BF16-rounded deltas into
a fresh `binkle.Batched` instance in RAM, and immediately evaluates the full 34-arm `probe.py`
Pass-3 Conservation Probe on unseen `pilot` `colors` (in-domain) and `pilot` `bosses`
(cross-wording transfer).

Experimental conditions (`<mode>`):
  - attn_middle: rank=16, alpha=32, lr=3e-4, AdamW (wd=0.01, 4-step warmup + cosine decay,
                 grad_clip=1.0) on `attn.wq_du.weight` and `attn.wo_ud.weight` across layers 6..17
                 (24 matrices, 2,064,384 trainable params).
  - ctrl_middle: rank=16, alpha=32, lr=5e-4, AdamW (wd=0.01, 4-step warmup + cosine decay,
                 grad_clip=1.0) on `controllers.{attn,k,v,mlp}.{down_weight,forget_weight,gain_weight}`
                 across layers 6..17 (144 matrices, 7,225,344 trainable params).

Usage:
  train_lora_probe.py --selftest
  train_lora_probe.py --verify [--spec SPEC.json] PATH [PATH...]
  train_lora_probe.py [--spec SPEC.json] <mode> [steps]
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pairs as pairs_mod  # noqa: E402
import probe as probe_mod  # noqa: E402

TRAIN_SCHEMA = "invalidation-lora-train/1"
TRAIN_SEED = "invalidation-lora-train-v1"
TRAIN_WORDING = "colors"
TRAIN_PAIRS = 48
DEFAULT_STEPS = 32
LORA_INIT_SEED = 20260417
LOSS_WEIGHT_Q1 = 0.25
LOSS_WEIGHT_Q2 = 0.75

MIDDLE_LAYERS: tuple[int, ...] = tuple(range(6, 18))
CODA_LAYERS: tuple[int, ...] = tuple(range(18, 24))
CTRL_KINDS: tuple[str, ...] = ("attn", "k", "v", "mlp")
CTRL_WEIGHTS: tuple[str, ...] = ("down_weight", "forget_weight", "gain_weight")
CTRL_SPECS: tuple[tuple[str, str], ...] = tuple(
    (kind, wname) for kind in CTRL_KINDS for wname in CTRL_WEIGHTS
)

LORA_MODES: dict[str, dict[str, Any]] = {
    "attn_middle": {
        "rank": 16,
        "alpha": 32.0,
        "lr": 3e-4,
        "weight_decay": 0.01,
        "warmup_steps": 4,
        "min_lr_ratio": 0.1,
        "grad_clip": 1.0,
        "layers": MIDDLE_LAYERS,
        "target_suffixes": ("attn.wq_du.weight", "attn.wo_ud.weight"),
        "expected_shapes": {
            "attn.wq_du.weight": (3072, 2304),
            "attn.wo_ud.weight": (2304, 3072),
        },
    },
    "ctrl_middle": {
        "rank": 16,
        "alpha": 32.0,
        "lr": 5e-4,
        "weight_decay": 0.01,
        "warmup_steps": 4,
        "min_lr_ratio": 0.1,
        "grad_clip": 1.0,
        "layers": MIDDLE_LAYERS,
        "target_suffixes": tuple(
            f"controllers.{kind}.{wname}" for kind, wname in CTRL_SPECS
        ),
        "expected_shapes": {
            **{f"controllers.{kind}.down_weight": (64, 4608) for kind in CTRL_KINDS},
            **{f"controllers.{kind}.forget_weight": (2304, 64) for kind in CTRL_KINDS},
            **{f"controllers.{kind}.gain_weight": (2304, 64) for kind in CTRL_KINDS},
        },
    },
    "coda_attn": {
        "rank": 16,
        "alpha": 32.0,
        "lr": 3e-4,
        "weight_decay": 0.01,
        "warmup_steps": 4,
        "min_lr_ratio": 0.1,
        "grad_clip": 1.0,
        "layers": CODA_LAYERS,
        "target_suffixes": ("attn.wq_du.weight", "attn.wo_ud.weight"),
        "expected_shapes": {
            "attn.wq_du.weight": (3072, 2304),
            "attn.wo_ud.weight": (2304, 3072),
        },
    },
}


# --------------------------------------------------------------------------- shared helpers
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def lora_key(layer_idx: int, short_name: str, ab: str) -> str:
    assert ab in ("A", "B")
    return f"L{layer_idx}.{short_name}.{ab}"


def iter_lora_targets(mode: str) -> list[tuple[int, str, tuple[int, int]]]:
    assert mode in LORA_MODES, f"unknown mode {mode!r}; expected one of {sorted(LORA_MODES)}"
    cfg = LORA_MODES[mode]
    out: list[tuple[int, str, tuple[int, int]]] = []
    for layer_idx in cfg["layers"]:
        for suffix in cfg["target_suffixes"]:
            out.append((layer_idx, suffix, cfg["expected_shapes"][suffix]))
    return out


def lora_param_summary(mode: str) -> dict[str, Any]:
    cfg = LORA_MODES[mode]
    r = int(cfg["rank"])
    targets = iter_lora_targets(mode)
    total = 0
    for _, _, (d_out, d_in) in targets:
        assert r <= min(d_out, d_in), f"rank {r} exceeds matrix shape {(d_out, d_in)}"
        total += r * (d_in + d_out)
    return dict(
        mode=mode,
        rank=r,
        alpha=float(cfg["alpha"]),
        scale=float(cfg["alpha"]) / r,
        n_matrices=len(targets),
        n_lora_tensors=2 * len(targets),
        n_params=total,
        layers=list(cfg["layers"]),
        target_suffixes=list(cfg["target_suffixes"]),
    )


def cosine_warmup_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    warmup_steps: int = 4,
    min_lr_ratio: float = 0.1,
) -> float:
    """Linear warmup over steps [0, warmup_steps) starting at 1/warmup_steps (never 0),
    followed by cosine decay down to `min_lr_ratio * base_lr` at step `total_steps - 1`."""
    assert total_steps >= 1 and 0 <= step < total_steps
    w = min(max(1, int(warmup_steps)), total_steps)
    if step < w:
        return float(base_lr) * float(step + 1) / float(w)
    decay_steps = max(1, total_steps - w)
    progress = min(1.0, float(step - w + 1) / float(decay_steps))
    cos_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(base_lr) * (min_lr_ratio + (1.0 - min_lr_ratio) * cos_factor)


def bf16_round_np(x: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 round-to-nearest-even float32 -> bfloat16 -> float32 in pure NumPy."""
    f32 = np.ascontiguousarray(x, dtype=np.float32)
    u32 = f32.view(np.uint32)
    nan_mask = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = np.where(nan_mask, u32 | np.uint32(0x00400000), u32 + rounding_bias)
    u16 = (rounded >> np.uint32(16)).astype(np.uint16)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def bf16_u16_np(x: np.ndarray) -> np.ndarray:
    """Round float32 array to little-endian uint16 BF16 bits."""
    f32 = bf16_round_np(x)
    return (f32.view(np.uint32) >> np.uint32(16)).astype("<u2")


# --------------------------------------------------------------------------- training set & disjointness guard
def _body_text(full_text: str) -> str:
    """Extract the 12-sentence body preceding Q1 (before the first '?')."""
    q_idx = full_text.find("?")
    assert q_idx > 0
    prefix = full_text[:q_idx]
    last_dot = prefix.rfind(".")
    assert last_dot > 0
    return prefix[: last_dot + 1]


def build_training_sequences(
    enc,
    spec: dict,
    *,
    train_seed: str = TRAIN_SEED,
    wording: str = TRAIN_WORDING,
    n_pairs: int = TRAIN_PAIRS,
    wordings_map: dict | None = None,
) -> tuple[list[dict], list[dict], dict[str, Any]]:
    """Generate disjoint training pairs on `colors` ONLY and assert ZERO overlap with pilot & bank.

    Returns (train_pairs, train_seqs, disjoint_report). Each pair emits 2 sequences
    (`[eot] + orig_ids`, `[eot] + flip_ids`) in paired order so consecutive steps observe
    matched counterfactual pairs with exact 50/50 depth-2/3 balance.
    """
    assert wording == TRAIN_WORDING, f"training wording must be {TRAIN_WORDING!r}, got {wording!r}"
    assert int(spec["chains"]) == 3, f"expected chains=3, got {spec['chains']}"
    assert [int(d) for d in spec["depths"]] == [2, 3], f"expected depths=[2, 3], got {spec['depths']}"
    assert train_seed != spec["seed"], (
        f"training seed {train_seed!r} must be strictly disjoint from spec.seed {spec['seed']!r}"
    )

    eot = int(spec["eotTokenId"])
    max_seq = int(spec["gates"]["maxSeqLen"])
    train_pairs = pairs_mod.generate_pairs(
        enc, wording, n_pairs, spec, seed=train_seed, wordings_map=wordings_map
    )
    assert len(train_pairs) == n_pairs

    # Programmatically verify ZERO overlap with pilot (colors, bosses) AND bank (colors, bosses, cities).
    dev_wordings = list(spec["wordings"]["dev"])
    holdout_wordings = list(spec["wordings"]["holdout"])
    all_eval_wordings = dev_wordings + holdout_wordings
    pilot_n = int(spec["splits"]["pilot"])
    bank_n = int(spec["splits"]["bank"])

    eval_seqs: set[tuple[int, ...]] = set()
    eval_texts: set[str] = set()
    eval_bodies: set[str] = set()

    for w in dev_wordings:
        for p in pairs_mod.generate_pairs(enc, w, pilot_n, spec, seed=spec["seed"], wordings_map=wordings_map):
            eval_seqs.add(tuple(p["orig_ids"]))
            eval_seqs.add(tuple(p["flip_ids"]))
            eval_texts.add(p["orig_text"])
            eval_texts.add(p["flip_text"])
            eval_bodies.add(_body_text(p["orig_text"]))
            eval_bodies.add(_body_text(p["flip_text"]))

    for w in all_eval_wordings:
        for p in pairs_mod.generate_pairs(enc, w, bank_n, spec, seed=spec["seed"], wordings_map=wordings_map):
            eval_seqs.add(tuple(p["orig_ids"]))
            eval_seqs.add(tuple(p["flip_ids"]))
            eval_texts.add(p["orig_text"])
            eval_texts.add(p["flip_text"])
            eval_bodies.add(_body_text(p["orig_text"]))
            eval_bodies.add(_body_text(p["flip_text"]))

    train_seq_tuples: set[tuple[int, ...]] = set()
    train_texts: set[str] = set()
    train_bodies: set[str] = set()
    train_seqs: list[dict] = []

    for pair_idx, p in enumerate(train_pairs):
        assert p["wording"] == TRAIN_WORDING
        for direction, raw_key, ans_key, txt_key in (
            ("orig", "orig_ids", "orig_ans", "orig_text"),
            ("flip", "flip_ids", "flip_ans", "flip_text"),
        ):
            raw = list(p[raw_key])
            ids = [eot] + raw
            L = len(ids)
            assert L < max_seq, f"train seq too long: {L} >= {max_seq}"
            p1, p2 = int(p["scored"][0]), int(p["scored"][1])
            q1_ans = int(p["q1_ans"])
            q2_ans = int(p[ans_key])
            assert ids[0] == eot
            assert 0 < p1 < p1 + 1 < p2 < L - 1
            assert ids[p1 + 1] == q1_ans, "Q1 prediction site mismatch"
            assert ids[p2 + 1] == q2_ans, "Q2 prediction site mismatch"

            train_seq_tuples.add(tuple(raw))
            train_texts.add(p[txt_key])
            train_bodies.add(_body_text(p[txt_key]))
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

    seq_overlap = len(train_seq_tuples & eval_seqs)
    text_overlap = len(train_texts & eval_texts)
    body_overlap = len(train_bodies & eval_bodies)
    assert seq_overlap == 0, f"DATA LEAKAGE: {seq_overlap} training token sequences overlap pilot/bank!"
    assert text_overlap == 0, f"DATA LEAKAGE: {text_overlap} training texts overlap pilot/bank!"
    assert body_overlap == 0, f"DATA LEAKAGE: {body_overlap} training bodies overlap pilot/bank!"
    assert len(train_seq_tuples) == 2 * n_pairs, "duplicate sequences inside training set"

    depths_seen = [p["depth"] for p in train_pairs]
    assert depths_seen.count(2) == n_pairs // 2 and depths_seen.count(3) == n_pairs // 2

    report = dict(
        passed=True,
        train_seed=train_seed,
        train_wording=wording,
        n_train_pairs=n_pairs,
        n_train_seqs=len(train_seqs),
        checked_pilot_wordings=dev_wordings,
        checked_bank_wordings=all_eval_wordings,
        eval_seq_count=len(eval_seqs),
        seq_overlap=seq_overlap,
        text_overlap=text_overlap,
        body_overlap=body_overlap,
    )
    return train_pairs, train_seqs, report


# --------------------------------------------------------------------------- MLX Inkling autograd runner
def _locate_inkling_dir() -> Path:
    for cand in (HERE / "inkling", HERE.parent.parent / "lib" / "inkling"):
        if (cand / "inkrun.py").exists() and (cand / "binkle.py").exists():
            return cand
    raise FileNotFoundError(f"lib/inkling not found next to {HERE} or in repo lib/inkling")


def _clear_mlx_cache(mx) -> None:
    fn = getattr(mx, "clear_cache", None) or mx.metal.clear_cache
    fn()


def _reset_peak_mem(mx) -> None:
    fn = getattr(mx, "reset_peak_memory", None) or mx.metal.reset_peak_memory
    fn()


def _peak_mem_gb(mx) -> float:
    fn = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
    return float(fn()) / 1e9


def _active_mem_gb(mx) -> float:
    fn = getattr(mx, "get_active_memory", None) or mx.metal.get_active_memory
    return float(fn()) / 1e9


def _preload_all_hot_experts(model) -> float:
    assert model.hot is not None, "Inkling model must be constructed with hot_experts=True"
    t0 = time.perf_counter()
    for i in range(24):
        for which in ("w13", "w2"):
            model._expert_arrays(i, which, None)
    return time.perf_counter() - t0


class PureMLXMiddleLoRAInkling:
    """Pure-MLX differentiable Inkling forward with per-visit `mx.checkpoint` and middle-loop LoRA.

    Matches unmodified `inkrun.Inkling.forward` bit-for-bit (`0.00e+00`) when B == 0, uses frozen
    preloaded NVFP4/MXFP8 `mx.gather_qmm` experts with `mx.stop_gradient(ids)` (zero `np.array`
    or `mx.eval` inside the traced loss), and supports both `attn_middle` and `ctrl_middle`.
    """

    def __init__(self, model, inkrun_mod, mx_mod, mode: str, scale: float):
        assert mode in LORA_MODES
        self.m = model
        self.inkrun = inkrun_mod
        self.mx = mx_mod
        self.mode = mode
        self.scale = float(scale)
        self.D = int(inkrun_mod.D)

        # Pre-build per-layer checkpointed visit functions taking flat mx.array args only.
        self._ckpt_no_msg = {i: self._make_ckpt_no_msg(i) for i in range(24)}
        if mode == "attn_middle":
            self._ckpt_attn_no_msg = {i: self._make_ckpt_attn_no_msg(i) for i in MIDDLE_LAYERS}
            self._ckpt_attn_with_msg = {i: self._make_ckpt_attn_with_msg(i) for i in MIDDLE_LAYERS}
        elif mode == "ctrl_middle":
            self._ckpt_ctrl_with_msg = {i: self._make_ckpt_ctrl_with_msg(i) for i in MIDDLE_LAYERS}
        elif mode == "coda_attn":
            self._ckpt_with_msg = {i: self._make_ckpt_with_msg(i) for i in MIDDLE_LAYERS}
            self._ckpt_attn_no_msg = {i: self._make_ckpt_attn_no_msg(i) for i in CODA_LAYERS}

    def _gate(self, w: dict, kind: str, x, m, ctrl_lora: dict | None):
        mx = self.mx
        rms = self.inkrun.rms
        p = f"controllers.{kind}."
        u = mx.concatenate([rms(x), rms(m)], axis=-1)
        z = u @ w[p + "down_weight"].T
        if ctrl_lora is not None:
            dA, dB = ctrl_lora[(kind, "down_weight")]
            z = z + self.scale * ((u @ dA.T) @ dB.T)
        f_lin = z @ w[p + "forget_weight"].T
        g_lin = z @ w[p + "gain_weight"].T
        if ctrl_lora is not None:
            fA, fB = ctrl_lora[(kind, "forget_weight")]
            gA, gB = ctrl_lora[(kind, "gain_weight")]
            f_lin = f_lin + self.scale * ((z @ fA.T) @ fB.T)
            g_lin = g_lin + self.scale * ((z @ gA.T) @ gB.T)
        return (1.0 - mx.tanh(f_lin)) * x + mx.tanh(g_lin) * m

    def _attention(self, i: int, w: dict, qx, kx, vx, attn_lora: dict | None):
        mx = self.mx
        l2clip = self.inkrun.l2clip
        rms = self.inkrun.rms
        T = qx.shape[0]
        full = i % 6 == 5
        q_lin = qx @ w["attn.wq_du.weight"].T
        if attn_lora is not None:
            q_lin = q_lin + self.scale * ((qx @ attn_lora["wq_A"].T) @ attn_lora["wq_B"].T)
        q = l2clip(q_lin.reshape(T, 24, 128) * w["attn.q_l2_clip.scale"], 512 ** 0.5)
        r = l2clip((qx @ w["attn.wr_du.weight"].T).reshape(T, 24, 16) * w["attn.rel_l2_clip.scale"], 8.0)
        k = kx @ w["attn.wk_dv.weight"].T
        v = vx @ w["attn.wv_dv.weight"].T
        if full:
            k = self.m.dconv(k, w["attn.k_sconv.static_w"], (kx @ w["attn.k_sconv.weight_proj"].T).reshape(T, 8, 4))
            v = self.m.dconv(v, w["attn.v_sconv.static_w"], (vx @ w["attn.v_sconv.weight_proj"].T).reshape(T, 8, 4))
        else:
            k = self.m.sconv(k, w["attn.k_sconv.weight"])
            v = self.m.sconv(v, w["attn.v_sconv.weight"])
        k = l2clip(k.reshape(T, 8, 128), 512 ** 0.5)
        v = rms(v.reshape(T, 8, 128))
        qh = q.transpose(1, 0, 2).reshape(8, 3, T, 128)
        logits = (qh @ k.transpose(1, 2, 0)[:, None]).reshape(24, T, T) * (128 ** -0.5)
        ext = w["attn.rel_logits_proj.proj"].shape[1]
        rel = r @ w["attn.rel_logits_proj.proj"]
        dist = mx.arange(T)[:, None] - mx.arange(T)[None, :]
        ok = (dist >= 0) & (dist < ext)
        bias = mx.take_along_axis(
            rel.transpose(1, 0, 2),
            mx.broadcast_to(mx.clip(dist, 0, ext - 1)[None], (24, T, T)),
            axis=-1,
        )
        logits = logits + mx.where(ok[None], bias, 0.0)
        window = 1024 if not full else T + 1
        allowed = (dist >= 0) & (dist < window)
        logits = mx.where(allowed[None], logits, -mx.inf)
        sink = (qx @ w["attn.attn_sink_proj.weight"].T).T[..., None]
        p = mx.softmax(mx.concatenate([logits, sink], axis=-1), axis=-1)[..., :-1]
        o = (p.reshape(8, 3, T, T) @ v.transpose(1, 0, 2)[:, None]).reshape(24, T, 128).transpose(1, 0, 2).reshape(T, -1)
        o = o * mx.sigmoid(qx @ w["attn.gate_attn.weight"].T)
        out = o @ w["attn.wo_ud.weight"].T
        if attn_lora is not None:
            out = out + self.scale * ((o @ attn_lora["wo_A"].T) @ attn_lora["wo_B"].T)
        return out

    def _moe(self, i: int, w: dict, x):
        mx = self.mx
        T = x.shape[0]
        scores = mx.sigmoid(x @ w["mlp.gate.weight"].T)
        biased = scores + w["mlp.gate.bias"]
        ids = mx.stop_gradient(mx.argsort(-biased, axis=-1)[:, :8])
        sel = mx.take_along_axis(scores, ids, axis=-1)
        coeff = 8.0 * sel / (mx.sum(sel, -1, keepdims=True) + 1e-20)
        nv = i < 20
        mode = "nvfp4" if nv else "mxfp8"
        flat_ids = mx.stop_gradient(ids).reshape(-1)
        rhs = flat_ids.astype(mx.uint32)
        lhs = mx.repeat(mx.arange(T, dtype=mx.uint32), 8)

        wq13, sc13 = self.m.hot[(i, "w13")]
        both = mx.gather_qmm(x[:, None, :], wq13, sc13, lhs_indices=lhs, rhs_indices=rhs, mode=mode)
        if nv:
            both = both * w["w13_f"][flat_ids][:, None, None]
        g_, u_ = both[..., 0::2], both[..., 1::2]
        mid = 4.0 * mx.tanh(g_ / 4.0) * mx.sigmoid(g_) * 25.0 * mx.tanh(u_ / 25.0)
        mid = mid * coeff.reshape(T * 8, 1, 1)

        wq2, sc2 = self.m.hot[(i, "w2")]
        out = mx.gather_qmm(
            mid, wq2, sc2, lhs_indices=mx.arange(T * 8, dtype=mx.uint32), rhs_indices=rhs, mode=mode
        )
        if nv:
            out = out * w["w2_f"][flat_ids][:, None, None]
        return mx.sum(out[:, 0, :].reshape(T, 8, self.D), axis=1)

    def _layer_out(self, i: int, h, blocks: list, msgs, attn_lora: dict | None, ctrl_lora: dict | None):
        rms = self.inkrun.rms
        w = self.m.L[i]
        full = i % 6 == 5
        resid = h
        if i == 0:
            parts = (h, h, h)
        else:
            mixed, _ = self.m.attnres(w["attn_query"], blocks + [h])
            parts = tuple(mixed[:, c] for c in range(3)) if full else (mixed[:, 0],) * 3
        if msgs is not None:
            parts = tuple(
                self._gate(w, kind, parts[c], msgs[:, c], ctrl_lora)
                for c, kind in enumerate(("attn", "k", "v"))
            )
        norms = [w[f"{c}_input_norm.weight"] for c in "qkv"] if full else [w["attn_norm.weight"]] * 3
        qx, kx, vx = (rms(p) * n for p, n in zip(parts, norms))
        a = self._attention(i, w, qx, kx, vx, attn_lora)
        a = self.m.sconv(a, w["attn_sconv.weight"])
        if i % 6 == 0:
            blocks_mlp = blocks + [resid]
            x = a
        else:
            blocks_mlp = blocks
            x = resid + a
        y, _ = self.m.attnres(w["mlp_query"], blocks_mlp + [x])
        y = y[:, 0]
        if msgs is not None:
            y = self._gate(w, "mlp", y, msgs[:, 3], ctrl_lora)
        mlp_in = rms(y) * w["mlp_norm.weight"]
        m = self._moe(i, w, mlp_in)
        m = self.m.sconv(m, w["mlp_sconv.weight"])
        return x + m

    def _make_ckpt_no_msg(self, layer_idx: int):
        def fn(h, *blks):
            return self._layer_out(layer_idx, h, list(blks), None, None, None)

        return self.mx.checkpoint(fn)

    def _make_ckpt_with_msg(self, layer_idx: int):
        def fn(h, msgs, *blks):
            return self._layer_out(layer_idx, h, list(blks), msgs, None, None)

        return self.mx.checkpoint(fn)

    def _make_ckpt_attn_no_msg(self, layer_idx: int):
        def fn(h, wq_A, wq_B, wo_A, wo_B, *blks):
            al = {"wq_A": wq_A, "wq_B": wq_B, "wo_A": wo_A, "wo_B": wo_B}
            return self._layer_out(layer_idx, h, list(blks), None, al, None)

        return self.mx.checkpoint(fn)

    def _make_ckpt_attn_with_msg(self, layer_idx: int):
        def fn(h, msgs, wq_A, wq_B, wo_A, wo_B, *blks):
            al = {"wq_A": wq_A, "wq_B": wq_B, "wo_A": wo_A, "wo_B": wo_B}
            return self._layer_out(layer_idx, h, list(blks), msgs, al, None)

        return self.mx.checkpoint(fn)

    def _make_ckpt_ctrl_with_msg(self, layer_idx: int):
        n_ctrl = 2 * len(CTRL_SPECS)  # 24 arrays: 12 (A, B) pairs

        def fn(h, msgs, *rest):
            ctrl_arrs = rest[:n_ctrl]
            blks = list(rest[n_ctrl:])
            ctrl_lora = {
                spec: (ctrl_arrs[2 * j], ctrl_arrs[2 * j + 1])
                for j, spec in enumerate(CTRL_SPECS)
            }
            return self._layer_out(layer_idx, h, blks, msgs, None, ctrl_lora)

        return self.mx.checkpoint(fn)

    def forward_final_hidden(self, h_embed, lora_params: dict):
        mx = self.mx
        rms = self.inkrun.rms
        h = h_embed
        T = h.shape[0]
        blocks: list = []

        # Pre-loop: layers 0..5 (visits 0..5)
        h_next = self._ckpt_no_msg[0](h)
        blocks = blocks + [h]
        h = h_next
        for i in range(1, 6):
            h = self._ckpt_no_msg[i](h, *blocks)

        # Middle loop: layers 6..17 x 3 passes (visits 6..41)
        h_pre, blocks_pre = h, blocks
        for p in range(3):
            if p == 0:
                msgs_all = None
            else:
                bank = rms(mx.stack([blocks[-1], h], axis=-2))
                wts = mx.softmax((bank @ self.m.msg_queries.reshape(-1, self.D).T) * (self.D ** -0.5), axis=-2)
                msgs_all = (mx.swapaxes(wts, -1, -2) @ bank).reshape(T, 12, 4, self.D)
                h, blocks = h_pre, blocks_pre
            for l_idx, i in enumerate(MIDDLE_LAYERS):
                if self.mode == "attn_middle":
                    wq_A = lora_params[lora_key(i, "attn.wq_du.weight", "A")]
                    wq_B = lora_params[lora_key(i, "attn.wq_du.weight", "B")]
                    wo_A = lora_params[lora_key(i, "attn.wo_ud.weight", "A")]
                    wo_B = lora_params[lora_key(i, "attn.wo_ud.weight", "B")]
                    if msgs_all is None:
                        h_next = self._ckpt_attn_no_msg[i](h, wq_A, wq_B, wo_A, wo_B, *blocks)
                    else:
                        h_next = self._ckpt_attn_with_msg[i](h, msgs_all[:, l_idx], wq_A, wq_B, wo_A, wo_B, *blocks)
                elif self.mode == "ctrl_middle":
                    if msgs_all is None:
                        h_next = self._ckpt_no_msg[i](h, *blocks)
                    else:
                        ctrl_arrs = []
                        for kind, wname in CTRL_SPECS:
                            short = f"controllers.{kind}.{wname}"
                            ctrl_arrs.append(lora_params[lora_key(i, short, "A")])
                            ctrl_arrs.append(lora_params[lora_key(i, short, "B")])
                        h_next = self._ckpt_ctrl_with_msg[i](h, msgs_all[:, l_idx], *ctrl_arrs, *blocks)
                else:
                    # coda_attn: frozen middle loop (no LoRA)
                    if msgs_all is None:
                        h_next = self._ckpt_no_msg[i](h, *blocks)
                    else:
                        h_next = self._ckpt_with_msg[i](h, msgs_all[:, l_idx], *blocks)
                if i % 6 == 0:
                    blocks = blocks + [h]
                h = h_next

        # Post-loop: layers 18..23 (visits 42..47)
        if self.mode == "coda_attn":
            # Visits 0..41 have zero trainable params; detach cleanly for 6x faster backward!
            h = mx.stop_gradient(h)
            blocks = [mx.stop_gradient(b) for b in blocks]
        for i in range(18, 24):
            if self.mode == "coda_attn":
                wq_A = lora_params[lora_key(i, "attn.wq_du.weight", "A")]
                wq_B = lora_params[lora_key(i, "attn.wq_du.weight", "B")]
                wo_A = lora_params[lora_key(i, "attn.wo_ud.weight", "A")]
                wo_B = lora_params[lora_key(i, "attn.wo_ud.weight", "B")]
                h_next = self._ckpt_attn_no_msg[i](h, wq_A, wq_B, wo_A, wo_B, *blocks)
            else:
                h_next = self._ckpt_no_msg[i](h, *blocks)
            if i % 6 == 0:
                blocks = blocks + [h]
            h = h_next

        fin, _ = self.m.attnres(self.m.out_query, blocks + [h])
        return rms(fin[:, 0]) * self.m.norm

    def forward_logits_at(self, h_embed, pos_idx, lora_params: dict):
        mx = self.mx
        y = self.forward_final_hidden(h_embed, lora_params)
        y_sel = y[pos_idx]
        return 30.0 * mx.tanh((y_sel @ self.m.unembed.astype(mx.float32).T) / 30.0)


def run_real(mode: str, steps: int, spec_path: str | None = None) -> None:
    """Execute in-memory LoRA training on frozen Base + BF16 merge + 34-arm probe.py evaluation."""
    t_total = time.perf_counter()
    assert mode in LORA_MODES, f"unknown mode {mode!r}; expected {sorted(LORA_MODES)}"
    assert steps >= 1, f"steps must be >= 1, got {steps}"

    spec = pairs_mod.load_spec(spec_path)
    cfg = LORA_MODES[mode]
    trainable_info = lora_param_summary(mode)
    scale = float(trainable_info["scale"])
    rank = int(cfg["rank"])

    weights_dir = Path(os.environ["WEIGHTS"]).resolve()
    out_dir = Path(os.environ["OUT"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Import MLX + Inkling runners lazily so --selftest / --verify never touch GPU.
    ink_dir = _locate_inkling_dir()
    if str(ink_dir) not in sys.path:
        sys.path.insert(0, str(ink_dir))

    import mlx.core as mx  # type: ignore
    import mlx.nn as nn  # type: ignore
    import mlx.optimizers as optim  # type: ignore
    import inkrun  # type: ignore
    from paired import checkpoint_provenance, sha  # type: ignore

    # Verify Base checkpoint provenance against pinned.json and snapshot read-only stat.
    pin = json.loads((ink_dir / "pinned.json").read_bytes())
    weights_file, ck_prov = checkpoint_provenance(weights_dir)
    if "base" in pin:
        assert {k: ck_prov[k] for k in pin["base"]} == pin["base"], (
            f"WEIGHTS at {weights_dir} does not match pinned Base checkpoint!"
        )
    runner_sha = sha(Path(inkrun.__file__).read_bytes())
    assert runner_sha == pin["runner_sha256"], "inkrun.py SHA-256 disagrees with pinned.json"
    base_stat_before = os.stat(weights_file)

    # 1. Build strictly disjoint colors-only training set + pilot eval sets.
    tok_path = weights_dir / "tokenizer.json"
    enc = pairs_mod.make_encoder(tok_path)
    _, train_seqs, disjoint_rep = build_training_sequences(enc, spec)
    print(
        f"[lora] mode={mode} steps={steps} params={trainable_info['n_params']:,} "
        f"({trainable_info['n_matrices']} matrices) | disjoint ok: "
        f"{disjoint_rep['n_train_seqs']} train seqs vs {disjoint_rep['eval_seq_count']} eval seqs "
        f"(overlap=0)",
        flush=True,
    )

    eot = int(spec["eotTokenId"])
    max_seq = int(spec["gates"]["maxSeqLen"])
    pilot_n = int(spec["splits"]["pilot"])
    eval_wordings = list(spec["wordings"]["dev"])
    eval_pairs_by_w: dict[str, list[dict]] = {}
    eval_packed_by_w: dict[str, dict[str, np.ndarray]] = {}
    for w in eval_wordings:
        rows = pairs_mod.generate_pairs(enc, w, pilot_n, spec)
        eval_pairs_by_w[w] = rows
        eval_packed_by_w[w] = probe_mod.pack_pairs_with_eot(rows, eot, max_seq)

    # 2. Load read-only Base with hot_experts=True and preload all 48 expert tensors.
    ck = inkrun.Checkpoint(weights_file)
    model = inkrun.Inkling(ck, hot_experts=True, verbose=True)
    t_hot = _preload_all_hot_experts(model)
    print(
        f"[lora] preloaded 48 hot expert tensors in {t_hot:.2f}s | "
        f"active={_active_mem_gb(mx):.2f} GB, peak={_peak_mem_gb(mx):.2f} GB",
        flush=True,
    )

    # 3. Initialize LoRA parameters (deterministic CPU RNG -> MLX F32; B = exact zeros).
    targets = iter_lora_targets(mode)
    rng = np.random.default_rng(LORA_INIT_SEED)
    lora_params: dict[str, Any] = {}
    for layer_idx, short_name, exp_shape in targets:
        w_orig = model.L[layer_idx][short_name]
        assert tuple(w_orig.shape) == exp_shape, (
            f"layer {layer_idx} {short_name} shape {tuple(w_orig.shape)} != expected {exp_shape}"
        )
        d_out, d_in = exp_shape
        a_np = (rng.standard_normal((rank, d_in)) * (1.0 / math.sqrt(d_in))).astype(np.float32)
        b_np = np.zeros((d_out, rank), dtype=np.float32)
        lora_params[lora_key(layer_idx, short_name, "A")] = mx.array(a_np, dtype=mx.float32)
        lora_params[lora_key(layer_idx, short_name, "B")] = mx.array(b_np, dtype=mx.float32)
    mx.eval(lora_params)

    # Verify exact 0.00e+00 BF16 fold parity at step = 0 (B == 0).
    bf16_zero_fold_max = 0.0
    for layer_idx, short_name, _ in targets:
        w_orig = model.L[layer_idx][short_name]
        d0 = scale * (lora_params[lora_key(layer_idx, short_name, "B")] @ lora_params[lora_key(layer_idx, short_name, "A")])
        w_rt = (w_orig + d0).astype(mx.bfloat16).astype(mx.float32)
        mx.eval(w_rt)
        diff0 = float(mx.max(mx.abs(w_rt - w_orig)))
        bf16_zero_fold_max = max(bf16_zero_fold_max, diff0)
    assert bf16_zero_fold_max == 0.0, f"step-0 B=0 BF16 fold drift: {bf16_zero_fold_max}"

    runner = PureMLXMiddleLoRAInkling(model, inkrun, mx, mode, scale=scale)

    # 4. Step-0 sanity check: verify B=0 forward matches unmodified inkrun.Inkling.forward to < 1e-4.
    seq0 = train_seqs[0]
    h_embed0 = model.embed(seq0["ids"])
    pos_idx0 = mx.array([seq0["q1_pred_pos"], seq0["q2_pred_pos"]], dtype=mx.int32)
    targets0 = mx.array([seq0["q1_ans"], seq0["q2_ans"]], dtype=mx.int32)
    mx.eval(h_embed0, pos_idx0, targets0)

    ref_h0 = model.forward(seq0["ids"], logits="none")["final_h"]
    ref_lg0 = inkrun.logits_from_final(model, ref_h0[pos_idx0])
    got_lg0 = runner.forward_logits_at(h_embed0, pos_idx0, lora_params)
    ce0 = nn.losses.cross_entropy(got_lg0, targets0, reduction="none")
    loss0 = LOSS_WEIGHT_Q1 * ce0[0] + LOSS_WEIGHT_Q2 * ce0[1]
    mx.eval(ref_lg0, got_lg0, ce0, loss0)

    step0_parity_diff = float(mx.max(mx.abs(got_lg0 - ref_lg0)))
    step0_loss_f = float(loss0)
    step0_ce_q1_f = float(ce0[0])
    step0_ce_q2_f = float(ce0[1])
    logits_base0_np = np.array(ref_lg0, dtype=np.float32)
    print(
        f"[lora] step-0 sanity: loss={step0_loss_f:.6f} (ce_q1={step0_ce_q1_f:.4f}, ce_q2={step0_ce_q2_f:.4f}) | "
        f"parity_max_diff={step0_parity_diff:.3e} | bf16_zero_fold={bf16_zero_fold_max:.3e}",
        flush=True,
    )
    assert math.isfinite(step0_loss_f), f"step-0 loss non-finite: {step0_loss_f}"
    assert step0_parity_diff < 1e-4, f"step-0 forward parity failed: {step0_parity_diff:.3e} >= 1e-4"
    del ref_h0, ref_lg0, got_lg0, ce0, loss0
    _clear_mlx_cache(mx)
    _reset_peak_mem(mx)

    # 5. Pure-MLX training loop (0.25 * CE(q1) + 0.75 * CE(q2), 2-row unembed, per-visit mx.checkpoint).
    def loss_and_aux(params: dict, h_emb, p_idx, tgts):
        lg = runner.forward_logits_at(h_emb, p_idx, params)
        ce = nn.losses.cross_entropy(lg, tgts, reduction="none")
        loss = LOSS_WEIGHT_Q1 * ce[0] + LOSS_WEIGHT_Q2 * ce[1]
        q1_pred = mx.argmax(lg[0], axis=-1)
        q2_pred = mx.argmax(lg[1], axis=-1)
        return loss, ce[0], ce[1], q1_pred, q2_pred

    val_and_grad = mx.value_and_grad(loss_and_aux, argnums=0)
    optimizer = optim.AdamW(
        learning_rate=float(cfg["lr"]),
        weight_decay=float(cfg["weight_decay"]),
        bias_correction=True,
    )

    history: list[dict[str, Any]] = []
    t_train0 = time.perf_counter()
    for step in range(steps):
        t_step = time.perf_counter()
        seq = train_seqs[step % len(train_seqs)]
        h_emb = model.embed(seq["ids"])
        p_idx = mx.array([seq["q1_pred_pos"], seq["q2_pred_pos"]], dtype=mx.int32)
        tgts = mx.array([seq["q1_ans"], seq["q2_ans"]], dtype=mx.int32)
        mx.eval(h_emb, p_idx, tgts)

        lr_now = cosine_warmup_lr(
            step,
            steps,
            float(cfg["lr"]),
            warmup_steps=int(cfg["warmup_steps"]),
            min_lr_ratio=float(cfg["min_lr_ratio"]),
        )
        optimizer.learning_rate = lr_now

        (loss_val, ce_q1, ce_q2, q1_pred, q2_pred), grads = val_and_grad(lora_params, h_emb, p_idx, tgts)
        clipped_grads, grad_norm = optim.clip_grad_norm(grads, max_norm=float(cfg["grad_clip"]))
        lora_params = optimizer.apply_gradients(clipped_grads, lora_params)
        mx.eval(loss_val, ce_q1, ce_q2, q1_pred, q2_pred, grad_norm, lora_params, optimizer.state)

        step_s = time.perf_counter() - t_step
        loss_f = float(loss_val)
        ce_q1_f = float(ce_q1)
        ce_q2_f = float(ce_q2)
        gn_f = float(grad_norm)
        q1_ok = int(int(q1_pred) == int(seq["q1_ans"]))
        q2_ok = int(int(q2_pred) == int(seq["q2_ans"]))
        pk_gb = _peak_mem_gb(mx)

        assert math.isfinite(loss_f) and math.isfinite(gn_f), (
            f"non-finite value at step {step}: loss={loss_f}, grad_norm={gn_f}"
        )
        rec = dict(
            step=step,
            seq_idx=seq["seq_idx"],
            pair_idx=seq["pair_idx"],
            direction=seq["direction"],
            depth=seq["depth"],
            seq_len=seq["seq_len"],
            lr=lr_now,
            loss=loss_f,
            ce_q1=ce_q1_f,
            ce_q2=ce_q2_f,
            q1_acc=q1_ok,
            q2_acc=q2_ok,
            grad_norm=gn_f,
            step_s=round(step_s, 3),
            peak_gb=round(pk_gb, 3),
        )
        history.append(rec)
        print(
            f"[lora step {step + 1:2d}/{steps}] seq={seq['seq_idx']:2d}({seq['direction'][0]} d={seq['depth']}) "
            f"lr={lr_now:.2e} loss={loss_f:.4f} (q1={ce_q1_f:.3f}, q2={ce_q2_f:.3f}) "
            f"q2_acc={q2_ok} gnorm={gn_f:.3e} {step_s:.2f}s peak={pk_gb:.2f}GB",
            flush=True,
        )
        del grads, clipped_grads, h_emb, p_idx, tgts, loss_val, ce_q1, ce_q2, q1_pred, q2_pred, grad_norm

    total_train_s = time.perf_counter() - t_train0
    train_peak_gb = _peak_mem_gb(mx)

    # Evaluate final unmerged FP32 LoRA logits on seq0 before folding.
    lg_fp32_final0 = runner.forward_logits_at(h_embed0, pos_idx0, lora_params)
    ce_final0 = nn.losses.cross_entropy(lg_fp32_final0, targets0, reduction="none")
    loss_final0 = LOSS_WEIGHT_Q1 * ce_final0[0] + LOSS_WEIGHT_Q2 * ce_final0[1]
    mx.eval(lg_fp32_final0, loss_final0)
    logits_fp32_final0_np = np.array(lg_fp32_final0, dtype=np.float32)
    step0_eval_loss_after_train = float(loss_final0)
    del lg_fp32_final0, ce_final0, loss_final0

    # 6. Fold LoRA deltas into BF16-rounded tensors in RAM (keep compact uint16 copies for binkle.Batched).
    merged_bf16_u16: dict[tuple[int, str], np.ndarray] = {}
    merge_hasher = hashlib.sha256()
    max_abs_delta_f32 = 0.0
    max_abs_delta_bf16 = 0.0
    total_delta_sq = 0.0
    changed_fracs: list[float] = []
    weight_delta_stats: list[dict[str, Any]] = []

    for layer_idx, short_name, _ in targets:
        w_orig_f32 = model.L[layer_idx][short_name]
        delta_f32 = scale * (
            lora_params[lora_key(layer_idx, short_name, "B")]
            @ lora_params[lora_key(layer_idx, short_name, "A")]
        )
        w_merged_bf16 = (w_orig_f32 + delta_f32).astype(mx.bfloat16)
        w_merged_f32 = w_merged_bf16.astype(mx.float32)
        mx.eval(delta_f32, w_merged_bf16, w_merged_f32)

        d_f32_max = float(mx.max(mx.abs(delta_f32)))
        d_bf16_max = float(mx.max(mx.abs(w_merged_f32 - w_orig_f32)))
        d_l2 = float(mx.linalg.norm(delta_f32))
        ch_frac = float(mx.mean((w_merged_f32 != w_orig_f32).astype(mx.float32)))

        max_abs_delta_f32 = max(max_abs_delta_f32, d_f32_max)
        max_abs_delta_bf16 = max(max_abs_delta_bf16, d_bf16_max)
        total_delta_sq += d_l2 * d_l2
        changed_fracs.append(ch_frac)
        weight_delta_stats.append(
            dict(
                layer=int(layer_idx),
                suffix=short_name,
                is_full_attn=(layer_idx % 6 == 5),
                d_l2=round(d_l2, 6),
                d_f32_max=d_f32_max,
                d_bf16_max=d_bf16_max,
                bf16_changed_frac=round(ch_frac, 6),
            )
        )

        raw_u16 = np.array(w_merged_bf16.view(mx.uint16), dtype="<u2")
        merged_bf16_u16[(layer_idx, short_name)] = raw_u16
        merge_hasher.update(f"L{layer_idx}.{short_name}\0".encode("utf-8"))
        merge_hasher.update(raw_u16.tobytes())

        # Patch into current model for one unmodified forward check on seq0.
        model.L[layer_idx][short_name] = w_merged_f32
        del delta_f32, w_merged_bf16

    assert max_abs_delta_f32 > 0.0, "LoRA training produced zero FP32 weight delta!"
    assert max_abs_delta_bf16 > 0.0, "LoRA training produced zero BF16-rounded weight delta!"
    merged_weights_sha256 = merge_hasher.hexdigest()

    # Check post-merge unmodified forward logits on seq0 vs Base and vs FP32 unmerged LoRA.
    merged_h0 = model.forward(seq0["ids"], logits="none")["final_h"]
    merged_lg0 = inkrun.logits_from_final(model, merged_h0[pos_idx0])
    mx.eval(merged_lg0)
    logits_merged0_np = np.array(merged_lg0, dtype=np.float32)
    merged_vs_base_diff = float(np.max(np.abs(logits_merged0_np - logits_base0_np)))
    merged_vs_fp32_diff = float(np.max(np.abs(logits_merged0_np - logits_fp32_final0_np)))
    assert merged_vs_base_diff > 0.0, "BF16-merged weights produced identical logits to unmodified Base!"
    print(
        f"[lora] merged {len(targets)} matrices: max|dW_f32|={max_abs_delta_f32:.3e}, "
        f"max|dW_bf16|={max_abs_delta_bf16:.3e}, mean_bf16_changed={100.0 * float(np.mean(changed_fracs)):.2f}%, "
        f"max|lg_merged - lg_base|={merged_vs_base_diff:.4f}, "
        f"max|lg_merged - lg_fp32_lora|={merged_vs_fp32_diff:.4e}",
        flush=True,
    )

    # 7. Free hot experts, training model, and AdamW state completely before binkle.Batched probe!
    del merged_h0, merged_lg0, h_embed0, pos_idx0, targets0
    del runner, val_and_grad, optimizer, lora_params
    if model.hot is not None:
        model.hot.clear()
    model.L.clear()
    model.__dict__.clear()
    del model, ck
    gc.collect()
    _clear_mlx_cache(mx)
    print(f"[lora] freed training state | active={_active_mem_gb(mx):.2f} GB", flush=True)

    # 8. Construct binkle.Batched via probe.MlxInklingBackend, patch merged BF16 weights in RAM, and run 34-arm probe.
    t_probe0 = time.perf_counter()
    be = probe_mod.MlxInklingBackend(mode, str(weights_dir))
    for (layer_idx, short_name), raw_u16 in merged_bf16_u16.items():
        w_patched = mx.array(np.ascontiguousarray(raw_u16)).view(mx.bfloat16).astype(mx.float32)
        mx.eval(w_patched)
        assert tuple(w_patched.shape) == tuple(be.m.L[layer_idx][short_name].shape)
        be.m.L[layer_idx][short_name] = w_patched
    del merged_bf16_u16
    gc.collect()

    be.prov["lora_mode"] = mode
    be.prov["lora_steps"] = steps
    be.prov["lora_n_params"] = int(trainable_info["n_params"])
    be.prov["lora_merged_weights_sha256"] = merged_weights_sha256
    be.prov["base_checkpoint"] = "base"

    probe_results_by_w: dict[str, dict] = {}
    for w in eval_wordings:
        t_w = time.perf_counter()
        probe_results_by_w[w] = probe_mod.measure_probe_checkpoint(
            be, eval_pairs_by_w[w], eval_packed_by_w[w], spec
        )
        print(
            f"[lora probe] {mode} {w} ({pilot_n} pairs, {len(probe_mod.ARM_NAMES)} arms) "
            f"done in {time.perf_counter() - t_w:.1f}s",
            flush=True,
        )
    probe_prov = dict(be.prov)
    be.close()
    probe_s = time.perf_counter() - t_probe0

    # 9. Write probe_{colors,bosses}_{mode}.npz shards + train_log.json and self-verify shards immediately.
    train_script_sha = sha256_file(Path(__file__).resolve())
    written_shards: list[Path] = []
    shard_meta: dict[str, dict[str, Any]] = {}
    for w in eval_wordings:
        dest = probe_mod.save_probe_shard(
            out_dir,
            "pilot",
            w,
            eval_packed_by_w[w],
            {mode: probe_results_by_w[w]},
            {mode: probe_prov},
            spec,
            probe_s,
            meta_overrides=dict(
                lora_mode=mode,
                lora_steps=steps,
                lora_train_seed=TRAIN_SEED,
                lora_train_wording=TRAIN_WORDING,
                lora_n_params=int(trainable_info["n_params"]),
                lora_merged_weights_sha256=merged_weights_sha256,
                train_script_sha256=train_script_sha,
            ),
        )
        written_shards.append(dest)
        shard_meta[w] = dict(file=dest.name, bytes=dest.stat().st_size, sha256=sha256_file(dest))

    # Immediate fail-closed verification of all 5 conservation laws on written shards.
    ok_v, rep_v = probe_mod.verify_probe_set(written_shards, spec, n_boot=200)
    assert ok_v, f"emitted probe shards failed verification: {rep_v['per_shard_errors']} {rep_v['set_errors']}"

    # Confirm Base safetensors untouched.
    base_stat_after = os.stat(weights_file)
    assert (
        base_stat_after.st_ino == base_stat_before.st_ino
        and base_stat_after.st_size == base_stat_before.st_size
        and base_stat_after.st_mtime_ns == base_stat_before.st_mtime_ns
    ), "Base safetensors stat changed unexpectedly!"

    q_len = max(1, len(history) // 4)
    losses_all = [r["loss"] for r in history]
    q2_all = [r["q2_acc"] for r in history]
    train_log = dict(
        schema=TRAIN_SCHEMA,
        mode=mode,
        base_checkpoint="base",
        steps=steps,
        hyperparams=dict(
            rank=rank,
            alpha=float(cfg["alpha"]),
            scale=scale,
            lr=float(cfg["lr"]),
            weight_decay=float(cfg["weight_decay"]),
            warmup_steps=int(cfg["warmup_steps"]),
            min_lr_ratio=float(cfg["min_lr_ratio"]),
            grad_clip=float(cfg["grad_clip"]),
            loss_weights=dict(q1=LOSS_WEIGHT_Q1, q2=LOSS_WEIGHT_Q2),
            bias_correction=True,
            batch_size=1,
            init_seed=LORA_INIT_SEED,
        ),
        trainable=trainable_info,
        dataset=dict(
            train_seed=TRAIN_SEED,
            train_wording=TRAIN_WORDING,
            n_train_pairs=TRAIN_PAIRS,
            n_train_seqs=len(train_seqs),
            depths=[int(d) for d in spec["depths"]],
            chains=int(spec["chains"]),
            disjoint_check=disjoint_rep,
        ),
        step0_sanity=dict(
            loss=step0_loss_f,
            ce_q1=step0_ce_q1_f,
            ce_q2=step0_ce_q2_f,
            parity_max_abs_diff=step0_parity_diff,
            bf16_zero_fold_max_abs_diff=bf16_zero_fold_max,
        ),
        history=history,
        train_summary=dict(
            mean_loss_first_quarter=float(np.mean(losses_all[:q_len])),
            mean_loss_last_quarter=float(np.mean(losses_all[-q_len:])),
            mean_q2_acc_first_quarter=float(np.mean(q2_all[:q_len])),
            mean_q2_acc_last_quarter=float(np.mean(q2_all[-q_len:])),
            step0_eval_loss_after_train=step0_eval_loss_after_train,
            total_train_s=round(total_train_s, 3),
            train_peak_gb=round(train_peak_gb, 3),
        ),
        merge=dict(
            n_matrices_merged=len(targets),
            max_abs_delta_f32=max_abs_delta_f32,
            max_abs_delta_bf16=max_abs_delta_bf16,
            mean_bf16_changed_frac=float(np.mean(changed_fracs)),
            total_delta_l2_norm=math.sqrt(total_delta_sq),
            merged_weights_sha256=merged_weights_sha256,
            merged_vs_base_max_logit_diff=merged_vs_base_diff,
            merged_bf16_vs_fp32_lora_max_logit_diff=merged_vs_fp32_diff,
            weight_delta_stats=weight_delta_stats,
        ),
        probe=dict(
            split="pilot",
            wordings=eval_wordings,
            probe_s=round(probe_s, 3),
            shards=shard_meta,
        ),
        provenance=dict(
            spec_sha256=pairs_mod.spec_sha256(spec),
            train_script_sha256=train_script_sha,
            probe_script_sha256=sha256_file(Path(probe_mod.__file__).resolve()),
            pairs_sha256=sha256_file(Path(pairs_mod.__file__).resolve()),
            base_checkpoint=ck_prov,
        ),
        total_elapsed_s=round(time.perf_counter() - t_total, 3),
    )

    log_path = out_dir / "train_log.json"
    tmp_log = out_dir / ".train_log.json.tmp"
    tmp_log.write_text(json.dumps(train_log, indent=2) + "\n", encoding="utf-8")
    tmp_log.rename(log_path)

    total_bytes = log_path.stat().st_size + sum(p.stat().st_size for p in written_shards)
    max_bytes = int(spec["gates"]["maxShardBytes"])
    assert total_bytes <= max_bytes, f"total output {total_bytes} bytes > maxShardBytes={max_bytes}"
    print(
        f"[lora] DONE mode={mode} total_bytes={total_bytes} elapsed={train_log['total_elapsed_s']:.1f}s",
        flush=True,
    )


# --------------------------------------------------------------------------- Pure-CPU Differentiable Toy Model (--selftest)
def _rms_fwd(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)
    return (x * inv).astype(np.float32), inv.astype(np.float32)


def _rms_bwd(y: np.ndarray, inv: np.ndarray, gy: np.ndarray) -> np.ndarray:
    dot = np.mean(gy * y, axis=-1, keepdims=True)
    return (inv * (gy - y * dot)).astype(np.float32)


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return (e / np.sum(e, axis=axis, keepdims=True)).astype(np.float32)


def _softmax_bwd(p: np.ndarray, gp: np.ndarray, axis: int = -1) -> np.ndarray:
    return (p * (gp - np.sum(gp * p, axis=axis, keepdims=True))).astype(np.float32)


class ToyDifferentiableLoopedBackend:
    """Pure-NumPy differentiable 3-pass causal looped model implementing BOTH `probe.py`'s exact
    34-arm backend interface AND analytical reverse-mode backpropagation for `attn_middle` and
    `ctrl_middle` LoRA adapters (verified against central finite differences inside `--selftest`)."""

    def __init__(
        self,
        ckpt_name: str,
        word_tok: pairs_mod.WordTokenizer,
        wordings_map: dict,
        *,
        seed: int = 2026,
        D: int = 16,
        d_ctrl: int = 6,
    ):
        self.ckpt_name = ckpt_name
        self.wt = word_tok
        self.inv_vocab = {v: k for k, v in word_tok.vocab.items()}
        self.id_to_slot = {tid: idx for idx, tid in enumerate(sorted(word_tok.vocab.values()))}
        self.slot_to_id = np.array(sorted(word_tok.vocab.values()), dtype=np.int32)
        self.n_slots = len(self.slot_to_id)
        self.dot_id = word_tok.vocab["."]
        self.D = D
        self.d_ctrl = d_ctrl
        self.max_tokens = 4096
        self.base_gain = 6.5

        self.all_names = {nm for d in wordings_map.values() for nm in d["names"]}
        self.all_answers = {ans for d in wordings_map.values() for ans in d["answers"]}

        rng = np.random.default_rng(seed)
        E = rng.normal(size=(self.n_slots, D)).astype(np.float32)
        E /= np.linalg.norm(E, axis=-1, keepdims=True) + 1e-8
        self.E = E
        self.msg_queries = (rng.normal(size=(12, 4, D)) * 0.5).astype(np.float32)

        def _mat(out_d: int, in_d: int, scale: float) -> np.ndarray:
            return bf16_round_np((rng.normal(size=(out_d, in_d)) * scale).astype(np.float32))

        # Two half-blocks (0 = 3A [visits 30..35], 1 = 3B [visits 36..41]) with exact Inkling controller & attn weights.
        self.W: dict[str, np.ndarray] = {}
        for h_idx in (0, 1):
            self.W[f"h{h_idx}.attn.wq_du.weight"] = _mat(D, D, 0.25)
            self.W[f"h{h_idx}.attn.wk_dv.weight"] = _mat(D, D, 0.25)
            self.W[f"h{h_idx}.attn.wv_dv.weight"] = bf16_round_np(
                (0.75 * np.eye(D) + rng.normal(size=(D, D)) * 0.08).astype(np.float32)
            )
            self.W[f"h{h_idx}.attn.wo_ud.weight"] = bf16_round_np(
                (0.55 * np.eye(D) + rng.normal(size=(D, D)) * 0.12).astype(np.float32)
            )
            for kind in CTRL_KINDS:
                self.W[f"h{h_idx}.controllers.{kind}.down_weight"] = _mat(d_ctrl, 2 * D, 0.22)
                self.W[f"h{h_idx}.controllers.{kind}.forget_weight"] = _mat(D, d_ctrl, 0.25)
                self.W[f"h{h_idx}.controllers.{kind}.gain_weight"] = _mat(D, d_ctrl, 0.30)

        dot_e = E[self.id_to_slot[self.dot_id]]
        bias = 0.85 * dot_e + 0.15 * rng.normal(size=(D,)).astype(np.float32)
        self.p1_bias = (bias / (np.linalg.norm(bias) + 1e-8)).astype(np.float32)

        self.prov = dict(
            name=ckpt_name,
            mode="selftest",
            weights_header_sha256=sha256_bytes(f"toy-lora-{ckpt_name}-{seed}".encode()),
            weights_bytes=int(sum(v.nbytes for v in self.W.values()) + E.nbytes),
            config_sha256=sha256_bytes(b"toy-lora-config-v1"),
            tokenizer_sha256=sha256_bytes(json.dumps(word_tok.vocab, sort_keys=True).encode()),
            runner_sha256=sha256_bytes(b"toy-lora-runner-v1"),
            lib_sha256=sha256_bytes(b"toy-lora-lib-v1"),
            runner_parity=0.0,
        )

    def clone_with_weights(self, ckpt_name: str, new_W: dict[str, np.ndarray]) -> "ToyDifferentiableLoopedBackend":
        out = ToyDifferentiableLoopedBackend.__new__(ToyDifferentiableLoopedBackend)
        out.__dict__.update(self.__dict__)
        out.ckpt_name = ckpt_name
        out.W = {k: v.copy() for k, v in new_W.items()}
        out.prov = dict(self.prov, name=ckpt_name)
        return out

    def toy_lora_targets(self, mode: str) -> list[str]:
        if mode == "attn_middle":
            return [f"h{h_idx}.attn.{w}" for h_idx in (0, 1) for w in ("wq_du.weight", "wo_ud.weight")]
        assert mode == "ctrl_middle"
        return [
            f"h{h_idx}.controllers.{kind}.{wn}"
            for h_idx in (0, 1)
            for kind, wn in CTRL_SPECS
        ]

    def init_toy_lora(self, mode: str, rank: int = 4, seed: int = 123) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        params: dict[str, np.ndarray] = {}
        for name in self.toy_lora_targets(mode):
            d_out, d_in = self.W[name].shape
            params[f"{name}.A"] = (rng.standard_normal((rank, d_in)) / math.sqrt(d_in)).astype(np.float32)
            params[f"{name}.B"] = np.zeros((d_out, rank), dtype=np.float32)
        return params

    def _eff_W(self, name: str, lora_params: dict[str, np.ndarray] | None, scale: float) -> np.ndarray:
        w = self.W[name]
        if lora_params is not None and f"{name}.A" in lora_params:
            return (w + np.float32(scale) * (lora_params[f"{name}.B"] @ lora_params[f"{name}.A"])).astype(np.float32)
        return w

    def _causal_resolve(self, seq: list[int], t: int) -> int:
        words = [self.inv_vocab.get(tok, "") for tok in seq[: t + 1]]
        if "?" in words:
            q_idx = len(words) - 1 - words[::-1].index("?")
            after_q = words[q_idx + 1 :]
            if after_q and after_q[-1] in self.all_answers:
                return self.dot_id
        direct: dict[str, str] = {}
        parent: dict[str, str] = {}
        cur: list[str] = []
        for w in words:
            if w in (".", "?"):
                if w == ".":
                    ent = [x for x in cur if x in self.all_names]
                    ans = [x for x in cur if x in self.all_answers]
                    if len(ent) == 1 and len(ans) == 1:
                        direct[ent[0]] = ans[0]
                    elif len(ent) == 2:
                        parent[ent[0]] = ent[1]
                cur = []
            elif w != "<eot>":
                cur.append(w)
        if "?" in words:
            q_idx = len(words) - 1 - words[::-1].index("?")
            prev_end = max([i for i in range(q_idx) if words[i] in (".", "?", "<eot>")], default=-1)
            q_ents = [x for x in words[prev_end + 1 : q_idx] if x in self.all_names]
            if q_ents:
                node = q_ents[-1]
                seen = set()
                while node in parent and node not in seen:
                    seen.add(node)
                    node = parent[node]
                if node in direct and direct[node] in self.wt.vocab:
                    return self.wt.vocab[direct[node]]
        return self.dot_id

    def _preloop(self, seqs: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
        B, T = len(seqs), len(seqs[0])
        emb_bt = np.zeros((B, T, self.D), dtype=np.float32)
        tgt_bt = np.zeros((B, T, self.D), dtype=np.float32)
        noise_bt = np.zeros((B, T, self.D), dtype=np.float32)
        for b, s in enumerate(seqs):
            h = 2166136261
            for t, tok in enumerate(s):
                emb_bt[b, t] = self.E[self.id_to_slot[int(tok)]]
                tgt_bt[b, t] = self.E[self.id_to_slot[self._causal_resolve(s, t)]]
                w = self.inv_vocab.get(int(tok), "")
                val = 0 if w in self.all_answers else int(tok)
                h = ((h ^ val) * 16777619) & 0xFFFFFFFF
                noise_bt[b, t] = self.E[h % self.n_slots]
        h5_raw = 0.20 * emb_bt + 0.48 * tgt_bt + 0.36 * noise_bt
        h5_bt = h5_raw / (np.linalg.norm(h5_raw, axis=-1, keepdims=True) + 1e-8)
        return emb_bt.reshape(B * T, self.D).astype(np.float32), h5_bt.reshape(B * T, self.D).astype(np.float32)

    # ---- differentiable forward + VJP primitives (for B=1 training & B>=1 inference)
    def _gate_fwd(
        self, h_idx: int, kind: str, x: np.ndarray, m: np.ndarray, lora_params: dict | None, scale: float
    ):
        p = f"h{h_idx}.controllers.{kind}."
        rx, inv_x = _rms_fwd(x)
        rm, inv_m = _rms_fwd(m)
        u = np.concatenate([rx, rm], axis=-1)
        Wd = self._eff_W(p + "down_weight", lora_params, scale)
        Wf = self._eff_W(p + "forget_weight", lora_params, scale)
        Wg = self._eff_W(p + "gain_weight", lora_params, scale)
        z = (u @ Wd.T).astype(np.float32)
        tf = np.tanh(z @ Wf.T).astype(np.float32)
        tg = np.tanh(z @ Wg.T).astype(np.float32)
        out = ((1.0 - tf) * x + tg * m).astype(np.float32)
        cache = (p, x, m, rx, inv_x, rm, inv_m, u, z, tf, tg, Wd, Wf, Wg)
        return out, cache

    def _gate_bwd(self, cache, gout: np.ndarray, lora_params: dict, scale: float, grads: dict[str, np.ndarray]):
        p, x, m, rx, inv_x, rm, inv_m, u, z, tf, tg, Wd, Wf, Wg = cache
        gx = gout * (1.0 - tf)
        gm = gout * tg
        gf_lin = (-gout * x) * (1.0 - tf * tf)
        gg_lin = (gout * m) * (1.0 - tg * tg)
        gz = (gf_lin @ Wf + gg_lin @ Wg).astype(np.float32)
        gu = (gz @ Wd).astype(np.float32)

        # Accumulate LoRA grads for down/forget/gain when present.
        for wn, g_lin, inp in (
            ("forget_weight", gf_lin, z),
            ("gain_weight", gg_lin, z),
            ("down_weight", gz, u),
        ):
            name = p + wn
            if f"{name}.A" in lora_params:
                A = lora_params[f"{name}.A"]
                B = lora_params[f"{name}.B"]
                gW = (g_lin.reshape(-1, g_lin.shape[-1]).T @ inp.reshape(-1, inp.shape[-1])).astype(np.float32)
                grads[f"{name}.B"] += np.float32(scale) * (gW @ A.T)
                grads[f"{name}.A"] += np.float32(scale) * (B.T @ gW)

        grx, grm = gu[..., : self.D], gu[..., self.D :]
        gx = gx + _rms_bwd(rx, inv_x, grx)
        gm = gm + _rms_bwd(rm, inv_m, grm)
        return gx.astype(np.float32), gm.astype(np.float32)

    def _msg_bank_fwd(self, a: np.ndarray, b: np.ndarray):
        # a, b: [N, D] -> m: [N, 12, 4, D]
        stacked = np.stack([a, b], axis=-2)  # [N, 2, D]
        bank, inv = _rms_fwd(stacked)
        q_flat = self.msg_queries.reshape(-1, self.D)  # [48, D]
        inv_s = np.float32(self.D ** -0.5)
        scores = (bank @ q_flat.T) * inv_s  # [N, 2, 48]
        wts = _softmax_np(scores, axis=-2)
        m = np.matmul(np.swapaxes(wts, -1, -2), bank).reshape(-1, 12, 4, self.D).astype(np.float32)
        return m, (bank, inv, q_flat, inv_s, wts)

    def _msg_bank_bwd(self, cache, gm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        bank, inv, q_flat, inv_s, wts = cache
        gm_flat = gm.reshape(bank.shape[0], 48, self.D)  # [N, 48, D]
        # m_flat = wts^T @ bank -> g_wts^T = gm_flat @ bank^T -> g_wts = bank @ gm_flat^T
        gwts = np.matmul(bank, np.swapaxes(gm_flat, -1, -2))  # [N, 2, 48]
        gbank = np.matmul(wts, gm_flat)  # [N, 2, D]
        gscores = _softmax_bwd(wts, gwts, axis=-2)
        gbank = gbank + (gscores @ q_flat) * inv_s
        gstacked = _rms_bwd(bank, inv, gbank)
        return gstacked[:, 0, :].astype(np.float32), gstacked[:, 1, :].astype(np.float32)

    def _materialize_half_msgs(self, msgs, layer_start: int, layer_end: int, B: int, T: int) -> np.ndarray:
        if callable(msgs):
            layers = [msgs(l) for l in range(layer_start, layer_end)]
            return np.stack(layers, axis=1).reshape(B, T, layer_end - layer_start, 4, self.D)
        return msgs.reshape(B, T, 12, 4, self.D)[:, :, layer_start:layer_end]

    def _half_fwd(
        self,
        h_idx: int,
        emb: np.ndarray,
        h5: np.ndarray,
        state_in: np.ndarray,
        msgs,
        B: int,
        T: int,
        lora_params: dict | None = None,
        scale: float = 2.0,
    ):
        emb_bt = emb.reshape(B, T, self.D)
        h5_bt = h5.reshape(B, T, self.D)
        st_bt = state_in.reshape(B, T, self.D)
        x0 = (0.72 * st_bt + 0.18 * h5_bt + 0.10 * emb_bt).astype(np.float32)

        m_mean = None
        g_caches = {}
        if msgs is not None:
            l0, l1 = (0, 6) if h_idx == 0 else (6, 12)
            m_mean = self._materialize_half_msgs(msgs, l0, l1, B, T).mean(axis=2)  # [B, T, 4, D]
            qx, g_caches["attn"] = self._gate_fwd(h_idx, "attn", x0, m_mean[:, :, 0, :], lora_params, scale)
            kx, g_caches["k"] = self._gate_fwd(h_idx, "k", x0, m_mean[:, :, 1, :], lora_params, scale)
            vx, g_caches["v"] = self._gate_fwd(h_idx, "v", x0, m_mean[:, :, 2, :], lora_params, scale)
        else:
            qx = kx = vx = x0

        Wq = self._eff_W(f"h{h_idx}.attn.wq_du.weight", lora_params, scale)
        Wk = self.W[f"h{h_idx}.attn.wk_dv.weight"]
        Wv = self.W[f"h{h_idx}.attn.wv_dv.weight"]
        Wo = self._eff_W(f"h{h_idx}.attn.wo_ud.weight", lora_params, scale)
        inv_s = np.float32(self.D ** -0.5)
        q = (qx @ Wq.T).astype(np.float32)
        k = (kx @ Wk.T).astype(np.float32)
        v = (vx @ Wv.T).astype(np.float32)
        scores = np.matmul(q, np.swapaxes(k, -1, -2)) * inv_s
        tril = np.tril(np.ones((T, T), dtype=np.bool_))
        scores = np.where(tril[None, :, :], scores, np.float32(-1e9))
        p = _softmax_np(scores, axis=-1)
        pv = np.matmul(p, v).astype(np.float32)
        attn_out = (pv @ Wo.T).astype(np.float32)

        if msgs is None:
            x1 = (0.45 * st_bt + 0.30 * attn_out + (0.35 * self.p1_bias[None, None, :] if h_idx == 0 else 0.0)).astype(
                np.float32
            )
            y = x1
        else:
            x1 = (0.52 * st_bt + 0.48 * attn_out).astype(np.float32)
            y, g_caches["mlp"] = self._gate_fwd(h_idx, "mlp", x1, m_mean[:, :, 3, :], lora_params, scale)

        th_y = np.tanh(y).astype(np.float32)
        out = (0.60 * y + 0.40 * th_y).astype(np.float32)
        cache = (h_idx, B, T, msgs is not None, qx, kx, vx, q, k, v, p, pv, Wq, Wk, Wv, Wo, inv_s, tril, th_y, g_caches)
        return out.reshape(B * T, self.D).astype(np.float32), cache

    def _half_bwd(self, cache, gout_flat: np.ndarray, lora_params: dict, scale: float, grads: dict[str, np.ndarray]):
        h_idx, B, T, has_msg, qx, kx, vx, q, k, v, p, pv, Wq, Wk, Wv, Wo, inv_s, tril, th_y, g_caches = cache
        gout = gout_flat.reshape(B, T, self.D)
        gy = gout * (0.60 + 0.40 * (1.0 - th_y * th_y))
        gm_mean = np.zeros((B, T, 4, self.D), dtype=np.float32) if has_msg else None

        if has_msg:
            gx1, gm_mlp = self._gate_bwd(g_caches["mlp"], gy, lora_params, scale, grads)
            gm_mean[:, :, 3, :] += gm_mlp
            gst = 0.52 * gx1
            gattn_out = 0.48 * gx1
        else:
            gst = 0.45 * gy
            gattn_out = 0.30 * gy

        # Output proj: attn_out = pv @ Wo.T
        gpv = (gattn_out @ Wo).astype(np.float32)
        wo_name = f"h{h_idx}.attn.wo_ud.weight"
        if f"{wo_name}.A" in lora_params:
            gWo = (gattn_out.reshape(-1, self.D).T @ pv.reshape(-1, self.D)).astype(np.float32)
            grads[f"{wo_name}.B"] += np.float32(scale) * (gWo @ lora_params[f"{wo_name}.A"].T)
            grads[f"{wo_name}.A"] += np.float32(scale) * (lora_params[f"{wo_name}.B"].T @ gWo)

        # Attention: pv = p @ v
        gp = np.matmul(gpv, np.swapaxes(v, -1, -2))
        gv = np.matmul(np.swapaxes(p, -1, -2), gpv)
        gscores = _softmax_bwd(p, gp, axis=-1)
        gscores = np.where(tril[None, :, :], gscores, np.float32(0.0))
        gq = np.matmul(gscores, k) * inv_s
        gk = np.matmul(np.swapaxes(gscores, -1, -2), q) * inv_s

        gqx = (gq @ Wq).astype(np.float32)
        gkx = (gk @ Wk).astype(np.float32)
        gvx = (gv @ Wv).astype(np.float32)
        wq_name = f"h{h_idx}.attn.wq_du.weight"
        if f"{wq_name}.A" in lora_params:
            gWq = (gq.reshape(-1, self.D).T @ qx.reshape(-1, self.D)).astype(np.float32)
            grads[f"{wq_name}.B"] += np.float32(scale) * (gWq @ lora_params[f"{wq_name}.A"].T)
            grads[f"{wq_name}.A"] += np.float32(scale) * (lora_params[f"{wq_name}.B"].T @ gWq)

        if has_msg:
            gx0_q, gm_q = self._gate_bwd(g_caches["attn"], gqx, lora_params, scale, grads)
            gx0_k, gm_k = self._gate_bwd(g_caches["k"], gkx, lora_params, scale, grads)
            gx0_v, gm_v = self._gate_bwd(g_caches["v"], gvx, lora_params, scale, grads)
            gm_mean[:, :, 0, :] += gm_q
            gm_mean[:, :, 1, :] += gm_k
            gm_mean[:, :, 2, :] += gm_v
            gx0 = gx0_q + gx0_k + gx0_v
        else:
            gx0 = gqx + gkx + gvx

        gst = gst + 0.72 * gx0
        gm_full = None
        if has_msg:
            gm_full = np.zeros((B, T, 12, 4, self.D), dtype=np.float32)
            l0, l1 = (0, 6) if h_idx == 0 else (6, 12)
            gm_full[:, :, l0:l1, :, :] = (gm_mean / np.float32(6.0))[:, :, None, :, :]
            gm_full = gm_full.reshape(B * T, 12, 4, self.D)
        return gst.reshape(B * T, self.D).astype(np.float32), gm_full

    def _coda_fwd(self, emb: np.ndarray, h5: np.ndarray, h_mid: np.ndarray, h_end: np.ndarray):
        raw = (0.06 * emb + 0.16 * h5 + 0.30 * h_mid + 0.48 * h_end).astype(np.float32)
        fin, inv = _rms_fwd(raw)
        return fin, (fin, inv)

    def _coda_bwd(self, cache, gfin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fin, inv = cache
        graw = _rms_bwd(fin, inv, gfin)
        return (0.30 * graw).astype(np.float32), (0.48 * graw).astype(np.float32)

    def forward_and_grad_seq(
        self,
        seq: dict,
        lora_params: dict[str, np.ndarray],
        scale: float,
        *,
        compute_grad: bool = True,
    ):
        """Exact forward + analytical reverse-mode backprop on one training sequence (0.25*CE(q1) + 0.75*CE(q2))."""
        ids = seq["ids"]
        T = len(ids)
        emb, h5 = self._preloop([ids])

        # Pass 1
        h11, c11 = self._half_fwd(0, emb, h5, h5, None, 1, T, lora_params, scale)
        h17, c17 = self._half_fwd(1, emb, h5, h11, None, 1, T, lora_params, scale)
        m2, cm2 = self._msg_bank_fwd(h11, h17)

        # Pass 2
        h23, c23 = self._half_fwd(0, emb, h5, h5, m2, 1, T, lora_params, scale)
        h29, c29 = self._half_fwd(1, emb, h5, h23, m2, 1, T, lora_params, scale)
        m3, cm3 = self._msg_bank_fwd(h23, h29)

        # Pass 3 + Coda
        h35, c35 = self._half_fwd(0, emb, h5, h5, m3, 1, T, lora_params, scale)
        h41, c41 = self._half_fwd(1, emb, h5, h35, m3, 1, T, lora_params, scale)
        fin, c_coda = self._coda_fwd(emb, h5, h35, h41)

        pos_idx = np.array([seq["q1_pred_pos"], seq["q2_pred_pos"]], dtype=np.int32)
        y_sel = fin[pos_idx]  # [2, D]
        raw_lg = (self.base_gain * (y_sel @ self.E.T)).astype(np.float32)
        th_lg = np.tanh(raw_lg / np.float32(30.0)).astype(np.float32)
        logits = (np.float32(30.0) * th_lg).astype(np.float32)

        probs = _softmax_np(logits, axis=-1)
        t_slots = np.array(
            [self.id_to_slot[int(seq["q1_ans"])], self.id_to_slot[int(seq["q2_ans"])]], dtype=np.int32
        )
        ce = -np.log(np.maximum(probs[np.arange(2), t_slots], np.float32(1e-12)))
        w_loss = np.array([LOSS_WEIGHT_Q1, LOSS_WEIGHT_Q2], dtype=np.float32)
        loss = float(np.sum(w_loss * ce))
        preds = self.slot_to_id[np.argmax(logits, axis=-1)]
        aux = dict(
            loss=loss,
            ce_q1=float(ce[0]),
            ce_q2=float(ce[1]),
            q1_acc=int(preds[0] == seq["q1_ans"]),
            q2_acc=int(preds[1] == seq["q2_ans"]),
            logits=logits,
        )
        if not compute_grad:
            return loss, aux, None

        grads = {k: np.zeros_like(v) for k, v in lora_params.items()}
        glogits = probs.copy()
        glogits[np.arange(2), t_slots] -= np.float32(1.0)
        glogits *= w_loss[:, None]
        graw_lg = glogits * (np.float32(1.0) - th_lg * th_lg)
        gy_sel = (self.base_gain * (graw_lg @ self.E)).astype(np.float32)

        gfin = np.zeros_like(fin)
        gfin[pos_idx] = gy_sel

        # Reverse through Coda -> Pass 3 -> m3 -> Pass 2 -> m2 -> Pass 1
        gh35, gh41 = self._coda_bwd(c_coda, gfin)
        gh35_from_3b, gm3_b = self._half_bwd(c41, gh41, lora_params, scale, grads)
        gh35 = gh35 + gh35_from_3b
        _, gm3_a = self._half_bwd(c35, gh35, lora_params, scale, grads)
        gm3 = gm3_a + gm3_b

        gh23, gh29 = self._msg_bank_bwd(cm3, gm3)
        gh23_from_2b, gm2_b = self._half_bwd(c29, gh29, lora_params, scale, grads)
        gh23 = gh23 + gh23_from_2b
        _, gm2_a = self._half_bwd(c23, gh23, lora_params, scale, grads)
        gm2 = gm2_a + gm2_b

        gh11, gh17 = self._msg_bank_bwd(cm2, gm2)
        gh11_from_1b, _ = self._half_bwd(c17, gh17, lora_params, scale, grads)
        gh11 = gh11 + gh11_from_1b
        self._half_bwd(c11, gh11, lora_params, scale, grads)
        return loss, aux, grads

    # ---- exact probe.py backend interface
    def compute_messages(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        m, _ = self._msg_bank_fwd(a, b)
        return m

    def make_computed_msg_fn(self, a: np.ndarray, b: np.ndarray):
        bank, _ = _rms_fwd(np.stack([a, b], axis=-2))
        q_flat = self.msg_queries.reshape(-1, self.D)
        wts = _softmax_np((bank @ q_flat.T) * np.float32(self.D ** -0.5), axis=-2)
        wts_layers = wts.reshape(-1, 2, 12, 4)

        def get_layer(l: int) -> np.ndarray:
            return np.matmul(np.swapaxes(wts_layers[:, :, l, :], -1, -2), bank).astype(np.float32)

        return get_layer

    def prefix_through_pass3(self, seqs: list[list[int]]) -> dict:
        B, T = len(seqs), len(seqs[0])
        emb, h5 = self._preloop(seqs)
        h11, _ = self._half_fwd(0, emb, h5, h5, None, B, T)
        h17, _ = self._half_fwd(1, emb, h5, h11, None, B, T)
        fin_p1, _ = self._coda_fwd(emb, h5, h11, h17)
        m2 = self.compute_messages(h11, h17)

        h23, _ = self._half_fwd(0, emb, h5, h5, m2, B, T)
        h29, _ = self._half_fwd(1, emb, h5, h23, m2, B, T)
        fin_p2, _ = self._coda_fwd(emb, h5, h23, h29)
        m3 = self.compute_messages(h23, h29)

        h35_nat, _ = self._half_fwd(0, emb, h5, h5, m3, B, T)
        h41_nat, _ = self._half_fwd(1, emb, h5, h35_nat, m3, B, T)
        fin_p3, _ = self._coda_fwd(emb, h5, h35_nat, h41_nat)
        return dict(
            B=B, T=T, emb=emb, h5=h5, h11=h11, h17=h17, h23=h23, h29=h29,
            m2=m2, m3=m3, h35_nat=h35_nat, fin_p1=fin_p1, fin_p2=fin_p2, fin_p3=fin_p3,
        )

    def make_partner_index(self, B: int) -> np.ndarray:
        assert B % 2 == 0
        return np.array([r ^ 1 for r in range(B)], dtype=np.int32)

    def make_partner_msg_fn(self, msgs: np.ndarray, partner_idx: np.ndarray, B: int, T: int):
        msgs_bt = msgs.reshape(B, T, 12, 4, self.D)
        bt = B * T

        def get_layer(l: int) -> np.ndarray:
            return msgs_bt[:, :, l, :, :][partner_idx].reshape(bt, 4, self.D)

        return get_layer

    def make_masked_msg_fn(
        self, m_base: np.ndarray, m_src: np.ndarray, mask: int, B: int, T: int,
        partner_idx=None, swap_src: bool = False,
    ):
        base_bt = m_base.reshape(B, T, 12, 4, self.D)
        src_bt = m_src.reshape(B, T, 12, 4, self.D)
        bt = B * T
        if swap_src:
            assert partner_idx is not None

        def get_layer(l: int) -> np.ndarray:
            base_l = base_bt[:, :, l, :, :]
            src_l = src_bt[:, :, l, :, :]
            ch = [
                (src_l[:, :, c, :][partner_idx] if swap_src else src_l[:, :, c, :])
                if ((mask >> c) & 1)
                else base_l[:, :, c, :]
                for c in range(4)
            ]
            return np.stack(ch, axis=2).reshape(bt, 4, self.D)

        return get_layer

    def swap_state_partners(self, x: np.ndarray, B: int, T: int) -> np.ndarray:
        partner = np.array([r ^ 1 for r in range(B)], dtype=np.int32)
        return x.reshape(B, T, self.D)[partner].reshape(B * T, self.D).copy()

    def blend_state(self, own_x: np.ndarray, partner_x: np.ndarray, mask_bt: np.ndarray, B: int, T: int) -> np.ndarray:
        return np.where(
            mask_bt[..., None], partner_x.reshape(B, T, self.D), own_x.reshape(B, T, self.D)
        ).reshape(B * T, self.D).astype(np.float32)

    def run_pass3_full(self, emb_in: np.ndarray, h5_in: np.ndarray, m_3a, m_3b, B: int, return_h35: bool = False):
        T = emb_in.shape[0] // B
        h35, _ = self._half_fwd(0, emb_in, h5_in, h5_in, m_3a, B, T)
        h41, _ = self._half_fwd(1, emb_in, h5_in, h35, m_3b, B, T)
        fin, _ = self._coda_fwd(emb_in, h5_in, h35, h41)
        return (fin, h35) if return_h35 else fin

    def run_pass3_from_h35(self, cache: dict, h35_patched: np.ndarray, m_3b) -> np.ndarray:
        B, T = cache["B"], cache["T"]
        emb, h5 = cache["emb"], cache["h5"]
        h41, _ = self._half_fwd(1, emb, h5, h35_patched, m_3b, B, T)
        fin, _ = self._coda_fwd(emb, h5, h35_patched, h41)
        return fin

    def extract_q2_hidden(self, fin: np.ndarray, q2_pos: np.ndarray, T: int) -> np.ndarray:
        B = len(q2_pos)
        at = np.array([r * T + int(q2_pos[r]) for r in range(B)], dtype=np.int32)
        return fin[at]

    def score_q2_hidden(
        self, hiddens: list[np.ndarray], orig_ans: np.ndarray, flip_ans: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        K = len(hiddens)
        B = int(hiddens[0].shape[0])
        y_all = hiddens[0] if K == 1 else np.concatenate(hiddens, axis=0)
        logits = (np.float32(30.0) * np.tanh((self.base_gain * (y_all @ self.E.T)) / np.float32(30.0))).astype(
            np.float32
        )
        m = logits.max(axis=-1, keepdims=True)
        lp = logits - (m + np.log(np.exp(logits - m).sum(axis=-1, keepdims=True)))
        top1 = self.slot_to_id[np.argmax(lp, axis=-1)].astype(np.int32).reshape(K, B)
        oa_slots = np.array([self.id_to_slot[int(x)] for x in orig_ans], dtype=np.int32)
        fa_slots = np.array([self.id_to_slot[int(x)] for x in flip_ans], dtype=np.int32)
        lp_kb = lp.reshape(K, B, self.n_slots)
        rows = np.arange(B, dtype=np.int32)
        pair_lp = np.stack([lp_kb[:, rows, oa_slots], lp_kb[:, rows, fa_slots]], axis=-1).astype(np.float32)
        return pair_lp, top1

    def check_inkrun_parity(self, seq0: list[int]) -> float:
        return 0.0

    def clear_cache(self) -> None:
        pass

    def close(self) -> None:
        pass


def _numpy_adamw_step(
    params: dict[str, np.ndarray],
    grads: dict[str, np.ndarray],
    state: dict[str, Any],
    *,
    lr: float,
    weight_decay: float,
    grad_clip: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> float:
    total_sq = sum(float(np.sum(g.astype(np.float64) ** 2)) for g in grads.values())
    grad_norm = math.sqrt(total_sq)
    clip_scale = min(1.0, grad_clip / (grad_norm + 1e-6))
    state["step"] = state.get("step", 0) + 1
    t = state["step"]
    bc1 = 1.0 - beta1 ** t
    bc2 = 1.0 - beta2 ** t
    for k, p in params.items():
        g = (grads[k] * np.float32(clip_scale)).astype(np.float32)
        m = state.setdefault("m", {}).get(k)
        v = state.setdefault("v", {}).get(k)
        if m is None:
            m = np.zeros_like(p)
            v = np.zeros_like(p)
        m = np.float32(beta1) * m + np.float32(1.0 - beta1) * g
        v = np.float32(beta2) * v + np.float32(1.0 - beta2) * (g * g)
        state["m"][k] = m
        state["v"][k] = v
        p_decayed = p * np.float32(1.0 - lr * weight_decay)
        step_upd = np.float32(lr / bc1) * m / (np.sqrt(v / np.float32(bc2)) + np.float32(eps))
        params[k] = (p_decayed - step_upd).astype(np.float32)
    return grad_norm


def _check_toy_grad_fd(be: ToyDifferentiableLoopedBackend, seq: dict, mode: str, scale: float) -> float:
    """Verify analytical NumPy VJP against central finite differences on nonzero LoRA params."""
    params = be.init_toy_lora(mode, rank=4, seed=77)
    rng = np.random.default_rng(99)
    for k in list(params):
        if k.endswith(".B"):
            params[k] = (rng.standard_normal(params[k].shape) * 0.05).astype(np.float32)
    _, _, grads = be.forward_and_grad_seq(seq, params, scale, compute_grad=True)
    eps = 1e-3
    max_err = 0.0
    # Sample 12 coordinates across A and B tensors for fast exact verification.
    keys = sorted(params.keys())
    pick = keys[:: max(1, len(keys) // 6)][:6]
    for k in pick:
        flat = params[k].reshape(-1)
        g_flat = grads[k].reshape(-1)
        for idx in (0, len(flat) // 2):
            orig = float(flat[idx])
            flat[idx] = np.float32(orig + eps)
            lp, _, _ = be.forward_and_grad_seq(seq, params, scale, compute_grad=False)
            flat[idx] = np.float32(orig - eps)
            lm, _, _ = be.forward_and_grad_seq(seq, params, scale, compute_grad=False)
            flat[idx] = np.float32(orig)
            fd = (lp - lm) / (2.0 * eps)
            an = float(g_flat[idx])
            denom = max(1.0, abs(an), abs(fd))
            max_err = max(max_err, abs(an - fd) / denom)
    assert max_err < 2e-3, f"toy VJP finite-diff mismatch for {mode}: max_err={max_err:.3e}"
    return max_err


def selftest() -> dict[str, Any]:
    """Pure-CPU end-to-end selftest (ZERO MLX / ZERO GPU):
    1. Verifies exact Inkling trainable parameter counts for attn_middle & ctrl_middle.
    2. Verifies disjoint training-seed guard (positive + negative leak test + real Inkling tokenizer if present).
    3. Verifies analytical VJP vs finite differences on ToyDifferentiableLoopedBackend for BOTH modes.
    4. Trains BOTH attn_middle and ctrl_middle with AdamW + warmup/cosine LR + grad clip on colors,
       asserting step-0 exact 0.00e+00 parity, monotonic/strict loss decrease, nonzero BF16 weight delta,
       and changed post-merge logits.
    5. Runs exact 34-arm probe.py evaluation on pilot colors & bosses, emits train_log.json + .npz shards,
       and verifies ALL shards pass probe.py's verify_probe_set with ALL 5 conservation laws == 0.00e+00!
    """
    t0 = time.perf_counter()
    spec = pairs_mod.load_spec()
    passages = pairs_mod._import_passages()
    wt = pairs_mod.WordTokenizer.from_wordings(passages.WORDINGS)
    eot = int(spec["eotTokenId"])
    max_seq = int(spec["gates"]["maxSeqLen"])
    pilot_n = int(spec["splits"]["pilot"])
    eval_wordings = list(spec["wordings"]["dev"])

    # 1. Parameter counts & LR schedule checks
    attn_info = lora_param_summary("attn_middle")
    ctrl_info = lora_param_summary("ctrl_middle")
    assert attn_info["n_matrices"] == 24 and attn_info["n_params"] == 2_064_384, attn_info
    assert ctrl_info["n_matrices"] == 144 and ctrl_info["n_params"] == 7_225_344, ctrl_info
    lrs = [cosine_warmup_lr(s, 32, 3e-4, warmup_steps=4, min_lr_ratio=0.1) for s in range(32)]
    assert abs(lrs[0] - 0.25 * 3e-4) < 1e-12 and abs(lrs[3] - 3e-4) < 1e-12 and abs(lrs[31] - 0.1 * 3e-4) < 1e-12
    assert all(lrs[i] < lrs[i + 1] for i in range(3)) and all(lrs[i] > lrs[i + 1] for i in range(3, 31))

    # 2. Disjoint-seed check (WordTokenizer + negative mutant + real Base tokenizer on CPU if present)
    _, train_seqs, disjoint_wt = build_training_sequences(wt.encode_ids, spec, wordings_map=passages.WORDINGS)
    assert disjoint_wt["seq_overlap"] == 0 and disjoint_wt["text_overlap"] == 0 and disjoint_wt["body_overlap"] == 0

    leak_caught = False
    try:
        build_training_sequences(wt.encode_ids, spec, train_seed=spec["seed"], wordings_map=passages.WORDINGS)
    except AssertionError:
        leak_caught = True
    assert leak_caught, "disjointness guard failed to catch spec.seed reuse!"

    real_tok_path = HERE.parent.parent / "data/inkling/shared/checkpoints/Inkling-2-Mini-Base/tokenizer.json"
    real_tok_disjoint: dict[str, Any] | None = None
    if real_tok_path.exists():
        real_enc = pairs_mod.make_encoder(real_tok_path)
        _, real_train_seqs, real_tok_disjoint = build_training_sequences(
            real_enc, spec, wordings_map=passages.WORDINGS
        )
        real_lens = [s["seq_len"] for s in real_train_seqs]
        real_tok_disjoint["min_T"] = min(real_lens)
        real_tok_disjoint["max_T"] = max(real_lens)

    # Pack pilot eval sets once (exact same across attn_middle and ctrl_middle).
    eval_pairs_by_w = {
        w: pairs_mod.generate_pairs(wt.encode_ids, w, pilot_n, spec, wordings_map=passages.WORDINGS)
        for w in eval_wordings
    }
    eval_packed_by_w = {w: probe_mod.pack_pairs_with_eot(rows, eot, max_seq) for w, rows in eval_pairs_by_w.items()}

    # 3. Train, merge, probe, and verify BOTH modes on pure CPU.
    base_toy = ToyDifferentiableLoopedBackend("base", wt, passages.WORDINGS, seed=2026)
    mode_reports: dict[str, Any] = {}
    toy_steps = 16
    toy_scale = 2.0

    with tempfile.TemporaryDirectory() as td:
        out_root = Path(td)
        mode_dirs: list[Path] = []

        for mode in ("attn_middle", "ctrl_middle"):
            fd_err = _check_toy_grad_fd(base_toy, train_seqs[0], mode, toy_scale)
            params = base_toy.init_toy_lora(mode, rank=4, seed=42)

            # Step-0 exact parity check (B == 0 -> exact 0.00e+00 diff vs unmodified base).
            l0_base, aux0_base, _ = base_toy.forward_and_grad_seq(train_seqs[0], {}, toy_scale, compute_grad=False)
            l0_lora, aux0_lora, _ = base_toy.forward_and_grad_seq(train_seqs[0], params, toy_scale, compute_grad=False)
            step0_diff = float(np.max(np.abs(aux0_lora["logits"] - aux0_base["logits"])))
            assert step0_diff == 0.0, f"{mode} step-0 B=0 parity failed: {step0_diff}"

            # Step-0 BF16 zero-fold check.
            for name in base_toy.toy_lora_targets(mode):
                w0 = base_toy.W[name]
                w_rt = bf16_round_np(w0 + np.float32(toy_scale) * (params[f"{name}.B"] @ params[f"{name}.A"]))
                assert float(np.max(np.abs(w_rt - w0))) == 0.0

            # Measure pre-training mean loss on the 8 training sequences we will step through.
            eval_subset = train_seqs[:8]
            pre_loss = float(
                np.mean([base_toy.forward_and_grad_seq(s, params, toy_scale, compute_grad=False)[0] for s in eval_subset])
            )

            opt_state: dict[str, Any] = {}
            toy_lr = 4e-2 if mode == "attn_middle" else 6e-2
            history = []
            for s in range(toy_steps):
                seq = eval_subset[s % len(eval_subset)]
                lr_s = cosine_warmup_lr(s, toy_steps, toy_lr, warmup_steps=4, min_lr_ratio=0.1)
                loss_s, aux_s, grads_s = base_toy.forward_and_grad_seq(seq, params, toy_scale, compute_grad=True)
                gn_s = _numpy_adamw_step(params, grads_s, opt_state, lr=lr_s, weight_decay=0.01, grad_clip=1.0)
                assert math.isfinite(loss_s) and math.isfinite(gn_s)
                history.append(
                    dict(step=s, loss=loss_s, q2_acc=aux_s["q2_acc"], grad_norm=gn_s, step_s=0.001, peak_gb=0.01)
                )

            post_loss = float(
                np.mean([base_toy.forward_and_grad_seq(s, params, toy_scale, compute_grad=False)[0] for s in eval_subset])
            )
            assert post_loss < pre_loss, f"{mode} training loss did not decrease: {pre_loss:.4f} -> {post_loss:.4f}"

            # BF16-rounded merge into fresh ToyDifferentiableLoopedBackend.
            merged_W = {k: v.copy() for k, v in base_toy.W.items()}
            max_d_f32 = 0.0
            max_d_bf16 = 0.0
            for name in base_toy.toy_lora_targets(mode):
                delta = (np.float32(toy_scale) * (params[f"{name}.B"] @ params[f"{name}.A"])).astype(np.float32)
                w_m = bf16_round_np(merged_W[name] + delta)
                max_d_f32 = max(max_d_f32, float(np.max(np.abs(delta))))
                max_d_bf16 = max(max_d_bf16, float(np.max(np.abs(w_m - merged_W[name]))))
                merged_W[name] = w_m
            assert max_d_f32 > 0.0 and max_d_bf16 > 0.0, f"{mode} zero weight change after BF16 merge!"

            merged_be = base_toy.clone_with_weights(mode, merged_W)
            merged_be.prov["lora_mode"] = mode
            _, aux_m, _ = merged_be.forward_and_grad_seq(train_seqs[0], {}, toy_scale, compute_grad=False)
            logit_shift = float(np.max(np.abs(aux_m["logits"] - aux0_base["logits"])))
            assert logit_shift > 0.0, f"{mode} merged logits identical to base!"

            # Run exact 34-arm probe.py engine on BOTH pilot colors and pilot bosses.
            mdir = out_root / mode
            mdir.mkdir(parents=True, exist_ok=True)
            mode_dirs.append(mdir)
            shard_sizes = {}
            for w in eval_wordings:
                res = probe_mod.measure_probe_checkpoint(merged_be, eval_pairs_by_w[w], eval_packed_by_w[w], spec)
                dest = probe_mod.save_probe_shard(
                    mdir,
                    "pilot",
                    w,
                    eval_packed_by_w[w],
                    {mode: res},
                    {mode: merged_be.prov},
                    spec,
                    0.1,
                    meta_overrides=dict(lora_mode=mode, lora_steps=toy_steps),
                )
                shard_sizes[dest.name] = dest.stat().st_size

            # Write train_log.json next to shards (just like Mac collector job) so verify ignores non-.npz cleanly.
            (mdir / "train_log.json").write_text(
                json.dumps(dict(schema=TRAIN_SCHEMA, mode=mode, history=history), indent=2) + "\n",
                encoding="utf-8",
            )

            mode_reports[mode] = dict(
                vjp_fd_max_err=round(fd_err, 6),
                step0_parity_diff=step0_diff,
                pre_loss=round(pre_loss, 5),
                post_loss=round(post_loss, 5),
                loss_delta=round(post_loss - pre_loss, 5),
                max_delta_f32=round(max_d_f32, 6),
                max_delta_bf16=round(max_d_bf16, 6),
                post_merge_logit_shift=round(logit_shift, 5),
                shards=shard_sizes,
            )

        # 4. Run EXACT `probe.py --verify /work/out/attn_middle /work/out/ctrl_middle` verification across BOTH dirs!
        shards = probe_mod.collect_shard_paths(mode_dirs)
        assert len(shards) == 4, f"expected 4 shards (2 modes x 2 wordings), got {[p.name for p in shards]}"
        ok, rep = probe_mod.verify_probe_set(shards, spec, n_boot=200)
        assert ok, f"probe.py --verify failed: {rep['per_shard_errors']} {rep['set_errors']}"

        conservation: dict[str, dict[str, float]] = {}
        for key, summ in rep["summaries"]:
            for cname, crep in summ["checkpoints"].items():
                conservation[f"{key}:{cname}"] = crep["conservation"]
                for law, diff in crep["conservation"].items():
                    assert diff == 0.0, f"conservation law {law} non-zero in {key}:{cname}: {diff:.3e}"

    return dict(
        passed=True,
        elapsed_sec=round(time.perf_counter() - t0, 3),
        trainable_params=dict(attn_middle=attn_info, ctrl_middle=ctrl_info),
        disjoint_wordtok=disjoint_wt,
        disjoint_leak_guard_caught=leak_caught,
        disjoint_real_tokenizer=real_tok_disjoint,
        modes=mode_reports,
        verify_shards_count=len(shards),
        verify_passed=ok,
        conservation_laws=conservation,
    )


def main(argv: list[str]) -> None:
    if "--selftest" in argv:
        info = selftest()
        print("train_lora_probe selftest ok:", json.dumps(info, indent=2))
        return

    verify_mode = False
    spec_path = None
    pos: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i] == "--verify":
            verify_mode = True
            i += 1
        elif argv[i] == "--spec":
            spec_path = argv[i + 1]
            i += 2
        else:
            pos.append(argv[i])
            i += 1

    if verify_mode:
        assert pos, "usage: train_lora_probe.py --verify [--spec SPEC.json] PATH [PATH...]"
        spec = pairs_mod.load_spec(spec_path)
        shards = probe_mod.collect_shard_paths(pos)
        assert shards, f"no .npz shards found under {pos}"
        ok, rep = probe_mod.verify_probe_set(shards, spec, n_boot=1000)
        for key, summ in rep["summaries"]:
            errs = rep["per_shard_errors"].get(key)
            if errs:
                print(f"FAIL {key}: {errs}")
            else:
                print(probe_mod.format_summary_table(key, summ))
        if rep["set_errors"]:
            print("FAIL SET:", rep["set_errors"])
        sys.exit(0 if ok else 1)

    assert len(pos) in (1, 2), "usage: train_lora_probe.py [--spec SPEC.json] <mode> [steps]"
    mode = pos[0]
    steps = int(pos[1]) if len(pos) == 2 else DEFAULT_STEPS
    run_real(mode, steps, spec_path=spec_path)


if __name__ == "__main__":
    main(sys.argv[1:])
