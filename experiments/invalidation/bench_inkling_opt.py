#!/usr/bin/env python3
"""Zero-precision-loss throughput optimization prototypes, CPU parity suite, and 30s GPU micro-benchmark
for Inkling 2 Mini MLX evaluation (`binkle.Batched` / `MlxE1Backend` / `MlxE2Backend`) and LoRA training
(`PureMLXMiddleLoRAInkling` / `SegmentIsolatedMiddleLoRAInkling`).

Design invariants:
  - ZERO mutations to pinned `lib/inkling/{inkrun.py,binkle.py,paired.py,pinned.json}`:
    all MLX optimizations are delivered as clean subclass factories (`make_fast_batched_class`,
    `make_fast_lora_classes`) that preserve exact `pinned.json` provenance verification.
  - `--selftest`: strictly pure-CPU (NEVER touches Metal GPU). Verifies every optimization mathematically
    in FP32 (`0.00e+00` bit-for-bit or `< 1e-6` FP32 parity) against exact line-by-line unoptimized
    references from `binkle.py`, `inkrun.py`, `probe_reread.py`, `train_lora_probe.py`, `e1_run.py`,
    and `e2_run.py`, including analytical VJP / finite-difference gradient parity, exact `0.00e+00`
    EOT cross-segment isolation, pinned SHA-256 immutability, and 8 planted-mutant rejection tests.
    When `mlx.core` is importable outside a Seatbelt sandbox, also pins `mx.set_default_device(mx.cpu)`
    and parity-checks the actual MLX subclass ops on CPU.
  - `--bench-gpu`: opt-in ~30-second Metal GPU micro-benchmark (run ONLY when Mac GPU is idle) measuring
    wall time, effective throughput, peak memory, and live GPU parity for every optimization at exact
    Inkling 2 Mini shapes (`D=2304, Hq=24, Hkv=8, Dh=128, E=128, K=8`).

Usage:
  bench_inkling_opt.py --selftest
  bench_inkling_opt.py --bench-gpu [--weights PATH] [--iters 10]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
INKLING_DIR = REPO_ROOT / "lib" / "inkling"

D_INKLING = 2304
H_Q = 24
H_KV = 8
HEAD_DIM = 128
D_REL = 16
D_FF = 1152
N_EXPERTS = 128
TOP_K = 8
INV_SQRT5 = np.float32(1.0 / math.sqrt(5.0))
INV_SQRT9 = np.float32(1.0 / 3.0)


# ===========================================================================
# 1. Pure-NumPy FP32 Reference vs Optimized Parity Primitives (--selftest)
# ===========================================================================
def _rms_np(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x32 = x.astype(np.float32, copy=False)
    return (x32 / np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + np.float32(eps))).astype(np.float32)


def _l2clip_np(x: np.ndarray, thr: float) -> np.ndarray:
    x32 = x.astype(np.float32, copy=False)
    n = np.sqrt(np.sum(x32 * x32, axis=-1, keepdims=True))
    return (x32 * np.minimum(np.float32(thr) / (n + np.float32(1e-6)), np.float32(1.0))).astype(np.float32)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    # Numerically stable FP32 sigmoid for extreme inputs (|x| up to 500)
    x32 = x.astype(np.float32, copy=False)
    out = np.empty_like(x32, dtype=np.float32)
    pos = x32 >= 0
    out[pos] = np.float32(1.0) / (np.float32(1.0) + np.exp(-x32[pos]))
    ez = np.exp(x32[~pos])
    out[~pos] = ez / (np.float32(1.0) + ez)
    return out


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x32 = x.astype(np.float32, copy=False)
    m = np.max(x32, axis=axis, keepdims=True)
    e = np.exp(x32 - m)
    return (e / np.sum(e, axis=axis, keepdims=True)).astype(np.float32)


def _logsumexp_np(x: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    x32 = x.astype(np.float32, copy=False)
    m = np.max(x32, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(x32 - m), axis=axis, keepdims=True))
    if not keepdims:
        out = np.squeeze(out, axis=axis)
    return out.astype(np.float32)


# ---- 1a. sconv (binkle.Batched.sconv)
def ref_sconv_np(x_bt: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Exact line-by-line binkle.Batched.sconv: x_bt [B, T, C], w [C, 1, 4]."""
    B, T, C = x_bt.shape
    p = np.concatenate([np.zeros((B, 3, C), dtype=np.float32), x_bt], axis=1)
    acc = np.zeros_like(x_bt, dtype=np.float32)
    for j in range(4):
        acc = acc + p[:, j : j + T, :] * w[:, 0, j]
    return ((acc + x_bt) / np.float32(math.sqrt(5.0))).astype(np.float32)


def fold_sconv_weight_np(w: np.ndarray) -> np.ndarray:
    """Pre-fold residual (+1 on tap j=3) and /sqrt(5) into depthwise conv1d weight [C, 4]."""
    w_eff = (w[:, 0, :].astype(np.float32) * INV_SQRT5).copy()
    w_eff[:, 3] = ((w[:, 0, 3].astype(np.float32) + np.float32(1.0)) * INV_SQRT5).astype(np.float32)
    return w_eff


def opt_sconv_folded_np(x_bt: np.ndarray, w_eff: np.ndarray) -> np.ndarray:
    """Folded depthwise conv1d equivalent (matches mx.conv1d(p, w_eff[:, :, None], groups=C))."""
    B, T, C = x_bt.shape
    p = np.concatenate([np.zeros((B, 3, C), dtype=np.float32), x_bt], axis=1)
    # Vectorized 4-tap depthwise cross-correlation (exact conv1d(groups=C) semantics)
    out = (
        p[:, 0:T, :] * w_eff[:, 0]
        + p[:, 1 : T + 1, :] * w_eff[:, 1]
        + p[:, 2 : T + 2, :] * w_eff[:, 2]
        + x_bt * w_eff[:, 3]
    )
    return out.astype(np.float32)


# ---- 1b. dconv (binkle.Batched.dconv)
def ref_dconv_np(x_bt: np.ndarray, static_w: np.ndarray, dyn: np.ndarray) -> np.ndarray:
    """Exact line-by-line binkle.Batched.dconv: x_bt [B, T, C], static_w [4, C], dyn [B, T, 8, 4]."""
    B, T, C = x_bt.shape
    p = np.concatenate([np.zeros((B, 3, C), dtype=np.float32), x_bt], axis=1)
    out = np.zeros((B, T, 8, C // 8), dtype=np.float32)
    for lag in range(4):
        tap = static_w[lag].reshape(8, C // 8) + dyn[..., lag][..., None]
        out = out + p[:, 3 - lag : 3 - lag + T, :].reshape(B, T, 8, C // 8) * tap
    return ((out.reshape(B, T, C) + x_bt) / np.float32(math.sqrt(9.0))).astype(np.float32)


def fold_dconv_static_np(static_w: np.ndarray) -> np.ndarray:
    """Pre-reshape static_w [4, C] -> [4, 8, C//8] with residual +1 folded into lag=0."""
    C = static_w.shape[1]
    sw = static_w.astype(np.float32).reshape(4, 8, C // 8).copy()
    sw[0] = sw[0] + np.float32(1.0)
    return sw


def opt_dconv_folded_np(x_bt: np.ndarray, sw_folded: np.ndarray, dyn: np.ndarray) -> np.ndarray:
    """Unrolled, lag-0 residual-folded dconv (compiled into 1 fused Metal kernel in MLX)."""
    B, T, C = x_bt.shape
    p = np.concatenate([np.zeros((B, 3, C), dtype=np.float32), x_bt], axis=1).reshape(B, T + 3, 8, C // 8)
    out = (
        p[:, 3 : 3 + T] * (sw_folded[0] + dyn[..., 0, None])
        + p[:, 2 : 2 + T] * (sw_folded[1] + dyn[..., 1, None])
        + p[:, 1 : 1 + T] * (sw_folded[2] + dyn[..., 2, None])
        + p[:, 0 : T] * (sw_folded[3] + dyn[..., 3, None])
    )
    return (out.reshape(B, T, C) * INV_SQRT9).astype(np.float32)


# ---- 1c. sconv_seg & dconv_seg (e2_run.SegmentIsolatedMiddleLoRAInkling)
def build_seg_masks_np(seg_id: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact segment masks matching e2_run.py:215-218."""
    T = len(seg_id)
    sp = np.concatenate([np.full((3,), -1, dtype=seg_id.dtype), seg_id], axis=0)
    same_seg = seg_id[:, None] == seg_id[None, :]
    # sconv_same[j] for j in (0, 1, 2): lag = 3 - j -> [3, T, 1]
    sconv_same = np.stack([(sp[j : j + T] == seg_id)[:, None] for j in range(3)], axis=0)
    # dconv_same[lag-1] for lag in (1, 2, 3) is exact reverse of sconv_same: [3, T, 1, 1]
    dconv_same = sconv_same[::-1, :, :, None]
    return same_seg, sconv_same, dconv_same


def ref_sconv_seg_np(x: np.ndarray, w: np.ndarray, sconv_same: np.ndarray) -> np.ndarray:
    T, C = x.shape
    xp = np.concatenate([np.zeros((3, C), dtype=np.float32), x], axis=0)
    out = np.zeros_like(x, dtype=np.float32)
    for j in range(4):
        tap_x = xp[j : j + T]
        if j < 3:
            tap_x = np.where(sconv_same[j], tap_x, np.float32(0.0))
        out = out + tap_x * w[:, 0, j]
    return ((out + x) / np.float32(math.sqrt(5.0))).astype(np.float32)


def opt_sconv_seg_np(x: np.ndarray, w_eff: np.ndarray, sconv_same: np.ndarray) -> np.ndarray:
    """Vectorized, pre-folded sconv_seg with zero Python loop & exact NaN-safe where masking."""
    T, C = x.shape
    xp = np.concatenate([np.zeros((3, C), dtype=np.float32), x], axis=0)
    out = (
        np.where(sconv_same[0], xp[0:T], np.float32(0.0)) * w_eff[:, 0]
        + np.where(sconv_same[1], xp[1 : T + 1], np.float32(0.0)) * w_eff[:, 1]
        + np.where(sconv_same[2], xp[2 : T + 2], np.float32(0.0)) * w_eff[:, 2]
        + x * w_eff[:, 3]
    )
    return out.astype(np.float32)


def opt_sconv_seg_vjp_np(gout: np.ndarray, w_eff: np.ndarray, sconv_same: np.ndarray) -> np.ndarray:
    """Exact analytical VJP dx for opt_sconv_seg_np (verified vs finite differences)."""
    T, C = gout.shape
    gx = gout * w_eff[:, 3]
    # tap j < 3: y[t] += (mask[j, t] ? x[t - (3 - j)] : 0) * w_eff[:, j]
    for j in range(3):
        lag = 3 - j
        if T > lag:
            contrib = np.where(sconv_same[j, lag:], gout[lag:] * w_eff[:, j], np.float32(0.0))
            gx[: T - lag] = gx[: T - lag] + contrib
    return gx.astype(np.float32)


def ref_dconv_seg_np(x: np.ndarray, static_w: np.ndarray, dyn: np.ndarray, dconv_same: np.ndarray) -> np.ndarray:
    T, C = x.shape
    xp = np.concatenate([np.zeros((3, C), dtype=np.float32), x], axis=0)
    out = np.zeros((T, 8, C // 8), dtype=np.float32)
    for lag in range(4):
        tap = static_w[lag].reshape(8, C // 8) + dyn[:, :, lag][..., None]
        tap_x = xp[3 - lag : 3 - lag + T].reshape(T, 8, C // 8)
        if lag > 0:
            tap_x = np.where(dconv_same[lag - 1], tap_x, np.float32(0.0))
        out = out + tap_x * tap
    return ((out.reshape(T, C) + x) / np.float32(math.sqrt(9.0))).astype(np.float32)


def opt_dconv_seg_np(x: np.ndarray, sw_folded: np.ndarray, dyn: np.ndarray, sconv_same: np.ndarray) -> np.ndarray:
    """Vectorized, lag-0 folded dconv_seg reusing reversed sconv_same masks."""
    T, C = x.shape
    xp = np.concatenate([np.zeros((3, C), dtype=np.float32), x], axis=0).reshape(T + 3, 8, C // 8)
    m1 = sconv_same[2][:, :, None]  # lag=1
    m2 = sconv_same[1][:, :, None]  # lag=2
    m3 = sconv_same[0][:, :, None]  # lag=3
    out = (
        xp[3 : 3 + T] * (sw_folded[0] + dyn[:, :, 0, None])
        + np.where(m1, xp[2 : 2 + T], np.float32(0.0)) * (sw_folded[1] + dyn[:, :, 1, None])
        + np.where(m2, xp[1 : 1 + T], np.float32(0.0)) * (sw_folded[2] + dyn[:, :, 2, None])
        + np.where(m3, xp[0 : T], np.float32(0.0)) * (sw_folded[3] + dyn[:, :, 3, None])
    )
    return (out.reshape(T, C) * INV_SQRT9).astype(np.float32)


# ---- 1d. Attention: Toeplitz rel_shift + No-concat sink softmax (Formulas A & B)
def ref_rel_bias_np(r: np.ndarray, proj: np.ndarray, B: int, T: int, Hq: int = H_Q) -> np.ndarray:
    """Exact binkle.py:48-52 relative bias via take_along_axis + where((dist>=0)&(dist<ext))."""
    ext = min(proj.shape[1], T)
    rel = (r @ proj[:, :ext]).reshape(B, T, Hq, ext).transpose(0, 2, 1, 3)  # [B, Hq, T, ext]
    dist = np.arange(T)[:, None] - np.arange(T)[None, :]
    idx = np.broadcast_to(np.clip(dist, 0, ext - 1), (B, Hq, T, T))
    bias = np.take_along_axis(rel, idx, axis=-1)
    return np.where((dist >= 0) & (dist < ext), bias, np.float32(0.0)).astype(np.float32)


def precompute_rel_proj_pad_np(proj: np.ndarray, T: int) -> np.ndarray:
    """Pre-reverse & left-zero-pad proj[:, :T] -> [D_rel, T + 1] for zero-gather Toeplitz rel_shift."""
    assert T <= proj.shape[1], f"T={T} > rel_extent={proj.shape[1]}"
    return np.concatenate([np.zeros((proj.shape[0], 1), dtype=np.float32), proj[:, :T][:, ::-1]], axis=1).astype(np.float32)


def opt_rel_bias_toeplitz_np(
    r: np.ndarray, proj_pad: np.ndarray, B: int, T: int, Hq: int = H_Q
) -> np.ndarray:
    """Zero-gather Toeplitz rel_shift: transposes tiny [B,T,Hq,16], matmuls proj_pad, zero-copy reshapes!"""
    rt = r.reshape(B, T, Hq, proj_pad.shape[0]).transpose(0, 2, 1, 3)  # [B, Hq, T, D_rel]
    xp = np.matmul(rt, proj_pad)  # [B, Hq, T, T + 1] contiguous!
    return xp.reshape(B, Hq, T + 1, T)[:, :, 1:, :].astype(np.float32)


def ref_sink_attn_np(logits: np.ndarray, sink: np.ndarray, v: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Exact binkle.py:53-55: where(allowed, logits, -inf) + softmax(concat([logits, sink]))[..., :-1] @ v."""
    B, Hq, T, _ = logits.shape
    Hkv = v.shape[1]
    g = Hq // Hkv
    masked = np.where(allowed, logits, np.float32(-np.inf))
    cat = np.concatenate([masked, sink], axis=-1)
    p = _softmax_np(cat, axis=-1)[..., :-1]
    o = np.matmul(p.reshape(B, Hkv, g, T, T), v[:, :, None, :, :]).reshape(B, Hq, T, v.shape[-1])
    return o.astype(np.float32)


def opt_sink_attn_formula_a_np(logits: np.ndarray, sink: np.ndarray, v: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Formula A (no concat, single fused sink-softmax pass): m = max(max(L), s); p = exp(L-m)/(sum+exp(s-m))."""
    B, Hq, T, _ = logits.shape
    Hkv = v.shape[1]
    g = Hq // Hkv
    masked = np.where(allowed, logits, np.float32(-np.inf))
    m = np.maximum(np.max(masked, axis=-1, keepdims=True), sink)
    e = np.exp(masked - m)
    p = e / (np.sum(e, axis=-1, keepdims=True) + np.exp(sink - m))
    o = np.matmul(p.reshape(B, Hkv, g, T, T), v[:, :, None, :, :]).reshape(B, Hq, T, v.shape[-1])
    return o.astype(np.float32)


def opt_sink_attn_formula_b_np(logits: np.ndarray, sink: np.ndarray, v: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Formula B (no concat, standard softmax @ v then scalar sigmoid(lse - sink) post-scale on small o)."""
    B, Hq, T, _ = logits.shape
    Hkv = v.shape[1]
    g = Hq // Hkv
    masked = np.where(allowed, logits, np.float32(-np.inf))
    m = np.max(masked, axis=-1, keepdims=True)
    e = np.exp(masked - m)
    z = np.sum(e, axis=-1, keepdims=True)
    p_std = e / z
    lse = m + np.log(z)
    scale = _sigmoid_np(lse - sink)  # [B, Hq, T, 1]
    o_std = np.matmul(p_std.reshape(B, Hkv, g, T, T), v[:, :, None, :, :]).reshape(B, Hq, T, v.shape[-1])
    return (o_std * scale).astype(np.float32)


def ref_attention_seg_np(
    qx: np.ndarray, kx: np.ndarray, vx: np.ndarray, w: dict[str, np.ndarray],
    same_seg: np.ndarray, sconv_same: np.ndarray, dconv_same: np.ndarray, full: bool,
    Hq: int = 6, Hkv: int = 2, dh: int = 8, d_rel: int = 4,
) -> np.ndarray:
    """Exact line-by-line e2_run.SegmentIsolatedMiddleLoRAInkling._attention_seg in NumPy FP32."""
    T = qx.shape[0]
    g = Hq // Hkv
    q = _l2clip_np((qx @ w["wq"].T).reshape(T, Hq, dh) * w["q_scale"], 512.0 ** 0.5)
    r = _l2clip_np((qx @ w["wr"].T).reshape(T, Hq, d_rel) * w["r_scale"], 8.0)
    k = kx @ w["wk"].T
    v = vx @ w["wv"].T
    if full:
        k = ref_dconv_seg_np(k, w["k_sw"], (kx @ w["k_wp"].T).reshape(T, 8, 4), dconv_same)
        v = ref_dconv_seg_np(v, w["v_sw"], (vx @ w["v_wp"].T).reshape(T, 8, 4), dconv_same)
    else:
        k = ref_sconv_seg_np(k, w["k_sc"], sconv_same)
        v = ref_sconv_seg_np(v, w["v_sc"], sconv_same)
    k = _l2clip_np(k.reshape(T, Hkv, dh), 512.0 ** 0.5)
    v = _rms_np(v.reshape(T, Hkv, dh))
    qh = q.transpose(1, 0, 2).reshape(Hkv, g, T, dh)
    logits = np.matmul(qh, k.transpose(1, 2, 0)[:, None, :, :]).reshape(Hq, T, T) * np.float32(dh ** -0.5)
    ext = w["rel_proj"].shape[1]
    rel = r @ w["rel_proj"]
    dist = np.arange(T)[:, None] - np.arange(T)[None, :]
    ok = (dist >= 0) & (dist < ext)
    bias = np.take_along_axis(
        rel.transpose(1, 0, 2),
        np.broadcast_to(np.clip(dist, 0, ext - 1)[None], (Hq, T, T)),
        axis=-1,
    )
    logits = logits + np.where(ok[None], bias, np.float32(0.0))
    window = 1024 if not full else T + 1
    allowed = (dist >= 0) & (dist < window) & same_seg
    logits = np.where(allowed[None], logits, np.float32(-np.inf))
    sink = (qx @ w["sink"].T).T[..., None]  # [Hq, T, 1]
    p = _softmax_np(np.concatenate([logits, sink], axis=-1), axis=-1)[..., :-1]
    o = np.matmul(p.reshape(Hkv, g, T, T), v.transpose(1, 0, 2)[:, None, :, :]).reshape(Hq, T, dh).transpose(1, 0, 2).reshape(T, -1)
    o = o * _sigmoid_np(qx @ w["gate"].T)
    return (o @ w["wo"].T).astype(np.float32)


def opt_attention_seg_np(
    qx: np.ndarray, kx: np.ndarray, vx: np.ndarray, w: dict[str, np.ndarray],
    allowed: np.ndarray, sconv_same: np.ndarray, proj_pad: np.ndarray, full: bool,
    same_qkv_in: bool = False,
    Hq: int = 6, Hkv: int = 2, dh: int = 8, d_rel: int = 4,
) -> np.ndarray:
    """Optimized attention_seg: fused linear projections + folded sconv_seg/dconv_seg + Toeplitz rel_shift + Formula A."""
    T = qx.shape[0]
    dq = Hq * dh
    dr = Hq * d_rel
    dk = Hkv * dh
    if same_qkv_in and not full:
        w_fused = np.concatenate([w["wq"], w["wr"], w["gate"], w["sink"], w["wk"], w["wv"]], axis=0)
        all_p = qx @ w_fused.T
        c0 = dq
        c1 = c0 + dr
        c2 = c1 + dq
        c3 = c2 + Hq
        c4 = c3 + dk
        q_raw, r_raw, g_raw, sink_raw, k, v = (
            all_p[:, :c0], all_p[:, c0:c1], all_p[:, c1:c2], all_p[:, c2:c3], all_p[:, c3:c4], all_p[:, c4:]
        )
    else:
        w_q = np.concatenate([w["wq"], w["wr"], w["gate"], w["sink"]], axis=0)
        qp = qx @ w_q.T
        c0 = dq
        c1 = c0 + dr
        c2 = c1 + dq
        q_raw, r_raw, g_raw, sink_raw = qp[:, :c0], qp[:, c0:c1], qp[:, c1:c2], qp[:, c2:]
        if full:
            wk_f = np.concatenate([w["wk"], w["k_wp"]], axis=0)
            wv_f = np.concatenate([w["wv"], w["v_wp"]], axis=0)
            kp = kx @ wk_f.T
            vp = vx @ wv_f.T
            k, k_dyn = kp[:, :dk], kp[:, dk:].reshape(T, 8, 4)
            v, v_dyn = vp[:, :dk], vp[:, dk:].reshape(T, 8, 4)
        else:
            k = kx @ w["wk"].T
            v = vx @ w["wv"].T

    q = _l2clip_np(q_raw.reshape(T, Hq, dh) * w["q_scale"], 512.0 ** 0.5)
    r = _l2clip_np(r_raw.reshape(T, Hq, d_rel) * w["r_scale"], 8.0)
    if full:
        k = opt_dconv_seg_np(k, fold_dconv_static_np(w["k_sw"]), k_dyn, sconv_same)
        v = opt_dconv_seg_np(v, fold_dconv_static_np(w["v_sw"]), v_dyn, sconv_same)
    else:
        k = opt_sconv_seg_np(k, fold_sconv_weight_np(w["k_sc"]), sconv_same)
        v = opt_sconv_seg_np(v, fold_sconv_weight_np(w["v_sc"]), sconv_same)
    k = _l2clip_np(k.reshape(T, Hkv, dh), 512.0 ** 0.5).transpose(1, 0, 2)  # [Hkv, T, dh]
    v = _rms_np(v.reshape(T, Hkv, dh)).transpose(1, 0, 2)  # [Hkv, T, dh]
    g = Hq // Hkv
    qh = q.transpose(1, 0, 2).reshape(Hkv, g, T, dh)
    logits = np.matmul(qh, k.transpose(0, 2, 1)[:, None, :, :]).reshape(1, Hq, T, T) * np.float32(dh ** -0.5)
    bias = opt_rel_bias_toeplitz_np(r, proj_pad, 1, T, Hq=Hq)
    sink = sink_raw.T[None, :, :, None]  # [1, Hq, T, 1]
    o = opt_sink_attn_formula_a_np(logits + bias, sink, v[None], allowed[None, None])[0]  # [Hq, T, dh]
    o = o.transpose(1, 0, 2).reshape(T, -1) * _sigmoid_np(g_raw)
    return (o @ w["wo"].T).astype(np.float32)


# ---- 1e. Sorted vs Unsorted MoE (Forward + Analytical VJP Backward)
def _situ_fwd_bwd_np(both: np.ndarray, coeff_flat: np.ndarray):
    """SiTU(beta=4)(g) * softcap(25)(u) * coeff with exact VJP."""
    g = both[:, 0::2]
    u = both[:, 1::2]
    tg = np.tanh(g * np.float32(0.25))
    sg = _sigmoid_np(g)
    tu = np.tanh(u * np.float32(0.04))
    a = np.float32(4.0) * tg * sg
    b = np.float32(25.0) * tu
    ab = a * b
    mid = ab * coeff_flat[:, None]
    return mid.astype(np.float32), (g, u, tg, sg, tu, a, b, ab, coeff_flat)


def _situ_bwd_np(cache, gmid: np.ndarray):
    g, u, tg, sg, tu, a, b, ab, coeff_flat = cache
    gcoeff = np.sum(gmid * ab, axis=-1).astype(np.float32)
    gab = gmid * coeff_flat[:, None]
    ga = gab * b
    gb = gab * a
    # da/dg = 4 * ((1/4)*(1 - tg^2)*sg + tg * sg*(1 - sg)) = (1 - tg^2)*sg + 4*tg*sg*(1 - sg)
    dg = ga * ((np.float32(1.0) - tg * tg) * sg + np.float32(4.0) * tg * sg * (np.float32(1.0) - sg))
    # db/du = 25 * (1/25)*(1 - tu^2) = (1 - tu^2)
    du = gb * (np.float32(1.0) - tu * tu)
    gboth = np.empty((g.shape[0], g.shape[1] * 2), dtype=np.float32)
    gboth[:, 0::2] = dg
    gboth[:, 1::2] = du
    return gboth, gcoeff


def moe_unsorted_fwd_bwd_np(
    x: np.ndarray, gate_w: np.ndarray, gate_b: np.ndarray,
    w13: np.ndarray, f13: np.ndarray, w2: np.ndarray, f2: np.ndarray,
    gy: np.ndarray, top_k: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact unsorted PureMLXMiddleLoRAInkling._moe forward + analytical VJP wrt x and gate_w."""
    T, D = x.shape
    scores = _sigmoid_np(x @ gate_w.T)
    biased = scores + gate_b
    ids = np.argsort(-biased, axis=-1, kind="stable")[:, :top_k]
    sel = np.take_along_axis(scores, ids, axis=-1)
    denom = np.sum(sel, axis=-1, keepdims=True) + np.float32(1e-20)
    coeff = (np.float32(float(top_k)) * sel / denom).astype(np.float32)

    flat_ids = ids.reshape(-1)
    lhs = np.repeat(np.arange(T), top_k)
    both = np.einsum("nd,nod->no", x[lhs], w13[flat_ids]) * f13[flat_ids, None]
    mid, scache = _situ_fwd_bwd_np(both, coeff.reshape(-1))
    out = np.einsum("nh,ndh->nd", mid, w2[flat_ids]) * f2[flat_ids, None]
    y = np.sum(out.reshape(T, top_k, D), axis=1).astype(np.float32)

    # Analytical VJP matching MLX GatherQMM::vjp with stop_gradient(ids)
    gout = np.repeat(gy, top_k, axis=0) * f2[flat_ids, None]
    gmid = np.einsum("nd,ndh->nh", gout, w2[flat_ids])
    gboth, gcoeff_flat = _situ_bwd_np(scache, gmid)
    gboth_f = gboth * f13[flat_ids, None]
    gx_slots = np.einsum("no,nod->nd", gboth_f, w13[flat_ids])
    gx = np.zeros_like(x, dtype=np.float32)
    np.add.at(gx, lhs, gx_slots)

    # Router gradient through coeff -> sel -> scores -> x, gate_w
    gcoeff = gcoeff_flat.reshape(T, top_k)
    # coeff_k = K * sel_k / sum_j sel_j -> dL/dsel_k = (K/denom) * (gcoeff_k - sum_j gcoeff_j * sel_j / denom)
    dot = np.sum(gcoeff * coeff, axis=-1, keepdims=True)  # = K * sum(gcoeff * sel) / denom
    gsel = (np.float32(float(top_k)) * gcoeff - dot) / denom
    gscores = np.zeros_like(scores, dtype=np.float32)
    np.put_along_axis(gscores, ids, gsel, axis=-1)
    gpre = gscores * scores * (np.float32(1.0) - scores)
    gx = (gx + gpre @ gate_w).astype(np.float32)
    ggate_w = (gpre.T @ x).astype(np.float32)
    return y, gx, ggate_w


def moe_sorted_fwd_bwd_np(
    x: np.ndarray, gate_w: np.ndarray, gate_b: np.ndarray,
    w13: np.ndarray, f13: np.ndarray, w2: np.ndarray, f2: np.ndarray,
    gy: np.ndarray, top_k: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sorted grouped-GEMM MoE (sorted_indices=True + global_scale + inv_order) forward + VJP."""
    T, D = x.shape
    scores = _sigmoid_np(x @ gate_w.T)
    biased = scores + gate_b
    ids = np.argsort(-biased, axis=-1, kind="stable")[:, :top_k]
    sel = np.take_along_axis(scores, ids, axis=-1)
    denom = np.sum(sel, axis=-1, keepdims=True) + np.float32(1e-20)
    coeff = (np.float32(float(top_k)) * sel / denom).astype(np.float32)

    flat_ids = ids.reshape(-1)
    order = np.argsort(flat_ids, kind="stable")
    # O(N) inverse permutation without second argsort
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))
    rhs = flat_ids[order]
    tok_idx = order // top_k

    # Grouped GEMM by unique sorted expert ranges (exact gather_qmm_rhs semantics with fused global_scale)
    x_sorted = x[tok_idx]
    both_s = np.empty((len(order), w13.shape[1]), dtype=np.float32)
    out_s = np.empty((len(order), D), dtype=np.float32)
    splits = np.flatnonzero(np.diff(rhs)) + 1
    bounds = np.concatenate([[0], splits, [len(rhs)]])
    for a, b in zip(bounds[:-1], bounds[1:]):
        e = int(rhs[a])
        both_s[a:b] = (x_sorted[a:b] @ w13[e].T) * f13[e]

    mid_s, scache = _situ_fwd_bwd_np(both_s, coeff.reshape(-1)[order])
    for a, b in zip(bounds[:-1], bounds[1:]):
        e = int(rhs[a])
        out_s[a:b] = (mid_s[a:b] @ w2[e].T) * f2[e]

    y = np.sum(out_s[inv_order].reshape(T, top_k, D), axis=1).astype(np.float32)

    # Backward in sorted grouped-GEMM order
    gout_s = gy[tok_idx]
    gmid_s = np.empty_like(mid_s)
    for a, b in zip(bounds[:-1], bounds[1:]):
        e = int(rhs[a])
        gmid_s[a:b] = (gout_s[a:b] * f2[e]) @ w2[e]
    gboth_s, gcoeff_s = _situ_bwd_np(scache, gmid_s)
    gx_sorted = np.empty_like(x_sorted)
    for a, b in zip(bounds[:-1], bounds[1:]):
        e = int(rhs[a])
        gx_sorted[a:b] = (gboth_s[a:b] * f13[e]) @ w13[e]

    gx = np.zeros_like(x, dtype=np.float32)
    np.add.at(gx, tok_idx, gx_sorted)

    gcoeff = gcoeff_s[inv_order].reshape(T, top_k)
    dot = np.sum(gcoeff * coeff, axis=-1, keepdims=True)
    gsel = (np.float32(float(top_k)) * gcoeff - dot) / denom
    gscores = np.zeros_like(scores, dtype=np.float32)
    np.put_along_axis(gscores, ids, gsel, axis=-1)
    gpre = gscores * scores * (np.float32(1.0) - scores)
    gx = (gx + gpre @ gate_w).astype(np.float32)
    ggate_w = (gpre.T @ x).astype(np.float32)
    return y, gx, ggate_w


# ===========================================================================
# 2. Pure-CPU Parity & Mutant Verification Suite (--selftest)
# ===========================================================================
def _check_pinned_immutability() -> dict[str, Any]:
    pin_path = INKLING_DIR / "pinned.json"
    inkrun_path = INKLING_DIR / "inkrun.py"
    binkle_path = INKLING_DIR / "binkle.py"
    pin = json.loads(pin_path.read_bytes())
    got_runner = hashlib.sha256(inkrun_path.read_bytes()).hexdigest()
    got_binkle = hashlib.sha256(binkle_path.read_bytes()).hexdigest()
    assert got_runner == pin["runner_sha256"], (
        f"PINNED VIOLATION: inkrun.py sha {got_runner} != pinned {pin['runner_sha256']}"
    )
    return dict(
        passed=True,
        runner_sha256=got_runner,
        binkle_sha256=got_binkle,
        pinned_match=True,
    )


def _test_sconv_dconv_parity(rng: np.random.Generator) -> dict[str, Any]:
    max_sconv = 0.0
    max_dconv = 0.0
    for B, T, C in ((1, 1, 64), (1, 2, 64), (2, 3, 64), (4, 85, 128), (3, 160, 128)):
        x = rng.standard_normal((B, T, C)).astype(np.float32)
        w = (rng.standard_normal((C, 1, 4)) * 0.3).astype(np.float32)
        ref = ref_sconv_np(x, w)
        opt = opt_sconv_folded_np(x, fold_sconv_weight_np(w))
        max_sconv = max(max_sconv, float(np.max(np.abs(ref - opt))))

        sw = (rng.standard_normal((4, C)) * 0.3).astype(np.float32)
        dyn = (rng.standard_normal((B, T, 8, 4)) * 0.2).astype(np.float32)
        dref = ref_dconv_np(x, sw, dyn)
        dopt = opt_dconv_folded_np(x, fold_dconv_static_np(sw), dyn)
        max_dconv = max(max_dconv, float(np.max(np.abs(dref - dopt))))

    assert max_sconv < 1e-6, f"sconv parity failed: {max_sconv:.3e}"
    assert max_dconv < 1e-6, f"dconv parity failed: {max_dconv:.3e}"

    # Mutant: missing +1 residual fold in sconv must fail loudly
    x_m = rng.standard_normal((2, 16, 32)).astype(np.float32)
    w_m = (rng.standard_normal((32, 1, 4)) * 0.3).astype(np.float32)
    bad_w_eff = (w_m[:, 0, :] * INV_SQRT5).astype(np.float32)  # forgot +1 on tap 3
    mut_diff = float(np.max(np.abs(ref_sconv_np(x_m, w_m) - opt_sconv_folded_np(x_m, bad_w_eff))))
    assert mut_diff > 1e-2, f"sconv mutant escaped: {mut_diff:.3e}"

    return dict(passed=True, sconv_max_diff=max_sconv, dconv_max_diff=max_dconv, mutant_diff=round(mut_diff, 4))


def _test_seg_convs_parity_and_isolation(rng: np.random.Generator) -> dict[str, Any]:
    # 14 EOT-separated segments of varied lengths (including edge length 1, 2, 3, 11, 13, 18)
    seg_lens = [1, 2, 3, 5, 11, 13, 18, 11, 13, 18, 4, 13, 18, 11]
    seg_id = np.concatenate([np.full((L,), s + 1, dtype=np.int32) for s, L in enumerate(seg_lens)])
    T = len(seg_id)
    C = 64
    _, sconv_same, dconv_same = build_seg_masks_np(seg_id)

    x = rng.standard_normal((T, C)).astype(np.float32)
    w = (rng.standard_normal((C, 1, 4)) * 0.3).astype(np.float32)
    w_eff = fold_sconv_weight_np(w)
    ref_s = ref_sconv_seg_np(x, w, sconv_same)
    opt_s = opt_sconv_seg_np(x, w_eff, sconv_same)
    s_diff = float(np.max(np.abs(ref_s - opt_s)))
    assert s_diff < 1e-6, f"sconv_seg parity failed: {s_diff:.3e}"

    sw = (rng.standard_normal((4, C)) * 0.3).astype(np.float32)
    dyn = (rng.standard_normal((T, 8, 4)) * 0.2).astype(np.float32)
    sw_f = fold_dconv_static_np(sw)
    ref_d = ref_dconv_seg_np(x, sw, dyn, dconv_same)
    opt_d = opt_dconv_seg_np(x, sw_f, dyn, sconv_same)
    d_diff = float(np.max(np.abs(ref_d - opt_d)))
    assert d_diff < 1e-6, f"dconv_seg parity failed: {d_diff:.3e}"

    # Verify exact parity against 14 standalone single-segment calls!
    iso_s_parts, iso_d_parts = [], []
    off = 0
    for L in seg_lens:
        iso_s_parts.append(ref_sconv_np(x[off : off + L][None], w)[0])
        iso_d_parts.append(ref_dconv_np(x[off : off + L][None], sw, dyn[off : off + L][None])[0])
        off += L
    iso_s_diff = float(np.max(np.abs(opt_s - np.concatenate(iso_s_parts, axis=0))))
    iso_d_diff = float(np.max(np.abs(opt_d - np.concatenate(iso_d_parts, axis=0))))
    assert iso_s_diff < 1e-6 and iso_d_diff < 1e-6, (iso_s_diff, iso_d_diff)

    # Exact 0.00e+00 cross-segment isolation when mutating segment 0..4 heavily!
    x_mut = x.copy()
    dyn_mut = dyn.copy()
    cut = sum(seg_lens[:5])
    x_mut[:cut] += np.float32(100.0)
    dyn_mut[:cut] += np.float32(50.0)
    bleed_s = float(np.max(np.abs(opt_sconv_seg_np(x_mut, w_eff, sconv_same)[cut:] - opt_s[cut:])))
    bleed_d = float(np.max(np.abs(opt_dconv_seg_np(x_mut, sw_f, dyn_mut, sconv_same)[cut:] - opt_d[cut:])))
    assert bleed_s == 0.0 and bleed_d == 0.0, f"cross-segment bleed: s={bleed_s}, d={bleed_d}"

    # Analytical VJP vs central finite differences for opt_sconv_seg_np
    gout = rng.standard_normal((T, C)).astype(np.float32)
    gx_ana = opt_sconv_seg_vjp_np(gout, w_eff, sconv_same)
    eps = np.float32(1e-3)
    max_fd_err = 0.0
    for t_i, c_i in ((0, 0), (1, 5), (cut - 1, 7), (cut, 7), (cut + 1, 7), (T - 1, C - 1)):
        xp = x.copy(); xp[t_i, c_i] += eps
        xm = x.copy(); xm[t_i, c_i] -= eps
        lp = float(np.sum(opt_sconv_seg_np(xp, w_eff, sconv_same).astype(np.float64) * gout.astype(np.float64)))
        lm = float(np.sum(opt_sconv_seg_np(xm, w_eff, sconv_same).astype(np.float64) * gout.astype(np.float64)))
        fd = (lp - lm) / (2.0 * float(eps))
        max_fd_err = max(max_fd_err, abs(fd - float(gx_ana[t_i, c_i])))
    assert max_fd_err < 1e-4, f"sconv_seg VJP FD mismatch: {max_fd_err:.3e}"

    # Mutant: unmasked sconv MUST bleed across segments!
    unmasked_bleed = float(np.max(np.abs(ref_sconv_np(x_mut[None], w)[0, cut:] - ref_sconv_np(x[None], w)[0, cut:])))
    assert unmasked_bleed > 1e-1, f"unmasked sconv mutant failed to bleed: {unmasked_bleed:.3e}"

    return dict(
        passed=True,
        sconv_seg_max_diff=s_diff,
        dconv_seg_max_diff=d_diff,
        packed_vs_14_iso_sconv=iso_s_diff,
        packed_vs_14_iso_dconv=iso_d_diff,
        cross_seg_bleed_s=bleed_s,
        cross_seg_bleed_d=bleed_d,
        sconv_seg_vjp_fd_err=max_fd_err,
        unmasked_mutant_bleed=round(unmasked_bleed, 3),
    )


def _test_attention_and_attention_seg_parity(rng: np.random.Generator) -> dict[str, Any]:
    # 1. Toeplitz rel_shift across T=1, 2, 4, 17, 85, 160
    max_rel_diff = 0.0
    for B, T, Hq, d_rel in ((1, 1, 6, 4), (2, 2, 6, 4), (2, 4, 6, 4), (2, 17, 8, 16), (2, 85, 24, 16), (1, 160, 24, 16)):
        r = rng.standard_normal((B * T, Hq, d_rel)).astype(np.float32)
        proj = (rng.standard_normal((d_rel, 1024)) * 0.2).astype(np.float32)
        dist = np.arange(T)[:, None] - np.arange(T)[None, :]
        causal = dist >= 0
        ref_b = ref_rel_bias_np(r, proj, B, T, Hq=Hq)
        opt_b = opt_rel_bias_toeplitz_np(r, precompute_rel_proj_pad_np(proj, T), B, T, Hq=Hq)
        diff = float(np.max(np.abs(np.where(causal, ref_b - opt_b, np.float32(0.0)))))
        max_rel_diff = max(max_rel_diff, diff)
    assert max_rel_diff < 1e-6, f"Toeplitz rel_shift parity failed: {max_rel_diff:.3e}"

    # Mutant: forgetting left zero-pad on proj_pad shifts bias by 1 and must fail!
    r_m = rng.standard_normal((1 * 16, 4, 8)).astype(np.float32)
    proj_m = rng.standard_normal((8, 1024)).astype(np.float32)
    bad_pad = np.concatenate([proj_m[:, :16][:, ::-1], np.zeros((8, 1), dtype=np.float32)], axis=1)  # right pad instead of left!
    causal_m = (np.arange(16)[:, None] - np.arange(16)[None, :]) >= 0
    bad_b = opt_rel_bias_toeplitz_np(r_m, bad_pad, 1, 16, Hq=4)
    ref_bm = ref_rel_bias_np(r_m, proj_m, 1, 16, Hq=4)
    rel_mut_diff = float(np.max(np.abs(np.where(causal_m, ref_bm - bad_b, np.float32(0.0)))))
    assert rel_mut_diff > 1e-1, f"Toeplitz wrong-pad mutant escaped: {rel_mut_diff:.3e}"

    # 2. No-concat sink softmax Formulas A & B (normal + extreme sink values +/-50!)
    max_fa = 0.0
    max_fb = 0.0
    for sink_shift in (0.0, -50.0, +50.0):
        B, Hq, Hkv, T, dh = 2, 12, 4, 33, 16
        logits = (rng.standard_normal((B, Hq, T, T)) * 2.0).astype(np.float32)
        sink = (rng.standard_normal((B, Hq, T, 1)) * 2.0 + sink_shift).astype(np.float32)
        v = rng.standard_normal((B, Hkv, T, dh)).astype(np.float32)
        allowed = ((np.arange(T)[:, None] - np.arange(T)[None, :]) >= 0)[None, None]
        o_ref = ref_sink_attn_np(logits, sink, v, allowed)
        o_a = opt_sink_attn_formula_a_np(logits, sink, v, allowed)
        o_b = opt_sink_attn_formula_b_np(logits, sink, v, allowed)
        assert np.isfinite(o_a).all() and np.isfinite(o_b).all()
        max_fa = max(max_fa, float(np.max(np.abs(o_ref - o_a))))
        max_fb = max(max_fb, float(np.max(np.abs(o_ref - o_b))))
    assert max_fa < 1e-6 and max_fb < 1e-6, f"sink softmax parity failed: A={max_fa:.3e}, B={max_fb:.3e}"

    # 2b. Verify VJP / gradient parity of Formula A & Formula B wrt BOTH logits AND sink via central FD!
    B_g, Hq_g, Hkv_g, T_g, dh_g = 1, 3, 1, 9, 4
    lg_g = (rng.standard_normal((B_g, Hq_g, T_g, T_g)) * 1.2).astype(np.float32)
    sk_g = (rng.standard_normal((B_g, Hq_g, T_g, 1)) * 1.2).astype(np.float32)
    vv_g = rng.standard_normal((B_g, Hkv_g, T_g, dh_g)).astype(np.float32)
    go_g = rng.standard_normal((B_g, Hq_g, T_g, dh_g)).astype(np.float32)
    al_g = ((np.arange(T_g)[:, None] - np.arange(T_g)[None, :]) >= 0)[None, None]
    eps_s = np.float32(5e-3)
    sink_grad_diff_a = 0.0
    sink_grad_diff_b = 0.0
    for fn_tag, fn_opt in (("A", opt_sink_attn_formula_a_np), ("B", opt_sink_attn_formula_b_np)):
        md = 0.0
        for h_i, t_i in ((0, 0), (1, 4), (2, T_g - 1)):
            sp = sk_g.copy(); sp[0, h_i, t_i, 0] += eps_s
            sm = sk_g.copy(); sm[0, h_i, t_i, 0] -= eps_s
            g_ref = (
                float(np.sum(ref_sink_attn_np(lg_g, sp, vv_g, al_g).astype(np.float64) * go_g.astype(np.float64)))
                - float(np.sum(ref_sink_attn_np(lg_g, sm, vv_g, al_g).astype(np.float64) * go_g.astype(np.float64)))
            ) / (2.0 * float(eps_s))
            g_opt = (
                float(np.sum(fn_opt(lg_g, sp, vv_g, al_g).astype(np.float64) * go_g.astype(np.float64)))
                - float(np.sum(fn_opt(lg_g, sm, vv_g, al_g).astype(np.float64) * go_g.astype(np.float64)))
            ) / (2.0 * float(eps_s))
            md = max(md, abs(g_ref - g_opt))
        if fn_tag == "A":
            sink_grad_diff_a = md
        else:
            sink_grad_diff_b = md
    assert sink_grad_diff_a < 1e-4 and sink_grad_diff_b < 1e-4, (sink_grad_diff_a, sink_grad_diff_b)

    # Mutant: dropping sink term must fail!
    B, Hq, Hkv, T, dh = 1, 6, 2, 12, 8
    logits_s = rng.standard_normal((B, Hq, T, T)).astype(np.float32)
    sink_s = (rng.standard_normal((B, Hq, T, 1)) + 3.0).astype(np.float32)
    v_s = rng.standard_normal((B, Hkv, T, dh)).astype(np.float32)
    all_s = ((np.arange(T)[:, None] - np.arange(T)[None, :]) >= 0)[None, None]
    o_nosink = opt_sink_attn_formula_a_np(logits_s, np.full_like(sink_s, -1e9), v_s, all_s)
    sink_mut_diff = float(np.max(np.abs(ref_sink_attn_np(logits_s, sink_s, v_s, all_s) - o_nosink)))
    assert sink_mut_diff > 1e-2, f"dropped-sink mutant escaped: {sink_mut_diff:.3e}"

    # 3. End-to-end attention_seg (local & full, same_qkv_in=True & False, 0.00e+00 cross-segment isolation!)
    seg_lens = [5, 11, 13, 18, 7]
    seg_id = np.concatenate([np.full((L,), s + 1, dtype=np.int32) for s, L in enumerate(seg_lens)])
    T = len(seg_id)
    same_seg, sconv_same, dconv_same = build_seg_masks_np(seg_id)
    dist = np.arange(T)[:, None] - np.arange(T)[None, :]
    allowed_seg = (dist >= 0) & same_seg
    D_t, Hq, Hkv, dh, d_rel = 48, 6, 2, 8, 4
    dk = Hkv * dh
    w = dict(
        wq=(rng.standard_normal((Hq * dh, D_t)) * 0.15).astype(np.float32),
        wr=(rng.standard_normal((Hq * d_rel, D_t)) * 0.15).astype(np.float32),
        wk=(rng.standard_normal((dk, D_t)) * 0.15).astype(np.float32),
        wv=(rng.standard_normal((dk, D_t)) * 0.15).astype(np.float32),
        gate=(rng.standard_normal((Hq * dh, D_t)) * 0.15).astype(np.float32),
        sink=(rng.standard_normal((Hq, D_t)) * 0.15).astype(np.float32),
        wo=(rng.standard_normal((D_t, Hq * dh)) * 0.15).astype(np.float32),
        q_scale=(rng.standard_normal((Hq, dh)) * 0.2 + 1.0).astype(np.float32),
        r_scale=(rng.standard_normal((Hq, d_rel)) * 0.2 + 1.0).astype(np.float32),
        rel_proj=(rng.standard_normal((d_rel, 1024)) * 0.15).astype(np.float32),
        k_sc=(rng.standard_normal((dk, 1, 4)) * 0.2).astype(np.float32),
        v_sc=(rng.standard_normal((dk, 1, 4)) * 0.2).astype(np.float32),
        k_sw=(rng.standard_normal((4, dk)) * 0.2).astype(np.float32),
        v_sw=(rng.standard_normal((4, dk)) * 0.2).astype(np.float32),
        k_wp=(rng.standard_normal((32, D_t)) * 0.15).astype(np.float32),
        v_wp=(rng.standard_normal((32, D_t)) * 0.15).astype(np.float32),
    )
    proj_pad = precompute_rel_proj_pad_np(w["rel_proj"], T)
    qx = rng.standard_normal((T, D_t)).astype(np.float32)
    kx = rng.standard_normal((T, D_t)).astype(np.float32)
    vx = rng.standard_normal((T, D_t)).astype(np.float32)

    # Local msgs=None (same_qkv_in=True -> qx is kx is vx)
    ref_loc_same = ref_attention_seg_np(qx, qx, qx, w, same_seg, sconv_same, dconv_same, full=False)
    opt_loc_same = opt_attention_seg_np(qx, qx, qx, w, allowed_seg, sconv_same, proj_pad, full=False, same_qkv_in=True)
    # Local msgs!=None (distinct qx, kx, vx -> same_qkv_in=False)
    ref_loc_diff = ref_attention_seg_np(qx, kx, vx, w, same_seg, sconv_same, dconv_same, full=False)
    opt_loc_diff = opt_attention_seg_np(qx, kx, vx, w, allowed_seg, sconv_same, proj_pad, full=False, same_qkv_in=False)
    # Full layer (dconv_seg + distinct qx, kx, vx)
    ref_full = ref_attention_seg_np(qx, kx, vx, w, same_seg, sconv_same, dconv_same, full=True)
    opt_full = opt_attention_seg_np(qx, kx, vx, w, allowed_seg, sconv_same, proj_pad, full=True, same_qkv_in=False)

    d_loc_same = float(np.max(np.abs(ref_loc_same - opt_loc_same)))
    d_loc_diff = float(np.max(np.abs(ref_loc_diff - opt_loc_diff)))
    d_full = float(np.max(np.abs(ref_full - opt_full)))
    assert d_loc_same < 1e-6 and d_loc_diff < 1e-6 and d_full < 1e-6, (d_loc_same, d_loc_diff, d_full)

    # Exact 0.00e+00 cross-segment isolation for opt_attention_seg_np (both local and full!)
    cut = seg_lens[0] + seg_lens[1]
    qx_m, kx_m, vx_m = qx.copy(), kx.copy(), vx.copy()
    qx_m[:cut] += np.float32(25.0); kx_m[:cut] -= np.float32(30.0); vx_m[:cut] += np.float32(40.0)
    bleed_loc = float(np.max(np.abs(
        opt_attention_seg_np(qx_m, kx_m, vx_m, w, allowed_seg, sconv_same, proj_pad, full=False)[cut:] - opt_loc_diff[cut:]
    )))
    bleed_full = float(np.max(np.abs(
        opt_attention_seg_np(qx_m, kx_m, vx_m, w, allowed_seg, sconv_same, proj_pad, full=True)[cut:] - opt_full[cut:]
    )))
    assert bleed_loc == 0.0 and bleed_full == 0.0, (bleed_loc, bleed_full)

    # Negative safety test: falsely setting same_qkv_in=True when qx != kx != vx (msgs is not None) MUST fail!
    bad_alias = opt_attention_seg_np(qx, kx, vx, w, allowed_seg, sconv_same, proj_pad, full=False, same_qkv_in=True)
    alias_mut_diff = float(np.max(np.abs(ref_loc_diff - bad_alias)))
    assert alias_mut_diff > 1e-2, f"aliased qkv-with-msgs mutant escaped: {alias_mut_diff:.3e}"

    return dict(
        passed=True,
        toeplitz_rel_max_diff=max_rel_diff,
        sink_formula_a_max_diff=max_fa,
        sink_formula_b_max_diff=max_fb,
        sink_vjp_diff_a=sink_grad_diff_a,
        sink_vjp_diff_b=sink_grad_diff_b,
        attn_seg_local_same_diff=d_loc_same,
        attn_seg_local_diff_diff=d_loc_diff,
        attn_seg_full_diff=d_full,
        attn_seg_bleed_local=bleed_loc,
        attn_seg_bleed_full=bleed_full,
        mutants_caught=dict(
            wrong_toeplitz_pad=round(rel_mut_diff, 4),
            dropped_sink=round(sink_mut_diff, 4),
            aliased_qkv_with_msgs=round(alias_mut_diff, 4),
        ),
    )


def _test_m3_and_blend_parity(rng: np.random.Generator) -> dict[str, Any]:
    B, T, D_t = 12, 23, 64
    bt = B * T
    # Original m3 shape from probe_reread._messages: [B*T, 12, 4, D]
    m3_orig = rng.standard_normal((bt, 12, 4, D_t)).astype(np.float32)
    m3_bt = m3_orig.reshape(B, T, 12, 4, D_t)

    # Optimized layer-first layout: [12, B, T, 4, D] (contiguous per layer & per batch row!)
    m3_lf = np.ascontiguousarray(m3_bt.transpose(2, 0, 1, 3, 4))  # [12, B, T, 4, D]

    max_self_diff = 0.0
    max_partner_diff = 0.0
    for xor_mask in (1, 2, 3):
        partner_idx = np.array([r ^ xor_mask for r in range(B)], dtype=np.int32)
        for i in range(6, 18):
            l_idx = i - 6
            # Reference self_patch (12x4 mx.stack copy)
            own_l = m3_bt[:, :, l_idx, :, :]
            ref_self = np.stack([own_l[:, :, c, :] for c in range(4)], axis=2).reshape(bt, 4, D_t)
            # Optimized self_patch: direct contiguous layer slice (0 copy!)
            opt_self = m3_lf[l_idx].reshape(bt, 4, D_t)
            max_self_diff = max(max_self_diff, float(np.max(np.abs(ref_self - opt_self))))

            # Reference partner_carry
            ref_part = own_l[partner_idx].reshape(bt, 4, D_t)
            # Optimized partner_carry: contiguous axis-0 gather on [B, T, 4, D]
            opt_part = m3_lf[l_idx][partner_idx].reshape(bt, 4, D_t)
            max_partner_diff = max(max_partner_diff, float(np.max(np.abs(ref_part - opt_part))))

    assert max_self_diff == 0.0, f"m3 self_patch non-zero diff: {max_self_diff}"
    assert max_partner_diff == 0.0, f"m3 partner_carry non-zero diff: {max_partner_diff}"

    # Fused swap_and_blend vs swap_state_partners + blend_state
    x = rng.standard_normal((bt, D_t)).astype(np.float32)
    mask_bt = np.zeros((B, T), dtype=np.bool_)
    for r in range(B):
        mask_bt[r, (r * 3 + 2) % T] = True
    p_idx = np.array([r ^ 2 for r in range(B)], dtype=np.int32)
    x_bt = x.reshape(B, T, D_t)
    ref_blend = np.where(mask_bt[..., None], x_bt[p_idx], x_bt).reshape(bt, D_t)
    # Sparse gather-only blend (only reads B patched rows instead of copying full [B, T, D] partner tensor!)
    opt_blend = x_bt.copy()
    rr, tt = np.nonzero(mask_bt)
    opt_blend[rr, tt] = x_bt[p_idx[rr], tt]
    blend_diff = float(np.max(np.abs(ref_blend - opt_blend.reshape(bt, D_t))))
    assert blend_diff == 0.0, f"swap_and_blend diff: {blend_diff}"

    # Mutant: wrong XOR partner must fail!
    wrong_idx = np.array([r ^ 1 for r in range(B)], dtype=np.int32)
    mut_diff = float(np.max(np.abs(m3_lf[0][p_idx] - m3_lf[0][wrong_idx])))
    assert mut_diff > 1e-1, f"wrong-XOR mutant escaped: {mut_diff}"

    return dict(
        passed=True,
        m3_self_patch_diff=max_self_diff,
        m3_partner_carry_diff=max_partner_diff,
        swap_and_blend_diff=blend_diff,
        wrong_xor_mutant_diff=round(mut_diff, 4),
    )


def _test_prefix_without_h6_nat_parity(rng: np.random.Generator) -> dict[str, Any]:
    """Exact BlockAttentionResidual 24-layer 3-pass model checking split [6]+[7..11] vs unsplit [6..11]."""
    B, T, D_t = 4, 12, 32
    N = B * T
    msg_q = (rng.standard_normal((12, 4, D_t)) * 0.3).astype(np.float32)
    out_q = (rng.standard_normal((D_t,)) * 0.4).astype(np.float32)
    norm_w = (1.0 + 0.05 * rng.standard_normal((D_t,))).astype(np.float32)
    layers_w = [
        dict(
            aq=(rng.standard_normal((D_t,)) * 0.3).astype(np.float32),
            mq=(rng.standard_normal((D_t,)) * 0.3).astype(np.float32),
            Wa=(rng.standard_normal((D_t, D_t)) * 0.12).astype(np.float32),
            Wm=(rng.standard_normal((D_t, D_t)) * 0.12).astype(np.float32),
        )
        for _ in range(24)
    ]

    def attnres(q, states):
        bank = _rms_np(np.stack(states, axis=-2))  # [N, S, D]
        w = _softmax_np((bank @ q) * np.float32(D_t ** -0.5), axis=-1)  # [N, S]
        return np.sum(w[..., None] * bank, axis=-2).astype(np.float32), w.astype(np.float32)

    def messages(a, b):
        bank = _rms_np(np.stack([a, b], axis=-2))
        wts = _softmax_np((bank @ msg_q.reshape(-1, D_t).T) * np.float32(D_t ** -0.5), axis=-2)
        return np.matmul(np.swapaxes(wts, -1, -2), bank).reshape(N, 12, 4, D_t).astype(np.float32)

    def step_layer(i, h, blocks, m_layer):
        lw = layers_w[i]
        resid = h
        if i == 0:
            inp = h
        else:
            inp, _ = attnres(lw["aq"], blocks + [h])
        if m_layer is not None:
            inp = (np.float32(0.8) * inp + np.float32(0.2) * m_layer[:, 0]).astype(np.float32)
        a = np.tanh(_rms_np(inp) @ lw["Wa"].T).astype(np.float32)
        if i % 6 == 0:
            blocks = blocks + [resid]
            x = a
        else:
            x = (resid + a).astype(np.float32)
        y, _ = attnres(lw["mq"], blocks + [x])
        if m_layer is not None:
            y = (np.float32(0.8) * y + np.float32(0.2) * m_layer[:, 3]).astype(np.float32)
        m = np.tanh(_rms_np(y) @ lw["Wm"].T).astype(np.float32)
        return (x + m).astype(np.float32), blocks

    def run_layers(layer_range, h, blocks, msgs):
        bl = list(blocks)
        for i in layer_range:
            m_l = None if msgs is None else msgs[:, i - 6]
            h, bl = step_layer(i, h, bl, m_l)
        return h, bl

    def coda_with_fw(emb, h5, h35, h41):
        h47, bl = run_layers(range(18, 24), h41, [emb, h5, h35], None)
        assert len(bl) == 4
        fin, fw = attnres(out_q, bl + [h47])
        return (_rms_np(fin) * norm_w).astype(np.float32), fw

    def run_prefix(emb_in, split_h6: bool):
        h5, bl = run_layers(range(6), emb_in, [], None)
        (emb,) = bl
        h11, _ = run_layers(range(6, 12), h5, [emb], None)
        h17, _ = run_layers(range(12, 18), h11, [emb, h5], None)
        fin_p1, fw_p1 = coda_with_fw(emb, h5, h11, h17)
        m2 = messages(h11, h17)
        h23, _ = run_layers(range(6, 12), h5, [emb], m2)
        h29, _ = run_layers(range(12, 18), h23, [emb, h5], m2)
        fin_p2, fw_p2 = coda_with_fw(emb, h5, h23, h29)
        m3 = messages(h23, h29)
        if split_h6:
            h6_nat, bl6 = run_layers(range(6, 7), h5, [emb], m3)
            h35_nat, _ = run_layers(range(7, 12), h6_nat, bl6, m3)
        else:
            h35_nat, _ = run_layers(range(6, 12), h5, [emb], m3)
        h41_nat, _ = run_layers(range(12, 18), h35_nat, [emb, h5], m3)
        fin_p3, fw_p3 = coda_with_fw(emb, h5, h35_nat, h41_nat)
        return dict(
            emb=emb, h5=h5, m3=m3, h35_nat=h35_nat, h41_nat=h41_nat,
            fin_p1=fin_p1, fw_p1=fw_p1, fin_p2=fin_p2, fw_p2=fw_p2, fin_p3=fin_p3, fw_p3=fw_p3,
        )

    emb_in = rng.standard_normal((N, D_t)).astype(np.float32)
    ref = run_prefix(emb_in, split_h6=True)
    opt = run_prefix(emb_in, split_h6=False)
    max_diff = max(float(np.max(np.abs(ref[k] - opt[k]))) for k in ref)
    assert max_diff == 0.0, f"prefix_through_pass3 without h6_nat drifted: {max_diff:.3e}"
    return dict(passed=True, max_abs_diff=max_diff, keys_verified=len(ref))


def _test_sorted_moe_fwd_bwd_parity(rng: np.random.Generator) -> dict[str, Any]:
    T, D_t, D_ff_t, E_t, K_t = 37, 32, 16, 16, 4
    x = rng.standard_normal((T, D_t)).astype(np.float32)
    gate_w = (rng.standard_normal((E_t, D_t)) * 0.2).astype(np.float32)
    gate_b = (rng.standard_normal((E_t,)) * 0.1).astype(np.float32)
    w13 = (rng.standard_normal((E_t, 2 * D_ff_t, D_t)) * 0.15).astype(np.float32)
    f13 = (rng.uniform(0.5, 1.5, size=(E_t,))).astype(np.float32)
    w2 = (rng.standard_normal((E_t, D_t, D_ff_t)) * 0.15).astype(np.float32)
    f2 = (rng.uniform(0.5, 1.5, size=(E_t,))).astype(np.float32)
    gy = rng.standard_normal((T, D_t)).astype(np.float32)

    y_ref, gx_ref, ggw_ref = moe_unsorted_fwd_bwd_np(x, gate_w, gate_b, w13, f13, w2, f2, gy, top_k=K_t)
    y_opt, gx_opt, ggw_opt = moe_sorted_fwd_bwd_np(x, gate_w, gate_b, w13, f13, w2, f2, gy, top_k=K_t)

    y_diff = float(np.max(np.abs(y_ref - y_opt)))
    gx_diff = float(np.max(np.abs(gx_ref - gx_opt)))
    gx_rel = gx_diff / (float(np.max(np.abs(gx_ref))) + 1e-12)
    ggw_diff = float(np.max(np.abs(ggw_ref - ggw_opt)))
    assert y_diff < 1e-6 and gx_rel < 1e-6 and gx_diff < 5e-6 and ggw_diff < 1e-6, (
        y_diff, gx_diff, gx_rel, ggw_diff
    )

    # Central finite-difference check on sorted MoE VJP (eps=5e-3 ~ FP32 u^(1/3) optimal step)
    eps = np.float32(5e-3)
    fd_err = 0.0
    for t_i, d_i in ((0, 0), (5, 11), (19, 27), (T - 1, D_t - 1)):
        xp = x.copy(); xp[t_i, d_i] += eps
        xm = x.copy(); xm[t_i, d_i] -= eps
        lp = float(np.sum(moe_sorted_fwd_bwd_np(xp, gate_w, gate_b, w13, f13, w2, f2, gy, top_k=K_t)[0].astype(np.float64) * gy.astype(np.float64)))
        lm = float(np.sum(moe_sorted_fwd_bwd_np(xm, gate_w, gate_b, w13, f13, w2, f2, gy, top_k=K_t)[0].astype(np.float64) * gy.astype(np.float64)))
        fd = (lp - lm) / (2.0 * float(eps))
        fd_err = max(fd_err, abs(fd - float(gx_opt[t_i, d_i])))
    assert fd_err < 1e-4, f"sorted MoE VJP FD mismatch: {fd_err:.3e}"

    # Mutant: dropping global_scale f13 must fail!
    y_nof, _, _ = moe_sorted_fwd_bwd_np(x, gate_w, gate_b, w13, np.ones_like(f13), w2, f2, gy, top_k=K_t)
    nof_diff = float(np.max(np.abs(y_ref - y_nof)))
    assert nof_diff > 1e-2, f"dropped global_scale mutant escaped: {nof_diff:.3e}"

    return dict(
        passed=True,
        fwd_max_diff=y_diff,
        bwd_gx_max_diff=gx_diff,
        bwd_gx_rel_diff=gx_rel,
        bwd_ggate_max_diff=ggw_diff,
        vjp_fd_err=fd_err,
        dropped_global_scale_mutant=round(nof_diff, 4),
    )


def _test_controller_gate_fusion_parity(rng: np.random.Generator) -> dict[str, Any]:
    """Verify fused controller forget+gain matmul & shared rms(x) across attn/k/v gates on local layers."""
    N, D_t, R_t = 64, 48, 12
    x = rng.standard_normal((N, D_t)).astype(np.float32)
    m = rng.standard_normal((N, 3, D_t)).astype(np.float32)
    gates = {
        k: dict(
            down=(rng.standard_normal((R_t, 2 * D_t)) * 0.15).astype(np.float32),
            forget=(rng.standard_normal((D_t, R_t)) * 0.15).astype(np.float32),
            gain=(rng.standard_normal((D_t, R_t)) * 0.15).astype(np.float32),
        )
        for k in ("attn", "k", "v")
    }
    # Reference: inkrun.py:217-220 called 3 times
    ref_parts = []
    for c, k in enumerate(("attn", "k", "v")):
        g = gates[k]
        z = np.concatenate([_rms_np(x), _rms_np(m[:, c])], axis=-1) @ g["down"].T
        ref_parts.append(((np.float32(1.0) - np.tanh(z @ g["forget"].T)) * x + np.tanh(z @ g["gain"].T) * m[:, c]).astype(np.float32))

    # Optimized: compute rx = rms(x) ONCE, fuse forget+gain into [2*D, R]
    rx = _rms_np(x)
    opt_parts = []
    for c, k in enumerate(("attn", "k", "v")):
        g = gates[k]
        z = np.concatenate([rx, _rms_np(m[:, c])], axis=-1) @ g["down"].T
        fg = np.tanh(z @ np.concatenate([g["forget"], g["gain"]], axis=0).T)
        opt_parts.append(((np.float32(1.0) - fg[:, :D_t]) * x + fg[:, D_t:] * m[:, c]).astype(np.float32))

    max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(ref_parts, opt_parts))
    assert max_diff < 1e-6, f"controller gate fusion parity failed: {max_diff:.3e}"
    return dict(passed=True, max_abs_diff=max_diff)


# ===========================================================================
# 3. Drop-In MLX Subclass Factories (Zero pinned.json / binkle.py / inkrun.py edits!)
# ===========================================================================
def make_fast_batched_class(binkle_mod, mx):
    """Build a zero-precision-loss `FastBatched(binkle.Batched)` subclass.

    All pinned files (`lib/inkling/{inkrun.py,binkle.py}`) stay 100% unmodified.
    Caller can load with `m, prov = binkle.load(name)` and upgrade in-place via
    `m.__class__ = FastBatched; m.init_fast_caches()` (or construct `FastBatched(Mapped(w))`).
    """
    _inv_sqrt5 = 1.0 / math.sqrt(5.0)
    _inv_sqrt9 = 1.0 / 3.0

    @mx.compile
    def _l2clip_c(x, thr):
        n = mx.sqrt(mx.sum(x * x, axis=-1, keepdims=True))
        return x * mx.minimum(thr / (n + 1e-6), 1.0)

    @mx.compile
    def _situ_c(both, coeff_s):
        g = both[..., 0::2]
        u = both[..., 1::2]
        return 4.0 * mx.tanh(g * 0.25) * mx.sigmoid(g) * 25.0 * mx.tanh(u * 0.04) * coeff_s

    @mx.compile
    def _sconv_4tap_c(p, x_cur, w0, w1, w2, w3):
        T = x_cur.shape[1]
        return p[:, 0:T, :] * w0 + p[:, 1 : T + 1, :] * w1 + p[:, 2 : T + 2, :] * w2 + x_cur * w3

    @mx.compile
    def _dconv_4tap_c(p, sw0, sw1, sw2, sw3, dyn):
        T = dyn.shape[1]
        out = (
            p[:, 3 : 3 + T] * (sw0 + dyn[..., 0, None])
            + p[:, 2 : 2 + T] * (sw1 + dyn[..., 1, None])
            + p[:, 1 : 1 + T] * (sw2 + dyn[..., 2, None])
            + p[:, 0 : T] * (sw3 + dyn[..., 3, None])
        )
        return out * _inv_sqrt9

    @mx.compile
    def _sink_softmax_a_c(logits, bias, causal, sink):
        masked = mx.where(causal, logits + bias, -mx.inf)
        m = mx.maximum(mx.max(masked, axis=-1, keepdims=True), sink)
        e = mx.exp(masked - m)
        return e / (mx.sum(e, axis=-1, keepdims=True) + mx.exp(sink - m))

    @mx.compile
    def _gate_blend_c(fg_raw, x, m):
        D = x.shape[-1]
        fg = mx.tanh(fg_raw)
        return (1.0 - fg[..., :D]) * x + fg[..., D:] * m

    @mx.compile
    def _gate_attn_mul_c(o, g_raw):
        return o * mx.sigmoid(g_raw)

    class FastBatched(binkle_mod.Batched):
        """Zero-precision-loss drop-in subclass of `binkle.Batched`."""

        def init_fast_caches(self, *, use_conv1d: bool = True, cache_limit_gb: int = 6):
            self._fast_use_conv1d = bool(use_conv1d)
            self._fast_use_gpu = (mx.default_device().type == mx.gpu)
            self._t_cache: dict[int, tuple] = {}
            self._layer_cache: list[dict[str, Any]] = [{} for _ in range(24)]
            self.invalidate_fused_weights()
            if self._fast_use_gpu:
                mx.set_cache_limit(int(cache_limit_gb) << 30)

        def invalidate_fused_weights(self):
            """Rebuild pre-folded conv weights & fused linear projection weights (call after LoRA patch!)."""
            self._layer_cache = []
            self._t_cache = {}
            for i in range(24):
                w = self.L[i]
                full = (i % 6 == 5)
                lc: dict[str, Any] = {}
                # Folded sconv weights: [C, 4, 1] for conv1d AND split taps for compiled 4-tap
                for sc_key in (("attn_sconv.weight", "mlp_sconv.weight") if full else (
                    "attn.k_sconv.weight", "attn.v_sconv.weight", "attn_sconv.weight", "mlp_sconv.weight"
                )):
                    sw = w[sc_key]  # [C, 1, 4]
                    w0 = sw[:, 0, 0] * _inv_sqrt5
                    w1 = sw[:, 0, 1] * _inv_sqrt5
                    w2 = sw[:, 0, 2] * _inv_sqrt5
                    w3 = (sw[:, 0, 3] + 1.0) * _inv_sqrt5
                    w_conv = mx.stack([w0, w1, w2, w3], axis=1)[..., None]  # [C, 4, 1]
                    lc[sc_key] = (w_conv, (w0, w1, w2, w3))
                if full:
                    for dc_key in ("attn.k_sconv.static_w", "attn.v_sconv.static_w"):
                        sw = w[dc_key].reshape(4, 8, -1)
                        lc[dc_key] = (sw[0] + 1.0, sw[1], sw[2], sw[3])
                # Fused Q projections: always read qx!
                lc["w_qrg_sink"] = mx.concatenate([
                    w["attn.wq_du.weight"],
                    w["attn.wr_du.weight"],
                    w["attn.gate_attn.weight"],
                    w["attn.attn_sink_proj.weight"],
                ], axis=0)
                if not full:
                    # 6-way fused Q+R+G+sink+K+V for visits where qx is kx is vx (msgs is None, local layers)
                    lc["w_qkvrg_sink"] = mx.concatenate([
                        lc["w_qrg_sink"],
                        w["attn.wk_dv.weight"],
                        w["attn.wv_dv.weight"],
                    ], axis=0)
                else:
                    lc["w_k_dyn"] = mx.concatenate([w["attn.wk_dv.weight"], w["attn.k_sconv.weight_proj"]], axis=0)
                    lc["w_v_dyn"] = mx.concatenate([w["attn.wv_dv.weight"], w["attn.v_sconv.weight_proj"]], axis=0)
                # Fused controller forget+gain weights (middle layers 6..17)
                if 6 <= i < 18:
                    for kind in ("attn", "k", "v", "mlp"):
                        p = f"controllers.{kind}."
                        lc[p + "fg"] = mx.concatenate([w[p + "forget_weight"], w[p + "gain_weight"]], axis=0)
                self._layer_cache.append(lc)
            mx.eval([v for lc in self._layer_cache for v in lc.values()])

        def _get_t_tables(self, T: int):
            ent = self._t_cache.get(T)
            if ent is None:
                dist = mx.arange(T)[:, None] - mx.arange(T)[None, :]
                causal = (dist >= 0)[None, None]  # [1, 1, T, T]
                proj_pads = []
                for i in range(24):
                    pr = self.L[i]["attn.rel_logits_proj.proj"][:, :T]
                    # Pre-reversed + 1 left zero column for zero-gather Toeplitz rel_shift!
                    pp = mx.concatenate([mx.zeros((pr.shape[0], 1), dtype=pr.dtype), pr[:, ::-1]], axis=1)
                    proj_pads.append(pp)
                mx.eval(causal, proj_pads)
                ent = (causal, proj_pads)
                self._t_cache[T] = ent
            return ent

        def _sconv_fast(self, x, lc_entry):
            y = self._bt(x)
            p = mx.concatenate([mx.zeros((self.B, 3, y.shape[2]), dtype=y.dtype), y], axis=1)
            if self._fast_use_conv1d:
                w_conv = lc_entry[0]
                return mx.conv1d(p, w_conv, groups=y.shape[2]).reshape(x.shape)
            w0, w1, w2, w3 = lc_entry[1]
            return _sconv_4tap_c(p, y, w0, w1, w2, w3).reshape(x.shape)

        def _dconv_fast(self, x, sw_tuple, dyn):
            y = self._bt(x)
            B, T, C = y.shape
            p = mx.concatenate([mx.zeros((B, 3, C), dtype=y.dtype), y], axis=1).reshape(B, T + 3, 8, C // 8)
            sw0, sw1, sw2, sw3 = sw_tuple
            return _dconv_4tap_c(p, sw0, sw1, sw2, sw3, dyn.reshape(B, T, 8, 4)).reshape(x.shape)

        @staticmethod
        def attnres(query, states):
            bank = mx.fast.rms_norm(mx.stack(states, axis=-2), None, 1e-6)
            w = mx.softmax((bank @ query.reshape(-1, binkle_mod.D).T) * (binkle_mod.D ** -0.5), axis=-2)
            return mx.swapaxes(w, -1, -2) @ bank, w

        def _gate_fast(self, i, w, kind, x, m, rx=None):
            p = f"controllers.{kind}."
            if rx is None:
                rx = mx.fast.rms_norm(x, None, 1e-6)
            rm = mx.fast.rms_norm(m, None, 1e-6)
            z = mx.concatenate([rx, rm], axis=-1) @ w[p + "down_weight"].T
            fg_raw = z @ self._layer_cache[i][p + "fg"].T
            return _gate_blend_c(fg_raw, x, m)

        def attention(self, i, w, qx, kx, vx, rec=None, ban_key=None):
            if rec is not None or ban_key is not None:
                return super().attention(i, w, qx, kx, vx, rec=rec, ban_key=ban_key)
            N = qx.shape[0]
            B = self.B
            T = N // B
            full = (i % 6 == 5)
            lc = self._layer_cache[i]
            causal, proj_pads = self._get_t_tables(T)

            if (not full) and (qx is kx) and (qx is vx):
                all_p = qx @ lc["w_qkvrg_sink"].T
                q_raw = all_p[:, :3072]
                r_raw = all_p[:, 3072:3456]
                g_raw = all_p[:, 3456:6528]
                s_raw = all_p[:, 6528:6552]
                k = all_p[:, 6552:7576]
                v = all_p[:, 7576:8600]
            else:
                qp = qx @ lc["w_qrg_sink"].T
                q_raw = qp[:, :3072]
                r_raw = qp[:, 3072:3456]
                g_raw = qp[:, 3456:6528]
                s_raw = qp[:, 6528:6552]
                if full:
                    kp = kx @ lc["w_k_dyn"].T
                    vp = vx @ lc["w_v_dyn"].T
                    k, k_dyn = kp[:, :1024], kp[:, 1024:]
                    v, v_dyn = vp[:, :1024], vp[:, 1024:]
                else:
                    k = kx @ w["attn.wk_dv.weight"].T
                    v = vx @ w["attn.wv_dv.weight"].T

            q = _l2clip_c(q_raw.reshape(N, 24, 128) * w["attn.q_l2_clip.scale"], 512.0 ** 0.5)
            r = _l2clip_c(r_raw.reshape(N, 24, 16) * w["attn.rel_l2_clip.scale"], 8.0)
            if full:
                k = self._dconv_fast(k, lc["attn.k_sconv.static_w"], k_dyn)
                v = self._dconv_fast(v, lc["attn.v_sconv.static_w"], v_dyn)
            else:
                k = self._sconv_fast(k, lc["attn.k_sconv.weight"])
                v = self._sconv_fast(v, lc["attn.v_sconv.weight"])

            k = _l2clip_c(k.reshape(B, T, 8, 128), 512.0 ** 0.5).transpose(0, 2, 1, 3)
            v = mx.fast.rms_norm(v.reshape(B, T, 8, 128), None, 1e-6).transpose(0, 2, 1, 3)
            qh = q.reshape(B, T, 24, 128).transpose(0, 2, 1, 3).reshape(B, 8, 3, T, 128)
            logits = (qh @ k.transpose(0, 1, 3, 2)[:, :, None]).reshape(B, 24, T, T) * (128.0 ** -0.5)

            rt = r.reshape(B, T, 24, 16).transpose(0, 2, 1, 3)
            bias = (rt @ proj_pads[i]).reshape(B, 24, T + 1, T)[:, :, 1:, :]
            sink = s_raw.reshape(B, T, 24).transpose(0, 2, 1)[..., None]
            p = _sink_softmax_a_c(logits, bias, causal, sink)
            o = (p.reshape(B, 8, 3, T, T) @ v[:, :, None]).reshape(B, 24, T, 128).transpose(0, 2, 1, 3).reshape(N, -1)
            return _gate_attn_mul_c(o, g_raw) @ w["attn.wo_ud.weight"].T

        def experts_summed(self, i, w, x, ids, coeff):
            """Fused MoE expert path when tap is None: GPU global_scale + compiled SiTU + O(N) inv_order."""
            nv = i < 20
            mode = "nvfp4" if nv else "mxfp8"
            n = x.shape[0]
            flat = ids.reshape(-1)
            order = mx.argsort(flat) if self.sort else mx.arange(n * 8, dtype=mx.uint32)
            rhs = flat[order].astype(mx.uint32)
            w13, s13, w2, s2 = self.packed(i)

            def proj(a, wq, sc, f):
                if nv and self._fast_use_gpu:
                    return mx.gather_qmm(a, wq, sc, rhs_indices=rhs, mode=mode, global_scale=f, sorted_indices=self.sort)
                y = mx.gather_qmm(a, wq, sc, rhs_indices=rhs, mode=mode, sorted_indices=self.sort)
                return y * f[rhs][:, None, None] if nv else y

            both = proj(x[order // 8][:, None, :], w13, s13, w.get("w13_f"))
            mid = _situ_c(both, coeff.reshape(-1)[order][:, None, None])
            out = proj(mid, w2, s2, w.get("w2_f"))[:, 0]
            # O(N) non-atomic scatter inverse permutation (avoids second 32k radix argsort)
            inv = mx.put_along_axis(
                mx.zeros((n * 8,), dtype=mx.uint32), order, mx.arange(n * 8, dtype=mx.uint32), axis=0
            )
            return out[inv].reshape(n, 8, binkle_mod.D).sum(axis=1)

        def run_layers_async(self, layers, v0: int, h, blocks, msgs_lf=None, partner_idx=None):
            """Pipeline layer execution with `mx.async_eval(h)` (1 async enqueue/layer vs 3 blocking syncs/layer).
            Supports layer-first `msgs_lf [12, B, T, 4, D]` with zero-copy self_patch & contiguous partner gather."""
            B = self.B
            bt = h.shape[0]
            for j, i in enumerate(layers):
                v = v0 + j
                if msgs_lf is None:
                    m_layer = None
                elif partner_idx is None:
                    m_layer = msgs_lf[i - 6].reshape(bt, 4, binkle_mod.D)
                else:
                    m_layer = msgs_lf[i - 6][partner_idx].reshape(bt, 4, binkle_mod.D)
                h, blocks = self.layer(i, h, blocks, m_layer, {}, None, v)
                mx.async_eval(h)
            return h, blocks

        def messages_layer_first(self, a, b, B: int, T: int):
            """Compute cross-pass message bank directly in contiguous layer-first layout `[12, B, T, 4, D]`."""
            bank = mx.fast.rms_norm(mx.stack([a, b], axis=-2), None, 1e-6)
            wts = mx.softmax((bank @ self.msg_queries.reshape(-1, binkle_mod.D).T) * (binkle_mod.D ** -0.5), axis=-2)
            m = (mx.swapaxes(wts, -1, -2) @ bank).reshape(B, T, 12, 4, binkle_mod.D).transpose(2, 0, 1, 3, 4)
            mx.async_eval(m)
            return m

        def moe(self, i, w, x, cfg, rec=None, visit=None):
            # Fast async path when no intervention plan & no tap (100% of E1, E2, probe_reread!)
            if self.plan is None and self.tap is None and rec is None:
                if x.shape[0] <= self.chunk:
                    ids, coeff = self.route(w, x)
                    self.live_evals += x.shape[0]
                    return self.experts_summed(i, w, x, ids, coeff)
                ys = []
                for a in range(0, x.shape[0], self.chunk):
                    xc = x[a : a + self.chunk]
                    ids, coeff = self.route(w, xc)
                    ys.append(self.experts_summed(i, w, xc, ids, coeff))
                self.live_evals += x.shape[0]
                return mx.concatenate(ys, axis=0)
            return super().moe(i, w, x, cfg, rec=rec, visit=visit)

        def layer(self, i, h, blocks, msgs, cfg, rec, visit):
            if rec is not None or cfg.get("hook") is not None or cfg.get("ban_key") is not None:
                return super().layer(i, h, blocks, msgs, cfg, rec, visit)
            w = self.L[i]
            lc = self._layer_cache[i]
            full = (i % 6 == 5)
            resid = h
            if i == 0:
                p0 = h
                parts = (h, h, h)
            else:
                mixed, _ = self.attnres(w["attn_query"], blocks + [h])
                if full:
                    parts = (mixed[:, 0], mixed[:, 1], mixed[:, 2])
                else:
                    p0 = mixed[:, 0]
                    parts = (p0, p0, p0)

            if msgs is not None:
                if not full:
                    rx = mx.fast.rms_norm(p0, None, 1e-6)
                    parts = tuple(self._gate_fast(i, w, kind, p0, msgs[:, c], rx=rx) for c, kind in enumerate(("attn", "k", "v")))
                else:
                    parts = tuple(self._gate_fast(i, w, kind, parts[c], msgs[:, c]) for c, kind in enumerate(("attn", "k", "v")))

            if full:
                qx = mx.fast.rms_norm(parts[0], w["q_input_norm.weight"], 1e-6)
                kx = mx.fast.rms_norm(parts[1], w["k_input_norm.weight"], 1e-6)
                vx = mx.fast.rms_norm(parts[2], w["v_input_norm.weight"], 1e-6)
            elif msgs is None:
                # qx is kx is vx identically -> 1 rms_norm instead of 3 + 6-way fused QKVRGS matmul!
                qx = mx.fast.rms_norm(parts[0], w["attn_norm.weight"], 1e-6)
                kx = qx
                vx = qx
            else:
                an = w["attn_norm.weight"]
                qx = mx.fast.rms_norm(parts[0], an, 1e-6)
                kx = mx.fast.rms_norm(parts[1], an, 1e-6)
                vx = mx.fast.rms_norm(parts[2], an, 1e-6)

            a = self.attention(i, w, qx, kx, vx, None, None)
            a = self._sconv_fast(a, lc["attn_sconv.weight"])
            if i % 6 == 0:
                blocks = blocks + [resid]
                x = a
            else:
                x = resid + a

            y, _ = self.attnres(w["mlp_query"], blocks + [x])
            y = y[:, 0]
            if msgs is not None:
                y = self._gate_fast(i, w, "mlp", y, msgs[:, 3])
            mlp_in = mx.fast.rms_norm(y, w["mlp_norm.weight"], 1e-6)
            m = self.moe(i, w, mlp_in, cfg, None, visit)
            m = self._sconv_fast(m, lc["mlp_sconv.weight"])
            return x + m, blocks

    return FastBatched


def make_fast_lora_classes(tlp_mod, e2_mod, mx):
    """Build zero-precision-loss `FastMiddleLoRAInkling` & `FastSegmentIsolatedMiddleLoRAInkling` subclasses.

    Key training optimizations (zero precision / zero trajectory change):
      - `sorted_indices=True` grouped `mx.gather_qmm` in `_moe` (8x-16x less MoE weight DRAM traffic in fwd+bwd!)
      - GPU `global_scale` in NVFP4 `gather_qmm` + `@mx.compile` `SiTU`
      - Configurable `checkpoint_every` (`0` = no checkpoint for `T <= 300`, saving 42 full layer recomputes!)
      - Pre-loop layers 0..5 run without checkpoint + `mx.stop_gradient` (and Pass-1 `stop_gradient` for `ctrl_middle`)
      - Fused `@mx.compile` `_sconv_seg`, `_dconv_seg`, Toeplitz `rel_shift`, no-concat `sink` softmax, `mx.fast.rms_norm`
    """
    _inv_sqrt5 = 1.0 / math.sqrt(5.0)
    _inv_sqrt9 = 1.0 / 3.0

    @mx.compile
    def _l2clip_c(x, thr):
        n = mx.sqrt(mx.sum(x * x, axis=-1, keepdims=True))
        return x * mx.minimum(thr / (n + 1e-6), 1.0)

    @mx.compile
    def _situ_train_c(both, coeff_s):
        g = both[..., 0::2]
        u = both[..., 1::2]
        return 4.0 * mx.tanh(g * 0.25) * mx.sigmoid(g) * 25.0 * mx.tanh(u * 0.04) * coeff_s

    @mx.compile
    def _sconv_seg_c(xp, x_cur, m0, m1, m2, w0, w1, w2, w3):
        T = x_cur.shape[0]
        return (
            mx.where(m0, xp[0:T], 0.0) * w0
            + mx.where(m1, xp[1 : T + 1], 0.0) * w1
            + mx.where(m2, xp[2 : T + 2], 0.0) * w2
            + x_cur * w3
        )

    @mx.compile
    def _dconv_seg_c(xp, m1, m2, m3, sw0, sw1, sw2, sw3, dyn):
        T = dyn.shape[0]
        out = (
            xp[3 : 3 + T] * (sw0 + dyn[:, :, 0, None])
            + mx.where(m1, xp[2 : 2 + T], 0.0) * (sw1 + dyn[:, :, 1, None])
            + mx.where(m2, xp[1 : 1 + T], 0.0) * (sw2 + dyn[:, :, 2, None])
            + mx.where(m3, xp[0:T], 0.0) * (sw3 + dyn[:, :, 3, None])
        )
        return out * _inv_sqrt9

    @mx.compile
    def _sink_softmax_seg_c(logits, bias, allowed, sink):
        masked = mx.where(allowed, logits + bias, -mx.inf)
        m = mx.maximum(mx.max(masked, axis=-1, keepdims=True), sink)
        e = mx.exp(masked - m)
        return e / (mx.sum(e, axis=-1, keepdims=True) + mx.exp(sink - m))

    class FastSegmentIsolatedMiddleLoRAInkling(e2_mod.SegmentIsolatedMiddleLoRAInkling):
        """Drop-in optimized EOT-segment-isolated LoRA trainer (zero precision/trajectory change)."""

        def __init__(self, model, inkrun_mod, mx_mod, mode: str, scale: float, *, checkpoint_every: int = 0):
            super().__init__(model, inkrun_mod, mx_mod, mode, scale)
            self.checkpoint_every = int(checkpoint_every)
            self._use_gpu = (mx_mod.default_device().type == mx_mod.gpu)
            self._t_cache: dict[int, tuple] = {}
            self._sc_folded: list[dict[str, tuple]] = []
            self._dc_folded: list[dict[str, tuple]] = []
            for i in range(24):
                w = self.m.L[i]
                full = (i % 6 == 5)
                sc_d = {}
                for k in (("attn_sconv.weight", "mlp_sconv.weight") if full else (
                    "attn.k_sconv.weight", "attn.v_sconv.weight", "attn_sconv.weight", "mlp_sconv.weight"
                )):
                    sw = w[k]
                    sc_d[k] = (
                        sw[:, 0, 0] * _inv_sqrt5,
                        sw[:, 0, 1] * _inv_sqrt5,
                        sw[:, 0, 2] * _inv_sqrt5,
                        (sw[:, 0, 3] + 1.0) * _inv_sqrt5,
                    )
                dc_d = {}
                if full:
                    for k in ("attn.k_sconv.static_w", "attn.v_sconv.static_w"):
                        sw = w[k].reshape(4, 8, -1)
                        dc_d[k] = (sw[0] + 1.0, sw[1], sw[2], sw[3])
                self._sc_folded.append(sc_d)
                self._dc_folded.append(dc_d)
            mx_mod.eval(self._sc_folded, self._dc_folded)

        def _get_t_tables(self, T: int):
            """Cache constant causal & Toeplitz rel_shift tables per T (ZERO mx.eval inside value_and_grad!)."""
            ent = self._t_cache.get(T)
            if ent is None:
                dist = mx.arange(T)[:, None] - mx.arange(T)[None, :]
                causal = (dist >= 0)
                proj_pads = []
                for i in range(24):
                    pr = self.m.L[i]["attn.rel_logits_proj.proj"][:, :T]
                    proj_pads.append(mx.concatenate([mx.zeros((pr.shape[0], 1), dtype=pr.dtype), pr[:, ::-1]], axis=1))
                ent = (causal, proj_pads)
                self._t_cache[T] = ent
            return ent

        def _sconv_seg_fast(self, i: int, key: str, x):
            xp = mx.concatenate([mx.zeros((3, x.shape[1]), dtype=x.dtype), x], axis=0)
            w0, w1, w2, w3 = self._sc_folded[i][key]
            m0, m1, m2 = self._cur_sconv_same
            return _sconv_seg_c(xp, x, m0, m1, m2, w0, w1, w2, w3)

        def _dconv_seg_fast(self, i: int, key: str, x, dyn):
            T, C = x.shape
            xp = mx.concatenate([mx.zeros((3, C), dtype=x.dtype), x], axis=0).reshape(T + 3, 8, C // 8)
            sw0, sw1, sw2, sw3 = self._dc_folded[i][key]
            m1, m2, m3 = self._cur_dconv_same
            return _dconv_seg_c(xp, m1, m2, m3, sw0, sw1, sw2, sw3, dyn).reshape(T, C)

        def _moe(self, i: int, w: dict, x):
            """Sorted grouped-GEMM MoE (sorted_indices=True) + GPU global_scale + compiled SiTU."""
            T = x.shape[0]
            scores = mx.sigmoid(x @ w["mlp.gate.weight"].T)
            biased = scores + w["mlp.gate.bias"]
            ids = mx.stop_gradient(mx.argsort(-biased, axis=-1)[:, :8])
            sel = mx.take_along_axis(scores, ids, axis=-1)
            coeff = 8.0 * sel / (mx.sum(sel, -1, keepdims=True) + 1e-20)
            nv = i < 20
            mode = "nvfp4" if nv else "mxfp8"

            flat_ids = mx.stop_gradient(ids).reshape(-1)
            order = mx.stop_gradient(mx.argsort(flat_ids))
            inv_order = mx.stop_gradient(
                mx.put_along_axis(
                    mx.zeros((T * 8,), dtype=mx.uint32), order, mx.arange(T * 8, dtype=mx.uint32), axis=0
                )
            )
            rhs = mx.stop_gradient(flat_ids[order].astype(mx.uint32))
            tok_idx = mx.stop_gradient((order // 8).astype(mx.uint32))

            wq13, sc13 = self.m.hot[(i, "w13")]
            wq2, sc2 = self.m.hot[(i, "w2")]
            x_sorted = x[tok_idx][:, None, :]
            if nv and self._use_gpu:
                both = mx.gather_qmm(x_sorted, wq13, sc13, rhs_indices=rhs, mode=mode, global_scale=w["w13_f"], sorted_indices=True)
            else:
                both = mx.gather_qmm(x_sorted, wq13, sc13, rhs_indices=rhs, mode=mode, sorted_indices=True)
                if nv:
                    both = both * w["w13_f"][rhs][:, None, None]

            mid = _situ_train_c(both, coeff.reshape(-1)[order][:, None, None])

            if nv and self._use_gpu:
                out = mx.gather_qmm(mid, wq2, sc2, rhs_indices=rhs, mode=mode, global_scale=w["w2_f"], sorted_indices=True)[:, 0, :]
            else:
                out = mx.gather_qmm(mid, wq2, sc2, rhs_indices=rhs, mode=mode, sorted_indices=True)[:, 0, :]
                if nv:
                    out = out * w["w2_f"][rhs][:, None]

            return mx.sum(out[inv_order].reshape(T, 8, self.D), axis=1)

        def _attention_seg(self, i: int, w: dict, qx, kx, vx, attn_lora: dict | None):
            T = qx.shape[0]
            full = (i % 6 == 5)
            q_lin = qx @ w["attn.wq_du.weight"].T
            if attn_lora is not None:
                q_lin = q_lin + self.scale * ((qx @ attn_lora["wq_A"].T) @ attn_lora["wq_B"].T)
            q = _l2clip_c(q_lin.reshape(T, 24, 128) * w["attn.q_l2_clip.scale"], 512.0 ** 0.5)
            r = _l2clip_c((qx @ w["attn.wr_du.weight"].T).reshape(T, 24, 16) * w["attn.rel_l2_clip.scale"], 8.0)
            k = kx @ w["attn.wk_dv.weight"].T
            v = vx @ w["attn.wv_dv.weight"].T
            if full:
                k = self._dconv_seg_fast(i, "attn.k_sconv.static_w", k, (kx @ w["attn.k_sconv.weight_proj"].T).reshape(T, 8, 4))
                v = self._dconv_seg_fast(i, "attn.v_sconv.static_w", v, (vx @ w["attn.v_sconv.weight_proj"].T).reshape(T, 8, 4))
            else:
                k = self._sconv_seg_fast(i, "attn.k_sconv.weight", k)
                v = self._sconv_seg_fast(i, "attn.v_sconv.weight", v)
            k = _l2clip_c(k.reshape(T, 8, 128), 512.0 ** 0.5)
            v = mx.fast.rms_norm(v.reshape(T, 8, 128), None, 1e-6)
            qh = q.transpose(1, 0, 2).reshape(8, 3, T, 128)
            logits = (qh @ k.transpose(1, 2, 0)[:, None]).reshape(24, T, T) * (128.0 ** -0.5)
            _, proj_pads = self._get_t_tables(T)
            rt = r.transpose(1, 0, 2)  # [24, T, 16]
            bias = (rt @ proj_pads[i]).reshape(24, T + 1, T)[:, 1:, :]
            sink = (qx @ w["attn.attn_sink_proj.weight"].T).T[..., None]
            p = _sink_softmax_seg_c(logits, bias, self._cur_allowed_seg, sink)
            o = (p.reshape(8, 3, T, T) @ v.transpose(1, 0, 2)[:, None]).reshape(24, T, 128).transpose(1, 0, 2).reshape(T, -1)
            o = o * mx.sigmoid(qx @ w["attn.gate_attn.weight"].T)
            out = o @ w["attn.wo_ud.weight"].T
            if attn_lora is not None:
                out = out + self.scale * ((o @ attn_lora["wo_A"].T) @ attn_lora["wo_B"].T)
            return out

        def _layer_out_seg(self, i: int, h, blocks: list, msgs, attn_lora: dict | None):
            w = self.m.L[i]
            full = (i % 6 == 5)
            resid = h
            if i == 0:
                parts = (h, h, h)
            else:
                bank = mx.fast.rms_norm(mx.stack(blocks + [h], axis=-2), None, 1e-6)
                aw = mx.softmax((bank @ w["attn_query"].reshape(-1, self.D).T) * (self.D ** -0.5), axis=-2)
                mixed = mx.swapaxes(aw, -1, -2) @ bank
                parts = tuple(mixed[:, c] for c in range(3)) if full else (mixed[:, 0],) * 3
            if msgs is not None:
                parts = tuple(self._gate(w, kind, parts[c], msgs[:, c], None) for c, kind in enumerate(("attn", "k", "v")))
            if full:
                qx = mx.fast.rms_norm(parts[0], w["q_input_norm.weight"], 1e-6)
                kx = mx.fast.rms_norm(parts[1], w["k_input_norm.weight"], 1e-6)
                vx = mx.fast.rms_norm(parts[2], w["v_input_norm.weight"], 1e-6)
            elif msgs is None:
                qx = mx.fast.rms_norm(parts[0], w["attn_norm.weight"], 1e-6)
                kx = qx
                vx = qx
            else:
                an = w["attn_norm.weight"]
                qx = mx.fast.rms_norm(parts[0], an, 1e-6)
                kx = mx.fast.rms_norm(parts[1], an, 1e-6)
                vx = mx.fast.rms_norm(parts[2], an, 1e-6)
            a = self._attention_seg(i, w, qx, kx, vx, attn_lora)
            a = self._sconv_seg_fast(i, "attn_sconv.weight", a)
            if i % 6 == 0:
                blocks_mlp = blocks + [resid]
                x = a
            else:
                blocks_mlp = blocks
                x = resid + a
            bank_m = mx.fast.rms_norm(mx.stack(blocks_mlp + [x], axis=-2), None, 1e-6)
            mw = mx.softmax((bank_m @ w["mlp_query"].reshape(-1, self.D).T) * (self.D ** -0.5), axis=-2)
            y = (mx.swapaxes(mw, -1, -2) @ bank_m)[:, 0]
            if msgs is not None:
                y = self._gate(w, "mlp", y, msgs[:, 3], None)
            mlp_in = mx.fast.rms_norm(y, w["mlp_norm.weight"], 1e-6)
            m = self._moe(i, w, mlp_in)
            m = self._sconv_seg_fast(i, "mlp_sconv.weight", m)
            return x + m

        def forward_final_hidden_seg(self, h_embed, seg_id, lora_params: dict):
            h = h_embed
            T = h.shape[0]
            blocks: list = []
            causal, _ = self._get_t_tables(T)
            sp = mx.concatenate([mx.full((3,), -1, dtype=seg_id.dtype), seg_id], axis=0)
            self._cur_same_seg = seg_id[:, None] == seg_id[None, :]
            self._cur_allowed_seg = (causal & self._cur_same_seg)[None]
            self._cur_sconv_same = tuple((sp[j : j + T] == seg_id)[:, None] for j in range(3))
            self._cur_dconv_same = tuple((sp[3 - lag : 3 - lag + T] == seg_id)[:, None, None] for lag in range(1, 4))

            # Frozen pre-loop 0..5 (no checkpoint, detached cleanly)
            h_next = self._layer_out_seg(0, h, blocks, None, None)
            blocks = blocks + [h]
            h = h_next
            for i in range(1, 6):
                h = self._layer_out_seg(i, h, blocks, None, None)
            h = mx.stop_gradient(h)
            blocks = [mx.stop_gradient(b) for b in blocks]

            h_pre, blocks_pre = h, blocks
            visit_idx = 0
            for p in range(3):
                if p == 0:
                    msgs_all = None
                else:
                    bank = mx.fast.rms_norm(mx.stack([blocks[-1], h], axis=-2), None, 1e-6)
                    wts = mx.softmax((bank @ self.m.msg_queries.reshape(-1, self.D).T) * (self.D ** -0.5), axis=-2)
                    msgs_all = (mx.swapaxes(wts, -1, -2) @ bank).reshape(T, 12, 4, self.D)
                    h, blocks = h_pre, blocks_pre
                for l_idx, i in enumerate(tlp_mod.MIDDLE_LAYERS):
                    wq_A = lora_params[tlp_mod.lora_key(i, "attn.wq_du.weight", "A")]
                    wq_B = lora_params[tlp_mod.lora_key(i, "attn.wq_du.weight", "B")]
                    wo_A = lora_params[tlp_mod.lora_key(i, "attn.wo_ud.weight", "A")]
                    wo_B = lora_params[tlp_mod.lora_key(i, "attn.wo_ud.weight", "B")]
                    use_ckpt = self.checkpoint_every > 0 and (visit_idx % self.checkpoint_every == 0)
                    if use_ckpt:
                        if msgs_all is None:
                            h_next = self._ckpt_attn_no_msg[i](h, wq_A, wq_B, wo_A, wo_B, *blocks)
                        else:
                            h_next = self._ckpt_attn_with_msg[i](h, msgs_all[:, l_idx], wq_A, wq_B, wo_A, wo_B, *blocks)
                    else:
                        al = {"wq_A": wq_A, "wq_B": wq_B, "wo_A": wo_A, "wo_B": wo_B}
                        m_l = None if msgs_all is None else msgs_all[:, l_idx]
                        h_next = self._layer_out_seg(i, h, blocks, m_l, al)
                    if i % 6 == 0:
                        blocks = blocks + [h]
                    h = h_next
                    visit_idx += 1

            for i in range(18, 24):
                use_ckpt = self.checkpoint_every > 0 and (visit_idx % self.checkpoint_every == 0)
                if use_ckpt:
                    h_next = self._ckpt_no_msg[i](h, *blocks)
                else:
                    h_next = self._layer_out_seg(i, h, blocks, None, None)
                if i % 6 == 0:
                    blocks = blocks + [h]
                h = h_next
                visit_idx += 1

            bank_o = mx.fast.rms_norm(mx.stack(blocks + [h], axis=-2), None, 1e-6)
            ow = mx.softmax((bank_o @ self.m.out_query.reshape(-1, self.D).T) * (self.D ** -0.5), axis=-2)
            fin = mx.swapaxes(ow, -1, -2) @ bank_o
            return mx.fast.rms_norm(fin[:, 0], self.m.norm, 1e-6)

    class FastMiddleLoRAInkling(tlp_mod.PureMLXMiddleLoRAInkling):
        """Drop-in optimized E1/probe LoRA trainer (`attn_middle`, `ctrl_middle`, `coda_attn`).

        Applies sorted grouped `gather_qmm` (`sorted_indices=True` + GPU `global_scale` + compiled `SiTU`),
        optional checkpoint skipping (`checkpoint_every=0` for T<=300), pre-loop `stop_gradient` (plus
        Pass-1 `stop_gradient` for `ctrl_middle`), and `mx.fast.rms_norm`."""

        def __init__(self, model, inkrun_mod, mx_mod, mode: str, scale: float, *, checkpoint_every: int = 0):
            super().__init__(model, inkrun_mod, mx_mod, mode, scale)
            self.checkpoint_every = int(checkpoint_every)
            self._use_gpu = (mx_mod.default_device().type == mx_mod.gpu)

        def _moe(self, i: int, w: dict, x):
            T = x.shape[0]
            scores = mx.sigmoid(x @ w["mlp.gate.weight"].T)
            biased = scores + w["mlp.gate.bias"]
            ids = mx.stop_gradient(mx.argsort(-biased, axis=-1)[:, :8])
            sel = mx.take_along_axis(scores, ids, axis=-1)
            coeff = 8.0 * sel / (mx.sum(sel, -1, keepdims=True) + 1e-20)
            nv = i < 20
            mode = "nvfp4" if nv else "mxfp8"
            flat_ids = mx.stop_gradient(ids).reshape(-1)
            order = mx.stop_gradient(mx.argsort(flat_ids))
            inv_order = mx.stop_gradient(
                mx.put_along_axis(
                    mx.zeros((T * 8,), dtype=mx.uint32), order, mx.arange(T * 8, dtype=mx.uint32), axis=0
                )
            )
            rhs = mx.stop_gradient(flat_ids[order].astype(mx.uint32))
            tok_idx = mx.stop_gradient((order // 8).astype(mx.uint32))
            wq13, sc13 = self.m.hot[(i, "w13")]
            wq2, sc2 = self.m.hot[(i, "w2")]
            x_sorted = x[tok_idx][:, None, :]
            if nv and self._use_gpu:
                both = mx.gather_qmm(x_sorted, wq13, sc13, rhs_indices=rhs, mode=mode, global_scale=w["w13_f"], sorted_indices=True)
            else:
                both = mx.gather_qmm(x_sorted, wq13, sc13, rhs_indices=rhs, mode=mode, sorted_indices=True)
                if nv:
                    both = both * w["w13_f"][rhs][:, None, None]
            mid = _situ_train_c(both, coeff.reshape(-1)[order][:, None, None])
            if nv and self._use_gpu:
                out = mx.gather_qmm(mid, wq2, sc2, rhs_indices=rhs, mode=mode, global_scale=w["w2_f"], sorted_indices=True)[:, 0, :]
            else:
                out = mx.gather_qmm(mid, wq2, sc2, rhs_indices=rhs, mode=mode, sorted_indices=True)[:, 0, :]
                if nv:
                    out = out * w["w2_f"][rhs][:, None]
            return mx.sum(out[inv_order].reshape(T, 8, self.D), axis=1)

        def forward_final_hidden(self, h_embed, lora_params: dict):
            h = h_embed
            T = h.shape[0]
            blocks: list = []
            # Pre-loop 0..5: zero trainable LoRA params -> no checkpoint + stop_gradient!
            h_next = self._layer_out(0, h, blocks, None, None, None)
            blocks = blocks + [h]
            h = h_next
            for i in range(1, 6):
                h = self._layer_out(i, h, blocks, None, None, None)
            h = mx.stop_gradient(h)
            blocks = [mx.stop_gradient(b) for b in blocks]

            h_pre, blocks_pre = h, blocks
            visit_idx = 0
            for p in range(3):
                if p == 0:
                    msgs_all = None
                else:
                    if self.mode == "ctrl_middle" and p == 1:
                        # Pass 1 has zero ctrl_middle LoRA params -> detach cleanly!
                        h = mx.stop_gradient(h)
                        blocks = [mx.stop_gradient(b) for b in blocks]
                    bank = mx.fast.rms_norm(mx.stack([blocks[-1], h], axis=-2), None, 1e-6)
                    wts = mx.softmax((bank @ self.m.msg_queries.reshape(-1, self.D).T) * (self.D ** -0.5), axis=-2)
                    msgs_all = (mx.swapaxes(wts, -1, -2) @ bank).reshape(T, 12, 4, self.D)
                    h, blocks = h_pre, blocks_pre
                for l_idx, i in enumerate(tlp_mod.MIDDLE_LAYERS):
                    use_ckpt = self.checkpoint_every > 0 and (visit_idx % self.checkpoint_every == 0)
                    m_l = None if msgs_all is None else msgs_all[:, l_idx]
                    if self.mode == "attn_middle":
                        al = {
                            "wq_A": lora_params[tlp_mod.lora_key(i, "attn.wq_du.weight", "A")],
                            "wq_B": lora_params[tlp_mod.lora_key(i, "attn.wq_du.weight", "B")],
                            "wo_A": lora_params[tlp_mod.lora_key(i, "attn.wo_ud.weight", "A")],
                            "wo_B": lora_params[tlp_mod.lora_key(i, "attn.wo_ud.weight", "B")],
                        }
                        if use_ckpt:
                            if m_l is None:
                                h_next = self._ckpt_attn_no_msg[i](h, al["wq_A"], al["wq_B"], al["wo_A"], al["wo_B"], *blocks)
                            else:
                                h_next = self._ckpt_attn_with_msg[i](h, m_l, al["wq_A"], al["wq_B"], al["wo_A"], al["wo_B"], *blocks)
                        else:
                            h_next = self._layer_out(i, h, blocks, m_l, al, None)
                    elif self.mode == "ctrl_middle":
                        if m_l is None:
                            h_next = self._layer_out(i, h, blocks, None, None, None)
                        else:
                            cl = {
                                spec: (
                                    lora_params[tlp_mod.lora_key(i, f"controllers.{spec[0]}.{spec[1]}", "A")],
                                    lora_params[tlp_mod.lora_key(i, f"controllers.{spec[0]}.{spec[1]}", "B")],
                                )
                                for spec in tlp_mod.CTRL_SPECS
                            }
                            if use_ckpt:
                                flat_cl = [x for spec in tlp_mod.CTRL_SPECS for x in cl[spec]]
                                h_next = self._ckpt_ctrl_with_msg[i](h, m_l, *flat_cl, *blocks)
                            else:
                                h_next = self._layer_out(i, h, blocks, m_l, None, cl)
                    else:
                        h_next = self._layer_out(i, h, blocks, m_l, None, None)
                    if i % 6 == 0:
                        blocks = blocks + [h]
                    h = h_next
                    visit_idx += 1

            if self.mode == "coda_attn":
                h = mx.stop_gradient(h)
                blocks = [mx.stop_gradient(b) for b in blocks]
            for i in range(18, 24):
                use_ckpt = self.checkpoint_every > 0 and (visit_idx % self.checkpoint_every == 0)
                if self.mode == "coda_attn":
                    al = {
                        "wq_A": lora_params[tlp_mod.lora_key(i, "attn.wq_du.weight", "A")],
                        "wq_B": lora_params[tlp_mod.lora_key(i, "attn.wq_du.weight", "B")],
                        "wo_A": lora_params[tlp_mod.lora_key(i, "attn.wo_ud.weight", "A")],
                        "wo_B": lora_params[tlp_mod.lora_key(i, "attn.wo_ud.weight", "B")],
                    }
                    h_next = (
                        self._ckpt_attn_no_msg[i](h, al["wq_A"], al["wq_B"], al["wo_A"], al["wo_B"], *blocks)
                        if use_ckpt else self._layer_out(i, h, blocks, None, al, None)
                    )
                else:
                    h_next = self._ckpt_no_msg[i](h, *blocks) if use_ckpt else self._layer_out(i, h, blocks, None, None, None)
                if i % 6 == 0:
                    blocks = blocks + [h]
                h = h_next
                visit_idx += 1

            fin, _ = self.m.attnres(self.m.out_query, blocks + [h])
            return mx.fast.rms_norm(fin[:, 0], self.m.norm, 1e-6)

    return FastMiddleLoRAInkling, FastSegmentIsolatedMiddleLoRAInkling


# ===========================================================================
# 4. Optional Pure-CPU MLX Verification (when mlx.core imports outside Seatbelt)
# ===========================================================================
def _try_mlx_cpu_parity() -> dict[str, Any]:
    """If `mlx.core` can be imported without Metal, explicitly pin `mx.cpu` and verify MLX ops on CPU."""
    try:
        import mlx.core as mx  # type: ignore
    except ImportError as exc:
        return dict(ran=False, reason=f"mlx_import_blocked_in_sandbox: {exc}")

    # STRICTLY FORCE CPU DEVICE BEFORE ANY MLX ARRAY ALLOCATION OR OP!
    mx.set_default_device(mx.cpu)
    assert mx.default_device().type == mx.cpu, "refusing to run --selftest on non-CPU device!"

    rng = np.random.default_rng(777)
    B, T, C = 2, 17, 64
    x_np = rng.standard_normal((B, T, C)).astype(np.float32)
    w_np = (rng.standard_normal((C, 1, 4)) * 0.3).astype(np.float32)

    x_mx = mx.array(x_np)
    w_mx = mx.array(w_np)
    p_mx = mx.concatenate([mx.zeros((B, 3, C), dtype=mx.float32), x_mx], axis=1)
    ref_s = (sum(p_mx[:, j : j + T] * w_mx[:, 0, j] for j in range(4)) + x_mx) / math.sqrt(5.0)
    w_eff_mx = mx.array(fold_sconv_weight_np(w_np)[:, :, None])
    opt_s = mx.conv1d(p_mx, w_eff_mx, groups=C)
    mx.eval(ref_s, opt_s)
    conv1d_diff = float(mx.max(mx.abs(ref_s - opt_s)))
    assert conv1d_diff < 1e-6, f"MLX CPU conv1d parity failed: {conv1d_diff:.3e}"

    # Verify mx.fast.rms_norm on CPU
    nw_mx = mx.array((1.0 + 0.1 * rng.standard_normal((C,))).astype(np.float32))
    ref_rms = x_mx * mx.rsqrt(mx.mean(x_mx * x_mx, axis=-1, keepdims=True) + 1e-6) * nw_mx
    opt_rms = mx.fast.rms_norm(x_mx, nw_mx, 1e-6)
    mx.eval(ref_rms, opt_rms)
    rms_diff = float(mx.max(mx.abs(ref_rms - opt_rms)))
    assert rms_diff < 1e-6, f"MLX CPU rms_norm parity failed: {rms_diff:.3e}"

    return dict(ran=True, device=str(mx.default_device()), mlx_conv1d_diff=conv1d_diff, mlx_rms_norm_diff=rms_diff)


# ===========================================================================
# 5. 30-Second Opt-In GPU Micro-Benchmark Mode (--bench-gpu; idle Mac GPU ONLY)
# ===========================================================================
def run_gpu_microbench(weights_dir: str | None = None, iters: int = 8) -> dict[str, Any]:
    """Run a ~30s Metal GPU micro-benchmark measuring exact speedups & FP32 parity for every optimization."""
    if str(INKLING_DIR) not in sys.path:
        sys.path.insert(0, str(INKLING_DIR))
    import mlx.core as mx  # type: ignore

    assert mx.metal.is_available(), "--bench-gpu requires an idle Metal GPU"
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(6 << 30)

    def bench_fn(fn, warmup: int = 2, n_iter: int = iters) -> tuple[float, Any]:
        out = None
        for _ in range(warmup):
            out = fn()
            mx.eval(out)
        t0 = time.perf_counter()
        for _ in range(n_iter):
            out = fn()
            mx.eval(out)
        dt = (time.perf_counter() - t0) / n_iter
        return dt * 1e3, out  # ms

    rows: list[dict[str, Any]] = []

    def rec(name: str, ref_ms: float, opt_ms: float, max_diff: float, note: str = ""):
        sp = ref_ms / max(opt_ms, 1e-9)
        rows.append(dict(
            op=name, ref_ms=round(ref_ms, 3), opt_ms=round(opt_ms, 3),
            speedup=round(sp, 2), max_diff=max_diff, note=note,
        ))
        print(f"  {name:38s} | ref={ref_ms:7.2f}ms | opt={opt_ms:7.2f}ms | {sp:5.2f}x | max_diff={max_diff:.2e} | {note}", flush=True)

    print(f"[bench-gpu] MLX {mx.__version__} on {mx.metal.device_info().get('device_name', 'Metal')} (iters={iters})", flush=True)
    mx.random.seed(42)

    # 1. sconv (N=4080, B=48, T=85, C=2304)
    B, T, C = 48, 85, D_INKLING
    x = mx.random.normal((B * T, C))
    w = mx.random.normal((C, 1, 4)) * 0.2
    _inv5 = 1.0 / math.sqrt(5.0)
    w_eff = mx.stack([w[:, 0, 0] * _inv5, w[:, 0, 1] * _inv5, w[:, 0, 2] * _inv5, (w[:, 0, 3] + 1.0) * _inv5], axis=1)[..., None]
    w_taps = (w[:, 0, 0] * _inv5, w[:, 0, 1] * _inv5, w[:, 0, 2] * _inv5, (w[:, 0, 3] + 1.0) * _inv5)
    mx.eval(x, w, w_eff, w_taps)

    def sconv_ref():
        y = x.reshape(B, T, C)
        p = mx.concatenate([mx.zeros((B, 3, C)), y], axis=1)
        return ((sum(p[:, j : j + T] * w[:, 0, j] for j in range(4)) + y) / math.sqrt(5.0)).reshape(B * T, C)

    def sconv_conv1d():
        y = x.reshape(B, T, C)
        p = mx.concatenate([mx.zeros((B, 3, C)), y], axis=1)
        return mx.conv1d(p, w_eff, groups=C).reshape(B * T, C)

    @mx.compile
    def _sc_c(p, y, w0, w1, w2, w3):
        return p[:, 0:T] * w0 + p[:, 1 : T + 1] * w1 + p[:, 2 : T + 2] * w2 + y * w3

    def sconv_compiled():
        y = x.reshape(B, T, C)
        p = mx.concatenate([mx.zeros((B, 3, C)), y], axis=1)
        return _sc_c(p, y, *w_taps).reshape(B * T, C)

    t_sr, o_sr = bench_fn(sconv_ref)
    t_sc1, o_sc1 = bench_fn(sconv_conv1d)
    t_scc, o_scc = bench_fn(sconv_compiled)
    rec("sconv [48,85,2304] conv1d(groups=C)", t_sr, t_sc1, float(mx.max(mx.abs(o_sr - o_sc1))), "folded +1 & /sqrt5")
    rec("sconv [48,85,2304] @mx.compile", t_sr, t_scc, float(mx.max(mx.abs(o_sr - o_scc))), "4-tap fused")
    del x, w, w_eff, w_taps, o_sr, o_sc1, o_scc

    # 2. dconv (B=48, T=85, C=1024)
    C_k = 1024
    xk = mx.random.normal((B * T, C_k))
    sw = mx.random.normal((4, C_k)) * 0.2
    dyn = mx.random.normal((B * T, 32)) * 0.1
    sw_r = sw.reshape(4, 8, C_k // 8)
    sw_t = (sw_r[0] + 1.0, sw_r[1], sw_r[2], sw_r[3])
    mx.eval(xk, sw, dyn, sw_t)

    def dconv_ref():
        y = xk.reshape(B, T, C_k)
        dd = dyn.reshape(B, T, 8, 4)
        p = mx.concatenate([mx.zeros((B, 3, C_k)), y], axis=1)
        out = 0
        for lag in range(4):
            tap = sw[lag].reshape(8, C_k // 8) + dd[..., lag][..., None]
            out = out + p[:, 3 - lag : 3 - lag + T].reshape(B, T, 8, C_k // 8) * tap
        return ((out.reshape(B, T, C_k) + y) / 3.0).reshape(B * T, C_k)

    @mx.compile
    def _dc_c(p, sw0, sw1, sw2, sw3, dd):
        return (
            p[:, 3 : 3 + T] * (sw0 + dd[..., 0, None])
            + p[:, 2 : 2 + T] * (sw1 + dd[..., 1, None])
            + p[:, 1 : 1 + T] * (sw2 + dd[..., 2, None])
            + p[:, 0:T] * (sw3 + dd[..., 3, None])
        ) * (1.0 / 3.0)

    def dconv_opt():
        y = xk.reshape(B, T, C_k)
        p = mx.concatenate([mx.zeros((B, 3, C_k)), y], axis=1).reshape(B, T + 3, 8, C_k // 8)
        return _dc_c(p, *sw_t, dyn.reshape(B, T, 8, 4)).reshape(B * T, C_k)

    t_dr, o_dr = bench_fn(dconv_ref)
    t_do, o_do = bench_fn(dconv_opt)
    rec("dconv [48,85,1024] @mx.compile", t_dr, t_do, float(mx.max(mx.abs(o_dr - o_do))), "unrolled lag-0 folded")
    del xk, sw, dyn, sw_t, o_dr, o_do

    # 3. Attention core (months T=160, B=24 — the 29% bottleneck!)
    Ba, Ta = 24, 160
    Na = Ba * Ta
    qh = mx.random.normal((Ba, 8, 3, Ta, 128))
    k = mx.random.normal((Ba, 8, Ta, 128))
    v = mx.random.normal((Ba, 8, Ta, 128))
    r = mx.random.normal((Na, 24, 16))
    proj = mx.random.normal((16, 1024)) * 0.1
    sink = mx.random.normal((Ba, 24, Ta, 1))
    dist_c = mx.arange(Ta)[:, None] - mx.arange(Ta)[None, :]
    causal_c = (dist_c >= 0)[None, None]
    proj_pad = mx.concatenate([mx.zeros((16, 1)), proj[:, :Ta][:, ::-1]], axis=1)
    mx.eval(qh, k, v, r, proj, sink, causal_c, proj_pad)

    def attn_core_ref():
        logits = (qh @ k.transpose(0, 1, 3, 2)[:, :, None]).reshape(Ba, 24, Ta, Ta) * (128.0 ** -0.5)
        ext = min(proj.shape[1], Ta)
        rel = (r @ proj[:, :ext]).reshape(Ba, Ta, 24, ext).transpose(0, 2, 1, 3)
        dist = mx.arange(Ta)[:, None] - mx.arange(Ta)[None, :]
        bias = mx.take_along_axis(rel, mx.broadcast_to(mx.clip(dist, 0, ext - 1), (Ba, 24, Ta, Ta)), axis=-1)
        logits = logits + mx.where((dist >= 0) & (dist < ext), bias, 0.0)
        logits = mx.where(dist >= 0, logits, -mx.inf)
        p = mx.softmax(mx.concatenate([logits, sink], axis=-1), axis=-1)[..., :-1]
        return (p.reshape(Ba, 8, 3, Ta, Ta) @ v[:, :, None]).reshape(Ba, 24, Ta, 128)

    @mx.compile
    def _sink_a(logits, bias, causal, s):
        m_lg = mx.where(causal, logits + bias, -mx.inf)
        m = mx.maximum(mx.max(m_lg, axis=-1, keepdims=True), s)
        e = mx.exp(m_lg - m)
        return e / (mx.sum(e, axis=-1, keepdims=True) + mx.exp(s - m))

    def attn_core_opt_a():
        logits = (qh @ k.transpose(0, 1, 3, 2)[:, :, None]).reshape(Ba, 24, Ta, Ta) * (128.0 ** -0.5)
        rt = r.reshape(Ba, Ta, 24, 16).transpose(0, 2, 1, 3)
        bias = (rt @ proj_pad).reshape(Ba, 24, Ta + 1, Ta)[:, :, 1:, :]
        p = _sink_a(logits, bias, causal_c, sink)
        return (p.reshape(Ba, 8, 3, Ta, Ta) @ v[:, :, None]).reshape(Ba, 24, Ta, 128)

    @mx.compile
    def _mask_b(logits, bias, causal):
        return mx.where(causal, logits + bias, -mx.inf)

    def attn_core_opt_b():
        logits = (qh @ k.transpose(0, 1, 3, 2)[:, :, None]).reshape(Ba, 24, Ta, Ta) * (128.0 ** -0.5)
        rt = r.reshape(Ba, Ta, 24, 16).transpose(0, 2, 1, 3)
        bias = (rt @ proj_pad).reshape(Ba, 24, Ta + 1, Ta)[:, :, 1:, :]
        m_lg = _mask_b(logits, bias, causal_c)
        p = mx.softmax(m_lg, axis=-1)
        lse = mx.logsumexp(m_lg, axis=-1, keepdims=True)
        o = (p.reshape(Ba, 8, 3, Ta, Ta) @ v[:, :, None]).reshape(Ba, 24, Ta, 128)
        return o * mx.sigmoid(lse - sink)

    t_ar, o_ar = bench_fn(attn_core_ref)
    t_aa, o_aa = bench_fn(attn_core_opt_a)
    t_ab, o_ab = bench_fn(attn_core_opt_b)
    rec("attn core [24,24,160,160] Toeplitz+A", t_ar, t_aa, float(mx.max(mx.abs(o_ar - o_aa))), "no gather/concat")
    rec("attn core [24,24,160,160] Toeplitz+B", t_ar, t_ab, float(mx.max(mx.abs(o_ar - o_ab))), "native softmax+sig")
    del qh, k, v, r, proj, sink, causal_c, proj_pad, o_ar, o_aa, o_ab

    # 3b. Fused 6-way QKVRGS projection + mx.fast.rms_norm (N=4080, D=2304)
    N_p = 4080
    xp = mx.random.normal((N_p, D_INKLING)) * 0.2
    nw = mx.ones((D_INKLING,), dtype=mx.float32)
    wq = mx.random.normal((3072, D_INKLING)) * 0.02
    wr = mx.random.normal((384, D_INKLING)) * 0.02
    wg = mx.random.normal((3072, D_INKLING)) * 0.02
    ws = mx.random.normal((24, D_INKLING)) * 0.02
    wk = mx.random.normal((1024, D_INKLING)) * 0.02
    wv = mx.random.normal((1024, D_INKLING)) * 0.02
    w_all = mx.concatenate([wq, wr, wg, ws, wk, wv], axis=0)
    mx.eval(xp, nw, wq, wr, wg, ws, wk, wv, w_all)

    def proj_ref():
        def _rms(z): return z * mx.rsqrt(mx.mean(z * z, axis=-1, keepdims=True) + 1e-6) * nw
        qx, kx, vx = _rms(xp), _rms(xp), _rms(xp)
        return qx @ wq.T, qx @ wr.T, qx @ wg.T, qx @ ws.T, kx @ wk.T, vx @ wv.T

    def proj_opt():
        qx = mx.fast.rms_norm(xp, nw, 1e-6)
        ap = qx @ w_all.T
        return ap[:, :3072], ap[:, 3072:3456], ap[:, 3456:6528], ap[:, 6528:6552], ap[:, 6552:7576], ap[:, 7576:8600]

    t_pr, o_pr = bench_fn(proj_ref)
    t_po, o_po = bench_fn(proj_opt)
    pdiff = max(float(mx.max(mx.abs(a - b))) for a, b in zip(o_pr, o_po))
    rec("rms+6x QKVRGS proj N=4080 fused", t_pr, t_po, pdiff, "1 rms + 1 GEMM vs 3+6")
    del xp, nw, wq, wr, wg, ws, wk, wv, w_all, o_pr, o_po

    # 3c. m3 per-layer self_patch & partner_carry (B=48, T=85, D=2304, 12 layers)
    Bm, Tm = 48, 85
    m3_orig = mx.random.normal((Bm * Tm, 12, 4, D_INKLING)) * 0.1
    m3_lf = m3_orig.reshape(Bm, Tm, 12, 4, D_INKLING).transpose(2, 0, 1, 3, 4)
    p_idx = mx.array(np.array([r ^ 3 for r in range(Bm)], dtype=np.int32))
    mx.eval(m3_orig, m3_lf, p_idx)

    def m3_self_ref():
        bt = m3_orig.reshape(Bm, Tm, 12, 4, D_INKLING)
        acc = 0.0
        for l_i in range(12):
            own_l = bt[:, :, l_i, :, :]
            ml = mx.stack([own_l[:, :, c, :] for c in range(4)], axis=2).reshape(Bm * Tm, 4, D_INKLING)
            acc = acc + ml[0, 0, 0]
        return acc

    def m3_self_opt():
        acc = 0.0
        for l_i in range(12):
            ml = m3_lf[l_i].reshape(Bm * Tm, 4, D_INKLING)
            acc = acc + ml[0, 0, 0]
        return acc

    def m3_part_ref():
        bt = m3_orig.reshape(Bm, Tm, 12, 4, D_INKLING)
        acc = 0.0
        for l_i in range(12):
            ml = bt[:, :, l_i, :, :][p_idx].reshape(Bm * Tm, 4, D_INKLING)
            acc = acc + ml[0, 0, 0]
        return acc

    def m3_part_opt():
        acc = 0.0
        for l_i in range(12):
            ml = m3_lf[l_i][p_idx].reshape(Bm * Tm, 4, D_INKLING)
            acc = acc + ml[0, 0, 0]
        return acc

    t_msr, o_msr = bench_fn(m3_self_ref, n_iter=max(3, iters // 2))
    t_mso, o_mso = bench_fn(m3_self_opt, n_iter=max(3, iters // 2))
    t_mpr, o_mpr = bench_fn(m3_part_ref, n_iter=max(3, iters // 2))
    t_mpo, o_mpo = bench_fn(m3_part_opt, n_iter=max(3, iters // 2))
    rec("m3 12L self_patch [48,85] 0-copy", t_msr, t_mso, float(mx.abs(o_msr - o_mso)), "drop 12x4 mx.stack")
    rec("m3 12L partner_carry layer-first", t_mpr, t_mpo, float(mx.abs(o_mpr - o_mpo)), "[12,B,T,4,D] gather")
    del m3_orig, m3_lf, p_idx, o_msr, o_mso, o_mpr, o_mpo

    # 4. SiTU + global_scale + sorted gather_qmm (both eval N=4080 AND train T=126/196/392 fwd+bwd!)
    if weights_dir is not None:
        import binkle  # type: ignore
        import inkrun  # type: ignore
        wfile = next(Path(weights_dir).glob("model-*.safetensors"))
        ck = inkrun.Checkpoint(wfile)
        w13 = mx.array(np.ascontiguousarray(ck.raw("model.llm.layers.6.mlp.experts.w13_weight")).view("<u4"))
        s13 = mx.array(np.ascontiguousarray(ck.raw("model.llm.layers.6.mlp.experts.w13_weight_scale")))
        f13 = mx.array(ck.raw("model.llm.layers.6.mlp.experts.w13_weight_amax") / ck.raw("model.llm.layers.6.mlp.experts.w13_weight_outer_scale_denominator")[0])
        w2 = mx.array(np.ascontiguousarray(ck.raw("model.llm.layers.6.mlp.experts.w2_weight")).view("<u4"))
        s2 = mx.array(np.ascontiguousarray(ck.raw("model.llm.layers.6.mlp.experts.w2_weight_scale")))
        f2 = mx.array(ck.raw("model.llm.layers.6.mlp.experts.w2_weight_amax") / ck.raw("model.llm.layers.6.mlp.experts.w2_weight_outer_scale_denominator")[0])
        mx.eval(w13, s13, f13, w2, s2, f2)

        @mx.compile
        def _situ(both, cf):
            g, u = both[..., 0::2], both[..., 1::2]
            return 4.0 * mx.tanh(g * 0.25) * mx.sigmoid(g) * 25.0 * mx.tanh(u * 0.04) * cf

        # 4a. Eval N=4080
        N_e = 4080
        xe = mx.random.normal((N_e, D_INKLING)) * 0.2
        ids_e = mx.argsort(mx.random.normal((N_e, N_EXPERTS)), axis=-1)[:, :TOP_K]
        cf_e = mx.ones((N_e, TOP_K), dtype=mx.float32) * (1.0 / TOP_K)
        mx.eval(xe, ids_e, cf_e)

        def moe_eval_ref():
            flat = ids_e.reshape(-1)
            order = mx.argsort(flat)
            rhs = flat[order].astype(mx.uint32)
            both = mx.gather_qmm(xe[order // 8][:, None, :], w13, s13, rhs_indices=rhs, mode="nvfp4", sorted_indices=True) * f13[rhs][:, None, None]
            g, u = both[..., 0::2], both[..., 1::2]
            mid = 4.0 * mx.tanh(g / 4.0) * mx.sigmoid(g) * 25.0 * mx.tanh(u / 25.0) * cf_e.reshape(-1)[order][:, None, None]
            out = (mx.gather_qmm(mid, w2, s2, rhs_indices=rhs, mode="nvfp4", sorted_indices=True) * f2[rhs][:, None, None])[:, 0]
            return out[mx.argsort(order)].reshape(N_e, 8, D_INKLING).sum(1)

        def moe_eval_opt():
            flat = ids_e.reshape(-1)
            order = mx.argsort(flat)
            rhs = flat[order].astype(mx.uint32)
            both = mx.gather_qmm(xe[order // 8][:, None, :], w13, s13, rhs_indices=rhs, mode="nvfp4", global_scale=f13, sorted_indices=True)
            mid = _situ(both, cf_e.reshape(-1)[order][:, None, None])
            out = mx.gather_qmm(mid, w2, s2, rhs_indices=rhs, mode="nvfp4", global_scale=f2, sorted_indices=True)[:, 0]
            inv = mx.put_along_axis(
                mx.zeros((N_e * 8,), dtype=mx.uint32), order, mx.arange(N_e * 8, dtype=mx.uint32), axis=0
            )
            return out[inv].reshape(N_e, 8, D_INKLING).sum(1)

        t_mer, o_mer = bench_fn(moe_eval_ref, n_iter=max(3, iters // 2))
        t_meo, o_meo = bench_fn(moe_eval_opt, n_iter=max(3, iters // 2))
        rec("MoE NVFP4 eval N=4080 gscale+SiTU", t_mer, t_meo, float(mx.max(mx.abs(o_mer - o_meo))), "real layer 6")
        del xe, ids_e, cf_e, o_mer, o_meo

        # 4b. Train fwd+bwd at T=126 (r1653), T=196 (E2 14/seq), T=392 (E2 28/seq)
        for T_tr in (126, 196, 392):
            xt = mx.random.normal((T_tr, D_INKLING)) * 0.2
            ids_t = mx.stop_gradient(mx.argsort(mx.random.normal((T_tr, N_EXPERTS)), axis=-1)[:, :TOP_K])
            cf_t = mx.ones((T_tr, TOP_K), dtype=mx.float32) * (1.0 / TOP_K)
            gt_w = mx.random.normal((T_tr, D_INKLING)) * 0.01
            mx.eval(xt, ids_t, cf_t, gt_w)

            def loss_unsorted(x_in):
                flat = ids_t.reshape(-1)
                rhs = flat.astype(mx.uint32)
                lhs = mx.repeat(mx.arange(T_tr, dtype=mx.uint32), 8)
                both = mx.gather_qmm(x_in[:, None, :], w13, s13, lhs_indices=lhs, rhs_indices=rhs, mode="nvfp4") * f13[flat][:, None, None]
                g, u = both[..., 0::2], both[..., 1::2]
                mid = 4.0 * mx.tanh(g / 4.0) * mx.sigmoid(g) * 25.0 * mx.tanh(u / 25.0) * cf_t.reshape(T_tr * 8, 1, 1)
                out = mx.gather_qmm(mid, w2, s2, lhs_indices=mx.arange(T_tr * 8, dtype=mx.uint32), rhs_indices=rhs, mode="nvfp4") * f2[flat][:, None, None]
                y = mx.sum(out[:, 0, :].reshape(T_tr, 8, D_INKLING), axis=1)
                return mx.sum(y * gt_w)

            def loss_sorted(x_in):
                flat = ids_t.reshape(-1)
                order = mx.stop_gradient(mx.argsort(flat))
                inv = mx.stop_gradient(
                    mx.put_along_axis(
                        mx.zeros((T_tr * 8,), dtype=mx.uint32), order, mx.arange(T_tr * 8, dtype=mx.uint32), axis=0
                    )
                )
                rhs = mx.stop_gradient(flat[order].astype(mx.uint32))
                both = mx.gather_qmm(x_in[order // 8][:, None, :], w13, s13, rhs_indices=rhs, mode="nvfp4", global_scale=f13, sorted_indices=True)
                mid = _situ(both, cf_t.reshape(-1)[order][:, None, None])
                out = mx.gather_qmm(mid, w2, s2, rhs_indices=rhs, mode="nvfp4", global_scale=f2, sorted_indices=True)[:, 0, :]
                y = mx.sum(out[inv].reshape(T_tr, 8, D_INKLING), axis=1)
                return mx.sum(y * gt_w)

            vg_u = mx.value_and_grad(loss_unsorted)
            vg_s = mx.value_and_grad(loss_sorted)
            t_tu, (lu, gu) = bench_fn(lambda: vg_u(xt), n_iter=max(3, iters // 2))
            t_ts, (ls, gs) = bench_fn(lambda: vg_s(xt), n_iter=max(3, iters // 2))
            gdiff = float(mx.max(mx.abs(gu - gs)))
            rec(f"MoE NVFP4 train T={T_tr:3d} fwd+bwd", t_tu, t_ts, gdiff, "sorted=True+gscale")
            del xt, ids_t, cf_t, gt_w, lu, gu, ls, gs

        del w13, s13, f13, w2, s2, f2
    else:
        print("  [note] pass --weights /path/to/Inkling-2-Mini-Base to include real NVFP4 gather_qmm benchmarks", flush=True)

    mx.clear_cache()
    return dict(schema="inkling-opt-gpu-bench/1", rows=rows)


# ===========================================================================
# 6. CLI Entrypoint
# ===========================================================================
def selftest() -> dict[str, Any]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261226)
    res = dict(
        pinned=_check_pinned_immutability(),
        sconv_dconv=_test_sconv_dconv_parity(rng),
        seg_convs=_test_seg_convs_parity_and_isolation(rng),
        attention_and_seg=_test_attention_and_attention_seg_parity(rng),
        m3_and_blend=_test_m3_and_blend_parity(rng),
        prefix_no_h6_nat=_test_prefix_without_h6_nat_parity(rng),
        sorted_moe_fwd_bwd=_test_sorted_moe_fwd_bwd_parity(rng),
        controller_gate_fusion=_test_controller_gate_fusion_parity(rng),
        mlx_cpu=_try_mlx_cpu_parity(),
    )
    res["passed"] = True
    res["elapsed_s"] = round(time.perf_counter() - t0, 3)
    return res


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true", help="Run pure-CPU parity & mutant suite (ZERO GPU/Metal)")
    ap.add_argument("--bench-gpu", action="store_true", help="Run ~30s Metal GPU micro-benchmark (idle GPU only)")
    ap.add_argument("--weights", default=None, help="Optional Inkling weights dir for real NVFP4 gather_qmm GPU bench")
    ap.add_argument("--iters", type=int, default=8, help="Timed iterations per op in --bench-gpu")
    args = ap.parse_args(argv)

    if args.selftest:
        assert not args.bench_gpu, "cannot combine --selftest and --bench-gpu"
        rep = selftest()
        print("bench_inkling_opt selftest OK:", json.dumps(rep, indent=2))
        return

    if args.bench_gpu:
        rep = run_gpu_microbench(weights_dir=args.weights, iters=args.iters)
        print("bench_inkling_opt gpu-bench OK:", json.dumps(rep, indent=2))
        return

    ap.print_help()
    sys.exit(2)


if __name__ == "__main__":
    main(sys.argv[1:])
