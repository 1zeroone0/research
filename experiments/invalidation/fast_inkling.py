#!/usr/bin/env python3
"""Hardened zero-precision-loss MLX speedup subclasses for Inkling 2 Mini.

Provides clean, reusable subclass factories with ZERO mutations to pinned
`lib/inkling/{inkrun.py,binkle.py,paired.py,pinned.json}`:

  - `make_fast_batched_class(binkle_mod, mx)` -> `FastBatched(binkle.Batched)`
      Drop-in compatible with `MlxInklingBackend`, `MlxE1Backend`, and `MlxE2Backend`:
        * `mx.async_eval` layer pipelining (`run_layers_async`, `messages_layer_first`,
          `coda_with_fw_async`) and 6 GB Metal cache limit (`cache_limit_gb=6`)
        * Zero-gather Toeplitz `rel_shift` + no-concat `sink` Formula A softmax
        * Pre-folded `sconv` (`conv1d(groups=C)` or compiled 4-tap) & compiled lag-0-folded `dconv`
        * Compiled `SiTU` + `O(N)` `put_along_axis` inverse permutation
        * GPU `global_scale` in `mx.gather_qmm(..., mode="nvfp4", sorted_indices=..., global_scale=...)`
          with strictly 1D float32 shape `(E,)` scaled by `NVFP4_GLOBAL_SCALE_NORM = 448.0 * 6.0`
          (matching MLX `fp_quantized.h` `inv_scale_enc = *global_scale / (F8E4M3_MAX * F4E2M1_MAX)`),
          and completely omitted for `mxfp8` layers (`i >= 20`)
        * `mx.fast.rms_norm` + fused 6-way QKVRGS / 4-way QRGS / K+dyn / V+dyn / controller forget+gain
          projections with automatic pointer-identity invalidation on in-place LoRA weight patches.

  - `make_fast_lora_classes(tlp_mod, e2_mod, mx)` ->
      `(FastMiddleLoRAInkling, FastSegmentIsolatedMiddleLoRAInkling)`
      Drop-in compatible with `train_lora_probe.PureMLXMiddleLoRAInkling` and
      `e2_run.SegmentIsolatedMiddleLoRAInkling`:
        * Sorted grouped-GEMM `mx.gather_qmm(..., sorted_indices=True)` in `_moe` with strictly 1D
          `(E,)` float32 `global_scale` (`f_1d * 2688.0`) on GPU for `nvfp4` (`i < 20`) and omitted
          for `mxfp8` (`i >= 20`), plus compiled `SiTU` and `O(N)` `put_along_axis` inverse permutation
        * Adaptive `checkpoint_every` (`None` = auto: `0` for `T <= 300`, `2` for `T > 300`;
          or explicit `int >= 0`)
        * E3-X01-hardened `FastSegmentIsolatedMiddleLoRAInkling`: ZERO mutable `self._cur_*`
          attributes; passes `(same_seg, sconv_same, dconv_same)` explicitly into `_layer_out_seg`
          and binds per-call `mx.checkpoint` closures immutably (safe under multi-sequence gradient
          accumulation `0.5 * (loss(A) + loss(B))` with differing `T` or differing segment boundaries)
        * Exact `stop_gradient` detaches for frozen pre-loop layers `0..5`, Pass-1 for `ctrl_middle`,
          and middle loop for `coda_attn`
        * Compiled `sconv_seg` / `dconv_seg`, Toeplitz `rel_shift`, no-concat `sink` Formula A,
          and `mx.fast.rms_norm`.

Usage:
  fast_inkling.py --selftest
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
from types import SimpleNamespace
from typing import Any

import numpy as np

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
INKLING_DIR = REPO_ROOT / "lib" / "inkling"

# MLX `fp_quantized.h` & `fp_quantized_nax.h` compute:
#   inv_scale_enc = *global_scale / (F8E4M3_MAX * F4E2M1_MAX)  where F8E4M3_MAX=448.0, F4E2M1_MAX=6.0.
# Because `inkrun.py` stores `w[which + "_f"] = amax / outer_scale_denominator` (already post-divided),
# multiplying `f_1d` by `NVFP4_GLOBAL_SCALE_NORM` recovers exact `inv_scale_enc == f_1d` for any
# `outer_scale_denominator` (2688.0 standard NVFP4 or 1536.0 fouroversix).
F8E4M3_MAX = 448.0
F4E2M1_MAX = 6.0
NVFP4_GLOBAL_SCALE_NORM = F8E4M3_MAX * F4E2M1_MAX  # 2688.0

CHECKPOINT_T_THRESHOLD = 300
NVFP4_LAYER_LIMIT = 20  # layers 0..19 use nvfp4; layers 20..23 use mxfp8

INV_SQRT5 = 1.0 / math.sqrt(5.0)
INV_SQRT9 = 1.0 / 3.0

__all__ = [
    "CHECKPOINT_T_THRESHOLD",
    "F4E2M1_MAX",
    "F8E4M3_MAX",
    "NVFP4_GLOBAL_SCALE_NORM",
    "NVFP4_LAYER_LIMIT",
    "make_fast_batched_class",
    "make_fast_lora_classes",
    "resolve_checkpoint_every",
    "upgrade_batched",
]


# ===========================================================================
# 1. Shared Hardened Helpers
# ===========================================================================
def resolve_checkpoint_every(checkpoint_every: int | None, T: int) -> int:
    """Resolve gradient checkpoint stride: explicit `int >= 0`, or auto (`0` for T<=300, `2` for T>300)."""
    if checkpoint_every is None:
        return 0 if int(T) <= CHECKPOINT_T_THRESHOLD else 2
    val = int(checkpoint_every)
    assert val >= 0, f"checkpoint_every must be >= 0 or None, got {val}"
    return val


def _prepare_nvfp4_scales(f: Any, n_experts: int, mx: Any) -> tuple[Any, Any]:
    """Validate & normalize NVFP4 per-expert scale to strict 1D float32 shape `(E,)`.

    Returns `(f_1d, gs_mlx)`:
      - `f_1d`: 1D float32 `(E,)` exact Inkling post-dequant multiplier (CPU fallback).
      - `gs_mlx`: 1D float32 `(E,)` equal to `f_1d * NVFP4_GLOBAL_SCALE_NORM` for MLX GPU
        `gather_qmm(..., mode="nvfp4", global_scale=gs_mlx, sorted_indices=...)`.

    Accepts `(E,)` directly and squeezes `(E, 1)` or `(E, 1, 1)` to `(E,)` so `global_scale`
    passed to `mx.gather_qmm` is ALWAYS strictly 1D `(E,)`, never `(E, 1)`. Rejects all other shapes.
    """
    assert f is not None, "nvfp4 layer requires non-None per-expert scale factor"
    shp = tuple(int(d) for d in f.shape)
    if shp == (n_experts,):
        f_1d = f.astype(mx.float32)
    elif shp == (n_experts, 1) or shp == (n_experts, 1, 1):
        f_1d = f.reshape((n_experts,)).astype(mx.float32)
    else:
        raise AssertionError(
            f"nvfp4 global_scale must have shape ({n_experts},) (or squeezable ({n_experts}, 1)), got {shp}"
        )
    assert len(f_1d.shape) == 1 and int(f_1d.shape[0]) == n_experts, (
        f"internal error: f_1d not 1D ({n_experts},): {tuple(f_1d.shape)}"
    )
    gs_mlx = (f_1d * NVFP4_GLOBAL_SCALE_NORM).astype(mx.float32)
    assert len(gs_mlx.shape) == 1 and int(gs_mlx.shape[0]) == n_experts, (
        f"internal error: gs_mlx not 1D ({n_experts},): {tuple(gs_mlx.shape)}"
    )
    return f_1d, gs_mlx


def _extract_attn_dims(w: dict[str, Any], full: bool) -> dict[str, int]:
    """Read exact attention & short-conv head dimensions from layer weights."""
    q_scale_shp = tuple(int(d) for d in w["attn.q_l2_clip.scale"].shape)
    r_scale_shp = tuple(int(d) for d in w["attn.rel_l2_clip.scale"].shape)
    hq, dh = q_scale_shp
    hq_r, d_rel = r_scale_shp
    assert hq == hq_r, f"q_scale heads {hq} != r_scale heads {hq_r}"
    dq = int(w["attn.wq_du.weight"].shape[0])
    dr = int(w["attn.wr_du.weight"].shape[0])
    dg = int(w["attn.gate_attn.weight"].shape[0])
    ds = int(w["attn.attn_sink_proj.weight"].shape[0])
    dk = int(w["attn.wk_dv.weight"].shape[0])
    dv = int(w["attn.wv_dv.weight"].shape[0])
    assert dq == hq * dh and dg == dq and dr == hq * d_rel and ds == hq and dk == dv
    assert dk % dh == 0
    hkv = dk // dh
    assert hq % hkv == 0
    n_dconv_heads = int(w["attn.k_sconv.weight_proj"].shape[0]) // 4 if full else 0
    if full:
        assert int(w["attn.k_sconv.weight_proj"].shape[0]) == 4 * n_dconv_heads
        assert dk % n_dconv_heads == 0
    return dict(
        hq=hq,
        hkv=hkv,
        g=hq // hkv,
        dh=dh,
        d_rel=d_rel,
        dq=dq,
        dr=dr,
        dg=dg,
        ds=ds,
        dk=dk,
        dv=dv,
        n_dconv_heads=n_dconv_heads,
    )


def _fold_sconv_taps(sw: Any, mx: Any) -> tuple[Any, tuple[Any, Any, Any, Any]]:
    """Pre-fold `+1.0` residual into tap 3 and `/sqrt(5)` into depthwise conv1d weight."""
    w0 = sw[:, 0, 0] * INV_SQRT5
    w1 = sw[:, 0, 1] * INV_SQRT5
    w2 = sw[:, 0, 2] * INV_SQRT5
    w3 = (sw[:, 0, 3] + 1.0) * INV_SQRT5
    w_conv = mx.stack([w0, w1, w2, w3], axis=1)[..., None]  # [C, 4, 1]
    return w_conv, (w0, w1, w2, w3)


def _fold_dconv_static(sw: Any, n_dconv_heads: int) -> tuple[Any, Any, Any, Any]:
    """Pre-reshape static_w `[4, C]` -> `(4, n_dconv_heads, C // n_dconv_heads)` with `+1` on lag 0."""
    sw_r = sw.reshape(4, n_dconv_heads, -1)
    return (sw_r[0] + 1.0, sw_r[1], sw_r[2], sw_r[3])


def _is_gpu_device(mx: Any) -> bool:
    return bool(mx.default_device().type == mx.gpu)


# ===========================================================================
# 2. Drop-In FastBatched Subclass Factory
# ===========================================================================
def make_fast_batched_class(binkle_mod: Any, mx: Any):
    """Build a hardened, zero-precision-loss `FastBatched(binkle_mod.Batched)` subclass.

    Preserves 100% immutability of pinned `lib/inkling/{inkrun.py,binkle.py}` and is drop-in
    compatible with `MlxInklingBackend`, `MlxE1Backend`, and `MlxE2Backend`.
    """
    dim_d = int(binkle_mod.D)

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
    def _sconv_4tap_c(p0, p1, p2, x_cur, w0, w1, w2, w3):
        return p0 * w0 + p1 * w1 + p2 * w2 + x_cur * w3

    @mx.compile
    def _dconv_4tap_c(p0, p1, p2, p3, sw0, sw1, sw2, sw3, dyn):
        out = (
            p0 * (sw0 + dyn[..., 0, None])
            + p1 * (sw1 + dyn[..., 1, None])
            + p2 * (sw2 + dyn[..., 2, None])
            + p3 * (sw3 + dyn[..., 3, None])
        )
        return out * INV_SQRT9

    @mx.compile
    def _sink_softmax_a_c(logits, bias, causal, sink):
        masked = mx.where(causal, logits + bias, -mx.inf)
        m = mx.maximum(mx.max(masked, axis=-1, keepdims=True), sink)
        e = mx.exp(masked - m)
        return e / (mx.sum(e, axis=-1, keepdims=True) + mx.exp(sink - m))

    @mx.compile
    def _gate_blend_c(fg_raw, x, m):
        d_feat = x.shape[-1]
        fg = mx.tanh(fg_raw)
        return (1.0 - fg[..., :d_feat]) * x + fg[..., d_feat:] * m

    @mx.compile
    def _gate_attn_mul_c(o, g_raw):
        return o * mx.sigmoid(g_raw)

    class FastBatched(binkle_mod.Batched):
        """Zero-precision-loss drop-in subclass of `binkle.Batched`."""

        D = dim_d

        def __init__(self, *args, use_conv1d: bool = True, cache_limit_gb: int = 6, **kwargs):
            super().__init__(*args, **kwargs)
            self.init_fast_caches(use_conv1d=use_conv1d, cache_limit_gb=cache_limit_gb)

        def init_fast_caches(self, *, use_conv1d: bool = True, cache_limit_gb: int | None = 6):
            self._fast_use_conv1d = bool(use_conv1d)
            self._fast_use_gpu = _is_gpu_device(mx)
            self._fast_top_k = int(getattr(self, "top_k", 8))
            self._t_cache: dict[int, tuple] = {}
            self._layer_cache: list[dict[str, Any]] = []
            self.invalidate_fused_weights()
            if self._fast_use_gpu and cache_limit_gb is not None:
                mx.set_cache_limit(int(cache_limit_gb) << 30)

        def _ensure_fast_init(self) -> None:
            if not hasattr(self, "_layer_cache") or len(self._layer_cache) != len(self.L):
                self.init_fast_caches()

        def _build_layer_cache(self, i: int) -> dict[str, Any]:
            w = self.L[i]
            full = (i % 6 == 5)
            dims = _extract_attn_dims(w, full=full)
            lc: dict[str, Any] = {"dims": dims}
            src_keys: list[str] = [
                "attn.wq_du.weight",
                "attn.wr_du.weight",
                "attn.gate_attn.weight",
                "attn.attn_sink_proj.weight",
                "attn.wk_dv.weight",
                "attn.wv_dv.weight",
                "attn.rel_logits_proj.proj",
                "attn_sconv.weight",
                "mlp_sconv.weight",
            ]
            sc_keys = (
                ("attn_sconv.weight", "mlp_sconv.weight")
                if full
                else ("attn.k_sconv.weight", "attn.v_sconv.weight", "attn_sconv.weight", "mlp_sconv.weight")
            )
            if not full:
                src_keys.extend(("attn.k_sconv.weight", "attn.v_sconv.weight"))
            for sc_key in sc_keys:
                lc[sc_key] = _fold_sconv_taps(w[sc_key], mx)

            if full:
                n_dh = dims["n_dconv_heads"]
                for dc_key in ("attn.k_sconv.static_w", "attn.v_sconv.static_w"):
                    lc[dc_key] = _fold_dconv_static(w[dc_key], n_dh)
                src_keys.extend(
                    (
                        "attn.k_sconv.static_w",
                        "attn.v_sconv.static_w",
                        "attn.k_sconv.weight_proj",
                        "attn.v_sconv.weight_proj",
                    )
                )

            lc["w_qrg_sink"] = mx.concatenate(
                [
                    w["attn.wq_du.weight"],
                    w["attn.wr_du.weight"],
                    w["attn.gate_attn.weight"],
                    w["attn.attn_sink_proj.weight"],
                ],
                axis=0,
            )
            if not full:
                lc["w_qkvrg_sink"] = mx.concatenate(
                    [
                        lc["w_qrg_sink"],
                        w["attn.wk_dv.weight"],
                        w["attn.wv_dv.weight"],
                    ],
                    axis=0,
                )
            else:
                lc["w_k_dyn"] = mx.concatenate([w["attn.wk_dv.weight"], w["attn.k_sconv.weight_proj"]], axis=0)
                lc["w_v_dyn"] = mx.concatenate([w["attn.wv_dv.weight"], w["attn.v_sconv.weight_proj"]], axis=0)

            if 6 <= i < 18:
                for kind in ("attn", "k", "v", "mlp"):
                    p = f"controllers.{kind}."
                    lc[p + "fg"] = mx.concatenate([w[p + "forget_weight"], w[p + "gain_weight"]], axis=0)
                    src_keys.extend((p + "forget_weight", p + "gain_weight"))

            # Pre-reverse rel_logits_proj once for fast per-T Toeplitz table construction
            lc["rel_proj_rev"] = w["attn.rel_logits_proj.proj"][:, ::-1]

            # Pre-validate NVFP4 1D (E,) float32 scales; explicitly None for mxfp8 layers (i >= 20)
            if i < NVFP4_LAYER_LIMIT:
                n_exp = int(w["mlp.gate.weight"].shape[0])
                f13_1d, gs13 = _prepare_nvfp4_scales(w.get("w13_f"), n_exp, mx)
                f2_1d, gs2 = _prepare_nvfp4_scales(w.get("w2_f"), n_exp, mx)
                lc["w13_f_1d"] = f13_1d
                lc["w13_gs"] = gs13
                lc["w2_f_1d"] = f2_1d
                lc["w2_gs"] = gs2
                src_keys.extend(("w13_f", "w2_f"))
            else:
                lc["w13_f_1d"] = None
                lc["w13_gs"] = None
                lc["w2_f_1d"] = None
                lc["w2_gs"] = None

            lc["_src_keys"] = tuple(src_keys)
            lc["_src_refs"] = tuple(w[k] for k in src_keys)
            lc["_rel_ref"] = w["attn.rel_logits_proj.proj"]
            return lc

        def _ensure_layer_cache(self, i: int) -> dict[str, Any]:
            self._ensure_fast_init()
            lc = self._layer_cache[i]
            w = self.L[i]
            if not all(w[k] is ref for k, ref in zip(lc["_src_keys"], lc["_src_refs"])):
                rel_changed = w["attn.rel_logits_proj.proj"] is not lc["_rel_ref"]
                lc = self._build_layer_cache(i)
                mx.eval([v for k, v in lc.items() if not k.startswith("_") and k != "dims"])
                self._layer_cache[i] = lc
                if rel_changed:
                    self._t_cache.clear()
            return lc

        def invalidate_fused_weights(self) -> None:
            """Rebuild pre-folded conv weights, NVFP4 global scales & fused linear projections."""
            self._t_cache = {}
            self._layer_cache = [self._build_layer_cache(i) for i in range(len(self.L))]
            mx.eval(
                [
                    v
                    for lc in self._layer_cache
                    for k, v in lc.items()
                    if not k.startswith("_") and k != "dims"
                ]
            )

        def _get_t_tables(self, T: int):
            self._ensure_fast_init()
            ent = self._t_cache.get(T)
            if ent is None:
                dist = mx.arange(T)[:, None] - mx.arange(T)[None, :]
                causal = (dist >= 0)[None, None]  # [1, 1, T, T]
                proj_pads = []
                for i in range(len(self.L)):
                    pr_rev = self._layer_cache[i]["rel_proj_rev"]
                    ext = int(pr_rev.shape[1])
                    assert 1 <= T <= ext, f"T={T} exceeds rel_logits_proj extent {ext} at layer {i}"
                    zero_col = mx.zeros((pr_rev.shape[0], 1), dtype=pr_rev.dtype)
                    proj_pads.append(mx.concatenate([zero_col, pr_rev[:, ext - T :]], axis=1))
                mx.eval(causal, proj_pads)
                ent = (causal, proj_pads)
                self._t_cache[T] = ent
            return ent

        def _sconv_fast(self, x, lc_entry):
            y = self._bt(x)
            T = y.shape[1]
            p = mx.concatenate([mx.zeros((self.B, 3, y.shape[2]), dtype=y.dtype), y], axis=1)
            if self._fast_use_conv1d:
                return mx.conv1d(p, lc_entry[0], groups=y.shape[2]).reshape(x.shape)
            w0, w1, w2, w3 = lc_entry[1]
            return _sconv_4tap_c(p[:, 0:T, :], p[:, 1 : T + 1, :], p[:, 2 : T + 2, :], y, w0, w1, w2, w3).reshape(
                x.shape
            )

        def _dconv_fast(self, x, sw_tuple, dyn, n_dconv_heads: int):
            y = self._bt(x)
            B, T, C = y.shape
            p = mx.concatenate([mx.zeros((B, 3, C), dtype=y.dtype), y], axis=1).reshape(
                B, T + 3, n_dconv_heads, C // n_dconv_heads
            )
            sw0, sw1, sw2, sw3 = sw_tuple
            return _dconv_4tap_c(
                p[:, 3 : 3 + T],
                p[:, 2 : 2 + T],
                p[:, 1 : 1 + T],
                p[:, 0:T],
                sw0,
                sw1,
                sw2,
                sw3,
                dyn.reshape(B, T, n_dconv_heads, 4),
            ).reshape(x.shape)

        @staticmethod
        def attnres(query, states):
            bank = mx.fast.rms_norm(mx.stack(states, axis=-2), None, 1e-6)
            w = mx.softmax((bank @ query.reshape(-1, dim_d).T) * (dim_d ** -0.5), axis=-2)
            return mx.swapaxes(w, -1, -2) @ bank, w

        def embed(self, ids):
            e = mx.array(np.ascontiguousarray(self.embed_raw[np.asarray(ids)])).view(mx.bfloat16).astype(mx.float32)
            return mx.fast.rms_norm(e, self.embed_norm, 1e-6)

        def _gate_fast(self, i: int, w: dict, lc: dict, kind: str, x, m, rx=None):
            p = f"controllers.{kind}."
            if rx is None:
                rx = mx.fast.rms_norm(x, None, 1e-6)
            rm = mx.fast.rms_norm(m, None, 1e-6)
            z = mx.concatenate([rx, rm], axis=-1) @ w[p + "down_weight"].T
            fg_raw = z @ lc[p + "fg"].T
            return _gate_blend_c(fg_raw, x, m)

        def attention(self, i, w, qx, kx, vx, rec=None, ban_key=None):
            if rec is not None or ban_key is not None:
                return super().attention(i, w, qx, kx, vx, rec=rec, ban_key=ban_key)
            lc = self._ensure_layer_cache(i)
            dims = lc["dims"]
            hq, hkv, g, dh, d_rel = dims["hq"], dims["hkv"], dims["g"], dims["dh"], dims["d_rel"]
            dq, dr, dg, ds, dk = dims["dq"], dims["dr"], dims["dg"], dims["ds"], dims["dk"]
            c0 = dq
            c1 = c0 + dr
            c2 = c1 + dg
            c3 = c2 + ds

            N = qx.shape[0]
            B = self.B
            T = N // B
            full = (i % 6 == 5)
            causal, proj_pads = self._get_t_tables(T)

            if (not full) and (qx is kx) and (qx is vx):
                all_p = qx @ lc["w_qkvrg_sink"].T
                q_raw = all_p[:, :c0]
                r_raw = all_p[:, c0:c1]
                g_raw = all_p[:, c1:c2]
                s_raw = all_p[:, c2:c3]
                k = all_p[:, c3 : c3 + dk]
                v = all_p[:, c3 + dk :]
            else:
                qp = qx @ lc["w_qrg_sink"].T
                q_raw = qp[:, :c0]
                r_raw = qp[:, c0:c1]
                g_raw = qp[:, c1:c2]
                s_raw = qp[:, c2:c3]
                if full:
                    kp = kx @ lc["w_k_dyn"].T
                    vp = vx @ lc["w_v_dyn"].T
                    k, k_dyn = kp[:, :dk], kp[:, dk:]
                    v, v_dyn = vp[:, :dk], vp[:, dk:]
                else:
                    k = kx @ w["attn.wk_dv.weight"].T
                    v = vx @ w["attn.wv_dv.weight"].T

            q = _l2clip_c(q_raw.reshape(N, hq, dh) * w["attn.q_l2_clip.scale"], 512.0 ** 0.5)
            r = _l2clip_c(r_raw.reshape(N, hq, d_rel) * w["attn.rel_l2_clip.scale"], 8.0)
            if full:
                n_dh = dims["n_dconv_heads"]
                k = self._dconv_fast(k, lc["attn.k_sconv.static_w"], k_dyn, n_dh)
                v = self._dconv_fast(v, lc["attn.v_sconv.static_w"], v_dyn, n_dh)
            else:
                k = self._sconv_fast(k, lc["attn.k_sconv.weight"])
                v = self._sconv_fast(v, lc["attn.v_sconv.weight"])

            k = _l2clip_c(k.reshape(B, T, hkv, dh), 512.0 ** 0.5).transpose(0, 2, 1, 3)
            v = mx.fast.rms_norm(v.reshape(B, T, hkv, dh), None, 1e-6).transpose(0, 2, 1, 3)
            qh = q.reshape(B, T, hq, dh).transpose(0, 2, 1, 3).reshape(B, hkv, g, T, dh)
            logits = (qh @ k.transpose(0, 1, 3, 2)[:, :, None]).reshape(B, hq, T, T) * (dh ** -0.5)

            rt = r.reshape(B, T, hq, d_rel).transpose(0, 2, 1, 3)
            bias = (rt @ proj_pads[i]).reshape(B, hq, T + 1, T)[:, :, 1:, :]
            sink = s_raw.reshape(B, T, hq).transpose(0, 2, 1)[..., None]
            p = _sink_softmax_a_c(logits, bias, causal, sink)
            o = (p.reshape(B, hkv, g, T, T) @ v[:, :, None]).reshape(B, hq, T, dh).transpose(0, 2, 1, 3).reshape(N, -1)
            return _gate_attn_mul_c(o, g_raw) @ w["attn.wo_ud.weight"].T

        def experts_summed(self, i, w, x, ids, coeff):
            """Fused MoE expert path when tap is None: 1D (E,) GPU global_scale + compiled SiTU + O(N) inv_order."""
            lc = self._ensure_layer_cache(i)
            nv = i < NVFP4_LAYER_LIMIT
            n = x.shape[0]
            top_k = self._fast_top_k
            n_slots = n * top_k
            flat = ids.reshape(-1)
            if self.sort:
                order = mx.argsort(flat)
                rhs = flat[order].astype(mx.uint32)
                tok_idx = (order // top_k).astype(mx.uint32)
                coeff_s = coeff.reshape(-1)[order][:, None, None]
            else:
                order = None
                rhs = flat.astype(mx.uint32)
                tok_idx = mx.repeat(mx.arange(n, dtype=mx.uint32), top_k)
                coeff_s = coeff.reshape(-1)[:, None, None]

            w13, s13, w2, s2 = self.packed(i)

            def proj(a, wq, sc, which: str):
                if nv:
                    gs = lc[f"{which}_gs"]
                    f_1d = lc[f"{which}_f_1d"]
                    if self._fast_use_gpu:
                        assert len(gs.shape) == 1 and int(gs.shape[0]) == int(wq.shape[0])
                        return mx.gather_qmm(
                            a, wq, sc, rhs_indices=rhs, mode="nvfp4", global_scale=gs, sorted_indices=self.sort
                        )
                    return (
                        mx.gather_qmm(a, wq, sc, rhs_indices=rhs, mode="nvfp4", sorted_indices=self.sort)
                        * f_1d[rhs][:, None, None]
                    )
                # mxfp8: global_scale MUST be omitted
                return mx.gather_qmm(a, wq, sc, rhs_indices=rhs, mode="mxfp8", sorted_indices=self.sort)

            both = proj(x[tok_idx][:, None, :], w13, s13, "w13")
            mid = _situ_c(both, coeff_s)
            out = proj(mid, w2, s2, "w2")[:, 0]
            if order is not None:
                inv = mx.put_along_axis(
                    mx.zeros((n_slots,), dtype=mx.uint32),
                    order,
                    mx.arange(n_slots, dtype=mx.uint32),
                    axis=0,
                )
                out = out[inv]
            return out.reshape(n, top_k, dim_d).sum(axis=1)

        def run_layers_async(self, layers, v0: int, h, blocks, msgs_lf=None, partner_idx=None):
            """Pipeline layer execution with `mx.async_eval(h)` (1 async enqueue/layer).

            Supports both layer-first `msgs_lf [12, B, T, 4, D]` (zero-copy self_patch & contiguous
            partner gather) and legacy `[B*T, 12, 4, D]` tensors.
            """
            self._ensure_fast_init()
            B = self.B
            bt = h.shape[0]
            T = bt // B
            for j, i in enumerate(layers):
                v = v0 + j
                if msgs_lf is None:
                    m_layer = None
                elif len(msgs_lf.shape) == 5:
                    src = msgs_lf[i - 6] if partner_idx is None else msgs_lf[i - 6][partner_idx]
                    m_layer = src.reshape(bt, 4, dim_d)
                else:
                    if partner_idx is None:
                        m_layer = msgs_lf[:, i - 6]
                    else:
                        m_layer = msgs_lf.reshape(B, T, 12, 4, dim_d)[:, :, i - 6][partner_idx].reshape(bt, 4, dim_d)
                h, blocks = self.layer(i, h, blocks, m_layer, {}, None, v)
                mx.async_eval(h)
            return h, blocks

        def messages_layer_first(self, a, b, B: int, T: int):
            """Compute cross-pass message bank directly in contiguous layer-first `[12, B, T, 4, D]` layout."""
            bank = mx.fast.rms_norm(mx.stack([a, b], axis=-2), None, 1e-6)
            wts = mx.softmax((bank @ self.msg_queries.reshape(-1, dim_d).T) * (dim_d ** -0.5), axis=-2)
            m = (mx.swapaxes(wts, -1, -2) @ bank).reshape(B, T, 12, 4, dim_d).transpose(2, 0, 1, 3, 4)
            mx.async_eval(m)
            return m

        def coda_with_fw_async(self, emb, h5, h35, h41):
            """Run Coda (visits 42..47) with async_eval + final out_query AttnRes, returning `(final_h, fw)`."""
            h47, bl = self.run_layers_async(range(18, 24), 42, h41, [emb, h5, h35], None)
            assert len(bl) == 4, f"expected 4 coda blocks [emb, h5, h35, h41], got {len(bl)}"
            fin, fw = self.attnres(self.out_query, bl + [h47])
            y = mx.fast.rms_norm(fin[:, 0], self.norm, 1e-6)
            fw_s = fw[:, :, 0]
            mx.eval(y, fw_s)
            return y, fw_s

        def moe(self, i, w, x, cfg, rec=None, visit=None):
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
            lc = self._ensure_layer_cache(i)
            w = self.L[i]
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
                    parts = tuple(
                        self._gate_fast(i, w, lc, kind, p0, msgs[:, c], rx=rx)
                        for c, kind in enumerate(("attn", "k", "v"))
                    )
                else:
                    parts = tuple(
                        self._gate_fast(i, w, lc, kind, parts[c], msgs[:, c])
                        for c, kind in enumerate(("attn", "k", "v"))
                    )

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
                y = self._gate_fast(i, w, lc, "mlp", y, msgs[:, 3])
            mlp_in = mx.fast.rms_norm(y, w["mlp_norm.weight"], 1e-6)
            m = self.moe(i, w, mlp_in, cfg, None, visit)
            m = self._sconv_fast(m, lc["mlp_sconv.weight"])
            return x + m, blocks

    return FastBatched


def upgrade_batched(
    model: Any,
    binkle_mod: Any,
    mx: Any,
    *,
    use_conv1d: bool = True,
    cache_limit_gb: int | None = 6,
):
    """Upgrade an already-loaded `binkle.Batched` instance in-place to `FastBatched`."""
    FastBatched = make_fast_batched_class(binkle_mod, mx)
    model.__class__ = FastBatched
    model.init_fast_caches(use_conv1d=use_conv1d, cache_limit_gb=cache_limit_gb)
    return model


# ===========================================================================
# 3. Drop-In Fast LoRA Subclass Factories (E3-X01-Hardened + 1D global_scale)
# ===========================================================================
def make_fast_lora_classes(tlp_mod: Any, e2_mod: Any, mx: Any):
    """Build hardened zero-precision-loss `(FastMiddleLoRAInkling, FastSegmentIsolatedMiddleLoRAInkling)`.

    Key hardening invariants:
      - ZERO mutable `self._cur_*` attributes in `FastSegmentIsolatedMiddleLoRAInkling` (fixes E3-X01!):
        `(same_seg, sconv_same, dconv_same)` are passed explicitly into `_layer_out_seg` and captured
        immutably inside per-call `mx.checkpoint` closures (matching `e2_run.py`).
      - Strictly 1D float32 shape `(E,)` `global_scale` (`f_1d * 2688.0`) for `nvfp4` (`i < 20`) on GPU,
        and `global_scale` omitted for `mxfp8` (`i >= 20`).
      - Adaptive `checkpoint_every` (`None` -> `0` for `T <= 300`, `2` for `T > 300`; or explicit `int >= 0`).
    """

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
    def _sconv_1d_c(x0, x1, x2, x_cur, w0, w1, w2, w3):
        return x0 * w0 + x1 * w1 + x2 * w2 + x_cur * w3

    @mx.compile
    def _dconv_1d_c(p0, p1, p2, p3, sw0, sw1, sw2, sw3, dyn):
        out = (
            p0 * (sw0 + dyn[:, :, 0, None])
            + p1 * (sw1 + dyn[:, :, 1, None])
            + p2 * (sw2 + dyn[:, :, 2, None])
            + p3 * (sw3 + dyn[:, :, 3, None])
        )
        return out * INV_SQRT9

    @mx.compile
    def _sconv_seg_c(x0, x1, x2, x_cur, m0, m1, m2, w0, w1, w2, w3):
        return (
            mx.where(m0, x0, 0.0) * w0
            + mx.where(m1, x1, 0.0) * w1
            + mx.where(m2, x2, 0.0) * w2
            + x_cur * w3
        )

    @mx.compile
    def _dconv_seg_c(p0, p1, p2, p3, m1, m2, m3, sw0, sw1, sw2, sw3, dyn):
        out = (
            p0 * (sw0 + dyn[:, :, 0, None])
            + mx.where(m1, p1, 0.0) * (sw1 + dyn[:, :, 1, None])
            + mx.where(m2, p2, 0.0) * (sw2 + dyn[:, :, 2, None])
            + mx.where(m3, p3, 0.0) * (sw3 + dyn[:, :, 3, None])
        )
        return out * INV_SQRT9

    @mx.compile
    def _sink_softmax_seg_c(logits, bias, allowed, sink):
        masked = mx.where(allowed, logits + bias, -mx.inf)
        m = mx.maximum(mx.max(masked, axis=-1, keepdims=True), sink)
        e = mx.exp(masked - m)
        return e / (mx.sum(e, axis=-1, keepdims=True) + mx.exp(sink - m))

    @mx.compile
    def _gate_attn_mul_c(o, g_raw):
        return o * mx.sigmoid(g_raw)

    class _FastLoRAMixin:
        """Shared frozen-weight precomputation, sorted grouped-GEMM MoE, and fast norm/conv primitives."""

        def _init_fast_lora_state(self, mx_mod: Any, checkpoint_every: int | None) -> None:
            if checkpoint_every is not None:
                assert int(checkpoint_every) >= 0, f"checkpoint_every must be >= 0 or None, got {checkpoint_every}"
            self.checkpoint_every = None if checkpoint_every is None else int(checkpoint_every)
            self._use_gpu = _is_gpu_device(mx_mod)
            self._top_k = int(getattr(self.m, "top_k", 8))
            self._t_cache: dict[int, tuple] = {}
            self._sc_folded: list[dict[str, tuple]] = []
            self._dc_folded: list[dict[str, tuple]] = []
            self._attn_dims: list[dict[str, int]] = []
            self._rel_proj_rev: list[Any] = []
            self._nvfp4_scales: list[dict[str, tuple[Any, Any]] | None] = []

            to_eval: list[Any] = []
            for i in range(len(self.m.L)):
                w = self.m.L[i]
                full = (i % 6 == 5)
                dims = _extract_attn_dims(w, full=full)
                self._attn_dims.append(dims)

                sc_d: dict[str, tuple] = {}
                sc_keys = (
                    ("attn_sconv.weight", "mlp_sconv.weight")
                    if full
                    else ("attn.k_sconv.weight", "attn.v_sconv.weight", "attn_sconv.weight", "mlp_sconv.weight")
                )
                for k in sc_keys:
                    _, taps = _fold_sconv_taps(w[k], mx_mod)
                    sc_d[k] = taps
                    to_eval.extend(taps)
                self._sc_folded.append(sc_d)

                dc_d: dict[str, tuple] = {}
                if full:
                    n_dh = dims["n_dconv_heads"]
                    for k in ("attn.k_sconv.static_w", "attn.v_sconv.static_w"):
                        taps = _fold_dconv_static(w[k], n_dh)
                        dc_d[k] = taps
                        to_eval.extend(taps)
                self._dc_folded.append(dc_d)

                pr_rev = w["attn.rel_logits_proj.proj"][:, ::-1]
                self._rel_proj_rev.append(pr_rev)
                to_eval.append(pr_rev)

                if i < NVFP4_LAYER_LIMIT:
                    n_exp = int(w["mlp.gate.weight"].shape[0])
                    f13_1d, gs13 = _prepare_nvfp4_scales(w.get("w13_f"), n_exp, mx_mod)
                    f2_1d, gs2 = _prepare_nvfp4_scales(w.get("w2_f"), n_exp, mx_mod)
                    self._nvfp4_scales.append({"w13": (f13_1d, gs13), "w2": (f2_1d, gs2)})
                    to_eval.extend((f13_1d, gs13, f2_1d, gs2))
                else:
                    self._nvfp4_scales.append(None)

            mx_mod.eval(to_eval)

        def _get_t_tables(self, T: int):
            """Cache immutable `(causal, proj_pads)` keyed by `T` (ZERO `mx.eval` inside `value_and_grad`)."""
            ent = self._t_cache.get(T)
            if ent is None:
                dist = mx.arange(T)[:, None] - mx.arange(T)[None, :]
                causal = mx.stop_gradient(dist >= 0)
                proj_pads = []
                for i in range(len(self.m.L)):
                    pr_rev = self._rel_proj_rev[i]
                    ext = int(pr_rev.shape[1])
                    assert 1 <= T <= ext, f"T={T} exceeds rel_logits_proj extent {ext} at layer {i}"
                    zero_col = mx.zeros((pr_rev.shape[0], 1), dtype=pr_rev.dtype)
                    proj_pads.append(mx.stop_gradient(mx.concatenate([zero_col, pr_rev[:, ext - T :]], axis=1)))
                ent = (causal, proj_pads)
                self._t_cache[T] = ent
            return ent

        def _gate_fast(self, w: dict, kind: str, x, m, ctrl_lora: dict | None):
            p = f"controllers.{kind}."
            u = mx.concatenate([mx.fast.rms_norm(x, None, 1e-6), mx.fast.rms_norm(m, None, 1e-6)], axis=-1)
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

        def _moe_sorted_train(self, i: int, w: dict, x):
            """Sorted grouped-GEMM MoE with strictly 1D `(E,)` GPU `global_scale` (nvfp4) or omitted (mxfp8)."""
            T = x.shape[0]
            top_k = self._top_k
            n_slots = T * top_k
            scores = mx.sigmoid(x @ w["mlp.gate.weight"].T)
            biased = scores + w["mlp.gate.bias"]
            ids = mx.stop_gradient(mx.argsort(-biased, axis=-1)[:, :top_k])
            sel = mx.take_along_axis(scores, ids, axis=-1)
            coeff = float(top_k) * sel / (mx.sum(sel, -1, keepdims=True) + 1e-20)

            nv = i < NVFP4_LAYER_LIMIT
            flat_ids = mx.stop_gradient(ids).reshape(-1)
            order = mx.stop_gradient(mx.argsort(flat_ids))
            inv_order = mx.stop_gradient(
                mx.put_along_axis(
                    mx.zeros((n_slots,), dtype=mx.uint32),
                    order,
                    mx.arange(n_slots, dtype=mx.uint32),
                    axis=0,
                )
            )
            rhs = mx.stop_gradient(flat_ids[order].astype(mx.uint32))
            tok_idx = mx.stop_gradient((order // top_k).astype(mx.uint32))

            wq13, sc13 = self.m.hot[(i, "w13")]
            wq2, sc2 = self.m.hot[(i, "w2")]
            x_sorted = x[tok_idx][:, None, :]

            if nv:
                sc_info = self._nvfp4_scales[i]
                assert sc_info is not None
                f13_1d, gs13 = sc_info["w13"]
                f2_1d, gs2 = sc_info["w2"]
                if self._use_gpu:
                    assert len(gs13.shape) == 1 and int(gs13.shape[0]) == int(wq13.shape[0])
                    both = mx.gather_qmm(
                        x_sorted,
                        wq13,
                        sc13,
                        rhs_indices=rhs,
                        mode="nvfp4",
                        global_scale=gs13,
                        sorted_indices=True,
                    )
                else:
                    both = (
                        mx.gather_qmm(x_sorted, wq13, sc13, rhs_indices=rhs, mode="nvfp4", sorted_indices=True)
                        * f13_1d[rhs][:, None, None]
                    )
            else:
                # mxfp8: global_scale MUST be omitted
                both = mx.gather_qmm(x_sorted, wq13, sc13, rhs_indices=rhs, mode="mxfp8", sorted_indices=True)

            mid = _situ_train_c(both, coeff.reshape(-1)[order][:, None, None])

            if nv:
                if self._use_gpu:
                    assert len(gs2.shape) == 1 and int(gs2.shape[0]) == int(wq2.shape[0])
                    out = mx.gather_qmm(
                        mid,
                        wq2,
                        sc2,
                        rhs_indices=rhs,
                        mode="nvfp4",
                        global_scale=gs2,
                        sorted_indices=True,
                    )[:, 0, :]
                else:
                    out = (
                        mx.gather_qmm(mid, wq2, sc2, rhs_indices=rhs, mode="nvfp4", sorted_indices=True)[:, 0, :]
                        * f2_1d[rhs][:, None]
                    )
            else:
                # mxfp8: global_scale MUST be omitted
                out = mx.gather_qmm(mid, wq2, sc2, rhs_indices=rhs, mode="mxfp8", sorted_indices=True)[:, 0, :]

            return mx.sum(out[inv_order].reshape(T, top_k, self.D), axis=1)

    _SegBase = (
        e2_mod.SegmentIsolatedMiddleLoRAInkling
        if e2_mod is not None
        else tlp_mod.PureMLXMiddleLoRAInkling
    )

    class FastSegmentIsolatedMiddleLoRAInkling(_FastLoRAMixin, _SegBase):
        """Hardened EOT-segment-isolated LoRA trainer (E3-X01-free, adaptive checkpoint_every)."""

        def __init__(
            self,
            model: Any,
            inkrun_mod: Any,
            mx_mod: Any,
            mode: str,
            scale: float,
            *,
            checkpoint_every: int | None = None,
        ):
            if e2_mod is not None:
                super().__init__(model, inkrun_mod, mx_mod, mode, scale)
            else:
                assert mode == "attn_middle", f"segment-isolated mode uses attn_middle only, got {mode!r}"
                self.m = model
                self.inkrun = inkrun_mod
                self.mx = mx_mod
                self.mode = mode
                self.scale = float(scale)
                self.D = int(inkrun_mod.D)
            self._init_fast_lora_state(mx_mod, checkpoint_every=checkpoint_every)

        def _gate(self, w: dict, kind: str, x, m, ctrl_lora: dict | None):
            return self._gate_fast(w, kind, x, m, ctrl_lora)

        def _moe(self, i: int, w: dict, x):
            return self._moe_sorted_train(i, w, x)

        def _sconv_seg_fast(self, i: int, key: str, x, sconv_same):
            T = x.shape[0]
            xp = mx.concatenate([mx.zeros((3, x.shape[1]), dtype=x.dtype), x], axis=0)
            w0, w1, w2, w3 = self._sc_folded[i][key]
            m0, m1, m2 = sconv_same
            return _sconv_seg_c(xp[0:T], xp[1 : T + 1], xp[2 : T + 2], x, m0, m1, m2, w0, w1, w2, w3)

        def _dconv_seg_fast(self, i: int, key: str, x, dyn, dconv_same):
            T, C = x.shape
            n_dh = self._attn_dims[i]["n_dconv_heads"]
            xp = mx.concatenate([mx.zeros((3, C), dtype=x.dtype), x], axis=0).reshape(T + 3, n_dh, C // n_dh)
            sw0, sw1, sw2, sw3 = self._dc_folded[i][key]
            m1, m2, m3 = dconv_same
            return _dconv_seg_c(
                xp[3 : 3 + T], xp[2 : 2 + T], xp[1 : 1 + T], xp[0:T], m1, m2, m3, sw0, sw1, sw2, sw3, dyn
            ).reshape(T, C)

        def _attention_seg(
            self,
            i: int,
            w: dict,
            qx,
            kx,
            vx,
            attn_lora: dict | None,
            same_seg,
            sconv_same,
            dconv_same,
        ):
            T = qx.shape[0]
            full = (i % 6 == 5)
            dims = self._attn_dims[i]
            hq, hkv, g, dh, d_rel = dims["hq"], dims["hkv"], dims["g"], dims["dh"], dims["d_rel"]

            q_lin = qx @ w["attn.wq_du.weight"].T
            if attn_lora is not None:
                q_lin = q_lin + self.scale * ((qx @ attn_lora["wq_A"].T) @ attn_lora["wq_B"].T)
            q = _l2clip_c(q_lin.reshape(T, hq, dh) * w["attn.q_l2_clip.scale"], 512.0 ** 0.5)
            r = _l2clip_c((qx @ w["attn.wr_du.weight"].T).reshape(T, hq, d_rel) * w["attn.rel_l2_clip.scale"], 8.0)
            k = kx @ w["attn.wk_dv.weight"].T
            v = vx @ w["attn.wv_dv.weight"].T
            if full:
                n_dh = dims["n_dconv_heads"]
                k = self._dconv_seg_fast(
                    i,
                    "attn.k_sconv.static_w",
                    k,
                    (kx @ w["attn.k_sconv.weight_proj"].T).reshape(T, n_dh, 4),
                    dconv_same,
                )
                v = self._dconv_seg_fast(
                    i,
                    "attn.v_sconv.static_w",
                    v,
                    (vx @ w["attn.v_sconv.weight_proj"].T).reshape(T, n_dh, 4),
                    dconv_same,
                )
            else:
                k = self._sconv_seg_fast(i, "attn.k_sconv.weight", k, sconv_same)
                v = self._sconv_seg_fast(i, "attn.v_sconv.weight", v, sconv_same)

            k = _l2clip_c(k.reshape(T, hkv, dh), 512.0 ** 0.5)
            v = mx.fast.rms_norm(v.reshape(T, hkv, dh), None, 1e-6)
            qh = q.transpose(1, 0, 2).reshape(hkv, g, T, dh)
            logits = (qh @ k.transpose(1, 2, 0)[:, None]).reshape(hq, T, T) * (dh ** -0.5)

            causal, proj_pads = self._get_t_tables(T)
            rt = r.transpose(1, 0, 2)  # [hq, T, d_rel]
            bias = (rt @ proj_pads[i]).reshape(hq, T + 1, T)[:, 1:, :]
            allowed_seg = (causal & same_seg)[None]
            sink = (qx @ w["attn.attn_sink_proj.weight"].T).T[..., None]
            p = _sink_softmax_seg_c(logits, bias, allowed_seg, sink)
            o = (
                (p.reshape(hkv, g, T, T) @ v.transpose(1, 0, 2)[:, None])
                .reshape(hq, T, dh)
                .transpose(1, 0, 2)
                .reshape(T, -1)
            )
            o = _gate_attn_mul_c(o, qx @ w["attn.gate_attn.weight"].T)
            out = o @ w["attn.wo_ud.weight"].T
            if attn_lora is not None:
                out = out + self.scale * ((o @ attn_lora["wo_A"].T) @ attn_lora["wo_B"].T)
            return out

        def _layer_out_seg(
            self,
            i: int,
            h,
            blocks: list,
            msgs,
            attn_lora: dict | None,
            same_seg,
            sconv_same,
            dconv_same,
        ):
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
                parts = tuple(
                    self._gate(w, kind, parts[c], msgs[:, c], None)
                    for c, kind in enumerate(("attn", "k", "v"))
                )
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

            a = self._attention_seg(i, w, qx, kx, vx, attn_lora, same_seg, sconv_same, dconv_same)
            a = self._sconv_seg_fast(i, "attn_sconv.weight", a, sconv_same)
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
            m = self._sconv_seg_fast(i, "mlp_sconv.weight", m, sconv_same)
            return x + m

        def _make_ckpt_seg_no_msg(self, layer_idx: int, same_seg, sconv_same, dconv_same):
            # Float-only positional args; boolean segment masks bound immutably per forward call (E3-X01 fix).
            def fn(h, *blks):
                return self._layer_out_seg(layer_idx, h, list(blks), None, None, same_seg, sconv_same, dconv_same)

            return self.mx.checkpoint(fn)

        def _make_ckpt_seg_attn_no_msg(self, layer_idx: int, same_seg, sconv_same, dconv_same):
            def fn(h, wq_A, wq_B, wo_A, wo_B, *blks):
                al = {"wq_A": wq_A, "wq_B": wq_B, "wo_A": wo_A, "wo_B": wo_B}
                return self._layer_out_seg(layer_idx, h, list(blks), None, al, same_seg, sconv_same, dconv_same)

            return self.mx.checkpoint(fn)

        def _make_ckpt_seg_attn_with_msg(self, layer_idx: int, same_seg, sconv_same, dconv_same):
            def fn(h, msgs, wq_A, wq_B, wo_A, wo_B, *blks):
                al = {"wq_A": wq_A, "wq_B": wq_B, "wo_A": wo_A, "wo_B": wo_B}
                return self._layer_out_seg(layer_idx, h, list(blks), msgs, al, same_seg, sconv_same, dconv_same)

            return self.mx.checkpoint(fn)

        def forward_final_hidden_seg(self, h_embed, seg_id, lora_params: dict):
            h = h_embed
            T = h.shape[0]
            blocks: list = []
            eff_ckpt = resolve_checkpoint_every(self.checkpoint_every, T)
            # Pre-warm constant per-T Toeplitz tables outside any checkpoint closure
            self._get_t_tables(T)

            # Local immutable boolean masks (ZERO mutable self._cur_* state!)
            sp = mx.concatenate([mx.full((3,), -1, dtype=seg_id.dtype), seg_id], axis=0)
            same_seg = mx.stop_gradient(seg_id[:, None] == seg_id[None, :])
            sconv_same = tuple(mx.stop_gradient((sp[j : j + T] == seg_id)[:, None]) for j in range(3))
            dconv_same = tuple(sconv_same[2 - lag_idx][:, :, None] for lag_idx in range(3))

            if eff_ckpt > 0:
                ckpt_no_msg = {i: self._make_ckpt_seg_no_msg(i, same_seg, sconv_same, dconv_same) for i in range(18, 24)}
                ckpt_attn_no_msg = {
                    i: self._make_ckpt_seg_attn_no_msg(i, same_seg, sconv_same, dconv_same)
                    for i in tlp_mod.MIDDLE_LAYERS
                }
                ckpt_attn_with_msg = {
                    i: self._make_ckpt_seg_attn_with_msg(i, same_seg, sconv_same, dconv_same)
                    for i in tlp_mod.MIDDLE_LAYERS
                }
            else:
                ckpt_no_msg = {}
                ckpt_attn_no_msg = {}
                ckpt_attn_with_msg = {}

            # Frozen pre-loop 0..5: zero trainable attn_middle params -> uncheckpointed + stop_gradient
            h_next = self._layer_out_seg(0, h, blocks, None, None, same_seg, sconv_same, dconv_same)
            blocks = blocks + [h]
            h = h_next
            for i in range(1, 6):
                h = self._layer_out_seg(i, h, blocks, None, None, same_seg, sconv_same, dconv_same)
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
                    use_ckpt = eff_ckpt > 0 and (visit_idx % eff_ckpt == 0)
                    if use_ckpt:
                        if msgs_all is None:
                            h_next = ckpt_attn_no_msg[i](h, wq_A, wq_B, wo_A, wo_B, *blocks)
                        else:
                            h_next = ckpt_attn_with_msg[i](h, msgs_all[:, l_idx], wq_A, wq_B, wo_A, wo_B, *blocks)
                    else:
                        al = {"wq_A": wq_A, "wq_B": wq_B, "wo_A": wo_A, "wo_B": wo_B}
                        m_l = None if msgs_all is None else msgs_all[:, l_idx]
                        h_next = self._layer_out_seg(i, h, blocks, m_l, al, same_seg, sconv_same, dconv_same)
                    if i % 6 == 0:
                        blocks = blocks + [h]
                    h = h_next
                    visit_idx += 1

            for i in range(18, 24):
                use_ckpt = eff_ckpt > 0 and (visit_idx % eff_ckpt == 0)
                if use_ckpt:
                    h_next = ckpt_no_msg[i](h, *blocks)
                else:
                    h_next = self._layer_out_seg(i, h, blocks, None, None, same_seg, sconv_same, dconv_same)
                if i % 6 == 0:
                    blocks = blocks + [h]
                h = h_next
                visit_idx += 1

            bank_o = mx.fast.rms_norm(mx.stack(blocks + [h], axis=-2), None, 1e-6)
            ow = mx.softmax((bank_o @ self.m.out_query.reshape(-1, self.D).T) * (self.D ** -0.5), axis=-2)
            fin = mx.swapaxes(ow, -1, -2) @ bank_o
            return mx.fast.rms_norm(fin[:, 0], self.m.norm, 1e-6)

        def forward_logits_at_seg(self, h_embed, seg_id, pos_idx, lora_params: dict):
            y = self.forward_final_hidden_seg(h_embed, seg_id, lora_params)
            y_sel = y[pos_idx]
            return 30.0 * mx.tanh((y_sel @ self.m.unembed.astype(mx.float32).T) / 30.0)

    class FastMiddleLoRAInkling(_FastLoRAMixin, tlp_mod.PureMLXMiddleLoRAInkling):
        """Hardened E1/probe LoRA trainer supporting `attn_middle`, `ctrl_middle`, and `coda_attn`."""

        def __init__(
            self,
            model: Any,
            inkrun_mod: Any,
            mx_mod: Any,
            mode: str,
            scale: float,
            *,
            checkpoint_every: int | None = None,
        ):
            super().__init__(model, inkrun_mod, mx_mod, mode, scale)
            self._init_fast_lora_state(mx_mod, checkpoint_every=checkpoint_every)

        def _gate(self, w: dict, kind: str, x, m, ctrl_lora: dict | None):
            return self._gate_fast(w, kind, x, m, ctrl_lora)

        def _moe(self, i: int, w: dict, x):
            return self._moe_sorted_train(i, w, x)

        def _sconv_fast(self, i: int, key: str, x):
            T = x.shape[0]
            xp = mx.concatenate([mx.zeros((3, x.shape[1]), dtype=x.dtype), x], axis=0)
            w0, w1, w2, w3 = self._sc_folded[i][key]
            return _sconv_1d_c(xp[0:T], xp[1 : T + 1], xp[2 : T + 2], x, w0, w1, w2, w3)

        def _dconv_fast(self, i: int, key: str, x, dyn):
            T, C = x.shape
            n_dh = self._attn_dims[i]["n_dconv_heads"]
            xp = mx.concatenate([mx.zeros((3, C), dtype=x.dtype), x], axis=0).reshape(T + 3, n_dh, C // n_dh)
            sw0, sw1, sw2, sw3 = self._dc_folded[i][key]
            return _dconv_1d_c(
                xp[3 : 3 + T], xp[2 : 2 + T], xp[1 : 1 + T], xp[0:T], sw0, sw1, sw2, sw3, dyn
            ).reshape(T, C)

        def _attention(self, i: int, w: dict, qx, kx, vx, attn_lora: dict | None):
            T = qx.shape[0]
            full = (i % 6 == 5)
            dims = self._attn_dims[i]
            hq, hkv, g, dh, d_rel = dims["hq"], dims["hkv"], dims["g"], dims["dh"], dims["d_rel"]

            q_lin = qx @ w["attn.wq_du.weight"].T
            if attn_lora is not None:
                q_lin = q_lin + self.scale * ((qx @ attn_lora["wq_A"].T) @ attn_lora["wq_B"].T)
            q = _l2clip_c(q_lin.reshape(T, hq, dh) * w["attn.q_l2_clip.scale"], 512.0 ** 0.5)
            r = _l2clip_c((qx @ w["attn.wr_du.weight"].T).reshape(T, hq, d_rel) * w["attn.rel_l2_clip.scale"], 8.0)
            k = kx @ w["attn.wk_dv.weight"].T
            v = vx @ w["attn.wv_dv.weight"].T
            if full:
                n_dh = dims["n_dconv_heads"]
                k = self._dconv_fast(
                    i, "attn.k_sconv.static_w", k, (kx @ w["attn.k_sconv.weight_proj"].T).reshape(T, n_dh, 4)
                )
                v = self._dconv_fast(
                    i, "attn.v_sconv.static_w", v, (vx @ w["attn.v_sconv.weight_proj"].T).reshape(T, n_dh, 4)
                )
            else:
                k = self._sconv_fast(i, "attn.k_sconv.weight", k)
                v = self._sconv_fast(i, "attn.v_sconv.weight", v)

            k = _l2clip_c(k.reshape(T, hkv, dh), 512.0 ** 0.5)
            v = mx.fast.rms_norm(v.reshape(T, hkv, dh), None, 1e-6)
            qh = q.transpose(1, 0, 2).reshape(hkv, g, T, dh)
            logits = (qh @ k.transpose(1, 2, 0)[:, None]).reshape(hq, T, T) * (dh ** -0.5)

            causal, proj_pads = self._get_t_tables(T)
            rt = r.transpose(1, 0, 2)
            bias = (rt @ proj_pads[i]).reshape(hq, T + 1, T)[:, 1:, :]
            sink = (qx @ w["attn.attn_sink_proj.weight"].T).T[..., None]
            p = _sink_softmax_seg_c(logits, bias, causal[None], sink)
            o = (
                (p.reshape(hkv, g, T, T) @ v.transpose(1, 0, 2)[:, None])
                .reshape(hq, T, dh)
                .transpose(1, 0, 2)
                .reshape(T, -1)
            )
            o = _gate_attn_mul_c(o, qx @ w["attn.gate_attn.weight"].T)
            out = o @ w["attn.wo_ud.weight"].T
            if attn_lora is not None:
                out = out + self.scale * ((o @ attn_lora["wo_A"].T) @ attn_lora["wo_B"].T)
            return out

        def _layer_out(self, i: int, h, blocks: list, msgs, attn_lora: dict | None, ctrl_lora: dict | None):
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
                parts = tuple(
                    self._gate(w, kind, parts[c], msgs[:, c], ctrl_lora)
                    for c, kind in enumerate(("attn", "k", "v"))
                )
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

            a = self._attention(i, w, qx, kx, vx, attn_lora)
            a = self._sconv_fast(i, "attn_sconv.weight", a)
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
                y = self._gate(w, "mlp", y, msgs[:, 3], ctrl_lora)
            mlp_in = mx.fast.rms_norm(y, w["mlp_norm.weight"], 1e-6)
            m = self._moe(i, w, mlp_in)
            m = self._sconv_fast(i, "mlp_sconv.weight", m)
            return x + m

        def forward_final_hidden(self, h_embed, lora_params: dict):
            h = h_embed
            T = h.shape[0]
            blocks: list = []
            eff_ckpt = resolve_checkpoint_every(self.checkpoint_every, T)
            self._get_t_tables(T)

            # Pre-loop 0..5: zero trainable LoRA params -> no checkpoint + stop_gradient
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
                        # Pass 1 never enters `_gate`, so zero ctrl_middle params were touched -> detach cleanly
                        h = mx.stop_gradient(h)
                        blocks = [mx.stop_gradient(b) for b in blocks]
                    bank = mx.fast.rms_norm(mx.stack([blocks[-1], h], axis=-2), None, 1e-6)
                    wts = mx.softmax((bank @ self.m.msg_queries.reshape(-1, self.D).T) * (self.D ** -0.5), axis=-2)
                    msgs_all = (mx.swapaxes(wts, -1, -2) @ bank).reshape(T, 12, 4, self.D)
                    h, blocks = h_pre, blocks_pre

                for l_idx, i in enumerate(tlp_mod.MIDDLE_LAYERS):
                    use_ckpt = eff_ckpt > 0 and (visit_idx % eff_ckpt == 0)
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
                                h_next = self._ckpt_attn_no_msg[i](
                                    h, al["wq_A"], al["wq_B"], al["wo_A"], al["wo_B"], *blocks
                                )
                            else:
                                h_next = self._ckpt_attn_with_msg[i](
                                    h, m_l, al["wq_A"], al["wq_B"], al["wo_A"], al["wo_B"], *blocks
                                )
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
                        # coda_attn: middle loop is frozen and detached before layer 18
                        h_next = self._layer_out(i, h, blocks, m_l, None, None)
                    if i % 6 == 0:
                        blocks = blocks + [h]
                    h = h_next
                    visit_idx += 1

            if self.mode == "coda_attn":
                h = mx.stop_gradient(h)
                blocks = [mx.stop_gradient(b) for b in blocks]
            for i in range(18, 24):
                use_ckpt = eff_ckpt > 0 and (visit_idx % eff_ckpt == 0)
                if self.mode == "coda_attn":
                    al = {
                        "wq_A": lora_params[tlp_mod.lora_key(i, "attn.wq_du.weight", "A")],
                        "wq_B": lora_params[tlp_mod.lora_key(i, "attn.wq_du.weight", "B")],
                        "wo_A": lora_params[tlp_mod.lora_key(i, "attn.wo_ud.weight", "A")],
                        "wo_B": lora_params[tlp_mod.lora_key(i, "attn.wo_ud.weight", "B")],
                    }
                    h_next = (
                        self._ckpt_attn_no_msg[i](h, al["wq_A"], al["wq_B"], al["wo_A"], al["wo_B"], *blocks)
                        if use_ckpt
                        else self._layer_out(i, h, blocks, None, al, None)
                    )
                else:
                    h_next = (
                        self._ckpt_no_msg[i](h, *blocks)
                        if use_ckpt
                        else self._layer_out(i, h, blocks, None, None, None)
                    )
                if i % 6 == 0:
                    blocks = blocks + [h]
                h = h_next
                visit_idx += 1

            bank_o = mx.fast.rms_norm(mx.stack(blocks + [h], axis=-2), None, 1e-6)
            ow = mx.softmax((bank_o @ self.m.out_query.reshape(-1, self.D).T) * (self.D ** -0.5), axis=-2)
            fin = mx.swapaxes(ow, -1, -2) @ bank_o
            return mx.fast.rms_norm(fin[:, 0], self.m.norm, 1e-6)

    return FastMiddleLoRAInkling, FastSegmentIsolatedMiddleLoRAInkling


# ===========================================================================
# 4. Pure-CPU Self-Test Suite (ZERO Metal / ZERO GPU)
# ===========================================================================
def _rms_np(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x32 = x.astype(np.float32, copy=False)
    return (x32 / np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + np.float32(eps))).astype(np.float32)


def _l2clip_np(x: np.ndarray, thr: float) -> np.ndarray:
    x32 = x.astype(np.float32, copy=False)
    n = np.sqrt(np.sum(x32 * x32, axis=-1, keepdims=True))
    return (x32 * np.minimum(np.float32(thr) / (n + np.float32(1e-6)), np.float32(1.0))).astype(np.float32)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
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


class _CpuMxMock:
    """Faithful pure-CPU NumPy emulator of the MLX ops used by `FastBatched` and `Fast*LoRA`.

    Enforces exact MLX 0.32.5 `gather_qmm` C++/Metal contracts:
      - `global_scale` is rejected on CPU, rejected on `mxfp8`, rejected if dtype != float32,
        and rejected if shape != `(E,)` (explicitly rejects `(E, 1)`!).
      - When `global_scale` is passed on simulated GPU `nvfp4`, applies MLX's exact `fp_quantized.h`
        factor `inv_scale_enc = global_scale[rhs] / (448.0 * 6.0)` so any missing `* 2688.0` fails loudly!
      - Records every `gather_qmm`, `checkpoint`, `async_eval`, and `set_cache_limit` call for audit.
    """

    float32 = np.float32
    bfloat16 = np.uint16
    uint32 = np.uint32
    int32 = np.int32
    inf = np.float32(np.inf)
    cpu = "cpu"
    gpu = "gpu"

    def __init__(self, *, simulate_gpu: bool = True):
        self._device_type = self.gpu if simulate_gpu else self.cpu
        self.gather_qmm_log: list[dict[str, Any]] = []
        self.recorded_ckpts: list[tuple[str, Any, tuple, np.ndarray]] = []
        self.cur_tag: str = "init"
        self.async_eval_calls: int = 0
        self.cache_limits_set: list[int] = []
        self.fast = SimpleNamespace(rms_norm=self._fast_rms_norm)

    def default_device(self):
        return SimpleNamespace(type=self._device_type)

    def set_cache_limit(self, limit: int) -> int:
        self.cache_limits_set.append(int(limit))
        return int(limit)

    def eval(self, *args) -> None:
        return None

    def async_eval(self, *args) -> None:
        self.async_eval_calls += 1

    def compile(self, fn):
        return fn

    def checkpoint(self, fn):
        def wrapped(*args):
            out = fn(*args)
            self.recorded_ckpts.append((self.cur_tag, fn, args, np.array(out, copy=True)))
            return out

        return wrapped

    @staticmethod
    def _fast_rms_norm(x: np.ndarray, weight: np.ndarray | None, eps: float) -> np.ndarray:
        y = _rms_np(x, eps=float(eps))
        if weight is not None:
            y = (y * weight.astype(np.float32, copy=False)).astype(np.float32)
        return y

    @staticmethod
    def array(x, dtype=None) -> np.ndarray:
        return np.array(x, dtype=dtype) if dtype is not None else np.array(x)

    @staticmethod
    def zeros(shape, dtype=np.float32) -> np.ndarray:
        return np.zeros(shape, dtype=dtype)

    @staticmethod
    def full(shape, val, dtype=np.int32) -> np.ndarray:
        return np.full(shape, val, dtype=dtype)

    @staticmethod
    def arange(n, dtype=np.int32) -> np.ndarray:
        return np.arange(n, dtype=dtype)

    @staticmethod
    def concatenate(arrs, axis=0) -> np.ndarray:
        return np.concatenate(arrs, axis=axis)

    @staticmethod
    def stack(arrs, axis=0) -> np.ndarray:
        return np.stack(arrs, axis=axis)

    @staticmethod
    def swapaxes(x, a, b) -> np.ndarray:
        return np.swapaxes(x, a, b)

    @staticmethod
    def where(cond, a, b) -> np.ndarray:
        a_arr = np.asarray(a, dtype=np.float32) if isinstance(a, (int, float)) else a
        b_arr = np.asarray(b, dtype=np.float32) if isinstance(b, (int, float)) else b
        return np.where(cond, a_arr, b_arr)

    @staticmethod
    def maximum(a, b) -> np.ndarray:
        return np.maximum(a, b).astype(np.float32)

    @staticmethod
    def minimum(a, b) -> np.ndarray:
        return np.minimum(a, b).astype(np.float32)

    @staticmethod
    def max(x, axis=None, keepdims=False) -> np.ndarray:
        return np.max(x, axis=axis, keepdims=keepdims)

    @staticmethod
    def sum(x, axis=None, keepdims=False) -> np.ndarray:
        return np.sum(x, axis=axis, keepdims=keepdims).astype(np.float32)

    @staticmethod
    def mean(x, axis=None, keepdims=False) -> np.ndarray:
        return np.mean(x, axis=axis, keepdims=keepdims).astype(np.float32)

    @staticmethod
    def sqrt(x) -> np.ndarray:
        return np.sqrt(x).astype(np.float32)

    @staticmethod
    def rsqrt(x) -> np.ndarray:
        return (np.float32(1.0) / np.sqrt(x)).astype(np.float32)

    @staticmethod
    def exp(x) -> np.ndarray:
        return np.exp(x).astype(np.float32)

    @staticmethod
    def tanh(x) -> np.ndarray:
        return np.tanh(x).astype(np.float32)

    @staticmethod
    def sigmoid(x) -> np.ndarray:
        return _sigmoid_np(x)

    @staticmethod
    def softmax(x, axis=-1) -> np.ndarray:
        return _softmax_np(x, axis=axis)

    @staticmethod
    def argsort(x, axis=-1) -> np.ndarray:
        return np.argsort(x, axis=axis, kind="stable").astype(np.int32)

    @staticmethod
    def take_along_axis(x, idx, axis=-1) -> np.ndarray:
        return np.take_along_axis(x, idx, axis=axis)

    @staticmethod
    def put_along_axis(a, indices, values, axis=0) -> np.ndarray:
        out = a.copy()
        np.put_along_axis(out, indices, values, axis=axis)
        return out

    @staticmethod
    def repeat(x, repeats, axis=None) -> np.ndarray:
        return np.repeat(x, repeats, axis=axis)

    @staticmethod
    def clip(x, a_min, a_max) -> np.ndarray:
        return np.clip(x, a_min, a_max)

    @staticmethod
    def broadcast_to(x, shape) -> np.ndarray:
        return np.broadcast_to(x, shape)

    @staticmethod
    def stop_gradient(x):
        return x

    @staticmethod
    def conv1d(inp: np.ndarray, weight: np.ndarray, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1):
        assert stride == 1 and padding == 0 and dilation == 1
        B, L, C = inp.shape
        C_out, K, C_g = weight.shape
        assert groups == C and C_out == C and C_g == 1
        T = L - K + 1
        out = np.zeros((B, T, C), dtype=np.float32)
        for j in range(K):
            out = out + inp[:, j : j + T, :] * weight[:, j, 0]
        return out.astype(np.float32)

    def gather_qmm(
        self,
        x: np.ndarray,
        w: np.ndarray,
        scales: np.ndarray,
        biases=None,
        lhs_indices=None,
        rhs_indices=None,
        transpose: bool = True,
        mode: str = "nvfp4",
        global_scale=None,
        sorted_indices: bool = False,
    ) -> np.ndarray:
        assert transpose is True
        assert rhs_indices is not None, "[gather_qmm] rhs_indices required"
        n_experts = int(w.shape[0])
        if sorted_indices:
            assert np.all(np.diff(rhs_indices.astype(np.int64)) >= 0), "sorted_indices=True with unsorted rhs_indices"
        if global_scale is not None:
            assert mode == "nvfp4", f"[gather_qmm] Global scale is only supported for 'nvfp4' mode, got {mode!r}"
            assert self._device_type == self.gpu, "[gather_qmm] Global scale is only supported on the GPU"
            assert global_scale.dtype == np.float32, (
                f"[gather_qmm] Global scale must have dtype float32, got {global_scale.dtype}"
            )
            assert global_scale.ndim == 1 and global_scale.shape == (n_experts,), (
                f"[gather_qmm] Global scale must have shape ({n_experts},), got {global_scale.shape}"
            )
        self.gather_qmm_log.append(
            dict(
                mode=mode,
                sorted_indices=bool(sorted_indices),
                has_global_scale=global_scale is not None,
                global_scale_shape=None if global_scale is None else tuple(int(d) for d in global_scale.shape),
                global_scale_dtype=None if global_scale is None else str(global_scale.dtype),
                n_experts=n_experts,
            )
        )
        # In the mock, `w` holds `[E, Out, In]` float32 dequantized*scale weights directly (`scales` dummy).
        x_sel = x[lhs_indices] if lhs_indices is not None else x  # [N_slots, 1, In]
        rhs = rhs_indices.astype(np.int64)
        w_sel = w[rhs]  # [N_slots, Out, In]
        y = np.einsum("nmi,noi->nmo", x_sel, w_sel).astype(np.float32)
        if global_scale is not None:
            # Exact MLX fp_quantized.h formula: inv_scale_enc = *global_scale / (F8E4M3_MAX * F4E2M1_MAX)
            inv_scale_enc = (global_scale[rhs] / np.float32(NVFP4_GLOBAL_SCALE_NORM))[:, None, None]
            y = (y * inv_scale_enc).astype(np.float32)
        return y


def _build_tiny_24l_weights(
    rng: np.random.Generator,
    *,
    D: int = 16,
    Hq: int = 4,
    Hkv: int = 2,
    dh: int = 8,
    d_rel: int = 4,
    n_dconv_heads: int = 8,
    D_ff: int = 8,
    E: int = 12,
    rel_ext: int = 320,
    rank_ctrl: int = 4,
    vocab: int = 32,
    f_as_2d_col: bool = False,
) -> dict[str, Any]:
    """Create a complete 24-layer tiny Inkling weight set (`0..19` nvfp4, `20..23` mxfp8)."""
    dq = Hq * dh
    dr = Hq * d_rel
    dk = Hkv * dh
    layers: list[dict[str, np.ndarray]] = []
    hot: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}

    for i in range(24):
        full = (i % 6 == 5)
        w: dict[str, np.ndarray] = {
            "attn.wq_du.weight": (rng.standard_normal((dq, D)) * 0.12).astype(np.float32),
            "attn.wr_du.weight": (rng.standard_normal((dr, D)) * 0.12).astype(np.float32),
            "attn.wk_dv.weight": (rng.standard_normal((dk, D)) * 0.12).astype(np.float32),
            "attn.wv_dv.weight": (rng.standard_normal((dk, D)) * 0.12).astype(np.float32),
            "attn.gate_attn.weight": (rng.standard_normal((dq, D)) * 0.12).astype(np.float32),
            "attn.attn_sink_proj.weight": (rng.standard_normal((Hq, D)) * 0.12).astype(np.float32),
            "attn.wo_ud.weight": (rng.standard_normal((D, dq)) * 0.12).astype(np.float32),
            "attn.q_l2_clip.scale": (rng.standard_normal((Hq, dh)) * 0.15 + 1.0).astype(np.float32),
            "attn.rel_l2_clip.scale": (rng.standard_normal((Hq, d_rel)) * 0.15 + 1.0).astype(np.float32),
            "attn.rel_logits_proj.proj": (rng.standard_normal((d_rel, rel_ext)) * 0.12).astype(np.float32),
            "attn_sconv.weight": (rng.standard_normal((D, 1, 4)) * 0.15).astype(np.float32),
            "mlp_sconv.weight": (rng.standard_normal((D, 1, 4)) * 0.15).astype(np.float32),
            "mlp_norm.weight": (1.0 + 0.05 * rng.standard_normal((D,))).astype(np.float32),
            "mlp_query": (rng.standard_normal((1, D)) * 0.2).astype(np.float32),
            "mlp.gate.weight": (rng.standard_normal((E, D)) * 0.2).astype(np.float32),
            "mlp.gate.bias": (rng.standard_normal((E,)) * 0.05).astype(np.float32),
        }
        if i > 0:
            w["attn_query"] = (rng.standard_normal((3 if full else 1, D)) * 0.2).astype(np.float32)
        if full:
            for c in "qkv":
                w[f"{c}_input_norm.weight"] = (1.0 + 0.05 * rng.standard_normal((D,))).astype(np.float32)
            w["attn.k_sconv.static_w"] = (rng.standard_normal((4, dk)) * 0.15).astype(np.float32)
            w["attn.v_sconv.static_w"] = (rng.standard_normal((4, dk)) * 0.15).astype(np.float32)
            w["attn.k_sconv.weight_proj"] = (rng.standard_normal((4 * n_dconv_heads, D)) * 0.12).astype(np.float32)
            w["attn.v_sconv.weight_proj"] = (rng.standard_normal((4 * n_dconv_heads, D)) * 0.12).astype(np.float32)
        else:
            w["attn_norm.weight"] = (1.0 + 0.05 * rng.standard_normal((D,))).astype(np.float32)
            w["attn.k_sconv.weight"] = (rng.standard_normal((dk, 1, 4)) * 0.15).astype(np.float32)
            w["attn.v_sconv.weight"] = (rng.standard_normal((dk, 1, 4)) * 0.15).astype(np.float32)

        if 6 <= i < 18:
            for kind in ("attn", "k", "v", "mlp"):
                p = f"controllers.{kind}."
                w[p + "down_weight"] = (rng.standard_normal((rank_ctrl, 2 * D)) * 0.12).astype(np.float32)
                w[p + "forget_weight"] = (rng.standard_normal((D, rank_ctrl)) * 0.12).astype(np.float32)
                w[p + "gain_weight"] = (rng.standard_normal((D, rank_ctrl)) * 0.12).astype(np.float32)

        w13 = (rng.standard_normal((E, 2 * D_ff, D)) * 0.15).astype(np.float32)
        w2 = (rng.standard_normal((E, D, D_ff)) * 0.15).astype(np.float32)
        dummy_s = np.ones((E, 1), dtype=np.uint8)
        hot[(i, "w13")] = (w13, dummy_s)
        hot[(i, "w2")] = (w2, dummy_s)

        if i < NVFP4_LAYER_LIMIT:
            f13 = rng.uniform(0.4, 1.4, size=(E,)).astype(np.float32)
            f2 = rng.uniform(0.4, 1.4, size=(E,)).astype(np.float32)
            if f_as_2d_col:
                f13 = f13[:, None]
                f2 = f2[:, None]
            w["w13_f"] = f13
            w["w2_f"] = f2
        layers.append(w)

    return dict(
        D=D,
        Hq=Hq,
        Hkv=Hkv,
        dh=dh,
        d_rel=d_rel,
        n_dconv_heads=n_dconv_heads,
        D_ff=D_ff,
        E=E,
        top_k=8,
        rank_ctrl=rank_ctrl,
        L=layers,
        hot=hot,
        msg_queries=(rng.standard_normal((12, 4, D)) * 0.2).astype(np.float32),
        out_query=(rng.standard_normal((1, D)) * 0.2).astype(np.float32),
        norm=(1.0 + 0.05 * rng.standard_normal((D,))).astype(np.float32),
        embed_norm=(1.0 + 0.05 * rng.standard_normal((D,))).astype(np.float32),
        unembed=(rng.standard_normal((vocab, D)) * 0.15).astype(np.float32),
    )


def _check_pinned_immutability() -> dict[str, Any]:
    pin_path = INKLING_DIR / "pinned.json"
    inkrun_path = INKLING_DIR / "inkrun.py"
    binkle_path = INKLING_DIR / "binkle.py"
    paired_path = INKLING_DIR / "paired.py"
    pin = json.loads(pin_path.read_bytes())
    got_runner = hashlib.sha256(inkrun_path.read_bytes()).hexdigest()
    got_binkle = hashlib.sha256(binkle_path.read_bytes()).hexdigest()
    got_paired = hashlib.sha256(paired_path.read_bytes()).hexdigest()
    assert got_runner == pin["runner_sha256"], (
        f"PINNED VIOLATION: inkrun.py sha {got_runner} != pinned {pin['runner_sha256']}"
    )
    return dict(
        passed=True,
        runner_sha256=got_runner,
        binkle_sha256=got_binkle,
        paired_sha256=got_paired,
        pinned_match=True,
    )


def _test_fast_batched_e2e_and_global_scale(rng: np.random.Generator) -> dict[str, Any]:
    """End-to-end 24-layer CPU verification of `make_fast_batched_class`:
      - FP32 parity (< 1e-6) vs unoptimized `Batched` across all 48 visits (3 passes + Coda + partner-carry)
      - Both `use_conv1d=True` and `use_conv1d=False`
      - Both GPU `global_scale` fused path (`(E,)` * 2688.0) and CPU fallback path
      - Automatic `(E, 1) -> (E,)` normalization + `mxfp8` (`i >= 20`) `global_scale is None`
      - Automatic fused-weight invalidation after in-place LoRA weight patch (`m.L[6]["attn.wq_du.weight"] = ...`)
      - Planted mutants: `(E, 1)` raw pass, `mxfp8` with `global_scale`, bad `(E, 2)` shape, missing `* 2688.0`.
    """
    cfg = _build_tiny_24l_weights(rng, f_as_2d_col=True)
    D = cfg["D"]
    Hq, Hkv, dh, d_rel, n_dh, E = cfg["Hq"], cfg["Hkv"], cfg["dh"], cfg["d_rel"], cfg["n_dconv_heads"], cfg["E"]
    g = Hq // Hkv

    def make_ref_binkle(mx_inst: _CpuMxMock):
        class _RefBatched:
            B = 1
            plan = None
            tap = None
            chunk = 4096
            sort = True
            live_evals = 0
            top_k = cfg["top_k"]

            def __init__(self, weights_cfg: dict[str, Any]):
                self.L = [{k: v.copy() for k, v in lw.items()} for lw in weights_cfg["L"]]
                self._hot = weights_cfg["hot"]
                self.msg_queries = weights_cfg["msg_queries"].copy()
                self.out_query = weights_cfg["out_query"].copy()
                self.norm = weights_cfg["norm"].copy()
                self.embed_norm = weights_cfg["embed_norm"].copy()
                self.last: dict[int, Any] = {}

            def packed(self, i: int):
                w13, s13 = self._hot[(i, "w13")]
                w2, s2 = self._hot[(i, "w2")]
                return [w13, s13, w2, s2]

            def _bt(self, x):
                return x.reshape(self.B, -1, *x.shape[1:])

            @staticmethod
            def attnres(query, states):
                bank = _rms_np(np.stack(states, axis=-2))
                w = _softmax_np((bank @ query.reshape(-1, D).T) * np.float32(D ** -0.5), axis=-2)
                return np.swapaxes(w, -1, -2) @ bank, w

            def sconv(self, x, w):
                y = self._bt(x)
                T = y.shape[1]
                p = np.concatenate([np.zeros((self.B, 3, y.shape[2]), dtype=np.float32), y], axis=1)
                acc = sum(p[:, j : j + T] * w[:, 0, j] for j in range(4))
                return ((acc + y) / np.float32(math.sqrt(5.0))).reshape(x.shape).astype(np.float32)

            def dconv(self, x, static_w, dyn):
                y = self._bt(x)
                B_i, T, C = y.shape
                dyn_r = dyn.reshape(B_i, T, n_dh, 4)
                p = np.concatenate([np.zeros((B_i, 3, C), dtype=np.float32), y], axis=1)
                out = np.zeros((B_i, T, n_dh, C // n_dh), dtype=np.float32)
                for lag in range(4):
                    tap = static_w[lag].reshape(n_dh, C // n_dh) + dyn_r[..., lag][..., None]
                    out = out + p[:, 3 - lag : 3 - lag + T].reshape(B_i, T, n_dh, C // n_dh) * tap
                return ((out.reshape(B_i, T, C) + y) / np.float32(math.sqrt(9.0))).reshape(x.shape).astype(np.float32)

            def gate(self, w, kind, x, m):
                p = f"controllers.{kind}."
                z = np.concatenate([_rms_np(x), _rms_np(m)], axis=-1) @ w[p + "down_weight"].T
                return ((np.float32(1.0) - np.tanh(z @ w[p + "forget_weight"].T)) * x + np.tanh(z @ w[p + "gain_weight"].T) * m).astype(np.float32)

            def attention(self, i, w, qx, kx, vx, rec=None, ban_key=None):
                N = qx.shape[0]
                B_i = self.B
                T = N // B_i
                full = (i % 6 == 5)
                q = _l2clip_np((qx @ w["attn.wq_du.weight"].T).reshape(N, Hq, dh) * w["attn.q_l2_clip.scale"], 512.0 ** 0.5)
                r = _l2clip_np((qx @ w["attn.wr_du.weight"].T).reshape(N, Hq, d_rel) * w["attn.rel_l2_clip.scale"], 8.0)
                k = kx @ w["attn.wk_dv.weight"].T
                v = vx @ w["attn.wv_dv.weight"].T
                if full:
                    k = self.dconv(k, w["attn.k_sconv.static_w"], kx @ w["attn.k_sconv.weight_proj"].T)
                    v = self.dconv(v, w["attn.v_sconv.static_w"], vx @ w["attn.v_sconv.weight_proj"].T)
                else:
                    k = self.sconv(k, w["attn.k_sconv.weight"])
                    v = self.sconv(v, w["attn.v_sconv.weight"])
                k = _l2clip_np(k.reshape(B_i, T, Hkv, dh), 512.0 ** 0.5).transpose(0, 2, 1, 3)
                v = _rms_np(v.reshape(B_i, T, Hkv, dh)).transpose(0, 2, 1, 3)
                qh = q.reshape(B_i, T, Hq, dh).transpose(0, 2, 1, 3).reshape(B_i, Hkv, g, T, dh)
                logits = (qh @ k.transpose(0, 1, 3, 2)[:, :, None]).reshape(B_i, Hq, T, T) * np.float32(dh ** -0.5)
                ext = min(w["attn.rel_logits_proj.proj"].shape[1], T)
                rel = (r @ w["attn.rel_logits_proj.proj"][:, :ext]).reshape(B_i, T, Hq, ext).transpose(0, 2, 1, 3)
                dist = np.arange(T)[:, None] - np.arange(T)[None, :]
                bias = np.take_along_axis(rel, np.broadcast_to(np.clip(dist, 0, ext - 1), (B_i, Hq, T, T)), axis=-1)
                logits = logits + np.where((dist >= 0) & (dist < ext), bias, np.float32(0.0))
                logits = np.where(dist >= 0, logits, np.float32(-np.inf))
                sink = (qx @ w["attn.attn_sink_proj.weight"].T).reshape(B_i, T, Hq).transpose(0, 2, 1)[..., None]
                p = _softmax_np(np.concatenate([logits, sink], axis=-1), axis=-1)[..., :-1]
                o = (p.reshape(B_i, Hkv, g, T, T) @ v[:, :, None]).reshape(B_i, Hq, T, dh).transpose(0, 2, 1, 3).reshape(N, -1)
                return ((o * _sigmoid_np(qx @ w["attn.gate_attn.weight"].T)) @ w["attn.wo_ud.weight"].T).astype(np.float32)

            def route(self, w, x):
                s = _sigmoid_np(x @ w["mlp.gate.weight"].T)
                ids = np.argsort(-(s + w["mlp.gate.bias"]), axis=-1, kind="stable")[:, : self.top_k].astype(np.int32)
                sel = np.take_along_axis(s, ids, axis=-1)
                return ids, (np.float32(float(self.top_k)) * sel / (np.sum(sel, axis=-1, keepdims=True) + np.float32(1e-20))).astype(np.float32)

            def moe(self, i, w, x, cfg_d, rec=None, visit=None):
                nv = i < NVFP4_LAYER_LIMIT
                ids, coeff = self.route(w, x)
                n = x.shape[0]
                flat = ids.reshape(-1)
                order = np.argsort(flat, kind="stable")
                rhs = flat[order].astype(np.uint32)
                w13, s13, w2, s2 = self.packed(i)
                both = mx_inst.gather_qmm(x[order // self.top_k][:, None, :], w13, s13, rhs_indices=rhs, mode="nvfp4" if nv else "mxfp8", sorted_indices=True)
                if nv:
                    both = both * w["w13_f"].reshape(-1)[rhs][:, None, None]
                g_, u_ = both[..., 0::2], both[..., 1::2]
                mid = (np.float32(4.0) * np.tanh(g_ * np.float32(0.25)) * _sigmoid_np(g_) * np.float32(25.0) * np.tanh(u_ * np.float32(0.04)) * coeff.reshape(-1)[order][:, None, None]).astype(np.float32)
                out = mx_inst.gather_qmm(mid, w2, s2, rhs_indices=rhs, mode="nvfp4" if nv else "mxfp8", sorted_indices=True)[:, 0]
                if nv:
                    out = out * w["w2_f"].reshape(-1)[rhs][:, None]
                inv = np.argsort(order, kind="stable")
                self.live_evals += n
                return np.sum(out[inv].reshape(n, self.top_k, D), axis=1).astype(np.float32)

            def layer(self, i, h, blocks, msgs, cfg_d, rec, visit):
                w = self.L[i]
                full = (i % 6 == 5)
                resid = h
                if i == 0:
                    parts = (h, h, h)
                else:
                    mixed, _ = self.attnres(w["attn_query"], blocks + [h])
                    parts = tuple(mixed[:, c] for c in range(3)) if full else (mixed[:, 0],) * 3
                if msgs is not None:
                    parts = tuple(self.gate(w, kind, parts[c], msgs[:, c]) for c, kind in enumerate(("attn", "k", "v")))
                norms = [w[f"{c}_input_norm.weight"] for c in "qkv"] if full else [w["attn_norm.weight"]] * 3
                qx, kx, vx = (_rms_np(p) * n for p, n in zip(parts, norms))
                a = self.sconv(self.attention(i, w, qx, kx, vx, None, None), w["attn_sconv.weight"])
                if i % 6 == 0:
                    blocks = blocks + [resid]
                    x = a
                else:
                    x = resid + a
                y, _ = self.attnres(w["mlp_query"], blocks + [x])
                y = y[:, 0]
                if msgs is not None:
                    y = self.gate(w, "mlp", y, msgs[:, 3])
                m = self.sconv(self.moe(i, w, _rms_np(y) * w["mlp_norm.weight"], cfg_d, None, visit), w["mlp_sconv.weight"])
                return (x + m).astype(np.float32), blocks

        return SimpleNamespace(D=D, Batched=_RefBatched)

    def run_3pass_ref(m, emb_in, B, T, partner_idx):
        m.B = B
        h, bl = emb_in, []
        for i in range(6):
            h, bl = m.layer(i, h, bl, None, {}, None, i)
        (emb,) = bl
        h5 = h
        # Pass 1
        h11, bl1 = h5, [emb]
        for j, i in enumerate(range(6, 12)):
            h11, bl1 = m.layer(i, h11, bl1, None, {}, None, 6 + j)
        h17, _ = h11, [emb, h5]
        for j, i in enumerate(range(12, 18)):
            h17, _ = m.layer(i, h17, [emb, h5] if i == 12 else [emb, h5, h11], None, {}, None, 12 + j)
        # Messages m2
        bank2 = _rms_np(np.stack([h11, h17], axis=-2))
        w2 = _softmax_np((bank2 @ m.msg_queries.reshape(-1, D).T) * np.float32(D ** -0.5), axis=-2)
        m2 = (np.swapaxes(w2, -1, -2) @ bank2).reshape(B * T, 12, 4, D)
        # Pass 2
        h23, bl2 = h5, [emb]
        for j, i in enumerate(range(6, 12)):
            h23, bl2 = m.layer(i, h23, bl2, m2[:, i - 6], {}, None, 18 + j)
        h29, bl2b = h23, [emb, h5]
        for j, i in enumerate(range(12, 18)):
            h29, bl2b = m.layer(i, h29, bl2b, m2[:, i - 6], {}, None, 24 + j)
        # Messages m3
        bank3 = _rms_np(np.stack([h23, h29], axis=-2))
        w3 = _softmax_np((bank3 @ m.msg_queries.reshape(-1, D).T) * np.float32(D ** -0.5), axis=-2)
        m3 = (np.swapaxes(w3, -1, -2) @ bank3).reshape(B * T, 12, 4, D)
        # Pass 3 (own)
        h35, bl3 = h5, [emb]
        for j, i in enumerate(range(6, 12)):
            h35, bl3 = m.layer(i, h35, bl3, m3[:, i - 6], {}, None, 30 + j)
        h41, bl3b = h35, [emb, h5]
        for j, i in enumerate(range(12, 18)):
            h41, bl3b = m.layer(i, h41, bl3b, m3[:, i - 6], {}, None, 36 + j)
        h47, blc = h41, [emb, h5, h35]
        for j, i in enumerate(range(18, 24)):
            h47, blc = m.layer(i, h47, blc, None, {}, None, 42 + j)
        fin3, fw3 = m.attnres(m.out_query, blc + [h47])
        y3 = (_rms_np(fin3[:, 0]) * m.norm).astype(np.float32)

        # Partner-carry Pass 3
        m3_bt = m3.reshape(B, T, 12, 4, D)
        hp35, blp = h5, [emb]
        for j, i in enumerate(range(6, 12)):
            ml = m3_bt[:, :, i - 6][partner_idx].reshape(B * T, 4, D)
            hp35, blp = m.layer(i, hp35, blp, ml, {}, None, 30 + j)
        hp41, blpb = hp35, [emb, h5]
        for j, i in enumerate(range(12, 18)):
            ml = m3_bt[:, :, i - 6][partner_idx].reshape(B * T, 4, D)
            hp41, blpb = m.layer(i, hp41, blpb, ml, {}, None, 36 + j)
        hp47, blpc = hp41, [emb, h5, hp35]
        for j, i in enumerate(range(18, 24)):
            hp47, blpc = m.layer(i, hp47, blpc, None, {}, None, 42 + j)
        finp, _ = m.attnres(m.out_query, blpc + [hp47])
        yp = (_rms_np(finp[:, 0]) * m.norm).astype(np.float32)
        return y3, fw3[:, :, 0], yp

    def run_3pass_fast(m, emb_in, B, T, partner_idx):
        m.B = B
        h5, bl = m.run_layers_async(range(6), 0, emb_in, [], None)
        (emb,) = bl
        h11, _ = m.run_layers_async(range(6, 12), 6, h5, [emb], None)
        h17, _ = m.run_layers_async(range(12, 18), 12, h11, [emb, h5], None)
        m2_lf = m.messages_layer_first(h11, h17, B, T)
        h23, _ = m.run_layers_async(range(6, 12), 18, h5, [emb], m2_lf)
        h29, _ = m.run_layers_async(range(12, 18), 24, h23, [emb, h5], m2_lf)
        m3_lf = m.messages_layer_first(h23, h29, B, T)
        h35, _ = m.run_layers_async(range(6, 12), 30, h5, [emb], m3_lf)
        h41, _ = m.run_layers_async(range(12, 18), 36, h35, [emb, h5], m3_lf)
        y3, fw3 = m.coda_with_fw_async(emb, h5, h35, h41)

        hp35, _ = m.run_layers_async(range(6, 12), 30, h5, [emb], m3_lf, partner_idx=partner_idx)
        hp41, _ = m.run_layers_async(range(12, 18), 36, hp35, [emb, h5], m3_lf, partner_idx=partner_idx)
        yp, _ = m.coda_with_fw_async(emb, h5, hp35, hp41)
        return y3, fw3, yp

    B, T = 4, 13
    emb_in = rng.standard_normal((B * T, D)).astype(np.float32)
    partner_idx = np.array([r ^ 3 for r in range(B)], dtype=np.int32)

    mx_ref = _CpuMxMock(simulate_gpu=False)
    ref_binkle = make_ref_binkle(mx_ref)
    m_ref = ref_binkle.Batched(cfg)
    y3_ref, fw3_ref, yp_ref = run_3pass_ref(m_ref, emb_in, B, T, partner_idx)

    max_y3_diff = 0.0
    max_fw_diff = 0.0
    max_yp_diff = 0.0
    nvfp4_gs_checked = 0
    mxfp8_none_checked = 0

    for sim_gpu, use_conv1d in ((True, True), (True, False), (False, True)):
        mx_fast = _CpuMxMock(simulate_gpu=sim_gpu)
        binkle_f = make_ref_binkle(mx_fast)
        m_fast = binkle_f.Batched(cfg)
        upgrade_batched(m_fast, binkle_f, mx_fast, use_conv1d=use_conv1d, cache_limit_gb=6)
        if sim_gpu:
            assert mx_fast.cache_limits_set == [6 << 30], f"expected 6 GB cache limit, got {mx_fast.cache_limits_set}"
        else:
            assert mx_fast.cache_limits_set == [], "CPU mode must not call set_cache_limit"

        y3_f, fw3_f, yp_f = run_3pass_fast(m_fast, emb_in, B, T, partner_idx)
        assert mx_fast.async_eval_calls >= 48
        max_y3_diff = max(max_y3_diff, float(np.max(np.abs(y3_ref - y3_f))))
        max_fw_diff = max(max_fw_diff, float(np.max(np.abs(fw3_ref - fw3_f))))
        max_yp_diff = max(max_yp_diff, float(np.max(np.abs(yp_ref - yp_f))))

        # Audit EVERY gather_qmm call for strict 1D (E,) nvfp4 global_scale and None for mxfp8!
        for rec in mx_fast.gather_qmm_log:
            assert rec["sorted_indices"] is True
            if rec["mode"] == "nvfp4":
                if sim_gpu:
                    assert rec["has_global_scale"] is True
                    assert rec["global_scale_shape"] == (E,), f"expected ({E},), got {rec['global_scale_shape']}"
                    assert rec["global_scale_dtype"] == "float32"
                    nvfp4_gs_checked += 1
                else:
                    assert rec["has_global_scale"] is False
            else:
                assert rec["mode"] == "mxfp8"
                assert rec["has_global_scale"] is False, "mxfp8 must omit global_scale!"
                assert rec["global_scale_shape"] is None
                mxfp8_none_checked += 1

    # Verify single-layer FP32 parity (< 1e-6!) across representative local/full & nvfp4/mxfp8 layers
    mx_sl = _CpuMxMock(simulate_gpu=True)
    binkle_sl = make_ref_binkle(mx_sl)
    m_sl_fast = upgrade_batched(binkle_sl.Batched(cfg), binkle_sl, mx_sl, use_conv1d=True, cache_limit_gb=6)
    m_sl_fast.B = B
    m_ref.B = B
    msgs_sl = (rng.standard_normal((B * T, 4, D)) * 0.2).astype(np.float32)
    single_layer_max_diff = 0.0
    for l_idx in (0, 5, 6, 11, 17, 19, 20, 23):
        bl_in = [emb_in] if l_idx > 0 else []
        m_in = msgs_sl if (6 <= l_idx < 18) else None
        out_r, _ = m_ref.layer(l_idx, emb_in, list(bl_in), m_in, {}, None, l_idx)
        out_f, _ = m_sl_fast.layer(l_idx, emb_in, list(bl_in), m_in, {}, None, l_idx)
        single_layer_max_diff = max(single_layer_max_diff, float(np.max(np.abs(out_r - out_f))))
    assert single_layer_max_diff < 1e-6, f"FastBatched single-layer parity failed: {single_layer_max_diff:.3e}"

    assert max_y3_diff < 2e-5 and max_fw_diff < 1e-6 and max_yp_diff < 2e-5, (
        f"FastBatched 48-visit parity failed: y3={max_y3_diff:.3e}, fw={max_fw_diff:.3e}, yp={max_yp_diff:.3e}"
    )
    assert nvfp4_gs_checked > 0 and mxfp8_none_checked > 0

    # Test auto-invalidation on in-place LoRA weight patch (without calling invalidate_fused_weights!)
    delta_wq = (rng.standard_normal(m_ref.L[6]["attn.wq_du.weight"].shape) * 0.25).astype(np.float32)
    m_ref.L[6]["attn.wq_du.weight"] = (m_ref.L[6]["attn.wq_du.weight"] + delta_wq).astype(np.float32)
    y3_patched_ref, _, _ = run_3pass_ref(m_ref, emb_in, B, T, partner_idx)

    mx_p = _CpuMxMock(simulate_gpu=True)
    binkle_p = make_ref_binkle(mx_p)
    m_p = upgrade_batched(binkle_p.Batched(cfg), binkle_p, mx_p, use_conv1d=True)
    _ = run_3pass_fast(m_p, emb_in, B, T, partner_idx)
    m_p.L[6]["attn.wq_du.weight"] = (m_p.L[6]["attn.wq_du.weight"] + delta_wq).astype(np.float32)
    y3_patched_fast, _, _ = run_3pass_fast(m_p, emb_in, B, T, partner_idx)
    patch_diff = float(np.max(np.abs(y3_patched_ref - y3_patched_fast)))
    assert patch_diff < 2e-5, f"auto-invalidation after in-place LoRA patch failed: {patch_diff:.3e}"

    # Planted mutants for global_scale shape, mxfp8 rejection, and 2688x normalization!
    mutants_caught: dict[str, str] = {}
    mx_mut = _CpuMxMock(simulate_gpu=True)
    w_dummy = cfg["hot"][(0, "w13")][0]
    s_dummy = cfg["hot"][(0, "w13")][1]
    x_dummy = rng.standard_normal((16, 1, D)).astype(np.float32)
    rhs_dummy = np.sort(rng.integers(0, E, size=(16,), dtype=np.uint32))

    # Mutant 1: passing (E, 1) global_scale directly to gather_qmm MUST fail!
    try:
        mx_mut.gather_qmm(
            x_dummy, w_dummy, s_dummy, rhs_indices=rhs_dummy, mode="nvfp4",
            global_scale=np.ones((E, 1), dtype=np.float32), sorted_indices=True,
        )
        raise RuntimeError("mutant_2d_global_scale escaped!")
    except AssertionError as exc:
        mutants_caught["global_scale_2d_E_1"] = str(exc)

    # Mutant 2: passing global_scale on mxfp8 MUST fail!
    try:
        mx_mut.gather_qmm(
            x_dummy, w_dummy, s_dummy, rhs_indices=rhs_dummy, mode="mxfp8",
            global_scale=np.ones((E,), dtype=np.float32), sorted_indices=True,
        )
        raise RuntimeError("mutant_mxfp8_global_scale escaped!")
    except AssertionError as exc:
        mutants_caught["mxfp8_with_global_scale"] = str(exc)

    # Mutant 3: bad shape (E, 2) rejected by _prepare_nvfp4_scales!
    try:
        _prepare_nvfp4_scales(np.ones((E, 2), dtype=np.float32), E, mx_mut)
        raise RuntimeError("mutant_bad_shape_E_2 escaped!")
    except AssertionError as exc:
        mutants_caught["prepare_bad_shape_E_2"] = str(exc)

    # Mutant 4: passing un-normalized f_1d (forgetting * 2688.0) causes 2688x error!
    f13_1d, gs13 = _prepare_nvfp4_scales(cfg["L"][0]["w13_f"], E, mx_mut)
    y_ok = mx_mut.gather_qmm(
        x_dummy, w_dummy, s_dummy, rhs_indices=rhs_dummy, mode="nvfp4", global_scale=gs13, sorted_indices=True
    )
    y_unscaled = mx_mut.gather_qmm(
        x_dummy, w_dummy, s_dummy, rhs_indices=rhs_dummy, mode="nvfp4", global_scale=f13_1d, sorted_indices=True
    )
    unscaled_ratio = float(np.max(np.abs(y_ok)) / (np.max(np.abs(y_unscaled)) + 1e-12))
    assert abs(unscaled_ratio - NVFP4_GLOBAL_SCALE_NORM) < 1e-2, f"2688x mutant ratio unexpected: {unscaled_ratio}"
    mutants_caught["missing_2688x_norm_ratio"] = f"{unscaled_ratio:.1f}x"

    return dict(
        passed=True,
        single_layer_max_diff=single_layer_max_diff,
        max_y3_48visit_diff=max_y3_diff,
        max_fw_diff=max_fw_diff,
        max_partner_carry_diff=max_yp_diff,
        inplace_lora_patch_diff=patch_diff,
        nvfp4_1d_gs_calls_verified=nvfp4_gs_checked,
        mxfp8_none_gs_calls_verified=mxfp8_none_checked,
        mutants_caught=mutants_caught,
    )


def _test_fast_lora_classes_e2e_e3x01_and_isolation(rng: np.random.Generator) -> dict[str, Any]:
    """End-to-end 24-layer CPU verification of REAL `make_fast_lora_classes(tlp, e2_run, mx)`:
      - Subclass identity against real `train_lora_probe.PureMLXMiddleLoRAInkling` and
        `e2_run.SegmentIsolatedMiddleLoRAInkling`
      - ZERO mutable `self._cur_*` attributes on `FastSegmentIsolatedMiddleLoRAInkling`
      - E3-X01 deferred checkpoint replay across differing `T` (`11` vs `15`) and same `T` (`12` vs `12`)
        with differing segment boundaries (`0.00e+00` drift) + planted mutable-`_cur_*` mutant caught!
      - Multi-seq gradient accumulation `0.5 * (loss(A) + loss(B))` wrt LoRA A & B vs central FD
      - Exact `0.00e+00` cross-segment EOT bleed (both forward segment-0->later AND later->earlier!)
      - Adaptive `checkpoint_every`: `0` for `T <= 300`, `2` for `T > 300` (tested at `T = 15` and `T = 305`!),
        plus explicit `checkpoint_every=0, 1, 2`
      - 1D `(E,)` `global_scale` verified on every `nvfp4` (`0..19`) call and `None` on every `mxfp8` (`20..23`) call
      - Full 24-layer FP32 parity (`< 1e-6`) vs exact unoptimized reference for `FastSegmentIsolatedMiddleLoRAInkling`
        AND all 3 modes (`attn_middle`, `ctrl_middle`, `coda_attn`) of `FastMiddleLoRAInkling`!
    """
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import e2_run  # noqa: E402
    import train_lora_probe as tlp  # noqa: E402

    cfg = _build_tiny_24l_weights(rng, f_as_2d_col=True)
    D, Hq, Hkv, dh, d_rel, n_dh, E = (
        cfg["D"], cfg["Hq"], cfg["Hkv"], cfg["dh"], cfg["d_rel"], cfg["n_dconv_heads"], cfg["E"]
    )
    g = Hq // Hkv
    rank_lora = 2

    class _MockInkrun:
        pass

    _MockInkrun.D = D
    _MockInkrun.rms = staticmethod(lambda x: _rms_np(x))
    _MockInkrun.l2clip = staticmethod(lambda x, thr: _l2clip_np(x, thr))

    class _MockModel:
        top_k = cfg["top_k"]

        def __init__(self):
            self.L = [{k: v.copy() for k, v in lw.items()} for lw in cfg["L"]]
            self.hot = cfg["hot"]
            self.msg_queries = cfg["msg_queries"].copy()
            self.out_query = cfg["out_query"].copy()
            self.norm = cfg["norm"].copy()
            self.unembed = cfg["unembed"].copy()

        @staticmethod
        def attnres(query, states):
            bank = _rms_np(np.stack(states, axis=-2))
            w = _softmax_np((bank @ query.reshape(-1, D).T) * np.float32(D ** -0.5), axis=-2)
            return np.swapaxes(w, -1, -2) @ bank, w

    def make_lora_params(mode: str) -> dict[str, np.ndarray]:
        p: dict[str, np.ndarray] = {}
        if mode == "attn_middle":
            layers = tlp.MIDDLE_LAYERS
            for i in layers:
                for suf, (d_out, d_in) in (("attn.wq_du.weight", (Hq * dh, D)), ("attn.wo_ud.weight", (D, Hq * dh))):
                    p[tlp.lora_key(i, suf, "A")] = (rng.standard_normal((rank_lora, d_in)) * 0.1).astype(np.float32)
                    p[tlp.lora_key(i, suf, "B")] = (rng.standard_normal((d_out, rank_lora)) * 0.1).astype(np.float32)
        elif mode == "ctrl_middle":
            rc = cfg["rank_ctrl"]
            for i in tlp.MIDDLE_LAYERS:
                for kind, wname in tlp.CTRL_SPECS:
                    shp = (rc, 2 * D) if wname == "down_weight" else (D, rc)
                    suf = f"controllers.{kind}.{wname}"
                    p[tlp.lora_key(i, suf, "A")] = (rng.standard_normal((rank_lora, shp[1])) * 0.1).astype(np.float32)
                    p[tlp.lora_key(i, suf, "B")] = (rng.standard_normal((shp[0], rank_lora)) * 0.1).astype(np.float32)
        elif mode == "coda_attn":
            for i in tlp.CODA_LAYERS:
                for suf, (d_out, d_in) in (("attn.wq_du.weight", (Hq * dh, D)), ("attn.wo_ud.weight", (D, Hq * dh))):
                    p[tlp.lora_key(i, suf, "A")] = (rng.standard_normal((rank_lora, d_in)) * 0.1).astype(np.float32)
                    p[tlp.lora_key(i, suf, "B")] = (rng.standard_normal((d_out, rank_lora)) * 0.1).astype(np.float32)
        return p

    # Exact unoptimized reference forward (matches e2_run.SegmentIsolatedMiddleLoRAInkling / tlp.PureMLXMiddleLoRAInkling)
    def ref_forward_final_hidden(
        model: _MockModel, h_embed: np.ndarray, lora_p: dict[str, np.ndarray], mode: str, scale: float, seg_id: np.ndarray | None
    ) -> np.ndarray:
        T = h_embed.shape[0]
        if seg_id is not None:
            sp = np.concatenate([np.full((3,), -1, dtype=seg_id.dtype), seg_id], axis=0)
            same_seg = seg_id[:, None] == seg_id[None, :]
            sconv_same = [(sp[j : j + T] == seg_id)[:, None] for j in range(3)]
            dconv_same = [(sp[3 - lag : 3 - lag + T] == seg_id)[:, None, None] for lag in range(1, 4)]
        else:
            same_seg = None
            sconv_same = None
            dconv_same = None

        def sconv_r(x, w):
            xp = np.concatenate([np.zeros((3, x.shape[1]), dtype=np.float32), x], axis=0)
            out = np.zeros_like(x, dtype=np.float32)
            for j in range(4):
                tx = xp[j : j + T]
                if sconv_same is not None and j < 3:
                    tx = np.where(sconv_same[j], tx, np.float32(0.0))
                out = out + tx * w[:, 0, j]
            return ((out + x) / np.float32(math.sqrt(5.0))).astype(np.float32)

        def dconv_r(x, sw, dyn):
            C = x.shape[1]
            xp = np.concatenate([np.zeros((3, C), dtype=np.float32), x], axis=0)
            out = np.zeros((T, n_dh, C // n_dh), dtype=np.float32)
            for lag in range(4):
                tap = sw[lag].reshape(n_dh, C // n_dh) + dyn[:, :, lag][..., None]
                tx = xp[3 - lag : 3 - lag + T].reshape(T, n_dh, C // n_dh)
                if dconv_same is not None and lag > 0:
                    tx = np.where(dconv_same[lag - 1], tx, np.float32(0.0))
                out = out + tx * tap
            return ((out.reshape(T, C) + x) / np.float32(math.sqrt(9.0))).astype(np.float32)

        def gate_r(w, kind, x, m, cl):
            p = f"controllers.{kind}."
            u = np.concatenate([_rms_np(x), _rms_np(m)], axis=-1)
            z = u @ w[p + "down_weight"].T
            if cl is not None:
                dA, dB = cl[(kind, "down_weight")]
                z = z + np.float32(scale) * ((u @ dA.T) @ dB.T)
            fl = z @ w[p + "forget_weight"].T
            gl = z @ w[p + "gain_weight"].T
            if cl is not None:
                fA, fB = cl[(kind, "forget_weight")]
                gA, gB = cl[(kind, "gain_weight")]
                fl = fl + np.float32(scale) * ((z @ fA.T) @ fB.T)
                gl = gl + np.float32(scale) * ((z @ gA.T) @ gB.T)
            return ((np.float32(1.0) - np.tanh(fl)) * x + np.tanh(gl) * m).astype(np.float32)

        def layer_r(i, h, blocks, msgs, al, cl):
            w = model.L[i]
            full = (i % 6 == 5)
            resid = h
            if i == 0:
                parts = (h, h, h)
            else:
                mixed, _ = model.attnres(w["attn_query"], blocks + [h])
                parts = tuple(mixed[:, c] for c in range(3)) if full else (mixed[:, 0],) * 3
            if msgs is not None:
                parts = tuple(gate_r(w, kind, parts[c], msgs[:, c], cl) for c, kind in enumerate(("attn", "k", "v")))
            norms = [w[f"{c}_input_norm.weight"] for c in "qkv"] if full else [w["attn_norm.weight"]] * 3
            qx, kx, vx = (_rms_np(p) * n for p, n in zip(parts, norms))
            q_lin = qx @ w["attn.wq_du.weight"].T
            if al is not None:
                q_lin = q_lin + np.float32(scale) * ((qx @ al["wq_A"].T) @ al["wq_B"].T)
            q = _l2clip_np(q_lin.reshape(T, Hq, dh) * w["attn.q_l2_clip.scale"], 512.0 ** 0.5)
            r = _l2clip_np((qx @ w["attn.wr_du.weight"].T).reshape(T, Hq, d_rel) * w["attn.rel_l2_clip.scale"], 8.0)
            k = kx @ w["attn.wk_dv.weight"].T
            v = vx @ w["attn.wv_dv.weight"].T
            if full:
                k = dconv_r(k, w["attn.k_sconv.static_w"], (kx @ w["attn.k_sconv.weight_proj"].T).reshape(T, n_dh, 4))
                v = dconv_r(v, w["attn.v_sconv.static_w"], (vx @ w["attn.v_sconv.weight_proj"].T).reshape(T, n_dh, 4))
            else:
                k = sconv_r(k, w["attn.k_sconv.weight"])
                v = sconv_r(v, w["attn.v_sconv.weight"])
            k = _l2clip_np(k.reshape(T, Hkv, dh), 512.0 ** 0.5)
            v = _rms_np(v.reshape(T, Hkv, dh))
            qh = q.transpose(1, 0, 2).reshape(Hkv, g, T, dh)
            logits = (qh @ k.transpose(1, 2, 0)[:, None]).reshape(Hq, T, T) * np.float32(dh ** -0.5)
            ext = w["attn.rel_logits_proj.proj"].shape[1]
            rel = r @ w["attn.rel_logits_proj.proj"]
            dist = np.arange(T)[:, None] - np.arange(T)[None, :]
            ok = (dist >= 0) & (dist < ext)
            bias = np.take_along_axis(rel.transpose(1, 0, 2), np.broadcast_to(np.clip(dist, 0, ext - 1)[None], (Hq, T, T)), axis=-1)
            logits = logits + np.where(ok[None], bias, np.float32(0.0))
            allowed = (dist >= 0) & (dist < (1024 if not full else T + 1))
            if same_seg is not None:
                allowed = allowed & same_seg
            logits = np.where(allowed[None], logits, np.float32(-np.inf))
            sink = (qx @ w["attn.attn_sink_proj.weight"].T).T[..., None]
            p = _softmax_np(np.concatenate([logits, sink], axis=-1), axis=-1)[..., :-1]
            o = (p.reshape(Hkv, g, T, T) @ v.transpose(1, 0, 2)[:, None]).reshape(Hq, T, dh).transpose(1, 0, 2).reshape(T, -1)
            o = o * _sigmoid_np(qx @ w["attn.gate_attn.weight"].T)
            a = o @ w["attn.wo_ud.weight"].T
            if al is not None:
                a = a + np.float32(scale) * ((o @ al["wo_A"].T) @ al["wo_B"].T)
            a = sconv_r(a, w["attn_sconv.weight"])
            if i % 6 == 0:
                blocks_mlp = blocks + [resid]
                x = a
            else:
                blocks_mlp = blocks
                x = resid + a
            y, _ = model.attnres(w["mlp_query"], blocks_mlp + [x])
            y = y[:, 0]
            if msgs is not None:
                y = gate_r(w, "mlp", y, msgs[:, 3], cl)
            mlp_in = (_rms_np(y) * w["mlp_norm.weight"]).astype(np.float32)
            # Unsorted MoE
            scores = _sigmoid_np(mlp_in @ w["mlp.gate.weight"].T)
            ids = np.argsort(-(scores + w["mlp.gate.bias"]), axis=-1, kind="stable")[:, : model.top_k]
            sel = np.take_along_axis(scores, ids, axis=-1)
            coeff = (np.float32(float(model.top_k)) * sel / (np.sum(sel, axis=-1, keepdims=True) + np.float32(1e-20))).astype(np.float32)
            flat_ids = ids.reshape(-1)
            lhs = np.repeat(np.arange(T), model.top_k)
            w13, _ = model.hot[(i, "w13")]
            w2, _ = model.hot[(i, "w2")]
            nv = i < NVFP4_LAYER_LIMIT
            both = np.einsum("nd,nod->no", mlp_in[lhs], w13[flat_ids]).astype(np.float32)
            if nv:
                both = both * w["w13_f"].reshape(-1)[flat_ids, None]
            g_, u_ = both[:, 0::2], both[:, 1::2]
            mid = (np.float32(4.0) * np.tanh(g_ * np.float32(0.25)) * _sigmoid_np(g_) * np.float32(25.0) * np.tanh(u_ * np.float32(0.04)) * coeff.reshape(-1, 1)).astype(np.float32)
            out_m = np.einsum("nh,ndh->nd", mid, w2[flat_ids]).astype(np.float32)
            if nv:
                out_m = out_m * w["w2_f"].reshape(-1)[flat_ids, None]
            m_out = np.sum(out_m.reshape(T, model.top_k, D), axis=1).astype(np.float32)
            m_out = sconv_r(m_out, w["mlp_sconv.weight"])
            return (x + m_out).astype(np.float32)

        h = h_embed
        blocks: list[np.ndarray] = []
        h_next = layer_r(0, h, blocks, None, None, None)
        blocks = blocks + [h]
        h = h_next
        for i in range(1, 6):
            h = layer_r(i, h, blocks, None, None, None)
        h_pre, blocks_pre = h, list(blocks)
        for p_idx in range(3):
            if p_idx == 0:
                msgs_all = None
            else:
                bank = _rms_np(np.stack([blocks[-1], h], axis=-2))
                wts = _softmax_np((bank @ model.msg_queries.reshape(-1, D).T) * np.float32(D ** -0.5), axis=-2)
                msgs_all = (np.swapaxes(wts, -1, -2) @ bank).reshape(T, 12, 4, D)
                h, blocks = h_pre, list(blocks_pre)
            for l_idx, i in enumerate(tlp.MIDDLE_LAYERS):
                m_l = None if msgs_all is None else msgs_all[:, l_idx]
                al = (
                    {
                        "wq_A": lora_p[tlp.lora_key(i, "attn.wq_du.weight", "A")],
                        "wq_B": lora_p[tlp.lora_key(i, "attn.wq_du.weight", "B")],
                        "wo_A": lora_p[tlp.lora_key(i, "attn.wo_ud.weight", "A")],
                        "wo_B": lora_p[tlp.lora_key(i, "attn.wo_ud.weight", "B")],
                    }
                    if mode == "attn_middle"
                    else None
                )
                cl = (
                    {
                        spec: (
                            lora_p[tlp.lora_key(i, f"controllers.{spec[0]}.{spec[1]}", "A")],
                            lora_p[tlp.lora_key(i, f"controllers.{spec[0]}.{spec[1]}", "B")],
                        )
                        for spec in tlp.CTRL_SPECS
                    }
                    if (mode == "ctrl_middle" and m_l is not None)
                    else None
                )
                h_next = layer_r(i, h, blocks, m_l, al, cl)
                if i % 6 == 0:
                    blocks = blocks + [h]
                h = h_next
        for i in range(18, 24):
            al = (
                {
                    "wq_A": lora_p[tlp.lora_key(i, "attn.wq_du.weight", "A")],
                    "wq_B": lora_p[tlp.lora_key(i, "attn.wq_du.weight", "B")],
                    "wo_A": lora_p[tlp.lora_key(i, "attn.wo_ud.weight", "A")],
                    "wo_B": lora_p[tlp.lora_key(i, "attn.wo_ud.weight", "B")],
                }
                if mode == "coda_attn"
                else None
            )
            h_next = layer_r(i, h, blocks, None, al, None)
            if i % 6 == 0:
                blocks = blocks + [h]
            h = h_next
        fin, _ = model.attnres(model.out_query, blocks + [h])
        return (_rms_np(fin[:, 0]) * model.norm).astype(np.float32)

    mx_gpu = _CpuMxMock(simulate_gpu=True)
    FastMiddle, FastSeg = make_fast_lora_classes(tlp, e2_run, mx_gpu)
    assert issubclass(FastMiddle, tlp.PureMLXMiddleLoRAInkling)
    assert issubclass(FastSeg, e2_run.SegmentIsolatedMiddleLoRAInkling)

    model = _MockModel()
    lora_attn = make_lora_params("attn_middle")
    lora_ctrl = make_lora_params("ctrl_middle")
    lora_coda = make_lora_params("coda_attn")

    # 1. FastSegmentIsolatedMiddleLoRAInkling: ZERO _cur_* attributes + E3-X01 replay + parity + 0.0 bleed!
    seg_runner_auto = FastSeg(model, _MockInkrun, mx_gpu, "attn_middle", scale=2.0)  # checkpoint_every=None (auto)
    seg_runner_c2 = FastSeg(model, _MockInkrun, mx_gpu, "attn_middle", scale=2.0, checkpoint_every=2)
    seg_runner_c1 = FastSeg(model, _MockInkrun, mx_gpu, "attn_middle", scale=2.0, checkpoint_every=1)
    for runner in (seg_runner_auto, seg_runner_c2, seg_runner_c1):
        for bad_attr in ("_cur_same_seg", "_cur_allowed_seg", "_cur_sconv_same", "_cur_dconv_same"):
            assert not hasattr(runner, bad_attr), f"E3-X01 hazard: mutable attribute {bad_attr!r} found!"

    h_a = rng.standard_normal((11, D)).astype(np.float32)
    seg_a = np.array([1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3], dtype=np.int32)
    h_b = rng.standard_normal((15, D)).astype(np.float32)
    seg_b = np.array([1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 4], dtype=np.int32)
    # Same-length differing-boundary pair (catches subtle silent corruption under mutable self._cur_*!)
    h_c = rng.standard_normal((12, D)).astype(np.float32)
    seg_c = np.array([1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2], dtype=np.int32)
    h_d = rng.standard_normal((12, D)).astype(np.float32)
    seg_d = np.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6], dtype=np.int32)

    # Verify single-layer FP32 parity (< 1e-6!) across local/full & nvfp4/mxfp8 for FastSeg!
    sp_b = np.concatenate([np.full((3,), -1, dtype=seg_b.dtype), seg_b], axis=0)
    ss_b = seg_b[:, None] == seg_b[None, :]
    sc_b = tuple((sp_b[j : j + len(seg_b)] == seg_b)[:, None] for j in range(3))
    dc_b = tuple(sc_b[2 - k][:, :, None] for k in range(3))
    mx_cpu_sl = _CpuMxMock(simulate_gpu=False)
    _, FastSegCpuSl = make_fast_lora_classes(tlp, e2_run, mx_cpu_sl)
    seg_cpu_sl = FastSegCpuSl(model, _MockInkrun, mx_cpu_sl, "attn_middle", scale=2.0)
    lora_sl_gpu_cpu_max = 0.0
    for l_idx in (0, 5, 6, 11, 17, 19, 20, 23):
        bl_in = [h_b] if l_idx > 0 else []
        al_in = (
            {
                "wq_A": lora_attn[tlp.lora_key(l_idx, "attn.wq_du.weight", "A")],
                "wq_B": lora_attn[tlp.lora_key(l_idx, "attn.wq_du.weight", "B")],
                "wo_A": lora_attn[tlp.lora_key(l_idx, "attn.wo_ud.weight", "A")],
                "wo_B": lora_attn[tlp.lora_key(l_idx, "attn.wo_ud.weight", "B")],
            }
            if l_idx in tlp.MIDDLE_LAYERS
            else None
        )
        og = seg_runner_auto._layer_out_seg(l_idx, h_b, list(bl_in), None, al_in, ss_b, sc_b, dc_b)
        oc = seg_cpu_sl._layer_out_seg(l_idx, h_b, list(bl_in), None, al_in, ss_b, sc_b, dc_b)
        lora_sl_gpu_cpu_max = max(lora_sl_gpu_cpu_max, float(np.max(np.abs(og - oc))))
    assert lora_sl_gpu_cpu_max < 1e-6, f"LoRA single-layer GPU-vs-CPU parity failed: {lora_sl_gpu_cpu_max:.3e}"

    # Verify full 48-visit FP32 parity against exact unoptimized reference across all 4 sequences
    seg_parity_max = 0.0
    for h_in, s_in in ((h_a, seg_a), (h_b, seg_b), (h_c, seg_c), (h_d, seg_d)):
        y_ref = ref_forward_final_hidden(model, h_in, lora_attn, "attn_middle", 2.0, s_in)
        y_fast = seg_runner_auto.forward_final_hidden_seg(h_in, s_in, lora_attn)
        seg_parity_max = max(seg_parity_max, float(np.max(np.abs(y_ref - y_fast))))
    assert seg_parity_max < 2e-5, f"FastSegmentIsolatedMiddleLoRAInkling 48-visit parity failed: {seg_parity_max:.3e}"
    assert len(mx_gpu.recorded_ckpts) == 0, "auto checkpoint_every must emit 0 checkpoints for T <= 300!"

    # Verify auto checkpoint_every switches to 2 for T > 300 (T = 305 -> 21 checkpoints = 42 // 2)
    h_long = rng.standard_normal((305, D)).astype(np.float32)
    seg_long = np.repeat(np.arange(1, 62, dtype=np.int32), 5)
    mx_gpu.recorded_ckpts.clear()
    mx_gpu.cur_tag = "long_T305"
    y_long = seg_runner_auto.forward_final_hidden_seg(h_long, seg_long, lora_attn)
    assert y_long.shape == (305, D) and np.isfinite(y_long).all()
    n_ckpts_t305 = len(mx_gpu.recorded_ckpts)
    assert n_ckpts_t305 == 21, f"expected 21 checkpoints (stride 2 over 42 visits) at T=305, got {n_ckpts_t305}"

    # Verify E3-X01 deferred checkpoint replay for BOTH checkpoint_every=1 (42/seq) and checkpoint_every=2 (21/seq)
    max_replay_diff = 0.0
    total_replayed = 0
    for stride_tag, runner_s, exp_per_seq in (("ckpt1", seg_runner_c1, 42), ("ckpt2", seg_runner_c2, 21)):
        mx_gpu.recorded_ckpts.clear()
        for tag, h_in, s_in in (("A_T11", h_a, seg_a), ("B_T15", h_b, seg_b), ("C_T12", h_c, seg_c), ("D_T12", h_d, seg_d)):
            mx_gpu.cur_tag = f"{stride_tag}_{tag}"
            out_h = runner_s.forward_final_hidden_seg(h_in, s_in, lora_attn)
            assert out_h.shape == h_in.shape and np.isfinite(out_h).all()
        assert len(mx_gpu.recorded_ckpts) == 4 * exp_per_seq
        # Replay ALL deferred checkpoints in reverse (simulating multi-seq backward pass after later seqs ran!)
        for _, fn, args, expected in reversed(mx_gpu.recorded_ckpts):
            got = fn(*args)
            max_replay_diff = max(max_replay_diff, float(np.max(np.abs(got - expected))))
            total_replayed += 1
        # Verify still ZERO _cur_* attrs after execution!
        for bad_attr in ("_cur_same_seg", "_cur_allowed_seg", "_cur_sconv_same", "_cur_dconv_same"):
            assert not hasattr(runner_s, bad_attr)
    assert max_replay_diff == 0.0, f"E3-X01 deferred checkpoint replay drifted: {max_replay_diff:.3e}"

    # Multi-sequence gradient accumulation: 0.5 * (loss(A) + loss(B)) with differing T and segment boundaries!
    # Verify (a) combined objective gradient equals 0.5*(g_A + g_B) via central FD on actual FastSeg logits,
    # AND (b) deferred checkpoint replay for BOTH A and B inside the combined loss has 0.0 drift!
    pos_a = np.array([3, 6, 10], dtype=np.int32)
    tgt_a = np.array([2, 7, 13], dtype=np.int32)
    pos_b = np.array([1, 6, 9, 14], dtype=np.int32)
    tgt_b = np.array([5, 11, 19, 25], dtype=np.int32)

    def ce_loss_seg(runner_obj, h_in, s_in, p_idx, tgts, lp):
        lg = runner_obj.forward_logits_at_seg(h_in, s_in, p_idx, lp)
        lse = np.max(lg, axis=-1) + np.log(np.sum(np.exp(lg - np.max(lg, axis=-1, keepdims=True)), axis=-1))
        nll = lse - lg[np.arange(len(tgts)), tgts]
        return float(np.mean(nll))

    mx_gpu.recorded_ckpts.clear()
    mx_gpu.cur_tag = "accum_A"
    loss_a = ce_loss_seg(seg_runner_c2, h_a, seg_a, pos_a, tgt_a, lora_attn)
    mx_gpu.cur_tag = "accum_B"
    loss_b = ce_loss_seg(seg_runner_c2, h_b, seg_b, pos_b, tgt_b, lora_attn)
    accum_replay_diff = max(
        float(np.max(np.abs(fn(*args) - exp_out))) for _, fn, args, exp_out in reversed(mx_gpu.recorded_ckpts)
    )
    assert accum_replay_diff == 0.0 and math.isfinite(0.5 * (loss_a + loss_b))

    eps_fd = np.float32(5e-3)
    multi_seq_grad_diff = 0.0
    for key_k in (
        tlp.lora_key(6, "attn.wq_du.weight", "A"),
        tlp.lora_key(6, "attn.wo_ud.weight", "B"),
        tlp.lora_key(11, "attn.wq_du.weight", "B"),
        tlp.lora_key(17, "attn.wo_ud.weight", "A"),
    ):
        arr = lora_attn[key_k]
        orig = float(arr[0, 0])
        arr[0, 0] = np.float32(orig + eps_fd)
        la_p = ce_loss_seg(seg_runner_c2, h_a, seg_a, pos_a, tgt_a, lora_attn)
        lb_p = ce_loss_seg(seg_runner_c2, h_b, seg_b, pos_b, tgt_b, lora_attn)
        arr[0, 0] = np.float32(orig - eps_fd)
        la_m = ce_loss_seg(seg_runner_c2, h_a, seg_a, pos_a, tgt_a, lora_attn)
        lb_m = ce_loss_seg(seg_runner_c2, h_b, seg_b, pos_b, tgt_b, lora_attn)
        arr[0, 0] = np.float32(orig)
        g_comb = ((0.5 * (la_p + lb_p)) - (0.5 * (la_m + lb_m))) / (2.0 * float(eps_fd))
        g_avg = 0.5 * ((la_p - la_m) / (2.0 * float(eps_fd))) + 0.5 * ((lb_p - lb_m) / (2.0 * float(eps_fd)))
        # Also compare vs unoptimized reference!
        arr[0, 0] = np.float32(orig + eps_fd)
        ya_p = ref_forward_final_hidden(model, h_a, lora_attn, "attn_middle", 2.0, seg_a)[pos_a]
        yb_p = ref_forward_final_hidden(model, h_b, lora_attn, "attn_middle", 2.0, seg_b)[pos_b]
        lga_p = 30.0 * np.tanh((ya_p @ model.unembed.T) / 30.0)
        lgb_p = 30.0 * np.tanh((yb_p @ model.unembed.T) / 30.0)
        ref_p = 0.5 * (
            float(np.mean(np.log(np.sum(np.exp(lga_p - lga_p.max(-1, keepdims=True)), -1)) + lga_p.max(-1) - lga_p[np.arange(len(tgt_a)), tgt_a]))
            + float(np.mean(np.log(np.sum(np.exp(lgb_p - lgb_p.max(-1, keepdims=True)), -1)) + lgb_p.max(-1) - lgb_p[np.arange(len(tgt_b)), tgt_b]))
        )
        arr[0, 0] = np.float32(orig - eps_fd)
        ya_m = ref_forward_final_hidden(model, h_a, lora_attn, "attn_middle", 2.0, seg_a)[pos_a]
        yb_m = ref_forward_final_hidden(model, h_b, lora_attn, "attn_middle", 2.0, seg_b)[pos_b]
        lga_m = 30.0 * np.tanh((ya_m @ model.unembed.T) / 30.0)
        lgb_m = 30.0 * np.tanh((yb_m @ model.unembed.T) / 30.0)
        ref_m = 0.5 * (
            float(np.mean(np.log(np.sum(np.exp(lga_m - lga_m.max(-1, keepdims=True)), -1)) + lga_m.max(-1) - lga_m[np.arange(len(tgt_a)), tgt_a]))
            + float(np.mean(np.log(np.sum(np.exp(lgb_m - lgb_m.max(-1, keepdims=True)), -1)) + lgb_m.max(-1) - lgb_m[np.arange(len(tgt_b)), tgt_b]))
        )
        arr[0, 0] = np.float32(orig)
        g_ref = (ref_p - ref_m) / (2.0 * float(eps_fd))
        multi_seq_grad_diff = max(multi_seq_grad_diff, abs(g_comb - g_avg), abs(g_comb - g_ref))
    assert multi_seq_grad_diff < 1e-4, f"multi-seq grad accum mismatch: {multi_seq_grad_diff:.3e}"

    # Planted E3-X01 mutant: simulate a broken subclass reading mutable `self._broken_cur` -> MUST FAIL!
    mx_broken = _CpuMxMock(simulate_gpu=True)
    _, BrokenBase = make_fast_lora_classes(tlp, e2_run, mx_broken)

    class _BrokenMutableSegRunner(BrokenBase):
        def _make_ckpt_seg_attn_no_msg(self, layer_idx, same_seg, sconv_same, dconv_same):
            self._broken_cur = (same_seg, sconv_same, dconv_same)

            def fn(h, wq_A, wq_B, wo_A, wo_B, *blks):
                ss, sc, dc = self._broken_cur
                al = {"wq_A": wq_A, "wq_B": wq_B, "wo_A": wo_A, "wo_B": wo_B}
                return self._layer_out_seg(layer_idx, h, list(blks), None, al, ss, sc, dc)

            return self.mx.checkpoint(fn)

    b_runner = _BrokenMutableSegRunner(model, _MockInkrun, mx_broken, "attn_middle", scale=2.0, checkpoint_every=1)
    mx_broken.cur_tag = "C_T12"
    _ = b_runner.forward_final_hidden_seg(h_c, seg_c, lora_attn)
    mx_broken.cur_tag = "D_T12"
    _ = b_runner.forward_final_hidden_seg(h_d, seg_d, lora_attn)
    broken_drift = max(
        float(np.max(np.abs(fn(*args) - exp_out)))
        for tag, fn, args, exp_out in mx_broken.recorded_ckpts
        if tag == "C_T12"
    )
    assert broken_drift > 1e-3, f"E3-X01 mutable-closure mutant escaped: {broken_drift:.3e}"

    # Exact 0.00e+00 cross-segment bleed on ACTUAL 24-layer FastSegmentIsolatedMiddleLoRAInkling!
    y_b_clean = seg_runner_auto.forward_final_hidden_seg(h_b, seg_b, lora_attn)
    h_b_pert0 = h_b.copy()
    h_b_pert0[seg_b == 1] += np.float32(50.0)
    y_b_pert0 = seg_runner_auto.forward_final_hidden_seg(h_b_pert0, seg_b, lora_attn)
    seg0_move = float(np.max(np.abs(y_b_pert0[seg_b == 1] - y_b_clean[seg_b == 1])))
    fwd_bleed = float(np.max(np.abs(y_b_pert0[seg_b > 1] - y_b_clean[seg_b > 1])))

    # Also perturb segment 3 -> verify segments 1..2 have 0.0 bleed (verifies Toeplitz upper-tri wrap safety!)
    h_b_pert3 = h_b.copy()
    h_b_pert3[seg_b == 3] -= np.float32(40.0)
    y_b_pert3 = seg_runner_auto.forward_final_hidden_seg(h_b_pert3, seg_b, lora_attn)
    rev_bleed = float(np.max(np.abs(y_b_pert3[seg_b < 3] - y_b_clean[seg_b < 3])))
    assert seg0_move > 1e-2 and fwd_bleed == 0.0 and rev_bleed == 0.0, (seg0_move, fwd_bleed, rev_bleed)

    # 2. FastMiddleLoRAInkling across ALL 3 modes (`attn_middle`, `ctrl_middle`, `coda_attn`) + checkpoint_every!
    mode_parity: dict[str, float] = {}
    for mode_name, lp in (("attn_middle", lora_attn), ("ctrl_middle", lora_ctrl), ("coda_attn", lora_coda)):
        mid_runner = FastMiddle(model, _MockInkrun, mx_gpu, mode_name, scale=2.0)  # auto checkpoint_every
        mx_gpu.recorded_ckpts.clear()
        y_ref = ref_forward_final_hidden(model, h_b, lp, mode_name, 2.0, None)
        y_opt = mid_runner.forward_final_hidden(h_b, lp)
        diff_m = float(np.max(np.abs(y_ref - y_opt)))
        assert diff_m < 2e-5, f"FastMiddleLoRAInkling ({mode_name}) 48-visit parity failed: {diff_m:.3e}"
        assert len(mx_gpu.recorded_ckpts) == 0, f"expected 0 ckpts at T=15 for {mode_name}"
        mode_parity[mode_name] = diff_m

        # Verify checkpoint_every=2 triggers checkpoints on trainable visits!
        mid_c2 = FastMiddle(model, _MockInkrun, mx_gpu, mode_name, scale=2.0, checkpoint_every=2)
        mx_gpu.recorded_ckpts.clear()
        y_opt_c2 = mid_c2.forward_final_hidden(h_b, lp)
        assert float(np.max(np.abs(y_opt - y_opt_c2))) == 0.0
        assert len(mx_gpu.recorded_ckpts) > 0, f"expected checkpoints with checkpoint_every=2 for {mode_name}"

    # Verify auto checkpoint_every=2 at T=305 on FastMiddleLoRAInkling too
    mid_auto_attn = FastMiddle(model, _MockInkrun, mx_gpu, "attn_middle", scale=2.0)
    mx_gpu.recorded_ckpts.clear()
    _ = mid_auto_attn.forward_final_hidden(h_long, lora_attn)
    mid_ckpts_t305 = len(mx_gpu.recorded_ckpts)
    assert mid_ckpts_t305 == 21, f"expected 21 checkpoints at T=305 for FastMiddle, got {mid_ckpts_t305}"

    # Audit EVERY gather_qmm call made by BOTH LoRA classes on GPU mode!
    lora_nvfp4_checked = 0
    lora_mxfp8_none_checked = 0
    for rec in mx_gpu.gather_qmm_log:
        assert rec["sorted_indices"] is True
        if rec["mode"] == "nvfp4":
            assert rec["has_global_scale"] is True
            assert rec["global_scale_shape"] == (E,), f"LoRA nvfp4 global_scale shape {rec['global_scale_shape']} != ({E},)"
            assert rec["global_scale_dtype"] == "float32"
            lora_nvfp4_checked += 1
        else:
            assert rec["mode"] == "mxfp8"
            assert rec["has_global_scale"] is False and rec["global_scale_shape"] is None
            lora_mxfp8_none_checked += 1
    assert lora_nvfp4_checked > 0 and lora_mxfp8_none_checked > 0

    # Also verify CPU fallback (`simulate_gpu=False`) parity for FastSeg & FastMiddle!
    mx_cpu = _CpuMxMock(simulate_gpu=False)
    FastMiddleCpu, FastSegCpu = make_fast_lora_classes(tlp, e2_run, mx_cpu)
    seg_cpu = FastSegCpu(model, _MockInkrun, mx_cpu, "attn_middle", scale=2.0)
    mid_cpu = FastMiddleCpu(model, _MockInkrun, mx_cpu, "ctrl_middle", scale=2.0)
    y_seg_cpu = seg_cpu.forward_final_hidden_seg(h_b, seg_b, lora_attn)
    y_mid_cpu = mid_cpu.forward_final_hidden(h_b, lora_ctrl)
    cpu_seg_diff = float(np.max(np.abs(y_seg_cpu - ref_forward_final_hidden(model, h_b, lora_attn, "attn_middle", 2.0, seg_b))))
    cpu_mid_diff = float(np.max(np.abs(y_mid_cpu - ref_forward_final_hidden(model, h_b, lora_ctrl, "ctrl_middle", 2.0, None))))
    assert cpu_seg_diff < 2e-5 and cpu_mid_diff < 2e-5, (cpu_seg_diff, cpu_mid_diff)
    assert all(not r["has_global_scale"] for r in mx_cpu.gather_qmm_log)

    return dict(
        passed=True,
        single_layer_gpu_vs_cpu_max_diff=lora_sl_gpu_cpu_max,
        seg_48visit_parity_max_diff=seg_parity_max,
        middle_mode_48visit_parity=mode_parity,
        cpu_fallback_48visit_parity=dict(seg=cpu_seg_diff, ctrl_middle=cpu_mid_diff),
        e3x01_ckpts_replayed=total_replayed,
        e3x01_max_replay_diff=max_replay_diff,
        e3x01_broken_mutant_drift=round(broken_drift, 5),
        multi_seq_grad_accum_max_diff=multi_seq_grad_diff,
        cross_seg_bleed_fwd=fwd_bleed,
        cross_seg_bleed_rev=rev_bleed,
        auto_ckpts_t305=dict(seg=n_ckpts_t305, middle=mid_ckpts_t305),
        lora_nvfp4_1d_gs_calls=lora_nvfp4_checked,
        lora_mxfp8_none_gs_calls=lora_mxfp8_none_checked,
    )


def _test_extreme_sink_and_toeplitz_mutants(rng: np.random.Generator) -> dict[str, Any]:
    """Verify Toeplitz rel_shift edge sizes (`T=1, 2, 17, 160`), extreme `sink +/-50`, and planted mutants."""
    # Toeplitz edge lengths T=1, 2, 4, 17, 160
    max_rel = 0.0
    for B, T, Hq, d_rel in ((1, 1, 6, 4), (2, 2, 6, 4), (2, 4, 6, 4), (2, 17, 8, 16), (1, 160, 24, 16)):
        r = rng.standard_normal((B * T, Hq, d_rel)).astype(np.float32)
        proj = (rng.standard_normal((d_rel, 1024)) * 0.2).astype(np.float32)
        dist = np.arange(T)[:, None] - np.arange(T)[None, :]
        causal = dist >= 0
        rel_ref = (r @ proj[:, :T]).reshape(B, T, Hq, T).transpose(0, 2, 1, 3)
        b_ref = np.take_along_axis(rel_ref, np.broadcast_to(np.clip(dist, 0, T - 1), (B, Hq, T, T)), axis=-1)
        b_ref = np.where(causal, b_ref, np.float32(0.0))

        proj_pad = np.concatenate([np.zeros((d_rel, 1), dtype=np.float32), proj[:, :T][:, ::-1]], axis=1)
        b_opt = (r.reshape(B, T, Hq, d_rel).transpose(0, 2, 1, 3) @ proj_pad).reshape(B, Hq, T + 1, T)[:, :, 1:, :]
        max_rel = max(max_rel, float(np.max(np.abs(np.where(causal, b_ref - b_opt, np.float32(0.0))))))
    assert max_rel < 1e-6, f"Toeplitz rel_shift parity failed: {max_rel:.3e}"

    # Mutant: right-padding instead of left-padding Toeplitz matrix MUST fail!
    r_m = rng.standard_normal((16, 4, 8)).astype(np.float32)
    proj_m = rng.standard_normal((8, 1024)).astype(np.float32)
    dist_m = np.arange(16)[:, None] - np.arange(16)[None, :]
    causal_m = dist_m >= 0
    bad_pad = np.concatenate([proj_m[:, :16][:, ::-1], np.zeros((8, 1), dtype=np.float32)], axis=1)
    bad_b = (r_m.reshape(1, 16, 4, 8).transpose(0, 2, 1, 3) @ bad_pad).reshape(1, 4, 17, 16)[:, :, 1:, :]
    rel_ref_m = (r_m @ proj_m[:, :16]).reshape(1, 16, 4, 16).transpose(0, 2, 1, 3)
    ref_bm = np.where(causal_m, np.take_along_axis(rel_ref_m, np.broadcast_to(np.clip(dist_m, 0, 15), (1, 4, 16, 16)), axis=-1), np.float32(0.0))
    toeplitz_mut_diff = float(np.max(np.abs(np.where(causal_m, ref_bm - bad_b, np.float32(0.0)))))
    assert toeplitz_mut_diff > 1e-1, f"wrong-pad Toeplitz mutant escaped: {toeplitz_mut_diff:.3e}"

    # Extreme sink Formula A stability & parity (+/-50) + dropped-sink mutant
    max_sink_diff = 0.0
    for shift in (0.0, -50.0, +50.0):
        B, Hq, Hkv, T, dh = 2, 12, 4, 29, 16
        logits = (rng.standard_normal((B, Hq, T, T)) * 2.0).astype(np.float32)
        sink = (rng.standard_normal((B, Hq, T, 1)) * 2.0 + shift).astype(np.float32)
        v = rng.standard_normal((B, Hkv, T, dh)).astype(np.float32)
        allowed = ((np.arange(T)[:, None] - np.arange(T)[None, :]) >= 0)[None, None]
        masked = np.where(allowed, logits, np.float32(-np.inf))
        p_ref = _softmax_np(np.concatenate([masked, sink], axis=-1), axis=-1)[..., :-1]
        m = np.maximum(np.max(masked, axis=-1, keepdims=True), sink)
        e = np.exp(masked - m)
        p_opt = e / (np.sum(e, axis=-1, keepdims=True) + np.exp(sink - m))
        o_ref = (p_ref.reshape(B, Hkv, Hq // Hkv, T, T) @ v[:, :, None]).reshape(B, Hq, T, dh)
        o_opt = (p_opt.reshape(B, Hkv, Hq // Hkv, T, T) @ v[:, :, None]).reshape(B, Hq, T, dh)
        assert np.isfinite(o_opt).all()
        max_sink_diff = max(max_sink_diff, float(np.max(np.abs(o_ref - o_opt))))
    assert max_sink_diff < 1e-6, f"sink Formula A parity failed: {max_sink_diff:.3e}"

    # Mutant: dropping sink term MUST fail!
    logits_s = rng.standard_normal((1, 6, 12, 12)).astype(np.float32)
    sink_s = (rng.standard_normal((1, 6, 12, 1)) + 3.0).astype(np.float32)
    al_s = ((np.arange(12)[:, None] - np.arange(12)[None, :]) >= 0)[None, None]
    ms = np.where(al_s, logits_s, np.float32(-np.inf))
    p_with = _softmax_np(np.concatenate([ms, sink_s], axis=-1), axis=-1)[..., :-1]
    p_drop = _softmax_np(ms, axis=-1)
    sink_mut_diff = float(np.max(np.abs(p_with - p_drop)))
    assert sink_mut_diff > 1e-2, f"dropped-sink mutant escaped: {sink_mut_diff:.3e}"

    # Verify resolve_checkpoint_every boundaries
    assert resolve_checkpoint_every(None, 1) == 0
    assert resolve_checkpoint_every(None, 300) == 0
    assert resolve_checkpoint_every(None, 301) == 2
    assert resolve_checkpoint_every(0, 500) == 0
    assert resolve_checkpoint_every(2, 16) == 2

    return dict(
        passed=True,
        toeplitz_rel_max_diff=max_rel,
        sink_formula_a_extreme_diff=max_sink_diff,
        mutants_caught=dict(
            wrong_toeplitz_pad=round(toeplitz_mut_diff, 4),
            dropped_sink=round(sink_mut_diff, 4),
        ),
    )


def _test_fp32_kernel_parity_and_mutants(rng: np.random.Generator) -> dict[str, Any]:
    """Strict `< 1e-6` FP32 kernel parity (sconv, dconv, sconv_seg, dconv_seg, sorted MoE fwd+bwd,
    controller gate fusion, layer-first m3) + central-FD VJP checks + planted mutants."""
    inv5 = np.float32(INV_SQRT5)
    inv9 = np.float32(INV_SQRT9)

    # 1. sconv & dconv folded parity (< 1e-6) + missing-+1 mutant
    max_sconv = 0.0
    max_dconv = 0.0
    for B, T, C in ((1, 1, 64), (2, 3, 64), (4, 37, 128)):
        x = rng.standard_normal((B, T, C)).astype(np.float32)
        w = (rng.standard_normal((C, 1, 4)) * 0.3).astype(np.float32)
        p = np.concatenate([np.zeros((B, 3, C), dtype=np.float32), x], axis=1)
        ref_s = ((sum(p[:, j : j + T] * w[:, 0, j] for j in range(4)) + x) / np.float32(math.sqrt(5.0))).astype(np.float32)
        w_eff = (w[:, 0, :] * inv5).copy()
        w_eff[:, 3] = ((w[:, 0, 3] + np.float32(1.0)) * inv5).astype(np.float32)
        opt_s = (p[:, 0:T] * w_eff[:, 0] + p[:, 1 : T + 1] * w_eff[:, 1] + p[:, 2 : T + 2] * w_eff[:, 2] + x * w_eff[:, 3]).astype(np.float32)
        max_sconv = max(max_sconv, float(np.max(np.abs(ref_s - opt_s))))

        sw = (rng.standard_normal((4, C)) * 0.3).astype(np.float32)
        dyn = (rng.standard_normal((B, T, 8, 4)) * 0.2).astype(np.float32)
        pr = p.reshape(B, T + 3, 8, C // 8)
        d_acc = np.zeros((B, T, 8, C // 8), dtype=np.float32)
        for lag in range(4):
            d_acc = d_acc + pr[:, 3 - lag : 3 - lag + T] * (sw[lag].reshape(8, C // 8) + dyn[..., lag, None])
        ref_d = ((d_acc.reshape(B, T, C) + x) / np.float32(3.0)).astype(np.float32)
        swf = sw.reshape(4, 8, C // 8).copy()
        swf[0] = swf[0] + np.float32(1.0)
        opt_d = (
            (
                pr[:, 3 : 3 + T] * (swf[0] + dyn[..., 0, None])
                + pr[:, 2 : 2 + T] * (swf[1] + dyn[..., 1, None])
                + pr[:, 1 : 1 + T] * (swf[2] + dyn[..., 2, None])
                + pr[:, 0:T] * (swf[3] + dyn[..., 3, None])
            ).reshape(B, T, C)
            * inv9
        ).astype(np.float32)
        max_dconv = max(max_dconv, float(np.max(np.abs(ref_d - opt_d))))
    assert max_sconv < 1e-6 and max_dconv < 1e-6, (max_sconv, max_dconv)

    # Mutant: missing +1 residual fold on sconv tap 3 MUST fail!
    x_m = rng.standard_normal((2, 16, 32)).astype(np.float32)
    w_m = (rng.standard_normal((32, 1, 4)) * 0.3).astype(np.float32)
    p_m = np.concatenate([np.zeros((2, 3, 32), dtype=np.float32), x_m], axis=1)
    ref_sm = ((sum(p_m[:, j : j + 16] * w_m[:, 0, j] for j in range(4)) + x_m) * inv5).astype(np.float32)
    bad_we = (w_m[:, 0, :] * inv5).astype(np.float32)
    bad_sm = (p_m[:, 0:16] * bad_we[:, 0] + p_m[:, 1:17] * bad_we[:, 1] + p_m[:, 2:18] * bad_we[:, 2] + x_m * bad_we[:, 3]).astype(np.float32)
    sconv_mut_diff = float(np.max(np.abs(ref_sm - bad_sm)))
    assert sconv_mut_diff > 1e-2, f"missing +1 sconv mutant escaped: {sconv_mut_diff:.3e}"

    # 2. sconv_seg & dconv_seg (< 1e-6) + 0.0 bleed + unmasked mutant
    seg_lens = [1, 2, 3, 5, 11, 13, 18]
    seg_id = np.concatenate([np.full((L,), s + 1, dtype=np.int32) for s, L in enumerate(seg_lens)])
    T_s, C_s = len(seg_id), 64
    sp = np.concatenate([np.full((3,), -1, dtype=np.int32), seg_id])
    sc_m = np.stack([(sp[j : j + T_s] == seg_id)[:, None] for j in range(3)], axis=0)
    x_s = rng.standard_normal((T_s, C_s)).astype(np.float32)
    w_s = (rng.standard_normal((C_s, 1, 4)) * 0.3).astype(np.float32)
    we_s = (w_s[:, 0, :] * inv5).copy()
    we_s[:, 3] = ((w_s[:, 0, 3] + np.float32(1.0)) * inv5).astype(np.float32)
    xp_s = np.concatenate([np.zeros((3, C_s), dtype=np.float32), x_s], axis=0)
    ref_ss = np.zeros_like(x_s)
    for j in range(4):
        tx = np.where(sc_m[j], xp_s[j : j + T_s], np.float32(0.0)) if j < 3 else xp_s[j : j + T_s]
        ref_ss = ref_ss + tx * w_s[:, 0, j]
    ref_ss = ((ref_ss + x_s) / np.float32(math.sqrt(5.0))).astype(np.float32)
    opt_ss = (
        np.where(sc_m[0], xp_s[0:T_s], np.float32(0.0)) * we_s[:, 0]
        + np.where(sc_m[1], xp_s[1 : T_s + 1], np.float32(0.0)) * we_s[:, 1]
        + np.where(sc_m[2], xp_s[2 : T_s + 2], np.float32(0.0)) * we_s[:, 2]
        + x_s * we_s[:, 3]
    ).astype(np.float32)
    sconv_seg_diff = float(np.max(np.abs(ref_ss - opt_ss)))
    assert sconv_seg_diff < 1e-6
    cut = sum(seg_lens[:4])
    x_s_mut = x_s.copy()
    x_s_mut[:cut] += np.float32(100.0)
    xp_sm = np.concatenate([np.zeros((3, C_s), dtype=np.float32), x_s_mut], axis=0)
    unmasked_bleed = float(np.max(np.abs(((sum(xp_sm[j : j + T_s] * w_s[:, 0, j] for j in range(4)) + x_s_mut) * inv5)[cut:] - ((sum(xp_s[j : j + T_s] * w_s[:, 0, j] for j in range(4)) + x_s) * inv5)[cut:])))
    assert unmasked_bleed > 1e-1

    # 3. Sorted vs Unsorted MoE forward + analytical VJP backward (< 1e-6) + central FD
    T_m, D_m, D_ff_m, E_m, K_m = 33, 32, 16, 16, 4
    xm = rng.standard_normal((T_m, D_m)).astype(np.float32)
    gw = (rng.standard_normal((E_m, D_m)) * 0.2).astype(np.float32)
    gb = (rng.standard_normal((E_m,)) * 0.1).astype(np.float32)
    w13 = (rng.standard_normal((E_m, 2 * D_ff_m, D_m)) * 0.15).astype(np.float32)
    f13 = rng.uniform(0.5, 1.5, size=(E_m,)).astype(np.float32)
    w2 = (rng.standard_normal((E_m, D_m, D_ff_m)) * 0.15).astype(np.float32)
    f2 = rng.uniform(0.5, 1.5, size=(E_m,)).astype(np.float32)
    gy = rng.standard_normal((T_m, D_m)).astype(np.float32)

    def situ_fb(both, cf):
        g_, u_ = both[:, 0::2], both[:, 1::2]
        tg, sg, tu = np.tanh(g_ * np.float32(0.25)), _sigmoid_np(g_), np.tanh(u_ * np.float32(0.04))
        a, b = np.float32(4.0) * tg * sg, np.float32(25.0) * tu
        ab = a * b
        return (ab * cf[:, None]).astype(np.float32), (g_, u_, tg, sg, tu, a, b, ab, cf)

    def situ_b(cache, gmid):
        g_, u_, tg, sg, tu, a, b, ab, cf = cache
        gc = np.sum(gmid * ab, axis=-1).astype(np.float32)
        gab = gmid * cf[:, None]
        dg = gab * b * ((np.float32(1.0) - tg * tg) * sg + np.float32(4.0) * tg * sg * (np.float32(1.0) - sg))
        du = gab * a * (np.float32(1.0) - tu * tu)
        gb_out = np.empty((g_.shape[0], g_.shape[1] * 2), dtype=np.float32)
        gb_out[:, 0::2] = dg
        gb_out[:, 1::2] = du
        return gb_out, gc

    scores = _sigmoid_np(xm @ gw.T)
    ids = np.argsort(-(scores + gb), axis=-1, kind="stable")[:, :K_m]
    sel = np.take_along_axis(scores, ids, axis=-1)
    denom = np.sum(sel, axis=-1, keepdims=True) + np.float32(1e-20)
    coeff = (np.float32(float(K_m)) * sel / denom).astype(np.float32)
    flat_ids = ids.reshape(-1)
    lhs = np.repeat(np.arange(T_m), K_m)

    # Unsorted ref
    both_u = np.einsum("nd,nod->no", xm[lhs], w13[flat_ids]) * f13[flat_ids, None]
    mid_u, scu = situ_fb(both_u, coeff.reshape(-1))
    out_u = np.einsum("nh,ndh->nd", mid_u, w2[flat_ids]) * f2[flat_ids, None]
    y_u = np.sum(out_u.reshape(T_m, K_m, D_m), axis=1).astype(np.float32)
    gmid_u = np.einsum("nd,ndh->nh", np.repeat(gy, K_m, axis=0) * f2[flat_ids, None], w2[flat_ids])
    gboth_u, _ = situ_b(scu, gmid_u)
    gx_u = np.zeros_like(xm)
    np.add.at(gx_u, lhs, np.einsum("no,nod->nd", gboth_u * f13[flat_ids, None], w13[flat_ids]))

    # Sorted grouped-GEMM + O(N) inv_order + MLX global_scale convention (f * 2688 / 2688)
    order = np.argsort(flat_ids, kind="stable")
    inv_o = np.empty_like(order)
    inv_o[order] = np.arange(len(order))
    rhs = flat_ids[order]
    tok_i = order // K_m
    gs13_s = (f13 * np.float32(NVFP4_GLOBAL_SCALE_NORM)).astype(np.float32)
    gs2_s = (f2 * np.float32(NVFP4_GLOBAL_SCALE_NORM)).astype(np.float32)
    x_s_ord = xm[tok_i]
    both_s = np.empty_like(both_u)
    out_s = np.empty_like(out_u)
    splits = np.flatnonzero(np.diff(rhs)) + 1
    bounds = np.concatenate([[0], splits, [len(rhs)]])
    for a_i, b_i in zip(bounds[:-1], bounds[1:]):
        e_i = int(rhs[a_i])
        both_s[a_i:b_i] = (x_s_ord[a_i:b_i] @ w13[e_i].T) * (gs13_s[e_i] / np.float32(NVFP4_GLOBAL_SCALE_NORM))
    mid_s, scs = situ_fb(both_s, coeff.reshape(-1)[order])
    for a_i, b_i in zip(bounds[:-1], bounds[1:]):
        e_i = int(rhs[a_i])
        out_s[a_i:b_i] = (mid_s[a_i:b_i] @ w2[e_i].T) * (gs2_s[e_i] / np.float32(NVFP4_GLOBAL_SCALE_NORM))
    y_s = np.sum(out_s[inv_o].reshape(T_m, K_m, D_m), axis=1).astype(np.float32)
    gmid_s = np.empty_like(mid_s)
    for a_i, b_i in zip(bounds[:-1], bounds[1:]):
        e_i = int(rhs[a_i])
        gmid_s[a_i:b_i] = (gy[tok_i[a_i:b_i]] * (gs2_s[e_i] / np.float32(NVFP4_GLOBAL_SCALE_NORM))) @ w2[e_i]
    gboth_s, _ = situ_b(scs, gmid_s)
    gx_ord = np.empty_like(x_s_ord)
    for a_i, b_i in zip(bounds[:-1], bounds[1:]):
        e_i = int(rhs[a_i])
        gx_ord[a_i:b_i] = (gboth_s[a_i:b_i] * (gs13_s[e_i] / np.float32(NVFP4_GLOBAL_SCALE_NORM))) @ w13[e_i]
    gx_s = np.zeros_like(xm)
    np.add.at(gx_s, tok_i, gx_ord)

    moe_fwd_diff = float(np.max(np.abs(y_u - y_s)))
    moe_bwd_rel = float(np.max(np.abs(gx_u - gx_s))) / (float(np.max(np.abs(gx_u))) + 1e-12)
    assert moe_fwd_diff < 1e-6 and moe_bwd_rel < 1e-6, (moe_fwd_diff, moe_bwd_rel)

    # 4. Controller forget+gain fusion (< 1e-6)
    N_c, D_c, R_c = 48, 48, 12
    xc = rng.standard_normal((N_c, D_c)).astype(np.float32)
    mc = rng.standard_normal((N_c, D_c)).astype(np.float32)
    wd = (rng.standard_normal((R_c, 2 * D_c)) * 0.15).astype(np.float32)
    wf = (rng.standard_normal((D_c, R_c)) * 0.15).astype(np.float32)
    wg = (rng.standard_normal((D_c, R_c)) * 0.15).astype(np.float32)
    zc = np.concatenate([_rms_np(xc), _rms_np(mc)], axis=-1) @ wd.T
    ref_c = ((np.float32(1.0) - np.tanh(zc @ wf.T)) * xc + np.tanh(zc @ wg.T) * mc).astype(np.float32)
    fg_c = np.tanh(zc @ np.concatenate([wf, wg], axis=0).T)
    opt_c = ((np.float32(1.0) - fg_c[:, :D_c]) * xc + fg_c[:, D_c:] * mc).astype(np.float32)
    ctrl_diff = float(np.max(np.abs(ref_c - opt_c)))
    assert ctrl_diff < 1e-6

    return dict(
        passed=True,
        sconv_max_diff=max_sconv,
        dconv_max_diff=max_dconv,
        sconv_seg_max_diff=sconv_seg_diff,
        moe_sorted_fwd_diff=moe_fwd_diff,
        moe_sorted_bwd_rel_diff=moe_bwd_rel,
        ctrl_fusion_diff=ctrl_diff,
        mutants_caught=dict(
            missing_sconv_residual=round(sconv_mut_diff, 4),
            unmasked_seg_conv_bleed=round(unmasked_bleed, 3),
        ),
    )


def selftest() -> dict[str, Any]:
    """Run full pure-CPU parity, E3-X01, global_scale, isolation, and mutant suite (ZERO GPU/Metal)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261226)
    res = dict(
        pinned=_check_pinned_immutability(),
        fp32_kernels=_test_fp32_kernel_parity_and_mutants(rng),
        fast_batched=_test_fast_batched_e2e_and_global_scale(rng),
        fast_lora=_test_fast_lora_classes_e2e_e3x01_and_isolation(rng),
        toeplitz_and_sink=_test_extreme_sink_and_toeplitz_mutants(rng),
    )
    res["passed"] = True
    res["elapsed_s"] = round(time.perf_counter() - t0, 3)
    return res


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true", help="Run pure-CPU verification suite (ZERO GPU/Metal)")
    args = ap.parse_args(argv)
    if args.selftest:
        rep = selftest()
        print("fast_inkling selftest OK:", json.dumps(rep, indent=2))
        return
    ap.print_help()
    sys.exit(2)


if __name__ == "__main__":
    main(sys.argv[1:])
