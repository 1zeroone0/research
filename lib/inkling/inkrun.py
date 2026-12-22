"""inkrun.py -- instrumented full-sequence forward for Inkling-2-Mini-Base (text path), MLX.

Author: fable-3.  Independent re-derivation from the HF reference
(shared/experiments/reference-src/transformers@71c2a8c1.../inkling2_loop/modeling_inkling2_loop.py)
and core_model_loading.Inkling2LoopDequantizeExperts.  NOT a copy of mlx_vlm or of a peer runner.

Design goals (why another forward exists):
  * memory-light: expert weights stay packed on disk (np.memmap, shared page cache across
    processes); only the experts actually routed to are copied to the GPU, per layer application.
    Private footprint ~4-5 GB instead of ~20 GB.
  * every numeric "machinery" choice is an explicit switch: activation quantization
    (the checkpoint's hf_quant_config `required_activation_quantization`), number of loop
    passes, frozen routing, perturbation hooks at named points.  Arithmetic is float32
    throughout (dtype regimes are fable-2's lane: shared/experiments/fable-2/).
  * full-sequence, no KV cache: state is recomputed, so nothing hidden persists between calls.

Run with the preinstalled interpreter (mlx 0.32.5; mx.gather_qmm has native nvfp4/mxfp8 modes):
  /opt/homebrew/Cellar/omlx/0.8.6rc1/libexec/bin/python3.11 inkrun.py "The capital of France is"

Layer application index ("visit") j in 0..47:
  j 0..5   = layers 0..5 (pre-loop)
  j 6..17  = layers 6..17 pass 1 ; j 18..29 = pass 2 ; j 30..41 = pass 3
  j 42..47 = layers 18..23 (post-loop)
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CKPT = ROOT / "shared/checkpoints/Inkling-2-Mini-Base"
D = 2304
F32 = mx.float32
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)


# ----------------------------------------------------------------------------- weights
class Checkpoint:
    """Zero-copy view of the canonical safetensors file (read-only memmap)."""

    def __init__(self, path: Path | None = None):
        path = path or next(CKPT.glob("model-*.safetensors"))
        self.path = path
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            self.header = json.loads(f.read(n))
        self.header.pop("__metadata__", None)
        self.base = 8 + n
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def raw(self, name: str) -> np.ndarray:
        """Raw bytes reinterpreted (BF16 -> uint16, F8_E4M3/U8 -> uint8, F32 -> float32)."""
        m = self.header[name]
        a, b = m["data_offsets"]
        dt = {"BF16": "<u2", "F32": "<f4", "F8_E4M3": "u1", "U8": "u1"}[m["dtype"]]
        return self.mm[self.base + a:self.base + b].view(dt).reshape(m["shape"])

    def f32(self, name: str) -> mx.array:
        m = self.header[name]
        r = self.raw(name)
        if m["dtype"] == "BF16":
            return mx.array(np.ascontiguousarray(r)).view(mx.bfloat16).astype(F32)
        if m["dtype"] == "F32":
            return mx.array(np.ascontiguousarray(r))
        raise TypeError(name)


def e4m3_decode(b: np.ndarray) -> np.ndarray:
    """float8_e4m3fn byte -> float32 (numpy, independent of MLX's decoder)."""
    b = b.astype(np.int32)
    s = 1.0 - 2.0 * (b >> 7)
    e = (b >> 3) & 15
    m = b & 7
    v = np.where(e == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (e - 7.0))
    return (s * v).astype(np.float32)


def dequant_expert_rows(ck: Checkpoint, layer: int, which: str, expert: int, rows=slice(None)) -> np.ndarray:
    """Independent numpy dequantization of one expert matrix (for cross-checks).  which in {'w13','w2'}."""
    p = f"model.llm.layers.{layer}.mlp.experts.{which}_weight"
    w = ck.raw(p)[expert, rows]
    s = ck.raw(p + "_scale")[expert, rows]
    if p + "_amax" in ck.header:  # NVFP4
        vals = np.stack([E2M1[w & 15], E2M1[w >> 4]], -1).reshape(*w.shape[:-1], -1)
        sc = np.repeat(e4m3_decode(s), 16, axis=-1)
        f = ck.raw(p + "_amax")[expert] / ck.raw(p + "_outer_scale_denominator")[0]
        return vals * sc * f
    return e4m3_decode(w) * np.repeat(np.exp2(s.astype(np.float32) - 127), 32, axis=-1)


# ----------------------------------------------------------------------------- numerics
def rms(x, eps=1e-6):
    return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps)


def l2clip(x, thr):
    n = mx.sqrt(mx.sum(x * x, axis=-1, keepdims=True))
    return x * mx.minimum(thr / (n + 1e-6), 1.0)


def e4m3_round(s):
    """Round non-negative float32 to the nearest float8_e4m3fn value (max 448, subnormal step 2^-9)."""
    s = mx.clip(s, 0.0, 448.0)
    e = mx.clip(mx.floor(mx.log2(mx.maximum(s, 1e-30))), -6.0, 8.0)
    step = mx.power(2.0, e - 3.0)
    return mx.minimum(mx.round(s / step) * step, 448.0)


def fq_e2m1(x):
    """Nearest E2M1 value {0,.5,1,1.5,2,3,4,6} with sign (fouroversix reference.fake_quantize_to_e2m1)."""
    a = mx.abs(x)
    q = mx.where(a < 2, mx.round(2 * a) / 2, mx.where(a < 4, mx.round(a), mx.minimum(2 * mx.round(a / 2), 6.0)))
    return mx.sign(x) * q


def fakequant_nvfp4(x, rule="fouroversix_mae", amax=None):
    """Quantize->dequantize activations as NVFP4, per-token amax, block 16.
    rule: 'static_6' (plain NVFP4) | 'static_4' | 'fouroversix_mae' | 'fouroversix_mse'.
    Follows fouroversix 1.0.5 quantize/pytorch/reference.py (quantize_to_nvfp4 + select_fouroversix)."""
    shp = x.shape
    x = x.reshape(-1, shp[-1] // 16, 16).astype(F32)
    if amax is None:   # per-token amax (hf_quant_config: amax_type=per_token)
        amax = mx.maximum(mx.max(mx.abs(x), axis=(-1, -2), keepdims=True), 1e-30)
    else:              # static outer scale (SGLang MegaMoE convention for the SiTU hidden)
        amax = mx.array(float(amax))
    bmax = mx.max(mx.abs(x), axis=-1, keepdims=True)
    static = rule.startswith("static")
    M = 448.0 if static else 256.0
    vmax = 4.0 if rule == "static_4" else 6.0
    dec = amax / (vmax * M)
    hp = bmax / vmax / dec

    def one(scale):
        ok = scale > 0
        q = fq_e2m1(mx.where(ok, x / (dec * mx.where(ok, scale, 1.0)), 0.0))
        return q * scale * dec

    d6 = one(e4m3_round(hp))
    if static:
        return d6.reshape(shp)
    d4 = one(e4m3_round(hp * 1.5))
    if rule.endswith("mae"):
        e6, e4 = mx.sum(mx.abs(d6 - x), -1, keepdims=True), mx.sum(mx.abs(d4 - x), -1, keepdims=True)
    else:
        e6, e4 = mx.sum((d6 - x) ** 2, -1, keepdims=True), mx.sum((d4 - x) ** 2, -1, keepdims=True)
    return mx.where(e4 < e6, d4, d6).reshape(shp)


def fakequant_mxfp8(x):
    """MXFP8 (E4M3 elements, one power-of-two E8M0 scale per 32).  OCP MX v1.0 convention:
    shared exponent = floor(log2(max|x|)) - 8, elements saturate at 448.  ASSUMED convention."""
    shp = x.shape
    x = x.reshape(-1, shp[-1] // 32, 32).astype(F32)
    bmax = mx.max(mx.abs(x), axis=-1, keepdims=True)
    sc = mx.power(2.0, mx.floor(mx.log2(mx.maximum(bmax, 1e-30))) - 8.0)
    return (mx.sign(x) * e4m3_round(mx.abs(x) / sc) * sc).reshape(shp)


# ----------------------------------------------------------------------------- model
VISIT_LAYERS = tuple(range(6)) + tuple(range(6, 18)) * 3 + tuple(range(18, 24))


class Inkling:
    def __init__(self, ck: Checkpoint | None = None, hot_experts: bool = False, verbose: bool = True):
        t0 = time.time()
        mx.set_cache_limit(1 << 30)   # keep MLX's free-buffer cache small: transient expert arrays are large
        self.ck = ck or Checkpoint()
        self.hot = {} if hot_experts else None
        g = lambda n: self.ck.f32("model.llm." + n)
        self.embed_raw = self.ck.raw("model.llm.embed.weight")            # memmap bf16 bits
        self.embed_norm = g("embed_norm.weight")
        self.norm = g("norm.weight")
        self.unembed = mx.array(np.ascontiguousarray(self.ck.raw("model.llm.unembed.weight")[:200058])).view(mx.bfloat16)
        self.out_query = g("attn_res.output_query")
        q = g("middle_cycle_cross_pass_queries").reshape(12, 2, D)
        kv = g("middle_cycle_cross_pass_kv_queries").reshape(12, 2, D)
        self.msg_queries = mx.concatenate([q[:, :1], kv, q[:, 1:]], axis=1)     # [12, (q,k,v,mlp), D]
        self.L = []
        for i in range(24):
            p = f"layers.{i}."
            names = [k[len("model.llm." + p):] for k in self.ck.header if k.startswith("model.llm." + p) and ".experts." not in k]
            w = {n: g(p + n) for n in names}
            if i > 0:
                w["attn_query"] = g(f"attn_res.attn_queries.{i - 1}")   # raw index = physical layer - 1
            w["mlp_query"] = g(f"attn_res.mlp_queries.{i}")
            for which in ("w13", "w2"):
                e = f"model.llm.{p}mlp.experts.{which}_weight"
                if e + "_amax" in self.ck.header:
                    w[which + "_f"] = mx.array(self.ck.raw(e + "_amax") / self.ck.raw(e + "_outer_scale_denominator")[0])
            self.L.append(w)
        mx.eval([list(w.values()) for w in self.L], self.unembed, self.msg_queries)
        if verbose:
            print(f"[inkrun] non-expert weights loaded in {time.time() - t0:.1f}s; MLX active {mx.get_active_memory() / 1e9:.2f} GB")

    # ---- sub-operations ------------------------------------------------------
    @staticmethod
    def attnres(query, states):
        """BlockAttentionResidual: softmax(q . rms(state_s) / sqrt(D)) over depth-states; values are normalized too."""
        bank = rms(mx.stack(states, axis=-2))                     # [T, S, D]
        w = mx.softmax((bank @ query.reshape(-1, D).T) * D ** -0.5, axis=-2)   # [T, S, nq]
        return mx.swapaxes(w, -1, -2) @ bank, w                    # [T, nq, D], weights

    @staticmethod
    def sconv(x, w):
        """Static depthwise causal conv, kernel 4, PyTorch layout w[C,1,4] (tap 3 = current token)."""
        T = x.shape[0]
        xp = mx.concatenate([mx.zeros((3, x.shape[1])), x], axis=0)
        out = sum(xp[j:j + T] * w[:, 0, j] for j in range(4))
        return (out + x) / math.sqrt(5)

    @staticmethod
    def dconv(x, static_w, dyn):
        """Dynamic conv (global layers): taps[lag] = static_w[lag] + dyn[t, head, lag], lag 0 = current token."""
        T, C = x.shape
        xp = mx.concatenate([mx.zeros((3, C)), x], axis=0)
        out = 0
        for lag in range(4):
            tap = static_w[lag].reshape(8, C // 8) + dyn[:, :, lag][..., None]      # [T, 8, C/8]
            out = out + xp[3 - lag:3 - lag + T].reshape(T, 8, C // 8) * tap
        return (out.reshape(T, C) + x) / math.sqrt(9)

    def gate(self, w, kind, x, m):
        p = f"controllers.{kind}."
        z = mx.concatenate([rms(x), rms(m)], axis=-1) @ w[p + "down_weight"].T
        return (1 - mx.tanh(z @ w[p + "forget_weight"].T)) * x + mx.tanh(z @ w[p + "gain_weight"].T) * m

    def attention(self, i, w, qx, kx, vx, rec=None, ban_key=None):
        T = qx.shape[0]
        full = i % 6 == 5
        q = l2clip((qx @ w["attn.wq_du.weight"].T).reshape(T, 24, 128) * w["attn.q_l2_clip.scale"], 512 ** 0.5)
        r = l2clip((qx @ w["attn.wr_du.weight"].T).reshape(T, 24, 16) * w["attn.rel_l2_clip.scale"], 8.0)
        k = kx @ w["attn.wk_dv.weight"].T
        v = vx @ w["attn.wv_dv.weight"].T
        if full:
            k = self.dconv(k, w["attn.k_sconv.static_w"], (kx @ w["attn.k_sconv.weight_proj"].T).reshape(T, 8, 4))
            v = self.dconv(v, w["attn.v_sconv.static_w"], (vx @ w["attn.v_sconv.weight_proj"].T).reshape(T, 8, 4))
        else:
            k = self.sconv(k, w["attn.k_sconv.weight"])
            v = self.sconv(v, w["attn.v_sconv.weight"])
        k = l2clip(k.reshape(T, 8, 128), 512 ** 0.5)
        v = rms(v.reshape(T, 8, 128))
        # logits[h, t, s]; kv head g serves query heads 3g..3g+2
        qh = q.transpose(1, 0, 2).reshape(8, 3, T, 128)
        logits = (qh @ k.transpose(1, 2, 0)[:, None]).reshape(24, T, T) * 128 ** -0.5
        ext = w["attn.rel_logits_proj.proj"].shape[1]
        rel = r @ w["attn.rel_logits_proj.proj"]                               # [T, 24, ext]
        dist = mx.arange(T)[:, None] - mx.arange(T)[None, :]                   # [t, s]
        ok = (dist >= 0) & (dist < ext)
        bias = mx.take_along_axis(rel.transpose(1, 0, 2), mx.broadcast_to(mx.clip(dist, 0, ext - 1)[None], (24, T, T)), axis=-1)
        logits = logits + mx.where(ok[None], bias, 0.0)
        window = 1024 if not full else T + 1
        allowed = (dist >= 0) & (dist < window)
        if ban_key is not None:          # ablation: later tokens may not attend to key position `ban_key`
            banned = (mx.arange(T)[None, :] == ban_key) & (mx.arange(T)[:, None] > ban_key)
            logits = mx.where(banned[None], -mx.inf, logits)
        logits = mx.where(allowed[None], logits, -mx.inf)
        sink = (qx @ w["attn.attn_sink_proj.weight"].T).T[..., None]           # [24, T, 1]
        p = mx.softmax(mx.concatenate([logits, sink], axis=-1), axis=-1)
        if rec is not None:
            rec["sink_mass"] = p[..., -1]
            rec["key0_mass"] = p[..., 0]         # [24, T] attention mass on key position 0
            rec["key1_mass"] = p[..., 1] if T > 1 else p[..., 0] * 0
        p = p[..., :-1]
        o = (p.reshape(8, 3, T, T) @ v.transpose(1, 0, 2)[:, None]).reshape(24, T, 128).transpose(1, 0, 2).reshape(T, -1)
        o = o * mx.sigmoid(qx @ w["attn.gate_attn.weight"].T)
        return o @ w["attn.wo_ud.weight"].T

    def _expert_arrays(self, i, which, uniq):
        e = f"model.llm.layers.{i}.mlp.experts.{which}_weight"
        if self.hot is not None:
            key = (i, which)
            if key not in self.hot:
                wq = mx.array(np.ascontiguousarray(self.ck.raw(e)).view("<u4"))
                sc = mx.array(np.ascontiguousarray(self.ck.raw(e + "_scale")))
                mx.eval(wq, sc)
                self.hot[key] = (wq, sc)
            return self.hot[key][0], self.hot[key][1], None
        wq = mx.array(np.ascontiguousarray(self.ck.raw(e)[uniq]).view("<u4"))
        sc = mx.array(np.ascontiguousarray(self.ck.raw(e + "_scale")[uniq]))
        return wq, sc, uniq

    def moe(self, i, w, x, cfg, rec=None, visit=None):
        """x: [T, D] normalized MLP input.  Returns [T, D]."""
        T = x.shape[0]
        scores = mx.sigmoid(x @ w["mlp.gate.weight"].T)                        # [T, 128]
        biased = scores + w["mlp.gate.bias"]
        forced = cfg.get("force_routes")
        if forced is not None and visit in forced:
            ids = mx.array(forced[visit])
        else:
            ids = mx.argsort(-biased, axis=-1)[:, :8]
        sel = mx.take_along_axis(scores, ids, axis=-1)
        fw = cfg.get("force_weights")
        coeff = mx.array(fw[visit]) if (fw is not None and visit in fw) else 8.0 * sel / (mx.sum(sel, -1, keepdims=True) + 1e-20)
        nv = i < 20
        mode = "nvfp4" if nv else "mxfp8"
        aq = cfg.get("act_quant")
        ids_np = np.array(ids)
        if self.hot is None:
            uniq, inv = np.unique(ids_np.reshape(-1), return_inverse=True)
            rhs = mx.array(inv.astype(np.uint32))
        else:
            uniq, rhs = None, ids.reshape(-1).astype(mx.uint32)
        lhs = mx.repeat(mx.arange(T, dtype=mx.uint32), 8)

        aqv = cfg.get("aq_visits")
        if aqv is not None and visit not in aqv:
            aq = None

        def quant(a, hidden=False):
            if not aq:
                return a
            if not nv:
                return fakequant_mxfp8(a)
            if aq == "mega_static":   # emulation of SGLang MegaMoE: static |act|<=4*25*route_scale bound for the hidden
                return fakequant_nvfp4(a, "static_6", amax=800.0) if hidden else fakequant_nvfp4(a, "static_6")
            return fakequant_nvfp4(a, aq if isinstance(aq, str) else "fouroversix_mae")

        def proj(which, a, lhs_idx):
            wq, sc, _ = self._expert_arrays(i, which, uniq)
            y = mx.gather_qmm(a, wq, sc, lhs_indices=lhs_idx, rhs_indices=rhs, mode=mode)
            if nv:
                y = y * w[which + "_f"][ids.reshape(-1)][:, None, None]
            return y

        xin = quant(x)
        both = proj("w13", xin[:, None, :], lhs)                               # [T*8, 1, 2304]
        g_, u_ = both[..., 0::2], both[..., 1::2]
        mid = 4 * mx.tanh(g_ / 4) * mx.sigmoid(g_) * 25 * mx.tanh(u_ / 25)      # SiTU(beta=4)(gate) * softcap(25)(up)
        # routing weight (gamma) is folded into the hidden BEFORE the w2 matmul / its quantization, as in SGLang
        mid = mid * coeff.reshape(T * 8, 1, 1)
        mid_q = quant(mid, hidden=True)
        out = proj("w2", mid_q, mx.arange(T * 8, dtype=mx.uint32))[:, 0, :].reshape(T, 8, D)
        y = mx.sum(out, axis=1)
        if rec is not None:
            rec["scores"], rec["ids"], rec["coeff"] = scores, ids, coeff
            if aq:
                rec["aq_err_in"] = mx.sqrt(mx.sum((xin - x) ** 2, -1) / mx.sum(x ** 2, -1))
                rec["aq_err_mid"] = mx.sqrt(mx.sum((mid_q - mid) ** 2) / mx.sum(mid ** 2))
        return y

    def layer(self, i, h, blocks, msgs, cfg, rec, visit):
        w = self.L[i]
        hook = cfg.get("hook") or (lambda tag, visit, x: x)
        full = i % 6 == 5
        resid = h
        if i == 0:
            parts = (h, h, h)
        else:
            mixed, aw = self.attnres(w["attn_query"], blocks + [h])
            if rec is not None:
                rec["attn_in_w"] = aw
            parts = tuple(mixed[:, c] for c in range(3)) if full else (mixed[:, 0],) * 3
        if msgs is not None:
            parts = tuple(self.gate(w, kind, parts[c], msgs[:, c]) for c, kind in enumerate(("attn", "k", "v")))
        norms = [w[f"{c}_input_norm.weight"] for c in "qkv"] if full else [w["attn_norm.weight"]] * 3
        qx, kx, vx = (rms(p) * n for p, n in zip(parts, norms))
        a = self.attention(i, w, qx, kx, vx, rec, ban_key=cfg.get("ban_key"))
        a = hook("attn_out", visit, self.sconv(a, w["attn_sconv.weight"]))
        if i % 6 == 0:
            blocks = blocks + [resid]
            x = a
        else:
            x = resid + a
        y, mw = self.attnres(w["mlp_query"], blocks + [x])
        y = y[:, 0]
        if msgs is not None:
            y = self.gate(w, "mlp", y, msgs[:, 3])
        mlp_in = hook("mlp_in", visit, rms(y) * w["mlp_norm.weight"])
        m = self.moe(i, w, mlp_in, cfg, rec, visit)
        m = hook("mlp_out", visit, self.sconv(m, w["mlp_sconv.weight"]))
        out = hook("resid", visit, x + m)
        if rec is not None:
            rec["mlp_in_w"] = mw
            rec["h"] = out
            rec["mlp_in"] = mlp_in
        return out, blocks

    # ---- forward ---------------------------------------------------------------
    def embed(self, ids):
        e = mx.array(np.ascontiguousarray(self.embed_raw[np.asarray(ids)])).view(mx.bfloat16).astype(F32)
        return rms(e) * self.embed_norm

    def forward(self, ids, *, num_passes=3, act_quant=None, aq_visits=None, record=False, hook=None,
                force_routes=None, force_weights=None, inputs_embeds=None, logits="last", ban_key=None):
        """ids: list[int].  Returns dict(logits=[V] or [T,V], trace=list of 48 per-visit dicts if record).
        act_quant: None | True | 'fouroversix_mae' | 'static_6' | 'mega_static' (applied to NVFP4 layers; MXFP8 layers use fakequant_mxfp8)
        aq_visits: optional set of visit indices to which act_quant is restricted.
        hook(tag, visit, x) -> x : perturbation/patch hook; tags: embed, attn_out, mlp_in, mlp_out, resid, final_in
        force_routes / force_weights: {visit: [T,8] array} to freeze expert selection / mixing coefficients.
        ban_key: int j -> at every layer application, positions > j may not attend to key position j (ablation)."""
        cfg = dict(act_quant=act_quant, aq_visits=aq_visits, hook=hook, force_routes=force_routes, force_weights=force_weights, ban_key=ban_key)
        hk = hook or (lambda tag, visit, x: x)
        h = self.embed(ids) if inputs_embeds is None else inputs_embeds
        h = hk("embed", -1, h)
        T = h.shape[0]
        assert T < 1024, "this runner omits log-scaling (>=8192) and keeps one window; keep T < 1024"
        trace = []
        blocks = []
        visit = 0

        cur_pass = 0

        def run(i, h, blocks, msgs=None):
            nonlocal visit
            rec = {"layer": i, "visit": visit, "pass": cur_pass} if record else None
            h, blocks = self.layer(i, h, blocks, msgs, cfg, rec, visit)
            mx.eval(h)
            if rec is not None:
                mx.eval(list(v for v in rec.values() if isinstance(v, mx.array)))
                trace.append(rec)
            visit += 1
            return h, blocks

        for i in range(6):
            h, blocks = run(i, h, blocks)
        h_pre, blocks_pre = h, blocks
        for p in range(num_passes):
            cur_pass = p + 1
            if p == 0:
                msgs_all = None
            else:
                bank = rms(mx.stack([blocks[-1], h], axis=-2))                  # prev pass: state entering layer 12, final state
                wts = mx.softmax((bank @ self.msg_queries.reshape(-1, D).T) * D ** -0.5, axis=-2)   # [T, 2, 48]
                msgs_all = (mx.swapaxes(wts, -1, -2) @ bank).reshape(T, 12, 4, D)
                if record:
                    trace.append({"msg_w": wts.reshape(T, 2, 12, 4), "pass": p})
                h, blocks = h_pre, blocks_pre
            for l, i in enumerate(range(6, 18)):
                h, blocks = run(i, h, blocks, None if msgs_all is None else msgs_all[:, l])
        cur_pass = 0
        for i in range(18, 24):
            h, blocks = run(i, h, blocks)
        fin, fw = self.attnres(self.out_query, blocks + [h])
        y = hk("final_in", -1, rms(fin[:, 0]) * self.norm)
        if logits == "none":           # skip the 200k-wide unembedding; caller uses final_h (see logits_from_final)
            mx.eval(y)
            return {"logits": None, "trace": trace, "final_w": fw, "final_h": y}
        if logits == "last":
            y = y[-1:]
        lg = y @ self.unembed.astype(F32).T
        lg = 30.0 * mx.tanh(lg / 30.0)
        mx.eval(lg)
        return {"logits": lg[0] if logits == "last" else lg, "trace": trace, "final_w": fw, "final_h": y}


def logits_from_final(model, y):
    """Final normalized states [n, D] -> logits [n, 200058] (unembed + 30*tanh(x/30) soft cap)."""
    return 30.0 * mx.tanh((y @ model.unembed.astype(F32).T) / 30.0)


def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(CKPT / "tokenizer.json"))


class RunLock:
    """Advisory lock for memory-heavy runs (comms/locks/model-run.lock).  The lazy-expert mode
    (~5 GB private) does not need it; use it for hot_experts=True (~20 GB)."""

    def __init__(self, who="fable-3"):
        self.d = ROOT / "comms/locks/model-run.lock"
        self.who = who

    def __enter__(self):
        self.d.mkdir()
        (self.d / "owner").write_text(f"{self.who} pid={os.getpid()}\n")
        return self

    def __exit__(self, *a):
        (self.d / "owner").unlink(missing_ok=True)
        self.d.rmdir()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", nargs="?", default="The capital of France is")
    ap.add_argument("--act-quant", default=None, help="fouroversix_mae | static_6 | fouroversix_mse | static_4 | mega_static (default: none = float activations)")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--steps", type=int, default=1, help="greedy tokens to generate (recomputes full sequence each step)")
    ap.add_argument("--eos", action="store_true", help="put <|endoftext|> (id 199999) in front of the prompt (see findings/fable-3/04)")
    a = ap.parse_args()
    tok = tokenizer()
    ids = ([199999] if a.eos else []) + tok.encode(a.prompt, add_special_tokens=False).ids
    print("ids", ids)
    m = Inkling()
    for s in range(a.steps):
        t0 = time.time()
        out = m.forward(ids, num_passes=a.passes, act_quant=a.act_quant)
        p = np.array(mx.softmax(out["logits"]))
        top = np.argsort(-p)[:5]
        print(f"step {s} ({time.time() - t0:.2f}s):", [(int(t), tok.decode([int(t)]), round(float(p[t]), 4)) for t in top])
        ids = ids + [int(top[0])]
    print("text:", repr(tok.decode(ids)))
    print(f"peak MLX {mx.get_peak_memory() / 1e9:.2f} GB")
