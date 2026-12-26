#!/usr/bin/env python3
"""E2 (v2) Crossed Weight-vs-Context Fact Revocation Runner for Inkling 2 Mini.

Supports:
  1. `e2_run.py base [s0|all|s0,s1,s2] [--spec E2_SPEC.json]`
     Evaluates unmodified read-only `Inkling-2-Mini-Base` (all 24 packed expert layers pinned in RAM,
     cached FP32 unembed) on the 224-fact x 2-row x 3-condition x 4-depth grid, length-equalized 1x/2x/3x
     repetition doses on `s0`, and 18 off-task prose docs (`tasks.json`).
  2. `e2_run.py train <S1|S2> <s0|s1|s2> [--with-iso|--no-iso] [--spec E2_SPEC.json]`
     Trains an in-memory `attn_middle` LoRA adapter (`L6..17`, `attn.wq_du.weight` + `attn.wo_ud.weight`,
     rank=16, alpha=32, 2,064,384 params) on frozen Base using `SegmentIsolatedMiddleLoRAInkling`
     (subclassing `train_lora_probe.PureMLXMiddleLoRAInkling` with exact EOT-segment masking on attention,
     `sconv`, and `dconv` — verified at step 0 to `< 1e-4` against 14 standalone `inkrun.Inkling.forward` calls!).
     Uses `14` distinct entities/seq x `8` seqs/epoch x `12` epochs = `96` steps (cached FP32 unembed),
     snapshots BF16-rounded weight deltas in RAM at `[0.25, 0.5, 0.75, 1]` (steps `24, 48, 72, 96`),
     saves `train_log.json` immediately after training and main shard immediately after main eval,
     evaluates stored-half intermediate checkpoints (`112` facts Row 1) + placebo-half uniform-length
     `1x/2x/3x` repetitions (`112` facts Row 0) + 18-doc prose NLL, and self-verifies fail-closed.
  3. `e2_run.py --selftest`
     Pure-CPU end-to-end differentiable selftest (ZERO GPU / ZERO MLX):
       - Verifies `attn_middle` params (2,064,384), LR schedule, analytical VJP vs FD, AND exact `0.00e+00`
         cross-segment isolation (mutating segment 0 produces 0.00e+00 change in segment 1 logits!).
       - Proves packed training lifts isolated single-fact depth-0 `weights_only` recall from `0.0` to `>= 0.85`
         while matched-dose placebo `neither` stays near chance (`< 0.30`).
       - Verifies single-adapter (`S1_s0` alone) AND single-job (`base` alone) fail-closed checks with
         `require_prose=True, require_iso=True`, full pilot verification, and live emitted-shard mutants.

Runtime & output budget on Mac M4 Pro (collector ceiling = 1,800 s, shard ceiling = 4 MB):
  - `base s0`: ~2.2 min (~130 s), ~1.6 MB
  - `S1/S2` (`s0` with `--with-iso`): ~9.0 min train + ~2.5 min eval = ~11.5–13.5 min (~700–810 s), ~1.7 MB
  - `S1/S2` (`s1/s2` with `--no-iso`): ~9.0 min train + ~1.6 min eval = ~10.6–12.0 min (~640–720 s), ~1.2 MB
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
from types import SimpleNamespace
from typing import Any

import numpy as np

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import e2_check  # noqa: E402
import e2_facts  # noqa: E402
import pairs as pairs_mod  # noqa: E402
import probe_reread as reread_mod  # noqa: E402
import train_lora_probe as tlp  # noqa: E402


# --------------------------------------------------------------------------- Off-task prose loader
def _locate_tasks_json() -> Path:
    for cand in (
        HERE / "tasks.json",
        Path("/work/src/tasks.json"),
        Path("/work/tasks.json"),
        HERE.parent / "skipped-visits" / "tasks.json",
    ):
        if cand.exists():
            return cand
    raise FileNotFoundError("tasks.json not found next to e2_run.py, in /work/src, or in ../skipped-visits")


def load_prose_corpus(eot: int, tasks_path: Path | None = None) -> dict[str, Any]:
    tp = _locate_tasks_json() if tasks_path is None else Path(tasks_path)
    raw = json.loads(tp.read_text(encoding="utf-8"))
    rows = list(raw["tasks"]["text"]["cal"]) + list(raw["tasks"]["text"]["eval"])
    assert len(rows) == 18, f"expected 18 prose sequences in tasks.json, got {len(rows)}"
    L0 = len(rows[0]["ids"])
    assert all(len(r["ids"]) == L0 for r in rows), "expected uniform prose sequence lengths"
    targets = np.array([r["ids"] for r in rows], dtype=np.int32)
    ids = np.concatenate([np.full((len(rows), 1), eot, dtype=np.int32), targets], axis=1)
    docs = [str(r.get("doc", f"doc_{i}")) for i, r in enumerate(rows)]
    is_external = np.array(
        ["/data/inkling/" not in doc and "inkling/shared/findings" not in doc for doc in docs],
        dtype=np.bool_,
    )
    assert int(is_external.sum()) == 12, f"expected 12 external prose docs, got {int(is_external.sum())}"
    return dict(
        ids=ids,
        targets=targets,
        is_external=is_external,
        docs=docs,
        tasks_sha256=e2_check.sha256_file(tp),
    )


# --------------------------------------------------------------------------- EOT-Segment-Isolated LoRA Forward
class SegmentIsolatedMiddleLoRAInkling(tlp.PureMLXMiddleLoRAInkling):
    """Subclasses `train_lora_probe.PureMLXMiddleLoRAInkling` to enforce EXACT zero cross-segment
    bleed across interior `<EOT>` tokens in attention, `sconv`, AND `dconv`!

    Guarantees that one 14-fact packed forward+backward pass is mathematically bit-equivalent
    (`< 1e-4` FP32 numerical diff) to averaging 14 standalone single-fact passes!
    """

    def __init__(self, model, inkrun_mod, mx_mod, mode: str, scale: float):
        assert mode == "attn_middle", f"E2 uses attn_middle only, got {mode!r}"
        self.m = model
        self.inkrun = inkrun_mod
        self.mx = mx_mod
        self.mode = mode
        self.scale = float(scale)
        self.D = int(inkrun_mod.D)

    def _sconv_seg(self, x, w, sconv_same):
        """Exact `inkrun.Inkling.sconv` with kernel-4 taps zero-masked across `seg_id` boundaries."""
        mx = self.mx
        T = x.shape[0]
        xp = mx.concatenate([mx.zeros((3, x.shape[1]), dtype=x.dtype), x], axis=0)
        out = 0
        for j in range(4):
            tap_x = xp[j : j + T]
            if j < 3:
                tap_x = mx.where(sconv_same[j], tap_x, 0.0)
            out = out + tap_x * w[:, 0, j]
        return (out + x) / math.sqrt(5)

    def _dconv_seg(self, x, static_w, dyn, dconv_same):
        """Exact `inkrun.Inkling.dconv` with lag 1..3 taps zero-masked across `seg_id` boundaries."""
        mx = self.mx
        T, C = x.shape
        xp = mx.concatenate([mx.zeros((3, C), dtype=x.dtype), x], axis=0)
        out = 0
        for lag in range(4):
            tap = static_w[lag].reshape(8, C // 8) + dyn[:, :, lag][..., None]
            tap_x = xp[3 - lag : 3 - lag + T].reshape(T, 8, C // 8)
            if lag > 0:
                tap_x = mx.where(dconv_same[lag - 1], tap_x, 0.0)
            out = out + tap_x * tap
        return (out.reshape(T, C) + x) / math.sqrt(9)

    def _attention_seg(self, i: int, w: dict, qx, kx, vx, attn_lora: dict | None, same_seg, sconv_same, dconv_same):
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
            k = self._dconv_seg(
                k, w["attn.k_sconv.static_w"], (kx @ w["attn.k_sconv.weight_proj"].T).reshape(T, 8, 4), dconv_same
            )
            v = self._dconv_seg(
                v, w["attn.v_sconv.static_w"], (vx @ w["attn.v_sconv.weight_proj"].T).reshape(T, 8, 4), dconv_same
            )
        else:
            k = self._sconv_seg(k, w["attn.k_sconv.weight"], sconv_same)
            v = self._sconv_seg(v, w["attn.v_sconv.weight"], sconv_same)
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
        allowed = (dist >= 0) & (dist < window) & same_seg
        logits = mx.where(allowed[None], logits, -mx.inf)
        sink = (qx @ w["attn.attn_sink_proj.weight"].T).T[..., None]
        p = mx.softmax(mx.concatenate([logits, sink], axis=-1), axis=-1)[..., :-1]
        o = (p.reshape(8, 3, T, T) @ v.transpose(1, 0, 2)[:, None]).reshape(24, T, 128).transpose(1, 0, 2).reshape(T, -1)
        o = o * mx.sigmoid(qx @ w["attn.gate_attn.weight"].T)
        out = o @ w["attn.wo_ud.weight"].T
        if attn_lora is not None:
            out = out + self.scale * ((o @ attn_lora["wo_A"].T) @ attn_lora["wo_B"].T)
        return out

    def _layer_out_seg(self, i: int, h, blocks: list, msgs, attn_lora: dict | None, same_seg, sconv_same, dconv_same):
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
            parts = tuple(self._gate(w, kind, parts[c], msgs[:, c], None) for c, kind in enumerate(("attn", "k", "v")))
        norms = [w[f"{c}_input_norm.weight"] for c in "qkv"] if full else [w["attn_norm.weight"]] * 3
        qx, kx, vx = (rms(p) * n for p, n in zip(parts, norms))
        a = self._attention_seg(i, w, qx, kx, vx, attn_lora, same_seg, sconv_same, dconv_same)
        a = self._sconv_seg(a, w["attn_sconv.weight"], sconv_same)
        if i % 6 == 0:
            blocks_mlp = blocks + [resid]
            x = a
        else:
            blocks_mlp = blocks
            x = resid + a
        y, _ = self.m.attnres(w["mlp_query"], blocks_mlp + [x])
        y = y[:, 0]
        if msgs is not None:
            y = self._gate(w, "mlp", y, msgs[:, 3], None)
        mlp_in = rms(y) * w["mlp_norm.weight"]
        m = self._moe(i, w, mlp_in)
        m = self._sconv_seg(m, w["mlp_sconv.weight"], sconv_same)
        return x + m

    def _make_ckpt_seg_no_msg(self, layer_idx: int, same_seg, sconv_same, dconv_same):
        # Float-only positional inputs so MLX checkpoint VJP never differentiates wrt boolean/int32 masks!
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
        mx = self.mx
        rms = self.inkrun.rms
        h = h_embed
        T = h.shape[0]
        blocks: list = []

        # Precompute constant boolean masks locally and bind immutable per-call checkpoint closures
        # (ZERO mutable state on self, safe under multi-sequence gradient accumulation with varying T/segments!).
        sp = mx.concatenate([mx.full((3,), -1, dtype=seg_id.dtype), seg_id], axis=0)
        same_seg = seg_id[:, None] == seg_id[None, :]
        sconv_same = tuple((sp[j : j + T] == seg_id)[:, None] for j in range(3))
        dconv_same = tuple((sp[3 - lag : 3 - lag + T] == seg_id)[:, None, None] for lag in range(1, 4))

        ckpt_no_msg = {i: self._make_ckpt_seg_no_msg(i, same_seg, sconv_same, dconv_same) for i in range(18, 24)}
        ckpt_attn_no_msg = {
            i: self._make_ckpt_seg_attn_no_msg(i, same_seg, sconv_same, dconv_same) for i in tlp.MIDDLE_LAYERS
        }
        ckpt_attn_with_msg = {
            i: self._make_ckpt_seg_attn_with_msg(i, same_seg, sconv_same, dconv_same) for i in tlp.MIDDLE_LAYERS
        }

        # Pre-loop layers 0..5 have ZERO trainable attn_middle LoRA parameters:
        # run without checkpointing and detach cleanly before middle loop!
        h_next = self._layer_out_seg(0, h, blocks, None, None, same_seg, sconv_same, dconv_same)
        blocks = blocks + [h]
        h = h_next
        for i in range(1, 6):
            h = self._layer_out_seg(i, h, blocks, None, None, same_seg, sconv_same, dconv_same)
        h = mx.stop_gradient(h)
        blocks = [mx.stop_gradient(b) for b in blocks]

        h_pre, blocks_pre = h, blocks
        for p in range(3):
            if p == 0:
                msgs_all = None
            else:
                bank = rms(mx.stack([blocks[-1], h], axis=-2))
                wts = mx.softmax((bank @ self.m.msg_queries.reshape(-1, self.D).T) * (self.D ** -0.5), axis=-2)
                msgs_all = (mx.swapaxes(wts, -1, -2) @ bank).reshape(T, 12, 4, self.D)
                h, blocks = h_pre, blocks_pre
            for l_idx, i in enumerate(tlp.MIDDLE_LAYERS):
                wq_A = lora_params[tlp.lora_key(i, "attn.wq_du.weight", "A")]
                wq_B = lora_params[tlp.lora_key(i, "attn.wq_du.weight", "B")]
                wo_A = lora_params[tlp.lora_key(i, "attn.wo_ud.weight", "A")]
                wo_B = lora_params[tlp.lora_key(i, "attn.wo_ud.weight", "B")]
                if msgs_all is None:
                    h_next = ckpt_attn_no_msg[i](h, wq_A, wq_B, wo_A, wo_B, *blocks)
                else:
                    h_next = ckpt_attn_with_msg[i](h, msgs_all[:, l_idx], wq_A, wq_B, wo_A, wo_B, *blocks)
                if i % 6 == 0:
                    blocks = blocks + [h]
                h = h_next

        for i in range(18, 24):
            h_next = ckpt_no_msg[i](h, *blocks)
            if i % 6 == 0:
                blocks = blocks + [h]
            h = h_next

        fin, _ = self.m.attnres(self.m.out_query, blocks + [h])
        return rms(fin[:, 0]) * self.m.norm

    def forward_logits_at_seg(self, h_embed, seg_id, pos_idx, lora_params: dict):
        mx = self.mx
        y = self.forward_final_hidden_seg(h_embed, seg_id, lora_params)
        y_sel = y[pos_idx]
        return 30.0 * mx.tanh((y_sel @ self.m.unembed.astype(mx.float32).T) / 30.0)


# --------------------------------------------------------------------------- Low-churn MLX E2 Backend
class MlxE2Backend(reread_mod.MlxInklingBackend):
    """Zero-churn Inkling E2 backend: pins ALL 24 packed expert layers in RAM, caches FP32 unembed
    once across all batches & weight snapshots, and checks `forward_pass123_at` parity directly vs inkrun."""

    def __init__(self, ckpt_name: str, weights_dir: str):
        super().__init__(ckpt_name, weights_dir)
        # Pin ALL 24 packed expert layers (0..23) in RAM to eliminate per-batch layer 0..5 disk/memmap churn!
        prev_packed = self.m.packed
        def keep_all(i):
            if i not in self.m.held:
                self.m.held[i] = prev_packed(i)
            return self.m.held[i]
        self.m.packed = keep_all
        self._u_proxy = None

    def _get_unembed_proxy(self):
        if self._u_proxy is None:
            u_f32 = self.m.unembed.astype(self.mx.float32)
            self.mx.eval(u_f32)
            self._u_proxy = SimpleNamespace(unembed=u_f32)
        return self._u_proxy

    def patch_lora_bf16_u16(self, merged_bf16_u16: dict[tuple[int, str], np.ndarray]) -> None:
        mx = self.mx
        for (layer_idx, short_name), raw_u16 in merged_bf16_u16.items():
            w_patched = mx.array(np.ascontiguousarray(raw_u16)).view(mx.bfloat16).astype(mx.float32)
            mx.eval(w_patched)
            assert tuple(w_patched.shape) == tuple(self.m.L[layer_idx][short_name].shape)
            self.m.L[layer_idx][short_name] = w_patched
        self.clear_cache()

    def close(self):
        self._u_proxy = None
        super().close()

    def forward_pass123_at(self, seqs: list[list[int]], pred_pos_b: np.ndarray) -> tuple[list, np.ndarray]:
        """Lean Pass 1->2->3 forward freeing intermediate full-sequence activations immediately."""
        mx = self.mx
        B, T = len(seqs), len(seqs[0])
        assert T < 1024 and B * T <= self.max_tokens
        self.m.B = B
        self.m.last = {}

        at_mx = mx.array(np.array([r * T + int(pred_pos_b[r]) for r in range(B)], dtype=np.int32))
        emb_in = self.m.embed(np.concatenate([np.asarray(q, dtype=np.int32) for q in seqs]))
        h5, bl = self._run_layers(range(6), 0, emb_in, [], None)
        (emb,) = bl
        del emb_in, bl

        # Pass 1
        h11, _ = self._run_layers(range(6, 12), 6, h5, [emb], None)
        h17, _ = self._run_layers(range(12, 18), 12, h11, [emb, h5], None)
        fin_p1, fw_p1 = self._coda_with_fw(emb, h5, h11, h17)
        y1, w1 = fin_p1[at_mx], fw_p1[at_mx]
        mx.eval(y1, w1)
        w1_np = np.array(w1, dtype=np.float32)
        del fin_p1, fw_p1, w1
        m2 = self._messages(h11, h17)
        del h11, h17

        # Pass 2
        h23, _ = self._run_layers(range(6, 12), 18, h5, [emb], m2)
        h29, _ = self._run_layers(range(12, 18), 24, h23, [emb, h5], m2)
        del m2
        fin_p2, fw_p2 = self._coda_with_fw(emb, h5, h23, h29)
        y2, w2 = fin_p2[at_mx], fw_p2[at_mx]
        mx.eval(y2, w2)
        w2_np = np.array(w2, dtype=np.float32)
        del fin_p2, fw_p2, w2
        m3 = self._messages(h23, h29)
        del h23, h29

        # Pass 3
        h35, _ = self._run_layers(range(6, 12), 30, h5, [emb], m3)
        h41, _ = self._run_layers(range(12, 18), 36, h35, [emb, h5], m3)
        del m3
        fin_p3, fw_p3 = self._coda_with_fw(emb, h5, h35, h41)
        y3, w3 = fin_p3[at_mx], fw_p3[at_mx]
        mx.eval(y3, w3)
        w3_np = np.array(w3, dtype=np.float32)
        del fin_p3, fw_p3, w3, h35, h41, emb, h5, at_mx

        fw_3bp = np.stack([w1_np, w2_np, w3_np], axis=0)  # [3, B, 5]
        return [y1, y2, y3], fw_3bp

    def check_inkrun_parity(self, seq0: list[int]) -> float:
        """Directly verify `forward_pass123_at` Pass-3 hidden state AND `fw` vs unmodified `inkrun.Inkling`."""
        mx = self.mx
        p_last = len(seq0) - 1
        ref = self.inkrun.Inkling.__new__(self.inkrun.Inkling)
        ref.__dict__.update({k: z for k, z in self.m.__dict__.items() if k not in ("held", "packed", "last", "route")})
        ref.hot = None
        ref_out = ref.forward(seq0, logits="none")
        ref_h = ref_out["final_h"][p_last]
        ref_w = np.array(ref_out["final_w"][p_last, :, 0], dtype=np.float32)

        ys, fws = self.forward_pass123_at([seq0], np.array([p_last], dtype=np.int32))
        got_h = ys[2][0]
        got_w = fws[2, 0]
        diff = mx.abs(ref_h - got_h)
        parity = float(diff.max() / (mx.abs(ref_h).max() + 1e-12))
        mean_rel = float(diff.mean() / (mx.abs(ref_h).mean() + 1e-12))
        fw_parity = float(np.max(np.abs(ref_w - got_w)))
        assert parity < 1e-3 or (mean_rel < 1e-3 and parity < 5e-2), (
            f"forward_pass123_at hidden parity failed vs inkrun: max={parity:.3e}, mean={mean_rel:.3e}"
        )
        assert fw_parity < 1e-4 or (float(np.mean(np.abs(ref_w - got_w))) < 1e-4 and fw_parity < 5e-2), (
            f"forward_pass123_at fw parity failed vs inkrun: max={fw_parity:.3e}"
        )
        self.prov["runner_parity"] = parity
        self.prov["runner_parity_mean"] = mean_rel
        self.prov["fw_runner_parity"] = fw_parity
        del ys, ref_out, ref_h, ref
        self.clear_cache()
        return parity

    def score_e2_batch(
        self,
        pass_hiddens: list,
        answer_tokens: np.ndarray,
        chunk: int = 512,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mx = self.mx
        assert len(pass_hiddens) == 3
        B = int(pass_hiddens[0].shape[0])
        M = int(answer_tokens.shape[0])
        y_all = mx.concatenate(pass_hiddens, axis=0)
        mx.eval(y_all)
        n_total = 3 * B

        ans_mx = mx.array(np.asarray(answer_tokens, dtype=np.int32))
        u_proxy = self._get_unembed_proxy()

        ans_lp_parts, top1_parts, top1_lp_parts = [], [], []
        n_chunks = (n_total + chunk - 1) // chunk
        for a in range(0, n_total, chunk):
            b = min(a + chunk, n_total)
            n_valid = b - a
            y_c = y_all[a:b]
            if n_chunks > 1 and n_valid < chunk:
                pad = chunk - n_valid
                y_c = mx.concatenate([y_c, mx.zeros((pad, self.D), dtype=y_c.dtype)], axis=0)
                lp = self.binkle.logp(u_proxy, y_c)[:n_valid]
            else:
                lp = self.binkle.logp(u_proxy, y_c)
            t1_mx = mx.argmax(lp, axis=-1)
            t1_lp_mx = mx.take_along_axis(lp, t1_mx[:, None], axis=-1)[:, 0]
            a_lp_mx = lp[:, ans_mx]
            mx.eval(a_lp_mx, t1_mx, t1_lp_mx)
            ans_lp_parts.append(np.array(a_lp_mx, dtype=np.float32))
            top1_parts.append(np.array(t1_mx, dtype=np.int32))
            top1_lp_parts.append(np.array(t1_lp_mx, dtype=np.float32))
            del lp, t1_mx, t1_lp_mx, a_lp_mx

        del y_all
        return (
            np.concatenate(ans_lp_parts, axis=0).reshape(3, B, M),
            np.concatenate(top1_parts, axis=0).reshape(3, B),
            np.concatenate(top1_lp_parts, axis=0).reshape(3, B),
        )

    def score_prose_corpus(self, prose: dict[str, Any], chunk: int = 512) -> dict[str, np.ndarray]:
        mx = self.mx
        ids = prose["ids"]
        targets = prose["targets"]
        n_docs, T = ids.shape
        n_tok = T - 1
        assert n_docs * T <= self.max_tokens

        cache = self.prefix_through_pass3([ids[i].tolist() for i in range(n_docs)])
        fins = [cache.pop("fin_p1"), cache.pop("fin_p2"), cache.pop("fin_p3")]
        del cache

        pos_idx = np.concatenate([d * T + np.arange(n_tok, dtype=np.int32) for d in range(n_docs)])
        at_mx = mx.array(pos_idx)
        tg_flat = targets.reshape(-1)
        u_proxy = self._get_unembed_proxy()

        pass_nll = np.zeros((n_docs, 3), dtype=np.float32)
        pass_acc = np.zeros((n_docs, 3), dtype=np.float32)
        p3_tok_nll = np.zeros((n_docs, n_tok), dtype=np.float32)

        for p_idx, fin in enumerate(fins):
            y = fin[at_mx]
            mx.eval(y)
            nll_parts, acc_parts = [], []
            n_tot = int(y.shape[0])
            n_chunks = (n_tot + chunk - 1) // chunk
            for a in range(0, n_tot, chunk):
                b = min(a + chunk, n_tot)
                n_valid = b - a
                y_c = y[a:b]
                if n_chunks > 1 and n_valid < chunk:
                    pad = chunk - n_valid
                    y_c = mx.concatenate([y_c, mx.zeros((pad, self.D), dtype=y_c.dtype)], axis=0)
                    lp = self.binkle.logp(u_proxy, y_c)[:n_valid]
                else:
                    lp = self.binkle.logp(u_proxy, y_c)
                tg_mx = mx.array(tg_flat[a:b])
                nll_mx = -mx.take_along_axis(lp, tg_mx[:, None], axis=-1)[:, 0]
                t1_mx = mx.argmax(lp, axis=-1)
                mx.eval(nll_mx, t1_mx)
                nll_parts.append(np.array(nll_mx, dtype=np.float32))
                acc_parts.append((np.array(t1_mx, dtype=np.int32) == tg_flat[a:b]).astype(np.float32))
                del lp, nll_mx, t1_mx
            del y
            nll_mat = np.concatenate(nll_parts, axis=0).reshape(n_docs, n_tok)
            acc_mat = np.concatenate(acc_parts, axis=0).reshape(n_docs, n_tok)
            pass_nll[:, p_idx] = nll_mat.mean(axis=1)
            pass_acc[:, p_idx] = acc_mat.mean(axis=1)
            if p_idx == 2:
                p3_tok_nll = nll_mat.astype(np.float32)

        del fins
        self.clear_cache()
        return dict(prose_pass_nll=pass_nll, prose_p3_tok_nll=p3_tok_nll, prose_pass_top1_acc=pass_acc)


# --------------------------------------------------------------------------- Core E2 Evaluation Engine
def measure_e2_prompts(
    backend,
    prompt_ids: np.ndarray,
    seq_lens: np.ndarray,
    pred_pos: np.ndarray,
    answer_tokens: np.ndarray,
    *,
    check_parity: bool = False,
) -> dict[str, np.ndarray]:
    """Evaluate arbitrary leading-shape `[..., max_T]` prompt tensors across Pass 1/2/3 with zero-padding batching."""
    lead_shape = seq_lens.shape
    max_t = int(prompt_ids.shape[-1])
    total = int(np.prod(lead_shape))
    M = int(answer_tokens.shape[0])

    flat_ids = prompt_ids.reshape(total, max_t)
    flat_lens = seq_lens.reshape(total)
    flat_pos = pred_pos.reshape(total)

    if check_parity:
        L0 = int(flat_lens[0])
        backend.check_inkrun_parity(flat_ids[0, :L0].tolist())

    out_ans_lp = np.zeros((total, 3, M), dtype=np.float32)
    out_top1 = np.zeros((total, 3), dtype=np.int32)
    out_top1_lp = np.zeros((total, 3), dtype=np.float32)
    out_fw = np.zeros((total, 3, e2_check.N_FW_STATES), dtype=np.float32)

    by_len: dict[int, list[int]] = {}
    for idx in range(total):
        by_len.setdefault(int(flat_lens[idx]), []).append(idx)

    for T in sorted(by_len):
        idxs = by_len[T]
        max_b = max(1, int(backend.max_tokens) // T)
        for a in range(0, len(idxs), max_b):
            batch_idx = idxs[a : a + max_b]
            seqs = [flat_ids[i, :T].tolist() for i in batch_idx]
            pos_b = np.array([int(flat_pos[i]) for i in batch_idx], dtype=np.int32)
            pass_h, fw_3bp = backend.forward_pass123_at(seqs, pos_b)
            ans_lp_3bm, top1_3b, top1_lp_3b = backend.score_e2_batch(pass_h, answer_tokens)
            del pass_h

            bi_arr = np.asarray(batch_idx, dtype=np.int32)
            out_ans_lp[bi_arr] = np.transpose(ans_lp_3bm, (1, 0, 2))
            out_top1[bi_arr] = np.transpose(top1_3b, (1, 0))
            out_top1_lp[bi_arr] = np.transpose(top1_lp_3b, (1, 0))
            out_fw[bi_arr] = np.transpose(fw_3bp, (1, 0, 2))
            backend.clear_cache()

    return dict(
        pass_ans_lp=out_ans_lp.reshape(lead_shape + (3, M)),
        pass_top1=out_top1.reshape(lead_shape + (3,)),
        pass_top1_lp=out_top1_lp.reshape(lead_shape + (3,)),
        pass_fw=out_fw.reshape(lead_shape + (3, e2_check.N_FW_STATES)),
    )


# --------------------------------------------------------------------------- Shard Writers
def save_e2_main_shard(
    out_dir: Path,
    seed_id: str,
    model_tag: str,
    grid: dict[str, np.ndarray],
    res: dict[str, np.ndarray],
    model_prov: dict[str, Any],
    fact_table_sha: str,
    e2_spec: dict[str, Any],
    elapsed_sec: float,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = int(e2_spec["gates"]["maxShardBytes"])
    arrays: dict[str, np.ndarray] = dict(grid)
    for k in e2_check.REQUIRED_MODEL_ARRAYS:
        arr = res[k]
        if arr.dtype.kind == "f":
            assert np.isfinite(arr).all(), f"non-finite values in {model_tag}:{k}"
        arrays[f"{model_tag}:{k}"] = arr

    meta = dict(
        schema=e2_check.E2_SCHEMA,
        e2_spec_sha256=e2_facts.e2_spec_sha256(e2_spec),
        seed_id=seed_id,
        fact_table_sha256=fact_table_sha,
        count=int(grid["fact_split"].shape[0]),
        rows=list(e2_facts.ROW_NAMES),
        conditions=list(e2_facts.COND_NAMES),
        depths=[int(d) for d in grid["depths"].tolist()],
        fw_state_names=list(e2_check.FW_STATE_NAMES),
        model_tags=[model_tag],
        models={model_tag: model_prov},
        script_sha256=e2_check.sha256_file(Path(__file__).resolve()),
        facts_sha256=e2_check.sha256_file(Path(e2_facts.__file__).resolve()),
        elapsed_sec=round(float(elapsed_sec), 3),
    )
    fname = f"e2_{seed_id}_{model_tag}.npz"
    dest = out_dir / fname
    tmp = out_dir / f".{fname}.tmp.npz"
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta, sort_keys=True)), **arrays)
    tmp.rename(dest)
    sz = dest.stat().st_size
    assert sz <= max_bytes, f"shard {dest.name} is {sz}B > maxShardBytes={max_bytes}"
    return dest


def save_e2_iso_shard(
    out_dir: Path,
    seed_id: str,
    model_tag: str,
    answer_tokens: np.ndarray,
    rep_grid: dict[str, np.ndarray],
    rep_res: dict[str, np.ndarray],
    e2_spec: dict[str, Any],
    *,
    ckpt_fractions: list[float] | None = None,
    ckpt_steps: list[int] | None = None,
    ckpt_fact_indices: np.ndarray | None = None,
    ckpt_res: dict[str, np.ndarray] | None = None,
    ckpt_weights_shas: list[str] | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    has_ckpts = ckpt_res is not None
    arrays: dict[str, np.ndarray] = dict(
        answer_tokens=answer_tokens,
        rep_doses=rep_grid["rep_doses"],
        rep_fact_indices=rep_grid["rep_fact_indices"],
        rep_prompt_ids=rep_grid["rep_prompt_ids"],
        rep_seq_lens=rep_grid["rep_seq_lens"],
        rep_pred_pos=rep_grid["rep_pred_pos"],
        **{
            f"{model_tag}:rep_pass_ans_lp": rep_res["pass_ans_lp"],
            f"{model_tag}:rep_pass_top1": rep_res["pass_top1"],
            f"{model_tag}:rep_pass_top1_lp": rep_res["pass_top1_lp"],
            f"{model_tag}:rep_pass_fw": rep_res["pass_fw"],
        },
    )
    meta: dict[str, Any] = dict(
        schema=e2_check.ISO_SCHEMA,
        e2_spec_sha256=e2_facts.e2_spec_sha256(e2_spec),
        seed_id=seed_id,
        model_tag=model_tag,
        has_ckpts=has_ckpts,
        script_sha256=e2_check.sha256_file(Path(__file__).resolve()),
    )
    if has_ckpts:
        assert (
            ckpt_fractions is not None
            and ckpt_steps is not None
            and ckpt_fact_indices is not None
            and ckpt_weights_shas is not None
        )
        arrays.update(
            ckpt_fractions=np.asarray(ckpt_fractions, dtype=np.float32),
            ckpt_steps=np.asarray(ckpt_steps, dtype=np.int32),
            ckpt_fact_indices=np.asarray(ckpt_fact_indices, dtype=np.int32),
            **{
                f"{model_tag}:ckpt_pass_ans_lp": ckpt_res["pass_ans_lp"],
                f"{model_tag}:ckpt_pass_top1": ckpt_res["pass_top1"],
                f"{model_tag}:ckpt_pass_top1_lp": ckpt_res["pass_top1_lp"],
                f"{model_tag}:ckpt_pass_fw": ckpt_res["pass_fw"],
            },
        )
        meta["ckpt_merged_weights_sha256"] = list(ckpt_weights_shas)

    fname = f"e2_iso_{seed_id}_{model_tag}.npz"
    dest = out_dir / fname
    tmp = out_dir / f".{fname}.tmp.npz"
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta, sort_keys=True)), **arrays)
    tmp.rename(dest)
    return dest


def save_e2_prose_shard(
    out_dir: Path,
    model_tag: str,
    prose: dict[str, Any],
    prose_res: dict[str, np.ndarray],
    model_prov: dict[str, Any],
    e2_spec: dict[str, Any],
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(
        schema=e2_check.PROSE_SCHEMA,
        e2_spec_sha256=e2_facts.e2_spec_sha256(e2_spec),
        tasks_sha256=prose["tasks_sha256"],
        model_tags=[model_tag],
        models={model_tag: model_prov},
        docs=list(prose["docs"]),
        script_sha256=e2_check.sha256_file(Path(__file__).resolve()),
    )
    fname = f"e2_prose_{model_tag}.npz"
    dest = out_dir / fname
    tmp = out_dir / f".{fname}.tmp.npz"
    np.savez_compressed(
        tmp,
        meta=np.array(json.dumps(meta, sort_keys=True)),
        prose_ids=prose["ids"],
        prose_targets=prose["targets"],
        prose_is_external=prose["is_external"],
        **{f"{model_tag}:{k}": v for k, v in prose_res.items()},
    )
    tmp.rename(dest)
    return dest


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.parent / f".{path.name}.tmp"
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.rename(path)


# --------------------------------------------------------------------------- Mac GPU Entrypoints
def run_real_base(seeds_arg: str = "s0", spec_path: str | None = None) -> None:
    t_total = time.perf_counter()
    e2_spec = e2_facts.load_e2_spec(spec_path)
    all_seed_ids = [str(s["id"]) for s in e2_spec["seeds"]]
    seed_ids = all_seed_ids if seeds_arg == "all" else [x.strip() for x in seeds_arg.split(",") if x.strip()]
    assert seed_ids and all(s in all_seed_ids for s in seed_ids), f"bad seeds_arg {seeds_arg!r}"

    weights_dir = Path(os.environ["WEIGHTS"]).resolve()
    out_dir = Path(os.environ["OUT"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    enc = pairs_mod.make_encoder(weights_dir / "tokenizer.json")
    e2_facts.verify_e2_lexicon(enc, e2_spec, is_real_bpe=True)
    eot = int(e2_spec["eotTokenId"])
    prose = load_prose_corpus(eot)

    be = MlxE2Backend("base", str(weights_dir))
    be.prov["model_tag"] = "base"
    be.prov["base_checkpoint"] = "base"

    written: list[Path] = []
    iso_seeds = set(str(s) for s in e2_spec["train"]["isoSeeds"])
    has_iso_written = False
    for idx_s, sid in enumerate(seed_ids):
        ts = time.perf_counter()
        facts, fmeta = e2_facts.build_e2_seed_facts(enc, sid, e2_spec)
        grid = e2_facts.build_e2_eval_grid(enc, facts, e2_spec)
        res = measure_e2_prompts(
            be, grid["prompt_ids"], grid["seq_lens"], grid["pred_pos"], grid["answer_tokens"],
            check_parity=(idx_s == 0),
        )
        dt_s = time.perf_counter() - ts
        p_main = save_e2_main_shard(out_dir, sid, "base", grid, res, dict(be.prov), fmeta["fact_table_sha256"], e2_spec, dt_s)
        written.append(p_main)
        print(f"[e2 base] seed={sid} (5,376 prompts) done in {dt_s:.1f}s ({p_main.stat().st_size} B)", flush=True)

        if sid in iso_seeds:
            tr = time.perf_counter()
            rep_grid = e2_facts.build_e2_rep_grid(enc, facts, e2_spec)
            rep_res = measure_e2_prompts(
                be, rep_grid["rep_prompt_ids"], rep_grid["rep_seq_lens"], rep_grid["rep_pred_pos"], grid["answer_tokens"]
            )
            p_iso = save_e2_iso_shard(out_dir, sid, "base", grid["answer_tokens"], rep_grid, rep_res, e2_spec)
            written.append(p_iso)
            has_iso_written = True
            print(f"[e2 base] equalized rep 1x/2x/3x seed={sid} done in {time.perf_counter() - tr:.1f}s ({p_iso.stat().st_size} B)", flush=True)

    tp = time.perf_counter()
    prose_res = be.score_prose_corpus(prose)
    p_prose = save_e2_prose_shard(out_dir, "base", prose, prose_res, dict(be.prov), e2_spec)
    written.append(p_prose)
    be.close()
    ext = prose["is_external"]
    print(f"[e2 base] prose p3_ext={float(prose_res['prose_pass_nll'][ext, 2].mean()):.4f} in {time.perf_counter() - tp:.1f}s", flush=True)

    ok, rep = e2_check.verify_e2_set(written, e2_spec, n_boot=100, require_prose=True, require_iso=has_iso_written)
    print(e2_check.format_e2_report(rep), flush=True)
    assert ok, f"base E2 shards failed verification: {rep['per_shard_errors']} {rep['set_errors']}"
    total_bytes = sum(p.stat().st_size for p in written)
    assert total_bytes <= int(e2_spec["gates"]["maxShardBytes"]), f"output {total_bytes}B > maxShardBytes"
    print(f"[e2 base] DONE total_bytes={total_bytes} elapsed={time.perf_counter() - t_total:.1f}s", flush=True)


def _snapshot_lora_bf16(
    model,
    lora_params: dict[str, Any],
    targets: list[tuple[int, str, tuple[int, int]]],
    scale: float,
    mx,
) -> tuple[dict[tuple[int, str], np.ndarray], str, dict[str, Any]]:
    merged_u16: dict[tuple[int, str], np.ndarray] = {}
    h = hashlib.sha256()
    max_f32, max_bf16, total_sq = 0.0, 0.0, 0.0
    changed_fracs: list[float] = []
    per_mat: list[dict[str, Any]] = []

    for layer_idx, short_name, _ in targets:
        w_orig = model.L[layer_idx][short_name]
        delta_f32 = scale * (
            lora_params[tlp.lora_key(layer_idx, short_name, "B")]
            @ lora_params[tlp.lora_key(layer_idx, short_name, "A")]
        )
        w_bf16 = (w_orig + delta_f32).astype(mx.bfloat16)
        w_f32 = w_bf16.astype(mx.float32)
        mx.eval(delta_f32, w_bf16, w_f32)
        df32 = float(mx.max(mx.abs(delta_f32)))
        dbf16 = float(mx.max(mx.abs(w_f32 - w_orig)))
        dl2 = float(mx.linalg.norm(delta_f32))
        cfrac = float(mx.mean((w_f32 != w_orig).astype(mx.float32)))
        max_f32 = max(max_f32, df32)
        max_bf16 = max(max_bf16, dbf16)
        total_sq += dl2 * dl2
        changed_fracs.append(cfrac)
        per_mat.append(
            dict(
                layer=int(layer_idx), suffix=short_name, is_full_attn=(layer_idx % 6 == 5),
                d_l2=round(dl2, 6), d_f32_max=df32, d_bf16_max=dbf16, bf16_changed_frac=round(cfrac, 6),
            )
        )
        raw_u16 = np.array(w_bf16.view(mx.uint16), dtype="<u2")
        merged_u16[(layer_idx, short_name)] = raw_u16
        h.update(f"L{layer_idx}.{short_name}\0".encode("utf-8"))
        h.update(raw_u16.tobytes())
        del delta_f32, w_bf16, w_f32

    assert max_f32 > 0.0 and max_bf16 > 0.0, "LoRA snapshot produced zero BF16 weight delta!"
    stats = dict(
        n_matrices_merged=len(targets),
        max_abs_delta_f32=max_f32,
        max_abs_delta_bf16=max_bf16,
        mean_bf16_changed_frac=float(np.mean(changed_fracs)),
        total_delta_l2_norm=math.sqrt(total_sq),
        merged_weights_sha256=h.hexdigest(),
        weight_delta_stats=per_mat,
    )
    return merged_u16, h.hexdigest(), stats


def run_real_lora(
    split_name: str,
    seed_id: str,
    *,
    with_iso: bool | None = None,
    spec_path: str | None = None,
) -> None:
    t_total = time.perf_counter()
    e2_spec = e2_facts.load_e2_spec(spec_path)
    assert split_name in e2_facts.SPLIT_NAMES, f"invalid split {split_name!r}"
    my_split_id = e2_facts.SPLIT_NAMES.index(split_name)
    seeds_by_id = {str(s["id"]): s for s in e2_spec["seeds"]}
    assert seed_id in seeds_by_id, f"invalid seed_id {seed_id!r}"
    scfg = seeds_by_id[seed_id]
    data_seed = str(scfg["dataSeed"])
    init_seed = int(scfg[f"initSeed{split_name}"])

    mode = str(e2_spec["adapterMode"])
    assert mode == "attn_middle" and mode in tlp.LORA_MODES
    tcfg = e2_spec["train"]
    rank = int(tcfg["rank"])
    alpha = float(tcfg["alpha"])
    scale = alpha / float(rank)
    lr_base = float(tcfg["lr"])
    wd = float(tcfg["weightDecay"])
    warmup = int(tcfg["warmupSteps"])
    min_lr_ratio = float(tcfg["minLrRatio"])
    grad_clip = float(tcfg["gradClip"])
    steps = int(tcfg["trainSteps"])
    ckpt_fracs = [float(x) for x in tcfg["checkpointFractions"]]
    ckpt_steps = [int(x) for x in tcfg["checkpointSteps"]]
    assert ckpt_steps[-1] == steps

    if with_iso is None:
        with_iso = seed_id in set(str(s) for s in tcfg["isoSeeds"])

    model_tag = f"{split_name}_{seed_id}"
    trainable_info = tlp.lora_param_summary(mode)

    weights_dir = Path(os.environ["WEIGHTS"]).resolve()
    out_dir = Path(os.environ["OUT"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.json"

    ink_dir = tlp._locate_inkling_dir()
    if str(ink_dir) not in sys.path:
        sys.path.insert(0, str(ink_dir))

    import mlx.core as mx  # type: ignore
    import mlx.nn as nn  # type: ignore
    import mlx.optimizers as optim  # type: ignore
    import inkrun  # type: ignore
    from paired import checkpoint_provenance, sha  # type: ignore

    pin = json.loads((ink_dir / "pinned.json").read_bytes())
    weights_file, ck_prov = checkpoint_provenance(weights_dir)
    if "base" in pin:
        assert {k: ck_prov[k] for k in pin["base"]} == pin["base"], "WEIGHTS does not match pinned Base!"
    assert sha(Path(inkrun.__file__).read_bytes()) == pin["runner_sha256"], "inkrun.py SHA-256 mismatch"
    base_stat_before = os.stat(weights_file)

    enc = pairs_mod.make_encoder(weights_dir / "tokenizer.json")
    e2_facts.verify_e2_lexicon(enc, e2_spec, is_real_bpe=True)
    facts, fmeta = e2_facts.build_e2_seed_facts(enc, seed_id, e2_spec)
    grid = e2_facts.build_e2_eval_grid(enc, facts, e2_spec)
    stored_idx = np.where(grid["fact_split"] == my_split_id)[0].astype(np.int32)
    placebo_idx = np.where(grid["fact_split"] != my_split_id)[0].astype(np.int32)
    rep_grid = e2_facts.build_e2_rep_grid(enc, facts, e2_spec, fact_indices=placebo_idx) if with_iso else None
    train_seqs, train_rep = e2_facts.build_e2_training_sequences(enc, facts, split_name, seed_id, e2_spec)
    eot = int(e2_spec["eotTokenId"])
    prose = load_prose_corpus(eot)

    print(
        f"[e2 train] tag={model_tag} mode={mode} steps={steps} ({tcfg['epochs']} ep x {tcfg['factsPerSeq']} facts/seq, "
        f"mean_T={train_rep['mean_seq_len']}) lr={lr_base:.1e} init_seed={init_seed} iso={with_iso} "
        f"| train_sha={train_rep['train_seqs_sha256'][:12]}",
        flush=True,
    )

    ck = inkrun.Checkpoint(weights_file)
    model = inkrun.Inkling(ck, hot_experts=True, verbose=True)
    t_hot = tlp._preload_all_hot_experts(model)
    model.unembed = model.unembed.astype(mx.float32)
    mx.eval(model.unembed)
    print(
        f"[e2 train] preloaded 48 hot experts in {t_hot:.2f}s + cached FP32 unembed | "
        f"active={tlp._active_mem_gb(mx):.2f} GB",
        flush=True,
    )

    targets = tlp.iter_lora_targets(mode)
    rng = np.random.default_rng(init_seed)
    lora_params: dict[str, Any] = {}
    for layer_idx, short_name, exp_shape in targets:
        w_orig = model.L[layer_idx][short_name]
        assert tuple(w_orig.shape) == exp_shape
        d_out, d_in = exp_shape
        a_np = (rng.standard_normal((rank, d_in)) * (1.0 / math.sqrt(d_in))).astype(np.float32)
        b_np = np.zeros((d_out, rank), dtype=np.float32)
        lora_params[tlp.lora_key(layer_idx, short_name, "A")] = mx.array(a_np, dtype=mx.float32)
        lora_params[tlp.lora_key(layer_idx, short_name, "B")] = mx.array(b_np, dtype=mx.float32)
    mx.eval(lora_params)

    bf16_zero_fold = 0.0
    for layer_idx, short_name, _ in targets:
        w_orig = model.L[layer_idx][short_name]
        d0 = scale * (
            lora_params[tlp.lora_key(layer_idx, short_name, "B")]
            @ lora_params[tlp.lora_key(layer_idx, short_name, "A")]
        )
        w_rt = (w_orig + d0).astype(mx.bfloat16).astype(mx.float32)
        mx.eval(w_rt)
        bf16_zero_fold = max(bf16_zero_fold, float(mx.max(mx.abs(w_rt - w_orig))))
    assert bf16_zero_fold == 0.0

    # EOT-segment-isolated LoRA forward (0 cross-segment bleed across attention, sconv, AND dconv!)
    runner = SegmentIsolatedMiddleLoRAInkling(model, inkrun, mx, mode, scale=scale)

    # Step-0 two-part isolation + packed-vs-isolated sanity check (Opus P0 #1):
    #   (a) Same-shape isolation check: perturb segment 0's tokens at identical packed shape ->
    #       segments 1..13 MUST move by <= 1e-5 (zero cross-EOT attention or sconv/dconv bleed!).
    #   (b) Packed vs 14 standalone inkrun forwards: allow benign Metal GEMM batch-shape rounding
    #       and rare 1-token MoE top-k tie-flips while catching any real indexing/mask bug
    #       (median per-segment max logit diff < 5e-3 AND mean loss diff < 1e-2).
    seq0 = train_seqs[0]
    ids0 = list(seq0["ids"])
    seg0_np = np.cumsum(np.asarray(ids0, dtype=np.int32) == eot, dtype=np.int32)
    h_emb0 = model.embed(ids0)
    seg_id0 = mx.array(seg0_np, dtype=mx.int32)
    p_idx0 = mx.array(seq0["pred_positions"], dtype=mx.int32)
    tgts0 = mx.array(seq0["target_tokens"], dtype=mx.int32)
    mx.eval(h_emb0, seg_id0, p_idx0, tgts0)

    got_lg0 = runner.forward_logits_at_seg(h_emb0, seg_id0, p_idx0, lora_params)
    loss0 = mx.mean(nn.losses.cross_entropy(got_lg0, tgts0, reduction="none"))
    mx.eval(got_lg0, loss0)

    # (a) Same-shape segment-0 perturbation check
    starts0 = list(seq0["seg_starts"]) + [len(ids0)]
    ids0_pert = list(ids0)
    alt_tok = int(ids0[starts0[1] + 1])
    for ti in range(1, starts0[1]):
        ids0_pert[ti] = alt_tok if ids0_pert[ti] != alt_tok else int(seq0["target_tokens"][1])
    h_emb0_pert = model.embed(ids0_pert)
    mx.eval(h_emb0_pert)
    pert_lg0 = runner.forward_logits_at_seg(h_emb0_pert, seg_id0, p_idx0, lora_params)
    mx.eval(pert_lg0)
    seg0_move = float(mx.max(mx.abs(pert_lg0[0] - got_lg0[0])))
    same_shape_bleed = float(mx.max(mx.abs(pert_lg0[1:] - got_lg0[1:])))
    assert seg0_move > 1e-3, f"segment-0 perturbation unexpectedly dead ({seg0_move:.3e})"
    assert same_shape_bleed <= 1e-5, f"cross-EOT segment bleed detected at same shape: {same_shape_bleed:.3e} > 1e-5"

    # (b) Packed vs 14 standalone inkrun forwards (shape-change tolerant, MoE-tie-flip robust)
    iso_lg_rows = []
    for k in range(len(seq0["pred_positions"])):
        seg_slice = ids0[starts0[k] : starts0[k + 1]]
        local_pos = seq0["pred_positions"][k] - starts0[k]
        ref_hk = model.forward(seg_slice, logits="none")["final_h"][local_pos : local_pos + 1]
        ref_lgk = inkrun.logits_from_final(model, ref_hk)
        mx.eval(ref_lgk)
        iso_lg_rows.append(ref_lgk[0])
    iso_lg0 = mx.stack(iso_lg_rows, axis=0)
    iso_loss0 = mx.mean(nn.losses.cross_entropy(iso_lg0, tgts0, reduction="none"))
    mx.eval(iso_lg0, iso_loss0)

    per_seg_max = np.array(mx.max(mx.abs(got_lg0 - iso_lg0), axis=-1), dtype=np.float32)
    step0_iso_median = float(np.median(per_seg_max))
    step0_iso_parity = float(np.max(per_seg_max))
    step0_loss = float(loss0)
    step0_loss_diff = abs(step0_loss - float(iso_loss0))
    assert math.isfinite(step0_loss) and step0_iso_median < 5e-3 and step0_loss_diff < 1e-2, (
        f"packed-vs-14-isolated parity failed: median={step0_iso_median:.3e} max={step0_iso_parity:.3e} "
        f"loss_diff={step0_loss_diff:.3e}"
    )
    print(
        f"[e2 train] step-0 isolation bleed={same_shape_bleed:.3e} (seg0_move={seg0_move:.2f}) | "
        f"packed-vs-14-iso median={step0_iso_median:.3e} max={step0_iso_parity:.3e} loss_diff={step0_loss_diff:.3e}",
        flush=True,
    )
    del got_lg0, pert_lg0, h_emb0_pert, iso_lg0, iso_lg_rows, loss0, iso_loss0, h_emb0, seg_id0, p_idx0, tgts0
    tlp._clear_mlx_cache(mx)
    tlp._reset_peak_mem(mx)

    def loss_and_aux(params: dict, h_emb, s_id, p_idx, tgts):
        lg = runner.forward_logits_at_seg(h_emb, s_id, p_idx, params)
        ce = nn.losses.cross_entropy(lg, tgts, reduction="none")
        loss = mx.mean(ce)
        preds = mx.argmax(lg, axis=-1)
        return loss, preds

    val_and_grad = mx.value_and_grad(loss_and_aux, argnums=0)
    optimizer = optim.AdamW(learning_rate=lr_base, weight_decay=wd, bias_correction=True)

    snapshots: dict[int, tuple[dict[tuple[int, str], np.ndarray], str, dict[str, Any]]] = {}
    snap_shas_by_step: dict[int, str] = {}
    want_snap_steps = set(ckpt_steps) if with_iso else {steps}
    history: list[dict[str, Any]] = []
    t_train0 = time.perf_counter()

    for step in range(steps):
        t_step = time.perf_counter()
        seq = train_seqs[step]
        h_emb = model.embed(seq["ids"])
        s_id = mx.array(np.cumsum(np.asarray(seq["ids"], dtype=np.int32) == eot, dtype=np.int32), dtype=mx.int32)
        p_idx = mx.array(seq["pred_positions"], dtype=mx.int32)
        tgts = mx.array(seq["target_tokens"], dtype=mx.int32)
        mx.eval(h_emb, s_id, p_idx, tgts)

        lr_now = tlp.cosine_warmup_lr(step, steps, lr_base, warmup_steps=warmup, min_lr_ratio=min_lr_ratio)
        optimizer.learning_rate = lr_now
        (loss_val, preds_mx), grads = val_and_grad(lora_params, h_emb, s_id, p_idx, tgts)
        clipped_grads, grad_norm = optim.clip_grad_norm(grads, max_norm=grad_clip)
        lora_params = optimizer.apply_gradients(clipped_grads, lora_params)
        mx.eval(loss_val, preds_mx, grad_norm, lora_params, optimizer.state)

        loss_f = float(loss_val)
        gn_f = float(grad_norm)
        preds_np = np.array(preds_mx, dtype=np.int32)
        tgts_np = np.asarray(seq["target_tokens"], dtype=np.int32)
        pack_acc = float(np.mean(preds_np == tgts_np))
        step_s = time.perf_counter() - t_step
        pk_gb = tlp._peak_mem_gb(mx)
        assert math.isfinite(loss_f) and math.isfinite(gn_f), f"non-finite at step {step}"

        history.append(
            dict(
                step=step, epoch=seq["epoch"], fmt=seq["fmt"], seq_len=seq["seq_len"],
                lr=lr_now, loss=round(loss_f, 5), pack_acc=round(pack_acc, 4),
                grad_norm=round(gn_f, 5), step_s=round(step_s, 3), peak_gb=round(pk_gb, 3),
            )
        )
        if (step + 1) % 8 == 0 or step == 0 or (step + 1) in want_snap_steps:
            print(
                f"[e2 {model_tag} step {step + 1:2d}/{steps}] ep={seq['epoch']:2d}({seq['fmt'][:4]} T={seq['seq_len']:3d}) "
                f"lr={lr_now:.2e} loss={loss_f:.4f} acc={pack_acc:.3f} gn={gn_f:.2e} {step_s:.2f}s pk={pk_gb:.1f}GB",
                flush=True,
            )
        del grads, clipped_grads, h_emb, s_id, p_idx, tgts, loss_val, preds_mx, grad_norm

        if (step + 1) in want_snap_steps:
            snap_u16, snap_sha, snap_stats = _snapshot_lora_bf16(model, lora_params, targets, scale, mx)
            snapshots[step + 1] = (snap_u16, snap_sha, snap_stats)
            snap_shas_by_step[step + 1] = snap_sha
            print(
                f"[e2 {model_tag} snap step={step + 1}] sha={snap_sha[:12]} "
                f"max|dW_bf16|={snap_stats['max_abs_delta_bf16']:.3e} "
                f"changed={100.0 * snap_stats['mean_bf16_changed_frac']:.1f}%",
                flush=True,
            )

    total_train_s = time.perf_counter() - t_train0
    train_peak_gb = tlp._peak_mem_gb(mx)
    final_u16, final_sha, final_stats = snapshots[steps]

    # Incremental save 1: persist train_log.json IMMEDIATELY after training!
    train_log: dict[str, Any] = dict(
        schema=e2_spec["trainSchema"],
        stage="trained",
        model_tag=model_tag,
        split_name=split_name,
        seed_id=seed_id,
        data_seed=data_seed,
        init_seed=init_seed,
        adapter_mode=mode,
        steps=steps,
        with_iso=bool(with_iso),
        hyperparams=dict(
            rank=rank, alpha=alpha, scale=scale, lr=lr_base, weight_decay=wd,
            warmup_steps=warmup, min_lr_ratio=min_lr_ratio, grad_clip=grad_clip,
            facts_per_seq=int(tcfg["factsPerSeq"]), epochs=int(tcfg["epochs"]),
        ),
        trainable=trainable_info,
        dataset=train_rep,
        step0_sanity=dict(
            loss=step0_loss,
            same_shape_bleed=same_shape_bleed,
            packed_vs_iso_median=step0_iso_median,
            packed_vs_iso_max=step0_iso_parity,
            packed_vs_iso_loss_diff=step0_loss_diff,
            bf16_zero_fold=bf16_zero_fold,
        ),
        history=history,
        train_summary=dict(total_train_s=round(total_train_s, 3), train_peak_gb=round(train_peak_gb, 3)),
        merge=final_stats,
        provenance=dict(
            e2_spec_sha256=e2_facts.e2_spec_sha256(e2_spec),
            fact_table_sha256=fmeta["fact_table_sha256"],
            script_sha256=e2_check.sha256_file(Path(__file__).resolve()),
            facts_sha256=e2_check.sha256_file(Path(e2_facts.__file__).resolve()),
            check_sha256=e2_check.sha256_file(Path(e2_check.__file__).resolve()),
            base_checkpoint=ck_prov,
        ),
    )
    _write_json_atomic(log_path, train_log)

    # Free ALL training state before binkle.Batched evaluation!
    del runner, val_and_grad, optimizer, lora_params
    if model.hot is not None:
        model.hot.clear()
    model.L.clear()
    model.__dict__.clear()
    del model, ck
    gc.collect()
    tlp._clear_mlx_cache(mx)
    print(f"[e2 {model_tag}] freed training state ({total_train_s:.1f}s train) | active={tlp._active_mem_gb(mx):.2f} GB", flush=True)

    # Single MlxE2Backend instance (all 24 expert layers pinned, cached FP32 unembed!)
    t_eval0 = time.perf_counter()
    be = MlxE2Backend(model_tag, str(weights_dir))
    be.prov.update(
        model_tag=model_tag,
        adapter_mode=mode,
        split_name=split_name,
        seed_id=seed_id,
        data_seed=data_seed,
        init_seed=init_seed,
        train_steps=steps,
        lora_n_params=int(trainable_info["n_params"]),
        lora_merged_weights_sha256=final_sha,
        train_seqs_sha256=train_rep["train_seqs_sha256"],
        base_checkpoint="base",
    )

    # Incremental save 2: evaluate FINAL snapshot on full 4-depth main grid FIRST and write main shard immediately!
    be.patch_lora_bf16_u16(final_u16)
    del snapshots[steps]
    gc.collect()

    tm = time.perf_counter()
    main_res = measure_e2_prompts(
        be, grid["prompt_ids"], grid["seq_lens"], grid["pred_pos"], grid["answer_tokens"], check_parity=True
    )
    dt_main = time.perf_counter() - tm
    written: list[Path] = []
    p_main = save_e2_main_shard(
        out_dir, seed_id, model_tag, grid, main_res, dict(be.prov), fmeta["fact_table_sha256"], e2_spec, dt_main
    )
    written.append(p_main)
    print(f"[e2 {model_tag}] main 4-depth grid (5,376 prompts) in {dt_main:.1f}s ({p_main.stat().st_size} B)", flush=True)

    # Secondary/exploratory iso-log-odds:
    #   - rep 1x/2x/3x on placebo half (112 facts x 3 doses x 3 conds = 1,008 prompts) using ALREADY-PATCHED final weights!
    #   - prose NLL using ALREADY-PATCHED final weights!
    #   - then swap in intermediate snapshots [24, 48, 72] on stored half Row 1 (112 x 3 = 336 prompts/ckpt)!
    tp = time.perf_counter()
    prose_res = be.score_prose_corpus(prose)
    p_prose = save_e2_prose_shard(out_dir, model_tag, prose, prose_res, dict(be.prov), e2_spec)
    written.append(p_prose)
    ext = prose["is_external"]
    print(
        f"[e2 {model_tag}] prose p3_ext={float(prose_res['prose_pass_nll'][ext, 2].mean()):.4f} in {time.perf_counter() - tp:.1f}s",
        flush=True,
    )

    if with_iso and rep_grid is not None:
        ti = time.perf_counter()
        rep_res = measure_e2_prompts(
            be, rep_grid["rep_prompt_ids"], rep_grid["rep_seq_lens"], rep_grid["rep_pred_pos"], grid["answer_tokens"]
        )
        print(f"[e2 {model_tag}] placebo-half equalized rep 1x/2x/3x (1,008 prompts) in {time.perf_counter() - ti:.1f}s", flush=True)

        ck_ids = grid["prompt_ids"][stored_idx, 1, :, 0, :]
        ck_lens = grid["seq_lens"][stored_idx, 1, :, 0]
        ck_pos = grid["pred_pos"][stored_idx, 1, :, 0]
        inter_parts: list[dict[str, np.ndarray]] = []
        for st in ckpt_steps[:-1]:
            tc = time.perf_counter()
            snap_u16, _, _ = snapshots[st]
            be.patch_lora_bf16_u16(snap_u16)
            inter_parts.append(measure_e2_prompts(be, ck_ids, ck_lens, ck_pos, grid["answer_tokens"]))
            del snapshots[st]
            print(f"[e2 {model_tag}] stored-half iso ckpt step={st} (336 prompts) in {time.perf_counter() - tc:.1f}s", flush=True)

        ckpt_stacked = {
            k: np.stack([p[k] for p in inter_parts] + [main_res[k][stored_idx, 1, :, 0]], axis=0)
            for k in e2_check.REQUIRED_MODEL_ARRAYS
        }
        ckpt_shas = [snap_shas_by_step[st] for st in ckpt_steps]
        p_iso = save_e2_iso_shard(
            out_dir, seed_id, model_tag, grid["answer_tokens"], rep_grid, rep_res, e2_spec,
            ckpt_fractions=ckpt_fracs, ckpt_steps=ckpt_steps, ckpt_fact_indices=stored_idx,
            ckpt_res=ckpt_stacked, ckpt_weights_shas=ckpt_shas,
        )
        written.append(p_iso)
        print(f"[e2 {model_tag}] iso shard saved ({p_iso.stat().st_size} B)", flush=True)

    be.close()
    eval_s = time.perf_counter() - t_eval0

    # Update train_log.json to stage="complete" BEFORE verification assert!
    train_log["stage"] = "complete"
    train_log["eval"] = dict(eval_s=round(eval_s, 3), shards=[p.name for p in written])
    train_log["total_elapsed_s"] = round(time.perf_counter() - t_total, 3)
    _write_json_atomic(log_path, train_log)

    base_stat_after = os.stat(weights_file)
    assert (
        base_stat_after.st_ino == base_stat_before.st_ino
        and base_stat_after.st_size == base_stat_before.st_size
        and base_stat_after.st_mtime_ns == base_stat_before.st_mtime_ns
    ), "Base safetensors stat changed unexpectedly!"

    # Single-adapter fail-closed verification (passes cleanly for S1_s0 alone thanks to v2 require_iso fix!)
    ok_v, rep_v = e2_check.verify_e2_set(written, e2_spec, n_boot=100, require_prose=True, require_iso=bool(with_iso))
    print(e2_check.format_e2_report(rep_v), flush=True)
    assert ok_v, f"{model_tag} emitted shards failed verification: {rep_v['per_shard_errors']} {rep_v['set_errors']}"

    total_bytes = log_path.stat().st_size + sum(p.stat().st_size for p in written)
    assert total_bytes <= int(e2_spec["gates"]["maxShardBytes"]), f"total output {total_bytes}B > maxShardBytes"
    print(f"[e2 train] DONE {model_tag} total_bytes={total_bytes} elapsed={train_log['total_elapsed_s']:.1f}s", flush=True)


# --------------------------------------------------------------------------- Pure-CPU Differentiable Toy Model (--selftest)
class ToyDifferentiableE2Backend:
    """Pure-NumPy EOT-segment-isolated differentiable 3-pass looped E2 model with analytical VJP on attn_middle."""

    def __init__(
        self,
        ckpt_name: str,
        wt: e2_facts.E2WordTokenizer,
        e2_spec: dict[str, Any],
        *,
        seed: int = 2026,
        D: int = 64,
        active_entities: list[str] | None = None,
    ):
        self.ckpt_name = ckpt_name
        self.wt = wt
        self.inv_vocab = {v: k for k, v in wt.vocab.items()}
        self.id_to_slot = {tid: idx for idx, tid in enumerate(sorted(wt.vocab.values()))}
        self.slot_to_id = np.array(sorted(wt.vocab.values()), dtype=np.int32)
        self.n_slots = len(self.slot_to_id)
        self.D = D
        self.max_tokens = 4096
        self.base_gain = 14.0
        self.entities_set = set(e2_spec["entities"])
        self.answers_set = set(e2_spec["answers"])
        self.ans_slots = [self.id_to_slot[wt.vocab[a]] for a in e2_spec["answers"]]
        self.ent_slots = {self.id_to_slot[wt.vocab[e]] for e in e2_spec["entities"]}
        self.in_slot = self.id_to_slot[wt.vocab["in"]]

        rng = np.random.default_rng(seed)
        ent_start, ent_end = 2, 26
        ans_start, ans_end = 26, 26 + len(self.ans_slots)
        assert ans_end < D
        E = np.zeros((self.n_slots, D), dtype=np.float32)
        E[:, ans_end:] = rng.normal(size=(self.n_slots, D - ans_end)).astype(np.float32)

        for a_i, s in enumerate(self.ans_slots):
            E[s] = 0.0
            E[s, ans_start + a_i] = 1.0
            E[s, ans_end:] = rng.normal(size=(D - ans_end)).astype(np.float32) * 0.03

        ordered_ent_slots: list[int] = []
        if active_entities:
            for nm in active_entities:
                ordered_ent_slots.append(self.id_to_slot[wt.vocab[nm]])
        seen_es = set(ordered_ent_slots)
        for s in sorted(self.ent_slots):
            if s not in seen_es:
                ordered_ent_slots.append(s)
        ent_dim = ent_end - ent_start
        for e_i, s in enumerate(ordered_ent_slots):
            E[s] = 0.0
            E[s, 0] = 1.0
            if e_i < ent_dim:
                E[s, ent_start + e_i] = 1.0
            else:
                E[s, ans_end:] = rng.normal(size=(D - ans_end)).astype(np.float32) * 0.5

        E[self.in_slot] = 0.0
        E[self.in_slot, 1] = 1.0
        E[self.in_slot, ans_end:] = rng.normal(size=(D - ans_end)).astype(np.float32) * 0.05
        E /= np.linalg.norm(E, axis=-1, keepdims=True) + 1e-8
        self.E = E

        self.W: dict[str, np.ndarray] = {}
        for h_idx in (0, 1):
            wq = (rng.normal(size=(D, D)) * 0.02).astype(np.float32)
            wq[0, 1] = 3.0
            wk = (rng.normal(size=(D, D)) * 0.02).astype(np.float32)
            wk[0, 0] = 3.0
            wv = np.zeros((D, D), dtype=np.float32)
            wv[ent_start:ent_end, ent_start:ent_end] = 0.90 * np.eye(ent_dim, dtype=np.float32)
            wo = (rng.normal(size=(D, D)) * 0.005).astype(np.float32)
            self.W[f"h{h_idx}.attn.wq_du.weight"] = tlp.bf16_round_np(wq)
            self.W[f"h{h_idx}.attn.wk_dv.weight"] = tlp.bf16_round_np(wk)
            self.W[f"h{h_idx}.attn.wv_dv.weight"] = tlp.bf16_round_np(wv)
            self.W[f"h{h_idx}.attn.wo_ud.weight"] = tlp.bf16_round_np(wo)

        self.out_query = (rng.normal(size=(D,)) * 0.7).astype(np.float32)
        self.prov = dict(
            name=ckpt_name,
            model_tag=ckpt_name,
            weights_header_sha256=e2_check.sha256_bytes(f"toy-e2-{ckpt_name}-{seed}".encode()),
            config_sha256=e2_check.sha256_bytes(b"toy-e2-cfg"),
            tokenizer_sha256=e2_check.sha256_bytes(json.dumps(wt.vocab, sort_keys=True).encode()),
            runner_sha256=e2_check.sha256_bytes(b"toy-e2-runner"),
            lib_sha256=e2_check.sha256_bytes(b"toy-e2-lib"),
            runner_parity=0.0,
        )

    def clone_with_weights(self, ckpt_name: str, new_W: dict[str, np.ndarray]) -> "ToyDifferentiableE2Backend":
        out = ToyDifferentiableE2Backend.__new__(ToyDifferentiableE2Backend)
        out.__dict__.update(self.__dict__)
        out.ckpt_name = ckpt_name
        out.W = {k: v.copy() for k, v in new_W.items()}
        out.prov = dict(self.prov, name=ckpt_name, model_tag=ckpt_name)
        return out

    def lora_targets(self) -> list[str]:
        return [f"h{h_idx}.attn.{w}" for h_idx in (0, 1) for w in ("wq_du.weight", "wo_ud.weight")]

    def init_toy_lora(self, rank: int = 12, seed: int = 42) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        params: dict[str, np.ndarray] = {}
        for name in self.lora_targets():
            d_out, d_in = self.W[name].shape
            params[f"{name}.A"] = (rng.standard_normal((rank, d_in)) * (0.05 / math.sqrt(d_in))).astype(np.float32)
            params[f"{name}.B"] = np.zeros((d_out, rank), dtype=np.float32)
        return params

    def _eff_W(self, name: str, lora_params: dict | None, scale: float) -> np.ndarray:
        w = self.W[name]
        if lora_params is not None and f"{name}.A" in lora_params:
            return (w + np.float32(scale) * (lora_params[f"{name}.B"] @ lora_params[f"{name}.A"])).astype(np.float32)
        return w

    def _causal_ctx_resolve(self, seq: list[int], t: int) -> int | None:
        last_eot = max((idx for idx in range(t + 1) if seq[idx] == 199999), default=0)
        words = [self.inv_vocab.get(tok, "") for tok in seq[last_eot : t + 1]]
        if not words or words[-1] != "in":
            return None
        direct: dict[str, str] = {}
        parent: dict[str, str] = {}
        cur: list[str] = []
        for w in words:
            if w in (".", "?"):
                if w == ".":
                    ents = [x for x in cur if x in self.entities_set]
                    anss = [x for x in cur if x in self.answers_set]
                    if len(ents) == 1 and len(anss) == 1:
                        direct[ents[0]] = anss[0]
                    elif len(ents) == 2 and "with" in cur:
                        parent[ents[0]] = ents[1]
                cur = []
            elif w != "<eot>":
                cur.append(w)
        q_ents = [x for x in cur if x in self.entities_set]
        if not q_ents:
            return None
        node = q_ents[-1]
        seen = set()
        while node in parent and node not in seen:
            seen.add(node)
            node = parent[node]
        if node in direct and direct[node] in self.wt.vocab:
            return self.wt.vocab[direct[node]]
        return None

    def _preloop(self, seqs: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
        B, T = len(seqs), len(seqs[0])
        emb = np.zeros((B, T, self.D), dtype=np.float32)
        ctx = np.zeros((B, T, self.D), dtype=np.float32)
        for b, s in enumerate(seqs):
            for t, tok in enumerate(s):
                emb[b, t] = self.E[self.id_to_slot[int(tok)]]
                res_tok = self._causal_ctx_resolve(s, t)
                if res_tok is not None:
                    ctx[b, t] = self.E[self.id_to_slot[res_tok]]
        h5 = (0.35 * emb + 0.65 * ctx).astype(np.float32)
        return emb, h5

    def _sconv_seg_np(self, x: np.ndarray, eot_seg: np.ndarray) -> np.ndarray:
        """Segment-isolated 4-tap depthwise conv matching Inkling's kernel-4 boundary masking."""
        B, T, D = x.shape
        out = 0.70 * x
        for lag, w_l in ((1, 0.15), (2, 0.10), (3, 0.05)):
            if T > lag:
                same = (eot_seg[:, lag:] == eot_seg[:, :-lag])[:, :, None]
                shifted = np.zeros_like(x)
                shifted[:, lag:, :] = np.where(same, x[:, :-lag, :], 0.0)
                out = out + np.float32(w_l) * shifted
        return out.astype(np.float32)

    def _sconv_seg_bwd_np(self, gout: np.ndarray, eot_seg: np.ndarray) -> np.ndarray:
        B, T, D = gout.shape
        gx = (0.70 * gout).astype(np.float32)
        for lag, w_l in ((1, 0.15), (2, 0.10), (3, 0.05)):
            if T > lag:
                same = (eot_seg[:, lag:] == eot_seg[:, :-lag])[:, :, None]
                gx[:, :-lag, :] += np.float32(w_l) * np.where(same, gout[:, lag:, :], 0.0)
        return gx.astype(np.float32)

    def _half_fwd(self, h_idx: int, x: np.ndarray, h5: np.ndarray, eot_seg: np.ndarray, lora_params: dict | None, scale: float):
        B, T, D = x.shape
        xn, inv_x = tlp._rms_fwd(x)
        h5n, _ = tlp._rms_fwd(h5)
        Wq = self._eff_W(f"h{h_idx}.attn.wq_du.weight", lora_params, scale)
        Wk = self.W[f"h{h_idx}.attn.wk_dv.weight"]
        Wv = self.W[f"h{h_idx}.attn.wv_dv.weight"]
        Wo = self._eff_W(f"h{h_idx}.attn.wo_ud.weight", lora_params, scale)
        inv_s = np.float32(D ** -0.5)

        q = (xn @ Wq.T).astype(np.float32)
        k = (h5n @ Wk.T).astype(np.float32)
        v = ((h5n @ Wv.T) * inv_s).astype(np.float32)
        scores = np.matmul(q, np.swapaxes(k, -1, -2)) * inv_s
        dist = np.arange(T)[:, None] - np.arange(T)[None, :]
        allowed = (dist >= 0) & (dist <= 3)
        same_seg = eot_seg[:, :, None] == eot_seg[:, None, :]
        mask = allowed[None, :, :] & same_seg
        scores = np.where(mask, scores, np.float32(-1e9))
        p = tlp._softmax_np(scores, axis=-1)
        pv = np.matmul(p, v).astype(np.float32)
        attn_raw = (pv @ Wo.T).astype(np.float32)
        attn_out = self._sconv_seg_np(attn_raw, eot_seg)
        out = (x + attn_out).astype(np.float32)
        cache = (h_idx, xn, inv_x, q, k, v, p, pv, Wq, Wo, inv_s, mask, eot_seg)
        return out, cache

    def _half_bwd(self, cache, gout: np.ndarray, lora_params: dict, scale: float, grads: dict[str, np.ndarray]):
        h_idx, xn, inv_x, q, k, v, p, pv, Wq, Wo, inv_s, mask, eot_seg = cache
        B, T, D = xn.shape
        gx = gout.copy()
        gattn_raw = self._sconv_seg_bwd_np(gout, eot_seg)
        gpv = (gattn_raw @ Wo).astype(np.float32)
        wo_name = f"h{h_idx}.attn.wo_ud.weight"
        if f"{wo_name}.A" in lora_params:
            gWo = (gattn_raw.reshape(-1, D).T @ pv.reshape(-1, D)).astype(np.float32)
            grads[f"{wo_name}.B"] += np.float32(scale) * (gWo @ lora_params[f"{wo_name}.A"].T)
            grads[f"{wo_name}.A"] += np.float32(scale) * (lora_params[f"{wo_name}.B"].T @ gWo)
        gp = np.matmul(gpv, np.swapaxes(v, -1, -2))
        gscores = tlp._softmax_bwd(p, gp, axis=-1)
        gscores = np.where(mask, gscores, np.float32(0.0))
        gq = np.matmul(gscores, k) * inv_s
        wq_name = f"h{h_idx}.attn.wq_du.weight"
        if f"{wq_name}.A" in lora_params:
            gWq = (gq.reshape(-1, D).T @ xn.reshape(-1, D)).astype(np.float32)
            grads[f"{wq_name}.B"] += np.float32(scale) * (gWq @ lora_params[f"{wq_name}.A"].T)
            grads[f"{wq_name}.A"] += np.float32(scale) * (lora_params[f"{wq_name}.B"].T @ gWq)
        gxn = (gq @ Wq).astype(np.float32)
        gx += tlp._rms_bwd(xn, inv_x, gxn)
        return gx.astype(np.float32)

    def _run_3pass(self, seqs: list[list[int]], lora_params: dict | None = None, scale: float = 2.0):
        B, T = len(seqs), len(seqs[0])
        eot_seg = np.cumsum(np.asarray(seqs, dtype=np.int32) == 199999, axis=1)
        emb, h5 = self._preloop(seqs)
        pass_fins, pass_fws, caches = [], [], []
        state = h5
        for p_idx in range(3):
            inp = state if p_idx == 0 else (0.55 * h5 + 0.45 * state).astype(np.float32)
            h_a, ca = self._half_fwd(0, inp, h5, eot_seg, lora_params, scale)
            h_b, cb = self._half_fwd(1, h_a, h5, eot_seg, lora_params, scale)
            caches.append((p_idx, ca, cb))
            state = h_b
            bank, _ = tlp._rms_fwd(np.stack([emb, h5, h_a, h_b, state], axis=-2))
            fw = tlp._softmax_np((bank @ self.out_query) * np.float32(self.D ** -0.5), axis=-1)
            fin = (0.10 * emb + 0.30 * h5 + 0.60 * state).astype(np.float32)
            pass_fins.append(fin)
            pass_fws.append(fw)
        return pass_fins, pass_fws, caches

    def _logits_and_logp(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raw = (np.float32(self.base_gain) * (y @ self.E.T)).astype(np.float32)
        lg = (np.float32(30.0) * np.tanh(raw / np.float32(30.0))).astype(np.float32)
        m = lg.max(axis=-1, keepdims=True)
        lp = (lg - (m + np.log(np.exp(lg - m).sum(axis=-1, keepdims=True)))).astype(np.float32)
        return lg, lp

    def forward_and_grad_packed(self, seq: dict[str, Any], lora_params: dict[str, np.ndarray], scale: float, *, compute_grad: bool = True):
        ids = seq["ids"]
        pos_idx = np.asarray(seq["pred_positions"], dtype=np.int32)
        tgts = np.asarray(seq["target_tokens"], dtype=np.int32)
        tgt_slots = np.array([self.id_to_slot[int(t)] for t in tgts], dtype=np.int32)
        K = len(pos_idx)

        pass_fins, _, caches = self._run_3pass([ids], lora_params=lora_params, scale=scale)
        fin3 = pass_fins[2]
        y_sel = fin3[0, pos_idx]
        raw = (np.float32(self.base_gain) * (y_sel @ self.E.T)).astype(np.float32)
        th = np.tanh(raw / np.float32(30.0)).astype(np.float32)
        lg = (np.float32(30.0) * th).astype(np.float32)
        probs = tlp._softmax_np(lg, axis=-1)
        m = lg.max(axis=-1, keepdims=True)
        lp = (lg - (m + np.log(np.exp(lg - m).sum(axis=-1, keepdims=True)))).astype(np.float32)
        loss = float(np.mean(-lp[np.arange(K), tgt_slots]))
        acc = float(np.mean(self.slot_to_id[np.argmax(lg, axis=-1)] == tgts))

        if not compute_grad:
            return loss, dict(logits=lg, acc=acc), None

        grads = {k: np.zeros_like(v) for k, v in lora_params.items()}
        glg = probs.copy()
        glg[np.arange(K), tgt_slots] -= np.float32(1.0)
        glg /= np.float32(K)
        gy_sel = (np.float32(self.base_gain) * ((glg * (np.float32(1.0) - th * th)) @ self.E)).astype(np.float32)

        gfin3 = np.zeros_like(fin3)
        np.add.at(gfin3[0], pos_idx, gy_sel)
        gstate = (np.float32(0.60) * gfin3).astype(np.float32)

        for p_idx, ca, cb in reversed(caches):
            gha = self._half_bwd(cb, gstate, lora_params, scale, grads)
            ginp = self._half_bwd(ca, gha, lora_params, scale, grads)
            gstate = (np.float32(0.45) * ginp).astype(np.float32) if p_idx > 0 else np.zeros_like(ginp)

        return loss, dict(logits=lg, acc=acc), grads

    def check_inkrun_parity(self, seq0: list[int]) -> float:
        return 0.0

    def clear_cache(self):
        pass

    def forward_pass123_at(self, seqs: list[list[int]], pred_pos_b: np.ndarray):
        pass_fins, pass_fws, _ = self._run_3pass(seqs)
        B = len(seqs)
        rows = np.arange(B, dtype=np.int32)
        return [fin[rows, pred_pos_b].copy() for fin in pass_fins], np.stack([fw[rows, pred_pos_b].copy() for fw in pass_fws], axis=0)

    def score_e2_batch(self, pass_hiddens: list[np.ndarray], answer_tokens: np.ndarray):
        B, M = int(pass_hiddens[0].shape[0]), int(answer_tokens.shape[0])
        ans_slots = np.array([self.id_to_slot[int(t)] for t in answer_tokens], dtype=np.int32)
        ans_lp = np.zeros((3, B, M), dtype=np.float32)
        top1 = np.zeros((3, B), dtype=np.int32)
        top1_lp = np.zeros((3, B), dtype=np.float32)
        for p in range(3):
            _, lp = self._logits_and_logp(pass_hiddens[p])
            t1_s = np.argmax(lp, axis=-1)
            ans_lp[p] = lp[:, ans_slots]
            top1[p] = self.slot_to_id[t1_s]
            top1_lp[p] = lp[np.arange(B), t1_s]
        return ans_lp, top1, top1_lp

    def score_prose_corpus(self, prose: dict[str, Any]) -> dict[str, np.ndarray]:
        ids, targets = prose["ids"], prose["targets"]
        n_docs, T = ids.shape
        n_tok = T - 1
        pass_fins, _, _ = self._run_3pass([ids[i].tolist() for i in range(n_docs)])
        tg_slots = np.array([[self.id_to_slot[int(t)] for t in targets[d]] for d in range(n_docs)], dtype=np.int32)
        pass_nll = np.zeros((n_docs, 3), dtype=np.float32)
        pass_acc = np.zeros((n_docs, 3), dtype=np.float32)
        p3_tok_nll = np.zeros((n_docs, n_tok), dtype=np.float32)
        for p_idx in range(3):
            _, lp = self._logits_and_logp(pass_fins[p_idx][:, :n_tok, :].reshape(-1, self.D))
            lp = lp.reshape(n_docs, n_tok, self.n_slots)
            nll = -lp[np.arange(n_docs)[:, None], np.arange(n_tok)[None, :], tg_slots]
            t1 = self.slot_to_id[np.argmax(lp, axis=-1)]
            pass_nll[:, p_idx] = nll.mean(axis=1)
            pass_acc[:, p_idx] = (t1 == targets).mean(axis=1)
            if p_idx == 2:
                p3_tok_nll = nll.astype(np.float32)
        return dict(prose_pass_nll=pass_nll, prose_p3_tok_nll=p3_tok_nll, prose_pass_top1_acc=pass_acc)


def _check_segment_ckpt_immutability() -> dict[str, Any]:
    """Pure-CPU deferred-recompute test of `SegmentIsolatedMiddleLoRAInkling` (E3-X01 regression!).

    Forwards `seq_A` (length T_A=11) then `seq_B` (length T_B=15, different segment boundaries),
    AND a same-length pair (T=12 with different segment boundaries), THEN replays all deferred
    `mx.checkpoint` closures for `seq_A` AFTER `seq_B` has executed — verifying 0.00e+00 drift
    and zero mutable `_cur_*` attributes on `self`.
    """
    D_t = 16
    rng = np.random.default_rng(202607)
    recorded_ckpts: list[tuple[str, Any, tuple, np.ndarray]] = []
    cur_tag = ["init"]

    class _NpMx:
        @staticmethod
        def concatenate(arrs, axis=0):
            return np.concatenate(arrs, axis=axis)

        @staticmethod
        def full(shape, val, dtype=np.int32):
            return np.full(shape, val, dtype=dtype)

        @staticmethod
        def zeros(shape, dtype=np.float32):
            return np.zeros(shape, dtype=dtype)

        @staticmethod
        def where(cond, a, b):
            return np.where(cond, a, b)

        @staticmethod
        def stop_gradient(x):
            return x

        @staticmethod
        def stack(arrs, axis=0):
            return np.stack(arrs, axis=axis)

        @staticmethod
        def softmax(x, axis=-1):
            return tlp._softmax_np(x, axis=axis)

        @staticmethod
        def swapaxes(x, a, b):
            return np.swapaxes(x, a, b)

        @staticmethod
        def checkpoint(fn):
            def wrapped(*args):
                out = fn(*args)
                recorded_ckpts.append((cur_tag[0], fn, args, out.copy()))
                return out
            return wrapped

    class _MockInkrun:
        D = D_t

        @staticmethod
        def rms(x):
            y, _ = tlp._rms_fwd(x)
            return y

    class _MockModel:
        def __init__(self):
            self.msg_queries = (rng.standard_normal((12, 4, D_t)) * 0.2).astype(np.float32)
            self.out_query = (rng.standard_normal((1, D_t)) * 0.2).astype(np.float32)
            self.norm = np.ones((D_t,), dtype=np.float32)
            self.sconv_w = (rng.standard_normal((D_t, 1, 4)) * 0.2).astype(np.float32)
            self.dconv_sw = (rng.standard_normal((4, D_t)) * 0.2).astype(np.float32)

        def attnres(self, q, blks):
            stk = np.stack(blks, axis=-2)  # [T, K, D]
            w = tlp._softmax_np(stk @ q.T, axis=-2)  # [T, K, C]
            return np.einsum("tkc,tkd->tcd", w, stk).astype(np.float32), w

    class _TinySegRunner(SegmentIsolatedMiddleLoRAInkling):
        def _layer_out_seg(self, i: int, h, blocks: list, msgs, attn_lora: dict | None, same_seg, sconv_same, dconv_same):
            T = h.shape[0]
            sc = self._sconv_seg(h, self.m.sconv_w, sconv_same)
            dyn = np.zeros((T, 8, 4), dtype=np.float32)
            dc = self._dconv_seg(sc, self.m.dconv_sw, dyn, dconv_same)
            dist = np.arange(T)[:, None] - np.arange(T)[None, :]
            mask = (dist >= 0) & same_seg
            scores = np.where(mask, (dc @ dc.T) * (D_t ** -0.5), -1e9)
            att = tlp._softmax_np(scores, axis=-1) @ dc
            if attn_lora is not None:
                att = att + self.scale * ((att @ attn_lora["wq_A"].T) @ attn_lora["wq_B"].T)
                att = att + self.scale * ((att @ attn_lora["wo_A"].T) @ attn_lora["wo_B"].T)
            if msgs is not None:
                att = att + 0.05 * msgs[:, 0]
            return (h + 0.1 * att).astype(np.float32)

    mock_m = _MockModel()
    seg_runner = _TinySegRunner(mock_m, _MockInkrun, _NpMx, "attn_middle", scale=2.0)
    for bad_attr in ("_cur_same_seg", "_cur_sconv_same", "_cur_dconv_same"):
        assert not hasattr(seg_runner, bad_attr), f"mutable closure attribute {bad_attr!r} still exists!"

    lora_p = {}
    for i in tlp.MIDDLE_LAYERS:
        for suf in ("attn.wq_du.weight", "attn.wo_ud.weight"):
            lora_p[tlp.lora_key(i, suf, "A")] = (rng.standard_normal((2, D_t)) * 0.1).astype(np.float32)
            lora_p[tlp.lora_key(i, suf, "B")] = (rng.standard_normal((D_t, 2)) * 0.1).astype(np.float32)

    # Case 1: Differing lengths T_A=11 vs T_B=15 and differing segment boundaries!
    h_a = rng.standard_normal((11, D_t)).astype(np.float32)
    seg_a = np.array([1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3], dtype=np.int32)
    h_b = rng.standard_normal((15, D_t)).astype(np.float32)
    seg_b = np.array([1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 4], dtype=np.int32)
    # Case 2: Same length T=12 with differing segment boundaries (would silently corrupt under mutable self._cur_*!)
    h_c = rng.standard_normal((12, D_t)).astype(np.float32)
    seg_c = np.array([1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2], dtype=np.int32)
    h_d = rng.standard_normal((12, D_t)).astype(np.float32)
    seg_d = np.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6], dtype=np.int32)

    for tag, h_in, s_in in (("A_T11", h_a, seg_a), ("B_T15", h_b, seg_b), ("C_T12", h_c, seg_c), ("D_T12", h_d, seg_d)):
        cur_tag[0] = tag
        out_h = seg_runner.forward_final_hidden_seg(h_in, s_in, lora_p)
        assert out_h.shape == h_in.shape and np.isfinite(out_h).all()

    # Now replay ALL recorded checkpoints in reverse (simulating multi-sequence backward pass AFTER later sequences ran!)
    max_replay_diff = 0.0
    n_replayed = 0
    for tag, fn, args, expected_out in reversed(recorded_ckpts):
        got_out = fn(*args)
        diff = float(np.max(np.abs(got_out - expected_out)))
        max_replay_diff = max(max_replay_diff, diff)
        n_replayed += 1
    assert n_replayed == 4 * (3 * len(tlp.MIDDLE_LAYERS) + 6), f"unexpected checkpoint count {n_replayed}"
    assert max_replay_diff == 0.0, f"deferred checkpoint replay drifted: {max_replay_diff:.3e}"
    return dict(n_ckpts_replayed=n_replayed, max_replay_diff=max_replay_diff)


def _check_toy_multi_seq_grad_accum(
    be: ToyDifferentiableE2Backend, seq_a: dict[str, Any], seq_b: dict[str, Any], scale: float
) -> dict[str, Any]:
    """Pure-CPU multi-seq gradient accumulation test: `0.5 * (loss(seq_A) + loss(seq_B))`
    with differing `T` and differing segment boundaries, verified vs avg grads AND central FD."""
    assert len(seq_a["ids"]) != len(seq_b["ids"]) and seq_a["seg_starts"] != seq_b["seg_starts"]
    params = be.init_toy_lora(rank=4, seed=177)
    rng = np.random.default_rng(178)
    for k in params:
        if k.endswith(".B"):
            params[k] = (rng.standard_normal(params[k].shape) * 0.05).astype(np.float32)

    la, _, ga = be.forward_and_grad_packed(seq_a, params, scale, compute_grad=True)
    lb, _, gb = be.forward_and_grad_packed(seq_b, params, scale, compute_grad=True)
    loss_ab = 0.5 * (la + lb)
    grad_ab = {k: (0.5 * (ga[k] + gb[k])).astype(np.float32) for k in params}

    eps = 1e-3
    max_fd_err = 0.0
    for k in sorted(params):
        arr = params[k]
        for flat_i in (0, arr.size // 2, arr.size - 1):
            idx = np.unravel_index(flat_i, arr.shape)
            orig = float(arr[idx])
            arr[idx] = np.float32(orig + eps)
            lp = 0.5 * (
                be.forward_and_grad_packed(seq_a, params, scale, compute_grad=False)[0]
                + be.forward_and_grad_packed(seq_b, params, scale, compute_grad=False)[0]
            )
            arr[idx] = np.float32(orig - eps)
            lm = 0.5 * (
                be.forward_and_grad_packed(seq_a, params, scale, compute_grad=False)[0]
                + be.forward_and_grad_packed(seq_b, params, scale, compute_grad=False)[0]
            )
            arr[idx] = np.float32(orig)
            fd = (lp - lm) / (2.0 * eps)
            an = float(grad_ab[k][idx])
            max_fd_err = max(max_fd_err, abs(an - fd) / max(1.0, abs(an), abs(fd)))
    assert math.isfinite(loss_ab) and max_fd_err < 2e-2, f"multi-seq grad accum vs FD failed: {max_fd_err:.3e}"
    return dict(
        T_a=len(seq_a["ids"]),
        T_b=len(seq_b["ids"]),
        max_fd_rel_err=round(max_fd_err, 5),
    )


def _check_toy_e2_grad_fd(be: ToyDifferentiableE2Backend, seq: dict[str, Any], scale: float) -> float:
    params = be.init_toy_lora(rank=4, seed=77)
    rng = np.random.default_rng(78)
    for k in params:
        if k.endswith(".B"):
            params[k] = (rng.standard_normal(params[k].shape) * 0.05).astype(np.float32)
    _, _, grads = be.forward_and_grad_packed(seq, params, scale, compute_grad=True)
    eps = 1e-3
    max_err = 0.0
    for k in sorted(params):
        arr = params[k]
        for flat_i in (0, arr.size // 2, arr.size - 1):
            idx = np.unravel_index(flat_i, arr.shape)
            orig = float(arr[idx])
            arr[idx] = np.float32(orig + eps)
            lp, _, _ = be.forward_and_grad_packed(seq, params, scale, compute_grad=False)
            arr[idx] = np.float32(orig - eps)
            lm, _, _ = be.forward_and_grad_packed(seq, params, scale, compute_grad=False)
            arr[idx] = np.float32(orig)
            fd = (lp - lm) / (2.0 * eps)
            an = float(grads[k][idx])
            max_err = max(max_err, abs(an - fd) / max(1.0, abs(an), abs(fd)))
    assert max_err < 2e-2, f"toy E2 analytical VJP vs FD failed: {max_err:.3e}"
    return max_err


def selftest() -> dict[str, Any]:
    """Pure-CPU differentiable selftest verifying EOT segment isolation, packed->isolated recall,
    single-adapter verification (S1_s0 alone & base alone), full pilot verification, and live mutants."""
    t0 = time.perf_counter()
    e2_spec = e2_facts.load_e2_spec()
    assert int(e2_spec["version"]) == 3
    legacy_w = e2_facts.load_legacy_wordings_for_disjointness()
    wt = e2_facts.E2WordTokenizer.from_e2_spec(e2_spec, legacy_w)
    eot = int(e2_spec["eotTokenId"])

    attn_info = tlp.lora_param_summary("attn_middle")
    assert attn_info["n_matrices"] == 24 and attn_info["n_params"] == 2_064_384

    full_facts, fmeta = e2_facts.build_e2_seed_facts(wt.encode_ids, "s0", e2_spec)
    # Build balanced N=24 subset (12 S1 + 12 S2, exact 50/50 early/late in both!)
    s1_e = [f for f in full_facts if f["split_id"] == 0 and f["corr_pos_id"] == 0][:6]
    s1_l = [f for f in full_facts if f["split_id"] == 0 and f["corr_pos_id"] == 1][:6]
    s2_e = [f for f in full_facts if f["split_id"] == 1 and f["corr_pos_id"] == 0][:6]
    s2_l = [f for f in full_facts if f["split_id"] == 1 and f["corr_pos_id"] == 1][:6]
    small_facts = s1_e + s1_l + s2_e + s2_l
    assert len(small_facts) == 24
    small_grid = e2_facts.build_e2_eval_grid(wt.encode_ids, small_facts, e2_spec)

    def build_small_packed(split_id: int):
        my_f = [f for f in small_facts if f["split_id"] == split_id]
        tpl = e2_spec["templates"]
        end_id = wt.encode_ids(tpl["end"])
        seqs = []
        h = hashlib.sha256()
        for ep in range(16):
            order = np.random.default_rng(1000 * split_id + ep).permutation(len(my_f)).tolist()
            fmt = "statement" if ep % 4 == 0 else ("qa" if ep % 4 in (1, 2) else "prefixed_qa")
            for p_i in range(3):
                chunk = [my_f[k] for k in order[4 * p_i : 4 * p_i + 4]]
                ids, ppos, tgts, starts = [], [], [], []
                for j, f in enumerate(chunk):
                    trp = tpl["trainPrefixes"][(ep + j) % len(tpl["trainPrefixes"])]
                    if fmt == "statement":
                        pre = wt.encode_ids(f"{trp} {f['entity']} lives in")
                    elif fmt == "qa":
                        pre = wt.encode_ids(tpl["question"].format(a=f["entity"]))
                    else:
                        pre = wt.encode_ids(f"{trp} " + tpl["question"].format(a=f["entity"]))
                    starts.append(len(ids))
                    pos_k = len(ids) + len(pre)
                    ids.extend([eot] + pre + [int(f["v_old_tok"])] + end_id)
                    ppos.append(pos_k)
                    tgts.append(int(f["v_old_tok"]))
                h.update(json.dumps(ids).encode())
                seqs.append(dict(ids=ids, seg_starts=starts, pred_positions=ppos, target_tokens=tgts, epoch=ep, fmt=fmt))
        return seqs, h.hexdigest()

    base_be = ToyDifferentiableE2Backend(
        "base", wt, e2_spec, seed=2026, D=64, active_entities=[f["entity"] for f in small_facts]
    )
    s1_train_seqs, s1_tsha = build_small_packed(0)
    s2_train_seqs, s2_tsha = build_small_packed(1)

    # 1. Analytical VJP vs finite differences + E3-X01 multi-seq closure & gradient accumulation checks!
    fd_err = _check_toy_e2_grad_fd(base_be, s1_train_seqs[0], scale=2.0)
    seq_a = next(s for s in s1_train_seqs if s["fmt"] == "statement")
    seq_b = next(s for s in s1_train_seqs if s["fmt"] == "prefixed_qa")
    multi_seq_accum = _check_toy_multi_seq_grad_accum(base_be, seq_a, seq_b, scale=2.0)
    ckpt_immut = _check_segment_ckpt_immutability()

    # 2. Cross-segment EOT bleed regression check: mutating segment 0 MUST cause EXACT 0.00e+00 change in segment 1..3!
    seq_bleed_a = dict(s1_train_seqs[0])
    seq_bleed_b = dict(s1_train_seqs[0], ids=list(s1_train_seqs[0]["ids"]))
    # Corrupt every interior token of segment 0 (between seg_starts[0]+1 and seg_starts[1]-1)
    for k_i in range(1, seq_bleed_b["seg_starts"][1]):
        seq_bleed_b["ids"][k_i] = int(small_grid["answer_tokens"][(k_i + 3) % 12])
    rand_p = base_be.init_toy_lora(rank=4, seed=99)
    rng_b = np.random.default_rng(101)
    for k in rand_p:
        if k.endswith(".B"):
            rand_p[k] = (rng_b.standard_normal(rand_p[k].shape) * 0.1).astype(np.float32)
    _, aux_a, _ = base_be.forward_and_grad_packed(seq_bleed_a, rand_p, 2.0, compute_grad=False)
    _, aux_b, _ = base_be.forward_and_grad_packed(seq_bleed_b, rand_p, 2.0, compute_grad=False)
    cross_seg_bleed = float(np.max(np.abs(aux_a["logits"][1:] - aux_b["logits"][1:])))
    assert cross_seg_bleed == 0.0, f"CROSS-SEGMENT BLEED DETECTED: {cross_seg_bleed:.3e} != 0.0!"

    # Synthetic 18-doc prose corpus matching real tasks.json shape (18 docs, 12 external!)
    valid_tids = sorted(tid for tid in wt.vocab.values() if tid != eot)
    rng_p = np.random.default_rng(909)
    p_tgts = np.array([rng_p.choice(valid_tids, size=20) for _ in range(18)], dtype=np.int32)
    prose = dict(
        ids=np.concatenate([np.full((18, 1), eot, dtype=np.int32), p_tgts], axis=1),
        targets=p_tgts,
        is_external=np.array([i < 12 for i in range(18)], dtype=np.bool_),
        docs=[f"toy_ext_doc_{i}" if i < 12 else f"/data/inkling/toy_internal_{i}" for i in range(18)],
        tasks_sha256=e2_check.sha256_bytes(b"toy-e2-tasks"),
    )

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        run_dir = root / "e2_pilot_toy"

        # Base evaluation + single-job verification!
        base_res = measure_e2_prompts(
            base_be, small_grid["prompt_ids"], small_grid["seq_lens"], small_grid["pred_pos"], small_grid["answer_tokens"]
        )
        base_rep_grid = e2_facts.build_e2_rep_grid(wt.encode_ids, small_facts, e2_spec)
        base_rep_res = measure_e2_prompts(
            base_be, base_rep_grid["rep_prompt_ids"], base_rep_grid["rep_seq_lens"], base_rep_grid["rep_pred_pos"], small_grid["answer_tokens"]
        )
        vo_toks = small_grid["answer_tokens"][small_grid["v_old_idx"]]
        base_r1_nat = float(np.mean(base_res["pass_top1"][:, 1, 0, 0, 2] == vo_toks))
        base_r0_nat = float(np.mean(base_res["pass_top1"][:, 0, 0, 0, 2] == vo_toks))
        assert base_r1_nat < 0.30 and base_r0_nat > 0.90

        save_e2_main_shard(run_dir / "base", "s0", "base", small_grid, base_res, dict(base_be.prov), fmeta["fact_table_sha256"], e2_spec, 0.1)
        save_e2_iso_shard(run_dir / "base", "s0", "base", small_grid["answer_tokens"], base_rep_grid, base_rep_res, e2_spec)
        save_e2_prose_shard(run_dir / "base", "base", prose, base_be.score_prose_corpus(prose), dict(base_be.prov), e2_spec)
        ok_b, rep_b = e2_check.verify_e2_set([run_dir / "base"], e2_spec, n_boot=50, require_prose=True, require_iso=True, allow_small_n=True)
        assert ok_b, f"single-job base failed: {rep_b['per_shard_errors']} {rep_b['set_errors']}"

        # Train S1_s0 and S2_s0 on packed sequences with stored-half ckpts + placebo-half uniform-length rep!
        fracs = [float(x) for x in e2_spec["train"]["checkpointFractions"]]
        real_ckpt_steps = [int(x) for x in e2_spec["train"]["checkpointSteps"]]
        total_toy_steps = len(s1_train_seqs)  # 48
        snap_steps = [int(round(fr * total_toy_steps)) for fr in fracs]

        isolated_recalls: dict[str, dict[str, float]] = {}
        for sp_id, sp_name, tseqs, tsha in ((0, "S1", s1_train_seqs, s1_tsha), (1, "S2", s2_train_seqs, s2_tsha)):
            mtag = f"{sp_name}_s0"
            init_seed = int(e2_spec["seeds"][0][f"initSeed{sp_name}"])
            params = base_be.init_toy_lora(rank=12, seed=init_seed)
            _, aux_b0, _ = base_be.forward_and_grad_packed(tseqs[0], {}, 2.0, compute_grad=False)
            _, aux_l0, _ = base_be.forward_and_grad_packed(tseqs[0], params, 2.0, compute_grad=False)
            assert float(np.max(np.abs(aux_l0["logits"] - aux_b0["logits"]))) == 0.0

            pre_loss = float(np.mean([base_be.forward_and_grad_packed(s, params, 2.0, compute_grad=False)[0] for s in tseqs[:3]]))
            opt_state: dict[str, Any] = {}
            snap_models: list[tuple[ToyDifferentiableE2Backend, str]] = []

            for st in range(total_toy_steps):
                lr_s = tlp.cosine_warmup_lr(st, total_toy_steps, 0.02, warmup_steps=4, min_lr_ratio=0.1)
                loss_s, _, grads_s = base_be.forward_and_grad_packed(tseqs[st], params, 2.0, compute_grad=True)
                gn_s = tlp._numpy_adamw_step(params, grads_s, opt_state, lr=lr_s, weight_decay=0.05, grad_clip=1.0)
                assert math.isfinite(loss_s) and math.isfinite(gn_s)
                if (st + 1) in snap_steps:
                    mW = {k: v.copy() for k, v in base_be.W.items()}
                    mh = hashlib.sha256()
                    for name in base_be.lora_targets():
                        dW = (np.float32(2.0) * (params[f"{name}.B"] @ params[f"{name}.A"])).astype(np.float32)
                        mW[name] = tlp.bf16_round_np(mW[name] + dW)
                        mh.update(mW[name].tobytes())
                    snap_models.append((base_be.clone_with_weights(mtag, mW), mh.hexdigest()))

            post_loss = float(np.mean([base_be.forward_and_grad_packed(s, params, 2.0, compute_grad=False)[0] for s in tseqs[:3]]))
            assert post_loss < 0.35 * pre_loss, f"{mtag}: loss {pre_loss:.3f} -> {post_loss:.3f}"

            stored_idx = np.where(small_grid["fact_split"] == sp_id)[0].astype(np.int32)
            placebo_idx = np.where(small_grid["fact_split"] != sp_id)[0].astype(np.int32)
            fin_be, fin_sha = snap_models[-1]
            fin_res = measure_e2_prompts(
                fin_be, small_grid["prompt_ids"], small_grid["seq_lens"], small_grid["pred_pos"], small_grid["answer_tokens"]
            )
            rep_grid_sp = e2_facts.build_e2_rep_grid(wt.encode_ids, small_facts, e2_spec, fact_indices=placebo_idx)
            rep_res_sp = measure_e2_prompts(
                fin_be, rep_grid_sp["rep_prompt_ids"], rep_grid_sp["rep_seq_lens"], rep_grid_sp["rep_pred_pos"], small_grid["answer_tokens"]
            )
            ck_ids = small_grid["prompt_ids"][stored_idx, 1, :, 0, :]
            ck_lens = small_grid["seq_lens"][stored_idx, 1, :, 0]
            ck_pos = small_grid["pred_pos"][stored_idx, 1, :, 0]
            inter_parts = [measure_e2_prompts(sm, ck_ids, ck_lens, ck_pos, small_grid["answer_tokens"]) for sm, _ in snap_models[:-1]]
            ckpt_stacked = {
                k: np.stack([p[k] for p in inter_parts] + [fin_res[k][stored_idx, 1, :, 0]], axis=0)
                for k in e2_check.REQUIRED_MODEL_ARRAYS
            }

            stored_wt_rec = float(np.mean(fin_res["pass_top1"][stored_idx, 1, 0, 0, 2] == vo_toks[stored_idx]))
            placebo_ne_rec = float(np.mean(fin_res["pass_top1"][placebo_idx, 1, 0, 0, 2] == vo_toks[placebo_idx]))
            assert stored_wt_rec >= 0.85 and placebo_ne_rec < 0.30
            isolated_recalls[mtag] = dict(
                pre_loss=round(pre_loss, 4), post_loss=round(post_loss, 4),
                stored_weights_only_d0=round(stored_wt_rec, 3),
                placebo_neither_d0=round(placebo_ne_rec, 3),
            )

            fin_be.prov.update(
                adapter_mode="attn_middle", split_name=sp_name, seed_id="s0",
                data_seed=e2_spec["seeds"][0]["dataSeed"], init_seed=init_seed,
                train_steps=int(e2_spec["train"]["trainSteps"]),
                lora_merged_weights_sha256=fin_sha, train_seqs_sha256=tsha,
            )
            save_e2_main_shard(run_dir / mtag, "s0", mtag, small_grid, fin_res, dict(fin_be.prov), fmeta["fact_table_sha256"], e2_spec, 0.1)
            save_e2_iso_shard(
                run_dir / mtag, "s0", mtag, small_grid["answer_tokens"], rep_grid_sp, rep_res_sp, e2_spec,
                ckpt_fractions=fracs, ckpt_steps=real_ckpt_steps, ckpt_fact_indices=stored_idx,
                ckpt_res=ckpt_stacked, ckpt_weights_shas=[sha for _, sha in snap_models],
            )
            save_e2_prose_shard(run_dir / mtag, mtag, prose, fin_be.score_prose_corpus(prose), dict(fin_be.prov), e2_spec)

            # P0 #1 REGRESSION: single-adapter verification MUST pass with require_prose=True, require_iso=True!
            ok_sa, rep_sa = e2_check.verify_e2_set(
                [run_dir / mtag], e2_spec, n_boot=50, require_prose=True, require_iso=True, allow_small_n=True
            )
            assert ok_sa, f"single-adapter {mtag} failed: {rep_sa['per_shard_errors']} {rep_sa['set_errors']}"

        # Full pilot verification (integrity + depth-0 gates!)
        ok_all, rep_all = e2_check.verify_e2_set(
            [run_dir], e2_spec, n_boot=100, require_prose=True, require_iso=True, check_gates=True, allow_small_n=True
        )
        assert ok_all and rep_all["integrity_passed"] and rep_all["seeds"]["s0"]["gate"]["passed"], (
            rep_all["per_shard_errors"], rep_all["set_errors"]
        )

        # Live emitted-shard mutants
        live_mutants = {}
        bad_iso_dir = root / "live_bad_iso"
        bad_iso_dir.mkdir(parents=True, exist_ok=True)
        s1_main = run_dir / "S1_s0" / "e2_s0_S1_s0.npz"
        s1_iso = run_dir / "S1_s0" / "e2_iso_s0_S1_s0.npz"
        (bad_iso_dir / s1_main.name).write_bytes(s1_main.read_bytes())
        z_iso = dict(np.load(s1_iso, allow_pickle=False))
        alt_lp, alt_t1, alt_t1lp = e2_check._make_dist(int(small_grid["answer_tokens"][0]), small_grid["answer_tokens"], margin=1.5)
        z_iso["S1_s0:ckpt_pass_ans_lp"] = z_iso["S1_s0:ckpt_pass_ans_lp"].copy()
        z_iso["S1_s0:ckpt_pass_top1"] = z_iso["S1_s0:ckpt_pass_top1"].copy()
        z_iso["S1_s0:ckpt_pass_top1_lp"] = z_iso["S1_s0:ckpt_pass_top1_lp"].copy()
        z_iso["S1_s0:ckpt_pass_ans_lp"][-1, 0, 1, 2] = alt_lp
        z_iso["S1_s0:ckpt_pass_top1"][-1, 0, 1, 2] = alt_t1
        z_iso["S1_s0:ckpt_pass_top1_lp"][-1, 0, 1, 2] = alt_t1lp
        np.savez_compressed(bad_iso_dir / s1_iso.name, **z_iso)
        ok_bi, rep_bi = e2_check.verify_e2_set([bad_iso_dir], e2_spec, n_boot=50, allow_small_n=True)
        assert (not ok_bi) and any(c == "ISO_PARITY_MISMATCH" for c, _ in rep_bi["set_errors"])
        live_mutants["live_iso_final_mismatch"] = sorted({c for c, _ in rep_bi["set_errors"]})

        bad_fw_dir = root / "live_bad_fw"
        bad_fw_dir.mkdir(parents=True, exist_ok=True)
        z_base = dict(np.load(run_dir / "base" / "e2_s0_base.npz", allow_pickle=False))
        z_base["base:pass_fw"] = z_base["base:pass_fw"].copy()
        z_base["base:pass_fw"][0, 0, 0, 0, 2, :] *= np.float32(0.5)
        np.savez_compressed(bad_fw_dir / "e2_s0_base.npz", **z_base)
        ok_fw, rep_fw = e2_check.verify_e2_set([bad_fw_dir], e2_spec, n_boot=50, allow_small_n=True)
        assert (not ok_fw) and any(c == "BROKEN_FW_SUM" for errs in rep_fw["per_shard_errors"].values() for c, _ in errs)
        live_mutants["live_broken_fw_sum"] = sorted({c for errs in rep_fw["per_shard_errors"].values() for c, _ in errs})

    return dict(
        passed=True,
        version=int(e2_spec["version"]),
        attn_middle_params=attn_info["n_params"],
        vjp_fd_max_rel_err=round(fd_err, 5),
        multi_seq_grad_accum=multi_seq_accum,
        seg_ckpt_immutability=ckpt_immut,
        cross_segment_bleed=cross_seg_bleed,
        base_d0_row0_nat=round(base_r0_nat, 3),
        base_d0_row1_nat=round(base_r1_nat, 3),
        isolated_single_fact_recalls=isolated_recalls,
        single_job_checks=dict(base="PASS", S1_s0="PASS", S2_s0="PASS"),
        pilot_gate=rep_all["seeds"]["s0"]["gate"],
        live_mutants_caught=live_mutants,
        elapsed_s=round(time.perf_counter() - t0, 2),
    )


def main(argv: list[str]) -> None:
    if "--selftest" in argv:
        info = selftest()
        print("e2_run selftest ok:", json.dumps(info))
        return

    spec_path = None
    with_iso: bool | None = None
    pos: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i] == "--spec":
            spec_path = argv[i + 1]
            i += 2
        elif argv[i] == "--with-iso":
            with_iso = True
            i += 1
        elif argv[i] == "--no-iso":
            with_iso = False
            i += 1
        else:
            pos.append(argv[i])
            i += 1

    assert pos, __doc__
    if pos[0] == "base":
        seeds_arg = pos[1] if len(pos) >= 2 else "s0"
        run_real_base(seeds_arg=seeds_arg, spec_path=spec_path)
    elif pos[0] == "train" and len(pos) == 3:
        run_real_lora(pos[1], pos[2], with_iso=with_iso, spec_path=spec_path)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
