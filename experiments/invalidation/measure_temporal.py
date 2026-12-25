#!/usr/bin/env python3
"""Dual-Regime Temporal-Refresh Bank runner for Inkling 2 Mini (Pass 3 visits 30..41 jointly).

Captures all three causal regimes discovered in r1581 across 128 paired counterfactual passages
per wording (`colors`, `bosses` in dev; `cities` in isolated holdout):
  - Regime 1 — `age_joint` (visits 30..41 jointly, all 16 bitmasks 0..15):
      bit c == 1 substitutes `own m2` for `own m3` on channel c in {q, k, v, mlp}.
      Exact two-endpoint conservation: mask 0 == nat_p3 AND mask 15 == nat_p2 within parityTol.
  - Regime 2 — `cf_m2_joint` (visits 30..41 jointly, all 16 bitmasks 0..15):
      bit c == 1 substitutes `partner m2` for `own m3` on channel c in {q, k, v, mlp}.
      Exact endpoint conservation: mask 0 == nat_p3 within parityTol.
  - 4 Scalar Anchors:
      ["age_m2_m3", "age_m3_m2", "src_h11_h29", "src_h23_h17"]
      Reuses `h35_m2` (from `age_joint` mask 15) for `age_m2_m3` and `h35_nat` for `age_m3_m2`,
      saving 12 layer-passes/batch with exact algebraic identity.
  - 3-Column Log-Prob Scoring `[orig_ans, flip_ans, q1_ans]` for EVERY pass and arm so error
      anatomy (`FLIP_ANS` vs `Q1_ANS` vs `OTHER`) is directly recoverable from the shard.
  - Independent Controller-Name Channel Probe (`B=2` on pair 0):
      Patches `own m2` for `own m3` across visits 30..41 strictly by controller name
      (`attn`, `k`, `v`, `mlp`) intercepting `self.m.gate` — structurally catching any
      channel-index or layout swap in `age_joint`.

Contiguous `(layer, channel)` Metal layout optimization (from r1588):
  - In `prefix_through_pass3`, `m2` and `m3` are transposed ONCE into physical row-contiguous
    `[12, 4, B, T, D]` buffers (`mx.contiguous(mx.transpose(m.reshape(B, T, 12, 4, D), (2, 3, 0, 1, 4)))`).
  - Each `m_lc[l, c]` is a 100% contiguous `[B, T, D]` (~37 MB max) view — zero strided gather
    across 1.78 GB and zero 12-layer message clones.
  - `mx.set_cache_limit(2 << 30)`, `self.m.last.clear()` after every `mx.eval(h)`, and freeing
    `cache` (`m2_lc`, `m3_lc`, activations) BEFORE ONE batched `score_q2_hidden()` call (`chunk=512` padded).

Usage:
  measure_temporal.py --selftest
  measure_temporal.py [--spec SPEC.json] (pilot | bank) [WORDING...]
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pairs as pairs_mod  # noqa: E402

SCHEMA = "invalidation-temporal/1"
D_INKLING = 2304
CONTROLLER_TO_SLOT = {"attn": 0, "k": 1, "v": 2, "mlp": 3}
SCORE_COLUMNS: tuple[str, ...] = ("orig_ans", "flip_ans", "q1_ans")
ANCHOR_NAMES: tuple[str, ...] = ("age_m2_m3", "age_m3_m2", "src_h11_h29", "src_h23_h17")
ANCHOR_INDEX = {name: i for i, name in enumerate(ANCHOR_NAMES)}

REQUIRED_INPUT_ARRAYS: tuple[str, ...] = (
    "orig_ids",
    "flip_ids",
    "seq_lens",
    "fact_pos",
    "q1_pred_pos",
    "q2_pred_pos",
    "orig_ans",
    "flip_ans",
    "q1_ans",
    "depths",
)

REQUIRED_CKPT_ARRAYS: tuple[str, ...] = (
    "pass_lp",
    "pass_top1",
    "self_patch_lp",
    "self_patch_top1",
    "age_lp",
    "age_top1",
    "age_nll",
    "cfm2_lp",
    "cfm2_top1",
    "cfm2_nll",
    "anchor_lp",
    "anchor_top1",
    "probe_nat_p2_lp",
    "probe_nat_p3_lp",
    "probe_self_lp",
    "probe_cached_age_lp",
    "probe_ctrl_age_lp",
)

# Exact layer-pass count per main batch:
#   prefix_through_pass3: 6 (pre) + 12 (P1) + 6 (Coda1) + 12 (P2) + 6 (Coda2) + 12 (P3) + 6 (Coda3) = 60
#   src_h11_h29 + src_h23_h17: 2 * 18 = 36
#   self_patch: 18
#   age_joint (16 masks): 16 * 18 = 288
#   age_m2_m3 (reuses h35_m2) + age_m3_m2 (reuses h35_nat): 2 * 12 = 24  (saves 12 layer-passes/batch!)
#   cf_m2_joint (16 masks): 16 * 18 = 288
LAYER_PASSES_PER_BATCH = 60 + 36 + 18 + 288 + 24 + 288  # = 714


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


# --------------------------------------------------------------------------- pair packing (EOT coords)
def pack_pairs_with_eot(pair_rows: list[dict], eot: int, max_seq_len: int) -> dict[str, np.ndarray]:
    """Prepend EOT to every (orig, flip) pair and validate every coordinate invariant in EOT space."""
    n = len(pair_rows)
    assert n >= 1, "need at least one pair"
    max_t = max(len(p["orig_ids"]) + 1 for p in pair_rows)
    assert max_t < max_seq_len, f"max_t={max_t} >= maxSeqLen={max_seq_len}"

    orig_ids = np.full((n, max_t), -1, dtype=np.int32)
    flip_ids = np.full((n, max_t), -1, dtype=np.int32)
    seq_lens = np.zeros(n, dtype=np.int32)
    fact_pos = np.zeros((n, 2), dtype=np.int32)
    q1_pred_pos = np.zeros(n, dtype=np.int32)
    q2_pred_pos = np.zeros(n, dtype=np.int32)
    orig_ans = np.zeros(n, dtype=np.int32)
    flip_ans = np.zeros(n, dtype=np.int32)
    q1_ans = np.zeros(n, dtype=np.int32)
    depths = np.zeros(n, dtype=np.int32)

    for i, p in enumerate(pair_rows):
        o = [eot] + list(p["orig_ids"])
        f = [eot] + list(p["flip_ids"])
        L = len(o)
        assert L == len(f) and L < max_seq_len
        orig_ids[i, :L] = o
        flip_ids[i, :L] = f
        seq_lens[i] = L

        # Raw index r shifts to r + 1 after prepending EOT.
        # seq[scored[k]] is the immediately preceding prompt token (prediction site),
        # and seq[scored[k] + 1] is the answer token itself.
        f0, f1 = p["fact_pos"][0] + 1, p["fact_pos"][1] + 1
        p1, p2 = p["scored"][0], p["scored"][1]
        oa, fa, q1a = int(p["orig_ans"]), int(p["flip_ans"]), int(p["q1_ans"])

        assert o[0] == eot and f[0] == eot
        assert o[p2] == f[p2], "Q2 prediction site token must match between orig and flip"
        assert o[p2 + 1] == oa and f[p2 + 1] == fa and oa != fa
        assert o[p1 + 1] == f[p1 + 1] == q1a
        assert q1a != oa and q1a != fa
        assert o[f0] == oa and f[f0] == fa and o[f1] == fa and f[f1] == oa
        assert 0 < f0 < p1 and 0 < f1 < p1 and p1 + 1 < p2 < L - 1 and f0 != f1

        fact_pos[i] = [f0, f1]
        q1_pred_pos[i] = p1
        q2_pred_pos[i] = p2
        orig_ans[i] = oa
        flip_ans[i] = fa
        q1_ans[i] = q1a
        depths[i] = int(p["depth"])

    return dict(
        orig_ids=orig_ids,
        flip_ids=flip_ids,
        seq_lens=seq_lens,
        fact_pos=fact_pos,
        q1_pred_pos=q1_pred_pos,
        q2_pred_pos=q2_pred_pos,
        orig_ans=orig_ans,
        flip_ans=flip_ans,
        q1_ans=q1_ans,
        depths=depths,
    )


def iter_pair_batches(pair_rows: list[dict], max_tokens: int):
    """Yield (pair_indices, T_with_eot) batches with identical sequence length and B*T <= max_tokens."""
    by_len: dict[int, list[int]] = {}
    for i, p in enumerate(pair_rows):
        by_len.setdefault(len(p["orig_ids"]), []).append(i)
    for raw_len in sorted(by_len):
        T = raw_len + 1
        max_pairs = max(1, (max_tokens // T) // 2)
        idxs = by_len[raw_len]
        for a in range(0, len(idxs), max_pairs):
            yield idxs[a:a + max_pairs], T


# --------------------------------------------------------------------------- MLX Inkling backend
class MlxInklingBackend:
    """Contiguous-(layer,channel) Inkling 2 Mini backend built on unmodified lib/inkling/{binkle.py,inkrun.py}."""

    def __init__(self, ckpt_name: str, weights_dir: str):
        ink_dir = HERE / "inkling"
        if not ink_dir.exists():
            ink_dir = HERE.parent.parent / "lib" / "inkling"
        assert ink_dir.exists(), f"lib/inkling not found at {ink_dir}"
        if str(ink_dir) not in sys.path:
            sys.path.insert(0, str(ink_dir))

        import binkle  # type: ignore
        import inkrun  # type: ignore
        import mlx.core as mx  # type: ignore
        from paired import checkpoint_provenance, sha  # type: ignore

        self.binkle = binkle
        self.inkrun = inkrun
        self.mx = mx
        self.D = binkle.D

        pin = json.loads((ink_dir / "pinned.json").read_bytes())
        prev_w = os.environ.get("WEIGHTS")
        os.environ["WEIGHTS"] = weights_dir
        try:
            if ckpt_name in pin:
                self.m, prov = binkle.load(ckpt_name)
            else:
                w, ck = checkpoint_provenance(Path(weights_dir))
                runner = sha(Path(inkrun.__file__).read_bytes())
                assert runner == pin["runner_sha256"]
                self.m = binkle.Batched(binkle.Mapped(w))
                prov = dict(checkpoint=ck, runner_sha256=runner, lib_sha256=sha(Path(binkle.__file__).read_bytes()))
        finally:
            if prev_w is not None:
                os.environ["WEIGHTS"] = prev_w

        # Hold layers 6..23 packed in RAM; stream layers 0..5 per batch.
        packed = self.m.packed
        self.m.held = {}

        def keep(i):
            if i < 6:
                return packed(i)
            if i not in self.m.held:
                self.m.held[i] = packed(i)
            return self.m.held[i]

        self.m.packed = keep
        # Recycle large transient buffers cleanly; clear_cache() still flushes between batches.
        mx.set_cache_limit(2 << 30)
        self.max_tokens = int(self.m.chunk)
        self.prov = dict(
            name=ckpt_name,
            weights_header_sha256=prov["checkpoint"]["weights_header_sha256"],
            weights_bytes=prov["checkpoint"]["weights_bytes"],
            config_sha256=prov["checkpoint"]["config_sha256"],
            tokenizer_sha256=prov["checkpoint"]["tokenizer_sha256"],
            runner_sha256=prov["runner_sha256"],
            lib_sha256=prov["lib_sha256"],
            mlx=mx.__version__,
        )

    def _run_layers(self, layers, v0: int, h, blocks, msgs):
        mx = self.mx
        msgs_callable = callable(msgs)
        for j, i in enumerate(layers):
            v = v0 + j
            if msgs is None:
                m_layer = None
            elif msgs_callable:
                m_layer = msgs(i - 6)
            else:
                m_layer = msgs[:, i - 6]
            h, blocks = self.m.layer(i, h, blocks, m_layer, {}, None, v)
            mx.eval(h)
            # binkle.Batched.moe caches per-layer outputs in self.m.last for self.plan edits;
            # clearing drops up to ~890 MB of dead tensors.
            self.m.last.clear()
            del m_layer
        return h, blocks

    def _run_layers_lc(self, layers, v0: int, h, blocks, m_lc, bt: int):
        """Run layers using contiguous [12, 4, B, T, D] message bank (zero strided gathers)."""
        mx = self.mx
        for j, i in enumerate(layers):
            v = v0 + j
            l = i - 6
            m_layer = mx.stack([m_lc[l, c] for c in range(4)], axis=2).reshape(bt, 4, self.D)
            h, blocks = self.m.layer(i, h, blocks, m_layer, {}, None, v)
            mx.eval(h)
            self.m.last.clear()
            del m_layer
        return h, blocks

    def _messages_raw(self, a, b):
        """Unoptimized [B*T, 12, 4, D] message bank (used ONLY for B=2 independent controller probe)."""
        mx = self.mx
        bank = self.binkle.rms(mx.stack([a, b], axis=-2))
        wts = mx.softmax((bank @ self.m.msg_queries.reshape(-1, self.D).T) * (self.D ** -0.5), axis=-2)
        m = (mx.swapaxes(wts, -1, -2) @ bank).reshape(-1, 12, 4, self.D)
        mx.eval(m)
        del bank, wts
        return m

    def _messages_lc(self, a, b, B: int, T: int):
        """Compute cross-pass messages and materialize ONCE in row-contiguous [12, 4, B, T, D] layout."""
        mx = self.mx
        bank = self.binkle.rms(mx.stack([a, b], axis=-2))
        wts = mx.softmax((bank @ self.m.msg_queries.reshape(-1, self.D).T) * (self.D ** -0.5), axis=-2)
        m = (mx.swapaxes(wts, -1, -2) @ bank).reshape(B, T, 12, 4, self.D)
        m_t = mx.transpose(m, (2, 3, 0, 1, 4))
        m_lc = mx.contiguous(m_t) if hasattr(mx, "contiguous") else mx.array(m_t)
        mx.eval(m_lc)
        del bank, wts, m, m_t
        return m_lc

    def _coda(self, emb, h5, a, b):
        h, bl = self._run_layers(range(18, 24), 42, b, [emb, h5, a], None)
        fin = self.m.final(dict(blocks=bl, h=h))
        del h, bl
        return fin

    def prefix_through_pass3(self, seqs: list[list[int]]) -> dict:
        B, T = len(seqs), len(seqs[0])
        bt = B * T
        assert T < 1024 and bt <= self.max_tokens
        self.m.B = B
        self.m.last = {}
        emb_in = self.m.embed(np.concatenate([np.asarray(q, dtype=np.int32) for q in seqs]))
        h5, bl = self._run_layers(range(6), 0, emb_in, [], None)
        (emb,) = bl
        del emb_in, bl

        h11, _ = self._run_layers(range(6, 12), 6, h5, [emb], None)
        h17, _ = self._run_layers(range(12, 18), 12, h11, [emb, h5], None)
        fin_p1 = self._coda(emb, h5, h11, h17)
        m2_lc = self._messages_lc(h11, h17, B, T)

        h23, _ = self._run_layers_lc(range(6, 12), 18, h5, [emb], m2_lc, bt)
        h29, _ = self._run_layers_lc(range(12, 18), 24, h23, [emb, h5], m2_lc, bt)
        fin_p2 = self._coda(emb, h5, h23, h29)
        m3_lc = self._messages_lc(h23, h29, B, T)

        h35_nat, _ = self._run_layers_lc(range(6, 12), 30, h5, [emb], m3_lc, bt)
        h41_nat, _ = self._run_layers_lc(range(12, 18), 36, h35_nat, [emb, h5], m3_lc, bt)
        fin_p3 = self._coda(emb, h5, h35_nat, h41_nat)
        del h41_nat

        return dict(
            B=B,
            T=T,
            emb=emb,
            h5=h5,
            h11=h11,
            h17=h17,
            h23=h23,
            h29=h29,
            m2_lc=m2_lc,
            m3_lc=m3_lc,
            h35_nat=h35_nat,
            fin_p1=fin_p1,
            fin_p2=fin_p2,
            fin_p3=fin_p3,
        )

    def make_partner_index(self, B: int):
        assert B % 2 == 0, f"paired batch size B={B} must be even"
        return self.mx.array(np.array([r ^ 1 for r in range(B)], dtype=np.int32))

    def _assemble_layer_lc(
        self,
        m_base_lc,
        m_src_lc,
        layer_offset: int,
        mask: int,
        partner_idx,
        swap_src: bool,
        bt: int,
    ):
        """Assemble single-layer [B*T, 4, D] messages (~148 MB) from contiguous [12, 4, B, T, D] banks."""
        mx = self.mx
        ch = []
        for c in range(4):
            if (mask >> c) & 1:
                sl = m_src_lc[layer_offset, c]  # 100% contiguous [B, T, D] (~37 MB)
                ch.append(sl[partner_idx] if swap_src else sl)
            else:
                ch.append(m_base_lc[layer_offset, c])  # 100% contiguous [B, T, D] (~37 MB)
        return mx.stack(ch, axis=2).reshape(bt, 4, self.D)

    def run_pass3_joint_masked(
        self,
        cache: dict,
        m_base_lc,
        m_src_lc,
        partner_idx,
        mask: int,
        swap_src: bool = False,
        return_h35: bool = False,
    ):
        """Run Pass 3 (visits 30..41 + Coda) patching all 12 layers jointly from contiguous [12, 4, B, T, D] banks.

        Always executes `_assemble_layer_lc` (even for mask=0, mask=15, and self_patch) with NO shortcut so
        both endpoint conservation laws genuinely exercise the masked execution path.
        """
        mx = self.mx
        B, T = cache["B"], cache["T"]
        bt = B * T
        self.m.B = B
        self.m.last = {}
        emb, h5 = cache["emb"], cache["h5"]

        h, blocks = h5, [emb]
        for j, i in enumerate(range(6, 12)):
            m_layer = self._assemble_layer_lc(m_base_lc, m_src_lc, i - 6, mask, partner_idx, swap_src, bt)
            h, blocks = self.m.layer(i, h, blocks, m_layer, {}, None, 30 + j)
            mx.eval(h)
            self.m.last.clear()
            del m_layer
        h35 = h

        h, blocks = h35, [emb, h5]
        for j, i in enumerate(range(12, 18)):
            m_layer = self._assemble_layer_lc(m_base_lc, m_src_lc, i - 6, mask, partner_idx, swap_src, bt)
            h, blocks = self.m.layer(i, h, blocks, m_layer, {}, None, 36 + j)
            mx.eval(h)
            self.m.last.clear()
            del m_layer
        h41 = h

        fin = self._coda(emb, h5, h35, h41)
        del h41
        if return_h35:
            return fin, h35
        del h35
        return fin

    def run_pass3_from_h35_lc(self, cache: dict, h35_in, m_3b_lc):
        """Run Pass 3B (visits 36..41) + Coda reusing cached h35_in (into BOTH 3B and Coda AttnRes)."""
        B, T = cache["B"], cache["T"]
        self.m.B = B
        self.m.last = {}
        emb, h5 = cache["emb"], cache["h5"]
        h41, _ = self._run_layers_lc(range(12, 18), 36, h35_in, [emb, h5], m_3b_lc, B * T)
        fin = self._coda(emb, h5, h35_in, h41)
        del h41
        return fin

    def run_pass3_computed_src(self, cache: dict, a, b):
        """Run Pass 3 (visits 30..41 + Coda) with per-layer computed messages from (a, b) (~76 MB)."""
        mx = self.mx
        self.m.B = cache["B"]
        self.m.last = {}
        emb, h5 = cache["emb"], cache["h5"]
        bank = self.binkle.rms(mx.stack([a, b], axis=-2))
        wts = mx.softmax((bank @ self.m.msg_queries.reshape(-1, self.D).T) * (self.D ** -0.5), axis=-2)
        wts_layers = wts.reshape(-1, 2, 12, 4)
        mx.eval(bank, wts_layers)

        def get_layer(l: int):
            return mx.swapaxes(wts_layers[:, :, l, :], -1, -2) @ bank

        h35, _ = self._run_layers(range(6, 12), 30, h5, [emb], get_layer)
        h41, _ = self._run_layers(range(12, 18), 36, h35, [emb, h5], get_layer)
        fin = self._coda(emb, h5, h35, h41)
        del bank, wts, wts_layers, h35, h41
        return fin

    def run_controller_channel_probe(self, cache: dict, controller_kind: str, m2_raw, m3_raw):
        """Independent single-channel age_joint probe patching strictly by controller name ('attn','k','v','mlp').

        Never invokes `_assemble_layer_lc`, `m_lc`, or bitmask arithmetic; intercepts `self.m.gate` by
        controller name across visits 30..41 so any channel-index or layout swap in `age_joint` is caught.
        """
        assert controller_kind in CONTROLLER_TO_SLOT, f"unknown controller_kind: {controller_kind!r}"
        target_slot = CONTROLLER_TO_SLOT[controller_kind]
        self.m.B = cache["B"]
        self.m.last = {}
        emb, h5 = cache["emb"], cache["h5"]
        orig_gate = self.m.gate

        def run_half_by_controller_name(layers, v0: int, h, blocks):
            mx = self.mx
            for j, i in enumerate(layers):
                v = v0 + j
                m2_for_ctrl = m2_raw[:, i - 6, target_slot]

                def gate_override(w, kind, x, m, _m2=m2_for_ctrl):
                    if kind == controller_kind:
                        return orig_gate(w, kind, x, _m2)
                    return orig_gate(w, kind, x, m)

                self.m.gate = gate_override
                try:
                    h, blocks = self.m.layer(i, h, blocks, m3_raw[:, i - 6], {}, None, v)
                    mx.eval(h)
                    self.m.last.clear()
                finally:
                    del self.m.gate
            return h, blocks

        h35, _ = run_half_by_controller_name(range(6, 12), 30, h5, [emb])
        h41, _ = run_half_by_controller_name(range(12, 18), 36, h35, [emb, h5])
        fin = self._coda(emb, h5, h35, h41)
        del h35, h41
        return fin

    def extract_q2_hidden(self, fin, q2_pos: np.ndarray, T: int):
        """Slice ONLY the [B, D] Q2 prediction-site hidden states (~0.58 MB max) and detach fin."""
        mx = self.mx
        B = len(q2_pos)
        at = mx.array(np.array([r * T + int(q2_pos[r]) for r in range(B)], dtype=np.int32))
        y = fin[at]
        mx.eval(y)
        return y

    def score_q2_hidden(
        self,
        hiddens: list,
        orig_ans: np.ndarray,
        flip_ans: np.ndarray,
        q1_ans: np.ndarray,
        chunk: int = 512,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Score K blocks of [B, D] Q2 hidden states on [orig_ans, flip_ans, q1_ans] with ONE unembed FP32 cast."""
        mx = self.mx
        K = len(hiddens)
        assert K >= 1
        B = int(hiddens[0].shape[0])
        assert len(orig_ans) == B and len(flip_ans) == B and len(q1_ans) == B

        y_all = hiddens[0] if K == 1 else mx.concatenate(hiddens, axis=0)
        mx.eval(y_all)
        n_total = K * B
        oa_all = np.tile(np.asarray(orig_ans, dtype=np.int32), K)
        fa_all = np.tile(np.asarray(flip_ans, dtype=np.int32), K)
        q1_all = np.tile(np.asarray(q1_ans, dtype=np.int32), K)

        # Cast unembed (200,058 x 2,304 -> 1.844 GB) to FP32 ONCE per batched call;
        # binkle.logp()'s .astype(F32) is a zero-copy no-op when unembed is already F32.
        u_f32 = self.m.unembed.astype(mx.float32)
        mx.eval(u_f32)
        u_proxy = SimpleNamespace(unembed=u_f32)

        triple_chunks: list[np.ndarray] = []
        top1_chunks: list[np.ndarray] = []
        n_chunks = (n_total + chunk - 1) // chunk
        for a in range(0, n_total, chunk):
            b = min(a + chunk, n_total)
            n_valid = b - a
            y_c = y_all[a:b]
            if n_chunks > 1 and n_valid < chunk:
                # Pad tail chunk to `chunk` so every chunk dispatches the identical GEMM shape.
                pad = chunk - n_valid
                y_c = mx.concatenate([y_c, mx.zeros((pad, self.D), dtype=y_c.dtype)], axis=0)
                lp = self.binkle.logp(u_proxy, y_c)[:n_valid]
            else:
                lp = self.binkle.logp(u_proxy, y_c)
            top1_mx = mx.argmax(lp, axis=-1)
            oa_mx = mx.array(oa_all[a:b])
            fa_mx = mx.array(fa_all[a:b])
            q1_mx = mx.array(q1_all[a:b])
            idx = mx.stack([oa_mx, fa_mx, q1_mx], axis=-1)
            triple_lp_mx = mx.take_along_axis(lp, idx, axis=-1)
            mx.eval(triple_lp_mx, top1_mx)
            triple_chunks.append(np.array(triple_lp_mx, dtype=np.float32))
            top1_chunks.append(np.array(top1_mx, dtype=np.int32))
            del lp, top1_mx, triple_lp_mx

        del u_proxy, u_f32, y_all
        triple_lp = np.concatenate(triple_chunks, axis=0).reshape(K, B, 3)
        top1 = np.concatenate(top1_chunks, axis=0).reshape(K, B)
        return triple_lp, top1

    def check_inkrun_parity(self, seq0: list[int]) -> float:
        mx = self.mx
        ref = self.inkrun.Inkling.__new__(self.inkrun.Inkling)
        ref.__dict__.update({k: z for k, z in self.m.__dict__.items() if k not in ("held", "packed", "last", "route")})
        ref.hot = None
        ref_h = ref.forward(seq0, logits="none")["final_h"]
        got = self.prefix_through_pass3([seq0])
        got_h = got["fin_p3"]
        parity = float(mx.abs(ref_h - got_h).max() / (mx.abs(ref_h).max() + 1e-12))
        assert parity < 1e-3, f"runner parity failed vs archived inkrun.py: {parity:.3e}"
        self.prov["runner_parity"] = parity
        del got, ref_h, ref
        self.clear_cache()
        return parity

    def clear_cache(self):
        self.mx.clear_cache()

    def close(self):
        self.m.held.clear()
        self.m.__dict__.clear()
        gc.collect()
        self.mx.clear_cache()


# --------------------------------------------------------------------------- Pure-CPU ToyTemporalBackend (--selftest)
def _rms_np(x: np.ndarray) -> np.ndarray:
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


class ToyTemporalBackend:
    """Pure-NumPy causal 3-pass looped model mirroring Inkling's Pass 1/2/3 temporal dynamics.

    - Uses exact contiguous `[12, 4, B, T, D]` layout for `m2_lc` and `m3_lc`.
    - Pass 1 -> Pass 2 -> Pass 3 exhibits a large Pass 2 -> Pass 3 accuracy jump so `age_joint`
      (own m2 -> own m3) and `cf_m2_joint` (partner m2 -> own m3) both produce strong,
      channel-differentiated drops across all 4 channels (q, k, v, mlp).
    - When `bug_mode is None`, ALL conservation laws (`self_patch == nat_p3`, `age mask 0 == nat_p3`,
      `age mask 15 == nat_p2`, `cfm2 mask 0 == nat_p3`, `probe_ctrl_age == probe_cached_age`,
      and `h35` reuse shortcuts) hold identically.
    - Optional `bug_mode` injects broken mutants for `check_temporal.py --selftest`.
    """

    def __init__(
        self,
        ckpt_name: str,
        word_tok: pairs_mod.WordTokenizer,
        wordings_map: dict,
        bug_mode: str | None = None,
        seed_offset: int = 0,
    ):
        self.ckpt_name = ckpt_name
        self.wt = word_tok
        self.inv_vocab = {v: k for k, v in word_tok.vocab.items()}
        self.id_to_slot = {tid: idx for idx, tid in enumerate(sorted(word_tok.vocab.values()))}
        self.slot_to_id = np.array([tid for tid in sorted(word_tok.vocab.values())], dtype=np.int32)
        self.n_slots = len(self.slot_to_id)
        self.dot_id = word_tok.vocab["."]
        self.D = 24
        self.max_tokens = 4096
        self.bug_mode = bug_mode

        self.all_names = {nm for d in wordings_map.values() for nm in d["names"]}
        self.all_answers = {ans for d in wordings_map.values() for ans in d["answers"]}

        rng = np.random.default_rng(2028 + seed_offset + (0 if ckpt_name == "base" else 19))
        E = rng.normal(size=(self.n_slots, self.D)).astype(np.float32)
        E /= np.linalg.norm(E, axis=-1, keepdims=True) + 1e-8
        self.E = E

        self.msg_queries = (rng.normal(size=(12, 4, self.D)) * 0.6).astype(np.float32)

        def rand_proj(scale: float) -> np.ndarray:
            return (rng.normal(size=(self.D, self.D)) * scale).astype(np.float32)

        self.Wq_3a, self.Wk_3a = rand_proj(0.25), rand_proj(0.25)
        self.Wv_3a = (0.85 * np.eye(self.D) + rand_proj(0.05)).astype(np.float32)
        self.Wq_3b, self.Wk_3b = rand_proj(0.25), rand_proj(0.25)
        self.Wv_3b = (0.85 * np.eye(self.D) + rand_proj(0.05)).astype(np.float32)
        self.Wq_cd, self.Wk_cd = rand_proj(0.25), rand_proj(0.25)
        self.Wv_cd = (0.85 * np.eye(self.D) + rand_proj(0.05)).astype(np.float32)

        # Distinct Pass-1 distractor direction (aligned with '.') so Pass 1 fails (~0%), Pass 2 partially
        # resolves (~40-55%), and Pass 3 strongly resolves (~90-100%) -> realistic 35-55 pp age_m15 drop!
        dot_e = E[self.id_to_slot[self.dot_id]]
        bias = 0.92 * dot_e + 0.08 * rng.normal(size=(self.D,)).astype(np.float32)
        self.p1_bias = (bias / (np.linalg.norm(bias) + 1e-8)).astype(np.float32)

        # Distinct per-channel weights (q, k, v, mlp) so every channel is identifiable.
        self.w_ch_3a = (
            np.array([0.34, 0.12, 0.42, 0.12], dtype=np.float32)
            if ckpt_name == "base"
            else np.array([0.26, 0.18, 0.34, 0.22], dtype=np.float32)
        )
        self.w_ch_3b = (
            np.array([0.14, 0.18, 0.50, 0.18], dtype=np.float32)
            if ckpt_name == "base"
            else np.array([0.22, 0.24, 0.30, 0.24], dtype=np.float32)
        )
        self.base_gain = 6.8 if ckpt_name == "base" else 7.8

        self.prov = dict(
            name=ckpt_name,
            mode="selftest",
            weights_header_sha256=sha256_bytes(f"toy-temporal-{ckpt_name}-{seed_offset}".encode()),
            weights_bytes=int(E.nbytes),
            config_sha256=sha256_bytes(b"toy-temporal-config-v1"),
            tokenizer_sha256=sha256_bytes(json.dumps(word_tok.vocab, sort_keys=True).encode()),
            runner_sha256=sha256_bytes(b"toy-temporal-runner-v1"),
            lib_sha256=sha256_bytes(b"toy-temporal-lib-v1"),
            runner_parity=0.0,
        )

    def _causal_resolve(self, seq: list[int], t: int) -> int:
        words = [self.inv_vocab.get(tok, "") for tok in seq[:t + 1]]
        if "?" in words:
            q_idx = len(words) - 1 - words[::-1].index("?")
            after_q = words[q_idx + 1:]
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
            q_clause = words[prev_end + 1:q_idx]
            q_ents = [x for x in q_clause if x in self.all_names]
            if q_ents:
                node = q_ents[-1]
                seen = set()
                while node in parent and node not in seen:
                    seen.add(node)
                    node = parent[node]
                if node in direct and direct[node] in self.wt.vocab:
                    return self.wt.vocab[direct[node]]
        return self.dot_id

    def _causal_attn(self, x_bt: np.ndarray, Wq: np.ndarray, Wk: np.ndarray, Wv: np.ndarray) -> np.ndarray:
        B, T, D = x_bt.shape
        q = x_bt @ Wq
        k = x_bt @ Wk
        v = x_bt @ Wv
        scores = np.matmul(q, np.swapaxes(k, -1, -2)) * (D ** -0.5)
        tril = np.tril(np.ones((T, T), dtype=np.bool_))
        scores = np.where(tril[None, :, :], scores, -1e9)
        p = _softmax_np(scores, axis=-1)
        return np.matmul(p, v).astype(np.float32)

    def _messages_raw(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        bank = _rms_np(np.stack([a, b], axis=-2))
        q_flat = self.msg_queries.reshape(-1, self.D)
        wts = _softmax_np((bank @ q_flat.T) * (self.D ** -0.5), axis=-2)
        return np.matmul(np.swapaxes(wts, -1, -2), bank).reshape(-1, 12, 4, self.D).astype(np.float32)

    def _messages_lc(self, a: np.ndarray, b: np.ndarray, B: int, T: int) -> np.ndarray:
        m_raw = self._messages_raw(a, b)
        m_lc = np.ascontiguousarray(np.transpose(m_raw.reshape(B, T, 12, 4, self.D), (2, 3, 0, 1, 4)))
        assert m_lc.flags["C_CONTIGUOUS"]
        return m_lc

    def _run_3a(self, emb: np.ndarray, h5: np.ndarray, m_layers: list[np.ndarray] | None, B: int, T: int) -> np.ndarray:
        emb_bt = emb.reshape(B, T, self.D)
        h5_bt = h5.reshape(B, T, self.D)
        ctx = self._causal_attn(0.70 * h5_bt + 0.30 * emb_bt, self.Wq_3a, self.Wk_3a, self.Wv_3a)
        if m_layers is None:
            out = 0.45 * h5_bt + 0.06 * ctx + 0.03 * emb_bt + 0.85 * self.p1_bias[None, None, :]
        else:
            # m_layers: list of 6 arrays each [B*T, 4, D]
            m3a = np.stack([ml.reshape(B, T, 4, self.D) for ml in m_layers], axis=2).mean(axis=2)  # [B, T, 4, D]
            w_ch = self.w_ch_3a[None, None, :, None]
            m_mix = (m3a * w_ch).sum(axis=2)
            # Pure row-equivariant temporal refinement: high p1_bias in m2 holds Pass 2 near ~40-60% acc
            # while clearing p1_bias so m3 arrives clean and Pass 3 jumps to ~95-100%!
            m_unit = m_mix / (np.linalg.norm(m_mix, axis=-1, keepdims=True) + 1e-8)
            stale_score = np.clip((m_unit * self.p1_bias[None, None, :]).sum(axis=-1, keepdims=True), 0.0, 1.0)
            fresh = 1.0 - stale_score
            m_clean = m_unit - 0.88 * stale_score * self.p1_bias[None, None, :]
            out = (
                (0.10 + 0.55 * fresh) * h5_bt
                + 0.08 * ctx
                + 0.04 * emb_bt
                + 0.60 * m_clean
                + 0.48 * (stale_score ** 2) * self.p1_bias[None, None, :]
            )
        return out.reshape(B * T, self.D).astype(np.float32)

    def _run_3b(
        self, emb: np.ndarray, h5: np.ndarray, h35: np.ndarray, m_layers: list[np.ndarray] | None, B: int, T: int
    ) -> np.ndarray:
        emb_bt = emb.reshape(B, T, self.D)
        h5_bt = h5.reshape(B, T, self.D)
        h35_bt = h35.reshape(B, T, self.D)
        ctx = self._causal_attn(0.75 * h35_bt + 0.15 * h5_bt + 0.10 * emb_bt, self.Wq_3b, self.Wk_3b, self.Wv_3b)
        if m_layers is None:
            out = 0.35 * h35_bt + 0.06 * ctx + 0.20 * h5_bt + 0.03 * emb_bt + 0.65 * self.p1_bias[None, None, :]
        else:
            m3b = np.stack([ml.reshape(B, T, 4, self.D) for ml in m_layers], axis=2).mean(axis=2)
            w_ch = self.w_ch_3b[None, None, :, None]
            m_mix = (m3b * w_ch).sum(axis=2)
            m_unit = m_mix / (np.linalg.norm(m_mix, axis=-1, keepdims=True) + 1e-8)
            stale_score = np.clip((m_unit * self.p1_bias[None, None, :]).sum(axis=-1, keepdims=True), 0.0, 1.0)
            fresh = 1.0 - stale_score
            m_clean = m_unit - 0.88 * stale_score * self.p1_bias[None, None, :]
            out = (
                0.38 * h35_bt
                + 0.08 * ctx
                + (0.08 + 0.34 * fresh) * h5_bt
                + 0.03 * emb_bt
                + 0.56 * m_clean
                + 0.44 * (stale_score ** 2) * self.p1_bias[None, None, :]
            )
        return out.reshape(B * T, self.D).astype(np.float32)

    def _coda(self, emb: np.ndarray, h5: np.ndarray, h_mid: np.ndarray, h_end: np.ndarray, B: int, T: int) -> np.ndarray:
        emb_bt = emb.reshape(B, T, self.D)
        h5_bt = h5.reshape(B, T, self.D)
        mid_bt = h_mid.reshape(B, T, self.D)
        end_bt = h_end.reshape(B, T, self.D)
        ctx = self._causal_attn(0.70 * end_bt + 0.30 * mid_bt, self.Wq_cd, self.Wk_cd, self.Wv_cd)
        fin = 0.05 * emb_bt + 0.14 * h5_bt + 0.32 * mid_bt + 0.41 * end_bt + 0.08 * ctx
        fin_norm = fin / (np.linalg.norm(fin, axis=-1, keepdims=True) + 1e-8)
        return fin_norm.reshape(B * T, self.D).astype(np.float32)

    def _layers_from_lc(self, m_lc: np.ndarray, l_start: int, l_end: int, bt: int) -> list[np.ndarray]:
        return [
            np.stack([m_lc[l, c] for c in range(4)], axis=2).reshape(bt, 4, self.D)
            for l in range(l_start, l_end)
        ]

    def prefix_through_pass3(self, seqs: list[list[int]]) -> dict:
        B, T = len(seqs), len(seqs[0])
        bt = B * T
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
        emb = emb_bt.reshape(bt, self.D)
        h5_raw = 0.16 * emb_bt + 0.64 * tgt_bt + 0.26 * noise_bt
        h5_bt = h5_raw / (np.linalg.norm(h5_raw, axis=-1, keepdims=True) + 1e-8)
        h5 = h5_bt.reshape(bt, self.D).astype(np.float32)

        h11 = self._run_3a(emb, h5, None, B, T)
        h17 = self._run_3b(emb, h5, h11, None, B, T)
        fin_p1 = self._coda(emb, h5, h11, h17, B, T)
        m2_lc = self._messages_lc(h11, h17, B, T)

        h23 = self._run_3a(emb, h5, self._layers_from_lc(m2_lc, 0, 6, bt), B, T)
        h29 = self._run_3b(emb, h5, h23, self._layers_from_lc(m2_lc, 6, 12, bt), B, T)
        fin_p2 = self._coda(emb, h5, h23, h29, B, T)
        m3_lc = self._messages_lc(h23, h29, B, T)

        h35_nat = self._run_3a(emb, h5, self._layers_from_lc(m3_lc, 0, 6, bt), B, T)
        h41_nat = self._run_3b(emb, h5, h35_nat, self._layers_from_lc(m3_lc, 6, 12, bt), B, T)
        fin_p3 = self._coda(emb, h5, h35_nat, h41_nat, B, T)

        return dict(
            B=B,
            T=T,
            emb=emb,
            h5=h5,
            h11=h11,
            h17=h17,
            h23=h23,
            h29=h29,
            m2_lc=m2_lc,
            m3_lc=m3_lc,
            h35_nat=h35_nat,
            fin_p1=fin_p1,
            fin_p2=fin_p2,
            fin_p3=fin_p3,
        )

    def make_partner_index(self, B: int) -> np.ndarray:
        assert B % 2 == 0, f"paired batch size B={B} must be even"
        return np.array([r ^ 1 for r in range(B)], dtype=np.int32)

    def _assemble_layer_lc(
        self,
        m_base_lc: np.ndarray,
        m_src_lc: np.ndarray,
        layer_offset: int,
        mask: int,
        partner_idx: np.ndarray,
        swap_src: bool,
        bt: int,
    ) -> np.ndarray:
        is_self = (m_base_lc is m_src_lc) and (not swap_src)
        if self.bug_mode == "hidden_recompute" and swap_src:
            ch = [m_base_lc[layer_offset, c] for c in range(4)]
            return np.stack(ch, axis=2).reshape(bt, 4, self.D)

        ch = []
        for c in range(4):
            bit_c = (3 if c == 0 else 0 if c == 3 else c) if (self.bug_mode == "swapped_q_mlp" and not is_self) else c
            if (mask >> bit_c) & 1:
                sl = m_src_lc[layer_offset, c]
                if swap_src:
                    if self.bug_mode == "asymmetric_unpatched_flip":
                        # Only patch even rows (orig<-flip); leave odd rows (flip<-orig) unpatched!
                        mixed = m_base_lc[layer_offset, c].copy()
                        mixed[0::2] = sl[partner_idx][0::2]
                        ch.append(mixed)
                    else:
                        ch.append(sl[partner_idx])
                else:
                    ch.append(sl)
            else:
                ch.append(m_base_lc[layer_offset, c])

        out = np.stack(ch, axis=2).reshape(bt, 4, self.D)
        if self.bug_mode == "parity_break" and is_self:
            out = out + np.float32(0.18)
        elif self.bug_mode == "broken_mask0_age" and (not is_self) and (not swap_src) and mask == 0:
            out = out + np.float32(0.18)
        elif self.bug_mode == "broken_mask0_cfm2" and swap_src and mask == 0:
            out = out + np.float32(0.18)
        return out

    def run_pass3_joint_masked(
        self,
        cache: dict,
        m_base_lc: np.ndarray,
        m_src_lc: np.ndarray,
        partner_idx: np.ndarray,
        mask: int,
        swap_src: bool = False,
        return_h35: bool = False,
    ):
        B, T = cache["B"], cache["T"]
        bt = B * T
        emb, h5 = cache["emb"], cache["h5"]
        is_age_m15 = (m_base_lc is not m_src_lc) and (not swap_src) and mask == 15

        m_3a = [
            self._assemble_layer_lc(m_base_lc, m_src_lc, l, mask, partner_idx, swap_src, bt)
            for l in range(6)
        ]
        # Bug mode `broken_age_m15`: forgets to patch 3B on mask=15 so age mask 15 != nat_p2!
        if self.bug_mode == "broken_age_m15" and is_age_m15:
            m_3b = self._layers_from_lc(m_base_lc, 6, 12, bt)
        else:
            m_3b = [
                self._assemble_layer_lc(m_base_lc, m_src_lc, l, mask, partner_idx, swap_src, bt)
                for l in range(6, 12)
            ]

        h35 = self._run_3a(emb, h5, m_3a, B, T)
        h41 = self._run_3b(emb, h5, h35, m_3b, B, T)
        fin = self._coda(emb, h5, h35, h41, B, T)
        return (fin, h35) if return_h35 else fin

    def run_pass3_from_h35_lc(self, cache: dict, h35_in: np.ndarray, m_3b_lc: np.ndarray) -> np.ndarray:
        B, T = cache["B"], cache["T"]
        bt = B * T
        emb, h5 = cache["emb"], cache["h5"]
        h41 = self._run_3b(emb, h5, h35_in, self._layers_from_lc(m_3b_lc, 6, 12, bt), B, T)
        return self._coda(emb, h5, h35_in, h41, B, T)

    def run_pass3_computed_src(self, cache: dict, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        B, T = cache["B"], cache["T"]
        m_raw = self._messages_raw(a, b)
        m_3a = [m_raw[:, l] for l in range(6)]
        m_3b = [m_raw[:, l] for l in range(6, 12)]
        h35 = self._run_3a(cache["emb"], cache["h5"], m_3a, B, T)
        h41 = self._run_3b(cache["emb"], cache["h5"], h35, m_3b, B, T)
        return self._coda(cache["emb"], cache["h5"], h35, h41, B, T)

    def run_controller_channel_probe(
        self, cache: dict, controller_kind: str, m2_raw: np.ndarray, m3_raw: np.ndarray
    ) -> np.ndarray:
        """Independent single-channel age_joint probe strictly by controller name (bypasses _assemble_layer_lc)."""
        assert controller_kind in CONTROLLER_TO_SLOT, f"unknown controller_kind: {controller_kind!r}"
        c = CONTROLLER_TO_SLOT[controller_kind]
        B, T = cache["B"], cache["T"]
        patched = m3_raw.copy()
        patched[:, :, c, :] = m2_raw[:, :, c, :]
        m_3a = [patched[:, l] for l in range(6)]
        m_3b = [patched[:, l] for l in range(6, 12)]
        h35 = self._run_3a(cache["emb"], cache["h5"], m_3a, B, T)
        h41 = self._run_3b(cache["emb"], cache["h5"], h35, m_3b, B, T)
        return self._coda(cache["emb"], cache["h5"], h35, h41, B, T)

    def extract_q2_hidden(self, fin: np.ndarray, q2_pos: np.ndarray, T: int) -> np.ndarray:
        B = len(q2_pos)
        offset = 1 if self.bug_mode == "wrong_pred_site_slice" else 0
        at = np.array([r * T + min(T - 1, int(q2_pos[r]) + offset) for r in range(B)], dtype=np.int32)
        return fin[at]

    def score_q2_hidden(
        self,
        hiddens: list[np.ndarray],
        orig_ans: np.ndarray,
        flip_ans: np.ndarray,
        q1_ans: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        K = len(hiddens)
        assert K >= 1
        B = int(hiddens[0].shape[0])
        assert len(orig_ans) == B and len(flip_ans) == B and len(q1_ans) == B
        y_all = hiddens[0] if K == 1 else np.concatenate(hiddens, axis=0)
        logits = self.base_gain * (y_all @ self.E.T)
        logits = 30.0 * np.tanh(logits / 30.0)
        m = logits.max(axis=-1, keepdims=True)
        lp = logits - (m + np.log(np.exp(logits - m).sum(axis=-1, keepdims=True)))
        top1_slots = np.argmax(lp, axis=-1)
        top1 = self.slot_to_id[top1_slots].astype(np.int32).reshape(K, B)
        oa_slots = np.array([self.id_to_slot[int(x)] for x in orig_ans], dtype=np.int32)
        fa_slots = np.array([self.id_to_slot[int(x)] for x in flip_ans], dtype=np.int32)
        q1_slots = np.array([self.id_to_slot[int(x)] for x in q1_ans], dtype=np.int32)
        lp_kb = lp.reshape(K, B, self.n_slots)
        rows = np.arange(B, dtype=np.int32)
        triple_lp = np.stack(
            [lp_kb[:, rows, oa_slots], lp_kb[:, rows, fa_slots], lp_kb[:, rows, q1_slots]],
            axis=-1,
        ).astype(np.float32)
        return triple_lp, top1

    def check_inkrun_parity(self, seq0: list[int]) -> float:
        return 0.0

    def clear_cache(self):
        pass

    def close(self):
        pass


# --------------------------------------------------------------------------- core dual-regime measurement engine
def measure_temporal_checkpoint(
    backend,
    pair_rows: list[dict],
    packed: dict[str, np.ndarray],
    spec: dict,
) -> dict:
    """Run Pass 1/2/3, self_patch, 16-mask age_joint, 16-mask cf_m2_joint, 4 anchors, and B=2 controller probe."""
    N = len(pair_rows)
    channels = list(spec["channels"])
    controller_kinds = dict(spec["controllerKinds"])
    ctrl_order = [controller_kinds[c] for c in channels]
    assert channels == ["q", "k", "v", "mlp"], f"unexpected channel order: {channels}"
    bug_mode = getattr(backend, "bug_mode", None)

    pass_lp = np.zeros((N, 2, 3, 3), dtype=np.float32)
    pass_top1 = np.zeros((N, 2, 3), dtype=np.int32)
    self_patch_lp = np.zeros((N, 2, 3), dtype=np.float32)
    self_patch_top1 = np.zeros((N, 2), dtype=np.int32)
    age_lp = np.zeros((N, 2, 16, 3), dtype=np.float32)
    age_top1 = np.zeros((N, 2, 16), dtype=np.int32)
    age_nll = np.zeros((N, 2, 16), dtype=np.float32)
    cfm2_lp = np.zeros((N, 2, 16, 3), dtype=np.float32)
    cfm2_top1 = np.zeros((N, 2, 16), dtype=np.int32)
    cfm2_nll = np.zeros((N, 2, 16), dtype=np.float32)
    anchor_lp = np.zeros((N, 2, len(ANCHOR_NAMES), 3), dtype=np.float32)
    anchor_top1 = np.zeros((N, 2, len(ANCHOR_NAMES)), dtype=np.int32)

    L0 = int(packed["seq_lens"][0])
    backend.check_inkrun_parity(packed["orig_ids"][0, :L0].tolist())

    for batch_idxs, T in iter_pair_batches(pair_rows, backend.max_tokens):
        P = len(batch_idxs)
        B = 2 * P
        seqs = []
        q2_b = np.zeros(B, dtype=np.int32)
        oa_b = np.zeros(B, dtype=np.int32)
        fa_b = np.zeros(B, dtype=np.int32)
        q1_b = np.zeros(B, dtype=np.int32)
        for j, pi in enumerate(batch_idxs):
            L = int(packed["seq_lens"][pi])
            assert L == T
            seqs.append(packed["orig_ids"][pi, :L].tolist())
            seqs.append(packed["flip_ids"][pi, :L].tolist())
            for d in (0, 1):
                r = 2 * j + d
                q2_b[r] = packed["q2_pred_pos"][pi]
                oa_b[r] = packed["orig_ans"][pi]
                fa_b[r] = packed["flip_ans"][pi]
                q1_b[r] = packed["q1_ans"][pi]

        cache = backend.prefix_through_pass3(seqs)
        # Extract tiny [B, D] Q2 hidden states (~0.58 MB max) and detach fin_p1/p2/p3 immediately.
        q2_hiddens = [
            backend.extract_q2_hidden(cache.pop("fin_p1"), q2_b, T),
            backend.extract_q2_hidden(cache.pop("fin_p2"), q2_b, T),
            backend.extract_q2_hidden(cache.pop("fin_p3"), q2_b, T),
        ]

        # 1. Source anchors (`src_h11_h29`, `src_h23_h17`) FIRST so h11/h17/h23/h29 (~148 MB) free early.
        fin_src_1 = backend.run_pass3_computed_src(cache, cache["h11"], cache["h29"])
        src1_slot = len(q2_hiddens)
        q2_hiddens.append(backend.extract_q2_hidden(fin_src_1, q2_b, T))
        del fin_src_1

        fin_src_2 = backend.run_pass3_computed_src(cache, cache["h23"], cache["h17"])
        src2_slot = len(q2_hiddens)
        q2_hiddens.append(backend.extract_q2_hidden(fin_src_2, q2_b, T))
        del fin_src_2

        for k_drop in ("h11", "h17", "h23", "h29"):
            cache.pop(k_drop, None)

        partner_idx = backend.make_partner_index(B)
        m2_lc, m3_lc = cache["m2_lc"], cache["m3_lc"]

        # 2. Self-patch: own m3 through masked stack path (mask=15, swap_src=False) -> must equal nat_p3!
        fin_self = backend.run_pass3_joint_masked(cache, m3_lc, m3_lc, partner_idx, mask=15, swap_src=False)
        self_slot = len(q2_hiddens)
        q2_hiddens.append(backend.extract_q2_hidden(fin_self, q2_b, T))
        del fin_self

        # 3. Regime 1 — `age_joint` (all 16 bitmasks 0..15: own m2 -> own m3 across visits 30..41).
        #    Save `h35_m2` from mask 15 to reuse for `age_m2_m3`!
        age_slots: list[int] = []
        h35_m2 = None
        for mask in range(16):
            if mask == 15:
                fin_m, h35_m2 = backend.run_pass3_joint_masked(
                    cache, m3_lc, m2_lc, partner_idx, mask=15, swap_src=False, return_h35=True
                )
            else:
                fin_m = backend.run_pass3_joint_masked(
                    cache, m3_lc, m2_lc, partner_idx, mask=mask, swap_src=False
                )
            age_slots.append(len(q2_hiddens))
            q2_hiddens.append(backend.extract_q2_hidden(fin_m, q2_b, T))
            del fin_m
        assert h35_m2 is not None

        # 4. Half-block age anchors reusing `h35_m2` and `h35_nat` (saving 12 layer-passes/batch!).
        fin_age_m2_m3 = backend.run_pass3_from_h35_lc(cache, h35_m2, m3_lc)
        age_m2_m3_slot = len(q2_hiddens)
        q2_hiddens.append(backend.extract_q2_hidden(fin_age_m2_m3, q2_b, T))
        del fin_age_m2_m3, h35_m2

        fin_age_m3_m2 = backend.run_pass3_from_h35_lc(cache, cache.pop("h35_nat"), m2_lc)
        age_m3_m2_slot = len(q2_hiddens)
        q2_hiddens.append(backend.extract_q2_hidden(fin_age_m3_m2, q2_b, T))
        del fin_age_m3_m2

        # 5. Regime 2 — `cf_m2_joint` (all 16 bitmasks 0..15: partner m2 -> own m3 across visits 30..41).
        cfm2_slots: list[int] = []
        for mask in range(16):
            fin_m = backend.run_pass3_joint_masked(
                cache, m3_lc, m2_lc, partner_idx, mask=mask, swap_src=True
            )
            cfm2_slots.append(len(q2_hiddens))
            q2_hiddens.append(backend.extract_q2_hidden(fin_m, q2_b, T))
            del fin_m

        anchor_slots = [age_m2_m3_slot, age_m3_m2_slot, src1_slot, src2_slot]
        assert len(q2_hiddens) == 3 + 1 + 4 + 16 + 16

        # Free m2_lc (1.78 GB), m3_lc (1.78 GB), and all cached activations BEFORE batched unembed!
        del cache, m2_lc, m3_lc, partner_idx
        all_lp, all_top1 = backend.score_q2_hidden(q2_hiddens, oa_b, fa_b, q1_b)
        del q2_hiddens

        for p_idx in range(3):
            plp, pt1 = all_lp[p_idx], all_top1[p_idx]
            for j, pi in enumerate(batch_idxs):
                pass_lp[pi, 0, p_idx] = plp[2 * j]
                pass_lp[pi, 1, p_idx] = plp[2 * j + 1]
                pass_top1[pi, 0, p_idx] = pt1[2 * j]
                pass_top1[pi, 1, p_idx] = pt1[2 * j + 1]

        slp, st1 = all_lp[self_slot], all_top1[self_slot]
        for j, pi in enumerate(batch_idxs):
            self_patch_lp[pi, 0] = slp[2 * j]
            self_patch_lp[pi, 1] = slp[2 * j + 1]
            self_patch_top1[pi, 0] = st1[2 * j]
            self_patch_top1[pi, 1] = st1[2 * j + 1]

        for mask, m_slot in enumerate(age_slots):
            mlp, mt1 = all_lp[m_slot], all_top1[m_slot]
            for j, pi in enumerate(batch_idxs):
                age_lp[pi, 0, mask] = mlp[2 * j]
                age_lp[pi, 1, mask] = mlp[2 * j + 1]
                age_top1[pi, 0, mask] = mt1[2 * j]
                age_top1[pi, 1, mask] = mt1[2 * j + 1]
                age_nll[pi, 0, mask] = -mlp[2 * j, 0]
                age_nll[pi, 1, mask] = -mlp[2 * j + 1, 1]

        for mask, m_slot in enumerate(cfm2_slots):
            mlp, mt1 = all_lp[m_slot], all_top1[m_slot]
            for j, pi in enumerate(batch_idxs):
                cfm2_lp[pi, 0, mask] = mlp[2 * j]
                cfm2_lp[pi, 1, mask] = mlp[2 * j + 1]
                cfm2_top1[pi, 0, mask] = mt1[2 * j]
                cfm2_top1[pi, 1, mask] = mt1[2 * j + 1]
                cfm2_nll[pi, 0, mask] = -mlp[2 * j, 0]
                cfm2_nll[pi, 1, mask] = -mlp[2 * j + 1, 1]

        for a_idx, a_slot in enumerate(anchor_slots):
            alp, at1 = all_lp[a_slot], all_top1[a_slot]
            for j, pi in enumerate(batch_idxs):
                anchor_lp[pi, 0, a_idx] = alp[2 * j]
                anchor_lp[pi, 1, a_idx] = alp[2 * j + 1]
                anchor_top1[pi, 0, a_idx] = at1[2 * j]
                anchor_top1[pi, 1, a_idx] = at1[2 * j + 1]

        backend.clear_cache()

    # Same-batch (B=2) Independent Controller-Name Channel Probe on pair 0 (orig & flip):
    # Compares `age_joint` single-channel masks (1, 2, 4, 8) through contiguous `m_lc` path
    # against independent controller-name (`attn`, `k`, `v`, `mlp`) `self.m.gate` interception
    # on raw `[B*T, 12, 4, D]` messages. Structurally catches any channel-index or layout swap!
    probe_seqs = [packed["orig_ids"][0, :L0].tolist(), packed["flip_ids"][0, :L0].tolist()]
    probe_q2 = np.array([packed["q2_pred_pos"][0], packed["q2_pred_pos"][0]], dtype=np.int32)
    probe_oa = np.array([packed["orig_ans"][0], packed["orig_ans"][0]], dtype=np.int32)
    probe_fa = np.array([packed["flip_ans"][0], packed["flip_ans"][0]], dtype=np.int32)
    probe_q1 = np.array([packed["q1_ans"][0], packed["q1_ans"][0]], dtype=np.int32)

    nat0 = backend.prefix_through_pass3(probe_seqs)
    m2_0_raw = backend._messages_raw(nat0["h11"], nat0["h17"])
    m3_0_raw = backend._messages_raw(nat0["h23"], nat0["h29"])
    probe_partner_idx = backend.make_partner_index(2)

    probe_hiddens = [
        backend.extract_q2_hidden(nat0["fin_p2"], probe_q2, L0),
        backend.extract_q2_hidden(nat0["fin_p3"], probe_q2, L0),
    ]
    fin_p_self = backend.run_pass3_joint_masked(
        nat0, nat0["m3_lc"], nat0["m3_lc"], probe_partner_idx, mask=15, swap_src=False
    )
    probe_hiddens.append(backend.extract_q2_hidden(fin_p_self, probe_q2, L0))
    del fin_p_self

    cached_age_idxs: list[int] = []
    ctrl_age_idxs: list[int] = []
    for c_idx, ctrl_kind in enumerate(ctrl_order):
        mask = 1 << c_idx
        fin_cached = backend.run_pass3_joint_masked(
            nat0, nat0["m3_lc"], nat0["m2_lc"], probe_partner_idx, mask=mask, swap_src=False
        )
        cached_age_idxs.append(len(probe_hiddens))
        probe_hiddens.append(backend.extract_q2_hidden(fin_cached, probe_q2, L0))
        del fin_cached

        fin_ctrl = backend.run_controller_channel_probe(nat0, ctrl_kind, m2_0_raw, m3_0_raw)
        ctrl_age_idxs.append(len(probe_hiddens))
        probe_hiddens.append(backend.extract_q2_hidden(fin_ctrl, probe_q2, L0))
        del fin_ctrl

    del nat0, m2_0_raw, m3_0_raw, probe_partner_idx
    probe_all_lp, _ = backend.score_q2_hidden(probe_hiddens, probe_oa, probe_fa, probe_q1)
    del probe_hiddens

    probe_nat_p2_lp = probe_all_lp[0].copy()
    probe_nat_p3_lp = probe_all_lp[1].copy()
    probe_self_lp = probe_all_lp[2].copy()
    probe_cached_age_lp = np.stack([probe_all_lp[idx] for idx in cached_age_idxs], axis=0).astype(np.float32)
    probe_ctrl_age_lp = np.stack([probe_all_lp[idx] for idx in ctrl_age_idxs], axis=0).astype(np.float32)

    # Synthetic perturbations used solely by check_temporal.py --selftest
    if bug_mode in ("batch_rounding_noise", "cross_batch_excess"):
        cross_tol = float(spec["gates"]["crossBatchTol"])
        delta = np.float32(0.4 * cross_tol if bug_mode == "batch_rounding_noise" else 2.5 * cross_tol)
        pass_lp = pass_lp + delta
        self_patch_lp = self_patch_lp + delta
        age_lp = age_lp + delta
        cfm2_lp = cfm2_lp + delta
        anchor_lp = anchor_lp + delta
        age_nll[:, 0, :] = -age_lp[:, 0, :, 0]
        age_nll[:, 1, :] = -age_lp[:, 1, :, 1]
        cfm2_nll[:, 0, :] = -cfm2_lp[:, 0, :, 0]
        cfm2_nll[:, 1, :] = -cfm2_lp[:, 1, :, 1]
    elif bug_mode == "nan_arm":
        age_lp[0, 0, 5, 0] = np.float32(np.nan)
    elif bug_mode == "nll_mismatch":
        age_nll[0, 0, 3] = age_nll[0, 0, 3] + np.float32(0.25)

    probe_meta = dict(
        controller_probe_order=ctrl_order,
        single_channel_masks=[1 << c for c in range(len(channels))],
        probe_self_max_diff=float(np.max(np.abs(probe_self_lp - probe_nat_p3_lp))),
        probe_ctrl_vs_cached_max_diff=float(np.max(np.abs(probe_ctrl_age_lp - probe_cached_age_lp))),
    )

    backend.clear_cache()
    return dict(
        pass_lp=pass_lp,
        pass_top1=pass_top1,
        self_patch_lp=self_patch_lp,
        self_patch_top1=self_patch_top1,
        age_lp=age_lp,
        age_top1=age_top1,
        age_nll=age_nll,
        cfm2_lp=cfm2_lp,
        cfm2_top1=cfm2_top1,
        cfm2_nll=cfm2_nll,
        anchor_lp=anchor_lp,
        anchor_top1=anchor_top1,
        probe_nat_p2_lp=probe_nat_p2_lp,
        probe_nat_p3_lp=probe_nat_p3_lp,
        probe_self_lp=probe_self_lp,
        probe_cached_age_lp=probe_cached_age_lp,
        probe_ctrl_age_lp=probe_ctrl_age_lp,
        probe_meta=probe_meta,
    )


def save_temporal_shard(
    out_dir: Path,
    split_name: str,
    wording: str,
    packed: dict[str, np.ndarray],
    per_ckpt: dict[str, dict],
    ckpt_provs: dict[str, dict],
    spec: dict,
    elapsed_sec: float,
    meta_overrides: dict | None = None,
    allow_nonfinite: bool = False,
) -> Path:
    """Write one compact compressed .npz shard `temporal_{wording}_{ckpt}.npz` and assert <= maxShardBytes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = int(spec["gates"]["maxShardBytes"])
    ckpt_names = list(per_ckpt.keys())
    suffix = f"_{ckpt_names[0]}" if len(ckpt_names) == 1 else ""

    arrays: dict[str, np.ndarray] = dict(packed)
    probe_info = {}
    for cname in ckpt_names:
        rec = per_ckpt[cname]
        for k in REQUIRED_CKPT_ARRAYS:
            arr = rec[k]
            if (not allow_nonfinite) and arr.dtype.kind == "f":
                assert np.isfinite(arr).all(), f"non-finite values in {cname}:{k}"
            arrays[f"{cname}:{k}"] = arr
        probe_info[cname] = rec["probe_meta"]

    meta = dict(
        schema=SCHEMA,
        spec_sha256=pairs_mod.spec_sha256(spec),
        spec=spec,
        split=split_name,
        wording=wording,
        visit_start=30,
        visit_end=41,
        patched_visits=list(range(30, 42)),
        count=int(packed["seq_lens"].shape[0]),
        channels=list(spec["channels"]),
        controller_kinds=dict(spec["controllerKinds"]),
        score_columns=list(SCORE_COLUMNS),
        anchor_names=list(ANCHOR_NAMES),
        checkpoint_names=ckpt_names,
        checkpoints=ckpt_provs,
        probe=probe_info,
        script_sha256=sha256_file(Path(__file__).resolve()),
        pairs_sha256=sha256_file(Path(pairs_mod.__file__).resolve()),
        elapsed_sec=round(float(elapsed_sec), 3),
    )
    if meta_overrides:
        meta.update(meta_overrides)

    fname = f"temporal_{wording}{suffix}.npz"
    dest = out_dir / fname
    tmp = out_dir / f".{fname}.tmp.npz"
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta, sort_keys=True)), **arrays)
    tmp.rename(dest)
    sz = dest.stat().st_size
    assert sz <= max_bytes, f"shard {dest.name} is {sz} bytes > maxShardBytes={max_bytes}"
    return dest


# --------------------------------------------------------------------------- Pure-CPU Mock-MLX Layout Parity Test
class _MockMX:
    """Pure-NumPy drop-in stand-in for `mlx.core` used strictly in pure-CPU `--selftest` (ZERO GPU!)."""

    float32 = np.float32

    @staticmethod
    def array(x, dtype=None):
        return np.array(x, dtype=dtype)

    @staticmethod
    def zeros(shape, dtype=np.float32):
        return np.zeros(shape, dtype=dtype)

    @staticmethod
    def stack(arrs, axis=0):
        return np.stack(arrs, axis=axis)

    @staticmethod
    def concatenate(arrs, axis=0):
        return np.concatenate(arrs, axis=axis)

    @staticmethod
    def swapaxes(a, axis1, axis2):
        return np.swapaxes(a, axis1, axis2)

    @staticmethod
    def transpose(a, axes=None):
        return np.transpose(a, axes)

    @staticmethod
    def contiguous(a, allow_col_major=False):
        return np.ascontiguousarray(a)

    @staticmethod
    def softmax(x, axis=-1):
        return _softmax_np(x, axis=axis).astype(np.float32)

    @staticmethod
    def tanh(x):
        return np.tanh(x).astype(np.float32)

    @staticmethod
    def logsumexp(x, axis=-1, keepdims=False):
        m = np.max(x, axis=axis, keepdims=True)
        out = m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))
        return out.astype(np.float32) if keepdims else np.squeeze(out, axis=axis).astype(np.float32)

    @staticmethod
    def argmax(x, axis=-1):
        return np.argmax(x, axis=axis).astype(np.int32)

    @staticmethod
    def take_along_axis(a, indices, axis=-1):
        return np.take_along_axis(a, indices, axis=axis)

    @staticmethod
    def abs(x):
        return np.abs(x)

    @staticmethod
    def eval(*args):
        pass

    @staticmethod
    def clear_cache():
        pass


class _MockInklingModel:
    """Pure-NumPy mock of `binkle.Batched` / `inkrun.Inkling` exercising real `MlxInklingBackend` methods."""

    def __init__(self, V: int, D: int, seed: int = 77):
        rng = np.random.default_rng(seed)
        self.D = D
        self.B = 1
        self.chunk = 4096
        self.last: dict = {}
        self.embed_w = (rng.normal(size=(V, D)) * 0.5).astype(np.float32)
        self.unembed = (rng.normal(size=(V, D)) * 0.5).astype(np.float32)
        self.msg_queries = (rng.normal(size=(12, 4, D)) * 0.5).astype(np.float32)
        self.L = []
        for _ in range(24):
            w = dict(
                wa=(rng.normal(size=(D, D)) * 0.15).astype(np.float32),
                wm=(rng.normal(size=(D, D)) * 0.15).astype(np.float32),
            )
            for kind in ("attn", "k", "v", "mlp"):
                w[f"{kind}_f"] = (rng.normal(size=(2 * D, D)) * 0.25).astype(np.float32)
                w[f"{kind}_g"] = (rng.normal(size=(2 * D, D)) * 0.25).astype(np.float32)
            self.L.append(w)
        self.out_w = (rng.normal(size=(5,)) * 0.3 + 0.2).astype(np.float32)

    def embed(self, ids: np.ndarray) -> np.ndarray:
        return self.embed_w[np.asarray(ids, dtype=np.int32)].astype(np.float32)

    def gate(self, w, kind: str, x: np.ndarray, m: np.ndarray) -> np.ndarray:
        z = np.concatenate([_rms_np(x), _rms_np(m)], axis=-1)
        f = np.tanh(z @ w[f"{kind}_f"])
        g = np.tanh(z @ w[f"{kind}_g"])
        return ((1.0 - f) * x + g * m).astype(np.float32)

    def layer(self, i: int, h: np.ndarray, blocks: list, msgs, cfg: dict, rec, visit: int):
        w = self.L[i]
        resid = h
        if blocks:
            base = (0.65 * h + 0.35 * blocks[-1]).astype(np.float32)
        else:
            base = h
        parts = (base, base, base)
        if msgs is not None:
            parts = tuple(self.gate(w, kind, parts[c], msgs[:, c]) for c, kind in enumerate(("attn", "k", "v")))
        a = np.tanh(((parts[0] + parts[1] + parts[2]) / 3.0) @ w["wa"]).astype(np.float32)
        if i % 6 == 0:
            blocks = blocks + [resid]
            x = a
        else:
            x = (resid + a).astype(np.float32)
        y = (0.7 * x + 0.3 * blocks[-1]).astype(np.float32)
        if msgs is not None:
            y = self.gate(w, "mlp", y, msgs[:, 3])
        m_out = np.tanh(y @ w["wm"]).astype(np.float32)
        # Simulate binkle.Batched.moe populating self.last[i] so test verifies MlxInklingBackend clears it!
        self.last[i] = m_out
        return (x + m_out).astype(np.float32), blocks

    def final(self, st: dict) -> np.ndarray:
        states = st["blocks"] + [st["h"]]
        assert len(states) == 5, f"expected 5 final depth states, got {len(states)}"
        acc = np.zeros_like(states[0])
        for w, s in zip(self.out_w, states):
            acc = acc + w * _rms_np(s)
        return _rms_np(acc).astype(np.float32)


def test_mock_mlx_layout_parity() -> dict:
    """Prove MlxInklingBackend's contiguous `[12, 4, B, T, D]` layout matches unoptimized `[B*T, 12, 4, D]` to 0.00e+00."""
    B, T, D, V = 4, 11, 16, 32
    rng = np.random.default_rng(12345)
    seqs = [rng.integers(0, V, size=T, dtype=np.int32).tolist() for _ in range(B)]

    mock_binkle = SimpleNamespace(
        D=D,
        rms=lambda x: _rms_np(x).astype(np.float32),
        logp=lambda u_proxy, y: (
            lambda lg: lg - _MockMX.logsumexp(lg, axis=-1, keepdims=True)
        )(30.0 * np.tanh((y @ u_proxy.unembed.astype(np.float32).T) / 30.0)),
    )

    be = MlxInklingBackend.__new__(MlxInklingBackend)
    be.mx = _MockMX
    be.binkle = mock_binkle
    be.inkrun = None
    be.D = D
    be.max_tokens = 4096
    be.m = _MockInklingModel(V=V, D=D, seed=77)

    cache = be.prefix_through_pass3(seqs)
    assert len(be.m.last) == 0, "self.m.last was not cleared during prefix_through_pass3"
    m2_lc, m3_lc = cache["m2_lc"], cache["m3_lc"]
    assert m2_lc.shape == (12, 4, B, T, D) and m2_lc.flags["C_CONTIGUOUS"]
    assert m3_lc.shape == (12, 4, B, T, D) and m3_lc.flags["C_CONTIGUOUS"]
    for l in range(12):
        for c in range(4):
            assert m2_lc[l, c].flags["C_CONTIGUOUS"] and m2_lc[l, c].shape == (B, T, D)
            assert m3_lc[l, c].flags["C_CONTIGUOUS"] and m3_lc[l, c].shape == (B, T, D)

    # Compare m2_lc / m3_lc against unoptimized [B*T, 12, 4, D] _messages_raw
    m2_raw = be._messages_raw(cache["h11"], cache["h17"])
    m3_raw = be._messages_raw(cache["h23"], cache["h29"])
    m2_diff = float(np.max(np.abs(m2_lc - np.transpose(m2_raw.reshape(B, T, 12, 4, D), (2, 3, 0, 1, 4)))))
    m3_diff = float(np.max(np.abs(m3_lc - np.transpose(m3_raw.reshape(B, T, 12, 4, D), (2, 3, 0, 1, 4)))))
    assert m2_diff == 0.0 and m3_diff == 0.0, f"m_lc vs m_raw mismatch: m2={m2_diff}, m3={m3_diff}"

    # Unoptimized [B*T, 12, 4, D] reference patcher + runner (exact measure.py / probe.py layout)
    partner_idx = be.make_partner_index(B)
    m2_raw_other = m2_raw.reshape(B, T, 12, 4, D)[partner_idx].reshape(B * T, 12, 4, D)

    def ref_patch_raw(m_base, m_src, mask: int) -> np.ndarray:
        base = m_base.reshape(B, T, 12, 4, D)
        src = m_src.reshape(B, T, 12, 4, D)
        ch = [src[:, :, :, c, :] if ((mask >> c) & 1) else base[:, :, :, c, :] for c in range(4)]
        return np.stack(ch, axis=3).reshape(B * T, 12, 4, D)

    def ref_run_pass3(m_3a_raw, m_3b_raw):
        be.m.B = B
        be.m.last = {}
        h35, _ = be._run_layers(range(6, 12), 30, cache["h5"], [cache["emb"]], m_3a_raw)
        h41, _ = be._run_layers(range(12, 18), 36, h35, [cache["emb"], cache["h5"]], m_3b_raw)
        return be._coda(cache["emb"], cache["h5"], h35, h41)

    # 1. Self-patch & all 16 masks of age_joint vs unoptimized [B*T, 12, 4, D]
    fin_self = be.run_pass3_joint_masked(cache, m3_lc, m3_lc, partner_idx, mask=15, swap_src=False)
    self_diff = float(np.max(np.abs(fin_self - cache["fin_p3"])))
    assert self_diff == 0.0, f"self_patch diff={self_diff}"

    max_age_layout_diff = 0.0
    h35_m2 = None
    for mask in range(16):
        if mask == 15:
            got_fin, h35_m2 = be.run_pass3_joint_masked(
                cache, m3_lc, m2_lc, partner_idx, mask=15, swap_src=False, return_h35=True
            )
        else:
            got_fin = be.run_pass3_joint_masked(cache, m3_lc, m2_lc, partner_idx, mask=mask, swap_src=False)
        ref_m = ref_patch_raw(m3_raw, m2_raw, mask)
        ref_fin = ref_run_pass3(ref_m, ref_m)
        d = float(np.max(np.abs(got_fin - ref_fin)))
        max_age_layout_diff = max(max_age_layout_diff, d)
        if mask == 0:
            assert float(np.max(np.abs(got_fin - cache["fin_p3"]))) == 0.0
        if mask == 15:
            assert float(np.max(np.abs(got_fin - cache["fin_p2"]))) == 0.0
    assert max_age_layout_diff == 0.0, f"age_joint layout diff={max_age_layout_diff}"

    # 2. All 16 masks of cf_m2_joint vs unoptimized [B*T, 12, 4, D]
    max_cfm2_layout_diff = 0.0
    for mask in range(16):
        got_fin = be.run_pass3_joint_masked(cache, m3_lc, m2_lc, partner_idx, mask=mask, swap_src=True)
        ref_m = ref_patch_raw(m3_raw, m2_raw_other, mask)
        ref_fin = ref_run_pass3(ref_m, ref_m)
        d = float(np.max(np.abs(got_fin - ref_fin)))
        max_cfm2_layout_diff = max(max_cfm2_layout_diff, d)
        if mask == 0:
            assert float(np.max(np.abs(got_fin - cache["fin_p3"]))) == 0.0
    assert max_cfm2_layout_diff == 0.0, f"cf_m2_joint layout diff={max_cfm2_layout_diff}"

    # 3. h35 reuse anchors vs full 18-layer unoptimized runs
    got_m2_m3 = be.run_pass3_from_h35_lc(cache, h35_m2, m3_lc)
    ref_m2_m3 = ref_run_pass3(m2_raw, m3_raw)
    d_m2_m3 = float(np.max(np.abs(got_m2_m3 - ref_m2_m3)))
    got_m3_m2 = be.run_pass3_from_h35_lc(cache, cache["h35_nat"], m2_lc)
    ref_m3_m2 = ref_run_pass3(m3_raw, m2_raw)
    d_m3_m2 = float(np.max(np.abs(got_m3_m2 - ref_m3_m2)))
    assert d_m2_m3 == 0.0 and d_m3_m2 == 0.0, f"h35 reuse diffs: m2_m3={d_m2_m3}, m3_m2={d_m3_m2}"

    # 4. Computed-source anchors vs full _messages_raw
    got_src1 = be.run_pass3_computed_src(cache, cache["h11"], cache["h29"])
    ref_src1_m = be._messages_raw(cache["h11"], cache["h29"])
    ref_src1 = ref_run_pass3(ref_src1_m, ref_src1_m)
    d_src1 = float(np.max(np.abs(got_src1 - ref_src1)))
    got_src2 = be.run_pass3_computed_src(cache, cache["h23"], cache["h17"])
    ref_src2_m = be._messages_raw(cache["h23"], cache["h17"])
    ref_src2 = ref_run_pass3(ref_src2_m, ref_src2_m)
    d_src2 = float(np.max(np.abs(got_src2 - ref_src2)))
    assert d_src1 <= 1e-6 and d_src2 <= 1e-6, f"computed_src diffs: src1={d_src1}, src2={d_src2}"

    # 5. Controller-name gate override probe vs contiguous age_joint single-channel masks (1, 2, 4, 8)
    max_ctrl_diff = 0.0
    for c_idx, ctrl_kind in enumerate(("attn", "k", "v", "mlp")):
        got_ctrl = be.run_controller_channel_probe(cache, ctrl_kind, m2_raw, m3_raw)
        got_cached = be.run_pass3_joint_masked(cache, m3_lc, m2_lc, partner_idx, mask=(1 << c_idx), swap_src=False)
        d = float(np.max(np.abs(got_ctrl - got_cached)))
        max_ctrl_diff = max(max_ctrl_diff, d)
    assert max_ctrl_diff == 0.0, f"controller probe vs m_lc diff={max_ctrl_diff}"

    # 6. Batched 3-column score_q2_hidden with padded tail chunk (chunk=5 on K*B=12) vs direct logp
    q2_pos = np.array([5, 6, 7, 8], dtype=np.int32)
    oa = np.array([1, 2, 3, 4], dtype=np.int32)
    fa = np.array([5, 6, 7, 8], dtype=np.int32)
    q1 = np.array([9, 10, 11, 12], dtype=np.int32)
    ys = [
        be.extract_q2_hidden(cache["fin_p1"], q2_pos, T),
        be.extract_q2_hidden(cache["fin_p2"], q2_pos, T),
        be.extract_q2_hidden(cache["fin_p3"], q2_pos, T),
    ]
    batched_lp, batched_top1 = be.score_q2_hidden(ys, oa, fa, q1, chunk=5)
    assert batched_lp.shape == (3, B, 3) and batched_top1.shape == (3, B)
    u_proxy = SimpleNamespace(unembed=be.m.unembed)
    max_score_diff = 0.0
    for k in range(3):
        lp_direct = mock_binkle.logp(u_proxy, ys[k])
        ref_t1 = np.argmax(lp_direct, axis=-1).astype(np.int32)
        assert np.array_equal(batched_top1[k], ref_t1)
        for r in range(B):
            ref_row = np.array([lp_direct[r, oa[r]], lp_direct[r, fa[r]], lp_direct[r, q1[r]]], dtype=np.float32)
            max_score_diff = max(max_score_diff, float(np.max(np.abs(batched_lp[k, r] - ref_row))))
    assert max_score_diff == 0.0, f"batched score_q2_hidden diff={max_score_diff}"
    assert len(be.m.last) == 0, "self.m.last not empty after all mock MLX operations"

    return dict(
        m2_lc_vs_raw=m2_diff,
        m3_lc_vs_raw=m3_diff,
        self_patch_diff=self_diff,
        age_joint_16masks_max_diff=max_age_layout_diff,
        cfm2_joint_16masks_max_diff=max_cfm2_layout_diff,
        age_m2_m3_reuse_diff=d_m2_m3,
        age_m3_m2_reuse_diff=d_m3_m2,
        src_computed_max_diff=max(d_src1, d_src2),
        ctrl_vs_cached_max_diff=max_ctrl_diff,
        score_3col_padded_max_diff=max_score_diff,
    )


# --------------------------------------------------------------------------- selftest helper (reused by check_temporal.py)
def run_synthetic_temporal_shards(
    out_dir: Path,
    spec: dict,
    wordings: list[str] | None = None,
    count: int | None = None,
    split_name: str = "pilot",
    bug_mode: str | None = None,
    checkpoints: tuple[str, ...] = ("base", "post"),
    per_checkpoint_subdirs: bool = True,
) -> list[Path]:
    t0 = time.perf_counter()
    passages = pairs_mod._import_passages()
    wt = pairs_mod.WordTokenizer.from_wordings(passages.WORDINGS)
    wordings = list(spec["wordings"]["dev"]) if wordings is None else list(wordings)
    if count is None:
        count = int(spec["splits"][split_name])
    eot = int(spec["eotTokenId"])
    max_seq = int(spec["gates"]["maxSeqLen"])

    written: list[Path] = []
    for w in wordings:
        rows = pairs_mod.generate_pairs(wt.encode_ids, w, count, spec, wordings_map=passages.WORDINGS)
        packed = pack_pairs_with_eot(rows, eot, max_seq)
        if bug_mode == "missing_eot":
            packed["orig_ids"][:, 0] = 1
            packed["flip_ids"][:, 0] = 1
        elif bug_mode == "wrong_pred_site_coord":
            packed["q2_pred_pos"] = packed["q2_pred_pos"] + 1

        meta_overrides = None
        if bug_mode == "bad_spec_digest":
            meta_overrides = {"spec_sha256": "0" * 64}
        elif bug_mode == "leaked_answer_key":
            leaked_spec = dict(spec)
            leaked_spec["assumptionClasses"] = {"dummy": "sealed"}
            meta_overrides = {"spec": leaked_spec}

        ckpts_to_run = ("base",) if bug_mode == "missing_post" else tuple(checkpoints)
        allow_nf = bug_mode == "nan_arm"

        if per_checkpoint_subdirs:
            for cname in ckpts_to_run:
                be = ToyTemporalBackend(cname, wt, passages.WORDINGS, bug_mode=bug_mode)
                res = measure_temporal_checkpoint(be, rows, packed, spec)
                prov = be.prov
                be.close()
                written.append(
                    save_temporal_shard(
                        out_dir / f"{w}-{cname}",
                        split_name,
                        w,
                        packed,
                        {cname: res},
                        {cname: prov},
                        spec,
                        time.perf_counter() - t0,
                        meta_overrides=meta_overrides,
                        allow_nonfinite=allow_nf,
                    )
                )
        else:
            per_ckpt = {}
            provs = {}
            for cname in ckpts_to_run:
                be = ToyTemporalBackend(cname, wt, passages.WORDINGS, bug_mode=bug_mode)
                per_ckpt[cname] = measure_temporal_checkpoint(be, rows, packed, spec)
                provs[cname] = be.prov
                be.close()
            written.append(
                save_temporal_shard(
                    out_dir,
                    split_name,
                    w,
                    packed,
                    per_ckpt,
                    provs,
                    spec,
                    time.perf_counter() - t0,
                    meta_overrides=meta_overrides,
                    allow_nonfinite=allow_nf,
                )
            )
    return written


def selftest() -> dict:
    spec = pairs_mod.load_spec()
    tol = float(spec["gates"]["parityTol"])

    # 1. Mock-MLX contiguous [12, 4, B, T, D] vs unoptimized [B*T, 12, 4, D] parity test (ZERO GPU!)
    mlx_parity = test_mock_mlx_layout_parity()

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 2. ToyTemporalBackend full 128-pair bank shard size & conservation test (per-ckpt bank_temporal.nix layout)
        bank_n = int(spec["splits"]["bank"])
        w0 = [spec["wordings"]["dev"][0]]
        bank_shards = run_synthetic_temporal_shards(
            root / "bank128",
            spec,
            wordings=w0,
            count=bank_n,
            split_name="bank",
            checkpoints=("base",),
            per_checkpoint_subdirs=True,
        )
        assert len(bank_shards) == 1
        bank128_bytes = bank_shards[0].stat().st_size
        assert bank128_bytes < 400_000, f"128-pair shard exceeds 400 KB target: {bank128_bytes} B"

        # 3. Full 2-wording x 2-ckpt pilot synthetic run (both per-ckpt subdir and flat combined layouts)
        pilot_n = int(spec["splits"]["pilot"])
        shards = run_synthetic_temporal_shards(
            root / "pilot_sub",
            spec,
            count=pilot_n,
            split_name="pilot",
            per_checkpoint_subdirs=True,
        )
        assert len(shards) == 4, f"expected 4 shards (2 wordings x 2 ckpts), got {len(shards)}"

        conservation_max = {
            "self_patch": 0.0,
            "age_mask0_vs_p3": 0.0,
            "age_mask15_vs_p2": 0.0,
            "cfm2_mask0_vs_p3": 0.0,
            "ctrl_vs_cached": 0.0,
        }
        shard_sizes = {}
        drops_summary = {}
        for p in shards:
            z = np.load(p, allow_pickle=False)
            meta = json.loads(str(z["meta"]))
            assert meta["schema"] == SCHEMA
            assert "assumptionClasses" not in meta["spec"]
            assert list(meta["anchor_names"]) == list(ANCHOR_NAMES)
            assert list(meta["score_columns"]) == list(SCORE_COLUMNS)
            assert "q1_ans" in z and z["q1_ans"].shape == (pilot_n,)
            oa, fa = z["orig_ans"], z["flip_ans"]

            for cname in meta["checkpoint_names"]:
                nat_p2 = z[f"{cname}:pass_lp"][:, :, 1, :]
                nat_p3 = z[f"{cname}:pass_lp"][:, :, 2, :]
                sp = z[f"{cname}:self_patch_lp"]
                age = z[f"{cname}:age_lp"]
                cfm2 = z[f"{cname}:cfm2_lp"]
                p_ctrl = z[f"{cname}:probe_ctrl_age_lp"]
                p_cached = z[f"{cname}:probe_cached_age_lp"]

                d_sp = float(np.max(np.abs(sp - nat_p3)))
                d_a0 = float(np.max(np.abs(age[:, :, 0, :] - nat_p3)))
                d_a15 = float(np.max(np.abs(age[:, :, 15, :] - nat_p2)))
                d_c0 = float(np.max(np.abs(cfm2[:, :, 0, :] - nat_p3)))
                d_ctrl = float(np.max(np.abs(p_ctrl - p_cached)))
                assert d_sp <= tol and d_a0 <= tol and d_a15 <= tol and d_c0 <= tol and d_ctrl <= tol

                conservation_max["self_patch"] = max(conservation_max["self_patch"], d_sp)
                conservation_max["age_mask0_vs_p3"] = max(conservation_max["age_mask0_vs_p3"], d_a0)
                conservation_max["age_mask15_vs_p2"] = max(conservation_max["age_mask15_vs_p2"], d_a15)
                conservation_max["cfm2_mask0_vs_p3"] = max(conservation_max["cfm2_mask0_vs_p3"], d_c0)
                conservation_max["ctrl_vs_cached"] = max(conservation_max["ctrl_vs_cached"], d_ctrl)

                # Verify non-trivial temporal and counterfactual drops in both directions
                assert float(np.max(np.abs(age[:, 0, 15, :] - nat_p3[:, 0, :]))) > 0.1
                assert float(np.max(np.abs(age[:, 1, 15, :] - nat_p3[:, 1, :]))) > 0.1
                assert float(np.max(np.abs(cfm2[:, 0, 15, :] - nat_p3[:, 0, :]))) > 0.1
                assert float(np.max(np.abs(cfm2[:, 1, 15, :] - nat_p3[:, 1, :]))) > 0.1

                pt1 = z[f"{cname}:pass_top1"]
                at1 = z[f"{cname}:age_top1"]
                ct1 = z[f"{cname}:cfm2_top1"]
                nat_acc = float(((pt1[:, 0, 2] == oa) & (pt1[:, 1, 2] == fa)).mean())
                age15_acc = float(((at1[:, 0, 15] == oa) & (at1[:, 1, 15] == fa)).mean())
                cfm15_acc = float(((ct1[:, 0, 15] == oa) & (ct1[:, 1, 15] == fa)).mean())
                drops_summary[f"{meta['wording']}_{cname}"] = dict(
                    nat_p3_acc=round(nat_acc, 4),
                    age_m15_drop=round(nat_acc - age15_acc, 4),
                    cfm2_m15_drop=round(nat_acc - cfm15_acc, 4),
                )
            shard_sizes[p.name] = p.stat().st_size

        return dict(
            schema=SCHEMA,
            layer_passes_per_batch=LAYER_PASSES_PER_BATCH,
            mock_mlx_layout_parity=mlx_parity,
            bank128_single_ckpt_bytes=bank128_bytes,
            pilot_shard_bytes=shard_sizes,
            conservation_max_diffs=conservation_max,
            toy_drops=drops_summary,
        )


# --------------------------------------------------------------------------- Mac GPU entrypoint
def _resolve_checkpoints() -> list[tuple[str, str]]:
    model_env = os.environ.get("MODEL", "").strip()
    ckpt_env = os.environ.get("CKPT", "").strip()
    weights_primary = os.environ["WEIGHTS"]
    weights_secondary = os.environ.get("OTHER", weights_primary)

    if os.environ.get("WEIGHTS_NAME", "").strip():
        name_primary = os.environ["WEIGHTS_NAME"].strip()
        name_secondary = os.environ.get("OTHER_NAME", name_primary).strip() or name_primary
    elif model_env == "both":
        name_primary, name_secondary = "base", "post"
    elif model_env.startswith("pair:") and len(model_env.split(":")) == 3:
        _, name_primary, name_secondary = model_env.split(":")
    elif model_env:
        name_primary = name_secondary = model_env
    elif ckpt_env:
        name_primary = name_secondary = ckpt_env
    else:
        name_primary = "base"
        name_secondary = "post" if weights_secondary != weights_primary else "base"

    ckpt_list = [(name_primary, weights_primary)]
    if weights_secondary != weights_primary or name_secondary != name_primary:
        ckpt_list.append((name_secondary, weights_secondary))
    return ckpt_list


def run_real(mode: str, wording_args: list[str], spec_path: str | None = None):
    t0 = time.perf_counter()
    spec = pairs_mod.load_spec(spec_path)
    assert mode in ("pilot", "bank"), f"expected mode 'pilot' or 'bank', got {mode!r}"
    count = int(spec["splits"][mode])
    wordings = list(wording_args) if wording_args else list(spec["wordings"]["dev"])

    ckpt_list = _resolve_checkpoints()
    tok_path = Path(ckpt_list[0][1]) / "tokenizer.json"
    enc = pairs_mod.make_encoder(tok_path)
    eot = int(spec["eotTokenId"])
    max_seq = int(spec["gates"]["maxSeqLen"])
    out_dir = Path(os.environ["OUT"])

    # Pre-generate all wording pairs deterministically once so Base and Post see identical sequences.
    pairs_by_w = {}
    packed_by_w = {}
    for w in wordings:
        rows = pairs_mod.generate_pairs(enc, w, count, spec)
        pairs_by_w[w] = rows
        packed_by_w[w] = pack_pairs_with_eot(rows, eot, max_seq)

    results_by_w: dict[str, dict[str, dict]] = {w: {} for w in wordings}
    provs: dict[str, dict] = {}
    for cname, wdir in ckpt_list:
        print(f"[measure_temporal] loading {cname} from {wdir} ({time.perf_counter() - t0:.1f}s)", flush=True)
        be = MlxInklingBackend(cname, wdir)
        for w in wordings:
            t_w = time.perf_counter()
            results_by_w[w][cname] = measure_temporal_checkpoint(be, pairs_by_w[w], packed_by_w[w], spec)
            print(
                f"[measure_temporal] {cname} {w} ({count} pairs) done in {time.perf_counter() - t_w:.1f}s",
                flush=True,
            )
        provs[cname] = be.prov
        be.close()

    written = []
    for w in wordings:
        dest = save_temporal_shard(
            out_dir, mode, w, packed_by_w[w], results_by_w[w], provs, spec, time.perf_counter() - t0
        )
        written.append(dest)

    total_bytes = sum(p.stat().st_size for p in written)
    max_bytes = int(spec["gates"]["maxShardBytes"])
    assert total_bytes <= max_bytes, f"total output {total_bytes} bytes exceeds maxShardBytes={max_bytes}"
    for p in written:
        print(f"[measure_temporal] saved {p.name} bytes={p.stat().st_size} sha256={sha256_file(p)}", flush=True)
    print(f"[measure_temporal] total_bytes={total_bytes} elapsed={time.perf_counter() - t0:.1f}s", flush=True)


def main(argv: list[str]):
    if "--selftest" in argv:
        info = selftest()
        print("measure_temporal selftest ok:", json.dumps(info))
        return

    spec_path = None
    pos = []
    i = 0
    while i < len(argv):
        if argv[i] == "--spec":
            spec_path = argv[i + 1]
            i += 2
        else:
            pos.append(argv[i])
            i += 1
    assert len(pos) >= 1, (
        "usage: measure_temporal.py [--spec SPEC.json] (pilot | bank) [WORDING...] | --selftest"
    )
    run_real(pos[0], pos[1:], spec_path)


if __name__ == "__main__":
    main(sys.argv[1:])
