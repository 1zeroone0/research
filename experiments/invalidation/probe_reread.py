#!/usr/bin/env python3
"""Zero-churn surgical mechanistic probe for Pass-3 fact re-reading & h35 conflict recovery.

Dissects the two discoveries from r1581 (`probe.py`) on Inkling 2 Mini using the EXACT same
32 `pilot` counterfactual pairs per dev wording (`colors`, `bosses`) via `pairs.py`, supporting
single-checkpoint Mac Inkling jobs (`base`, `post`) via `WEIGHTS` / `OUT` / `WEIGHTS_NAME` /
`MODEL` / `CKPT`, offline `--verify PATH`, and pure-CPU `--selftest`.

Architecture notes verified against unmodified `lib/inkling/{inkrun.py,binkle.py}`:
  - BlockAttentionResidual resets `x = a` (no additive `resid + a`) at every block boundary
    `i % 6 == 0` (`i in {0, 6, 12, 18}`), appending `resid` into `blocks`:
      * Visit 30 (`i = 6`): enters with `h = h5`, `blocks = [emb]`; `attn` reads `[emb, h5]`,
        `blocks` becomes `[emb, h5]`, `mlp` reads `[emb, h5, x6]`.
      * Visits 31..35 (`i = 7..11`, rest of 3A): `blocks = [emb, h5]`.
      * Visits 36..41 (`i = 12..17`, 3B): enters with `h = h35`, `blocks = [emb, h5]` ->
        `layer 12` appends `h35` so `3B` reads `[emb, h5, h35, h/x]`.
      * Visits 42..47 (`i = 18..23`, Coda): enters with `h = h41`, `blocks = [emb, h5, h35]` ->
        `layer 18` appends `h41` so `Coda` reads `[emb, h5, h35, h41, h/x]`.
      * Final `out_query` AttnRes (`final()`): attends over 5 depth states
        `blocks + [h47] = [emb, h5, h35, h41, h47]`.

Measures 30 exact arms across 6 diagnostic groups (+ untouched Pass 1/2/3 + `probe_h35_coda`):
  0. Conservation Parity (1 arm):
       self_patch
  1. Inside `(h5, emb)@fact_pos` — Component & AttnRes-Bank vs Visit-30-Entry Split (6 arms):
       pre_emb_and_h5_fact_all_stages (= r1581 cf_pre_fact_fresh_m3),
       pre_emb_fact_only, pre_h5_fact_only,
       pre_h5_entry_v30_only, pre_h5_bank_only, pre_bank_emb_h5_only
  2. Inside `(h5, emb)@fact_pos` — Stage Read Lattice `3A / 3B / Coda` (7 arms):
       pre_fact_3a_only, pre_fact_3b_only, pre_fact_coda_only,
       pre_fact_3a_3b, pre_fact_3a_coda, pre_fact_3b_coda, pre_fact_3a_3b_coda
  3. Inside `(h5, emb)@fact_pos` — Target (`f0`) vs Alternate (`f1`) Fact Slot (3 arms):
       pre_fact_f0_only, pre_fact_f1_only, pre_fact_f0_and_f1
  4. Non-Monotonic `h35_011 -> h35_111` — `3B` Input vs `Coda AttnRes` Split (11 arms):
       h35_100_3b_only, h35_100_coda_only, h35_100_3b_and_coda,
       h35_011, h35_011_3b_only, h35_011_coda_only, h35_011_3b_and_coda,
       h35_111, h35_111_3b_only, h35_111_coda_only, h35_111_3b_and_coda
  5. Non-Monotonic `h35_011 -> h35_111` — Fact-Slot (`f0` vs `f1`) Recovery Driver (2 arms):
       h35_f0_011, h35_f1_011

Also records exact Coda `out_query` AttnRes weights `pass_fw [N, 2, 3, 5]` and
`arm_fw [N, 2, 30, 5]` over `["emb", "h5", "h35", "h41", "h47"]` at `q2_pred_pos` for EVERY
pass and EVERY arm (including `nat_p3`, `pre_emb_and_h5_fact_all_stages`, `h35_011`, `h35_111`).

Zero-churn Metal optimizations (matching `measure.py`):
  - `mx.set_cache_limit(2 << 30)` to recycle large transient buffers cleanly.
  - `self.m.last.clear()` after every `self.m.layer()` call (drops ~890 MB dead MoE caches).
  - Never clones 12-layer `m3` (1.78 GB); per-layer indexing (~148 MB peak) where needed.
  - Extracts tiny `[B, D]` Q2 hidden states + `[B, 5]` `fw`, frees `cache` and `m3`, then runs
    ONE batched `score_q2_hidden()` call per batch with a single FP32 `unembed` cast.

Usage:
  probe_reread.py --selftest
  probe_reread.py --verify [--spec SPEC.json] PATH [PATH...]
  probe_reread.py [--spec SPEC.json] (pilot | bank) [WORDING...]
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import re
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

SCHEMA = "invalidation-probe-reread/1"
D_INKLING = 2304
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

# Exact 5 depth states read by `self.out_query` in `inkrun.py:337` (`blocks + [h47]`).
FW_STATE_NAMES: tuple[str, ...] = ("emb", "h5", "h35", "h41", "h47")
N_FW_STATES = len(FW_STATE_NAMES)

ARM_NAMES: tuple[str, ...] = (
    # Group 0: Conservation Parity (1 arm)
    "self_patch",
    # Group 1: Inside (h5, emb)@fact_pos — Component & Bank-vs-Entry Split (6 arms)
    "pre_emb_and_h5_fact_all_stages",
    "pre_emb_fact_only",
    "pre_h5_fact_only",
    "pre_h5_entry_v30_only",
    "pre_h5_bank_only",
    "pre_bank_emb_h5_only",
    # Group 2: Inside (h5, emb)@fact_pos — Stage Split 3A / 3B / Coda (7 arms)
    "pre_fact_3a_only",
    "pre_fact_3b_only",
    "pre_fact_coda_only",
    "pre_fact_3a_3b",
    "pre_fact_3a_coda",
    "pre_fact_3b_coda",
    "pre_fact_3a_3b_coda",
    # Group 3: Inside (h5, emb)@fact_pos — Target (f0) vs Alternate (f1) Fact Slot (3 arms)
    "pre_fact_f0_only",
    "pre_fact_f1_only",
    "pre_fact_f0_and_f1",
    # Group 4: Non-Monotonic h35_011 -> h35_111 — 3B Input vs Coda AttnRes Split (11 arms)
    "h35_100_3b_only",
    "h35_100_coda_only",
    "h35_100_3b_and_coda",
    "h35_011",
    "h35_011_3b_only",
    "h35_011_coda_only",
    "h35_011_3b_and_coda",
    "h35_111",
    "h35_111_3b_only",
    "h35_111_coda_only",
    "h35_111_3b_and_coda",
    # Group 5: Non-Monotonic h35_011 -> h35_111 — Fact-Slot (f0 vs f1) Driver (2 arms)
    "h35_f0_011",
    "h35_f1_011",
)
ARM_INDEX = {name: i for i, name in enumerate(ARM_NAMES)}
assert len(ARM_NAMES) == 30 and len(ARM_INDEX) == 30

# Highlighted arms printed in the out_query AttnRes routing-weight table by `--verify`.
FW_REPORT_ARMS: tuple[str, ...] = (
    "pre_emb_and_h5_fact_all_stages",
    "pre_emb_fact_only",
    "pre_h5_fact_only",
    "pre_fact_3a_only",
    "pre_fact_3b_only",
    "pre_fact_coda_only",
    "pre_fact_f0_only",
    "pre_fact_f1_only",
    "h35_100_3b_only",
    "h35_100_coda_only",
    "h35_100_3b_and_coda",
    "h35_011",
    "h35_011_3b_only",
    "h35_011_coda_only",
    "h35_f0_011",
    "h35_f1_011",
    "h35_111",
    "h35_111_3b_only",
    "h35_111_coda_only",
)

REQUIRED_INPUT_ARRAYS = (
    "orig_ids",
    "flip_ids",
    "seq_lens",
    "fact_pos",
    "q1_pred_pos",
    "q2_pred_pos",
    "orig_ans",
    "flip_ans",
    "depths",
)

REQUIRED_CKPT_ARRAYS = (
    "pass_lp",
    "pass_top1",
    "pass_fw",
    "arm_lp",
    "arm_top1",
    "arm_fw",
    "probe_h35_coda_lp",
    "probe_h35_coda_fw",
)

REQUIRED_META_KEYS = (
    "schema",
    "spec_sha256",
    "split",
    "wording",
    "count",
    "channels",
    "arm_names",
    "fw_state_names",
    "checkpoint_names",
    "checkpoints",
    "script_sha256",
    "pairs_sha256",
)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def _is_hex64(val) -> bool:
    return isinstance(val, str) and bool(HEX64_RE.fullmatch(val))


# --------------------------------------------------------------------------- pair packing (EOT coords)
def pack_pairs_with_eot(pair_rows: list[dict], eot: int, max_seq_len: int) -> dict[str, np.ndarray]:
    """Prepend EOT to every (orig, flip) pair and validate every coordinate invariant in EOT space.

    Coordinate convention (exact bit-parity with `measure.py` and `probe.py`):
      - `fact_pos[i, 0]` (`f0`): Q2-queried chain `c_q2` fact slot (`orig[f0] == orig_ans`, `flip[f0] == flip_ans`).
      - `fact_pos[i, 1]` (`f1`): Alternate unasked chain `c_alt` fact slot (`orig[f1] == flip_ans`, `flip[f1] == orig_ans`).
      - `q2_pred_pos[i]`: Q2 prediction site immediately preceding Q2 answer token (`orig[p2+1]==orig_ans`, `flip[p2+1]==flip_ans`).
    """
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
    depths = np.zeros(n, dtype=np.int32)

    for i, p in enumerate(pair_rows):
        o = [eot] + list(p["orig_ids"])
        f = [eot] + list(p["flip_ids"])
        L = len(o)
        assert L == len(f) and L < max_seq_len
        orig_ids[i, :L] = o
        flip_ids[i, :L] = f
        seq_lens[i] = L

        f0, f1 = p["fact_pos"][0] + 1, p["fact_pos"][1] + 1
        p1, p2 = p["scored"][0], p["scored"][1]
        oa, fa = int(p["orig_ans"]), int(p["flip_ans"])

        assert o[0] == eot and f[0] == eot
        assert o[p2] == f[p2], "Q2 prediction site token must match between orig and flip"
        assert o[p2 + 1] == oa and f[p2 + 1] == fa and oa != fa
        assert o[p1 + 1] == f[p1 + 1] == int(p["q1_ans"])
        assert o[f0] == oa and f[f0] == fa and o[f1] == fa and f[f1] == oa
        assert 0 < f0 < p1 and 0 < f1 < p1 and p1 + 1 < p2 < L - 1 and f0 != f1

        fact_pos[i] = [f0, f1]
        q1_pred_pos[i] = p1
        q2_pred_pos[i] = p2
        orig_ans[i] = oa
        flip_ans[i] = fa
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


# --------------------------------------------------------------------------- Zero-churn MLX Inkling backend
class MlxInklingBackend:
    """Zero-churn Inkling 2 Mini backend built on unmodified lib/inkling/{binkle.py,inkrun.py}."""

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

        # Hold layers 6..23 packed in RAM; stream layers 0..5 per batch (matches measure.py).
        packed = self.m.packed
        self.m.held = {}

        def keep(i):
            if i < 6:
                return packed(i)
            if i not in self.m.held:
                self.m.held[i] = packed(i)
            return self.m.held[i]

        self.m.packed = keep
        # Zero-churn Metal cache cap (matches measure.py): recycles m3 / unembed buffers cleanly.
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
        for j, i in enumerate(layers):
            v = v0 + j
            m_layer = None if msgs is None else msgs[:, i - 6]
            h, blocks = self.m.layer(i, h, blocks, m_layer, {}, None, v)
            mx.eval(h)
            # Clear dead per-layer MoE cache (~890 MB) since self.m.plan is unused.
            self.m.last.clear()
        return h, blocks

    def _run_layers_per_layer_m3(self, layers, v0: int, h, blocks, m3_own_bt, partner_idx, self_patch: bool, bt: int):
        """Run layers indexing m3 one layer at a time (~148 MB max) without cloning 12-layer m3 (1.78 GB)."""
        mx = self.mx
        for j, i in enumerate(layers):
            v = v0 + j
            own_l = m3_own_bt[:, :, i - 6, :, :]
            if self_patch:
                ch = [own_l[:, :, c, :] for c in range(4)]
                m_layer = mx.stack(ch, axis=2).reshape(bt, 4, self.D)
            else:
                m_layer = own_l[partner_idx].reshape(bt, 4, self.D)
            h, blocks = self.m.layer(i, h, blocks, m_layer, {}, None, v)
            mx.eval(h)
            self.m.last.clear()
            del m_layer
        return h, blocks

    def _messages(self, a, b):
        mx = self.mx
        bank = self.binkle.rms(mx.stack([a, b], axis=-2))
        wts = mx.softmax((bank @ self.m.msg_queries.reshape(-1, self.D).T) * (self.D ** -0.5), axis=-2)
        m = (mx.swapaxes(wts, -1, -2) @ bank).reshape(-1, 12, 4, self.D)
        mx.eval(m)
        return m

    def _coda_with_fw(self, emb, h5, h35, h41):
        """Run Coda (visits 42..47) + final out_query AttnRes, returning (final_h [B*T, D], fw [B*T, 5])."""
        mx = self.mx
        h47, bl = self._run_layers(range(18, 24), 42, h41, [emb, h5, h35], None)
        assert len(bl) == 4, f"expected 4 coda blocks [emb, h5, h35, h41], got {len(bl)}"
        fin, fw = self.m.attnres(self.m.out_query, bl + [h47])
        y = self.binkle.rms(fin[:, 0]) * self.m.norm
        fw_s = fw[:, :, 0]  # [B*T, 5] over [emb, h5, h35, h41, h47]
        mx.eval(y, fw_s)
        del h47, bl, fin, fw
        return y, fw_s

    def prefix_through_pass3(self, seqs: list[list[int]]) -> dict:
        B, T = len(seqs), len(seqs[0])
        assert T < 1024 and B * T <= self.max_tokens
        self.m.B = B
        self.m.last = {}
        emb_in = self.m.embed(np.concatenate([np.asarray(q, dtype=np.int32) for q in seqs]))
        h5, bl = self._run_layers(range(6), 0, emb_in, [], None)
        (emb,) = bl
        del emb_in, bl

        h11, _ = self._run_layers(range(6, 12), 6, h5, [emb], None)
        h17, _ = self._run_layers(range(12, 18), 12, h11, [emb, h5], None)
        fin_p1, fw_p1 = self._coda_with_fw(emb, h5, h11, h17)
        m2 = self._messages(h11, h17)
        del h11, h17

        h23, _ = self._run_layers(range(6, 12), 18, h5, [emb], m2)
        h29, _ = self._run_layers(range(12, 18), 24, h23, [emb, h5], m2)
        del m2
        fin_p2, fw_p2 = self._coda_with_fw(emb, h5, h23, h29)
        m3 = self._messages(h23, h29)
        del h23, h29

        # Run Pass 3A as layer 6 + layers 7..11 to cache h6_nat (~15-35 MB) for pre_h5_bank_only.
        h6_nat, bl6 = self._run_layers(range(6, 7), 30, h5, [emb], m3)
        h35_nat, _ = self._run_layers(range(7, 12), 31, h6_nat, bl6, m3)
        del bl6
        h41_nat, _ = self._run_layers(range(12, 18), 36, h35_nat, [emb, h5], m3)
        fin_p3, fw_p3 = self._coda_with_fw(emb, h5, h35_nat, h41_nat)

        return dict(
            B=B, T=T, emb=emb, h5=h5, h6_nat=h6_nat, m3=m3,
            h35_nat=h35_nat, h41_nat=h41_nat,
            fin_p1=fin_p1, fw_p1=fw_p1,
            fin_p2=fin_p2, fw_p2=fw_p2,
            fin_p3=fin_p3, fw_p3=fw_p3,
        )

    def make_partner_index(self, B: int):
        assert B % 2 == 0, f"expected even batch size for paired swap, got B={B}"
        return self.mx.array(np.array([r ^ 1 for r in range(B)], dtype=np.int32))

    def swap_state_partners(self, x, partner_idx, B: int, T: int):
        mx = self.mx
        out = x.reshape(B, T, self.D)[partner_idx].reshape(B * T, self.D)
        mx.eval(out)
        return out

    def blend_state(self, own_x, partner_x, mask_bt: np.ndarray, B: int, T: int):
        mx = self.mx
        assert mask_bt.shape == (B, T) and mask_bt.dtype == np.bool_
        m = mx.array(mask_bt)[..., None]  # [B, T, 1]
        out = mx.where(
            m,
            partner_x.reshape(B, T, self.D),
            own_x.reshape(B, T, self.D),
        ).reshape(B * T, self.D)
        mx.eval(out)
        return out

    def run_pass3_full(self, emb_in, h5_in, m3_own, B: int, T: int, partner_idx=None, self_patch_m3: bool = False):
        """Direct unsplit Pass 3 (3A + 3B + Coda) matching probe.py's run_pass3_full."""
        self.m.B = B
        self.m.last = {}
        if self_patch_m3:
            m3_own_bt = m3_own.reshape(B, T, 12, 4, self.D)
            h35, _ = self._run_layers_per_layer_m3(
                range(6, 12), 30, h5_in, [emb_in], m3_own_bt, partner_idx, True, B * T
            )
            h41, _ = self._run_layers_per_layer_m3(
                range(12, 18), 36, h35, [emb_in, h5_in], m3_own_bt, partner_idx, True, B * T
            )
        else:
            h35, _ = self._run_layers(range(6, 12), 30, h5_in, [emb_in], m3_own)
            h41, _ = self._run_layers(range(12, 18), 36, h35, [emb_in, h5_in], m3_own)
        fin, fw = self._coda_with_fw(emb_in, h5_in, h35, h41)
        del h35, h41
        return fin, fw

    def run_3a_split(self, h5_v30, emb_v30, emb_3a_bank, h5_3a_bank, m3_own, B: int, T: int, h6_cached=None):
        """Run Pass 3A splitting Visit 30 entry (layer 6) from downstream AttnRes bank (layers 7..11)."""
        self.m.B = B
        self.m.last = {}
        if h6_cached is None:
            h6, _ = self._run_layers(range(6, 7), 30, h5_v30, [emb_v30], m3_own)
        else:
            h6 = h6_cached
        h35, _ = self._run_layers(range(7, 12), 31, h6, [emb_3a_bank, h5_3a_bank], m3_own)
        if h6_cached is None:
            del h6
        return h35

    def run_3b(self, emb_3b, h5_3b, h35_3b, m3_own, B: int, T: int, partner_idx=None, partner_m3: bool = False):
        """Run Pass 3B (visits 36..41) with explicit (emb_3b, h5_3b, h35_3b) and optional per-layer partner m3."""
        self.m.B = B
        self.m.last = {}
        if partner_m3:
            assert partner_idx is not None
            m3_own_bt = m3_own.reshape(B, T, 12, 4, self.D)
            h41, _ = self._run_layers_per_layer_m3(
                range(12, 18), 36, h35_3b, [emb_3b, h5_3b], m3_own_bt, partner_idx, False, B * T
            )
        else:
            h41, _ = self._run_layers(range(12, 18), 36, h35_3b, [emb_3b, h5_3b], m3_own)
        return h41

    def run_coda(self, emb_coda, h5_coda, h35_coda, h41, B: int, T: int):
        """Run Coda (visits 42..47) + final out_query AttnRes with explicit [emb_coda, h5_coda, h35_coda, h41]."""
        self.m.B = B
        self.m.last = {}
        return self._coda_with_fw(emb_coda, h5_coda, h35_coda, h41)

    def run_pass3_from_h35(self, cache: dict, h35_patched):
        """Direct probe.py-style 3B + Coda carrying h35_patched into BOTH 3B and Coda AttnRes."""
        self.m.B = cache["B"]
        self.m.last = {}
        emb, h5, m3_own = cache["emb"], cache["h5"], cache["m3"]
        h41, _ = self._run_layers(range(12, 18), 36, h35_patched, [emb, h5], m3_own)
        fin, fw = self._coda_with_fw(emb, h5, h35_patched, h41)
        del h41
        return fin, fw

    def extract_q2_hidden_and_fw(self, fin, fw, q2_pos: np.ndarray, T: int):
        """Slice ONLY [B, D] Q2 hidden states (~0.5 MB max) and [B, 5] out_query AttnRes weights."""
        mx = self.mx
        B = len(q2_pos)
        at = mx.array(np.array([r * T + int(q2_pos[r]) for r in range(B)], dtype=np.int32))
        y = fin[at]
        w = fw[at]
        mx.eval(y, w)
        return y, np.array(w, dtype=np.float32)

    def score_q2_hidden(
        self,
        hiddens: list,
        orig_ans: np.ndarray,
        flip_ans: np.ndarray,
        chunk: int = 512,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Score K blocks of [B, D] Q2 hidden states with ONE unembed FP32 cast via unmodified binkle.logp."""
        mx = self.mx
        K = len(hiddens)
        assert K >= 1
        B = int(hiddens[0].shape[0])
        assert len(orig_ans) == B and len(flip_ans) == B

        y_all = hiddens[0] if K == 1 else mx.concatenate(hiddens, axis=0)
        mx.eval(y_all)
        n_total = K * B
        oa_all = np.tile(np.asarray(orig_ans, dtype=np.int32), K)
        fa_all = np.tile(np.asarray(flip_ans, dtype=np.int32), K)

        # Cast unembed (200,058 x 2,304 -> 1.844 GB) to FP32 ONCE per batch;
        # binkle.logp()'s .astype(F32) is a zero-copy no-op when unembed is already F32.
        u_f32 = self.m.unembed.astype(mx.float32)
        mx.eval(u_f32)
        u_proxy = SimpleNamespace(unembed=u_f32)

        pair_chunks: list[np.ndarray] = []
        top1_chunks: list[np.ndarray] = []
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
            top1_mx = mx.argmax(lp, axis=-1)
            oa_mx = mx.array(oa_all[a:b])
            fa_mx = mx.array(fa_all[a:b])
            idx = mx.stack([oa_mx, fa_mx], axis=-1)
            pair_lp_mx = mx.take_along_axis(lp, idx, axis=-1)
            mx.eval(pair_lp_mx, top1_mx)
            pair_chunks.append(np.array(pair_lp_mx, dtype=np.float32))
            top1_chunks.append(np.array(top1_mx, dtype=np.int32))
            del lp, top1_mx, pair_lp_mx

        del u_proxy, u_f32, y_all
        pair_lp = np.concatenate(pair_chunks, axis=0).reshape(K, B, 2)
        top1 = np.concatenate(top1_chunks, axis=0).reshape(K, B)
        return pair_lp, top1

    def check_inkrun_parity(self, seq0: list[int]) -> float:
        mx = self.mx
        ref = self.inkrun.Inkling.__new__(self.inkrun.Inkling)
        ref.__dict__.update({k: z for k, z in self.m.__dict__.items() if k not in ("held", "packed", "last", "route")})
        ref.hot = None
        ref_out = ref.forward(seq0, logits="none")
        ref_h = ref_out["final_h"]
        ref_w = ref_out["final_w"][:, :, 0]
        got = self.prefix_through_pass3([seq0])
        got_h = got["fin_p3"]
        got_w = got["fw_p3"]
        diff = mx.abs(ref_h - got_h)
        denom = mx.abs(ref_h).max() + 1e-12
        parity = float(diff.max() / denom)
        mean_rel = float(diff.mean() / (mx.abs(ref_h).mean() + 1e-12))
        fw_diff = mx.abs(ref_w - got_w)
        fw_parity = float(fw_diff.max())
        fw_mean = float(fw_diff.mean())
        # A rare 1-token MoE top-k tie-flip between binkle's sorted gather_qmm and inkrun's per-expert loop
        # can nudge max elementwise diff to ~1e-2 while mean_rel remains ~1e-5; real wiring bugs blow up both.
        assert parity < 1e-3 or (mean_rel < 1e-3 and parity < 5e-2), (
            f"runner parity failed vs archived inkrun.py: max={parity:.3e}, mean={mean_rel:.3e}"
        )
        assert fw_parity < 1e-4 or (fw_mean < 1e-4 and fw_parity < 5e-2), (
            f"out_query fw parity failed vs archived inkrun.py: max={fw_parity:.3e}, mean={fw_mean:.3e}"
        )
        assert got_w.shape == (len(seq0), N_FW_STATES), f"unexpected fw shape: {got_w.shape}"
        self.prov["runner_parity"] = parity
        self.prov["runner_parity_mean"] = mean_rel
        self.prov["fw_runner_parity"] = fw_parity
        self.prov["fw_runner_parity_mean"] = fw_mean
        del got, ref_out, ref_h, ref_w, ref
        self.clear_cache()
        return parity

    def clear_cache(self):
        self.mx.clear_cache()

    def close(self):
        self.m.held.clear()
        self.m.__dict__.clear()
        gc.collect()
        self.mx.clear_cache()


MlxRereadBackend = MlxInklingBackend


# --------------------------------------------------------------------------- Pure-CPU ToyRereadBackend (--selftest)
def _rms_np(x: np.ndarray) -> np.ndarray:
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


class ToyRereadBackend:
    """Pure-NumPy causal 3-pass BlockAttentionResidual model mirroring Inkling's exact state graph.

    Every stage after pre-loop (`v30`, `3A_rest`, `3B`, `Coda`, `out_query` AttnRes, message bank)
    is a PURE row-equivariant causal function of its explicit state inputs and `msgs`, using
    genuine softmax AttnRes over `[emb, h5, h35, h41, h47]` at `out_query`.
    Therefore, when `bug_mode is None`, all 6 algebraic conservation laws hold to ~1e-7.
    Optional `bug_mode` injects broken conservation mutants to test `--verify`.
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

        rng = np.random.default_rng(2027 + seed_offset + (0 if ckpt_name == "base" else 17))
        E = rng.normal(size=(self.n_slots, self.D)).astype(np.float32)
        # Give answer tokens a shared semantic feature direction u_ans (non-answers orthogonal to it)
        # so pure row-equivariant causal dot-product attention at answer-predicting sites (whose h5
        # carries resolved answer alignment along u_ans) focuses naturally on fact-token slots.
        u_ans = np.zeros((self.D,), dtype=np.float32)
        u_ans[0] = 1.0
        E[:, 0] = 0.0
        E /= np.linalg.norm(E, axis=-1, keepdims=True) + 1e-8
        ans_slots = [self.id_to_slot[word_tok.vocab[a]] for a in sorted(self.all_answers) if a in word_tok.vocab]
        for s_idx in ans_slots:
            E[s_idx] = (0.55 * u_ans + np.sqrt(1.0 - 0.55 ** 2) * E[s_idx]).astype(np.float32)
        self.E = E

        self.msg_queries = (rng.normal(size=(12, 4, self.D)) * 0.6).astype(np.float32)
        self.q_v30 = (rng.normal(size=(self.D,)) * 0.8).astype(np.float32)
        self.q_3a = (rng.normal(size=(self.D,)) * 0.8).astype(np.float32)
        self.q_3b = (rng.normal(size=(self.D,)) * 0.8).astype(np.float32)
        self.q_cd = (rng.normal(size=(self.D,)) * 0.8).astype(np.float32)
        self.out_query = (rng.normal(size=(self.D,)) * 1.1).astype(np.float32)
        self.norm = (1.0 + 0.05 * rng.normal(size=(self.D,))).astype(np.float32)

        def rand_proj(scale: float) -> np.ndarray:
            return (rng.normal(size=(self.D, self.D)) * scale).astype(np.float32)

        # Pure row-equivariant rank-1 fact-lookup head along u_ans (wording-agnostic).
        q_fact_boost = np.outer(u_ans, 14.0 * u_ans).astype(np.float32)
        k_fact_boost = np.outer(u_ans, 14.0 * u_ans).astype(np.float32)

        self.Wq_v30, self.Wk_v30 = rand_proj(0.25) + q_fact_boost, rand_proj(0.25) + k_fact_boost
        self.Wv_v30 = (0.85 * np.eye(self.D) + rand_proj(0.05)).astype(np.float32)
        self.Wq_3a, self.Wk_3a = rand_proj(0.25) + q_fact_boost, rand_proj(0.25) + k_fact_boost
        self.Wv_3a = (0.85 * np.eye(self.D) + rand_proj(0.05)).astype(np.float32)
        self.Wq_3b, self.Wk_3b = rand_proj(0.25) + q_fact_boost, rand_proj(0.25) + k_fact_boost
        self.Wv_3b = (0.85 * np.eye(self.D) + rand_proj(0.05)).astype(np.float32)
        self.Wq_cd, self.Wk_cd = rand_proj(0.25) + q_fact_boost, rand_proj(0.25) + k_fact_boost
        self.Wv_cd = (0.85 * np.eye(self.D) + rand_proj(0.05)).astype(np.float32)

        dot_e = E[self.id_to_slot[self.dot_id]]
        bias = 0.85 * dot_e + 0.15 * rng.normal(size=(self.D,)).astype(np.float32)
        self.p1_bias = bias / (np.linalg.norm(bias) + 1e-8)

        self.base_gain = 6.2 if ckpt_name == "base" else 7.8
        self.prov = dict(
            name=ckpt_name,
            mode="selftest",
            weights_header_sha256=sha256_bytes(f"toy-reread-{ckpt_name}-{seed_offset}".encode()),
            weights_bytes=int(E.nbytes),
            config_sha256=sha256_bytes(b"toy-reread-config-v1"),
            tokenizer_sha256=sha256_bytes(json.dumps(word_tok.vocab, sort_keys=True).encode()),
            runner_sha256=sha256_bytes(b"toy-reread-runner-v1"),
            lib_sha256=sha256_bytes(b"toy-reread-lib-v1"),
            runner_parity=0.0,
            fw_runner_parity=0.0,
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

    def _attnres(self, query: np.ndarray, states: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Exact Inkling BlockAttentionResidual in NumPy: states list of [N, D] -> (mixed [N, D], w [N, S])."""
        bank = _rms_np(np.stack(states, axis=-2))  # [N, S, D]
        w = _softmax_np((bank @ query) * (self.D ** -0.5), axis=-1)  # [N, S]
        mixed = (w[..., None] * bank).sum(axis=-2)  # [N, D]
        return mixed.astype(np.float32), w.astype(np.float32)

    def _causal_attn(self, x_bt: np.ndarray, Wq: np.ndarray, Wk: np.ndarray, Wv: np.ndarray) -> np.ndarray:
        """Pure row-equivariant causal self-attention on [B, T, D]."""
        B, T, D = x_bt.shape
        q = x_bt @ Wq
        k = x_bt @ Wk
        v = x_bt @ Wv
        scores = np.matmul(q, np.swapaxes(k, -1, -2)) * (D ** -0.5)
        tril = np.tril(np.ones((T, T), dtype=np.bool_))
        scores = np.where(tril[None, :, :], scores, -1e9)
        p = _softmax_np(scores, axis=-1)
        return np.matmul(p, v).astype(np.float32)

    def _messages(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        bank = _rms_np(np.stack([a, b], axis=-2))
        q_flat = self.msg_queries.reshape(-1, self.D)
        wts = _softmax_np((bank @ q_flat.T) * (self.D ** -0.5), axis=-2)
        return np.matmul(np.swapaxes(wts, -1, -2), bank).reshape(-1, 12, 4, self.D).astype(np.float32)

    def _run_v30(self, emb_v30: np.ndarray, h5_v30: np.ndarray, msgs: np.ndarray | None, B: int, T: int) -> np.ndarray:
        """Simulate Visit 30 (layer 6, block boundary): reads [emb_v30, h5_v30] via AttnRes -> h6."""
        mixed, _ = self._attnres(self.q_v30, [emb_v30, h5_v30])
        m_bt = mixed.reshape(B, T, self.D)
        ctx = self._causal_attn(m_bt, self.Wq_v30, self.Wk_v30, self.Wv_v30)
        if msgs is None:
            out = 0.25 * m_bt + 0.15 * ctx + 0.40 * self.p1_bias[None, None, :]
        else:
            m0 = msgs.reshape(B, T, 12, 4, self.D)[:, :, 0]  # layer 6 messages
            w_ch = np.array([0.16, 0.12, 0.52, 0.20], dtype=np.float32)[None, None, :, None]
            m_mix = (m0 * w_ch).sum(axis=2)
            out = 0.30 * m_bt + 0.22 * ctx + 0.36 * _rms_np(m_mix + 0.4 * m_bt) / np.sqrt(self.D)
        return out.reshape(B * T, self.D).astype(np.float32)

    def _run_3a_rest(
        self, emb_bank: np.ndarray, h5_bank: np.ndarray, h6: np.ndarray, msgs: np.ndarray | None, B: int, T: int
    ) -> np.ndarray:
        """Simulate Visits 31..35 (layers 7..11): reads [emb_bank, h5_bank, h6] -> h35."""
        mixed, _ = self._attnres(self.q_3a, [emb_bank, h5_bank, h6])
        m_bt = mixed.reshape(B, T, self.D)
        h6_bt = h6.reshape(B, T, self.D)
        emb_bt = emb_bank.reshape(B, T, self.D)
        h5_bt = h5_bank.reshape(B, T, self.D)
        ctx = self._causal_attn(0.45 * h6_bt + 0.35 * h5_bt + 0.20 * emb_bt, self.Wq_3a, self.Wk_3a, self.Wv_3a)
        if msgs is None:
            out = 0.25 * h6_bt + 0.18 * m_bt + 0.12 * ctx + 0.55 * self.p1_bias[None, None, :]
        else:
            m3a = msgs.reshape(B, T, 12, 4, self.D)[:, :, 1:6].mean(axis=2)
            w_ch = np.array([0.14, 0.10, 0.56, 0.20], dtype=np.float32)[None, None, :, None]
            m_mix = (m3a * w_ch).sum(axis=2)
            bias_proj = (m_mix * self.p1_bias[None, None, :]).sum(axis=-1, keepdims=True)
            m_clean = m_mix - 0.70 * bias_proj * self.p1_bias[None, None, :]
            out = (
                0.28 * h6_bt + 0.22 * m_bt + 0.16 * ctx
                + 0.62 * _rms_np(m_clean + 0.40 * h5_bt) / np.sqrt(self.D)
            )
        return out.reshape(B * T, self.D).astype(np.float32)

    def _run_3b_impl(
        self, emb_3b: np.ndarray, h5_3b: np.ndarray, h35_3b: np.ndarray, msgs: np.ndarray | None, B: int, T: int
    ) -> np.ndarray:
        """Simulate Visits 36..41 (layers 12..17): reads [emb_3b, h5_3b, h35_3b] -> h41."""
        mixed, _ = self._attnres(self.q_3b, [emb_3b, h5_3b, h35_3b])
        m_bt = mixed.reshape(B, T, self.D)
        emb_bt = emb_3b.reshape(B, T, self.D)
        h5_bt = h5_3b.reshape(B, T, self.D)
        h35_bt = h35_3b.reshape(B, T, self.D)
        ctx = self._causal_attn(0.50 * h35_bt + 0.30 * h5_bt + 0.20 * emb_bt, self.Wq_3b, self.Wk_3b, self.Wv_3b)
        if msgs is None:
            out = 0.38 * h35_bt + 0.22 * m_bt + 0.18 * ctx + 0.12 * h5_bt
        else:
            m3b = msgs.reshape(B, T, 12, 4, self.D)[:, :, 6:12].mean(axis=2)
            w_ch = np.array([0.20, 0.20, 0.42, 0.18], dtype=np.float32)[None, None, :, None]
            m_mix = (m3b * w_ch).sum(axis=2)
            bias_proj = (m_mix * self.p1_bias[None, None, :]).sum(axis=-1, keepdims=True)
            m_clean = m_mix - 0.70 * bias_proj * self.p1_bias[None, None, :]
            out = (
                0.42 * h35_bt + 0.22 * m_bt + 0.18 * ctx
                + 0.42 * _rms_np(m_clean + 0.40 * h35_bt) / np.sqrt(self.D)
            )
        return out.reshape(B * T, self.D).astype(np.float32)

    def _coda_with_fw(
        self, emb_coda: np.ndarray, h5_coda: np.ndarray, h35_coda: np.ndarray, h41: np.ndarray, B: int, T: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Simulate Coda (visits 42..47) -> h47, then exact 5-state out_query AttnRes over [emb, h5, h35, h41, h47]."""
        mixed_cd, _ = self._attnres(self.q_cd, [emb_coda, h5_coda, h35_coda, h41])
        m_bt = mixed_cd.reshape(B, T, self.D)
        emb_bt = emb_coda.reshape(B, T, self.D)
        h5_bt = h5_coda.reshape(B, T, self.D)
        h35_bt = h35_coda.reshape(B, T, self.D)
        h41_bt = h41.reshape(B, T, self.D)
        ctx = self._causal_attn(
            0.42 * h41_bt + 0.28 * h35_bt + 0.20 * h5_bt + 0.10 * emb_bt,
            self.Wq_cd, self.Wk_cd, self.Wv_cd,
        )
        h47 = (0.45 * h41_bt + 0.25 * m_bt + 0.22 * ctx + 0.08 * h35_bt).reshape(B * T, self.D).astype(np.float32)
        fin, fw = self._attnres(self.out_query, [emb_coda, h5_coda, h35_coda, h41, h47])
        y = (_rms_np(fin) * self.norm).astype(np.float32)
        if self.bug_mode == "broken_fw_sum":
            # Simulate buggy weight extraction that drops h47 mass (or breaks simplex normalization).
            fw = fw * np.float32(0.82)
        return y, fw

    def prefix_through_pass3(self, seqs: list[list[int]]) -> dict:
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
        emb = emb_bt.reshape(B * T, self.D)
        h5_raw = 0.20 * emb_bt + 0.58 * tgt_bt + 0.28 * noise_bt
        h5_bt = h5_raw / (np.linalg.norm(h5_raw, axis=-1, keepdims=True) + 1e-8)
        h5 = h5_bt.reshape(B * T, self.D).astype(np.float32)

        h6_p1 = self._run_v30(emb, h5, None, B, T)
        h11 = self._run_3a_rest(emb, h5, h6_p1, None, B, T)
        h17 = self._run_3b_impl(emb, h5, h11, None, B, T)
        fin_p1, fw_p1 = self._coda_with_fw(emb, h5, h11, h17, B, T)
        m2 = self._messages(h11, h17)

        h6_p2 = self._run_v30(emb, h5, m2, B, T)
        h23 = self._run_3a_rest(emb, h5, h6_p2, m2, B, T)
        h29 = self._run_3b_impl(emb, h5, h23, m2, B, T)
        fin_p2, fw_p2 = self._coda_with_fw(emb, h5, h23, h29, B, T)
        m3 = self._messages(h23, h29)

        h6_nat = self._run_v30(emb, h5, m3, B, T)
        h35_nat = self._run_3a_rest(emb, h5, h6_nat, m3, B, T)
        h41_nat = self._run_3b_impl(emb, h5, h35_nat, m3, B, T)
        fin_p3, fw_p3 = self._coda_with_fw(emb, h5, h35_nat, h41_nat, B, T)

        return dict(
            B=B, T=T, emb=emb, h5=h5, h6_nat=h6_nat, m3=m3,
            h35_nat=h35_nat, h41_nat=h41_nat,
            fin_p1=fin_p1, fw_p1=fw_p1,
            fin_p2=fin_p2, fw_p2=fw_p2,
            fin_p3=fin_p3, fw_p3=fw_p3,
        )

    def make_partner_index(self, B: int) -> np.ndarray:
        assert B % 2 == 0, f"expected even batch size for paired swap, got B={B}"
        return np.array([r ^ 1 for r in range(B)], dtype=np.int32)

    def swap_state_partners(self, x: np.ndarray, partner_idx: np.ndarray, B: int, T: int) -> np.ndarray:
        return x.reshape(B, T, self.D)[partner_idx].reshape(B * T, self.D).copy()

    def blend_state(self, own_x: np.ndarray, partner_x: np.ndarray, mask_bt: np.ndarray, B: int, T: int) -> np.ndarray:
        assert mask_bt.shape == (B, T) and mask_bt.dtype == np.bool_
        return np.where(
            mask_bt[..., None],
            partner_x.reshape(B, T, self.D),
            own_x.reshape(B, T, self.D),
        ).reshape(B * T, self.D).astype(np.float32)

    def run_pass3_full(
        self, emb_in, h5_in, m3_own, B: int, T: int, partner_idx=None, self_patch_m3: bool = False
    ):
        m_use = m3_own
        if self_patch_m3 and self.bug_mode == "broken_self_patch":
            m_use = m3_own + np.float32(0.18)
        h6 = self._run_v30(emb_in, h5_in, m_use, B, T)
        h35 = self._run_3a_rest(emb_in, h5_in, h6, m_use, B, T)
        h41 = self._run_3b_impl(emb_in, h5_in, h35, m_use, B, T)
        fin, fw = self._coda_with_fw(emb_in, h5_in, h35, h41, B, T)
        if self_patch_m3 and self.bug_mode == "broken_fw_conservation":
            # Keep fin exact, perturb fw on simplex to test fw-specific conservation check!
            fw = _softmax_np(np.log(np.clip(fw, 1e-12, 1.0)) + np.array([0.4, -0.2, 0.0, -0.1, -0.1], dtype=np.float32))
        return fin, fw

    def run_3a_split(self, h5_v30, emb_v30, emb_3a_bank, h5_3a_bank, m3_own, B: int, T: int, h6_cached=None):
        h6 = self._run_v30(emb_v30, h5_v30, m3_own, B, T) if h6_cached is None else h6_cached
        return self._run_3a_rest(emb_3a_bank, h5_3a_bank, h6, m3_own, B, T)

    def run_3b(self, emb_3b, h5_3b, h35_3b, m3_own, B: int, T: int, partner_idx=None, partner_m3: bool = False):
        if partner_m3:
            assert partner_idx is not None
            m_use = m3_own.reshape(B, T, 12, 4, self.D)[partner_idx].reshape(B * T, 12, 4, self.D)
        else:
            m_use = m3_own
        return self._run_3b_impl(emb_3b, h5_3b, h35_3b, m_use, B, T)

    def run_coda(self, emb_coda, h5_coda, h35_coda, h41, B: int, T: int):
        return self._coda_with_fw(emb_coda, h5_coda, h35_coda, h41, B, T)

    def run_pass3_from_h35(self, cache: dict, h35_patched):
        B, T = cache["B"], cache["T"]
        emb, h5, m3_own = cache["emb"], cache["h5"], cache["m3"]
        h41 = self._run_3b_impl(emb, h5, h35_patched, m3_own, B, T)
        coda_h35 = cache["h35_nat"] if self.bug_mode == "broken_h35_coda_carry" else h35_patched
        return self._coda_with_fw(emb, h5, coda_h35, h41, B, T)

    def extract_q2_hidden_and_fw(self, fin: np.ndarray, fw: np.ndarray, q2_pos: np.ndarray, T: int):
        B = len(q2_pos)
        at = np.array([r * T + int(q2_pos[r]) for r in range(B)], dtype=np.int32)
        return fin[at].copy(), fw[at].astype(np.float32).copy()

    def score_q2_hidden(
        self,
        hiddens: list[np.ndarray],
        orig_ans: np.ndarray,
        flip_ans: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        K = len(hiddens)
        assert K >= 1
        B = int(hiddens[0].shape[0])
        assert len(orig_ans) == B and len(flip_ans) == B
        y_all = hiddens[0] if K == 1 else np.concatenate(hiddens, axis=0)
        # Normalize like final_h scaling for stable logits
        y_norm = y_all / (np.linalg.norm(y_all, axis=-1, keepdims=True) + 1e-8)
        logits = self.base_gain * (y_norm @ self.E.T)
        logits = 30.0 * np.tanh(logits / 30.0)
        m = logits.max(axis=-1, keepdims=True)
        lp = logits - (m + np.log(np.exp(logits - m).sum(axis=-1, keepdims=True)))
        top1_slots = np.argmax(lp, axis=-1)
        top1 = self.slot_to_id[top1_slots].astype(np.int32).reshape(K, B)
        oa_slots = np.array([self.id_to_slot[int(x)] for x in orig_ans], dtype=np.int32)
        fa_slots = np.array([self.id_to_slot[int(x)] for x in flip_ans], dtype=np.int32)
        lp_kb = lp.reshape(K, B, self.n_slots)
        rows = np.arange(B, dtype=np.int32)
        pair_lp = np.stack([lp_kb[:, rows, oa_slots], lp_kb[:, rows, fa_slots]], axis=-1).astype(np.float32)
        return pair_lp, top1

    def check_inkrun_parity(self, seq0: list[int]) -> float:
        return 0.0

    def clear_cache(self):
        pass

    def close(self):
        pass


# --------------------------------------------------------------------------- core 30-arm surgical probe engine
def measure_reread_checkpoint(
    backend, pair_rows: list[dict], packed: dict[str, np.ndarray], spec: dict
) -> dict[str, np.ndarray]:
    """Run untouched Pass 1/2/3, all 30 surgical re-read/conflict-recovery arms, and Coda-carry check."""
    N = len(pair_rows)
    K = len(ARM_NAMES)
    channels = list(spec["channels"])
    assert channels == ["q", "k", "v", "mlp"], f"unexpected channel order: {channels}"
    bug_mode = getattr(backend, "bug_mode", None)

    pass_lp = np.zeros((N, 2, 3, 2), dtype=np.float32)
    pass_top1 = np.zeros((N, 2, 3), dtype=np.int32)
    pass_fw = np.zeros((N, 2, 3, N_FW_STATES), dtype=np.float32)
    arm_lp = np.zeros((N, 2, K, 2), dtype=np.float32)
    arm_top1 = np.zeros((N, 2, K), dtype=np.int32)
    arm_fw = np.zeros((N, 2, K, N_FW_STATES), dtype=np.float32)
    probe_h35_coda_lp = np.zeros((N, 2, 2), dtype=np.float32)
    probe_h35_coda_fw = np.zeros((N, 2, N_FW_STATES), dtype=np.float32)

    L0 = int(packed["seq_lens"][0])
    backend.check_inkrun_parity(packed["orig_ids"][0, :L0].tolist())

    for batch_idxs, T in iter_pair_batches(pair_rows, backend.max_tokens):
        P = len(batch_idxs)
        B = 2 * P
        seqs = []
        q2_b = np.zeros(B, dtype=np.int32)
        oa_b = np.zeros(B, dtype=np.int32)
        fa_b = np.zeros(B, dtype=np.int32)
        f0_mask = np.zeros((B, T), dtype=np.bool_)
        f1_mask = np.zeros((B, T), dtype=np.bool_)
        q2_mask = np.zeros((B, T), dtype=np.bool_)

        for j, pi in enumerate(batch_idxs):
            L = int(packed["seq_lens"][pi])
            assert L == T
            seqs.append(packed["orig_ids"][pi, :L].tolist())
            seqs.append(packed["flip_ids"][pi, :L].tolist())
            f0, f1 = int(packed["fact_pos"][pi, 0]), int(packed["fact_pos"][pi, 1])
            p2 = int(packed["q2_pred_pos"][pi])
            assert 0 < f0 < T and 0 < f1 < T and f0 != f1
            assert 0 < p2 < T - 1 and p2 != f0 and p2 != f1
            for d in (0, 1):
                r = 2 * j + d
                q2_b[r] = p2
                oa_b[r] = packed["orig_ans"][pi]
                fa_b[r] = packed["flip_ans"][pi]
                f0_mask[r, f0] = True
                f1_mask[r, f1] = True
                q2_mask[r, p2] = True

        fact_mask = f0_mask | f1_mask
        rest_mask = ~(fact_mask | q2_mask)
        mask_011 = q2_mask | rest_mask
        zeros_mask = np.zeros((B, T), dtype=np.bool_)
        ones_mask = np.ones((B, T), dtype=np.bool_)
        assert not (f0_mask & f1_mask).any()
        assert not (fact_mask & q2_mask).any()
        assert (fact_mask | mask_011).all()
        assert int(f0_mask.sum()) == B and int(f1_mask.sum()) == B and int(q2_mask.sum()) == B

        cache = backend.prefix_through_pass3(seqs)
        q2_hiddens: list = []
        q2_fws: list[np.ndarray] = []

        def push_res(fin, fw) -> int:
            slot = len(q2_hiddens)
            y, w = backend.extract_q2_hidden_and_fw(fin, fw, q2_b, T)
            assert w.shape == (B, N_FW_STATES)
            q2_hiddens.append(y)
            q2_fws.append(w)
            return slot

        p1_slot = push_res(cache.pop("fin_p1"), cache.pop("fw_p1"))
        p2_slot = push_res(cache.pop("fin_p2"), cache.pop("fw_p2"))
        p3_slot = push_res(cache.pop("fin_p3"), cache.pop("fw_p3"))

        arm_slots: dict[str, int] = {}

        def record(name: str, fin, fw):
            assert name in ARM_INDEX and name not in arm_slots, f"invalid or duplicate arm: {name!r}"
            arm_slots[name] = push_res(fin, fw)

        emb, h5, h6_nat = cache["emb"], cache["h5"], cache["h6_nat"]
        m3_own, h35_nat, h41_nat = cache["m3"], cache["h35_nat"], cache["h41_nat"]

        partner_idx = backend.make_partner_index(B)
        emb_other = backend.swap_state_partners(emb, partner_idx, B, T)
        h5_other = backend.swap_state_partners(h5, partner_idx, B, T)
        h35_other = backend.swap_state_partners(h35_nat, partner_idx, B, T)

        emb_fact = backend.blend_state(emb, emb_other, fact_mask, B, T)
        h5_fact = backend.blend_state(h5, h5_other, fact_mask, B, T)

        # ---- Group 0: Conservation Parity (1 arm)
        emb_self = backend.blend_state(emb, emb_other, zeros_mask, B, T)
        h5_self = backend.blend_state(h5, h5_other, zeros_mask, B, T)
        fin, fw = backend.run_pass3_full(emb_self, h5_self, m3_own, B, T, partner_idx=partner_idx, self_patch_m3=True)
        record("self_patch", fin, fw)
        del emb_self, h5_self, fin, fw

        # ---- Group 1: Inside (h5, emb)@fact_pos — Component & Bank-vs-Entry Split (6 arms)
        # 1a. Direct unsplit anchor (= r1581's cf_pre_fact_fresh_m3)
        fin, fw = backend.run_pass3_full(emb_fact, h5_fact, m3_own, B, T)
        record("pre_emb_and_h5_fact_all_stages", fin, fw)
        del fin, fw

        # 1b. emb@fact ONLY vs h5@fact ONLY (entering all of Pass 3 + Coda)
        fin, fw = backend.run_pass3_full(emb_fact, h5, m3_own, B, T)
        record("pre_emb_fact_only", fin, fw)
        del fin, fw

        fin, fw = backend.run_pass3_full(emb, h5_fact, m3_own, B, T)
        record("pre_h5_fact_only", fin, fw)
        del fin, fw

        # 1c. h5@fact ONLY as Visit-30 entry (layer 6); downstream AttnRes bank (layers 7..23 + out_query) stays own
        h35_v30 = backend.run_3a_split(h5_fact, emb, emb, h5, m3_own, B, T)
        h41_v30 = backend.run_3b(emb, h5, h35_v30, m3_own, B, T)
        fin, fw = backend.run_coda(emb, h5, h35_v30, h41_v30, B, T)
        record("pre_h5_entry_v30_only", fin, fw)
        del h35_v30, h41_v30, fin, fw

        # 1d. h5@fact ONLY in AttnRes bank blocks[1] (layers 7..23 + out_query); Visit-30 entry stays h5_own (-> h6_nat)
        h35_h5b = backend.run_3a_split(h5, emb, emb, h5_fact, m3_own, B, T, h6_cached=h6_nat)
        h41_h5b = backend.run_3b(emb, h5_fact, h35_h5b, m3_own, B, T)
        fin, fw = backend.run_coda(emb, h5_fact, h35_h5b, h41_h5b, B, T)
        record("pre_h5_bank_only", fin, fw)
        del h35_h5b, h41_h5b, fin, fw

        # 1e. Full AttnRes bank [emb_fact, h5_fact] (emb_fact layers 6..23, h5_fact layers 7..23); Visit-30 h stays h5_own
        h35_bk = backend.run_3a_split(h5, emb_fact, emb_fact, h5_fact, m3_own, B, T)
        h41_bk = backend.run_3b(emb_fact, h5_fact, h35_bk, m3_own, B, T)
        fin, fw = backend.run_coda(emb_fact, h5_fact, h35_bk, h41_bk, B, T)
        record("pre_bank_emb_h5_only", fin, fw)
        del h35_bk, h41_bk, fin, fw

        # ---- Group 2: Stage Read Lattice 3A / 3B / Coda (7 arms, exact algebraic intermediate reuse)
        # Branch A: 3A sees (emb_fact, h5_fact) via run_3a_split
        h35_f = backend.run_3a_split(h5_fact, emb_fact, emb_fact, h5_fact, m3_own, B, T)

        h41_a = backend.run_3b(emb, h5, h35_f, m3_own, B, T)
        fin, fw = backend.run_coda(emb, h5, h35_f, h41_a, B, T)
        record("pre_fact_3a_only", fin, fw)
        del fin, fw
        fin, fw = backend.run_coda(emb_fact, h5_fact, h35_f, h41_a, B, T)
        record("pre_fact_3a_coda", fin, fw)
        del h41_a, fin, fw

        h41_ab = backend.run_3b(emb_fact, h5_fact, h35_f, m3_own, B, T)
        fin, fw = backend.run_coda(emb, h5, h35_f, h41_ab, B, T)
        record("pre_fact_3a_3b", fin, fw)
        del fin, fw
        coda_emb_all = emb if bug_mode == "broken_stage_split" else emb_fact
        coda_h5_all = h5 if bug_mode == "broken_stage_split" else h5_fact
        fin, fw = backend.run_coda(coda_emb_all, coda_h5_all, h35_f, h41_ab, B, T)
        record("pre_fact_3a_3b_coda", fin, fw)
        del h35_f, h41_ab, fin, fw

        # Branch B: 3A sees own (emb, h5) -> exact h35_nat (and h41_nat when 3B is also own)
        fin, fw = backend.run_coda(emb_fact, h5_fact, h35_nat, h41_nat, B, T)
        record("pre_fact_coda_only", fin, fw)
        del fin, fw

        h41_b = backend.run_3b(emb_fact, h5_fact, h35_nat, m3_own, B, T)
        fin, fw = backend.run_coda(emb, h5, h35_nat, h41_b, B, T)
        record("pre_fact_3b_only", fin, fw)
        del fin, fw
        fin, fw = backend.run_coda(emb_fact, h5_fact, h35_nat, h41_b, B, T)
        record("pre_fact_3b_coda", fin, fw)
        del h41_b, fin, fw

        del emb_fact, h5_fact

        # ---- Group 3: Fact-Slot f0 (target c_q2) vs f1 (alt c_alt) Split on (h5, emb) (3 arms)
        emb_f0 = backend.blend_state(emb, emb_other, f0_mask, B, T)
        h5_f0 = backend.blend_state(h5, h5_other, f0_mask, B, T)
        fin, fw = backend.run_pass3_full(emb_f0, h5_f0, m3_own, B, T)
        record("pre_fact_f0_only", fin, fw)
        del fin, fw

        # Sequential disjoint union: blend(blend(own, other, f0), other, f1) -> must match @fact identically.
        f1_union_mask = zeros_mask if bug_mode == "broken_f0_f1_union" else f1_mask
        emb_f01 = backend.blend_state(emb_f0, emb_other, f1_union_mask, B, T)
        h5_f01 = backend.blend_state(h5_f0, h5_other, f1_union_mask, B, T)
        del emb_f0, h5_f0
        fin, fw = backend.run_pass3_full(emb_f01, h5_f01, m3_own, B, T)
        record("pre_fact_f0_and_f1", fin, fw)
        del emb_f01, h5_f01, fin, fw

        emb_f1 = backend.blend_state(emb, emb_other, f1_mask, B, T)
        h5_f1 = backend.blend_state(h5, h5_other, f1_mask, B, T)
        fin, fw = backend.run_pass3_full(emb_f1, h5_f1, m3_own, B, T)
        record("pre_fact_f1_only", fin, fw)
        del emb_f1, h5_f1, fin, fw

        # ---- Group 4: Non-Monotonic h35_011 -> h35_111 — 3B Input vs Coda AttnRes Split (11 arms)
        # 4a. h35_100 (@fact)
        h35_100 = backend.blend_state(h35_nat, h35_other, fact_mask, B, T)
        h41_100 = backend.run_3b(emb, h5, h35_100, m3_own, B, T)
        fin, fw = backend.run_coda(emb, h5, h35_nat, h41_100, B, T)
        record("h35_100_3b_only", fin, fw)
        del fin, fw
        fin, fw = backend.run_coda(emb, h5, h35_100, h41_100, B, T)
        record("h35_100_3b_and_coda", fin, fw)
        del h41_100, fin, fw
        fin, fw = backend.run_coda(emb, h5, h35_100, h41_nat, B, T)
        record("h35_100_coda_only", fin, fw)
        del h35_100, fin, fw

        # 4b. h35_011 (@q2_pred + @rest)
        h35_011_s = backend.blend_state(h35_nat, h35_other, mask_011, B, T)
        fin, fw = backend.run_pass3_from_h35(cache, h35_011_s)
        record("h35_011", fin, fw)
        del fin, fw
        h41_011 = backend.run_3b(emb, h5, h35_011_s, m3_own, B, T)
        fin, fw = backend.run_coda(emb, h5, h35_nat, h41_011, B, T)
        record("h35_011_3b_only", fin, fw)
        del fin, fw
        coda_h35_011 = h35_nat if bug_mode == "broken_h35_011_split" else h35_011_s
        fin, fw = backend.run_coda(emb, h5, coda_h35_011, h41_011, B, T)
        record("h35_011_3b_and_coda", fin, fw)
        del h41_011, fin, fw
        fin, fw = backend.run_coda(emb, h5, h35_011_s, h41_nat, B, T)
        record("h35_011_coda_only", fin, fw)
        del h35_011_s, fin, fw

        # 4c. h35_111 (all positions)
        h35_111_s = backend.blend_state(h35_nat, h35_other, ones_mask, B, T)
        fin, fw = backend.run_pass3_from_h35(cache, h35_111_s)
        record("h35_111", fin, fw)
        del fin, fw
        h41_111 = backend.run_3b(emb, h5, h35_111_s, m3_own, B, T)
        fin, fw = backend.run_coda(emb, h5, h35_nat, h41_111, B, T)
        record("h35_111_3b_only", fin, fw)
        del fin, fw
        h41_111_use = h41_nat if bug_mode == "broken_h35_111_split" else h41_111
        fin, fw = backend.run_coda(emb, h5, h35_111_s, h41_111_use, B, T)
        record("h35_111_3b_and_coda", fin, fw)
        del h41_111, fin, fw
        fin, fw = backend.run_coda(emb, h5, h35_111_s, h41_nat, B, T)
        record("h35_111_coda_only", fin, fw)
        del h35_111_s, fin, fw

        # ---- Group 5: Fact-Slot f0 vs f1 on h35_011 -> h35_111 (2 arms)
        h35_f0_011_s = backend.blend_state(h35_nat, h35_other, f0_mask | mask_011, B, T)
        fin, fw = backend.run_pass3_from_h35(cache, h35_f0_011_s)
        record("h35_f0_011", fin, fw)
        del h35_f0_011_s, fin, fw

        h35_f1_011_s = backend.blend_state(h35_nat, h35_other, f1_mask | mask_011, B, T)
        fin, fw = backend.run_pass3_from_h35(cache, h35_f1_011_s)
        record("h35_f1_011", fin, fw)
        del h35_f1_011_s, fin, fw

        assert len(arm_slots) == K, f"recorded {len(arm_slots)} arms != {K}"

        # ---- Exact Coda-carry conservation check (per-layer partner m3, zero 1.78 GB clone):
        # Passing partner (emb, h5, h35, m3) through 3B + Coda MUST reproduce partner nat_p3 identically.
        h41_chk = backend.run_3b(
            emb_other, h5_other, h35_other, m3_own, B, T, partner_idx=partner_idx, partner_m3=True
        )
        coda_chk_h35 = h35_nat if bug_mode == "broken_h35_coda_carry" else h35_other
        fin_chk, fw_chk = backend.run_coda(emb_other, h5_other, coda_chk_h35, h41_chk, B, T)
        coda_chk_slot = push_res(fin_chk, fw_chk)
        del h41_chk, fin_chk, fw_chk

        # ---- Free ALL full-sequence states & m3 BEFORE scoring all 34 * B Q2 hidden vectors in ONE call!
        del cache, emb, h5, h6_nat, m3_own, h35_nat, h41_nat, emb_other, h5_other, h35_other, partner_idx
        all_lp, all_top1 = backend.score_q2_hidden(q2_hiddens, oa_b, fa_b)
        del q2_hiddens

        for p_idx, slot in enumerate((p1_slot, p2_slot, p3_slot)):
            plp, pt1, pfw = all_lp[slot], all_top1[slot], q2_fws[slot]
            for j, pi in enumerate(batch_idxs):
                pass_lp[pi, 0, p_idx] = plp[2 * j]
                pass_lp[pi, 1, p_idx] = plp[2 * j + 1]
                pass_top1[pi, 0, p_idx] = pt1[2 * j]
                pass_top1[pi, 1, p_idx] = pt1[2 * j + 1]
                pass_fw[pi, 0, p_idx] = pfw[2 * j]
                pass_fw[pi, 1, p_idx] = pfw[2 * j + 1]

        for aname, slot in arm_slots.items():
            k = ARM_INDEX[aname]
            alp, at1, afw = all_lp[slot], all_top1[slot], q2_fws[slot]
            for j, pi in enumerate(batch_idxs):
                arm_lp[pi, 0, k] = alp[2 * j]
                arm_lp[pi, 1, k] = alp[2 * j + 1]
                arm_top1[pi, 0, k] = at1[2 * j]
                arm_top1[pi, 1, k] = at1[2 * j + 1]
                arm_fw[pi, 0, k] = afw[2 * j]
                arm_fw[pi, 1, k] = afw[2 * j + 1]

        clp, cfw = all_lp[coda_chk_slot], q2_fws[coda_chk_slot]
        for j, pi in enumerate(batch_idxs):
            probe_h35_coda_lp[pi, 0] = clp[2 * j]
            probe_h35_coda_lp[pi, 1] = clp[2 * j + 1]
            probe_h35_coda_fw[pi, 0] = cfw[2 * j]
            probe_h35_coda_fw[pi, 1] = cfw[2 * j + 1]

        del q2_fws, all_lp, all_top1
        backend.clear_cache()

    if bug_mode == "nan_arm":
        arm_lp[0, 0, ARM_INDEX["pre_fact_3a_only"], 0] = np.float32(np.nan)

    return dict(
        pass_lp=pass_lp,
        pass_top1=pass_top1,
        pass_fw=pass_fw,
        arm_lp=arm_lp,
        arm_top1=arm_top1,
        arm_fw=arm_fw,
        probe_h35_coda_lp=probe_h35_coda_lp,
        probe_h35_coda_fw=probe_h35_coda_fw,
    )


def save_reread_shard(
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
    """Write one compact compressed .npz shard `probe_reread_{wording}_{ckpt}.npz` and assert <= maxShardBytes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = int(spec["gates"]["maxShardBytes"])
    ckpt_names = list(per_ckpt.keys())
    suffix = f"_{ckpt_names[0]}" if len(ckpt_names) == 1 else ""

    arrays: dict[str, np.ndarray] = dict(packed)
    for cname in ckpt_names:
        rec = per_ckpt[cname]
        for k in REQUIRED_CKPT_ARRAYS:
            arr = rec[k]
            if (not allow_nonfinite) and arr.dtype.kind == "f":
                assert np.isfinite(arr).all(), f"non-finite values in {cname}:{k}"
            arrays[f"{cname}:{k}"] = arr

    meta = dict(
        schema=SCHEMA,
        spec_sha256=pairs_mod.spec_sha256(spec),
        spec=spec,
        split=split_name,
        wording=wording,
        count=int(packed["seq_lens"].shape[0]),
        channels=list(spec["channels"]),
        arm_names=list(ARM_NAMES),
        fw_state_names=list(FW_STATE_NAMES),
        checkpoint_names=ckpt_names,
        checkpoints=ckpt_provs,
        script_sha256=sha256_file(Path(__file__).resolve()),
        pairs_sha256=sha256_file(Path(pairs_mod.__file__).resolve()),
        elapsed_sec=round(float(elapsed_sec), 3),
    )
    if meta_overrides:
        meta.update(meta_overrides)

    fname = f"probe_reread_{wording}{suffix}.npz"
    dest = out_dir / fname
    tmp = out_dir / f".{fname}.tmp.npz"
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta, sort_keys=True)), **arrays)
    tmp.rename(dest)
    sz = dest.stat().st_size
    assert sz <= max_bytes, f"shard {dest.name} is {sz} bytes > maxShardBytes={max_bytes}"
    return dest


# --------------------------------------------------------------------------- Offline verifier & summary reporter
def collect_shard_paths(paths: list[str | Path]) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            for cand in sorted(p.rglob("*.npz")):
                rp = cand.resolve()
                if rp not in seen:
                    seen.add(rp)
                    found.append(cand)
        elif p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append(p)
        else:
            raise FileNotFoundError(f"path not found: {p}")
    return found


def _shard_display_keys(shard_paths: list[Path]) -> dict[Path, str]:
    if not shard_paths:
        return {}
    resolved = [p.resolve() for p in shard_paths]
    if len(resolved) == 1:
        return {shard_paths[0]: shard_paths[0].name}
    common = Path(os.path.commonpath([str(p.parent) for p in resolved]))
    out: dict[Path, str] = {}
    for orig, res in zip(shard_paths, resolved):
        try:
            rel = res.relative_to(common).as_posix()
        except ValueError:
            rel = str(orig)
        out[orig] = rel
    return out


def _seed_int(spec: dict, tag: str) -> int:
    h = hashlib.sha256(f"{spec['seed']}/probe_reread/{tag}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little")


def paired_bootstrap_ci(values: np.ndarray, spec: dict, tag: str, n_boot: int = 1000) -> tuple[float, float]:
    """Deterministic 1,000-resample paired bootstrap 95% confidence interval."""
    v = np.asarray(values, dtype=np.float64)
    assert v.ndim == 1 and len(v) >= 1
    rng = np.random.default_rng(_seed_int(spec, tag))
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def verify_reread_shard(shard_path: Path, spec: dict, n_boot: int = 1000) -> tuple[list[tuple[str, str]], dict]:
    """Verify all structural, provenance, simplex, and algebraic conservation laws on one shard."""
    errors: list[tuple[str, str]] = []

    def fail(code: str, msg: str):
        errors.append((code, msg))

    gates = spec["gates"]
    tol = float(gates["parityTol"])
    max_bytes = int(gates["maxShardBytes"])
    max_seq = int(gates["maxSeqLen"])
    eot = int(spec["eotTokenId"])
    valid_depths = set(int(d) for d in spec["depths"])

    sz = shard_path.stat().st_size
    if sz > max_bytes:
        fail("SHARD_TOO_LARGE", f"{shard_path.name}: {sz} bytes > maxShardBytes={max_bytes}")

    try:
        z = np.load(shard_path, allow_pickle=False)
    except Exception as exc:
        fail("BAD_NPZ", f"{shard_path.name}: {exc}")
        return errors, {}

    if "meta" not in z:
        fail("MISSING_META", f"{shard_path.name}: missing meta")
        return errors, {}
    try:
        meta = json.loads(str(z["meta"]))
    except Exception as exc:
        fail("MISSING_META", f"{shard_path.name}: invalid meta JSON: {exc}")
        return errors, {}

    for k in REQUIRED_META_KEYS:
        if k not in meta:
            fail("MISSING_META", f"missing meta key {k!r}")
    if errors:
        return errors, {"meta": meta}

    if meta["schema"] != SCHEMA:
        fail("BAD_META", f"unexpected schema {meta['schema']!r} != {SCHEMA!r}")
    want_spec_sha = pairs_mod.spec_sha256(spec)
    if meta["spec_sha256"] != want_spec_sha:
        fail("BAD_SPEC_DIGEST", f"spec_sha256 {meta['spec_sha256']} != {want_spec_sha}")
    if meta["channels"] != list(spec["channels"]):
        fail("BAD_META", f"channels {meta['channels']} != {spec['channels']}")
    if list(meta["arm_names"]) != list(ARM_NAMES):
        fail("BAD_ARMS", f"arm_names length/order mismatch ({len(meta['arm_names'])} vs {len(ARM_NAMES)})")
    if list(meta["fw_state_names"]) != list(FW_STATE_NAMES):
        fail("BAD_META", f"fw_state_names {meta['fw_state_names']} != {list(FW_STATE_NAMES)}")
    for dk in ("script_sha256", "pairs_sha256"):
        if not _is_hex64(meta[dk]):
            fail("BAD_DIGEST", f"meta[{dk!r}] is not 64-hex SHA-256")
    if isinstance(meta.get("spec"), dict) and "assumptionClasses" in meta["spec"]:
        fail("LEAKED_ANSWER_KEY", "shard meta.spec contains forbidden assumptionClasses")

    for arr_k in REQUIRED_INPUT_ARRAYS:
        if arr_k not in z:
            fail("MISSING_ARRAY", f"missing input array {arr_k!r}")
    if any(c == "MISSING_ARRAY" for c, _ in errors):
        return errors, {"meta": meta}

    orig_ids = z["orig_ids"]
    flip_ids = z["flip_ids"]
    seq_lens = z["seq_lens"]
    fact_pos = z["fact_pos"]
    q1_pred_pos = z["q1_pred_pos"]
    q2_pred_pos = z["q2_pred_pos"]
    orig_ans = z["orig_ans"]
    flip_ans = z["flip_ans"]
    depths = z["depths"]

    N = int(seq_lens.shape[0])
    if N != int(meta["count"]) or N < 1:
        fail("BAD_SHAPE", f"count mismatch: seq_lens.shape={seq_lens.shape}, meta.count={meta['count']}")
        return errors, {"meta": meta}

    split_name = str(meta["split"])
    splits_cfg = spec.get("splits", {})
    if split_name not in splits_cfg or N != int(splits_cfg[split_name]):
        fail("BROKEN_COUNT_MISMATCH", f"split {split_name!r} has {N} pairs != spec.splits={splits_cfg.get(split_name)}")

    if orig_ids.shape != flip_ids.shape or orig_ids.ndim != 2 or orig_ids.shape[0] != N:
        fail("BAD_SHAPE", f"orig_ids/flip_ids shape mismatch: {orig_ids.shape} vs {flip_ids.shape}")
        return errors, {"meta": meta}
    if fact_pos.shape != (N, 2) or q1_pred_pos.shape != (N,) or q2_pred_pos.shape != (N,):
        fail("BAD_SHAPE", "position array shape mismatch")
        return errors, {"meta": meta}

    missing_eot = 0
    bad_pred = 0
    bad_pair = 0
    for i in range(N):
        L = int(seq_lens[i])
        if L < 4 or L >= max_seq or L > orig_ids.shape[1]:
            fail("SEQ_TOO_LONG", f"pair {i}: invalid seq_len {L}")
            continue
        if int(orig_ids[i, 0]) != eot or int(flip_ids[i, 0]) != eot:
            missing_eot += 1
        p1, p2 = int(q1_pred_pos[i]), int(q2_pred_pos[i])
        oa, fa = int(orig_ans[i]), int(flip_ans[i])
        f0, f1 = int(fact_pos[i, 0]), int(fact_pos[i, 1])
        if (
            p2 < 1
            or p2 + 1 >= L
            or int(orig_ids[i, p2]) != int(flip_ids[i, p2])
            or int(orig_ids[i, p2]) == oa
            or int(orig_ids[i, p2 + 1]) != oa
            or int(flip_ids[i, p2 + 1]) != fa
        ):
            bad_pred += 1
            continue
        if oa == fa or int(depths[i]) not in valid_depths:
            bad_pair += 1
            continue
        diffs = np.where(orig_ids[i, :L] != flip_ids[i, :L])[0].tolist()
        if (
            diffs != sorted([f0, f1, p2 + 1])
            or int(orig_ids[i, f0]) != oa
            or int(flip_ids[i, f0]) != fa
            or int(orig_ids[i, f1]) != fa
            or int(flip_ids[i, f1]) != oa
            or not (0 < f0 < p1 and 0 < f1 < p1 and p1 + 1 < p2)
            or int(orig_ids[i, p1 + 1]) != int(flip_ids[i, p1 + 1])
        ):
            bad_pair += 1

    if missing_eot:
        fail("MISSING_EOT", f"{missing_eot}/{N} pairs missing EOT={eot} at index 0")
    if bad_pred:
        fail("BROKEN_WRONG_PRED_SITE", f"{bad_pred}/{N} pairs fail Q2 prediction-site invariant")
    if bad_pair:
        fail("BAD_PAIR_INVARIANT", f"{bad_pair}/{N} pairs fail counterfactual diff/Q1 invariants")

    ckpt_names = list(meta["checkpoint_names"])
    if not ckpt_names:
        fail("BAD_META", "empty checkpoint_names")
        return errors, {"meta": meta}

    K = len(ARM_NAMES)
    wording = str(meta["wording"])
    ckpt_reports: dict[str, dict] = {}

    for cname in ckpt_names:
        prov = meta["checkpoints"].get(cname)
        if not isinstance(prov, dict):
            fail("MISSING_META", f"missing checkpoint provenance for {cname!r}")
            continue
        for dk in ("weights_header_sha256", "config_sha256", "tokenizer_sha256", "runner_sha256", "lib_sha256"):
            if not _is_hex64(prov.get(dk)):
                fail("BAD_DIGEST", f"{cname}: provenance[{dk!r}] is not 64-hex SHA-256")

        missing_k = [k for k in REQUIRED_CKPT_ARRAYS if f"{cname}:{k}" not in z]
        if missing_k:
            fail("MISSING_ARRAY", f"{cname}: missing arrays {missing_k}")
            continue

        pass_lp = z[f"{cname}:pass_lp"]
        pass_top1 = z[f"{cname}:pass_top1"]
        pass_fw = z[f"{cname}:pass_fw"]
        arm_lp = z[f"{cname}:arm_lp"]
        arm_top1 = z[f"{cname}:arm_top1"]
        arm_fw = z[f"{cname}:arm_fw"]
        probe_coda_lp = z[f"{cname}:probe_h35_coda_lp"]
        probe_coda_fw = z[f"{cname}:probe_h35_coda_fw"]

        want_shapes = [
            ("pass_lp", pass_lp.shape, (N, 2, 3, 2)),
            ("pass_top1", pass_top1.shape, (N, 2, 3)),
            ("pass_fw", pass_fw.shape, (N, 2, 3, N_FW_STATES)),
            ("arm_lp", arm_lp.shape, (N, 2, K, 2)),
            ("arm_top1", arm_top1.shape, (N, 2, K)),
            ("arm_fw", arm_fw.shape, (N, 2, K, N_FW_STATES)),
            ("probe_h35_coda_lp", probe_coda_lp.shape, (N, 2, 2)),
            ("probe_h35_coda_fw", probe_coda_fw.shape, (N, 2, N_FW_STATES)),
        ]
        shape_bad = False
        for nm, got_s, want_s in want_shapes:
            if got_s != want_s:
                fail("BAD_SHAPE", f"{cname}:{nm} shape {got_s} != {want_s}")
                shape_bad = True
        if shape_bad:
            continue

        non_finite = False
        for nm, arr in (
            ("pass_lp", pass_lp),
            ("pass_fw", pass_fw),
            ("arm_lp", arm_lp),
            ("arm_fw", arm_fw),
            ("probe_h35_coda_lp", probe_coda_lp),
            ("probe_h35_coda_fw", probe_coda_fw),
        ):
            if not np.isfinite(arr).all():
                fail("NON_FINITE", f"{cname}:{nm} contains NaN/Inf")
                non_finite = True
        if non_finite:
            continue

        nat_p3 = pass_lp[:, :, 2, :]
        nat_p3_fw = pass_fw[:, :, 2, :]
        partner_nat_p3 = nat_p3[:, ::-1, :]
        partner_nat_p3_fw = nat_p3_fw[:, ::-1, :]

        # Conservation Law 1: self_patch == nat_p3 (lp & fw)
        d_self = float(np.max(np.abs(arm_lp[:, :, ARM_INDEX["self_patch"], :] - nat_p3)))
        d_self_fw = float(np.max(np.abs(arm_fw[:, :, ARM_INDEX["self_patch"], :] - nat_p3_fw)))
        if d_self > tol:
            fail("PARITY_FAIL", f"{cname}: self_patch lp max diff {d_self:.3e} > parityTol={tol:.1e}")
        if d_self_fw > tol:
            fail("BROKEN_FW_CONSERVATION", f"{cname}: self_patch fw max diff {d_self_fw:.3e} > parityTol={tol:.1e}")

        # Conservation Law 2: pre_emb_and_h5_fact_all_stages == pre_fact_3a_3b_coda (lp & fw)
        k_all = ARM_INDEX["pre_emb_and_h5_fact_all_stages"]
        k_3abc = ARM_INDEX["pre_fact_3a_3b_coda"]
        d_stage = float(np.max(np.abs(arm_lp[:, :, k_3abc, :] - arm_lp[:, :, k_all, :])))
        d_stage_fw = float(np.max(np.abs(arm_fw[:, :, k_3abc, :] - arm_fw[:, :, k_all, :])))
        if d_stage > tol:
            fail(
                "BROKEN_STAGE_CONSERVATION",
                f"{cname}: pre_fact_3a_3b_coda vs pre_emb_and_h5_fact_all_stages lp diff {d_stage:.3e} > {tol:.1e}",
            )
        if d_stage_fw > tol:
            fail(
                "BROKEN_FW_CONSERVATION",
                f"{cname}: pre_fact_3a_3b_coda vs pre_emb_and_h5_fact_all_stages fw diff {d_stage_fw:.3e} > {tol:.1e}",
            )

        # Conservation Law 3: pre_fact_f0_and_f1 == pre_emb_and_h5_fact_all_stages (lp & fw)
        k_f01 = ARM_INDEX["pre_fact_f0_and_f1"]
        d_f01 = float(np.max(np.abs(arm_lp[:, :, k_f01, :] - arm_lp[:, :, k_all, :])))
        d_f01_fw = float(np.max(np.abs(arm_fw[:, :, k_f01, :] - arm_fw[:, :, k_all, :])))
        if d_f01 > tol:
            fail(
                "BROKEN_F0_F1_CONSERVATION",
                f"{cname}: pre_fact_f0_and_f1 vs pre_emb_and_h5_fact_all_stages lp diff {d_f01:.3e} > {tol:.1e}",
            )
        if d_f01_fw > tol:
            fail(
                "BROKEN_FW_CONSERVATION",
                f"{cname}: pre_fact_f0_and_f1 vs pre_emb_and_h5_fact_all_stages fw diff {d_f01_fw:.3e} > {tol:.1e}",
            )

        # Conservation Law 4a: h35_011_3b_and_coda == h35_011 (lp & fw)
        k_011 = ARM_INDEX["h35_011"]
        k_011_s = ARM_INDEX["h35_011_3b_and_coda"]
        d_011 = float(np.max(np.abs(arm_lp[:, :, k_011_s, :] - arm_lp[:, :, k_011, :])))
        d_011_fw = float(np.max(np.abs(arm_fw[:, :, k_011_s, :] - arm_fw[:, :, k_011, :])))
        if d_011 > tol:
            fail(
                "BROKEN_H35_011_CONSERVATION",
                f"{cname}: h35_011_3b_and_coda vs h35_011 lp diff {d_011:.3e} > {tol:.1e}",
            )
        if d_011_fw > tol:
            fail(
                "BROKEN_FW_CONSERVATION",
                f"{cname}: h35_011_3b_and_coda vs h35_011 fw diff {d_011_fw:.3e} > {tol:.1e}",
            )

        # Conservation Law 4b: h35_111_3b_and_coda == h35_111 (lp & fw)
        k_111 = ARM_INDEX["h35_111"]
        k_111_s = ARM_INDEX["h35_111_3b_and_coda"]
        d_111 = float(np.max(np.abs(arm_lp[:, :, k_111_s, :] - arm_lp[:, :, k_111, :])))
        d_111_fw = float(np.max(np.abs(arm_fw[:, :, k_111_s, :] - arm_fw[:, :, k_111, :])))
        if d_111 > tol:
            fail(
                "BROKEN_H35_111_CONSERVATION",
                f"{cname}: h35_111_3b_and_coda vs h35_111 lp diff {d_111:.3e} > {tol:.1e}",
            )
        if d_111_fw > tol:
            fail(
                "BROKEN_FW_CONSERVATION",
                f"{cname}: h35_111_3b_and_coda vs h35_111 fw diff {d_111_fw:.3e} > {tol:.1e}",
            )

        # Conservation Law 5: out_query AttnRes weights fw lie on the 5-simplex (sum == 1.0 within 1e-5, >= 0)
        fw_sum_err = max(
            float(np.max(np.abs(pass_fw.sum(axis=-1) - 1.0))),
            float(np.max(np.abs(arm_fw.sum(axis=-1) - 1.0))),
            float(np.max(np.abs(probe_coda_fw.sum(axis=-1) - 1.0))),
        )
        fw_min = min(float(pass_fw.min()), float(arm_fw.min()), float(probe_coda_fw.min()))
        if fw_sum_err > tol or fw_min < -tol:
            fail(
                "BROKEN_FW_SUM",
                f"{cname}: out_query fw simplex violated: max|sum-1|={fw_sum_err:.3e}, min={fw_min:.3e}",
            )

        # Conservation Law 6: independent Coda-carry conservation check (partner 3B + Coda == partner nat_p3)
        d_h35_coda = float(np.max(np.abs(probe_coda_lp - partner_nat_p3)))
        d_h35_coda_fw = float(np.max(np.abs(probe_coda_fw - partner_nat_p3_fw)))
        if d_h35_coda > tol:
            fail(
                "BROKEN_H35_CODA",
                f"{cname}: probe_h35_coda vs partner nat_p3 lp diff {d_h35_coda:.3e} > {tol:.1e}",
            )
        if d_h35_coda_fw > tol:
            fail(
                "BROKEN_FW_CONSERVATION",
                f"{cname}: probe_h35_coda vs partner nat_p3 fw diff {d_h35_coda_fw:.3e} > {tol:.1e}",
            )

        # Per-pass and per-arm pair-level statistics
        pass_ok = (pass_top1[:, 0, :] == orig_ans[:, None]) & (pass_top1[:, 1, :] == flip_ans[:, None])
        pass_lo = 0.5 * (
            (pass_lp[:, 0, :, 0] - pass_lp[:, 0, :, 1]) + (pass_lp[:, 1, :, 1] - pass_lp[:, 1, :, 0])
        ).astype(np.float64)

        nat_ok = pass_ok[:, 2]
        nat_lo = pass_lo[:, 2]
        nat_fw_mean = nat_p3_fw.reshape(-1, N_FW_STATES).mean(axis=0).astype(np.float64).tolist()

        arms_summary = []
        for k, aname in enumerate(ARM_NAMES):
            a_ok = (arm_top1[:, 0, k] == orig_ans) & (arm_top1[:, 1, k] == flip_ans)
            a_lo = 0.5 * (
                (arm_lp[:, 0, k, 0] - arm_lp[:, 0, k, 1]) + (arm_lp[:, 1, k, 1] - arm_lp[:, 1, k, 0])
            ).astype(np.float64)
            drop_vec = nat_ok.astype(np.float64) - a_ok.astype(np.float64)
            dlo_vec = nat_lo - a_lo
            losses = int((nat_ok & ~a_ok).sum())
            rescues = int((~nat_ok & a_ok).sum())
            assert abs((losses - rescues) / N - float(drop_vec.mean())) < 1e-12
            drop_lo_ci, drop_hi_ci = paired_bootstrap_ci(
                drop_vec, spec, f"{wording}/{cname}/{aname}/drop", n_boot=n_boot
            )
            dlo_lo_ci, dlo_hi_ci = paired_bootstrap_ci(
                dlo_vec, spec, f"{wording}/{cname}/{aname}/dlo", n_boot=n_boot
            )
            fw_mean = arm_fw[:, :, k, :].reshape(-1, N_FW_STATES).mean(axis=0).astype(np.float64).tolist()
            arms_summary.append(
                dict(
                    arm=aname,
                    paired_acc=float(a_ok.mean()),
                    drop_acc=float(drop_vec.mean()),
                    drop_ci=(drop_lo_ci, drop_hi_ci),
                    losses=losses,
                    rescues=rescues,
                    mean_lo=float(a_lo.mean()),
                    dlo=float(dlo_vec.mean()),
                    dlo_ci=(dlo_lo_ci, dlo_hi_ci),
                    fw_mean=fw_mean,
                )
            )

        ckpt_reports[cname] = dict(
            n=N,
            bytes=sz,
            pass_acc=[float(pass_ok[:, p].mean()) for p in range(3)],
            pass_lo=[float(pass_lo[:, p].mean()) for p in range(3)],
            nat_p3_fw_mean=nat_fw_mean,
            conservation=dict(
                self_patch=d_self,
                self_patch_fw=d_self_fw,
                stage_split=d_stage,
                stage_split_fw=d_stage_fw,
                f0_f1_union=d_f01,
                f0_f1_union_fw=d_f01_fw,
                h35_011_split=d_011,
                h35_011_split_fw=d_011_fw,
                h35_111_split=d_111,
                h35_111_split_fw=d_111_fw,
                probe_h35_coda=d_h35_coda,
                probe_h35_coda_fw=d_h35_coda_fw,
                fw_sum_err=fw_sum_err,
            ),
            arms=arms_summary,
        )

    return errors, dict(meta=meta, checkpoints=ckpt_reports)


def verify_reread_set(shard_paths: list[Path], spec: dict, n_boot: int = 1000) -> tuple[bool, dict]:
    """Verify every probe_reread shard and cross-shard input parity across checkpoints."""
    if not shard_paths:
        return False, dict(
            passed=False, per_shard_errors={}, set_errors=[("NO_SHARDS", "no .npz shards found")], summaries=[]
        )

    disp = _shard_display_keys(shard_paths)
    per_shard_errors: dict[str, list[tuple[str, str]]] = {}
    set_errors: list[tuple[str, str]] = []
    summaries: list[tuple[str, Path, dict]] = []

    for p in shard_paths:
        key = disp[p]
        errs, summ = verify_reread_shard(p, spec, n_boot=n_boot)
        if errs:
            per_shard_errors[key] = errs
        if summ:
            summaries.append((key, p, summ))

    seen_ckpts: dict[tuple[str, str], set[str]] = {}
    first_input: dict[tuple[str, str], tuple[str, Path]] = {}
    for key, p, summ in summaries:
        meta = summ.get("meta")
        if not isinstance(meta, dict) or not all(k in meta for k in ("split", "wording", "checkpoint_names")):
            continue
        sw = (str(meta["split"]), str(meta["wording"]))
        ckset = seen_ckpts.setdefault(sw, set())
        for cname in meta["checkpoint_names"]:
            if cname in ckset:
                set_errors.append(("DUPLICATE_SHARD", f"duplicate checkpoint {cname!r} for {sw} ({key})"))
            ckset.add(cname)
        if sw not in first_input:
            first_input[sw] = (key, p)
        elif key not in per_shard_errors and first_input[sw][0] not in per_shard_errors:
            ref_key, ref_path = first_input[sw]
            z_ref = np.load(ref_path, allow_pickle=False)
            z_cur = np.load(p, allow_pickle=False)
            for arr_k in REQUIRED_INPUT_ARRAYS:
                if not np.array_equal(z_ref[arr_k], z_cur[arr_k]):
                    set_errors.append(
                        ("INPUT_MISMATCH", f"{key} input array {arr_k!r} differs from {ref_key} for {sw}")
                    )
                    break

    passed = (not per_shard_errors) and (not set_errors)
    return passed, dict(
        passed=passed,
        per_shard_errors=per_shard_errors,
        set_errors=set_errors,
        summaries=[(k, s) for k, _, s in summaries],
    )


def format_summary_table(key: str, summ: dict) -> str:
    """Format a human-readable summary table for all 30 arms + Coda out_query AttnRes routing weights."""
    meta = summ["meta"]
    lines: list[str] = []
    for cname, rep in summ.get("checkpoints", {}).items():
        pa = rep["pass_acc"]
        plo = rep["pass_lo"]
        cons = rep["conservation"]
        lines.append(
            f"\n=== {key} | ckpt={cname} wording={meta['wording']} split={meta['split']} "
            f"N={rep['n']} size={rep['bytes']}B ==="
        )
        lines.append(
            f"Native Pass 1->2->3 Acc: {pa[0]:.3f} -> {pa[1]:.3f} -> {pa[2]:.3f} | "
            f"LO: {plo[0]:+.2f} -> {plo[1]:+.2f} -> {plo[2]:+.2f}"
        )
        lines.append(
            "Conservation max|diff| (lp / fw): "
            f"self={cons['self_patch']:.1e}/{cons['self_patch_fw']:.1e}, "
            f"stage={cons['stage_split']:.1e}/{cons['stage_split_fw']:.1e}, "
            f"f0+f1={cons['f0_f1_union']:.1e}/{cons['f0_f1_union_fw']:.1e}, "
            f"h35_011={cons['h35_011_split']:.1e}/{cons['h35_011_split_fw']:.1e}, "
            f"h35_111={cons['h35_111_split']:.1e}/{cons['h35_111_split_fw']:.1e}, "
            f"coda_carry={cons['probe_h35_coda']:.1e}/{cons['probe_h35_coda_fw']:.1e}, "
            f"fw_sum={cons['fw_sum_err']:.1e}"
        )
        hdr = (
            f"{'Arm':<31} {'Acc':>6} {'Drop':>7} {'L/R':>6} "
            f"{'Drop 95% CI':>17} {'MeanLO':>7} {'dLO':>7} {'dLO 95% CI':>17}"
        )
        lines.append(hdr)
        lines.append("-" * len(hdr))
        arms_by_name = {}
        for a in rep["arms"]:
            arms_by_name[a["arm"]] = a
            dlo_c0, dlo_c1 = a["dlo_ci"]
            dr_c0, dr_c1 = a["drop_ci"]
            lr = f"{a['losses']}/{a['rescues']}"
            lines.append(
                f"{a['arm']:<31} {a['paired_acc']:6.3f} {a['drop_acc']:+7.3f} {lr:>6} "
                f"[{dr_c0:+6.3f}, {dr_c1:+6.3f}] {a['mean_lo']:+7.2f} {a['dlo']:+7.2f} [{dlo_c0:+6.2f}, {dlo_c1:+6.2f}]"
            )

        # Coda out_query AttnRes routing weights table
        nat_fw = rep["nat_p3_fw_mean"]
        lines.append("\nCoda out_query AttnRes mean weights @ q2_pred_pos [emb, h5, h35, h41, h47]:")
        fw_hdr = f"{'Arm':<31} {'emb':>7} {'h5':>7} {'h35':>7} {'h41':>7} {'h47':>7}  {'d(emb+h5)':>10} {'d(h35+41)':>10}"
        lines.append(fw_hdr)
        lines.append("-" * len(fw_hdr))
        lines.append(
            f"{'nat_p3':<31} {nat_fw[0]:7.4f} {nat_fw[1]:7.4f} {nat_fw[2]:7.4f} {nat_fw[3]:7.4f} {nat_fw[4]:7.4f}"
            f"  {'+0.0000':>10} {'+0.0000':>10}"
        )
        nat_pre = nat_fw[0] + nat_fw[1]
        nat_mid = nat_fw[2] + nat_fw[3]
        for aname in FW_REPORT_ARMS:
            fw = arms_by_name[aname]["fw_mean"]
            d_pre = (fw[0] + fw[1]) - nat_pre
            d_mid = (fw[2] + fw[3]) - nat_mid
            lines.append(
                f"{aname:<31} {fw[0]:7.4f} {fw[1]:7.4f} {fw[2]:7.4f} {fw[3]:7.4f} {fw[4]:7.4f}"
                f"  {d_pre:+10.4f} {d_mid:+10.4f}"
            )
    return "\n".join(lines)


# --------------------------------------------------------------------------- Pure-CPU Selftest
def run_synthetic_reread_shards(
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
        if per_checkpoint_subdirs:
            for cname in checkpoints:
                be = ToyRereadBackend(cname, wt, passages.WORDINGS, bug_mode=bug_mode)
                res = measure_reread_checkpoint(be, rows, packed, spec)
                prov = be.prov
                be.close()
                written.append(
                    save_reread_shard(
                        out_dir / cname,
                        split_name,
                        w,
                        packed,
                        {cname: res},
                        {cname: prov},
                        spec,
                        time.perf_counter() - t0,
                        allow_nonfinite=(bug_mode == "nan_arm"),
                    )
                )
        else:
            per_ckpt = {}
            provs = {}
            for cname in checkpoints:
                be = ToyRereadBackend(cname, wt, passages.WORDINGS, bug_mode=bug_mode)
                per_ckpt[cname] = measure_reread_checkpoint(be, rows, packed, spec)
                provs[cname] = be.prov
                be.close()
            written.append(
                save_reread_shard(
                    out_dir,
                    split_name,
                    w,
                    packed,
                    per_ckpt,
                    provs,
                    spec,
                    time.perf_counter() - t0,
                    allow_nonfinite=(bug_mode == "nan_arm"),
                )
            )
    return written


def selftest() -> dict:
    spec = pairs_mod.load_spec()
    pilot_n = int(spec["splits"]["pilot"])
    w0 = [spec["wordings"]["dev"][0]]
    tol = float(spec["gates"]["parityTol"])
    results: dict = {}

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 1. Valid per-checkpoint subdir layout (exact Mac job layout: /work/out/base & /work/out/post)
        valid_dir = root / "valid"
        valid_shards = run_synthetic_reread_shards(
            valid_dir, spec, count=pilot_n, split_name="pilot", per_checkpoint_subdirs=True
        )
        assert len(valid_shards) == 4, f"expected 4 shards (2 wordings x 2 ckpts), got {len(valid_shards)}"
        ok, rep = verify_reread_set(collect_shard_paths([valid_dir]), spec, n_boot=1000)
        assert ok, f"valid synthetic reread shards failed verification: {rep['per_shard_errors']} {rep['set_errors']}"
        max_shard_bytes = max(p.stat().st_size for p in valid_shards)
        assert max_shard_bytes < 200_000, f"shard too large: {max_shard_bytes} B >= 200,000 B"

        # Verify summary table formatter runs cleanly and includes all 30 arms + out_query fw table
        sample_table = format_summary_table(*rep["summaries"][0])
        for aname in ARM_NAMES:
            assert aname in sample_table, f"arm {aname!r} missing from summary table"
        assert "Coda out_query AttnRes mean weights" in sample_table

        # Verify non-trivial responsiveness across all intervention families (no dead/unwired arms)
        z0 = np.load(valid_shards[0], allow_pickle=False)
        nat_p3_0 = z0["base:pass_lp"][:, :, 2, :]
        arm_lp_0 = z0["base:arm_lp"]
        arm_fw_0 = z0["base:arm_fw"]
        nat_fw_0 = z0["base:pass_fw"][:, :, 2, :]
        live_arms_check = (
            "pre_emb_and_h5_fact_all_stages",
            "pre_emb_fact_only",
            "pre_h5_fact_only",
            "pre_h5_entry_v30_only",
            "pre_h5_bank_only",
            "pre_bank_emb_h5_only",
            "pre_fact_3a_only",
            "pre_fact_3b_only",
            "pre_fact_coda_only",
            "pre_fact_f0_only",
            "pre_fact_f1_only",
            "h35_100_3b_only",
            "h35_100_coda_only",
            "h35_100_3b_and_coda",
            "h35_011",
            "h35_011_3b_only",
            "h35_011_coda_only",
            "h35_111",
            "h35_111_3b_only",
            "h35_111_coda_only",
            "h35_f0_011",
            "h35_f1_011",
        )
        max_effect_by_arm = {}
        for aname in live_arms_check:
            eff = float(np.max(np.abs(arm_lp_0[:, :, ARM_INDEX[aname], :] - nat_p3_0)))
            assert eff > 1e-3, f"arm {aname!r} appears unwired / zero-effect (max|diff|={eff:.3e})"
            max_effect_by_arm[aname] = round(eff, 4)
        # Verify out_query fw genuinely varies under h35_111 vs nat_p3
        fw_shift_111 = float(np.max(np.abs(arm_fw_0[:, :, ARM_INDEX["h35_111"], :] - nat_fw_0)))
        assert fw_shift_111 > 1e-3, f"out_query fw did not respond to h35_111 ({fw_shift_111:.3e})"

        conservation_max = {}
        for key, summ in rep["summaries"]:
            for cname, crep in summ["checkpoints"].items():
                conservation_max[f"{key}:{cname}"] = crep["conservation"]
        results["valid_shards"] = {p.name: p.stat().st_size for p in valid_shards}
        results["max_shard_bytes"] = max_shard_bytes
        results["n_arms"] = len(ARM_NAMES)
        results["fw_states"] = list(FW_STATE_NAMES)
        results["fw_shift_h35_111"] = round(fw_shift_111, 5)
        results["conservation_max_diffs"] = conservation_max

        # 2. Verify EVERY algebraic intermediate reuse (h6_nat, h35_nat, h41_nat, h41_*) matches
        #    uncached from-scratch staged runs bit-for-bit on ToyRereadBackend!
        passages = pairs_mod._import_passages()
        wt = pairs_mod.WordTokenizer.from_wordings(passages.WORDINGS)
        be_chk = ToyRereadBackend("base", wt, passages.WORDINGS)
        chk_rows = pairs_mod.generate_pairs(wt.encode_ids, w0[0], 4, spec, wordings_map=passages.WORDINGS)
        chk_packed = pack_pairs_with_eot(chk_rows, int(spec["eotTokenId"]), int(spec["gates"]["maxSeqLen"]))
        chk_batch, chk_T = next(iter_pair_batches(chk_rows, be_chk.max_tokens))
        chk_seqs = []
        B_chk = 2 * len(chk_batch)
        fmask_chk = np.zeros((B_chk, chk_T), dtype=np.bool_)
        for j, pi in enumerate(chk_batch):
            L = int(chk_packed["seq_lens"][pi])
            chk_seqs.append(chk_packed["orig_ids"][pi, :L].tolist())
            chk_seqs.append(chk_packed["flip_ids"][pi, :L].tolist())
            f0, f1 = int(chk_packed["fact_pos"][pi, 0]), int(chk_packed["fact_pos"][pi, 1])
            fmask_chk[2 * j, f0] = fmask_chk[2 * j, f1] = True
            fmask_chk[2 * j + 1, f0] = fmask_chk[2 * j + 1, f1] = True
        c = be_chk.prefix_through_pass3(chk_seqs)
        pidx = be_chk.make_partner_index(B_chk)
        emb_o = be_chk.swap_state_partners(c["emb"], pidx, B_chk, chk_T)
        h5_o = be_chk.swap_state_partners(c["h5"], pidx, B_chk, chk_T)
        emb_f = be_chk.blend_state(c["emb"], emb_o, fmask_chk, B_chk, chk_T)
        h5_f = be_chk.blend_state(c["h5"], h5_o, fmask_chk, B_chk, chk_T)

        # (a) h6_nat cached reuse for pre_h5_bank_only == uncached run_3a_split
        h35_cached_h6 = be_chk.run_3a_split(
            c["h5"], c["emb"], c["emb"], h5_f, c["m3"], B_chk, chk_T, h6_cached=c["h6_nat"]
        )
        h35_uncached_h6 = be_chk.run_3a_split(c["h5"], c["emb"], c["emb"], h5_f, c["m3"], B_chk, chk_T)
        assert float(np.max(np.abs(h35_cached_h6 - h35_uncached_h6))) <= tol

        # (b) pre_fact_coda_only reusing (h35_nat, h41_nat) == fresh 3A(own) -> 3B(own) -> Coda(fact)
        h35_own_fresh = be_chk.run_3a_split(c["h5"], c["emb"], c["emb"], c["h5"], c["m3"], B_chk, chk_T)
        h41_own_fresh = be_chk.run_3b(c["emb"], c["h5"], h35_own_fresh, c["m3"], B_chk, chk_T)
        fin_cd_reuse, fw_cd_reuse = be_chk.run_coda(emb_f, h5_f, c["h35_nat"], c["h41_nat"], B_chk, chk_T)
        fin_cd_fresh, fw_cd_fresh = be_chk.run_coda(emb_f, h5_f, h35_own_fresh, h41_own_fresh, B_chk, chk_T)
        assert float(np.max(np.abs(fin_cd_reuse - fin_cd_fresh))) <= tol
        assert float(np.max(np.abs(fw_cd_reuse - fw_cd_fresh))) <= tol

        # (c) stage-split all-3 == direct run_pass3_full
        fin_dir, fw_dir = be_chk.run_pass3_full(emb_f, h5_f, c["m3"], B_chk, chk_T)
        h35_f_chk = be_chk.run_3a_split(h5_f, emb_f, emb_f, h5_f, c["m3"], B_chk, chk_T)
        h41_f_chk = be_chk.run_3b(emb_f, h5_f, h35_f_chk, c["m3"], B_chk, chk_T)
        fin_stg, fw_stg = be_chk.run_coda(emb_f, h5_f, h35_f_chk, h41_f_chk, B_chk, chk_T)
        assert float(np.max(np.abs(fin_dir - fin_stg))) <= tol
        assert float(np.max(np.abs(fw_dir - fw_stg))) <= tol
        be_chk.close()
        results["reuse_shortcuts_exact"] = True

        # 3. Broken conservation mutants: EVERY SINGLE ONE must be caught with its exact reason code!
        mutants = (
            ("broken_self_patch", "PARITY_FAIL"),
            ("broken_stage_split", "BROKEN_STAGE_CONSERVATION"),
            ("broken_f0_f1_union", "BROKEN_F0_F1_CONSERVATION"),
            ("broken_h35_011_split", "BROKEN_H35_011_CONSERVATION"),
            ("broken_h35_111_split", "BROKEN_H35_111_CONSERVATION"),
            ("broken_h35_coda_carry", "BROKEN_H35_CODA"),
            ("broken_fw_sum", "BROKEN_FW_SUM"),
            ("broken_fw_conservation", "BROKEN_FW_CONSERVATION"),
            ("nan_arm", "NON_FINITE"),
        )
        caught = {}
        for bug_name, want_code in mutants:
            mdir = root / f"mut_{bug_name}"
            mshards = run_synthetic_reread_shards(
                mdir,
                spec,
                wordings=w0,
                count=pilot_n,
                split_name="pilot",
                bug_mode=bug_name,
                checkpoints=("base",),
                per_checkpoint_subdirs=True,
            )
            ok_m, rep_m = verify_reread_set(mshards, spec, n_boot=100)
            codes = sorted(
                {c for errs in rep_m["per_shard_errors"].values() for c, _ in errs}
                | {c for c, _ in rep_m["set_errors"]}
            )
            assert (not ok_m) and (want_code in codes), (
                f"mutant {bug_name!r}: expected {want_code}, got ok={ok_m}, codes={codes}, rep={rep_m}"
            )
            caught[bug_name] = codes
        results["mutants_caught"] = caught
        results["n_mutants_caught"] = len(caught)

    return results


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

    pairs_by_w = {}
    packed_by_w = {}
    for w in wordings:
        rows = pairs_mod.generate_pairs(enc, w, count, spec)
        pairs_by_w[w] = rows
        packed_by_w[w] = pack_pairs_with_eot(rows, eot, max_seq)

    results_by_w: dict[str, dict[str, dict]] = {w: {} for w in wordings}
    provs: dict[str, dict] = {}
    for cname, wdir in ckpt_list:
        print(f"[probe_reread] loading {cname} from {wdir} ({time.perf_counter() - t0:.1f}s)", flush=True)
        be = MlxInklingBackend(cname, wdir)
        for w in wordings:
            t_w = time.perf_counter()
            results_by_w[w][cname] = measure_reread_checkpoint(be, pairs_by_w[w], packed_by_w[w], spec)
            print(
                f"[probe_reread] {cname} {w} ({count} pairs, {len(ARM_NAMES)} arms) done in {time.perf_counter() - t_w:.1f}s",
                flush=True,
            )
        provs[cname] = be.prov
        be.close()

    written = []
    for w in wordings:
        dest = save_reread_shard(
            out_dir, mode, w, packed_by_w[w], results_by_w[w], provs, spec, time.perf_counter() - t0
        )
        written.append(dest)

    total_bytes = sum(p.stat().st_size for p in written)
    max_bytes = int(spec["gates"]["maxShardBytes"])
    assert total_bytes <= max_bytes, f"total output {total_bytes} bytes exceeds maxShardBytes={max_bytes}"
    for p in written:
        print(f"[probe_reread] saved {p.name} bytes={p.stat().st_size} sha256={sha256_file(p)}", flush=True)
    print(f"[probe_reread] total_bytes={total_bytes} elapsed={time.perf_counter() - t0:.1f}s", flush=True)


def main(argv: list[str]):
    if "--selftest" in argv:
        info = selftest()
        print("probe_reread selftest ok:", json.dumps(info))
        return

    verify_mode = False
    spec_path = None
    pos = []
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
        assert pos, "usage: probe_reread.py --verify [--spec SPEC.json] PATH [PATH...]"
        spec = pairs_mod.load_spec(spec_path)
        shards = collect_shard_paths(pos)
        assert shards, f"no .npz shards found under {pos}"
        ok, rep = verify_reread_set(shards, spec, n_boot=1000)
        for key, summ in rep["summaries"]:
            errs = rep["per_shard_errors"].get(key)
            if errs:
                print(f"FAIL {key}: {errs}")
            else:
                print(format_summary_table(key, summ))
        if rep["set_errors"]:
            print("FAIL SET:", rep["set_errors"])
        sys.exit(0 if ok else 1)

    assert len(pos) >= 1, (
        "usage: probe_reread.py [--spec SPEC.json] (pilot | bank) [WORDING...] | --verify PATH | --selftest"
    )
    run_real(pos[0], pos[1:], spec_path)


if __name__ == "__main__":
    main(sys.argv[1:])
