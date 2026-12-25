#!/usr/bin/env python3
"""Pass-3 conservation & temporal-staleness follow-up probe for Inkling 2 Mini.

Runs on the EXACT same 32 `pilot` counterfactual pairs per dev wording (`colors`, `bosses`)
as `measure.py`, supporting single-checkpoint Mac Inkling jobs (`base`, `post`) via
`WEIGHTS` / `OUT` / `WEIGHTS_NAME` / `MODEL` / `CKPT`, offline `--verify PATH`, and `--selftest`.

Measures all 34 exact arms across 6 diagnostic groups:
  1. Conservation & Parity (2 arms): self_patch, cf_pre_all_stale_m3
  2. Iteration Age: own m2 vs own m3 (11 arms): age_m2_m2, age_m2_m3, age_m3_m2,
     age_joint_dmg_{q,k,v,mlp}, age_joint_rep_{q,k,v,mlp}
  3. Message Source: midpoint vs endpoint (2 arms): src_h11_h29, src_h23_h17
  4. Full Joint Counterfactual m3 / m2 (7 arms): cf_m3_3a_all, cf_m3_joint_all,
     cf_m2_joint_all, cf_m3_joint_{q,k,v,mlp}
  5. Pre-loop (h5, emb) vs m3 Conservation Split (3 arms):
     cf_pre_all_fresh_m3, cf_pre_fact_fresh_m3, cf_pre_nonfact_fresh_m3
  6. Midpoint h35 Position Decomposition into 3B + Coda (9 arms):
     h35_000, h35_100, h35_010, h35_001, h35_110, h35_101, h35_011, h35_111, h35_111_stale_3b

Plus an exact per-pair Coda-carry conservation probe (`probe_h35_coda_lp`) verifying that
patched `h35` enters BOTH 3B (visits 36..41) AND Coda AttnRes `[emb, h5, h35]`.

Usage:
  probe.py --selftest
  probe.py --verify [--spec SPEC.json] PATH [PATH...]
  probe.py [--spec SPEC.json] pilot [WORDING...]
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

SCHEMA = "invalidation-probe/1"
D_INKLING = 2304
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

ARM_NAMES: tuple[str, ...] = (
    # Conservation & Parity (2 arms)
    "self_patch",
    "cf_pre_all_stale_m3",
    # Iteration Age: own m2 vs own m3 (11 arms)
    "age_m2_m2",
    "age_m2_m3",
    "age_m3_m2",
    "age_joint_dmg_q",
    "age_joint_dmg_k",
    "age_joint_dmg_v",
    "age_joint_dmg_mlp",
    "age_joint_rep_q",
    "age_joint_rep_k",
    "age_joint_rep_v",
    "age_joint_rep_mlp",
    # Message Source: Pass-2 midpoint h23 vs endpoint h29 (2 arms)
    "src_h11_h29",
    "src_h23_h17",
    # Full Joint Counterfactual m3 / m2 across 3A+3B (7 arms)
    "cf_m3_3a_all",
    "cf_m3_joint_all",
    "cf_m2_joint_all",
    "cf_m3_joint_q",
    "cf_m3_joint_k",
    "cf_m3_joint_v",
    "cf_m3_joint_mlp",
    # Pre-loop (h5, emb) vs m3 Conservation Split (3 arms)
    "cf_pre_all_fresh_m3",
    "cf_pre_fact_fresh_m3",
    "cf_pre_nonfact_fresh_m3",
    # Midpoint h35 Position Decomposition into 3B + Coda (9 arms)
    "h35_000",
    "h35_100",
    "h35_010",
    "h35_001",
    "h35_110",
    "h35_101",
    "h35_011",
    "h35_111",
    "h35_111_stale_3b",
)
ARM_INDEX = {name: i for i, name in enumerate(ARM_NAMES)}
assert len(ARM_NAMES) == 34 and len(ARM_INDEX) == 34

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
    "arm_lp",
    "arm_top1",
    "probe_h35_coda_lp",
)

REQUIRED_META_KEYS = (
    "schema",
    "spec_sha256",
    "split",
    "wording",
    "count",
    "channels",
    "arm_names",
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


# --------------------------------------------------------------------------- MLX Inkling backend
class MlxInklingBackend:
    """Real Inkling 2 Mini backend built on unmodified lib/inkling/{binkle.py,inkrun.py}."""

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
        # Override inkrun.py's 1 GiB cache cap so MLX recycles m2/m3 (1.78 GB) and batched
        # unembed_f32 (1.84 GB) buffers without kernel VM munmap/mmap thrashing; clear_cache()
        # still releases cached buffers between batches.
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

    def _run_layers(self, layers, v0, h, blocks, msgs):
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
            # probe.py never sets self.m.plan, so clearing drops up to ~890 MB of dead tensors.
            self.m.last.clear()
            del m_layer
        return h, blocks

    def compute_messages(self, a, b):
        mx = self.mx
        bank = self.binkle.rms(mx.stack([a, b], axis=-2))
        wts = mx.softmax((bank @ self.m.msg_queries.reshape(-1, self.D).T) * (self.D ** -0.5), axis=-2)
        m = (mx.swapaxes(wts, -1, -2) @ bank).reshape(-1, 12, 4, self.D)
        mx.eval(m)
        return m

    def make_computed_msg_fn(self, a, b):
        """Per-layer [B*T, 4, D] message-bank provider from (a, b) (~76 MB bank+wts; avoids 1.78 GB tensor)."""
        mx = self.mx
        bank = self.binkle.rms(mx.stack([a, b], axis=-2))
        wts = mx.softmax((bank @ self.m.msg_queries.reshape(-1, self.D).T) * (self.D ** -0.5), axis=-2)
        wts_layers = wts.reshape(-1, 2, 12, 4)
        mx.eval(bank, wts_layers)

        def get_layer(l: int):
            return mx.swapaxes(wts_layers[:, :, l, :], -1, -2) @ bank

        return get_layer

    def _coda(self, emb, h5, a, b):
        h, bl = self._run_layers(range(18, 24), 42, b, [emb, h5, a], None)
        fin = self.m.final(dict(blocks=bl, h=h))
        del h, bl
        return fin

    def prefix_through_pass3(self, seqs: list[list[int]]) -> dict:
        B, T = len(seqs), len(seqs[0])
        assert T < 1024 and B * T <= self.max_tokens
        self.m.B = B
        self.m.last = {}
        emb_in = self.m.embed(np.concatenate([np.asarray(q, dtype=np.int32) for q in seqs]))
        h5, bl = self._run_layers(range(6), 0, emb_in, [], None)
        (emb,) = bl
        del emb_in

        h11, _ = self._run_layers(range(6, 12), 6, h5, [emb], None)
        h17, _ = self._run_layers(range(12, 18), 12, h11, [emb, h5], None)
        fin_p1 = self._coda(emb, h5, h11, h17)
        m2 = self.compute_messages(h11, h17)

        h23, _ = self._run_layers(range(6, 12), 18, h5, [emb], m2)
        h29, _ = self._run_layers(range(12, 18), 24, h23, [emb, h5], m2)
        fin_p2 = self._coda(emb, h5, h23, h29)
        m3 = self.compute_messages(h23, h29)

        h35_nat, _ = self._run_layers(range(6, 12), 30, h5, [emb], m3)
        h41_nat, _ = self._run_layers(range(12, 18), 36, h35_nat, [emb, h5], m3)
        fin_p3 = self._coda(emb, h5, h35_nat, h41_nat)
        del h41_nat

        return dict(
            B=B, T=T, emb=emb, h5=h5, h11=h11, h17=h17, h23=h23, h29=h29,
            m2=m2, m3=m3, h35_nat=h35_nat, fin_p1=fin_p1, fin_p2=fin_p2, fin_p3=fin_p3,
        )

    def make_partner_index(self, B: int):
        assert B % 2 == 0, f"expected even batch size for paired swap, got B={B}"
        return self.mx.array(np.array([r ^ 1 for r in range(B)], dtype=np.int32))

    def make_partner_msg_fn(self, msgs, partner_idx, B: int, T: int):
        """Per-layer [B*T, 4, D] partner-swapped message provider (~148 MB max; avoids 1.78 GB m_other)."""
        msgs_bt = msgs.reshape(B, T, 12, 4, self.D)
        bt = B * T

        def get_layer(l: int):
            return msgs_bt[:, :, l, :, :][partner_idx].reshape(bt, 4, self.D)

        return get_layer

    def make_masked_msg_fn(
        self,
        m_base,
        m_src,
        mask: int,
        B: int,
        T: int,
        partner_idx=None,
        swap_src: bool = False,
    ):
        """Per-layer [B*T, 4, D] masked channel-patching provider (~148 MB max; avoids 1.78 GB patched tensors).

        Always executes the mx.stack path (even for self_patch mask=15) so self_patch genuinely exercises
        the masked execution path.
        """
        mx = self.mx
        base_bt = m_base.reshape(B, T, 12, 4, self.D)
        src_bt = m_src.reshape(B, T, 12, 4, self.D)
        bt = B * T
        if swap_src:
            assert partner_idx is not None, "partner_idx required when swap_src=True"

        def get_layer(l: int):
            base_l = base_bt[:, :, l, :, :]
            src_l = src_bt[:, :, l, :, :]
            ch = [
                (src_l[:, :, c, :][partner_idx] if swap_src else src_l[:, :, c, :])
                if ((mask >> c) & 1)
                else base_l[:, :, c, :]
                for c in range(4)
            ]
            return mx.stack(ch, axis=2).reshape(bt, 4, self.D)

        return get_layer

    def swap_msg_partners(self, msgs, B: int, T: int):
        assert B % 2 == 0, f"expected even batch size for paired swap, got B={B}"
        mx = self.mx
        partner = mx.array(np.array([r ^ 1 for r in range(B)], dtype=np.int32))
        out = msgs.reshape(B, T, 12, 4, self.D)[partner].reshape(B * T, 12, 4, self.D)
        mx.eval(out)
        return out

    def swap_state_partners(self, x, B: int, T: int):
        assert B % 2 == 0, f"expected even batch size for paired swap, got B={B}"
        mx = self.mx
        partner = mx.array(np.array([r ^ 1 for r in range(B)], dtype=np.int32))
        out = x.reshape(B, T, self.D)[partner].reshape(B * T, self.D)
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

    def patch_messages(self, m_base, m_src, visit_start: int, visit_end: int, mask: int, B: int, T: int):
        mx = self.mx
        assert 30 <= visit_start <= visit_end <= 41
        l0, l1 = visit_start - 30, visit_end - 30 + 1
        base = m_base.reshape(B, T, 12, 4, self.D)
        src = m_src.reshape(B, T, 12, 4, self.D)
        ch = [src[:, :, l0:l1, c, :] if ((mask >> c) & 1) else base[:, :, l0:l1, c, :] for c in range(4)]
        patched_seg = mx.stack(ch, axis=3)
        pieces = []
        if l0 > 0:
            pieces.append(base[:, :, :l0, :, :])
        pieces.append(patched_seg)
        if l1 < 12:
            pieces.append(base[:, :, l1:, :, :])
        out = pieces[0] if len(pieces) == 1 else mx.concatenate(pieces, axis=2)
        out = out.reshape(B * T, 12, 4, self.D)
        mx.eval(out)
        return out

    def run_pass3_full(self, emb_in, h5_in, m_3a, m_3b, B: int, return_h35: bool = False):
        """Run Pass 3 from Visit 30 through Coda using explicit (emb_in, h5_in, m_3a, m_3b)."""
        self.m.B = B
        self.m.last = {}
        h35, _ = self._run_layers(range(6, 12), 30, h5_in, [emb_in], m_3a)
        h41, _ = self._run_layers(range(12, 18), 36, h35, [emb_in, h5_in], m_3b)
        fin = self._coda(emb_in, h5_in, h35, h41)
        del h41
        return (fin, h35) if return_h35 else fin

    def run_pass3_from_h35(self, cache: dict, h35_patched, m_3b):
        """Run Pass 3B (visits 36..41) + Coda, carrying h35_patched into BOTH 3B and Coda AttnRes."""
        self.m.B = cache["B"]
        self.m.last = {}
        emb, h5 = cache["emb"], cache["h5"]
        h41, _ = self._run_layers(range(12, 18), 36, h35_patched, [emb, h5], m_3b)
        fin = self._coda(emb, h5, h35_patched, h41)
        del h41
        return fin

    def extract_q2_hidden(self, fin, q2_pos: np.ndarray, T: int):
        """Slice ONLY the [B, D] Q2 prediction-site hidden states (~0.58 MB for B=64) and detach fin."""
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

        # Cast unembed (200,058 x 2,304 -> 1.844 GB) to FP32 ONCE per batched call;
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
                # Pad tail chunk to `chunk` so every chunk dispatches the identical GEMM shape.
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

    def score_q2(self, fin, q2_pos: np.ndarray, orig_ans: np.ndarray, flip_ans: np.ndarray, T: int):
        y = self.extract_q2_hidden(fin, q2_pos, T)
        lps, top1s = self.score_q2_hidden([y], orig_ans, flip_ans)
        return lps[0], top1s[0]

    def check_inkrun_parity(self, seq0: list[int]) -> float:
        mx = self.mx
        ref = self.inkrun.Inkling.__new__(self.inkrun.Inkling)
        ref.__dict__.update({k: z for k, z in self.m.__dict__.items() if k not in ("held", "packed", "last", "route")})
        ref.hot = None
        ref_h = ref.forward(seq0, logits="none")["final_h"]
        got_h = self.prefix_through_pass3([seq0])["fin_p3"]
        diff = mx.abs(ref_h - got_h)
        denom = mx.abs(ref_h).max() + 1e-12
        parity = float(diff.max() / denom)
        mean_rel = float(diff.mean() / (mx.abs(ref_h).mean() + 1e-12))
        # A rare 1-token MoE top-k tie-flip between binkle's sorted gather_qmm and inkrun's per-expert loop
        # can nudge max elementwise diff to ~1e-2 while mean_rel remains ~1e-5; real wiring bugs blow up both.
        assert parity < 1e-3 or (mean_rel < 1e-3 and parity < 5e-2), (
            f"runner parity failed vs archived inkrun.py: max={parity:.3e}, mean={mean_rel:.3e}"
        )
        self.prov["runner_parity"] = parity
        self.prov["runner_parity_mean"] = mean_rel
        return parity

    def clear_cache(self):
        self.mx.clear_cache()

    def close(self):
        self.m.held.clear()
        self.m.__dict__.clear()
        gc.collect()
        self.mx.clear_cache()


# --------------------------------------------------------------------------- Offline ToyProbeBackend (--selftest)
def _rms_np(x: np.ndarray) -> np.ndarray:
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


class ToyProbeBackend:
    """Pure-NumPy causal 3-pass looped model mirroring Inkling's exact Pass 1/2/3/Coda state graph.

    Every stage after pre-loop (Pass 1, Pass 2, Pass 3, Coda, message bank) is a PURE row-equivariant
    causal function of `(emb, h5)` and `msgs`. Therefore, when `bug_mode is None`, all 5 algebraic
    conservation laws (`self_patch == nat_p3`, `h35_000 == nat_p3`, `age_m2_m2 == nat_p2`,
    `cf_pre_all_stale_m3 == partner nat_p3`, `probe_h35_coda == partner nat_p3`) hold identically.
    Optional `bug_mode` injects genuine implementation bugs to test `--verify`.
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

        rng = np.random.default_rng(2026 + seed_offset + (0 if ckpt_name == "base" else 13))
        E = rng.normal(size=(self.n_slots, self.D)).astype(np.float32)
        E /= np.linalg.norm(E, axis=-1, keepdims=True) + 1e-8
        self.E = E

        # Fixed message query bank [12, 4, D] (matches Inkling's msg_queries)
        self.msg_queries = (rng.normal(size=(12, 4, self.D)) * 0.6).astype(np.float32)

        # Fixed causal attention projections (near-identity V so token & fact signals survive cleanly)
        def rand_proj(scale: float) -> np.ndarray:
            return (rng.normal(size=(self.D, self.D)) * scale).astype(np.float32)

        self.Wq_3a, self.Wk_3a = rand_proj(0.25), rand_proj(0.25)
        self.Wv_3a = (0.85 * np.eye(self.D) + rand_proj(0.05)).astype(np.float32)
        self.Wq_3b, self.Wk_3b = rand_proj(0.25), rand_proj(0.25)
        self.Wv_3b = (0.85 * np.eye(self.D) + rand_proj(0.05)).astype(np.float32)
        self.Wq_cd, self.Wk_cd = rand_proj(0.25), rand_proj(0.25)
        self.Wv_cd = (0.85 * np.eye(self.D) + rand_proj(0.05)).astype(np.float32)

        # Distinct distractor / iteration-0 bias vector (points toward '.' token so Pass 1 fails realistically)
        dot_e = E[self.id_to_slot[self.dot_id]]
        bias = 0.85 * dot_e + 0.15 * rng.normal(size=(self.D,)).astype(np.float32)
        self.p1_bias = bias / (np.linalg.norm(bias) + 1e-8)

        self.base_gain = 6.2 if ckpt_name == "base" else 7.8
        self.prov = dict(
            name=ckpt_name,
            mode="selftest",
            weights_header_sha256=sha256_bytes(f"toy-probe-{ckpt_name}-{seed_offset}".encode()),
            weights_bytes=int(E.nbytes),
            config_sha256=sha256_bytes(b"toy-probe-config-v1"),
            tokenizer_sha256=sha256_bytes(json.dumps(word_tok.vocab, sort_keys=True).encode()),
            runner_sha256=sha256_bytes(b"toy-probe-runner-v1"),
            lib_sha256=sha256_bytes(b"toy-probe-lib-v1"),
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

    def compute_messages(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Exact Inkling message-bank formula in NumPy: (a, b) [N, D] -> [N, 12, 4, D]."""
        bank = _rms_np(np.stack([a, b], axis=-2))  # [N, 2, D]
        q_flat = self.msg_queries.reshape(-1, self.D)  # [48, D]
        wts = _softmax_np((bank @ q_flat.T) * (self.D ** -0.5), axis=-2)  # [N, 2, 48]
        m = np.matmul(np.swapaxes(wts, -1, -2), bank).reshape(-1, 12, 4, self.D)
        return m.astype(np.float32)

    def make_computed_msg_fn(self, a: np.ndarray, b: np.ndarray):
        bank = _rms_np(np.stack([a, b], axis=-2))
        q_flat = self.msg_queries.reshape(-1, self.D)
        wts = _softmax_np((bank @ q_flat.T) * (self.D ** -0.5), axis=-2)
        wts_layers = wts.reshape(-1, 2, 12, 4)

        def get_layer(l: int) -> np.ndarray:
            return np.matmul(np.swapaxes(wts_layers[:, :, l, :], -1, -2), bank).astype(np.float32)

        return get_layer

    def _materialize_half_msgs(self, msgs, layer_start: int, layer_end: int, B: int, T: int) -> np.ndarray:
        if callable(msgs):
            layers = [msgs(l) for l in range(layer_start, layer_end)]
            return np.stack(layers, axis=1).reshape(B, T, layer_end - layer_start, 4, self.D)
        return msgs.reshape(B, T, 12, 4, self.D)[:, :, layer_start:layer_end]

    def _run_3a(self, emb: np.ndarray, h5: np.ndarray, msgs, B: int, T: int) -> np.ndarray:
        emb_bt = emb.reshape(B, T, self.D)
        h5_bt = h5.reshape(B, T, self.D)
        attn_in = 0.72 * h5_bt + 0.28 * emb_bt
        ctx = self._causal_attn(attn_in, self.Wq_3a, self.Wk_3a, self.Wv_3a)
        if msgs is None:
            out = 0.25 * h5_bt + 0.10 * ctx + 0.05 * emb_bt + 0.65 * self.p1_bias[None, None, :]
        else:
            m3a = self._materialize_half_msgs(msgs, 0, 6, B, T).mean(axis=2)  # [B, T, 4, D]
            w_ch = np.array([0.14, 0.10, 0.56, 0.20], dtype=np.float32)[None, None, :, None]
            m_mix = (m3a * w_ch).sum(axis=2)
            # Remove Pass-1 bias along p1_bias direction proportional to message alignment -> Pass 2->3 jumps!
            bias_proj = (m_mix * self.p1_bias[None, None, :]).sum(axis=-1, keepdims=True)
            m_clean = m_mix - 0.70 * bias_proj * self.p1_bias[None, None, :]
            out = 0.32 * h5_bt + 0.12 * ctx + 0.06 * emb_bt + 0.72 * _rms_np(m_clean + 0.45 * h5_bt) / np.sqrt(self.D)
        return out.reshape(B * T, self.D).astype(np.float32)

    def _run_3b(
        self, emb: np.ndarray, h5: np.ndarray, h35: np.ndarray, msgs, B: int, T: int
    ) -> np.ndarray:
        emb_bt = emb.reshape(B, T, self.D)
        h5_bt = h5.reshape(B, T, self.D)
        h35_bt = h35.reshape(B, T, self.D)
        ctx = self._causal_attn(0.75 * h35_bt + 0.15 * h5_bt + 0.10 * emb_bt, self.Wq_3b, self.Wk_3b, self.Wv_3b)
        if msgs is None:
            out = 0.42 * h35_bt + 0.15 * ctx + 0.28 * h5_bt + 0.05 * emb_bt
        else:
            m3b = self._materialize_half_msgs(msgs, 6, 12, B, T).mean(axis=2)
            w_ch = np.array([0.20, 0.20, 0.42, 0.18], dtype=np.float32)[None, None, :, None]
            m_mix = (m3b * w_ch).sum(axis=2)
            bias_proj = (m_mix * self.p1_bias[None, None, :]).sum(axis=-1, keepdims=True)
            m_clean = m_mix - 0.70 * bias_proj * self.p1_bias[None, None, :]
            out = 0.48 * h35_bt + 0.14 * ctx + 0.18 * h5_bt + 0.04 * emb_bt + 0.45 * _rms_np(m_clean + 0.45 * h35_bt) / np.sqrt(self.D)
        return out.reshape(B * T, self.D).astype(np.float32)

    def _coda(self, emb: np.ndarray, h5: np.ndarray, h_mid: np.ndarray, h_end: np.ndarray, B: int, T: int) -> np.ndarray:
        emb_bt = emb.reshape(B, T, self.D)
        h5_bt = h5.reshape(B, T, self.D)
        mid_bt = h_mid.reshape(B, T, self.D)
        end_bt = h_end.reshape(B, T, self.D)
        ctx = self._causal_attn(0.70 * end_bt + 0.30 * mid_bt, self.Wq_cd, self.Wk_cd, self.Wv_cd)
        # Explicit AttnRes-style read of [emb, h5, h_mid (h35), h_end (h41)]
        fin = 0.06 * emb_bt + 0.16 * h5_bt + 0.30 * mid_bt + 0.38 * end_bt + 0.10 * ctx
        fin_norm = fin / (np.linalg.norm(fin, axis=-1, keepdims=True) + 1e-8)
        return fin_norm.reshape(B * T, self.D).astype(np.float32)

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
                # Deterministic causal perturbation independent of future tokens
                w = self.inv_vocab.get(int(tok), "")
                val = 0 if w in self.all_answers else int(tok)
                h = ((h ^ val) * 16777619) & 0xFFFFFFFF
                noise_bt[b, t] = self.E[h % self.n_slots]
        emb = emb_bt.reshape(B * T, self.D)
        h5_raw = 0.18 * emb_bt + 0.62 * tgt_bt + 0.28 * noise_bt
        h5_bt = h5_raw / (np.linalg.norm(h5_raw, axis=-1, keepdims=True) + 1e-8)
        h5 = h5_bt.reshape(B * T, self.D).astype(np.float32)

        h11 = self._run_3a(emb, h5, None, B, T)
        h17 = self._run_3b(emb, h5, h11, None, B, T)
        fin_p1 = self._coda(emb, h5, h11, h17, B, T)
        m2 = self.compute_messages(h11, h17)

        h23 = self._run_3a(emb, h5, m2, B, T)
        h29 = self._run_3b(emb, h5, h23, m2, B, T)
        fin_p2 = self._coda(emb, h5, h23, h29, B, T)
        m3 = self.compute_messages(h23, h29)

        h35_nat = self._run_3a(emb, h5, m3, B, T)
        h41_nat = self._run_3b(emb, h5, h35_nat, m3, B, T)
        fin_p3 = self._coda(emb, h5, h35_nat, h41_nat, B, T)

        return dict(
            B=B, T=T, emb=emb, h5=h5, h11=h11, h17=h17, h23=h23, h29=h29,
            m2=m2, m3=m3, h35_nat=h35_nat, fin_p1=fin_p1, fin_p2=fin_p2, fin_p3=fin_p3,
        )

    def make_partner_index(self, B: int) -> np.ndarray:
        assert B % 2 == 0, f"expected even batch size for paired swap, got B={B}"
        return np.array([r ^ 1 for r in range(B)], dtype=np.int32)

    def make_partner_msg_fn(self, msgs: np.ndarray, partner_idx: np.ndarray, B: int, T: int):
        msgs_bt = msgs.reshape(B, T, 12, 4, self.D)
        bt = B * T

        def get_layer(l: int) -> np.ndarray:
            return msgs_bt[:, :, l, :, :][partner_idx].reshape(bt, 4, self.D)

        return get_layer

    def make_masked_msg_fn(
        self,
        m_base: np.ndarray,
        m_src: np.ndarray,
        mask: int,
        B: int,
        T: int,
        partner_idx=None,
        swap_src: bool = False,
    ):
        base_bt = m_base.reshape(B, T, 12, 4, self.D)
        src_bt = m_src.reshape(B, T, 12, 4, self.D)
        bt = B * T
        if swap_src:
            assert partner_idx is not None, "partner_idx required when swap_src=True"

        def get_layer(l: int) -> np.ndarray:
            base_l = base_bt[:, :, l, :, :]
            src_l = src_bt[:, :, l, :, :]
            ch = [
                (src_l[:, :, c, :][partner_idx] if swap_src else src_l[:, :, c, :])
                if ((mask >> c) & 1)
                else base_l[:, :, c, :]
                for c in range(4)
            ]
            out = np.stack(ch, axis=2).reshape(bt, 4, self.D)
            if self.bug_mode == "broken_self_patch":
                out = out + np.float32(0.15)
            return out

        return get_layer

    def swap_msg_partners(self, msgs: np.ndarray, B: int, T: int) -> np.ndarray:
        partner = np.array([r ^ 1 for r in range(B)], dtype=np.int32)
        return msgs.reshape(B, T, 12, 4, self.D)[partner].reshape(B * T, 12, 4, self.D).copy()

    def swap_state_partners(self, x: np.ndarray, B: int, T: int) -> np.ndarray:
        partner = np.array([r ^ 1 for r in range(B)], dtype=np.int32)
        return x.reshape(B, T, self.D)[partner].reshape(B * T, self.D).copy()

    def blend_state(self, own_x: np.ndarray, partner_x: np.ndarray, mask_bt: np.ndarray, B: int, T: int) -> np.ndarray:
        assert mask_bt.shape == (B, T) and mask_bt.dtype == np.bool_
        out = np.where(
            mask_bt[..., None],
            partner_x.reshape(B, T, self.D),
            own_x.reshape(B, T, self.D),
        ).reshape(B * T, self.D)
        return out.astype(np.float32)

    def patch_messages(
        self, m_base: np.ndarray, m_src: np.ndarray, visit_start: int, visit_end: int, mask: int, B: int, T: int
    ) -> np.ndarray:
        assert 30 <= visit_start <= visit_end <= 41
        l0, l1 = visit_start - 30, visit_end - 30 + 1
        out = m_base.reshape(B, T, 12, 4, self.D).copy()
        src = m_src.reshape(B, T, 12, 4, self.D)
        for c in range(4):
            if (mask >> c) & 1:
                out[:, :, l0:l1, c, :] = src[:, :, l0:l1, c, :]
        if self.bug_mode == "broken_self_patch":
            out = out + np.float32(0.15)
        return out.reshape(B * T, 12, 4, self.D)

    def run_pass3_full(
        self, emb_in: np.ndarray, h5_in: np.ndarray, m_3a, m_3b, B: int, return_h35: bool = False
    ):
        T = emb_in.shape[0] // B
        h35 = self._run_3a(emb_in, h5_in, m_3a, B, T)
        h41 = self._run_3b(emb_in, h5_in, h35, m_3b, B, T)
        fin = self._coda(emb_in, h5_in, h35, h41, B, T)
        return (fin, h35) if return_h35 else fin

    def run_pass3_from_h35(self, cache: dict, h35_patched: np.ndarray, m_3b) -> np.ndarray:
        B, T = cache["B"], cache["T"]
        emb, h5 = cache["emb"], cache["h5"]
        h35_use = h35_patched
        if self.bug_mode == "broken_h35_000":
            h35_use = h35_patched + np.float32(0.15)
        h41 = self._run_3b(emb, h5, h35_use, m_3b, B, T)
        # Bug mode: forget to carry patched h35 into Coda (falls back to cache["h35_nat"]!)
        coda_h35 = cache["h35_nat"] if self.bug_mode == "broken_h35_coda" else h35_use
        return self._coda(emb, h5, coda_h35, h41, B, T)

    def extract_q2_hidden(self, fin: np.ndarray, q2_pos: np.ndarray, T: int) -> np.ndarray:
        B = len(q2_pos)
        at = np.array([r * T + int(q2_pos[r]) for r in range(B)], dtype=np.int32)
        return fin[at]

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
        logits = self.base_gain * (y_all @ self.E.T)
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

    def score_q2(self, fin: np.ndarray, q2_pos: np.ndarray, orig_ans: np.ndarray, flip_ans: np.ndarray, T: int):
        y = self.extract_q2_hidden(fin, q2_pos, T)
        lps, top1s = self.score_q2_hidden([y], orig_ans, flip_ans)
        return lps[0], top1s[0]

    def check_inkrun_parity(self, seq0: list[int]) -> float:
        return 0.0

    def clear_cache(self):
        pass

    def close(self):
        pass


# --------------------------------------------------------------------------- core 34-arm probe engine
def measure_probe_checkpoint(backend, pair_rows: list[dict], packed: dict[str, np.ndarray], spec: dict) -> dict:
    """Run untouched Pass 1/2/3, all 34 exact probe arms, and per-pair Coda-h35 conservation probe."""
    N = len(pair_rows)
    K = len(ARM_NAMES)
    channels = list(spec["channels"])
    assert channels == ["q", "k", "v", "mlp"], f"unexpected channel order: {channels}"
    bug_mode = getattr(backend, "bug_mode", None)

    pass_lp = np.zeros((N, 2, 3, 2), dtype=np.float32)
    pass_top1 = np.zeros((N, 2, 3), dtype=np.int32)
    arm_lp = np.zeros((N, 2, K, 2), dtype=np.float32)
    arm_top1 = np.zeros((N, 2, K), dtype=np.int32)
    probe_h35_coda_lp = np.zeros((N, 2, 2), dtype=np.float32)

    L0 = int(packed["seq_lens"][0])
    backend.check_inkrun_parity(packed["orig_ids"][0, :L0].tolist())

    for batch_idxs, T in iter_pair_batches(pair_rows, backend.max_tokens):
        P = len(batch_idxs)
        B = 2 * P
        seqs = []
        q2_b = np.zeros(B, dtype=np.int32)
        oa_b = np.zeros(B, dtype=np.int32)
        fa_b = np.zeros(B, dtype=np.int32)
        fact_mask = np.zeros((B, T), dtype=np.bool_)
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
                fact_mask[r, f0] = True
                fact_mask[r, f1] = True
                q2_mask[r, p2] = True

        rest_mask = ~(fact_mask | q2_mask)
        nonfact_mask = ~fact_mask
        zeros_mask = np.zeros((B, T), dtype=np.bool_)
        ones_mask = np.ones((B, T), dtype=np.bool_)
        assert not (fact_mask & q2_mask).any()
        assert (fact_mask | q2_mask | rest_mask).all()
        assert int(fact_mask.sum()) == 2 * B and int(q2_mask.sum()) == B

        cache = backend.prefix_through_pass3(seqs)
        # Keep only tiny [B, D] Q2 hidden vectors (~0.58 MB each) and detach fin_p1/p2/p3 immediately.
        q2_hiddens = [
            backend.extract_q2_hidden(cache.pop("fin_p1"), q2_b, T),
            backend.extract_q2_hidden(cache.pop("fin_p2"), q2_b, T),
            backend.extract_q2_hidden(cache.pop("fin_p3"), q2_b, T),
        ]
        arm_slots: dict[str, int] = {}

        def enqueue_arm(arm_name: str, fin):
            assert arm_name not in arm_slots, f"duplicate arm {arm_name!r}"
            arm_slots[arm_name] = len(q2_hiddens)
            q2_hiddens.append(backend.extract_q2_hidden(fin, q2_b, T))

        emb, h5 = cache["emb"], cache["h5"]
        h11, h17, h23, h29 = cache["h11"], cache["h17"], cache["h23"], cache["h29"]
        m2_own, m3_own, h35_nat = cache["m2"], cache["m3"], cache["h35_nat"]

        partner_idx = backend.make_partner_index(B)
        emb_other = backend.swap_state_partners(emb, B, T)
        h5_other = backend.swap_state_partners(h5, B, T)
        h35_other = backend.swap_state_partners(h35_nat, B, T)
        m3_other_fn = backend.make_partner_msg_fn(m3_own, partner_idx, B, T)
        m2_other_fn = backend.make_partner_msg_fn(m2_own, partner_idx, B, T)

        # ---- Group 1: Conservation & Parity (2 arms)
        m3_self_fn = backend.make_masked_msg_fn(m3_own, m3_own, 15, B, T, swap_src=False)
        emb_self = backend.blend_state(emb, emb_other, zeros_mask, B, T)
        h5_self = backend.blend_state(h5, h5_other, zeros_mask, B, T)
        enqueue_arm("self_patch", backend.run_pass3_full(emb_self, h5_self, m3_self_fn, m3_self_fn, B))
        del m3_self_fn, emb_self, h5_self

        # Bug mode `broken_cf_conservation`: forgets to swap emb (swaps only h5 and m3).
        emb_cf_full = emb if bug_mode == "broken_cf_conservation" else emb_other
        enqueue_arm(
            "cf_pre_all_stale_m3",
            backend.run_pass3_full(emb_cf_full, h5_other, m3_other_fn, m3_other_fn, B),
        )
        del emb_cf_full

        # ---- Group 2: Iteration Age: own m2 vs own m3 (11 arms)
        # Reuse h35_m2 from age_m2_m2 for age_m2_m3, and h35_nat for age_m3_m2 (exact algebraic identity).
        m_age_3b = m3_own if bug_mode == "broken_age_m2_m2" else m2_own
        fin_m2_m2, h35_m2 = backend.run_pass3_full(emb, h5, m2_own, m_age_3b, B, return_h35=True)
        del m_age_3b
        enqueue_arm("age_m2_m2", fin_m2_m2)
        del fin_m2_m2
        enqueue_arm("age_m2_m3", backend.run_pass3_from_h35(cache, h35_m2, m3_own))
        del h35_m2
        enqueue_arm("age_m3_m2", backend.run_pass3_from_h35(cache, h35_nat, m2_own))

        for c_idx, cname in enumerate(channels):
            m_dmg_fn = backend.make_masked_msg_fn(m3_own, m2_own, 1 << c_idx, B, T, swap_src=False)
            enqueue_arm(f"age_joint_dmg_{cname}", backend.run_pass3_full(emb, h5, m_dmg_fn, m_dmg_fn, B))
            del m_dmg_fn

        for c_idx, cname in enumerate(channels):
            m_rep_fn = backend.make_masked_msg_fn(m2_own, m3_own, 1 << c_idx, B, T, swap_src=False)
            enqueue_arm(f"age_joint_rep_{cname}", backend.run_pass3_full(emb, h5, m_rep_fn, m_rep_fn, B))
            del m_rep_fn

        # ---- Group 3: Message Source: Pass-2 midpoint h23 vs endpoint h29 (2 arms)
        m_h11_h29_fn = backend.make_computed_msg_fn(h11, h29)
        enqueue_arm("src_h11_h29", backend.run_pass3_full(emb, h5, m_h11_h29_fn, m_h11_h29_fn, B))
        del m_h11_h29_fn

        m_h23_h17_fn = backend.make_computed_msg_fn(h23, h17)
        enqueue_arm("src_h23_h17", backend.run_pass3_full(emb, h5, m_h23_h17_fn, m_h23_h17_fn, B))
        del m_h23_h17_fn

        # Drop Pass-1/2 hidden states once Group 3 finishes (~148 MB freed).
        del h11, h17, h23, h29
        for k_drop in ("h11", "h17", "h23", "h29"):
            cache.pop(k_drop, None)

        # ---- Group 4: Full Joint Counterfactual m3 / m2 across 3A+3B (7 arms)
        # Reuse h35_cf_m3 from cf_m3_3a_all for cf_m3_joint_all (exact algebraic identity).
        fin_cf_3a, h35_cf_m3 = backend.run_pass3_full(emb, h5, m3_other_fn, m3_own, B, return_h35=True)
        enqueue_arm("cf_m3_3a_all", fin_cf_3a)
        del fin_cf_3a
        enqueue_arm("cf_m3_joint_all", backend.run_pass3_from_h35(cache, h35_cf_m3, m3_other_fn))
        del h35_cf_m3

        enqueue_arm("cf_m2_joint_all", backend.run_pass3_full(emb, h5, m2_other_fn, m2_other_fn, B))
        # m2_own (1.78 GB) is never needed after cf_m2_joint_all; drop immediately before remaining arms.
        del m2_other_fn, m2_own
        cache.pop("m2", None)

        for c_idx, cname in enumerate(channels):
            m_cf_fn = backend.make_masked_msg_fn(
                m3_own, m3_own, 1 << c_idx, B, T, partner_idx=partner_idx, swap_src=True
            )
            enqueue_arm(f"cf_m3_joint_{cname}", backend.run_pass3_full(emb, h5, m_cf_fn, m_cf_fn, B))
            del m_cf_fn

        # ---- Group 5: Pre-loop (h5, emb) vs m3 Conservation Split (3 arms)
        enqueue_arm(
            "cf_pre_all_fresh_m3",
            backend.run_pass3_full(emb_other, h5_other, m3_own, m3_own, B),
        )

        emb_fact = backend.blend_state(emb, emb_other, fact_mask, B, T)
        h5_fact = backend.blend_state(h5, h5_other, fact_mask, B, T)
        enqueue_arm(
            "cf_pre_fact_fresh_m3",
            backend.run_pass3_full(emb_fact, h5_fact, m3_own, m3_own, B),
        )
        del emb_fact, h5_fact

        emb_nonfact = backend.blend_state(emb, emb_other, nonfact_mask, B, T)
        h5_nonfact = backend.blend_state(h5, h5_other, nonfact_mask, B, T)
        enqueue_arm(
            "cf_pre_nonfact_fresh_m3",
            backend.run_pass3_full(emb_nonfact, h5_nonfact, m3_own, m3_own, B),
        )
        del emb_nonfact, h5_nonfact

        # ---- Group 6: Midpoint h35 Position Decomposition into 3B + Coda (9 arms)
        h35_masks = (
            ("h35_000", zeros_mask, m3_own),
            ("h35_100", fact_mask, m3_own),
            ("h35_010", q2_mask, m3_own),
            ("h35_001", rest_mask, m3_own),
            ("h35_110", fact_mask | q2_mask, m3_own),
            ("h35_101", fact_mask | rest_mask, m3_own),
            ("h35_011", q2_mask | rest_mask, m3_own),
            ("h35_111", ones_mask, m3_own),
            ("h35_111_stale_3b", ones_mask, m3_other_fn),
        )
        for arm_name, pos_mask, m_3b in h35_masks:
            h35_p = backend.blend_state(h35_nat, h35_other, pos_mask, B, T)
            fin_h = backend.run_pass3_from_h35(cache, h35_p, m_3b)
            enqueue_arm(arm_name, fin_h)
            del h35_p, fin_h
        del h35_masks, m_3b

        # ---- Exact Coda-carry conservation check for run_pass3_from_h35:
        # Construct partner_cache with partner (emb, h5) while deliberately leaving h35_nat as OWN h35_nat.
        # Calling run_pass3_from_h35(partner_cache, h35_other, m3_other_fn) MUST reproduce partner nat_p3
        # iff h35_patched is carried into BOTH 3B AND Coda (never leaking cache["h35_nat"]).
        partner_cache = dict(cache, emb=emb_other, h5=h5_other)
        fin_coda_chk = backend.run_pass3_from_h35(partner_cache, h35_other, m3_other_fn)
        coda_slot = len(q2_hiddens)
        q2_hiddens.append(backend.extract_q2_hidden(fin_coda_chk, q2_b, T))
        del partner_cache, fin_coda_chk

        # Free m3 (1.78 GB) and all cached activations BEFORE scoring all 38 * B Q2 rows in ONE call.
        assert len(arm_slots) == K and len(q2_hiddens) == 3 + K + 1
        del cache, emb, h5, m3_own, h35_nat
        del emb_other, h5_other, h35_other, m3_other_fn, partner_idx
        all_lp, all_top1 = backend.score_q2_hidden(q2_hiddens, oa_b, fa_b)
        del q2_hiddens

        for p_idx in range(3):
            plp, pt1 = all_lp[p_idx], all_top1[p_idx]
            for j, pi in enumerate(batch_idxs):
                pass_lp[pi, 0, p_idx] = plp[2 * j]
                pass_lp[pi, 1, p_idx] = plp[2 * j + 1]
                pass_top1[pi, 0, p_idx] = pt1[2 * j]
                pass_top1[pi, 1, p_idx] = pt1[2 * j + 1]

        for arm_name, slot in arm_slots.items():
            k = ARM_INDEX[arm_name]
            lp_b, t1_b = all_lp[slot], all_top1[slot]
            for j, pi in enumerate(batch_idxs):
                arm_lp[pi, 0, k] = lp_b[2 * j]
                arm_lp[pi, 1, k] = lp_b[2 * j + 1]
                arm_top1[pi, 0, k] = t1_b[2 * j]
                arm_top1[pi, 1, k] = t1_b[2 * j + 1]

        clp = all_lp[coda_slot]
        for j, pi in enumerate(batch_idxs):
            probe_h35_coda_lp[pi, 0] = clp[2 * j]
            probe_h35_coda_lp[pi, 1] = clp[2 * j + 1]

        backend.clear_cache()

    if bug_mode == "nan_arm":
        arm_lp[0, 0, ARM_INDEX["age_m2_m3"], 0] = np.float32(np.nan)

    return dict(
        pass_lp=pass_lp,
        pass_top1=pass_top1,
        arm_lp=arm_lp,
        arm_top1=arm_top1,
        probe_h35_coda_lp=probe_h35_coda_lp,
    )


def save_probe_shard(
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
    """Write one compact compressed .npz shard `probe_{wording}_{ckpt}.npz` and assert <= maxShardBytes."""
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
        checkpoint_names=ckpt_names,
        checkpoints=ckpt_provs,
        script_sha256=sha256_file(Path(__file__).resolve()),
        pairs_sha256=sha256_file(Path(pairs_mod.__file__).resolve()),
        elapsed_sec=round(float(elapsed_sec), 3),
    )
    if meta_overrides:
        meta.update(meta_overrides)

    fname = f"probe_{wording}{suffix}.npz"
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
    h = hashlib.sha256(f"{spec['seed']}/probe/{tag}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little")


def paired_bootstrap_ci(values: np.ndarray, spec: dict, tag: str, n_boot: int = 1000) -> tuple[float, float]:
    """Deterministic 1,000-resample paired bootstrap 95% confidence interval."""
    v = np.asarray(values, dtype=np.float64)
    assert v.ndim == 1 and len(v) >= 1
    rng = np.random.default_rng(_seed_int(spec, tag))
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def verify_probe_shard(shard_path: Path, spec: dict, n_boot: int = 1000) -> tuple[list[tuple[str, str]], dict]:
    """Verify all structural, provenance, and algebraic conservation laws on one probe .npz shard."""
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
        arm_lp = z[f"{cname}:arm_lp"]
        arm_top1 = z[f"{cname}:arm_top1"]
        probe_coda_lp = z[f"{cname}:probe_h35_coda_lp"]

        want_shapes = [
            ("pass_lp", pass_lp.shape, (N, 2, 3, 2)),
            ("pass_top1", pass_top1.shape, (N, 2, 3)),
            ("arm_lp", arm_lp.shape, (N, 2, K, 2)),
            ("arm_top1", arm_top1.shape, (N, 2, K)),
            ("probe_h35_coda_lp", probe_coda_lp.shape, (N, 2, 2)),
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
            ("arm_lp", arm_lp),
            ("probe_h35_coda_lp", probe_coda_lp),
        ):
            if not np.isfinite(arr).all():
                fail("NON_FINITE", f"{cname}:{nm} contains NaN/Inf")
                non_finite = True
        if non_finite:
            continue

        nat_p2 = pass_lp[:, :, 1, :]
        nat_p3 = pass_lp[:, :, 2, :]
        partner_nat_p3 = nat_p3[:, ::-1, :]

        # Algebraic conservation law 1: self_patch == nat_p3
        d_self = float(np.max(np.abs(arm_lp[:, :, ARM_INDEX["self_patch"], :] - nat_p3)))
        if d_self > tol:
            fail("PARITY_FAIL", f"{cname}: self_patch max diff {d_self:.3e} > parityTol={tol:.1e}")

        # Algebraic conservation law 2: h35_000 == nat_p3
        d_h35_0 = float(np.max(np.abs(arm_lp[:, :, ARM_INDEX["h35_000"], :] - nat_p3)))
        if d_h35_0 > tol:
            fail("BROKEN_H35_PARITY", f"{cname}: h35_000 max diff {d_h35_0:.3e} > parityTol={tol:.1e}")

        # Algebraic conservation law 3: age_m2_m2 == nat_p2
        d_age = float(np.max(np.abs(arm_lp[:, :, ARM_INDEX["age_m2_m2"], :] - nat_p2)))
        if d_age > tol:
            fail("BROKEN_AGE_CONSERVATION", f"{cname}: age_m2_m2 vs nat_p2 max diff {d_age:.3e} > parityTol={tol:.1e}")

        # Algebraic conservation law 4: cf_pre_all_stale_m3 == partner nat_p3
        d_cf_pre = float(np.max(np.abs(arm_lp[:, :, ARM_INDEX["cf_pre_all_stale_m3"], :] - partner_nat_p3)))
        if d_cf_pre > tol:
            fail(
                "BROKEN_PRE_CONSERVATION",
                f"{cname}: cf_pre_all_stale_m3 vs partner nat_p3 max diff {d_cf_pre:.3e} > parityTol={tol:.1e}",
            )

        # Algebraic conservation law 5: run_pass3_from_h35 carries patched h35 into BOTH 3B and Coda
        d_h35_coda = float(np.max(np.abs(probe_coda_lp - partner_nat_p3)))
        if d_h35_coda > tol:
            fail(
                "BROKEN_H35_CODA",
                f"{cname}: probe_h35_coda vs partner nat_p3 max diff {d_h35_coda:.3e} > parityTol={tol:.1e} "
                "(patched h35 not carried into Coda AttnRes)",
            )

        # Compute per-pass and per-arm pair-level statistics
        pass_ok = (pass_top1[:, 0, :] == orig_ans[:, None]) & (pass_top1[:, 1, :] == flip_ans[:, None])
        pass_lo = 0.5 * (
            (pass_lp[:, 0, :, 0] - pass_lp[:, 0, :, 1]) + (pass_lp[:, 1, :, 1] - pass_lp[:, 1, :, 0])
        ).astype(np.float64)

        nat_ok = pass_ok[:, 2]
        nat_lo = pass_lo[:, 2]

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
                )
            )

        ckpt_reports[cname] = dict(
            n=N,
            bytes=sz,
            pass_acc=[float(pass_ok[:, p].mean()) for p in range(3)],
            pass_lo=[float(pass_lo[:, p].mean()) for p in range(3)],
            conservation=dict(
                self_patch=d_self,
                h35_000=d_h35_0,
                age_m2_m2=d_age,
                cf_pre_all_stale_m3=d_cf_pre,
                probe_h35_coda=d_h35_coda,
            ),
            arms=arms_summary,
        )

    return errors, dict(meta=meta, checkpoints=ckpt_reports)


def verify_probe_set(shard_paths: list[Path], spec: dict, n_boot: int = 1000) -> tuple[bool, dict]:
    """Verify every probe shard and cross-shard input parity across checkpoints."""
    if not shard_paths:
        return False, dict(passed=False, per_shard_errors={}, set_errors=[("NO_SHARDS", "no .npz shards found")], summaries=[])

    disp = _shard_display_keys(shard_paths)
    per_shard_errors: dict[str, list[tuple[str, str]]] = {}
    set_errors: list[tuple[str, str]] = []
    summaries: list[tuple[str, Path, dict]] = []

    for p in shard_paths:
        key = disp[p]
        errs, summ = verify_probe_shard(p, spec, n_boot=n_boot)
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
                    set_errors.append(("INPUT_MISMATCH", f"{key} input array {arr_k!r} differs from {ref_key} for {sw}"))
                    break

    passed = (not per_shard_errors) and (not set_errors)
    return passed, dict(
        passed=passed,
        per_shard_errors=per_shard_errors,
        set_errors=set_errors,
        summaries=[(k, s) for k, _, s in summaries],
    )


def format_summary_table(key: str, summ: dict) -> str:
    """Format a clean human-readable summary table for every checkpoint and arm in a shard."""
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
            "Conservation max|diff|: "
            f"self_patch={cons['self_patch']:.2e}, "
            f"h35_000={cons['h35_000']:.2e}, "
            f"age_m2_m2={cons['age_m2_m2']:.2e}, "
            f"cf_pre_all_stale_m3={cons['cf_pre_all_stale_m3']:.2e}, "
            f"probe_h35_coda={cons['probe_h35_coda']:.2e}"
        )
        hdr = (
            f"{'Arm':<25} {'Acc':>6} {'Drop':>7} {'L/R':>6} "
            f"{'Drop 95% CI':>17} {'MeanLO':>7} {'dLO':>7} {'dLO 95% CI':>17}"
        )
        lines.append(hdr)
        lines.append("-" * len(hdr))
        for a in rep["arms"]:
            dlo_c0, dlo_c1 = a["dlo_ci"]
            dr_c0, dr_c1 = a["drop_ci"]
            lr = f"{a['losses']}/{a['rescues']}"
            lines.append(
                f"{a['arm']:<25} {a['paired_acc']:6.3f} {a['drop_acc']:+7.3f} {lr:>6} "
                f"[{dr_c0:+6.3f}, {dr_c1:+6.3f}] {a['mean_lo']:+7.2f} {a['dlo']:+7.2f} [{dlo_c0:+6.2f}, {dlo_c1:+6.2f}]"
            )
    return "\n".join(lines)


# --------------------------------------------------------------------------- Selftest
def run_synthetic_probe_shards(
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
                be = ToyProbeBackend(cname, wt, passages.WORDINGS, bug_mode=bug_mode)
                res = measure_probe_checkpoint(be, rows, packed, spec)
                prov = be.prov
                be.close()
                written.append(
                    save_probe_shard(
                        out_dir / cname, split_name, w, packed, {cname: res}, {cname: prov}, spec, time.perf_counter() - t0,
                        allow_nonfinite=(bug_mode == "nan_arm"),
                    )
                )
        else:
            per_ckpt = {}
            provs = {}
            for cname in checkpoints:
                be = ToyProbeBackend(cname, wt, passages.WORDINGS, bug_mode=bug_mode)
                per_ckpt[cname] = measure_probe_checkpoint(be, rows, packed, spec)
                provs[cname] = be.prov
                be.close()
            written.append(
                save_probe_shard(
                    out_dir, split_name, w, packed, per_ckpt, provs, spec, time.perf_counter() - t0,
                    allow_nonfinite=(bug_mode == "nan_arm"),
                )
            )
    return written


def selftest() -> dict:
    spec = pairs_mod.load_spec()
    pilot_n = int(spec["splits"]["pilot"])
    w0 = [spec["wordings"]["dev"][0]]
    results: dict = {}

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 1. Valid per-checkpoint subdir layout (exact probe.nix layout: /work/out/base & /work/out/post)
        valid_dir = root / "valid"
        valid_shards = run_synthetic_probe_shards(
            valid_dir, spec, count=pilot_n, split_name="pilot", per_checkpoint_subdirs=True
        )
        assert len(valid_shards) == 4, f"expected 4 shards (2 wordings x 2 ckpts), got {len(valid_shards)}"
        ok, rep = verify_probe_set(collect_shard_paths([valid_dir]), spec, n_boot=1000)
        assert ok, f"valid synthetic probe shards failed verification: {rep['per_shard_errors']} {rep['set_errors']}"
        max_shard_bytes = max(p.stat().st_size for p in valid_shards)
        assert max_shard_bytes < 500_000, f"shard too large: {max_shard_bytes} B"

        # Verify summary table formatter runs cleanly and includes all 34 arms + losses/rescues + CIs
        sample_table = format_summary_table(*rep["summaries"][0])
        for aname in ARM_NAMES:
            assert aname in sample_table, f"arm {aname!r} missing from summary table"

        conservation_max = {}
        for key, summ in rep["summaries"]:
            for cname, crep in summ["checkpoints"].items():
                conservation_max[f"{key}:{cname}"] = crep["conservation"]
        results["valid_shards"] = {p.name: p.stat().st_size for p in valid_shards}
        results["max_shard_bytes"] = max_shard_bytes
        results["n_arms"] = len(ARM_NAMES)
        results["conservation_max_diffs"] = conservation_max

        # Verify algebraic h35-reuse shortcuts match full 18-layer runs bit-for-bit on ToyProbeBackend
        passages = pairs_mod._import_passages()
        wt = pairs_mod.WordTokenizer.from_wordings(passages.WORDINGS)
        be_chk = ToyProbeBackend("base", wt, passages.WORDINGS)
        chk_rows = pairs_mod.generate_pairs(wt.encode_ids, w0[0], 4, spec, wordings_map=passages.WORDINGS)
        chk_packed = pack_pairs_with_eot(chk_rows, int(spec["eotTokenId"]), int(spec["gates"]["maxSeqLen"]))
        chk_batch, chk_T = next(iter_pair_batches(chk_rows, be_chk.max_tokens))
        chk_seqs = []
        for pi in chk_batch:
            L = int(chk_packed["seq_lens"][pi])
            chk_seqs.append(chk_packed["orig_ids"][pi, :L].tolist())
            chk_seqs.append(chk_packed["flip_ids"][pi, :L].tolist())
        B_chk = len(chk_seqs)
        c = be_chk.prefix_through_pass3(chk_seqs)
        m3_o = be_chk.swap_msg_partners(c["m3"], B_chk, chk_T)
        _, h35_m2 = be_chk.run_pass3_full(c["emb"], c["h5"], c["m2"], c["m2"], B_chk, return_h35=True)
        _, h35_cf = be_chk.run_pass3_full(c["emb"], c["h5"], m3_o, c["m3"], B_chk, return_h35=True)
        tol = float(spec["gates"]["parityTol"])
        assert float(np.max(np.abs(
            be_chk.run_pass3_from_h35(c, h35_m2, c["m3"]) - be_chk.run_pass3_full(c["emb"], c["h5"], c["m2"], c["m3"], B_chk)
        ))) <= tol
        assert float(np.max(np.abs(
            be_chk.run_pass3_from_h35(c, c["h35_nat"], c["m2"]) - be_chk.run_pass3_full(c["emb"], c["h5"], c["m3"], c["m2"], B_chk)
        ))) <= tol
        assert float(np.max(np.abs(
            be_chk.run_pass3_from_h35(c, h35_cf, m3_o) - be_chk.run_pass3_full(c["emb"], c["h5"], m3_o, m3_o, B_chk)
        ))) <= tol
        be_chk.close()
        results["h35_reuse_shortcuts_exact"] = True

        # Verify pair-level losses & rescues accounting on a shard with explicit mixed losses + rescues
        lr_path = root / "lr_test.npz"
        z_src = dict(np.load(valid_shards[0], allow_pickle=False))
        pt1 = z_src["base:pass_top1"].copy()
        at1 = z_src["base:arm_top1"].copy()
        oa, fa = z_src["orig_ans"], z_src["flip_ans"]
        # Force all pairs natively right EXCEPT pairs 0 and 1 (natively wrong),
        # then on age_m2_m3 rescue pairs 0 and 1 (+2 rescues) and lose pairs 2, 3, 4 (+3 losses) -> net drop = +1/32
        pt1[:, 0, 2] = oa
        pt1[:, 1, 2] = fa
        pt1[0, 0, 2] = fa[0]
        pt1[1, 1, 2] = oa[1]
        k_lr = ARM_INDEX["age_m2_m3"]
        at1[:, 0, k_lr] = oa
        at1[:, 1, k_lr] = fa
        at1[2, 0, k_lr] = fa[2]
        at1[3, 0, k_lr] = fa[3]
        at1[4, 1, k_lr] = oa[4]
        z_src["base:pass_top1"] = pt1
        z_src["base:arm_top1"] = at1
        np.savez_compressed(lr_path, **z_src)
        lr_errs, lr_summ = verify_probe_shard(lr_path, spec, n_boot=100)
        assert not lr_errs, f"lr_test unexpected errors: {lr_errs}"
        lr_arm = lr_summ["checkpoints"]["base"]["arms"][k_lr]
        assert lr_arm["losses"] == 3 and lr_arm["rescues"] == 2, f"bad L/R: {lr_arm}"
        assert abs(lr_arm["drop_acc"] - (3 - 2) / pilot_n) < 1e-12
        results["losses_rescues_verified"] = dict(losses=lr_arm["losses"], rescues=lr_arm["rescues"])

        # 2. Broken variants: MUST be caught by verify_probe_set with exact reason codes
        mutants = (
            ("broken_age_m2_m2", "BROKEN_AGE_CONSERVATION"),
            ("broken_cf_conservation", "BROKEN_PRE_CONSERVATION"),
            ("broken_h35_coda", "BROKEN_H35_CODA"),
            ("broken_self_patch", "PARITY_FAIL"),
            ("broken_h35_000", "BROKEN_H35_PARITY"),
            ("nan_arm", "NON_FINITE"),
        )
        caught = {}
        for bug_name, want_code in mutants:
            mdir = root / f"mut_{bug_name}"
            mshards = run_synthetic_probe_shards(
                mdir, spec, wordings=w0, count=pilot_n, split_name="pilot",
                bug_mode=bug_name, checkpoints=("base",), per_checkpoint_subdirs=True,
            )
            ok_m, rep_m = verify_probe_set(mshards, spec, n_boot=100)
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
        print(f"[probe] loading {cname} from {wdir} ({time.perf_counter() - t0:.1f}s)", flush=True)
        be = MlxInklingBackend(cname, wdir)
        for w in wordings:
            t_w = time.perf_counter()
            results_by_w[w][cname] = measure_probe_checkpoint(be, pairs_by_w[w], packed_by_w[w], spec)
            print(
                f"[probe] {cname} {w} ({count} pairs, {len(ARM_NAMES)} arms) done in {time.perf_counter() - t_w:.1f}s",
                flush=True,
            )
        provs[cname] = be.prov
        be.close()

    written = []
    for w in wordings:
        dest = save_probe_shard(
            out_dir, mode, w, packed_by_w[w], results_by_w[w], provs, spec, time.perf_counter() - t0
        )
        written.append(dest)

    total_bytes = sum(p.stat().st_size for p in written)
    max_bytes = int(spec["gates"]["maxShardBytes"])
    assert total_bytes <= max_bytes, f"total output {total_bytes} bytes exceeds maxShardBytes={max_bytes}"
    for p in written:
        print(f"[probe] saved {p.name} bytes={p.stat().st_size} sha256={sha256_file(p)}", flush=True)
    print(f"[probe] total_bytes={total_bytes} elapsed={time.perf_counter() - t0:.1f}s", flush=True)


def main(argv: list[str]):
    if "--selftest" in argv:
        info = selftest()
        print("probe selftest ok:", json.dumps(info))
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
        assert pos, "usage: probe.py --verify [--spec SPEC.json] PATH [PATH...]"
        spec = pairs_mod.load_spec(spec_path)
        shards = collect_shard_paths(pos)
        assert shards, f"no .npz shards found under {pos}"
        ok, rep = verify_probe_set(shards, spec, n_boot=1000)
        for key, summ in rep["summaries"]:
            errs = rep["per_shard_errors"].get(key)
            if errs:
                print(f"FAIL {key}: {errs}")
            else:
                print(format_summary_table(key, summ))
        if rep["set_errors"]:
            print("FAIL SET:", rep["set_errors"])
        sys.exit(0 if ok else 1)

    assert len(pos) >= 1, "usage: probe.py [--spec SPEC.json] (pilot | bank) [WORDING...] | --verify PATH | --selftest"
    run_real(pos[0], pos[1:], spec_path)


if __name__ == "__main__":
    main(sys.argv[1:])
