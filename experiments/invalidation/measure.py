#!/usr/bin/env python3
"""Instrumented paired-passage runner for Inkling 2 Mini (Pass 3 half-block 3A/3B message patching).

Runs on Mac via `model /work/src /work/out pair:base:post measure.py pilot` or
`model /work/src /work/out pair:base:post measure.py bank <wording>`, or offline with `--selftest`.

Exact Inkling 2 Mini message layout verified against lib/inkling/inkrun.py & lib/inkling/binkle.py:
  - Visits 0..5:   layers 0..5   (pre-loop -> emb, h5)
  - Visits 6..17:  layers 6..17  (Pass 1, msgs=None -> h11, h17)
  - Visits 18..29: layers 6..17  (Pass 2, msgs=m2 -> h23, h29)
  - Visits 30..35: layers 6..11  (Pass 3 half 3A, msgs=m3[:, 0:6, :, :])
  - Visits 36..41: layers 12..17 (Pass 3 half 3B, msgs=m3[:, 6:12, :, :])
  - Visits 42..47: layers 18..23 (coda, msgs=None -> final_h)
  - Channel index 0..3 in msgs[:, l, c, :]:
      0 = q   (controllers.attn -> qx)
      1 = k   (controllers.k    -> kx)
      2 = v   (controllers.v    -> vx)
      3 = mlp (controllers.mlp  -> mlp_in)
  - Bitmask 0..15: bit c == 1 substitutes stale counterfactual message for channel c; 0 = untouched; 15 = all stale.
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
import numpy as np

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pairs as pairs_mod  # noqa: E402

SCHEMA = "invalidation-measure/1"
D_INKLING = 2304


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def sha256_array(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    return sha256_bytes(a.tobytes())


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

        # Raw index r shifts to r + 1 after prepending EOT.
        # In raw ids, scored[k] is the answer token index; in EOT-prepended seq,
        # seq[scored[k]] is the immediately preceding prompt token (the prediction site!),
        # and seq[scored[k] + 1] is the answer token itself.
        f0, f1 = p["fact_pos"][0] + 1, p["fact_pos"][1] + 1
        p1, p2 = p["scored"][0], p["scored"][1]
        oa, fa = int(p["orig_ans"]), int(p["flip_ans"])

        assert o[0] == eot and f[0] == eot
        assert o[p2] == f[p2], "Q2 prediction site token must match between orig and flip"
        assert o[p2 + 1] == oa and f[p2 + 1] == fa and oa != fa
        assert o[p1 + 1] == f[p1 + 1] == int(p["q1_ans"])
        assert o[f0] == oa and f[f0] == fa and o[f1] == fa and f[f1] == oa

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

        # Hold layers 6..23 packed in RAM; stream layers 0..5 per batch (matches parts.py & run.py).
        packed = self.m.packed
        self.m.held = {}

        def keep(i):
            if i < 6:
                return packed(i)
            if i not in self.m.held:
                self.m.held[i] = packed(i)
            return self.m.held[i]

        self.m.packed = keep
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
        for j, i in enumerate(layers):
            v = v0 + j
            m_layer = None if msgs is None else msgs[:, i - 6]
            h, blocks = self.m.layer(i, h, blocks, m_layer, {}, None, v)
            mx.eval(h)
        return h, blocks

    def _messages(self, a, b):
        mx = self.mx
        bank = self.binkle.rms(mx.stack([a, b], axis=-2))
        wts = mx.softmax((bank @ self.m.msg_queries.reshape(-1, self.D).T) * (self.D ** -0.5), axis=-2)
        m = (mx.swapaxes(wts, -1, -2) @ bank).reshape(-1, 12, 4, self.D)
        mx.eval(m)
        return m

    def _coda(self, emb, h5, a, b):
        h, bl = self._run_layers(range(18, 24), 42, b, [emb, h5, a], None)
        return self.m.final(dict(blocks=bl, h=h))

    def prefix_through_pass3(self, seqs: list[list[int]]) -> dict:
        B, T = len(seqs), len(seqs[0])
        assert T < 1024 and B * T <= self.max_tokens
        self.m.B = B
        self.m.last = {}
        emb_in = self.m.embed(np.concatenate([np.asarray(q, dtype=np.int32) for q in seqs]))
        h5, bl = self._run_layers(range(6), 0, emb_in, [], None)
        (emb,) = bl

        h11, _ = self._run_layers(range(6, 12), 6, h5, [emb], None)
        h17, _ = self._run_layers(range(12, 18), 12, h11, [emb, h5], None)
        fin_p1 = self._coda(emb, h5, h11, h17)
        m2 = self._messages(h11, h17)

        h23, _ = self._run_layers(range(6, 12), 18, h5, [emb], m2)
        h29, _ = self._run_layers(range(12, 18), 24, h23, [emb, h5], m2)
        fin_p2 = self._coda(emb, h5, h23, h29)
        m3 = self._messages(h23, h29)

        h35_nat, _ = self._run_layers(range(6, 12), 30, h5, [emb], m3)
        h41_nat, _ = self._run_layers(range(12, 18), 36, h35_nat, [emb, h5], m3)
        fin_p3 = self._coda(emb, h5, h35_nat, h41_nat)

        return dict(
            B=B, T=T, emb=emb, h5=h5, h17=h17, h29=h29,
            m3=m3, h35_nat=h35_nat, fin_p1=fin_p1, fin_p2=fin_p2, fin_p3=fin_p3,
        )

    def swap_partners(self, m3, B: int, T: int):
        mx = self.mx
        partner = mx.array(np.array([r ^ 1 for r in range(B)], dtype=np.int32))
        return m3.reshape(B, T, 12, 4, self.D)[partner].reshape(B * T, 12, 4, self.D)

    def patch_messages(self, m3_own, m3_src, visit_start: int, visit_end: int, mask: int, B: int, T: int):
        mx = self.mx
        assert 30 <= visit_start <= visit_end <= 41
        l0, l1 = visit_start - 30, visit_end - 30 + 1
        own = m3_own.reshape(B, T, 12, 4, self.D)
        src = m3_src.reshape(B, T, 12, 4, self.D)
        ch = [src[:, :, l0:l1, c, :] if ((mask >> c) & 1) else own[:, :, l0:l1, c, :] for c in range(4)]
        patched_seg = mx.stack(ch, axis=3)
        pieces = []
        if l0 > 0:
            pieces.append(own[:, :, :l0, :, :])
        pieces.append(patched_seg)
        if l1 < 12:
            pieces.append(own[:, :, l1:, :, :])
        out = pieces[0] if len(pieces) == 1 else mx.concatenate(pieces, axis=2)
        out = out.reshape(B * T, 12, 4, self.D)
        mx.eval(out)
        return out

    def run_pass3_half(self, cache: dict, half: str, m3_patched):
        self.m.B = cache["B"]
        self.m.last = {}
        emb, h5, m3_own = cache["emb"], cache["h5"], cache["m3"]
        if half == "3A":
            h35, _ = self._run_layers(range(6, 12), 30, h5, [emb], m3_patched)
            h41, _ = self._run_layers(range(12, 18), 36, h35, [emb, h5], m3_own)
            return self._coda(emb, h5, h35, h41)
        if half == "3B":
            h35 = cache["h35_nat"]
            h41, _ = self._run_layers(range(12, 18), 36, h35, [emb, h5], m3_patched)
            return self._coda(emb, h5, h35, h41)
        raise ValueError(f"unknown half: {half!r}")

    def run_full_probe(self, seqs: list[list[int]], visit_start: int, visit_end: int, m3_patched):
        """From-scratch 0..47 forward applying m3_patched strictly on visit_start..visit_end."""
        B, T = len(seqs), len(seqs[0])
        self.m.B = B
        self.m.last = {}
        emb_in = self.m.embed(np.concatenate([np.asarray(q, dtype=np.int32) for q in seqs]))
        h5, bl = self._run_layers(range(6), 0, emb_in, [], None)
        (emb,) = bl

        def run_half_visit_gated(layers, v0, h, blocks, default_msgs):
            for j, i in enumerate(layers):
                v = v0 + j
                if visit_start <= v <= visit_end:
                    m_layer = m3_patched[:, i - 6]
                else:
                    m_layer = None if default_msgs is None else default_msgs[:, i - 6]
                h, blocks = self.m.layer(i, h, blocks, m_layer, {}, None, v)
                self.mx.eval(h)
            return h, blocks

        h11, _ = run_half_visit_gated(range(6, 12), 6, h5, [emb], None)
        h17, _ = run_half_visit_gated(range(12, 18), 12, h11, [emb, h5], None)
        fin_p1 = self._coda(emb, h5, h11, h17)
        m2 = self._messages(h11, h17)

        h23, _ = run_half_visit_gated(range(6, 12), 18, h5, [emb], m2)
        h29, _ = run_half_visit_gated(range(12, 18), 24, h23, [emb, h5], m2)
        fin_p2 = self._coda(emb, h5, h23, h29)
        m3 = self._messages(h23, h29)

        h35, _ = run_half_visit_gated(range(6, 12), 30, h5, [emb], m3)
        h41, _ = run_half_visit_gated(range(12, 18), 36, h35, [emb, h5], m3)
        fin_p3 = self._coda(emb, h5, h35, h41)
        return (
            fin_p1,
            fin_p2,
            fin_p3,
            np.array(h17, dtype=np.float32),
            np.array(h29, dtype=np.float32),
        )

    def to_numpy(self, arr) -> np.ndarray:
        return np.array(arr, dtype=np.float32)

    def score_q2(self, fin, q2_pos: np.ndarray, orig_ans: np.ndarray, flip_ans: np.ndarray, T: int):
        mx = self.mx
        B = len(q2_pos)
        at = np.array([r * T + int(q2_pos[r]) for r in range(B)], dtype=np.int32)
        lp = self.binkle.logp(self.m, fin[mx.array(at)])
        top1_mx = mx.argmax(lp, axis=-1)
        oa = mx.array(orig_ans.astype(np.int32))
        fa = mx.array(flip_ans.astype(np.int32))
        idx = mx.stack([oa, fa], axis=-1)
        pair_lp_mx = mx.take_along_axis(lp, idx, axis=-1)
        mx.eval(pair_lp_mx, top1_mx)
        return np.array(pair_lp_mx, dtype=np.float32), np.array(top1_mx, dtype=np.int32)

    def check_inkrun_parity(self, seq0: list[int]) -> float:
        mx = self.mx
        ref = self.inkrun.Inkling.__new__(self.inkrun.Inkling)
        ref.__dict__.update({k: z for k, z in self.m.__dict__.items() if k not in ("held", "packed", "last", "route")})
        ref.hot = None
        ref_h = ref.forward(seq0, logits="none")["final_h"]
        got_h = self.prefix_through_pass3([seq0])["fin_p3"]
        parity = float(mx.abs(ref_h - got_h).max() / (mx.abs(ref_h).max() + 1e-12))
        assert parity < 1e-3, f"runner parity failed vs archived inkrun.py: {parity:.3e}"
        self.prov["runner_parity"] = parity
        return parity

    def clear_cache(self):
        self.mx.clear_cache()

    def close(self):
        self.m.held.clear()
        self.m.__dict__.clear()
        gc.collect()
        self.mx.clear_cache()


# --------------------------------------------------------------------------- Synthetic toy looped backend (--selftest)
class ToyLoopedBackend:
    """Deterministic causal 3-pass looped model in pure NumPy (zero MLX/weights) for --selftest.

    Faithfully mirrors Inkling's 3-pass message architecture:
      - Pass 1/2 causally resolve the chain from prefix tokens <= t (never peeking at t + 1).
      - Cross-pass messages m3 have shape [B*T, 12, 4, D] over channels (q, k, v, mlp).
      - Half 3A relies linearly on (q, mlp, k, v) with strong q+mlp dominance.
      - Half 3B exhibits an OR-gate backup between k and v (single-channel damage small; joint k|v large).
      - At q2_pred_pos the model predicts the resolved chain answer; at q2_pred_pos + 1 it predicts '.'.
      - Optional `bug_mode` injects Astra's exact broken variants for check.py --selftest.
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
        self.V = max(word_tok.vocab.values()) + 2
        # Keep unembed compact: map token IDs -> slot index (<= 256)
        self.id_to_slot = {tid: idx for idx, tid in enumerate(sorted(word_tok.vocab.values()))}
        self.slot_to_id = np.array([tid for tid in sorted(word_tok.vocab.values())], dtype=np.int32)
        self.n_slots = len(self.slot_to_id)
        self.dot_id = word_tok.vocab["."]
        self.dot_slot = self.id_to_slot[self.dot_id]
        self.D = 16
        self.max_tokens = 4096
        self.bug_mode = bug_mode

        self.all_names = {nm for d in wordings_map.values() for nm in d["names"]}
        self.all_answers = {ans for d in wordings_map.values() for ans in d["answers"]}
        self.answer_ids = sorted(word_tok.vocab[a] for a in self.all_answers if a in word_tok.vocab)

        rng = np.random.default_rng(101 + seed_offset + (0 if ckpt_name == "base" else 7))
        # Orthogonal-ish unit embeddings for every token slot
        E = rng.normal(size=(self.n_slots, self.D)).astype(np.float32)
        E /= np.linalg.norm(E, axis=-1, keepdims=True) + 1e-8
        self.E = E
        self.base_gain = 6.0 if ckpt_name == "base" else 7.2
        self.prov = dict(
            name=ckpt_name,
            mode="selftest",
            weights_header_sha256=sha256_bytes(f"toy-{ckpt_name}-{seed_offset}".encode()),
            weights_bytes=int(E.nbytes),
            config_sha256=sha256_bytes(b"toy-config-v1"),
            tokenizer_sha256=sha256_bytes(json.dumps(word_tok.vocab, sort_keys=True).encode()),
            runner_sha256=sha256_bytes(b"toy-runner-v1"),
            lib_sha256=sha256_bytes(b"toy-lib-v1"),
            runner_parity=0.0,
        )

    def _causal_resolve(self, seq: list[int], t: int) -> tuple[int, bool]:
        """Causally inspect ONLY prefix seq[0..t] (never t+1) to predict token t+1.
        Returns (predicted_token_id, is_question_pred_site).
        """
        words = [self.inv_vocab.get(tok, "") for tok in seq[:t + 1]]
        # If the current token is already an answer immediately after a question prompt (after '?'), predict '.'
        if "?" in words:
            q_idx = len(words) - 1 - words[::-1].index("?")
            after_q = words[q_idx + 1:]
            if after_q and after_q[-1] in self.all_answers:
                return self.dot_id, False

        # Parse causal facts from sentences ending with '.' in prefix words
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

        # If we are at the tail of an open question (after '?'), resolve the queried entity in the question clause
        if "?" in words:
            q_idx = len(words) - 1 - words[::-1].index("?")
            # Find sentence preceding '?'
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
                    return self.wt.vocab[direct[node]], True
        return self.dot_id, False

    def _encode_sequence_targets(self, seqs: list[list[int]]):
        B, T = len(seqs), len(seqs[0])
        tgt_emb = np.zeros((B, T, self.D), dtype=np.float32)
        is_q = np.zeros((B, T), dtype=bool)
        for b, s in enumerate(seqs):
            for t in range(T):
                tok, qflag = self._causal_resolve(s, t)
                tgt_emb[b, t] = self.E[self.id_to_slot[tok]]
                is_q[b, t] = qflag
        return tgt_emb, is_q

    def _prefix_resistance(self, seqs: list[list[int]]) -> np.ndarray:
        """Causal deterministic per-(sequence, position) resistance in [0.15, 0.55]."""
        B, T = len(seqs), len(seqs[0])
        rho = np.zeros((B, T), dtype=np.float32)
        for b, s in enumerate(seqs):
            h = 2166136261
            for t, tok in enumerate(s):
                # Exclude answer-like tokens from changing rho symmetrically across (orig, flip)
                w = self.inv_vocab.get(tok, "")
                val = 0 if w in self.all_answers else int(tok)
                h = ((h ^ val) * 16777619) & 0xFFFFFFFF
                rho[b, t] = 0.15 + 0.40 * ((h % 1000) / 1000.0)
        return rho

    def _compute_pass3_state(self, h_base, rho, m3_3a, m3_3b, B: int, T: int):
        # m3_3a: [B*T, 12, 4, D] (layers 0..5); m3_3b: [B*T, 12, 4, D] (layers 6..11)
        m3a = m3_3a.reshape(B, T, 12, 4, self.D)[:, :, 0:6].mean(axis=2)   # [B, T, 4, D]
        m3b = m3_3b.reshape(B, T, 12, 4, self.D)[:, :, 6:12].mean(axis=2)  # [B, T, 4, D]

        # 3A: linear combination weighted heavily on q (0) and mlp (3)
        w3a = np.array([0.45, 0.12, 0.08, 0.35], dtype=np.float32)[None, None, :, None]
        s3a = (m3a * w3a).sum(axis=2)
        d3a = 1.0 - np.clip((s3a * h_base).sum(axis=-1, keepdims=True), -1.0, 1.0)  # 0 when untouched, ~1 when all stale

        # 3B: OR-gate backup between k (1) and v (2) + q (0) + mlp (3)
        # Single k or v staleness barely moves 3B (backup holds); joint k+v staleness triggers a large drop.
        q_b, k_b, v_b, mlp_b = m3b[:, :, 0], m3b[:, :, 1], m3b[:, :, 2], m3b[:, :, 3]
        dot_k = (k_b * h_base).sum(axis=-1, keepdims=True)
        dot_v = (v_b * h_base).sum(axis=-1, keepdims=True)
        both_kv_stale = ((dot_k < 0.5) & (dot_v < 0.5)).astype(np.float32)
        kv_single_leak = 0.05 * (0.5 * (k_b + v_b)) + 0.95 * h_base
        kv_signal = (1.0 - both_kv_stale) * kv_single_leak + both_kv_stale * (0.5 * (k_b + v_b))
        s3b = 0.22 * q_b + 0.60 * kv_signal + 0.18 * mlp_b
        d3b = 1.0 - np.clip((s3b * h_base).sum(axis=-1, keepdims=True), -1.0, 1.0)

        # Controller forget-gate behavior: untouched halves pass h_base through; perturbed half overwrites proportionally
        r = rho[:, :, None]
        g3a = np.clip(1.8 * d3a * (1.0 - r), 0.0, 1.0)
        g3b = np.clip(1.8 * d3b * (1.0 - r), 0.0, 1.0)
        h35 = (1.0 - g3a) * h_base + g3a * s3a
        fin = (1.0 - g3b) * h35 + g3b * s3b
        return fin.reshape(B * T, self.D)

    def prefix_through_pass3(self, seqs: list[list[int]]) -> dict:
        B, T = len(seqs), len(seqs[0])
        tgt_emb, is_q = self._encode_sequence_targets(seqs)
        rho = self._prefix_resistance(seqs)
        # Pass 1: weak signal (early exit)
        h17 = (0.25 * tgt_emb).astype(np.float32)
        # Pass 2: stronger resolved representation
        h29 = (0.75 * tgt_emb).astype(np.float32)
        # Build m3 [B*T, 12, 4, D] directly from resolved target embedding
        m3 = np.broadcast_to(tgt_emb[:, :, None, None, :], (B, T, 12, 4, self.D)).copy().reshape(B * T, 12, 4, self.D)
        fin_p1 = h17.reshape(B * T, self.D)
        fin_p2 = h29.reshape(B * T, self.D)
        fin_p3 = self._compute_pass3_state(tgt_emb, rho, m3, m3, B, T)
        return dict(
            B=B, T=T, tgt_emb=tgt_emb, is_q=is_q, rho=rho,
            h17=h17.reshape(B * T, self.D), h29=h29.reshape(B * T, self.D),
            m3=m3, h35_nat=m3, fin_p1=fin_p1, fin_p2=fin_p2, fin_p3=fin_p3,
        )

    def swap_partners(self, m3, B: int, T: int):
        partner = np.array([r ^ 1 for r in range(B)], dtype=np.int32)
        return m3.reshape(B, T, 12, 4, self.D)[partner].reshape(B * T, 12, 4, self.D)

    def patch_messages(self, m3_own, m3_src, visit_start: int, visit_end: int, mask: int, B: int, T: int):
        if self.bug_mode == "hidden_recompute":
            # Astra planted bug #2: ignores stale m3_src and recomputes fresh m3_own internally!
            return m3_own.copy()
        l0, l1 = visit_start - 30, visit_end - 30 + 1
        own = m3_own.reshape(B, T, 12, 4, self.D).copy()
        src = m3_src.reshape(B, T, 12, 4, self.D)
        for c in range(4):
            if (mask >> c) & 1:
                own[:, :, l0:l1, c, :] = src[:, :, l0:l1, c, :]
        if self.bug_mode == "parity_break":
            own += 0.05
        return own.reshape(B * T, 12, 4, self.D)

    def run_pass3_half(self, cache: dict, half: str, m3_patched):
        B, T, h_base, rho, m3_own = cache["B"], cache["T"], cache["tgt_emb"], cache["rho"], cache["m3"]
        if half == "3A":
            return self._compute_pass3_state(h_base, rho, m3_patched, m3_own, B, T)
        if half == "3B":
            return self._compute_pass3_state(h_base, rho, m3_own, m3_patched, B, T)
        raise ValueError(f"unknown half: {half!r}")

    def run_full_probe(self, seqs: list[list[int]], visit_start: int, visit_end: int, m3_patched):
        cache = self.prefix_through_pass3(seqs)
        B, T = cache["B"], cache["T"]
        half = "3A" if visit_start == 30 else "3B"
        fin_p1 = cache["fin_p1"].copy()
        fin_p2 = cache["fin_p2"].copy()
        h17 = cache["h17"].copy()
        h29 = cache["h29"].copy()
        if self.bug_mode == "layer_vs_visit":
            # Astra planted bug #1: edits physical layers in Pass 1 & Pass 2 as well as Pass 3!
            m_src = m3_patched.reshape(B, T, 12, 4, self.D)[:, :, 0, 0, :]
            h17 = (0.25 * m_src).reshape(B * T, self.D)
            h29 = (0.75 * m_src).reshape(B * T, self.D)
            fin_p1 = h17.copy()
            fin_p2 = h29.copy()
        fin_p3 = self.run_pass3_half(cache, half, m3_patched)
        return fin_p1, fin_p2, fin_p3, h17, h29

    def to_numpy(self, arr) -> np.ndarray:
        return np.asarray(arr, dtype=np.float32)

    def score_q2(self, fin, q2_pos: np.ndarray, orig_ans: np.ndarray, flip_ans: np.ndarray, T: int):
        B = len(q2_pos)
        offset = 1 if self.bug_mode == "wrong_pred_site_slice" else 0
        at = np.array([r * T + min(T - 1, int(q2_pos[r]) + offset) for r in range(B)], dtype=np.int32)
        y = fin[at]  # [B, D]
        logits = self.base_gain * (y @ self.E.T)  # [B, n_slots]
        logits = 30.0 * np.tanh(logits / 30.0)
        m = logits.max(axis=-1, keepdims=True)
        lp = logits - (m + np.log(np.exp(logits - m).sum(axis=-1, keepdims=True)))
        top1_slots = np.argmax(lp, axis=-1)
        top1 = self.slot_to_id[top1_slots].astype(np.int32)
        pair_lp = np.zeros((B, 2), dtype=np.float32)
        for r in range(B):
            pair_lp[r, 0] = lp[r, self.id_to_slot[int(orig_ans[r])]]
            pair_lp[r, 1] = lp[r, self.id_to_slot[int(flip_ans[r])]]
        return pair_lp, top1

    def check_inkrun_parity(self, seq0: list[int]) -> float:
        return 0.0

    def clear_cache(self):
        pass

    def close(self):
        pass


# --------------------------------------------------------------------------- core measurement engine
def measure_checkpoint(backend, pair_rows: list[dict], packed: dict[str, np.ndarray], spec: dict) -> dict[str, dict]:
    """Run untouched Pass 1/2/3, self_patch, all 16 masks, and full 0..47 probes for both 3A and 3B."""
    N = len(pair_rows)
    halves = spec["halves"]
    half_names = list(halves.keys())

    # Allocate outputs per half
    out: dict[str, dict] = {}
    for hname in half_names:
        out[hname] = dict(
            pass_lp=np.zeros((N, 2, 3, 2), dtype=np.float32),
            pass_top1=np.zeros((N, 2, 3), dtype=np.int32),
            self_patch_lp=np.zeros((N, 2, 2), dtype=np.float32),
            self_patch_top1=np.zeros((N, 2), dtype=np.int32),
            arm_lp=np.zeros((N, 2, 16, 2), dtype=np.float32),
            arm_top1=np.zeros((N, 2, 16), dtype=np.int32),
            arm_nll=np.zeros((N, 2, 16), dtype=np.float32),
            probe_p1_lp=np.zeros((2, 2), dtype=np.float32),
            probe_p2_lp=np.zeros((2, 2), dtype=np.float32),
            probe_p3_lp=np.zeros((2, 2), dtype=np.float32),
            probe_meta={},
        )

    # Verify parity with archived inkrun.py on pair 0 orig sequence
    L0 = int(packed["seq_lens"][0])
    backend.check_inkrun_parity(packed["orig_ids"][0, :L0].tolist())

    for batch_idxs, T in iter_pair_batches(pair_rows, backend.max_tokens):
        P = len(batch_idxs)
        B = 2 * P
        seqs = []
        q2_b = np.zeros(B, dtype=np.int32)
        oa_b = np.zeros(B, dtype=np.int32)
        fa_b = np.zeros(B, dtype=np.int32)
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

        cache = backend.prefix_through_pass3(seqs)
        m3_own = cache["m3"]
        m3_other = backend.swap_partners(m3_own, B, T)

        # Untouched Pass 1 / 2 / 3 Q2 predictions
        pass_lps = []
        pass_t1s = []
        for fin in (cache["fin_p1"], cache["fin_p2"], cache["fin_p3"]):
            plp, pt1 = backend.score_q2(fin, q2_b, oa_b, fa_b, T)
            pass_lps.append(plp)
            pass_t1s.append(pt1)

        for hname, hcfg in halves.items():
            v0, v1 = int(hcfg["start"]), int(hcfg["end"])
            rec = out[hname]
            for p_idx in range(3):
                for j, pi in enumerate(batch_idxs):
                    rec["pass_lp"][pi, 0, p_idx] = pass_lps[p_idx][2 * j]
                    rec["pass_lp"][pi, 1, p_idx] = pass_lps[p_idx][2 * j + 1]
                    rec["pass_top1"][pi, 0, p_idx] = pass_t1s[p_idx][2 * j]
                    rec["pass_top1"][pi, 1, p_idx] = pass_t1s[p_idx][2 * j + 1]

            # Self-patch parity check (mask 15 with own messages)
            m3_self = backend.patch_messages(m3_own, m3_own, v0, v1, 15, B, T)
            fin_self = backend.run_pass3_half(cache, hname, m3_self)
            slp, st1 = backend.score_q2(fin_self, q2_b, oa_b, fa_b, T)
            for j, pi in enumerate(batch_idxs):
                rec["self_patch_lp"][pi, 0] = slp[2 * j]
                rec["self_patch_lp"][pi, 1] = slp[2 * j + 1]
                rec["self_patch_top1"][pi, 0] = st1[2 * j]
                rec["self_patch_top1"][pi, 1] = st1[2 * j + 1]

            # All 16 bitmasks (bidirectional: dir 0 = orig<-flip, dir 1 = flip<-orig)
            for mask in range(16):
                m3_p = backend.patch_messages(m3_own, m3_other, v0, v1, mask, B, T)
                fin_m = backend.run_pass3_half(cache, hname, m3_p)
                mlp, mt1 = backend.score_q2(fin_m, q2_b, oa_b, fa_b, T)
                for j, pi in enumerate(batch_idxs):
                    rec["arm_lp"][pi, 0, mask] = mlp[2 * j]
                    rec["arm_lp"][pi, 1, mask] = mlp[2 * j + 1]
                    rec["arm_top1"][pi, 0, mask] = mt1[2 * j]
                    rec["arm_top1"][pi, 1, mask] = mt1[2 * j + 1]
                    # Native truth NLL: orig_ans for dir 0 (slot 0), flip_ans for dir 1 (slot 1)
                    rec["arm_nll"][pi, 0, mask] = -mlp[2 * j, 0]
                    rec["arm_nll"][pi, 1, mask] = -mlp[2 * j + 1, 1]

        backend.clear_cache()

    # From-scratch 0..47 verification probe on pair 0 (orig & flip) for mask == 15 in each half.
    L0 = int(packed["seq_lens"][0])
    probe_seqs = [packed["orig_ids"][0, :L0].tolist(), packed["flip_ids"][0, :L0].tolist()]
    probe_q2 = np.array([packed["q2_pred_pos"][0], packed["q2_pred_pos"][0]], dtype=np.int32)
    probe_oa = np.array([packed["orig_ans"][0], packed["orig_ans"][0]], dtype=np.int32)
    probe_fa = np.array([packed["flip_ans"][0], packed["flip_ans"][0]], dtype=np.int32)

    nat0 = backend.prefix_through_pass3(probe_seqs)
    h17_nat = backend.to_numpy(nat0["h17"])
    h29_nat = backend.to_numpy(nat0["h29"])
    m3_0_other = backend.swap_partners(nat0["m3"], 2, L0)

    for hname, hcfg in halves.items():
        v0, v1 = int(hcfg["start"]), int(hcfg["end"])
        m3_0_p = backend.patch_messages(nat0["m3"], m3_0_other, v0, v1, 15, 2, L0)
        fp1, fp2, fp3, h17_p, h29_p = backend.run_full_probe(probe_seqs, v0, v1, m3_0_p)
        p1_lp, _ = backend.score_q2(fp1, probe_q2, probe_oa, probe_fa, L0)
        p2_lp, _ = backend.score_q2(fp2, probe_q2, probe_oa, probe_fa, L0)
        p3_lp, _ = backend.score_q2(fp3, probe_q2, probe_oa, probe_fa, L0)
        rec = out[hname]
        rec["probe_p1_lp"] = p1_lp
        rec["probe_p2_lp"] = p2_lp
        rec["probe_p3_lp"] = p3_lp
        rec["probe_meta"] = dict(
            untouched_p1_state_sha256=sha256_array(h17_nat),
            untouched_p2_state_sha256=sha256_array(h29_nat),
            probe_p1_state_sha256=sha256_array(h17_p),
            probe_p2_state_sha256=sha256_array(h29_p),
            probe_p1_state_max_diff=float(np.max(np.abs(h17_p - h17_nat))),
            probe_p2_state_max_diff=float(np.max(np.abs(h29_p - h29_nat))),
        )

    backend.clear_cache()
    return out


def save_wording_shards(
    out_dir: Path,
    split_name: str,
    wording: str,
    packed: dict[str, np.ndarray],
    per_ckpt: dict[str, dict[str, dict]],
    ckpt_provs: dict[str, dict],
    spec: dict,
    elapsed_sec: float,
    meta_overrides: dict | None = None,
) -> list[Path]:
    """Write one compact compressed .npz shard per half (3A, 3B) and assert <= maxShardBytes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = int(spec["gates"]["maxShardBytes"])
    written: list[Path] = []
    ckpt_names = list(per_ckpt.keys())

    for hname, hcfg in spec["halves"].items():
        v0, v1 = int(hcfg["start"]), int(hcfg["end"])
        arrays: dict[str, np.ndarray] = dict(packed)
        probe_info = {}
        for cname in ckpt_names:
            rec = per_ckpt[cname][hname]
            for k in (
                "pass_lp", "pass_top1", "self_patch_lp", "self_patch_top1",
                "arm_lp", "arm_top1", "arm_nll",
                "probe_p1_lp", "probe_p2_lp", "probe_p3_lp",
            ):
                arr = rec[k]
                if arr.dtype.kind == "f":
                    assert np.isfinite(arr).all(), f"non-finite values in {cname}:{k}"
                arrays[f"{cname}:{k}"] = arr
            probe_info[cname] = rec["probe_meta"]

        meta = dict(
            schema=SCHEMA,
            spec_sha256=pairs_mod.spec_sha256(spec),
            spec=spec,
            split=split_name,
            wording=wording,
            half=hname,
            visit_start=v0,
            visit_end=v1,
            patched_visits=list(range(v0, v1 + 1)),
            count=int(packed["seq_lens"].shape[0]),
            channels=list(spec["channels"]),
            controller_kinds=dict(spec["controllerKinds"]),
            checkpoint_names=ckpt_names,
            checkpoints=ckpt_provs,
            probe=probe_info,
            script_sha256=sha256_file(Path(__file__).resolve()),
            pairs_sha256=sha256_file(Path(pairs_mod.__file__).resolve()),
            elapsed_sec=round(float(elapsed_sec), 3),
        )
        if meta_overrides:
            meta.update(meta_overrides)

        dest = out_dir / f"{split_name}_{wording}_{hname}.npz"
        tmp = out_dir / f".{split_name}_{wording}_{hname}.tmp.npz"
        np.savez_compressed(tmp, meta=np.array(json.dumps(meta, sort_keys=True)), **arrays)
        tmp.rename(dest)
        sz = dest.stat().st_size
        assert sz <= max_bytes, f"shard {dest.name} is {sz} bytes > maxShardBytes={max_bytes}"
        written.append(dest)
    return written


# --------------------------------------------------------------------------- selftest helper (reused by check.py)
def run_synthetic_shards(
    out_dir: Path,
    spec: dict,
    wordings: list[str] | None = None,
    count: int = 8,
    split_name: str = "pilot",
    bug_mode: str | None = None,
) -> list[Path]:
    t0 = time.perf_counter()
    passages = pairs_mod._import_passages()
    wt = pairs_mod.WordTokenizer.from_wordings(passages.WORDINGS)
    wordings = list(spec["wordings"]["dev"]) if wordings is None else list(wordings)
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

        per_ckpt = {}
        provs = {}
        for cname in ("base", "post"):
            be = ToyLoopedBackend(cname, wt, passages.WORDINGS, bug_mode=bug_mode)
            per_ckpt[cname] = measure_checkpoint(be, rows, packed, spec)
            provs[cname] = be.prov
            be.close()

        written.extend(
            save_wording_shards(
                out_dir, split_name, w, packed, per_ckpt, provs, spec, time.perf_counter() - t0
            )
        )
    return written


def selftest() -> dict:
    spec = pairs_mod.load_spec()
    tol = float(spec["gates"]["parityTol"])
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        shards = run_synthetic_shards(out_dir, spec, count=8, split_name="pilot")
        assert len(shards) == 4, f"expected 4 shards (2 wordings x 2 halves), got {len(shards)}"
        total_bytes = sum(p.stat().st_size for p in shards)
        assert total_bytes <= int(spec["gates"]["maxShardBytes"])
        summary = {}
        for p in shards:
            z = np.load(p, allow_pickle=False)
            meta = json.loads(str(z["meta"]))
            assert meta["schema"] == SCHEMA
            for cname in ("base", "post"):
                untouched = z[f"{cname}:pass_lp"][:, :, 2, :]
                sp = z[f"{cname}:self_patch_lp"]
                m0 = z[f"{cname}:arm_lp"][:, :, 0, :]
                m15 = z[f"{cname}:arm_lp"][:, :, 15, :]
                assert float(np.max(np.abs(sp - untouched))) <= tol
                assert float(np.max(np.abs(m0 - untouched))) <= tol
                assert float(np.max(np.abs(m15 - untouched))) > 0.1
                assert float(np.max(np.abs(z[f"{cname}:probe_p1_lp"] - z[f"{cname}:pass_lp"][0, :, 0, :]))) <= tol
                assert float(np.max(np.abs(z[f"{cname}:probe_p2_lp"] - z[f"{cname}:pass_lp"][0, :, 1, :]))) <= tol
                assert float(np.max(np.abs(z[f"{cname}:probe_p3_lp"] - m15[0]))) <= tol
            summary[p.name] = p.stat().st_size
        return dict(shards=summary, total_bytes=total_bytes)


# --------------------------------------------------------------------------- Mac GPU entrypoint
def run_real(mode: str, wording_args: list[str], spec_path: str | None = None):
    t0 = time.perf_counter()
    spec = pairs_mod.load_spec(spec_path)
    assert mode in ("pilot", "bank"), f"expected mode 'pilot' or 'bank', got {mode!r}"
    count = int(spec["splits"][mode])
    if wording_args:
        wordings = list(wording_args)
    elif mode == "pilot":
        wordings = list(spec["wordings"]["dev"])
    else:
        wordings = list(spec["wordings"]["dev"])

    weights_primary = os.environ["WEIGHTS"]
    weights_secondary = os.environ.get("OTHER", weights_primary)
    name_primary = os.environ.get("WEIGHTS_NAME", "base")
    name_secondary = os.environ.get("OTHER_NAME", "post")
    ckpt_list = [(name_primary, weights_primary)]
    if weights_secondary != weights_primary or name_secondary != name_primary:
        ckpt_list.append((name_secondary, weights_secondary))

    tok_path = Path(weights_primary) / "tokenizer.json"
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

    results_by_w: dict[str, dict[str, dict[str, dict]]] = {w: {} for w in wordings}
    provs: dict[str, dict] = {}
    for cname, wdir in ckpt_list:
        print(f"[measure] loading {cname} from {wdir} ({time.perf_counter() - t0:.1f}s)", flush=True)
        be = MlxInklingBackend(cname, wdir)
        for w in wordings:
            t_w = time.perf_counter()
            results_by_w[w][cname] = measure_checkpoint(be, pairs_by_w[w], packed_by_w[w], spec)
            print(f"[measure] {cname} {w} ({count} pairs) done in {time.perf_counter() - t_w:.1f}s", flush=True)
        provs[cname] = be.prov
        be.close()

    written = []
    for w in wordings:
        written.extend(
            save_wording_shards(
                out_dir, mode, w, packed_by_w[w], results_by_w[w], provs, spec, time.perf_counter() - t0
            )
        )

    total_bytes = sum(p.stat().st_size for p in written)
    max_bytes = int(spec["gates"]["maxShardBytes"])
    assert total_bytes <= max_bytes, f"total output {total_bytes} bytes exceeds maxShardBytes={max_bytes}"
    for p in written:
        print(f"[measure] saved {p.name} bytes={p.stat().st_size} sha256={sha256_file(p)}", flush=True)
    print(f"[measure] total_bytes={total_bytes} elapsed={time.perf_counter() - t0:.1f}s", flush=True)


def main(argv: list[str]):
    if "--selftest" in argv:
        info = selftest()
        print("measure selftest ok:", json.dumps(info))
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
    assert len(pos) >= 1, "usage: measure.py [--spec SPEC.json] (pilot | bank [WORDING...]) | --selftest"
    run_real(pos[0], pos[1:], spec_path)


if __name__ == "__main__":
    main(sys.argv[1:])
