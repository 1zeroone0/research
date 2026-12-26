#!/usr/bin/env python3
"""E1 Clean 2x2 Distinct-Value Revision Audit Runner for Inkling 2 Mini.

Supports:
  1. `e1_run.py base [--spec E1_SPEC.json]`
     Evaluates unmodified read-only `Inkling-2-Mini-Base` on:
       - 128 fresh `cities` 2x2 graphs (512 seqs)
       - 128 disjoint `months` 2x2 graphs (512 seqs)
       - 18 off-task prose sequences from `tasks.json` (12 external + 6 findings, Pass 1/2/3 NLL)
  2. `e1_run.py <mode> <seed_id> [--spec E1_SPEC.json]`
     where `<mode>` in `{attn_middle, ctrl_middle}` and `<seed_id>` in `{s0, s1, s2}`.
     Trains in-memory LoRA adapters on frozen Base at preserved `r1653` 32-step dose (16 disjoint
     `colors` pairs x 2 directions), folds BF16-rounded deltas in RAM (zero disk writes),
     runs the exact same 2x2 matched-donor revision audit + off-task prose NLL, writes
     versioned `invalidation-e1-audit/1` and `invalidation-e1-prose/1` shards + `train_log.json`
     (BEFORE verification so diagnostics survive failures), and self-verifies fail-closed.
  3. `e1_run.py --selftest`
     Pure-CPU end-to-end differentiable selftest covering Base + all 3 seeds x 2 modes,
     dispatch-level donor verification of ALL 6 patched tensors (`emb` + `h5` x `{target, distractor, joint}`),
     live contextual `h5` coupling, and live source mutants (`wrong_donor_h5`, `wrong_donor_joint_emb`,
     `aliased_distractor_native`, `aliased_joint_target`, `broken_self_patch_coda`, `broken_partner_carry`).

Exact-corner donor wiring (exact-corner donors prevent contextual `h5` cross-chain leak at patched slots;
own `h5` at unpatched positions and own `m3` remain native by design):
  Corners in each graph batch are ordered `[AB (0), AB' (1), A'B (2), A'B' (3)]`.
    - target     (xor 2, patch {f0} only):     AB<->A'B,  AB'<->A'B'
    - distractor (xor 1, patch {f1} only):     AB<->AB',  A'B<->A'B'
    - joint      (xor 3, patch {f0, f1} only): AB<->A'B', AB'<->A'B

Low-churn Metal design (staying well under the Mac collector's 1,800s per-job ceiling):
  - Caches FP32 `unembed` ONCE per checkpoint (eliminating ~48 GB of repeated BF16->FP32 casts across 27 batches).
  - Slices `emb` and `h5` ONLY at `[f0, f1]` on GPU before CPU donor verification (~25 MB vs 2.73 GB).
  - Pads tail chunks to `chunk=512` in both `score_e1_batch` and `score_prose_corpus`.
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

import e1_check  # noqa: E402
import e1_pairs  # noqa: E402
import pairs as pairs_mod  # noqa: E402
import probe_reread as reread_mod  # noqa: E402
import train_lora_probe as tlp  # noqa: E402
import train_lora_reread as tlr  # noqa: E402

TRAIN_E1_SCHEMA = "invalidation-e1-train/1"


def _locate_tasks_json() -> Path:
    for cand in (
        HERE / "tasks.json",
        Path("/work/src/tasks.json"),
        Path("/work/tasks.json"),
        HERE.parent / "skipped-visits" / "tasks.json",
    ):
        if cand.exists():
            return cand
    raise FileNotFoundError("tasks.json not found next to e1_run.py, in /work/src, or in ../skipped-visits")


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
    return dict(
        ids=ids,
        targets=targets,
        is_external=is_external,
        docs=docs,
        tasks_sha256=e1_check.sha256_file(tp),
    )


def iter_graph_batches(graphs: list[dict[str, Any]], max_tokens: int):
    by_len: dict[int, list[int]] = {}
    for g, gr in enumerate(graphs):
        by_len.setdefault(len(gr["corner_ids"][0]), []).append(g)
    for raw_len in sorted(by_len):
        T = raw_len + 1
        max_graphs = max(1, (max_tokens // T) // 4)
        idxs = by_len[raw_len]
        for a in range(0, len(idxs), max_graphs):
            yield idxs[a : a + max_graphs], T


# --------------------------------------------------------------------------- Low-churn MLX E1 Backend
class MlxE1Backend(reread_mod.MlxInklingBackend):
    """Low-churn Inkling E1 backend: caches FP32 unembed once per checkpoint, slices GPU tensors
    at [f0, f1] only for dispatch-level donor verification, and scores all 5 candidates + wording."""

    def __init__(self, ckpt_name: str, weights_dir: str):
        super().__init__(ckpt_name, weights_dir)
        # Hold ALL 24 packed expert layers (0..23) in RAM (~17.5 GB vs 13.6 GB for 6..23)
        # so multi-batch E1 evaluation never page-faults layers 0..5 back from disk.
        prev_packed = self.m.packed

        def keep_all(i: int):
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

    def close(self):
        self._u_proxy = None
        super().close()

    def make_xor_index(self, B: int, xor_mask: int):
        assert B % 4 == 0 and xor_mask in (1, 2, 3), f"bad B={B} or xor_mask={xor_mask}"
        return self.mx.array(np.array([r ^ xor_mask for r in range(B)], dtype=np.int32))

    def slice_fact_slots_np(self, x, f0_b: np.ndarray, f1_b: np.ndarray, T: int) -> np.ndarray:
        """Slice ONLY [B, 2, D] at (f0, f1) on GPU before copying to NumPy (~100x less traffic than full B*T)."""
        mx = self.mx
        B = len(f0_b)
        idx = np.empty((B, 2), dtype=np.int32)
        for r in range(B):
            idx[r, 0] = r * T + int(f0_b[r])
            idx[r, 1] = r * T + int(f1_b[r])
        sliced = x[mx.array(idx.reshape(-1))].reshape(B, 2, self.D)
        mx.eval(sliced)
        return np.array(sliced, dtype=np.float32)

    def max_abs_diff_masked(self, a, b, mask_bt: np.ndarray, B: int, T: int) -> float:
        """Compute exact max|a - b| over positions where mask_bt is True, entirely on GPU (returns 1 float)."""
        mx = self.mx
        m = mx.array(mask_bt)[..., None]
        diff = mx.where(m, mx.abs(a.reshape(B, T, self.D) - b.reshape(B, T, self.D)), 0.0)
        val = mx.max(diff)
        mx.eval(val)
        return float(val)

    def run_pass3_partner_full(self, emb_dst, h5_dst, m3_own, partner_idx, B: int, T: int):
        self.m.B = B
        self.m.last = {}
        m3_own_bt = m3_own.reshape(B, T, 12, 4, self.D)
        h35, _ = self._run_layers_per_layer_m3(
            range(6, 12), 30, h5_dst, [emb_dst], m3_own_bt, partner_idx, False, B * T
        )
        h41, _ = self._run_layers_per_layer_m3(
            range(12, 18), 36, h35, [emb_dst, h5_dst], m3_own_bt, partner_idx, False, B * T
        )
        fin, fw = self._coda_with_fw(emb_dst, h5_dst, h35, h41)
        del h35, h41
        return fin, fw

    def extract_pos_hidden(self, fin, pos_b: np.ndarray, T: int):
        mx = self.mx
        B = len(pos_b)
        at = mx.array(np.array([r * T + int(pos_b[r]) for r in range(B)], dtype=np.int32))
        y = fin[at]
        mx.eval(y)
        return y

    def score_e1_batch(
        self,
        q2_hiddens: list,
        cand_tokens_b: np.ndarray,
        wording_ans_tokens: np.ndarray,
        q1_hidden,
        q1_tok_b: np.ndarray,
        chunk: int = 512,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        mx = self.mx
        K = len(q2_hiddens)
        assert K >= 1
        B = int(q2_hiddens[0].shape[0])
        M = len(wording_ans_tokens)
        assert cand_tokens_b.shape == (B, 5) and len(q1_tok_b) == B

        y_all = mx.concatenate(list(q2_hiddens) + [q1_hidden], axis=0)
        mx.eval(y_all)
        n_q2 = K * B
        n_total = (K + 1) * B

        cands_all = np.tile(np.asarray(cand_tokens_b, dtype=np.int32), (K, 1))
        wording_mx = mx.array(np.asarray(wording_ans_tokens, dtype=np.int32))
        u_proxy = self._get_unembed_proxy()

        cand_lp_chunks: list[np.ndarray] = []
        wording_lp_chunks: list[np.ndarray] = []
        top1_chunks: list[np.ndarray] = []
        top1_lp_chunks: list[np.ndarray] = []
        q1_top1_chunks: list[np.ndarray] = []
        q1_lp_chunks: list[np.ndarray] = []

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

            q2_end = min(b, n_q2)
            if a < q2_end:
                lq2 = lp[: q2_end - a]
                c_idx = mx.array(cands_all[a:q2_end])
                c_lp_mx = mx.take_along_axis(lq2, c_idx, axis=-1)
                w_lp_mx = lq2[:, wording_mx]
                mx.eval(c_lp_mx, w_lp_mx, t1_mx[: q2_end - a], t1_lp_mx[: q2_end - a])
                cand_lp_chunks.append(np.array(c_lp_mx, dtype=np.float32))
                wording_lp_chunks.append(np.array(w_lp_mx, dtype=np.float32))
                top1_chunks.append(np.array(t1_mx[: q2_end - a], dtype=np.int32))
                top1_lp_chunks.append(np.array(t1_lp_mx[: q2_end - a], dtype=np.float32))
                del c_lp_mx, w_lp_mx

            if b > n_q2:
                q1_s = max(0, n_q2 - a)
                q1_off_a = max(0, a - n_q2)
                q1_off_b = b - n_q2
                lq1 = lp[q1_s:]
                qt_mx = mx.array(np.asarray(q1_tok_b[q1_off_a:q1_off_b], dtype=np.int32))
                qlp_mx = mx.take_along_axis(lq1, qt_mx[:, None], axis=-1)[:, 0]
                qt1_mx = t1_mx[q1_s:]
                mx.eval(qlp_mx, qt1_mx)
                q1_top1_chunks.append(np.array(qt1_mx, dtype=np.int32))
                q1_lp_chunks.append(np.array(qlp_mx, dtype=np.float32))
                del qlp_mx

            del lp, t1_mx, t1_lp_mx

        del y_all
        cand_lp = np.concatenate(cand_lp_chunks, axis=0).reshape(K, B, 5)
        wording_lp = np.concatenate(wording_lp_chunks, axis=0).reshape(K, B, M)
        top1 = np.concatenate(top1_chunks, axis=0).reshape(K, B)
        top1_lp = np.concatenate(top1_lp_chunks, axis=0).reshape(K, B)
        q1_top1 = np.concatenate(q1_top1_chunks, axis=0).reshape(B)
        q1_lp = np.concatenate(q1_lp_chunks, axis=0).reshape(B)
        return cand_lp, wording_lp, top1, top1_lp, q1_top1, q1_lp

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
            nll_parts: list[np.ndarray] = []
            acc_parts: list[np.ndarray] = []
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
        return dict(
            prose_pass_nll=pass_nll,
            prose_p3_tok_nll=p3_tok_nll,
            prose_pass_top1_acc=pass_acc,
        )


# --------------------------------------------------------------------------- Core E1 2x2 Measurement Engine
def measure_e1_checkpoint(
    backend,
    graphs: list[dict[str, Any]],
    packed: dict[str, np.ndarray],
    e1_spec: dict,
    *,
    bug_mode: str | None = None,
) -> dict[str, np.ndarray]:
    """Run Pass 1/2/3 clean corners, 8 exact-corner 2x2 edit arms, partner full-Pass-3 carry,
    and dispatch-level exact-corner verification of ALL 6 patched tensors (`emb` + `h5` x 3 edit types)."""
    N = len(graphs)
    K = len(e1_check.ARM_NAMES)
    wording_ans_tokens = packed["wording_ans_tokens"]
    M = int(wording_ans_tokens.shape[0])
    tol = float(e1_spec["gates"]["parityTol"])

    pass_cand_lp = np.zeros((N, 4, 3, 5), dtype=np.float32)
    pass_wording_lp = np.zeros((N, 4, 3, M), dtype=np.float32)
    pass_top1 = np.zeros((N, 4, 3), dtype=np.int32)
    pass_top1_lp = np.zeros((N, 4, 3), dtype=np.float32)
    pass_fw = np.zeros((N, 4, 3, e1_check.N_FW_STATES), dtype=np.float32)
    q1_nat_top1 = np.zeros((N, 4), dtype=np.int32)
    q1_nat_lp = np.zeros((N, 4), dtype=np.float32)

    arm_cand_lp = np.zeros((N, 4, K, 5), dtype=np.float32)
    arm_wording_lp = np.zeros((N, 4, K, M), dtype=np.float32)
    arm_top1 = np.zeros((N, 4, K), dtype=np.int32)
    arm_top1_lp = np.zeros((N, 4, K), dtype=np.float32)
    arm_fw = np.zeros((N, 4, K, e1_check.N_FW_STATES), dtype=np.float32)

    pc_cand_lp = np.zeros((N, 4, 5), dtype=np.float32)
    pc_wording_lp = np.zeros((N, 4, M), dtype=np.float32)
    pc_top1 = np.zeros((N, 4), dtype=np.int32)
    pc_top1_lp = np.zeros((N, 4), dtype=np.float32)
    pc_fw = np.zeros((N, 4, e1_check.N_FW_STATES), dtype=np.float32)

    h5_causal_err = np.zeros(N, dtype=np.float32)
    h5_wrong_donor_gap = np.zeros(N, dtype=np.float32)
    donor_errs = {dk: np.zeros(N, dtype=np.float32) for dk in e1_check.DONOR_ERR_KEYS}

    L0 = int(packed["seq_lens"][0])
    backend.check_inkrun_parity(packed["corner_ids"][0, 0, :L0].tolist())

    for batch_idxs, T in iter_graph_batches(graphs, backend.max_tokens):
        G = len(batch_idxs)
        B = 4 * G
        seqs: list[list[int]] = []
        q1_b = np.zeros(B, dtype=np.int32)
        q2_b = np.zeros(B, dtype=np.int32)
        f0_b = np.zeros(B, dtype=np.int32)
        f1_b = np.zeros(B, dtype=np.int32)
        q1_tok_b = np.zeros(B, dtype=np.int32)
        cands_b = np.zeros((B, 5), dtype=np.int32)
        f0_mask = np.zeros((B, T), dtype=np.bool_)
        f1_mask = np.zeros((B, T), dtype=np.bool_)

        for j, gi in enumerate(batch_idxs):
            L = int(packed["seq_lens"][gi])
            assert L == T
            f0, f1 = int(packed["fact_pos"][gi, 0]), int(packed["fact_pos"][gi, 1])
            p1, p2 = int(packed["q1_pred_pos"][gi]), int(packed["q2_pred_pos"][gi])
            cands = packed["cand_tokens"][gi]
            for c in range(4):
                r = 4 * j + c
                seqs.append(packed["corner_ids"][gi, c, :L].tolist())
                q1_b[r] = p1
                q2_b[r] = p2
                f0_b[r] = f0
                f1_b[r] = f1
                q1_tok_b[r] = int(cands[4])
                cands_b[r] = cands
                f0_mask[r, f0] = True
                f1_mask[r, f1] = True

        both_mask = f0_mask | f1_mask
        zeros_mask = np.zeros((B, T), dtype=np.bool_)
        assert not (f0_mask & f1_mask).any()
        assert int(f0_mask.sum()) == B and int(f1_mask.sum()) == B

        cache = backend.prefix_through_pass3(seqs)
        q2_hiddens: list = []
        q2_fws: list[np.ndarray] = []

        def push_res(fin, fw) -> int:
            slot = len(q2_hiddens)
            y, w = backend.extract_q2_hidden_and_fw(fin, fw, q2_b, T)
            assert w.shape == (B, e1_check.N_FW_STATES)
            q2_hiddens.append(y)
            q2_fws.append(w)
            return slot

        fin_p3_full = cache.pop("fin_p3")
        fw_p3_full = cache.pop("fw_p3")
        q1_hidden = backend.extract_pos_hidden(fin_p3_full, q1_b, T)
        p1_slot = push_res(cache.pop("fin_p1"), cache.pop("fw_p1"))
        p2_slot = push_res(cache.pop("fin_p2"), cache.pop("fw_p2"))
        p3_slot = push_res(fin_p3_full, fw_p3_full)
        del fin_p3_full, fw_p3_full

        emb, h5, m3_own = cache["emb"], cache["h5"], cache["m3"]
        h35_nat, h41_nat = cache["h35_nat"], cache["h41_nat"]
        # Free unused h6_nat immediately to minimize Metal footprint
        cache.pop("h6_nat", None)

        # Slice ONLY [B, 2, D] at (f0, f1) on GPU for clean causal & donor checks (~100x less traffic!)
        emb_slots_nat = backend.slice_fact_slots_np(emb, f0_b, f1_b, T)  # [B, 2, D]
        h5_slots_nat = backend.slice_fact_slots_np(h5, f0_b, f1_b, T)    # [B, 2, D]

        for j, gi in enumerate(batch_idxs):
            f0, f1 = int(packed["fact_pos"][gi, 0]), int(packed["fact_pos"][gi, 1])
            g_h5 = h5_slots_nat[4 * j : 4 * j + 4]  # [4, 2, D] (slot 0 = f0, slot 1 = f1)
            if f0 < f1:
                c_err = max(
                    float(np.max(np.abs(g_h5[0, 0] - g_h5[1, 0]))),
                    float(np.max(np.abs(g_h5[2, 0] - g_h5[3, 0]))),
                )
                w_gap = max(
                    float(np.max(np.abs(g_h5[1, 1] - g_h5[3, 1]))),
                    float(np.max(np.abs(g_h5[0, 1] - g_h5[2, 1]))),
                )
            else:
                c_err = max(
                    float(np.max(np.abs(g_h5[0, 1] - g_h5[2, 1]))),
                    float(np.max(np.abs(g_h5[1, 1] - g_h5[3, 1]))),
                )
                w_gap = max(
                    float(np.max(np.abs(g_h5[2, 0] - g_h5[3, 0]))),
                    float(np.max(np.abs(g_h5[0, 0] - g_h5[1, 0]))),
                )
            h5_causal_err[gi] = c_err
            h5_wrong_donor_gap[gi] = w_gap

        idx_tgt = backend.make_xor_index(B, 2)  # AB<->A'B, AB'<->A'B'
        idx_dis = backend.make_xor_index(B, 1)  # AB<->AB', A'B<->A'B'
        idx_jnt = backend.make_xor_index(B, 3)  # AB<->A'B', AB'<->A'B

        # Build blended tensors and immediately drop *_full intermediates (except jnt_full for partner_carry)
        emb_tgt_full = backend.swap_state_partners(emb, idx_tgt, B, T)
        h5_tgt_full = backend.swap_state_partners(h5, idx_tgt, B, T)
        emb_tgt = backend.blend_state(emb, emb_tgt_full, f0_mask, B, T)
        h5_tgt = backend.blend_state(h5, h5_tgt_full, f0_mask, B, T)
        del emb_tgt_full, h5_tgt_full

        emb_dis_full = backend.swap_state_partners(emb, idx_dis, B, T)
        h5_dis_full = backend.swap_state_partners(h5, idx_dis, B, T)
        emb_dis = backend.blend_state(emb, emb_dis_full, f1_mask, B, T)
        h5_dis = backend.blend_state(h5, h5_dis_full, f1_mask, B, T)
        del emb_dis_full, h5_dis_full

        emb_jnt_full = backend.swap_state_partners(emb, idx_jnt, B, T)
        h5_jnt_full = backend.swap_state_partners(h5, idx_jnt, B, T)
        emb_jnt = backend.blend_state(emb, emb_jnt_full, both_mask, B, T)
        h5_jnt = backend.blend_state(h5, h5_jnt_full, both_mask, B, T)

        arm_slots: dict[str, int] = {}

        def record(name: str, fin, fw):
            assert name in e1_check.ARM_INDEX and name not in arm_slots
            arm_slots[name] = push_res(fin, fw)

        def verify_and_dispatch_edit(
            edit_kind: str,
            emb_in,
            h5_in,
            xor_mask: int,
            patched_slots: tuple[int, ...],
            edit_mask: np.ndarray,
        ) -> None:
            """Verify BOTH emb_in and h5_in AT THE EXACT CALL SITE before dispatching BOTH all-stage & Coda!"""
            # Check unpatched positions stay strictly equal to native emb & h5 on GPU (0 CPU copy!)
            unpatched_mask = ~edit_mask
            un_emb_err = backend.max_abs_diff_masked(emb_in, emb, unpatched_mask, B, T)
            un_h5_err = backend.max_abs_diff_masked(h5_in, h5, unpatched_mask, B, T)
            assert un_emb_err <= tol and un_h5_err <= tol, (
                f"{edit_kind}: unpatched slot drift emb={un_emb_err:.3e}, h5={un_h5_err:.3e}"
            )
            # Check patched slot(s) against exact destination corner `c ^ xor_mask`!
            e_sl = backend.slice_fact_slots_np(emb_in, f0_b, f1_b, T)  # [B, 2, D]
            h_sl = backend.slice_fact_slots_np(h5_in, f0_b, f1_b, T)   # [B, 2, D]
            ek = f"emb_{edit_kind}_donor_err"
            hk = f"h5_{edit_kind}_donor_err"
            for j, gi in enumerate(batch_idxs):
                e_err = 0.0
                h_err = 0.0
                for c in range(4):
                    r_src = 4 * j + c
                    r_dst = 4 * j + (c ^ xor_mask)
                    for sl in patched_slots:
                        e_err = max(e_err, float(np.max(np.abs(e_sl[r_src, sl] - emb_slots_nat[r_dst, sl]))))
                        h_err = max(h_err, float(np.max(np.abs(h_sl[r_src, sl] - h5_slots_nat[r_dst, sl]))))
                donor_errs[ek][gi] = e_err
                donor_errs[hk][gi] = h_err

            fin_all, fw_all = backend.run_pass3_full(emb_in, h5_in, m3_own, B, T)
            record(f"{edit_kind}_all_stage", fin_all, fw_all)
            del fin_all, fw_all

            fin_cd, fw_cd = backend.run_coda(emb_in, h5_in, h35_nat, h41_nat, B, T)
            record(f"{edit_kind}_coda", fin_cd, fw_cd)
            del fin_cd, fw_cd

        # ---- Self-patch conservation arms (all-stage + Coda)
        emb_self = backend.blend_state(emb, emb_jnt_full, zeros_mask, B, T)
        h5_self = backend.blend_state(h5, h5_jnt_full, zeros_mask, B, T)
        fin, fw = backend.run_pass3_full(emb_self, h5_self, m3_own, B, T, partner_idx=idx_jnt, self_patch_m3=True)
        record("self_patch_all_stage", fin, fw)
        del emb_self, h5_self, fin, fw

        coda_self_emb = emb_tgt if bug_mode == "broken_self_patch_coda" else emb
        fin, fw = backend.run_coda(coda_self_emb, h5, h35_nat, h41_nat, B, T)
        record("self_patch_coda", fin, fw)
        del fin, fw

        # ---- Dispatch all 3 edit arms through dispatch-level verified helper!
        # Optional live mutants injected AT THE DISPATCH SITE (fixing Astra P1 #4 & Opus P0 #2!):
        tgt_h5_arg = backend.blend_state(h5, h5_jnt_full, f0_mask, B, T) if bug_mode == "wrong_donor_h5" else h5_tgt
        verify_and_dispatch_edit("target", emb_tgt, tgt_h5_arg, 2, (0,), f0_mask)
        if bug_mode == "wrong_donor_h5":
            del tgt_h5_arg

        if bug_mode == "aliased_distractor_native":
            # Bypass donor check? Even if someone dispatched native directly without updating mask:
            fin_d, fw_d = backend.run_pass3_full(emb, h5, m3_own, B, T)
            record("distractor_all_stage", fin_d, fw_d)
            fin_dc, fw_dc = backend.run_coda(emb, h5, h35_nat, h41_nat, B, T)
            record("distractor_coda", fin_dc, fw_dc)
            del fin_d, fw_d, fin_dc, fw_dc
        else:
            verify_and_dispatch_edit("distractor", emb_dis, h5_dis, 1, (1,), f1_mask)

        if bug_mode == "aliased_joint_target":
            fin_j, fw_j = backend.run_pass3_full(emb_tgt, h5_tgt, m3_own, B, T)
            record("joint_all_stage", fin_j, fw_j)
            fin_jc, fw_jc = backend.run_coda(emb_tgt, h5_tgt, h35_nat, h41_nat, B, T)
            record("joint_coda", fin_jc, fw_jc)
            del fin_j, fw_j, fin_jc, fw_jc
        else:
            jnt_emb_arg = emb_tgt if bug_mode == "wrong_donor_joint_emb" else emb_jnt
            verify_and_dispatch_edit("joint", jnt_emb_arg, h5_jnt, 3, (0, 1), both_mask)

        assert len(arm_slots) == K

        # ---- Conservation Law 3: partner full Pass 3 on corner c^3 MUST equal nat_p3[c^3]
        pc_emb = emb if bug_mode == "broken_partner_carry" else emb_jnt_full
        fin_pc, fw_pc = backend.run_pass3_partner_full(pc_emb, h5_jnt_full, m3_own, idx_jnt, B, T)
        pc_slot = push_res(fin_pc, fw_pc)
        del fin_pc, fw_pc

        # Free ALL full-sequence states before ONE batched unembed scoring pass!
        del cache, emb, h5, m3_own, h35_nat, h41_nat
        del emb_jnt_full, h5_jnt_full, emb_tgt, h5_tgt, emb_dis, h5_dis, emb_jnt, h5_jnt
        del idx_tgt, idx_dis, idx_jnt, emb_slots_nat, h5_slots_nat

        all_cand_lp, all_wording_lp, all_top1, all_top1_lp, b_q1_t1, b_q1_lp = backend.score_e1_batch(
            q2_hiddens, cands_b, wording_ans_tokens, q1_hidden, q1_tok_b
        )
        del q2_hiddens, q1_hidden

        for j, gi in enumerate(batch_idxs):
            for c in range(4):
                r = 4 * j + c
                q1_nat_top1[gi, c] = b_q1_t1[r]
                q1_nat_lp[gi, c] = b_q1_lp[r]
                for p_idx, slot in enumerate((p1_slot, p2_slot, p3_slot)):
                    pass_cand_lp[gi, c, p_idx] = all_cand_lp[slot, r]
                    pass_wording_lp[gi, c, p_idx] = all_wording_lp[slot, r]
                    pass_top1[gi, c, p_idx] = all_top1[slot, r]
                    pass_top1_lp[gi, c, p_idx] = all_top1_lp[slot, r]
                    pass_fw[gi, c, p_idx] = q2_fws[slot][r]
                for aname, slot in arm_slots.items():
                    k = e1_check.ARM_INDEX[aname]
                    arm_cand_lp[gi, c, k] = all_cand_lp[slot, r]
                    arm_wording_lp[gi, c, k] = all_wording_lp[slot, r]
                    arm_top1[gi, c, k] = all_top1[slot, r]
                    arm_top1_lp[gi, c, k] = all_top1_lp[slot, r]
                    arm_fw[gi, c, k] = q2_fws[slot][r]
                pc_cand_lp[gi, c] = all_cand_lp[pc_slot, r]
                pc_wording_lp[gi, c] = all_wording_lp[pc_slot, r]
                pc_top1[gi, c] = all_top1[pc_slot, r]
                pc_top1_lp[gi, c] = all_top1_lp[pc_slot, r]
                pc_fw[gi, c] = q2_fws[pc_slot][r]

        del q2_fws, all_cand_lp, all_wording_lp, all_top1, all_top1_lp, b_q1_t1, b_q1_lp
        backend.clear_cache()

    return dict(
        pass_cand_lp=pass_cand_lp,
        pass_wording_lp=pass_wording_lp,
        pass_top1=pass_top1,
        pass_top1_lp=pass_top1_lp,
        pass_fw=pass_fw,
        q1_nat_top1=q1_nat_top1,
        q1_nat_lp=q1_nat_lp,
        arm_cand_lp=arm_cand_lp,
        arm_wording_lp=arm_wording_lp,
        arm_top1=arm_top1,
        arm_top1_lp=arm_top1_lp,
        arm_fw=arm_fw,
        partner_carry_cand_lp=pc_cand_lp,
        partner_carry_wording_lp=pc_wording_lp,
        partner_carry_top1=pc_top1,
        partner_carry_top1_lp=pc_top1_lp,
        partner_carry_fw=pc_fw,
        h5_causal_err=h5_causal_err,
        h5_wrong_donor_gap=h5_wrong_donor_gap,
        **donor_errs,
    )


def save_e1_shard(
    out_dir: Path,
    wording: str,
    model_tag: str,
    packed: dict[str, np.ndarray],
    res: dict[str, np.ndarray],
    model_prov: dict[str, Any],
    e1_spec: dict,
    elapsed_sec: float,
    meta_overrides: dict[str, Any] | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = int(e1_spec["gates"]["maxShardBytes"])

    arrays: dict[str, np.ndarray] = dict(packed)
    for k in e1_check.REQUIRED_MODEL_ARRAYS:
        arr = res[k]
        if arr.dtype.kind == "f":
            assert np.isfinite(arr).all(), f"non-finite values in {model_tag}:{k}"
        arrays[f"{model_tag}:{k}"] = arr

    meta = dict(
        schema=e1_check.E1_SCHEMA,
        e1_spec_sha256=e1_pairs.e1_spec_sha256(e1_spec),
        wording=wording,
        count=int(packed["seq_lens"].shape[0]),
        arm_names=list(e1_check.ARM_NAMES),
        fw_state_names=list(e1_check.FW_STATE_NAMES),
        corners=list(e1_pairs.CORNER_NAMES),
        candidate_roles=list(e1_pairs.CANDIDATE_ROLES),
        model_tags=[model_tag],
        models={model_tag: model_prov},
        script_sha256=e1_check.sha256_file(Path(__file__).resolve()),
        pairs_sha256=e1_check.sha256_file(Path(e1_pairs.__file__).resolve()),
        elapsed_sec=round(float(elapsed_sec), 3),
    )
    if meta_overrides:
        meta.update(meta_overrides)

    fname = f"e1_{wording}_{model_tag}.npz"
    dest = out_dir / fname
    tmp = out_dir / f".{fname}.tmp.npz"
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta, sort_keys=True)), **arrays)
    tmp.rename(dest)
    sz = dest.stat().st_size
    assert sz <= max_bytes, f"shard {dest.name} is {sz} bytes > maxShardBytes={max_bytes}"
    return dest


def save_prose_shard(
    out_dir: Path,
    model_tag: str,
    prose: dict[str, Any],
    prose_res: dict[str, np.ndarray],
    model_prov: dict[str, Any],
    e1_spec: dict,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(
        schema=e1_check.PROSE_SCHEMA,
        e1_spec_sha256=e1_pairs.e1_spec_sha256(e1_spec),
        tasks_sha256=prose["tasks_sha256"],
        model_tags=[model_tag],
        models={model_tag: model_prov},
        docs=list(prose["docs"]),
        script_sha256=e1_check.sha256_file(Path(__file__).resolve()),
    )
    fname = f"e1_prose_{model_tag}.npz"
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


# --------------------------------------------------------------------------- Mac GPU Entrypoints
def _evaluate_backend_e1(
    be: MlxE1Backend,
    model_tag: str,
    out_dir: Path,
    e1_spec: dict,
    eval_graphs_by_w: dict[str, list[dict[str, Any]]],
    eval_packed_by_w: dict[str, dict[str, np.ndarray]],
    prose: dict[str, Any],
    meta_overrides: dict[str, Any] | None = None,
) -> tuple[list[Path], dict[str, Any], float]:
    t0 = time.perf_counter()
    written: list[Path] = []
    shard_meta: dict[str, Any] = {}
    for w in e1_spec["evalWordings"]:
        tw = time.perf_counter()
        res = measure_e1_checkpoint(be, eval_graphs_by_w[w], eval_packed_by_w[w], e1_spec)
        dt_w = time.perf_counter() - tw
        dest = save_e1_shard(
            out_dir, w, model_tag, eval_packed_by_w[w], res, dict(be.prov), e1_spec, dt_w, meta_overrides=meta_overrides
        )
        written.append(dest)
        shard_meta[w] = dict(file=dest.name, bytes=dest.stat().st_size, sha256=e1_check.sha256_file(dest), sec=round(dt_w, 2))
        print(
            f"[e1 eval] {model_tag} {w} ({len(eval_graphs_by_w[w])} graphs x 4 corners) done in {dt_w:.1f}s "
            f"({dest.stat().st_size} B)",
            flush=True,
        )

    tp = time.perf_counter()
    prose_res = be.score_prose_corpus(prose)
    dt_p = time.perf_counter() - tp
    p_dest = save_prose_shard(out_dir, model_tag, prose, prose_res, dict(be.prov), e1_spec)
    written.append(p_dest)
    ext = prose["is_external"]
    p3_all = float(prose_res["prose_pass_nll"][:, 2].mean())
    p3_ext = float(prose_res["prose_pass_nll"][ext, 2].mean())
    shard_meta["prose"] = dict(
        file=p_dest.name, bytes=p_dest.stat().st_size, sha256=e1_check.sha256_file(p_dest),
        sec=round(dt_p, 2), p3_nll_all=round(p3_all, 5), p3_nll_ext=round(p3_ext, 5),
    )
    print(
        f"[e1 prose] {model_tag} ({len(prose['docs'])} docs) p3_nll_all={p3_all:.4f} p3_nll_ext={p3_ext:.4f} "
        f"in {dt_p:.1f}s",
        flush=True,
    )
    return written, shard_meta, time.perf_counter() - t0


def run_real_base(spec_path: str | None = None) -> None:
    t_total = time.perf_counter()
    e1_spec = e1_pairs.load_e1_spec(spec_path)
    wordings_map = e1_pairs.load_all_wordings(e1_spec)
    weights_dir = Path(os.environ["WEIGHTS"]).resolve()
    out_dir = Path(os.environ["OUT"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    tok_path = weights_dir / "tokenizer.json"
    enc = pairs_mod.make_encoder(tok_path)
    e1_pairs.verify_lexicon_disjointness(enc, e1_spec, wordings_map)

    eot = int(e1_spec["eotTokenId"])
    max_seq = int(e1_spec["gates"]["maxSeqLen"])
    eval_n = int(e1_spec["evalCount"])
    eval_graphs_by_w: dict[str, list[dict[str, Any]]] = {}
    eval_packed_by_w: dict[str, dict[str, np.ndarray]] = {}
    for w in e1_spec["evalWordings"]:
        grs = e1_pairs.generate_e1_graphs(enc, w, eval_n, e1_spec, wordings_map=wordings_map)
        ans_toks = e1_pairs.wording_answer_tokens(enc, w, wordings_map)
        eval_graphs_by_w[w] = grs
        eval_packed_by_w[w] = e1_pairs.pack_e1_graphs_with_eot(grs, eot, max_seq, ans_toks)
    prose = load_prose_corpus(eot)

    be = MlxE1Backend("base", str(weights_dir))
    be.prov["model_tag"] = "base"
    be.prov["base_checkpoint"] = "base"
    written, shard_meta, eval_s = _evaluate_backend_e1(
        be, "base", out_dir, e1_spec, eval_graphs_by_w, eval_packed_by_w, prose
    )
    be.close()

    # Structural verification runs inside Mac job; Base accuracy gate is enforced cleanly in VM step too
    # (so even if Base fails accuracy gate, Base shards are still preserved on disk for diagnosis!).
    ok, rep = e1_check.verify_e1_set(written, e1_spec, n_boot=200, require_prose=True, check_base_gate=False)
    print(e1_check.format_e1_report(rep), flush=True)
    assert ok, f"base E1 shards failed structural verification: {rep['per_shard_errors']} {rep['set_errors']}"

    total_bytes = sum(p.stat().st_size for p in written)
    assert total_bytes <= int(e1_spec["gates"]["maxShardBytes"]), f"output {total_bytes}B > maxShardBytes"
    print(
        f"[e1 base] DONE total_bytes={total_bytes} eval_s={eval_s:.1f}s total_s={time.perf_counter() - t_total:.1f}s",
        flush=True,
    )


def run_real_lora(mode: str, seed_id: str, spec_path: str | None = None) -> None:
    t_total = time.perf_counter()
    e1_spec = e1_pairs.load_e1_spec(spec_path)
    legacy_spec = pairs_mod.load_spec()
    wordings_map = e1_pairs.load_all_wordings(e1_spec)

    assert mode in e1_spec["modes"] and mode in tlp.LORA_MODES, f"invalid mode {mode!r}"
    seeds_by_id = {str(s["id"]): s for s in e1_spec["trainSeeds"]}
    assert seed_id in seeds_by_id, f"invalid seed_id {seed_id!r}; expected {sorted(seeds_by_id)}"
    seed_cfg = seeds_by_id[seed_id]
    init_seed = int(seed_cfg["initSeed"])
    data_seed = str(seed_cfg["dataSeed"])
    steps = int(e1_spec["trainSteps"])
    model_tag = f"{mode}_{seed_id}"

    cfg = tlp.LORA_MODES[mode]
    trainable_info = tlp.lora_param_summary(mode)
    scale = float(trainable_info["scale"])
    rank = int(cfg["rank"])

    weights_dir = Path(os.environ["WEIGHTS"]).resolve()
    out_dir = Path(os.environ["OUT"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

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

    tok_path = weights_dir / "tokenizer.json"
    enc = pairs_mod.make_encoder(tok_path)
    e1_pairs.verify_lexicon_disjointness(enc, e1_spec, wordings_map)
    _, train_seqs, disjoint_rep = e1_pairs.build_e1_training_draw(enc, seed_id, e1_spec, legacy_spec, wordings_map)
    print(
        f"[e1 train] tag={model_tag} data_seed={data_seed} init_seed={init_seed} steps={steps} "
        f"params={trainable_info['n_params']:,} | train_seqs_sha={disjoint_rep['train_seqs_sha256'][:12]} "
        f"| disjoint ok (0 overlap)",
        flush=True,
    )

    eot = int(e1_spec["eotTokenId"])
    max_seq = int(e1_spec["gates"]["maxSeqLen"])
    eval_n = int(e1_spec["evalCount"])
    eval_graphs_by_w: dict[str, list[dict[str, Any]]] = {}
    eval_packed_by_w: dict[str, dict[str, np.ndarray]] = {}
    for w in e1_spec["evalWordings"]:
        grs = e1_pairs.generate_e1_graphs(enc, w, eval_n, e1_spec, wordings_map=wordings_map)
        ans_toks = e1_pairs.wording_answer_tokens(enc, w, wordings_map)
        eval_graphs_by_w[w] = grs
        eval_packed_by_w[w] = e1_pairs.pack_e1_graphs_with_eot(grs, eot, max_seq, ans_toks)
    prose = load_prose_corpus(eot)

    ck = inkrun.Checkpoint(weights_file)
    model = inkrun.Inkling(ck, hot_experts=True, verbose=True)
    t_hot = tlp._preload_all_hot_experts(model)
    model.unembed = model.unembed.astype(mx.float32)
    mx.eval(model.unembed)
    print(f"[e1 train] preloaded 48 hot experts in {t_hot:.2f}s + cached FP32 unembed | active={tlp._active_mem_gb(mx):.2f} GB", flush=True)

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

    bf16_zero_fold_max = 0.0
    for layer_idx, short_name, _ in targets:
        w_orig = model.L[layer_idx][short_name]
        d0 = scale * (
            lora_params[tlp.lora_key(layer_idx, short_name, "B")]
            @ lora_params[tlp.lora_key(layer_idx, short_name, "A")]
        )
        w_rt = (w_orig + d0).astype(mx.bfloat16).astype(mx.float32)
        mx.eval(w_rt)
        bf16_zero_fold_max = max(bf16_zero_fold_max, float(mx.max(mx.abs(w_rt - w_orig))))
    assert bf16_zero_fold_max == 0.0

    runner = tlp.PureMLXMiddleLoRAInkling(model, inkrun, mx, mode, scale=scale)

    seq0 = train_seqs[0]
    h_embed0 = model.embed(seq0["ids"])
    pos_idx0 = mx.array([seq0["q1_pred_pos"], seq0["q2_pred_pos"]], dtype=mx.int32)
    targets0 = mx.array([seq0["q1_ans"], seq0["q2_ans"]], dtype=mx.int32)
    mx.eval(h_embed0, pos_idx0, targets0)

    ref_h0 = model.forward(seq0["ids"], logits="none")["final_h"]
    ref_lg0 = inkrun.logits_from_final(model, ref_h0[pos_idx0])
    got_lg0 = runner.forward_logits_at(h_embed0, pos_idx0, lora_params)
    ce0 = nn.losses.cross_entropy(got_lg0, targets0, reduction="none")
    loss0 = tlp.LOSS_WEIGHT_Q1 * ce0[0] + tlp.LOSS_WEIGHT_Q2 * ce0[1]
    mx.eval(ref_lg0, got_lg0, ce0, loss0)

    step0_parity_diff = float(mx.max(mx.abs(got_lg0 - ref_lg0)))
    step0_loss_f = float(loss0)
    logits_base0_np = np.array(ref_lg0, dtype=np.float32)
    assert math.isfinite(step0_loss_f) and step0_parity_diff < 1e-4
    print(f"[e1 train] step-0 parity={step0_parity_diff:.3e} loss={step0_loss_f:.6f}", flush=True)
    del ref_h0, ref_lg0, got_lg0, ce0, loss0
    tlp._clear_mlx_cache(mx)
    tlp._reset_peak_mem(mx)

    def loss_and_aux(params: dict, h_emb, p_idx, tgts):
        lg = runner.forward_logits_at(h_emb, p_idx, params)
        ce = nn.losses.cross_entropy(lg, tgts, reduction="none")
        loss = tlp.LOSS_WEIGHT_Q1 * ce[0] + tlp.LOSS_WEIGHT_Q2 * ce[1]
        return loss, ce[0], ce[1], mx.argmax(lg[0], axis=-1), mx.argmax(lg[1], axis=-1)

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

        lr_now = tlp.cosine_warmup_lr(
            step, steps, float(cfg["lr"]), warmup_steps=int(cfg["warmup_steps"]), min_lr_ratio=float(cfg["min_lr_ratio"])
        )
        optimizer.learning_rate = lr_now
        (loss_val, ce_q1, ce_q2, q1_pred, q2_pred), grads = val_and_grad(lora_params, h_emb, p_idx, tgts)
        clipped_grads, grad_norm = optim.clip_grad_norm(grads, max_norm=float(cfg["grad_clip"]))
        lora_params = optimizer.apply_gradients(clipped_grads, lora_params)
        mx.eval(loss_val, ce_q1, ce_q2, q1_pred, q2_pred, grad_norm, lora_params, optimizer.state)

        loss_f, ce_q1_f, ce_q2_f, gn_f = float(loss_val), float(ce_q1), float(ce_q2), float(grad_norm)
        step_s = time.perf_counter() - t_step
        pk_gb = tlp._peak_mem_gb(mx)
        q2_ok = int(int(q2_pred) == int(seq["q2_ans"]))
        assert math.isfinite(loss_f) and math.isfinite(gn_f)
        history.append(
            dict(
                step=step, seq_idx=seq["seq_idx"], pair_idx=seq["pair_idx"], direction=seq["direction"],
                depth=seq["depth"], seq_len=seq["seq_len"], lr=lr_now, loss=loss_f,
                ce_q1=ce_q1_f, ce_q2=ce_q2_f,
                q1_acc=int(int(q1_pred) == int(seq["q1_ans"])),
                q2_acc=q2_ok, grad_norm=gn_f, step_s=round(step_s, 3), peak_gb=round(pk_gb, 3),
            )
        )
        print(
            f"[e1 {model_tag} step {step + 1:2d}/{steps}] seq={seq['seq_idx']:2d}({seq['direction'][0]} d={seq['depth']}) "
            f"lr={lr_now:.2e} loss={loss_f:.4f} (q1={ce_q1_f:.3f}, q2={ce_q2_f:.3f}) "
            f"q2_acc={q2_ok} gnorm={gn_f:.2e} {step_s:.2f}s peak={pk_gb:.2f}GB",
            flush=True,
        )
        del grads, clipped_grads, h_emb, p_idx, tgts, loss_val, ce_q1, ce_q2, q1_pred, q2_pred, grad_norm
    total_train_s = time.perf_counter() - t_train0
    train_peak_gb = tlp._peak_mem_gb(mx)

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
            lora_params[tlp.lora_key(layer_idx, short_name, "B")]
            @ lora_params[tlp.lora_key(layer_idx, short_name, "A")]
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
                layer=int(layer_idx), suffix=short_name, is_full_attn=(layer_idx % 6 == 5),
                d_l2=round(d_l2, 6), d_f32_max=d_f32_max, d_bf16_max=d_bf16_max,
                bf16_changed_frac=round(ch_frac, 6),
            )
        )
        raw_u16 = np.array(w_merged_bf16.view(mx.uint16), dtype="<u2")
        merged_bf16_u16[(layer_idx, short_name)] = raw_u16
        merge_hasher.update(f"L{layer_idx}.{short_name}\0".encode("utf-8"))
        merge_hasher.update(raw_u16.tobytes())
        model.L[layer_idx][short_name] = w_merged_f32
        del delta_f32, w_merged_bf16

    assert max_abs_delta_f32 > 0.0 and max_abs_delta_bf16 > 0.0
    merged_weights_sha256 = merge_hasher.hexdigest()

    merged_h0 = model.forward(seq0["ids"], logits="none")["final_h"]
    merged_lg0 = inkrun.logits_from_final(model, merged_h0[pos_idx0])
    mx.eval(merged_lg0)
    merged_vs_base_diff = float(np.max(np.abs(np.array(merged_lg0, dtype=np.float32) - logits_base0_np)))
    assert merged_vs_base_diff > 0.0
    print(
        f"[e1 train] merged {len(targets)} matrices sha={merged_weights_sha256[:12]} "
        f"max|dW_bf16|={max_abs_delta_bf16:.3e} max|dlg|={merged_vs_base_diff:.4f}",
        flush=True,
    )

    del merged_h0, merged_lg0, h_embed0, pos_idx0, targets0, runner, val_and_grad, optimizer, lora_params
    if model.hot is not None:
        model.hot.clear()
    model.L.clear()
    model.__dict__.clear()
    del model, ck
    gc.collect()
    tlp._clear_mlx_cache(mx)

    be = MlxE1Backend(model_tag, str(weights_dir))
    for (layer_idx, short_name), raw_u16 in merged_bf16_u16.items():
        w_patched = mx.array(np.ascontiguousarray(raw_u16)).view(mx.bfloat16).astype(mx.float32)
        mx.eval(w_patched)
        assert tuple(w_patched.shape) == tuple(be.m.L[layer_idx][short_name].shape)
        be.m.L[layer_idx][short_name] = w_patched
    del merged_bf16_u16
    gc.collect()

    be.prov["model_tag"] = model_tag
    be.prov["lora_mode"] = mode
    be.prov["lora_seed_id"] = seed_id
    be.prov["lora_data_seed"] = data_seed
    be.prov["lora_init_seed"] = init_seed
    be.prov["lora_steps"] = steps
    be.prov["lora_n_params"] = int(trainable_info["n_params"])
    be.prov["lora_merged_weights_sha256"] = merged_weights_sha256
    be.prov["train_seqs_sha256"] = disjoint_rep["train_seqs_sha256"]
    be.prov["base_checkpoint"] = "base"

    meta_ov = dict(
        lora_mode=mode,
        lora_seed_id=seed_id,
        lora_data_seed=data_seed,
        lora_init_seed=init_seed,
        lora_steps=steps,
        lora_merged_weights_sha256=merged_weights_sha256,
        train_seqs_sha256=disjoint_rep["train_seqs_sha256"],
    )
    written, shard_meta, eval_s = _evaluate_backend_e1(
        be, model_tag, out_dir, e1_spec, eval_graphs_by_w, eval_packed_by_w, prose, meta_overrides=meta_ov
    )
    be.close()

    # Write train_log.json BEFORE self-verification so training diagnostics are never lost on failure!
    train_log = dict(
        schema=TRAIN_E1_SCHEMA,
        model_tag=model_tag,
        mode=mode,
        seed_id=seed_id,
        data_seed=data_seed,
        init_seed=init_seed,
        steps=steps,
        hyperparams=dict(
            rank=rank, alpha=float(cfg["alpha"]), scale=scale, lr=float(cfg["lr"]),
            weight_decay=float(cfg["weight_decay"]), warmup_steps=int(cfg["warmup_steps"]),
            min_lr_ratio=float(cfg["min_lr_ratio"]), grad_clip=float(cfg["grad_clip"]),
            loss_weights=dict(q1=tlp.LOSS_WEIGHT_Q1, q2=tlp.LOSS_WEIGHT_Q2),
            bias_correction=True, batch_size=1,
        ),
        trainable=trainable_info,
        dataset=disjoint_rep,
        step0_sanity=dict(loss=step0_loss_f, parity_max_abs_diff=step0_parity_diff, bf16_zero_fold=bf16_zero_fold_max),
        history=history,
        train_summary=dict(total_train_s=round(total_train_s, 3), train_peak_gb=round(train_peak_gb, 3)),
        merge=dict(
            n_matrices_merged=len(targets),
            max_abs_delta_f32=max_abs_delta_f32,
            max_abs_delta_bf16=max_abs_delta_bf16,
            mean_bf16_changed_frac=float(np.mean(changed_fracs)),
            total_delta_l2_norm=math.sqrt(total_delta_sq),
            merged_weights_sha256=merged_weights_sha256,
            merged_vs_base_max_logit_diff=merged_vs_base_diff,
            weight_delta_stats=weight_delta_stats,
        ),
        eval=dict(eval_s=round(eval_s, 3), shards=shard_meta),
        provenance=dict(
            e1_spec_sha256=e1_pairs.e1_spec_sha256(e1_spec),
            script_sha256=e1_check.sha256_file(Path(__file__).resolve()),
            e1_pairs_sha256=e1_check.sha256_file(Path(e1_pairs.__file__).resolve()),
            e1_check_sha256=e1_check.sha256_file(Path(e1_check.__file__).resolve()),
            base_checkpoint=ck_prov,
        ),
        total_elapsed_s=round(time.perf_counter() - t_total, 3),
    )
    log_path = out_dir / "train_log.json"
    tmp_log = out_dir / ".train_log.json.tmp"
    tmp_log.write_text(json.dumps(train_log, indent=2) + "\n", encoding="utf-8")
    tmp_log.rename(log_path)

    # Confirm read-only Base safetensors stat untouched
    base_stat_after = os.stat(weights_file)
    assert (
        base_stat_after.st_ino == base_stat_before.st_ino
        and base_stat_after.st_size == base_stat_before.st_size
        and base_stat_after.st_mtime_ns == base_stat_before.st_mtime_ns
    ), "Base safetensors stat changed unexpectedly!"

    ok_v, rep_v = e1_check.verify_e1_set(written, e1_spec, n_boot=200, require_prose=True)
    print(e1_check.format_e1_report(rep_v), flush=True)
    assert ok_v, f"{model_tag} emitted shards failed verification: {rep_v['per_shard_errors']} {rep_v['set_errors']}"

    total_bytes = log_path.stat().st_size + sum(p.stat().st_size for p in written)
    assert total_bytes <= int(e1_spec["gates"]["maxShardBytes"]), f"total output {total_bytes}B > maxShardBytes"
    print(f"[e1 train] DONE {model_tag} total_bytes={total_bytes} elapsed={train_log['total_elapsed_s']:.1f}s", flush=True)


# --------------------------------------------------------------------------- Pure-CPU Selftest Backend
class ToyDifferentiableE1Backend(tlr.ToyDifferentiableRereadBackend):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        rng = np.random.default_rng(9941)
        self.Wq_pre = (rng.normal(size=(self.D, self.D)) * 0.35).astype(np.float32)
        self.Wk_pre = (rng.normal(size=(self.D, self.D)) * 0.35).astype(np.float32)
        self.Wv_pre = (0.6 * np.eye(self.D) + rng.normal(size=(self.D, self.D)) * 0.12).astype(np.float32)

    def clone_with_weights(self, ckpt_name: str, new_W: dict[str, np.ndarray]) -> "ToyDifferentiableE1Backend":
        out = ToyDifferentiableE1Backend.__new__(ToyDifferentiableE1Backend)
        out.__dict__.update(self.__dict__)
        out.ckpt_name = ckpt_name
        out.W = {k: v.copy() for k, v in new_W.items()}
        out.prov = dict(self.prov, name=ckpt_name, model_tag=ckpt_name)
        return out

    def _preloop(self, seqs: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
        emb, h5_base = super()._preloop(seqs)
        B, T = len(seqs), len(seqs[0])
        emb_bt = emb.reshape(B, T, self.D)
        h5_bt = h5_base.reshape(B, T, self.D)
        q = emb_bt @ self.Wq_pre
        k = emb_bt @ self.Wk_pre
        v = emb_bt @ self.Wv_pre
        scores = np.matmul(q, np.swapaxes(k, -1, -2)) * np.float32(self.D ** -0.5)
        tril = np.tril(np.ones((T, T), dtype=np.bool_))
        scores = np.where(tril[None, :, :], scores, np.float32(-1e9))
        p = tlp._softmax_np(scores, axis=-1)
        ctx = np.matmul(p, v).astype(np.float32)
        h5_ctx = (0.82 * h5_bt + 0.18 * ctx).reshape(B * T, self.D).astype(np.float32)
        return emb, h5_ctx

    def make_xor_index(self, B: int, xor_mask: int) -> np.ndarray:
        assert B % 4 == 0 and xor_mask in (1, 2, 3)
        return np.array([r ^ xor_mask for r in range(B)], dtype=np.int32)

    def slice_fact_slots_np(self, x: np.ndarray, f0_b: np.ndarray, f1_b: np.ndarray, T: int) -> np.ndarray:
        B = len(f0_b)
        bt = x.reshape(B, T, self.D)
        out = np.empty((B, 2, self.D), dtype=np.float32)
        for r in range(B):
            out[r, 0] = bt[r, int(f0_b[r])]
            out[r, 1] = bt[r, int(f1_b[r])]
        return out

    def max_abs_diff_masked(self, a: np.ndarray, b: np.ndarray, mask_bt: np.ndarray, B: int, T: int) -> float:
        diff = np.abs(a.reshape(B, T, self.D) - b.reshape(B, T, self.D))
        return float(np.max(diff[mask_bt])) if mask_bt.any() else 0.0

    def run_pass3_partner_full(self, emb_dst, h5_dst, m3_own, partner_idx, B: int, T: int):
        m_dst = m3_own.reshape(B, T, 12, 4, self.D)[partner_idx].reshape(B * T, 12, 4, self.D)
        h35 = self.run_3a_split(h5_dst, emb_dst, emb_dst, h5_dst, m_dst, B, T)
        h41 = self.run_3b(emb_dst, h5_dst, h35, m_dst, B, T)
        return self.run_coda(emb_dst, h5_dst, h35, h41, B, T)

    def extract_pos_hidden(self, fin: np.ndarray, pos_b: np.ndarray, T: int) -> np.ndarray:
        B = len(pos_b)
        at = np.array([r * T + int(pos_b[r]) for r in range(B)], dtype=np.int32)
        return fin[at].copy()

    def _logp_rows(self, y: np.ndarray) -> np.ndarray:
        logits = (np.float32(self.base_gain) * (y @ self.E.T)).astype(np.float32)
        logits = (np.float32(30.0) * np.tanh(logits / np.float32(30.0))).astype(np.float32)
        m = logits.max(axis=-1, keepdims=True)
        return (logits - (m + np.log(np.exp(logits - m).sum(axis=-1, keepdims=True)))).astype(np.float32)

    def score_e1_batch(
        self,
        q2_hiddens: list[np.ndarray],
        cand_tokens_b: np.ndarray,
        wording_ans_tokens: np.ndarray,
        q1_hidden: np.ndarray,
        q1_tok_b: np.ndarray,
    ):
        K = len(q2_hiddens)
        B = int(q2_hiddens[0].shape[0])
        M = len(wording_ans_tokens)
        y_all = np.concatenate(list(q2_hiddens) + [q1_hidden], axis=0)
        lp_all = self._logp_rows(y_all)
        t1_slots = np.argmax(lp_all, axis=-1)
        t1_ids = self.slot_to_id[t1_slots].astype(np.int32)
        t1_lp = lp_all[np.arange(len(y_all)), t1_slots].astype(np.float32)

        lp_q2 = lp_all[: K * B].reshape(K, B, self.n_slots)
        cand_slots = np.array([[self.id_to_slot[int(t)] for t in cand_tokens_b[r]] for r in range(B)], dtype=np.int32)
        w_slots = np.array([self.id_to_slot[int(t)] for t in wording_ans_tokens], dtype=np.int32)
        rows = np.arange(B, dtype=np.int32)[:, None]
        cand_lp = lp_q2[:, rows, cand_slots].astype(np.float32)
        wording_lp = lp_q2[:, :, w_slots].astype(np.float32)
        top1 = t1_ids[: K * B].reshape(K, B)
        top1_lp = t1_lp[: K * B].reshape(K, B)

        lp_q1 = lp_all[K * B :]
        q1_slots = np.array([self.id_to_slot[int(t)] for t in q1_tok_b], dtype=np.int32)
        q1_top1 = t1_ids[K * B :]
        q1_lp = lp_q1[np.arange(B), q1_slots].astype(np.float32)
        return cand_lp, wording_lp, top1, top1_lp, q1_top1, q1_lp

    def score_prose_corpus(self, prose: dict[str, Any]) -> dict[str, np.ndarray]:
        ids = prose["ids"]
        targets = prose["targets"]
        n_docs, T = ids.shape
        n_tok = T - 1
        cache = self.prefix_through_pass3([ids[i].tolist() for i in range(n_docs)])
        fins = [cache["fin_p1"], cache["fin_p2"], cache["fin_p3"]]
        pos_idx = np.concatenate([d * T + np.arange(n_tok, dtype=np.int32) for d in range(n_docs)])
        tg_flat = targets.reshape(-1)
        tg_slots = np.array([self.id_to_slot[int(t)] for t in tg_flat], dtype=np.int32)

        pass_nll = np.zeros((n_docs, 3), dtype=np.float32)
        pass_acc = np.zeros((n_docs, 3), dtype=np.float32)
        p3_tok_nll = np.zeros((n_docs, n_tok), dtype=np.float32)
        for p_idx, fin in enumerate(fins):
            lp = self._logp_rows(fin[pos_idx])
            nll = -lp[np.arange(len(tg_slots)), tg_slots]
            t1 = self.slot_to_id[np.argmax(lp, axis=-1)]
            nll_mat = nll.reshape(n_docs, n_tok)
            acc_mat = (t1 == tg_flat).astype(np.float32).reshape(n_docs, n_tok)
            pass_nll[:, p_idx] = nll_mat.mean(axis=1)
            pass_acc[:, p_idx] = acc_mat.mean(axis=1)
            if p_idx == 2:
                p3_tok_nll = nll_mat.astype(np.float32)
        return dict(prose_pass_nll=pass_nll, prose_p3_tok_nll=p3_tok_nll, prose_pass_top1_acc=pass_acc)


def selftest() -> dict[str, Any]:
    t0 = time.perf_counter()
    e1_spec = e1_pairs.load_e1_spec()
    legacy_spec = pairs_mod.load_spec()
    wordings_map = e1_pairs.load_all_wordings(e1_spec)
    wt = pairs_mod.WordTokenizer.from_wordings(wordings_map)
    eot = int(e1_spec["eotTokenId"])
    max_seq = int(e1_spec["gates"]["maxSeqLen"])
    N = 12

    eval_graphs_by_w = {}
    eval_packed_by_w = {}
    for w in e1_spec["evalWordings"]:
        grs = e1_pairs.generate_e1_graphs(wt.encode_ids, w, N, e1_spec, wordings_map=wordings_map)
        ans_toks = e1_pairs.wording_answer_tokens(wt.encode_ids, w, wordings_map)
        eval_graphs_by_w[w] = grs
        eval_packed_by_w[w] = e1_pairs.pack_e1_graphs_with_eot(grs, eot, max_seq, ans_toks)

    valid_tids = sorted(tid for tid in wt.vocab.values() if tid != eot)
    rng_p = np.random.default_rng(1234)
    p_tgts = np.array([rng_p.choice(valid_tids, size=24) for _ in range(6)], dtype=np.int32)
    prose = dict(
        ids=np.concatenate([np.full((6, 1), eot, dtype=np.int32), p_tgts], axis=1),
        targets=p_tgts,
        is_external=np.array([True, True, True, True, False, False], dtype=np.bool_),
        docs=[f"toy_doc_{i}" if i < 4 else f"/data/inkling/shared/findings/toy_doc_{i}" for i in range(6)],
        tasks_sha256=e1_check.sha256_bytes(b"toy-tasks-v1"),
    )

    base_be = ToyDifferentiableE1Backend("base", wt, wordings_map, seed=2026)
    base_be.prov["model_tag"] = "base"

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        run_dir = root / "full_e1"

        base_res_cities = measure_e1_checkpoint(base_be, eval_graphs_by_w["cities"], eval_packed_by_w["cities"], e1_spec)
        assert float(np.max(base_res_cities["h5_wrong_donor_gap"])) > 1e-4
        assert float(np.max(base_res_cities["h5_causal_err"])) <= float(e1_spec["gates"]["parityTol"])
        for dk in e1_check.DONOR_ERR_KEYS:
            assert float(np.max(base_res_cities[dk])) <= float(e1_spec["gates"]["parityTol"]), dk

        save_e1_shard(run_dir / "base", "cities", "base", eval_packed_by_w["cities"], base_res_cities, dict(base_be.prov), e1_spec, 0.1)
        base_res_months = measure_e1_checkpoint(base_be, eval_graphs_by_w["months"], eval_packed_by_w["months"], e1_spec)
        save_e1_shard(run_dir / "base", "months", "base", eval_packed_by_w["months"], base_res_months, dict(base_be.prov), e1_spec, 0.1)
        save_prose_shard(run_dir / "base", "base", prose, base_be.score_prose_corpus(prose), dict(base_be.prov), e1_spec)

        toy_steps = 8
        toy_scale = 2.0
        for scfg in e1_spec["trainSeeds"]:
            sid = str(scfg["id"])
            init_seed = int(scfg["initSeed"])
            _, tseqs, drep = e1_pairs.build_e1_training_draw(wt.encode_ids, sid, e1_spec, legacy_spec, wordings_map)
            for mode in e1_spec["modes"]:
                mtag = f"{mode}_{sid}"
                params = base_be.init_toy_lora(mode, rank=4, seed=init_seed)
                opt_state: dict[str, Any] = {}
                lr0 = 4e-2 if mode == "attn_middle" else 6e-2
                pre_loss = float(np.mean([base_be.forward_and_grad_seq(s, params, toy_scale, compute_grad=False)[0] for s in tseqs[:4]]))
                for st in range(toy_steps):
                    seq = tseqs[st % 4]
                    lr_s = tlp.cosine_warmup_lr(st, toy_steps, lr0, warmup_steps=2, min_lr_ratio=0.1)
                    loss_s, _, grads_s = base_be.forward_and_grad_seq(seq, params, toy_scale, compute_grad=True)
                    gn_s = tlp._numpy_adamw_step(params, grads_s, opt_state, lr=lr_s, weight_decay=0.01, grad_clip=1.0)
                    assert math.isfinite(loss_s) and math.isfinite(gn_s)
                post_loss = float(np.mean([base_be.forward_and_grad_seq(s, params, toy_scale, compute_grad=False)[0] for s in tseqs[:4]]))
                assert post_loss < pre_loss

                merged_W = {k: v.copy() for k, v in base_be.W.items()}
                mh = hashlib.sha256()
                for name in base_be.toy_lora_targets(mode):
                    delta = (np.float32(toy_scale) * (params[f"{name}.B"] @ params[f"{name}.A"])).astype(np.float32)
                    merged_W[name] = tlp.bf16_round_np(merged_W[name] + delta)
                    mh.update(merged_W[name].tobytes())
                m_be = base_be.clone_with_weights(mtag, merged_W)
                m_be.prov.update(
                    lora_mode=mode, lora_seed_id=sid, lora_data_seed=str(scfg["dataSeed"]),
                    lora_init_seed=init_seed, lora_steps=int(e1_spec["trainSteps"]),
                    lora_merged_weights_sha256=mh.hexdigest(), train_seqs_sha256=drep["train_seqs_sha256"],
                )
                for w in e1_spec["evalWordings"]:
                    res_m = measure_e1_checkpoint(m_be, eval_graphs_by_w[w], eval_packed_by_w[w], e1_spec)
                    save_e1_shard(run_dir / mtag, w, mtag, eval_packed_by_w[w], res_m, dict(m_be.prov), e1_spec, 0.1)
                save_prose_shard(run_dir / mtag, mtag, prose, m_be.score_prose_corpus(prose), dict(m_be.prov), e1_spec)

        ok_all, rep_all = e1_check.verify_e1_set(
            [run_dir], e1_spec, n_boot=100, require_prose=True, require_complete=True, allow_small_n=True
        )
        assert ok_all, f"full 7-model selftest failed: {rep_all['per_shard_errors']} {rep_all['set_errors']}"
        assert len(rep_all["models"]) == 14 and len(rep_all["prose"]) == 7 and len(rep_all["contrasts"]) == 18

        # Live dispatch-level & aliasing mutants through REAL measure_e1_checkpoint!
        live_mutants = {}
        for bug_name, want_code in (
            ("wrong_donor_h5", "WRONG_DONOR_H5"),
            ("wrong_donor_joint_emb", "WRONG_DONOR_H5"),
            ("aliased_distractor_native", "ALIASED_OR_DEAD_ARM"),
            ("aliased_joint_target", "ALIASED_OR_DEAD_ARM"),
            ("broken_self_patch_coda", "BROKEN_CODA_PARITY"),
            ("broken_partner_carry", "BROKEN_PARTNER_CARRY"),
        ):
            res_mut = measure_e1_checkpoint(
                base_be, eval_graphs_by_w["cities"], eval_packed_by_w["cities"], e1_spec, bug_mode=bug_name
            )
            if bug_name == "wrong_donor_h5":
                k_tgt = e1_check.ARM_INDEX["target_all_stage"]
                f1_lt_f0 = eval_packed_by_w["cities"]["fact_pos"][:, 1] < eval_packed_by_w["cities"]["fact_pos"][:, 0]
                lp_shift = float(
                    np.max(np.abs(res_mut["arm_cand_lp"][f1_lt_f0, :, k_tgt] - base_res_cities["arm_cand_lp"][f1_lt_f0, :, k_tgt]))
                )
                assert lp_shift > 1e-4
            mp = save_e1_shard(
                root / f"live_{bug_name}", "cities", "base", eval_packed_by_w["cities"], res_mut, dict(base_be.prov), e1_spec, 0.1
            )
            errs, _ = e1_check.verify_e1_shard(mp, e1_spec, n_boot=50, allow_small_n=True)
            codes = sorted({c for c, _ in errs})
            assert want_code in codes, f"live mutant {bug_name}: expected {want_code}, got {codes}"
            live_mutants[bug_name] = codes

    return dict(
        passed=True,
        models_verified=7,
        wording_shards_verified=14,
        prose_shards_verified=7,
        contrasts_computed=len(rep_all["contrasts"]),
        h5_wrong_donor_max_gap=round(float(np.max(base_res_cities["h5_wrong_donor_gap"])), 5),
        live_mutants_caught=live_mutants,
        elapsed_s=round(time.perf_counter() - t0, 2),
    )


def main(argv: list[str]) -> None:
    if "--selftest" in argv:
        info = selftest()
        print("e1_run selftest ok:", json.dumps(info))
        return

    spec_path = None
    pos: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i] == "--spec":
            spec_path = argv[i + 1]
            i += 2
        else:
            pos.append(argv[i])
            i += 1

    assert len(pos) >= 1, __doc__
    if pos[0] == "base":
        run_real_base(spec_path)
    elif len(pos) == 2:
        run_real_lora(pos[0], pos[1], spec_path)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
