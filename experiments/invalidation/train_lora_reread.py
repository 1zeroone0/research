#!/usr/bin/env python3
"""Read-only-weights Base LoRA Surgical Re-Read Circuit Probe for Inkling 2 Mini.

Companion to `train_lora_probe.py`: trains in-memory LoRA adapters on frozen Inkling-2-Mini-Base
(read-only memmap; zero weight writes to disk, zero APFS clones) using the EXACT same seed
(`invalidation-lora-train-v1`, 48 `colors` pairs = 96 sequences), hyperparams, disjointness check,
`PureMLXMiddleLoRAInkling` forward graph, BF16-rounded merge, and per-matrix `weight_delta_stats`
as `train_lora_probe.py`, then immediately evaluates the full 30-arm `probe_reread.py` circuit
probe (`emb` vs `h5`, Visit-30 vs AttnRes bank, `3A/3B/Coda` stage lattice, `f0`/`f1` foil leakage,
`h35` `3B x Coda` cancellation, and 5-state `out_query` `fw` simplex weights) on unseen `pilot`
`colors` (in-domain) and `pilot` `bosses` (cross-wording transfer).

Usage:
  train_lora_reread.py --selftest
  train_lora_reread.py --verify [--spec SPEC.json] PATH [PATH...]
  train_lora_reread.py [--spec SPEC.json] <mode> [steps]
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
import probe_reread as reread_mod  # noqa: E402
import train_lora_probe as tlp  # noqa: E402

TRAIN_REREAD_SCHEMA = "invalidation-lora-reread/1"

PAIRWISE_CONSERVATION_KEYS: tuple[str, ...] = (
    "self_patch",
    "self_patch_fw",
    "stage_split",
    "stage_split_fw",
    "f0_f1_union",
    "f0_f1_union_fw",
    "h35_011_split",
    "h35_011_split_fw",
    "h35_111_split",
    "h35_111_split_fw",
    "probe_h35_coda",
    "probe_h35_coda_fw",
)


def run_real(mode: str, steps: int, spec_path: str | None = None) -> None:
    """Execute in-memory LoRA training on frozen Base + BF16 merge + 30-arm probe_reread.py evaluation."""
    t_total = time.perf_counter()
    assert mode in tlp.LORA_MODES, f"unknown mode {mode!r}; expected {sorted(tlp.LORA_MODES)}"
    assert steps >= 1, f"steps must be >= 1, got {steps}"

    spec = pairs_mod.load_spec(spec_path)
    cfg = tlp.LORA_MODES[mode]
    trainable_info = tlp.lora_param_summary(mode)
    scale = float(trainable_info["scale"])
    rank = int(cfg["rank"])

    weights_dir = Path(os.environ["WEIGHTS"]).resolve()
    out_dir = Path(os.environ["OUT"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Import MLX + Inkling runners lazily so --selftest / --verify never touch GPU.
    ink_dir = tlp._locate_inkling_dir()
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
    _, train_seqs, disjoint_rep = tlp.build_training_sequences(enc, spec)
    print(
        f"[lora_reread] mode={mode} steps={steps} params={trainable_info['n_params']:,} "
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
        eval_packed_by_w[w] = reread_mod.pack_pairs_with_eot(rows, eot, max_seq)

    # 2. Load read-only Base with hot_experts=True and preload all 48 expert tensors.
    ck = inkrun.Checkpoint(weights_file)
    model = inkrun.Inkling(ck, hot_experts=True, verbose=True)
    t_hot = tlp._preload_all_hot_experts(model)
    print(
        f"[lora_reread] preloaded 48 hot expert tensors in {t_hot:.2f}s | "
        f"active={tlp._active_mem_gb(mx):.2f} GB, peak={tlp._peak_mem_gb(mx):.2f} GB",
        flush=True,
    )

    # 3. Initialize LoRA parameters identically to train_lora_probe.py (LORA_INIT_SEED; B = exact zeros).
    targets = tlp.iter_lora_targets(mode)
    rng = np.random.default_rng(tlp.LORA_INIT_SEED)
    lora_params: dict[str, Any] = {}
    for layer_idx, short_name, exp_shape in targets:
        w_orig = model.L[layer_idx][short_name]
        assert tuple(w_orig.shape) == exp_shape, (
            f"layer {layer_idx} {short_name} shape {tuple(w_orig.shape)} != expected {exp_shape}"
        )
        d_out, d_in = exp_shape
        a_np = (rng.standard_normal((rank, d_in)) * (1.0 / math.sqrt(d_in))).astype(np.float32)
        b_np = np.zeros((d_out, rank), dtype=np.float32)
        lora_params[tlp.lora_key(layer_idx, short_name, "A")] = mx.array(a_np, dtype=mx.float32)
        lora_params[tlp.lora_key(layer_idx, short_name, "B")] = mx.array(b_np, dtype=mx.float32)
    mx.eval(lora_params)

    # Verify exact 0.00e+00 BF16 fold parity at step = 0 (B == 0).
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
    assert bf16_zero_fold_max == 0.0, f"step-0 B=0 BF16 fold drift: {bf16_zero_fold_max}"

    runner = tlp.PureMLXMiddleLoRAInkling(model, inkrun, mx, mode, scale=scale)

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
    loss0 = tlp.LOSS_WEIGHT_Q1 * ce0[0] + tlp.LOSS_WEIGHT_Q2 * ce0[1]
    mx.eval(ref_lg0, got_lg0, ce0, loss0)

    step0_parity_diff = float(mx.max(mx.abs(got_lg0 - ref_lg0)))
    step0_loss_f = float(loss0)
    step0_ce_q1_f = float(ce0[0])
    step0_ce_q2_f = float(ce0[1])
    logits_base0_np = np.array(ref_lg0, dtype=np.float32)
    print(
        f"[lora_reread] step-0 sanity: loss={step0_loss_f:.6f} "
        f"(ce_q1={step0_ce_q1_f:.4f}, ce_q2={step0_ce_q2_f:.4f}) | "
        f"parity_max_diff={step0_parity_diff:.3e} | bf16_zero_fold={bf16_zero_fold_max:.3e}",
        flush=True,
    )
    assert math.isfinite(step0_loss_f), f"step-0 loss non-finite: {step0_loss_f}"
    assert step0_parity_diff < 1e-4, f"step-0 forward parity failed: {step0_parity_diff:.3e} >= 1e-4"
    del ref_h0, ref_lg0, got_lg0, ce0, loss0
    tlp._clear_mlx_cache(mx)
    tlp._reset_peak_mem(mx)

    # 5. Pure-MLX training loop (0.25 * CE(q1) + 0.75 * CE(q2), 2-row unembed, per-visit mx.checkpoint).
    def loss_and_aux(params: dict, h_emb, p_idx, tgts):
        lg = runner.forward_logits_at(h_emb, p_idx, params)
        ce = nn.losses.cross_entropy(lg, tgts, reduction="none")
        loss = tlp.LOSS_WEIGHT_Q1 * ce[0] + tlp.LOSS_WEIGHT_Q2 * ce[1]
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

        lr_now = tlp.cosine_warmup_lr(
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
        pk_gb = tlp._peak_mem_gb(mx)

        assert math.isfinite(loss_f) and math.isfinite(gn_f), (
            f"non-finite value at step {step}: loss={loss_f}, grad_norm={gn_f}"
        )
        history.append(
            dict(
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
        )
        print(
            f"[lora_reread step {step + 1:2d}/{steps}] seq={seq['seq_idx']:2d}({seq['direction'][0]} d={seq['depth']}) "
            f"lr={lr_now:.2e} loss={loss_f:.4f} (q1={ce_q1_f:.3f}, q2={ce_q2_f:.3f}) "
            f"q2_acc={q2_ok} gnorm={gn_f:.3e} {step_s:.2f}s peak={pk_gb:.2f}GB",
            flush=True,
        )
        del grads, clipped_grads, h_emb, p_idx, tgts, loss_val, ce_q1, ce_q2, q1_pred, q2_pred, grad_norm

    total_train_s = time.perf_counter() - t_train0
    train_peak_gb = tlp._peak_mem_gb(mx)

    # Evaluate final unmerged FP32 LoRA logits on seq0 before folding.
    lg_fp32_final0 = runner.forward_logits_at(h_embed0, pos_idx0, lora_params)
    ce_final0 = nn.losses.cross_entropy(lg_fp32_final0, targets0, reduction="none")
    loss_final0 = tlp.LOSS_WEIGHT_Q1 * ce_final0[0] + tlp.LOSS_WEIGHT_Q2 * ce_final0[1]
    mx.eval(lg_fp32_final0, loss_final0)
    logits_fp32_final0_np = np.array(lg_fp32_final0, dtype=np.float32)
    step0_eval_loss_after_train = float(loss_final0)
    del lg_fp32_final0, ce_final0, loss_final0

    # 6. Fold LoRA deltas into BF16-rounded tensors in RAM + record per-matrix weight_delta_stats.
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
        f"[lora_reread] merged {len(targets)} matrices: max|dW_f32|={max_abs_delta_f32:.3e}, "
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
    tlp._clear_mlx_cache(mx)
    print(f"[lora_reread] freed training state | active={tlp._active_mem_gb(mx):.2f} GB", flush=True)

    # 8. Construct binkle.Batched via probe_reread.MlxRereadBackend, patch merged BF16 weights in RAM,
    #    and run the full 30-arm surgical circuit probe on unseen pilot colors & bosses.
    t_probe0 = time.perf_counter()
    be = reread_mod.MlxRereadBackend(mode, str(weights_dir))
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
        probe_results_by_w[w] = reread_mod.measure_reread_checkpoint(
            be, eval_pairs_by_w[w], eval_packed_by_w[w], spec
        )
        print(
            f"[lora_reread probe] {mode} {w} ({pilot_n} pairs, {len(reread_mod.ARM_NAMES)} arms) "
            f"done in {time.perf_counter() - t_w:.1f}s",
            flush=True,
        )
    probe_prov = dict(be.prov)
    be.close()
    probe_s = time.perf_counter() - t_probe0

    # 9. Write probe_reread_{colors,bosses}_{mode}.npz shards + train_log.json and self-verify immediately.
    train_script_sha = tlp.sha256_file(Path(__file__).resolve())
    written_shards: list[Path] = []
    shard_meta: dict[str, dict[str, Any]] = {}
    for w in eval_wordings:
        dest = reread_mod.save_reread_shard(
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
                lora_train_seed=tlp.TRAIN_SEED,
                lora_train_wording=tlp.TRAIN_WORDING,
                lora_n_params=int(trainable_info["n_params"]),
                lora_merged_weights_sha256=merged_weights_sha256,
                train_script_sha256=train_script_sha,
            ),
        )
        written_shards.append(dest)
        shard_meta[w] = dict(file=dest.name, bytes=dest.stat().st_size, sha256=tlp.sha256_file(dest))

    # Immediate fail-closed verification of all 6 conservation laws on written shards.
    ok_v, rep_v = reread_mod.verify_reread_set(written_shards, spec, n_boot=200)
    assert ok_v, f"emitted probe_reread shards failed verification: {rep_v['per_shard_errors']} {rep_v['set_errors']}"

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
        schema=TRAIN_REREAD_SCHEMA,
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
            loss_weights=dict(q1=tlp.LOSS_WEIGHT_Q1, q2=tlp.LOSS_WEIGHT_Q2),
            bias_correction=True,
            batch_size=1,
            init_seed=tlp.LORA_INIT_SEED,
        ),
        trainable=trainable_info,
        dataset=dict(
            train_seed=tlp.TRAIN_SEED,
            train_wording=tlp.TRAIN_WORDING,
            n_train_pairs=tlp.TRAIN_PAIRS,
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
            probe_schema=reread_mod.SCHEMA,
            split="pilot",
            wordings=eval_wordings,
            n_arms=len(reread_mod.ARM_NAMES),
            probe_s=round(probe_s, 3),
            shards=shard_meta,
        ),
        provenance=dict(
            spec_sha256=pairs_mod.spec_sha256(spec),
            train_script_sha256=train_script_sha,
            train_lora_probe_sha256=tlp.sha256_file(Path(tlp.__file__).resolve()),
            probe_reread_script_sha256=tlp.sha256_file(Path(reread_mod.__file__).resolve()),
            pairs_sha256=tlp.sha256_file(Path(pairs_mod.__file__).resolve()),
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
        f"[lora_reread] DONE mode={mode} total_bytes={total_bytes} elapsed={train_log['total_elapsed_s']:.1f}s",
        flush=True,
    )


# --------------------------------------------------------------------------- Pure-CPU Selftest Backend
class ToyDifferentiableRereadBackend(tlp.ToyDifferentiableLoopedBackend):
    """Extends `ToyDifferentiableLoopedBackend` with `probe_reread.py`'s exact 30-arm surgical interface
    (Visit-30 entry vs AttnRes bank, 3A/3B/Coda stage lattice, h35 3B vs Coda split, and 5-state
    `out_query` AttnRes `fw`) while reusing 100% of its analytical VJP, message bank, and scorer."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        rng = np.random.default_rng(7711)
        D = self.D
        self.out_query = (rng.normal(size=(D,)) * 1.1).astype(np.float32)
        self.out_norm = (1.0 + 0.05 * rng.normal(size=(D,))).astype(np.float32)
        self.Wq_cd = (rng.normal(size=(D, D)) * 0.28).astype(np.float32)
        self.Wk_cd = (rng.normal(size=(D, D)) * 0.28).astype(np.float32)
        self.Wv_cd = (0.80 * np.eye(D) + rng.normal(size=(D, D)) * 0.08).astype(np.float32)
        self.prov["fw_runner_parity"] = 0.0

    def clone_with_weights(self, ckpt_name: str, new_W: dict[str, np.ndarray]) -> "ToyDifferentiableRereadBackend":
        out = ToyDifferentiableRereadBackend.__new__(ToyDifferentiableRereadBackend)
        out.__dict__.update(self.__dict__)
        out.ckpt_name = ckpt_name
        out.W = {k: v.copy() for k, v in new_W.items()}
        out.prov = dict(self.prov, name=ckpt_name)
        return out

    def _attnres_5(self, states: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        bank, _ = tlp._rms_fwd(np.stack(states, axis=-2))  # [N, 5, D]
        w = tlp._softmax_np((bank @ self.out_query) * np.float32(self.D ** -0.5), axis=-1)  # [N, 5]
        mixed = (w[..., None] * bank).sum(axis=-2).astype(np.float32)
        return mixed, w

    def _coda_causal_attn(self, x_bt: np.ndarray) -> np.ndarray:
        B, T, D = x_bt.shape
        q = (x_bt @ self.Wq_cd).astype(np.float32)
        k = (x_bt @ self.Wk_cd).astype(np.float32)
        v = (x_bt @ self.Wv_cd).astype(np.float32)
        scores = np.matmul(q, np.swapaxes(k, -1, -2)) * np.float32(D ** -0.5)
        tril = np.tril(np.ones((T, T), dtype=np.bool_))
        scores = np.where(tril[None, :, :], scores, np.float32(-1e9))
        p = tlp._softmax_np(scores, axis=-1)
        return np.matmul(p, v).astype(np.float32)

    def _run_v30(self, emb_v30: np.ndarray, h5_v30: np.ndarray, msgs, B: int, T: int) -> np.ndarray:
        h6, _ = self._half_fwd(0, emb_v30, h5_v30, h5_v30, msgs, B, T)
        return h6

    def _run_3a_rest(
        self, emb_bank: np.ndarray, h5_bank: np.ndarray, h6: np.ndarray, msgs, B: int, T: int
    ) -> np.ndarray:
        h35, _ = self._half_fwd(0, emb_bank, h5_bank, h6, msgs, B, T)
        return h35

    def run_3a_split(self, h5_v30, emb_v30, emb_3a_bank, h5_3a_bank, m3_own, B: int, T: int, h6_cached=None):
        h6 = self._run_v30(emb_v30, h5_v30, m3_own, B, T) if h6_cached is None else h6_cached
        return self._run_3a_rest(emb_3a_bank, h5_3a_bank, h6, m3_own, B, T)

    def run_3b(self, emb_3b, h5_3b, h35_3b, m3_own, B: int, T: int, partner_idx=None, partner_m3: bool = False):
        if partner_m3:
            assert partner_idx is not None
            m_use = m3_own.reshape(B, T, 12, 4, self.D)[partner_idx].reshape(B * T, 12, 4, self.D)
        else:
            m_use = m3_own
        h41, _ = self._half_fwd(1, emb_3b, h5_3b, h35_3b, m_use, B, T)
        return h41

    def run_coda(self, emb_coda, h5_coda, h35_coda, h41, B: int, T: int):
        emb_bt = emb_coda.reshape(B, T, self.D)
        h5_bt = h5_coda.reshape(B, T, self.D)
        h35_bt = h35_coda.reshape(B, T, self.D)
        h41_bt = h41.reshape(B, T, self.D)
        attn_in = (0.40 * h41_bt + 0.25 * h35_bt + 0.20 * h5_bt + 0.15 * emb_bt).astype(np.float32)
        ctx = self._coda_causal_attn(attn_in)
        h47 = (
            0.45 * h41_bt + 0.25 * ctx + 0.18 * h35_bt + 0.08 * h5_bt + 0.04 * emb_bt
        ).reshape(B * T, self.D).astype(np.float32)
        fin_raw, fw = self._attnres_5([emb_coda, h5_coda, h35_coda, h41, h47])
        fin_rms, _ = tlp._rms_fwd(fin_raw)
        y = (fin_rms * self.out_norm).astype(np.float32)
        return y, fw

    def prefix_through_pass3(self, seqs: list[list[int]]) -> dict:
        B, T = len(seqs), len(seqs[0])
        emb, h5 = self._preloop(seqs)
        h6_p1 = self._run_v30(emb, h5, None, B, T)
        h11 = self._run_3a_rest(emb, h5, h6_p1, None, B, T)
        h17 = self.run_3b(emb, h5, h11, None, B, T)
        fin_p1, fw_p1 = self.run_coda(emb, h5, h11, h17, B, T)
        m2 = self.compute_messages(h11, h17)

        h6_p2 = self._run_v30(emb, h5, m2, B, T)
        h23 = self._run_3a_rest(emb, h5, h6_p2, m2, B, T)
        h29 = self.run_3b(emb, h5, h23, m2, B, T)
        fin_p2, fw_p2 = self.run_coda(emb, h5, h23, h29, B, T)
        m3 = self.compute_messages(h23, h29)

        h6_nat = self._run_v30(emb, h5, m3, B, T)
        h35_nat = self._run_3a_rest(emb, h5, h6_nat, m3, B, T)
        h41_nat = self.run_3b(emb, h5, h35_nat, m3, B, T)
        fin_p3, fw_p3 = self.run_coda(emb, h5, h35_nat, h41_nat, B, T)
        return dict(
            B=B, T=T, emb=emb, h5=h5, h6_nat=h6_nat, m3=m3,
            h35_nat=h35_nat, h41_nat=h41_nat,
            fin_p1=fin_p1, fw_p1=fw_p1,
            fin_p2=fin_p2, fw_p2=fw_p2,
            fin_p3=fin_p3, fw_p3=fw_p3,
        )

    def swap_state_partners(self, x: np.ndarray, partner_idx: np.ndarray, B: int, T: int) -> np.ndarray:
        return x.reshape(B, T, self.D)[partner_idx].reshape(B * T, self.D).copy()

    def run_pass3_full(
        self, emb_in, h5_in, m3_own, B: int, T: int, partner_idx=None, self_patch_m3: bool = False
    ):
        m_use = m3_own
        if self_patch_m3:
            m_bt = m3_own.reshape(B, T, 12, 4, self.D)
            m_use = np.stack([m_bt[:, :, :, c, :] for c in range(4)], axis=3).reshape(B * T, 12, 4, self.D)
        h35 = self.run_3a_split(h5_in, emb_in, emb_in, h5_in, m_use, B, T)
        h41 = self.run_3b(emb_in, h5_in, h35, m_use, B, T)
        return self.run_coda(emb_in, h5_in, h35, h41, B, T)

    def run_pass3_from_h35(self, cache: dict, h35_patched):
        B, T = cache["B"], cache["T"]
        emb, h5, m3_own = cache["emb"], cache["h5"], cache["m3"]
        h41 = self.run_3b(emb, h5, h35_patched, m3_own, B, T)
        return self.run_coda(emb, h5, h35_patched, h41, B, T)

    def extract_q2_hidden_and_fw(self, fin: np.ndarray, fw: np.ndarray, q2_pos: np.ndarray, T: int):
        B = len(q2_pos)
        at = np.array([r * T + int(q2_pos[r]) for r in range(B)], dtype=np.int32)
        return fin[at].copy(), fw[at].astype(np.float32).copy()


def selftest() -> dict[str, Any]:
    """Pure-CPU end-to-end selftest (ZERO MLX / ZERO GPU):
    1. Verifies Inkling trainable parameter counts, LR schedule, and disjoint training-seed guard.
    2. Verifies analytical VJP vs finite differences on ToyDifferentiableRereadBackend for BOTH modes.
    3. Trains BOTH attn_middle and ctrl_middle with AdamW + warmup/cosine LR + grad clip on colors,
       asserting step-0 exact 0.00e+00 parity, strict loss decrease, nonzero BF16 merge, and full
       per-matrix `weight_delta_stats`.
    4. Runs the exact 30-arm `probe_reread.py` circuit probe on pilot `colors` and `bosses`, emits
       `probe_reread_{colors,bosses}_{mode}.npz` + `train_log.json`, and verifies ALL shards pass
       `probe_reread.verify_reread_set` with ALL 6/6 pairwise conservation laws == 0.00e+00 (both
       `lp` and `fw`) and `fw_sum_err <= 1e-6`!
    """
    t0 = time.perf_counter()
    spec = pairs_mod.load_spec()
    passages = pairs_mod._import_passages()
    wt = pairs_mod.WordTokenizer.from_wordings(passages.WORDINGS)
    eot = int(spec["eotTokenId"])
    max_seq = int(spec["gates"]["maxSeqLen"])
    pilot_n = int(spec["splits"]["pilot"])
    eval_wordings = list(spec["wordings"]["dev"])

    # 1. Shared parameter counts, LR schedule, and disjoint-seed checks
    attn_info = tlp.lora_param_summary("attn_middle")
    ctrl_info = tlp.lora_param_summary("ctrl_middle")
    assert attn_info["n_matrices"] == 24 and attn_info["n_params"] == 2_064_384, attn_info
    assert ctrl_info["n_matrices"] == 144 and ctrl_info["n_params"] == 7_225_344, ctrl_info

    _, train_seqs, disjoint_wt = tlp.build_training_sequences(wt.encode_ids, spec, wordings_map=passages.WORDINGS)
    assert disjoint_wt["seq_overlap"] == 0 and disjoint_wt["text_overlap"] == 0 and disjoint_wt["body_overlap"] == 0

    leak_caught = False
    try:
        tlp.build_training_sequences(
            wt.encode_ids, spec, train_seed=spec["seed"], wordings_map=passages.WORDINGS
        )
    except AssertionError:
        leak_caught = True
    assert leak_caught, "disjointness guard failed to catch spec.seed reuse!"

    # Pack pilot eval sets once (identical across attn_middle and ctrl_middle).
    eval_pairs_by_w = {
        w: pairs_mod.generate_pairs(wt.encode_ids, w, pilot_n, spec, wordings_map=passages.WORDINGS)
        for w in eval_wordings
    }
    eval_packed_by_w = {w: reread_mod.pack_pairs_with_eot(rows, eot, max_seq) for w, rows in eval_pairs_by_w.items()}

    # 2. Train, BF16-merge with per-matrix weight_delta_stats, 30-arm probe, and verify BOTH modes on pure CPU.
    base_toy = ToyDifferentiableRereadBackend("base", wt, passages.WORDINGS, seed=2026)
    base_probe_colors = reread_mod.measure_reread_checkpoint(
        base_toy, eval_pairs_by_w[eval_wordings[0]], eval_packed_by_w[eval_wordings[0]], spec
    )

    mode_reports: dict[str, Any] = {}
    toy_steps = 16
    toy_scale = 2.0

    with tempfile.TemporaryDirectory() as td:
        out_root = Path(td)
        mode_dirs: list[Path] = []

        for mode in ("attn_middle", "ctrl_middle"):
            fd_err = tlp._check_toy_grad_fd(base_toy, train_seqs[0], mode, toy_scale)
            params = base_toy.init_toy_lora(mode, rank=4, seed=42)

            # Step-0 exact parity check (B == 0 -> exact 0.00e+00 diff vs unmodified base).
            _, aux0_base, _ = base_toy.forward_and_grad_seq(train_seqs[0], {}, toy_scale, compute_grad=False)
            _, aux0_lora, _ = base_toy.forward_and_grad_seq(train_seqs[0], params, toy_scale, compute_grad=False)
            step0_diff = float(np.max(np.abs(aux0_lora["logits"] - aux0_base["logits"])))
            assert step0_diff == 0.0, f"{mode} step-0 B=0 parity failed: {step0_diff}"

            eval_subset = train_seqs[:8]
            pre_loss = float(
                np.mean([base_toy.forward_and_grad_seq(s, params, toy_scale, compute_grad=False)[0] for s in eval_subset])
            )

            opt_state: dict[str, Any] = {}
            toy_lr = 4e-2 if mode == "attn_middle" else 6e-2
            history = []
            for s in range(toy_steps):
                seq = eval_subset[s % len(eval_subset)]
                lr_s = tlp.cosine_warmup_lr(s, toy_steps, toy_lr, warmup_steps=4, min_lr_ratio=0.1)
                loss_s, aux_s, grads_s = base_toy.forward_and_grad_seq(seq, params, toy_scale, compute_grad=True)
                gn_s = tlp._numpy_adamw_step(params, grads_s, opt_state, lr=lr_s, weight_decay=0.01, grad_clip=1.0)
                assert math.isfinite(loss_s) and math.isfinite(gn_s)
                history.append(
                    dict(step=s, loss=loss_s, q2_acc=aux_s["q2_acc"], grad_norm=gn_s, step_s=0.001, peak_gb=0.01)
                )

            post_loss = float(
                np.mean([base_toy.forward_and_grad_seq(s, params, toy_scale, compute_grad=False)[0] for s in eval_subset])
            )
            assert post_loss < pre_loss, f"{mode} training loss did not decrease: {pre_loss:.4f} -> {post_loss:.4f}"

            # BF16-rounded merge + exact per-matrix weight_delta_stats.
            merged_W = {k: v.copy() for k, v in base_toy.W.items()}
            toy_targets = base_toy.toy_lora_targets(mode)
            max_d_f32 = 0.0
            max_d_bf16 = 0.0
            total_delta_sq = 0.0
            changed_fracs: list[float] = []
            weight_delta_stats: list[dict[str, Any]] = []
            for name in toy_targets:
                w_orig = merged_W[name]
                delta = (np.float32(toy_scale) * (params[f"{name}.B"] @ params[f"{name}.A"])).astype(np.float32)
                w_m = tlp.bf16_round_np(w_orig + delta)
                d_f32_max = float(np.max(np.abs(delta)))
                d_bf16_max = float(np.max(np.abs(w_m - w_orig)))
                d_l2 = float(np.linalg.norm(delta))
                ch_frac = float(np.mean((w_m != w_orig).astype(np.float32)))
                max_d_f32 = max(max_d_f32, d_f32_max)
                max_d_bf16 = max(max_d_bf16, d_bf16_max)
                total_delta_sq += d_l2 * d_l2
                changed_fracs.append(ch_frac)
                h_prefix, suffix = name.split(".", 1)
                layer_idx = 6 if h_prefix == "h0" else 17
                weight_delta_stats.append(
                    dict(
                        layer=layer_idx,
                        suffix=suffix,
                        is_full_attn=(layer_idx % 6 == 5),
                        d_l2=round(d_l2, 6),
                        d_f32_max=d_f32_max,
                        d_bf16_max=d_bf16_max,
                        bf16_changed_frac=round(ch_frac, 6),
                    )
                )
                merged_W[name] = w_m

            assert len(weight_delta_stats) == len(toy_targets) and len(weight_delta_stats) > 0
            assert all(
                math.isfinite(st["d_l2"]) and math.isfinite(st["d_f32_max"]) and 0.0 <= st["bf16_changed_frac"] <= 1.0
                for st in weight_delta_stats
            )
            assert max_d_f32 > 0.0 and max_d_bf16 > 0.0, f"{mode} zero weight change after BF16 merge!"

            merged_be = base_toy.clone_with_weights(mode, merged_W)
            merged_be.prov["lora_mode"] = mode
            _, aux_m, _ = merged_be.forward_and_grad_seq(train_seqs[0], {}, toy_scale, compute_grad=False)
            logit_shift = float(np.max(np.abs(aux_m["logits"] - aux0_base["logits"])))
            assert logit_shift > 0.0, f"{mode} merged logits identical to base!"

            # Run exact 30-arm probe_reread.py engine on BOTH pilot colors and pilot bosses.
            mdir = out_root / mode
            mdir.mkdir(parents=True, exist_ok=True)
            mode_dirs.append(mdir)
            shard_sizes: dict[str, int] = {}
            probe_shift_vs_base = 0.0
            fw_shift_111 = 0.0

            for w in eval_wordings:
                res = reread_mod.measure_reread_checkpoint(
                    merged_be, eval_pairs_by_w[w], eval_packed_by_w[w], spec
                )
                if w == eval_wordings[0]:
                    probe_shift_vs_base = float(np.max(np.abs(res["arm_lp"] - base_probe_colors["arm_lp"])))
                    assert probe_shift_vs_base > 0.0, f"{mode} 30-arm probe output identical to base!"
                    nat_p3 = res["pass_lp"][:, :, 2, :]
                    nat_fw = res["pass_fw"][:, :, 2, :]
                    for aname in (
                        "pre_emb_fact_only",
                        "pre_h5_fact_only",
                        "pre_h5_entry_v30_only",
                        "pre_h5_bank_only",
                        "pre_fact_3a_only",
                        "pre_fact_3b_only",
                        "pre_fact_coda_only",
                        "pre_fact_f0_only",
                        "pre_fact_f1_only",
                        "h35_011_3b_only",
                        "h35_011_coda_only",
                        "h35_111_3b_only",
                        "h35_111_coda_only",
                    ):
                        eff = float(np.max(np.abs(res["arm_lp"][:, :, reread_mod.ARM_INDEX[aname], :] - nat_p3)))
                        assert eff > 1e-4, f"{mode} arm {aname!r} unwired/zero-effect ({eff:.3e})"
                    fw_shift_111 = float(
                        np.max(np.abs(res["arm_fw"][:, :, reread_mod.ARM_INDEX["h35_111"], :] - nat_fw))
                    )
                    assert fw_shift_111 > 1e-4, f"{mode} out_query fw did not shift under h35_111 ({fw_shift_111:.3e})"

                dest = reread_mod.save_reread_shard(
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

            # Write train_log.json (with per-matrix weight_delta_stats) next to shards.
            (mdir / "train_log.json").write_text(
                json.dumps(
                    dict(
                        schema=TRAIN_REREAD_SCHEMA,
                        mode=mode,
                        history=history,
                        merge=dict(
                            n_matrices_merged=len(toy_targets),
                            max_abs_delta_f32=max_d_f32,
                            max_abs_delta_bf16=max_d_bf16,
                            mean_bf16_changed_frac=float(np.mean(changed_fracs)),
                            total_delta_l2_norm=math.sqrt(total_delta_sq),
                            weight_delta_stats=weight_delta_stats,
                        ),
                    ),
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

            mode_reports[mode] = dict(
                vjp_fd_max_err=round(fd_err, 6),
                step0_parity_diff=step0_diff,
                pre_loss=round(pre_loss, 5),
                post_loss=round(post_loss, 5),
                loss_delta=round(post_loss - pre_loss, 5),
                n_weight_delta_stats=len(weight_delta_stats),
                max_delta_f32=round(max_d_f32, 6),
                max_delta_bf16=round(max_d_bf16, 6),
                post_merge_logit_shift=round(logit_shift, 5),
                probe_reread_shift_vs_base=round(probe_shift_vs_base, 5),
                fw_shift_h35_111=round(fw_shift_111, 5),
                shards=shard_sizes,
            )

        # 3. Verify ALL 4 emitted shards via probe_reread.verify_reread_set!
        shards = reread_mod.collect_shard_paths(mode_dirs)
        assert len(shards) == 4, f"expected 4 shards (2 modes x 2 wordings), got {[p.name for p in shards]}"
        ok, rep = reread_mod.verify_reread_set(shards, spec, n_boot=200)
        assert ok, f"probe_reread --verify failed: {rep['per_shard_errors']} {rep['set_errors']}"

        conservation: dict[str, dict[str, float]] = {}
        for key, summ in rep["summaries"]:
            tbl = reread_mod.format_summary_table(key, summ)
            assert "Coda out_query AttnRes mean weights" in tbl
            for cname, crep in summ["checkpoints"].items():
                assert cname in ("attn_middle", "ctrl_middle")
                cons = crep["conservation"]
                conservation[f"{key}:{cname}"] = cons
                for law in PAIRWISE_CONSERVATION_KEYS:
                    assert cons[law] == 0.0, f"conservation law {law} non-zero in {key}:{cname}: {cons[law]:.3e}"
                assert cons["fw_sum_err"] <= 1e-6, (
                    f"fw_sum_err too large in {key}:{cname}: {cons['fw_sum_err']:.3e}"
                )

    return dict(
        passed=True,
        elapsed_sec=round(time.perf_counter() - t0, 3),
        trainable_params=dict(attn_middle=attn_info, ctrl_middle=ctrl_info),
        disjoint_wordtok=disjoint_wt,
        disjoint_leak_guard_caught=leak_caught,
        modes=mode_reports,
        verify_shards_count=len(shards),
        verify_passed=ok,
        conservation_laws=conservation,
    )


def main(argv: list[str]) -> None:
    if "--selftest" in argv:
        info = selftest()
        print("train_lora_reread selftest ok:", json.dumps(info, indent=2))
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
        assert pos, "usage: train_lora_reread.py --verify [--spec SPEC.json] PATH [PATH...]"
        spec = pairs_mod.load_spec(spec_path)
        shards = reread_mod.collect_shard_paths(pos)
        assert shards, f"no .npz shards found under {pos}"
        ok, rep = reread_mod.verify_reread_set(shards, spec, n_boot=1000)
        for key, summ in rep["summaries"]:
            errs = rep["per_shard_errors"].get(key)
            if errs:
                print(f"FAIL {key}: {errs}")
            else:
                print(reread_mod.format_summary_table(key, summ))
        if rep["set_errors"]:
            print("FAIL SET:", rep["set_errors"])
        sys.exit(0 if ok else 1)

    assert len(pos) in (1, 2), "usage: train_lora_reread.py [--spec SPEC.json] <mode> [steps]"
    mode = pos[0]
    steps = int(pos[1]) if len(pos) == 2 else tlp.DEFAULT_STEPS
    run_real(mode, steps, spec_path=spec_path)


if __name__ == "__main__":
    main(sys.argv[1:])
