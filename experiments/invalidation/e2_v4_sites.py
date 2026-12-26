#!/usr/bin/env python3
"""E2 v4 storage sites: one Inkling-2-Mini-Base job per adapter site, on the same training packs as r1664.

  e2_v4_sites.py run ARM                  GPU job ($WEIGHTS, $OUT) for one arm of `ARMS`
  e2_v4_sites.py --verify OUT [ARM ...]   re-derive each OUT/ARM report from raw arrays and pick a site (CPU, NumPy only)
  e2_v4_sites.py --selftest [PART ...]    CPU only, never imports MLX; parts: analysis sim classes toy

r1664 trained `attn_middle` (wq_du + wo_ud, L6..17) and stopped at epoch 16 with 0.08 nats of entity information. That
doesn't show the site is full: information was still rising, and r1663 learned no faster with no KL term at all. So every
arm here trains on byte-identical packs with r1664's schedule, and without the epoch-16 stop. Only the adapter changes:

  wv_middle       LoRA on wv_dv + wo_ud, L6..17. The pre-declared swap; rank, scale, LR and wo_ud's init are r1664's.
  mlp_par_middle  B(SiLU(3 A x)) added to the frozen MoE output, L6..17, so it runs in all three passes.
  mlp_par_coda    The same adapter in L18..23, so it runs once, after the loop.

Steps: (1) step-0 identity with Base, parity against an unoptimized reference, isolation, timing; (2) training; (3) Base on
the context_only prompts, the depth-0 grid at the final epoch, and stored facts, bare questions and prose at every
checkpoint. As in `e2_v4_cal`, `run` stores raw arrays and `derive_report` computes every number and verdict from them.
"""
from __future__ import annotations

import copy
import dataclasses
import gc
import hashlib
import json
import math
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import e2_check  # noqa: E402
import e2_facts  # noqa: E402
import e2_run  # noqa: E402
import e2_v4_cal as cal  # noqa: E402
import pairs as pairs_mod  # noqa: E402
import train_lora_probe as tlp  # noqa: E402

SCHEMA = "invalidation-e2v4-sites/1"
TEMPLATE = "update_moved"  # r1664's step 2 selected it
WQ, WV, WO, PAR = "attn.wq_du.weight", "attn.wv_dv.weight", "attn.wo_ud.weight", "mlp.par"
D_MODEL = 2304
SHAPES = {WV: (1024, D_MODEL), WO: (D_MODEL, 3072), PAR: (D_MODEL, D_MODEL)}

# r1664, for matched-epoch comparison. Equal packs mean equal batches, order and anchors, not just the same recipe.
R1664_PACKS_SHA256 = "080bcbec8a084e9af0c57d39ef49a029afb42c7983c217d50e055bcf4f516421"
R1664_ENTITY_INFO = {"8": -0.0108, "16": 0.0839}
EVAL_S_PER_PROMPT, PROSE_S = 0.142, 12.5  # r1664 step 2, used only to reserve evaluation time

# The evaluator must reproduce the trainer's own answers: median over facts of the largest log-prob gap, in nats. The MLP
# is evaluated exactly. A LoRA is folded into BF16 weights, as in every earlier run, and that rounding is part of the arm.
BRIDGE_TOL = dict(lora=0.5, mlp=0.02)
LEARNING_MIN_GAIN = 0.15  # nats from epoch 16 to 24, where the LR is still constant
# KL limits learning if its gradient opposes CE's at half its size, or outweighs it: every step is clipped, so a larger KL
# gradient takes most of the step even when it is orthogonal.
KL_BOUND_RATIO, KL_BOUND_COS, KL_DOMINATES_RATIO = 0.5, -0.5, 1.0


# --------------------------------------------------------------------------- Arms
@dataclasses.dataclass(frozen=True)
class Arm:
    name: str
    kind: str  # "lora": folded into BF16 weights for evaluation. "mlp": evaluated as the exact FP32 adapter.
    layers: tuple[int, ...]
    rank: int
    alpha: float  # output scale is alpha / rank
    in_gain: float = 1.0

    @property
    def targets(self) -> list[tuple[int, str, tuple[int, int]]]:
        return [(i, n, SHAPES[n]) for i in self.layers for n in ((WV, WO) if self.kind == "lora" else (PAR,))]


# MLP width: 128 hidden units exceed the 112 facts, so one layer's output matrix can fit every fact over fixed features.
# Input gain 3: mlp_in has rms 0.4 to 1.1 in L6..20, so 3 A x has a spread of 1 to 3 and SiLU is clearly nonlinear.
# Output scale 2: on real mlp_in keys of the 112 facts, a one-layer simulation stores all of them by epoch 24 whether the
# key is the entity token or the final token. Both MLP arms share these values, so they differ only in where they sit.
ARMS: dict[str, Arm] = {a.name: a for a in (
    Arm("wv_middle", "lora", tuple(tlp.MIDDLE_LAYERS), 16, 32.0),
    Arm("mlp_par_middle", "mlp", tuple(tlp.MIDDLE_LAYERS), 128, 256.0, 3.0),
    Arm("mlp_par_coda", "mlp", tuple(tlp.CODA_LAYERS), 128, 256.0, 3.0),
)}


def arm_cal(arm: Arm) -> cal.Cal:
    """r1664's constants with this arm's rank and scale. Epochs count from 1, so stopping at epoch 0 never happens."""
    return dataclasses.replace(cal.CAL, rank=arm.rank, alpha=arm.alpha, early_stop_epoch=0)


def plan_sha256(arm: Arm, c: cal.Cal) -> str:
    payload = dict(arm=dataclasses.asdict(arm), cal=dataclasses.asdict(c), template=TEMPLATE, packs=R1664_PACKS_SHA256,
                   rules=[BRIDGE_TOL[arm.kind], LEARNING_MIN_GAIN, KL_BOUND_RATIO, KL_BOUND_COS, KL_DOMINATES_RATIO])
    return pairs_mod.spec_sha256(json.loads(json.dumps(payload)))


def adapter_sha256(weights: dict[tuple[int, str], np.ndarray]) -> str:
    """Same byte layout as `e2_run._snapshot_lora_bf16`, so either side of an evaluation can recompute it."""
    h = hashlib.sha256()
    for (layer, name), w in weights.items():
        h.update(f"L{layer}.{name}\0".encode())
        h.update(np.ascontiguousarray(w).tobytes())
    return h.hexdigest()


def mlp_par(xp, x, a, b, gain: float, scale: float):
    """B(SiLU(gain * A x)). `x` is the normalized MLP input; the result is added to the MoE output before its conv."""
    z = gain * (x @ a.T)
    return scale * ((z * xp.sigmoid(z)) @ b.T)


# --------------------------------------------------------------------------- Differentiable runners
def site_classes(arm: Arm, fast_base, ref_base, mx):
    """(fast, reference) segment-isolated runners with `arm`'s adapter.

    The parents keep their own forward loops and already pass four LoRA arrays per middle layer as explicit
    `mx.checkpoint` inputs. The adapter travels in those slots. Per-call state is bound on a shallow copy that is never
    changed afterwards, so a deferred checkpoint replay can't see another call's adapter.
    """
    coda = arm.kind == "mlp" and not set(arm.layers) & set(tlp.MIDDLE_LAYERS)
    assert arm.layers == tuple(tlp.CODA_LAYERS if coda else tlp.MIDDLE_LAYERS)
    slot_keys = [(WQ, "A"), (WQ, "B"), (WO, "A"), (WO, "B")]

    class Site:
        _mlp = None  # (A, B) of the layer being run
        _coda = None  # {layer: (A, B)}

        def _bind(self, **state):
            out = copy.copy(self)
            out.__dict__.update(state)
            return out

        def forward_final_hidden_seg(self, h_embed, seg_id, params):
            def pair(i, name):
                return tuple(params[tlp.lora_key(i, name, ab)] for ab in "AB")

            unused, slots = (mx.zeros((1, 1)),) * 2, {}
            for i in tlp.MIDDLE_LAYERS:
                vals = pair(i, WV) + pair(i, WO) if arm.kind == "lora" else (unused if coda else pair(i, PAR)) + unused
                slots.update({tlp.lora_key(i, n, ab): v for (n, ab), v in zip(slot_keys, vals)})
            run = self._bind(_coda={i: pair(i, PAR) for i in arm.layers} if coda else None)
            return super(Site, run).forward_final_hidden_seg(h_embed, seg_id, slots)

        def _layer_out_seg(self, i, h, blocks, msgs, slots, *masks):
            if arm.kind == "lora":
                return super()._layer_out_seg(i, h, blocks, msgs, slots, *masks)
            ab = (self._coda or {}).get(i) if coda else None if slots is None else (slots["wq_A"], slots["wq_B"])
            return super(Site, self._bind(_mlp=ab))._layer_out_seg(i, h, blocks, msgs, None, *masks)

        def _moe(self, i, w, x):
            y = super()._moe(i, w, x)
            return y if self._mlp is None else y + self._par(x, *self._mlp)

        def _make_ckpt_seg_no_msg(self, i, *masks):
            if not coda:
                return super()._make_ckpt_seg_no_msg(i, *masks)
            # mx.checkpoint differentiates only its explicit inputs, and the coda adapter is captured. These six layers
            # are also the only ones with a gradient, so keeping their activations is cheap.
            return lambda h, *blks: self._layer_out_seg(i, h, list(blks), None, None, *masks)

    class FastSite(Site, fast_base):
        _dv = None  # the value adapter's output, added before the value conv

        def _par(self, x, a, b):
            return mlp_par(mx, x, a, b, arm.in_gain, self.scale)

        def _attention_seg(self, i, w, qx, kx, vx, slots, *masks):
            if slots is None:
                return super()._attention_seg(i, w, qx, kx, vx, None, *masks)
            run = self._bind(_dv=self.scale * ((vx @ slots["wq_A"].T) @ slots["wq_B"].T))
            no_q = dict(slots, wq_A=mx.zeros((1, qx.shape[1])), wq_B=mx.zeros((w[WQ].shape[0], 1)))
            return super(FastSite, run)._attention_seg(i, w, qx, kx, vx, no_q, *masks)

        def _with_dv(self, key, x):
            return x if self._dv is None or not key.startswith("attn.v_sconv") else x + self._dv

        def _sconv_seg_fast(self, i, key, x, same):
            return super()._sconv_seg_fast(i, key, self._with_dv(key, x), same)

        def _dconv_seg_fast(self, i, key, x, dyn, same):
            return super()._dconv_seg_fast(i, key, self._with_dv(key, x), dyn, same)

    class RefSite(Site, ref_base):
        """Written differently on purpose: LoRA is folded into the weights, as in evaluation, and the MLP is spelled out."""

        def _par(self, x, a, b):
            z = arm.in_gain * (a @ x.T)
            return (self.scale * (b @ (z / (1.0 + mx.exp(-z))))).T

        def _attention_seg(self, i, w, qx, kx, vx, slots, *masks):
            if slots is not None:
                w = dict(w)
                w[WV] = w[WV] + self.scale * (slots["wq_B"] @ slots["wq_A"])
                w[WO] = w[WO] + self.scale * (slots["wo_B"] @ slots["wo_A"])
            return super()._attention_seg(i, w, qx, kx, vx, None, *masks)

    return FastSite, RefSite


def _grad_split(g_ce: dict, g_kl: dict, dot) -> dict[str, float]:
    """Norms of the CE gradient and the weighted KL gradient, and their cosine. Opposed and equal means KL is the limit."""
    cc, kk, ck = dot(g_ce, g_ce), dot(g_kl, g_kl), dot(g_ce, g_kl)
    return dict(ce_norm=math.sqrt(cc), kl_norm=math.sqrt(kk), cos=ck / max(math.sqrt(cc * kk), 1e-30))


class SiteTrainer(cal.MlxTrainer):
    """`e2_v4_cal`'s trainer with an arm's adapter, a step-0 check against the unadapted runner, and gradient diagnostics."""

    def __init__(self, arm: Arm, plain: cal.MlxTrainer | None, *args):
        self.arm, self.plain, self.diag_packs = arm, plain, []
        super().__init__(*args)

    def reset(self) -> None:
        mx, rng = self.mx, np.random.default_rng(self.init_seed)
        self.targets, self.params = self.arm.targets, {}
        for layer, name, (d_out, d_in) in self.targets:
            # Same draws as r1664: wq_du and wv_dv have equal input widths, so wo_ud's init is bit-identical too.
            a = (rng.standard_normal((self.cal.rank, d_in)) / math.sqrt(d_in)).astype(np.float32)
            self.params[tlp.lora_key(layer, name, "A")] = mx.array(a)
            self.params[tlp.lora_key(layer, name, "B")] = mx.zeros((d_out, self.cal.rank), dtype=mx.float32)
        mx.eval(self.params)
        self.base_params = dict(self.params)
        self.optimizer = self.optim.AdamW(learning_rate=self.cal.lr, weight_decay=self.cal.weight_decay, bias_correction=True)

    def step0_delta(self, pack) -> float:
        """Largest difference between the new adapter with B = 0 and the unadapted runner. Must be exactly 0."""
        h, s = self._embed(pack["ids"])
        y = self.fast.forward_final_hidden_seg(h, s, self.base_params)
        y0 = self.plain.fast.forward_final_hidden_seg(h, s, self.plain.base_params)
        out = float(self.mx.max(self.mx.abs(y - y0)))
        self.plain = None
        return out

    def bleed(self, pack) -> dict[str, float]:
        """Isolation with a nonzero adapter. At B = 0 a leak through the adapter would be invisible."""
        mx, keep, rng = self.mx, self.base_params, np.random.default_rng(self.init_seed + 2)
        self.base_params = {k: mx.array((2e-3 * rng.standard_normal(tuple(v.shape))).astype(np.float32)) if k.endswith(".B")
                            else v for k, v in keep.items()}
        try:
            return super().bleed(pack)
        finally:
            self.base_params = keep

    def grad_split(self, pack) -> dict[str, float]:
        mx, inputs, fn = self.mx, self._inputs(pack), self._loss_fn(self.fast)
        parts = []
        for term, weight in ((1, 1.0), (2, self.cal.kl_weight)):
            g = mx.grad(lambda p, *a, t=term, w=weight: w * fn(p, *a)[t])(self.params, *inputs)
            mx.eval(g)
            parts.append(g)
        return _grad_split(*parts, lambda x, y: float(mx.sum(mx.stack([mx.sum(x[k] * y[k]) for k in x]))))

    def snapshot(self):
        split = [dict(anchor=p["anchor_kind"], **self.grad_split(p)) for p in self.diag_packs]
        if self.arm.kind == "lora":
            weights, sha, stats = super().snapshot()
            stats.pop("weight_delta_stats")
        else:
            weights = {(i, f"{PAR}.{ab}"): np.array(self.params[tlp.lora_key(i, PAR, ab)], dtype=np.float32)
                       for i in self.arm.layers for ab in "AB"}
            sha = adapter_sha256(weights)
            stats = dict(b_norm={str(i): float(np.linalg.norm(weights[(i, f"{PAR}.B")])) for i in self.arm.layers})
        return weights, sha, dict(stats, grad_split=split)


# --------------------------------------------------------------------------- Evaluator
class SiteBackend(e2_run.MlxE2Backend):
    """`MlxE2Backend` plus the exact FP32 parallel MLP, added where the trainer adds it: to the MoE output, before its conv."""

    def __init__(self, arm: Arm, weights_dir: str):
        super().__init__("base", weights_dir)
        self.arm, self.scale = arm, arm.alpha / arm.rank
        mx, scale, self.par = self.mx, self.scale, {}
        par = self.par
        if arm.kind == "mlp":
            class ParallelMlp(type(self.m)):
                def moe(self, i, w, x, cfg, rec=None, visit=None):
                    y = super().moe(i, w, x, cfg, rec, visit)
                    return y if i not in par else y + mlp_par(mx, x, *par[i], arm.in_gain, scale)

            self.m.__class__ = ParallelMlp

    def load_adapter(self, weights: dict[tuple[int, str], np.ndarray]) -> str:
        """Install one snapshot and return the hash of what the model now holds, read back from the device."""
        mx = self.mx
        if self.arm.kind == "lora":
            self.patch_lora_bf16_u16(weights)
            return adapter_sha256({(i, n): np.array(self.m.L[i][n].astype(mx.bfloat16).view(mx.uint16), dtype="<u2")
                                   for i, n in weights})
        self.par.clear()
        self.par.update({i: tuple(mx.array(weights[(i, f"{PAR}.{ab}")]) for ab in "AB") for i in self.arm.layers})
        mx.eval(list(self.par.values()))
        return adapter_sha256({(i, n): np.array(self.par[i]["AB".index(n[-1])], dtype=np.float32) for i, n in weights})

    def check_inkrun_parity(self, seq0: list[int]) -> float:
        """The unmodified `inkrun` forward with the MLP added through its public hooks, after the conv: the conv is linear."""
        if self.arm.kind == "lora":
            return super().check_inkrun_parity(seq0)
        mx, inkrun, state = self.mx, self.inkrun, {}
        ref = inkrun.Inkling.__new__(inkrun.Inkling)
        ref.__dict__.update({k: z for k, z in self.m.__dict__.items() if k not in ("held", "packed", "last", "route")})
        ref.hot = None

        def hook(tag, visit, x):
            if tag == "mlp_in":
                state["x"] = x
            i = inkrun.VISIT_LAYERS[visit] if tag == "mlp_out" else None
            if i not in self.par:
                return x
            a, b = self.par[i]
            z = self.arm.in_gain * (a @ state["x"].T)
            return x + inkrun.Inkling.sconv((self.scale * (b @ (z / (1.0 + mx.exp(-z))))).T, ref.L[i]["mlp_sconv.weight"])

        last = len(seq0) - 1
        want = ref.forward(seq0, logits="none", hook=hook)
        got, fw = self.forward_pass123_at([seq0], np.array([last], dtype=np.int32))
        diff, scale = mx.abs(want["final_h"][last] - got[2][0]), mx.abs(want["final_h"][last])
        worst, mean = float(diff.max() / scale.max()), float(diff.mean() / scale.mean())
        fw_worst = float(np.abs(np.array(want["final_w"][last, :, 0], dtype=np.float32) - fw[2, 0]).max())
        # Same limits as the parent: one tied expert may move the maximum, but not the mean.
        assert (worst < 1e-3 or (mean < 1e-3 and worst < 5e-2)) and fw_worst < 5e-2, (worst, mean, fw_worst)
        self.prov.update(runner_parity=worst, runner_parity_mean=mean, fw_runner_parity=fw_worst)
        self.clear_cache()
        return worst


class SitePlatform(cal.MlxPlatform):
    def __init__(self, arm: Arm, spec, c: cal.Cal, answer_tids, t0: float):
        super().__init__(spec, c, answer_tids, t0)
        self.arm = arm

    def open_trainer(self) -> SiteTrainer:
        plain = super().open_trainer()  # checks the pinned checkpoint and runner, then loads the experts
        import inkrun  # type: ignore

        fast, ref = site_classes(self.arm, type(plain.fast), type(plain.ref), plain.mx)
        return SiteTrainer(self.arm, plain, plain.mx, plain.optim, inkrun, plain.model, self.cal, self.answer_tids,
                           self.init_seed, plain.eot, fast, ref)

    def open_evaluator(self) -> SiteBackend:
        be = SiteBackend(self.arm, str(self.weights_dir))
        self.prov["evaluator"] = be.prov
        return be


# --------------------------------------------------------------------------- The job
def run_step1(tr, task: cal.Task, c: cal.Cal) -> dict[str, Any]:
    step0 = tr.step0_delta(task.packs[0])
    out = dict(cal.run_step1(tr, task, c), step0_abs=step0)
    return out if step0 == 0.0 else dict(out, passed=False, reason="step0_differs_from_base")


def bare_questions(task: cal.Task) -> dict[str, np.ndarray]:
    """The trainer's probe questions as single prompts, in probe order."""
    seqs = [p["ids"][s:q + 1] for p in task.probe_packs for s, q in zip(p["seg_starts"], p["pred_positions"])]
    lens = np.array([len(s) for s in seqs], dtype=np.int32)
    ids = np.full((len(seqs), int(lens.max())), -1, dtype=np.int32)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = s
    return dict(prompt_ids=ids, seq_lens=lens, pred_pos=lens - 1)


def run_site(plat, task: cal.Task, arm: Arm, c: cal.Cal, out_dir: Path, *, allow_small_n: bool = False) -> dict[str, Any]:
    """All three steps. Each step's evidence is on disk before the next one starts, and a crash still leaves a report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    assert allow_small_n or task.packs_sha256 == R1664_PACKS_SHA256, "the packs aren't r1664's, so epochs aren't comparable"
    meta = dict(schema=SCHEMA, arm=arm.name, plan_sha256=plan_sha256(arm, c), e2_spec_sha256=e2_facts.e2_spec_sha256(task.spec),
                fact_table_sha256=task.fact_table_sha256, script_sha256=e2_check.sha256_file(Path(__file__).resolve()),
                cal_script_sha256=e2_check.sha256_file(Path(cal.__file__).resolve()))
    log: dict[str, Any] = dict(
        meta, arm_config=dataclasses.asdict(arm), cal=dataclasses.asdict(c), packs_sha256=task.packs_sha256,
        n_params=sum(c.rank * (o + i) for _, _, (o, i) in arm.targets), steps_per_epoch=task.steps_per_epoch,
        template=TEMPLATE, prose_docs=task.prose["docs"], timeline={}, skipped=[], errors=[])

    def mark(stage: str) -> None:
        log["timeline"][stage] = round(plat.clock(), 2)
        log["provenance"] = plat.prov
        cal._save_json(out_dir / "site_log.json", log)
        print(f"[site {arm.name}] {stage} done at {plat.clock():.0f}s", flush=True)

    stage, tr, fit = "step1", None, None
    try:
        tr = plat.open_trainer()
        log["step1"] = run_step1(tr, task, c)
        mark("step1")
        if log["step1"]["passed"]:
            stage = "step2"
            fit = _train(plat, tr, task, c, out_dir, meta, log)
            mark("step2")
        tr.close()
        tr = None
        gc.collect()
        if fit is not None and fit["snapshots"]:
            stage = "step3"
            _evaluate(plat, task, c, out_dir, meta, log, mark, fit["snapshots"])
    except Exception:  # noqa: BLE001
        log["errors"].append(dict(stage=stage, traceback=traceback.format_exc()))
        print(log["errors"][-1]["traceback"], flush=True)
        if tr is not None:
            tr.close()
    log.setdefault("step1", dict(passed=False, reason="exception"))
    cal._save_json(out_dir / "site_log.json", log)
    report = derive_report(out_dir, task.spec, arm, c, allow_small_n=allow_small_n)
    cal._save_json(out_dir / "site_report.json", report)
    return report


def _train(plat, tr, task: cal.Task, c: cal.Cal, out_dir: Path, meta, log) -> dict[str, Any]:
    n_stored, n_ck = task.steps_per_epoch * c.facts_per_pack, len(c.ckpt_epochs)
    n_eval = task.main_grids[TEMPLATE]["seq_lens"].size + 3 * (len(task.facts) - n_stored) + (3 * n_ck + n_ck) * n_stored
    reserve = c.reload_s + n_eval * EVAL_S_PER_PROMPT + (n_ck + 1) * PROSE_S
    budget = min(c.train_cap_s, c.target_total_s - reserve - plat.clock())
    tr.reset()  # step 1's timing took real optimizer steps
    tr.diag_packs = [next(p for p in task.packs if p["fmt"] == "qa" and p["anchor_kind"] == k) for k in ("prose", "reading")]
    fit = cal.train(tr, task, c, plat.clock, budget, log["step1"]["timing"]["ms_per_tok"])
    hist, eps = fit["history"], sorted(fit["snapshots"])
    log["step2"] = dict(ran=bool(eps), stop_reason=fit["stop_reason"], final_epoch=fit["final_epoch"], budget_s=budget,
                        eval_reserve_s=reserve, train_s=fit["train_s"], steps=len(hist),
                        snapshots={str(e): dict(sha256=fit["snapshots"][e][1], **fit["snapshots"][e][2]) for e in eps})
    if not eps:
        return fit
    used = task.packs[:len(hist)]
    cal._save_npz(out_dir, "site_train.npz", dict(meta, stop_reason=fit["stop_reason"]), dict(
        {k: np.array([h[k] for h in hist], dtype=np.float32) for k in ("loss", "ce", "kl", "grad_norm", "lr", "acc", "step_s")},
        seq_len=np.array([p["seq_len"] for p in used], dtype=np.int32),
        anchor_idx=np.array([p["anchor_idx"] for p in used], dtype=np.int32),
        fact_idx=np.array([p["fact_indices"] for p in used], dtype=np.int32),
        distractor=np.array([p["distractor"] for p in used], dtype=np.bool_),
        target_idx=np.array([p["target_idx"] for p in used], dtype=np.int32),
        train_ans_lp=np.stack([h["ans_lp"] for h in hist]),
        probe_epochs=np.array(eps, dtype=np.int32), probe_ans_lp=np.stack([fit["probes"][e]["ans_lp"] for e in eps]),
        probe_fact_idx=np.array([i for p in task.probe_packs for i in p["fact_indices"]], dtype=np.int32),
        probe_target_idx=np.array([t for p in task.probe_packs for t in p["target_idx"]], dtype=np.int32)))
    return fit


def _evaluate(plat, task: cal.Task, c: cal.Cal, out_dir: Path, meta, log, mark, snaps) -> None:
    """Base first, because folding a LoRA changes the weights; then the final epoch, then earlier ones while time remains."""
    grid, bare, eps = task.main_grids[TEMPLATE], bare_questions(task), sorted(snaps)
    stored, other = (np.where(grid["fact_split"] == s)[0].astype(np.int32) for s in (cal.SPLIT_ID, 1 - cal.SPLIT_ID))
    ev = plat.open_evaluator()

    def measure(rows, r: int) -> dict[str, np.ndarray]:
        return e2_run.measure_e2_prompts(ev, *(grid[k][rows, r, :, 0] for k in ("prompt_ids", "seq_lens", "pred_pos")),
                                         grid["answer_tokens"])

    try:
        t0, n0 = plat.clock(), 3 * len(other)
        base = measure(other, 0)
        s_per_prompt = (plat.clock() - t0) / n0
        cal._save_npz(out_dir, "site_base.npz", meta, dict(
            base, fact_idx=other, answer_tokens=grid["answer_tokens"], v_old_idx=grid["v_old_idx"][other],
            v_new_idx=grid["v_new_idx"][other], prose_is_external=task.prose["is_external"], **ev.score_prose_corpus(task.prose)))
        mark("step3_base")
        for ep in reversed(eps):
            final = ep == eps[-1]
            n = (grid["seq_lens"].size if final else 3 * len(stored)) + len(bare["seq_lens"])
            if plat.clock() + n * s_per_prompt + PROSE_S > c.hard_stop_s:
                log["skipped"].append(dict(epoch=ep, at_s=round(plat.clock(), 1), reason="hard_stop"))
                continue
            weights, sha, _ = snaps.pop(ep)
            held = ev.load_adapter(weights)
            assert held == sha, f"epoch {ep}: the evaluator doesn't hold the trained adapter"
            ep_meta = dict(meta, epoch=ep, template=TEMPLATE, adapter_sha256=held)
            if final:
                res = e2_run.measure_e2_prompts(ev, grid["prompt_ids"], grid["seq_lens"], grid["pred_pos"],
                                                grid["answer_tokens"], check_parity=True)
                cal._save_npz(out_dir, "site_main.npz", ep_meta, dict(grid, **res))
                part = {k: v[stored, 1, :, 0] for k, v in res.items()}
            else:
                part = measure(stored, 1)
            q = e2_run.measure_e2_prompts(ev, bare["prompt_ids"], bare["seq_lens"], bare["pred_pos"], grid["answer_tokens"])
            cal._save_npz(out_dir, f"site_ckpt_ep{ep:02d}.npz", ep_meta, dict(
                part, fact_idx=stored, answer_tokens=grid["answer_tokens"], v_old_idx=grid["v_old_idx"][stored],
                v_new_idx=grid["v_new_idx"][stored], bare_ans_lp=q["pass_ans_lp"], bare_top1=q["pass_top1"],
                **ev.score_prose_corpus(task.prose)))
            mark(f"step3_ep{ep:02d}")
    finally:
        ev.close()


# --------------------------------------------------------------------------- Analysis (pure functions of the evidence)
def _tail(x: np.ndarray) -> dict[str, float]:
    return dict(mean=float(x.mean()), q05=float(np.quantile(x, 0.05)), q10=float(np.quantile(x, 0.10)), min=float(x.min()))


def pass_profile(ans_lp: np.ndarray, top1: np.ndarray, v_old, v_new, answer_tokens) -> dict[str, Any]:
    """When each answer is committed, and how thin the Pass-3 margins are. r1662's lesson: seeds with equal Pass-3
    accuracy hid large shifts in Pass-2 commitment and in the lower tail. Conditions are (native, target, other)."""
    n, vo, vn = len(ans_lp), np.asarray(v_old, dtype=np.int64), np.asarray(v_new, dtype=np.int64)
    lp, r = ans_lp.astype(np.float64), np.arange(n)
    old, new = lp[r, :, :, vo], lp[r, :, :, vn]
    rival = lp.copy()
    rival[r, :, :, vo] = -np.inf
    lead = old - rival.max(axis=-1)  # v_old against the best other country
    is_old, is_new = top1 == answer_tokens[vo][:, None, None], top1 == answer_tokens[vn][:, None, None]
    revise = new[:, 1] - old[:, 1]
    p2, p3 = is_new[:, 1, 1], is_new[:, 1, 2]
    return dict(native_by_pass=is_old[:, 0].mean(axis=0).tolist(), new_by_pass=is_new[:, 1].mean(axis=0).tolist(),
                keep_by_pass=is_old[:, 2].mean(axis=0).tolist(), revise_margin_by_pass=revise.mean(axis=0).tolist(),
                new_lost_after_p2=float((p2 & ~p3).mean()), new_gained_after_p2=float((~p2 & p3).mean()),
                p2_to_p3_drag=cal._mean_ci(revise[:, 1] - revise[:, 2]),
                native_lead_p3=_tail(lead[:, 0, 2]), revise_margin_p3=_tail(revise[:, 2]), keep_lead_p3=_tail(lead[:, 2, 2]))


def fact_info(ans_lp: np.ndarray, target_idx) -> np.ndarray:
    """Per-fact ln(12) - CE of the target within the 12 countries, in nats."""
    lp, idx = np.asarray(ans_lp, dtype=np.float64), np.asarray(target_idx, dtype=np.int64)
    m = lp.max(axis=-1, keepdims=True)
    lp = lp - m - np.log(np.exp(lp - m).sum(axis=-1, keepdims=True))
    return cal.LN12 + lp[np.arange(len(idx)), idx]


def context_effect(a: dict[str, np.ndarray], base: dict[str, np.ndarray]) -> dict[str, Any]:
    """The adapter's effect on facts it never stored, paired by fact with Base. margin = shift - native dose, so this says
    whether a higher revision rate comes from a stronger update or from a weaker reading of the old fact."""
    return dict(n=len(a["shift"]), new_acc_base=float(base["target_new"].mean()), new_acc=float(a["target_new"].mean()),
                new_gained=int((a["target_new"] & ~base["target_new"]).sum()), new_lost=int((base["target_new"] & ~a["target_new"]).sum()),
                margin=cal._mean_ci(a["m"][:, 1, 2] - base["m"][:, 1, 2]), shift=cal._mean_ci(a["shift"] - base["shift"]),
                native_dose=cal._mean_ci(a["native_dose"] - base["native_dose"]))


def decide(gates: dict[str, bool] | None, *, skip: str | None, stop: str | None, gain: dict | None, split: list) -> dict[str, Any]:
    """One row per outcome, fixed before any run. A low recall is called a site limit only after two cheaper causes."""
    if gates is None:
        return dict(row="NOT_TESTED", conclusion=f"no final evaluation: {skip}", next="fix the cause and rerun")
    if not (gates["prose"] and gates["context"]):
        return dict(row="LEAKS", conclusion="storage at this site damages prose or in-context reading despite KL",
                    next="prefer another site")
    if not gates["recall"]:
        if gain is not None and gain["mean"] >= LEARNING_MIN_GAIN and gain["ci95"][0] > 0:
            r = dict(row="RECALL_LOW_STILL_LEARNING", conclusion="entity information was still rising at constant LR",
                     next="train longer or raise the LR at this site before calling it full")
        elif any(s["kl_norm"] >= KL_DOMINATES_RATIO * s["ce_norm"]
                 or (s["kl_norm"] >= KL_BOUND_RATIO * s["ce_norm"] and s["cos"] <= KL_BOUND_COS) for s in split):
            r = dict(row="RECALL_LOW_KL_BOUND", conclusion="the KL gradient opposes or outweighs the CE gradient on some packs",
                     next="lower kl_weight at this site")
        else:
            r = dict(row="RECALL_LOW_PLATEAU", conclusion="learning stalled although CE outweighed KL: the site or optimizer is the limit",
                     next="drop this site if another arm passes; otherwise sweep the LR before the site")
        if stop == "time_cap":
            r["caveat"] = "training hit the time cap before epoch 32"
        return r
    if not gates["keep"]:
        return dict(row="KEEP_LOW", conclusion="updates about other entities overwrite the fact", next="inspect revoke_other")
    return dict(row="SITE_PASSES", conclusion="this site stores the facts within every gate", next="eligible for the v4 pilot")


def derive_report(out_dir: Path, spec, arm: Arm, c: cal.Cal, *, allow_small_n: bool = False) -> dict[str, Any]:
    """Compute every reported number, gate and decision from the raw files in `out_dir`."""
    log = json.loads((out_dir / "site_log.json").read_text())
    bad: list[str] = []
    facts, fmeta = e2_facts.build_e2_seed_facts_abstract(cal.SEED_ID, spec)
    truth = {k: np.array([f[k] for f in facts]) for k in ("v_old_idx", "v_new_idx", "split_id")}
    want = dict(schema=SCHEMA, arm=arm.name, plan_sha256=plan_sha256(arm, c), e2_spec_sha256=e2_facts.e2_spec_sha256(spec),
                script_sha256=e2_check.sha256_file(Path(__file__).resolve()),
                cal_script_sha256=e2_check.sha256_file(Path(cal.__file__).resolve()))
    want["fact_table_sha256"] = log.get("fact_table_sha256") if allow_small_n else fmeta["fact_table_sha256"]
    bad += [f"site_log.json: {k} differs" for k, v in want.items() if log.get(k) != v]
    if not allow_small_n and log.get("packs_sha256") != R1664_PACKS_SHA256:
        bad.append("site_log.json: the packs aren't r1664's")

    def load(name: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        meta, z = cal._load_npz(out_dir / name)
        bad.extend(f"{name}: {k} differs" for k, v in want.items() if meta.get(k) != v)
        if "pass_ans_lp" in z:
            lp, top_lp = z["pass_ans_lp"].astype(np.float64), z["pass_top1_lp"][..., None]
            if not (np.isfinite(lp).all() and (np.exp(lp).sum(axis=-1) <= 1.0 + 1e-3).all() and (lp <= top_lp + 1e-4).all()):
                bad.append(f"{name}: invalid answer log-probs")
            elif np.abs(np.where(z["pass_top1"][..., None] == z["answer_tokens"], lp - top_lp, 0.0)).max() > 1e-4:
                bad.append(f"{name}: top-1 log-prob disagrees with its answer")
        if "prose_pass_nll" in z and not (np.isfinite(z["prose_pass_nll"]).all() and (z["prose_pass_nll"] >= 0).all()):
            bad.append(f"{name}: invalid prose NLL")
        if "fact_idx" in z and "pass_ans_lp" in z and not allow_small_n:
            side = 1 - cal.SPLIT_ID if name == "site_base.npz" else cal.SPLIT_ID
            fi = z["fact_idx"]
            if not (np.array_equal(fi, np.where(truth["split_id"] == side)[0])
                    and all(np.array_equal(z[k], truth[k][fi]) for k in ("v_old_idx", "v_new_idx"))):
                bad.append(f"{name}: facts disagree with the s0 table")
        return meta, z

    def cells_of(z, sel=slice(None)):
        args = (z["v_old_idx"][sel], z["v_new_idx"][sel], z["answer_tokens"])
        lp, top1 = z["pass_ans_lp"][sel], z["pass_top1"][sel]
        return cal.cell_arrays(lp, top1, *args), pass_profile(lp, top1, *args)

    s1, s2 = log["step1"], log.get("step2", dict(ran=False))
    if s1.get("reason") != "exception":
        ok = (sum(cal.judge_parity_row(r, c.parity_tol)["passed"] for r in s1.get("parity") or []) >= 2
              and cal.judge_isolation(s1["isolation"], c.parity_tol) and s1.get("step0_abs") == 0.0
              and (s1.get("timing") or {}).get("speedup", 0.0) >= c.min_speedup)
        if bool(s1.get("passed")) != ok:
            bad.append("step1: passed disagrees with the recorded checks")
    report: dict[str, Any] = dict(
        schema=SCHEMA, arm=arm.name, n_params=log["n_params"], timeline=log["timeline"], skipped=log["skipped"],
        errors=[e["stage"] for e in log["errors"]],
        step1={k: s1.get(k) for k in ("passed", "reason", "step0_abs", "parity", "isolation", "timing")})
    gates = gain = final = None
    split_final: list = []
    if s2["ran"]:
        final = str(s2["final_epoch"])
        _, tz = load("site_train.npz")
        spe = int(log["steps_per_epoch"])
        if len(tz["loss"]) != s2["final_epoch"] * spe:
            bad.append("site_train.npz: step count disagrees with the final epoch")
        info = {str(e): fact_info(lp, tz["probe_target_idx"]) for e, lp in zip(tz["probe_epochs"], tz["probe_ans_lp"])}
        if "16" in info and "24" in info:
            gain = cal._mean_ci(info["24"] - info["16"])
        split_final = s2["snapshots"][final]["grad_split"]
        report["step2"] = dict(
            stop_reason=s2["stop_reason"], final_epoch=s2["final_epoch"], train_s=s2["train_s"],
            ce_last_epoch=float(tz["ce"][-spe:].mean()), kl_last_epoch=float(tz["kl"][-spe:].mean()),
            entity_info={e: cal._mean_ci(x) for e, x in info.items()}, info_gain_16_to_24=gain,
            info_minus_attn_middle={e: float(info[e].mean()) - v for e, v in R1664_ENTITY_INFO.items() if e in info},
            grad_split={e: s["grad_split"] for e, s in s2["snapshots"].items()})

    if not s2["ran"]:
        bad += [f"{p.name}: evidence without a training run" for p in sorted(out_dir.glob("*.npz"))]
    elif (out_dir / "site_base.npz").exists():
        _, bz = load("site_base.npz")
        base_cell, base_prof = cells_of(bz)
        report["base"] = dict(context_only=dict(cal.cell_summary(base_cell, bz["v_old_idx"]), passes=base_prof),
                              prose_nll_external=float(bz["prose_pass_nll"][bz["prose_is_external"], 2].mean()))
        cells, ctx, mz = {}, None, None
        if (out_dir / "site_main.npz").exists():
            m_meta, mz = load("site_main.npz")
            if m_meta["template"] != TEMPLATE or str(m_meta["epoch"]) != final:
                bad.append("site_main.npz: wrong template or epoch")
            if not allow_small_n and not all(np.array_equal(mz[a], truth[b]) for a, b in (
                    ("v_old_idx", "v_old_idx"), ("v_new_idx", "v_new_idx"), ("fact_split", "split_id"))):
                bad.append("the main grid isn't the s0 fact table")
            inside = mz["fact_split"] == cal.SPLIT_ID
            for r, a, b in ((0, "both", "context_only"), (1, "weights_only", "neither")):
                for name, sel in ((a, inside), (b, ~inside)):
                    row = dict({k: mz[k][:, r, :, 0] for k in ("pass_ans_lp", "pass_top1")},
                               **{k: mz[k] for k in ("v_old_idx", "v_new_idx", "answer_tokens")})
                    arrays, prof = cells_of(row, sel)
                    cells[name] = dict(cal.cell_summary(arrays, mz["v_old_idx"][sel]), passes=prof)
                    ctx = arrays if name == "context_only" else ctx
            native = mz["pass_ans_lp"][inside, 1, 0, 0, 2].argmax(axis=-1)
            cells["weights_only"]["native_says_filler"] = float((native == mz["v_filler_idx"][inside]).mean())
            report["context_effect"] = context_effect(ctx, base_cell)
        ckpts = {}
        for path in sorted(out_dir.glob("site_ckpt_ep*.npz")):
            c_meta, cz = load(path.name)
            ep = str(c_meta["epoch"])
            if c_meta["adapter_sha256"] != s2["snapshots"][ep]["sha256"]:
                bad.append(f"{path.name}: evaluated a different adapter than the one trained")
            if mz is not None and ep == final and not np.array_equal(cz["pass_ans_lp"], mz["pass_ans_lp"][cz["fact_idx"], 1, :, 0]):
                bad.append(f"{path.name}: disagrees with site_main.npz")
            arrays, prof = cells_of(cz)
            probe = tz["probe_ans_lp"][tz["probe_epochs"].tolist().index(int(ep))]
            gap = np.abs(cz["bare_ans_lp"][:, 2].astype(np.float64) - probe).max(axis=-1)
            if not np.median(gap) <= BRIDGE_TOL[arm.kind]:
                bad.append(f"{path.name}: the evaluator doesn't reproduce the trainer's answers ({np.median(gap):.3f} nats)")
            ckpts[ep] = dict(
                weights_only=dict(cal.cell_summary(arrays, cz["v_old_idx"]), passes=prof),
                bare_recall=float((cz["bare_top1"][:, 2] == cz["answer_tokens"][tz["probe_target_idx"]]).mean()),
                bridge_gap=dict(median=float(np.median(gap)), q95=float(np.quantile(gap, 0.95))),
                prose_dnll=cal._prose_delta(cz, dict(prose_pass_nll=bz["prose_pass_nll"], prose_is_external=bz["prose_is_external"])),
                dose_matched_vs_context_only=None if ctx is None else cal.dose_matched_top1(arrays, ctx, c))
        report["checkpoints"] = ckpts
        if cells and final in ckpts:
            trio = [cells[k]["keep_given_native"] for k in ("both", "context_only", "weights_only")]
            v = dict(recall=cells["weights_only"]["native_recall"], context=cells["context_only"]["native_recall"],
                     keep=float("nan") if any(math.isnan(x) for x in trio) else min(trio), prose=ckpts[final]["prose_dnll"]["external"])
            gates = dict(recall=v["recall"] >= c.gate_recall, context=v["context"] >= c.gate_context,
                         keep=v["keep"] >= c.gate_keep, prose=v["prose"] <= c.gate_prose_dnll)
            report.update(cells=cells, gate_values=v, gates=gates)
    skip = "step 1: " + str(s1.get("reason")) if not s1.get("passed") else "training or evaluation didn't finish"
    report["decision"] = decide(gates, skip=skip, stop=s2.get("stop_reason"), gain=gain, split=split_final)
    report["integrity_errors"] = bad
    return report


def choose_site(reports: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Among arms that pass every gate, the one with the highest 95% lower bound on recall; then the least prose damage."""
    ok = [n for n, r in reports.items() if r["decision"]["row"] == "SITE_PASSES" and not r["integrity_errors"] and not r["errors"]]
    key = {n: (reports[n]["cells"]["weights_only"]["native_recall_ci95"][0], -reports[n]["gate_values"]["prose"]) for n in ok}
    return dict(passing=ok, selected=max(ok, key=lambda n: key[n]) if ok else None)


def format_report(r: dict[str, Any]) -> str:
    s1, lines = r["step1"], [f"== {r['arm']} ({r['n_params']:,} parameters) =="]
    lines.append(f"step 1: {s1['reason']}; step-0 difference from Base {s1['step0_abs']}")
    for p in s1["parity"] or []:
        lines.append(f"  parity T={p['seq_len']} perturbed={p['perturbed']}: logits {p['logit_rel']:.1e} loss {p['loss_abs']:.1e} "
                     f"grad {p['grad_rel']:.1e} {'ok' if p['passed'] else 'FAIL ' + ','.join(p['fails'])}")
    if s1["isolation"]:
        lines.append(f"  isolation bleed {s1['isolation']['bleed']:.1e} (control {s1['isolation']['control']:.1e})")
    if s1["timing"]:
        lines.append(f"  {s1['timing']['ms_per_tok']:.1f} ms/tok")
    if "step2" in r:
        s2 = r["step2"]
        lines.append(f"step 2: {s2['stop_reason']} at epoch {s2['final_epoch']} in {s2['train_s']:.0f}s; "
                     f"ce {s2['ce_last_epoch']:.3f} kl {s2['kl_last_epoch']:.4f}")
        for e, x in s2["entity_info"].items():
            versus = f" ({s2['info_minus_attn_middle'][e]:+.2f} against attn_middle)" if e in s2["info_minus_attn_middle"] else ""
            g = "; ".join(f"{q['anchor']} |ce| {q['ce_norm']:.2f} |kl| {q['kl_norm']:.2f} cos {q['cos']:+.2f}" for q in s2["grad_split"][e])
            lines.append(f"  epoch {e}: entity info {x['mean']:.2f}{versus}; gradients {g}")
    for e, k in r.get("checkpoints", {}).items():
        w, p, m = k["weights_only"], k["weights_only"]["passes"], k["dose_matched_vs_context_only"]
        lines.append(f"  epoch {e}: recall {w['native_recall']:.3f} (bare {k['bare_recall']:.3f}) KEEP|N {w['keep_given_native']:.3f} "
                     f"dose {w['native_dose_old_minus_new']:+.2f} shift {w['update_shift']['mean']:+.2f} "
                     f"new P2/P3 {p['new_by_pass'][1]:.3f}/{p['new_by_pass'][2]:.3f} "
                     f"native lead q05 {p['native_lead_p3']['q05']:+.2f} prose {k['prose_dnll']['external']:+.3f} "
                     f"bridge {k['bridge_gap']['median']:.3f}"
                     + (f"; dose-matched new {m['new_acc_a']:.3f} vs context {m['new_acc_b']:.3f} (n={m['n_pairs']})" if m and m["enough"] else ""))
    for name, s in r.get("cells", {}).items():
        p = s["passes"]
        lines.append(f"  {name:13s} native {s['native_recall']:.3f} new {s['new_acc']:.3f} KEEP {s['keep']:.3f} "
                     f"dose {s['native_dose_old_minus_new']:+.2f} "
                     f"shift {s['update_shift']['mean']:+.2f} | new P1/P2/P3 {'/'.join(f'{x:.2f}' for x in p['new_by_pass'])} "
                     f"lost after P2 {p['new_lost_after_p2']:.3f} "
                     f"| q05 revise {p['revise_margin_p3']['q05']:+.2f} keep {p['keep_lead_p3']['q05']:+.2f}")
    if "context_effect" in r:
        x = r["context_effect"]
        lines.append(f"  unstored facts against Base: new {x['new_acc_base']:.3f} -> {x['new_acc']:.3f}; margin {x['margin']['mean']:+.2f} = "
                     f"shift {x['shift']['mean']:+.2f} - native dose {x['native_dose']['mean']:+.2f}")
    if "gates" in r:
        lines.append("  gates: " + ", ".join(f"{k} {r['gate_values'][k]:.3f} {'pass' if g else 'FAIL'}" for k, g in r["gates"].items()))
    d = r["decision"]
    lines.append(f"{d['row']}: {d['conclusion']}. Next: {d['next']}." + (f" Caveat: {d['caveat']}." if "caveat" in d else ""))
    if r["skipped"] or r["errors"] or r["integrity_errors"]:
        lines.append(f"skipped {r['skipped']} errors {r['errors']} integrity {r['integrity_errors']}")
    return "\n".join(lines)


def verify(out: Path, names: list[str]) -> int:
    """Re-derive each arm's report, compare it with the stored one, and pick a site. Missing arms fail."""
    spec, reports, ok = e2_facts.load_e2_spec(), {}, True
    for name in names:
        d = out / name
        if not (d / "site_report.json").exists():
            print(f"== {name} ==\nverify: FAILED (no report)")
            ok = False
            continue
        r = json.loads(json.dumps(derive_report(d, spec, ARMS[name], arm_cal(ARMS[name]))))
        same = cal.same_report(r, json.loads((d / "site_report.json").read_text()))
        good = same and not r["integrity_errors"] and not r["errors"]
        print(format_report(r))
        print("verify:", "ok" if good else f"FAILED (same={same}, integrity={r['integrity_errors']}, errors={r['errors']})")
        reports[name], ok = r, ok and good
    print("site:", json.dumps(choose_site(reports)))
    return 0 if ok else 1


# --------------------------------------------------------------------------- CPU stand-ins for --selftest
class SimTrainer(cal.SimTrainer):
    step0 = 0.0

    def step0_delta(self, pack) -> float:
        return self.step0

    def reset(self) -> None:
        pass

    def snapshot(self):
        w = {(0, "sim"): np.array([self.sim.t], dtype=np.float32)}
        return w, adapter_sha256(w), dict(grad_split=[dict(anchor="prose", ce_norm=1.0, kl_norm=0.1, cos=0.0)])


class SimEvaluator(cal.SimEvaluator):
    """Random answers, except on bare questions, where it repeats what `SimTrainer.probe` said."""

    def __init__(self, sim, task: cal.Task, seed: int, info_logit: float):
        grid = task.main_grids[TEMPLATE]
        super().__init__(sim, grid["answer_tokens"], seed)
        self.target = dict(zip(grid["entity_tids"].tolist(), grid["v_old_idx"].tolist()))
        self.bare_len, self.info_logit, self.targets, self.held = int(bare_questions(task)["seq_lens"][0]), info_logit, None, None

    def forward_pass123_at(self, seqs, pos):
        self.targets = [self.target[s[-3]] for s in seqs] if len(seqs[0]) == self.bare_len else None
        return super().forward_pass123_at(seqs, pos)

    def score_e2_batch(self, n, answer_tokens):
        if self.targets is None:
            return super().score_e2_batch(n, answer_tokens)
        lp = np.full((3, n, 12), -5.0, dtype=np.float32)
        lp[:, np.arange(n), self.targets] += self.info_logit
        return lp, np.asarray(answer_tokens)[lp.argmax(axis=-1)].astype(np.int32), lp.max(axis=-1)

    def load_adapter(self, weights) -> str:
        return adapter_sha256(weights)


class SimPlatform(cal.SimPlatform):
    """Real-size files and bookkeeping on a simulated clock. `fault` plants one defect."""

    def __init__(self, task, c, *, fault: str | None = None, **kw):
        super().__init__(task, c, **kw)
        self.fault = fault

    def open_trainer(self):
        self.sim.t += self.sim.LOAD_S
        tr = SimTrainer(self.sim, self.cal, *self.args)
        if self.fault == "step0":
            tr.step0 = 1e-7
        if self.fault == "crash_train":
            tr.time_step, tr.train_step = (lambda p: p["seq_len"] * tr.ms / 1e3), self._planted_crash
        return tr

    def open_evaluator(self):
        self.sim.t += self.sim.LOAD_S
        ev = SimEvaluator(self.sim, self.task, 1, self.args[2] + (1.0 if self.fault == "wrong_scale" else 0.0))
        if self.fault == "stale_adapter":
            ev.load_adapter = lambda weights: adapter_sha256({k: v + 1 for k, v in weights.items()})
        return ev


def _silu(z: np.ndarray) -> np.ndarray:
    return z / (1.0 + np.exp(-z))


class SiteToy(e2_run.ToyDifferentiableE2Backend):
    """`e2_run`'s toy with this module's two adapter kinds and their analytical gradients."""

    kind, par, gain, par_scale = "lora", None, 3.0, 2.0

    @classmethod
    def of(cls, be, kind: str) -> "SiteToy":
        out = cls.__new__(cls)
        out.__dict__.update(be.__dict__, kind=kind, par=None)
        return out

    def clone_with_weights(self, name, new_w):
        return SiteToy.of(super().clone_with_weights(name, new_w), self.kind)

    def lora_targets(self) -> list[str]:
        return [f"h{h}.{n}" for h in (0, 1) for n in ((WV, WO) if self.kind == "lora" else ())]

    def init_toy_lora(self, rank: int = 12, seed: int = 42) -> dict[str, np.ndarray]:
        if self.kind == "lora":
            return super().init_toy_lora(rank, seed)
        rng, width = np.random.default_rng(seed), 32  # more hidden units than the 12 toy facts
        return {f"h{h}.{PAR}.{ab}": (rng.standard_normal((width, self.D)) / math.sqrt(self.D)).astype(np.float32) if ab == "A"
                else np.zeros((self.D, width), dtype=np.float32) for h in (0, 1) for ab in "AB"}

    def _half_fwd(self, h_idx, x, h5, eot_seg, lora_params, scale):
        wv = f"h{h_idx}.{WV}"
        if f"{wv}.A" in (lora_params or {}):
            merged = SiteToy.of(self, self.kind)
            merged.W = dict(self.W, **{wv: self._eff_W(wv, lora_params, scale)})
            out, cache = super(SiteToy, merged)._half_fwd(h_idx, x, h5, eot_seg, lora_params, scale)
            return out, (cache, h5, None)
        out, cache = super()._half_fwd(h_idx, x, h5, eot_seg, lora_params, scale)
        ab = lora_params if f"h{h_idx}.{PAR}.A" in (lora_params or {}) else self.par
        if ab is None:
            return out, (cache, h5, None)
        a, b = (ab[f"h{h_idx}.{PAR}.{k}"] for k in "AB")
        xn, inv = tlp._rms_fwd(out)
        z = np.float32(self.gain) * (xn @ a.T)
        m = np.float32(self.par_scale) * (_silu(z) @ b.T)
        return (out + self._sconv_seg_np(m, eot_seg)).astype(np.float32), (cache, h5, (xn, inv, z, a, b))

    def _half_bwd(self, cache, gout, lora_params, scale, grads):
        inner, h5, mlp = cache
        h_idx, p, wo, inv_s, eot_seg = inner[0], inner[6], inner[9], inner[10], inner[12]
        if mlp is not None:
            xn, inv, z, a, b = mlp
            gm = np.float32(self.par_scale) * self._sconv_seg_bwd_np(gout, eot_seg)
            s = 1.0 / (1.0 + np.exp(-z))
            gz = np.float32(self.gain) * (gm @ b) * (s + z * s * (1.0 - s))
            r, d = z.shape[-1], self.D
            grads[f"h{h_idx}.{PAR}.B"] += gm.reshape(-1, d).T @ _silu(z).reshape(-1, r)
            grads[f"h{h_idx}.{PAR}.A"] += gz.reshape(-1, r).T @ xn.reshape(-1, d)
            gout = (gout + tlp._rms_bwd(xn, inv, (gz @ a).astype(np.float32))).astype(np.float32)
        wv = f"h{h_idx}.{WV}"
        if f"{wv}.A" in lora_params:
            gv = np.swapaxes(p, -1, -2) @ (self._sconv_seg_bwd_np(gout, eot_seg) @ wo)
            g = inv_s * (gv.reshape(-1, self.D).T @ tlp._rms_fwd(h5)[0].reshape(-1, self.D)) * np.float32(scale)
            grads[f"{wv}.B"] += g @ lora_params[f"{wv}.A"].T
            grads[f"{wv}.A"] += lora_params[f"{wv}.B"].T @ g
        return super()._half_bwd(inner, gout, lora_params, scale, grads)


class ToyTrainer(cal.ToyTrainer):
    """`e2_v4_cal`'s toy trainer on a `SiteToy`, with the extra checks `SiteTrainer` makes."""

    diag_packs: list = []

    def reset(self) -> None:
        self.params, self.opt = {k: v.copy() for k, v in self.base_params.items()}, {}

    def step0_delta(self, pack) -> float:
        plain = e2_run.ToyDifferentiableE2Backend.clone_with_weights(self.be, "plain", self.be.W)
        a, b = (be._run_3pass([pack["ids"]], lora_params=p, scale=self.scale)[0][2] for be, p in ((self.be, self.base_params), (plain, None)))
        return float(np.abs(a - b).max())

    def bleed(self, pack):
        keep, rng = self.base_params, np.random.default_rng(4)
        self.base_params = {k: (0.05 * rng.standard_normal(v.shape)).astype(np.float32) if k.endswith(".B") else v for k, v in keep.items()}
        try:
            return super().bleed(pack)
        finally:
            self.base_params = keep

    def grad_split(self, pack) -> dict[str, float]:
        only_ce = copy.copy(self)
        only_ce.cal = dataclasses.replace(self.cal, kl_weight=0.0)
        both, ce = (t.pack_loss_grad(pack, self.params)[2] for t in (self, only_ce))
        return _grad_split(ce, {k: both[k] - ce[k] for k in ce}, lambda x, y: float(sum((x[k].astype(np.float64) * y[k]).sum() for k in x)))

    def snapshot(self):
        split = [dict(anchor=p["anchor_kind"], **self.grad_split(p)) for p in self.diag_packs]
        names = self.be.lora_targets()
        raw = {n: tlp.bf16_round_np(self.be._eff_W(n, self.params, self.scale)) for n in names} or {k: v.copy() for k, v in self.params.items()}
        w = {(int(k[1]), k[3:]): v for k, v in raw.items()}
        return w, adapter_sha256(w), dict(grad_split=split)


class ToyPlatform(cal.ToyPlatform):
    def open_trainer(self):
        return ToyTrainer(self.be, self.cal, self.task.screen["answer_tokens"])

    def open_evaluator(self):
        ev = self.be.clone_with_weights("site", self.be.W)

        def load_adapter(weights) -> str:
            flat = {f"h{i}.{n}": w for (i, n), w in weights.items()}
            if ev.kind == "lora":
                ev.W.update(flat)
            else:
                ev.par = flat
            return adapter_sha256(weights)

        ev.load_adapter, ev.close = load_adapter, lambda: None
        return ev


# --------------------------------------------------------------------------- Selftest
def _selftest_analysis() -> dict[str, Any]:
    toks, n = np.arange(100, 112), 4
    lp = np.full((n, 3, 3, 12), -9.0, dtype=np.float32)
    vo, vn = np.arange(4), np.arange(4, 8)
    for i in range(n):
        lp[i, :, :, vo[i]] = -1.0
        # Fact 0 commits to v_new only at Pass 2; fact 3 commits at Pass 2 and reverts.
        lp[i, 1, :, vn[i]] = ((-1.5, -0.5, -0.5, -0.5)[i], -0.25, (-0.5, -0.5, -0.5, -1.75)[i])
    p = pass_profile(lp, toks[lp.argmax(axis=-1)], vo, vn, toks)
    assert p["new_by_pass"] == [0.75, 1.0, 0.75] and (p["new_lost_after_p2"], p["new_gained_after_p2"]) == (0.25, 0.0)
    assert p["revise_margin_p3"]["min"] == -0.75 and p["native_lead_p3"]["q05"] == 8.0 and p["keep_by_pass"] == [1.0] * 3
    assert abs(p["p2_to_p3_drag"]["mean"] - (0.25 * 3 + 1.5) / 4) < 1e-9
    assert np.allclose(fact_info(np.zeros((3, 12)), [0, 1, 2]), 0.0)

    a = cal.cell_arrays(lp, toks[lp.argmax(axis=-1)], vo, vn, toks)
    weaker = lp.copy()
    weaker[np.arange(n), :, :, vo] -= 0.3  # the old fact is read less strongly everywhere; the update does nothing new
    x = context_effect(cal.cell_arrays(weaker, toks[weaker.argmax(axis=-1)], vo, vn, toks), a)
    assert abs(x["margin"]["mean"] - 0.3) < 1e-6 and abs(x["shift"]["mean"]) < 1e-6 and abs(x["native_dose"]["mean"] + 0.3) < 1e-6

    ok = dict(recall=True, context=True, keep=True, prose=True)
    up, flat = dict(mean=0.4, ci95=[0.2, 0.6]), dict(mean=0.02, ci95=[-0.1, 0.1])
    free = [dict(ce_norm=1.0, kl_norm=0.1, cos=-0.9), dict(ce_norm=1.0, kl_norm=0.9, cos=0.0)]
    bound, heavy = [free[0], dict(ce_norm=1.0, kl_norm=0.6, cos=-0.9)], [free[0], dict(ce_norm=1.0, kl_norm=3.0, cos=0.0)]
    cases = [("SITE_PASSES", ok, flat, free), ("LEAKS", dict(ok, prose=False, recall=False), up, bound),
             ("LEAKS", dict(ok, context=False), flat, free),
             ("KEEP_LOW", dict(ok, keep=False), flat, free), ("RECALL_LOW_STILL_LEARNING", dict(ok, recall=False), up, bound),
             ("RECALL_LOW_KL_BOUND", dict(ok, recall=False), flat, bound), ("RECALL_LOW_KL_BOUND", dict(ok, recall=False), flat, heavy),
             ("RECALL_LOW_PLATEAU", dict(ok, recall=False), flat, free),
             ("RECALL_LOW_PLATEAU", dict(ok, recall=False), None, []), ("NOT_TESTED", None, None, [])]
    for row, gates, gain, split in cases:
        assert decide(gates, skip="x", stop="completed", gain=gain, split=split)["row"] == row, row
    assert "caveat" in decide(dict(ok, recall=False), skip=None, stop="time_cap", gain=None, split=[])

    def rep(row, lo, prose, bad=()):
        return dict(decision=dict(row=row), integrity_errors=list(bad), errors=[], gate_values=dict(prose=prose),
                    cells=dict(weights_only=dict(native_recall_ci95=[lo, 1.0])))

    r = dict(a=rep("SITE_PASSES", 0.85, 0.05), b=rep("SITE_PASSES", 0.85, 0.01), c=rep("LEAKS", 0.99, 0.5), d=rep("SITE_PASSES", 0.99, 0.0, ["x"]))
    assert choose_site(r) == dict(passing=["a", "b"], selected="b") and choose_site(dict(c=r["c"]))["selected"] is None
    return dict(decision_rows=len({c[0] for c in cases}), selected="b")


def _selftest_sim(tokenizer: Path) -> dict[str, Any]:
    """Real tokenizer, real-size evidence, simulated clock: identity with r1664's packs, time budget and planted faults."""
    spec, enc = e2_facts.load_e2_spec(), pairs_mod.make_encoder(tokenizer)
    prose = e2_run.load_prose_corpus(int(spec["eotTokenId"]))
    runs: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        for arm in ARMS.values():
            task = cal.build_task(enc, spec, arm_cal(arm), prose)
            assert task.packs_sha256 == R1664_PACKS_SHA256, f"{arm.name}: the packs aren't r1664's"
        tokens, bare = sum(p["seq_len"] for p in task.packs), bare_questions(task)
        stored = [f for f in task.facts if f["split_id"] == cal.SPLIT_ID]
        assert bare["prompt_ids"].shape == (112, 11) and [s[-3] for s in bare["prompt_ids"].tolist()] == [f["entity_tok"] for f in stored]

        arm = ARMS["mlp_par_middle"]
        c, spec_ok = arm_cal(arm), dict(speedup=4.9)
        broken = dict(grad_rel=0.4, grad_cos=0.9, loss_abs=0.3, logit_rel=0.1)
        cases = dict(full=spec_ok, low_info=dict(spec_ok, info_logit=0.2), slow=dict(speedup=2.6), too_slow=dict(speedup=2.2),
                     parity=dict(spec_ok, row_edits=(broken,)), step0=dict(spec_ok, fault="step0"),
                     crash_train=dict(spec_ok, fault="crash_train"), stale_adapter=dict(spec_ok, fault="stale_adapter"),
                     wrong_scale=dict(spec_ok, fault="wrong_scale"))
        for name, kw in cases.items():
            plat, out = SimPlatform(task, c, **kw), Path(td) / name
            r = run_site(plat, task, arm, c, out)
            assert cal.same_report(json.loads(json.dumps(derive_report(out, spec, arm, c))), json.loads((out / "site_report.json").read_text())), name
            size = sum(f.stat().st_size for f in out.iterdir())
            assert plat.clock() <= c.target_total_s and size < 2_000_000, (name, plat.clock(), size)
            runs[name] = dict(row=r["decision"]["row"], step1=r["step1"]["reason"], errors=r["errors"], integrity=len(r["integrity_errors"]),
                              epoch=r.get("step2", {}).get("final_epoch"), checkpoints=sorted(map(int, r.get("checkpoints", {}))),
                              total_s=round(plat.clock()), bytes=size)
            format_report(r)
        assert (runs["full"]["epoch"], runs["full"]["checkpoints"], runs["full"]["integrity"]) == (32, [8, 16, 24, 32], 0)
        assert runs["low_info"]["epoch"] == 32, "an early stop is still active"
        assert 16 < runs["slow"]["epoch"] < 32 and runs["slow"]["integrity"] == 0
        stops = dict(too_slow="too_slow", parity="parity_failed", step0="step0_differs_from_base")
        assert {k: runs[k]["step1"] for k in stops} == stops
        assert all(runs[k]["row"] == "NOT_TESTED" and runs[k]["epoch"] is None for k in stops)
        assert runs["crash_train"]["errors"] == ["step2"] and runs["stale_adapter"]["errors"] == ["step3"]
        assert runs["wrong_scale"]["integrity"] == 4, "an evaluator that applies the adapter wrongly was accepted"

        # Changed evidence, and evidence filed under another arm, must fail verification.
        full = Path(td) / "full"
        assert any("arm differs" in e for e in derive_report(full, spec, ARMS["mlp_par_coda"], c)["integrity_errors"])
        for name, key, needle in (("site_main.npz", "v_old_idx", "s0 fact table"), ("site_base.npz", "fact_idx", "disagree with the s0 table"),
                                  ("site_ckpt_ep32.npz", "pass_ans_lp", "disagrees with site_main.npz")):
            meta, z = cal._load_npz(full / name)
            cal._save_npz(full, name, meta, dict(z, **{key: np.roll(z[key], 1, axis=0)}))
            assert any(needle in e for e in derive_report(full, spec, arm, c)["integrity_errors"]), f"{name}: tampering accepted"
            cal._save_npz(full, name, meta, z)
        cal._save_npz(Path(td) / "step0", "site_base.npz", *cal._load_npz(full / "site_base.npz"))
        assert any("without a training run" in e for e in derive_report(Path(td) / "step0", spec, arm, c)["integrity_errors"])
        cal._raises(lambda: run_site(SimPlatform(task, c), dataclasses.replace(task, packs=task.packs[::-1]), arm, c, full), "aren't r1664's")
    return dict(train_tokens=tokens, arms={a.name: sum(a.rank * (o + i) for _, _, (o, i) in a.targets) for a in ARMS.values()}, runs=runs)


def _selftest_classes() -> dict[str, Any]:
    """The real MLX runner classes, for every arm, on `fast_inkling`'s NumPy stand-in for MLX and a tiny 24-layer model."""
    import fast_inkling as fi

    rng = np.random.default_rng(11)
    d = 16
    cfg = fi._build_tiny_24l_weights(rng, D=d, Hq=24, Hkv=8, dh=128, d_rel=16, rel_ext=64)  # head counts e2_run hard-codes
    ink = SimpleNamespace(D=d, rms=fi._rms_np, l2clip=fi._l2clip_np)

    def attnres(query, states):
        bank = fi._rms_np(np.stack(states, axis=-2))
        w = fi._softmax_np((bank @ query.reshape(-1, d).T) * np.float32(d ** -0.5), axis=-2)
        return np.swapaxes(w, -1, -2) @ bank, w

    model = SimpleNamespace(L=cfg["L"], hot=cfg["hot"], msg_queries=cfg["msg_queries"], out_query=cfg["out_query"], norm=cfg["norm"], top_k=8,
                            unembed=cfg["unembed"], attnres=attnres)
    mx = fi._CpuMxMock(simulate_gpu=True)
    fast_base, ref_base = fi.make_fast_lora_classes(tlp, e2_run, mx)[1], e2_run.SegmentIsolatedMiddleLoRAInkling
    shapes = {WQ: (3072, d), WV: (1024, d), WO: (d, 3072), PAR: (d, d)}
    seg = np.repeat(np.arange(1, 5), (5, 4, 6, 5)).astype(np.int32)
    h = rng.standard_normal((len(seg), d)).astype(np.float32)
    h_moved, h_other = h.copy(), rng.standard_normal(h.shape).astype(np.float32)
    h_moved[1:5] += 1.0  # segment 1 only

    def draw(targets, b_scale):
        return {tlp.lora_key(i, n, ab): (rng.standard_normal((3, shapes[n][1])) / math.sqrt(shapes[n][1]) if ab == "A" else
                                         b_scale * rng.standard_normal((shapes[n][0], 3))).astype(np.float32) for i, n in targets for ab in "AB"}

    plain = fast_base(model, ink, mx, "attn_middle", 2.0, checkpoint_every=0)
    y_base = plain.forward_final_hidden_seg(h, seg, draw([(i, n) for i in tlp.MIDDLE_LAYERS for n in (WQ, WO)], 0.0))
    out: dict[str, Any] = {}
    for arm in ARMS.values():
        fast_cls, ref_cls = site_classes(arm, fast_base, ref_base, mx)
        fast, ref = fast_cls(model, ink, mx, "attn_middle", 2.0, checkpoint_every=1), ref_cls(model, ink, mx, "attn_middle", 2.0)
        targets = [(i, n) for i, n, _ in arm.targets]
        zero, live = draw(targets, 0.0), draw(targets, 0.2)
        step0 = max(float(np.abs(r.forward_final_hidden_seg(h, seg, zero) - y_base).max()) for r in (fast,))
        y = fast.forward_final_hidden_seg(h, seg, live)
        replays = list(mx.recorded_ckpts)
        y_ref = ref.forward_final_hidden_seg(h, seg, live)
        parity = float(np.abs(y - y_ref).max() / np.abs(y_ref).max())
        moved = np.abs(fast.forward_final_hidden_seg(h_moved, seg, live) - y).max(axis=-1)
        # Replay every checkpoint after another call with other adapters, as the backward pass would.
        fast.forward_final_hidden_seg(h_other, seg[::-1].copy(), draw(targets, 0.5))
        drift = max(float(np.abs(fn(*args) - want).max()) for _, fn, args, want in replays[-42:])
        effect = float(np.abs(y - y_base).max())
        assert step0 == 0.0 and parity < 2e-5 and effect > 1e-2, (arm.name, step0, parity, effect)
        assert moved[:5].max() > 1e-2 and moved[5:].max() == 0.0 and drift == 0.0, (arm.name, moved, drift)

        # Every adapter tensor must change the output on its own. Both runners share the slot mapping, so parity can't see
        # one that is dropped.
        for i, n in targets:
            b = tlp.lora_key(i, n, "B")
            one = {k: v if k == b or k.endswith(".A") else zero[k] for k, v in live.items()}
            assert np.abs(fast.forward_final_hidden_seg(h, seg, one) - y_base).max() > 1e-5, f"{arm.name}: {b} has no effect"

        # Planted faults, each caught by the check meant for it.
        class LeaksAcrossSegments(fast_cls):
            def _par(self, x, a, b):
                return super()._par(x + x.mean(axis=0, keepdims=True), a, b)

            def _with_dv(self, key, x):
                y = super()._with_dv(key, x)
                return y if y is x else y + self._dv.mean(axis=0, keepdims=True)

        class ForgetsScale(fast_cls):
            def _par(self, x, a, b):
                return super()._par(x, a, b) / self.scale

            def _with_dv(self, key, x):
                return x if self._dv is None else super()._with_dv(key, x) - self._dv / 2

        leak, wrong = (k(model, ink, mx, "attn_middle", 2.0, checkpoint_every=0) for k in (LeaksAcrossSegments, ForgetsScale))
        bleed = np.abs(leak.forward_final_hidden_seg(h_moved, seg, live) - leak.forward_final_hidden_seg(h, seg, live)).max(axis=-1)[5:].max()
        off = np.abs(wrong.forward_final_hidden_seg(h, seg, live) - y_ref).max() / np.abs(y_ref).max()
        assert bleed > 1e-4 and off > 1e-3, (arm.name, bleed, off)
        out[arm.name] = dict(step0=step0, parity=float(f"{parity:.2g}"), bleed=0.0, replay_drift=drift, planted_bleed=round(float(bleed), 4),
                             planted_scale_error=round(float(off), 4))
    return out


def _toy_task(kind: str, c: cal.Cal) -> tuple[SiteToy, cal.Task]:
    """`e2_v4_cal`'s toy setup: 24 facts, half of them stored, and values for every token so that harm is possible."""
    spec = e2_facts.load_e2_spec()
    spec_x = copy.deepcopy(spec)
    spec_x["entities"] = list(spec["entities"]) + list(cal.TRAIN_NAMES)
    wt = e2_facts.E2WordTokenizer.from_e2_spec(spec_x, e2_facts.load_legacy_wordings_for_disjointness())
    facts, _ = e2_facts.build_e2_seed_facts(wt.encode_ids, cal.SEED_ID, spec)
    small = [f for sp in (0, 1) for cp in (0, 1) for f in [g for g in facts if (g["split_id"], g["corr_pos_id"]) == (sp, cp)][:6]]
    text = "A quiet harbour town wakes slowly while gulls circle above the empty market square and boats"
    held = np.array([wt.encode_ids(text)] * 18, dtype=np.int32)
    prose = dict(ids=np.concatenate([np.full((18, 1), int(spec["eotTokenId"]), dtype=np.int32), held], axis=1), targets=held,
                 is_external=np.arange(18) < 12, docs=[f"toy{i}" for i in range(18)], tasks_sha256="toy")
    task = cal.build_task(wt.encode_ids, spec, c, prose, facts=small, sources=())
    be = e2_run.ToyDifferentiableE2Backend("base", wt, spec_x, active_entities=[f["entity"] for f in small])
    for h in (0, 1):
        be.W[f"h{h}.{WV}"] = be.W[f"h{h}.{WV}"] + np.diag(np.where(np.arange(be.D) >= 38, 0.5, 0.0)).astype(np.float32)
    return SiteToy.of(be, kind), task


def _selftest_toy(kind: str) -> dict[str, Any]:
    """Real learning on the toy for one adapter kind: exact gradients, all gates, and the harm that KL prevents."""
    arm = ARMS["wv_middle" if kind == "lora" else "mlp_par_middle"]
    c = dataclasses.replace(arm_cal(arm), facts_per_pack=4, lr=0.02, weight_decay=0.05, n_prose_anchors=9, n_reading_anchors=6,
                            n_dev_facts=16, min_speedup=1e-9)
    be, task = _toy_task(kind, c)
    tr = ToyTrainer(be, c, task.screen["answer_tokens"])
    tr.cache_teacher(task.anchors, range(len(task.anchors)))
    pack, rng = task.packs[0], np.random.default_rng(5)
    same_shape = tr._final_lp(pack["ids"], tr.base_params)[pack["anchor_positions"]]
    kl0 = tr.pack_loss_grad(pack, tr.base_params, same_shape)[1]
    assert kl0 == 0.0 and tr.step0_delta(pack) == 0.0, "B = 0 isn't Base"
    moved = {k: v + (0.3 * rng.standard_normal(v.shape)).astype(np.float32) * k.endswith(".B") for k, v in tr.base_params.items()}
    g, fd_err = tr.pack_loss_grad(pack, moved)[2], 0.0
    for k in sorted(moved):  # along the gradient of each tensor, where a central difference is best conditioned
        u, vals = g[k] / np.linalg.norm(g[k]), []
        for s in (1e-2, -1e-2):
            ce, kl, _, _ = tr.pack_loss_grad(pack, dict(moved, **{k: moved[k] + np.float32(s) * u}))
            vals.append(ce + c.kl_weight * kl)
        fd_err = max(fd_err, abs((vals[0] - vals[1]) / 2e-2 / float(np.linalg.norm(g[k])) - 1.0))
    assert fd_err < 2e-2, f"{kind}: gradient is off by {fd_err:.2e}"

    with tempfile.TemporaryDirectory() as td:
        r = run_site(ToyPlatform(be, task, c), task, arm, c, Path(td) / "kl", allow_small_n=True)
        assert not r["integrity_errors"] and not r["errors"] and r["step1"]["passed"], (r["step1"], r["integrity_errors"], r["errors"])
        assert r["step1"]["isolation"]["bleed"] == 0.0 and r["decision"]["row"] == "SITE_PASSES", (r.get("gate_values"), r["decision"])
        free = dataclasses.replace(c, kl_weight=0.0)
        r0 = run_site(ToyPlatform(be, task, free), task, arm, free, Path(td) / "free", allow_small_n=True)
        assert r0["gate_values"]["prose"] > 2 * max(r["gate_values"]["prose"], 0.0), (r["gate_values"], r0["gate_values"])

        # An evaluator that drops the adapter reports the right hash, so only the answer comparison can catch it.
        plat = ToyPlatform(be, task, c)
        opened = plat.open_evaluator

        def drops_adapter():
            ev = opened()
            ev.load_adapter = adapter_sha256
            return ev

        plat.open_evaluator = drops_adapter
        rb = run_site(plat, task, arm, c, Path(td) / "dropped", allow_small_n=True)
        assert any("doesn't reproduce" in e for e in rb["integrity_errors"]), "an evaluator without the adapter was accepted"
    k = r["checkpoints"]["32"]
    return dict(grad_vs_fd=round(fd_err, 5), packed_vs_separate_grad=[float(f"{p['grad_rel']:.2g}") for p in r["step1"]["parity"]], bleed=0.0,
                gate_values=r["gate_values"], prose_dnll_without_kl=r0["gate_values"]["prose"], bridge_gap=k["bridge_gap"]["median"],
                entity_info={e: round(x["mean"], 2) for e, x in r["step2"]["entity_info"].items()},
                grad_split_final=r["step2"]["grad_split"]["32"])


SELFTESTS = dict(analysis=_selftest_analysis, sim=lambda: _selftest_sim(cal.DEFAULT_TOKENIZER), classes=_selftest_classes,
                 toy=lambda: {kind: _selftest_toy(kind) for kind in ("lora", "mlp")})


def selftest(parts: list[str]) -> dict[str, Any]:
    info: dict[str, Any] = {}
    for name in parts:
        t0 = time.perf_counter()
        info[name] = dict(SELFTESTS[name](), elapsed_s=round(time.perf_counter() - t0, 1))
    assert not any(m == "mlx" or m.startswith("mlx.") for m in sys.modules), "the selftest imported MLX"
    return info


# --------------------------------------------------------------------------- Entry points
def run_real(name: str, t0: float) -> int:
    arm, spec = ARMS[name], e2_facts.load_e2_spec()
    c, weights, out_dir = arm_cal(arm), Path(os.environ["WEIGHTS"]).resolve(), Path(os.environ["OUT"]).resolve()
    enc = pairs_mod.make_encoder(weights / "tokenizer.json")
    e2_facts.verify_e2_lexicon(enc, spec, is_real_bpe=True)
    task = cal.build_task(enc, spec, c, e2_run.load_prose_corpus(int(spec["eotTokenId"])))
    before = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(weights.iterdir())]
    report = run_site(SitePlatform(arm, spec, c, task.screen["answer_tokens"], t0), task, arm, c, out_dir)
    print(format_report(report), flush=True)
    assert before == [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(weights.iterdir())], "WEIGHTS changed"
    size = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file())
    assert size <= int(spec["gates"]["maxShardBytes"]), f"{size} bytes of output"
    print(f"[site {name}] {size} bytes in {time.perf_counter() - t0:.0f}s", flush=True)
    # A non-zero exit would make the host drop the remaining arms. The stored report keeps the error, and `--verify` fails.
    return 0


def main(argv: list[str]) -> int:
    t0 = time.perf_counter()
    if len(argv) == 2 and argv[0] == "run" and argv[1] in ARMS:
        return run_real(argv[1], t0)
    if len(argv) >= 2 and argv[0] == "--verify" and set(argv[2:]) <= set(ARMS):
        return verify(Path(argv[1]), argv[2:] or list(ARMS))
    if argv[:1] == ["--selftest"] and set(argv[1:]) <= set(SELFTESTS):
        print("e2_v4_sites selftest ok:", json.dumps(selftest(argv[1:] or list(SELFTESTS)), indent=1))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
