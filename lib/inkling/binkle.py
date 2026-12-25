"""Batched forward for Inkling 2 Mini with replaceable routed-expert (MoE) outputs per sequence and visit.
Subclasses the archived fable-3 inkrun.Inkling (imported, not modified). States are [B*T, D]: token-wise code
is inherited; only the token-mixing ops (short convs, attention) and the MoE are rewritten.
Replacement site: summed expert output BEFORE the post-MoE causal conv, so later convolution taps see the edit.
"""
import math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired import RUNNER_DIR, checkpoint_provenance, sha      # noqa: E402
sys.path.insert(0, str(RUNNER_DIR))
import mlx.core as mx                                           # noqa: E402
import inkrun                                                   # noqa: E402
from inkrun import F32, l2clip, rms                             # noqa: E402
D, V = 2304, 48
LAYER = inkrun.VISIT_LAYERS
pass_of = lambda v: 0 if v < 6 or v >= 42 else (v - 6) // 12 + 1


class Mapped(inkrun.Checkpoint):
    """Tensors the GPU reads straight from the read-only mapping of the weights file. MLX copies one only if it can't share it."""
    def mapped(self, name): return mx.asarray(self.raw(name))

    def f32(self, name):
        kind = self.header[name]['dtype']
        if kind == 'BF16': return self.mapped(name).view(mx.bfloat16).astype(F32)
        if kind == 'F32': return self.mapped(name)
        raise TypeError(name)


class Batched(inkrun.Inkling):
    B = 1; plan = None; tap = None; chunk = 4096; sort = True; live_evals = 0

    def _bt(self, x): return x.reshape(self.B, -1, *x.shape[1:])

    def sconv(self, x, w):
        y = self._bt(x); T = y.shape[1]
        p = mx.concatenate([mx.zeros((self.B, 3, y.shape[2])), y], axis=1)
        return ((sum(p[:, j:j + T] * w[:, 0, j] for j in range(4)) + y) / math.sqrt(5)).reshape(x.shape)

    def dconv(self, x, static_w, dyn):
        y = self._bt(x); B, T, C = y.shape; dyn = dyn.reshape(B, T, 8, 4)
        p = mx.concatenate([mx.zeros((B, 3, C)), y], axis=1); out = 0
        for lag in range(4):
            tap = static_w[lag].reshape(8, C // 8) + dyn[..., lag][..., None]
            out = out + p[:, 3 - lag:3 - lag + T].reshape(B, T, 8, C // 8) * tap
        return ((out.reshape(B, T, C) + y) / math.sqrt(9)).reshape(x.shape)

    def attention(self, i, w, qx, kx, vx, rec=None, ban_key=None):
        N = qx.shape[0]; B = self.B; T = N // B; full = i % 6 == 5
        q = l2clip((qx @ w["attn.wq_du.weight"].T).reshape(N, 24, 128) * w["attn.q_l2_clip.scale"], 512 ** 0.5)
        r = l2clip((qx @ w["attn.wr_du.weight"].T).reshape(N, 24, 16) * w["attn.rel_l2_clip.scale"], 8.0)
        k, v = kx @ w["attn.wk_dv.weight"].T, vx @ w["attn.wv_dv.weight"].T
        if full:
            k = self.dconv(k, w["attn.k_sconv.static_w"], kx @ w["attn.k_sconv.weight_proj"].T)
            v = self.dconv(v, w["attn.v_sconv.static_w"], vx @ w["attn.v_sconv.weight_proj"].T)
        else:
            k, v = self.sconv(k, w["attn.k_sconv.weight"]), self.sconv(v, w["attn.v_sconv.weight"])
        k = l2clip(k.reshape(B, T, 8, 128), 512 ** 0.5).transpose(0, 2, 1, 3)          # [B,8,T,128]
        v = rms(v.reshape(B, T, 8, 128)).transpose(0, 2, 1, 3)
        qh = q.reshape(B, T, 24, 128).transpose(0, 2, 1, 3).reshape(B, 8, 3, T, 128)
        logits = (qh @ k.transpose(0, 1, 3, 2)[:, :, None]).reshape(B, 24, T, T) * 128 ** -0.5
        ext = min(w["attn.rel_logits_proj.proj"].shape[1], T)          # distances >= T never occur; saves memory
        rel = (r @ w["attn.rel_logits_proj.proj"][:, :ext]).reshape(B, T, 24, ext).transpose(0, 2, 1, 3)
        dist = mx.arange(T)[:, None] - mx.arange(T)[None, :]
        bias = mx.take_along_axis(rel, mx.broadcast_to(mx.clip(dist, 0, ext - 1), (B, 24, T, T)), axis=-1)
        logits = logits + mx.where((dist >= 0) & (dist < ext), bias, 0.0)
        logits = mx.where(dist >= 0, logits, -mx.inf)                                   # T < 1024: one window
        sink = (qx @ w["attn.attn_sink_proj.weight"].T).reshape(B, T, 24).transpose(0, 2, 1)[..., None]
        p = mx.softmax(mx.concatenate([logits, sink], axis=-1), axis=-1)[..., :-1]
        o = (p.reshape(B, 8, 3, T, T) @ v[:, :, None]).reshape(B, 24, T, 128).transpose(0, 2, 1, 3).reshape(N, -1)
        return (o * mx.sigmoid(qx @ w["attn.gate_attn.weight"].T)) @ w["attn.wo_ud.weight"].T

    # ---- MoE
    def packed(self, i):
        names = [f'model.llm.layers.{i}.mlp.experts.{which}_weight{part}' for which in ('w13', 'w2') for part in ('', '_scale')]
        w13, s13, w2, s2 = map(self.ck.mapped, names)
        return [w13.view(mx.uint32), s13, w2.view(mx.uint32), s2]

    def route(self, w, x):
        s = mx.sigmoid(x @ w['mlp.gate.weight'].T)
        ids = mx.argsort(-(s + w['mlp.gate.bias']), axis=-1)[:, :8]
        sel = mx.take_along_axis(s, ids, axis=-1)
        return ids, 8.0 * sel / (mx.sum(sel, -1, keepdims=True) + 1e-20)

    def experts(self, i, w, x, ids, coeff):
        """Per-expert weighted outputs [n, 8, D]; sorted by expert so MLX can use its grouped kernel."""
        nv = i < 20; mode = 'nvfp4' if nv else 'mxfp8'; n = x.shape[0]
        flat = ids.reshape(-1); order = mx.argsort(flat) if self.sort else mx.arange(n * 8)
        rhs = flat[order].astype(mx.uint32); w13, s13, w2, s2 = self.packed(i)
        def proj(a, wq, sc, f):
            y = mx.gather_qmm(a, wq, sc, rhs_indices=rhs, mode=mode, sorted_indices=self.sort)
            return y * f[rhs][:, None, None] if nv else y
        both = proj(x[order // 8][:, None, :], w13, s13, w.get('w13_f'))
        g, u = both[..., 0::2], both[..., 1::2]
        mid = 4 * mx.tanh(g / 4) * mx.sigmoid(g) * 25 * mx.tanh(u / 25) * coeff.reshape(-1)[order][:, None, None]
        out = proj(mid, w2, s2, w.get('w2_f'))[:, 0]
        return out[mx.argsort(order)].reshape(n, 8, D)

    def live(self, i, w, x, visit):
        ys = []
        for a in range(0, x.shape[0], self.chunk):
            xc = x[a:a + self.chunk]; ids, coeff = self.route(w, xc); out = self.experts(i, w, xc, ids, coeff)
            if self.tap: self.tap(visit, a, ids, coeff, out)
            ys.append(out.sum(1)); mx.eval(ys[-1])
        self.live_evals += x.shape[0]
        return mx.concatenate(ys)

    def moe(self, i, w, x, cfg, rec=None, visit=None):
        """plan(visit) -> list of B substitutes or None. A substitute f(ctx) returns [T, D] for that row."""
        subs = self.plan(visit) if self.plan else None
        if not subs or not any(subs):
            y = self.live(i, w, x, visit)
        else:
            X = self._bt(x); T = X.shape[1]; rows = [None] * self.B
            alive = [b for b in range(self.B) if subs[b] is None]
            # position 0 stays native in every arm: run it live for edited rows as well
            edit = [b for b in range(self.B) if subs[b] is not None]
            xs = mx.concatenate([X[b] for b in alive] + [X[b][:1] for b in edit]); ya = self.live(i, w, xs, visit)
            for j, b in enumerate(alive): rows[b] = ya[j * T:(j + 1) * T]
            base = len(alive) * T
            for j, b in enumerate(edit):
                y = subs[b](dict(model=self, w=w, x=X[b], b=b, visit=visit, layer=i, prev=self.last.get(i)))
                rows[b] = mx.concatenate([ya[base + j:base + j + 1], y[1:]])
            y = mx.stack(rows).reshape(x.shape)
        mx.eval(y); self.last[i] = self._bt(y)
        return y

    # ---- resumable schedule. State = everything the remaining visits read.
    def start(self, seqs):
        self.B = len(seqs); self.last = {}
        return dict(v=0, h=self.embed(np.concatenate([np.asarray(s) for s in seqs])), blocks=[], pre=None, msgs=None, last={})

    def repeat(self, st, idx):
        """Select/tile sequences (idx into the state's batch)."""
        idx = mx.array(np.asarray(idx)); B = self.B
        f = lambda x: None if x is None else x.reshape(B, -1, *x.shape[1:])[idx].reshape(-1, *x.shape[1:])
        return dict(v=st['v'], h=f(st['h']), blocks=[f(b) for b in st['blocks']], msgs=f(st['msgs']),
                    pre=None if st['pre'] is None else (f(st['pre'][0]), [f(b) for b in st['pre'][1]]),
                    last={k: y[idx] for k, y in st['last'].items()}), len(idx)

    def advance(self, st, stop, passes=3, keep=None):
        h, blocks, pre, msgs, self.last = st['h'], list(st['blocks']), st['pre'], st['msgs'], dict(st['last'])
        v = st['v']
        while v < stop:
            if v == 6: pre = (h, blocks)
            if v in (18, 30):
                if keep is not None and f'end{v}' in keep:       # state after pass 1 / 2, ready for the coda (early exit)
                    keep[f'end{v}'] = dict(v=42, h=h, blocks=list(blocks), pre=pre, msgs=None, last=dict(self.last))
                bank = rms(mx.stack([blocks[-1], h], axis=-2))
                wts = mx.softmax((bank @ self.msg_queries.reshape(-1, D).T) * D ** -0.5, axis=-2)
                msgs = (mx.swapaxes(wts, -1, -2) @ bank).reshape(-1, 12, 4, D); h, blocks = pre
            if v == 42: msgs = None
            if keep is not None and v in keep:
                keep[v] = dict(v=v, h=h, blocks=list(blocks), pre=pre, msgs=msgs, last=dict(self.last), ready=True)
            i = LAYER[v]
            h, blocks = self.layer(i, h, blocks, None if msgs is None or not 6 <= i < 18 else msgs[:, i - 6], {}, None, v)
            mx.eval(h); v += 1
            if v == 6 + 12 * passes: v = 42; msgs = None             # early exit after `passes`
        return dict(v=v, h=h, blocks=blocks, pre=pre, msgs=msgs, last=dict(self.last))

    def resume(self, st, stop=V, **k):
        """Resume from a kept state (message bank already computed; do not rebuild it)."""
        if st.get('ready') and st['v'] in (18, 30):
            i = LAYER[st['v']]; self.last = dict(st['last'])
            h, blocks = self.layer(i, st['h'], list(st['blocks']), st['msgs'][:, i - 6], {}, None, st['v']); mx.eval(h)
            st = dict(v=st['v'] + 1, h=h, blocks=blocks, pre=st['pre'], msgs=st['msgs'], last=dict(self.last))
        return self.advance(st, stop, **k)

    def final(self, st):
        fin, _ = self.attnres(self.out_query, st['blocks'] + [st['h']])
        y = rms(fin[:, 0]) * self.norm; mx.eval(y); return y


def logp(model, y):
    lg = 30.0 * mx.tanh((y @ model.unembed.astype(F32).T) / 30.0)
    return lg - mx.logsumexp(lg, axis=-1, keepdims=True)


def score(model, fin, ref, targets, chunk=512):
    """fin, ref: [n, D] final states; targets [n]. Returns nll, KL(ref||arm), top-1 id."""
    out = [[], [], []]
    for a in range(0, fin.shape[0], chunk):
        lp, t = logp(model, fin[a:a + chunk]), mx.array(targets[a:a + chunk])
        lr = logp(model, ref[a:a + chunk])
        r = (-mx.take_along_axis(lp, t[:, None], -1)[:, 0], mx.sum(mx.exp(lr) * (lr - lp), -1), mx.argmax(lp, -1))
        mx.eval(r)
        for o, z in zip(out, r): o.append(np.array(z))
    return [np.concatenate(o) for o in out]


def load(name):
    """Loads the checkpoint in $WEIGHTS, after checking that it and the runner are the pinned ones."""
    import json, os
    pin = json.loads((Path(__file__).resolve().parent / 'pinned.json').read_bytes())
    w, ck = checkpoint_provenance(Path(os.environ['WEIGHTS'])); assert {k: ck[k] for k in pin[name]} == pin[name]
    runner = sha(Path(inkrun.__file__).read_bytes()); assert runner == pin['runner_sha256']
    return Batched(Mapped(w)), dict(checkpoint=ck, runner_sha256=runner, lib_sha256=sha(Path(__file__).read_bytes()))
