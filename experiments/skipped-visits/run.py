"""Demand probes for skipping visits 30-35. See design.md.  ./model PY -B run.py base|post   -> NAME.npz (never overwrites)
Batched layer code: -4/binkle.py (imported unmodified). Loop split adapted from -20/halfblock.py `Half`, re-read against inkrun.forward/layer."""
import hashlib, json, os, sys, time
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '4')
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; LIB = HERE/'inkling'; sys.path.insert(0, str(LIB))
import binkle
from binkle import mx, D, inkrun, rms
EOT = 199999; digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
CONTENT = {'repeat': ('copy',), 'chain': ('depth0', 'depth1', 'depth2', 'depth3'), 'arith': ('sum',), 'text': ('text',)}

class Loop:
    """Visits in four half-block pieces; states are [B*T, D]. ids[v] logs the routed experts, sec[v] the synchronized visit time."""
    def __init__(s, m):
        s.m = m; s.ids, s.sec, s.v = {}, {}, None; route = m.route
        def logged(w, x): i, c = route(w, x); s.ids[s.v] = i; return i, c
        m.route = logged
    def run(s, layers, v0, h, blocks, msgs):
        for j, i in enumerate(layers):
            s.v = v0+j; t = time.perf_counter(); h, blocks = s.m.layer(i, h, blocks, None if msgs is None else msgs[:, i-6], {}, None, s.v); mx.eval(h, s.ids[s.v]); s.sec[s.v] = time.perf_counter()-t
        return h, blocks
    def begin(s, seqs):
        s.m.B, s.T, s.m.last = len(seqs), len(seqs[0]), {}; assert s.T < 1024 and s.m.B*s.T <= s.m.chunk
        s.h5, bl = s.run(range(6), 0, s.m.embed(np.concatenate([np.asarray(q) for q in seqs])), [], None); s.emb, = bl
    def first(s, p, msgs): return s.run(range(6, 12), 6+12*(p-1), s.h5, [s.emb], msgs)[0]
    def second(s, p, a, msgs): return s.run(range(12, 18), 12*p, a, [s.emb, s.h5], msgs)[0]
    def messages(s, a, b):
        bank = rms(mx.stack([a, b], axis=-2)); w = mx.softmax((bank @ s.m.msg_queries.reshape(-1, D).T)*D**-0.5, axis=-2)
        return (mx.swapaxes(w, -1, -2) @ bank).reshape(-1, 12, 4, D)
    def coda(s, a, b):
        h, bl = s.run(range(18, 24), 42, b, [s.emb, s.h5, a], None); return s.m.final(dict(blocks=bl, h=h))
    def upto35(s, seqs):
        s.begin(seqs); s.h11 = h11 = s.first(1, None); s.h17 = h17 = s.second(1, h11, None); m2 = s.messages(h11, h17)
        h23 = s.first(2, m2); h29 = s.second(2, h23, m2); s.m3 = s.messages(h23, h29); return h23, h29, s.first(3, s.m3)
    def suffix(s, a): b = s.second(3, a, s.m3); return s.coda(a, b), b
    def skip2(s, a, b): m = s.messages(a, b); h = s.first(3, m); return s.coda(h, s.second(3, h, m))          # a, b stand in for h23, h29; pass 3 is live

def main(name):
    t0 = time.time(); dest = Path(os.environ['OUT'])/f'{name}.npz'; assert name in ('base', 'post') and not dest.exists()
    spec = json.loads((HERE/'tasks.json').read_bytes()); m, prov = binkle.load(name); m.store = {}; packed = m.packed
    def keep(i):                                        # hold layers 6..23 packed; 0..5 stream once per batch
        if i not in m.store: m.store[i] = packed(i)
        return m.store[i]
    m.packed = lambda i: keep(i) if i >= 6 else packed(i)
    o = inkrun.Inkling.__new__(inkrun.Inkling); o.__dict__.update({k: z for k, z in m.__dict__.items() if k not in ('store', 'packed', 'last', 'route')}); o.hot = None
    L = Loop(m); seqs = lambda rows: [[EOT]+r['ids'] for r in rows]; q = seqs(spec['tasks']['text']['eval'])[0][:64]
    ref = o.forward(q, logits='none')['final_h']; _, _, a = L.upto35([q]); y, _ = L.suffix(a); parity = float(mx.abs(ref-y).max()/mx.abs(ref).max())
    print('parity with archived runner', parity, f'{time.time()-t0:.0f}s', flush=True); assert parity < 1e-3
    shift, res, times = {}, {}, {}
    for task in ('text', 'chain', 'repeat', 'arith'):    # fit: mean of RMS(h35)-RMS(h23) over positions >= 1, over answer-predicting sites, over the other sites
        rows = spec['tasks'][task]['cal']; S = seqs(rows); h23, h29, h35 = L.upto35(S); d = np.array(rms(h35)-rms(h23)).reshape(len(S), -1, D)
        site = np.zeros(d.shape[:2], bool)
        for b, r in enumerate(rows): site[b, r['scored']] = True
        rest = ~site; rest[:, 0] = False; shift[task] = dict(all=d[:, 1:].mean((0, 1)), site=d[site].mean(0), rest=d[rest].mean(0) if rest.any() else np.zeros(D, 'f'))
        for k, u, v in (('h23', L.h11, h23), ('h29', L.h17, h29)): shift[task][k] = np.array(rms(v)-rms(u)).reshape(len(S), -1, D)[:, 1:].mean((0, 1))
    nat = mx.array(shift['text']['all']); print('calibrated', f'{time.time()-t0:.0f}s', flush=True)
    for task in ('chain', 'repeat', 'arith', 'text'):
        rows = spec['tasks'][task]['eval']; S = seqs(rows); B, T = len(S), len(S[0]); n = len(rows[0]['scored']); assert all(len(r['scored']) == n for r in rows)
        pos = np.concatenate([b*T+np.asarray(r['scored']) for b, r in enumerate(rows)]); tg = np.concatenate([np.asarray(r['ids'])[r['scored']] for r in rows]); at = mx.array(pos)
        h23, h29, h35 = L.upto35(S); u23, u29 = rms(L.h11), rms(L.h17); fin, h41 = L.suffix(h35); times[task] = dict(L.sec); f0 = fin[at]; ids0 = {v: np.sort(np.array(L.ids[v][at]), 1) for v in range(36, 48)}
        x, x35 = rms(h23), rms(h35); first = mx.array((np.arange(B*T) % T == 0)[:, None]); q = np.zeros(B*T, bool); q[pos] = True; q = mx.array(q[:, None])
        sT, sS, sR = (mx.array(shift[task][k]) for k in ('all', 'site', 'rest')); cN = x+nat
        sub = dict(self=h35, zero=mx.zeros_like(x), reuse=x, corrN=cN, p2N=shift['text'], p2T=shift[task], corrT=x+sT, corrS=mx.where(q, x+sS, x+sR), natQ=mx.where(q, x35, cN), natC=mx.where(q, cN, x35), skip3=x)
        if task == 'text': sub = {k: sub[k] for k in ('self', 'zero', 'reuse', 'corrN', 'p2N', 'skip3')}
        def put(arm, f):
            nll, kl, top = binkle.score(m, f[at], f0, tg)
            for k, z in (('nll', nll), ('kl', kl), ('top', top)): res[f'{task}:{k}:{arm}'] = z.reshape(B, n)
            return nll.reshape(B, n)
        base = put('native', fin); res[f'{task}:target'] = tg.reshape(B, n); kind = np.array([r['kind'] for r in rows]); res[f'{task}:kind'] = kind; use = np.isin(kind, CONTENT[task])
        for k, z in (('reuse', x), ('corrN', cN), ('corrT', x+sT)): res[f'{task}:cos:{k}'] = np.array(mx.mean(rms(z)*x35, -1)[at]).reshape(B, n)
        line = []
        for arm, a in sub.items():
            if arm in ('p2N', 'p2T'): fin = L.skip2(mx.where(first, h23, u23+mx.array(a['h23'])), mx.where(first, h29, u29+mx.array(a['h29'])))
            else: a = mx.where(first, h35, a); fin = L.coda(a, mx.where(first, h41, h29)) if arm == 'skip3' else L.suffix(a)[0]
            nll = put(arm, fin); line.append(f'{arm} {float((nll-base)[use].mean()):+.3f}')
            if arm != 'skip3': res[f'{task}:route:{arm}'] = np.stack([(ids0[v][:, :, None] == np.array(L.ids[v][at])[:, None, :]).any(2).sum(1) for v in range(36, 48)], 1).reshape(B, n, 12).astype('i1')
        print(name, task, B, T, f'native {base[use].mean():.3f} top1 {(res[task+":top:native"] == res[task+":target"])[use].mean():.3f}', ' '.join(line), f'{time.time()-t0:.0f}s', flush=True)
        meta = dict(name=name, **prov, script=digest(__file__), tasks=digest(HERE/'tasks.json'), parity=parity, visit_seconds=times, elapsed=time.time()-t0, peak_gb=mx.get_peak_memory()/1e9, mlx=mx.__version__)
        tmp = dest.with_name(f'{name}.partial.npz'); np.savez_compressed(tmp, meta=json.dumps(meta), **res, **{f'shift:{a}:{b}': z.astype('f') for a, p in shift.items() for b, z in p.items()})
    tmp.rename(dest); print('saved', dest.name, digest(dest), f"peak {meta['peak_gb']:.1f} GB {meta['elapsed']:.0f}s")

if __name__ == '__main__': main(sys.argv[1])
