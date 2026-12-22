"""What the three measurements share. Loop, from run.py, is Inkling's forward pass in half-passes; visits are numbered 0 to 47.
h11 h17 are the states after each half of pass 1, h23 h29 of pass 2, h35 h41 of pass 3. A shift is the mean over calibration prose of what
one more pass adds to a state: s23 = h23 - h11, s29 = h29 - h17, s35 = h35 - h23, each after RMS normalization, first token left out."""
import gc, json, os, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
from run import Loop, EOT, D, binkle, inkrun, mx, rms, digest
T0 = time.time(); GATES = [(i, f'controllers.{k}.{p}_weight') for i in range(6, 18) for k in ('attn', 'k', 'v', 'mlp') for p in ('down', 'forget', 'gain')]

def load(name): # the job was asked for "both": $WEIGHTS is Base, $OTHER is Post
    os.environ['WEIGHTS'], os.environ['OTHER'] = [os.environ[k] for k in (('WEIGHTS', 'OTHER') if name == 'base' or os.environ['WEIGHTS'] == os.environ['OTHER'] else ('OTHER', 'WEIGHTS'))]
    m, prov = binkle.load(name); packed, m.held = m.packed, {}
    def keep(i): # the loop and the last layers stay in memory; the first six are read again for each batch
        if i < 6: return packed(i)
        if i not in m.held: m.held[i] = packed(i)
        return m.held[i]
    m.packed = keep; print(name, 'loaded', f'{time.time()-T0:.0f}s', flush=True); return m, prov
def free(m): m.held.clear(); m.__dict__.clear(); gc.collect(); mx.clear_cache()
def batches(m, rows):
    for T in sorted({len(r['ids']) for r in rows}):
        same = [i for i, r in enumerate(rows) if len(r['ids']) == T]; most = m.chunk // (T + 1)
        for a in range(0, len(same), most): yield same[a:a+most], T + 1
class Batch: # one batch, run up to h35, with where its answers are
    def __init__(s, L, rows, idx, W):
        s.L, s.idx, s.W, s.B = L, idx, W, len(idx); s.h23, s.h29, s.h35 = L.upto35([[EOT] + rows[i]['ids'] for i in idx]); s.m3 = L.m3
        s.pos = np.concatenate([j*W + np.asarray(rows[i]['scored']) for j, i in enumerate(idx)]); s.tg = np.concatenate([np.asarray(rows[i]['ids'])[rows[i]['scored']] for i in idx]); s.n = [len(rows[i]['scored']) for i in idx]
        s.first = mx.array((np.arange(s.B*W) % W == 0)[:, None]); q = np.zeros(s.B*W, bool); q[s.pos] = True; s.asked = mx.array(q[:, None])
        s.x11, s.x17, s.x23, s.x29, s.x35 = (rms(h) for h in (L.h11, L.h17, s.h23, s.h29, s.h35))
    def second_half(s, a): s.L.m3 = s.m3; return s.L.suffix(mx.where(s.first, s.h35, a))[0]              # a stands in for h35: the first half of pass 3 is skipped
    def third_pass(s, a, b): return s.L.skip2(mx.where(s.first, s.h23, a), mx.where(s.first, s.h29, b)) # a, b stand in for h23, h29; pass 3 runs live
def measure(L, rows, arms):
    """arms(batch) gives {name: final states}, the untouched ones first. Returns loss, KL from untouched, and whether top-1 is right: [passages, answers]."""
    n = len(rows[0]['scored']); out = {}
    for idx, W in batches(L.m, rows):
        b = Batch(L, rows, idx, W); at = mx.array(b.pos); ref = None
        for name, fin in arms(b):
            f = fin[at]; ref = f if ref is None else ref
            nll, kl, top = binkle.score(L.m, f, ref, b.tg)
            for k, z in (('nll', nll), ('kl', kl), ('right', top == b.tg)): out.setdefault(f'{k}:{name}', np.zeros((len(rows), n), 'f4'))[idx] = z.reshape(len(idx), n)
        mx.clear_cache()
    return out
def shifts(L, rows): # over every token but the first; and for s35, at the answers and elsewhere apart
    tot = {}
    for idx, W in batches(L.m, rows):
        b = Batch(L, rows, idx, W); inner, asked = ~np.array(b.first)[:, 0], np.array(b.asked)[:, 0]
        for k, hi, lo in (('s23', b.x23, b.x11), ('s29', b.x29, b.x17), ('s35', b.x35, b.x23)):
            d = np.array(hi - lo)
            for w, use in (('', inner), ('@answer', asked), ('@rest', inner & ~asked)): t = tot.setdefault(k + w, [np.zeros(D), 0]); t[0] += d[use].sum(0); t[1] += use.sum()
    return {k: mx.array((s / max(n, 1)).astype('f4')) for k, (s, n) in tot.items()}
SMALL = sys.argv[-1] == 'small' # a test of the code: two passages of each kind, nothing printed or kept but whether it agrees with December's numbers
few = lambda rows: rows[:2] if SMALL else rows
def tasks(): return {t: dict(cal=v['cal'], eval=few(v['eval'])) for t, v in json.loads((HERE/'tasks.json').read_bytes())['tasks'].items()}
def known(got, task, pairs): # against Base on 19 December: the same passages, constants and places in the model, by other code
    if not SMALL: return
    z = np.load(HERE/'base.npz')
    for ours, theirs in pairs.items(): gap = float(np.abs(got[f'nll:{ours}'] - z[f'{task}:nll:{theirs}'][:2]).max()); print('ok   ' if gap < 2e-3 else 'WRONG', task, ours, 'equals', theirs, f'to {gap:.1e}', flush=True)
def save(name, res, meta):
    bad = [k for k, z in res.items() if z.dtype.kind == 'f' and not np.isfinite(z).all()]; assert not bad, bad
    if SMALL: return print('ok    small', name, len(res), 'arrays, all finite', f'{time.time()-T0:.0f}s')
    p = Path(os.environ['OUT'])/f'{name}.npz'; np.savez_compressed(p, meta=json.dumps(meta), **res); print('saved', p.name, digest(p), f'{time.time()-T0:.0f}s', f'{mx.get_peak_memory()/1e9:.1f} GB', flush=True)
def line(who, task, res): SMALL or print(who, task, ' '.join(f"{k[4:]} {(res[k]-res['nll:untouched']).mean():+.3f}/{res['right:'+k[4:]].mean():.2f}" for k in res if k.startswith('nll:')), f'{time.time()-T0:.0f}s', flush=True)
