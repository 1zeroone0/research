"""First run.py unchanged, then its follow-up on held-out tasks, in one Inkling job: model . OUT base|post confirm.py base|post
The follow-up frees that model, reloads the same one and scores tasks2.json with the prose shifts run.py just fitted. Nothing is refitted.
Two things differ from the script written for c-0156, which never ran: batches are kept within the 4,096 positions the runner allows
(`rooms` needed 4,896), and the prose shift is also fitted on each third of its texts, 636 positions, because arithmetic was fitted on 640."""
import gc, json, os, sys, time
import numpy as np
import run
from run import Path, HERE, EOT, D, binkle, mx, rms, digest, Loop
def main(name):
    out = Path(os.environ['OUT']); dest = out/f'{name}-confirm.npz'; assert name in ('base', 'post') and not dest.exists()
    run.main(name); gc.collect(); mx.clear_cache(); print('freed, active GB', mx.get_active_memory()/1e9, flush=True)
    t0 = time.time(); K = np.load(out/f'{name}.npz'); s35, s23, s29 = (mx.array(K[f'shift:text:{k}']) for k in ('all', 'h23', 'h29')); tasks = json.loads((HERE/'tasks2.json').read_bytes())['tasks']
    m, prov = binkle.load(name); m.store = {}; packed = m.packed
    def keep(i):
        if i not in m.store: m.store[i] = packed(i)
        return m.store[i]
    m.packed = lambda i: keep(i) if i >= 6 else packed(i)
    L = Loop(m); res = {}; tmp = out/f'{name}-confirm.partial.npz'
    def save(): meta = dict(name=name, **prov, script=digest(__file__), run=digest(HERE/'run.py'), tasks2=digest(HERE/'tasks2.json'), constants=digest(out/f'{name}.npz'), elapsed=time.time()-t0); np.savez_compressed(tmp, meta=json.dumps(meta), **res)
    for task, rows in tasks.items():
        n = 8 if task != 'rooms' else 4; parts = {}
        for T in sorted({len(r['ids']) for r in rows}):                     # equal-length groups; no padding
          same = [b for b, r in enumerate(rows) if len(r['ids']) == T]; most = m.chunk//(T+1)
          for g in (same[a:a+most] for a in range(0, len(same), most)):
            S = [[EOT]+rows[b]['ids'] for b in g]; B, W = len(g), T+1
            pos = np.concatenate([j*W+np.asarray(rows[b]['scored']) for j, b in enumerate(g)]); tg = np.concatenate([np.asarray(rows[b]['ids'])[rows[b]['scored']] for b in g]); at = mx.array(pos)
            h23, h29, h35 = L.upto35(S); u23, u29 = rms(L.h11)+s23, rms(L.h17)+s29; fin, _ = L.suffix(h35); f0 = fin[at]; x = rms(h23); cN = x+s35
            first = mx.array((np.arange(B*W) % W == 0)[:, None]); q = np.zeros(B*W, bool); q[pos] = True; q = mx.array(q[:, None]); sub = dict(native=None, self=h35, reuse=x, corrN=cN, natQ=mx.where(q, rms(h35), cN), p2N=None)
            for arm, a in sub.items():
                f = fin if arm == 'native' else L.skip2(mx.where(first, h23, u23), mx.where(first, h29, u29)) if arm == 'p2N' else L.suffix(mx.where(first, h35, a))[0]
                for k, z in zip(('nll', 'kl', 'top'), binkle.score(m, f[at], f0, tg)):
                    into = parts.setdefault(f'{task}:{k}:{arm}', np.zeros((len(rows), n), z.dtype)); into[g] = z.reshape(B, n)
            parts.setdefault(f'{task}:target', np.zeros((len(rows), n), 'i8'))[g] = tg.reshape(B, n)
        res.update(parts); kind = np.array([r['kind'] for r in rows]); res[f'{task}:kind'] = kind; use = kind != 'space'
        print(name, task, f"native {parts[f'{task}:nll:native'][use].mean():.3f} top1 {(parts[f'{task}:top:native'] == parts[f'{task}:target'])[use].mean():.3f}",
              ' '.join(f"{a} {(parts[f'{task}:nll:{a}']-parts[f'{task}:nll:native'])[use].mean():+.3f}" for a in ('self', 'reuse', 'corrN', 'natQ', 'p2N')), f'{time.time()-t0:.0f}s', flush=True)
        save()
    # Is the prose shift worse on arithmetic only because it was fitted on other numbers of positions? Three fits, each on about as many.
    first = json.loads((HERE/'tasks.json').read_bytes())['tasks']; h23, _, h35 = L.upto35([[EOT]+r['ids'] for r in first['text']['cal']]); d = np.array(rms(h35)-rms(h23)).reshape(12, -1, D)[:, 1:]
    thirds = [mx.array(d[j::3].mean((0, 1))) for j in range(3)]; assert float(mx.abs(sum(thirds)/3-s35).max()) < 1e-4
    for task in ('arith', 'text'):
        rows = first[task]['eval']; S = [[EOT]+r['ids'] for r in rows]; B, W, n = len(S), len(S[0]), len(rows[0]['scored']); at = mx.array(np.concatenate([b*W+np.asarray(r['scored']) for b, r in enumerate(rows)])); tg = np.concatenate([np.asarray(r['ids'])[r['scored']] for r in rows])
        h23, _, h35 = L.upto35(S); f0 = L.suffix(h35)[0][at]; x = rms(h23); head = mx.array((np.arange(B*W) % W == 0)[:, None])
        for arm, s in (('native', None), *((f'third{j}', c) for j, c in enumerate(thirds))):
            f = f0 if s is None else L.suffix(mx.where(head, h35, x+s))[0][at]
            for k, z in zip(('nll', 'kl', 'top'), binkle.score(m, f, f0, tg)): res[f'{task}:{k}:{arm}'] = z.reshape(B, n)
        use = np.isin(np.array([r['kind'] for r in rows]), run.CONTENT[task]); print(name, task, ' '.join(f"third{j} {(res[f'{task}:nll:third{j}']-res[f'{task}:nll:native'])[use].mean():+.3f}" for j in range(3)), f'{time.time()-t0:.0f}s', flush=True)
    save(); tmp.rename(dest); print('saved', dest.name, digest(dest), f'{time.time()-t0:.0f}s')
if __name__ == '__main__': main(sys.argv[1])
