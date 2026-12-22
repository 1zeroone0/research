"""Offline tables for run.py output; no weights, no MLX.  PY -B report.py base.npz [post.npz]   writes NAME-report.json beside each input.
Clusters are sequences. dNLL = arm - native on the true token, native misses included. Scaffold tokens (the space before a digit) are excluded."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import t as student
CELLS = [('chain', ('depth0',)), ('chain', ('depth1',)), ('chain', ('depth2',)), ('chain', ('depth3',)), ('chain', ('depth0', 'depth1', 'depth2', 'depth3')), ('repeat', ('copy',)), ('arith', ('sum',)), ('text', ('text',))]
ARMS = ('self', 'zero', 'reuse', 'corrN', 'corrT', 'corrS', 'natQ', 'natC', 'p2N', 'p2T', 'skip3')
def ci(m):
    n = len(m); b = np.sort(m[np.random.default_rng(12).integers(0, n, (20000, n))].mean(1)); q = lambda p: float(np.quantile(b, p)); se = m.std(ddof=1)/n**.5
    return dict(mean=float(m.mean()), boot95=[q(.025), q(.975)], up_boot=q(.95), up_t=float(m.mean()+student.ppf(.95, n-1)*se), clusters=n, worse=int((m > 0).sum()))
def per_seq(z, use): return np.where(use, z, 0).sum(1)/use.sum(1)
def table(path):
    Z = np.load(path); info = json.loads(str(Z['meta'])); out = {}
    print(f"\n== {info['name']}  parity {info['parity']:.1e}  {info['elapsed']:.0f}s  peak {info['peak_gb']:.1f} GB")
    for task, kinds in CELLS:
        if f'{task}:nll:native' not in Z: continue
        use = np.isin(Z[f'{task}:kind'], kinds); nat = Z[f'{task}:nll:native']; tg = Z[f'{task}:target']; cell = f"{task}/{kinds[0] if len(kinds) == 1 else 'all'}"
        acc0 = float((Z[f'{task}:top:native'] == tg)[use].mean()); out[cell] = dict(targets=int(use.sum()), native_nll=float(nat[use].mean()), native_top1=acc0, arms={})
        print(f"\n{cell}: {use.sum()} targets, {len(use)} sequences, native NLL {nat[use].mean():.3f} top-1 {acc0:.3f}\n  arm      dNLL   [boot95]           up95 boot/t     worse   top1   KL     suffix route overlap/8  cos")
        for arm in ARMS:
            k = f'{task}:nll:{arm}'
            if k not in Z: continue
            r = ci(per_seq(Z[k]-nat, use)); r.update(top1=float((Z[f'{task}:top:{arm}'] == tg)[use].mean()), kl=float(Z[f'{task}:kl:{arm}'][use].mean()))
            r['route'] = float(Z[f'{task}:route:{arm}'][use].mean()) if f'{task}:route:{arm}' in Z else None; r['cos'] = float(Z[f'{task}:cos:{arm}'][use].mean()) if f'{task}:cos:{arm}' in Z else None
            r['within'] = r['up_boot'] < .02 and r['up_t'] < .02; out[cell]['arms'][arm] = r
            print(f"  {arm:6s} {r['mean']:+.4f} [{r['boot95'][0]:+.3f},{r['boot95'][1]:+.3f}] {r['up_boot']:+.3f}/{r['up_t']:+.3f} {r['worse']:3d}/{r['clusters']} {r['top1']:.3f} {r['kl']:.3f}  {r['route'] if r['route'] is None else round(r['route'], 2)}  {r['cos'] if r['cos'] is None else round(r['cos'], 3)} {'WITHIN' if r['within'] else ''}")
        for a, b in (('corrN', 'reuse'), ('corrT', 'corrN'), ('corrS', 'corrN'), ('natQ', 'corrN'), ('natC', 'corrN'), ('p2N', 'corrN'), ('p2T', 'p2N')):
            if f'{task}:nll:{a}' in Z:
                r = out[cell].setdefault('pairs', {})[f'{a}-{b}'] = ci(per_seq(Z[f'{task}:nll:{a}']-Z[f'{task}:nll:{b}'], use)); print(f"    {a}-{b} {r['mean']:+.4f} [{r['boot95'][0]:+.3f},{r['boot95'][1]:+.3f}]")
    sec = {k: np.array([v[str(i)] for i in range(48)]) for k, v in info['visit_seconds'].items()}
    out['seconds'] = {k: dict(visits_6_47=float(v[6:].sum()), visits_30_35=float(v[30:36].sum())) for k, v in sec.items()}; print('\nnative visit seconds (0-5 stream weights, excluded)', out['seconds'])
    c = {a: Z[f'shift:{a}:all'] for a in ('text', 'chain', 'repeat', 'arith')}; cs = lambda a, b: float(a @ b/np.linalg.norm(a)/np.linalg.norm(b))
    out['shift'] = {a: dict(cos_to_text=cs(c[a], c['text']), rms=float(np.sqrt((c[a]**2).mean()))) for a in c}; print('shifts', out['shift'])
    Path(path).with_name(info['name']+'-report.json').write_text(json.dumps(out, indent=1)); return {k: Z[k] for k in Z.files}
def report(*paths):
    got = [table(p) for p in paths]
    if len(got) == 2:
        A, B = got; print('\n== Post minus Base dNLL, same sequences')
        for task, kinds in CELLS:
            use = np.isin(A[f'{task}:kind'], kinds); assert (A[f'{task}:target'] == B[f'{task}:target']).all()
            for arm in ('reuse', 'corrN', 'p2N', 'skip3'):
                r = ci(per_seq((B[f'{task}:nll:{arm}']-B[f'{task}:nll:native'])-(A[f'{task}:nll:{arm}']-A[f'{task}:nll:native']), use)); print(f"{task}/{kinds[0] if len(kinds) == 1 else 'all'} {arm} {r['mean']:+.4f} [{r['boot95'][0]:+.3f},{r['boot95'][1]:+.3f}]")
        s = lambda Z: Z['shift:text:all']; print('cos(Base shift, Post shift)', float(s(A) @ s(B)/np.linalg.norm(s(A))/np.linalg.norm(s(B))))

if __name__ == '__main__': report(*sys.argv[1:])
