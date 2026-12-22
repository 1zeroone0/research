"""Pass 2 adds nearly the same small vector, s29, to every token. Is that vector special, or would any direction the model uses do as much?
Each other direction has s29's length and is at right angles to it. removed: h29 less the direction, then pass 3. added: pass 2 is skipped and the direction
stands in for s29. A job for both: model /work/code /work/directions both directions.py"""
from parts import *
rows = {t: tasks()[t]['eval'] for t in ('text', 'arith', 'chain')}; res, meta = {}, {}
for name in ('base', 'post'):
    m, meta[name] = load(name); L = Loop(m); cal = tasks()['text']['cal']; s = shifts(L, cal); s29 = np.array(s['s29'], 'f8'); size = np.linalg.norm(s29); X, late = [], []
    for idx, W in batches(m, cal): b = Batch(L, cal, idx, W); inner = ~np.array(b.first)[:, 0]; X.append(np.array(b.x29)[inner]); late.append(np.array(rms(L.second(3, b.h35, b.m3)))[inner])
    X, late = np.concatenate(X).astype('f8'), np.concatenate(late); r = np.random.default_rng(2212)
    def fit(v): v = v - s29 * (v @ s29) / (s29 @ s29); return v * size / np.linalg.norm(v)
    d = {'signal': s29}; axes = np.linalg.svd(X - X.mean(0), full_matrices=False)[2]
    for j in range(4): d[f'random{j}'] = fit(r.standard_normal(D))                                   # no direction in particular
    for j in range(8): d[f'axis{j}+'] = fit(axes[j]); d[f'axis{j}-'] = -d[f'axis{j}+']                   # those along which tokens differ most
    for j in range(8): a, c = r.choice(len(X), 2, replace=False); d[f'tokens{j}'] = fit(X[a] - X[c])     # from one real token to another
    d['s23'] = fit(np.array(s['s23'], 'f8')); d['pass3'] = fit(late.mean(0) - X.mean(0))                 # what the other passes add
    v = {k: mx.array(z.astype('f4')) for k, z in d.items()}
    def arms(b):
        yield 'untouched', b.second_half(b.h35)
        for k, z in v.items(): yield f'removed:{k}', b.third_pass(b.h23, b.x29 - z)
        yield 'added:nothing', b.third_pass(b.x11 + s['s23'], b.x17)
        for k, z in v.items():
            if k[-1] not in '4567' and k[:-1] not in ('axis4', 'axis5', 'axis6', 'axis7'): yield f'added:{k}', b.third_pass(b.x11 + s['s23'], b.x17 + z)
    for t, z in rows.items():
        got = measure(L, z, arms)
        if name == 'base': known(got, t, {'untouched': 'native', 'added:signal': 'p2N'})
        line(name, t, got); res.update({f'{name}:{t}:{k}': a for k, a in got.items()})
    res[f'{name}:size'] = np.array(size); free(m)
res.update({f'{t}:kind': np.array([r['kind'] for r in v]) for t, v in rows.items()}); save('directions', res, meta)
