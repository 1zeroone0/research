"""Does what Post does differently follow its controllers, the gates that read one pass's result in the next? They are 28.3M of the numbers in a checkpoint.
Six models: each checkpoint as it is, with the other's controllers, and with its own changed by as much but in no order: the difference between the
two, its numbers shuffled within each matrix. A job for both: model /work/code /work/swap both swap.py"""
from parts import *
rows = {**{t: v['eval'] for t, v in tasks().items()}, **{t: few(v) for t, v in json.loads((HERE/'swap.json').read_bytes()).items()}}; res, meta = {}, {}
for name in ('base', 'post'):
    m, meta[name] = load(name); L = Loop(m); other = inkrun.Checkpoint(next(Path(os.environ['OTHER']).glob('model-*.safetensors'))); r = np.random.default_rng(22)
    own = {g: m.L[g[0]][g[1]] for g in GATES}; theirs = {(i, k): other.f32(f'model.llm.layers.{i}.{k}') for i, k in GATES}; gap = {g: np.array(theirs[g] - own[g]) for g in GATES}
    mixed = {g: own[g] + mx.array(r.permutation(d.ravel()).reshape(d.shape)) for g, d in gap.items()}
    for what, w in (('own', own), ('swapped', theirs), ('shuffled', mixed)):
        for (i, k), z in w.items(): m.L[i][k] = z
        s = shifts(L, tasks()['text']['cal'])
        def arms(b):
            yield 'untouched', b.second_half(b.h35)
            yield 'half_skipped', b.second_half(b.x23 + s['s35'])                      # visits 30-35 replaced by a constant
            yield 'pass2_skipped', b.third_pass(b.x11 + s['s23'], b.x17 + s['s29'])    # visits 18-29 replaced by a constant
            yield 'signal_removed', b.third_pass(b.h23, b.x29 - s['s29'])              # pass 2 kept, less the mean of what it adds
        for t, v in rows.items():
            got = measure(L, v, arms)
            if name == 'base' and what == 'own' and t in ('chain', 'arith', 'text'): known(got, t, dict(untouched='native', half_skipped='corrN', pass2_skipped='p2N'))
            line(f'{name} {what}', t, got); res.update({f'{name}:{what}:{t}:{k}': z for k, z in got.items()})
        res.update({f'{name}:{what}:{k}': np.array(z) for k, z in s.items() if '@' not in k})
    free(m)
res.update({f'{t}:kind': np.array([r['kind'] for r in v]) for t, v in rows.items()}); save('swap', res, meta)
