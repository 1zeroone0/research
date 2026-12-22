#!/usr/bin/env python3
"""check.py r0001 r0002 r0003: is every Base run the one from December, and is every Post run the same? Then the tables, and each prediction in default.nix.
It reads the replies Inkling gave, as the collector kept them on this Mac. With ../../data/python/packages/bin/python."""
import io, json, sys, tarfile, tempfile
from pathlib import Path
import numpy as np
here = Path(__file__).resolve().parent; kept = here.parent.parent/'data/jobs/results'; seen, wrong = {}, 0
for run in sys.argv[1:]:
    for f in sorted(kept.glob(f'{run}-*')):
        with open(f, 'rb') as r: head = json.loads(r.readline()); body = r.read()
        if head.get('exit') != 0: print(run, f.name, 'did not finish:', head.get('log', head.get('status'))[-200:]); continue
        with tarfile.open(fileobj=io.BytesIO(body)) as t: seen.update({(Path(m.name).name, run): t.extractfile(m).read() for m in t if m.name.endswith('.npz')})
load = lambda b: {k: v for k, v in np.load(io.BytesIO(b)).items() if k != 'meta'}
for name in ('base.npz', 'post.npz', 'base-confirm.npz', 'post-confirm.npz'):
    runs = [r for n, r in seen if n == name]; first = load((here/name).read_bytes() if name == 'base.npz' else seen[name, runs[0]]) if runs else {}
    for run in sys.argv[1:]:
        if run not in runs: print('MISSING', name, run); wrong += 1; continue
        got = load(seen[name, run]); same = sum(k in got and np.array_equal(first[k], got[k]) for k in first); ok = same == len(first) == len(got); wrong += not ok
        print('ok     ' if ok else 'DIFFERS', name, run, f'{same} of {len(first)} arrays equal', 'those of 19 December' if name == 'base.npz' else f'those of {runs[0]}')
if wrong or not seen: sys.exit(1)
sys.path.insert(0, str(here)); from report import report
with tempfile.TemporaryDirectory() as d:
    for n in ('base.npz', 'post.npz'): (Path(d)/n).write_bytes(seen[n, sys.argv[1]])
    report(f'{d}/base.npz', f'{d}/post.npz')

# The predictions, as the change in loss when the constant (corrN) stands in for visits 30 to 35. Mean [95% interval over sequences].
from report import per_seq
def loss(z, task, arm, kinds): # one number for each sequence
    use = np.isin(z[f'{task}:kind'], kinds); ok = use.any(1); return per_seq((z[f'{task}:nll:{arm}'] - z[f'{task}:nll:native'])[ok], use[ok])
def differ(a, b=None): # paired if b is None, else two separate sets of sequences
    r = np.random.default_rng(12); means = lambda v: v[r.integers(0, len(v), (20000, len(v)))].mean(1); d = means(a) - (0 if b is None else means(b))
    return f"{a.mean() - (0 if b is None else b.mean()):+.3f} [{np.quantile(d, .025):+.3f}, {np.quantile(d, .975):+.3f}]"
deep, shallow, z = ('depth2', 'depth3'), ('depth0', 'depth1'), {n: load(seen[n + '.npz', sys.argv[1]]) for n in ('base', 'post', 'base-confirm', 'post-confirm')}
print('\n== The predictions')
for n in ('base', 'post'):
    c = z[n + '-confirm']; right = lambda task, kinds: float((c[f'{task}:top:native'] == c[f'{task}:target'])[np.isin(c[f'{task}:kind'], kinds)].mean())
    for task, what in (('chain2', 'new chains'), ('rooms', 'chains in plain English')):
        print(f"{n} depth: {what}, deep minus shallow {differ(loss(c, task, 'corrN', deep) - loss(c, task, 'corrN', shallow))}; untouched it answers {right(task, deep):.0%} of the deep ones")
    print(f"{n} composition: deep new chains minus lists without links {differ(loss(c, 'chain2', 'corrN', deep), loss(c, 'flat', 'corrN', ('flat',)))}")
    for task, kind in (('arith', 'sum'), ('text', 'text')):
        whole = loss(z[n], task, 'corrN', (kind,)); print(f"{n} fit: {task}, a third of the positions minus all of them", ', '.join(differ(per_seq(c[f'{task}:nll:third{j}'] - z[n][f'{task}:nll:native'], np.isin(z[n][f'{task}:kind'], (kind,))) - whole) for j in range(3)))
for task, kinds in (('chain2', deep + shallow), ('flat', ('flat',)), ('rooms', deep + shallow)):
    print(f"not predicted: {task}, Post minus Base {differ(loss(z['post-confirm'], task, 'corrN', kinds) - loss(z['base-confirm'], task, 'corrN', kinds))}")
