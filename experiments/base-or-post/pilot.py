"""How well does each checkpoint answer, untouched? Only this chose how many chains the measured passages have. pilot.py  (a job for both)"""
import collections, gc, json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent/'inkling'))
import binkle, passages
from binkle import mx
def answers(m, rows): # top-1 at each question, in batches of one length
    out = [None] * len(rows)
    for T in sorted({len(r['ids']) for r in rows}):
        same = [i for i, r in enumerate(rows) if len(r['ids']) == T]; most = m.chunk // (T + 1)
        for g in (same[a:a+most] for a in range(0, len(same), most)):
            y = m.final(m.advance(m.start([[199999] + rows[i]['ids'] for i in g]), 48)); at = np.concatenate([j*(T+1) + np.asarray(rows[i]['scored']) for j, i in enumerate(g)])
            top = np.array(mx.argmax(binkle.logp(m, y[mx.array(at)]), -1)); mx.clear_cache(); k = 0
            for i in g: n = len(rows[i]['scored']); out[i] = top[k:k+n] == np.asarray(rows[i]['ids'])[rows[i]['scored']]; k += n
    return out
for name in ('base', 'post'):
    if name == 'post': os.environ['WEIGHTS'] = os.environ['OTHER']
    m, _ = binkle.load(name); packed, store = m.packed, {}
    def keep(i):
        if i not in store: store[i] = packed(i)
        return store[i]
    m.packed = keep
    for chains in (2, 3, 4):
        for order in ('mixed', 'grouped'):
            for w, rows in passages.make(os.environ['WEIGHTS'] + '/tokenizer.json', 'pilot', 24, chains, order, list(passages.WORDINGS)).items():
                hit = collections.defaultdict(list)
                for r, a in zip(rows, answers(m, rows)): [hit[k].append(bool(z)) for k, z in zip(r['kind'], a)]
                print(name, chains, order, w, ' '.join(f'{k[-1]}:{np.mean(v):.2f}' for k, v in sorted(hit.items())), flush=True)
    del m, packed, keep, store; gc.collect(); mx.clear_cache()
