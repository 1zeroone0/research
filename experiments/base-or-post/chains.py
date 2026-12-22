"""What replacing visits 30-35 by a constant costs on chains of facts in plain English, in Base and in Post.
chains.py make SEED COUNT CHAINS ORDER: makes COUNT passages in each wording of wordings.json, and 24 others to fit on. chains.py FILE.json: uses those in the file. A job for both.
prose: the constant is fitted on prose. same: on other passages in the same wording. places: that too, with one constant for the answers and one for all other
tokens. answers_live: the prose constant everywhere but at the answers. pass2_skipped: all of pass 2 replaced by its two prose constants instead."""
from parts import *
import passages
if sys.argv[1] == 'make':
    seed, count, chains, order = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; made = lambda s, n: passages.make(os.environ['WEIGHTS'] + '/tokenizer.json', s, n, chains, order, list(passages.WORDINGS))
    given = dict(fit=made(seed + '-fit', 24), test=made(seed, count))
else: given = json.loads((HERE/sys.argv[1]).read_bytes())
given['test'] = {w: few(v) for w, v in given['test'].items()}; res, meta = {}, {}
for name in ('base', 'post'):
    m, meta[name] = load(name); L = Loop(m); p = shifts(L, tasks()['text']['cal'])
    for w, rows in given['test'].items():
        s = shifts(L, given['fit'][w])
        def arms(b):
            yield 'untouched', b.second_half(b.h35)
            yield 'prose', b.second_half(b.x23 + p['s35'])
            yield 'same', b.second_half(b.x23 + s['s35'])
            yield 'places', b.second_half(mx.where(b.asked, b.x23 + s['s35@answer'], b.x23 + s['s35@rest']))
            yield 'answers_live', b.second_half(mx.where(b.asked, b.x35, b.x23 + p['s35']))
            yield 'pass2_skipped', b.third_pass(b.x11 + p['s23'], b.x17 + p['s29'])
        got = measure(L, rows, arms); kind = np.array([r['kind'] for r in rows])
        for what, use in (('0-1', np.isin(kind, ('depth0', 'depth1'))), ('2-3', np.isin(kind, ('depth2', 'depth3')))): line(name, f'{w} depth {what}', {k: z[use] for k, z in got.items()})
        res.update({f'{name}:{w}:{k}': z for k, z in got.items()}); res[f'{w}:kind'] = kind
    free(m)
save('chains', res, meta)
