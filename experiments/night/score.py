#!/usr/bin/env python3
"""score.py: what the night's forecasts were worth. Reads the forecasts as check.py printed them inside each computer, and the results as Inkling returned them to this Mac.
Nothing here decides what counts as a good result: the predictions are in ../inheritance and ../together-or-apart, written before. With ../../data/python/packages/bin/python."""
import glob, io, itertools, json, os, re, subprocess, sys, tarfile
from pathlib import Path
import numpy as np
top = Path(__file__).resolve().parents[2]; os.chdir(top); sys.path.insert(0, str(top/'system/hosts/mac')); from work import kept, tokens, SSH, out
PY = sys.executable; LAB = 'sudo -n /run/current-system/sw/bin/lab '
def plan(name): return json.load(open(max([f for f in glob.glob(f'data/experiments/{name}-*.json') if re.fullmatch(name + '-[0-9a-f]{16}.json', Path(f).name)], key=os.path.getmtime)))
def answers(script, questions, *names): # from the Inkling replies of the measurement
    found = {}
    for f in glob.glob('data/jobs/results/*'):
        with open(f, 'rb') as r: head = json.loads(r.readline()); body = r.read()
        if head.get('exit') == 0 and Path(f).name.split('-')[0] in MEASURED:
            for m in (t := tarfile.open(fileobj=io.BytesIO(body))): m.name.endswith('.npz') and found.__setitem__(Path(m.name).name, t.extractfile(m).read())
    if not all(n in found for n in names): return None
    d = Path('data/work/answers'); d.mkdir(parents=True, exist_ok=True); [(d/n).write_bytes(found[n]) for n in names]
    return json.loads(subprocess.run([PY, questions, *(str(d/n) for n in names)], capture_output=True, text=True, check=True).stdout)
def score(f, truth): return {q: (h - l) + 10 * max(l - truth[q], truth[q] - h, 0) for q, (l, h) in f.items()}
def boot(d, n=20000): d = np.asarray(d, float); r = np.random.default_rng(22); m = d[r.integers(0, len(d), (n, len(d)))].mean(1); return f'{d.mean():+.3f} [{np.quantile(m, .025):+.3f}, {np.quantile(m, .975):+.3f}]'
status = {c['id']: c for c in json.loads(out(*SSH, LAB + 'status'))}; MEASURED = {status[i]['run'] for i in plan('base-or-post')['computers'] if i in status}
def own(text, a, shared): # what this agent forecast. Agents also print shortened copies, which are skipped, and in a shared computer each other's
    fs = {}
    for path, f in re.findall(r'FORECAST (\S+) (\{[^{}]*\})', text):
        try: f = json.loads(f)
        except ValueError: continue
        if not shared or Path(path).parent == Path('/work')/a: fs[Path(path).name] = f
    return fs
def read(p): # [(group, what, run, {agent: {file: forecast}}, {agent: tokens}, how many times it opened a connection)]
    for g, v in sorted(p['names'].items()):
        for what, i in sorted(v.items()):
            if i not in status: print('never ran:', g, what); continue
            run = status[i]['run']; k = kept(run, r'\./trace/[a-z0-9]+\.jsonl', r'\./trace/kernel\.txt', r'\./conversations/[a-z0-9]+/\d+\.jsonl'); fs, ts = {}, {}
            for a, d in p['computers'][i]['agents'].items():
                text = k.get(f'trace/{a}.jsonl', '').replace('\\"', '"'); fs[a] = own(text, a, len(p['computers'][i]['agents']) > 1)
                ts[a] = [tokens(k.get(f'conversations/{a}/{n}.jsonl', '')) for n in range(1, len(d['requests']) + 1)]
            yield g, what, run, fs, ts, len(set(re.findall(r' tcp (\S+)', k.get('trace/kernel.txt', ''))))
def inheritance():
    truth = answers('inheritance', 'experiments/inheritance/questions.py', 'swap.npz', 'directions.npz'); text = Path('experiments/inheritance/questions.py').read_text(); steps = {q: int(n) for q, n in re.findall(r"\('([sd]\d+)', (\d),", text)}; got = {}
    for g, what, run, fs, ts, net in read(plan('inheritance')):
        model, cond = what.split(', '); f = fs['main'].get('forecast.json')
        if f is None: print('no forecast:', run, g, what); continue
        got[g, model, cond] = dict(f=f, t=ts['main'][0], run=run); net and print(f'opened {net} connections:', run, g, what)
    print(f'\n== Inheritance: {len(got)} forecasts'); conds = sorted({k[2] for k in got}); models = sorted({k[1] for k in got})
    if truth is None: return print('the measurements have not returned yet')
    for v in got.values(): v['s'] = score(v['f'], truth)
    mean = lambda ks, qs: np.mean([[got[k]['s'][q] for q in qs] for k in ks]) if ks else float('nan'); every = list(truth)
    print('mean score, lower is better'.ljust(34), ''.join(f'{c:>14}' for c in conds))
    for m in [None, *models]: print((m or 'all').ljust(34), ''.join(f"{mean([k for k in got if k[2] == c and m in (None, k[1])], every):14.3f}" for c in conds), ' n', [sum(k[2] == c and m in (None, k[1]) for k in got) for c in conds])
    for n in (0, 1, 2): qs = [q for q in every if steps[q] == n]; print(f'  {n} steps ({len(qs)} questions)'.ljust(34), ''.join(f'{mean([k for k in got if k[2] == c], qs):14.3f}' for c in conds))
    inside = lambda c: np.mean([l <= truth[q] <= h for k, v in got.items() if k[2] == c for q, (l, h) in v['f'].items()]); print('results inside the 80% intervals'.ljust(34), ''.join(f'{inside(c):14.0%}' for c in conds))
    for name in ('in', 'cached', 'out'): print(f'tokens {name}, thousands, median'.ljust(34), ''.join(f"{np.median([v['t'].get(name, 0) for k, v in got.items() if k[2] == c]) / 1e3:14.0f}" for c in conds))
    print('\npaired by sample and model: difference in mean score [95% interval over pairs]')
    for a, b in itertools.combinations(conds, 2):
        ks = [(g, m) for g, m, c in got if c == a and (g, m, b) in got]; d = lambda qs: [np.mean([got[g, m, a]['s'][q] - got[g, m, b]['s'][q] for q in qs]) for g, m in ks]
        if ks: print(f'  {a} minus {b}'.ljust(34), boot(d(every)), f'better in {sum(x < 0 for x in d(every))} of {len(ks)};', ' '.join(f'{n} steps {np.mean(d([q for q in every if steps[q] == n])):+.3f}' for n in (0, 1, 2)))
    ks = [(g, m) for g, m, c in got if c == conds[1] and (g, m, conds[3]) in got] if len(conds) == 4 else []
    lead = lambda n: np.array([np.mean([got[g, m, conds[1]]['s'][q] - got[g, m, conds[3]]['s'][q] for q in every if steps[q] == n]) for g, m in ks])
    if ks: print('  prediction `depth`: the history\'s lead over the conclusion, two steps minus none', boot(lead(2) - lead(0)))
    print('\nquestion steps result, then the median interval of each condition')
    for q in every: print(f'  {q:4} {steps[q]} {truth[q]:8.3f}  ', '  '.join(f"{c[0]} [{np.median([v['f'][q][0] for k, v in got.items() if k[2] == c]):.2f}, {np.median([v['f'][q][1] for k, v in got.items() if k[2] == c]):.2f}]" for c in conds))
def together():
    truth = answers('together-or-apart', 'experiments/together-or-apart/questions.py', 'chains.npz'); each, spent, groups = {}, {}, {}
    for g, what, run, fs, ts, net in read(plan('together-or-apart')):
        how = what.split()[0]
        for a, f in fs.items():
            spent.setdefault((g, how), []).append(sum(t.get('in', 0) + t.get('out', 0) for t in ts[a])); missing = {'before.json', 'after.json'} - set(f); missing and print('no', *sorted(missing), 'from', run, g, how, a)
            for w, v in f.items(): each[g, how, a, w.removesuffix('.json')] = v
    print(f'\n== Together or apart: {len(each)} forecasts')
    if truth is None: return print('the measurement has not returned yet')
    for (g, how, a, w), f in each.items(): groups.setdefault((g, how, w), []).append(f)
    total = lambda f: np.mean(list(score(f, truth).values())); joint = {k: total({q: [float(np.median([f[q][e] for f in fs])) for e in (0, 1)] for q in truth}) for k, fs in groups.items()}
    print('score, lower is better'.ljust(26), *(f'{h + " " + w:>16}' for h in ('together', 'apart') for w in ('before', 'after')))
    for g in sorted({k[0] for k in joint}): print(f'  {g}, the group\'s median'.ljust(26), *(f"{joint.get((g, h, w), float('nan')):16.3f}" for h in ('together', 'apart') for w in ('before', 'after')), f"   tokens {sum(spent.get((g, 'together'), [0])) / 1e3:.0f}k, {sum(spent.get((g, 'apart'), [0])) / 1e3:.0f}k")
    one = {k: total(f) for k, f in each.items()}; print('  one agent, on average'.ljust(26), *(f"{np.mean([v for k, v in one.items() if k[1] == h and k[3] == w] or [np.nan]):16.3f}" for h in ('together', 'apart') for w in ('before', 'after')))
    for h in ('together', 'apart'): d = [one[k] - one[(*k[:3], 'before')] for k in one if k[1] == h and k[3] == 'after' and (*k[:3], 'before') in one]; d and print(f'  after minus before, {h}'.ljust(26), boot(d))
    d = [joint[g, 'together', 'after'] - joint[g, 'apart', 'after'] for g in sorted({k[0] for k in joint}) if (g, 'together', 'after') in joint and (g, 'apart', 'after') in joint]; d and print('  together minus apart, after, each group:', [round(float(x), 3) for x in d])
    print('\nquestion, result, median interval after: together, apart')
    for q in truth: print(f'  {q:14} {truth[q]:7.3f} ', '  '.join(f"[{np.median([f[q][0] for k, fs in groups.items() if k[1] == h and k[2] == 'after' for f in fs]):.2f}, {np.median([f[q][1] for k, fs in groups.items() if k[1] == h and k[2] == 'after' for f in fs]):.2f}]" for h in ('together', 'apart')))
def rehearsed(): # waits for the rehearsal's group to end. Did both agents finish every request, and forecast before and after?
    import time; i = plan('night-rehearsal')['names']['rehearsal']['group']
    while (c := next(x for x in json.loads(out(*SSH, LAB + 'status')) if x['id'] == i))['active']: time.sleep(20)
    said = out(*SSH, LAB + f"archive {c['run']} | zstd -dc | tar -xf - -O --wildcards './trace/*.jsonl'"); n = {(w, a) for a, w in re.findall(r'FORECAST /work/([ab])/(before|after)\.json', said)}; fine = all(a['requests'] == ['finished'] * a['asked'] for a in c['agents'].values()) and len(n) == 4
    print('rehearsal:', {a: v['requests'] for a, v in c['agents'].items()}, len(n), 'of 4 forecasts', 'passed' if fine else 'FAILED'); return fine
if sys.argv[1:] == ['rehearsal']: sys.exit(not rehearsed())
inheritance(); together()
