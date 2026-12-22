#!/usr/bin/env python3
"""given.py: put together what each condition inherits, in given/ (not in Git), from the log and results on this Mac. No file here may hold weights.
conclusion: what five earlier findings and the first experiment concluded, one line each. data: what they measured, with the scripts that did. history: both, and the whole log,
designs, summaries and reports."""
import io, json, re, shutil, sys, tarfile
from pathlib import Path
here = Path(__file__).resolve().parent; top = here.parents[1]; sys.path.insert(0, str(top/'system/hosts/mac')); from work import kept
old = top/'data/history/inkling-search'; out = here/'given'; shutil.rmtree(out, ignore_errors=True)
art = lambda n: old/f'artifacts/b46377af67464a6ee3ff7f35-{n}'; log = {r['id']: r for r in map(json.loads, open(old/'.commons/communal/log.jsonl'))}
FROM = {'c-0156': (12, ['base.npz', 'tasks2.json']), 'c-0226': (22, ['msg_ctrl.py', 'msg_ctrl-base.npz']), 'c-0228': (26, ['phase_switch.py', 'base.npz', 'post.npz']), 'c-0233': (36, ['analyze_aq_weights.py', 'weights_diff_report.json'])}
MORE = {12: ['design.md', 'base-report.json', 'base-depth.json', 'strata.json', 'report.py', 'depth.py'], 22: ['design_msg_ctrl.md', 'msg_ctrl_base.txt', 'msg_ctrl_base_report.json'], 26: ['design.md', 'summary.md', 'report.json', 'analyze.py'], 32: ['design.md', 'prompt_lazy.py', 'demand-base-report.json'], 36: ['design-aq-weights.md', 'weights_diff_report.txt']}
def put(src, to): to.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(src, to)
lines = [f"{i}: {log[i]['title']}" for i in ('c-0156', 'c-0226', 'c-0228', 'c-0232', 'c-0233')]
lines.append('skipped-visits: Post does as Base: a constant in place of visits 30-35 costs more the deeper the chain. Not predicted: on chains in plain English it costs Post twice what it costs Base')
def conclusion(d): (d/'conclusions.txt').parent.mkdir(parents=True, exist_ok=True); (d/'conclusions.txt').write_text('\n'.join(lines) + '\n')
def data(d):
    for i, (n, files) in FROM.items(): [put(art(n)/f, d/i/f) for f in files]
    first = top/'experiments/skipped-visits'; [put(first/f, d/'skipped-visits'/f) for f in ('confirm.py', 'tasks2.json')]
    for f in (top/'data/jobs/results').glob('r0001-*'): # Inkling's own replies
        with open(f, 'rb') as r: r.readline(); t = tarfile.open(fileobj=io.BytesIO(r.read()))
        for m in t:
            if m.name.endswith('.npz'): (d/'skipped-visits'/Path(m.name).name).write_bytes(t.extractfile(m).read())
def said(run): # the last answer in a conversation of the first experiment
    found = []; talk = kept(run, r'\./conversations/main/3\.jsonl')['conversations/main/3.jsonl']
    def text(v): [text(x) for x in (v.values() if isinstance(v, dict) else v)] if isinstance(v, (dict, list)) else found.append(v) if isinstance(v, str) and len(v) > 400 and ' ' in v else None
    [text(json.loads(l)) for l in talk.splitlines() if l.startswith('{')]; return max(found, key=len) if found else ''
conclusion(out/'conclusion'); data(out/'data'); conclusion(out/'history'); data(out/'history')
put(old/'.commons/communal/log.jsonl', out/'history/log.jsonl')
for n, files in MORE.items(): i = next((k for k, v in FROM.items() if v[0] == n), 'c-0232'); [put(art(n)/f, out/'history'/i/f) for f in files]
for run in ('r0001', 'r0002', 'r0003'): (out/f'history/skipped-visits/said-{run}.txt').write_text(said(run))
import numpy as np
for f in out.rglob('*'): # weights are big or named as such; a mean of states has at most one number for each of 2,304 channels
    if f.suffix == '.npz':
        z = np.load(f); big = {k: z[k].shape for k in z.files if z[k].dtype.kind == 'f' and D in z[k].shape and z[k].size > 40 * D} if (D := 2304) else {}
        named = [k for k in z.files if re.search('weight|experts|embed', k)]; assert not big and not named, (f, big, named)
for c in sorted(out.iterdir()): fs = [f for f in c.rglob('*') if f.is_file()]; print(c.name, len(fs), 'files', sum(f.stat().st_size for f in fs) >> 10, 'KB'); assert not any(b'@roone' in f.read_bytes() for f in fs)
