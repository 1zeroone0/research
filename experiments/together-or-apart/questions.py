"""What each group forecasts, and how it is answered from what the last measurement saved. questions.py text > questions.json; questions.py CHAINS.npz"""
import json, sys
import numpy as np
W = {'things': 'things (as in wordings.json, new passages)', 'bosses': 'who works in the same room as whom', 'cities': 'who lives in the same city as whom', 'colors': 'which thing has the same color as which'}
deep = lambda z, w, a: float(np.mean(a[np.isin(z[f'{w}:kind'], ('depth2', 'depth3'))]))
cost = lambda z, m, w, arm: deep(z, w, z[f'{m}:{w}:nll:{arm}'] - z[f'{m}:{w}:nll:untouched'])
Q = [q for w, t in W.items() for q in (
    (f'{w}_base', f'{t}: what the arm "prose" adds to the mean loss of Base', lambda z, w=w: cost(z, 'base', w, 'prose')),
    (f'{w}_gap', f'{t}: what the arm "prose" adds to the mean loss of Post, minus what it adds to that of Base', lambda z, w=w: cost(z, 'post', w, 'prose') - cost(z, 'base', w, 'prose')),
    (f'{w}_places', f'{t}: the mean loss of Post in the arm "places" minus that in the arm "prose"', lambda z, w=w: cost(z, 'post', w, 'places') - cost(z, 'post', w, 'prose')))]
if __name__ == '__main__':
    if sys.argv[1] == 'text': json.dump({q: t + ', on the questions at depth 2 or 3' for q, t, _ in Q}, sys.stdout, indent=1)
    else: z = np.load(sys.argv[1]); print(json.dumps({q: round(f(z), 5) for q, _, f in Q}))
