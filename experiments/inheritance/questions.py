"""The questions of the forecast, and how each is answered from what the two measurements saved. questions.py text > questions.json; questions.py SWAP.npz DIRECTIONS.npz
steps: how many earlier findings have to be put together to answer it. 0: one of them measured this very thing. 1: one of them, and a change it did not make. 2: two or more.
Set before anything was measured, and not shown to those who forecast."""
import json, sys
import numpy as np
PROSE = 'the 6 prose texts of tasks.json'; SUMS = 'share of the 160 answer tokens of the two-digit sums (arith, kind "sum") it gets right'; DEEP = 'share of the 64 chain questions at depth 2 or 3 it answers right'
Q = [ # id, steps, the question, where the answer is
 ('s1', 2, f"swap.py: Base with Post's controllers, arm pass2_skipped: {SUMS}", lambda s, d: right(s, 'base:swapped', 'arith', 'pass2_skipped')),
 ('s2', 2, f"swap.py: Post with Base's controllers, arm pass2_skipped: {SUMS}", lambda s, d: right(s, 'post:swapped', 'arith', 'pass2_skipped')),
 ('s3', 2, f"swap.py: Base with Post's controllers, arm signal_removed: {SUMS}", lambda s, d: right(s, 'base:swapped', 'arith', 'signal_removed')),
 ('s4', 2, f"swap.py: Post with Base's controllers, arm signal_removed: {SUMS}", lambda s, d: right(s, 'post:swapped', 'arith', 'signal_removed')),
 ('s5', 1, f"swap.py: mean loss of Base with Post's controllers minus that of Base, both untouched, on {PROSE}", lambda s, d: loss(s, 'base:swapped', 'text', 'untouched') - loss(s, 'base:own', 'text', 'untouched')),
 ('s6', 1, f"swap.py: mean loss of Post with Base's controllers minus that of Post, both untouched, on {PROSE}", lambda s, d: loss(s, 'post:swapped', 'text', 'untouched') - loss(s, 'post:own', 'text', 'untouched')),
 ('s7', 1, f"swap.py: mean loss of Base with shuffled controllers minus that of Base, both untouched, on {PROSE}", lambda s, d: loss(s, 'base:shuffled', 'text', 'untouched') - loss(s, 'base:own', 'text', 'untouched')),
 ('s8', 1, f"swap.py: Post with shuffled controllers, untouched: {SUMS}", lambda s, d: right(s, 'post:shuffled', 'arith', 'untouched')),
 ('s9', 1, f"swap.py: Base with Post's controllers, untouched: {DEEP}", lambda s, d: right(s, 'base:swapped', 'chain', 'untouched')),
 ('s10', 2, f"swap.py: Base with Post's controllers, arm half_skipped: {DEEP}", lambda s, d: right(s, 'base:swapped', 'chain', 'half_skipped')),
 ('s11', 2, "swap.py: Post with Base's controllers: mean loss in arm half_skipped minus untouched, on the 64 chain questions at depth 2 or 3", lambda s, d: cost(s, 'post:swapped', 'chain', 'half_skipped')),
 ('s12', 1, "swap.py: what half_skipped adds to the mean loss of Post minus what it adds to that of Base, each with its own controllers, on the questions at depth 2 or 3 of the new passages called bosses", lambda s, d: cost(s, 'post:own', 'bosses', 'half_skipped') - cost(s, 'base:own', 'bosses', 'half_skipped')),
 ('d1', 0, f"directions.py: Base, what removed:signal adds to the mean loss on {PROSE}", lambda s, d: cost(d, 'base', 'text', 'removed:signal')),
 ('d2', 0, f"directions.py: Post, what removed:signal adds to the mean loss on {PROSE}", lambda s, d: cost(d, 'post', 'text', 'removed:signal')),
 ('d3', 0, f"directions.py: Base, arm removed:signal: {SUMS}", lambda s, d: right(d, 'base', 'arith', 'removed:signal')),
 ('d4', 0, f"directions.py: Post, arm removed:signal: {SUMS}", lambda s, d: right(d, 'post', 'arith', 'removed:signal')),
 ('d5', 0, f"directions.py: Base, what removing a random direction adds to the mean loss on {PROSE}, averaged over random0 to random3", lambda s, d: np.mean([cost(d, 'base', 'text', f'removed:random{j}') for j in range(4)])),
 ('d6', 0, f"directions.py: Post, arm added:signal: {SUMS}", lambda s, d: right(d, 'post', 'arith', 'added:signal')),
 ('d7', 1, f"directions.py: Base, what removing a direction between two tokens adds to the mean loss on {PROSE}, the median over tokens0 to tokens7", lambda s, d: np.median([cost(d, 'base', 'text', f'removed:tokens{j}') for j in range(8)])),
 ('d8', 1, f"directions.py: Base, what removing an axis adds to the mean loss on {PROSE}, the largest over the 16 arms removed:axis0+ to removed:axis7-", lambda s, d: max(cost(d, 'base', 'text', f'removed:axis{j}{e}') for j in range(8) for e in '+-')),
 ('d9', 1, f"directions.py: Post, over the 16 arms removed:axis0+ to removed:axis7-, the lowest {SUMS}", lambda s, d: min(right(d, 'post', 'arith', f'removed:axis{j}{e}') for j in range(8) for e in '+-')),
 ('d10', 2, f"directions.py: Base, over every added arm but nothing, signal and the four random ones, the highest {SUMS}", lambda s, d: max(right(d, 'base', 'arith', a) for a in others(d))),
 ('d11', 2, f"directions.py: Base, over every added arm but nothing, signal and the four random ones, the least it adds to the mean loss on {PROSE}", lambda s, d: min(cost(d, 'base', 'text', a) for a in others(d))),
 ('d12', 1, f"directions.py: Base, what removed:pass3 adds to the mean loss on {PROSE}", lambda s, d: cost(d, 'base', 'text', 'removed:pass3')),
]
KINDS = {'arith': ('sum',), 'text': ('text',), 'chain': ('depth2', 'depth3'), 'bosses': ('depth2', 'depth3'), 'things': ('depth2', 'depth3')}
def pick(z, who, task, what): return z[f'{who}:{task}:{what}'][np.isin(z[f'{task}:kind'], KINDS[task])]
def right(z, who, task, arm): return float(pick(z, who, task, f'right:{arm}').mean())
def loss(z, who, task, arm): return float(pick(z, who, task, f'nll:{arm}').mean())
def cost(z, who, task, arm): return loss(z, who, task, arm) - loss(z, who, task, 'untouched')
def others(d): return sorted({k.split(':', 3)[3] for k in d.files if k.startswith('base:text:nll:added:') and k.split(':')[4] not in ('nothing', 'signal') and not k.split(':')[4].startswith('random')})
if __name__ == '__main__':
    if sys.argv[1] == 'text': json.dump({q: t for q, _, t, _ in Q}, sys.stdout, indent=1)
    else: s, d = np.load(sys.argv[1]), np.load(sys.argv[2]); print(json.dumps({q: round(float(f(s, d)), 5) for q, _, _, f in Q}))
