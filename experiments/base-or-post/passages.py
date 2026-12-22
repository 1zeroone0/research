"""Chains of facts in plain English, in several wordings. passages.py TOKENIZER SEED COUNT CHAINS ORDER WORDING... > passages.json. The wordings are in wordings.json.
Each passage holds CHAINS chains of four linked sentences and asks one question of each, at depths 0 to 3 in turn. ORDER is mixed or grouped.
Every answer is one token. The word before it is the same whatever the answer is."""
import json, random, sys
from pathlib import Path
WORDINGS = json.loads(Path(__file__).with_name('wordings.json').read_text()) # names, answers, a chain's first sentence, every later one, the question up to its answer, its end
def passage(r, enc, wording, chains, order, turn):
    names, answers, first, later, question, end = WORDINGS[wording].values(); n, v = r.sample(names, 4 * chains), r.sample(answers, chains)
    said = [[(first if d == 0 else later).format(a=n[4*c+d], b=n[4*c+d-1], v=v[c]) for d in range(4)] for c in range(chains)]
    turns = [c for c in range(chains) for _ in range(4)]
    if order == 'mixed': r.shuffle(turns)
    at = [0] * chains; body = []
    for c in turns: body.append(said[c][at[c]]); at[c] += 1
    ids = enc(' '.join(body)); scored, kind, text = [], [], ' '.join(body); depths = [(turn + j) % 4 for j in range(chains)]
    for j, c in enumerate(r.sample(range(chains), chains)):
        q = ' ' + question.format(a=n[4*c+depths[j]]); a = enc(' ' + v[c]); assert len(a) == 1
        ids += enc(q); scored.append(len(ids)); ids += a + enc(end); kind.append(f'depth{depths[j]}'); text += q + ' ' + v[c] + end
    return dict(ids=ids, scored=scored, kind=kind, wording=wording, text=text)
def make(tokenizer, seed, count, chains, order, wordings):
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(tokenizer); enc = lambda s: t.encode(s, add_special_tokens=False).ids
    return {w: [passage(random.Random(f'{w}/{seed}/{j}'), enc, w, chains, order, j) for j in range(count)] for w in wordings}
if __name__ == '__main__': json.dump(make(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6:]), sys.stdout)
