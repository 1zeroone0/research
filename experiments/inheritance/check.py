"""check.py FILE: is this a forecast of every question? Prints it on one line, which is what gets scored."""
import json, sys
from pathlib import Path
asked = json.loads(Path(__file__).with_name('questions.json').read_text()); f = json.loads(Path(sys.argv[1]).read_text())
wrong = [f'{q}: missing' for q in asked if q not in f] + [f'{q}: no such question' for q in f if q not in asked]
wrong += [f'{q}: must be [low, high]' for q, v in f.items() if not (isinstance(v, list) and len(v) == 2 and all(isinstance(x, (int, float)) and abs(x) < 1e6 for x in v) and v[0] <= v[1])]
print('NOT YET', *wrong, sep='\n') if wrong else print('FORECAST', sys.argv[1], json.dumps({q: f[q] for q in asked}))
sys.exit(bool(wrong))
