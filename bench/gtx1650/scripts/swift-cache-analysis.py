import itertools
import json
import os
from pathlib import Path
from statistics import median
from functools import cache

DATA = Path(os.environ.get(
    "GTX1650_DATA",
    Path(__file__).resolve().parents[1] / "data" / "swift",
))

@cache
def runs(v, state, chunk):
    return [json.loads((DATA / f"swift-cache-{v}-{state}-{chunk}-{n}.json").read_text()) for n in range(1, 7)]

def comparison(a, b):
    effect = 100 * (median(b) / median(a) - 1)
    paired = sorted(100 * (median(b[i] for i in indices) / median(a[i] for i in indices) - 1)
                    for indices in itertools.product(range(6), repeat=6))
    tail = len(paired) // 40
    return f'{median(a):.2f} → {median(b):.2f} ({effect:+.1f}% [{paired[tail]:+.1f}%; {paired[-tail]:+.1f}%])'

for label, a, b in [
    ('commit cold', ('control', 'cold'), ('candidate', 'cold')),
    ('commit warm', ('control', 'warm'), ('candidate', 'warm')),
    ('warm vs cold control', ('control', 'cold'), ('control', 'warm')),
    ('warm vs cold candidate', ('candidate', 'cold'), ('candidate', 'warm')),
]:
    print(f'\n{label}')
    for chunk in ['512', 'dynamic']:
        ab = [runs(*v, chunk) for v in (a,b)]
        hit = [median(x['expert']['hit_rate_pct'] for x in rs) for rs in ab]
        print(f'{chunk} hit: {hit[0]:.1f}% → {hit[1]:.1f}%')
        for i, prompt in enumerate([512, 2048]):
            values = [comparison(*[[r['results'][i][m]['mean'] for r in rs] for rs in ab])
                      for m in ['prefill_tok_s', 'decode_tok_s']]
            print(f'| {chunk} | {prompt} | {values[0]} | {values[1]} |')
