"""Print results/analysis/svd_variants_VL0.json (numbers rounded down at 3 decimals)."""
import json, math
from pathlib import Path
f = lambda v: f'{math.floor(v * 1000) / 1000:.3f}'
d = json.load(open(Path(__file__).resolve().parents[1] / 'results' / 'analysis' / 'svd_variants_VL0.json'))
print('seqs', d['n_seqs'], 'pairs', d['n_pairs'], 'samples', d['n_samples'])
print(f"{'config':26s} {'score':9s} pooled within helix")
for n, c in d['configs'].items():
    for s, m in c['scores'].items():
        print(f"{n:26s} {s:9s} {f(m['pooled'])}  {f(m['within_seq'])}  {f(m['helix_pooled'])}")
