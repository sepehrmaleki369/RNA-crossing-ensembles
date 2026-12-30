"""Print an hfold summary as tables (numbers rounded DOWN at 3 decimals, never up)."""
import json, math, sys
from pathlib import Path
f = lambda x: '  –  ' if x is None else f'{math.floor(x * 1000) / 1000:.3f}'
s = json.load(open(Path(__file__).resolve().parents[1] / 'results' / 'hfold' / sys.argv[1]))
print('chosen q (VL0):', json.dumps(s['chosen_q']))
for tool, v in s['validation'].items():
    print(f'\nVL0 {tool}: best mean F1 per variant: ' + ', '.join(f'{k} {f(max(sc.values()))}' for k, sc in v.items()))
for ds, t in s['test'].items():
    for tool, res in t.items():
        print(f"\n== {ds} / {tool}  (n_common={res.get('n_common_subset (no variant failed)')})")
        print(f"{'input':30s} F1    F1common PK-F1 F1onPK  fails reasons")
        for k, r in res.items():
            if isinstance(r, dict) and 'mean_f1' in r:
                print(f"{k:30s} {f(r['mean_f1'])} {f(r.get('mean_f1_common_subset'))}  {f(r['pk_f1'])} {f(r['mean_f1_on_pk_sequences'])}  {r['tool_failures']:4d}  {r.get('failure_reasons')}")
        for k, d in res.get('paired_differences_mean_f1_95ci', {}).items():
            if k.startswith(('SVD+ViennaRNA', 'SVD-helix')):
                a, c = d['all'], d['common_subset']
                print(f"   {k:62s} {f(a[0])} [{f(a[1][0])}, {f(a[1][1])}]   common {f(c[0])} [{f(c[1][0])}, {f(c[1][1])}]")
