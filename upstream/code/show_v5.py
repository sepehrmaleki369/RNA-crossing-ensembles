"""v5 tables. Each method is reported in the version (with or without rescue) that scored higher
on VL0; test numbers are never used for that choice. Numbers rounded down at 3 decimals."""
import json, math, sys
from pathlib import Path
import numpy as np
f = lambda x: '  –  ' if x is None else f'{math.floor(x * 1000) / 1000:.3f}'
s = json.load(open(Path(__file__).resolve().parents[1] / 'results' / 'hfold' / (sys.argv[1] if len(sys.argv) > 1 else 'hfold_summary_v5.json')))
OURS = 'SVD+rawprob+ViennaRNA-helix (ours v2)'
out = {}
for tool in ['Spark', 'IHFold']:
    val = s['validation'][tool]
    pick = {m: (m + ' + rescue' if max(v['rescue'].values()) > max(v['raw'].values()) else m) for m, v in val.items()}
    pick['UFold alone (no folding tool)'] = 'UFold alone (no folding tool)'
    print(f'\n######## {tool}: version chosen on VL0 ->', {m: ('rescue' if p.endswith('rescue') else 'raw') for m, p in pick.items() if m != 'UFold alone (no folding tool)'})
    for ds in ['TS0', 'PDB_TS1+TS2']:
        res = s['test'][ds][tool]
        diffs = res['paired_differences_mean_f1_95ci']
        o = pick[OURS]
        print(f"\n== {ds} / {tool} (n={res[o]['n']}, no-failure subset n={res['n_common_subset (no variant failed)']})")
        print(f"{'method (VL0-chosen version)':44s} F1    F1-nofail PK-F1 | ours minus this [95% CI]")
        rows = sorted(pick, key=lambda m: -res[pick[m]]['mean_f1'])
        for m in rows:
            r = res[pick[m]]
            key = f'{o} minus {pick[m]}'
            d = '' if m == OURS else (f"{f(diffs[key]['all'][0])} [{f(diffs[key]['all'][1][0])}, {f(diffs[key]['all'][1][1])}]" if key in diffs else 'n/a')
            tag = ' <== ours' if m == OURS else ''
            print(f"{(m + (' +rescue' if pick[m].endswith('rescue') else '')):44s} {f(r['mean_f1'])} {f(r['mean_f1_common_subset'])}     {f(r['pk_f1'])} | {d}{tag}")
        fr = {m: res[pick[m]]['tool_failures'] for m in pick}
        print('failures:', {m: n for m, n in fr.items() if n}, '| reasons (ours):', res[o]['failure_reasons'])
