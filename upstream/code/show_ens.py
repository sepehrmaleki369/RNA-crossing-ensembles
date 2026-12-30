"""Ensemble rows from gate_soft_ens*.json (numbers rounded down at 3 decimals)."""
import json, math, sys
from pathlib import Path
f = lambda v: '  –  ' if v is None else '%.3f' % (math.floor(v * 1000) / 1000)
ci = lambda d: f'{f(d[0])} [{f(d[1][0])}, {f(d[1][1])}]'
A = Path(__file__).resolve().parents[1] / 'results' / 'analysis'
for tag in ['_ens', '_ens_kVL1']:
    d = json.load(open(A / f'gate_soft{tag}.json'))
    print(f'### {tag}  gate AUROC (F1<0.5):', {g: {k: f(v) for k, v in x.items()} for g, x in d['gate_auroc_bad_seq'].items()})
    for n in ['raw-prob core, ensemble gate', 'ensemble core, ensemble gate']:
        v = d[n]
        print(n, v['k, beta, gamma (chosen on VL0)'])
        for ds in ['TS0', 'PDB_TS1+TS2', 'bpnew']:
            e = v[ds]
            print(f"   {ds:12s} F1 {f(e['mean_f1'])} trust {f(e['mean_trust_w'])} vs MFE {ci(e['minus_vienna_mfe'])}"
                  f" | vs SVD gate {ci(e['minus raw-prob core, SVD gate (ours)'])}")
