"""Print a gate_soft*.json result compactly (numbers rounded down at 3 decimals)."""
import json, math, sys
from pathlib import Path
f = lambda v: '%.3f' % (math.floor(v * 1000) / 1000)
ci = lambda d: f'{f(d[0])} [{f(d[1][0])}, {f(d[1][1])}]'
d = json.load(open(Path(__file__).resolve().parents[1] / 'results' / 'analysis' / sys.argv[1]))
for n in ['raw-prob core, raw gate', 'raw-prob core, SVD gate (ours)', 'raw-prob core, MC gate', 'SVD core, SVD gate (ours)', 'MC core, MC gate']:
    v = d[n]
    print(n, '| k, beta, gamma', v['k, beta, gamma (chosen on VL0)'], '| k chosen on', v.get('k_chosen_on'))
    for ds in ['TS0', 'PDB_TS1+TS2', 'bpnew']:
        e = v[ds]
        extra = [f'{k[6:]}: {ci(x)}' for k, x in e.items() if k.startswith('minus ') and k[6:] in ('raw-prob core, raw gate', 'raw-prob core, MC gate', 'MC core, MC gate')]
        print(f"   {ds:12s} F1 {f(e['mean_f1'])}  trust {f(e['mean_trust_w'])}  vs UFold {ci(e['minus_ufold_alone'])}  vs MFE {ci(e['minus_vienna_mfe'])}  " + '  '.join(extra))
