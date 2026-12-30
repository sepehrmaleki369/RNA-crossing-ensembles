"""Print the four-ideas LOFO results compactly (numbers rounded down at 3 decimals)."""
import json, math
from pathlib import Path
A = Path(__file__).resolve().parents[1] / 'results' / 'analysis'
f = lambda v: '  –  ' if v is None else '%.3f' % (math.floor(v * 1000) / 1000)
ci = lambda d: f'{f(d[0])} [{f(d[1][0])}, {f(d[1][1])}]'
FAMS = ['telomerase', '23s', 'grp1', '16s', 'RNaseP', 'tmRNA', 'tRNA', 'srp', '5s']
R = {F: json.load(open(A / f'lofo_ideas_{F}.json')) for F in FAMS}
names = list(R['5s']['mean_f1'])
short = {'UFold alone': 'UFold', 'ViennaRNA MFE': 'V-MFE', 'ViennaRNA MEA': 'V-MEA', 'CParty (no input)': 'CParty', 'raw-prob soft core': 'soft',
         'blend const w': 'bl-const', 'blend SVD w (ours)': 'bl-SVD', 'blend MC w': 'bl-MC', 'selector (with SVD/MC features)': 'sel+unc',
         'selector (no uncertainty features)': 'sel-unc', 'perfect chooser (upper bound)': 'oracle'}
print(f"{'family':11s} {'n':>5s} " + ' '.join(f'{short[k]:>8s}' for k in names))
for F, r in R.items():
    print(f"{F:11s} {r['n_test']:5d} " + ' '.join(f"{f(r['mean_f1'][k]):>8s}" for k in names))
s = json.load(open(A / 'lofo_ideas_summary.json'))
for lab in ['family_average', 'pooled']:
    print(f"{lab:17s} " + ' '.join(f"{f(s[lab][k]):>8s}" for k in names))
print('\nchosen per fold: MEA gamma, blend params')
for F, r in R.items():
    print(f"  {F:11s} MEA g={r['vienna_mea_gamma']}  " + ' | '.join(f"{m}: {k.split('_', 2)[2]}" for m, k in r['blend_chosen'].items()))
print('\nwin / loss rate vs ViennaRNA MFE, pooled over all sequences:')
import numpy as np
for k in names:
    if k == 'ViennaRNA MFE':
        continue
    w = sum(r['vs ViennaRNA MFE'][k]['win_rate'] * r['n_test'] for r in R.values()) / sum(r['n_test'] for r in R.values())
    l = sum(r['vs ViennaRNA MFE'][k]['loss_rate'] * r['n_test'] for r in R.values()) / sum(r['n_test'] for r in R.values())
    print(f'  {k:36s} wins {f(w)}  losses {f(l)}')
print('\npair-level AUROC for wrong UFold pairs on the held-out family (idea 3), family average:')
for c in R['5s']['pair_auroc_heldout']:
    vals = [r['pair_auroc_heldout'][c] for r in R.values() if r['pair_auroc_heldout'][c] is not None]
    print(f'  {c:30s} {f(sum(vals) / len(vals))}  per family: ' + ' '.join(f(r['pair_auroc_heldout'][c]) for r in R.values()))
print('\nblend SVD minus blend const, per family:', ' | '.join(f"{F} {ci(r['blend SVD minus blend const'])}" for F, r in R.items()))
