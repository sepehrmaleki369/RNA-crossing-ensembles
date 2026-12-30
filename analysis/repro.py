import os as _os, pathlib as _pl, sys as _sys
_HERE = _pl.Path(__file__).resolve().parent
_sys.path.insert(0, str(_HERE))
_os.chdir(_HERE.parent)            # deposit root: data/ and out/ live here
_pl.Path('out').mkdir(exist_ok=True)
import json, sys
from rnacore import *

rnas = load()
print(f'loaded {len(rnas)} RNAs')
dec = {r['name']: r for r in json.loads((DATA/'journal_decisions.json').read_text())}

for r in rnas:
    r['cross_truth'] = crossing_set(r['truth'])
    pick, a = consensus_pick(r['cands'], CANDS)
    r['cons_pick'] = pick
    r['cons'] = r['cands'][pick]
    r['vote'] = majority_vote(r['cands'], CANDS, need=5)
    d = dec[r['name']]
    assert d['family'] == r['family']
    r['ridge_pick'] = d['out_of_fold']['candidate']
    r['ridge'] = r['cands'][r['ridge_pick']]
    r['cons_pick_paper'] = d['consensus']['candidate']
    r['cons_f1_paper'] = d['consensus']['f1']
    r['ridge_f1_paper'] = d['out_of_fold']['f1']
    r['n_cross_ref_paper'] = d['crossing_pairs']

# --- check consensus reproduces the saved decisions
mis = [r for r in rnas if r['cons_pick'] != r['cons_pick_paper']]
print(f'consensus pick mismatches vs saved decisions: {len(mis)} / {len(rnas)}')
badf1 = [r for r in rnas if abs(f1(r['cons'], r['truth']) - r['cons_f1_paper']) > 1e-9]
print(f'consensus F1 mismatches: {len(badf1)}')

for r in rnas:
    r['cons_f1'] = f1(r['cons'], r['truth'])
    r['ridge_f1'] = f1(r['ridge'], r['truth'])
    r['vote_f1'] = f1(r['vote'], r['truth'])

for key, want in [('cons_f1', 0.592), ('ridge_f1', 0.561), ('vote_f1', 0.599)]:
    m, byf = fam_mean(rnas, key)
    print(f'{key:10s} family-mean {m:.4f}  (paper {want})')

# --- crossing pair reproduction
n_cross_ref = sum(1 for r in rnas if r['cross_truth'])
tot_cross = sum(len(r['cross_truth']) for r in rnas)
print(f'\nreferences with crossing pairs: {n_cross_ref} (paper 1,008); nested {len(rnas)-n_cross_ref} (paper 2,857)')
print(f'total reference crossing pairs: {tot_cross} (paper 38,377)')

def cross_stats(key):
    pred = matched = rnas_hit = 0
    for r in rnas:
        cp = crossing_set(r[key])
        pred += len(cp)
        m = len(cp & r['cross_truth'])
        matched += m
        if m: rnas_hit += 1
    prec = matched/pred if pred else None
    rec = matched/tot_cross
    f = 2*matched/(pred+tot_cross) if pred+tot_cross else 0
    return pred, matched, prec, rec, f, rnas_hit

print(f'\n{"method":12s} {"pred":>7s} {"match":>6s} {"prec":>7s} {"rec":>7s} {"F1":>7s} {"RNAs":>5s}')
for key, lbl, paper in [('cons','Consensus','883/39/4'), ('vote','Majority','380/84/17'),
                        ('ridge','Ridge','3500/195/18')]:
    p, m, pr, rc, f, n = cross_stats(key)
    print(f'{lbl:12s} {p:7d} {m:6d} {("--" if pr is None else round(pr,4)):>7} {rc:7.4f} {f:7.4f} {n:5d}   paper {paper}')
for c in ['ufold','rs_probknot','cparty_noinput','blend_const_w0.3_g1.0']:
    pred = matched = nh = 0
    for r in rnas:
        cp = crossing_set(r['cands'][c]); pred += len(cp)
        mm = len(cp & r['cross_truth']); matched += mm
        if mm: nh += 1
    pr = matched/pred if pred else None
    print(f'{PRETTY[c]:12s} {pred:7d} {matched:6d} {("--" if pr is None else round(pr,4)):>7} '
          f'{matched/tot_cross:7.4f} {2*matched/(pred+tot_cross):7.4f} {nh:5d}')

# --- nested-method selection on pseudoknotted references
cross_refs = [r for r in rnas if r['cross_truth']]
cn = sum(1 for r in cross_refs if r['cons_pick'] in NESTED_ONLY)
rn = sum(1 for r in cross_refs if r['ridge_pick'] in NESTED_ONLY)
print(f'\nnested-only selections on {len(cross_refs)} pseudoknotted refs: consensus {cn} (paper 947), ridge {rn} (paper 879)')
cc = sum(1 for r in cross_refs if crossing_set(r['cons']))
rc = sum(1 for r in cross_refs if crossing_set(r['ridge']))
print(f'selections containing crossing pairs: consensus {cc} (paper 24), ridge {rc} (paper 35)')

from statistics import mean as _m
print(f"\nmean all-pair F1 on pseudoknotted refs: consensus {_m([r['cons_f1'] for r in cross_refs]):.3f} "
      f"(paper 0.511), ridge {_m([r['ridge_f1'] for r in cross_refs]):.3f} (paper 0.519)")
nest_refs = [r for r in rnas if not r['cross_truth']]
print(f"mean all-pair F1 on nested refs:       consensus {_m([r['cons_f1'] for r in nest_refs]):.3f} "
      f"(paper 0.632), ridge {_m([r['ridge_f1'] for r in nest_refs]):.3f} (paper 0.556)")

import pickle
pickle.dump(rnas, open('out/rnas.pkl','wb'))
print('\ncached -> out/rnas.pkl')
