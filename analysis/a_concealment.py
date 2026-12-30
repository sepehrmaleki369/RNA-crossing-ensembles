"""Analysis (a): metric-concealment decomposition."""
import os as _os, pathlib as _pl, sys as _sys
_HERE = _pl.Path(__file__).resolve().parent
_sys.path.insert(0, str(_HERE))
_os.chdir(_HERE.parent)            # deposit root: data/ and out/ live here
_pl.Path('out').mkdir(exist_ok=True)
import pickle, sys, json
from statistics import mean, median
from rnacore import *
import numpy as np

rnas = pickle.load(open('out/rnas.pkl','rb'))
cross_refs = [r for r in rnas if r['cross_truth']]

# ---- 1. what fraction of pairs are crossing pairs, inside pseudoknotted refs?
k = np.array([len(r['cross_truth'])/len(r['truth']) for r in cross_refs])
q1,q2,q3 = np.percentile(k,[25,50,75])
print(f'=== Crossing-pair share within the {len(cross_refs)} pseudoknotted references ===')
print(f'C_i/P_i : median {q2:.3f}  IQR {q1:.3f}-{q3:.3f}  mean {k.mean():.3f}  max {k.max():.3f}')

# ---- 2. the analytic ceiling: perfect nested skeleton, zero crossing pairs
# predicted = truth \ crossing  => F1 = 2(P-C)/((P-C)+P) = 2(1-k)/(2-k)
ceil = 2*(1-k)/(2-k)
print(f'\nAll-pair F1 of a PERFECT nested skeleton that recovers no crossing pair:')
print(f'  median {np.median(ceil):.3f}   IQR {np.percentile(ceil,25):.3f}-{np.percentile(ceil,75):.3f}'
      f'   mean {ceil.mean():.3f}   min {ceil.min():.3f}')
# exact per-RNA check of that construction
sk = [f1(r['truth']-r['cross_truth'], r['truth']) for r in cross_refs]
print(f'  verified empirically: mean {mean(sk):.3f}, median {median(sk):.3f}')

# ---- 3. three-way F1 decomposition per rule
def decomp(get):
    allp, nest, cr = [], [], []
    tp_c = pred_c = 0
    for r in cross_refs:
        S = get(r); T = r['truth']
        Tc = r['cross_truth']; Tn = T - Tc
        Sc = crossing_set(S); Sn = S - Sc
        allp.append(f1(S,T)); nest.append(f1(Sn,Tn)); cr.append(f1(Sc,Tc))
        tp_c += len(Sc & Tc); pred_c += len(Sc)
    return mean(allp), mean(nest), mean(cr), tp_c, pred_c

tot_c = sum(len(r['cross_truth']) for r in cross_refs)
rows = [('Consensus', lambda r: r['cons']), ('Majority voting', lambda r: r['vote']),
        ('Ridge', lambda r: r['ridge'])]
rows += [(PRETTY[c], (lambda c: (lambda r: r['cands'][c]))(c))
         for c in ['ufold','rs_probknot','cparty_noinput','vienna_mea_g0.5','blend_const_w0.3_g1.0']]
rows.append(('Perfect nested skeleton', lambda r: r['truth']-r['cross_truth']))

print(f'\n=== F1 decomposition on the {len(cross_refs)} pseudoknotted references ===')
print(f'{"Rule":26s} {"all-pair":>9s} {"nested-sub":>11s} {"crossing":>9s} {"xrecall":>8s} {"xprec":>7s}')
out = {}
for lbl, get in rows:
    a,n,c,tpc,pc = decomp(get)
    rec = tpc/tot_c; pr = tpc/pc if pc else float('nan')
    out[lbl] = dict(allpair=a, nested=n, crossing=c, xrecall=rec, xprec=pr)
    print(f'{lbl:26s} {a:9.3f} {n:11.3f} {c:9.4f} {rec:8.4f} {pr:7.4f}')

json.dump(dict(k_median=float(q2), k_iqr=[float(q1),float(q3)], k_mean=float(k.mean()),
               ceiling_mean=float(ceil.mean()), ceiling_median=float(np.median(ceil)),
               n_cross_refs=len(cross_refs), total_crossing=tot_c, rules=out),
          open('out/concealment.json','w'), indent=1)
print('\n-> out/concealment.json')
