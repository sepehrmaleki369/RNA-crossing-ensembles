import os as _os, pathlib as _pl, sys as _sys
_HERE = _pl.Path(__file__).resolve().parent
_sys.path.insert(0, str(_HERE))
_os.chdir(_HERE.parent)            # deposit root: data/ and out/ live here
_pl.Path('out').mkdir(exist_ok=True)
import pickle, sys
from statistics import mean, median
from rnacore import *
import numpy as np

rnas = pickle.load(open('out/rnas.pkl','rb'))
cross_refs = [r for r in rnas if r['cross_truth']]

print('=== crossing-pair share C/P by family (pseudoknotted refs only) ===')
print(f'{"family":12s} {"n":>5s} {"medianC/P":>10s} {"meanC/P":>8s} {"ref xpairs":>11s}')
byf={}
for r in cross_refs: byf.setdefault(r['family'],[]).append(r)
for fam,v in sorted(byf.items(), key=lambda x:-len(x[1])):
    ks=[len(r['cross_truth'])/len(r['truth']) for r in v]
    print(f'{fam:12s} {len(v):5d} {median(ks):10.3f} {mean(ks):8.3f} {sum(len(r["cross_truth"]) for r in v):11d}')

print('\n=== RANK INVERSION on the 1,008 pseudoknotted references ===')
tot_c = sum(len(r['cross_truth']) for r in cross_refs)
meths = [('Consensus', lambda r: r['cons']), ('Majority voting', lambda r: r['vote']),
         ('Ridge', lambda r: r['ridge'])] + \
        [(PRETTY[c], (lambda c: (lambda r: r['cands'][c]))(c)) for c in CANDS]
res=[]
for lbl,get in meths:
    ap = mean(f1(get(r), r['truth']) for r in cross_refs)
    tp = sum(len(crossing_set(get(r)) & r['cross_truth']) for r in cross_refs)
    pc = sum(len(crossing_set(get(r))) for r in cross_refs)
    res.append((lbl, ap, tp/tot_c, 2*tp/(pc+tot_c) if pc+tot_c else 0.0))
by_ap = sorted(res, key=lambda x:-x[1]); by_cr = sorted(res, key=lambda x:-x[3])
print(f'{"rank":>4s}  {"by all-pair F1":28s}   {"by crossing-pair F1":28s}')
for i,(a,b) in enumerate(zip(by_ap,by_cr),1):
    print(f'{i:>4d}  {a[0]:18s} {a[1]:.3f}   {b[0]:18s} {b[3]:.4f}')

print('\n=== the concealment, stated precisely ===')
d = dict((x[0],x) for x in res)
c, u = d['Consensus'], d['UFold']
print(f'On these 1,008 pseudoknotted RNAs:')
print(f'  all-pair F1   : consensus {c[1]:.3f}  >  UFold {u[1]:.3f}   (consensus ahead by {c[1]-u[1]:+.3f})')
print(f'  crossing recall: consensus {c[2]:.4f}  <  UFold {u[2]:.4f}   (UFold ahead {u[2]/max(c[2],1e-12):.0f}x)')
print(f'  -> all-pair F1 ranks the method that erases pseudoknots ABOVE the only one that finds them.')

print('\n=== where does the loss on pseudoknotted refs actually come from? ===')
for lbl,get in [('Consensus',lambda r:r['cons']),('Ridge',lambda r:r['ridge'])]:
    ap = mean(f1(get(r),r['truth']) for r in cross_refs)
    nsub = mean(f1(get(r)-crossing_set(get(r)), r['truth']-r['cross_truth']) for r in cross_refs)
    ceil = mean(f1(r['truth']-r['cross_truth'], r['truth']) for r in cross_refs)
    print(f'{lbl:10s} all-pair {ap:.3f} | perfect-nested-skeleton ceiling {ceil:.3f} '
          f'| its own nested-subset F1 {nsub:.3f}')
    print(f'           -> gap to 1.0 = {1-ap:.3f}; of which crossing-blindness explains at most '
          f'{1-ceil:.3f} ({100*(1-ceil)/(1-ap):.0f}%), nested-skeleton error the rest.')
