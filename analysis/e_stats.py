"""Item 8: family-level paired bootstrap. Item 9: precision/recall separated."""
import os as _os, pathlib as _pl, sys as _sys
_HERE = _pl.Path(__file__).resolve().parent
_sys.path.insert(0, str(_HERE))
_os.chdir(_HERE.parent)            # deposit root: data/ and out/ live here
_pl.Path('out').mkdir(exist_ok=True)
import pickle, sys, json, random
from statistics import mean
from rnacore import *
rnas = pickle.load(open('out/rnas.pkl','rb'))
byf={}
for r in rnas: byf.setdefault(r['family'],[]).append(r)
fams=sorted(byf)

print('=== all-pair precision / recall / F1, family-mean (ArchiveII) ===')
print(f'{"Rule":20s} {"prec":>7s} {"recall":>7s} {"F1":>7s}')
def pr_rule(get):
    out=[]
    for f in fams:
        ps=[];rs=[];fs=[]
        for r in byf[f]:
            p,rc,ff = prf(get(r), r['truth']); ps.append(p); rs.append(rc); fs.append(ff)
        out.append((mean(ps),mean(rs),mean(fs)))
    return tuple(mean(x[i] for x in out) for i in range(3))
rules=[('Consensus',lambda r:r['cons']),('Majority voting',lambda r:r['vote']),('Ridge',lambda r:r['ridge'])]
rules+= [(PRETTY[c],(lambda c:(lambda r:r['cands'][c]))(c)) for c in CANDS]
tab={}
for lbl,get in rules:
    p,rc,f=pr_rule(get); tab[lbl]=(p,rc,f)
    print(f'{lbl:20s} {p:7.3f} {rc:7.3f} {f:7.3f}')

print('\n=== Family-level paired bootstrap, consensus - ridge (2,000 draws, 9 families resampled) ===')
famf1={f:(mean(r['cons_f1'] for r in byf[f]), mean(r['ridge_f1'] for r in byf[f]),
          mean(r['vote_f1'] for r in byf[f])) for f in fams}
random.seed(0)
def boot(i,j):
    ds=[]
    for _ in range(2000):
        s=[random.choice(fams) for _ in fams]
        ds.append(mean(famf1[f][i] for f in s)-mean(famf1[f][j] for f in s))
    ds.sort(); return ds[50], ds[1950], mean(ds)
for lbl,i,j in [('consensus - ridge',0,1),('voting - ridge',2,1),('voting - consensus',2,0)]:
    lo,hi,m=boot(i,j)
    print(f'  {lbl:20s} mean {m:+.3f}   95% interval [{lo:+.3f}, {hi:+.3f}]')
print('\n  per-family F1:')
print(f'  {"family":12s} {"consensus":>10s} {"ridge":>8s} {"voting":>8s} {"cons-ridge":>11s}')
for f in sorted(fams, key=lambda f: famf1[f][0]-famf1[f][1]):
    c,r,v=famf1[f]
    print(f'  {f:12s} {c:10.3f} {r:8.3f} {v:8.3f} {c-r:+11.3f}')
wins=sum(1 for f in fams if famf1[f][0]>famf1[f][1])
print(f'\n  consensus beats ridge in {wins} of {len(fams)} families')
json.dump(dict(prf=tab, family_f1=famf1), open('out/stats.json','w'), indent=1)
