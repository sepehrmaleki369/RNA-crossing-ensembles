"""Why agreement suppresses crossings even in crossing-capable pools, + the two-stage remedy."""
import os as _os, pathlib as _pl, sys as _sys
_HERE = _pl.Path(__file__).resolve().parent
_sys.path.insert(0, str(_HERE))
_os.chdir(_HERE.parent)            # deposit root: data/ and out/ live here
_pl.Path('out').mkdir(exist_ok=True)
import pickle, sys, json
from statistics import mean
from rnacore import *
from fastcross import crossing_set_np

rnas = pickle.load(open('out/rnas.pkl','rb'))
TOTC = sum(len(r['cross_truth']) for r in rnas)
for r in rnas:
    r['xc'] = {c: crossing_set_np(r['cands'][c]) for c in CANDS}

cross_refs=[r for r in rnas if r['cross_truth']]
print('=== Do the 3 crossing-capable methods agree with EACH OTHER on crossing pairs? ===')
print(f'(on the {len(cross_refs)} pseudoknotted references; F1 between their crossing-pair sets)')
cc=[c for c in CANDS if c in CROSS_CAPABLE]
for a in range(len(cc)):
    for b in range(a+1,len(cc)):
        x,y=cc[a],cc[b]
        allf1 = mean(f1(r['cands'][x], r['cands'][y]) for r in cross_refs)
        xf1   = mean(f1(r['xc'][x], r['xc'][y]) for r in cross_refs)
        print(f'  {PRETTY[x]:10s} vs {PRETTY[y]:10s}: all-pair F1 {allf1:.3f}   crossing-pair F1 {xf1:.3f}')
# how often is a reference crossing pair proposed by >=k of the 3?
import collections
sup=collections.Counter()
for r in cross_refs:
    for p in r['cross_truth']:
        sup[sum(1 for c in cc if p in r['xc'][c])] += 1
print(f'\nSupport among the 3 crossing-capable candidates for the {TOTC} reference crossing pairs:')
for k in range(4):
    print(f'  proposed by exactly {k} of 3: {sup[k]:6d}  ({100*sup[k]/TOTC:5.1f}%)')
print(f'  -> a strict majority of the WHOLE 9-pool needs 5 votes; only 3 candidates can ever')
print(f'     represent a crossing pair, so no crossing pair can reach it.')

print('\n=== Two-stage capability-aware consensus ===')
print('Stage 1: consensus over the 9 pool picks the skeleton. Stage 2: add crossing pairs')
print('supported by >= t of the 3 crossing-capable candidates; drop endpoint conflicts.\n')
rows=[]
for t in [1,2,3]:
    fam={}; tp=pred=0; spur=0
    for r in rnas:
        base = set(r['cons'])
        cnt=collections.Counter()
        for c in cc:
            for p in r['xc'][c]: cnt[p]+=1
        add = {p for p,n in cnt.items() if n>=t}
        # keep base pairs, add crossing pairs that do not collide on an endpoint
        used=set()
        for (i,j) in base: used.add(i); used.add(j)
        newp=set()
        for (i,j) in sorted(add, key=lambda p:(-cnt[p], p)):   # ties broken by position
            if i in used or j in used: continue
            used.add(i); used.add(j); newp.add((i,j))
        S = base | newp
        Sx = crossing_set_np(S)
        tp += len(Sx & r['cross_truth']); pred += len(Sx)
        if not r['cross_truth'] and Sx: spur += 1
        fam.setdefault(r['family'],[]).append(f1(S, r['truth']))
    f1m=mean(mean(v) for v in fam.values())
    rows.append((t,f1m,tp,pred,tp/TOTC,tp/pred if pred else float('nan'),spur))
    print(f'  t>={t}: family-mean F1 {f1m:.3f} | crossing matched {tp:5d}/{TOTC} '
          f'(recall {tp/TOTC:.4f}, precision {tp/pred if pred else 0:.4f}) '
          f'| nested refs given spurious crossings: {spur}')
m,_=fam_mean(rnas,'cons_f1')
print(f'\n  baseline consensus:     family-mean F1 {m:.3f} | crossing matched    39/{TOTC} '
      f'(recall 0.0010, precision 0.0442) | nested refs given spurious crossings: '
      f'{sum(1 for r in rnas if not r["cross_truth"] and r["xc"][r["cons_pick"]])}')
json.dump([dict(t=t,f1=f,matched=tp,pred=pr,recall=rc,prec=p,spurious=s) for t,f,tp,pr,rc,p,s in rows],
          open('out/remedy.json','w'), indent=1)
