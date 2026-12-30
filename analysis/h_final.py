"""Items 3, 4, 8, 9, 10: endpoint recall, 243->239, sweep on PK subset, CParty-free remedy, SRP empties."""
import os as _os, pathlib as _pl, sys as _sys
_HERE = _pl.Path(__file__).resolve().parent
_sys.path.insert(0, str(_HERE))
_os.chdir(_HERE.parent)            # deposit root: data/ and out/ live here
_pl.Path('out').mkdir(exist_ok=True)
import pickle, sys, json, itertools, collections
from statistics import mean
from rnacore import *
from fastcross import crossing_set_np

rnas=pickle.load(open('out/rnas.pkl','rb'))
for r in rnas: r['xc']={c:crossing_set_np(r['cands'][c]) for c in CANDS}
cross_refs=[r for r in rnas if r['cross_truth']]
TOTC=sum(len(r['cross_truth']) for r in cross_refs)
cc=[c for c in CANDS if c in CROSS_CAPABLE]

print('=== ITEM 4: the 243-fold figure, unrounded ===')
cons_m=sum(len(crossing_set_np(r['cons'])&r['cross_truth']) for r in rnas)
t1=0
for r in rnas:
    base=set(r['cons']); cnt=collections.Counter()
    for c in cc:
        for p in r['xc'][c]: cnt[p]+=1
    add={p for p,n in cnt.items() if n>=1}
    used=set()
    for (i,j) in base: used.add(i); used.add(j)
    new=set()
    for (i,j) in sorted(add,key=lambda p:(-cnt[p],p)):
        if i in used or j in used: continue
        used.add(i); used.add(j); new.add((i,j))
    t1+=len(crossing_set_np(base|new)&r['cross_truth'])
print(f'  consensus matched {cons_m}, t>=1 matched {t1}  ->  ratio {t1/cons_m:.1f}  (paper says 243)')
print(f'  from rounded recalls 0.2433/0.0010 = {0.2433/0.0010:.0f}')

print('\n=== ITEM 3: endpoint-only recall of reference crossing pairs ===')
print('(is the pair present in the prediction at all, regardless of whether it crosses there?)')
rows=[('Consensus',lambda r:r['cons']),('Majority voting',lambda r:r['vote']),('Ridge',lambda r:r['ridge'])]
rows+=[(PRETTY[c],(lambda c:(lambda r:r['cands'][c]))(c)) for c in ['ufold','rs_probknot','cparty_noinput']]
print(f'  {"rule":17s} {"as crossing pair":>17s} {"as a pair at all":>17s}')
for lbl,get in rows:
    asx=sum(len(crossing_set_np(get(r))&r['cross_truth']) for r in cross_refs)
    asp=sum(len(get(r)&r['cross_truth']) for r in cross_refs)
    print(f'  {lbl:17s} {asx:7d} ({asx/TOTC:6.4f}) {asp:7d} ({asp/TOTC:6.4f})')

print('\n=== ITEM 9: two-stage without CParty (crossing-capable = UFold, ProbKnot) ===')
cc2=['ufold','rs_probknot']
for t in [1,2]:
    fam={}; tp=0; spur=0
    for r in rnas:
        base=set(r['cons']); cnt=collections.Counter()
        for c in cc2:
            for p in r['xc'][c]: cnt[p]+=1
        add={p for p,n in cnt.items() if n>=t}
        used=set()
        for (i,j) in base: used.add(i); used.add(j)
        new=set()
        for (i,j) in sorted(add,key=lambda p:(-cnt[p],p)):
            if i in used or j in used: continue
            used.add(i); used.add(j); new.add((i,j))
        S=base|new; Sx=crossing_set_np(S)
        tp+=len(Sx&r['cross_truth'])
        if not r['cross_truth'] and Sx: spur+=1
        fam.setdefault(r['family'],[]).append(f1(S,r['truth']))
    print(f'  t>={t}: family F1 {mean(mean(v) for v in fam.values()):.3f}  matched {tp}  '
          f'recall {tp/TOTC:.4f}  spurious {spur}')

print('\n=== ITEM 8: pool sweep restricted to the 1,008 pseudoknotted references ===')
for r in rnas: r['fm']={(a,b):f1(r['cands'][a],r['cands'][b]) for a in CANDS for b in CANDS if a<b}
def pf(r,a,b): return 1.0 if a==b else r['fm'][(a,b) if a<b else (b,a)]
NEST=[c for c in CANDS if c in NESTED_ONLY]; CRO=[c for c in CANDS if c in CROSS_CAPABLE]
pools=[]
for ncr in range(4):
    nne=5-ncr
    if nne>len(NEST): continue
    for a in itertools.combinations(NEST,nne):
        for b in itertools.combinations(CRO,ncr):
            pools.append((ncr,[c for c in CANDS if c in set(a)|set(b)]))
res=collections.defaultdict(list)
for ncr,pool in pools:
    f1s=[]; tp=0
    for r in cross_refs:
        a={c:sum(pf(r,c,k) for k in pool if k!=c)/(len(pool)-1) for c in pool}
        best,bl=None,-1.0
        for c in pool:
            if a[c]>bl+1e-12: best,bl=c,a[c]
        f1s.append(f1(r['cands'][best],r['truth']))
        tp+=len(r['xc'][best]&r['cross_truth'])
    res[ncr].append((mean(f1s),tp/TOTC))
print(f'  {"x-capable":>10s} {"all-pair F1 on the 1,008":>26s} {"crossing recall":>16s}')
for k in range(4):
    v=res[k]; print(f'  {k:>10d} {mean(x[0] for x in v):26.4f} {mean(x[1] for x in v):16.4f}')
sp=[mean(x[0] for x in res[k]) for k in range(4)]
print(f'  spread of group means on the pseudoknotted subset: {max(sp)-min(sp):.4f}')

print('\n=== ITEM 10: the seven SRP estimates above one ===')
dec={d['name']:d for d in json.loads((DATA/'journal_decisions.json').read_text())}
srp=[r for r in rnas if r['family']=='srp']
chose_uf=[r for r in srp if dec[r['name']]['out_of_fold']['candidate']=='ufold']
empty=[r for r in chose_uf if not r['cands']['ufold']]
print(f'  SRP RNAs where ridge chose UFold: {len(chose_uf)} (paper 309)')
print(f'  of those, UFold predicted NO pairs: {len(empty)}')
