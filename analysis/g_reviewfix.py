"""Numbers for reviewer items 1, 4, 8, 9."""
import os as _os, pathlib as _pl, sys as _sys
_HERE = _pl.Path(__file__).resolve().parent
_sys.path.insert(0, str(_HERE))
_os.chdir(_HERE.parent)            # deposit root: data/ and out/ live here
_pl.Path('out').mkdir(exist_ok=True)
import pickle, sys, json, collections
from statistics import mean
from rnacore import *
from fastcross import crossing_set_np

rnas = pickle.load(open('out/rnas.pkl','rb'))
for r in rnas: r['xc']={c:crossing_set_np(r['cands'][c]) for c in CANDS}
TOTC=sum(len(r['cross_truth']) for r in rnas)
cross_refs=[r for r in rnas if r['cross_truth']]
nest_refs=[r for r in rnas if not r['cross_truth']]
cc=[c for c in CANDS if c in CROSS_CAPABLE]

print('=== ITEM 1: group means for the sweep (consensus + voting) ===')
sweep=json.load(open('out/sweep.json'))
for lbl,k in [('consensus','cons_xrec'),('voting','vote_xrec')]:
    ms=[mean(r[k] for r in sweep if r['ncross']==n) for n in range(4)]
    print(f'  {lbl:10s} ' + '  '.join(f'{n}:{m:.4f}' for n,m in enumerate(ms))
          + f'   ratio 1->3 = {ms[3]/ms[1]:.1f}x')
for lbl,k in [('consensus','cons_f1'),('voting','vote_f1')]:
    ms=[mean(r[k] for r in sweep if r['ncross']==n) for n in range(4)]
    allv=[r[k] for r in sweep]
    print(f'  {lbl:10s} F1 means ' + ' '.join(f'{m:.4f}' for m in ms)
          + f'  | spread across ALL pools {min(allv):.3f}-{max(allv):.3f}')

print('\n=== ITEM 4: support for reference crossing pairs among the 3 crossing-capable ===')
as_cross=collections.Counter(); as_pair=collections.Counter()
for r in cross_refs:
    for p in r['cross_truth']:
        as_cross[sum(1 for c in cc if p in r['xc'][c])]+=1
        as_pair[sum(1 for c in cc if p in r['cands'][c])]+=1
for k in range(4):
    print(f'  in {k} of 3 as a CROSSING pair: {as_cross[k]:6d} ({100*as_cross[k]/TOTC:5.1f}%)   '
          f'as ANY pair: {as_pair[k]:6d} ({100*as_pair[k]/TOTC:5.1f}%)')
print('  -> voting can retain a pair that all three merely contain; it need not cross in their own structures.')

print('\n=== ITEM 8: oracle bounds on crossing recovery ===')
o_allpair=o_maxcross=o_maxcross_valid=0
for r in rnas:
    best=max(CANDS,key=lambda c: f1(r['cands'][c],r['truth']))
    o_allpair+=len(r['xc'][best]&r['cross_truth'])
    o_maxcross+=max(len(r['xc'][c]&r['cross_truth']) for c in CANDS)
    def valid(c):
        e=collections.Counter()
        for (i,j) in r['cands'][c]: e[i]+=1; e[j]+=1
        return not any(v>1 for v in e.values())
    ok=[c for c in CANDS if valid(c)]
    o_maxcross_valid+=max((len(r['xc'][c]&r['cross_truth']) for c in ok), default=0)
print(f'  all-pair-F1 oracle recovers      {o_allpair:6d} / {TOTC}  ({100*o_allpair/TOTC:.1f}%)')
print(f'  per-RNA max-crossing choice      {o_maxcross:6d} / {TOTC}  ({100*o_maxcross/TOTC:.1f}%)')
print(f'  same, excluding partner conflicts{o_maxcross_valid:6d} / {TOTC}  ({100*o_maxcross_valid/TOTC:.1f}%)')

print('\n=== ITEM 9: two-stage, F1 restricted to the 1,008 pseudoknotted refs + provenance ===')
base_pk=mean(f1(r['cons'],r['truth']) for r in cross_refs)
base_ne=mean(f1(r['cons'],r['truth']) for r in nest_refs)
print(f'  consensus: all-ref family F1 0.592 | pseudoknotted-ref F1 {base_pk:.3f} | nested-ref F1 {base_ne:.3f}')
for t in [1,2,3]:
    fam={}; pk=[]; ne=[]; tp=0; from_uf=0; added=0
    for r in rnas:
        base=set(r['cons']); cnt=collections.Counter()
        for c in cc:
            for p in r['xc'][c]: cnt[p]+=1
        add={p for p,n in cnt.items() if n>=t}
        used=set()
        for (i,j) in base: used.add(i); used.add(j)
        newp=set()
        for (i,j) in sorted(add,key=lambda p:(-cnt[p],p)):
            if i in used or j in used: continue
            used.add(i); used.add(j); newp.add((i,j))
        added+=len(newp); from_uf+=sum(1 for p in newp if p in r['xc']['ufold'])
        S=base|newp
        tp+=len(crossing_set_np(S)&r['cross_truth'])
        fam.setdefault(r['family'],[]).append(f1(S,r['truth']))
        (pk if r['cross_truth'] else ne).append(f1(S,r['truth']))
    print(f'  t>={t}: family F1 {mean(mean(v) for v in fam.values()):.3f} | pseudoknotted-ref F1 {mean(pk):.3f} '
          f'| nested-ref F1 {mean(ne):.3f} | matched {tp} | added pairs {added}, '
          + (f'{100*from_uf/added:.0f}% also in UFold' if added else
             'stage two adds nothing -> identical to consensus'))
print(f'\n  spurious share at t>=1: 1086 / {len(nest_refs)} nested refs = {100*1086/len(nest_refs):.0f}%')
