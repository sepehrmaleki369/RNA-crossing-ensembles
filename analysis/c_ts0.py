"""Item 7: is the TS0 ridge gain explained by TS0 references carrying crossing pairs?"""
import os as _os, pathlib as _pl, sys as _sys
_HERE = _pl.Path(__file__).resolve().parent
_sys.path.insert(0, str(_HERE))
_os.chdir(_HERE.parent)            # deposit root: data/ and out/ live here
_pl.Path('out').mkdir(exist_ok=True)
import json, re, sys, math, pickle
from pathlib import Path
from statistics import mean
from rnacore import f1, CANDS, PRETTY, NESTED_ONLY, consensus_pick, majority_vote
from fastcross import crossing_set_np
CANON={frozenset('AU'),frozenset('GC'),frozenset('GU')}

def parse_st(p):
    lines=p.read_text().splitlines(); seq=None
    for l in lines:
        if l.startswith('#'): continue
        seq=l.strip().upper().replace('T','U'); break
    pairs=set()
    for l in lines:
        m=re.match(r'^S\d+(?:\.\d+)?\s+(\d+)\.\.(\d+)\s+"[^"]*"\s+(\d+)\.\.(\d+)\s+"[^"]*"',l)
        if m:
            a,b,c,d=(int(x) for x in m.groups())
            for k in range(b-a+1):
                x,y=a-1+k,d-1-k
                if x!=y: pairs.add((min(x,y),max(x,y)))  # stems may list the same span twice
        m2=re.match(r'^PK\d+\.\d+\s+(\d+)\s+\S\s+(\d+)\s+\S',l)
        if m2:
            i,j=(int(x) for x in m2.groups()); pairs.add((min(i,j)-1,max(i,j)-1))
    pairs={(i,j) for (i,j) in pairs if 0<=i<len(seq) and 0<=j<len(seq)
           and frozenset((seq[i],seq[j])) in CANON}
    return p.stem, seq, pairs

refs=[parse_st(p) for p in sorted(Path('data/ts0_st').glob('*.st'))]
by_name={name:(seq,pairs) for name,seq,pairs in refs}
manifest=json.loads(Path('analysis/selectors/data/pred_scored2e_TS0.json').read_text())['records']
pred=json.loads(Path('data/results__analysis__lofo_tools_bp_TS0.json').read_text())
rows=[]; used=set(); unmatched=0
for r,ref in zip(pred['recs'],manifest,strict=True):
    name=ref['name']
    assert name not in used
    used.add(name)
    seq,truth=by_name[name]
    assert seq==ref['seq'], name
    assert len(seq)==round(math.exp(r['seq']['loglen'])), name
    assert abs(sum(b in 'GC' for b in seq)/len(seq)-r['seq']['gc'])<1e-9, name
    assert truth==set(map(tuple,ref['true_pairs'])), name
    cands={c:{tuple(y) for y in r['structs'][c]} for c in CANDS}
    rows.append(dict(name=name, truth=truth, cands=cands, f1s={c:r['cands'][c]['f1'] for c in CANDS},
                     cross_truth=crossing_set_np(truth)))
print(f'matched {len(rows)} / {len(pred["recs"])} TS0 records (unmatched {unmatched})')
bad=sum(1 for x in rows for c in CANDS if abs(f1(x['cands'][c],x['truth'])-x['f1s'][c])>1e-9)
assert bad==0
print(f'9-candidate F1 validation: {bad} mismatches')

totx=sum(len(x['cross_truth']) for x in rows)
cross=[x for x in rows if x['cross_truth']]; nest=[x for x in rows if not x['cross_truth']]
print(f'\nTS0 reference crossing pairs: {totx}  (paper 2,973)')
print(f'TS0 references WITH crossing pairs: {len(cross)}   nested-only: {len(nest)}')

for x in rows:
    pick,_=consensus_pick(x['cands'],CANDS)
    x['cons']=x['cands'][pick]; x['cons_pick']=pick
    x['vote']=majority_vote(x['cands'],CANDS,need=5)
    x['cons_f1']=f1(x['cons'],x['truth']); x['vote_f1']=f1(x['vote'],x['truth'])
print(f'\nconsensus mean F1 (all {len(rows)}): {mean(x["cons_f1"] for x in rows):.3f}  (paper 0.544)')
print(f'voting    mean F1 (all {len(rows)}): {mean(x["vote_f1"] for x in rows):.3f}  (paper 0.548)')

print('\n=== TS0 split by reference type ===')
print(f'{"subset":28s} {"n":>5s} {"consensus":>10s} {"voting":>8s}')
for lbl,grp in [('all TS0',rows),('nested-only references',nest),('references with crossings',cross)]:
    print(f'{lbl:28s} {len(grp):5d} {mean(x["cons_f1"] for x in grp):10.3f} {mean(x["vote_f1"] for x in grp):8.3f}')
pickle.dump(rows, open('out/ts0.pkl','wb'))
print('\n-> out/ts0.pkl')
