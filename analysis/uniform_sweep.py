"""Analysis (b): exhaustive pool-composition sweep at fixed pool size 5."""
import os as _os, pathlib as _pl, sys as _sys
_HERE = _pl.Path(__file__).resolve().parent
_sys.path.insert(0, str(_HERE))
_os.chdir(_HERE.parent)            # deposit root: data/ and out/ live here
_pl.Path('out').mkdir(exist_ok=True)
import pickle, sys, json, itertools
from statistics import mean
from rnacore import *
from fastcross import crossing_set_np

rnas = pickle.load(open('out/uniform.pkl','rb'))
TOTC = sum(len(r['cross_truth']) for r in rnas)
# precompute per-RNA pairwise F1 matrix + crossing sets of the 9 candidates
for r in rnas:
    r['xc'] = {c: crossing_set_np(r['cands'][c]) for c in CANDS}
    r['fm'] = {(a,b): f1(r['cands'][a], r['cands'][b]) for a in CANDS for b in CANDS if a < b}
def pf(r,a,b): return 1.0 if a==b else r['fm'][(a,b) if a<b else (b,a)]

NEST = [c for c in CANDS if c in NESTED_ONLY]
CROSSC = [c for c in CANDS if c in CROSS_CAPABLE]
SIZE = 5
pools = []
for ncr in range(0, 4):
    nne = SIZE - ncr
    if nne > len(NEST): continue
    for a in itertools.combinations(NEST, nne):
        for b in itertools.combinations(CROSSC, ncr):
            pools.append((ncr, [c for c in CANDS if c in set(a)|set(b)]))
print(f'pool size {SIZE}: {len(pools)} pools; compositions '
      f'{ {k: sum(1 for x,_ in pools if x==k) for k in range(4)} }')

def run(pool):
    need = len(pool)//2 + 1
    cf, vf = [], []
    ctp=cpred=vtp=vpred=0
    fam_c, fam_v = {}, {}
    matched = []
    for r in rnas:
        a = {c: sum(pf(r,c,k) for k in pool if k!=c)/(len(pool)-1) for c in pool}
        best, bl = None, -1.0
        for c in pool:
            if a[c] > bl + 1e-12: best, bl = c, a[c]
        S = r['cands'][best]; Sx = r['xc'][best]
        v = majority_vote(r['cands'], pool, need=need); vx = crossing_set_np(v)
        reference = r['cross_truth']
        if reference:
            matched.append((f1(S,r['truth']),len(Sx & reference)/len(reference),
                            len(crossing_set_np(S & r['truth']))/len(reference)))
        ctp += len(Sx & r['cross_truth']); cpred += len(Sx)
        vtp += len(vx & r['cross_truth']); vpred += len(vx)
        fam_c.setdefault(r['family'],[]).append(f1(S, r['truth']))
        fam_v.setdefault(r['family'],[]).append(f1(v, r['truth']))
    assert len(matched)==1008
    af, xs, xp = map(mean,zip(*matched))
    return dict(positive_f1=af,positive_status=xs,positive_partner=xp,
                cons_f1=mean(mean(x) for x in fam_c.values()),
                vote_f1=mean(mean(x) for x in fam_v.values()),
                cons_xrec=ctp/TOTC, vote_xrec=vtp/TOTC,
                cons_xmatch=ctp, vote_xmatch=vtp)

results=[]
for n,(ncr,pool) in enumerate(pools,1):
    res = run(pool); res['ncross']=ncr; res['pool']=pool
    results.append(res)
    if n % 20 == 0 or n==len(pools): print(f'  {n}/{len(pools)}', flush=True)

json.dump(results, open('out/uniform_sweep.json','w'), indent=1)
print(f'\n=== Pool composition sweep, size {SIZE} held fixed (ArchiveII, {len(rnas)} RNAs) ===')
print(f'{"crossing-capable":>16s} {"pools":>6s} | {"consensus F1":>22s} | {"crossing recall":>22s}')
print(f'{"in pool":>16s} {"":>6s} | {"mean":>7s} {"min":>7s} {"max":>7s} | {"mean":>7s} {"min":>7s} {"max":>7s}')
for ncr in range(0,4):
    g=[r for r in results if r['ncross']==ncr]
    if not g: continue
    f=[x['cons_f1'] for x in g]; xr=[x['cons_xrec'] for x in g]
    print(f'{ncr:>10d} of {SIZE} {len(g):>6d} | {mean(f):7.3f} {min(f):7.3f} {max(f):7.3f} '
          f'| {mean(xr):7.4f} {min(xr):7.4f} {max(xr):7.4f}')
print('\nmajority voting:')
for ncr in range(0,4):
    g=[r for r in results if r['ncross']==ncr]
    if not g: continue
    f=[x['vote_f1'] for x in g]; xr=[x['vote_xrec'] for x in g]
    print(f'{ncr:>10d} of {SIZE} {len(g):>6d} | {mean(f):7.3f} {min(f):7.3f} {max(f):7.3f} '
          f'| {mean(xr):7.4f} {min(xr):7.4f} {max(xr):7.4f}')
