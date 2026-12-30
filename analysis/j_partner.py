"""Partner-match metric and per-family breakdown (Table 1 and Tables S6–S7).

A *status* match counts a reference crossing pair that also crosses something in the
prediction: X(S) n X(T).  A *partner* match is the stricter X(S n T) -- the pair is
correct AND the pair it crosses is correct too.  Stage-two merging reuses the exact
rule of d_remedy.py (support-ordered, endpoint-conflict-free) so the counts agree
with the published two-stage table.
"""
import os as _os, pathlib as _pl, sys as _sys
_HERE = _pl.Path(__file__).resolve().parent
_sys.path.insert(0, str(_HERE))
_os.chdir(_HERE.parent)
_pl.Path('out').mkdir(exist_ok=True)
import pickle, json, collections
from statistics import mean
from rnacore import *
from fastcross import crossing_set_np

rnas = pickle.load(open('out/rnas.pkl', 'rb'))
TOTC = sum(len(r['cross_truth']) for r in rnas)
cc = [c for c in CANDS if c in CROSS_CAPABLE]
for r in rnas:
    r['xc'] = {c: crossing_set_np(r['cands'][c]) for c in CANDS}

def two_stage(r, t):
    """Identical to d_remedy.py: add crossing pairs with >= t support, support-ordered."""
    base = set(r['cons'])
    cnt = collections.Counter()
    for c in cc:
        for p in r['xc'][c]:
            cnt[p] += 1
    used = set()
    for (i, j) in base:
        used.add(i); used.add(j)
    newp = set()
    for (i, j) in sorted({p for p, n in cnt.items() if n >= t}, key=lambda p: (-cnt[p], p)):
        if i in used or j in used:
            continue
        used.add(i); used.add(j); newp.add((i, j))
    return base | newp

RULES = [('Consensus',       lambda r: set(r['cons'])),
         ('Majority voting', lambda r: majority_vote(r['cands'], CANDS)),
         ('Ridge',           lambda r: set(r['ridge'])),
         ('Fixed blend',     lambda r: r['cands']['blend_const_w0.3_g1.0']),
         ('CParty',          lambda r: r['cands']['cparty_noinput']),
         ('ProbKnot',        lambda r: r['cands']['rs_probknot']),
         ('UFold',           lambda r: r['cands']['ufold']),
         ('Two-stage, t>=2', lambda r: two_stage(r, 2)),
         ('Two-stage, t>=1', lambda r: two_stage(r, 1))]

print('=== status vs partner matches, pooled over all 3,865 sequences ===')
print(f'reference crossing pairs: {TOTC}\n')
hdr = f"{'Rule':18s}{'Pred':>8s}{'Status':>8s}{'Prec':>8s}{'RNAs':>6s}{'Partner':>9s}{'Prec':>8s}{'RNAs':>6s}"
print(hdr); print('-'*len(hdr))
out = {}
for name, g in RULES:
    pred = st = pt = 0; nst = npt = 0
    for r in rnas:
        S = g(r); XS = crossing_set_np(S)
        pred += len(XS)
        a = len(XS & r['cross_truth']); b = len(crossing_set_np(S & r['truth']))
        st += a; pt += b
        if a: nst += 1
        if b: npt += 1
    out[name] = dict(predicted=pred, status=st, partner=pt, status_rnas=nst, partner_rnas=npt,
                     status_prec=st/pred if pred else None, partner_prec=pt/pred if pred else None,
                     status_recall=st/TOTC, partner_recall=pt/TOTC)
    sp = f'{st/pred:.4f}' if pred else '--'
    pp = f'{pt/pred:.4f}' if pred else '--'
    print(f'{name:18s}{pred:8d}{st:8d}{sp:>8s}{nst:6d}{pt:9d}{pp:>8s}{npt:6d}')

print('\n=== per family (families with no reference crossing pair are omitted) ===')
fams = [f for f in FAMILIES if any(r['family'] == f and r['cross_truth'] for r in rnas)]
shown = ['Consensus', 'Two-stage, t>=2', 'Two-stage, t>=1', 'UFold']
hdr = f"{'Family':12s}{'Refs':>6s}{'XPairs':>8s}" + ''.join(f'{n.split(",")[-1].strip():>16s}' for n in shown)
print(hdr); print('-'*len(hdr))
perfam = {}
for fam in fams:
    g = [r for r in rnas if r['family'] == fam]
    xp = sum(len(r['cross_truth']) for r in g)
    cells = []; perfam[fam] = dict(refs=sum(1 for r in g if r['cross_truth']), xpairs=xp)
    for n in shown:
        fn = dict(RULES)[n]
        st = sum(len(crossing_set_np(fn(r)) & r['cross_truth']) for r in g)
        pt = sum(len(crossing_set_np(fn(r) & r['truth'])) for r in g)
        perfam[fam][n] = dict(status=st, partner=pt)
        cells.append(f'{st:7d}/{pt:<8d}')
    print(f'{fam:12s}{perfam[fam]["refs"]:6d}{xp:8d}' + ''.join(cells))
print('\n(cells are status/partner matches)')

json.dump(dict(total_crossing_pairs=TOTC, pooled=out, per_family=perfam),
          open('out/partner.json', 'w'), indent=1)
print('\n-> out/partner.json')
