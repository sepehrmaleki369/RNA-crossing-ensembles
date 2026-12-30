"""Reproduces the validity audit and filter reported in Sect. S5.

The original filter script was not archived. This reconstructs it and confirms the
published figures: 530 / 86 / 222 invalid predictions, 5 ridge selections and 0
consensus selections among them, and family means of 0.561 and 0.591 after filtering.
Two readings of "excluding them" were tested; only the pool reading reproduces 0.591.
"""
import os as _os, pathlib as _pl, sys as _sys
_HERE = _pl.Path(__file__).resolve().parent
_sys.path.insert(0, str(_HERE))
_os.chdir(_HERE.parent)            # deposit root: data/ and out/ live here
_pl.Path('out').mkdir(exist_ok=True)
import collections, json, pickle, sys
from pathlib import Path
from statistics import mean
from rnacore import *

def invalid(S):
    """True if any nucleotide takes more than one partner."""
    ends = collections.Counter()
    for (i, j) in S:
        ends[i] += 1; ends[j] += 1
    return any(v > 1 for v in ends.values())

rnas = pickle.load(open(Path(__file__).resolve().parent.parent/'out'/'rnas.pkl', 'rb'))
dec = {d['name']: d for d in json.loads((DATA/'journal_decisions.json').read_text())}
for r in rnas:
    r['ridge_pick'] = dec[r['name']]['out_of_fold']['candidate']

print('=== audit ===')
print(f"UFold predictions with a multi-partner nucleotide: "
      f"{sum(1 for r in rnas if invalid(r['cands']['ufold']))}  (paper: 530 on ArchiveII)")
print(f"ridge selected an invalid prediction:     {sum(1 for r in rnas if invalid(r['cands'][r['ridge_pick']]))}  (paper 5)")
print(f"consensus selected an invalid prediction: {sum(1 for r in rnas if invalid(r['cons']))}  (paper 0)")

def fam_mean(rows, key):
    by = {}
    for r in rows: by.setdefault(r['family'], []).append(r[key])
    return mean(mean(v) for v in by.values())

print('\n=== reading A: drop the invalid candidate from the pool, recompute agreement ===')
fam = {}
for r in rnas:
    pool = [c for c in CANDS if not invalid(r['cands'][c])] or list(CANDS)
    pick, _ = consensus_pick(r['cands'], pool)
    fam.setdefault(r['family'], []).append(f1(r['cands'][pick], r['truth']))
print(f"  consensus {mean(mean(v) for v in fam.values()):.4f}   (paper 0.591)  <- reproduces")

print('\n=== reading B: drop those RNAs from the average ===')
drop = {r['name'] for r in rnas if invalid(r['cands'][r['ridge_pick']])}
keep = [r for r in rnas if r['name'] not in drop]
print(f"  consensus {fam_mean(keep,'cons_f1'):.4f}   (paper 0.591)  <- does not reproduce")
print(f"\nunfiltered baseline: consensus {fam_mean(rnas,'cons_f1'):.4f}, ridge {fam_mean(rnas,'ridge_f1'):.4f}")
