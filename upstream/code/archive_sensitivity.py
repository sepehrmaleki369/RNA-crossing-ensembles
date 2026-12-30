"""ArchiveII checks for validation-ID reuse in the original outer-fold feature cache.

Run two paired comparisons using the same outer models. The first keeps all sequences
and removes inputs that use family-specific calibration. The second keeps all nine
candidates but scores only the IDs absent from every calibration split. Both omit
training-distance features because the cache used a different reference set for each
family. Recompute agreement over the actual candidate pool in both checks.
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np

import lofo_unc_ablation as L
import rna_significance as significance
from hfold_pipeline import prf

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / 'data_raw/ArchiveII_famfold'
POOL = list(L.CANDS)
GROUPS = dict(L.GROUPS)


def recompute_agreement(row):
    pairs = {k: set(map(tuple, row['structs'][k])) for k in L.CANDS}
    scores = {k: [] for k in L.CANDS}
    for a, b in combinations(L.CANDS, 2):
        f1 = prf(pairs[a], pairs[b])[2]
        scores[a].append(f1)
        scores[b].append(f1)
    for tool, values in scores.items():
        row['cands'][tool]['agree_mean'] = float(np.mean(values))
    row['seq']['committee'] = float(np.mean([row['cands'][k]['agree_mean'] for k in L.CANDS]))


def run(uncalibrated):
    L.LEAKFREE = True
    L.CANDS = [c for c in POOL if not (uncalibrated and c == 'softcore_rawprob')]
    L.GROUPS = {k: v for k, v in GROUPS.items() if k != 'Distance to training data'}
    if uncalibrated:
        for key, (sf, cf) in L.GROUPS.items():
            L.GROUPS[key] = tuple([f for f in fields if not f.endswith(('svdlr', 'mclr'))]
                                  for fields in (sf, cf))
    calibrated = {r['name'] for f in L.FAMS for r in json.loads((DATA / f'{f}_valid.json').read_text())}
    per_family = {}
    sizes = {}
    overlap = {}
    for family in L.FAMS:
        L._CACHE.clear()
        d = L.fold_data(family)
        ids = [r['name'] for r in json.loads((DATA / f'{family}_test.json').read_text())]
        cache = L.A / 'leakfree' / f'outer_{family}' / f'lofo_tools_{family}.json'
        assert ids == json.loads(cache.read_text())['names']
        overlap[family] = len(calibrated.intersection(ids))
        if not uncalibrated:
            d[family] = [r for name, r in zip(ids, d[family], strict=True) if name not in calibrated]
        for rows in d.values():
            for row in rows:
                recompute_agreement(row)
        values, _ = significance.variants(d, None, None, lofo_fam=family)
        per_family[family] = {name: float(x.mean()) for name, x in values.items()}
        sizes[family] = len(d[family])
        print(family, sizes[family], flush=True)
    totals = {}
    for key in per_family[L.FAMS[0]]:
        vals = [per_family[f][key] for f in L.FAMS]
        totals[key] = dict(pooled=float(np.average(vals, weights=[sizes[f] for f in L.FAMS])),
                           family_weighted=float(np.mean(vals)))
    return dict(n=sum(sizes.values()), n_by_family=sizes, calibration_overlap=overlap,
                candidates=L.CANDS, feature_groups=L.GROUPS, scores=totals, per_family=per_family)


if __name__ == '__main__':
    results = {'uncalibrated_eight': run(True), 'excluded_calibration_ids_nine': run(False)}
    (L.A / 'archive_sensitivity.json').write_text(json.dumps(results, indent=2, allow_nan=False))
    print('Sensitivity checks complete')
