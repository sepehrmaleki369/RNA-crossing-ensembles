"""Fix for UFold's over-prediction: drop its least-trusted pairs and output the rest directly
(no folding tool). CPU only, choices on VL0 only.

Rules, for each ranking score (ours v2 and the baselines):
    global cut   keep pairs whose score is above the VL0 quantile q
    MFE budget   per sequence keep the top round(a * #pairs in the ViennaRNA MFE structure)
Output pairs are made one-partner-per-base greedily by score (crossing pairs allowed, as in UFold).
Test: mean F1 vs UFold alone, paired bootstrap. Output: results/analysis/pair_budget.json
"""

import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HF = ROOT / 'results' / 'hfold'
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hfold_pipeline import parse_db, prf                 # noqa: E402
from gate_analysis import boot                           # noqa: E402

SCORES = {'SVD+rawprob+ViennaRNA-helix (ours v2)': 'rawprob_vienna_svd_helix_lr',
          'SVD+rawprob (ours v2, no thermo)': 'rawprob_svd_lr',
          'MC+rawprob+ViennaRNA-helix': 'rawprob_vienna_mc_helix_lr', 'MC+rawprob': 'rawprob_mc_lr',
          'rawprob+ViennaRNA-helix': 'rawprob_vienna_helix_lr', 'raw prob': 'raw_prob'}
QS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
AS = [0.6, 0.8, 1.0, 1.2, 1.4, 1.7, 2.0]


def n_mfe(seq):
    import RNA
    return len(parse_db(RNA.fold(seq)[0]))


def load(parts):
    recs = []
    for ds in parts:
        d = json.load(open(HF / f'pred_scored2_{ds}.json'))
        C = {c: k for k, c in enumerate(d['columns'])}
        recs += [dict(r, _C=C) for r in d['records'] if set(r['seq']) <= set('ACGU')]
    return recs


def one_partner(rows, col):
    used, out = set(), []
    for p in sorted(rows, key=lambda p: -p[col]):
        if p[0] not in used and p[1] not in used:
            out.append((p[0], p[1]))
            used.update((p[0], p[1]))
    return out


def f1s(recs, pick):
    return [prf(pick(r), [tuple(t) for t in r['true_pairs']])[2] for r in recs]


def main():
    sets = {'VL0': load(['VL0']), 'TS0': load(['TS0']), 'PDB_TS1+TS2': load(['PDB_TS1', 'PDB_TS2'])}
    with Pool(8) as pool:
        for recs in sets.values():
            for r, n in zip(recs, pool.map(n_mfe, [r['seq'] for r in recs])):
                r['_nmfe'] = n
    val = sets['VL0']
    base = {ds: f1s(recs, lambda r: [(p[0], p[1]) for p in r['pred']]) for ds, recs in sets.items()}
    res = {'UFold alone': {ds: float(np.mean(v)) for ds, v in base.items()}}
    for name, cname in SCORES.items():
        col = val[0]['_C'][cname]
        pooled = np.array([p[col] for r in val for p in r['pred']])
        rules = {}
        for q in QS:
            t = float(np.quantile(pooled, q))
            rules[f'global cut q={q}'] = (lambda t: lambda r: one_partner([p for p in r['pred'] if p[col] >= t], col))(t)
        for a in AS:
            rules[f'MFE budget a={a}'] = (lambda a: lambda r: one_partner(sorted(r['pred'], key=lambda p: -p[col])[:max(1, round(a * r['_nmfe']))], col))(a)
        vl = {k: float(np.mean(f1s(val, fn))) for k, fn in rules.items()}
        best = {kind: max((k for k in vl if k.startswith(kind)), key=vl.get) for kind in ['global cut', 'MFE budget']}
        res[name] = {}
        for kind, k in best.items():
            entry = {'rule (chosen on VL0)': k, 'VL0': vl[k]}
            for ds in ['TS0', 'PDB_TS1+TS2']:
                v = f1s(sets[ds], rules[k])
                entry[ds] = {'mean_f1': float(np.mean(v)), 'minus_ufold_alone': boot(v, base[ds])}
            res[name][kind] = entry
    json.dump(res, open(ROOT / 'results' / 'analysis' / 'pair_budget.json', 'w'), indent=2)
    f = lambda x: f'{math.floor(x * 1000) / 1000:.3f}'
    print('UFold alone:', {k: f(v) for k, v in res['UFold alone'].items()})
    for name in SCORES:
        for kind, e in res[name].items():
            print(f"{name:40s} {kind:10s} [{e['rule (chosen on VL0)']}] VL0 {f(e['VL0'])} | " + ' | '.join(
                f"{ds} {f(e[ds]['mean_f1'])} (vs UFold {f(e[ds]['minus_ufold_alone'][0])} [{f(e[ds]['minus_ufold_alone'][1][0])}, {f(e[ds]['minus_ufold_alone'][1][1])}])"
                for ds in ['TS0', 'PDB_TS1+TS2']))


if __name__ == '__main__':
    main()
