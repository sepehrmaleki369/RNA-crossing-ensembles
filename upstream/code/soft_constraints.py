"""Uncertainty-weighted soft constraints: UFold pairs become pseudo-energy bonuses/penalties
inside ViennaRNA folding (CPU only; choices on VL0 only).

For every pair UFold predicts, a calibrated probability that the pair is correct,
p = sigmoid(score), where score is a logistic regression fitted on VL0 (score_pairs_v2.py):
    SVD+rawprob (ours)   rawprob_svd_lr
    MC+rawprob           rawprob_mc_lr        (baseline)
    raw prob             logit of UFold's raw probability (baseline, not calibrated)
pseudo-energy added to that pair: E = -beta * logit(p) kcal/mol (bonus if p > 0.5, penalty if
p < 0.5), beta chosen on VL0. The soft-constrained ViennaRNA MFE structure is the output
(pseudoknot-free); it is also saved as the core for Spark (pseudoknot step, done separately).
Baselines: UFold alone, plain ViennaRNA MFE. Output: results/analysis/soft_constraints.json,
results/hfold/softcore_{ds}.json (chosen beta per score).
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

# name: (uncertainty column or None, beta grid, gamma grid). E = -(beta * logit(raw prob) + gamma * column)
SCORES = {'raw prob': (None, [0.05, 0.1, 0.15, 0.25, 0.4], [0.0]),
          'raw prob + SVD (ours)': ('rawprob_svd_lr', [0.05, 0.1, 0.15, 0.25, 0.4], [0.05, 0.1, 0.25, 0.5]),
          'raw prob + MC': ('rawprob_mc_lr', [0.05, 0.1, 0.15, 0.25, 0.4], [0.05, 0.1, 0.25, 0.5]),
          'raw prob + ensemble': ('rawprob_ens_lr', [0.05, 0.1, 0.15, 0.25, 0.4], [0.05, 0.1, 0.25, 0.5])}


def logit(x):
    x = min(max(x, 1e-6), 1 - 1e-6)
    return math.log(x / (1 - x))


def fold_sc(job):
    seq, pairs = job                                     # pairs: [(i, j, energy)], 0-based
    import RNA
    fc = RNA.fold_compound(seq)
    for i, j, e in pairs:
        fc.sc_add_bp(i + 1, j + 1, e)
    return parse_db(fc.mfe()[0])


PREFIX = 'pred_scored2'                                 # set by --prefix


def load(parts):
    recs = []
    for ds in parts:
        d = json.load(open(HF / f'{PREFIX}_{ds}.json'))
        C = {c: k for k, c in enumerate(d['columns'])}
        recs += [dict(r, _C=C) for r in d['records'] if set(r['seq']) <= set('ACGU')]
    return recs


def jobs_for(recs, cname, beta, gamma):
    out = []
    for r in recs:
        cr = r['_C']['raw_prob']
        cu = r['_C'][cname] if cname else None
        pe = [(p[0], p[1], -(beta * logit(p[cr]) + (gamma * float(np.clip(p[cu], -20, 20)) if cu is not None else 0.0)))
              for p in r['pred']]                            # p[cu] is a calibrated logit (score_pairs_v2.py)
        out.append((r['seq'], pe))
    return out


def main():
    import argparse
    global PREFIX
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', default='pred_scored2')
    ap.add_argument('--select_on', default='VL0', choices=['VL0', 'VL0+PDB_VL1'],
                    help='validation set(s) for beta/gamma; VL0+PDB_VL1 = mean of the two validation F1s')
    ap.add_argument('--tag', default='')
    ap.add_argument('--tests', nargs='+', default=['TS0', 'PDB_TS1+TS2'])
    ap.add_argument('--val', default='VL0', help="validation set (replaces VL0 in --select_on)")
    a = ap.parse_args()
    PREFIX = a.prefix
    sets = {'VL0': load([a.val])}                           # key 'VL0' = this run's validation set
    for t in a.tests:
        sets[t] = load(['PDB_TS1', 'PDB_TS2'] if t == 'PDB_TS1+TS2' else [t])
    if a.select_on == 'VL0+PDB_VL1':
        sets['PDB_VL1'] = load(['PDB_VL1'])
    T = {ds: [[tuple(t) for t in r['true_pairs']] for r in recs] for ds, recs in sets.items()}
    for n in [n for n, (c, _, _) in SCORES.items() if c is not None and c not in sets['VL0'][0]['_C']]:
        del SCORES[n]                                       # score column not in these files (e.g. no ensemble)
    res, cores = {}, {}
    with Pool(16) as pool:
        ufold = {ds: [prf([(p[0], p[1]) for p in r['pred']], t)[2] for r, t in zip(recs, T[ds])] for ds, recs in sets.items()}
        mfe = {ds: [prf(s, t)[2] for s, t in zip(pool.map(fold_sc, [(r['seq'], []) for r in recs]), T[ds])] for ds, recs in sets.items()}
        res['UFold alone'] = {ds: float(np.mean(v)) for ds, v in ufold.items()}
        res['ViennaRNA MFE (no constraints)'] = {ds: float(np.mean(v)) for ds, v in mfe.items()}
        for name, (cname, bgrid, ggrid) in SCORES.items():
            vl = {}
            for b in bgrid:
                for g in ggrid:
                    vs = []
                    for vds in a.select_on.split('+'):
                        st = pool.map(fold_sc, jobs_for(sets[vds], cname, b, g))
                        vs.append(float(np.mean([prf(s, t)[2] for s, t in zip(st, T[vds])])))
                    vl[(b, g)] = float(np.mean(vs))
                    print(f'[VL0] {name} beta={b} gamma={g}: {vl[(b, g)]:.4f}', flush=True)
            bb = max(vl, key=vl.get)
            res[name] = {'beta, gamma (chosen on VL0)': list(bb), 'VL0 best': vl[bb], 'selected_on': a.select_on, 'prefix': PREFIX}
            for ds in a.tests:
                st = pool.map(fold_sc, jobs_for(sets[ds], cname, *bb))
                f1 = [prf(s, t)[2] for s, t in zip(st, T[ds])]
                res[name][ds] = {'mean_f1': float(np.mean(f1)), 'minus_ufold_alone': boot(f1, ufold[ds]),
                                 'minus_vienna_mfe': boot(f1, mfe[ds]), 'per_seq_f1': f1}
                cores.setdefault(ds, {})[name] = [s for s in st]
            for other in [n for n in SCORES if n != name and n in res and a.tests[0] in res[n]]:
                for ds in a.tests:
                    res[name][ds][f'minus {other}'] = boot(res[name][ds]['per_seq_f1'], res[other][ds]['per_seq_f1'])
    for ds, c in cores.items():
        json.dump({'names': [r['name'] for r in sets[ds]], 'cores': c}, open(HF / f'softcore{a.tag}_{ds}.json', 'w'))
    for n in SCORES:
        for ds in a.tests:
            res[n][ds].pop('per_seq_f1')
    json.dump(res, open(ROOT / 'results' / 'analysis' / f'soft_constraints{a.tag}.json', 'w'), indent=2)
    f = lambda x: f'{math.floor(x * 1000) / 1000:.3f}'
    ci = lambda d: f'{f(d[0])} [{f(d[1][0])}, {f(d[1][1])}]'
    print('\nUFold alone', {k: f(v) for k, v in res['UFold alone'].items()})
    print('ViennaRNA MFE', {k: f(v) for k, v in res['ViennaRNA MFE (no constraints)'].items()})
    for n in SCORES:
        r = res[n]
        print(f"\n{n} (beta, gamma={r['beta, gamma (chosen on VL0)']}, VL0 {f(r['VL0 best'])})")
        for ds in a.tests:
            e = r[ds]
            print(f"  {ds:12s} F1 {f(e['mean_f1'])} | vs UFold {ci(e['minus_ufold_alone'])} | vs MFE {ci(e['minus_vienna_mfe'])} | " +
                  ' | '.join(f"{k} {ci(v)}" for k, v in e.items() if k.startswith('minus ') and k not in ('minus_ufold_alone', 'minus_vienna_mfe')))


if __name__ == '__main__':
    main()
