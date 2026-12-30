"""Uncertainty-adaptive trust: per sequence, how much should ViennaRNA trust UFold?

A sequence-level logistic model, fitted on VL0, predicts p_bad = P(UFold F1 < 0.5) from features
of the pairs UFold predicts. The soft-constraint pseudo-energy of every UFold pair is then scaled
by the sequence's trust w = (1 - p_bad)^k:
    E = -w * (beta * logit(raw prob) + gamma * u),   u = calibrated uncertainty logit (SVD or MC)
k = 0 means no gating (the earlier soft constraints). beta, gamma, k chosen on VL0 only.
Gates (sequence features), for a fair comparison:
    raw     log length, pairs per nt, mean raw prob
    SVD     raw + mean SVD+rawprob score                        (ours)
    MC      raw + mean MC+rawprob score
CPU only. Output: results/analysis/gate_soft.json (+ per-variant cores in results/hfold/gatecore_*.json)
"""

import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import soft_constraints as SC                             # noqa: E402
from soft_constraints import load, fold_sc, logit         # noqa: E402
from hfold_pipeline import prf                            # noqa: E402
from gate_analysis import boot                            # noqa: E402
from analysis_selection import fit_logreg, auroc          # noqa: E402

GATES = {'raw': ['loglen', 'pairs_per_nt', 'raw_prob'],
         'SVD': ['loglen', 'pairs_per_nt', 'raw_prob', 'svd_raw'],
         'MC': ['loglen', 'pairs_per_nt', 'raw_prob', 'mc_raw'],
         'ENS': ['loglen', 'pairs_per_nt', 'raw_prob', 'ens_raw']}
VARIANTS = {   # name: (gate, uncertainty column for the pair term or None)
    'raw-prob core, raw gate': ('raw', None),
    'raw-prob core, SVD gate (ours)': ('SVD', None),
    'raw-prob core, MC gate': ('MC', None),
    'SVD core, SVD gate (ours)': ('SVD', 'rawprob_svd_lr'),
    'MC core, MC gate': ('MC', 'rawprob_mc_lr'),
    'raw-prob core, ensemble gate': ('ENS', None),
    'ensemble core, ensemble gate': ('ENS', 'rawprob_ens_lr')}
BETAS, GAMMAS, KS = [0.05, 0.1, 0.15, 0.25], [0.0, 0.25, 0.5], [0, 1, 2, 4]


def seqfeat(r):
    C, P = r['_C'], r['pred']
    m = lambda c: float(np.mean([p[C[c]] for p in P])) if P else 0.0
    return {'loglen': math.log(len(r['seq'])), 'pairs_per_nt': len(P) / len(r['seq']), 'raw_prob': m('raw_prob'),
            'svd_raw': m('rawprob_svd_lr'), 'mc_raw': m('rawprob_mc_lr'),
            'ens_raw': m('rawprob_ens_lr') if 'rawprob_ens_lr' in C else 0.0}


def jobs(recs, w, ucol, beta, gamma):
    out = []
    for r, ws in zip(recs, w):
        cr = r['_C']['raw_prob']
        cu = r['_C'][ucol] if ucol else None
        out.append((r['seq'], [(p[0], p[1], -ws * (beta * logit(p[cr]) + (gamma * float(np.clip(p[cu], -20, 20)) if cu is not None else 0.0)))
                               for p in r['pred']]))
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--val', default='VL0', help="validation set standing in for VL0 (e.g. AII_<family>_valid)")
    ap.add_argument('--tests', nargs='+', default=['TS0', 'PDB_TS1+TS2', 'bpnew'])
    ap.add_argument('--k_fixed', type=int, default=None,
                    help='use this k (trust decay) instead of choosing it; beta, gamma still chosen on --val with k=0')
    ap.add_argument('--k_on', default='VL0', choices=['VL0', 'PDB_VL1'],
                    help='validation set for k (trust decay); beta, gamma always from VL0 (with k=0)')
    ap.add_argument('--tag', default='')
    ap.add_argument('--prefix', default='pred_scored2b')
    ap.add_argument('--vl1_prefix', default='pred_scored2c', help='file prefix holding PDB_VL1 scored with the same VL0 weights')
    args = ap.parse_args()
    SC.PREFIX = args.prefix
    tests = args.tests
    sets = {'VL0': load([args.val]), **{t: load(['PDB_TS1', 'PDB_TS2'] if t == 'PDB_TS1+TS2' else [t]) for t in tests}}
    if args.k_on == 'PDB_VL1':
        SC.PREFIX = args.vl1_prefix                        # same VL0-fitted weights, PDB_VL1 scored
        sets['PDB_VL1'] = load(['PDB_VL1'])
        SC.PREFIX = args.prefix
    T = {ds: [[tuple(t) for t in r['true_pairs']] for r in recs] for ds, recs in sets.items()}
    if 'rawprob_ens_lr' not in sets['VL0'][0]['_C']:      # no ensemble scores in these files
        for n in [n for n, (g, _) in VARIANTS.items() if g == 'ENS']:
            del VARIANTS[n]
        GATES.pop('ENS', None)
    uf = {ds: [prf([(p[0], p[1]) for p in r['pred']], t)[2] for r, t in zip(recs, T[ds])] for ds, recs in sets.items()}
    F = {ds: [seqfeat(r) for r in recs] for ds, recs in sets.items()}
    yv = np.array([int(x < 0.5) for x in uf['VL0']])
    pbad = {}
    res = {'UFold alone': {ds: float(np.mean(v)) for ds, v in uf.items()}, 'gate_auroc_bad_seq': {}}
    for g, feats in GATES.items():
        fn, _ = fit_logreg(np.array([[x[f] for f in feats] for x in F['VL0']]), yv)
        pbad[g] = {ds: 1 / (1 + np.exp(-fn(np.array([[x[f] for f in feats] for x in F[ds]])))) for ds in sets}
        res['gate_auroc_bad_seq'][g] = {ds: auroc(np.array([int(x < 0.5) for x in uf[ds]]), pbad[g][ds]) for ds in sets}
    with Pool(16) as pool:
        mfe = {ds: [prf(s, t)[2] for s, t in zip(pool.map(fold_sc, [(r['seq'], []) for r in recs]), T[ds])] for ds, recs in sets.items()}
        res['ViennaRNA MFE'] = {ds: float(np.mean(v)) for ds, v in mfe.items()}
        per = {}
        for name, (g, ucol) in VARIANTS.items():
            best, bkey = -1, None
            for k in (KS if args.k_on == 'VL0' and args.k_fixed is None else [0]):
                w = (1 - pbad[g]['VL0']) ** k
                for b in BETAS:
                    for gm in (GAMMAS if ucol else [0.0]):
                        st = pool.map(fold_sc, jobs(sets['VL0'], w, ucol, b, gm))
                        v = float(np.mean([prf(s, t)[2] for s, t in zip(st, T['VL0'])]))
                        if v > best:
                            best, bkey = v, (k, b, gm)
            k, b, gm = bkey
            if args.k_fixed is not None:                      # pre-specified trust decay (chosen earlier on PDB VL1)
                k = args.k_fixed
                bkey = (k, b, gm)
            elif args.k_on == 'PDB_VL1':                       # beta, gamma fixed from VL0; k from the PDB validation split
                kv = {}
                for kk in KS:
                    st = pool.map(fold_sc, jobs(sets['PDB_VL1'], (1 - pbad[g]['PDB_VL1']) ** kk, ucol, b, gm))
                    kv[kk] = float(np.mean([prf(s, t)[2] for s, t in zip(st, T['PDB_VL1'])]))
                k = max(kv, key=kv.get)
                bkey = (k, b, gm)
            res[name] = {'k, beta, gamma (chosen on VL0)': list(bkey), 'VL0': best, 'val_set': args.val,
                         'k_chosen_on': f'fixed at {args.k_fixed}' if args.k_fixed is not None else args.k_on}
            if args.k_on == 'PDB_VL1':
                res[name]['PDB_VL1 F1 by k'] = kv
            per[name] = {}
            for ds in tests:
                st = pool.map(fold_sc, jobs(sets[ds], (1 - pbad[g][ds]) ** k, ucol, b, gm))
                f1 = [prf(s, t)[2] for s, t in zip(st, T[ds])]
                per[name][ds] = f1
                res[name][ds] = {'mean_f1': float(np.mean(f1)), 'minus_ufold_alone': boot(f1, uf[ds]), 'minus_vienna_mfe': boot(f1, mfe[ds]),
                                 'mean_trust_w': float(np.mean((1 - pbad[g][ds]) ** k))}
                json.dump({'names': [r['name'] for r in sets[ds]], 'cores': st}, open(ROOT / 'results' / 'hfold' / f"gatecore{args.tag}_{name.split(',')[0].replace(' ', '_')}_{g}_{ds}.json", 'w'))
            print(name, res[name]['k, beta, gamma (chosen on VL0)'], {ds: round(res[name][ds]['mean_f1'], 4) for ds in tests}, flush=True)
        for a in VARIANTS:
            for b_ in VARIANTS:
                if a != b_:
                    for ds in tests:
                        res[a][ds][f'minus {b_}'] = boot(per[a][ds], per[b_][ds])
    json.dump(res, open(ROOT / 'results' / 'analysis' / f'gate_soft{args.tag}.json', 'w'), indent=2)
    f = lambda x: '  –  ' if x is None else f'{math.floor(x * 1000) / 1000:.3f}'
    ci = lambda d: f'{f(d[0])} [{f(d[1][0])}, {f(d[1][1])}]'
    print('\nUFold alone', {k: f(v) for k, v in res['UFold alone'].items()}, '| ViennaRNA MFE', {k: f(v) for k, v in res['ViennaRNA MFE'].items()})
    print('gate AUROC for F1<0.5 sequences:', {g: {ds: f(v) for ds, v in d.items()} for g, d in res['gate_auroc_bad_seq'].items()})
    for n in VARIANTS:
        print(f"\n{n}: k, beta, gamma = {res[n]['k, beta, gamma (chosen on VL0)']} (VL0 {f(res[n]['VL0'])})")
        for ds in tests:
            e = res[n][ds]
            print(f"  {ds:12s} F1 {f(e['mean_f1'])} (mean trust {f(e['mean_trust_w'])}) | vs UFold {ci(e['minus_ufold_alone'])} | vs MFE {ci(e['minus_vienna_mfe'])} | "
                  + ' | '.join(f"{k.replace('minus ', '- ')} {ci(v)}" for k, v in e.items() if k.startswith('minus ') and 'gate' in k))


if __name__ == '__main__':
    main()
