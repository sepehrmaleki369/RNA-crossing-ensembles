"""v3 pair scores: same features as score_pairs_v2.py (UFold raw output, SVD / MC logit spread,
ViennaRNA, helix averages), but the logistic regressions are fitted on TWO validation sets with
equal total weight: bpRNA VL0 and the PDB validation split VL1 (SPOT-RNA release). Aim: weights
that transfer to new RNA families. Test sets are not used for fitting.
Feature sets fixed in advance (the v2 choices): SVD 'std+cv', MC 'std+cv'.
Output: results/hfold/pred_scored3_{ds}.json, results/analysis/score_pairs_v3.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_uncertainty_rna as E                          # noqa: E402
from analysis_selection import auroc                      # noqa: E402
from score_pairs_v2 import features, BASE, SVD_SETS, MC_SETS   # noqa: E402

DATASETS = ['VL0', 'PDB_VL1', 'TS0', 'PDB_TS1', 'PDB_TS2']
FINAL = {'rawprob_vienna_helix_lr': BASE, 'rawprob_vienna_svd_helix_lr': BASE + SVD_SETS['svd std+cv'],
         'rawprob_vienna_mc_helix_lr': BASE + MC_SETS['mc std+cv'],
         'rawprob_svd_lr': ['raw_prob'] + SVD_SETS['svd std+cv'], 'rawprob_mc_lr': ['raw_prob'] + MC_SETS['mc std+cv']}


def fit_wlogreg(X, y, w, l2=1e-3, steps=3000, lr=0.5):
    mu = np.average(X, 0, w)
    sd = np.sqrt(np.average((X - mu) ** 2, 0, w)) + 1e-9
    Z = np.c_[(X - mu) / sd, np.ones(len(X))]
    w = w / w.sum()
    b = np.zeros(Z.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-Z @ b))
        b -= lr * (Z.T @ (w * (p - y)) + l2 * np.r_[b[:-1], 0])
    return lambda A: np.c_[(A - mu) / sd, np.ones(len(A))] @ b, b.tolist()


def main():
    torch.manual_seed(0)
    net = E.FCNNet(img_ch=17).to(E.DEV)
    net.load_state_dict(torch.load(E.ROOT / 'models' / 'ufold_real_TR0_seed0' / 'best.pt', map_location=E.DEV))
    net.train()                                           # UFold's test protocol
    svd, mcd = E.FastSVD(net, 0.2), E.PostHocDropout(net)
    files, rows = {}, {}
    for ds in DATASETS:
        d = json.load(open(E.ROOT / 'results' / 'hfold' / f'pred_scored_{ds}.json'))
        files[ds], rows[ds] = d, features(net, svd, mcd, d, 20)
        print(ds, len(rows[ds]), 'pairs', flush=True)
    fit = rows['VL0'] + rows['PDB_VL1']
    wt = np.r_[np.full(len(rows['VL0']), 0.5 / len(rows['VL0'])), np.full(len(rows['PDB_VL1']), 0.5 / len(rows['PDB_VL1']))]
    y = np.array([x['y'] for x in fit])
    scorer = {}
    for c, feats in FINAL.items():
        g, b = fit_wlogreg(np.array([[x[f] for f in feats] for x in fit]), y, wt)
        scorer[c] = (g, feats, dict(zip(feats + ['bias'], b)))
    rep = {'fitted_on': 'VL0 + PDB_VL1, equal total weight', 'weights': {c: s[2] for c, s in scorer.items()}, 'auroc_by_dataset': {}}
    for ds in DATASETS:
        R = rows[ds]
        sc = {c: g(np.array([[x[f] for f in feats] for x in R])) for c, (g, feats, _) in scorer.items()}
        yy = np.array([x['y'] for x in R])
        rep['auroc_by_dataset'][ds] = {c: auroc(yy, s) for c, s in sc.items()}
        rep['auroc_by_dataset'][ds]['raw_prob'] = auroc(yy, np.array([x['raw_prob'] for x in R]))
        d = files[ds]
        for n, x in enumerate(R):
            d['records'][x['rec']]['pred'][x['pi']] += [x['raw_prob']] + [float(sc[c][n]) for c in FINAL]
        d['columns'] = d['columns'] + ['raw_prob'] + list(FINAL)
        json.dump(d, open(E.ROOT / 'results' / 'hfold' / f'pred_scored3_{ds}.json', 'w'))
    json.dump(rep, open(E.ROOT / 'results' / 'analysis' / 'score_pairs_v3.json', 'w'), indent=2)
    print(json.dumps(rep['auroc_by_dataset'], indent=1), flush=True)


if __name__ == '__main__':
    main()
