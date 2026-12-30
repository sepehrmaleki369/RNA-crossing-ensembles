"""v2 pair scores for the folding experiment, built on UFold's RAW output (before post-processing).

Per pair predicted by seed-0 UFold (same pairs as predict_pairs.py), on VL0, TS0, PDB_TS1, PDB_TS2:
    raw_prob          sigmoid of the unperturbed logit (the FAIR model-probability baseline)
    svd_std, svd_cv   std of the logit over N SVD passes (all layers, k 10%, sigma 0.2), and std/|logit|
    mc_std, mc_cv     the same for post-hoc MC dropout (p = 0.1)
    vienna            ViennaRNA base-pair probability (from pred_scored_*.json)
    *_helix           helix-averaged versions, helix_len = log(helix length)
Combined scores = logistic regression fitted on ALL of VL0, applied unchanged to the test sets.
Which SVD feature set is "ours" is fixed by a rule decided before any test number is seen:
the SVD-containing set with the highest 2-fold cross-fitted pooled AUROC on VL0.
Output: results/hfold/pred_scored2_{ds}.json, results/analysis/score_pairs_v2.json
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_uncertainty_rna as E                          # noqa: E402
import predict_pairs as P                                 # noqa: E402
from analysis_selection import auroc, helices, fit_logreg  # noqa: E402
from svd_complement import logits_svd, logits_mc          # noqa: E402

BASE = ['raw_prob', 'vienna', 'raw_prob_helix', 'vienna_helix', 'helix_len']
SVD_SETS = {'svd std': ['svd_std', 'svd_std_helix'], 'svd cv': ['svd_cv', 'svd_cv_helix'],
            'svd std+cv': ['svd_std', 'svd_cv', 'svd_std_helix', 'svd_cv_helix']}
MC_SETS = {'mc std': ['mc_std', 'mc_std_helix'], 'mc cv': ['mc_cv', 'mc_cv_helix'],
           'mc std+cv': ['mc_std', 'mc_cv', 'mc_std_helix', 'mc_cv_helix']}
ENS_SETS = {'ens std': ['ens_std', 'ens_std_helix'], 'ens cv': ['ens_cv', 'ens_cv_helix'],
            'ens std+cv': ['ens_std', 'ens_cv', 'ens_std_helix', 'ens_cv_helix']}
DATASETS = ['VL0', 'TS0', 'PDB_TS1', 'PDB_TS2']


def features(net, svd, mcd, d, n, ens=None):
    """ens: optional list of independently trained UFold nets (deep ensemble); adds ens_std / ens_cv,
    the spread of their unperturbed logits (no random numbers drawn, so SVD/MC features are unchanged)."""
    vcol = d['columns'].index('vienna')
    rows = []
    for k, r in enumerate(d['records']):
        if not r['pred']:
            continue
        x, oh, L = P.features(r['seq'])
        ii = torch.tensor([p[0] for p in r['pred']], device=E.DEV)
        jj = torch.tensor([p[1] for p in r['pred']], device=E.DEV)
        with torch.no_grad():
            l0 = net(x)[0, ii, jj]
        ls = logits_svd(svd, x, n)[:, 0, ii, jj]
        lm = logits_mc(mcd, net, x, n)[:, 0, ii, jj]
        if ens:
            with torch.no_grad():
                le = torch.stack([m(x)[0, ii, jj] for m in ens])
        rows.extend(pair_rows(k, r, vcol, l0, ls, lm, le if ens else None))
    return rows


def pair_rows(k, r, vcol, l0, ls, lm, le=None):
    """Build the same helix features from precomputed per-pair logits for one sequence."""
    rows = []
    ok = torch.isfinite(lm).all(1)
    lm = lm[ok] if ok.sum() >= 2 else lm
    t = set(map(tuple, r['true_pairs']))
    pairs = [(p[0], p[1]) for p in r['pred']]
    hel = helices(pairs)
    for m, p in enumerate(r['pred']):
        a0 = abs(float(l0[m])) + 1e-3
        rows.append({'rec': k, 'pi': m, 'helix': (k, hel[m]), 'y': int(pairs[m] in t),
                     'raw_prob': float(torch.sigmoid(l0[m])), 'vienna': p[vcol],
                     'svd_std': float(ls[:, m].std()), 'svd_cv': -float(ls[:, m].std()) / a0,
                     'mc_std': float(lm[:, m].std()), 'mc_cv': -float(lm[:, m].std()) / a0})
        if le is not None:
            rows[-1].update({'ens_std': float(le[:, m].std()), 'ens_cv': -float(le[:, m].std()) / a0})
    by_h = {}
    for x in rows:
        by_h.setdefault(x['helix'], []).append(x)
    for xs in by_h.values():
        for f in ['raw_prob', 'vienna', 'svd_std', 'svd_cv', 'mc_std', 'mc_cv'] + (['ens_std', 'ens_cv'] if le is not None else []):
            mval = float(np.mean([x[f] for x in xs]))
            for x in xs:
                x[f + '_helix'] = mval
        for x in xs:
            x['helix_len'] = float(np.log(len(xs)))
    return rows


def crossfit(rows, feats):
    y = np.array([x['y'] for x in rows])
    seqs = np.array([x['rec'] for x in rows])
    fold = np.array([random.Random(int(s)).random() < 0.5 for s in seqs])
    X = np.array([[x[f] for f in feats] for x in rows])
    pred = np.zeros(len(y))
    for held in (True, False):
        g, _ = fit_logreg(X[fold != held], y[fold != held])
        pred[fold == held] = g(X[fold == held])
    return auroc(y, pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_samples', type=int, default=20)
    ap.add_argument('--max_seqs', type=int, default=0, help='smoke test only')
    ap.add_argument('--datasets', nargs='+', default=DATASETS, help='VL0 must be included (weights are fitted on it)')
    ap.add_argument('--out_prefix', default='pred_scored2')
    ap.add_argument('--val', default='VL0', help='validation set the weights are fitted on')
    ap.add_argument('--model', default=str(E.ROOT / 'models' / 'ufold_real_TR0_seed0' / 'best.pt'))
    ap.add_argument('--ens_models', nargs='*', default=None, help='deep-ensemble member checkpoints (adds ensemble features)')
    a = ap.parse_args()
    assert a.val in a.datasets
    torch.manual_seed(0)
    net = E.FCNNet(img_ch=17).to(E.DEV)
    net.load_state_dict(torch.load(a.model, map_location=E.DEV))
    net.train()                                           # UFold's test protocol
    svd, mcd = E.FastSVD(net, 0.2), E.PostHocDropout(net)
    ens = None
    if a.ens_models:
        ens = []
        for pth in a.ens_models:
            m = E.FCNNet(img_ch=17).to(E.DEV)
            m.load_state_dict(torch.load(pth, map_location=E.DEV))
            m.train()                                     # same UFold test protocol as the base model
            ens.append(m)
    files, rows = {}, {}
    for ds in a.datasets:
        d = json.load(open(E.ROOT / 'results' / 'hfold' / f'pred_scored_{ds}.json'))
        if a.max_seqs:
            d['records'] = d['records'][:a.max_seqs]
        files[ds], rows[ds] = d, features(net, svd, mcd, d, a.n_samples, ens)
        print(ds, len(rows[ds]), 'pairs', flush=True)
    v = rows[a.val]
    cf = {name: crossfit(v, BASE + f) for name, f in {**SVD_SETS, **MC_SETS, **(ENS_SETS if ens else {})}.items()}
    cf['base (raw prob + ViennaRNA, helix)'] = crossfit(v, BASE)
    ours = max(SVD_SETS, key=lambda n: cf[n])
    mc_best = max(MC_SETS, key=lambda n: cf[n])
    final = {'rawprob_vienna_helix_lr': BASE, 'rawprob_vienna_svd_helix_lr': BASE + SVD_SETS[ours],
             'rawprob_vienna_mc_helix_lr': BASE + MC_SETS[mc_best],
             'rawprob_svd_lr': ['raw_prob'] + SVD_SETS[ours], 'rawprob_mc_lr': ['raw_prob'] + MC_SETS[mc_best]}
    ens_best = None
    if ens:
        ens_best = max(ENS_SETS, key=lambda n: cf[n])
        final.update({'rawprob_vienna_ens_helix_lr': BASE + ENS_SETS[ens_best], 'rawprob_ens_lr': ['raw_prob'] + ENS_SETS[ens_best]})
    scorer = {}
    yv = np.array([x['y'] for x in v])
    for c, feats in final.items():
        g, w = fit_logreg(np.array([[x[f] for f in feats] for x in v]), yv)
        scorer[c] = (g, feats, dict(zip(feats + ['bias'], w)))
    report = {'vl0_crossfit_pooled_auroc': cf, 'ours_svd_set (chosen on VL0)': ours, 'mc_set (chosen on VL0)': mc_best,
              'ens_set (chosen on VL0)': ens_best, 'ens_models': a.ens_models,
              'weights_fitted_on_VL0': {c: s[2] for c, s in scorer.items()}, 'auroc_by_dataset': {}}
    newcols = ['raw_prob'] + list(final)
    for ds in a.datasets:
        R = rows[ds]
        sc = {c: g(np.array([[x[f] for f in feats] for x in R])) for c, (g, feats, _) in scorer.items()}
        y = np.array([x['y'] for x in R])
        report['auroc_by_dataset'][ds] = {c: auroc(y, s) for c, s in sc.items()}
        report['auroc_by_dataset'][ds]['raw_prob'] = auroc(y, np.array([x['raw_prob'] for x in R]))
        d = files[ds]
        for n, x in enumerate(R):
            d['records'][x['rec']]['pred'][x['pi']] += [x['raw_prob']] + [float(sc[c][n]) for c in final]
        d['columns'] = d['columns'] + newcols
        for r in d['records']:
            assert not r['pred'] or len(r['pred'][0]) == len(d['columns'])
        json.dump(d, open(E.ROOT / 'results' / 'hfold' / f"{'_smoke_' if a.max_seqs else ''}{a.out_prefix}_{ds}.json", 'w'))
    json.dump(report, open(E.ROOT / 'results' / 'analysis' / f"{'_smoke_' if a.max_seqs else ''}score_pairs_{a.out_prefix}.json", 'w'), indent=2)
    print(json.dumps(report, indent=1), flush=True)


if __name__ == '__main__':
    main()
