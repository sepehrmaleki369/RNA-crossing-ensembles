"""Does SVD add information BEYOND UFold's raw probability (and ViennaRNA)? VL0 ONLY.

Per pair predicted by seed-0 UFold (same pairs as predict_pairs.py):
    raw_prob      sigmoid of the unperturbed network output (before post-processing)
    svd_logit_std std of the logit over N SVD-perturbed passes (all layers, k 10%, sigma 0.2)
    svd_flip      fraction of SVD passes whose raw output is below 0.5
    mc_logit_std  std of the logit over N post-hoc MC-dropout passes (p = 0.1)
    vienna        ViennaRNA base-pair probability (from pred_scored_VL0.json)
    *_helix       helix-averaged versions
Logistic-regression feature sets are fitted on one half of VL0 sequences and evaluated on the
other half, and vice versa (2-fold, split by sequence); reported AUROC is over both held-out halves.
Output: results/analysis/svd_complement_VL0.json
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

SETS = {
    'raw prob': ['raw_prob'],
    'raw prob + SVD': ['raw_prob', 'svd_logit_std', 'svd_flip'],
    'raw prob + MC': ['raw_prob', 'mc_logit_std'],
    'raw prob + ViennaRNA': ['raw_prob', 'vienna'],
    'raw prob + ViennaRNA + SVD': ['raw_prob', 'vienna', 'svd_logit_std', 'svd_flip'],
    'raw prob + ViennaRNA + MC': ['raw_prob', 'vienna', 'mc_logit_std'],
    'helix: raw prob + ViennaRNA': ['raw_prob', 'vienna', 'raw_prob_helix', 'vienna_helix', 'helix_len'],
    'helix: raw prob + ViennaRNA + SVD': ['raw_prob', 'vienna', 'raw_prob_helix', 'vienna_helix', 'helix_len',
                                          'svd_logit_std', 'svd_flip', 'svd_logit_std_helix'],
    'helix: raw prob + ViennaRNA + MC': ['raw_prob', 'vienna', 'raw_prob_helix', 'vienna_helix', 'helix_len',
                                         'mc_logit_std', 'mc_logit_std_helix'],
}


@torch.no_grad()
def logits_svd(svd, x, n):
    out = []
    for _ in range(n):
        svd.restore()
        for p, U, Vt in svd.t:
            z = torch.randn(U.shape[1], device=U.device) * svd.sigma
            p.data.view(p.shape[0], -1).add_((U * z) @ Vt)
        out.append(svd.net(x))
    svd.restore()
    return torch.stack(out)


@torch.no_grad()
def logits_mc(mcd, net, x, n):
    mcd.on = True
    out = torch.stack([net(x) for _ in range(n)])
    mcd.on = False
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_seqs', type=int, default=0, help='0 = all VL0 sequences')
    ap.add_argument('--n_samples', type=int, default=20)
    a = ap.parse_args()
    torch.manual_seed(0)
    d = json.load(open(E.ROOT / 'results' / 'hfold' / 'pred_scored_VL0.json'))
    vcol = d['columns'].index('vienna')
    recs = [r for r in d['records'] if r['pred']]
    if a.n_seqs:
        recs = random.Random(0).sample(recs, min(a.n_seqs, len(recs)))
    net = E.FCNNet(img_ch=17).to(E.DEV)
    net.load_state_dict(torch.load(E.ROOT / 'models' / 'ufold_real_TR0_seed0' / 'best.pt', map_location=E.DEV))
    net.train()                                           # UFold's test protocol
    svd, mcd = E.FastSVD(net, 0.2), E.PostHocDropout(net)
    rows = []
    for k, r in enumerate(recs):
        x, oh, L = P.features(r['seq'])
        ii = torch.tensor([p[0] for p in r['pred']], device=E.DEV)
        jj = torch.tensor([p[1] for p in r['pred']], device=E.DEV)
        with torch.no_grad():
            l0 = net(x)[0, ii, jj]
        ls = logits_svd(svd, x, a.n_samples)[:, 0, ii, jj]
        lm = logits_mc(mcd, net, x, a.n_samples)[:, 0, ii, jj]
        ok = torch.isfinite(lm).all(1)                   # drop MC passes that returned NaN
        lm = lm[ok] if ok.sum() >= 2 else lm
        t = set(map(tuple, r['true_pairs']))
        pairs = [(p[0], p[1]) for p in r['pred']]
        hel = helices(pairs)
        for n, p in enumerate(r['pred']):
            rows.append({'seq': k, 'helix': (k, hel[n]), 'y': int(pairs[n] in t),
                         'raw_prob': float(torch.sigmoid(l0[n])), 'vienna': p[vcol],
                         'svd_logit_std': -float(ls[:, n].std()), 'svd_flip': -float((ls[:, n] < 0).float().mean()),
                         'mc_logit_std': -float(lm[:, n].std())})
        if (k + 1) % 200 == 0:
            print(f'{k + 1}/{len(recs)}', flush=True)
    by_h = {}
    for x in rows:
        by_h.setdefault(x['helix'], []).append(x)
    for xs in by_h.values():
        for f in ['raw_prob', 'vienna', 'svd_logit_std', 'mc_logit_std']:
            m = float(np.mean([x[f] for x in xs]))
            for x in xs:
                x[f + '_helix'] = m
        for x in xs:
            x['helix_len'] = float(np.log(len(xs)))
    y = np.array([x['y'] for x in rows])
    seqs = np.array([x['seq'] for x in rows])
    fold = np.array([random.Random(s).random() < 0.5 for s in range(len(recs))])[seqs]
    out = {'n_seqs': len(recs), 'n_pairs': len(rows), 'single': {}, 'crossfit_sets': {}}
    for f in ['raw_prob', 'vienna', 'svd_logit_std', 'svd_flip', 'mc_logit_std', 'raw_prob_helix', 'svd_logit_std_helix']:
        out['single'][f] = auroc(y, np.array([x[f] for x in rows]))
    for name, feats in SETS.items():
        X = np.array([[x[f] for f in feats] for x in rows])
        pred = np.zeros(len(y))
        for held in (True, False):
            g, _ = fit_logreg(X[fold != held], y[fold != held])
            pred[fold == held] = g(X[fold == held])
        within = [v for v in (auroc(y[seqs == s], pred[seqs == s]) for s in range(len(recs))) if v is not None]
        out['crossfit_sets'][name] = {'pooled': auroc(y, pred), 'within_seq': float(np.mean(within))}
    out['corr_spearman'] = {}
    from scipy.stats import spearmanr
    for f in ['svd_logit_std', 'svd_flip', 'mc_logit_std', 'vienna']:
        out['corr_spearman'][f'raw_prob vs {f}'] = float(spearmanr([x['raw_prob'] for x in rows], [x[f] for x in rows])[0])
    json.dump(out, open(E.ROOT / 'results' / 'analysis' / 'svd_complement_VL0.json', 'w'), indent=2)
    print(json.dumps(out, indent=1), flush=True)


if __name__ == '__main__':
    main()
