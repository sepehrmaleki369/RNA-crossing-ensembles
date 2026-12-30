"""Offline diagnosis: which per-pair score picks CORRECT UFold pairs best? (no GPU, no folding)

Uses results/hfold/pred_{VL0,TS0,PDB_TS1,PDB_TS2}.json from predict_pairs.py. For every pair UFold
predicts, the label is "pair is in the true structure". Scores compared:
    SVD var (ours), MC var, UFold prob          from predict_pairs.py
    ViennaRNA bpp                               thermodynamic base-pair probability of that pair
    helix-mean versions                         mean score over the predicted helix (stacked
                                                pairs) the pair belongs to; helix length as a feature
    combinations                                logistic regression fitted on VL0 ONLY, applied
                                                unchanged to TS0 and PDB
Metrics: pooled AUROC, mean within-sequence AUROC, and precision / share-of-true-pairs at the
thresholds giving 20/40/60% of VL0 pairs (thresholds from VL0 only).
Output: results/analysis/selection_scores.json
"""

import json
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
HF = ROOT / 'results' / 'hfold'
OUT = ROOT / 'results' / 'analysis'


def bpp_of_pairs(args):
    seq, pairs = args
    import RNA
    fc = RNA.fold_compound(seq)
    fc.pf()
    P = fc.bpp()                                   # 1-based upper triangle
    return [float(P[i + 1][j + 1]) for i, j in pairs]


def helices(pairs):
    """Component id per pair: (i, j) and (i+1, j-1) both predicted -> same helix."""
    idx = {p: k for k, p in enumerate(pairs)}
    comp = list(range(len(pairs)))

    def find(a):
        while comp[a] != a:
            comp[a] = comp[comp[a]]
            a = comp[a]
        return a
    for (i, j), k in idx.items():
        n = idx.get((i + 1, j - 1))
        if n is not None:
            comp[find(k)] = find(n)
    return [find(k) for k in range(len(pairs))]


def auroc(y, s):
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    pos, neg = (y == 1).sum(), (y == 0).sum()
    if pos == 0 or neg == 0:
        return None
    r = rankdata(s)                                # ties get the average rank
    return float((r[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def load(ds, pool):
    recs = json.load(open(HF / f'pred_{ds}.json'))['records']
    bpps = pool.map(bpp_of_pairs, [(r['seq'], [(p[0], p[1]) for p in r['pred']]) for r in recs])
    rows = []                                      # one row per predicted pair
    for sid, (r, b) in enumerate(zip(recs, bpps)):
        t = set(map(tuple, r['true_pairs']))
        pairs = [(p[0], p[1]) for p in r['pred']]
        h = helices(pairs)
        for k, p in enumerate(r['pred']):
            rows.append({'seq': sid, 'y': int((p[0], p[1]) in t), 'helix': (sid, h[k]),
                         'svd': -math.log(p[3] + 1e-12), 'mcd': -math.log(p[4] + 1e-12),
                         'prob': p[2], 'vienna': b[k]})
    by_h = {}
    for x in rows:
        by_h.setdefault(x['helix'], []).append(x)
    for xs in by_h.values():
        for f in ['svd', 'mcd', 'prob', 'vienna']:
            m = float(np.mean([x[f] for x in xs]))
            for x in xs:
                x[f + '_helix'] = m
        for x in xs:
            x['helix_len'] = math.log(len(xs))
    return rows, sum(len(r['true_pairs']) for r in recs), recs


def fit_logreg(X, y, l2=1e-3, steps=3000, lr=0.5):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[(X - mu) / sd, np.ones(len(X))]
    w = np.zeros(Z.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-Z @ w))
        w -= lr * (Z.T @ (p - y) / len(y) + l2 * np.r_[w[:-1], 0])
    return lambda A: np.c_[(A - mu) / sd, np.ones(len(A))] @ w, w.tolist()


SINGLE = ['svd', 'mcd', 'prob', 'vienna', 'svd_helix', 'mcd_helix', 'vienna_helix']
COMBOS = {'SVD + ViennaRNA': ['svd', 'vienna'],
          'SVD + ViennaRNA, helix': ['svd', 'vienna', 'svd_helix', 'vienna_helix', 'helix_len'],
          'MC + ViennaRNA, helix': ['mcd', 'vienna', 'mcd_helix', 'vienna_helix', 'helix_len'],
          'ViennaRNA, helix only': ['vienna', 'vienna_helix', 'helix_len'],
          'all features': ['svd', 'mcd', 'prob', 'vienna', 'svd_helix', 'mcd_helix', 'vienna_helix', 'helix_len']}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(8) as pool:
        data = {ds: load(ds, pool) for ds in ['VL0', 'TS0', 'PDB_TS1', 'PDB_TS2']}
    data['PDB_TS1+TS2'] = (data['PDB_TS1'][0] + [dict(x, seq=x['seq'] + 10 ** 6) for x in data['PDB_TS2'][0]],
                           data['PDB_TS1'][1] + data['PDB_TS2'][1], None)
    vrows = data['VL0'][0]
    yv = np.array([x['y'] for x in vrows])
    scorers = {f: (lambda rows, f=f: np.array([x[f] for x in rows])) for f in SINGLE}
    weights = {}
    for name, feats in COMBOS.items():
        g, w = fit_logreg(np.array([[x[f] for f in feats] for x in vrows]), yv)
        weights[name] = dict(zip(feats + ['bias'], w))
        scorers[name] = lambda rows, g=g, feats=feats: g(np.array([[x[f] for f in feats] for x in rows]))
    thr = {n: {c: float(np.quantile(s(vrows), 1 - c)) for c in (0.2, 0.4, 0.6)} for n, s in scorers.items()}
    res = {'weights_fitted_on_VL0': weights, 'datasets': {}}
    for ds in ['VL0', 'TS0', 'PDB_TS1+TS2']:
        rows, ntrue, _ = data[ds]
        y = np.array([x['y'] for x in rows])
        sid = np.array([x['seq'] for x in rows])
        out = {'n_pairs': len(rows), 'ufold_precision': float(y.mean()), 'n_true_pairs': ntrue}
        for n, s in scorers.items():
            sc = s(rows)
            within = [a for a in (auroc(y[sid == k], sc[sid == k]) for k in np.unique(sid)) if a is not None]
            sel = {}
            for c, t in thr[n].items():
                keep = sc >= t
                sel[f'VL0 top {int(c * 100)}%'] = {'precision': float(y[keep].mean()) if keep.any() else None,
                                                   'share_of_true_pairs': float(y[keep].sum() / ntrue)}
            out[n] = {'auroc_pooled': auroc(y, sc), 'auroc_within_seq_mean': float(np.mean(within)),
                      'selection': sel}
        res['datasets'][ds] = out
        print(ds, 'done', flush=True)
    json.dump(res, open(OUT / 'selection_scores.json', 'w'), indent=2)

    # per-pair scores for the folding experiment (higher = more confident), same pair order as pred_*.json
    extra = {'svd_helix': 'svd_helix', 'mcd_helix': 'mcd_helix', 'vienna': 'vienna',
             'vienna_helix_lr': 'ViennaRNA, helix only', 'svd_vienna_helix_lr': 'SVD + ViennaRNA, helix',
             'mcd_vienna_helix_lr': 'MC + ViennaRNA, helix'}
    for ds in ['VL0', 'TS0', 'PDB_TS1', 'PDB_TS2']:
        rows, _, recs = data[ds]
        cols = {c: scorers[n](rows) for c, n in extra.items()}
        k = 0
        for r in recs:
            for p in r['pred']:
                p[5:] = [float(cols[c][k]) for c in extra]
                k += 1
        d = json.load(open(HF / f'pred_{ds}.json'))
        d['records'] = recs
        d['columns'] = ['i', 'j', 'p', 'var_svd', 'var_mcd'] + list(extra)
        json.dump(d, open(HF / f'pred_scored_{ds}.json', 'w'))

    f = lambda v: '   –  ' if v is None else f'{math.floor(v * 1000) / 1000:.3f}'
    for ds, o in res['datasets'].items():
        print(f"\n== {ds}: {o['n_pairs']} UFold pairs, precision {f(o['ufold_precision'])}")
        print('score                       pooled  within | prec@20  prec@40  prec@60 | share@20 share@40 share@60')
        for n in scorers:
            r, s = o[n], o[n]['selection']
            print(f"{n:27s} {f(r['auroc_pooled'])}  {f(r['auroc_within_seq_mean'])} | " +
                  '  '.join(f(s[k]['precision']) for k in s) + ' | ' +
                  '  '.join(f(s[k]['share_of_true_pairs']) for k in s))


if __name__ == '__main__':
    main()
