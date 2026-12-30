"""Nested leave-family-out tuning on ArchiveII (reads lofo_grid_<F>.json). CPU only, seconds.

For each held-out family F, every choice is made from the OTHER families' held-out results only
(each of those came from a UFold model trained without that family). No label of F is used.
    fixed config      the configuration with the best family-averaged F1 on the other 8 families
    MEA baseline      ViennaRNA MEA with gamma chosen the same way
    best blend/mode   best blend config per weighting mode (const, raw, svd, mc), chosen the same way
    selector          per candidate, a ridge model trained on the other families' sequences predicts
                      F1 from sequence features; the candidate with the highest prediction is used
                      (with and without the SVD/MC uncertainty features)
Output: results/analysis/lofo_nested.json and a printed table.
"""

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / 'results' / 'analysis'
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gate_analysis import boot                                # noqa: E402

FAMS = ['telomerase', '23s', 'grp1', '16s', 'RNaseP', 'tmRNA', 'tRNA', 'srp', '5s']
BASE_F = ['loglen', 'pairs_per_nt', 'raw_prob', 'mfe_freq', 'ens_div']
UNC_F = ['svd', 'mc']


def wridge(X, y, wt, l2=3.0):
    """Weighted ridge regression: minimise sum_n wt_n (y_n - z_n b)^2 + l2 |b|^2 (intercept not penalised)."""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[(X - mu) / sd, np.ones(len(X))]
    R = l2 * np.eye(Z.shape[1])
    R[-1, -1] = 0.0
    b = np.linalg.solve(Z.T @ (wt[:, None] * Z) + R, Z.T @ (wt * y))
    return lambda B: np.c_[(B - mu) / sd, np.ones(len(B))] @ b


def main():
    G = {F: json.load(open(A / f'lofo_grid_{F}.json')) for F in FAMS}
    cfgs = list(G[FAMS[0]]['configs'])
    mean = {F: {c: float(np.mean(G[F]['configs'][c])) for c in cfgs} for F in FAMS}
    agree_f = [k for k in G[FAMS[0]]['features'][0] if k.startswith('agree_')]
    res, per = {}, {}
    for F in FAMS:
        others = [H for H in FAMS if H != F]
        obj = lambda c: np.mean([mean[H][c] for H in others])
        pick = lambda pref: max([c for c in cfgs if c.startswith(pref)], key=obj)
        ch = {'ViennaRNA MEA (nested gamma)': pick('vienna_mea'), 'best fixed config (any)': max(cfgs, key=obj)}
        for mode in ['const', 'raw', 'svd', 'mc']:
            ch[f'blend {mode} (nested)'] = pick(f'blend_{mode}_')
        y = {k: np.array(G[F]['configs'][c]) for k, c in ch.items()}
        for k in ['ufold', 'vienna_mfe', 'cparty_noinput', 'softcore_rawprob']:
            y[k] = np.array(G[F]['configs'][k])
        cands = ['ufold', 'vienna_mfe', ch['ViennaRNA MEA (nested gamma)'], 'cparty_noinput', 'softcore_rawprob',
                 ch['blend const (nested)'], ch['blend svd (nested)'], ch['blend raw (nested)']]
        for use_unc, nm in [(True, 'selector (with SVD/MC)'), (False, 'selector (no uncertainty)')]:
            fn = BASE_F + (UNC_F if use_unc else []) + agree_f
            Xtr = np.array([[s[f] for f in fn] for H in others for s in G[H]['features']])
            Xte = np.array([[s[f] for f in fn] for s in G[F]['features']])
            # each training family gets equal total weight (weighted least squares via sqrt-weight scaling)
            wts = np.concatenate([np.full(G[H]['n'], 1.0 / G[H]['n']) for H in others])
            wts = wts / wts.mean()
            preds = []
            for c in cands:
                ytr = np.concatenate([G[H]['configs'][c] for H in others])
                preds.append(wridge(Xtr, ytr, wts)(Xte))
            choice = np.argmax(np.stack(preds, 1), 1)
            y[nm] = np.array([G[F]['configs'][cands[ch_]][n] for n, ch_ in enumerate(choice)])
            res.setdefault(F, {})[f'{nm} choices'] = {cands[i]: int((choice == i).sum()) for i in range(len(cands))}
        y['perfect chooser (upper bound)'] = np.max(np.stack([np.array(G[F]['configs'][c]) for c in cands], 1), 1)
        per[F] = y
        res.setdefault(F, {})['chosen'] = ch
        res[F]['mean_f1'] = {k: float(v.mean()) for k, v in y.items()}
        ref = y['ViennaRNA MEA (nested gamma)']
        res[F]['minus MEA (nested)'] = {k: boot(v, ref) for k, v in y.items() if k != 'ViennaRNA MEA (nested gamma)'}
    names = list(per[FAMS[0]])
    fam_avg = {k: float(np.mean([per[F][k].mean() for F in FAMS])) for k in names}
    pooled = {k: float(np.mean(np.concatenate([per[F][k] for F in FAMS]))) for k in names}
    ref = np.concatenate([per[F]['ViennaRNA MEA (nested gamma)'] for F in FAMS])
    pooled_diff = {k: boot(np.concatenate([per[F][k] for F in FAMS]), ref) for k in names if k != 'ViennaRNA MEA (nested gamma)'}
    beats = {k: [F for F in FAMS if res[F]['minus MEA (nested)'][k][1][0] > 0] for k in names if k != 'ViennaRNA MEA (nested gamma)'}
    json.dump({'per_family': res, 'family_average': fam_avg, 'pooled': pooled, 'pooled_minus_MEA': pooled_diff,
               'families_where_significantly_better_than_MEA': beats}, open(A / 'lofo_nested.json', 'w'), indent=1)
    f = lambda v: f'{math.floor(v * 1000) / 1000:.3f}'
    ci = lambda d: f'{f(d[0])} [{f(d[1][0])}, {f(d[1][1])}]'
    print(f"{'method':32s} {'fam avg':>8s} {'pooled':>8s}   pooled minus MEA [95% CI]   families sig. better than MEA")
    for k in names:
        print(f"{k:32s} {f(fam_avg[k]):>8s} {f(pooled[k]):>8s}   {ci(pooled_diff[k]) if k in pooled_diff else '':28s} {beats.get(k, '')}")
    print('\nper family (mean F1):')
    print(f"{'family':11s} " + ' '.join(f'{k[:12]:>12s}' for k in names))
    for F in FAMS:
        print(f"{F:11s} " + ' '.join(f"{f(res[F]['mean_f1'][k]):>12s}" for k in names))
    print('\nchosen configs per fold:')
    for F in FAMS:
        print(' ', F, {k.split(' (')[0]: v for k, v in res[F]['chosen'].items()})


if __name__ == '__main__':
    main()
