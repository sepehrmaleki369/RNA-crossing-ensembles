"""Nested leave-family-out selection with structure-level (per-candidate) uncertainty. CPU only, seconds.

Reads lofo_cand_<F>.json (per-candidate F1 + features) and lofo_grid_<F>.json (sequence features).
For held-out family F every choice uses only the other 8 families. Methods:
    max-EF1 under Q        no training: pick the candidate with the highest expected F1 under Q
                           (Q = ViennaRNA bpp, UFold raw prob, SVD- or MC-calibrated UFold prob)
    max-EF1 under mix      Q = w Q_u + (1 - w) P_Vienna, w chosen on the other families
    selector               per-candidate weighted ridge on sequence + own-candidate features
    pooled selector        one ridge shared by all candidates (candidate one-hot + own features)
Each selector with and without the uncertainty (SVD/MC) features.
Output: results/analysis/lofo_cand_nested.json and a printed table.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / 'results' / 'analysis'
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gate_analysis import boot                                # noqa: E402
from lofo_nested import wridge                                # noqa: E402

FAMS = ['telomerase', '23s', 'grp1', '16s', 'RNaseP', 'tmRNA', 'tRNA', 'srp', '5s']
REF = 'vienna_mea_g0.5'
SEQ_F = ['loglen', 'pairs_per_nt', 'raw_prob', 'mfe_freq', 'ens_div']
SEQ_U = ['svd', 'mc']
CAND_F = ['pairs_per_nt', 'dG_per_nt', 'logprob_per_nt', 'agree_mean', 'ef1_vienna', 'eprec_vienna', 'ef1_raw', 'eprec_raw']
SRC = sys.argv[1] if len(sys.argv) > 1 else 'lofo_cand'      # or lofo_support (adds structure-sample support)
SUP = SRC.startswith('lofo_support')
UNC = {'svd': ['ef1_svd', 'eprec_svd'] + (['sup_svd_ufold', 'sup_svd_blend'] if SUP else []),
       'mc': ['ef1_mc', 'eprec_mc'] + (['sup_mc_ufold', 'sup_mc_blend'] if SUP else [])}
SETS = {'no uncertainty': [], 'SVD': ['svd'], 'MC': ['mc'], 'SVD+MC': ['svd', 'mc']}
WGRID = [round(0.1 * i, 1) for i in range(11)]


def load():
    D = {}
    for F in FAMS:
        c = json.load(open(A / f'{SRC}_{F}.json'))['cands']
        g = json.load(open(A / f'lofo_grid_{F}.json'))['features']
        assert len(c) == len(g)
        names = list(c[0])
        D[F] = {'names': names, 'n': len(c),
                'f1': np.array([[s[k]['f1'] for k in names] for s in c]),
                'cand': lambda keys, c=c, names=names: np.array([[[s[k][f] for f in keys] for k in names] for s in c]),
                'seq': lambda keys, g=g: np.array([[s[f] for f in keys] for s in g]),
                'L': np.exp(np.array([s['loglen'] for s in g]))}
    return D


def ef1_mix(D, F, u, w):
    """Expected F1 of every candidate under Q = w Q_u + (1 - w) P_Vienna, shape (n_seq, n_cand)."""
    X = D[F]['cand'](['pairs_per_nt', f'num_{u}', f'tot_{u}', 'num_vienna', 'tot_vienna'])
    npairs = X[..., 0] * D[F]['L'][:, None]
    num = w * X[..., 1] + (1 - w) * X[..., 3]
    tot = w * X[..., 2] + (1 - w) * X[..., 4]
    return np.where(npairs + tot > 0, 2 * num / np.maximum(npairs + tot, 1e-12), 0.0)


def pick(D, F, score):
    return D[F]['f1'][np.arange(D[F]['n']), score.argmax(1)]


def main():
    D = load()
    names = D[FAMS[0]]['names']
    ri = names.index(REF)
    per, res = {}, {}
    for F in FAMS:
        others = [H for H in FAMS if H != F]
        y = {'ViennaRNA MEA': D[F]['f1'][:, ri]}
        for k in ['ufold', 'vienna_mfe', 'cparty_noinput'] + (['svd_centroid', 'mc_centroid', 'svd_medoid', 'mc_medoid'] if SUP else []):
            y[k] = D[F]['f1'][:, names.index(k)]
        if SUP:
            for q in ['svd_ufold', 'svd_blend', 'mc_ufold', 'mc_blend']:
                y[f'max support {q}'] = pick(D, F, D[F]['cand']([f'sup_{q}'])[..., 0])
        for q in ['vienna', 'raw', 'svd', 'mc']:
            y[f'max-EF1 under {q}'] = pick(D, F, D[F]['cand']([f'ef1_{q}'])[..., 0])
        chosen = {}
        for u in ['raw', 'svd', 'mc']:
            w = max(WGRID, key=lambda w: np.mean([pick(D, H, ef1_mix(D, H, u, w)).mean() for H in others]))
            chosen[f'mix {u}'] = w
            y[f'max-EF1 under mix({u}, Vienna)'] = pick(D, F, ef1_mix(D, F, u, w))
        for tag, us in SETS.items():
            sf = SEQ_F + us
            cf = CAND_F + [f for u in us for f in UNC[u]]
            wts = np.concatenate([np.full(D[H]['n'], 1.0 / D[H]['n']) for H in others])
            wts = wts / wts.mean()
            Str = np.concatenate([D[H]['seq'](sf) for H in others])
            Ctr = np.concatenate([D[H]['cand'](cf) for H in others])          # (N, K, f)
            Ytr = np.concatenate([D[H]['f1'] for H in others])                 # (N, K)
            Ste, Cte = D[F]['seq'](sf), D[F]['cand'](cf)
            K = len(names)
            pred = np.stack([wridge(np.c_[Str, Ctr[:, k]], Ytr[:, k], wts)(np.c_[Ste, Cte[:, k]]) for k in range(K)], 1)
            y[f'selector ({tag})'] = pick(D, F, pred)
            res.setdefault(F, {})[f'selector ({tag}) choices'] = {names[k]: int((pred.argmax(1) == k).sum()) for k in range(K)}
            oh = np.eye(K)
            Xtr = np.concatenate([np.c_[Ctr[:, k], np.repeat(oh[k:k + 1], len(Ctr), 0), Str] for k in range(K)])
            m = wridge(Xtr, Ytr.T.reshape(-1), np.tile(wts, K))
            pp = np.stack([m(np.c_[Cte[:, k], np.repeat(oh[k:k + 1], len(Cte), 0), Ste]) for k in range(K)], 1)
            y[f'pooled selector ({tag})'] = pick(D, F, pp)
        y['perfect chooser (upper bound)'] = D[F]['f1'].max(1)
        per[F] = y
        res.setdefault(F, {})['chosen'] = chosen
        res[F]['mean_f1'] = {k: float(v.mean()) for k, v in y.items()}
        res[F]['minus MEA'] = {k: boot(v, y['ViennaRNA MEA']) for k, v in y.items() if k != 'ViennaRNA MEA'}
    keys = list(per[FAMS[0]])
    fam_avg = {k: float(np.mean([per[F][k].mean() for F in FAMS])) for k in keys}
    pooled = {k: float(np.mean(np.concatenate([per[F][k] for F in FAMS]))) for k in keys}
    ref = np.concatenate([per[F]['ViennaRNA MEA'] for F in FAMS])
    pdiff = {k: boot(np.concatenate([per[F][k] for F in FAMS]), ref) for k in keys if k != 'ViennaRNA MEA'}
    sig_b = {k: [F for F in FAMS if res[F]['minus MEA'][k][1][0] > 0] for k in pdiff}
    sig_w = {k: [F for F in FAMS if res[F]['minus MEA'][k][1][1] < 0] for k in pdiff}
    json.dump({'per_family': res, 'family_average': fam_avg, 'pooled': pooled, 'pooled_minus_MEA': pdiff,
               'sig_better': sig_b, 'sig_worse': sig_w}, open(A / f'{SRC}_nested.json', 'w'), indent=1)
    np.savez(A / f'{SRC}_nested_perseq.npz', **{f'{F}|{k}': per[F][k] for F in FAMS for k in keys})
    pairs = [(f'{s_} ({a_})', f'{s_} ({b_})') for s_ in ['selector', 'pooled selector']
             for a_, b_ in [('SVD', 'no uncertainty'), ('MC', 'no uncertainty'), ('SVD', 'MC'), ('SVD+MC', 'no uncertainty')]]
    pairs += [('max support svd_blend', 'max support mc_blend'), ('max support svd_ufold', 'max support mc_ufold'),
              ('svd_medoid', 'mc_medoid'), ('svd_centroid', 'mc_centroid')] if SUP else []
    pairs += [('max-EF1 under mix(svd, Vienna)', 'max-EF1 under mix(raw, Vienna)'),
             ('max-EF1 under mix(mc, Vienna)', 'max-EF1 under mix(raw, Vienna)'),
             ('max-EF1 under mix(svd, Vienna)', 'max-EF1 under mix(mc, Vienna)')]
    head = {}
    for a, b in pairs:
        d = boot(np.concatenate([per[F][a] for F in FAMS]), np.concatenate([per[F][b] for F in FAMS]))
        fam = [float(per[F][a].mean() - per[F][b].mean()) for F in FAMS]
        head[f'{a} minus {b}'] = {'pooled': d, 'family_avg_diff': float(np.mean(fam)), 'families_up': int(sum(x > 0 for x in fam))}
    json.dump(head, open(A / f'{SRC}_nested_heads.json', 'w'), indent=1)
    f = lambda v: f'{math.floor(v * 1000) / 1000:.3f}'
    print('paired comparisons:')
    for k, v in head.items():
        print(f"  {k:70s} pooled {f(v['pooled'][0])} [{f(v['pooled'][1][0])}, {f(v['pooled'][1][1])}]  fam-avg {f(v['family_avg_diff'])}  up in {v['families_up']}/9")
    print(f"{'method':40s} {'famavg':>7s} {'pooled':>7s}  pooled-MEA [95% CI]      better / worse than MEA")
    for k in keys:
        d = pdiff.get(k)
        s = f'{f(d[0])} [{f(d[1][0])}, {f(d[1][1])}]' if d else ''
        print(f"{k:40s} {f(fam_avg[k]):>7s} {f(pooled[k]):>7s}  {s:24s} {sig_b.get(k, '')} / {sig_w.get(k, '')}")
    print('\nper family:')
    sel = [k for k in keys if k.startswith(('max-EF1 under mix', 'selector', 'pooled')) or k == 'ViennaRNA MEA']
    print(f"{'family':11s} " + ' '.join(f'{k[:14]:>14s}' for k in sel))
    for F in FAMS:
        print(f"{F:11s} " + ' '.join(f"{f(res[F]['mean_f1'][k]):>14s}" for k in sel))
    print('\nmix weights:', {F: res[F]['chosen'] for F in FAMS})


if __name__ == '__main__':
    main()
