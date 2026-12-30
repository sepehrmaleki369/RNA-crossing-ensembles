"""Is the selector's gain information, or just extra features and a fitted model?  (CPU, ~a minute)

The uncertainty block is wide (about 30 columns). A ridge given 30 more columns can gain for reasons that
have nothing to do with uncertainty, and a reviewer will say so. Controls here, all with the SAME selector
and the SAME feature count as "all uncertainty":

  random features        the uncertainty block replaced by N(0,1) noise of matched width. Tests feature
                         COUNT alone. Any gain here is the model, not the signal.
  shuffled uncertainty   the real uncertainty block, rows permuted independently in the fitting and test
                         sets. Keeps every marginal distribution and destroys only the per-RNA link.
                         This is the strict control: it isolates per-sequence information.
  consensus, no learning parameter-free rule, nothing fitted: pick the candidate that agrees most with the
                         other candidates (highest agree_mean). A reviewer asks for this; it is the
                         cheapest thing that could possibly work.
  gradient boosting      same features, HistGradientBoostingRegressor instead of the weighted ridge.
                         Tests whether the linear model is leaving anything on the table.

Both control variants are run over several seeds and reported as mean [min, max] across seeds.

Usage:  python code/rna_selector_controls.py [--bp] [--with_contrafold] [--seeds N]
Output: results/analysis/rna_selector_controls[_bp][_cf].json and a printed table.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lofo_unc_ablation as L                                  # noqa: E402
from gate_analysis import boot                                 # noqa: E402
from lofo_nested import wridge                                 # noqa: E402

A = Path(__file__).resolve().parents[1] / 'results' / 'analysis'
SEEDS = int(next((a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--seeds=')), 5))


def groups_present(D, key):
    return {g: v for g, v in L.GROUPS.items()
            if all(f in D[key][0]['seq'] for f in v[0])
            and all(f in D[key][0]['cands']['ufold'] for f in v[1])}


def all_unc(groups):
    """The 'all uncertainty' feature set, and how many of its columns are uncertainty (vs basic)."""
    sf = L.BASE[1] + sum((v[0] for v in groups.values()), [])
    cf = L.BASE[2] + sum((v[1] for v in groups.values()), [])
    n_unc_s = len(sf) - len(L.BASE[1])
    n_unc_c = len(cf) - len(L.BASE[2])
    return sf, cf, n_unc_s, n_unc_c


def fit_predict(Str, Ctr, Ytr, w, Ste, Cte, model):
    """One regression per candidate predicting its F1; returns the per-RNA argmax."""
    cols = []
    for k in range(Ytr.shape[1]):
        Xtr, Xte = np.c_[Str, Ctr[:, k]], np.c_[Ste, Cte[:, k]]
        if model == 'ridge':
            cols.append(wridge(Xtr, Ytr[:, k], w)(Xte))
        else:
            from sklearn.ensemble import HistGradientBoostingRegressor
            g = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, max_depth=3,
                                              l2_regularization=1.0, random_state=0)
            g.fit(Xtr, Ytr[:, k], sample_weight=w)
            cols.append(g.predict(Xte))
    return np.stack(cols, 1).argmax(1)


def scramble(Str, Ctr, Ste, Cte, n_s, n_c, mode, rng):
    """Replace or permute only the uncertainty columns; the basic columns are untouched."""
    Str, Ctr, Ste, Cte = Str.copy(), Ctr.copy(), Ste.copy(), Cte.copy()
    bs, bc = Str.shape[1] - n_s, Ctr.shape[2] - n_c
    if mode == 'random':
        if n_s:
            Str[:, bs:] = rng.standard_normal((len(Str), n_s))
            Ste[:, bs:] = rng.standard_normal((len(Ste), n_s))
        if n_c:
            Ctr[:, :, bc:] = rng.standard_normal(Ctr[:, :, bc:].shape)
            Cte[:, :, bc:] = rng.standard_normal(Cte[:, :, bc:].shape)
    else:                                                      # permute rows, keeping each column's values
        if n_s:
            Str[:, bs:] = Str[rng.permutation(len(Str))][:, bs:]
            Ste[:, bs:] = Ste[rng.permutation(len(Ste))][:, bs:]
        if n_c:
            Ctr[:, :, bc:] = Ctr[rng.permutation(len(Ctr))][:, :, bc:]
            Cte[:, :, bc:] = Cte[rng.permutation(len(Cte))][:, :, bc:]
    return Str, Ctr, Ste, Cte


def consensus_pick(D, key):
    """No learning at all: the candidate agreeing most with the rest of the pool."""
    recs = D[key]
    Ag = np.array([[r['cands'][c].get('agree_mean', np.nan) for c in L.CANDS] for r in recs])
    Y = np.array([[r['cands'][c]['f1'] for c in L.CANDS] for r in recs])
    if np.isnan(Ag).any():
        return None
    return Y[np.arange(len(Y)), Ag.argmax(1)]


def spread(vals):
    return {'mean': float(np.mean(vals)), 'min': float(np.min(vals)), 'max': float(np.max(vals)),
            'per_seed': [float(v) for v in vals]}


def run_aii():
    groups = groups_present(L.fold_data(L.FAMS[0]), L.FAMS[0])
    sf, cf, n_s, n_c = all_unc(groups)
    per = {F: {} for F in L.FAMS}
    for F in L.FAMS:
        D = L.fold_data(F)
        others = [H for H in L.FAMS if H != F]
        tr = [L.mats(D, H, sf, cf) for H in others]
        Str = np.concatenate([t[0] for t in tr])
        Ctr = np.concatenate([t[1] for t in tr])
        Ytr = np.concatenate([t[2] for t in tr])
        w = np.concatenate([np.full(len(t[2]), 1.0 / len(t[2])) for t in tr])
        w = w / w.mean()
        Ste, Cte, Yte = L.mats(D, F, sf, cf)
        idx = np.arange(len(Yte))
        per[F]['all uncertainty (ridge)'] = Yte[idx, fit_predict(Str, Ctr, Ytr, w, Ste, Cte, 'ridge')]
        per[F]['all uncertainty (gradient boosting)'] = Yte[idx, fit_predict(Str, Ctr, Ytr, w, Ste, Cte, 'gb')]
        for mode, label in [('random', 'random features'), ('shuffle', 'shuffled uncertainty')]:
            for s in range(SEEDS):
                a, b, c, d = scramble(Str, Ctr, Ste, Cte, n_s, n_c, mode, np.random.default_rng(s))
                per[F][f'{label} [seed {s}]'] = Yte[idx, fit_predict(a, b, Ytr, w, c, d, 'ridge')]
        cp = consensus_pick(D, F)
        if cp is not None:
            per[F]['consensus, no learning'] = cp
    pool = lambda k: np.concatenate([per[F][k] for F in L.FAMS])
    ref = 'all uncertainty (ridge)'
    out = {'scenario': ('ArchiveII leave-one-family-out (3865 RNAs, 9 families)'
                        + (', LEAK-FREE features' if L.LEAKFREE else '')), 'reference': ref,
           'n_uncertainty_columns': {'per_sequence': n_s, 'per_candidate': n_c}, 'results': {}}
    for k in ['all uncertainty (ridge)', 'all uncertainty (gradient boosting)', 'consensus, no learning']:
        if k in per[L.FAMS[0]]:
            out['results'][k] = {'pooled_mean': float(pool(k).mean()),
                                 'family_average': float(np.mean([per[F][k].mean() for F in L.FAMS])),
                                 'vs_reference': boot(pool(k), pool(ref)) if k != ref else None}
    for label in ['random features', 'shuffled uncertainty']:
        ks = [f'{label} [seed {s}]' for s in range(SEEDS)]
        out['results'][label] = {
            'pooled': spread([pool(k).mean() for k in ks]),
            'family_average': spread([np.mean([per[F][k].mean() for F in L.FAMS]) for k in ks]),
            'vs_reference_seed0': boot(pool(ks[0]), pool(ref))}
    return out


def run_bp():
    D = {ds: json.load(open(A / f'lofo_tools_bp_{ds}.json'))['recs'] for ds in ['VL0', 'TS0', 'bpnew']}
    groups = groups_present(D, 'VL0')
    sf, cf, n_s, n_c = all_unc(groups)
    out = {'scenario': 'bpRNA: fitted on VL0, tested on TS0 and bpRNA-new', 'reference': 'all uncertainty (ridge)',
           'n_uncertainty_columns': {'per_sequence': n_s, 'per_candidate': n_c}, 'sets': {}}
    Sv, Cv, Yv = L.mats(D, 'VL0', sf, cf)
    w = np.ones(len(Yv))
    for ds in ['TS0', 'bpnew']:
        St, Ct, Y = L.mats(D, ds, sf, cf)
        idx = np.arange(len(Y))
        per = {'all uncertainty (ridge)': Y[idx, fit_predict(Sv, Cv, Yv, w, St, Ct, 'ridge')],
               'all uncertainty (gradient boosting)': Y[idx, fit_predict(Sv, Cv, Yv, w, St, Ct, 'gb')]}
        cp = consensus_pick(D, ds)
        if cp is not None:
            per['consensus, no learning'] = cp
        ctl = {}
        for mode, label in [('random', 'random features'), ('shuffle', 'shuffled uncertainty')]:
            vals, first = [], None
            for s in range(SEEDS):
                a, b, c, d = scramble(Sv, Cv, St, Ct, n_s, n_c, mode, np.random.default_rng(s))
                got = Y[idx, fit_predict(a, b, Yv, w, c, d, 'ridge')]
                vals.append(got.mean())
                first = got if first is None else first
            ctl[label] = {'mean': spread(vals), 'vs_reference_seed0': boot(first, per['all uncertainty (ridge)'])}
        ref = per['all uncertainty (ridge)']
        out['sets'][ds] = {'n': int(len(Y)),
                           'fitted': {k: {'mean': float(v.mean()),
                                          'vs_reference': boot(v, ref) if k != 'all uncertainty (ridge)' else None}
                                      for k, v in per.items()},
                           'controls': ctl}
    return out


def main():
    bp = '--bp' in sys.argv
    res = run_bp() if bp else run_aii()
    tag = ('_bp' if bp else '') + ('_cf' if L.CF else '') + ('_lf' if L.LEAKFREE else '')
    json.dump(res, open(A / f'rna_selector_controls{tag}.json', 'w'), indent=1)
    f = lambda v: f'{math.floor(v * 1000) / 1000:.3f}'
    ci = lambda d: 'reference' if d is None else f"{f(d[0])} [{f(d[1][0])}, {f(d[1][1])}]"
    nu = res['n_uncertainty_columns']
    print(f"\n{res['scenario']}\nuncertainty columns: {nu['per_sequence']} per sequence + "
          f"{nu['per_candidate']} per candidate, seeds = {SEEDS}")
    if bp:
        for ds, d in res['sets'].items():
            print(f"\n=== {ds} (n={d['n']})")
            print(f"{'variant':38s} {'F1':>7s}  vs all-uncertainty")
            for k, v in d['fitted'].items():
                print(f"{k:38s} {f(v['mean']):>7s}  {ci(v['vs_reference'])}")
            for k, v in d['controls'].items():
                m = v['mean']
                print(f"{k:38s} {f(m['mean']):>7s}  {ci(v['vs_reference_seed0'])}"
                      f"   [seed range {f(m['min'])}-{f(m['max'])}]")
    else:
        print(f"\n{'variant':38s} {'pooled':>7s} {'famavg':>7s}  vs all-uncertainty")
        for k, v in res['results'].items():
            if 'pooled_mean' in v:
                print(f"{k:38s} {f(v['pooled_mean']):>7s} {f(v['family_average']):>7s}  {ci(v['vs_reference'])}")
            else:
                p, fa = v['pooled'], v['family_average']
                print(f"{k:38s} {f(p['mean']):>7s} {f(fa['mean']):>7s}  {ci(v['vs_reference_seed0'])}"
                      f"   [seed range {f(p['min'])}-{f(p['max'])}]")
    print('\nwrote', A / f'rna_selector_controls{tag}.json')


if __name__ == '__main__':
    main()
