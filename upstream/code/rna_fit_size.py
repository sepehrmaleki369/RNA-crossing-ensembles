"""Is the learned selector losing to the no-learning consensus rule because it is data-starved?  (CPU)

rna_selector_controls.py found that on bpRNA-new a parameter-free rule (pick the structure agreeing most
with the other candidates) beats the ridge selector fitted on VL0. VL0 is only 500 sequences for 16
per-sequence + 21 per-candidate columns, so "too little fitting data" is the first alternative to rule out
before concluding that fitted selection does not transfer across families.

Fitting pool here is VL0 + TS0 (1788 sequences). bpRNA-new is built from Rfam families added after bpRNA,
so it stays a clean test set for a model fitted on both. TS0 is of course no longer a test set in these
rows, and nothing here is reported on TS0.

Learning curve over subsample fractions, several seeds each, against two fixed references on the same
test set: the no-learning consensus rule and the single tool chosen on the fitting pool.

Usage:  python code/rna_fit_size.py [--with_contrafold] [--seeds=N]
Output: results/analysis/rna_fit_size.json and a printed table.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lofo_unc_ablation as L                                  # noqa: E402
import rna_selector_controls as C                              # noqa: E402
from gate_analysis import boot                                 # noqa: E402

A = Path(__file__).resolve().parents[1] / 'results' / 'analysis'
SEEDS = int(next((a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--seeds=')), 5))
FRACS = [0.1, 0.25, 0.5, 0.75, 1.0]


def main():
    D = {ds: json.load(open(A / f'lofo_tools_bp_{ds}.json'))['recs'] for ds in ['VL0', 'TS0', 'bpnew']}
    groups = C.groups_present(D, 'VL0')
    sf, cf, _, _ = C.all_unc(groups)

    Sv, Cv, Yv = L.mats(D, 'VL0', sf, cf)
    Ss, Cs, Ys = L.mats(D, 'TS0', sf, cf)
    St, Ct, Y = L.mats(D, 'bpnew', sf, cf)
    idx = np.arange(len(Y))

    Sa, Ca, Ya = np.concatenate([Sv, Ss]), np.concatenate([Cv, Cs]), np.concatenate([Yv, Ys])
    n_all = len(Ya)

    sel = lambda S, Cm, Yt: Y[idx, C.fit_predict(S, Cm, Yt, np.ones(len(Yt)), St, Ct, 'ridge')]

    cons = C.consensus_pick(D, 'bpnew')
    best_i = int(Ya.mean(0).argmax())
    out = {'test_set': 'bpRNA-new', 'n_test': int(len(Y)),
           'fitting_pool': 'VL0 + TS0', 'n_fitting_pool': int(n_all),
           'references': {'consensus, no learning': float(cons.mean()) if cons is not None else None,
                          f'best single tool on the fitting pool ({L.CANDS[best_i]})': float(Y[:, best_i].mean()),
                          'perfect chooser (ceiling)': float(Y.max(1).mean())},
           'current_protocol': {}, 'learning_curve': {}}

    cur = sel(Sv, Cv, Yv)
    out['current_protocol'] = {'fitted_on': 'VL0 only', 'n': int(len(Yv)), 'mean': float(cur.mean()),
                               'vs_consensus': boot(cur, cons) if cons is not None else None}

    for fr in FRACS:
        k = max(20, int(round(fr * n_all)))
        vals, first = [], None
        for s in range(SEEDS):
            if k >= n_all:
                pick = np.arange(n_all)
            else:
                pick = np.random.default_rng(s).choice(n_all, k, replace=False)
            got = sel(Sa[pick], Ca[pick], Ya[pick])
            vals.append(float(got.mean()))
            if first is None:
                first = got
            if k >= n_all:
                break
        out['learning_curve'][f'{fr:.2f}'] = {
            'n_fitted_on': int(min(k, n_all)), 'mean': C.spread(vals),
            'vs_consensus': boot(first, cons) if cons is not None else None}

    json.dump(out, open(A / 'rna_fit_size.json', 'w'), indent=1)
    f = lambda v: 'n/a' if v is None else f'{math.floor(v * 1000) / 1000:.3f}'
    ci = lambda d: 'n/a' if d is None else f"{f(d[0])} [{f(d[1][0])}, {f(d[1][1])}]"
    print(f"\ntest = bpRNA-new (n={out['n_test']}), fitting pool = VL0 + TS0 (n={out['n_fitting_pool']}), "
          f"seeds = {SEEDS}")
    print('\nreferences on the same test set:')
    for k, v in out['references'].items():
        print(f"  {k:52s} {f(v)}")
    c = out['current_protocol']
    print(f"\n{'selector fitted on':30s} {'n':>6s} {'F1':>7s}  vs consensus")
    print(f"{c['fitted_on']:30s} {c['n']:>6d} {f(c['mean']):>7s}  {ci(c['vs_consensus'])}")
    for fr, d in out['learning_curve'].items():
        m = d['mean']
        rng = '' if m['min'] == m['max'] else f"   [seed range {f(m['min'])}-{f(m['max'])}]"
        print(f"{'VL0+TS0 subsample ' + fr:30s} {d['n_fitted_on']:>6d} {f(m['mean']):>7s}  "
              f"{ci(d['vs_consensus'])}{rng}")
    print('\nwrote', A / 'rna_fit_size.json')


if __name__ == '__main__':
    main()
