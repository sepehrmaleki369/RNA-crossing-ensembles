"""Tune the ridge penalty INSIDE the held-out loop, not outside it.  (CPU, ~2 min)

Every selector number so far used a fixed l2 = 3.0. That value was not chosen on the test families, but it
was also never chosen on anything -- it is a default carried through the whole project. Two objections
follow, and they point in opposite directions, so both are answered here:

  "the penalty was tuned on the test data"   It was not, but we cannot prove a negative with a default.
                                             Tuning it properly inside each outer fold removes the issue.
  "a tuned selector would do better"         Maybe. If it does, the fixed-l2 numbers understate the
                                             method; if it does not, the choice never mattered and the
                                             simpler protocol stands.

Protocol. ArchiveII: for outer fold F, the 8 training families are split leave-one-family-out AGAIN; each
candidate l2 is scored by mean F1 of the resulting selection over those inner folds; the winner is refitted
on all 8 and applied to F. Nothing from F is touched. bpRNA: VL0 is split in half by sequence, five times,
and l2 is chosen on the held-out halves before refitting on all of VL0.

Reported: the l2 chosen per outer fold, and selected-F1 with tuned vs fixed l2 on the same test data.

Usage:  python code/rna_alpha_nested.py [--bp] [--leakfree] [--with_contrafold]
Output: results/analysis/rna_alpha_nested[_bp][_lf].json and a printed table.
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
from lofo_nested import wridge                                 # noqa: E402

A = Path(__file__).resolve().parents[1] / 'results' / 'analysis'
GRID = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
FIXED = 3.0


def pick(Str, Ctr, Ytr, w, Ste, Cte, l2):
    pred = np.stack([wridge(np.c_[Str, Ctr[:, k]], Ytr[:, k], w, l2=l2)(np.c_[Ste, Cte[:, k]])
                     for k in range(Ytr.shape[1])], 1)
    return pred.argmax(1)


def score_with(Str, Ctr, Ytr, w, Ste, Cte, Yte, l2):
    ch = pick(Str, Ctr, Ytr, w, Ste, Cte, l2)
    return float(Yte[np.arange(len(Yte)), ch].mean())


def run_aii():
    groups = C.groups_present(L.fold_data(L.FAMS[0]), L.FAMS[0])
    sf, cf, _, _ = C.all_unc(groups)
    sf, cf = L.BASE[1] + sf, L.BASE[2] + cf
    chosen, tuned, fixed = {}, [], []
    for F in L.FAMS:
        D = L.fold_data(F)
        others = [H for H in L.FAMS if H != F]
        parts = {H: L.mats(D, H, sf, cf) for H in others}
        # inner leave-one-training-family-out to choose l2
        inner = {l2: [] for l2 in GRID}
        for V in others:
            tr = [parts[H] for H in others if H != V]
            Str = np.concatenate([t[0] for t in tr]); Ctr = np.concatenate([t[1] for t in tr])
            Ytr = np.concatenate([t[2] for t in tr])
            w = np.concatenate([np.full(len(t[2]), 1.0 / len(t[2])) for t in tr]); w = w / w.mean()
            Sv, Cv, Yv = parts[V]
            for l2 in GRID:
                inner[l2].append(score_with(Str, Ctr, Ytr, w, Sv, Cv, Yv, l2))
        best = max(GRID, key=lambda l2: float(np.mean(inner[l2])))
        chosen[F] = {'l2': best, 'inner_mean_f1': {str(l2): float(np.mean(v)) for l2, v in inner.items()}}
        tr = [parts[H] for H in others]
        Str = np.concatenate([t[0] for t in tr]); Ctr = np.concatenate([t[1] for t in tr])
        Ytr = np.concatenate([t[2] for t in tr])
        w = np.concatenate([np.full(len(t[2]), 1.0 / len(t[2])) for t in tr]); w = w / w.mean()
        Ste, Cte, Yte = L.mats(D, F, sf, cf)
        idx = np.arange(len(Yte))
        tuned.append(Yte[idx, pick(Str, Ctr, Ytr, w, Ste, Cte, best)])
        fixed.append(Yte[idx, pick(Str, Ctr, Ytr, w, Ste, Cte, FIXED)])
    t, fx = np.concatenate(tuned), np.concatenate(fixed)
    return {'scenario': 'ArchiveII leave-one-family-out' + (' (LEAK-FREE)' if L.LEAKFREE else ''),
            'grid': GRID, 'fixed_l2': FIXED, 'chosen_per_fold': chosen,
            'pooled_tuned': float(t.mean()), 'pooled_fixed': float(fx.mean()),
            'family_average_tuned': float(np.mean([v.mean() for v in tuned])),
            'family_average_fixed': float(np.mean([v.mean() for v in fixed])),
            'tuned_minus_fixed': boot(t, fx)}


def run_bp():
    D = {ds: json.load(open(A / f'lofo_tools_bp_{ds}.json'))['recs'] for ds in ['VL0', 'TS0', 'bpnew']}
    groups = C.groups_present(D, 'VL0')
    sf, cf, _, _ = C.all_unc(groups)
    sf, cf = L.BASE[1] + sf, L.BASE[2] + cf
    Sv, Cv, Yv = L.mats(D, 'VL0', sf, cf)
    n = len(Yv)
    inner = {l2: [] for l2 in GRID}
    for s in range(5):
        p = np.random.default_rng(s).permutation(n)
        a, b = p[: n // 2], p[n // 2:]
        for l2 in GRID:
            inner[l2].append(score_with(Sv[a], Cv[a], Yv[a], np.ones(len(a)), Sv[b], Cv[b], Yv[b], l2))
    best = max(GRID, key=lambda l2: float(np.mean(inner[l2])))
    out = {'scenario': 'bpRNA, l2 chosen on 5 random halves of VL0', 'grid': GRID, 'fixed_l2': FIXED,
           'chosen_l2': best, 'inner_mean_f1': {str(l2): float(np.mean(v)) for l2, v in inner.items()},
           'sets': {}}
    w = np.ones(n)
    for ds in ['TS0', 'bpnew']:
        St, Ct, _ = L.mats(D, ds, sf, cf)
        Y = L.mats(D, ds, [], [])[2]
        idx = np.arange(len(Y))
        t = Y[idx, pick(Sv, Cv, Yv, w, St, Ct, best)]
        fx = Y[idx, pick(Sv, Cv, Yv, w, St, Ct, FIXED)]
        out['sets'][ds] = {'n': int(len(Y)), 'tuned': float(t.mean()), 'fixed': float(fx.mean()),
                           'tuned_minus_fixed': boot(t, fx)}
    return out


def main():
    bp = '--bp' in sys.argv
    res = run_bp() if bp else run_aii()
    tag = ('_bp' if bp else '') + ('_lf' if L.LEAKFREE else '')
    json.dump(res, open(A / f'rna_alpha_nested{tag}.json', 'w'), indent=1)
    f = lambda v: f'{math.floor(v * 1000) / 1000:.3f}'
    ci = lambda d: f"{f(d[0])} [{f(d[1][0])}, {f(d[1][1])}]"
    print(f"\n=== {res['scenario']}\ngrid = {GRID}, previous fixed value = {FIXED}")
    if bp:
        print(f"chosen l2 = {res['chosen_l2']}")
        print('inner mean F1 by l2: ' + ', '.join(f'{k}: {f(v)}' for k, v in res['inner_mean_f1'].items()))
        print(f"\n{'set':8s} {'n':>6s} {'tuned':>7s} {'fixed':>7s}  tuned - fixed")
        for ds, d in res['sets'].items():
            print(f"{ds:8s} {d['n']:>6d} {f(d['tuned']):>7s} {f(d['fixed']):>7s}  {ci(d['tuned_minus_fixed'])}")
    else:
        print('l2 chosen per outer fold: ' +
              ', '.join(f"{F} = {d['l2']}" for F, d in res['chosen_per_fold'].items()))
        print(f"\npooled   tuned {f(res['pooled_tuned'])}  fixed {f(res['pooled_fixed'])}")
        print(f"famavg   tuned {f(res['family_average_tuned'])}  fixed {f(res['family_average_fixed'])}")
        print(f"tuned - fixed (pooled): {ci(res['tuned_minus_fixed'])}")
    print('\nwrote', A / f'rna_alpha_nested{tag}.json')


if __name__ == '__main__':
    main()
