"""Does any uncertainty family add anything OVER tool disagreement alone?  (CPU, seconds)

Why this exists: MoEFold2D (Qiu, Biology Methods and Protocols 10(1):bpae097, 2025) already routes an
RNA between a deep model and a physics model using disagreement among deep-model predictions. Tool
disagreement is therefore prior art, not a contribution, and it is one of our strongest signals. So the
question for the paper is not "does uncertainty help" (it does) but "does anything help beyond the
signal somebody already published".

Baseline here is the selector given the basic features PLUS tool disagreement. Every other uncertainty
family is then added on top, one at a time, and also all together. Paired bootstrap intervals describe mean differences.
Paired Wilcoxon tests use Holm correction across the comparisons within each test set.

Usage:  python code/lofo_disagreement_ablation.py [--bp] [--with_contrafold]
        (no --bp = ArchiveII leave-one-family-out; --bp = fit on VL0, test TS0 and bpRNA-new)
Output: results/analysis/lofo_disagreement_ablation[_bp][_cf].json and a printed table.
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
DIS = 'Tool disagreement'


def comparisons(per, ref):
    """Paired bootstrap intervals plus Holm-adjusted Wilcoxon decisions."""
    from rna_significance import holm, wilcox
    others = {k: v for k, v in per.items() if k.startswith(f'{DIS} + ')}
    tests = holm([(k, wilcox(v, per[ref])['p']) for k, v in others.items()])
    for name, values in others.items():
        delta, ci = boot(values, per[ref])
        tests[name].update(delta=delta, ci=ci, excludes_zero=bool(ci[0] > 0 or ci[1] < 0))
    return tests


def build_sets(groups):
    if DIS not in groups:
        raise SystemExit('tool disagreement features are missing; nothing to compare against')
    base = groups[DIS]
    sets = {'no uncertainty': ([], []), f'{DIS} ALONE (the published mechanism)': base}
    others = {g: v for g, v in groups.items() if g != DIS}
    for g, v in others.items():
        sets[f'{DIS} + {g}'] = (base[0] + v[0], base[1] + v[1])
    sets[f'{DIS} + everything else'] = (base[0] + sum((v[0] for v in others.values()), []),
                                        base[1] + sum((v[1] for v in others.values()), []))
    return sets, others


def run_aii():
    D0 = L.fold_data(L.FAMS[0])
    groups = {g: v for g, v in L.GROUPS.items()
              if all(f in D0[L.FAMS[0]][0]['seq'] for f in v[0])
              and all(f in D0[L.FAMS[0]][0]['cands']['ufold'] for f in v[1])}
    sets, others = build_sets(groups)
    per = {F: {} for F in L.FAMS}
    for F in L.FAMS:
        D = L.fold_data(F)
        Y = L.mats(D, F, [], [])[2]
        means = {c: np.mean([L.mats(D, H, [], [])[2][:, k].mean() for H in L.FAMS if H != F])
                 for k, c in enumerate(L.CANDS)}
        per[F]['best single tool (chosen on other families)'] = Y[:, L.CANDS.index(max(means, key=means.get))]
        per[F]['perfect chooser (ceiling)'] = Y.max(1)
        for name, (sf, cf) in sets.items():
            per[F][name] = L.select(D, F, L.BASE[1] + sf, L.BASE[2] + cf)[0]
    keys = list(per[L.FAMS[0]])
    pool = lambda k: np.concatenate([per[F][k] for F in L.FAMS])
    ref = f'{DIS} ALONE (the published mechanism)'
    famavg = {k: float(np.mean([per[F][k].mean() for F in L.FAMS])) for k in keys}
    pooled = {k: float(pool(k).mean()) for k in keys}
    tested = comparisons({k: pool(k) for k in keys}, ref)
    return {'scenario': ('ArchiveII leave-one-family-out (Szikszai filtered, 3865 RNAs, 9 families)'
                         + (', LEAK-FREE features' if L.LEAKFREE else '')),
            'reference': ref, 'family_average': famavg, 'pooled': pooled,
            'vs_disagreement_alone': tested,
            'per_family_mean': {F: {k: float(per[F][k].mean()) for k in keys} for F in L.FAMS}}


def run_bp():
    D = {ds: json.load(open(A / f'lofo_tools_bp_{ds}.json'))['recs'] for ds in ['VL0', 'TS0', 'bpnew']}
    groups = {g: v for g, v in L.GROUPS.items()
              if all(f in D['VL0'][0]['seq'] for f in v[0])
              and all(f in D['VL0'][0]['cands']['ufold'] for f in v[1])}
    sets, others = build_sets(groups)
    ref = f'{DIS} ALONE (the published mechanism)'
    Yv = L.mats(D, 'VL0', [], [])[2]
    best = L.CANDS[int(Yv.mean(0).argmax())]
    out = {'scenario': 'bpRNA: selector fitted on VL0, tested on TS0 (familiar) and bpRNA-new (new families)',
           'reference': ref, 'best_tool_on_VL0': best, 'sets': {}}
    for ds in ['TS0', 'bpnew']:
        Y = L.mats(D, ds, [], [])[2]
        per = {'best single tool (chosen on VL0)': Y[:, L.CANDS.index(best)],
               'perfect chooser (ceiling)': Y.max(1)}
        for name, (sf, cf) in sets.items():
            Sv, Cv, Yvv = L.mats(D, 'VL0', L.BASE[1] + sf, L.BASE[2] + cf)
            St, Ct, _ = L.mats(D, ds, L.BASE[1] + sf, L.BASE[2] + cf)
            w = np.ones(len(Yvv))
            pred = np.stack([wridge(np.c_[Sv, Cv[:, k]], Yvv[:, k], w)(np.c_[St, Ct[:, k]])
                             for k in range(len(L.CANDS))], 1)
            per[name] = Y[np.arange(len(Y)), pred.argmax(1)]
        tested = comparisons(per, ref)
        out['sets'][ds] = {'n': int(len(Y)), 'mean': {k: float(v.mean()) for k, v in per.items()},
                           'vs_disagreement_alone': tested}
    return out


def main():
    bp = '--bp' in sys.argv
    res = run_bp() if bp else run_aii()
    tag = ('_bp' if bp else '') + ('_cf' if L.CF else '') + ('_lf' if L.LEAKFREE else '')
    json.dump(res, open(A / f'lofo_disagreement_ablation{tag}.json', 'w'), indent=1)
    f = lambda v: f'{math.floor(v * 1000) / 1000:.3f}'
    ci = lambda d: f"{f(d['delta'])} [{f(d['ci'][0])}, {f(d['ci'][1])}]"
    print(f"\nreference = {res['reference']}\ncandidates = {L.CANDS}")
    blocks = [(res['scenario'], res['family_average'], res['pooled'], res['vs_disagreement_alone'])] if not bp \
        else [(f"{res['scenario']} | {ds} (n={d['n']})", d['mean'], None, d['vs_disagreement_alone'])
              for ds, d in res['sets'].items()]
    for title, m1, m2, tests in blocks:
        print(f'\n=== {title}')
        hdr = f"{'selector input':58s} {'famavg' if m2 else 'mean':>7s}"
        print(hdr + (f" {'pooled':>7s}" if m2 else '') + f"  {'minus disagreement alone':26s} holm")
        for k in m1:
            t = tests.get(k)
            extra = f"  {ci(t):26s} {'YES' if t['significant_after_holm'] else 'no'}" if t else ''
            print(f"{k[:58]:58s} {f(m1[k]):>7s}" + (f" {f(m2[k]):>7s}" if m2 else '') + extra)
    print('\nwrote', A / f'lofo_disagreement_ablation{tag}.json')


if __name__ == '__main__':
    main()
