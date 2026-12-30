"""Selective prediction at MATCHED coverage, and risk-coverage curves.  (CPU, ~a minute)

The obvious objection to any selective-prediction table: the F1 gain was bought with abstention, and the
comparison is between methods answering different numbers of sequences. The fix is to fix coverage and
compare there, which is what this reports.

For each uncertainty signal, sequences are ranked most-confident first; at coverage c the top c fraction
is answered and the rest abstained. Reported per scenario:

  F1 at matched coverage   mean F1 over the answered set at c in {0.5, 0.7, 0.9, 1.0}, every signal
                           compared at the same c against a random ordering and a perfect ordering.
  AURC                     area under the risk-coverage curve (risk = 1 - F1), lower is better, with the
                           random and perfect references that bound it.
  normalized AURC          (AURC - AURC_perfect) / (AURC_random - AURC_perfect), so 0 = perfect ordering
                           and 1 = no better than random. This is the comparable number across scenarios,
                           since absolute AURC moves with the base error rate.
  coverage for target F1   the highest coverage at which mean F1 over the answered set still reaches a
                           target (0.70, 0.80). This is the number a user actually wants: "how much of my
                           data can I trust".

The structure being scored is the one the selector chose, so this measures abstention on top of selection,
not abstention instead of it.

Usage:  python code/rna_selective.py [--bp] [--with_contrafold]
Output: results/analysis/rna_selective[_bp][_cf].json and a printed table.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lofo_unc_ablation as L                                  # noqa: E402
import rna_selector_controls as C                              # noqa: E402

A = Path(__file__).resolve().parents[1] / 'results' / 'analysis'
COVERAGES = [0.5, 0.7, 0.9, 1.0]
TARGETS = [0.70, 0.80]
# Per-sequence confidence signals. Sign convention: value is turned into "more = more confident".
SIGNALS = {
    'UFold probability': ('ens_div_raw', -1),
    'SVD perturbation': ('ens_div_svd_s', -1),
    'MC dropout': ('ens_div_mc_s', -1),
    'Deep ensemble': ('ens_div_ens', -1),
    'Thermodynamic (MFE frequency)': ('mfe_freq', +1),
    'Thermodynamic (ViennaRNA spread)': ('ens_div_vienna', -1),
    'Tool disagreement (committee)': ('committee', +1),
    'Distance to training data (4-mer)': ('fam_max', +1),
}


def curve(f1, conf):
    """Mean F1 over the most-confident c fraction, for every c = k/n."""
    o = np.argsort(-np.asarray(conf, float), kind='stable')
    s = np.asarray(f1, float)[o]
    k = np.arange(1, len(s) + 1)
    return np.cumsum(s) / k                                    # index k-1 = coverage k/n


def aurc(f1, conf):
    """Area under risk-coverage, risk = 1 - mean F1 over the answered set, averaged over all coverages."""
    return float((1.0 - curve(f1, conf)).mean())


def at_cov(cv, c):
    n = len(cv)
    return float(cv[max(0, min(n - 1, int(round(c * n)) - 1))])


def cov_for_target(cv, target):
    """Highest coverage whose answered-set mean F1 still reaches target; 0 if never."""
    ok = np.nonzero(cv >= target)[0]
    return float((ok[-1] + 1) / len(cv)) if len(ok) else 0.0


def analyse(f1, sig):
    perfect, random_ = -np.asarray(f1, float), None
    rng = np.random.default_rng(0)
    rand_cv = np.mean([curve(f1, rng.permutation(len(f1))) for _ in range(20)], axis=0)
    a_perf = aurc(f1, -perfect)                                # perfect = most confident where F1 highest
    a_rand = float((1.0 - rand_cv).mean())
    span = a_rand - a_perf
    out = {'n': int(len(f1)), 'mean_f1_full_coverage': float(np.mean(f1)),
           'AURC_perfect_ordering': a_perf, 'AURC_random_ordering': a_rand, 'signals': {}}
    refs = {'perfect ordering (oracle)': np.asarray(f1, float), 'random ordering': None}
    for name, conf in list(refs.items()) + list(sig.items()):
        cv = rand_cv if conf is None else curve(f1, conf)
        a = a_rand if conf is None else aurc(f1, conf)
        out['signals'][name] = {
            'AURC': a,
            'normalized_AURC': (a - a_perf) / span if span > 0 else float('nan'),
            'f1_at_coverage': {f'{c:.2f}': at_cov(cv, c) for c in COVERAGES},
            'coverage_for_target_f1': {f'{t:.2f}': cov_for_target(cv, t) for t in TARGETS}}
    return out


def collect(D, key, chosen_f1):
    sig = {}
    for name, (field, sign) in SIGNALS.items():
        if field in D[key][0]['seq']:
            sig[name] = sign * np.array([r['seq'][field] for r in D[key]], float)
    return analyse(chosen_f1, sig)


def selector_f1(D, key_fit, key_test, lofo_fam=None):
    groups = C.groups_present(D, key_fit if lofo_fam is None else lofo_fam)
    sf = L.BASE[1] + sum((v[0] for v in groups.values()), [])
    cf = L.BASE[2] + sum((v[1] for v in groups.values()), [])
    if lofo_fam is not None:
        return L.select(D, lofo_fam, sf, cf)[0]
    Sv, Cv, Yv = L.mats(D, key_fit, sf, cf)
    St, Ct, _ = L.mats(D, key_test, sf, cf)
    Y = L.mats(D, key_test, [], [])[2]
    idx = C.fit_predict(Sv, Cv, Yv, np.ones(len(Yv)), St, Ct, 'ridge')
    return Y[np.arange(len(Y)), idx]


def main():
    bp = '--bp' in sys.argv
    tag = ('_bp' if bp else '') + ('_cf' if L.CF else '') + ('_lf' if L.LEAKFREE else '')
    res = {'note': 'F1 is of the structure the selector chose; abstention is on top of selection',
           'scenarios': {}}
    if bp:
        D = {ds: json.load(open(A / f'lofo_tools_bp_{ds}.json'))['recs'] for ds in ['VL0', 'TS0', 'bpnew']}
        for ds in ['TS0', 'bpnew']:
            res['scenarios'][f'bpRNA {ds}'] = collect(D, ds, selector_f1(D, 'VL0', ds))
    else:
        f1, sig = [], {n: [] for n in SIGNALS}
        for F in L.FAMS:
            D = L.fold_data(F)
            f1.append(selector_f1(D, None, None, lofo_fam=F))
            for n, (field, sign) in SIGNALS.items():
                if field in D[F][0]['seq']:
                    sig[n].append(sign * np.array([r['seq'][field] for r in D[F]], float))
        f1 = np.concatenate(f1)
        sig = {n: np.concatenate(v) for n, v in sig.items() if v}
        res['scenarios']['ArchiveII leave-one-family-out (pooled)'
                         + (' LEAK-FREE' if L.LEAKFREE else '')] = analyse(f1, sig)

    json.dump(res, open(A / f'rna_selective{tag}.json', 'w'), indent=1)
    f = lambda v: 'n/a' if v is None or (isinstance(v, float) and math.isnan(v)) else f'{math.floor(v * 1000) / 1000:.3f}'
    for name, r in res['scenarios'].items():
        print(f"\n=== {name}  (n={r['n']})   full-coverage F1 = {f(r['mean_f1_full_coverage'])}")
        cols = ' '.join(f'{c:.2f}'.rjust(7) for c in COVERAGES)
        print(f"{'signal':36s} {'AURC':>7s} {'nAURC':>7s}  F1 at coverage {cols}   "
              + ' '.join(f'cov@{t:.2f}'.rjust(8) for t in TARGETS))
        order = sorted(r['signals'], key=lambda k: r['signals'][k]['AURC'])
        for k in order:
            d = r['signals'][k]
            fc = ' '.join(f(d['f1_at_coverage'][f'{c:.2f}']).rjust(7) for c in COVERAGES)
            ct = ' '.join(f(d['coverage_for_target_f1'][f'{t:.2f}']).rjust(8) for t in TARGETS)
            print(f"{k[:36]:36s} {f(d['AURC']):>7s} {f(d['normalized_AURC']):>7s}  {'':14s} {fc}   {ct}")
    print('\nwrote', A / f'rna_selective{tag}.json')


if __name__ == '__main__':
    main()
