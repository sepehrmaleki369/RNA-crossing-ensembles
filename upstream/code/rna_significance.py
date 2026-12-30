"""Significance tests and the selection baselines the field expects.  (CPU, ~a minute)

Mathews (Methods 162-163:60-67, 2019) makes a significance test mandatory for RNA structure comparisons;
we only had paired bootstrap intervals, which is not what this field reads. Added here:

  paired Wilcoxon signed-rank   on per-sequence F1, every method against the chosen reference, with Holm
                                correction over the comparisons in each scenario. Non-parametric, so it
                                survives the very non-normal per-sequence F1 distribution.
  Friedman + Nemenyi            across the 9 ArchiveII families treated as blocks, which is how this field
                                tests "is any method better across datasets". Nemenyi critical difference
                                is reported so the reader can read off which gaps are real.
  random selection              expected F1 of picking a candidate uniformly at random = the per-RNA mean.
  most-frequent-best            always run whichever candidate was the per-RNA best most often on the
                                fitting set. A strong, trivial baseline the ASlib community insists on.
  mean regret                   mean(per-RNA best F1 - chosen F1). Reported alongside mean F1 because two
                                selectors with equal mean F1 can have very different worst-case behaviour.

Usage:  python code/rna_significance.py [--bp] [--with_contrafold]
Output: results/analysis/rna_significance[_bp][_cf].json and a printed table.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lofo_unc_ablation as L                                  # noqa: E402
import rna_selector_controls as C                              # noqa: E402

A = Path(__file__).resolve().parents[1] / 'results' / 'analysis'
DIS = 'Tool disagreement'
# Nemenyi q at alpha=0.05 (studentized range / sqrt 2), index = number of methods compared.
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164,
       11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391, 16: 3.426, 17: 3.458, 18: 3.489,
       19: 3.517, 20: 3.544}


def holm(tests):
    """Holm-Bonferroni over (name, p). Returns the adjusted decision at family-wise 0.05."""
    order = sorted(tests, key=lambda kv: kv[1])
    m, out, still = len(order), {}, True
    for k, (name, p) in enumerate(order):
        alpha = 0.05 / (m - k)
        still = still and p <= alpha
        out[name] = {'p': float(p), 'holm_rank': k + 1, 'holm_alpha': alpha,
                     'significant_after_holm': bool(still)}
    return out


def wilcox(a, b):
    """Paired Wilcoxon signed-rank; ties dropped by the zero_method, which is the standard choice."""
    d = np.asarray(a, float) - np.asarray(b, float)
    if np.allclose(d, 0):
        return {'statistic': None, 'p': 1.0, 'n_nonzero': 0, 'median_difference': 0.0}
    r = wilcoxon(a, b, zero_method='wilcox', alternative='two-sided')
    return {'statistic': float(r.statistic), 'p': float(r.pvalue),
            'n_nonzero': int(np.count_nonzero(d)), 'median_difference': float(np.median(d))}


def nemenyi(per_block, methods):
    """Friedman over blocks (ArchiveII families) + Nemenyi critical difference on mean ranks."""
    M = np.array([[per_block[b][m] for m in methods] for b in per_block], float)   # blocks x methods
    n, k = M.shape
    if n < 3 or k < 3:
        return None
    # rank within each block, best = rank 1, average ranks for ties
    ranks = np.zeros_like(M)
    for i in range(n):
        o = (-M[i]).argsort()
        r = np.empty(k, float)
        r[o] = np.arange(1, k + 1, dtype=float)
        v = M[i]
        for val in np.unique(v):
            m = v == val
            if m.sum() > 1:
                r[m] = r[m].mean()
        ranks[i] = r
    chi2, p = friedmanchisquare(*[M[:, j] for j in range(k)])
    q = Q05.get(k)
    cd = q * math.sqrt(k * (k + 1) / (6.0 * n)) if q else None
    mr = ranks.mean(0)
    return {'n_blocks': int(n), 'n_methods': int(k), 'friedman_chi2': float(chi2), 'friedman_p': float(p),
            'mean_rank': {m: float(mr[j]) for j, m in enumerate(methods)},
            'nemenyi_critical_difference_alpha0.05': cd,
            'pairs_separated_by_nemenyi': [
                {'better': methods[a], 'worse': methods[b], 'rank_gap': float(mr[b] - mr[a])}
                for a in range(k) for b in range(k)
                if cd and mr[b] - mr[a] > cd]}


def variants(D, key_fit, key_test, lofo_fam=None):
    """Per-RNA F1 for every candidate, the three selector variants, consensus and the trivial baselines."""
    groups = C.groups_present(D, key_fit if lofo_fam is None else lofo_fam)
    base_s, base_c = L.BASE[1], L.BASE[2]
    sets = {'selector: no uncertainty': ([], []),
            f'selector: {DIS} alone': groups[DIS],
            'selector: all uncertainty': (sum((v[0] for v in groups.values()), []),
                                          sum((v[1] for v in groups.values()), []))}
    out = {}
    if lofo_fam is not None:                                   # ArchiveII leave-one-family-out
        F = lofo_fam
        Y = L.mats(D, F, [], [])[2]
        for name, (sf, cf) in sets.items():
            out[name] = L.select(D, F, base_s + sf, base_c + cf)[0]
        fit_mean = np.concatenate([L.mats(D, H, [], [])[2] for H in L.FAMS if H != F])
    else:
        Sf, Cf, Yf = L.mats(D, key_fit, [], [])
        Y = L.mats(D, key_test, [], [])[2]
        for name, (sf, cf) in sets.items():
            Sv, Cv, Yv = L.mats(D, key_fit, base_s + sf, base_c + cf)
            St, Ct, _ = L.mats(D, key_test, base_s + sf, base_c + cf)
            idx = C.fit_predict(Sv, Cv, Yv, np.ones(len(Yv)), St, Ct, 'ridge')
            out[name] = Y[np.arange(len(Y)), idx]
        fit_mean = Yf
    for j, c in enumerate(L.CANDS):
        out[f'tool: {c}'] = Y[:, j]
    cp = C.consensus_pick(D, key_test if lofo_fam is None else lofo_fam)
    if cp is not None:
        out['consensus, no learning'] = cp
    out['baseline: random selection'] = Y.mean(1)
    best = int(fit_mean.mean(0).argmax())
    out['baseline: best single tool (on fitting set)'] = Y[:, best]
    shares = (fit_mean >= fit_mean.max(1, keepdims=True) - 1e-12).astype(float)
    freq = int((shares / shares.sum(1, keepdims=True)).mean(0).argmax())
    out['baseline: most-frequent-best tool'] = Y[:, freq]
    return out, Y.max(1)


def report(per, vbs, ref):
    tests = {k: wilcox(v, per[ref]) for k, v in per.items() if k != ref}
    hw = holm([(k, t['p']) for k, t in tests.items()])
    return {'mean_f1': {k: float(v.mean()) for k, v in per.items()},
            'mean_regret': {k: float((vbs - v).mean()) for k, v in per.items()},
            'VBS_mean_f1': float(vbs.mean()), 'reference': ref,
            'wilcoxon_vs_reference': {k: {**tests[k], **hw[k]} for k in tests}}


def main():
    bp = '--bp' in sys.argv
    tag = ('_bp' if bp else '') + ('_cf' if L.CF else '') + ('_lf' if L.LEAKFREE else '')
    ref = 'selector: all uncertainty'
    res = {'reference': ref, 'scenarios': {}}
    if bp:
        D = {ds: json.load(open(A / f'lofo_tools_bp_{ds}.json'))['recs'] for ds in ['VL0', 'TS0', 'bpnew']}
        for ds in ['TS0', 'bpnew']:
            per, vbs = variants(D, 'VL0', ds)
            res['scenarios'][f'bpRNA {ds}'] = {'n': int(len(vbs)), **report(per, vbs, ref)}
    else:
        pf, blocks = {}, {}
        for F in L.FAMS:
            per, vbs = variants(L.fold_data(F), None, None, lofo_fam=F)
            pf[F] = (per, vbs)
            blocks[F] = {k: float(v.mean()) for k, v in per.items()}
        keys = list(pf[L.FAMS[0]][0])
        pooled = {k: np.concatenate([pf[F][0][k] for F in L.FAMS]) for k in keys}
        pv = np.concatenate([pf[F][1] for F in L.FAMS])
        r = {'n': int(len(pv)), **report(pooled, pv, ref)}
        r['family_average_f1'] = {k: float(np.mean([blocks[F][k] for F in L.FAMS])) for k in keys}
        r['friedman_nemenyi_over_families'] = nemenyi(blocks, keys)
        r['per_family_f1'] = blocks
        res['scenarios']['ArchiveII leave-one-family-out'
                         + (' (LEAK-FREE)' if L.LEAKFREE else '')] = r

    json.dump(res, open(A / f'rna_significance{tag}.json', 'w'), indent=1)
    f = lambda v: 'n/a' if v is None else f'{math.floor(v * 1000) / 1000:.3f}'
    pf_ = lambda p: 'reference' if p is None else ('<1e-4' if p < 1e-4 else f'{p:.4f}')
    for name, r in res['scenarios'].items():
        print(f"\n=== {name}  (n={r['n']})   reference = {ref}")
        fam = r.get('family_average_f1')
        print(f"{'method':46s} {'F1':>7s}" + (f" {'famavg':>7s}" if fam else '') +
              f" {'regret':>7s} {'wilcoxon p':>11s} {'holm':>5s}")
        for k in sorted(r['mean_f1'], key=lambda x: -r['mean_f1'][x]):
            t = r['wilcoxon_vs_reference'].get(k)
            sig = '' if t is None else ('YES' if t['significant_after_holm'] else 'no')
            print(f"{k[:46]:46s} {f(r['mean_f1'][k]):>7s}" + (f" {f(fam[k]):>7s}" if fam else '') +
                  f" {f(r['mean_regret'][k]):>7s} {pf_(None if t is None else t['p']):>11s} {sig:>5s}")
        print(f"{'VBS (per-RNA oracle)':46s} {f(r['VBS_mean_f1']):>7s}")
        nm = r.get('friedman_nemenyi_over_families')
        if nm:
            print(f"\nFriedman over {nm['n_blocks']} families, {nm['n_methods']} methods: "
                  f"chi2 = {f(nm['friedman_chi2'])}, p = {pf_(nm['friedman_p'])}")
            print(f"Nemenyi critical difference (alpha 0.05) = {f(nm['nemenyi_critical_difference_alpha0.05'])}")
            print('mean rank (1 = best):')
            for k, v in sorted(nm['mean_rank'].items(), key=lambda kv: kv[1]):
                print(f"  {f(v):>6s}  {k}")
            ps = nm['pairs_separated_by_nemenyi']
            print(f"pairs separated by Nemenyi: {len(ps)}")
            for d in ps[:12]:
                print(f"  {d['better']} > {d['worse']} (rank gap {f(d['rank_gap'])})")
    print('\nwrote', A / f'rna_significance{tag}.json')


if __name__ == '__main__':
    main()
