"""How complementary are the 9 candidate pipelines, and how much of the headroom does the selector close?

Algorithm selection reports this before any selector result (Bischl et al., ASlib, Artif. Intell. 237:41,
2016; Xu et al., SATzilla, JAIR 32:565, 2008). Without it a selector gain is uninterpretable: a large gain
can mean a complementary pool, and a small gain can mean there was never anything to win.

Reported per scenario:
  VBS                virtual best solver: the per-RNA oracle over the pool.
  best tool on this set   highest mean F1 ON THIS TEST SET. Picking it needs the test labels, so it is an
                     oracle-over-tools reference, NOT a baseline a user could have chosen. Reported because
                     a selector that loses to it has not earned its complexity.
  closed gap         (selector - SBS) / (VBS - SBS) with SBS chosen on the FITTING set only, read off the
                     saved ablation runs. This is THE number: the fraction of available headroom captured.
                     Its SBS is the honest one and can differ from "best tool on this set".
  oracle share       fraction of RNAs where a candidate is the per-RNA best (ties split evenly).
  marginal contrib.  mean VBS lost when a candidate is removed from the pool. Near zero = the candidate
                     is redundant and could be dropped.
  pairwise VBS       oracle over just two candidates; the best pair says how much of the full oracle a
                     2-tool pool already reaches.
  rank correlation   Spearman between two candidates' per-RNA F1. High = they succeed and fail together.
  dominance          fraction of RNAs where one candidate is at least as good as another; >= 0.95 with a
                     higher mean means the weaker one is near-dominated.

Usage:  python code/rna_complementarity.py [--bp] [--with_contrafold]
        (no --bp = ArchiveII leave-one-family-out pool; --bp = bpRNA TS0 and bpRNA-new)
Output: results/analysis/rna_complementarity[_bp][_cf].json and a printed table.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lofo_unc_ablation as L                                  # noqa: E402

A = Path(__file__).resolve().parents[1] / 'results' / 'analysis'
DIS = 'Tool disagreement'
# The three selector variants whose closed gap we report, as they are named in the ablation JSONs.
SEL = {'no uncertainty': 'no uncertainty',
       'disagreement alone': f'{DIS} ALONE (the published mechanism)',
       'all uncertainty': f'{DIS} + everything else'}


def _rank(a):
    order = a.argsort()
    r = np.empty(len(a), float)
    r[order] = np.arange(len(a), dtype=float)
    # average ranks within ties so constant stretches do not create spurious ordering
    s = a[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = _rank(np.asarray(x, float)), _rank(np.asarray(y, float))
    sx, sy = rx.std(), ry.std()
    return float(((rx - rx.mean()) * (ry - ry.mean())).mean() / (sx * sy)) if sx > 0 and sy > 0 else float('nan')


def oracle_share(Y):
    """Fraction of RNAs on which each candidate is the per-RNA best; ties split evenly."""
    best = Y.max(1, keepdims=True)
    hit = (Y >= best - 1e-12).astype(float)
    return (hit / hit.sum(1, keepdims=True)).mean(0)


def analyse(Y, cands):
    n, m = Y.shape
    mean = Y.mean(0)
    sbs_i = int(mean.argmax())
    vbs = float(Y.max(1).mean())
    share = oracle_share(Y)
    marg = [vbs - float(np.delete(Y, k, axis=1).max(1).mean()) for k in range(m)]
    pair, rho, dom = {}, {}, {}
    for a in range(m):
        for b in range(a + 1, m):
            key = f'{cands[a]} + {cands[b]}'
            pair[key] = float(np.maximum(Y[:, a], Y[:, b]).mean())
        rho[cands[a]] = {cands[b]: spearman(Y[:, a], Y[:, b]) for b in range(m) if b != a}
        dom[cands[a]] = {cands[b]: float((Y[:, a] >= Y[:, b] - 1e-12).mean()) for b in range(m) if b != a}
    near_dominated = []
    for a in range(m):
        for b in range(m):
            if a != b and mean[b] >= mean[a] and dom[cands[b]][cands[a]] >= 0.95:
                near_dominated.append({'weaker': cands[a], 'stronger': cands[b],
                                       'frac_stronger_at_least_as_good': dom[cands[b]][cands[a]],
                                       'mean_f1': [float(mean[a]), float(mean[b])]})
    best_pair = max(pair, key=pair.get)
    return {'n': int(n),
            'mean_f1': {c: float(mean[k]) for k, c in enumerate(cands)},
            'best_tool_on_this_set': cands[sbs_i], 'best_tool_on_this_set_mean_f1': float(mean[sbs_i]),
            'VBS_mean_f1': vbs,
            'headroom_best_tool_on_this_set_to_VBS': vbs - float(mean[sbs_i]),
            'oracle_share': {c: float(share[k]) for k, c in enumerate(cands)},
            'marginal_contribution_to_VBS': {c: float(marg[k]) for k, c in enumerate(cands)},
            'best_pair': best_pair, 'best_pair_VBS': pair[best_pair],
            'best_pair_fraction_of_headroom_on_this_set':
                (pair[best_pair] - float(mean[sbs_i])) / (vbs - float(mean[sbs_i])) if vbs > mean[sbs_i] else float('nan'),
            'pairwise_VBS': pair, 'rank_correlation': rho, 'near_dominated': near_dominated}


def closed_gap(means, sbs_key, vbs_key):
    """Fraction of the SBS -> VBS headroom each selector variant captures, from a saved ablation run.
    sbs_key names the tool chosen on the FITTING set, which is the only honest baseline here."""
    if means is None:
        return None
    s, v = means.get(sbs_key), means.get(vbs_key)
    if s is None or v is None or v <= s:
        return None
    out = {}
    for label, key in SEL.items():
        if key in means:
            out[label] = {'mean_f1': means[key], 'closed_gap': (means[key] - s) / (v - s)}
    return {'SBS_chosen_on_fitting_set': sbs_key, 'SBS_mean_f1': s, 'VBS_mean_f1': v, 'variants': out}


def main():
    bp = '--bp' in sys.argv
    tag = ('_bp' if bp else '') + ('_cf' if L.CF else '') + ('_lf' if L.LEAKFREE else '')
    abl_path = A / f'lofo_disagreement_ablation{tag}.json'
    abl = json.load(open(abl_path)) if abl_path.exists() else None
    res = {'candidates': L.CANDS, 'ablation_source': str(abl_path) if abl else None, 'scenarios': {}}

    if bp:
        D = {ds: json.load(open(A / f'lofo_tools_bp_{ds}.json'))['recs'] for ds in ['VL0', 'TS0', 'bpnew']}
        for ds in ['TS0', 'bpnew']:
            r = analyse(L.mats(D, ds, [], [])[2], L.CANDS)
            m = abl['sets'][ds]['mean'] if abl and ds in abl.get('sets', {}) else None
            r['selector_closed_gap'] = closed_gap(m, 'best single tool (chosen on VL0)', 'perfect chooser (ceiling)')
            res['scenarios'][f'bpRNA {ds}'] = r
    else:
        pooled = np.concatenate([L.mats(L.fold_data(F), F, [], [])[2] for F in L.FAMS])
        r = analyse(pooled, L.CANDS)
        r['selector_closed_gap'] = closed_gap(abl.get('pooled') if abl else None,
                                              'best single tool (chosen on other families)',
                                              'perfect chooser (ceiling)')
        # The pooled pool mixes families of very different size, so also report per family.
        r['per_family'] = {F: analyse(L.mats(L.fold_data(F), F, [], [])[2], L.CANDS) for F in L.FAMS}
        res['scenarios']['ArchiveII pooled (9 families)'
                         + (' LEAK-FREE' if L.LEAKFREE else '')] = r

    json.dump(res, open(A / f'rna_complementarity{tag}.json', 'w'), indent=1)
    f = lambda v: 'n/a' if v is None or (isinstance(v, float) and math.isnan(v)) else f'{math.floor(v * 1000) / 1000:.3f}'
    for name, r in res['scenarios'].items():
        print(f"\n=== {name}  (n={r['n']})")
        print(f"{'candidate':24s} {'mean F1':>8s} {'oracle share':>13s} {'marginal to VBS':>16s}")
        for c in L.CANDS:
            print(f"{c:24s} {f(r['mean_f1'][c]):>8s} {f(r['oracle_share'][c]):>13s} {f(r['marginal_contribution_to_VBS'][c]):>16s}")
        print(f"\nVBS (per-RNA oracle) = {f(r['VBS_mean_f1'])}")
        print(f"best tool ON THIS SET (needs test labels, not a usable baseline) = {r['best_tool_on_this_set']} "
              f"({f(r['best_tool_on_this_set_mean_f1'])}), headroom to VBS = {f(r['headroom_best_tool_on_this_set_to_VBS'])}")
        print(f"best pair = {r['best_pair']} -> {f(r['best_pair_VBS'])} "
              f"({f(r['best_pair_fraction_of_headroom_on_this_set'])} of that headroom)")
        cg = r.get('selector_closed_gap')
        if cg:
            print(f"closed gap vs the honest baseline [{cg['SBS_chosen_on_fitting_set']} = "
                  f"{f(cg['SBS_mean_f1'])}, VBS = {f(cg['VBS_mean_f1'])}]:")
            for label, d in cg['variants'].items():
                beats = 'beats' if d['mean_f1'] > r['best_tool_on_this_set_mean_f1'] else 'LOSES to'
                print(f"  {label:22s} F1 {f(d['mean_f1'])}   closes {f(d['closed_gap'])}"
                      f"   ({beats} best tool on this set)")
        else:
            print('closed gap: ablation run not found, rerun lofo_disagreement_ablation.py first')
        if r['near_dominated']:
            print('near-dominated candidates (stronger one at least as good on >= 95% of RNAs):')
            for d in r['near_dominated']:
                print(f"  {d['weaker']} by {d['stronger']} ({f(d['frac_stronger_at_least_as_good'])})")
        else:
            print('near-dominated candidates: none')
        hi = sorted(((v, a, b) for a, row in r['rank_correlation'].items() for b, v in row.items() if a < b),
                    reverse=True)
        if hi:
            print('most and least rank-correlated pairs:')
            for v, a, b in hi[:3] + hi[-3:]:
                print(f"  {f(v)}  {a} / {b}")
    print('\nwrote', A / f'rna_complementarity{tag}.json')


if __name__ == '__main__':
    main()
