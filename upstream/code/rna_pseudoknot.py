"""Pseudoknot-specific accuracy, and accuracy by sequence length.  (CPU, ~3 min)

Two gaps in what we report.

1. **Pseudoknots.** ProbKnot and CParty are in the candidate pool precisely because they predict crossing
   pairs, and we have only ever scored all pairs together. Knotty (Jabbari et al., Bioinformatics 34:3849,
   2018) sets the template: overall accuracy, accuracy restricted to pseudoknotted pairs, and a per-
   sequence detection rate. A pair (i,j) is pseudoknotted when some other pair (k,l) crosses it, i.e.
   i < k < j < l. Reported here:
       knotted_Sens / knotted_PPV   over crossing pairs only
       detection_rate               of sequences whose TRUE structure has a crossing pair, the fraction
                                    where the prediction got at least one crossing pair right
       false_knot_rate              of sequences whose true structure has NO crossing pair, the fraction
                                    where the prediction invented one. A tool can win on knotted
                                    sensitivity simply by predicting knots everywhere; this catches that.
   Prevalence is printed first, because if it is low the rest is a footnote, and on bpRNA it IS low.

2. **Length.** Accuracy falls with length in every RNA benchmark, and a selector could be winning only
   on short sequences. Binned at 1-100, 101-200, 201-300, 301-500, 501+ nt.

Usage:  python code/rna_pseudoknot.py [--bp] [--aii]
Output: results/analysis/rna_pseudoknot[_bp][_aii].json and printed tables.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lofo_unc_ablation as L                                  # noqa: E402
import rna_metrics as M                                        # noqa: E402
import soft_constraints as SC                                  # noqa: E402

A = Path(__file__).resolve().parents[1] / 'results' / 'analysis'
BINS = [(1, 100), (101, 200), (201, 300), (301, 500), (501, 10 ** 9)]


def knotted(pairs):
    """The subset of pairs that cross some other pair. O(n^2) in pairs, fine at these sizes."""
    P = sorted({tuple(sorted(x)) for x in pairs})
    out = set()
    for a in range(len(P)):
        i, j = P[a]
        for b in range(a + 1, len(P)):
            k, l = P[b]
            if i < k < j < l or k < i < l < j:
                out.add((i, j))
                out.add((k, l))
    return out


def knot_row(structs, trues):
    """Accuracy restricted to crossing pairs, plus detection and false-knot rates."""
    ks, kt, det, fk, n_true_knot, n_true_flat = 0, 0, 0, 0, 0, 0
    tp_k = fp_k = fn_k = 0
    for p, t in zip(structs, trues):
        KP, KT = knotted(p), knotted(t)
        tp = len(KP & KT)
        tp_k += tp
        fp_k += len(KP) - tp
        fn_k += len(KT) - tp
        if KT:
            n_true_knot += 1
            det += 1 if tp else 0
        else:
            n_true_flat += 1
            fk += 1 if KP else 0
        ks += len(KT)
        kt += len(KP)
    sens = tp_k / (tp_k + fn_k) if tp_k + fn_k else float('nan')
    ppv = tp_k / (tp_k + fp_k) if tp_k + fp_k else float('nan')
    return {'knotted_Sens': sens, 'knotted_PPV': ppv,
            'knotted_F1': (2 * sens * ppv / (sens + ppv)) if sens and ppv and not math.isnan(sens * ppv) else float('nan'),
            'true_knotted_pairs': int(ks), 'predicted_knotted_pairs': int(kt),
            'detection_rate': det / n_true_knot if n_true_knot else float('nan'),
            'false_knot_rate': fk / n_true_flat if n_true_flat else float('nan'),
            'n_seq_with_true_knot': int(n_true_knot), 'n_seq_without_true_knot': int(n_true_flat)}


def by_length(structs, trues, lens):
    out = {}
    lens = np.asarray(lens)
    for lo, hi in BINS:
        m = np.nonzero((lens >= lo) & (lens <= hi))[0]
        label = f'{lo}-{hi}' if hi < 10 ** 9 else f'{lo}+'
        out[label] = M.row([structs[i] for i in m], [trues[i] for i in m],
                           [lens[i] for i in m]) if len(m) else {'n': 0}
    return out


def named_bp(D, ds, sets, best):
    from lofo_nested import wridge
    recs = D[ds]
    Y = L.mats(D, ds, [], [])[2]
    named = {f'tool: {c}': [r['structs'][c] for r in recs] for c in L.CANDS}
    named[f'best single tool on VL0 ({best})'] = [r['structs'][best] for r in recs]
    for name, (sf, cf) in sets.items():
        Sv, Cv, Yv = L.mats(D, 'VL0', L.BASE[1] + sf, L.BASE[2] + cf)
        St, Ct, _ = L.mats(D, ds, L.BASE[1] + sf, L.BASE[2] + cf)
        w = np.ones(len(Yv))
        pred = np.stack([wridge(np.c_[Sv, Cv[:, k]], Yv[:, k], w)(np.c_[St, Ct[:, k]])
                         for k in range(len(L.CANDS))], 1)
        named[name] = [recs[k]['structs'][L.CANDS[c]] for k, c in enumerate(pred.argmax(1))]
    named['perfect chooser (ceiling)'] = [recs[k]['structs'][L.CANDS[int(Y[k].argmax())]]
                                          for k in range(len(recs))]
    return named


def run_bp():
    D = {ds: json.load(open(A / f'lofo_tools_bp_{ds}.json'))['recs'] for ds in ['VL0', 'TS0', 'bpnew']}
    groups = {g: v for g, v in L.GROUPS.items()
              if all(f in D['VL0'][0]['seq'] for f in v[0])
              and all(f in D['VL0'][0]['cands']['ufold'] for f in v[1])}
    sets = M.feature_sets(groups)
    SC.PREFIX = 'pred_scored2e'
    best = L.CANDS[int(L.mats(D, 'VL0', [], [])[2].mean(0).argmax())]
    out = {}
    for ds in ['TS0', 'bpnew']:
        T = SC.load([ds])[:len(D[ds])]
        trues = [[tuple(x) for x in r['true_pairs']] for r in T]
        lens = [len(r['seq']) for r in T]
        named = named_bp(D, ds, sets, best)
        kt = knotted_prevalence(trues)
        out[f'bpRNA {ds}'] = {'prevalence': kt,
                              'pseudoknot': {k: knot_row(v, trues) for k, v in named.items()},
                              'by_length': {k: by_length(v, trues, lens) for k, v in named.items()}}
    return out


def run_aii():
    D0 = L.fold_data(L.FAMS[0])
    groups = {g: v for g, v in L.GROUPS.items()
              if all(f in D0[L.FAMS[0]][0]['seq'] for f in v[0])
              and all(f in D0[L.FAMS[0]][0]['cands']['ufold'] for f in v[1])}
    sets = M.feature_sets(groups)
    SC.PREFIX = 'pred_scored2_AII'
    acc, trues_all, lens_all = {}, [], []
    for F in L.FAMS:
        D = L.fold_data(F)
        recs = D[F]
        T = SC.load([f'AII_{F}_test'])[:len(recs)]
        trues = [[tuple(x) for x in r['true_pairs']] for r in T]
        lens = [len(r['seq']) for r in T]
        Y = L.mats(D, F, [], [])[2]
        means = {c: np.mean([L.mats(D, H, [], [])[2][:, k].mean() for H in L.FAMS if H != F])
                 for k, c in enumerate(L.CANDS)}
        best = max(means, key=means.get)
        named = {f'tool: {c}': [r['structs'][c] for r in recs] for c in L.CANDS}
        named['best single tool (chosen on other families)'] = [r['structs'][best] for r in recs]
        for name, ch in M.choices_aii(D, F, sets).items():
            named[name] = [recs[k]['structs'][c] for k, c in enumerate(ch)]
        named['perfect chooser (ceiling)'] = [recs[k]['structs'][L.CANDS[int(Y[k].argmax())]]
                                              for k in range(len(recs))]
        for k, v in named.items():
            acc.setdefault(k, [])
            acc[k] += v
        trues_all += trues
        lens_all += lens
    return {'ArchiveII leave-one-family-out (pooled)' + (' LEAK-FREE' if L.LEAKFREE else ''): {
        'prevalence': knotted_prevalence(trues_all),
        'pseudoknot': {k: knot_row(v, trues_all) for k, v in acc.items()},
        'by_length': {k: by_length(v, trues_all, lens_all) for k, v in acc.items()}}}


def knotted_prevalence(trues):
    k = [len(knotted(t)) for t in trues]
    return {'n_sequences': len(trues),
            'n_with_crossing_pairs': int(sum(1 for x in k if x)),
            'fraction_with_crossing_pairs': float(np.mean([1.0 if x else 0.0 for x in k])),
            'mean_crossing_pairs_per_sequence': float(np.mean(k))}


def main():
    bp, aii = '--bp' in sys.argv, '--aii' in sys.argv
    if not bp and not aii:
        bp = aii = True
    res = {}
    if bp:
        res.update(run_bp())
    if aii:
        res.update(run_aii())
    tag = ('_bp' if bp and not aii else '') + ('_aii' if aii and not bp else '') + ('_lf' if L.LEAKFREE else '')
    json.dump(res, open(A / f'rna_pseudoknot{tag}.json', 'w'), indent=1)
    f = lambda v: 'n/a' if v is None or (isinstance(v, float) and math.isnan(v)) else f'{math.floor(v * 1000) / 1000:.3f}'
    for name, r in res.items():
        p = r['prevalence']
        print(f"\n=== {name}")
        print(f"prevalence: {p['n_with_crossing_pairs']}/{p['n_sequences']} sequences have crossing pairs "
              f"({f(p['fraction_with_crossing_pairs'])}), mean {f(p['mean_crossing_pairs_per_sequence'])} per sequence")
        print(f"\n{'method':52s} {'kSens':>7s} {'kPPV':>7s} {'kF1':>7s} {'detect':>7s} {'falseknot':>10s}")
        for k, v in r['pseudoknot'].items():
            print(f"{k[:52]:52s} {f(v['knotted_Sens']):>7s} {f(v['knotted_PPV']):>7s} {f(v['knotted_F1']):>7s} "
                  f"{f(v['detection_rate']):>7s} {f(v['false_knot_rate']):>10s}")
        labels = [f'{lo}-{hi}' if hi < 10 ** 9 else f'{lo}+' for lo, hi in BINS]
        any_row = next(iter(r['by_length'].values()))
        print(f"\nF1 by length  (n per bin: " +
              ', '.join(f"{lb} = {any_row[lb].get('n', 0)}" for lb in labels) + ')')
        print(f"{'method':52s} " + ' '.join(f'{lb:>9s}' for lb in labels))
        for k, v in r['by_length'].items():
            print(f"{k[:52]:52s} " + ' '.join(
                (f(v[lb]['F1']) if v[lb].get('n') else '-').rjust(9) for lb in labels))
    print('\nwrote', A / f'rna_pseudoknot{tag}.json')


if __name__ == '__main__':
    main()
