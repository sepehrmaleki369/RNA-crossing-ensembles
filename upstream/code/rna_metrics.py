"""The metrics this field asks for, which we were not reporting. (CPU, ~2 min)

Mathews, "How to Benchmark RNA Secondary Structure Prediction Accuracy", Methods 162-163:60-67, 2019
asks for sensitivity AND PPV (not F1 alone), a stated base-pair scoring rule, and a family-weighted
mean rather than a sequence-weighted one, because ArchiveII is dominated by 5S rRNA (1,283 sequences)
against 23S rRNA (15). This script adds all of that from the structures already stored in
lofo_tools_*.json; nothing is refolded.

Columns:
    PPV          predicted pairs that are correct
    Sens         true pairs that were found
    F1           their harmonic mean, strict exact matching
    F1+-1        same, allowing the +-1 displacement of Mathews, Sabina, Zuker & Turner (JMB 288:911,
                 1999): a pair (i,j) counts if any of (i,j), (i+-1,j), (i,j+-1) is in the other set.
                 The thermodynamic literature allows this by default, deep-learning papers report
                 strict, and the gap is ~2 % F1 - so both are reported side by side.
    MCC          over the L(L-1)/2 possible pairs of each sequence
Rows: every candidate pipeline, the best single tool, the selector under several feature sets, and
the perfect chooser. ArchiveII is reported family-weighted AND pooled; the two differ a lot.

Usage:  python code/rna_metrics.py [--bp] [--aii]
Output: results/analysis/rna_metrics[_bp].json and a printed table.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lofo_unc_ablation as L                                  # noqa: E402
import soft_constraints as SC                                  # noqa: E402
from lofo_nested import wridge                                 # noqa: E402

A = Path(__file__).resolve().parents[1] / 'results' / 'analysis'
DIS = 'Tool disagreement'


def variants(p):
    i, j = p
    return {(i, j), (i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)}


def score(pred, true, L_nt, shift=False):
    P, T = {tuple(x) for x in pred}, {tuple(x) for x in true}
    if shift:
        tp_p = sum(1 for p in P if variants(p) & T)
        tp_t = sum(1 for t in T if variants(t) & P)
    else:
        tp_p = tp_t = len(P & T)
    ppv = tp_p / len(P) if P else (1.0 if not T else 0.0)
    sen = tp_t / len(T) if T else (1.0 if not P else 0.0)
    f1 = 2 * ppv * sen / (ppv + sen) if ppv + sen else 0.0
    tp, fp, fn = tp_p, len(P) - tp_p, len(T) - tp_t
    tn = max(L_nt * (L_nt - 1) / 2 - tp - fp - fn, 0)
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den > 0 else 0.0
    return ppv, sen, f1, mcc


def row(structs, trues, lens):
    """mean of each metric over a set of sequences"""
    s = np.array([score(p, t, n, False) for p, t, n in zip(structs, trues, lens)])
    sh = np.array([score(p, t, n, True)[2] for p, t, n in zip(structs, trues, lens)])
    return {'PPV': float(s[:, 0].mean()), 'Sens': float(s[:, 1].mean()), 'F1': float(s[:, 2].mean()),
            'F1_shift1': float(sh.mean()), 'MCC': float(s[:, 3].mean()), 'n': len(structs)}


def feature_sets(groups):
    base = groups.get(DIS, ([], []))
    allg = (sum((v[0] for v in groups.values()), []), sum((v[1] for v in groups.values()), []))
    return {'selector: no uncertainty': ([], []),
            f'selector: {DIS} alone': base,
            'selector: all uncertainty': allg}


def choices_aii(D, F, sets):
    out = {}
    for name, (sf, cf) in sets.items():
        out[name] = [L.CANDS[k] for k in L.select(D, F, L.BASE[1] + sf, L.BASE[2] + cf)[1]]
    return out


def run_aii():
    D0 = L.fold_data(L.FAMS[0])
    groups = {g: v for g, v in L.GROUPS.items()
              if all(f in D0[L.FAMS[0]][0]['seq'] for f in v[0])
              and all(f in D0[L.FAMS[0]][0]['cands']['ufold'] for f in v[1])}
    sets = feature_sets(groups)
    SC.PREFIX = 'pred_scored2_AII'
    per_fam, pooled_acc = {}, {}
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
        for name, ch in choices_aii(D, F, sets).items():
            named[name] = [recs[k]['structs'][c] for k, c in enumerate(ch)]
        named['perfect chooser (ceiling)'] = [recs[k]['structs'][L.CANDS[int(Y[k].argmax())]]
                                              for k in range(len(recs))]
        per_fam[F] = {k: row(v, trues, lens) for k, v in named.items()}
        for k, v in named.items():
            pooled_acc.setdefault(k, [[], [], []])
            pooled_acc[k][0] += v; pooled_acc[k][1] += trues; pooled_acc[k][2] += lens
    keys = list(per_fam[L.FAMS[0]])
    famw = {k: {m: float(np.mean([per_fam[F][k][m] for F in L.FAMS]))
                for m in ['PPV', 'Sens', 'F1', 'F1_shift1', 'MCC']} for k in keys}
    pooled = {k: row(*pooled_acc[k]) for k in keys}
    return {'scenario': ('ArchiveII leave-one-family-out (Szikszai filtered: 3865 RNAs, 9 families)'
                         + (', LEAK-FREE features' if L.LEAKFREE else '')),
            'family_weighted': famw, 'pooled': pooled, 'per_family': per_fam}


def run_bp():
    D = {ds: json.load(open(A / f'lofo_tools_bp_{ds}.json'))['recs'] for ds in ['VL0', 'TS0', 'bpnew']}
    groups = {g: v for g, v in L.GROUPS.items()
              if all(f in D['VL0'][0]['seq'] for f in v[0])
              and all(f in D['VL0'][0]['cands']['ufold'] for f in v[1])}
    sets = feature_sets(groups)
    SC.PREFIX = 'pred_scored2e'
    best = L.CANDS[int(L.mats(D, 'VL0', [], [])[2].mean(0).argmax())]
    out = {'scenario': 'bpRNA: fitted on VL0, tested on TS0 (familiar) and bpRNA-new (new families)',
           'best_tool_on_VL0': best, 'sets': {}}
    for ds in ['TS0', 'bpnew']:
        recs = D[ds]
        T = SC.load([ds])[:len(recs)]
        trues = [[tuple(x) for x in r['true_pairs']] for r in T]
        lens = [len(r['seq']) for r in T]
        Y = L.mats(D, ds, [], [])[2]
        named = {f'tool: {c}': [r['structs'][c] for r in recs] for c in L.CANDS}
        named['best single tool (chosen on VL0)'] = [r['structs'][best] for r in recs]
        for name, (sf, cf) in sets.items():
            Sv, Cv, Yv = L.mats(D, 'VL0', L.BASE[1] + sf, L.BASE[2] + cf)
            St, Ct, _ = L.mats(D, ds, L.BASE[1] + sf, L.BASE[2] + cf)
            w = np.ones(len(Yv))
            pred = np.stack([wridge(np.c_[Sv, Cv[:, k]], Yv[:, k], w)(np.c_[St, Ct[:, k]])
                             for k in range(len(L.CANDS))], 1)
            named[name] = [recs[k]['structs'][L.CANDS[c]] for k, c in enumerate(pred.argmax(1))]
        named['perfect chooser (ceiling)'] = [recs[k]['structs'][L.CANDS[int(Y[k].argmax())]]
                                              for k in range(len(recs))]
        out['sets'][ds] = {k: row(v, trues, lens) for k, v in named.items()}
    return out


def table(title, rows, cols=('PPV', 'Sens', 'F1', 'F1_shift1', 'MCC')):
    f = lambda v: f'{math.floor(v * 1000) / 1000:.3f}'
    print(f'\n=== {title}')
    print(f"{'method':58s} " + ' '.join(f'{c:>9s}' for c in cols))
    for k, v in rows.items():
        print(f'{k[:58]:58s} ' + ' '.join(f'{f(v[c]):>9s}' for c in cols))


def main():
    bp, aii = '--bp' in sys.argv, '--aii' in sys.argv
    if not bp and not aii:
        bp = aii = True
    res = {}
    if bp:
        res['bpRNA'] = run_bp()
        for ds, rows in res['bpRNA']['sets'].items():
            table(f"bpRNA {ds} (best tool on VL0 = {res['bpRNA']['best_tool_on_VL0']})", rows)
    if aii:
        res['ArchiveII'] = run_aii()
        table('ArchiveII, FAMILY-WEIGHTED (each family counts once - Mathews 2019)',
              res['ArchiveII']['family_weighted'])
        table('ArchiveII, pooled over sequences (dominated by 5S rRNA; shown for contrast)',
              res['ArchiveII']['pooled'])
    name = 'rna_metrics' + ('_bp' if bp and not aii else '') + ('_aii' if aii and not bp else '') + ('_lf' if L.LEAKFREE else '')
    json.dump(res, open(A / f'{name}.json', 'w'), indent=1)
    print('\nwrote', A / f'{name}.json')


if __name__ == '__main__':
    main()
