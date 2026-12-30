"""Is an uncertainty signal usable to tell good RNA predictions from bad ones? (CPU, ~1 min)

Two questions, both on results already computed (lofo_tools_*.json + pred_scored2e_*.json); nothing is refolded.

A. Sequence level - selective prediction.  For every per-sequence uncertainty signal, how well does it
   order sequences by how wrong the prediction is?  Reported per signal and per target structure:
     rho        Spearman(signal, 1 - F1).  Positive = more uncertainty where the prediction is worse.
     RUI_Hu     (1 + rho) / 2, the "awareness" component of the RNA Uncertainty Index of Shifu
                (Galvez & Vicens, bioRxiv 2026, doi 10.64898/2026.07.15.738762).
     ST_AUC     their selective-trust area: micro-F1 over the most confident fraction c, averaged over c.
     AURC       area under the risk-coverage curve, risk = 1 - macro F1 (the selective-prediction
                convention; AURC and ST_AUC answer the same question with different averaging).
     AUROC      flagging a bad prediction, bad = F1 < 0.5.
   Targets: the UFold structure (comparable with Shifu, which rates UFold "fragile and blind") and,
   where a selector choice is supplied, the selected structure.

B. Pair level - calibration.  When a score says 0.9, is the pair right 9 times in 10?  Reliability
   table, ECE (15 equal-width bins), and Brier score for the UFold probability and the ViennaRNA base
   pair probability, over the pairs UFold predicts (so this is calibration of the pairs it reports, not
   of every possible pair).  Temperature is fitted on VL0 and applied unchanged to the test sets.

Usage:  python code/rna_reliability.py [--bp] [--aii] [--out NAME]
Output: results/analysis/rna_reliability[_<name>].json and a printed table.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import soft_constraints as SC                                   # noqa: E402
from hfold_pipeline import prf                                  # noqa: E402

A = Path(__file__).resolve().parents[1] / 'results' / 'analysis'
FAMS = ['telomerase', '23s', 'grp1', '16s', 'RNaseP', 'tmRNA', 'tRNA', 'srp', '5s']
BP = ['VL0', 'TS0', 'bpnew']
# Per-sequence signals, grouped the same way as lofo_unc_ablation.py.  A signal is skipped when absent.
SIGNALS = {
    'UFold probability (dispersion)': 'ens_div_raw',
    'SVD perturbation (matrix)': 'ens_div_svd_s',
    'SVD perturbation (structures differ)': 'div_svd',
    'MC dropout (matrix)': 'ens_div_mc_s',
    'MC dropout (structures differ)': 'div_mc',
    'Deep ensemble (matrix)': 'ens_div_ens',
    'Deep ensemble (structures differ)': 'div_ens',
    'Thermodynamic: ViennaRNA': 'ens_div_vienna',
    'Thermodynamic: RNAstructure': 'ens_div_rs',
    'Thermodynamic: MFE frequency': 'mfe_freq',
    'Tool disagreement': 'committee',
    'Distance to training data (4-mer)': 'fam_max',
}
# Signals where a LARGER value means MORE confident, so the sign is flipped before use.
HIGHER_IS_CONFIDENT = {'mfe_freq', 'committee', 'fam_max'}
GRID = np.arange(0.05, 1.0001, 0.05)


def spearman(x, y):
    n = len(x)
    if n < 3:
        return float('nan')
    rx, ry = _rank(np.asarray(x, float)), _rank(np.asarray(y, float))
    sx, sy = rx.std(), ry.std()
    return float(((rx - rx.mean()) * (ry - ry.mean())).mean() / (sx * sy)) if sx > 0 and sy > 0 else float('nan')


def _rank(a):
    order = a.argsort()
    r = np.empty(len(a), float)
    r[order] = np.arange(len(a), dtype=float)
    # average ties so constant signals do not look informative
    _, start, cnt = np.unique(a[order], return_index=True, return_counts=True)
    for s, c in zip(start, cnt):
        if c > 1:
            r[order[s:s + c]] = r[order[s:s + c]].mean()
    return r


def auroc(score, bad):
    """P(score of a bad case > score of a good case), ties counted as half."""
    bad = np.asarray(bad, bool)
    if bad.all() or not bad.any():
        return float('nan')
    r = _rank(np.asarray(score, float)) + 1.0
    nb, ng = int(bad.sum()), int((~bad).sum())
    return float((r[bad].sum() - nb * (nb + 1) / 2) / (nb * ng))


def selective(unc, f1, tpfpfn=None):
    """Risk-coverage summaries. unc: higher = less confident. Sequences are taken most-confident first."""
    o = np.argsort(np.asarray(unc, float), kind='stable')
    f1s = np.asarray(f1, float)[o]
    n = len(f1s)
    macro = np.cumsum(f1s) / np.arange(1, n + 1)
    aurc = float(np.mean([1 - macro[max(0, int(round(c * n)) - 1)] for c in GRID]))
    if tpfpfn is None:
        st = float(np.mean([macro[max(0, int(round(c * n)) - 1)] for c in GRID]))
    else:
        t = np.asarray(tpfpfn, float)[o]
        ct = np.cumsum(t, 0)
        mic = 2 * ct[:, 0] / np.maximum(2 * ct[:, 0] + ct[:, 1] + ct[:, 2], 1e-9)
        st = float(np.mean([mic[max(0, int(round(c * n)) - 1)] for c in GRID]))
    return aurc, st


def counts(pred, true):
    p, t = set(map(tuple, pred)), set(map(tuple, true))
    tp = len(p & t)
    return [tp, len(p) - tp, len(t) - tp]


def section_a(name, recs, truepairs, choices=None):
    """recs: lofo_tools records (seq features, per-candidate f1, structs). truepairs: aligned truth."""
    targets = {'UFold': [r['cands']['ufold']['f1'] for r in recs]}
    tcounts = {'UFold': [counts(r['structs']['ufold'], t) for r, t in zip(recs, truepairs)]}
    for cname, ch in (choices or {}).items():
        targets[cname] = [recs[k]['cands'][c]['f1'] for k, c in enumerate(ch)]
        tcounts[cname] = [counts(recs[k]['structs'][c], truepairs[k]) for k, c in enumerate(ch)]
    out = {}
    for tname, f1 in targets.items():
        f1 = np.asarray(f1, float)
        err, bad = 1 - f1, f1 < 0.5
        rows = {}
        for label, key in SIGNALS.items():
            if key not in recs[0]['seq']:
                continue
            raw = np.array([r['seq'][key] for r in recs], float)
            if not np.isfinite(raw).all() or raw.std() == 0:
                continue
            unc = -raw if key in HIGHER_IS_CONFIDENT else raw
            rho = spearman(unc, err)
            aurc, st = selective(unc, f1, tcounts[tname])
            rows[label] = {'rho_vs_error': rho, 'RUI_Hu': (1 + rho) / 2 if rho == rho else float('nan'),
                           'ST_AUC': st, 'AURC': aurc, 'AUROC_bad': auroc(unc, bad)}
        # references: a perfect ordering and a random one
        aurc_o, st_o = selective(-f1, f1, tcounts[tname])
        rng = np.random.default_rng(0)
        rnd = np.mean([selective(rng.random(len(f1)), f1, tcounts[tname])[0] for _ in range(20)])
        rows['-- perfect ordering (ceiling)'] = {'rho_vs_error': 1.0, 'RUI_Hu': 1.0, 'ST_AUC': st_o,
                                                 'AURC': aurc_o, 'AUROC_bad': 1.0}
        rows['-- random ordering'] = {'rho_vs_error': 0.0, 'RUI_Hu': 0.5, 'ST_AUC': float(f1.mean()),
                                      'AURC': float(rnd), 'AUROC_bad': 0.5}
        out[tname] = {'n': len(f1), 'mean_F1': float(f1.mean()), 'signals': rows}
    return {name: out}


def ece(p, y, bins=15):
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    e, tab = 0.0, []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b) if b < 1 else (p >= a) & (p <= b)
        if not m.any():
            continue
        conf, acc = float(p[m].mean()), float(y[m].mean())
        e += m.mean() * abs(conf - acc)
        tab.append({'bin': [round(a, 3), round(b, 3)], 'n': int(m.sum()), 'mean_score': conf, 'fraction_correct': acc})
    return float(e), tab


def fit_temperature(p, y):
    """Scale logits by 1/T; T chosen by grid search on the negative log likelihood."""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    z, y = np.log(p / (1 - p)), np.asarray(y, float)
    best = (None, np.inf)
    for T in np.exp(np.linspace(math.log(0.1), math.log(200.0), 241)):
        q = 1 / (1 + np.exp(-z / T))
        nll = -np.mean(y * np.log(np.clip(q, 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - q, 1e-9, 1)))
        if nll < best[1]:
            best = (float(T), float(nll))
    return best[0]


def apply_T(p, T):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-np.log(p / (1 - p)) / T))


def section_b(dss):
    SC.PREFIX = 'pred_scored2e'
    data = {}
    for ds in dss:
        recs = SC.load([ds])
        C = recs[0]['_C']
        cols = {'UFold probability': C['raw_prob'], 'ViennaRNA pair probability': C['vienna']}
        y, S = [], {k: [] for k in cols}
        for r in recs:
            t = {tuple(x) for x in r['true_pairs']}
            for p in r['pred']:
                y.append(1.0 if (int(p[0]), int(p[1])) in t else 0.0)
                for k, c in cols.items():
                    S[k].append(p[c])
        data[ds] = {'y': np.array(y), 'S': {k: np.array(v, float) for k, v in S.items()}}
    out = {}
    for ds, d in data.items():
        out[ds] = {'n_pairs': int(len(d['y'])), 'fraction_correct': float(d['y'].mean()), 'scores': {}}
        for k, s in d['S'].items():
            s = np.clip(s, 0, 1)
            e, tab = ece(s, d['y'])
            row = {'ECE': e, 'Brier': float(np.mean((s - d['y']) ** 2)),
                   'AUROC_pair_correct': auroc(-s, d['y'] < 0.5), 'reliability': tab}
            if 'VL0' in data and ds != 'VL0':
                T = fit_temperature(np.clip(data['VL0']['S'][k], 0, 1), data['VL0']['y'])
                q = apply_T(s, T)
                row['temperature_from_VL0'] = T
                row['ECE_after_temperature'] = ece(q, d['y'])[0]
                row['Brier_after_temperature'] = float(np.mean((q - d['y']) ** 2))
                # how much of the remaining miscalibration is transfer loss rather than a limit of scaling
                To = fit_temperature(s, d['y'])
                row['temperature_fitted_on_this_set'] = To
                row['ECE_with_own_temperature'] = ece(apply_T(s, To), d['y'])[0]
            out[ds]['scores'][k] = row
    return out


def main():
    want_bp, want_aii = '--bp' in sys.argv, '--aii' in sys.argv
    if not want_bp and not want_aii:
        want_bp = want_aii = True
    res = {'A_selective_prediction': {}, 'B_calibration': {}}
    if want_bp:
        SC.PREFIX = 'pred_scored2e'
        for ds in BP:
            f = A / f'lofo_tools_bp_{ds}.json'
            if not f.exists():
                print('missing', f.name)
                continue
            recs = json.load(open(f))['recs']
            true = [[tuple(x) for x in r['true_pairs']] for r in SC.load([ds])][:len(recs)]
            res['A_selective_prediction'].update(section_a(f'bpRNA {ds}', recs, true))
        res['B_calibration'] = section_b([d for d in BP if (A / f'lofo_tools_bp_{d}.json').exists()])
    if want_aii:
        SC.PREFIX = 'pred_scored2_AII'
        recs, true = [], []
        for F in FAMS:
            f = A / f'lofo_tools_{F}.json'
            if not f.exists():
                continue
            rr = json.load(open(f))['recs']
            recs += rr
            true += [[tuple(x) for x in r['true_pairs']] for r in SC.load([f'AII_{F}_test'])][:len(rr)]
        if recs:
            res['A_selective_prediction'].update(section_a('ArchiveII (all families pooled)', recs, true))
    name = next((a.split('=', 1)[1] for a in sys.argv if a.startswith('--out=')), '')
    json.dump(res, open(A / f'rna_reliability{"_" + name if name else ""}.json', 'w'), indent=1)
    g = lambda v: 'n/a' if v != v else f'{math.floor(v * 1000) / 1000:.3f}'
    for dsname, byt in res['A_selective_prediction'].items():
        for tname, d in byt.items():
            print(f"\n=== A. {dsname} | structure scored: {tname} | n={d['n']} mean F1 {g(d['mean_F1'])}")
            print(f"{'uncertainty signal':40s} {'rho':>6s} {'RUI_Hu':>7s} {'ST_AUC':>7s} {'AURC':>6s} {'AUROC_bad':>9s}")
            for k, v in sorted(d['signals'].items(), key=lambda kv: -(kv[1]['AUROC_bad'] if kv[1]['AUROC_bad'] == kv[1]['AUROC_bad'] else -1)):
                print(f"{k[:40]:40s} {g(v['rho_vs_error']):>6s} {g(v['RUI_Hu']):>7s} {g(v['ST_AUC']):>7s} "
                      f"{g(v['AURC']):>6s} {g(v['AUROC_bad']):>9s}")
    for ds, d in res['B_calibration'].items():
        print(f"\n=== B. calibration on {ds}: {d['n_pairs']} predicted pairs, {g(d['fraction_correct'])} of them correct")
        for k, v in d['scores'].items():
            extra = ''
            if 'ECE_after_temperature' in v:
                extra = (f"   after temperature {v['temperature_from_VL0']:.2f} (fitted on VL0): "
                         f"ECE {g(v['ECE_after_temperature'])} Brier {g(v['Brier_after_temperature'])}")
            print(f"  {k:30s} ECE {g(v['ECE'])}  Brier {g(v['Brier'])}  AUROC(pair correct) {g(v['AUROC_pair_correct'])}{extra}")
    print('\nwrote', A / f'rna_reliability{"_" + name if name else ""}.json')


if __name__ == '__main__':
    main()
