"""Where do we score low, and why? Per-sequence failure analysis on TS0 and PDB TS1+TS2 (CPU only).

Per sequence: UFold precision / recall / F1 (from pred_scored2_*.json), ViennaRNA MFE F1,
RNA source (bpRNA name: RFAM, CRW = rRNA, SPR = tRNA, tmRNA, RNP = RNase P, SRP; PDB),
length, GC content, true pseudoknot fraction, predicted-to-true pair ratio, and mean pair scores
(raw probability, ours v2). If per_seq_<summary>.json exists, also the folding-tool F1 per sequence.
Output: results/analysis/failure_analysis.json and a printed summary.
"""

import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
HF = ROOT / 'results' / 'hfold'
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hfold_pipeline import parse_db, pk_pairs, prf     # noqa: E402
from analysis_selection import auroc                   # noqa: E402


def mfe_pairs(seq):
    import RNA
    return parse_db(RNA.fold(seq)[0])


def load(ds_list):
    recs = []
    for ds in ds_list:
        d = json.load(open(HF / f'pred_scored2_{ds}.json'))
        C = {c: k for k, c in enumerate(d['columns'])}
        for r in d['records']:
            if set(r['seq']) <= set('ACGU'):
                r['_C'] = C
                recs.append(r)
    return recs


def main():
    summ = sys.argv[1] if len(sys.argv) > 1 else 'hfold_summary_v6.json'
    psf = HF / f'per_seq_{summ}'
    ps = json.load(open(psf)) if psf.exists() else {}
    out = {}
    for ds, parts in [('TS0', ['TS0']), ('PDB_TS1+TS2', ['PDB_TS1', 'PDB_TS2'])]:
        recs = load(parts)
        with Pool(8) as pool:
            mfes = pool.map(mfe_pairs, [r['seq'] for r in recs])
        rows = []
        for r, m in zip(recs, mfes):
            C, P, T = r['_C'], r['pred'], [tuple(t) for t in r['true_pairs']]
            pred = [(p[0], p[1]) for p in P]
            pu, ru, fu = prf(pred, T)
            L = len(r['seq'])
            src = r['name'].split('_')[1] if r['name'].startswith('bpRNA_') else 'PDB'
            rows.append({'name': r['name'], 'src': src, 'L': L, 'gc': (r['seq'].count('G') + r['seq'].count('C')) / L,
                         'n_true': len(T), 'pk_frac': len(pk_pairs(T)) / len(T) if T else 0.0,
                         'pred_over_true': len(pred) / len(T) if T else float('nan'),
                         'ufold_p': pu, 'ufold_r': ru, 'ufold_f1': fu, 'mfe_f1': prf(m, T)[2],
                         'mean_raw_prob': float(np.mean([p[C['raw_prob']] for p in P])) if P else None,
                         'mean_ours': float(np.mean([p[C['rawprob_vienna_svd_helix_lr']] for p in P])) if P else None})
        if ds in ps:
            for tool in ['Spark', 'IHFold']:
                if tool in ps[ds]:
                    assert ps[ds]['names'] == [x['name'] for x in rows]
                    for k in ['pure tool (no input)', 'SVD+rawprob+ViennaRNA-helix (ours v2) + rescue']:
                        for x, v in zip(rows, ps[ds][tool].get(k, [])):
                            x[f'{tool}: {k}'] = v
        out[ds] = rows
    json.dump(out, open(ROOT / 'results' / 'analysis' / 'failure_analysis.json', 'w'), indent=1)

    f = lambda v: '  –  ' if v is None or (isinstance(v, float) and math.isnan(v)) else f'{math.floor(v * 1000) / 1000:.3f}'
    for ds, rows in out.items():
        u = np.array([x['ufold_f1'] for x in rows])
        print(f'\n################ {ds}: {len(rows)} sequences, UFold mean F1 {f(u.mean())}, '
              f'share with F1 < 0.3: {f((u < 0.3).mean())}')
        print('\nBy RNA source:  n | UFold F1 | MFE F1 | UFold P | UFold R | pred/true pairs | PK frac | length')
        for s in sorted({x['src'] for x in rows}, key=lambda s: -sum(x['src'] == s for x in rows)):
            g = [x for x in rows if x['src'] == s]
            m = lambda k: float(np.nanmean([x[k] for x in g]))
            print(f"  {s:6s} {len(g):5d} | {f(m('ufold_f1'))}    | {f(m('mfe_f1'))}  | {f(m('ufold_p'))}   | {f(m('ufold_r'))}   | "
                  f"{f(m('pred_over_true'))}           | {f(m('pk_frac'))}   | {int(m('L'))}")
        print('\nBy length:      n | UFold F1 | MFE F1 | share F1<0.3')
        for lo, hi in [(0, 80), (80, 150), (150, 300), (300, 10 ** 6)]:
            g = [x for x in rows if lo <= x['L'] < hi]
            if g:
                uu = np.array([x['ufold_f1'] for x in g])
                print(f"  {lo:4d}-{hi if hi < 10 ** 6 else 'max':>4} {len(g):5d} | {f(uu.mean())}    | {f(np.mean([x['mfe_f1'] for x in g]))}  | {f((uu < 0.3).mean())}")
        low = [x for x in rows if x['ufold_f1'] < 0.3]
        hi = [x for x in rows if x['ufold_f1'] >= 0.3]
        print(f'\nLow (F1<0.3, n={len(low)}) vs rest (n={len(hi)}):')
        for k in ['ufold_p', 'ufold_r', 'pred_over_true', 'mfe_f1', 'pk_frac', 'gc', 'L', 'mean_raw_prob', 'mean_ours']:
            a = [x[k] for x in low if x[k] is not None]
            b = [x[k] for x in hi if x[k] is not None]
            print(f"  {k:15s} low {f(float(np.nanmean(a))) if a else '–'}  rest {f(float(np.nanmean(b))) if b else '–'}")
        print('  share of low cases where ViennaRNA MFE beats UFold:', f(np.mean([x['mfe_f1'] > x['ufold_f1'] for x in low])) if low else '–')
        y = np.array([int(x['ufold_f1'] < 0.3) for x in rows])
        for k in ['mean_raw_prob', 'mean_ours']:
            sc = np.array([-(x[k] if x[k] is not None else 0) for x in rows])
            print(f'  AUROC of low {k} for flagging F1<0.3 sequences: {f(auroc(y, sc))}')
        print('  Spearman(UFold F1, MFE F1):', f(spearmanr(u, [x['mfe_f1'] for x in rows])[0]))
        for k in [k for k in rows[0] if ':' in k]:
            t = np.array([x[k] for x in rows])
            print(f'  {k}: mean {f(t.mean())}; on low-UFold cases {f(np.mean([x[k] for x in low])) if low else "–"} '
                  f'(UFold there {f(np.mean([x["ufold_f1"] for x in low])) if low else "–"}); beats UFold on {f((t > u).mean())} of sequences')


if __name__ == '__main__':
    main()
