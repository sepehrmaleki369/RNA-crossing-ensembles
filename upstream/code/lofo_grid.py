"""Per-sequence F1 of every candidate configuration on each ArchiveII held-out family (test split),
for nested leave-family-out tuning (lofo_nested.py). CPU only.

Each fold's predictions come from the UFold model trained WITHOUT that family, so these are
out-of-family results. Configurations:
    UFold alone, ViennaRNA MFE, ViennaRNA MEA (gamma in GV), CParty (no input), raw-prob soft core
    blends P = w_ij P_UFold + (1 - w_ij) P_Vienna, decoded by MEA (gamma in GB):
        mode const (w_ij = w0), svd / mc / raw (w_ij = w0 * c_ij on UFold pairs, c = SVD / MC calibrated
        confidence or raw probability; w0 elsewhere), w0 in W0
Plus sequence features for the selector. Output: results/analysis/lofo_grid_<F>.json
"""

import json
import math
import sys
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / 'results' / 'analysis'
sys.path.insert(0, str(Path(__file__).resolve().parent))
import soft_constraints as SC                                 # noqa: E402
from hfold_pipeline import parse_db, prf                      # noqa: E402
from cparty_baselines import pure as cparty_pure              # noqa: E402
from lofo_ideas import mea_decode, sig                        # noqa: E402

FAMS = ['telomerase', '23s', 'grp1', '16s', 'RNaseP', 'tmRNA', 'tRNA', 'srp', '5s']
GV = [0.25, 0.5, 1.0, 2.0, 4.0]
GB = [0.25, 0.5, 1.0, 2.0]
W0 = [0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.75, 0.9]
MODES = {'const': None, 'svd': 'rawprob_svd_lr', 'mc': 'rawprob_mc_lr', 'raw': 'raw_prob'}
AGREE = ['ufold', 'vienna_mfe', 'vienna_mea_g0.5', 'cparty_noinput', 'softcore_rawprob']


def work(job):
    seq, pred, true, C, beta = job
    import RNA
    L = len(seq)
    T = [tuple(t) for t in true]
    fc = RNA.fold_compound(seq)
    mfe_s, mfe_e = fc.mfe()
    fc.exp_params_rescale(mfe_e)
    fc.pf()
    Pv = np.triu(np.array(fc.bpp())[1:L + 1, 1:L + 1], 1)
    st = {'ufold': [(p[0], p[1]) for p in pred], 'vienna_mfe': parse_db(mfe_s), 'cparty_noinput': cparty_pure(seq)}
    for g in GV:
        st[f'vienna_mea_g{g}'] = parse_db(fc.MEA(g)[0])
    sc = RNA.fold_compound(seq)
    for p in pred:
        x = min(max(p[C['raw_prob']], 1e-6), 1 - 1e-6)
        sc.sc_add_bp(p[0] + 1, p[1] + 1, -beta * math.log(x / (1 - x)))
    st['softcore_rawprob'] = parse_db(sc.mfe()[0])
    f1 = {k: prf(v, T)[2] for k, v in st.items()}
    Pd = np.zeros((L, L))
    for p in pred:
        Pd[p[0], p[1]] = p[C['raw_prob']]
    for mode, col in MODES.items():
        cw = np.ones((L, L))
        if col:
            for p in pred:
                cw[p[0], p[1]] = sig(p[C[col]]) if col != 'raw_prob' else p[C[col]]
        for w0 in W0:
            if w0 == 0 and mode != 'const':
                continue                                       # identical to const w0=0
            W = w0 * cw
            P = W * Pd + (1 - W) * Pv
            for g in GB:
                f1[f'blend_{mode}_w{w0}_g{g}'] = prf(mea_decode(P, g), T)[2]
    m = (lambda c: float(np.mean([p[C[c]] for p in pred])) if pred else 0.0)
    feats = {'loglen': math.log(L), 'pairs_per_nt': len(pred) / L, 'raw_prob': m('raw_prob'),
             'svd': m('rawprob_svd_lr'), 'mc': m('rawprob_mc_lr'), 'mfe_freq': float(fc.pr_structure(mfe_s)),
             'ens_div': float(fc.mean_bp_distance()) / L}
    for a, b in combinations(AGREE, 2):
        feats[f'agree_{a}_{b}'] = prf(st[a], st[b])[2]
    return f1, feats


def main():
    fams = sys.argv[1:] or FAMS
    SC.PREFIX = 'pred_scored2_AII'
    with Pool(22) as pool:
        for F in fams:
            T = SC.load([f'AII_{F}_test'])
            C = T[0]['_C']
            beta = json.load(open(A / f'soft_constraints_AII_{F}.json'))['raw prob']['beta, gamma (chosen on VL0)'][0]
            out = pool.map(work, [(r['seq'], r['pred'], r['true_pairs'], C, beta) for r in T])
            keys = list(out[0][0])
            json.dump({'family': F, 'n': len(T), 'configs': {k: [o[0][k] for o in out] for k in keys},
                       'features': [o[1] for o in out]}, open(A / f'lofo_grid_{F}.json', 'w'))
            print(F, len(T), 'sequences,', len(keys), 'configs', flush=True)


if __name__ == '__main__':
    main()
