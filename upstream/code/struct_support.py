"""Structure-level uncertainty from perturbed-model structure samples (CPU). Needs struct_samples_<F>.json.

For method M in {svd, mc} and its N perturbed UFold predictions (pairs + raw probability):
    S_s   the perturbed network's own structure (post-processed pairs, as UFold alone)
    B_s   that sample blended with ViennaRNA and MEA-decoded: P = w Pd_s + (1 - w) P_Vienna,
          w = 0.3, gamma = 1.0 (the constant blend chosen by nested tuning on 8 of 9 folds)
New candidates:  M_centroid = MEA decode of w mean_s(Pd_s) + (1 - w) P_Vienna
                 M_medoid   = the B_s with the highest mean F1 to the other B_s
New per-candidate features:  sup_M_ufold = mean_s F1(c, S_s),  sup_M_blend = mean_s F1(c, B_s)
(how strongly the perturbed models support the candidate). All lofo_cand.py features are kept;
agree_mean stays relative to the 13 original candidates.
Output: results/analysis/lofo_support_<F>.json
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lofo_cand as LC                                        # noqa: E402
import soft_constraints as SC                                 # noqa: E402
from hfold_pipeline import prf                                # noqa: E402
from lofo_ideas import mea_decode                             # noqa: E402

A = LC.A
W, GAMMA = 0.3, 1.0


def work(job):
    seq, pred, true, C, beta, samples = job
    st, ctx = LC.build(seq, pred, C, beta)
    base = list(st)
    L, Pv = ctx['L'], ctx['Q']['vienna']
    S, B = {}, {}
    for M, ss in samples.items():
        S[M] = [[(i, j) for i, j, _ in s] for s in ss]
        mats = []
        for s in ss:
            Pd = np.zeros((L, L))
            for i, j, p in s:
                Pd[i, j] = p
            mats.append(Pd)
        B[M] = [mea_decode(W * Pd + (1 - W) * Pv, GAMMA) for Pd in mats]
        st[f'{M}_centroid'] = mea_decode(W * np.mean(mats, 0) + (1 - W) * Pv, GAMMA)
        agree = [np.mean([prf(b, o)[2] for o in B[M] if o is not b]) for b in B[M]]
        st[f'{M}_medoid'] = B[M][int(np.argmax(agree))]
    out = LC.featurize(st, ctx, true, ref_keys=base)
    for k, s in st.items():
        for M in samples:
            out[k][f'sup_{M}_ufold'] = float(np.mean([prf(s, x)[2] for x in S[M]]))
            out[k][f'sup_{M}_blend'] = float(np.mean([prf(s, x)[2] for x in B[M]]))
    return out


def main():
    tag = next((x[6:] for x in sys.argv[1:] if x.startswith('--tag=')), '')
    fams = [x for x in sys.argv[1:] if not x.startswith('--')] or LC.FAMS
    SC.PREFIX = 'pred_scored2_AII'
    with ProcessPoolExecutor(12) as pool:
        for F in fams:
            T = SC.load([f'AII_{F}_test'])
            C = T[0]['_C']
            beta = json.load(open(A / f'soft_constraints_AII_{F}.json'))['raw prob']['beta, gamma (chosen on VL0)'][0]
            sm = json.load(open(A / f'struct_samples{tag}_{F}.json'))
            jobs = [(r['seq'], r['pred'], r['true_pairs'], C, beta, {'svd': sm['svd'][n], 'mc': sm['mc'][n]})
                    for n, r in enumerate(T)]
            out = list(pool.map(work, jobs))
            json.dump({'family': F, 'n': len(T), 'cands': out}, open(A / f'lofo_support{tag}_{F}.json', 'w'))
            print(F + tag, len(T), 'sequences', flush=True)
    print('exit 0', flush=True)


if __name__ == '__main__':
    main()
