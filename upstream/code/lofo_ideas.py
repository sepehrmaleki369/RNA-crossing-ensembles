"""Four ideas, tested under ArchiveII leave-one-family-out (Szikszai et al. 2022 splits). CPU only.
For every held-out family F, everything is chosen on F's validation split (training families) and
reported on F's test split.

Idea 4  ViennaRNA MEA decoding (gamma chosen on validation) as a stronger thermodynamic baseline.
Idea 2  Per-pair probability blending: P = w_ij * P_UFold + (1 - w_ij) * P_Vienna, decoded with a
        maximum-expected-accuracy dynamic programme (nested structures). w_ij is
          const   w0 for every pair
          svd     w0 * c_ij for UFold's pairs, c = calibrated SVD confidence (ours); w0 elsewhere
          mc      the same with MC-dropout confidence
        (w0, gamma) chosen on validation per mode.
Idea 1  Per-sequence choice of predictor among: UFold alone, ViennaRNA MFE, ViennaRNA MEA,
        CParty (no input), raw-prob soft core, best blend. A ridge model per candidate, fitted on
        validation, predicts that candidate's F1 from sequence features (length, UFold confidence,
        Vienna ensemble diversity and MFE frequency, pairwise agreement between candidates, and
        optionally SVD / MC uncertainty); the candidate with the highest predicted F1 is chosen.
        Reported with and without the uncertainty features, plus the perfect-chooser upper bound.
Idea 3  Does SVD predict UFold's wrong pairs beyond its own confidence? Pair-level AUROC on the
        held-out family for raw prob, raw prob + SVD and raw prob + MC (all fitted on training families).
Output: results/analysis/lofo_ideas_<F>.json and lofo_ideas_summary.json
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
from analysis_selection import auroc                          # noqa: E402
from gate_analysis import boot                                # noqa: E402

FAMS = ['telomerase', '23s', 'grp1', '16s', 'RNaseP', 'tmRNA', 'tRNA', 'srp', '5s']
GAMMAS = [1.0, 2.0, 4.0]
W0 = [0.0, 0.3, 0.6, 0.9]
MODES = {'const': None, 'svd': 'rawprob_svd_lr', 'mc': 'rawprob_mc_lr'}
VG = [0.5, 1.0, 2.0, 4.0]                                     # ViennaRNA MEA gammas
MIN_LOOP = 3


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def mea_decode(P, gamma):
    """Nested MEA structure maximising sum(2*gamma*P_ij over pairs) + sum(q_i over unpaired), P upper-triangular."""
    n = P.shape[0]
    q = 1.0 - (P.sum(0) + P.sum(1))
    M = np.zeros((n + 1, n + 1))
    Ch = np.full((n, n), -2, dtype=np.int64)
    M[np.arange(n), np.arange(n)] = q
    for d in range(1, n):
        I = np.arange(0, n - d)
        J = I + d
        K = I[:, None] + np.arange(d)[None, :]
        ev = M[I[:, None], K] + M[K + 1, J[:, None]]
        kb = ev.argmax(1)
        e = ev[np.arange(len(I)), kb]
        if d > MIN_LOOP:
            c = M[I + 1, J - 1] + 2 * gamma * P[I, J]
            c = np.where(P[I, J] > 0, c, -np.inf)
        else:
            c = np.full(len(I), -np.inf)
        take = c >= e
        M[I, J] = np.where(take, c, e)
        Ch[I, J] = np.where(take, -1, K[np.arange(len(I)), kb])
    pairs, st = [], [(0, n - 1)]
    while st:
        i, j = st.pop()
        if i >= j:
            continue
        ch = Ch[i, j]
        if ch == -1:
            pairs.append((i, j))
            st.append((i + 1, j - 1))
        elif ch >= 0:
            st.append((i, ch))
            st.append((ch + 1, j))
    return sorted(pairs)


def work(job):
    """All candidate structures for one sequence."""
    seq, pred, C, beta = job
    import RNA
    L = len(seq)
    fc = RNA.fold_compound(seq)
    mfe_s, mfe_e = fc.mfe()
    fc.exp_params_rescale(mfe_e)
    fc.pf()
    Pv = np.array(fc.bpp())[1:L + 1, 1:L + 1]
    Pv = np.triu(Pv, 1)
    out = {'ufold': [(p[0], p[1]) for p in pred], 'vienna_mfe': parse_db(mfe_s),
           'mfe_freq': float(fc.pr_structure(mfe_s)), 'ens_div': float(fc.mean_bp_distance()) / L}
    for g in VG:
        out[f'vienna_mea_g{g}'] = parse_db(fc.MEA(g)[0])
    out['cparty_noinput'] = cparty_pure(seq)
    sc = RNA.fold_compound(seq)
    for p in pred:
        x = min(max(p[C['raw_prob']], 1e-6), 1 - 1e-6)
        sc.sc_add_bp(p[0] + 1, p[1] + 1, -beta * math.log(x / (1 - x)))
    out['softcore_rawprob'] = parse_db(sc.mfe()[0])
    Pd = np.zeros((L, L))
    for p in pred:
        Pd[p[0], p[1]] = p[C['raw_prob']]
    for mode, col in MODES.items():
        cw = np.ones((L, L))
        if col:
            for p in pred:
                cw[p[0], p[1]] = sig(p[C[col]])
        for w0 in W0:
            W = w0 * cw
            P = W * Pd + (1 - W) * Pv
            for g in GAMMAS:
                out[f'blend_{mode}_w{w0}_g{g}'] = mea_decode(P, g)
    return out


def seq_features(r, cand, C):
    P = r['pred']
    m = (lambda c: float(np.mean([p[C[c]] for p in P])) if P else 0.0)
    f = {'loglen': math.log(len(r['seq'])), 'pairs_per_nt': len(P) / len(r['seq']), 'raw_prob': m('raw_prob'),
         'mfe_freq': cand['mfe_freq'], 'ens_div': cand['ens_div'], 'svd': m('rawprob_svd_lr'), 'mc': m('rawprob_mc_lr')}
    return f


def ridge(X, y, l2=1.0):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[(X - mu) / sd, np.ones(len(X))]
    w = np.linalg.solve(Z.T @ Z + l2 * np.eye(Z.shape[1]), Z.T @ y)
    return lambda A: np.c_[(A - mu) / sd, np.ones(len(A))] @ w


def run_fold(F, pool):
    SC.PREFIX = 'pred_scored2_AII'
    V, T = SC.load([f'AII_{F}_valid']), SC.load([f'AII_{F}_test'])
    C = V[0]['_C']
    beta = json.load(open(A / f'soft_constraints_AII_{F}.json'))['raw prob']['beta, gamma (chosen on VL0)'][0]
    res = {}
    cands, f1 = {}, {}
    for split, recs in [('valid', V), ('test', T)]:
        cands[split] = pool.map(work, [(r['seq'], r['pred'], C, beta) for r in recs])
        Tr = [[tuple(t) for t in r['true_pairs']] for r in recs]
        keys = [k for k in cands[split][0] if k not in ('mfe_freq', 'ens_div')]
        f1[split] = {k: np.array([prf(c[k], t)[2] for c, t in zip(cands[split], Tr)]) for k in keys}
    fv, ft = f1['valid'], f1['test']
    # idea 4: Vienna MEA gamma on validation
    g4 = max(VG, key=lambda g: fv[f'vienna_mea_g{g}'].mean())
    res['vienna_mea_gamma'] = g4
    # idea 2: blend parameters per mode on validation
    best_blend = {}
    for mode in MODES:
        k = max([f'blend_{mode}_w{w}_g{g}' for w in W0 for g in GAMMAS], key=lambda k: fv[k].mean())
        best_blend[mode] = k
    res['blend_chosen'] = best_blend
    # idea 1: per-sequence selector
    base_c = ['ufold', 'vienna_mfe', f'vienna_mea_g{g4}', 'cparty_noinput', 'softcore_rawprob', best_blend['svd']]
    def feats(split, recs, use_unc):
        rows = []
        for r, c in zip(recs, cands[split]):
            s = seq_features(r, c, C)
            names = ['loglen', 'pairs_per_nt', 'raw_prob', 'mfe_freq', 'ens_div'] + (['svd', 'mc'] if use_unc else [])
            agree = [prf(c[a], c[b])[2] for a, b in combinations(base_c, 2)]
            rows.append([s[n] for n in names] + agree)
        return np.array(rows)
    sel = {}
    for use_unc, nm in [(True, 'selector (with SVD/MC features)'), (False, 'selector (no uncertainty features)')]:
        Xv, Xt = feats('valid', V, use_unc), feats('test', T, use_unc)
        pred_t = np.stack([ridge(Xv, fv[c])(Xt) for c in base_c], 1)
        choice = pred_t.argmax(1)
        sel[nm] = np.array([ft[base_c[ch]][n] for n, ch in enumerate(choice)])
        res[f'{nm} choice counts'] = {base_c[i]: int((choice == i).sum()) for i in range(len(base_c))}
    oracle = np.max(np.stack([ft[c] for c in base_c], 1), 1)
    # idea 3: pair-level error detection on the held-out family
    y = np.array([int((p[0], p[1]) in set(map(tuple, r['true_pairs']))) for r in T for p in r['pred']])
    res['pair_auroc_heldout'] = {c: auroc(y, np.array([p[C[c]] for r in T for p in r['pred']]))
                                 for c in ['raw_prob', 'rawprob_svd_lr', 'rawprob_mc_lr', 'rawprob_vienna_helix_lr', 'rawprob_vienna_svd_helix_lr']}
    methods = {'UFold alone': ft['ufold'], 'ViennaRNA MFE': ft['vienna_mfe'], 'ViennaRNA MEA': ft[f'vienna_mea_g{g4}'],
               'CParty (no input)': ft['cparty_noinput'], 'raw-prob soft core': ft['softcore_rawprob'],
               'blend const w': ft[best_blend['const']], 'blend SVD w (ours)': ft[best_blend['svd']], 'blend MC w': ft[best_blend['mc']],
               **sel, 'perfect chooser (upper bound)': oracle}
    res['n_test'] = len(T)
    res['mean_f1'] = {k: float(v.mean()) for k, v in methods.items()}
    ref = ft['vienna_mfe']
    res['vs ViennaRNA MFE'] = {k: {'diff_ci': boot(v, ref), 'win_rate': float((v > ref).mean()), 'loss_rate': float((v < ref).mean())}
                               for k, v in methods.items() if k != 'ViennaRNA MFE'}
    res['blend SVD minus blend const'] = boot(ft[best_blend['svd']], ft[best_blend['const']])
    res['blend SVD minus blend MC'] = boot(ft[best_blend['svd']], ft[best_blend['mc']])
    res['per_seq'] = {k: v.tolist() for k, v in methods.items()}
    json.dump(res, open(A / f'lofo_ideas_{F}.json', 'w'), indent=1)
    return res


def main():
    fams = sys.argv[1:] or FAMS
    with Pool(20) as pool:
        for F in fams:
            r = run_fold(F, pool)
            print(F, 'n', r['n_test'], {k: round(v, 3) for k, v in r['mean_f1'].items()}, flush=True)
    allr = {F: json.load(open(A / f'lofo_ideas_{F}.json')) for F in FAMS if (A / f'lofo_ideas_{F}.json').exists()}
    names = list(next(iter(allr.values()))['mean_f1'])
    fam_avg = {k: float(np.mean([r['mean_f1'][k] for r in allr.values()])) for k in names}
    pooled = {k: float(np.mean([v for r in allr.values() for v in r['per_seq'][k]])) for k in names}
    json.dump({'families': list(allr), 'family_average': fam_avg, 'pooled': pooled}, open(A / 'lofo_ideas_summary.json', 'w'), indent=1)
    f = lambda v: f'{math.floor(v * 1000) / 1000:.3f}'
    print('\nfamily average / pooled over', len(allr), 'families:')
    for k in names:
        print(f'  {k:40s} {f(fam_avg[k])}  {f(pooled[k])}')


if __name__ == '__main__':
    main()
