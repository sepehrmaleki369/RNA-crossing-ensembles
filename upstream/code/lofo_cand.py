"""Structure-level uncertainty for the per-sequence selector on ArchiveII leave-family-out. CPU only.

lofo_nested.py showed the selector beats ViennaRNA MEA, but its uncertainty features were sequence
averages over UFold's pairs, the same for every candidate. Here each candidate structure s gets its
own features, so uncertainty can say which candidate to trust:
    n_pairs/L, ViennaRNA free energy per nt, log Boltzmann probability per nt,
    expected F1 of s under a pair-probability matrix Q (ViennaRNA bpp, UFold raw prob,
    SVD-calibrated UFold prob, MC-calibrated UFold prob):  EF1 = 2 sum_{ij in s} Q_ij / (|s| + sum Q)
    mean Q over s's pairs (expected precision)
Output: results/analysis/lofo_cand_<F>.json (per-sequence F1 and features of each candidate)
"""

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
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
BLENDS = [('const', 0.2, 1.0), ('const', 0.3, 1.0), ('raw', 0.2, 1.0), ('raw', 0.3, 1.0),
          ('svd', 0.3, 1.0), ('svd', 0.45, 2.0), ('mc', 0.3, 1.0), ('mc', 0.45, 2.0)]
MODES = {'const': None, 'svd': 'rawprob_svd_lr', 'mc': 'rawprob_mc_lr', 'raw': 'raw_prob'}


CANON = {'AU', 'UA', 'GC', 'CG', 'GU', 'UG'}


def nested_db(pairs, L, seq):
    """Dot-bracket of a crossing-free subset (greedy by span) of canonical pairs with hairpin >= 3,
    for ViennaRNA energy evaluation (eval_structure segfaults on hairpins shorter than 3)."""
    s, used = ['.'] * L, []
    for i, j in sorted(pairs, key=lambda p: p[1] - p[0]):
        if j - i < 4 or seq[i] + seq[j] not in CANON:
            continue
        if all(not (a < i < b < j or i < a < j < b) for a, b in used):
            used.append((i, j))
            s[i], s[j] = '(', ')'
    return ''.join(s)


def energy(fc, db):
    """Free energy of db as the sum over its top-level domains (exact with the default dangles=2,
    whose exterior-loop terms are additive per branch). Whole-structure eval_structure segfaults on
    some long ArchiveII structures, while each domain alone evaluates fine."""
    L, e, depth, a = len(db), 0.0, 0, 0
    for i, c in enumerate(db):
        if c == '(':
            a = i if depth == 0 else a
            depth += 1
        elif c == ')':
            depth -= 1
            if depth == 0:
                e += fc.eval_structure('.' * a + db[a:i + 1] + '.' * (L - i - 1))
    return e


def build(seq, pred, C, beta):
    """The 13 candidate structures plus what featurize() needs (fold compound, ensemble energy, Q matrices)."""
    import RNA
    L = len(seq)
    fc = RNA.fold_compound(seq)
    mfe_s, mfe_e = fc.mfe()
    fc.exp_params_rescale(mfe_e)
    _, G = fc.pf()
    Pv = np.triu(np.array(fc.bpp())[1:L + 1, 1:L + 1], 1)
    st = {'ufold': [(p[0], p[1]) for p in pred], 'vienna_mfe': parse_db(mfe_s),
          'vienna_mea_g0.5': parse_db(fc.MEA(0.5)[0]), 'cparty_noinput': cparty_pure(seq)}
    sc = RNA.fold_compound(seq)
    for p in pred:
        x = min(max(p[C['raw_prob']], 1e-6), 1 - 1e-6)
        sc.sc_add_bp(p[0] + 1, p[1] + 1, -beta * math.log(x / (1 - x)))
    st['softcore_rawprob'] = parse_db(sc.mfe()[0])
    Q = {'vienna': Pv}
    for nm, col in [('raw', 'raw_prob'), ('svd', 'rawprob_svd_lr'), ('mc', 'rawprob_mc_lr')]:
        M = np.zeros((L, L))
        for p in pred:
            M[p[0], p[1]] = p[C[col]] if col == 'raw_prob' else sig(p[C[col]])
        Q[nm] = M
    for mode, w0, g in BLENDS:
        cw = Q[mode] if MODES[mode] else np.ones((L, L))
        W = w0 * np.where(Q['raw'] > 0, cw, 1.0) if MODES[mode] else w0 * cw
        st[f'blend_{mode}_w{w0}_g{g}'] = mea_decode(W * Q['raw'] + (1 - W) * Pv, g)
    return st, {'seq': seq, 'L': L, 'fc': fc, 'G': G, 'Q': Q}


def featurize(st, ctx, true, ref_keys=None):
    """Per-candidate features; agree_mean is the mean F1 vs the candidates in ref_keys (default: all others)."""
    seq, L, fc, G, Q = ctx['seq'], ctx['L'], ctx['fc'], ctx['G'], ctx['Q']
    T = [tuple(t) for t in true]
    ref_keys = ref_keys or list(st)
    out = {}
    for k, s in st.items():
        s = [tuple(p) for p in s]
        e = energy(fc, nested_db(s, L, seq))
        f = {'f1': prf(s, T)[2], 'pairs_per_nt': len(s) / L, 'dG_per_nt': e / L,
             'logprob_per_nt': -(e - G) / (0.61632 * L)}
        for q, M in Q.items():
            v = np.array([M[min(i, j), max(i, j)] for i, j in s]) if s else np.zeros(0)
            tot = float(M.sum())
            f[f'ef1_{q}'] = 2 * float(v.sum()) / (len(s) + tot) if len(s) + tot > 0 else 0.0
            f[f'eprec_{q}'] = float(v.mean()) if len(v) else 0.0
            f[f'num_{q}'], f[f'tot_{q}'] = float(v.sum()), tot      # lets any mixture of Q be scored later
        f['agree_mean'] = float(np.mean([prf(s, st[o])[2] for o in ref_keys if o != k]))   # consensus
        out[k] = f
    return out


def work(job):
    seq, pred, true, C, beta = job
    st, ctx = build(seq, pred, C, beta)
    return featurize(st, ctx, true)


def main():
    fams = sys.argv[1:] or FAMS
    SC.PREFIX = 'pred_scored2_AII'
    # ProcessPoolExecutor raises BrokenProcessPool if a worker dies (multiprocessing.Pool would hang forever)
    with ProcessPoolExecutor(12) as pool:
        for F in fams:
            T = SC.load([f'AII_{F}_test'])
            C = T[0]['_C']
            beta = json.load(open(A / f'soft_constraints_AII_{F}.json'))['raw prob']['beta, gamma (chosen on VL0)'][0]
            out = list(pool.map(work, [(r['seq'], r['pred'], r['true_pairs'], C, beta) for r in T]))
            json.dump({'family': F, 'n': len(T), 'cands': out}, open(A / f'lofo_cand_{F}.json', 'w'))
            print(F, len(T), 'sequences', flush=True)
    print('exit 0', flush=True)


if __name__ == '__main__':
    main()
