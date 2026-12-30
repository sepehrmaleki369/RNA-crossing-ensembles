"""Which kind of uncertainty helps choose the right folding tool per sequence? Features (CPU).

ArchiveII leave-one-family-out test sets (UFold model trained without the family). For every test RNA:

Candidates (fixed set; none is built from an uncertainty estimate):
    ufold, vienna_mfe, vienna_mea_g0.5, cparty_noinput, softcore_rawprob (UFold raw probabilities as
    ViennaRNA soft constraints), blend_const_w0.3_g1.0 (constant UFold/ViennaRNA probability blend + MEA),
    rs_mfe / rs_mea / rs_probknot (RNAstructure Fold / MaxExpect / ProbKnot, Turner 2004 parameters),
    cf_mea (CONTRAfold 2.02 MEA, learned parameters)

Pair-probability matrices Q, one per uncertainty source:
    vienna, rs        thermodynamic Boltzmann ensembles (ViennaRNA, RNAstructure)
    cf                CONTRAfold posterior (learned probabilistic model)
    raw               UFold's own probability on its predicted pairs (model confidence)
    svd_s, mc_s       mean over the 20 SVD / MC-dropout perturbed UFold structures (pair kept with its raw
                      probability, else 0) - the perturbation posterior
    svdlr, mclr       per-pair SVD / MC confidence calibrated on the fold's validation split (score_pairs_v2)
Per candidate c: ef1_Q (expected F1 of c under Q), eprec_Q (mean Q over c's pairs), sup_svd / sup_mc
(mean F1 of c vs the perturbed structures), agree_mean (mean F1 vs the other candidates),
logprob_per_nt (ViennaRNA Boltzmann probability of c), pairs_per_nt, f1 (vs the reference).
Per sequence: loglen, gc; mfe_freq; ens_div_Q = sum Q(1-Q) / L; div_svd / div_mc (1 - mean pairwise F1
of the perturbed structures); committee (mean pairwise F1 among candidates); familiarity to the fold's
training set (max and top-5 mean 4-mer cosine similarity, length z-score).
Output: results/analysis/lofo_tools_<F>.json (per sequence: candidate structures, features).
"""

import json
import math
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lofo_cand as LC                                        # noqa: E402
import soft_constraints as SC                                 # noqa: E402
from hfold_pipeline import parse_db, prf                      # noqa: E402
from prep_archiveii import parse_ct as parse_ct_file, SRC     # noqa: E402

ROOT = LC.ROOT
A = LC.A
TOOLS = ROOT / '.tools-env'
ENV = {**os.environ, 'DATAPATH': str(TOOLS / 'share' / 'rnastructure' / 'data_tables')}
KEEP = ['ufold', 'vienna_mfe', 'vienna_mea_g0.5', 'cparty_noinput', 'softcore_rawprob', 'blend_const_w0.3_g1.0']
KMERS = {''.join(k): n for n, k in enumerate(product('ACGU', repeat=4))}


def kmer_vec(seq):
    v = np.zeros(len(KMERS))
    for i in range(len(seq) - 3):
        v[KMERS[seq[i:i + 4]]] += 1
    return v / (np.linalg.norm(v) + 1e-12)


def first_ct(path):
    """Pairs of the first structure in a CT file (RNAstructure may write several)."""
    lines = open(path).read().split('\n')
    n = int(lines[0].split()[0])
    pairs = []
    for l in lines[1:n + 1]:
        f = l.split()
        i, j = int(f[0]) - 1, int(f[4]) - 1
        if j > i:
            pairs.append((i, j))
    return pairs


def run(cmd, cwd):
    subprocess.run(cmd, cwd=cwd, env=ENV, capture_output=True, timeout=1800, check=False)


def rnastructure(seq, d):
    L = len(seq)
    open(f'{d}/s.fa', 'w').write(f'>s\n{seq}\n')
    b = TOOLS / 'bin'
    run([b / 'Fold', 's.fa', 'f.ct', '-m', '1'], d)
    run([b / 'partition', 's.fa', 's.pfs'], d)
    run([b / 'MaxExpect', 's.pfs', 'm.ct', '-s', '1'], d)
    run([b / 'ProbKnot', 's.pfs', 'k.ct'], d)
    run([b / 'ProbabilityPlot', 's.pfs', 'p.txt', '-t'], d)
    st = {}
    for k, f in [('rs_mfe', 'f.ct'), ('rs_mea', 'm.ct'), ('rs_probknot', 'k.ct')]:
        try:
            st[k] = first_ct(f'{d}/{f}')
        except Exception:
            st[k] = []
    Q = np.zeros((L, L))
    try:
        for l in open(f'{d}/p.txt').read().split('\n')[2:]:
            f = l.split()
            if len(f) == 3:
                i, j = int(f[0]) - 1, int(f[1]) - 1
                Q[min(i, j), max(i, j)] = 10 ** (-float(f[2]))
    except Exception:
        pass
    return st, Q


def contrafold(seq, d):
    L = len(seq)
    open(f'{d}/c.fa', 'w').write(f'>c\n{seq}\n')
    run([TOOLS / 'bin' / 'contrafold', 'predict', 'c.fa', '--parens', 'cp.txt', '--posteriors', '0.001', 'cb.txt'], d)
    try:
        s = [l for l in open(f'{d}/cp.txt').read().split('\n') if l and set(l) <= set('.()')][-1]
        st = parse_db(s) if len(s) == L else []
    except Exception:
        st = []
    Q = np.zeros((L, L))
    try:
        for l in open(f'{d}/cb.txt'):
            f = l.split()
            i = int(f[0]) - 1
            for x in f[2:]:
                j, p = x.split(':')
                j = int(j) - 1
                Q[min(i, j), max(i, j)] = float(p)
    except Exception:
        pass
    return st, Q


def sample_q(samples, L):
    M = np.zeros((L, L))
    for s in samples:
        for i, j, p in s:
            M[i, j] += p
    return M / max(len(samples), 1)


def work(job, include_contrafold=True):
    seq, pred, true, C, beta, samples = job
    L = len(seq)
    st_all, ctx = LC.build(seq, pred, C, beta)
    st = {k: st_all[k] for k in KEEP}
    with tempfile.TemporaryDirectory() as d:
        rs_st, Qrs = rnastructure(seq, d)
        if include_contrafold:
            cf_st, Qcf = contrafold(seq, d)
    st.update(rs_st)
    if include_contrafold:
        st['cf_mea'] = cf_st
    st = {k: sorted({(int(min(i, j)), int(max(i, j))) for i, j in v}) for k, v in st.items()}
    Q = {'vienna': ctx['Q']['vienna'], 'rs': Qrs, 'raw': ctx['Q']['raw'],
         'svd_s': sample_q(samples['svd'], L), 'mc_s': sample_q(samples['mc'], L),
         'svdlr': ctx['Q']['svd'], 'mclr': ctx['Q']['mc']}
    if include_contrafold:
        Q['cf'] = Qcf
    if 'ens' in samples:                                       # deep ensemble (bpRNA mode): same recipe
        Q['ens'] = sample_q(samples['ens'], L)
    S = {M: [[(i, j) for i, j, _ in s] for s in ss] for M, ss in samples.items()}
    fc, G = ctx['fc'], ctx['G']
    T = [tuple(t) for t in true]
    cands = {}
    for k, s in st.items():
        e = LC.energy(fc, LC.nested_db(s, L, seq))
        f = {'f1': prf(s, T)[2], 'pairs_per_nt': len(s) / L, 'logprob_per_nt': -(e - G) / (0.61632 * L)}
        for q, M in Q.items():
            v = np.array([M[i, j] for i, j in s]) if s else np.zeros(0)
            tot = float(M.sum())
            f[f'ef1_{q}'] = 2 * float(v.sum()) / (len(s) + tot) if len(s) + tot > 0 else 0.0
            f[f'eprec_{q}'] = float(v.mean()) if len(v) else 0.0
        for M in S:
            f[f'sup_{M}'] = float(np.mean([prf(s, x)[2] for x in S[M]]))
        f['agree_mean'] = float(np.mean([prf(s, st[o])[2] for o in st if o != k]))
        cands[k] = f
    seqf = {'loglen': math.log(L), 'gc': (seq.count('G') + seq.count('C')) / L,
            'mfe_freq': float(fc.pr_structure(parse_and_db(st['vienna_mfe'], L))),
            'committee': float(np.mean([prf(st[a], st[b])[2] for a, b in combinations(st, 2)]))}
    for q, M in Q.items():
        seqf[f'ens_div_{q}'] = float((M * (1 - M)).sum() / L)
    for M, ss in S.items():
        seqf[f'div_{M}'] = 1 - float(np.mean([prf(a, b)[2] for a, b in combinations(ss, 2)]))
    return {'cands': cands, 'seq': seqf, 'structs': {k: [list(p) for p in s] for k, s in st.items()}}


def parse_and_db(pairs, L):
    s = ['.'] * L
    for i, j in pairs:
        s[i], s[j] = '(', ')'
    return ''.join(s)


def train_set(F):
    seqs = []
    for f in sorted((SRC / F / 'train').iterdir()):
        seq, _ = parse_ct_file(f)
        if len(seq) <= 600 and not set(seq) - set('ACGU'):
            seqs.append(seq)
    lens = np.array([len(s) for s in seqs])
    return np.stack([kmer_vec(s) for s in seqs]), (float(lens.mean()), float(lens.std()))


def train_set_bp():
    from predict_pairs import parse_st_all
    seqs = [parse_st_all(f)[0] for f in sorted((ROOT / 'data_raw' / 'bpRNA_dataset' / 'TR0').iterdir())]
    seqs = [x for x in seqs if len(x) <= 600 and not set(x) - set('ACGU')]
    lens = np.array([len(x) for x in seqs])
    return np.stack([kmer_vec(x) for x in seqs]), (float(lens.mean()), float(lens.std()))


def main_bp(dss, nmax):
    """bpRNA mode: UFold trained on TR0; VL0 (selector fitting), TS0 and bpRNA-new (tests)."""
    tag = '_TEST' if nmax else ''
    SC.PREFIX = 'pred_scored2e'
    beta = json.load(open(A / 'soft_constraints.json'))['raw prob']['beta, gamma (chosen on VL0)'][0]
    tv, tl = train_set_bp()
    with ProcessPoolExecutor(12) as pool:
        for ds in dss:
            T = SC.load([ds])
            C = T[0]['_C']
            sm = json.load(open(A / f'struct_samples_bp{tag}_{ds}.json'))
            n = nmax or len(T)
            jobs = [(r['seq'], r['pred'], r['true_pairs'], C, beta, {M: sm[M][k] for M in ('svd', 'mc', 'ens')})
                    for k, r in enumerate(T[:n])]
            out = list(pool.map(work, jobs, chunksize=4))
            for r, o in zip(T[:n], out):
                sims = np.sort(tv @ kmer_vec(r['seq']))[::-1]
                o['seq'].update({'fam_max': float(sims[0]), 'fam_top5': float(sims[:5].mean()),
                                 'len_z': (len(r['seq']) - tl[0]) / (tl[1] + 1e-9)})
            json.dump({'dataset': ds, 'n': n, 'recs': out}, open(A / f'lofo_tools_bp{tag}_{ds}.json', 'w'))
            print(ds, n, 'sequences', flush=True)
    print('exit 0', flush=True)


def main():
    nmax0 = int(next((a[6:] for a in sys.argv[1:] if a.startswith('--max=')), 0))
    if '--bp' in sys.argv:
        return main_bp([a for a in sys.argv[1:] if not a.startswith('--')] or ['VL0', 'TS0', 'bpnew'], nmax0)
    fams = [a for a in sys.argv[1:] if not a.startswith('--')] or LC.FAMS
    nmax = int(next((a[6:] for a in sys.argv[1:] if a.startswith('--max=')), 0))
    tag = '_TEST' if nmax else ''
    SC.PREFIX = 'pred_scored2_AII'
    with ProcessPoolExecutor(12) as pool:
        for F in fams:
            T = SC.load([f'AII_{F}_test'])
            C = T[0]['_C']
            beta = json.load(open(A / f'soft_constraints_AII_{F}.json'))['raw prob']['beta, gamma (chosen on VL0)'][0]
            sm = json.load(open(A / f'struct_samples_{F}.json'))
            tv, tl = train_set(F)
            n = nmax or len(T)
            jobs = [(r['seq'], r['pred'], r['true_pairs'], C, beta, {'svd': sm['svd'][k], 'mc': sm['mc'][k]})
                    for k, r in enumerate(T[:n])]
            out = list(pool.map(work, jobs))
            for r, o in zip(T[:n], out):                      # familiarity to this fold's training set
                sims = np.sort(tv @ kmer_vec(r['seq']))[::-1]
                o['seq'].update({'fam_max': float(sims[0]), 'fam_top5': float(sims[:5].mean()),
                                 'len_z': (len(r['seq']) - tl[0]) / (tl[1] + 1e-9)})
            json.dump({'family': F, 'n': n, 'names': [r.get('name', k) for k, r in enumerate(T[:n])], 'recs': out},
                      open(A / f'lofo_tools{tag}_{F}.json', 'w'))
            print(F, n, 'sequences', flush=True)
    print('exit 0', flush=True)


if __name__ == '__main__':
    main()
