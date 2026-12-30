"""Replace the 4-mer familiarity feature with real local-alignment identity.  (CPU, ~20 min)

Why: `fam_max` (max 4-mer cosine similarity to a training sequence) runs BACKWARDS as a confidence signal
-- AUROC ~0.38 on every set, i.e. sequences that look MORE like training data get WORSE predictions. A
4-mer bag ignores order, so it mostly measures base composition, and GC-rich sequences are both
compositionally distinctive and harder to fold. The measure this field actually uses for homology is
local-alignment identity (Bugnon et al., github.com/sinc-lab/xvalRNAfolding, and Szikszai et al. 2022).

Method: Smith-Waterman local alignment (Biopython PairwiseAligner, mode='local', match 1 / mismatch -1 /
open -2 / extend -0.5 -- the localds(1, -1, -2, -0.5) setting xvalRNAfolding uses), identity defined as
matches / length of the aligned region. Full all-vs-all is too expensive, so each test sequence is
prefiltered to its top-K training sequences by 4-mer cosine (cheap, high recall for near-identical
sequences) and only those K are aligned. K is reported; raise it with --topk if the tail matters.

Emits, per test sequence: sw_max (identity to the closest training sequence), sw_top5 (mean of the top 5)
and the id of the closest match, written as a feature file the selector scripts can pick up, plus the
AUROC of each measure against "is this prediction bad" so it can be compared with fam_max directly.

Usage:  python code/homology_sw.py [--bp] [--aii] [--topk=50] [--max=N]
Output: results/analysis/homology_sw[_bp][_aii].json
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
from Bio import Align

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lofo_unc_ablation as L                                  # noqa: E402
import soft_constraints as SC                                  # noqa: E402

A = Path(__file__).resolve().parents[1] / 'results' / 'analysis'
RAW = Path(__file__).resolve().parents[1] / 'data_raw'
TOPK = int(next((a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--topk=')), 50))
NMAX = int(next((a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--max=')), 0))
BAD = 0.5                                                      # "bad prediction" threshold on F1

_AL = Align.PairwiseAligner(mode='local', match_score=1.0, mismatch_score=-1.0,
                            open_gap_score=-2.0, extend_gap_score=-0.5)


def kmer_vec(seq, k=4):
    """L1-normalised 4-mer count vector, used only as a cheap prefilter."""
    idx = {c: i for i, c in enumerate('ACGU')}
    v = np.zeros(4 ** k, float)
    for i in range(len(seq) - k + 1):
        w = seq[i:i + k]
        if all(c in idx for c in w):
            j = 0
            for c in w:
                j = j * 4 + idx[c]
            v[j] += 1
    n = v.sum()
    return v / n if n else v


def sw_identity(a, b):
    """Local-alignment identity = matches / aligned length, from the best local alignment."""
    try:
        aln = _AL.align(a, b)[0]
    except (IndexError, ValueError, OverflowError):
        return 0.0
    ta, tb = aln.aligned
    matches = span = 0
    for (s1, e1), (s2, e2) in zip(ta, tb):
        seg_a, seg_b = a[s1:e1], b[s2:e2]
        matches += sum(1 for x, y in zip(seg_a, seg_b) if x == y)
        span += e1 - s1
    # gaps between aligned blocks count toward the aligned region
    if len(ta):
        span = max(span, ta[-1][1] - ta[0][0])
    return matches / span if span else 0.0


def auroc(score, label):
    """P(score of a positive > score of a negative), ties at 0.5. label = 1 means 'bad prediction'."""
    s, y = np.asarray(score, float), np.asarray(label, bool)
    if y.all() or not y.any():
        return float('nan')
    o = s.argsort()
    r = np.empty(len(s), float)
    r[o] = np.arange(1, len(s) + 1, dtype=float)
    for v in np.unique(s):
        m = s == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    n1, n0 = int(y.sum()), int((~y).sum())
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def train_sequences_bp():
    """bpRNA TR0, the set UFold was retrained on."""
    d = RAW / 'bpRNA_dataset' / 'TR0'
    seqs = []
    for p in sorted(d.glob('*.st')):
        s = []
        for line in p.read_text().splitlines():
            if line and not line.startswith('#'):
                s.append(line.strip())
                break
        if s and set(s[0]) <= set('ACGU'):
            seqs.append((p.stem, s[0]))
    return seqs


def run(test_seqs, test_f1, train_seqs, label):
    tr_ids = [i for i, _ in train_seqs]
    tr_s = [s for _, s in train_seqs]
    Mtr = np.stack([kmer_vec(s) for s in tr_s])
    Mtr /= (np.linalg.norm(Mtr, axis=1, keepdims=True) + 1e-12)
    out = []
    for n, (tid, seq) in enumerate(test_seqs):
        q = kmer_vec(seq)
        q /= (np.linalg.norm(q) + 1e-12)
        cos = Mtr @ q
        cand = np.argsort(-cos)[:TOPK]
        ids = sorted(((sw_identity(seq, tr_s[j]), tr_ids[j]) for j in cand), reverse=True)
        top = [v for v, _ in ids]
        out.append({'id': tid, 'sw_max': top[0] if top else 0.0,
                    'sw_top5': float(np.mean(top[:5])) if top else 0.0,
                    'closest_training_sequence': ids[0][1] if ids else None,
                    'kmer_fam_max': float(cos[cand[0]]) if len(cand) else 0.0})
        if (n + 1) % 200 == 0:
            print(f'  {label}: {n + 1}/{len(test_seqs)}', flush=True)
    bad = (np.asarray(test_f1, float) < BAD).astype(int)
    res = {'n': len(out), 'topk_prefilter': TOPK, 'n_training_sequences': len(train_seqs),
           'bad_threshold_f1': BAD, 'n_bad': int(bad.sum()), 'per_sequence': out}
    for key in ['sw_max', 'sw_top5', 'kmer_fam_max']:
        v = np.array([r[key] for r in out], float)
        # higher similarity should mean MORE confident, so a good signal has AUROC(bad) < 0.5 on raw value
        res[f'auroc_bad_from_{key}'] = auroc(-v, bad)
    return res


def main():
    bp, aii = '--bp' in sys.argv, '--aii' in sys.argv
    if not bp and not aii:
        bp = True
    res = {}
    if bp:
        train = train_sequences_bp()
        print(f'bpRNA TR0 training sequences: {len(train)}', flush=True)
        SC.PREFIX = 'pred_scored2e'
        D = {ds: json.load(open(A / f'lofo_tools_bp_{ds}.json'))['recs'] for ds in ['TS0', 'bpnew']}
        for ds in ['TS0', 'bpnew']:
            recs = D[ds]
            T = SC.load([ds])[:len(recs)]                      # same order and length as the feature file
            if NMAX:
                recs, T = recs[:NMAX], T[:NMAX]
            seqs = [(str(t.get('name', i)), t['seq']) for i, t in enumerate(T)]
            # "bad" is judged on the structure the best candidate produced, so the signal is being asked
            # to flag sequences that are hard for the whole portfolio, not for one tool.
            f1 = [max(r['cands'][c]['f1'] for c in L.CANDS) for r in recs]
            res[f'bpRNA {ds}'] = run(seqs, f1, train, ds)
    tag = ('_bp' if bp and not aii else '') + ('_aii' if aii and not bp else '')
    json.dump(res, open(A / f'homology_sw{tag}.json', 'w'), indent=1)
    f = lambda v: 'n/a' if v is None or (isinstance(v, float) and math.isnan(v)) else f'{math.floor(v * 1000) / 1000:.3f}'
    for k, r in res.items():
        print(f"\n=== {k}  (n={r['n']}, {r['n_bad']} bad, top-{r['topk_prefilter']} prefilter)")
        for key in ['sw_max', 'sw_top5', 'kmer_fam_max']:
            print(f"  AUROC(bad) from {key:14s} {f(r[f'auroc_bad_from_{key}'])}   "
                  f"(> 0.5 = less similar means worse, which is the expected direction)")
    print('\nwrote', A / f'homology_sw{tag}.json')


if __name__ == '__main__':
    main()
