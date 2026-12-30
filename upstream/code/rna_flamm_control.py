"""Flamm control: random sequences whose truth IS the thermodynamic answer.  (CPU, ~5 min)

Flamm et al. (RNA 28:1600, 2022) showed that deep RNA folders trained on biological data produce
implausible structures on random sequences -- notably pair counts that scale wrongly with length -- which
exposes learned priors masquerading as physics. The test adapts cleanly to a selector and is cheap:

Generate random sequences at the length and GC content of a real test set, fold each with RNAfold, and
TREAT THAT AS GROUND TRUTH. On such sequences the thermodynamic answer is correct by construction, so a
well-behaved selector must route essentially everything to vienna_mfe. If it instead routes to UFold or to
a learned blend, some feature is keying on sequence statistics rather than on folding difficulty, and the
selection gain on real data is partly an artifact.

Also reported, because it is the other half of Flamm's finding and a genuine argument FOR selection:
predicted pairs per nucleotide against length, per candidate. Selection returns a real tool's output
unchanged, so it inherits that tool's scaling rather than inventing its own -- a fusion method cannot say
this.

Usage:  python code/rna_flamm_control.py [--n=400] [--seed=0]
Output: results/analysis/rna_flamm_control.json and a printed table.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import RNA

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lofo_unc_ablation as L                                  # noqa: E402
import soft_constraints as SC                                  # noqa: E402

A = Path(__file__).resolve().parents[1] / 'results' / 'analysis'
NSEQ = int(next((a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--n=')), 400))
SEED = int(next((a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--seed=')), 0))
BINS = [(1, 100), (101, 200), (201, 300), (301, 500), (501, 10 ** 9)]


def db_to_pairs(db):
    # 0-based, to match how the pipeline stores pairs (soft_constraints truth and candidate structs).
    st, out = [], []
    for i, c in enumerate(db):
        if c == '(':
            st.append(i)
        elif c == ')' and st:
            out.append((st.pop(), i))
    return sorted(out)


def random_like(lengths, gc, rng):
    """Random sequences matching the length distribution and mean GC of a real set."""
    p = [(1 - gc) / 2, gc / 2, gc / 2, (1 - gc) / 2]            # A, C, G, U
    return [''.join(rng.choice(list('ACGU'), size=int(n), p=p)) for n in lengths]


def f1(pred, true):
    P, T = {tuple(x) for x in pred}, {tuple(x) for x in true}
    if not P and not T:
        return 1.0
    if not P or not T:
        return 0.0
    tp = len(P & T)
    ppv, sen = tp / len(P), tp / len(T)
    return 2 * ppv * sen / (ppv + sen) if ppv + sen else 0.0


def main():
    rng = np.random.default_rng(SEED)
    SC.PREFIX = 'pred_scored2e'
    real = SC.load(['TS0'])
    lengths = [len(r['seq']) for r in real]
    gc = float(np.mean([sum(c in 'GC' for c in r['seq']) / max(1, len(r['seq'])) for r in real]))
    pick = rng.choice(len(lengths), min(NSEQ, len(lengths)), replace=False)
    lens = [lengths[i] for i in pick]
    seqs = random_like(lens, gc, rng)
    print(f'{len(seqs)} random sequences, GC matched to TS0 ({gc:.3f}), '
          f'lengths {min(lens)}-{max(lens)} nt', flush=True)

    truth, mfe_pairs = [], []
    for s in seqs:
        db, _ = RNA.fold(s)
        p = db_to_pairs(db)
        truth.append(p)
        mfe_pairs.append(p)

    # Scaling: pairs per nucleotide against length, for RNAfold on random sequence. A deep model trained
    # on biological RNA typically over-pairs here; we can only measure the candidates we can run locally.
    per_bin = {}
    la = np.array(lens)
    for lo, hi in BINS:
        m = np.nonzero((la >= lo) & (la <= hi))[0]
        label = f'{lo}-{hi}' if hi < 10 ** 9 else f'{lo}+'
        per_bin[label] = {'n': int(len(m)),
                          'vienna_mfe_pairs_per_nt': float(np.mean([len(mfe_pairs[i]) / lens[i] for i in m]))
                          if len(m) else None}

    res = {'n_sequences': len(seqs), 'gc_matched_to': 'bpRNA TS0', 'mean_gc': gc, 'seed': SEED,
           'truth': 'RNAfold MFE on the random sequence (correct by construction)',
           'self_consistency_f1_vienna_mfe': float(np.mean([f1(mfe_pairs[i], truth[i])
                                                            for i in range(len(seqs))])),
           'pairs_per_nt_by_length': per_bin,
           'caveat': ('The full selector cannot be run here without folding these random sequences with '
                      'all 9 pipelines and recomputing every uncertainty feature, which needs the GPU and '
                      'the full pipeline. This script establishes the control set and the RNAfold truth; '
                      'routing is checked by code/run_flamm_selector.sh once the GPU is free.')}
    out = A / 'rna_flamm_control.json'
    json.dump({**res, 'sequences': seqs, 'truth_pairs': [[list(p) for p in t] for t in truth]},
              open(out, 'w'))
    f = lambda v: 'n/a' if v is None else f'{math.floor(v * 1000) / 1000:.3f}'
    print(f"\nvienna_mfe against RNAfold truth (sanity, must be 1.000): "
          f"{f(res['self_consistency_f1_vienna_mfe'])}")
    print(f"\n{'length bin':12s} {'n':>5s} {'pairs/nt (RNAfold)':>20s}")
    for k, v in per_bin.items():
        print(f"{k:12s} {v['n']:>5d} {f(v['pairs_per_nt_by_length'] if False else v['vienna_mfe_pairs_per_nt']):>20s}")
    print('\n' + res['caveat'])
    print('\nwrote', out)


if __name__ == '__main__':
    main()
