"""Deep-ensemble features for lofo_unc_ablation.py, computed the same way as the SVD / MC sample features
in lofo_tools.py (CPU). Needs lofo_tools_<F>.json (candidate structures) and struct_samples_ens_<F>.json.
    Q_ens = mean over members of (member's pairs with their raw probability)
    per candidate: ef1_ens, eprec_ens, sup_ens (mean F1 vs the member structures)
    per sequence:  ens_div_ens = sum Q(1-Q) / L, div_ens = 1 - mean pairwise F1 of member structures
Output: results/analysis/lofo_ens_<F>.json
"""

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hfold_pipeline import prf                                # noqa: E402
from lofo_tools import sample_q                               # noqa: E402
import soft_constraints as SC                                 # noqa: E402

A = Path(__file__).resolve().parents[1] / 'results' / 'analysis'
FAMS = ['telomerase', '23s', 'grp1', '16s', 'RNaseP', 'tmRNA', 'tRNA', 'srp', '5s']


def main():
    SC.PREFIX = 'pred_scored2_AII'
    for F in sys.argv[1:] or FAMS:
        tools = json.load(open(A / f'lofo_tools_{F}.json'))['recs']
        ens = json.load(open(A / f'struct_samples_ens_{F}.json'))['ens']
        T = SC.load([f'AII_{F}_test'])
        out = []
        for r, mem, t in zip(tools, ens, T):
            L = len(t['seq'])
            Q = sample_q(mem, L)
            S = [[(i, j) for i, j, _ in m] for m in mem]
            tot = float(Q.sum())
            cands = {}
            for c, s in r['structs'].items():
                s = [tuple(p) for p in s]
                v = np.array([Q[i, j] for i, j in s]) if s else np.zeros(0)
                cands[c] = {'ef1_ens': 2 * float(v.sum()) / (len(s) + tot) if len(s) + tot > 0 else 0.0,
                            'eprec_ens': float(v.mean()) if len(v) else 0.0,
                            'sup_ens': float(np.mean([prf(s, x)[2] for x in S]))}
            out.append({'cands': cands, 'seq': {'ens_div_ens': float((Q * (1 - Q)).sum() / L),
                                                'div_ens': 1 - float(np.mean([prf(a, b)[2] for a, b in combinations(S, 2)]))}})
        json.dump({'family': F, 'recs': out}, open(A / f'lofo_ens_{F}.json', 'w'))
        print(F, len(out), 'sequences', flush=True)


if __name__ == '__main__':
    main()
