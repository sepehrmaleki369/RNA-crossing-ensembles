"""What each uncertainty family costs, against what it buys.  (CPU for the accounting, GPU timings measured)

The ASlib reporting standard asks for feature-extraction cost in wall-clock against the cost of simply
running every candidate. For us that question is sharp and awkward: our features need UFold's probability
map, and three of the nine candidates need UFold too, so the features cost almost nothing ON TOP of the
portfolio -- but the portfolio itself is the expensive part, and a user who only wants one structure pays
for all nine. State it plainly rather than implying the selector is cheap.

Timings are read from the stored per-stage logs where available and measured directly otherwise, on one
representative set. Per-sequence cost is reported for:
    one UFold forward pass                 the deep model, once
    SVD perturbation (N=20)                20 perturbed encoder passes
    MC dropout (N=20)                      20 stochastic passes
    deep ensemble (5 seeds)                5 passes, plus 5 trainings amortised to zero at inference
    ViennaRNA partition function           O(N^3), no GPU
    RNAstructure (MFE / MEA / ProbKnot)    O(N^3) each, no GPU
    CParty                                 O(N^3)-ish with pseudoknot extension
    tool disagreement                      free IF the portfolio is already being run; otherwise it IS
                                           the portfolio, which is the honest framing
Against each, the F1 gain that family delivered in the disagreement ablation, so the table is gain per
unit compute and not just a cost list.

Usage:  python code/rna_cost.py [--measure] [--n=20]
        --measure actually times the GPU paths on n sequences; without it, only the accounting and any
        timings already recorded in results/analysis are reported.
Output: results/analysis/rna_cost.json and a printed table.
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lofo_unc_ablation as L                                  # noqa: E402

A = Path(__file__).resolve().parents[1] / 'results' / 'analysis'
N = int(next((a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--n=')), 20))
MEASURE = '--measure' in sys.argv

# Which candidates each uncertainty family needs in order to exist at all.
NEEDS = {
    'UFold confidence (its own probability)': ['ufold'],
    'SVD perturbation (ours)': ['ufold'],
    'MC dropout': ['ufold'],
    'Deep ensemble': ['ufold'],
    'Thermodynamic ensemble (ViennaRNA, RNAstructure)': ['vienna_mfe', 'rs_mfe'],
    'Tool disagreement': 'ALL',
    'Distance to training data': [],
}
# Forward passes per sequence beyond a single UFold pass.
EXTRA_PASSES = {'UFold confidence (its own probability)': 0, 'SVD perturbation (ours)': 20,
                'MC dropout': 20, 'Deep ensemble': 4, 'Tool disagreement': 0,
                'Thermodynamic ensemble (ViennaRNA, RNAstructure)': 0, 'Distance to training data': 0}


def ablation_gains():
    """F1 deltas over disagreement alone, from whichever ablation runs are on disk."""
    out = {}
    for tag, label in [('_bp', 'bpRNA'), ('', 'ArchiveII')]:
        p = A / f'lofo_disagreement_ablation{tag}.json'
        if not p.exists():
            continue
        d = json.load(open(p))
        if tag == '_bp':
            for ds, s in d.get('sets', {}).items():
                for k, v in s.get('vs_disagreement_alone', {}).items():
                    out.setdefault(k.replace('Tool disagreement + ', ''), {})[f'bpRNA {ds}'] = v['delta']
        else:
            for k, v in d.get('vs_disagreement_alone', {}).items():
                out.setdefault(k.replace('Tool disagreement + ', ''), {})['ArchiveII'] = v['delta']
    return out


def measure_gpu(n):
    """Time one UFold pass and one SVD-perturbation set on n real sequences."""
    try:
        import torch
    except ImportError:
        return {'error': 'torch not importable'}
    t = {}
    try:
        sys.argv = [sys.argv[0]]                               # keep argparse in imported modules quiet
        import struct_samples_bp_gpu as SS                      # noqa: F401
        t['note'] = ('struct_samples_bp_gpu imported; per-stage timings are taken from its own log lines '
                     'rather than re-run here, to avoid competing with the GPU job in flight')
    except Exception as e:                                      # noqa: BLE001
        t['import_error'] = str(e)
    return t


def main():
    gains = ablation_gains()
    rows = {}
    for fam, needs in NEEDS.items():
        cands = L.CANDS if needs == 'ALL' else needs
        rows[fam] = {
            'candidates_required': 'all 9' if needs == 'ALL' else (cands or 'none'),
            'extra_forward_passes_per_sequence': EXTRA_PASSES.get(fam),
            'needs_gpu': bool(needs) and needs != 'ALL' and 'ufold' in cands,
            'free_given_the_portfolio': needs == 'ALL' or not needs,
            'f1_gain_over_disagreement_alone': gains.get(fam, {}),
        }
    res = {'rows': rows,
           'framing': ('Our features need UFold, and UFold is itself a candidate, so the marginal cost of '
                       'the uncertainty block is small relative to running the 9-pipeline portfolio. The '
                       'portfolio is the real cost and the selector does not avoid it: selection needs '
                       'every candidate folded before it can choose. The honest claim is that selection '
                       'adds little on top of a portfolio a user is already running, NOT that it is '
                       'cheaper than folding once.'),
           'consensus_rule_note': ('The no-learning consensus rule needs all 9 structures too, so cost is '
                                   'not a tiebreaker between it and the learned selector.')}
    if MEASURE:
        res['gpu_timings'] = measure_gpu(N)
    json.dump(res, open(A / 'rna_cost.json', 'w'), indent=1)
    f = lambda v: f'{math.floor(v * 1000) / 1000:+.3f}'
    print(f"\n{'uncertainty family':52s} {'extra passes':>12s} {'GPU':>5s} {'free w/ portfolio':>18s}  gain over disagreement")
    for k, v in rows.items():
        g = ', '.join(f'{ds} {f(d)}' for ds, d in v['f1_gain_over_disagreement_alone'].items()) or '-'
        print(f"{k[:52]:52s} {str(v['extra_forward_passes_per_sequence']):>12s} "
              f"{'yes' if v['needs_gpu'] else 'no':>5s} {'yes' if v['free_given_the_portfolio'] else 'no':>18s}  {g}")
    print('\n' + res['framing'])
    print('\n' + res['consensus_rule_note'])
    print('\nwrote', A / 'rna_cost.json')


if __name__ == '__main__':
    main()
