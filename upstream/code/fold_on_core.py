"""Hierarchical step on the soft-constrained cores: give each soft-constrained ViennaRNA structure
(softcore_{ds}.json from soft_constraints.py) to Spark / Iterative HFold as the input structure,
so they can add pseudoknots. CPU only; no new choices are made here (betas came from VL0).
Output: results/analysis/fold_on_core.json
"""

import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HF = ROOT / 'results' / 'hfold'
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hfold_pipeline import run_tool, restricted, metrics, prf   # noqa: E402
from gate_analysis import boot                                  # noqa: E402
from soft_constraints import load                               # noqa: E402


def main():
    out = {}
    with Pool(20) as pool:
        for ds, parts in [('TS0', ['TS0']), ('PDB_TS1+TS2', ['PDB_TS1', 'PDB_TS2'])]:
            recs = load(parts)
            core = json.load(open(HF / f'softcore_{ds}.json'))
            assert core['names'] == [r['name'] for r in recs]
            ufold = [prf([(p[0], p[1]) for p in r['pred']], [tuple(t) for t in r['true_pairs']])[2] for r in recs]
            out[ds] = {'UFold alone': float(np.mean(ufold))}
            for name, structs in core['cores'].items():
                soft = [prf([tuple(p) for p in s], [tuple(t) for t in r['true_pairs']])[2] for s, r in zip(structs, recs)]
                out[ds][f'{name}: soft core alone'] = float(np.mean(soft))
                for tool in ['Spark', 'IHFold']:
                    jobs = [(tool, r['seq'], restricted(len(r['seq']), [tuple(p) for p in s], '_' if tool == 'IHFold' else '.'))
                            for s, r in zip(structs, recs)]
                    preds = pool.map(run_tool, jobs)
                    failed = [k for k, p in enumerate(preds) if isinstance(p, str)]
                    # a failed tool run falls back to the soft core itself (it is already a valid structure)
                    preds = [[tuple(x) for x in structs[k]] if isinstance(p, str) else p for k, p in enumerate(preds)]
                    m = metrics(preds, recs, failed, {})
                    out[ds][f'{name} -> {tool}'] = {'mean_f1': m['mean_f1'], 'pk_f1': m['pk_f1'], 'failures_fell_back_to_core': len(failed),
                                                     'minus_ufold_alone': boot(m['per_seq_f1'], ufold),
                                                     'minus_soft_core': boot(m['per_seq_f1'], soft)}
                    print(ds, name, tool, f"F1 {m['mean_f1']:.4f} PK-F1 {m['pk_f1']:.4f} fails {len(failed)}", flush=True)
    json.dump(out, open(ROOT / 'results' / 'analysis' / 'fold_on_core.json', 'w'), indent=2)
    f = lambda x: f'{math.floor(x * 1000) / 1000:.3f}'
    ci = lambda d: f'{f(d[0])} [{f(d[1][0])}, {f(d[1][1])}]'
    for ds, o in out.items():
        print(f'\n== {ds}: UFold alone {f(o["UFold alone"])}')
        for k, v in o.items():
            if isinstance(v, dict):
                print(f"  {k:40s} F1 {f(v['mean_f1'])} PK-F1 {f(v['pk_f1'])} | vs UFold {ci(v['minus_ufold_alone'])} | vs core {ci(v['minus_soft_core'])} | fallbacks {v['failures_fell_back_to_core']}")
            elif k != 'UFold alone':
                print(f'  {k:40s} F1 {f(v)}')


if __name__ == '__main__':
    main()
