"""CParty baselines without any uncertainty: no input core (pure CParty: it picks its own hotspot
cores), all UFold pairs as the core (nested, greedy by UFold probability), and the plain
ViennaRNA MFE structure as the core. Same output type as the uncertainty runs (centroid,
chosen on VL0 there). CPU only. Output: results/analysis/cparty_baselines.json
"""

import json
import math
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hfold_pipeline import nestify, parse_db, prf, metrics    # noqa: E402
from cparty_on_core import run_cparty, CP, CP_DIR             # noqa: E402
from gate_analysis import boot                                # noqa: E402
from soft_constraints import load, fold_sc                    # noqa: E402


def pure(seq):
    """CParty with no -r: it generates its own hotspot cores."""
    try:
        p = subprocess.run([CP, '--noPS', '-s', '1000', seq], capture_output=True, timeout=1200, cwd=CP_DIR)
        L = [l.split()[0] for l in p.stdout.decode('utf-8', 'replace').splitlines()
             if l and len(l.split()[0]) == len(seq) and set(l.split()[0]) <= set('.()[]{}<>/\\,_:')]
        return parse_db(L[4]) if len(L) >= 5 else (parse_db(L[1]) if len(L) >= 2 else [])
    except Exception:
        return []


def main():
    import argparse
    import soft_constraints as SC
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', default='pred_scored2')
    ap.add_argument('--tests', nargs='+', default=['TS0', 'PDB_TS1+TS2'])
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    SC.PREFIX = args.prefix
    out = {}
    with Pool(20) as pool:
        for ds in args.tests:
            parts = ['PDB_TS1', 'PDB_TS2'] if ds == 'PDB_TS1+TS2' else [ds]
            recs = load(parts)
            T = [[tuple(t) for t in r['true_pairs']] for r in recs]
            u = [prf([(p[0], p[1]) for p in r['pred']], t)[2] for r, t in zip(recs, T)]
            cores = {'all UFold pairs': [nestify([(p[0], p[1]) for p in sorted(r['pred'], key=lambda p: -p[2])]) for r in recs],
                     'ViennaRNA MFE': pool.map(fold_sc, [(r['seq'], []) for r in recs])}
            out[ds] = {'UFold alone': float(np.mean(u))}
            pf = [prf(s, t)[2] for s, t in zip(pool.map(pure, [r['seq'] for r in recs]), T)]
            out[ds]['CParty, no input'] = {'mean_f1': float(np.mean(pf)), 'minus_ufold_alone': boot(pf, u)}
            for name, cs in cores.items():
                outs = pool.map(run_cparty, list(zip([r['seq'] for r in recs], cs)))
                preds = [cs[k] if isinstance(o, str) else o['centroid'] for k, o in enumerate(outs)]
                f1 = [prf(p, t)[2] for p, t in zip(preds, T)]
                out[ds][f'CParty, core = {name}'] = {'mean_f1': float(np.mean(f1)), 'minus_ufold_alone': boot(f1, u),
                                                     'failed_fell_back_to_core': sum(isinstance(o, str) for o in outs)}
            print(ds, json.dumps({k: (round(v['mean_f1'], 4) if isinstance(v, dict) else round(v, 4)) for k, v in out[ds].items()}), flush=True)
    json.dump(out, open(ROOT / 'results' / 'analysis' / f'cparty_baselines{args.tag}.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
