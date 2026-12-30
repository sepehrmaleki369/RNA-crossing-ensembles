"""Experiment 1: CParty (COBRA's hierarchically constrained partition function) around our
soft-constrained cores. CPU only; every choice on VL0 only.

Core = soft-constrained ViennaRNA MFE structure (soft_constraints.py; beta, gamma from
results/analysis/soft_constraints.json, chosen on VL0), for three scores: raw prob,
raw prob + SVD (ours), raw prob + MC. CParty -r core gives five candidate outputs:
    MFE        CParty minimum free energy structure (same model as HFold)
    MEA        maximum expected accuracy structure from the conditional ensemble
    centroid   centroid structure of the conditional ensemble
    BPP>0.667  pairs with conditional probability > 0.667
    BPP>0.334  pairs with conditional probability > 0.334
The output type is chosen per score on VL0. Output: results/analysis/cparty_on_core.json
"""

import json
import math
import os
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CP_DIR = ROOT / 'tools' / 'CParty'
CP = str(CP_DIR / 'build' / 'CParty')
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hfold_pipeline import parse_db, prf, metrics       # noqa: E402
from gate_analysis import boot                           # noqa: E402
import soft_constraints as SC                                  # noqa: E402
from soft_constraints import load, jobs_for, fold_sc, SCORES   # noqa: E402

OUTS = ['MFE', 'MEA', 'centroid', 'BPP>0.667', 'BPP>0.334']


def parse_bpp(s, level):
    """CParty probability structure: () and [] p > .667; {} and /\\ .334 < p <= .667."""
    hi, mid = {'(': ')', '[': ']'}, {'{': '}', '/': '\\'}
    pairs_ = hi if level == 'hi' else {**hi, **mid}
    stacks, out = {}, []
    for i, c in enumerate(s):
        if c in hi or c in mid:
            stacks.setdefault(c, []).append(i)
        else:
            for o, cl in {**hi, **mid}.items():
                if c == cl and stacks.get(o):
                    j = stacks[o].pop()
                    if o in pairs_:
                        out.append((j, i))
    return sorted(out)


def run_cparty(job):
    seq, core = job
    s = ['.'] * len(seq)
    for i, j in core:
        s[i], s[j] = '(', ')'
    try:
        p = subprocess.run([CP, '--noPS', '-s', '1000', '-r', ''.join(s), seq], capture_output=True, timeout=1200, cwd=CP_DIR)
        L = [l.split()[0] for l in p.stdout.decode('utf-8', 'replace').splitlines()
             if l and l.split()[0] and len(l.split()[0]) == len(seq) and set(l.split()[0]) <= set('.()[]{}<>/\\,_:')]
        # lines: restricted, MFE, BPP structure, MEA, centroid
        if len(L) < 5:
            return f'unexpected output (exit {p.returncode}, {len(L)} structure lines)'
        return {'MFE': parse_db(L[1]), 'BPP>0.667': parse_bpp(L[2], 'hi'), 'BPP>0.334': parse_bpp(L[2], 'all'),
                'MEA': parse_db(L[3]), 'centroid': parse_db(L[4])}
    except subprocess.TimeoutExpired:
        return 'timeout'
    except Exception as e:
        return f'error: {type(e).__name__}'


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', default='pred_scored2')
    ap.add_argument('--tag', default='', help="reads soft_constraints<tag>.json, writes cparty_on_core<tag>.json")
    ap.add_argument('--tests', nargs='+', default=['TS0', 'PDB_TS1+TS2'])
    ap.add_argument('--val', default='VL0')
    args = ap.parse_args()
    SC.PREFIX = args.prefix
    sc = json.load(open(ROOT / 'results' / 'analysis' / f'soft_constraints{args.tag}.json'))
    sets = {'VL0': load([args.val])}
    for t in args.tests:
        sets[t] = load(['PDB_TS1', 'PDB_TS2'] if t == 'PDB_TS1+TS2' else [t])
    res = {}
    with Pool(20) as pool:
        for name, (cname, _, _) in SCORES.items():
            if name not in sc:                                # variant not run in this soft-constraints file
                continue
            b, g = sc[name]['beta, gamma (chosen on VL0)']
            per = {}
            for ds, recs in sets.items():
                cores = pool.map(fold_sc, jobs_for(recs, cname, b, g))
                outs = pool.map(run_cparty, list(zip([r['seq'] for r in recs], cores)))
                T = [[tuple(t) for t in r['true_pairs']] for r in recs]
                failed = [k for k, o in enumerate(outs) if isinstance(o, str)]
                reasons = {}
                for k in failed:
                    reasons[outs[k]] = reasons.get(outs[k], 0) + 1
                per[ds] = {'core': [prf(c, t)[2] for c, t in zip(cores, T)], 'failed': len(failed), 'reasons': reasons}
                for o in OUTS:      # a failed CParty run falls back to the core itself
                    preds = [cores[k] if isinstance(x, str) else x[o] for k, x in enumerate(outs)]
                    m = metrics(preds, recs, failed, reasons)
                    per[ds][o] = {'per_seq_f1': m['per_seq_f1'], 'mean_f1': m['mean_f1'], 'pk_f1': m['pk_f1']}
                print(name, ds, 'core', f"{np.mean(per[ds]['core']):.4f}", {o: round(per[ds][o]['mean_f1'], 4) for o in OUTS}, 'failed', len(failed), flush=True)
            best = max(OUTS, key=lambda o: per['VL0'][o]['mean_f1'])
            res[name] = {'output (chosen on VL0)': best, 'VL0': {o: per['VL0'][o]['mean_f1'] for o in OUTS},
                         'VL0 core': float(np.mean(per['VL0']['core']))}
            for ds in args.tests:
                f1 = per[ds][best]['per_seq_f1']
                u = [prf([(p[0], p[1]) for p in r['pred']], [tuple(t) for t in r['true_pairs']])[2] for r in sets[ds]]
                res[name][ds] = {'mean_f1': float(np.mean(f1)), 'pk_f1': per[ds][best]['pk_f1'], 'core_f1': float(np.mean(per[ds]['core'])),
                                 'all_outputs': {o: per[ds][o]['mean_f1'] for o in OUTS}, 'failed': per[ds]['failed'],
                                 'minus_ufold_alone': boot(f1, u), 'minus_core': boot(f1, per[ds]['core']), '_per_seq': f1}
        for a in res:
            for b_ in res:
                if a != b_:
                    for ds in args.tests:
                        res[a][ds][f'minus {b_}'] = boot(res[a][ds]['_per_seq'], res[b_][ds]['_per_seq'])
    for a in res:
        for ds in args.tests:
            res[a][ds].pop('_per_seq')
    json.dump(res, open(ROOT / 'results' / 'analysis' / f'cparty_on_core{args.tag}.json', 'w'), indent=2)
    f = lambda x: f'{math.floor(x * 1000) / 1000:.3f}'
    ci = lambda d: f'{f(d[0])} [{f(d[1][0])}, {f(d[1][1])}]'
    for n, r in res.items():
        print(f"\n{n}: output chosen on VL0 = {r['output (chosen on VL0)']} (VL0 {f(r['VL0'][r['output (chosen on VL0)']])}, core {f(r['VL0 core'])})")
        for ds in args.tests:
            e = r[ds]
            print(f"  {ds:12s} F1 {f(e['mean_f1'])} PK-F1 {f(e['pk_f1'])} (core {f(e['core_f1'])}) | vs UFold {ci(e['minus_ufold_alone'])} | vs core {ci(e['minus_core'])} | "
                  + ' | '.join(f"{k} {ci(v)}" for k, v in e.items() if k.startswith('minus ') and k != 'minus_core') + f" | failed {e['failed']}")


if __name__ == '__main__':
    main()
