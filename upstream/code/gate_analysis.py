"""Uncertainty-gated hierarchical folding: per sequence, keep UFold alone or use the folding tool?

Uses per-sequence F1 from hfold_pipeline.py (per_seq_<summary>.json) and pair scores from
pred_scored2_*.json. Sequence features (means over the pairs UFold predicts, plus size):
    base      log length, predicted pairs per nt, mean raw probability, mean rawprob+ViennaRNA score
    + SVD     mean SVD+rawprob score, mean SVD+rawprob+ViennaRNA score          (ours)
    + MC      mean MC+rawprob score, mean MC+rawprob+ViennaRNA score            (baseline)
A linear model fitted on VL0 ONLY predicts the per-sequence gain F1(tool) - F1(UFold alone);
a sequence goes to the tool when the predicted gain exceeds a threshold, also chosen on VL0.
Test: mean F1 of the gated output vs UFold alone, the tool alone and the other gates
(paired bootstrap over sequences). Output: results/analysis/gate_<summary>.json
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HF = ROOT / 'results' / 'hfold'
BASEF = ['loglen', 'pairs_per_nt', 'raw_prob', 'rv_full']
FEATS = {'length + raw prob + ViennaRNA only': BASEF,
         'SVD gate (ours)': BASEF + ['svd_raw', 'svd_full'],
         'MC gate': BASEF + ['mc_raw', 'mc_full']}
TARGETS = ['SVD+rawprob+ViennaRNA-helix (ours v2) + rescue', 'SVD+rawprob+ViennaRNA-helix (ours v2)',
           'ViennaRNA-helix + rescue', 'pure tool (no input)']


def seq_features(ds_list):
    out, names = [], []
    for ds in ds_list:
        d = json.load(open(HF / f'pred_scored2_{ds}.json'))
        C = {c: k for k, c in enumerate(d['columns'])}
        for r in d['records']:
            if not set(r['seq']) <= set('ACGU'):
                continue
            P = r['pred']
            m = (lambda c: float(np.mean([p[C[c]] for p in P])) if P else 0.0)
            out.append({'loglen': math.log(len(r['seq'])), 'pairs_per_nt': len(P) / len(r['seq']),
                        'raw_prob': m('raw_prob'), 'svd_raw': m('rawprob_svd_lr'), 'svd_full': m('rawprob_vienna_svd_helix_lr'),
                        'mc_raw': m('rawprob_mc_lr'), 'mc_full': m('rawprob_vienna_mc_helix_lr'),
                        'rv_full': m('rawprob_vienna_helix_lr')})
            names.append(r['name'])
    return out, names


def fit(X, y, l2=1e-2):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[(X - mu) / sd, np.ones(len(X))]
    w = np.linalg.solve(Z.T @ Z + l2 * np.eye(Z.shape[1]), Z.T @ y)
    return lambda A: np.c_[(A - mu) / sd, np.ones(len(A))] @ w


def boot(a, b, B=2000, seed=0):
    a, b = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    d = [np.mean(a[i] - b[i]) for i in (rng.integers(0, len(a), len(a)) for _ in range(B))]
    return [float(np.mean(a - b)), [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]]


def main():
    summ = sys.argv[1] if len(sys.argv) > 1 else 'hfold_summary_v6.json'
    ps = json.load(open(HF / f'per_seq_{summ}'))
    feats = {'VL0': seq_features(['VL0']), 'TS0': seq_features(['TS0']), 'PDB_TS1+TS2': seq_features(['PDB_TS1', 'PDB_TS2'])}
    for ds, (_, names) in feats.items():
        assert names == ps[ds]['names'], f'sequence order differs for {ds}'
    res = {}
    for tool in ['Spark', 'IHFold']:
        uv = np.array(ps['VL0']['UFold alone (no folding tool)'])
        for tgt in TARGETS:
            if tgt not in ps['VL0'][tool]:
                continue
            tv = np.array(ps['VL0'][tool][tgt])
            for gname, fl in FEATS.items():
                Xv = np.array([[x[f] for f in fl] for x in feats['VL0'][0]])
                g = fit(Xv, tv - uv)
                pv = g(Xv)
                cands = np.quantile(pv, np.linspace(0, 1, 41))
                thr = max(cands, key=lambda t: np.mean(np.where(pv > t, tv, uv)))
                key = f'{tool} | {tgt} | {gname}'
                res[key] = {'vl0_threshold': float(thr), 'vl0_mean_f1': float(np.mean(np.where(pv > thr, tv, uv)))}
                for ds in ['TS0', 'PDB_TS1+TS2']:
                    u = np.array(ps[ds][tool]['UFold alone (no folding tool)'])
                    t = np.array(ps[ds][tool][tgt])
                    X = np.array([[x[f] for f in fl] for x in feats[ds][0]])
                    route = g(X) > thr
                    gated = np.where(route, t, u)
                    res[key][ds] = {'gated_f1': float(gated.mean()), 'ufold_alone_f1': float(u.mean()), 'tool_f1': float(t.mean()),
                                    'share_sent_to_tool': float(route.mean()), 'oracle_f1': float(np.maximum(t, u).mean()),
                                    'gated_minus_ufold': boot(gated, u), 'gated_minus_tool': boot(gated, t), 'gated': gated.tolist()}
        for tgt in TARGETS:
            a, b = f'{tool} | {tgt} | SVD gate (ours)', f'{tool} | {tgt} | MC gate'
            c = f'{tool} | {tgt} | length + raw prob + ViennaRNA only'
            if a in res:
                for ds in ['TS0', 'PDB_TS1+TS2']:
                    res[a][ds]['svd_gate_minus_mc_gate'] = boot(res[a][ds]['gated'], res[b][ds]['gated'])
                    res[a][ds]['svd_gate_minus_base_gate'] = boot(res[a][ds]['gated'], res[c][ds]['gated'])
    for v in res.values():
        for ds in ['TS0', 'PDB_TS1+TS2']:
            v[ds].pop('gated')
    json.dump(res, open(ROOT / 'results' / 'analysis' / f'gate_{summ}', 'w'), indent=2)
    f = lambda x: f'{math.floor(x * 1000) / 1000:.3f}'
    ci = lambda d: f'{f(d[0])} [{f(d[1][0])}, {f(d[1][1])}]'
    for k, v in res.items():
        print(f'\n{k}  (VL0 gated {f(v["vl0_mean_f1"])})')
        for ds in ['TS0', 'PDB_TS1+TS2']:
            r = v[ds]
            extra = ''
            if 'svd_gate_minus_mc_gate' in r:
                extra = f" | vs MC gate {ci(r['svd_gate_minus_mc_gate'])} | vs base gate {ci(r['svd_gate_minus_base_gate'])}"
            print(f"  {ds:12s} gated {f(r['gated_f1'])} | UFold {f(r['ufold_alone_f1'])} | tool {f(r['tool_f1'])} | oracle {f(r['oracle_f1'])} | "
                  f"to tool {f(r['share_sent_to_tool'])} | gated-UFold {ci(r['gated_minus_ufold'])} | gated-tool {ci(r['gated_minus_tool'])}{extra}")


if __name__ == '__main__':
    main()
