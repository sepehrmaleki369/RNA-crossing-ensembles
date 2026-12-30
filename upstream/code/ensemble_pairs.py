"""Deep-ensemble score for every pair in results/hfold/pred_{ds}.json (written by predict_pairs.py).

The candidate pairs stay those predicted by the seed-0 UFold model (the same model SVD and MC
dropout score), so the ensemble is compared on exactly the same pairs; only the score differs.
For each pair:
    var_ens   variance of the post-processed pair probability over the 5 independently trained
              UFold models (seeds 0-4, all trained on real bpRNA TR0, epoch chosen on VL0)
    p_ens     mean probability over the 5 models
Each prediction row [i, j, p, var_svd, var_mcd] becomes [i, j, p, var_svd, var_mcd, var_ens, p_ens].
Output: results/hfold/pred_ens_{ds}.json (the input files are not modified).
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_uncertainty_rna as E                          # noqa: E402
import predict_pairs as P                                 # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--datasets', nargs='+', default=['VL0', 'TS0', 'PDB_TS1', 'PDB_TS2'])
    ap.add_argument('--max_seqs', type=int, default=0)
    a = ap.parse_args()
    hf = E.ROOT / 'results' / 'hfold'
    nets = []
    for s in a.seeds:
        net = E.FCNNet(img_ch=17).to(E.DEV)
        net.load_state_dict(torch.load(E.ROOT / 'models' / f'ufold_real_TR0_seed{s}' / 'best.pt', map_location=E.DEV))
        net.train()                                       # UFold's test protocol (as in predict_pairs.py)
        nets.append(net)
    for ds in a.datasets:
        d = json.load(open(hf / f'pred_{ds}.json'))
        for n, rec in enumerate(d['records']):
            if a.max_seqs and n >= a.max_seqs:
                d['records'] = d['records'][:n]
                break
            x, oh, L = P.features(rec['seq'])
            with torch.no_grad():
                u = torch.stack([E.pp(net, x, oh)[0, :L, :L] for net in nets])   # (members, L, L)
            var, mean = u.var(0), u.mean(0)
            rec['pred'] = [r[:5] + [float(var[r[0], r[1]]), float(mean[r[0], r[1]])] for r in rec['pred']]
            if (n + 1) % 200 == 0:
                print(f'[{ds}] {n + 1}/{len(d["records"])}', flush=True)
        d['ensemble_seeds'] = a.seeds
        json.dump(d, open(hf / f'pred_ens_{ds}.json', 'w'))
        print(f'[{ds}] done: {len(d["records"])} sequences', flush=True)


if __name__ == '__main__':
    main()
