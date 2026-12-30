"""Structure samples on the bpRNA sets (VL0 validation, TS0 test, bpRNA-new test) from the UFold model trained
on TR0 (GPU). Same recipe as struct_samples_gpu.py / ens_struct_gpu.py:
    svd  20 SVD-perturbed networks (FastSVD, sigma 0.2)       mc  20 post-hoc MC-dropout networks (p 0.1)
    ens  the 5 independently trained TR0 UFold models (seeds 0-4)
Each sample = post-processed pairs (> 0.5) with the network's raw sigmoid probability.
Output: results/analysis/struct_samples_bp_<ds>.json  {'svd': ..., 'mc': ..., 'ens': ...}
"""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_uncertainty_rna as E                          # noqa: E402
import predict_pairs as P                                 # noqa: E402
import soft_constraints as SC                             # noqa: E402
from struct_samples_gpu import sample_pairs, N            # noqa: E402

DATASETS = ['VL0', 'TS0', 'bpnew']


def load(seed):
    m = E.FCNNet(img_ch=17).to(E.DEV)
    m.load_state_dict(torch.load(E.ROOT / 'models' / f'ufold_real_TR0_seed{seed}' / 'best.pt', map_location=E.DEV))
    m.train()                                             # UFold's test protocol
    return m


@torch.no_grad()
def main():
    test = '--test' in sys.argv
    dss = [a for a in sys.argv[1:] if not a.startswith('--')] or DATASETS
    SC.PREFIX = 'pred_scored2e'
    torch.manual_seed(0)
    net = load(0)
    svd, mcd = E.FastSVD(net, 0.2), E.PostHocDropout(net, p=0.1)
    members = [net] + [load(s) for s in range(1, 5)]
    for ds in dss:
        recs = SC.load([ds])[:3 if test else None]
        out, mism = {'svd': [], 'mc': [], 'ens': []}, 0
        for r in recs:
            x, oh, L = P.features(r['seq'])
            base = sample_pairs(net, x, oh, L)
            mism += {(a, b) for a, b, _ in base} != {(p[0], p[1]) for p in r['pred']}
            s = []
            for _ in range(N):
                svd.restore()
                for p, U, Vt in svd.t:
                    z = torch.randn(U.shape[1], device=U.device) * svd.sigma
                    p.data.view(p.shape[0], -1).add_((U * z) @ Vt)
                s.append(sample_pairs(net, x, oh, L))
            svd.restore()
            out['svd'].append(s)
            mcd.on = True
            out['mc'].append([sample_pairs(net, x, oh, L) for _ in range(N)])
            mcd.on = False
            out['ens'].append([sample_pairs(m, x, oh, L) for m in members])
        name = f'struct_samples_bp{"_TEST" if test else ""}_{ds}.json'
        json.dump(out, open(E.ROOT / 'results' / 'analysis' / name, 'w'))
        print(ds, len(recs), 'sequences; unperturbed pairs differ from stored predictions in', mism, flush=True)
    print('exit 0', flush=True)


if __name__ == '__main__':
    main()
