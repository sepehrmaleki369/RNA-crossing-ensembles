"""Structure samples from the perturbed UFold models, for structure-level uncertainty (GPU).

For each ArchiveII held-out family F (UFold model trained without F) and each test sequence:
N = 20 SVD-perturbed networks (FastSVD, sigma 0.2, the pilot setting) and N = 20 post-hoc MC-dropout
networks. For each perturbed network, the same thing predict_pairs.py keeps for the unperturbed one:
the post-processed pairs (> 0.5) and the raw sigmoid probability on those pairs.
Output: results/analysis/struct_samples_<F>.json  {'svd': [[[i, j, p], ...] x N] per seq, 'mc': ...}
"""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_uncertainty_rna as E                          # noqa: E402
import predict_pairs as P                                 # noqa: E402
import soft_constraints as SC                             # noqa: E402

FAMS = ['telomerase', '23s', 'grp1', '16s', 'RNaseP', 'tmRNA', 'tRNA', 'srp', '5s']
N = 20


def sample_pairs(net, x, oh, L):
    lg = net(x)
    u = E.postprocess(lg, oh, 0.01, 0.1, 100, 1.6, True, 1.5)[0, :L, :L]
    idx = torch.nonzero(torch.triu(u > 0.5, 1))
    r = torch.sigmoid(lg[0, :L, :L])
    return [[int(i), int(j), round(float(r[i, j]), 5)] for i, j in idx.tolist()]


@torch.no_grad()
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('fams', nargs='*', default=FAMS)
    ap.add_argument('--sigma', type=float, default=0.2, help='SVD perturbation scale')
    ap.add_argument('--p', type=float, default=0.1, help='MC dropout rate')
    ap.add_argument('--tag', default='', help='output suffix, e.g. _s0.5')
    ap.add_argument('--model_fam', default=None,
                    help="use models/ufold_AII_<this>/best.pt for EVERY family instead of each family's own "
                         "model. Needed for the leak-free rebuild: for outer fold F the training families' "
                         "features must come from model_F, the only model that never saw F.")
    a = ap.parse_args()
    fams = a.fams
    SC.PREFIX = 'pred_scored2_AII'
    for F in fams:
        torch.manual_seed(0)
        net = E.FCNNet(img_ch=17).to(E.DEV)
        net.load_state_dict(torch.load(E.ROOT / 'models' / f'ufold_AII_{a.model_fam or F}' / 'best.pt',
                                       map_location=E.DEV))
        net.train()                                       # UFold's test protocol
        svd, mcd = E.FastSVD(net, a.sigma), E.PostHocDropout(net, p=a.p)
        recs = SC.load([f'AII_{F}_test'])
        out, mism = {'svd': [], 'mc': []}, 0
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
        json.dump(out, open(E.ROOT / 'results' / 'analysis' / f'struct_samples{a.tag}_{F}.json', 'w'))
        print(F + a.tag, len(recs), 'sequences; unperturbed pairs differ from stored predictions in', mism, flush=True)
    print('exit 0', flush=True)


if __name__ == '__main__':
    main()
