"""Deep-ensemble structure samples on ArchiveII held-out families (GPU), the ensemble counterpart of
struct_samples_gpu.py. Members: UFold trained without family F with seeds 0, 1, 2
(models/ufold_AII_<F>/best.pt = seed 0, models/ufold_AII_<F>_seed<s>/best.pt).
For each test sequence and member: post-processed pairs (> 0.5) with the member's raw sigmoid
probability, plus every member's raw probability on the seed-0 pairs (for the pair-level spread).
Output: results/analysis/struct_samples_ens_<F>.json  {'ens': [[[i, j, p], ...] x members] per seq,
                                                       'ens_p0': [[[p_m for m] per seed-0 pair] per seq]}
"""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_uncertainty_rna as E                          # noqa: E402
import predict_pairs as P                                 # noqa: E402
import soft_constraints as SC                             # noqa: E402
from struct_samples_gpu import sample_pairs, FAMS         # noqa: E402

SEEDS = [1, 2]


@torch.no_grad()
def main():
    test = '--test' in sys.argv          # smoke test: seed-0 model as every member, 3 sequences, separate file
    # --model_fam=X: use family X's three members for EVERY family, instead of each family's own.
    # The leak-free rebuild needs this: for outer fold F every feature must come from model_F.
    mf = next((a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--model_fam=')), None)
    fams = [a for a in sys.argv[1:] if not a.startswith('--')] or FAMS
    SC.PREFIX = 'pred_scored2_AII'
    for F in fams:
        M = mf or F
        paths = [E.ROOT / 'models' / f'ufold_AII_{M}' / 'best.pt'] + \
                [E.ROOT / 'models' / (f'ufold_AII_{M}' if test else f'ufold_AII_{M}_seed{s}') / 'best.pt' for s in SEEDS]
        nets = []
        for pth in paths:
            m = E.FCNNet(img_ch=17).to(E.DEV)
            m.load_state_dict(torch.load(pth, map_location=E.DEV))
            m.train()                                     # UFold's test protocol
            nets.append(m)
        recs = SC.load([f'AII_{F}_test'])[:3 if test else None]
        out, mism = {'ens': [], 'ens_p0': []}, 0
        for r in recs:
            x, oh, L = P.features(r['seq'])
            mem = [sample_pairs(m, x, oh, L) for m in nets]
            mism += {(a, b) for a, b, _ in mem[0]} != {(p[0], p[1]) for p in r['pred']}
            ii = torch.tensor([p[0] for p in r['pred']], dtype=torch.long, device=E.DEV)
            jj = torch.tensor([p[1] for p in r['pred']], dtype=torch.long, device=E.DEV)
            pr = torch.stack([torch.sigmoid(m(x)[0, ii, jj]) for m in nets], 1) if r['pred'] else torch.zeros(0, len(nets))
            out['ens'].append(mem)
            out['ens_p0'].append([[round(float(v), 5) for v in row] for row in pr.cpu()])
        json.dump(out, open(E.ROOT / 'results' / 'analysis' / f'struct_samples_ens{"_TEST" if test else ""}_{F}.json', 'w'))
        print(F, len(recs), 'sequences; seed-0 pairs differ from stored predictions in', mism, flush=True)
    print('exit 0', flush=True)


if __name__ == '__main__':
    main()
