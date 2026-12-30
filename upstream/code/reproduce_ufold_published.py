"""Sanity check of our evaluation code against the UFold paper.

Runs UFold's RELEASED weights (models/ufold_train.pt) through exactly the same evaluation
function we use for our retrained model (UFold's protocol: network in train() mode, UFold
post-processing, threshold 0.5, exact base-pair F1) on TS0 and bpRNA-new, and compares with
the published F1 (TS0 0.654, bpRNA-new 0.627; Fu et al. 2022, NAR).

The released weights are only used here, as a reference: their training data included
synthetic sequences made from bpRNA-new, so they are not used for any uncertainty result.
"""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_ufold_real as T  # noqa: E402

PUBLISHED = {'TS0': 0.654, 'bpnew': 0.627}


def main():
    out = {}
    for name, ckpt in [('UFold released weights', T.UF / 'models' / 'ufold_train.pt'),
                       ('UFold retrained on real TR0 only (ours)', T.ROOT / 'models' / 'ufold_real_TR0_seed0' / 'best.pt')]:
        net = T.FCNNet(img_ch=17).to(T.DEV)
        net.load_state_dict(torch.load(ckpt, map_location=T.DEV))
        out[name] = {}
        for test in ['TS0', 'bpnew']:
            f1 = T.evaluate(net, T.loader(f'{test}.cPickle', False))
            out[name][test] = {'mean_f1': f1, 'published_ufold': PUBLISHED[test]}
            print(f'{name:42s} {test:6s} F1 {f1:.4f} (published UFold {PUBLISHED[test]})', flush=True)
    json.dump(out, open(T.ROOT / 'results' / 'reproduce_ufold_published.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
