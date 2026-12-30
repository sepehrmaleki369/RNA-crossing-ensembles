"""Which SVD-perturbation variant best separates correct from wrong UFold pairs? VL0 ONLY.

Same pairs as predict_pairs.py (seed-0 UFold, post-processed probability > 0.5). For each SVD
configuration (layers perturbed, k ratio, sigma), N perturbed forward passes; per pair:
    var_pp    variance of the post-processed probability (current method)
    var_raw   variance of the raw sigmoid output (before UFold's post-processing, which saturates)
    mean_raw  mean raw sigmoid output under perturbation
    snr_raw   mean_raw / std_raw
Scores are oriented so higher = more confident. Metrics: pooled AUROC, mean within-sequence
AUROC, pooled AUROC of the helix-averaged score. Test sets are not touched.
Output: results/analysis/svd_variants_VL0.json
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_uncertainty_rna as E                          # noqa: E402
import predict_pairs as P                                 # noqa: E402
from analysis_selection import auroc, helices             # noqa: E402

ENC = ('Conv1', 'Conv2', 'Conv3', 'Conv4', 'Conv5')
DEC = ('Up5', 'Up_conv5', 'Up4', 'Up_conv4', 'Up3', 'Up_conv3', 'Up2', 'Up_conv2', 'Conv_1x1')
LAST = ('Up_conv2', 'Conv_1x1')
CONFIGS = {                                               # name: (layer prefixes or None = all, k_ratio, sigma, post-process?)
    'all k10 s0.2 (current)': (None, 0.1, 0.2, True),
    'all k10 s0.2 raw': (None, 0.1, 0.2, False),
    'all k10 s0.05 raw': (None, 0.1, 0.05, False),
    'all k10 s0.5 raw': (None, 0.1, 0.5, False),
    'all k5 s0.2 raw': (None, 0.05, 0.2, False),
    'all k20 s0.2 raw': (None, 0.2, 0.2, False),
    'encoder k10 s0.2 raw': (ENC, 0.1, 0.2, False),
    'decoder k10 s0.2 raw': (DEC, 0.1, 0.2, False),
    'decoder k10 s0.5 raw': (DEC, 0.1, 0.5, False),
    'last k10 s0.5 raw': (LAST, 0.1, 0.5, False),
    'last k10 s1.0 raw': (LAST, 0.1, 1.0, False),
}


class LayerSVD(E.FastSVD):
    """FastSVD restricted to weights whose name starts with one of `prefixes` (None = all)."""

    def __init__(self, net, sigma, k_ratio, prefixes):
        self.net, self.sigma, self.t, self.orig = net, sigma, [], {}
        for name, p in net.named_parameters():
            if 'weight' in name and p.dim() >= 2 and (prefixes is None or name.split('.')[0] in prefixes):
                W = p.data.reshape(p.shape[0], -1)
                U, _, Vt = torch.linalg.svd(W.float(), full_matrices=False)
                k = max(1, int(k_ratio * min(W.shape)))
                self.t.append((p, U[:, :k].contiguous(), Vt[:k].contiguous()))
                self.orig[name] = (p, p.data.clone())

    @torch.no_grad()
    def sample_both(self, x, oh, n, with_pp):
        raw, pp = [], []
        for _ in range(n):
            self.restore()
            for p, U, Vt in self.t:
                z = torch.randn(U.shape[1], device=U.device) * self.sigma
                p.data.view(p.shape[0], -1).add_((U * z) @ Vt)
            logits = self.net(x)
            raw.append(torch.sigmoid(logits))
            if with_pp:
                pp.append(E.postprocess(logits, oh, 0.01, 0.1, 100, 1.6, True, 1.5))
        self.restore()
        return torch.stack(raw), (torch.stack(pp) if with_pp else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_seqs', type=int, default=500)
    ap.add_argument('--n_samples', type=int, default=20)
    a = ap.parse_args()
    torch.manual_seed(0)
    recs = json.load(open(E.ROOT / 'results' / 'hfold' / 'pred_VL0.json'))['records']
    recs = [r for r in recs if r['pred']]
    recs = random.Random(0).sample(recs, min(a.n_seqs, len(recs)))
    net = E.FCNNet(img_ch=17).to(E.DEV)
    net.load_state_dict(torch.load(E.ROOT / 'models' / 'ufold_real_TR0_seed0' / 'best.pt', map_location=E.DEV))
    net.train()                                           # UFold's test protocol
    feats = [P.features(r['seq']) for r in recs]
    labels, seqid, hel = [], [], []
    for k, r in enumerate(recs):
        t = set(map(tuple, r['true_pairs']))
        pairs = [(p[0], p[1]) for p in r['pred']]
        labels += [int(p in t) for p in pairs]
        seqid += [k] * len(pairs)
        hel += [(k, h) for h in helices(pairs)]
    y, sid = np.array(labels), np.array(seqid)

    def report(score):
        within = [x for x in (auroc(y[sid == k], score[sid == k]) for k in range(len(recs))) if x is not None]
        hm = {}
        for h, s in zip(hel, score):
            hm.setdefault(h, []).append(s)
        hs = np.array([np.mean(hm[h]) for h in hel])
        return {'pooled': auroc(y, score), 'within_seq': float(np.mean(within)), 'helix_pooled': auroc(y, hs)}

    out = {'n_seqs': len(recs), 'n_pairs': int(len(y)), 'n_samples': a.n_samples, 'configs': {}}
    for name, (pref, kr, sg, with_pp) in CONFIGS.items():
        svd = LayerSVD(net, sg, kr, pref)
        cols = {'var_pp': [], 'var_raw': [], 'mean_raw': [], 'snr_raw': []}
        for r, (x, oh, L) in zip(recs, feats):
            raw, pp = svd.sample_both(x, oh, a.n_samples, with_pp)
            ii = torch.tensor([p[0] for p in r['pred']], device=raw.device)
            jj = torch.tensor([p[1] for p in r['pred']], device=raw.device)
            rv = raw[:, 0, ii, jj]                        # (samples, pairs)
            cols['var_raw'] += (-rv.var(0)).tolist()
            cols['mean_raw'] += rv.mean(0).tolist()
            cols['snr_raw'] += (rv.mean(0) / (rv.std(0) + 1e-6)).tolist()
            if with_pp:
                cols['var_pp'] += (-pp[:, 0, ii, jj].var(0)).tolist()
        res = {c: report(np.array(v)) for c, v in cols.items() if v}
        out['configs'][name] = {'layers': 'all' if pref is None else list(pref), 'k_ratio': kr, 'sigma': sg,
                                'n_weight_matrices': len(svd.t), 'scores': res}
        print(name, json.dumps({c: {m: round(v, 4) for m, v in d.items()} for c, d in res.items()}), flush=True)
        json.dump(out, open(E.ROOT / 'results' / 'analysis' / 'svd_variants_VL0.json', 'w'), indent=2)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
