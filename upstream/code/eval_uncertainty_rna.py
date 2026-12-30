"""Pair-level uncertainty for RNA secondary structure: SVD weight perturbation vs baselines.

Model: UFold retrained on real bpRNA TR0 only (train_ufold_real.py).
Test sets (real, UFold's distributed canonical test files):
    TS0    bpRNA-1m test split (same families as training, sequence-identity filtered)
    bpnew  bpRNA-new (RNA families absent from bpRNA-1m)

Every method is scored by the same quantity, the uncertainty of the predicted pair's
probability, and evaluated on UFold's predictions:
    SVD perturbation (ours)  variance of the post-processed pair probability over N perturbed
                             networks (top-k singular directions of every conv weight)
    MC dropout (post-hoc)    variance over N passes with dropout p=0.1 inserted after each
                             conv block (UFold has no dropout layers)
    Model probability        1 - p(i,j) of the predicted pair (no extra cost)
    ViennaRNA                1 - McCaskill base-pair probability of the predicted pair
                             (thermodynamic support, the standard RNA notion of uncertainty)
Questions:
    Q1 pair level   does the score rank wrong predicted pairs above correct ones?
    Q2 sequence     does the mean score over predicted pairs flag sequences with F1 < 0.5?
                    (baselines: sequence length, predicted pairs per nucleotide)
    Q3 new families does the score separate bpRNA-new sequences from TS0 sequences?
"""

import argparse
import collections
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils import data

ROOT = Path(__file__).resolve().parents[1]
UF = ROOT / 'code' / 'UFold'
sys.path.insert(0, str(UF))
RNA_SS_data = collections.namedtuple('RNA_SS_data', 'seq ss_label length name pairs')
import __main__                                                                  # noqa: E402
__main__.RNA_SS_data = RNA_SS_data
from Network import U_Net as FCNNet                                              # noqa: E402
from ufold.data_generator import RNASSDataGenerator                              # noqa: E402
from ufold.data_generator import Dataset_Cut_concat_new_canonicle as Dataset_FCN  # noqa: E402
from ufold.postprocess import postprocess_new as postprocess                     # noqa: E402
from ufold.utils import evaluate_exact_new                                       # noqa: E402

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
N_SAMPLES = 20
SIGMAS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
METHODS = ['SVD perturbation (ours)', 'MC dropout (post-hoc)', 'Model probability', 'ViennaRNA']


def pp(net, x, seq_ori):
    return postprocess(net(x), seq_ori, 0.01, 0.1, 100, 1.6, True, 1.5)


class FastSVD:
    """Top-k (k = 10% of min(m, n)) singular directions of every conv weight (reshaped to
    out x in*kh*kw), z ~ N(0, sigma^2), all weights perturbed together; factors cached on GPU."""

    def __init__(self, net, sigma, k_ratio=0.1):
        self.net, self.sigma, self.t, self.orig = net, sigma, [], {}
        for name, p in net.named_parameters():
            if 'weight' in name and p.dim() >= 2:
                W = p.data.reshape(p.shape[0], -1)
                U, _, Vt = torch.linalg.svd(W.float(), full_matrices=False)
                k = max(1, int(k_ratio * min(W.shape)))
                self.t.append((p, U[:, :k].contiguous(), Vt[:k].contiguous()))
                self.orig[name] = (p, p.data.clone())

    def restore(self):
        for p, w in self.orig.values():
            p.data.copy_(w)

    @torch.no_grad()
    def sample(self, x, seq_ori, n):
        us = []
        for _ in range(n):
            self.restore()
            for p, U, Vt in self.t:
                z = torch.randn(U.shape[1], device=U.device) * self.sigma
                p.data.view(p.shape[0], -1).add_((U * z) @ Vt)
            us.append(pp(self.net, x, seq_ori))
        self.restore()
        return torch.stack(us, 0)


class PostHocDropout:
    """Insert dropout (p=0.1) after every UFold conv block during sampling only."""

    def __init__(self, net, p=0.1):
        self.net, self.p, self.on = net, p, False
        for name in ['Conv1', 'Conv2', 'Conv3', 'Conv4', 'Conv5', 'Up_conv5', 'Up_conv4', 'Up_conv3', 'Up_conv2']:
            getattr(net, name).register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        return F.dropout(out, p=self.p, training=True) if self.on else out

    dropped = 0                                               # passes discarded because they returned NaN

    @torch.no_grad()
    def sample(self, x, seq_ori, n):
        self.on = True
        us = [pp(self.net, x, seq_ori) for _ in range(n)]
        self.on = False
        ok = [u for u in us if torch.isfinite(u).all()]
        PostHocDropout.dropped += len(us) - len(ok)
        return torch.stack(ok if len(ok) >= 2 else us, 0)


def onehot_to_seq(x, L):
    return ''.join('AUCG'[int(np.argmax(r))] if r.sum() > 0 else 'N' for r in x[:L])


def vienna_bpp(seq):
    import RNA
    fc = RNA.fold_compound(seq.replace('N', 'A'))
    fc.pf()
    return np.array(fc.bpp())[1:, 1:]                       # (L, L), upper triangle i < j


def pair_auroc_for_sigma(net, val_items, sigma):
    svd = FastSVD(net, sigma)
    sc, lab = [], []
    for contacts, x, L, seq_ori in val_items:
        with torch.no_grad():
            u = pp(net, x, seq_ori)[0, :L, :L]
        idx = torch.nonzero(torch.triu(u > 0.5, 1))
        if len(idx) == 0:
            continue
        var = svd.sample(x, seq_ori, N_SAMPLES)[:, 0, :L, :L].var(0)
        sc += var[idx[:, 0], idx[:, 1]].cpu().tolist()
        lab += (contacts[0, :L, :L][idx[:, 0].cpu(), idx[:, 1].cpu()] == 0).int().tolist()
    return float(roc_auc_score(lab, sc)) if len(set(lab)) == 2 else float('nan')


def boot_ci(y, s, groups, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    pos = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(B):
        take = np.concatenate([pos[g] for g in rng.choice(ug, len(ug))])
        if len(np.unique(y[take])) == 2:
            vals.append(roc_auc_score(y[take], s[take]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=str(ROOT / 'models' / 'ufold_real_TR0_seed0' / 'best.pt'))
    ap.add_argument('--tests', nargs='+', default=['TS0', 'bpnew'])
    ap.add_argument('--max_seqs', type=int, default=0, help='smoke test only')
    ap.add_argument('--val_for_sigma', type=int, default=200)
    ap.add_argument('--tag', default='pilot')
    a = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    out = ROOT / 'results' / a.tag
    out.mkdir(parents=True, exist_ok=True)

    net = FCNNet(img_ch=17).to(DEV)
    net.load_state_dict(torch.load(a.model, map_location=DEV))
    net.train()                                              # UFold's test protocol (BatchNorm on per-sequence statistics)

    def items(name, n_max):
        gen = RNASSDataGenerator(str(UF / 'data') + '/', name)
        dl = data.DataLoader(Dataset_FCN(gen), batch_size=1, shuffle=False, num_workers=0)  # GPU features, no forked workers
        for n, (contacts, x, _, L, seq_ori, nm, _, _) in enumerate(dl):
            if n_max and n >= n_max:
                break
            yield contacts.float(), x.float().to(DEV), int(L), seq_ori.float().to(DEV), nm[0], seq_ori[0].numpy()

    # sigma chosen on validation (VL0), never on test
    val_items = [(c, x, L, s) for c, x, L, s, _, _ in items('VL0_real.cPickle', a.val_for_sigma)]
    sig_grid = {str(s): pair_auroc_for_sigma(net, val_items, s) for s in SIGMAS}
    sigma = float(max(sig_grid, key=lambda k: -1 if np.isnan(sig_grid[k]) else sig_grid[k]))
    print('validation pair AUROC by sigma', sig_grid, '-> sigma', sigma, flush=True)
    svd, mcd = FastSVD(net, sigma), PostHocDropout(net)

    summary = {'model': a.model, 'sigma_chosen_on_VL0': sigma, 'val_pair_auroc_by_sigma': sig_grid,
               'n_samples': N_SAMPLES, 'tests': {}}
    seq_tables = {}
    for test in a.tests:
        fname = f'{test}.cPickle'
        rows, P = [], {m: [] for m in METHODS}
        P['label_wrong'], P['seq'] = [], []
        seqs = []
        t0 = time.time()
        for n, (contacts, x, L, seq_ori, name, x_np) in enumerate(items(fname, a.max_seqs)):
            if L > 1500:
                continue
            with torch.no_grad():
                u = pp(net, x, seq_ori)
            pred = (u > 0.5).float()
            f1 = float(evaluate_exact_new(pred.cpu()[0], contacts[0])[2])
            uL = u[0, :L, :L]
            idx = torch.nonzero(torch.triu(uL > 0.5, 1))
            v_svd = svd.sample(x, seq_ori, N_SAMPLES)[:, 0, :L, :L].var(0)
            v_mcd = mcd.sample(x, seq_ori, N_SAMPLES)[:, 0, :L, :L].var(0)
            seq = onehot_to_seq(x_np, L)
            seqs.append(seq)
            r = {'name': name, 'L': L, 'f1': f1, 'n_pred_pairs': int(len(idx)),
                 'n_true_pairs': int(torch.triu(contacts[0, :L, :L], 1).sum())}
            if len(idx):
                i, j = idx[:, 0], idx[:, 1]
                wrong = (contacts[0, :L, :L][i.cpu(), j.cpu()] == 0).int().tolist()
                P['SVD perturbation (ours)'] += v_svd[i, j].cpu().tolist()
                P['MC dropout (post-hoc)'] += v_mcd[i, j].cpu().tolist()
                P['Model probability'] += (1 - uL[i, j]).cpu().tolist()
                P['label_wrong'] += wrong
                P['seq'] += [n] * len(idx)
                r['pairs'] = idx.cpu().tolist()
                r['score_svd'] = float(v_svd[i, j].mean())
                r['score_mcd'] = float(v_mcd[i, j].mean())
                r['score_prob'] = float((1 - uL[i, j]).mean())
            else:
                r['pairs'] = []
            r['sum_svd_per_nt'] = float(torch.triu(v_svd, 1).sum() / L)
            rows.append(r)
            if (n + 1) % 200 == 0:
                print(f'[{test}] {n + 1} sequences ({time.time() - t0:.0f}s)', flush=True)

        # ViennaRNA base-pair probabilities (CPU, parallel)
        with Pool(8) as pool:
            bpps = pool.map(vienna_bpp, seqs)
        for r, bpp in zip(rows, bpps):
            if r['pairs']:
                vals = [1 - bpp[i, j] for i, j in r['pairs']]
                P['ViennaRNA'] += vals
                r['score_vienna'] = float(np.mean(vals))

        # save raw scores before any metric, so nothing is lost if a metric fails
        np.savez(out / f'{test}_pairs.npz', **{k: np.array(v) for k, v in P.items()})
        json.dump(rows, open(out / f'{test}_sequences.json', 'w'))
        y = np.array(P['label_wrong'])
        g = np.array(P['seq'])
        res = {'n_sequences': len(rows), 'mean_f1': float(np.mean([r['f1'] for r in rows])),
               'n_pred_pairs': int(len(y)), 'frac_pred_pairs_wrong': float(y.mean()), 'pair_level': {}, 'sequence_level': {}}
        for m in METHODS:
            s = np.array(P[m], dtype=float)
            ok = np.isfinite(s)
            res['pair_level'][m] = {'auroc': float(roc_auc_score(y[ok], s[ok])), 'auprc': float(average_precision_score(y[ok], s[ok])),
                                    'auroc_ci95_by_sequence': boot_ci(y[ok], s[ok], g[ok]), 'n_nonfinite_dropped': int((~ok).sum())}
        # sequence level: flag F1 < 0.5 (sequences with at least one predicted pair)
        sr = [r for r in rows if r['pairs']]
        fail = np.array([int(r['f1'] < 0.5) for r in sr])
        cand = {'SVD perturbation (ours)': 'score_svd', 'MC dropout (post-hoc)': 'score_mcd',
                'Model probability': 'score_prob', 'ViennaRNA': 'score_vienna'}
        f1s = np.array([r['f1'] for r in sr])
        for m, k in cand.items():
            s = np.array([r.get(k, np.nan) for r in sr], dtype=float)
            ok = np.isfinite(s)
            res['sequence_level'][m] = {'auroc_f1_below_0.5': float(roc_auc_score(fail[ok], s[ok])) if len(set(fail[ok])) == 2 else None,
                                        'spearman_with_f1': float(spearmanr(s[ok], f1s[ok])[0]), 'n_nonfinite_dropped': int((~ok).sum())}
        for m, s in {'Sequence length (no uncertainty)': [r['L'] for r in sr],
                     'Predicted pairs per nt, inverted (no uncertainty)': [-r['n_pred_pairs'] / r['L'] for r in sr]}.items():
            res['sequence_level'][m] = {'auroc_f1_below_0.5': float(roc_auc_score(fail, s)) if len(set(fail)) == 2 else None,
                                        'spearman_with_f1': float(spearmanr(s, [r['f1'] for r in sr])[0])}
        res['n_sequences_with_pred_pairs'] = len(sr)
        res['n_sequences_f1_below_0.5'] = int(fail.sum())
        summary['tests'][test] = res
        seq_tables[test] = rows
        json.dump(summary, open(out / 'summary.json', 'w'), indent=2)   # save after every test set
        print(json.dumps({test: {k: res[k] for k in ['n_sequences', 'mean_f1', 'frac_pred_pairs_wrong']}}), flush=True)
        for m in METHODS:
            print(f'  pair AUROC {m:26s} {res["pair_level"][m]["auroc"]:.3f}', flush=True)

    # Q3: separate new-family sequences (bpnew) from TS0 by the sequence score
    if {'TS0', 'bpnew'} <= set(seq_tables):
        summary['family_shift'] = {}
        for m, k in {'SVD perturbation (ours)': 'score_svd', 'MC dropout (post-hoc)': 'score_mcd',
                     'Model probability': 'score_prob', 'ViennaRNA': 'score_vienna'}.items():
            a0 = [r[k] for r in seq_tables['TS0'] if k in r and np.isfinite(r[k])]
            a1 = [r[k] for r in seq_tables['bpnew'] if k in r and np.isfinite(r[k])]
            summary['family_shift'][m] = {'auroc_bpnew_vs_TS0': float(roc_auc_score([0] * len(a0) + [1] * len(a1), a0 + a1))}
    summary['mc_dropout_passes_dropped_for_nan'] = PostHocDropout.dropped
    json.dump(summary, open(out / 'summary.json', 'w'), indent=2)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
