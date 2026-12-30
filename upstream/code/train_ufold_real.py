"""Retrain UFold on real data only (bpRNA TR0), choosing the epoch on VL0.

Same network (U_Net, 17 input channels), input features, loss (BCE with pos_weight 300 on the
L x L contact map, masked to the sequence) and optimiser (Adam, default lr) as ufold_train.py,
but WITHOUT the synthetic augmented sequences (mutated bpRNA-new) and without any test set in
training. Each epoch the model is evaluated on VL0 with UFold's own post-processing and
evaluation (exact base-pair F1); the best epoch is kept.
"""

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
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


def loader(name, shuffle):
    # num_workers=0: UFold's feature code (creatmat) runs on the GPU, which cannot be used from
    # forked data-loader workers.
    gen = RNASSDataGenerator(str(UF / 'data') + '/', name)
    return data.DataLoader(Dataset_FCN(gen), batch_size=1, shuffle=shuffle, num_workers=0, drop_last=False)


@torch.no_grad()
def evaluate(net, dl, max_n=None):
    """UFold test protocol: network in train() mode (BatchNorm on the sequence's own statistics),
    UFold post-processing, threshold 0.5, exact-match F1."""
    net.train()
    f1s = []
    for n, (contacts, x, _, L, seq_ori, _, _, _) in enumerate(dl):
        if max_n and n >= max_n:
            break
        pred = net(x.float().to(DEV))
        u = postprocess(pred, seq_ori.float().to(DEV), 0.01, 0.1, 100, 1.6, True, 1.5)
        f1s.append(float(evaluate_exact_new((u > 0.5).float().cpu()[0], contacts.float()[0])[2]))
    return float(np.mean(f1s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max_steps', type=int, default=0, help='smoke test only')
    ap.add_argument('--val_n', type=int, default=0, help='VL0 sequences per evaluation (0 = all)')
    ap.add_argument('--train_pickle', default='TR0_real.cPickle')
    ap.add_argument('--val_pickle', default='VL0_real.cPickle')
    ap.add_argument('--out_name', default=None, help='model folder name (default ufold_real_TR0_seed<seed>)')
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out = ROOT / 'models' / (a.out_name or f'ufold_real_TR0_seed{a.seed}')
    out.mkdir(parents=True, exist_ok=True)

    train_dl, val_dl = loader(a.train_pickle, True), loader(a.val_pickle, False)
    net = FCNNet(img_ch=17).to(DEV)
    opt = torch.optim.Adam(net.parameters())
    crit = torch.nn.BCEWithLogitsLoss(pos_weight=torch.Tensor([300]).to(DEV))
    log, best = [], -1.0
    steps = 0
    for ep in range(a.epochs):
        net.train()
        t0, losses = time.time(), []
        for contacts, x, _, L, _, _, _, _ in train_dl:
            pred = net(x.float().to(DEV))
            mask = torch.zeros_like(pred)
            mask[:, :L, :L] = 1
            loss = crit(pred * mask, contacts.float().to(DEV))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss))
            steps += 1
            if a.max_steps and steps >= a.max_steps:
                break
        f1 = evaluate(net, val_dl, a.val_n or None)
        log.append({'epoch': ep, 'train_loss': float(np.mean(losses)), 'val_f1': f1, 'seconds': time.time() - t0})
        print(json.dumps(log[-1]), flush=True)
        torch.save(net.state_dict(), out / 'last.pt')
        if f1 > best:
            best = f1
            torch.save(net.state_dict(), out / 'best.pt')
        json.dump({'log': log, 'best_val_f1': best, 'train_data': a.train_pickle, 'val_data': a.val_pickle}, open(out / 'train_log.json', 'w'), indent=2)
        if a.max_steps and steps >= a.max_steps:
            break


if __name__ == '__main__':
    main()
