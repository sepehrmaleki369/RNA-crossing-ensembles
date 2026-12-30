"""Rebuild nine-candidate ArchiveII features with one training and calibration split per outer fold."""
import argparse
import fcntl
import json
import math
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

import lofo_tools as tools
import lofo_unc_ablation as selector
import score_pairs_v2 as scoring
import soft_constraints as constraints
from eval_homology_splits import save
from predict_pairs import features
from eval_uncertainty_rna import DEV, FCNNet, FastSVD, PostHocDropout, postprocess

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data_raw/ArchiveII_famfold'
OUTPUT = ROOT / 'results/analysis/extended'
COLUMNS = {'raw_prob': 2, 'rawprob_svd_lr': 3, 'rawprob_mc_lr': 4}
N = 20


def read(path):
    return json.loads(path.read_text())


def verify_split(fam):
    test = read(DATA / f'{fam}_test.json')
    valid = read(DATA / f'{fam}_valid.json')
    train, val = [pickle.loads((ROOT / 'code/UFold/data' / f'AII_{fam}_{part}.cPickle').read_bytes())
                  for part in ('train', 'valid')]
    assert [r.name for r in val] == [r['name'] for r in valid]
    ids = {r['name'] for r in test}
    seqs = {r['seq'] for r in test}
    for records in (train, val):
        assert ids.isdisjoint(r.name for r in records)
        assert seqs.isdisjoint(''.join('AUCG'[idx] for idx in np.argmax(r.seq[:r.length], axis=1)) for r in records)
    assert {r.name for r in train}.isdisjoint(r.name for r in val)
    sources = []
    for suffix in ('', '_seed1', '_seed2'):
        folder = ROOT / 'models' / f'ufold_AII_{fam}{suffix}'
        history = read(folder / 'train_log.json')
        assert history['train_data'] == f'AII_{fam}_train.cPickle'
        assert history['val_data'] == f'AII_{fam}_valid.cPickle'
        assert len(history['log']) == 30
        sources.append(folder / 'best.pt')
    return sources, valid, dict(outer=fam, train_ids=[r.name for r in train],
                                calibration_ids=[r['name'] for r in valid], test_ids=sorted(ids))


def network(path):
    net = FCNNet(img_ch=17).to(DEV)
    net.load_state_dict(torch.load(path, map_location=DEV, weights_only=True))
    return net.train()


def calibrate(fam, net, svd, dropout, valid, pool, data=None):
    # Only the outer fold validation records enter cross-fitting, the final fits and the beta grid.
    if data is None:
        data = read(ROOT / 'results/hfold' / f'pred_scored_AII_{fam}_valid.json')
    assert all(all(a[k] == b[k] for k in ('name', 'seq', 'true_pairs'))
               for a, b in zip(valid, data['records'], strict=True))
    rows = scoring.features(net, svd, dropout, data, N)
    labels = np.array([r['y'] for r in rows])
    heads = {}
    for key, options in [('svd', scoring.SVD_SETS), ('mc', scoring.MC_SETS)]:
        auc = {name: scoring.crossfit(rows, scoring.BASE + fs) for name, fs in options.items()}
        cols = ['raw_prob'] + options[max(auc, key=auc.get)]
        x = np.array([[r[c] for c in cols] for r in rows])
        predict, weights = scoring.fit_logreg(x, labels)
        head = dict(features=cols, mean=x.mean(0).tolist(), std=(x.std(0) + 1e-9).tolist(),
                    weights=weights, validation_auc=auc)
        assert np.allclose(predict(x), logits(rows, head))
        heads[key] = head
    records = [dict(seq=r['seq'], pred=[], _C=COLUMNS) for r in valid]
    for row in rows:
        k = row['rec']
        pair = data['records'][k]['pred'][row['pi']]
        records[k]['pred'].append(pair[:2] + [row['raw_prob']])
    values = {}
    for beta in constraints.SCORES['raw prob'][1]:
        folds = pool.map(constraints.fold_sc, constraints.jobs_for(records, None, beta, 0.0), chunksize=4)
        values[beta] = float(np.mean([tools.prf(p, r['true_pairs'])[2] for p, r in zip(folds, valid, strict=True)]))
    return dict(heads=heads, beta=max(values, key=values.get), beta_grid=values)


def logits(rows, head):
    x = np.asarray([[r[c] for c in head['features']] for r in rows])
    z = (x - head['mean']) / head['std']
    return z @ head['weights'][:-1] + head['weights'][-1]


def samples(logit, oh, length, check):
    # UFold postprocessing operates independently along the sample dimension.
    u = postprocess(logit, oh, 0.01, 0.1, 100, 1.6, True, 1.5)[:, :length, :length]
    if check:
        for k in (0, 3, 3 + N):
            single = postprocess(logit[k:k+1], oh, 0.01, 0.1, 100, 1.6, True, 1.5)[0, :length, :length]
            assert torch.equal(single > 0.5, u[k] > 0.5)
    idx = torch.nonzero(torch.triu(u > 0.5, 1))
    prob = torch.sigmoid(logit[idx[:, 0], idx[:, 1], idx[:, 2]]).cpu().tolist()
    batch = [[] for _ in range(len(logit))]
    for (k, i, j), p in zip(idx.tolist(), prob):
        batch[k].append([i, j, round(p, 5)])
    return dict(ens=batch[:3], svd=batch[3:3+N], mc=batch[3+N:])


@torch.no_grad()
def inference(seq, nets, svd, dropout, calibration, check=False):
    x, oh, length = features(seq)
    base = torch.cat([net(x) for net in nets])
    sv = scoring.logits_svd(svd, x, N)[:, 0]
    mc = scoring.logits_mc(dropout, nets[0], x, N)[:, 0]
    structs = samples(torch.cat([base, sv, mc]), oh, length, check)
    pairs = structs['ens'][0]
    pred = []
    if pairs:
        i, j = torch.tensor([p[:2] for p in pairs], device=DEV).T
        # The two raw-probability heads do not use Vienna columns or labels at prediction time.
        rows = scoring.pair_rows(0, dict(pred=pairs, true_pairs=[]), 2, base[0, i, j].cpu(),
                                 sv[:, i, j].cpu(), mc[:, i, j].cpu())
        scores = [logits(rows, calibration['heads'][k]) for k in ('svd', 'mc')]
        for pair, row, a, b in zip(pairs, rows, *scores, strict=True):
            pred.append(pair[:2] + [row['raw_prob'], float(a), float(b)])
    return pred, structs


def candidates(job):
    tools.LC.BLENDS = [('const', 0.3, 1.0)]
    row = tools.work(job, include_contrafold=False)
    assert set(row['cands']) == set(selector.CANDS)
    return row


def build(fam, output, pool, smoke):
    sources, valid, audit = verify_split(fam)
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    net = network(sources[0])
    svd, dropout = FastSVD(net, 0.2), PostHocDropout(net)
    cache = output / 'calibration.json'
    if cache.exists():
        cal = read(cache)
        assert cal['split'] == audit
    else:
        print('Calibrating', fam, len(valid), flush=True)
        cal = calibrate(fam, net, svd, dropout, valid, pool)
        cal['split'] = audit
        save(cache, cal)
    print('Calibration', fam, cal['beta'], flush=True)
    nets = [net] + [network(p) for p in sources[1:]]
    ref, (mean, std) = tools.train_set(fam)
    assert len(ref) == len(audit['train_ids'])
    for target in ([fam, 'telomerase'] if smoke else selector.FAMS):
        dest = output / f'lofo_tools_{target}.json'
        records = read(DATA / f'{target}_test.json')
        if smoke:
            records = records[:3]
        names = [r['name'] for r in records]
        if dest.exists():
            saved = read(dest)
            assert saved['names'] == names and len(saved['recs']) == len(records)
            continue
        # Deterministic per-family RNG permits resuming after each complete file.
        torch.manual_seed(0)
        rows = []
        for start in range(0, len(records), 32):
            pending = []
            for r in records[start:start + 32]:
                seq = r['seq']
                pred, structs = inference(seq, nets, svd, dropout, cal, smoke)
                job = (seq, pred, r['true_pairs'], COLUMNS, cal['beta'], structs)
                pending.append((seq, pool.submit(candidates, job)))
            for seq, future in pending:
                row = future.result()
                sims = np.sort(ref @ tools.kmer_vec(seq))[-5:]
                row['seq'].update(fam_max=float(sims[-1]), fam_top5=float(sims.mean()),
                                  len_z=(len(seq) - mean) / (std + 1e-9))
                rows.append(row)
            print('Built', fam, target, len(rows), '/', len(records), flush=True)
        assert len(rows) == len(names)
        for row in rows:
            assert all(math.isfinite(v) for d in [row['seq'], *row['cands'].values()] for v in d.values())
        tmp = dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(family=target, outer=fam, names=names, n=len(rows), recs=rows), allow_nan=False))
        tmp.replace(dest)
    (output / '.done').touch()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    root = OUTPUT / ('smoke' if args.smoke else 'leakfree')
    root.mkdir(exist_ok=True)
    lock = (root / 'lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(abs, range(8)))  # Start CPU workers before CUDA initialization.
        for family in (['23s'] if args.smoke else selector.FAMS):
            build(family, root / f'outer_{family}', pool, args.smoke)
    print('Smoke complete' if args.smoke else 'All strict folds complete')


if __name__ == '__main__':
    main()
