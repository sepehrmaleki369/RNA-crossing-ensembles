"""Fit the pair calibrators on inner validation examples and score the disjoint selector rows."""
import fcntl
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

import crossfit_archive as experiment
import strict_archive as archive
from analysis_selection import bpp_of_pairs
from eval_homology_splits import save

OUT = experiment.OUT
LOG = experiment.LOG
FAMILIES = experiment.FAMILIES


@torch.no_grad()
def validation_data(net, records, pool):
    rows, jobs = [], []
    for record in records:
        x, oh, size = archive.features(record['seq'])
        logits = net(x)
        u = archive.postprocess(logits, oh, 0.01, 0.1, 100, 1.6, True, 1.5)[0, :size, :size]
        pairs = torch.nonzero(torch.triu(u > 0.5, 1)).tolist()
        rows.append(dict(record, pred=pairs))
        jobs.append((record['seq'], pairs))
    for row, probs in zip(rows, pool.map(bpp_of_pairs, jobs, chunksize=4), strict=True):
        row['pred'] = [p + [v] for p, v in zip(row['pred'], probs, strict=True)]
    return {'records': rows, 'columns': ['i', 'j', 'vienna']}


def build(tag, data, pool):
    work = OUT / tag
    manifest = archive.read(work / 'split.json')
    by_id = {r['name']: r for records in data.values() for r in records}
    paths = [experiment.model_path(tag, seed) / 'best.pt' for seed in experiment.SEEDS]
    for path in paths:
        history = archive.read(path.parent / 'train_log.json')
        assert len(history['log']) == 30
        assert history['train_data'] == f'crossfit_{tag}_train.cPickle'
        assert history['val_data'] == f'crossfit_{tag}_valid.cPickle'
    torch.manual_seed(0)
    nets = [archive.network(path) for path in paths]
    svd = archive.FastSVD(nets[0], 0.2)
    dropout = archive.PostHocDropout(nets[0])
    calibration = work / 'calibration.json'
    if calibration.exists():
        cal = archive.read(calibration)
        assert cal['ids'] == manifest['valid']
    else:
        valid = [by_id[name] for name in manifest['valid']]
        print('Calibrating', tag, len(valid), flush=True)
        observed = validation_data(nets[0], valid, pool)
        cal = archive.calibrate(tag, nets[0], svd, dropout, valid, pool, data=observed)
        cal['ids'] = manifest['valid']
        save(calibration, cal)
    print('Calibrated', tag, cal['beta'], flush=True)
    sentences = [by_id[name]['seq'] for name in manifest['train']]
    vectors = np.stack([archive.tools.kmer_vec(s) for s in sentences])
    lengths = np.array([len(s) for s in sentences])
    mean, std = lengths.mean(), lengths.std()
    rows = []
    names = manifest['fit']
    for offset in range(0, len(names), 32):
        path = work / f'chunk_{offset:04d}.json'
        batch = names[offset:offset + 32]
        if path.exists():
            chunk = archive.read(path)
            assert list(chunk) == batch
            rows.extend(chunk.values())
            continue
        torch.manual_seed(offset)
        pending = {}
        for name in batch:
            record = by_id[name]
            seq = record['seq']
            pred, structs = archive.inference(seq, nets, svd, dropout, cal, check=offset == 0)
            job = (seq, pred, record['true_pairs'], archive.COLUMNS, cal['beta'], structs)
            pending[name] = pool.submit(archive.candidates, job)
        chunk = {}
        for name, future in pending.items():
            row = future.result()
            seq = by_id[name]['seq']
            sims = np.sort(vectors @ archive.tools.kmer_vec(seq))[-5:]
            row['seq'].update(fam_max=float(sims[-1]), fam_top5=float(sims.mean()),
                              len_z=float((len(seq) - mean) / (std + 1e-9)))
            assert all(math.isfinite(v) for d in [row['seq'], *row['cands'].values()] for v in d.values())
            chunk[name] = row
        save(path, chunk)
        rows.extend(chunk.values())
        print('Scored', tag, len(rows), '/', len(names), flush=True)
    assert len(rows) == len(names)
    (work / 'scored').touch()


def main():
    lock = (LOG / 'features.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    data = experiment.records()
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(abs, range(8)))
        for outer in FAMILIES:
            for i in range(2):
                tag = f'{outer}_{i}'
                folder = OUT / tag
                if (folder / 'scored').exists():
                    continue
                while not (folder / 'trained').exists():
                    if not os.path.exists('/proc/' + sys.argv[1]):
                        raise RuntimeError('Training stopped before ' + tag)
                    time.sleep(20)
                build(tag, data, pool)
    print('All 18 inner splits scored', flush=True)


if __name__ == '__main__':
    main()
