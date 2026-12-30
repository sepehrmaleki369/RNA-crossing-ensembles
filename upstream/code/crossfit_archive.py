"""Nested ArchiveII experiment. Each fitting sequence is predicted by models blind to its group."""
import json
import math
import os
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

import strict_archive as archive
import lofo_unc_ablation as selector
from eval_homology_splits import save
from prep_archiveii import nested_part
from prep_data import to_record
import __main__
import prep_data
__main__.RNA_SS_data = prep_data.RNA_SS_data

ROOT = archive.ROOT
DATA = archive.DATA
OUT = ROOT / 'results/analysis/crossfit'
LOG = ROOT / 'logs/crossfit'
PICKLES = ROOT / 'code/UFold/data'
FAMILIES = selector.FAMS
SEEDS = (0, 1, 2)


def records():
    return {f: archive.read(DATA / f'{f}_test.json') for f in FAMILIES}


def splits(outer, data):
    pool = [(f, r) for f in FAMILIES if f != outer for r in data[f]]
    groups = [r['seq'] for _, r in pool]
    labels = [f for f, _ in pool]
    outer_seqs = {r['seq'] for r in data[outer]}
    assert outer_seqs.isdisjoint(groups)
    split = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=42)
    covered = set()
    for index, (available, fit) in enumerate(split.split(groups, labels, groups)):
        # Reserve a tenth of the complementary half for checkpoint selection and calibration.
        inner = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=73 + index)
        train, valid = next(inner.split(available, np.array(labels)[available], np.array(groups)[available]))
        parts = {'train': available[train], 'valid': available[valid], 'fit': fit}
        names = {part: [pool[i][1]['name'] for i in block] for part, block in parts.items()}
        seqs = [set(groups[i] for i in block) for block in parts.values()]
        assert sum(map(len, seqs)) == len(set.union(*seqs))
        assert sum(map(len, names.values())) == len(set().union(*names.values())) == len(pool)
        assert not covered.intersection(names['fit'])
        covered.update(names['fit'])
        tag = f'{outer}_{index}'
        work = OUT / tag
        work.mkdir(exist_ok=True)
        path = work / 'split.json'
        manifest = dict(outer=outer, index=index, **names)
        if path.exists():
            assert archive.read(path) == manifest
        else:
            save(path, manifest)
        for part in ('train', 'valid'):
            path = PICKLES / f'crossfit_{tag}_{part}.cPickle'
            if path.exists():
                assert [r.name for r in pickle.loads(path.read_bytes())] == names[part]
                continue
            rows = []
            for i in parts[part]:
                r = pool[i][1]
                pairs = nested_part([tuple(p) for p in r['true_pairs']])
                rows.append(to_record(r['name'], r['seq'], pairs))
            temp = path.with_suffix('.tmp')
            temp.write_bytes(pickle.dumps(rows))
            temp.replace(path)
        print('Split', tag, *(len(v) for v in names.values()), flush=True)
        yield tag
    assert covered == {r['name'] for _, r in pool}


def model_path(tag, seed):
    return ROOT / 'models' / f'ufold_crossfit_{tag}_seed{seed}'


def train(tag, seed):
    path = model_path(tag, seed)
    train_file, val_file = [f'crossfit_{tag}_{part}.cPickle' for part in ('train', 'valid')]
    history = path / 'train_log.json'
    if history.exists():
        log = archive.read(history)
        if len(log['log']) == 30 and (path / 'best.pt').exists():
            assert log['train_data'] == train_file and log['val_data'] == val_file
            assert all(math.isfinite(r['train_loss']) and math.isfinite(r['val_f1']) for r in log['log'])
            return
    print('Training', path.name, flush=True)
    with (LOG / (path.name + '.log')).open('a') as stream:
        subprocess.run([sys.executable, 'code/train_ufold_real.py', '--epochs', '30', '--seed', str(seed),
                        '--train_pickle', train_file, '--val_pickle', val_file, '--out_name', path.name],
                       cwd=ROOT, check=True, stdout=stream, stderr=subprocess.STDOUT)
    log = archive.read(history)
    assert len(log['log']) == 30 and (path / 'best.pt').stat().st_size > 0
    assert all(math.isfinite(r['train_loss']) and math.isfinite(r['val_f1']) for r in log['log'])
    print('Trained', path.name, flush=True)


def main():
    import fcntl
    lock = (LOG / 'training.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    data = records()
    tags = [tag for outer in FAMILIES for tag in splits(outer, data)]
    assert len(tags) == 18
    if '--prepare' in sys.argv:
        return
    with ThreadPoolExecutor(3) as pool:
        for tag in tags:
            futures = [pool.submit(train, tag, seed) for seed in SEEDS]
            for future in futures:
                future.result()
            (OUT / tag / 'trained').touch()
    print('All 54 trainings complete', flush=True)


if __name__ == '__main__':
    main()
