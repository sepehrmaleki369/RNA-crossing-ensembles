"""Run the other nine published splits per sim level and two matched-size replicates."""
import fcntl
import json
import math
import pickle
import random
import statistics
import subprocess
import sys
from pathlib import Path

import eval_homology_splits as evaluation
import build_homology_pickles as splits

ROOT = splits.R
LOG = ROOT / 'logs/extended'
OUT = ROOT / 'results/analysis/extended'
BASE = json.loads((splits.OUT_JS / 'split_stats.json').read_text())
TARGET = {'hl': (262, 29), 'sim': (76, 19)}


def train(fold, mode, seed):
    tag = fold['tag']
    model = f'ufold_{mode}_{tag}'
    folder = ROOT / 'models' / model
    folder.mkdir(exist_ok=True)
    files = []
    test = json.loads((splits.OUT_JS / f'{tag}_test.json').read_text())
    used = {r['name'] for r in test}
    assert len(used) == len(test) == fold['n_test']
    manifest = dict(tag=tag, seed=seed)
    for part, count in zip(('train', 'valid'), TARGET['hl' if tag.startswith('hl') else 'sim']):
        src = splits.OUT_PK / f'hom_{tag}_{part}.cPickle'
        records = pickle.loads(src.read_bytes())
        assert len(records) == fold['n_' + part]
        if mode != 'hom':
            src = splits.OUT_PK / f'{mode}_{tag}_{part}.cPickle'
            records = random.Random(f'{seed}/{tag}/{part}').sample(records, count)
            src.write_bytes(pickle.dumps(records))
        ids = [r.name for r in records]
        assert len(set(ids)) == len(ids) and used.isdisjoint(ids)
        used.update(ids)
        manifest[part] = ids
        files.append(src.name)
    meta = folder / 'split.json'
    if meta.exists() and json.loads(meta.read_text()) != manifest:
        raise ValueError(f'Incompatible split for {model}')
    evaluation.save(meta, manifest)
    log = folder / 'train_log.json'
    def complete():
        if not log.exists() or not (folder / 'best.pt').is_file():
            return False
        try:
            result = json.loads(log.read_text())
        except json.JSONDecodeError:
            return False
        return (len(result['log']) == 30 and result['best_val_f1'] >= 0 and
                [result['train_data'], result['val_data']] == files and
                all(math.isfinite(row['train_loss']) for row in result['log']))
    if not complete():
        print('Train', model, flush=True)
        with (LOG / f'{model}.log').open('a') as stream:
            subprocess.run([sys.executable, 'code/train_ufold_real.py', '--epochs', '30', '--seed', str(seed),
                            '--train_pickle', files[0], '--val_pickle', files[1], '--out_name', model],
                           cwd=ROOT, check=True, stdout=stream, stderr=subprocess.STDOUT)
        if not complete():
            raise RuntimeError(model)
    result = evaluation.evaluate(fold, mode)
    print('Evaluated', model, result['n'], result['F1'], flush=True)
    return result


def sim_folds():
    records = splits.archiveii_records()
    all_folds = []
    for path in sorted((splits.X / 'sim_folds_split').glob('sim*.csv')):
        folds = splits.read_split(path)
        assert set(folds) == {str(i) for i in range(10)}
        for index in range(1, 10):
            tag = f'{path.stem}_f{index}'
            splits.write_fold(tag, folds[str(index)], records, all_folds)
    assert len(all_folds) == 54
    evaluation.save(OUT / 'additional_splits.json', all_folds)
    return all_folds


def aggregate(rows):
    return dict(n_runs=len(rows), mean_F1=statistics.mean(r['F1'] for r in rows),
                sd_F1=statistics.stdev(r['F1'] for r in rows), runs=rows)


def main():
    group = sys.argv[1]
    lock = (LOG / f'{group}.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if group == 'sim':
        folds = sim_folds()
        base = json.loads((OUT.parent / 'homology_splits.json').read_text())
        rows = [r for r in base if r['tag'].startswith('sim')]
        for fold in folds:
            rows.append(train(fold, 'hom', 0))
        assert len({r['tag'] for r in rows}) == len(rows) == 60
        results = {f'sim{level}': aggregate([r for r in rows if r['tag'].startswith(f'sim{level}_')])
                   for level in range(40, 100, 10)}
        assert all(v['n_runs'] == 10 for v in results.values())
        evaluation.save(OUT / 'similarity_10_splits.json', results)
    elif group == 'replicates':
        assert len(BASE) == 15
        original = {r['tag']: r for r in json.loads((OUT.parent / 'homology_splits_matched.json').read_text())}
        results = {}
        for fold in BASE:
            tag = fold['tag']
            rows = [dict(original[tag], seed=0)]
            for seed in [1, 2]:
                row = train(fold, f'repeat{seed}', seed)
                rows.append(dict(row, seed=seed))
            assert len({(r['n'], r['n_train'], r['n_valid']) for r in rows}) == 1
            results[tag] = aggregate(rows)
        evaluation.save(OUT / 'matched_3_seeds.json', results)
    else:
        raise ValueError(group)
    print('Completed', group, flush=True)


if __name__ == '__main__':
    main()
