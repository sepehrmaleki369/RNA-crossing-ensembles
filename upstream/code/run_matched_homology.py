"""Subsample within each original train/validation split. Keep test IDs unchanged."""
import json
import os
import pickle
import random
import subprocess
import sys
from pathlib import Path

import build_homology_pickles as splits

ROOT = splits.R
sizes = {'hl': (262, 29), 'sim': (76, 19)}
seed = 0


def main():
    for fold in json.loads((splits.OUT_JS / 'split_stats.json').read_text()):
        tag = fold['tag']
        target = sizes['hl' if tag.startswith('hl') else 'sim']
        if (fold['n_train'], fold['n_valid']) == target:
            print('Reuse', tag, flush=True)
            continue
        model = 'ufold_matched_' + tag
        directory = ROOT / 'models' / model
        directory.mkdir(exist_ok=True)
        manifest = {'source': tag, 'seed': seed}
        inputs = []
        for part, count in zip(('train', 'valid'), target):
            source = splits.OUT_PK / f'hom_{tag}_{part}.cPickle'
            records = pickle.loads(source.read_bytes())
            assert len(records) == fold['n_' + part]
            chosen = random.Random(f'{seed}/{tag}/{part}').sample(records, count)
            manifest[part] = [r.name for r in chosen]
            path = splits.OUT_PK / f'matched_{tag}_{part}.cPickle'
            path.write_bytes(pickle.dumps(chosen))
            inputs.extend(['--' + ('val' if part == 'valid' else part) + '_pickle', path.name])
        ids = {r['name'] for r in json.loads((splits.OUT_JS / f'{tag}_test.json').read_text())}
        assert not ids.intersection(manifest['train'] + manifest['valid'])
        assert not set(manifest['train']).intersection(manifest['valid'])
        meta = directory / 'subset.json'
        if meta.exists() and json.loads(meta.read_text()) != manifest:
            raise ValueError(f'Existing subset differs for {tag}')
        meta.write_text(json.dumps(manifest, indent=2))
        log = directory / 'train_log.json'
        if log.exists() and len(json.loads(log.read_text())['log']) == 30 and (directory / 'best.pt').exists():
            continue
        print('Training', tag, target, flush=True)
        with (ROOT / 'logs' / 'completion' / f'matched_{tag}.log').open('w') as stream:
            subprocess.run([sys.executable, str(ROOT / 'code/train_ufold_real.py'), '--epochs', '30',
                            '--seed', str(seed), '--out_name', model, *inputs], check=True,
                           stdout=stream, stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS='4'))
        print('Trained', tag, flush=True)
    print('Matched training complete')


if __name__ == '__main__':
    main()
