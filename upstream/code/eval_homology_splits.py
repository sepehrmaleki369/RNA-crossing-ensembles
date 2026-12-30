"""Evaluate UFold checkpoints on each split's own test set with the project scoring protocol."""
import argparse
import json
import os
import pickle
from pathlib import Path

import torch
import predict_pairs as predict
import rna_metrics as metrics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data_raw/homology'
OUT = ROOT / 'results/analysis/homology'


def save(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=1, allow_nan=False))
    os.replace(temp, path)


@torch.no_grad()
def evaluate(fold, mode):
    tag = fold['tag']
    reuse = mode == 'matched' and tag in ('hl16', 'sim40_f0')
    source = 'hom' if reuse else mode
    model = ROOT / 'models' / f'ufold_{source}_{tag}'
    test = json.loads((DATA / f'{tag}_test.json').read_text())
    history = json.loads((model / 'train_log.json').read_text())
    assert len(history['log']) == 30
    parts = []
    for key in ('train_data', 'val_data'):
        records = pickle.loads((ROOT / 'code/UFold/data' / history[key]).read_bytes())
        parts.append({r.name for r in records})
        assert len(parts[-1]) == len(records)
    train, valid = parts
    expected = (fold['n_train'], fold['n_valid']) if mode == 'hom' else (
        (262, 29) if tag.startswith('hl') else (76, 19))
    assert (len(train), len(valid)) == expected
    ids = {r['name'] for r in test}
    assert len(ids) == len(test) == fold['n_test']
    assert not (train & valid or (train | valid) & ids)
    result = OUT / f'{source}_{tag}.json'
    deps = [model / 'best.pt', DATA / f'{tag}_test.json', Path(__file__)]
    if result.exists() and result.stat().st_mtime > max(p.stat().st_mtime for p in deps):
        return json.loads(result.read_text())['summary']
    net = predict.E.FCNNet(img_ch=17).to(predict.E.DEV)
    net.load_state_dict(torch.load(model / 'best.pt', map_location=predict.E.DEV, weights_only=True))
    net.train()  # UFold uses single-sequence BatchNorm during testing.
    predictions = []
    truth = []
    lengths = []
    per_sequence = []
    failed = []
    for record in test:
        x, oh, length = predict.features(record['seq'])
        contact = predict.E.pp(net, x, oh)[0, :length, :length]
        if torch.isfinite(contact).all():
            pairs = torch.nonzero(torch.triu(contact > 0.5, 1)).tolist()
        else:
            # Keep failed structures in the denominator. Record IDs for a finite-only sensitivity check.
            failed.append(record['name'])
            pairs = []
        true_pairs = record['true_pairs']
        predictions.append(pairs)
        truth.append(true_pairs)
        lengths.append(length)
        per_sequence.append({'name': record['name'], 'f1': metrics.score(pairs, true_pairs, length)[2]})
    summary = dict(tag=tag, model=model.name, n_train=len(train), n_valid=len(valid),
                   **metrics.row(predictions, truth, lengths))
    finite = [r['f1'] for r in per_sequence if r['name'] not in failed]
    summary['failed_ids'] = failed
    summary['F1_finite_only'] = sum(finite) / len(finite) if finite else None
    save(result, dict(summary=summary, per_sequence=per_sequence))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--matched', action='store_true')
    args = parser.parse_args()
    mode = 'matched' if args.matched else 'hom'
    OUT.mkdir(exist_ok=True)
    summaries = []
    for fold in json.loads((DATA / 'split_stats.json').read_text()):
        row = evaluate(fold, mode)
        print(mode, row['tag'], row['n'], row['F1'], flush=True)
        summaries.append(row)
    assert len(summaries) == 15
    save(OUT.parent / ('homology_splits_matched.json' if args.matched else 'homology_splits.json'), summaries)
