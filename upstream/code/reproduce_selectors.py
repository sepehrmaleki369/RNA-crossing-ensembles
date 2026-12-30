"""Refit the nine ridge models from the distributed feature arrays on CPU."""
import json
from pathlib import Path

import numpy as np

import lofo_unc_ablation as selector
from gate_analysis import boot
from rna_selector_controls import fit_predict

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'benchmarks'
REPORTS = ROOT / 'reports/results_2026-12-25/extended/analysis'
FULL = 'Tool disagreement + everything else'


def load(name):
    with np.load(DATA / f'{name}.npz', allow_pickle=False) as source:
        data = dict(source)
    assert data['methods'].tolist() == selector.CANDS
    return data


def fit(data, training, weights, columns=None):
    s, c, y = training
    test_s, test_c = data['sequence'], data['candidate']
    if columns is not None:
        seq, cand = columns
        s, c = s[:, seq], c[:, :, cand]
        test_s, test_c = test_s[:, seq], test_c[:, :, cand]
    choices = fit_predict(s, c, y, weights, test_s, test_c, 'ridge')
    return data['f1'][np.arange(len(choices)), choices]


def consensus(data):
    agreement = data['candidate'][:, :, data['candidate_columns'].tolist().index('agree_mean')]
    return data['f1'][np.arange(len(agreement)), agreement.argmax(axis=1)]


def verify(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0)


def main():
    paper = json.loads((REPORTS / 'paper_comparison.json').read_text())
    crossfit = json.loads((REPORTS / 'crossfit_comparison.json').read_text())
    validation = load('VL0')
    train = [validation[k] for k in ['sequence', 'candidate', 'f1']]
    for ds in ['TS0', 'bpnew']:
        data = load(ds)
        report = paper[ds]
        base = consensus(data)
        learned = fit(data, train, np.ones(len(train[0])))
        verify(base.mean(), report['means']['consensus, no learning'])
        verify(learned.mean(), report['means']['selector: all uncertainty'])
        delta, interval = boot(learned, base)
        verify(delta, report['delta'])
        verify(interval, report['ci'])
        print(f"{ds}  consensus {base.mean():.3f}  ridge {learned.mean():.3f}  "
              f"paired difference {delta:.3f} [{interval[0]:.3f}, {interval[1]:.3f}]")
    means = []
    for family in selector.FAMS:
        data = load('ArchiveII_' + family)
        counts = data['training_counts']
        weights = np.concatenate([np.full(n, 1 / n) for n in counts])
        weights /= weights.mean()
        report = crossfit['families'][family]['means']
        base = consensus(data)
        verify(base.mean(), report['Consensus'])
        scores = [base.mean()]
        for prefix, name in [('original', 'Original fit'), ('out_of_fold', FULL)]:
            train = [data[prefix + '_' + k] for k in ['sequence', 'candidate', 'f1']]
            result = fit(data, train, weights)
            verify(result.mean(), report[name])
            scores.append(result.mean())
        means.append(scores)
        print(f'{family:11s}  consensus {scores[0]:.3f}  original {scores[1]:.3f}  out-of-fold {scores[2]:.3f}')
    averages = np.mean(means, axis=0)
    verify(averages, [crossfit['family_means'][k] for k in ['Consensus', 'Original fit', FULL]])
    print('ArchiveII family means  consensus %.3f  original %.3f  out-of-fold %.3f' % tuple(averages))


if __name__ == '__main__':
    main()
