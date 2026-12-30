"""Check all outer splits and rerun the eight ArchiveII analyses in an isolated directory."""
import json
import math
import sys
from pathlib import Path

import lofo_unc_ablation as selector
import lofo_disagreement_ablation
import rna_complementarity
import rna_selector_controls
import rna_significance
import rna_selective
import rna_metrics
import rna_pseudoknot

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/analysis/extended'
FOLDS = OUT / 'leakfree'
FAMILIES = selector.FAMS


def read(path):
    return json.loads(path.read_text())


def verify():
    expected = {}
    for fam in FAMILIES:
        test = read(ROOT / 'data_raw/ArchiveII_famfold' / f'{fam}_test.json')
        baseline = read(ROOT / 'results/hfold' / f'pred_scored2_AII_AII_{fam}_test.json')['records']
        assert all(all(a[k] == b[k] for k in ('name', 'seq', 'true_pairs'))
                   for a, b in zip(test, baseline, strict=True))
        expected[fam] = [r['name'] for r in test]
    all_ids = set().union(*expected.values())
    assert len(all_ids) == sum(map(len, expected.values())) == 3865
    audits = {}
    for outer in FAMILIES:
        folder = FOLDS / f'outer_{outer}'
        assert (folder / '.done').exists()
        cal = read(folder / 'calibration.json')
        audit = cal['split']
        train, val, test = [set(audit[k]) for k in ('train_ids', 'calibration_ids', 'test_ids')]
        assert audit['outer'] == outer and test == set(expected[outer])
        assert not (train & test or val & test or train & val)
        assert train | val | test == all_ids
        for fam in FAMILIES:
            file = read(folder / f'lofo_tools_{fam}.json')
            assert file['outer'] == outer and file['names'] == expected[fam]
            assert len(file['recs']) == len(expected[fam])
            for row in file['recs']:
                assert set(row['cands']) == set(selector.CANDS)
                for sf, cf in selector.GROUPS.values():
                    assert all(k in row['seq'] for k in sf)
                    assert all(k in c for c in row['cands'].values() for k in cf)
        audits[outer] = dict(train=len(train), calibration=len(val), test=len(test),
                             train_test_overlap=len(train & test), calibration_test_overlap=len(val & test),
                             beta=cal['beta'], feature_rows=3865)
        print('Verified', outer, audits[outer], flush=True)
    (OUT / 'split_audit.json').write_text(json.dumps(audits, indent=2))


def main():
    verify()
    selector.LEAKFREE = True
    sys.argv = [sys.argv[0], '--aii', '--leakfree']
    for module in (selector, lofo_disagreement_ablation, rna_complementarity, rna_selector_controls,
                   rna_significance, rna_selective, rna_metrics, rna_pseudoknot):
        module.A = OUT
        print('Running', module.__name__, flush=True)
        module.main()
    scores = [read(OUT / 'lofo_unc_ablation_lf.json')['pooled']['all uncertainty'],
              read(OUT / 'lofo_disagreement_ablation_lf.json')['pooled']['Tool disagreement + everything else'],
              read(OUT / 'rna_selector_controls_lf.json')['results']['all uncertainty (ridge)']['pooled_mean'],
              read(OUT / 'rna_metrics_aii_lf.json')['ArchiveII']['pooled']['selector: all uncertainty']['F1'],
              next(iter(read(OUT / 'rna_significance_lf.json')['scenarios'].values()))['mean_f1']['selector: all uncertainty'],
              next(iter(read(OUT / 'rna_selective_lf.json')['scenarios'].values()))['mean_f1_full_coverage']]
    assert all(math.isclose(score, scores[0]) for score in scores)
    print('Completed strict reports', scores, flush=True)


if __name__ == '__main__':
    main()
