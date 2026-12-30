"""Compare selectors on fixed outer predictions. Audit every out-of-fold fitting row."""
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

import lofo_unc_ablation as L
import rna_selector_controls as controls
import lofo_disagreement_ablation as ablations
from eval_homology_splits import save

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/analysis/crossfit'
PREVIOUS = OUT.parent / 'extended'
FAMILIES = L.FAMS
FULL = 'Tool disagreement + everything else'
OLD = 'Original fit'
CONSENSUS = 'Consensus'


def read(path):
    return json.loads(path.read_text())


def load_inner(outer, records, original):
    excluded = {r['name'] for r in records[outer]}
    by_id = {r['name']: r['seq'] for rows in records.values() for r in rows}
    all_ids = set(by_id)
    assert len(all_ids) == 3865
    combined, audit = {}, []
    for i in range(2):
        folder = OUT / f'{outer}_{i}'
        assert (folder / 'scored').exists()
        split = read(folder / 'split.json')
        parts = [split[k] for k in ['train', 'valid', 'fit']]
        assert len(set().union(*parts, excluded)) == sum(map(len, parts)) + len(excluded) == 3865
        assert set().union(*parts, excluded) == all_ids
        sequences = [{by_id[n] for n in block} for block in [*parts, excluded]]
        assert sum(map(len, sequences)) == len(set().union(*sequences))
        assert read(folder / 'calibration.json')['ids'] == split['valid']
        names = []
        for path in sorted(folder.glob('chunk_*.json')):
            chunk = read(path)
            assert not combined.keys() & chunk.keys()
            combined.update(chunk)
            names.extend(chunk)
        assert names == split['fit']
        audit.append(dict(train=len(parts[0]), validation=len(parts[1]), fit=len(parts[2]),
                          test=len(excluded), overlapping_ids=0, overlapping_sequences=0))
    assert set(combined) == all_ids - excluded
    data = {fam: [combined[r['name']] for r in rows] for fam, rows in records.items() if fam != outer}
    data[outer] = original[outer]
    return data, audit


def evaluate(outer, records, original, reference):
    data, audit = load_inner(outer, records, original)
    sets, _ = ablations.build_sets(L.GROUPS)
    results = {}
    for name, (sf, cf) in sets.items():
        scores, choices = L.select(data, outer, L.BASE[1] + sf, L.BASE[2] + cf)
        results[name] = scores
        assert len(choices) == len(records[outer])
    sf, cf, _, _ = controls.all_unc(L.GROUPS)
    results[OLD] = L.select(original, outer, sf, cf)[0]
    results[CONSENSUS] = controls.consensus_pick(original, outer)
    results['Fixed blend'] = L.mats(original, outer, [], [])[2][:, L.CANDS.index('blend_const_w0.3_g1.0')]
    means = {k: float(x.mean()) for k, x in results.items()}
    assert math.isclose(means[OLD], reference['means']['selector: all uncertainty'])
    assert math.isclose(means[CONSENSUS], reference['means']['consensus, no learning'])
    return dict(n=len(records[outer]), audit=audit, means=means)


def main():
    records = {f: read(ROOT / 'data_raw/ArchiveII_famfold' / f'{f}_test.json') for f in FAMILIES}
    reference = read(PREVIOUS / 'paper_comparison.json')['ArchiveII']['families']
    L.A = PREVIOUS
    L.LEAKFREE = True
    families = {}
    for outer in FAMILIES:
        L._CACHE.clear()
        original = L.fold_data(outer)
        families[outer] = evaluate(outer, records, original, reference[outer])
        print(outer, {k: round(families[outer]['means'][k], 5) for k in [FULL, OLD, CONSENSUS]}, flush=True)
    assert sum(x['n'] for x in families.values()) == 3865
    n = [x['n'] for x in families.values()]
    means = {key: [x['means'][key] for x in families.values()] for key in families[FAMILIES[0]]['means']}
    main = {key: float(np.mean(v)) for key, v in means.items()}
    pooled = {key: float(np.average(v, weights=n)) for key, v in means.items()}
    comparisons = {}
    for ref in (OLD, CONSENSUS, 'Fixed blend'):
        diff = np.array(means[FULL]) - means[ref]
        wins, losses = int((diff > 0).sum()), int((diff < 0).sum())
        comparisons[ref] = dict(delta=float(diff.mean()), wins=wins, losses=losses,
                                sign_p=binomtest(wins, wins + losses).pvalue if wins + losses else 1.0)
    save(OUT / 'crossfit_comparison.json', dict(families=families, family_means=main, pooled=pooled,
                                                comparisons=comparisons))
    print('Finished', main, comparisons, flush=True)


if __name__ == '__main__':
    main()
