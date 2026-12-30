"""Export the exact ridge inputs from the local research archives, without raw sequences."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import tarfile

import numpy as np

import lofo_unc_ablation as selector
from rna_selector_controls import all_unc

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'benchmarks'
FAMILIES = selector.FAMS
CANDIDATES = selector.CANDS


def agreement(record):
    """Recompute agreement for the nine published candidates on bpRNA."""
    pairs = [set(map(tuple, record['structs'][key])) for key in CANDIDATES]
    scores = [[] for _ in pairs]
    for i, j in combinations(range(len(pairs)), 2):
        a, b = pairs[i], pairs[j]
        n = len(a & b)
        p = n / len(a) if a else float(not b)
        r = n / len(b) if b else float(not a)
        score = 2 * p * r / (p + r) if p + r else 0.
        scores[i].append(score)
        scores[j].append(score)
    means = [float(np.mean(values)) for values in scores]
    for name, value in zip(CANDIDATES, means, strict=True):
        record['cands'][name]['agree_mean'] = value
    record['seq']['committee'] = float(np.mean(means))


def arrays(rows, bp=False):
    groups = dict(selector.GROUPS)
    if bp:
        groups['Distance to training data'] = (['sw_max', 'sw_top5', 'len_z'], [])
        for row in rows:
            agreement(row)
    sf, cf, _, _ = all_unc(groups)
    s, c, y = selector.mats({'rows': rows}, 'rows', sf, cf)
    assert all(np.isfinite(x).all() for x in [s, c, y])
    return {'sequence': s, 'candidate': c, 'f1': y, 'sequence_columns': sf, 'candidate_columns': cf,
            'methods': CANDIDATES}


def export(archives):
    inventory = json.loads((archives / 'file-inventory.json').read_text())
    base = 'results/analysis/'
    needed = {base + f'smith_waterman/lofo_tools_bp_{ds}.json' for ds in ['TS0', 'VL0', 'bpnew']}
    needed.update(base + f'extended/leakfree/outer_{f}/lofo_tools_{h}.json'
                  for f in FAMILIES for h in FAMILIES)
    needed.update(name for name in inventory if name.startswith(base + 'crossfit/') and
                  Path(name).name.startswith('chunk_') and name.endswith('.json'))
    outer, inner = {}, {}
    for archive in ['reports.tar.gz', 'large-results.tar.gz']:
        with tarfile.open(archives / archive, 'r|gz') as source:
            for member in source:
                if member.name not in needed:
                    continue
                needed.remove(member.name)
                parts = Path(member.name).parts
                block = json.load(source.extractfile(member))
                if parts[2] == 'smith_waterman':
                    ds = Path(member.name).stem.split('_')[-1]
                    np.savez_compressed(OUTPUT / f'{ds}.npz', **arrays(block['recs'], bp=True))
                elif parts[2] == 'extended':
                    key = (block['outer'], block['family'])
                    outer[key] = (block['names'], arrays(block['recs']))
                else:
                    family = parts[3].rsplit('_', 1)[0]
                    group = inner.setdefault(family, {})
                    for name, row in block.items():
                        assert name not in group
                        group[name] = (row['seq'], row['cands'])
    assert not needed, sorted(needed)[:5]
    for family in FAMILIES:
        test = outer[family, family][1]
        training = [f for f in FAMILIES if f != family]
        counts = [len(outer[family, f][0]) for f in training]
        names = [name for f in training for name in outer[family, f][0]]
        assert len(names) == len(inner[family]) and set(names) == set(inner[family])
        out_of_fold = arrays([{'seq': inner[family][name][0], 'cands': inner[family][name][1]} for name in names])
        payload = dict(test, training_families=training, training_counts=counts)
        for k in ['sequence', 'candidate', 'f1']:
            payload['original_' + k] = np.concatenate([outer[family, f][1][k] for f in training])
            payload['out_of_fold_' + k] = out_of_fold[k]
        np.savez_compressed(OUTPUT / f'ArchiveII_{family}.npz', **payload)
        print(family, len(test['f1']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives', type=Path)
    OUTPUT.mkdir(exist_ok=True)
    export(parser.parse_args().archives)
