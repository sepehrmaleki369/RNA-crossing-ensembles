"""BPfold on the ArchiveII family test sets, with per-sequence confidence and exact F1."""
import json
import math
from pathlib import Path

import numpy as np
import bpfold_baseline as bp
from eval_homology_splits import save

out = bp.A / 'extended'
work = out / 'bpfold'
work.mkdir(parents=True, exist_ok=True)


def pairs(db):
    stacks = {c: [] for c in '([{<'}
    close = dict(zip(')]}>', stacks))
    result = []
    for i, c in enumerate(db):
        if c in stacks:
            stacks[c].append(i)
        elif c in close:
            result.append((stacks[close[c]].pop(), i))
    assert not any(stacks.values())
    return sorted(result)


def summarize(rows):
    scores = np.array([r['scores'] for r in rows])
    f1 = scores[:, 2]
    ci = np.array([r['ci'] for r in rows])
    normalized, aurc = bp.norm_aurc(f1, ci)
    res = dict(n=len(rows), PPV=scores[:, 0].mean(), Sens=scores[:, 1].mean(), F1=f1.mean(),
               MCC=scores[:, 3].mean(), CI_mean=ci.mean(), CI_pearson=bp.pearson(ci, f1),
               CI_spearman=bp.spearman(ci, f1), CI_auroc_bad=bp.auroc(-ci, f1 < bp.BAD),
               CI_normalized_AURC=normalized, CI_AURC=aurc)
    return {k: v if math.isfinite(v) else None for k, v in res.items()}


def main():
    pooled, families = [], {}
    for fam in bp.L.FAMS:
        raw = json.loads((bp.R / 'data_raw/ArchiveII_famfold' / f'{fam}_test.json').read_text())
        path = work / f'{fam}.json'
        if not path.exists():
            directory = work / fam
            directory.mkdir(exist_ok=True)
            names = [f'aii_{i}' for i in range(len(raw))]
            pred = bp.run_bpfold([r['seq'] for r in raw], names, directory)
            rows = []
            for key, record in zip(names, raw, strict=True):
                db, ci = pred[key]
                assert len(db) == len(record['seq']) and math.isfinite(ci)
                scores = bp.M.score(pairs(db), record['true_pairs'], len(db))
                rows.append(dict(name=record['name'], ci=ci, scores=scores, structure=db))
            save(path, rows)
        rows = json.loads(path.read_text())
        assert [r['name'] for r in rows] == [r['name'] for r in raw]
        families[fam] = summarize(rows)
        pooled.extend(rows)
        print(fam, len(rows), families[fam]['F1'], flush=True)
    assert len(pooled) == len({r['name'] for r in pooled}) == 3865
    means = {key: float(np.mean([r[key] for r in families.values()])) for key in ['F1', 'PPV', 'Sens', 'MCC']}
    save(out / 'bpfold_archiveii.json', dict(pooled=summarize(pooled), family_average=means, families=families))
    print('Completed BPfold', means)


if __name__ == '__main__':
    main()
