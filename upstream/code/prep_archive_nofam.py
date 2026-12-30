"""Archive-NoFam: parse the released benchmark and score the 8 published methods on it.  (CPU, seconds)

Source: supplemental file 2 of Szikszai et al., RNA 32(4):428-442, 2026 (doi 10.1261/rna.080846.125),
downloaded manually because the journal blocks scripted access. It contains more than the chain list the
plan assumed: 89 ground-truth .ct files AND each of 8 published methods' predictions on all 89 --
eternafold, mxfold2, rinalmo-bprna, rna-fm-ResNet_bpRNA, rnastructure, spot-rna, spot-rna2, viennarna.

Why this set matters: 89 PDB-derived chains in 47 structurally dissimilar groups with no Rfam homology to
any training data, so it is the cleanest "has this model seen anything like it" test available, and it
needs no retraining -- inference only. UFold was EXCLUDED from their comparison, so adding it is a genuine
contribution rather than a replication.

This script (1) parses the .ct files into sequences and 0-based pair lists, (2) scores all 8 released
prediction sets against the truth with our own scorer, so their numbers and ours are on one scale and any
scoring-convention difference shows up immediately, and (3) writes a dataset file the rest of the pipeline
can fold. Scoring is reported strict and +-1, since Archive-NoFam uses exact matching while the
thermodynamic lineage allows +-1 -- stating both prevents an apples-to-oranges comparison with Table 1.

Usage:  python code/prep_archive_nofam.py
Output: data_raw/archive_nofam/archive_nofam.json  (sequences + truth, for folding)
        results/analysis/archive_nofam_published.json  (the 8 methods scored)
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rna_metrics as M                                        # noqa: E402

R = Path(__file__).resolve().parents[1]
D = R / 'data_raw' / 'archive_nofam'
A = R / 'results' / 'analysis'


def read_ct(path):
    """CT format: header '<length> <name>', then i base prev next PAIR natural.
    PAIR is 1-based with 0 for unpaired; pairs are returned 0-BASED to match this pipeline."""
    lines = [x for x in path.read_text().splitlines() if x.strip()]
    if not lines:
        return None, None
    seq, pairs = [], set()
    for ln in lines[1:]:
        f = ln.split()
        if len(f) < 5:
            continue
        try:
            i, base, j = int(f[0]), f[1], int(f[4])
        except ValueError:
            continue
        seq.append(base.upper().replace('T', 'U'))
        if j > 0 and i < j:
            pairs.add((i - 1, j - 1))
    return ''.join(seq), sorted(pairs)


def main():
    gt_dir, pred_dir = D / 'ground-truth', D / 'preds'
    if not gt_dir.is_dir():
        raise SystemExit(f'{gt_dir} not found -- unpack supplemental file 2 into {D}')

    truth, skipped = {}, []
    for p in sorted(gt_dir.glob('*.ct')):
        seq, pairs = read_ct(p)
        if not seq:
            skipped.append(p.stem)
            continue
        truth[p.stem] = {'seq': seq, 'true_pairs': [list(x) for x in pairs]}
    print(f'ground truth: {len(truth)} chains parsed, {len(skipped)} unparsable {skipped or ""}')

    lens = [len(v['seq']) for v in truth.values()]
    nonacgu = [k for k, v in truth.items() if not set(v['seq']) <= set('ACGU')]
    print(f'length {min(lens)}-{max(lens)} nt, median {int(np.median(lens))}; '
          f'{len(nonacgu)} chains contain non-ACGU bases')

    json.dump({'name': 'archive_nofam', 'source': 'Szikszai et al. RNA 32(4):428-442 2026, suppl. file 2',
               'n': len(truth), 'chains_with_non_acgu': nonacgu, 'records': truth},
              open(D / 'archive_nofam.json', 'w'), indent=1)

    # Score every released prediction set with OUR scorer, so conventions are directly comparable.
    out = {}
    for m in sorted(x for x in pred_dir.iterdir() if x.is_dir()):
        rows, miss = [], 0
        for name, t in truth.items():
            f = m / f'{name}.ct'
            if not f.exists():
                miss += 1
                continue
            seq, pairs = read_ct(f)
            tp = [tuple(x) for x in t['true_pairs']]
            n = len(t['seq'])
            rows.append((*M.score(pairs, tp, n, False), M.score(pairs, tp, n, True)[2], len(pairs)))
        if not rows:
            continue
        r = np.array(rows, float)
        out[m.name] = {'n': len(rows), 'missing': miss,
                       'PPV': float(r[:, 0].mean()), 'Sens': float(r[:, 1].mean()),
                       'F1': float(r[:, 2].mean()), 'MCC': float(r[:, 3].mean()),
                       'F1_shift1': float(r[:, 4].mean()),
                       'mean_predicted_pairs': float(r[:, 5].mean())}
    json.dump({'note': 'the 8 released prediction sets, scored with code/rna_metrics.py score()',
               'n_chains': len(truth), 'methods': out}, open(A / 'archive_nofam_published.json', 'w'), indent=1)

    f = lambda v: f'{math.floor(v * 1000) / 1000:.3f}'
    print(f"\n{'published method':26s} {'n':>4s} {'PPV':>7s} {'Sens':>7s} {'F1':>7s} {'F1+-1':>7s} {'MCC':>7s} {'pairs':>7s}")
    for k, v in sorted(out.items(), key=lambda kv: -kv[1]['F1']):
        print(f"{k:26s} {v['n']:>4d} {f(v['PPV']):>7s} {f(v['Sens']):>7s} {f(v['F1']):>7s} "
              f"{f(v['F1_shift1']):>7s} {f(v['MCC']):>7s} {f(v['mean_predicted_pairs']):>7s}")
    print(f"\nmean true pairs per chain: "
          f"{f(float(np.mean([len(v['true_pairs']) for v in truth.values()])))}")
    print('\nwrote', D / 'archive_nofam.json', 'and', A / 'archive_nofam_published.json')


if __name__ == '__main__':
    main()
