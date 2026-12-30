"""Make results/hfold/pred_scored_PDB_VL1.json (PDB validation split, SPOT-RNA release) in the same
format as pred_scored_{VL0,TS0,...}.json, so it can be used as extra VALIDATION data.
Step 1 (GPU): python code/predict_pairs.py --datasets PDB_VL1   -> pred_PDB_VL1.json
Step 2 (CPU, this script): add the ViennaRNA bpp column and the v1 helper columns' placeholders.
"""

import json
from multiprocessing import Pool
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_selection import bpp_of_pairs              # noqa: E402

HF = Path(__file__).resolve().parents[1] / 'results' / 'hfold'
V1 = ['svd_helix', 'mcd_helix', 'vienna', 'vienna_helix_lr', 'svd_vienna_helix_lr', 'mcd_vienna_helix_lr']


def main():
    ds = sys.argv[1] if len(sys.argv) > 1 else 'PDB_VL1'
    d = json.load(open(HF / f'pred_{ds}.json'))
    with Pool(8) as pool:
        bpps = pool.map(bpp_of_pairs, [(r['seq'], [(p[0], p[1]) for p in r['pred']]) for r in d['records']])
    for r, b in zip(d['records'], bpps):
        for p, v in zip(r['pred'], b):
            p[5:] = [0.0, 0.0, v, 0.0, 0.0, 0.0]          # only 'vienna' is used downstream; v1 LR columns unused
    d['columns'] = ['i', 'j', 'p', 'var_svd', 'var_mcd'] + V1
    json.dump(d, open(HF / f'pred_scored_{ds}.json', 'w'))
    print(ds + ':', len(d['records']), 'sequences,', sum(len(r['pred']) for r in d['records']), 'pairs, excluded', len(d['excluded_modified_bases']))


if __name__ == '__main__':
    main()
