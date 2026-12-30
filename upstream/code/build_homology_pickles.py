"""Build UFold training pickles for the homology-aware splits.  (CPU, ~2 min)

Splits from Bugnon et al. (github.com/sinc-lab/xvalRNAfolding); their ArchiveII ids match ours on
3864/3865 sequences. Two designs:

  hl-fold   9 folds grouped so that no test sequence has a detectable homolog in training. This is the
            honest version of leave-one-family-out: family labels are a crude proxy for homology, and
            hl-folds use alignment identity instead.
  sim-fold  6 ceilings on train/test identity (sim40..sim90), so accuracy can be plotted AGAINST homology
            distance -- the axis on which Szikszai/Mathews argue deep models fail.

Sequences and truth come from the already-parsed ArchiveII family-fold JSONs (union of the 9 <fam>_test
files = all 3865, no duplicates), so the records are identical to those used everywhere else in this
project. Records are written exactly as prep_archiveii.py writes them (prep_data.to_record, pickled under
__main__.RNA_SS_data) so train_ufold_real.py can read them unchanged.

Usage:  python code/build_homology_pickles.py [--folds_per_sim 1] [--only hl|sim]
Output: code/UFold/data/hom_<tag>_{train,valid}.cPickle  and  data_raw/homology/<tag>_test.json
"""
import argparse
import csv
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import __main__                                                # noqa: E402
import prep_data as PD                                         # noqa: E402

PD.RNA_SS_data.__module__ = '__main__'
__main__.RNA_SS_data = PD.RNA_SS_data

X = R / 'external' / 'xvalRNAfolding' / 'data' / 'archiveII'
FAMJS = R / 'data_raw' / 'ArchiveII_famfold'
OUT_PK = R / 'code' / 'UFold' / 'data'
OUT_JS = R / 'data_raw' / 'homology'


def archiveii_records():
    """id -> (seq, pairs) for all 3865, from the per-family JSONs this project already uses."""
    recs = {}
    for f in sorted(FAMJS.glob('*_test.json')):
        for r in json.load(open(f)):
            recs[r['name']] = (r['seq'], [tuple(p) for p in r['true_pairs']])
    return recs


def read_split(path):
    """fold_number -> partition -> [ids]"""
    folds = defaultdict(lambda: defaultdict(list))
    for row in csv.DictReader(open(path)):
        folds[row['fold_number']][row['partition']].append(row['id'])
    return folds


def write_fold(tag, parts, recs, stats):
    tr = [i for i in parts.get('train', []) if i in recs]
    va = [i for i in parts.get('valid', []) if i in recs]
    te = [i for i in parts.get('test', []) if i in recs]
    if not tr or not te:
        stats.append({'tag': tag, 'skipped': 'empty train or test'})
        return
    if not va:                                                 # some splits have no valid partition
        va, tr = tr[: max(1, len(tr) // 10)], tr[max(1, len(tr) // 10):]
    for split, ids in (('train', tr), ('valid', va)):
        p = OUT_PK / f'hom_{tag}_{split}.cPickle'
        if p.exists():
            continue
        out = []
        for i in ids:
            seq, pairs = recs[i]
            if len(seq) > 600:
                continue
            out.append(PD.to_record(i, seq, pairs))
        pickle.dump(out, open(p, 'wb'))
    json.dump([{'name': i, 'seq': recs[i][0], 'true_pairs': [list(p) for p in recs[i][1]]} for i in te],
              open(OUT_JS / f'{tag}_test.json', 'w'))
    stats.append({'tag': tag, 'n_train': len(tr), 'n_valid': len(va), 'n_test': len(te)})
    print(f'  {tag}: train {len(tr)}, valid {len(va)}, test {len(te)}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds_per_sim', type=int, default=1)
    ap.add_argument('--only', choices=['hl', 'sim'])
    a = ap.parse_args()
    OUT_JS.mkdir(parents=True, exist_ok=True)
    recs = archiveii_records()
    print(f'ArchiveII records available: {len(recs)}')
    stats = []

    if a.only != 'sim':
        f = X / 'hl_folds_split.csv'
        if f.exists():
            print('hl-folds:')
            for k, parts in sorted(read_split(f).items(), key=lambda kv: int(kv[0])):
                write_fold(f'hl{k}', parts, recs, stats)
        else:
            print(f'{f} missing')

    if a.only != 'hl':
        d = X / 'sim_folds_split'
        if d.is_dir():
            print(f'sim-folds ({a.folds_per_sim} fold(s) per level):')
            for f in sorted(d.glob('sim*.csv')):
                lvl = f.stem
                for n, (k, parts) in enumerate(sorted(read_split(f).items(), key=lambda kv: int(kv[0]))):
                    if n >= a.folds_per_sim:
                        break
                    write_fold(f'{lvl}_f{k}', parts, recs, stats)
        else:
            print(f'{d} missing')

    json.dump(stats, open(OUT_JS / 'split_stats.json', 'w'), indent=1)
    built = sorted(p.name for p in OUT_PK.glob('hom_*_train.cPickle'))
    print(f'\n{len(built)} training pickles present in {OUT_PK}')
    print('wrote', OUT_JS / 'split_stats.json')


if __name__ == '__main__':
    main()
