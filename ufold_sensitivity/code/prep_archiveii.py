"""ArchiveII family-fold splits (Szikszai et al. 2022, github.com/marcellszi/dl-rna release 'Data')
-> UFold training/validation pickles and evaluation JSON, one held-out family per fold.

Same rules as our bpRNA preparation (prep_data.py): sequences longer than 600 nt are dropped
(UFold's input size); canonical pairs only (AU/CG/GU). Training/validation labels are the nested
(pseudoknot-free) part, like the '()' level of the bpRNA files: pairs are kept greedily by helix
length, longest helix first, skipping any pair that crosses a kept one. Test/validation JSON keeps
ALL canonical pairs (including pseudoknots) for evaluation, as for TS0/PDB.
Output: code/UFold/data/AII_<fam>_{train,valid}.cPickle, data_raw/ArchiveII_famfold/<fam>_{valid,test}.json
"""

import collections
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prep_data as PD                                    # noqa: E402  (to_record, RNA_SS_data)
import __main__                                           # noqa: E402
# pickle the records under __main__.RNA_SS_data, exactly like TR0_real.cPickle (the training script
# and UFold's data generator look the class up there)
PD.RNA_SS_data.__module__ = '__main__'
__main__.RNA_SS_data = PD.RNA_SS_data

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'data_raw' / 'ArchiveII_famfold' / 'ct' / 'fam-fold'
OUT_PK = ROOT / 'code' / 'UFold' / 'data'
OUT_JS = ROOT / 'data_raw' / 'ArchiveII_famfold'
CANON = {'AU', 'UA', 'CG', 'GC', 'GU', 'UG'}


def parse_ct(path):
    lines = [l.split() for l in open(path) if l.strip()]
    n = int(lines[0][0])
    rows = [r for r in lines[1:] if len(r) >= 6 and r[0].isdigit()][:n]
    seq = ''.join(r[1] for r in rows).upper().replace('T', 'U')
    pairs = sorted({(int(r[0]) - 1, int(r[4]) - 1) for r in rows if int(r[4]) > int(r[0])})
    return seq, pairs


def crosses(a, b):
    return a[0] < b[0] < a[1] < b[1] or b[0] < a[0] < b[1] < a[1]


def nested_part(pairs):
    s = set(pairs)
    helices, seen = [], set()
    for p in sorted(pairs):
        if p in seen:
            continue
        h = [p]
        while (h[-1][0] + 1, h[-1][1] - 1) in s:
            h.append((h[-1][0] + 1, h[-1][1] - 1))
        seen.update(h)
        helices.append(h)
    kept = []
    for h in sorted(helices, key=len, reverse=True):
        if not any(crosses(p, q) for p in h for q in kept):
            kept += h
    return sorted(kept)


def main():
    stats = {}
    for fam in sorted(p.name for p in SRC.iterdir()):
        stats[fam] = {}
        for split in ['train', 'valid', 'test']:
            recs, js, drop = [], [], collections.Counter()
            for f in sorted((SRC / fam / split).iterdir()):
                seq, pairs = parse_ct(f)
                if len(seq) > 600:
                    drop['over_600'] += 1
                    continue
                if set(seq) - set('ACGU'):
                    drop['non_ACGU'] += 1
                    continue
                canon = [(i, j) for i, j in pairs if seq[i] + seq[j] in CANON]
                if split in ('train', 'valid'):
                    recs.append(PD.to_record(f.stem, seq, nested_part(canon)))
                if split in ('valid', 'test'):
                    js.append({'name': f.stem, 'seq': seq, 'true_pairs': [list(p) for p in canon]})
            if recs:
                pickle.dump(recs, open(OUT_PK / f'AII_{fam}_{split}.cPickle', 'wb'))
            if js:
                json.dump(js, open(OUT_JS / f'{fam}_{split}.json', 'w'))
            stats[fam][split] = {'kept': len(recs) or len(js), **drop}
        print(fam, stats[fam], flush=True)
    json.dump(stats, open(OUT_JS / 'prep_stats.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
