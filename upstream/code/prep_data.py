"""Convert the real bpRNA-1m splits (SPOT-RNA release: TR0, VL0, TS0 in bpRNA .st format) to
UFold's pickle format. Real data only: no augmentation, no synthetic sequences.

Pairs are read from the dot-bracket line. Only the nested level '()' is kept (pseudoknotted
pairs, written with [] {} <> or letters by bpRNA, are dropped) and pairs are restricted to
canonical pairs (AU, CG, GU). This matches UFold's distributed test files (TS0.cPickle,
bpnew.cPickle), which are pseudoknot-free; it is also the input format of hierarchical folding
(HFold/Spark), which adds pseudoknots on top of a nested structure. Sequences longer than 600 nt are skipped, as in UFold.

As a check of the converter, our TS0 conversion is compared pair-by-pair with UFold's own
TS0.cPickle (the same 1305 sequences).
"""

import collections
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]                     # ~/projects/rna-uncertainty
RAW = ROOT / 'data_raw' / 'bpRNA_dataset'
OUT = ROOT / 'code' / 'UFold' / 'data'
RNA_SS_data = collections.namedtuple('RNA_SS_data', 'seq ss_label length name pairs')
import __main__                                                  # noqa: E402
__main__.RNA_SS_data = RNA_SS_data                               # pickles reference __main__.RNA_SS_data
CANONICAL = {'AU', 'UA', 'CG', 'GC', 'GU', 'UG'}
OPEN, CLOSE = '([{<', ')]}>'


def parse_st(path):
    lines = [l.rstrip('\n') for l in open(path)]
    body = [l for l in lines if l and not l.startswith('#')]
    seq, db = body[0].strip().upper().replace('T', 'U'), body[1].strip()
    assert len(seq) == len(db), path
    stacks = collections.defaultdict(list)
    pairs = []
    for i, c in enumerate(db):
        if c in OPEN:
            stacks[c].append(i)
        elif c in CLOSE:
            o = OPEN[CLOSE.index(c)]
            j0 = stacks[o].pop()
            if o == '(':                                         # nested level only
                pairs.append((j0, i))
        elif c.isalpha() and c.isupper():                       # extra pseudoknot levels Aa, Bb, ...
            stacks[c].append(i)
        elif c.isalpha() and c.islower():
            stacks[c.upper()].pop()
    return seq, sorted(pairs)


def one_hot(seq):
    bases = np.array(list('AUCG'))
    return np.stack([(bases == b).astype(int) if b in 'AUCG' else np.zeros(4, int) for b in seq])


def to_record(name, seq, pairs):
    L = len(seq)
    pairs = [(i, j) for i, j in pairs if seq[i] + seq[j] in CANONICAL]
    ss = np.zeros((600, 3), dtype=int)
    for i, j in pairs:
        ss[i] = [0, 1, 0]
        ss[j] = [0, 0, 1]
    ss[np.where(ss.sum(1) <= 0)[0]] = [1, 0, 0]
    x = np.zeros((600, 4))
    x[:L] = one_hot(seq)
    both = [[i, j] for i, j in pairs] + [[j, i] for i, j in pairs]
    return RNA_SS_data(seq=x, ss_label=ss, length=L, name=name, pairs=both)


def convert(split):
    files = sorted((RAW / split).iterdir())
    recs, skipped = [], 0
    for f in files:
        seq, pairs = parse_st(f)
        if len(seq) > 600:
            skipped += 1
            continue
        recs.append(to_record(f.stem, seq, pairs))
    return recs, skipped


def main():
    stats = {}
    for split in ['TR0', 'VL0', 'TS0']:
        recs, skipped = convert(split)
        stats[split] = {'n': len(recs), 'skipped_over_600': skipped,
                        'mean_length': float(np.mean([r.length for r in recs]))}
        if split != 'TS0':                                       # TS0: we use UFold's own test file
            pickle.dump(recs, open(OUT / f'{split}_real.cPickle', 'wb'))
        print(split, stats[split], flush=True)

    # converter check against UFold's TS0.cPickle
    ours = {r.name: r for r in convert('TS0')[0]}
    theirs = pickle.load(open(OUT / 'TS0.cPickle', 'rb'), encoding='iso-8859-1')
    same, n = 0, 0
    for t in theirs:
        key = t.name.replace('.bpseq', '')
        if key in ours:
            n += 1
            a = {tuple(p) for p in ours[key].pairs}
            b = {tuple(p) for p in t.pairs}
            same += int(a == b)
    stats['converter_check_TS0'] = {'matched_names': n, 'identical_pair_sets': same}
    print('converter check vs UFold TS0.cPickle:', stats['converter_check_TS0'], flush=True)
    json.dump(stats, open(ROOT / 'results' / 'prep_data_stats.json', 'w'), indent=2)


if __name__ == '__main__':
    sys.exit(main())
