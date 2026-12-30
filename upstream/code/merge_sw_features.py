"""Put the Smith-Waterman homology features into the feature files, replacing the inverted 4-mer ones.

`fam_max` / `fam_top5` (4-mer cosine) point the WRONG WAY as confidence signals: AUROC(bad) 0.396 on TS0
and 0.338 on bpRNA-new, i.e. sequences more similar to training data get worse predictions, because a
4-mer bag measures composition and GC-rich sequences are both distinctive and hard. Local-alignment
identity behaves correctly (0.596 / 0.663). This writes sw_max / sw_top5 into each record's seq features
so the ablations can use them, and leaves fam_* in place so the comparison stays available.

Then `lofo_unc_ablation.GROUPS['Distance to training data']` should read sw_max/sw_top5; this script
patches nothing, it only supplies the columns. Run code/lofo_unc_ablation.py afterwards.

Usage:  python code/merge_sw_features.py
"""
import json
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1] / 'results' / 'analysis'

src = A / 'homology_sw_bp.json'
if not src.exists():
    raise SystemExit(f'{src} missing -- run code/homology_sw.py --bp first')
sw = json.load(open(src))

for key, block in sw.items():
    ds = key.split()[-1]                                       # "bpRNA TS0" -> TS0
    f = A / f'lofo_tools_bp_{ds}.json'
    if not f.exists():
        print(f'{ds}: {f} missing, skipped')
        continue
    d = json.load(open(f))
    recs, per = d['recs'], block['per_sequence']
    if len(recs) != len(per):
        print(f'{ds}: length mismatch ({len(recs)} records vs {len(per)} sw rows) -- NOT merged, '
              f'rerun homology_sw.py without --max to cover the whole set')
        continue
    for r, s in zip(recs, per):
        r['seq']['sw_max'] = float(s['sw_max'])
        r['seq']['sw_top5'] = float(s['sw_top5'])
    json.dump(d, open(f, 'w'))
    print(f'{ds}: merged sw_max/sw_top5 into {len(recs)} records')
print('done')
