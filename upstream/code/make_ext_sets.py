"""Write the external sets into data_raw/ext/ so predict_pairs.py can fold them.  (CPU, seconds)

EXT_nofam  Archive-NoFam, 89 PDB-derived chains, no Rfam homology to training data (Szikszai et al.,
           RNA 32(4):428-442, 2026, supplemental file 2). Truth from their .ct files.
EXT_flamm  400 random sequences, GC and length matched to TS0, RNAfold MFE as ground truth
           (Flamm et al., RNA 28:1600, 2022 control). A well-behaved selector must route these to
           vienna_mfe; anything else means a feature is keying on sequence statistics.

Usage:  python code/make_ext_sets.py
"""
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
OUT = R / 'data_raw' / 'ext'
OUT.mkdir(parents=True, exist_ok=True)

n = 0
src = R / 'data_raw' / 'archive_nofam' / 'archive_nofam.json'
if src.exists():
    js = json.load(open(src))
    recs = [{'name': k, 'seq': v['seq'], 'true_pairs': v['true_pairs']} for k, v in js['records'].items()]
    json.dump({'source': js['source'], 'records': recs}, open(OUT / 'EXT_nofam.json', 'w'))
    print(f"EXT_nofam: {len(recs)} chains")
    n += 1
else:
    print(f"EXT_nofam: {src} missing -- run prep_archive_nofam.py first")

src = R / 'results' / 'analysis' / 'rna_flamm_control.json'
if src.exists():
    js = json.load(open(src))
    recs = [{'name': f'flamm_{i}', 'seq': s, 'true_pairs': t}
            for i, (s, t) in enumerate(zip(js['sequences'], js['truth_pairs']))]
    json.dump({'source': 'code/rna_flamm_control.py, RNAfold MFE as truth', 'records': recs},
              open(OUT / 'EXT_flamm.json', 'w'))
    print(f"EXT_flamm: {len(recs)} random sequences")
    n += 1
else:
    print(f"EXT_flamm: {src} missing -- run rna_flamm_control.py first")

print(f"wrote {n} set(s) to {OUT}")
