"""One table for ArchiveII leave-one-family-out (Szikszai et al. 2022 splits): per held-out family,
mean F1 of each method, then the family average (each family weighted equally, as in the
family-fold literature) and the sequence-pooled average. Values rounded down at 3 decimals.
Reads results/analysis/{soft_constraints,cparty_on_core,cparty_baselines}_AII_<F>.json and
gate_soft_AII_<F>_k4.json. Output: results/analysis/archiveii_summary.json (+ printed table).
"""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / 'results' / 'analysis'
FAMS = ['telomerase', '23s', 'grp1', '16s', 'RNaseP', 'tmRNA', 'tRNA', 'srp', '5s']
COLS = ['UFold alone', 'ViennaRNA MFE', 'CParty, no input', 'raw-prob core → CParty', 'SVD core → CParty (ours)',
        'MC core → CParty', 'raw-prob core + SVD gate k=4 (ours)', 'raw-prob core + MC gate k=4']


def load(p):
    return json.load(open(p)) if p.exists() else None


def main():
    rows, out = {}, {}
    for F in FAMS:
        ds = f'AII_{F}_test'
        sc, cp, bl, gt = (load(A / f'soft_constraints_AII_{F}.json'), load(A / f'cparty_on_core_AII_{F}.json'),
                          load(A / f'cparty_baselines_AII_{F}.json'), load(A / f'gate_soft_AII_{F}_k4.json'))
        if not (sc and cp and bl):
            continue
        n = json.load(open(ROOT / 'data_raw' / 'ArchiveII_famfold' / f'{F}_test.json'))
        r = {'n': len(n), 'UFold alone': sc['UFold alone'][ds], 'ViennaRNA MFE': sc['ViennaRNA MFE (no constraints)'][ds],
             'CParty, no input': bl[ds]['CParty, no input']['mean_f1'],
             'raw-prob core → CParty': cp['raw prob'][ds]['mean_f1'],
             'SVD core → CParty (ours)': cp['raw prob + SVD (ours)'][ds]['mean_f1'],
             'MC core → CParty': cp['raw prob + MC'][ds]['mean_f1']}
        if gt:
            r['raw-prob core + SVD gate k=4 (ours)'] = gt['raw-prob core, SVD gate (ours)'][ds]['mean_f1']
            r['raw-prob core + MC gate k=4'] = gt['raw-prob core, MC gate'][ds]['mean_f1']
        rows[F] = r
    fam_avg = {c: sum(r[c] for r in rows.values()) / len(rows) for c in COLS if all(c in r for r in rows.values())}
    tot = sum(r['n'] for r in rows.values())
    pooled = {c: sum(r[c] * r['n'] for r in rows.values()) / tot for c in COLS if all(c in r for r in rows.values())}
    out = {'per_family': rows, 'family_average': fam_avg, 'sequence_pooled_average': pooled, 'families_done': list(rows)}
    json.dump(out, open(A / 'archiveii_summary.json', 'w'), indent=2)
    f = lambda v: f'{math.floor(v * 1000) / 1000:.3f}'
    short = ['UFold', 'Vienna', 'CParty', 'raw→CP', 'SVD→CP', 'MC→CP', 'SVDgate', 'MCgate']
    print(f"{'family':11s} {'n':>5s} " + ' '.join(f'{s:>7s}' for s in short))
    for F, r in rows.items():
        print(f"{F:11s} {r['n']:5d} " + ' '.join(f"{f(r[c]) if c in r else '   –  ':>7s}" for c in COLS))
    for lab, d in [('family avg', fam_avg), ('pooled avg', pooled)]:
        print(f"{lab:11s} {tot if lab == 'pooled avg' else len(rows):5d} " + ' '.join(f"{f(d[c]) if c in d else '   –  ':>7s}" for c in COLS))


if __name__ == '__main__':
    main()
