"""BPfold as a baseline, including its own confidence index.  (GPU for inference, ~1 h on bpRNA)

BPfold (Zhu et al., Nat Commun 16, 2025, doi 10.1038/s41467-025-60048-1) is the only published RNA
structure method that emits a per-sequence confidence index, CI = clip(1.522*cos(network map, refined map)
- 0.086, 0, 1). The paper reports Pearson r 0.641-0.728 of CI against F1 and nothing else: no AUROC, no
calibration, no selective prediction, and the two constants were fitted on its test sets. Putting CI on
the same axes as our signals is the direct comparison a reviewer will ask for.

What this does: writes each test set to FASTA, runs the released 6-model BPfold ensemble, reads back the
predicted structures and the CI it prints, then reports
    BPfold's own accuracy      PPV / Sens / F1 against the same truth our candidates are scored on
    CI as a failure detector    AUROC for "F1 < 0.5", directly comparable with our table
    CI vs F1                    Pearson and Spearman, so the paper's own claim is reproduced first
    CI as a selective signal    normalized AURC, comparable with code/rna_selective.py
and, where BPfold's structure is better than everything in our pool, how often that happens -- because if
it is, it belongs in the candidate pool, not only in the baseline table.

Usage:  python code/bpfold_baseline.py --sets TS0 bpnew [--ckpt DIR] [--gpu 0] [--max=N] [--reuse]
Output: results/analysis/bpfold_baseline.json
"""

import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lofo_unc_ablation as L                                  # noqa: E402
import rna_metrics as M                                        # noqa: E402
import soft_constraints as SC                                  # noqa: E402

R = Path(__file__).resolve().parents[1]
A = R / 'results' / 'analysis'
CKPT = next((a for i, a in enumerate(sys.argv) if i and sys.argv[i - 1] == '--ckpt'),
            str(R / 'external' / 'bpfold' / 'model_predict'))
GPU = next((a for i, a in enumerate(sys.argv) if i and sys.argv[i - 1] == '--gpu'), '0')
NMAX = int(next((a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--max=')), 0))
SETS = [a for a in sys.argv[1:] if a in ('TS0', 'bpnew', 'VL0')] or ['TS0', 'bpnew']
BAD = 0.5


def db_to_pairs(db):
    # The pipeline stores pairs 0-BASED (verified against soft_constraints truth and vienna_mfe output),
    # so this must enumerate from 0 or nothing ever matches.
    st, out = [], []
    for i, c in enumerate(db):
        if c in '([{<':
            st.append(i)
        elif c in ')]}>' and st:
            out.append((st.pop(), i))
    return sorted(out)


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    sx, sy = x.std(), y.std()
    return float(((x - x.mean()) * (y - y.mean())).mean() / (sx * sy)) if sx > 0 and sy > 0 else float('nan')


def _rank(a):
    o = a.argsort(); r = np.empty(len(a), float); r[o] = np.arange(len(a), dtype=float)
    for v in np.unique(a):
        m = a == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def spearman(x, y):
    return pearson(_rank(np.asarray(x, float)), _rank(np.asarray(y, float)))


def auroc(score, label):
    s, y = np.asarray(score, float), np.asarray(label, bool)
    if y.all() or not y.any():
        return float('nan')
    r = _rank(s) + 1
    n1, n0 = int(y.sum()), int((~y).sum())
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def norm_aurc(f1, conf):
    def curve(c):
        o = np.argsort(-np.asarray(c, float), kind='stable')
        s = np.asarray(f1, float)[o]
        return np.cumsum(s) / np.arange(1, len(s) + 1)
    a = float((1.0 - curve(conf)).mean())
    perf = float((1.0 - curve(f1)).mean())
    rng = np.random.default_rng(0)
    rand = float(np.mean([(1.0 - curve(rng.permutation(len(f1)))).mean() for _ in range(20)]))
    return (a - perf) / (rand - perf) if rand > perf else float('nan'), a


def run_bpfold(seqs, names, outdir):
    """One BPfold invocation over a whole set; returns {name: (dbn, CI)}."""
    fa = outdir / 'in.fasta'
    with open(fa, 'w') as fh:
        for n, s in zip(names, seqs):
            fh.write(f'>{n}\n{s}\n')
    cmd = [str(R / '.conda-env' / 'bin' / 'BPfold'), '-c', CKPT, '-i', str(fa),
           '-o', str(outdir / 'out'), '--out_type', 'dbn', '-g', GPU]
    p = subprocess.run(cmd, capture_output=True, text=True)
    (outdir / 'bpfold.stdout').write_text(p.stdout + '\n' + p.stderr)
    if p.returncode != 0:
        raise SystemExit(f'BPfold failed (rc={p.returncode}); see {outdir}/bpfold.stdout')
    # BPfold writes every confidence index to <output>_confidence_<timestamp>.yaml. Prefer that file:
    # scraping stdout misses entries on long runs, which silently produced NaN correlations.
    ci = {}
    for y in sorted(outdir.glob('**/*confidence*.yaml')):
        for ln in y.read_text().splitlines():
            if ':' in ln:
                k, _, v = ln.partition(':')
                try:
                    ci[k.strip().strip('"\'')] = float(v.strip())
                except ValueError:
                    continue
    n_yaml = len(ci)
    for m in re.finditer(r'saved in "([^"]+)\.dbn", CI=([0-9.]+)', p.stdout):
        ci.setdefault(Path(m.group(1)).stem, float(m.group(2)))
    print(f'  CI parsed: {n_yaml} from yaml, {len(ci)} after stdout fallback', flush=True)
    got = {}
    for n in names:
        f = outdir / 'out' / f'{n}.dbn'
        if not f.exists():
            continue
        lines = [x.strip() for x in f.read_text().splitlines() if x.strip() and not x.startswith('#')]
        db = next((x.split()[0] for x in lines[1:] if set(x.split()[0]) <= set('().[]{}<>')), None)
        if db:
            got[n] = (db, ci.get(n, float('nan')))
    return got


def main():
    SC.PREFIX = 'pred_scored2e'
    res = {'checkpoint_dir': CKPT, 'confidence_index': 'BPfold CI as printed by its own CLI', 'sets': {}}
    for ds in SETS:
        recs = json.load(open(A / f'lofo_tools_bp_{ds}.json'))['recs']
        T = SC.load([ds])[:len(recs)]
        if NMAX:
            recs, T = recs[:NMAX], T[:NMAX]
        names = [f'{ds}_{i}' for i in range(len(T))]
        seqs = [t['seq'] for t in T]
        print(f'{ds}: running BPfold on {len(seqs)} sequences', flush=True)
        with tempfile.TemporaryDirectory(prefix=f'bpfold_{ds}_', dir='/tmp') as td:
            got = run_bpfold(seqs, names, Path(td))
        keep = [i for i, n in enumerate(names) if n in got]
        if not keep:
            res['sets'][ds] = {'error': 'BPfold produced no parsable output'}
            continue
        trues = [[tuple(x) for x in T[i]['true_pairs']] for i in keep]
        lens = [len(seqs[i]) for i in keep]
        preds = [db_to_pairs(got[names[i]][0]) for i in keep]
        cis = np.array([got[names[i]][1] for i in keep], float)
        sc = np.array([M.score(p, t, n, False) for p, t, n in zip(preds, trues, lens)])
        f1 = sc[:, 2]
        ours = np.array([[recs[i]['cands'][c]['f1'] for c in L.CANDS] for i in keep])
        ok = ~np.isnan(cis)
        if not ok.all():
            print(f'  WARNING: {int((~ok).sum())} of {len(cis)} sequences have no CI; '
                  f'correlations use the {int(ok.sum())} that do', flush=True)
        na, a = norm_aurc(f1[ok], cis[ok])
        res['sets'][ds] = {
            'n': len(keep), 'n_dropped': len(names) - len(keep),
            'BPfold_PPV': float(sc[:, 0].mean()), 'BPfold_Sens': float(sc[:, 1].mean()),
            'BPfold_F1': float(f1.mean()), 'BPfold_MCC': float(sc[:, 3].mean()),
            'our_pool_VBS_f1': float(ours.max(1).mean()),
            'our_best_single_tool_f1': float(ours.mean(0).max()),
            'bpfold_beats_our_whole_pool_fraction': float((f1 > ours.max(1)).mean()),
            'CI_mean': float(np.nanmean(cis)), 'CI_missing': int(np.isnan(cis).sum()),
            'n_with_CI': int(ok.sum()),
            'CI_vs_F1_pearson': pearson(cis[ok], f1[ok]), 'CI_vs_F1_spearman': spearman(cis[ok], f1[ok]),
            'CI_auroc_bad': auroc(-cis[ok], (f1[ok] < BAD).astype(int)),
            'CI_normalized_AURC': na, 'CI_AURC': a,
            'n_bad': int((f1 < BAD).sum())}
        print(f"  F1 {f1.mean():.3f}, CI-vs-F1 r {res['sets'][ds]['CI_vs_F1_pearson']:.3f}", flush=True)

    json.dump(res, open(A / 'bpfold_baseline.json', 'w'), indent=1)
    f = lambda v: 'n/a' if v is None or (isinstance(v, float) and math.isnan(v)) else f'{math.floor(v * 1000) / 1000:.3f}'
    for ds, d in res['sets'].items():
        if 'error' in d:
            print(f"\n=== {ds}: {d['error']}")
            continue
        print(f"\n=== {ds}  (n={d['n']}, dropped {d['n_dropped']}, {d['n_bad']} bad)")
        print(f"  BPfold          PPV {f(d['BPfold_PPV'])}  Sens {f(d['BPfold_Sens'])}  "
              f"F1 {f(d['BPfold_F1'])}  MCC {f(d['BPfold_MCC'])}")
        print(f"  our pool        best single tool {f(d['our_best_single_tool_f1'])}, "
              f"oracle {f(d['our_pool_VBS_f1'])}")
        print(f"  BPfold beats our ENTIRE pool on {f(d['bpfold_beats_our_whole_pool_fraction'])} of sequences")
        print(f"  CI vs F1        pearson {f(d['CI_vs_F1_pearson'])} (paper claims 0.641-0.728), "
              f"spearman {f(d['CI_vs_F1_spearman'])}")
        print(f"  CI as detector  AUROC(bad) {f(d['CI_auroc_bad'])}, normalized AURC {f(d['CI_normalized_AURC'])}")
    print('\nwrote', A / 'bpfold_baseline.json')


if __name__ == '__main__':
    main()
