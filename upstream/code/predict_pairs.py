"""UFold base-pair predictions with per-pair uncertainty, for the hierarchical-folding experiment.

For every sequence: the true structure INCLUDING pseudoknots (canonical pairs AU/CG/GU), and
every pair UFold predicts (post-processed probability > 0.5) with
    p        the post-processed pair probability (the model's own confidence)
    var_svd  SVD weight perturbation: variance of p over N perturbed networks (ours)
    var_mcd  post-hoc MC dropout: variance of p over N dropout passes
Datasets (all standard benchmarks, real structures):
    VL0      bpRNA-1m validation (used ONLY to choose thresholds)
    TS0      bpRNA-1m test, with its pseudoknot annotations
    PDB_TS1  SPOT-RNA PDB test set 1 (high-resolution structures)
    PDB_TS2  SPOT-RNA PDB test set 2
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_uncertainty_rna as E                          # noqa: E402  (UFold imports, FastSVD, PostHocDropout, pp)
import prep_data as PD                                    # noqa: E402  (bpRNA .st parsing)
from ufold.data_generator import creatmat, get_cut_len, perm  # noqa: E402

RAW = E.ROOT / 'data_raw'
CANON = {'AU', 'UA', 'CG', 'GC', 'GU', 'UG'}


def parse_st_all(path):
    """bpRNA .st: sequence and ALL pairs (nested and pseudoknotted)."""
    lines = [l.rstrip('\n') for l in open(path)]
    body = [l for l in lines if l and not l.startswith('#')]
    seq, db = body[0].strip().upper().replace('T', 'U'), body[1].strip()
    stacks, pairs = {}, []
    for i, c in enumerate(db):
        if c in '([{<' or (c.isalpha() and c.isupper()):
            stacks.setdefault(c, []).append(i)
        elif c in ')]}>':
            pairs.append((stacks['([{<'[')]}>'.index(c)]].pop(), i))
        elif c.isalpha() and c.islower():
            pairs.append((stacks[c.upper()].pop(), i))
    return seq, sorted(pairs)


def load_dataset(name):
    out, excluded = [], []
    if name.startswith('AII_'):
        # ArchiveII family-fold split prepared by prep_archiveii.py: AII_<family>_<valid|test>
        fam, split = name[4:].rsplit('_', 1)
        js = json.load(open(RAW / 'ArchiveII_famfold' / f'{fam}_{split}.json'))
        return [(r['name'], r['seq'], [tuple(p) for p in r['true_pairs']]) for r in js], excluded
    if name.startswith('EXT_'):
        # Externally prepared set, so any sequence collection can be folded by the normal pipeline:
        #   data_raw/ext/<name>.json  ->  {"records": [{"name":..., "seq":..., "true_pairs": [[i,j],...]}]}
        # or the same with records as a {name: {seq, true_pairs}} mapping. Pairs are 0-BASED, like the
        # rest of this pipeline. Used for Archive-NoFam (EXT_nofam) and the Flamm random-sequence control
        # (EXT_flamm); add a file, no code change.
        js = json.load(open(RAW / 'ext' / f'{name}.json'))
        recs = js['records'] if isinstance(js, dict) else js
        it = recs.items() if isinstance(recs, dict) else ((r['name'], r) for r in recs)
        for nm, r in it:
            seq = r['seq'].upper().replace('T', 'U')
            if set(seq) - set('ACGU'):
                excluded.append(nm)
                continue
            out.append((nm, seq, sorted({(int(i), int(j)) for i, j in r.get('true_pairs', []) if int(i) < int(j)})))
        out = [(n, s, [(i, j) for i, j in pr if s[i] + s[j] in CANON]) for n, s, pr in out]
        return out, excluded
    if name == 'bpnew':
        # bpRNA-new (Rfam families absent from bpRNA-1m), from UFold's pickle (Python 2 pickle; one-hot
        # in AUCG order; pairs listed in both directions, 0-based; no pseudoknots in this file)
        import pickle
        recs = pickle.load(open(E.UF / 'data' / 'bpnew.cPickle', 'rb'), encoding='iso-8859-1')
        for r in recs:
            oh = np.array(r.seq)[:r.length]
            seq = ''.join('AUCG'[int(np.argmax(v))] if np.array(v).sum() > 0 else 'N' for v in oh)
            pairs = sorted({(int(i), int(j)) for i, j in r.pairs if int(i) < int(j)})
            out.append((r.name, seq, pairs))
        out = [(n, s, [(i, j) for i, j in p if s[i] + s[j] in CANON]) for n, s, p in out]
        return out, excluded
    if name in ('VL0', 'TS0'):
        for f in sorted((RAW / 'bpRNA_dataset' / name).iterdir()):
            seq, pairs = parse_st_all(f)
            if len(seq) > 600:
                continue
            out.append((f.stem, seq, pairs))
    else:
        split = name.split('_')[1]
        for f in sorted((RAW / 'PDB_dataset' / f'{split}_labels').iterdir()):
            seq = ''.join(l.strip() for l in open(RAW / 'PDB_dataset' / f'{split}_sequences' / f.name)
                          if not l.startswith('>')).upper().replace('T', 'U')
            if set(seq) - set('ACGU'):                     # modified nucleotides: excluded, not altered
                excluded.append(f.name)
                continue
            pairs = []
            for l in open(f):
                p = l.split()
                if len(p) >= 2 and p[0].isdigit() and p[1].isdigit():
                    i, j = int(p[0]) - 1, int(p[1]) - 1
                    if i < j:
                        pairs.append((i, j))
            out.append((f.name, seq, sorted(set(pairs))))
    # canonical pairs only (the folding tools predict canonical pairs); also unknown bases get no pairs
    out = [(n, s, [(i, j) for i, j in p if s[i] + s[j] in CANON]) for n, s, p in out]
    return out, excluded


def features(seq):
    """UFold input exactly as Dataset_Cut_concat_new_canonicle builds it."""
    L = len(seq)
    l = get_cut_len(L, 80)
    oh = np.zeros((l, 4))
    oh[:L] = PD.one_hot(seq)
    x = np.zeros((16, l, l))
    for n, (i, j) in enumerate(perm):
        x[n, :L, :L] = np.outer(oh[:L, i], oh[:L, j])
    cm = np.zeros((1, l, l))
    cm[0, :L, :L] = creatmat(oh[:L]).cpu().numpy()
    x = np.concatenate([x, cm], 0)
    return (torch.tensor(x, dtype=torch.float32)[None].to(E.DEV),
            torch.tensor(oh, dtype=torch.float32)[None].to(E.DEV), L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=str(E.ROOT / 'models' / 'ufold_real_TR0_seed0' / 'best.pt'))
    ap.add_argument('--sigma', type=float, default=None, help='default: sigma chosen on VL0 by the pilot evaluation')
    ap.add_argument('--datasets', nargs='+', default=['VL0', 'TS0', 'PDB_TS1', 'PDB_TS2'])
    ap.add_argument('--max_seqs', type=int, default=0)
    a = ap.parse_args()
    if a.sigma is None:
        sj = E.ROOT / 'results' / 'pilot' / 'summary.json'
        a.sigma = json.load(open(sj))['sigma_chosen_on_VL0'] if sj.exists() else 0.2
    torch.manual_seed(0)
    out = E.ROOT / 'results' / 'hfold'
    out.mkdir(parents=True, exist_ok=True)
    net = E.FCNNet(img_ch=17).to(E.DEV)
    net.load_state_dict(torch.load(a.model, map_location=E.DEV))
    net.train()                                           # UFold's test protocol
    svd, mcd = E.FastSVD(net, a.sigma), E.PostHocDropout(net)
    for ds in a.datasets:
        data, excluded = load_dataset(ds)
        recs = []
        for n, (name, seq, true_pairs) in enumerate(data):
            if a.max_seqs and n >= a.max_seqs:
                break
            x, oh, L = features(seq)
            with torch.no_grad():
                u = E.pp(net, x, oh)[0, :L, :L]
            idx = torch.nonzero(torch.triu(u > 0.5, 1))
            vs = svd.sample(x, oh, E.N_SAMPLES)[:, 0, :L, :L].var(0)
            vm = mcd.sample(x, oh, E.N_SAMPLES)[:, 0, :L, :L].var(0)
            pred = [[int(i), int(j), float(u[i, j]), float(vs[i, j]), float(vm[i, j])] for i, j in idx.tolist()]
            recs.append({'name': name, 'seq': seq, 'true_pairs': [list(p) for p in true_pairs], 'pred': pred})
            if (n + 1) % 200 == 0:
                print(f'[{ds}] {n + 1}/{len(data)}', flush=True)
        json.dump({'dataset': ds, 'sigma': a.sigma, 'excluded_modified_bases': excluded, 'records': recs},
                  open(out / f'pred_{ds}.json', 'w'))
        print(f'[{ds}] done: {len(recs)} sequences, excluded (modified bases) {len(excluded)}', flush=True)


if __name__ == '__main__':
    main()
