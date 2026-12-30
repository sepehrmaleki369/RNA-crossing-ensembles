"""Shared loading + metrics for ArchiveII candidate pools."""
import os as _os, pathlib as _pl, sys as _sys
_HERE = _pl.Path(__file__).resolve().parent
_sys.path.insert(0, str(_HERE))
_os.chdir(_HERE.parent)            # deposit root: data/ and out/ live here
_pl.Path('out').mkdir(exist_ok=True)
import json
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parent.parent / 'data'
FAMILIES = ['16s','23s','5s','RNaseP','grp1','srp','tRNA','telomerase','tmRNA']

# nine candidates, in Table 2 order (tie-break order for consensus)
CANDS = ['ufold','vienna_mfe','vienna_mea_g0.5','cparty_noinput','softcore_rawprob',
         'blend_const_w0.3_g1.0','rs_mfe','rs_mea','rs_probknot']
NESTED_ONLY = {'vienna_mfe','vienna_mea_g0.5','softcore_rawprob',
               'blend_const_w0.3_g1.0','rs_mfe','rs_mea'}
CROSS_CAPABLE = {'ufold','cparty_noinput','rs_probknot'}
PRETTY = {'ufold':'UFold','vienna_mfe':'ViennaRNA MFE','vienna_mea_g0.5':'ViennaRNA MEA',
          'cparty_noinput':'CParty','softcore_rawprob':'Soft constraints',
          'blend_const_w0.3_g1.0':'Fixed blend','rs_mfe':'Fold','rs_mea':'MaxExpect',
          'rs_probknot':'ProbKnot'}


def load():
    """Return list of per-RNA dicts: name, family, seq, truth(set), cand->set."""
    out = []
    for fam in FAMILIES:
        refs = json.loads((DATA/f'data_raw__ArchiveII_famfold__{fam}_test.json').read_text())
        pred = json.loads((DATA/('results__analysis__extended__leakfree__'
                                 f'outer_{fam}__lofo_tools_{fam}.json')).read_text())
        assert pred['names'] == [r['name'] for r in refs], fam
        for ref, rec in zip(refs, pred['recs']):
            out.append(dict(
                name=ref['name'], family=fam, seq=ref['seq'],
                truth={tuple(p) for p in ref['true_pairs']},
                cands={c: {tuple(p) for p in rec['structs'][c]} for c in CANDS},
                f1s={c: rec['cands'][c]['f1'] for c in CANDS}))
    return out


def f1(S, T):
    if not S and not T: return 1.0
    if not S or not T: return 0.0
    return 2*len(S & T)/(len(S)+len(T))


def prf(S, T):
    """precision, recall, f1 for one RNA."""
    if not S and not T: return 1.0, 1.0, 1.0
    tp = len(S & T)
    p = tp/len(S) if S else float(not T)
    r = tp/len(T) if T else float(not S)
    return p, r, f1(S, T)


def agreement(cands, pool):
    """mean F1 of each candidate against the others in pool."""
    n = len(pool)
    return {c: sum(f1(cands[c], cands[k]) for k in pool if k != c)/(n-1) for c in pool}


def consensus_pick(cands, pool):
    a = agreement(cands, pool)
    best, bl = None, -1.0
    for c in pool:                      # pool must be in tie-break order
        if a[c] > bl + 1e-12:
            best, bl = c, a[c]
    return best, a


def majority_vote(cands, pool, need=None):
    """pairs supported by >= need candidates; drop all pairs on conflicted endpoints."""
    if need is None: need = len(pool)//2 + 1
    cnt = {}
    for c in pool:
        for p in cands[c]: cnt[p] = cnt.get(p, 0) + 1
    kept = {p for p, n in cnt.items() if n >= need}
    ends = {}
    for (i, j) in kept:
        ends[i] = ends.get(i, 0)+1; ends[j] = ends.get(j, 0)+1
    bad = {e for e, n in ends.items() if n > 1}
    return {(i, j) for (i, j) in kept if i not in bad and j not in bad}


# ---------- crossing pairs ----------
def crossing_set(pairs):
    """pairs that cross at least one other pair in the same structure."""
    ps = sorted(pairs)
    out = set()
    for a, (i, j) in enumerate(ps):
        for (k, l) in ps[a+1:]:
            if i < k < j < l or k < i < l < j:
                out.add((i, j)); out.add((k, l))
    return out


def fam_mean(per_rna, key):
    """average key by family then over families (equal family weight)."""
    byf = {}
    for r in per_rna: byf.setdefault(r['family'], []).append(r[key])
    return mean(mean(v) for v in byf.values()), {f: mean(v) for f, v in byf.items()}
