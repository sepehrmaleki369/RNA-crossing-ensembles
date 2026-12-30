"""Does uncertainty help choose the folding tool per RNA, and which uncertainty helps most? (CPU, seconds)

Reads lofo_tools_<F>.json (+ lofo_ens_<F>.json when the deep ensemble is available).
ArchiveII leave-one-family-out; for held-out family F everything is fitted on the other 8 families only.

Selector: for every candidate tool, a weighted ridge regression (each training family has equal total
weight) predicts the tool's F1 on an RNA from features; the tool with the highest prediction is used.
Feature sets:
    none                 length, GC content, the candidate's number of pairs per nt (no uncertainty)
    none + group G       for each uncertainty family G alone
    all                  none + every group;  all minus G  (what is lost without G)
References: every single tool, the best single tool (chosen on the other 8 families), a perfect chooser.
Main candidate set excludes CONTRAfold (its learned parameters may include these families);
--with_contrafold adds the CONTRAfold candidate and CONTRAfold-posterior group.
Output: results/analysis/lofo_unc_ablation[_cf].json and a printed table.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gate_analysis import boot                                # noqa: E402
from lofo_nested import wridge                                # noqa: E402

A = Path(__file__).resolve().parents[1] / 'results' / 'analysis'
FAMS = ['telomerase', '23s', 'grp1', '16s', 'RNaseP', 'tmRNA', 'tRNA', 'srp', '5s']
CF = '--with_contrafold' in sys.argv
CANDS = ['ufold', 'vienna_mfe', 'vienna_mea_g0.5', 'cparty_noinput', 'softcore_rawprob', 'blend_const_w0.3_g1.0',
         'rs_mfe', 'rs_mea', 'rs_probknot'] + (['cf_mea'] if CF else [])
BASE = ([], ['loglen', 'gc'], ['pairs_per_nt'])        # (name, seq features, candidate features)
GROUPS = {
    'UFold confidence (its own probability)': (['ens_div_raw'], ['ef1_raw', 'eprec_raw']),
    'SVD perturbation (ours)': (['ens_div_svd_s', 'ens_div_svdlr', 'div_svd'],
                                ['ef1_svd_s', 'eprec_svd_s', 'ef1_svdlr', 'eprec_svdlr', 'sup_svd']),
    'MC dropout': (['ens_div_mc_s', 'ens_div_mclr', 'div_mc'], ['ef1_mc_s', 'eprec_mc_s', 'ef1_mclr', 'eprec_mclr', 'sup_mc']),
    'Deep ensemble': (['ens_div_ens', 'div_ens'], ['ef1_ens', 'eprec_ens', 'sup_ens']),
    'Thermodynamic ensemble (ViennaRNA, RNAstructure)': (['mfe_freq', 'ens_div_vienna', 'ens_div_rs'],
                                                          ['ef1_vienna', 'eprec_vienna', 'ef1_rs', 'eprec_rs', 'logprob_per_nt']),
    'Tool disagreement': (['committee'], ['agree_mean']),
    'Distance to training data': (['fam_max', 'fam_top5', 'len_z'], []),
}
if CF:
    GROUPS['CONTRAfold posterior'] = (['ens_div_cf'], ['ef1_cf', 'eprec_cf'])


LEAKFREE = '--leakfree' in sys.argv
_CACHE = {}


def _load_dir(d):
    """Load one directory's lofo_tools_<fam>.json (+ lofo_ens_<fam>.json) for every family."""
    D = {}
    for F in FAMS:
        recs = json.load(open(d / f'lofo_tools_{F}.json'))['recs']
        ens = d / f'lofo_ens_{F}.json'
        if ens.exists():
            E = json.load(open(ens))['recs']
            for r, e in zip(recs, E):
                r['seq'].update(e['seq'])
                for c in r['cands']:
                    r['cands'][c].update(e['cands'][c])
        D[F] = recs
    return D


def load():
    if 'canon' not in _CACHE:
        _CACHE['canon'] = _load_dir(A)
    return _CACHE['canon']


def fold_data(F):
    """The feature set to use for outer fold F.

    Canonical mode returns the usual files, where family H's features came from model_H -- and model_H
    was trained with H held out but F included, which is the leak.

    Leak-free mode returns results/analysis/leakfree/outer_<F>/, where EVERY family's features were
    recomputed with model_F, the one model that never saw F. Passing this dict to select(D, F, ...) is
    then leak-free by construction: both the training families H != F and the test family F are described
    by a model blind to F. Built by code/run_leakfree_aii.sh.
    """
    if not LEAKFREE:
        return load()
    if F not in _CACHE:
        d = A / 'leakfree' / f'outer_{F}'
        if not (d / '.done').exists():
            raise SystemExit(f'leak-free fold {F} is not finished yet ({d}/.done missing); '
                             f'wait for run_leakfree_aii.sh')
        _CACHE[F] = _load_dir(d)
    return _CACHE[F]


def mats(D, F, sf, cf):
    recs = D[F]
    S = np.array([[r['seq'][f] for f in sf] for r in recs]).reshape(len(recs), len(sf))
    Cm = np.array([[[r['cands'][c][f] for f in cf] for c in CANDS] for r in recs]).reshape(len(recs), len(CANDS), len(cf))
    Y = np.array([[r['cands'][c]['f1'] for c in CANDS] for r in recs])
    return S, Cm, Y


def select(D, F, sf, cf):
    others = [H for H in FAMS if H != F]
    tr = [mats(D, H, sf, cf) for H in others]
    Str = np.concatenate([t[0] for t in tr])
    Ctr = np.concatenate([t[1] for t in tr])
    Ytr = np.concatenate([t[2] for t in tr])
    w = np.concatenate([np.full(len(t[2]), 1.0 / len(t[2])) for t in tr])
    w = w / w.mean()
    Ste, Cte, Yte = mats(D, F, sf, cf)
    pred = np.stack([wridge(np.c_[Str, Ctr[:, k]], Ytr[:, k], w)(np.c_[Ste, Cte[:, k]]) for k in range(len(CANDS))], 1)
    ch = pred.argmax(1)
    return Yte[np.arange(len(Yte)), ch], ch


def main():
    D = fold_data(FAMS[0])
    groups = {g: v for g, v in GROUPS.items()
              if all(f in D[FAMS[0]][0]['seq'] for f in v[0]) and all(f in D[FAMS[0]][0]['cands']['ufold'] for f in v[1])}
    missing = [g for g in GROUPS if g not in groups]
    sets = {'no uncertainty': ([], [])}
    for g, v in groups.items():
        sets[f'+ {g}'] = v
    sets['all uncertainty'] = (sum((v[0] for v in groups.values()), []), sum((v[1] for v in groups.values()), []))
    for g in groups:
        sets[f'all minus {g}'] = (sum((v[0] for h, v in groups.items() if h != g), []),
                                  sum((v[1] for h, v in groups.items() if h != g), []))
    per = {F: {} for F in FAMS}
    choices = {}
    for F in FAMS:
        D = fold_data(F)
        Y = mats(D, F, [], [])[2]
        for k, c in enumerate(CANDS):
            per[F][f'tool: {c}'] = Y[:, k]
        means = {c: np.mean([mats(D, H, [], [])[2][:, k].mean() for H in FAMS if H != F]) for k, c in enumerate(CANDS)}
        best = max(means, key=means.get)
        per[F]['best single tool (chosen on other families)'] = Y[:, CANDS.index(best)]
        per[F]['perfect chooser (ceiling)'] = Y.max(1)
        for name, (sf, cf) in sets.items():
            y, ch = select(D, F, BASE[1] + sf, BASE[2] + cf)
            per[F][name] = y
            choices.setdefault(name, {})[F] = {CANDS[k]: int((ch == k).sum()) for k in range(len(CANDS))}
    keys = list(per[FAMS[0]])
    pool = lambda k: np.concatenate([per[F][k] for F in FAMS])
    famavg = {k: float(np.mean([per[F][k].mean() for F in FAMS])) for k in keys}
    pooled = {k: float(pool(k).mean()) for k in keys}
    ref_tool, ref_none = 'best single tool (chosen on other families)', 'no uncertainty'
    vs_tool = {k: boot(pool(k), pool(ref_tool)) for k in keys if k != ref_tool}
    vs_none = {k: boot(pool(k), pool(ref_none)) for k in keys if k != ref_none}
    fam_vs = lambda k, r: [F for F in FAMS if boot(per[F][k], per[F][r])[1][0] > 0]
    fam_vs_w = lambda k, r: [F for F in FAMS if boot(per[F][k], per[F][r])[1][1] < 0]
    sel = [k for k in keys if not k.startswith('tool:')]
    res = {'candidates': CANDS, 'groups_missing': missing, 'family_average': famavg, 'pooled': pooled,
           'minus_best_tool': vs_tool, 'minus_no_uncertainty': vs_none,
           'families_better_than_best_tool': {k: fam_vs(k, ref_tool) for k in sel if k != ref_tool},
           'families_worse_than_best_tool': {k: fam_vs_w(k, ref_tool) for k in sel if k != ref_tool},
           'families_better_than_no_uncertainty': {k: fam_vs(k, ref_none) for k in sel if k != ref_none},
           'families_worse_than_no_uncertainty': {k: fam_vs_w(k, ref_none) for k in sel if k != ref_none},
           'per_family_mean': {F: {k: float(per[F][k].mean()) for k in keys} for F in FAMS},
           'choices': choices}
    suffix = ('_cf' if CF else '') + ('_lf' if LEAKFREE else '')
    json.dump(res, open(A / f'lofo_unc_ablation{suffix}.json', 'w'), indent=1)
    f = lambda v: f'{math.floor(v * 1000) / 1000:.3f}'
    ci = lambda d: f'{f(d[0])} [{f(d[1][0])}, {f(d[1][1])}]'
    print('candidates:', CANDS, '| groups not available yet:', missing)
    print(f"{'method':62s} {'famavg':>6s} {'pooled':>6s}  {'minus best tool':22s} {'minus no-uncertainty':22s} fam+/-(vs none)")
    for k in keys:
        a = ci(vs_tool[k]) if k in vs_tool else ''
        b = ci(vs_none[k]) if k in vs_none else ''
        fs = f"{len(res['families_better_than_no_uncertainty'].get(k, []))}/{len(res['families_worse_than_no_uncertainty'].get(k, []))}" if k in sel and k != ref_none else ''
        print(f"{k[:62]:62s} {f(famavg[k]):>6s} {f(pooled[k]):>6s}  {a:22s} {b:22s} {fs}")
    gap = famavg['perfect chooser (ceiling)'] - famavg[ref_tool]
    for k in ['no uncertainty', 'all uncertainty']:
        print(f'share of the best-tool-to-ceiling gap closed by "{k}": {(famavg[k] - famavg[ref_tool]) / gap:.0%}')


def main_bp():
    """bpRNA mode: selector and the best single tool are fitted / chosen on VL0 only; reported on TS0 and
    bpRNA-new (UFold trained on TR0, so TS0 = familiar families, bpRNA-new = new Rfam families)."""
    D = {ds: json.load(open(A / f'lofo_tools_bp_{ds}.json'))['recs'] for ds in ['VL0', 'TS0', 'bpnew']}
    groups = {g: v for g, v in GROUPS.items()
              if all(f in D['VL0'][0]['seq'] for f in v[0]) and all(f in D['VL0'][0]['cands']['ufold'] for f in v[1])}
    sets = {'no uncertainty': ([], [])}
    for g, v in groups.items():
        sets[f'+ {g}'] = v
    sets['all uncertainty'] = (sum((v[0] for v in groups.values()), []), sum((v[1] for v in groups.values()), []))
    for g in groups:
        sets[f'all minus {g}'] = (sum((v[0] for h, v in groups.items() if h != g), []),
                                  sum((v[1] for h, v in groups.items() if h != g), []))
    m = lambda ds, sf, cf: mats(D, ds, sf, cf)
    Yv = m('VL0', [], [])[2]
    best = CANDS[int(Yv.mean(0).argmax())]
    res, f = {'candidates': CANDS, 'best_tool_on_VL0': best}, (lambda v: f'{math.floor(v * 1000) / 1000:.3f}')
    ci = lambda d: f'{f(d[0])} [{f(d[1][0])}, {f(d[1][1])}]'
    for ds in ['TS0', 'bpnew']:
        Y = m(ds, [], [])[2]
        per = {f'tool: {c}': Y[:, k] for k, c in enumerate(CANDS)}
        per['best single tool (chosen on VL0)'] = Y[:, CANDS.index(best)]
        per['perfect chooser (ceiling)'] = Y.max(1)
        for name, (sf, cf) in sets.items():
            Sv, Cv, Yv = m('VL0', BASE[1] + sf, BASE[2] + cf)
            St, Ct, _ = m(ds, BASE[1] + sf, BASE[2] + cf)
            w = np.ones(len(Yv))
            pred = np.stack([wridge(np.c_[Sv, Cv[:, k]], Yv[:, k], w)(np.c_[St, Ct[:, k]]) for k in range(len(CANDS))], 1)
            per[name] = Y[np.arange(len(Y)), pred.argmax(1)]
        r = {'mean': {k: float(v.mean()) for k, v in per.items()},
             'minus_best_tool': {k: boot(v, per['best single tool (chosen on VL0)']) for k, v in per.items()},
             'minus_no_uncertainty': {k: boot(v, per['no uncertainty']) for k, v in per.items()}}
        H = [('+ SVD perturbation (ours)', '+ UFold confidence (its own probability)'),
             ('+ MC dropout', '+ UFold confidence (its own probability)'),
             ('+ Deep ensemble', '+ UFold confidence (its own probability)'),
             ('+ SVD perturbation (ours)', '+ MC dropout'), ('+ Deep ensemble', '+ SVD perturbation (ours)'),
             ('+ Deep ensemble', '+ MC dropout'),
             ('+ Deep ensemble', '+ Thermodynamic ensemble (ViennaRNA, RNAstructure)'),
             ('all uncertainty', 'all minus SVD perturbation (ours)')]
        r['paired'] = {f'{a} minus {b}': boot(per[a], per[b]) for a, b in H if a in per and b in per}
        best_hind = max([k for k in per if k.startswith('tool:')], key=lambda k: per[k].mean())
        r['best_tool_in_hindsight'] = [best_hind, float(per[best_hind].mean())]
        res[ds] = r
        print(f'\n=== {ds} ({len(Y)} RNAs); best single tool on VL0 = {best}; best tool in hindsight = {best_hind} {f(per[best_hind].mean())}')
        for k, v in r['paired'].items():
            print(f'  paired: {k:90s} {ci(v)}')
        print(f"{'method':62s} {'mean':>6s}  {'minus best tool':24s} {'minus no-uncertainty':24s}")
        for k in per:
            print(f"{k[:62]:62s} {f(r['mean'][k]):>6s}  {ci(r['minus_best_tool'][k]):24s} {ci(r['minus_no_uncertainty'][k]):24s}")
    json.dump(res, open(A / f'lofo_unc_ablation_bp{"_cf" if CF else ""}.json', 'w'), indent=1)


if __name__ == '__main__':
    main_bp() if '--bp' in sys.argv else main()
