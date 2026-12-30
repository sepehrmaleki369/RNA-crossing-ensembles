"""Evaluate consensus sensitivity, per-sequence decisions and coverage from saved predictions."""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import crossfit_report as cf
import lofo_unc_ablation as L
import rna_selector_controls as controls
from archive_sensitivity import recompute_agreement
from hfold_pipeline import prf
from gate_analysis import boot

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/analysis/extended'
C = L.CANDS


def compare(data, test, prediction, expected):
    rows = data[test]
    y = L.mats(data, test, [], [])[2]
    n = len(y)
    agree = np.zeros((n, len(C), len(C)))
    for i, row in enumerate(rows):
        pairs = [set(map(tuple, row['structs'][c])) for c in C]
        for a, b in combinations(range(len(C)), 2):
            agree[i, a, b] = agree[i, b, a] = prf(pairs[a], pairs[b])[2]
    # Match the selector's floating point reduction and tie-breaking exactly.
    agreement = np.array([[row['cands'][c]['agree_mean'] for c in C] for row in rows])
    assert np.allclose(agreement, agree.sum(axis=2) / (len(C)-1))
    choose = agreement.argmax(1)
    indices = np.arange(n)
    consensus = y[indices, choose]
    learned = y[indices, prediction]
    assert np.isclose(consensus.mean(), expected, atol=1e-12, rtol=0)
    drop = {}
    for j, c in enumerate(C):
        keep = [k for k in range(len(C)) if k != j]
        decision = agree[:, keep][:, :, keep].sum(axis=2).argmax(1)
        drop[c] = float(y[indices, np.array(keep)[decision]].mean())
    curves = {}
    for key, signal in [('agreement', agreement.max(1)), ('ensemble', -np.array([r['seq']['ens_div_ens'] for r in rows]))]:
        # A random order among tied confidence values has the mean accuracy of that block.
        order = np.argsort(-signal, kind='stable')
        values = consensus[order].copy()
        for group in np.split(np.arange(n), np.where(np.diff(signal[order]) != 0)[0]+1):
            values[group] = values[group].mean()
        curve = values.cumsum()/np.arange(1, n+1)
        curves[key] = [float(curve[max(0, round(n*k/100)-1)]) for k in range(10, 101)]
    counts = dict(same_choice=int((prediction == choose).sum()),
                  better=int((learned > consensus+1e-12).sum()), worse=int((learned < consensus-1e-12).sum()))
    return dict(n=n, consensus=float(consensus.mean()), learned=float(learned.mean()),
                delta=boot(learned, consensus), drop=drop, curves=curves, counts=counts,
                choices={c:int((choose==j).sum()) for j,c in enumerate(C)},
                learned_choices={c:int((prediction==j).sum()) for j,c in enumerate(C)})


def main():
    L.A = OUT
    L.LEAKFREE = True
    reference = json.loads((OUT/'paper_comparison.json').read_text())
    cross = json.loads((OUT.parent/'crossfit/crossfit_comparison.json').read_text())
    records = {f:cf.read(cf.ROOT/'data_raw/ArchiveII_famfold'/f'{f}_test.json') for f in L.FAMS}
    families = {}
    for fam in L.FAMS:
        L._CACHE.clear()
        original = L.fold_data(fam)
        data, _ = cf.load_inner(fam, records, original)
        sf, fields, *_ = controls.all_unc(L.GROUPS)
        scores, choices = L.select(data, fam, sf, fields)
        assert np.isclose(scores.mean(), cross['families'][fam]['means'][cf.FULL])
        expected = reference['ArchiveII']['families'][fam]['means']['consensus, no learning']
        families[fam] = compare(data, fam, choices, expected)
        print('ArchiveII', fam, flush=True)
    result = {'ArchiveII':dict(families=families,
              drop={c:float(np.mean([v['drop'][c] for v in families.values()])) for c in C},
              counts={k:sum(v['counts'][k] for v in families.values()) for k in families[L.FAMS[0]]['counts']})}
    L.GROUPS['Distance to training data'] = (['sw_max','sw_top5','len_z'], [])
    data = {}
    for ds in ['VL0', 'TS0', 'bpnew']:
        path = OUT.parent/'smith_waterman'/f'lofo_tools_bp_{ds}.json'
        data[ds] = json.loads(path.read_text())['recs']
        for row in data[ds]:
            recompute_agreement(row)
    sf, fields, *_ = controls.all_unc(L.GROUPS)
    s, c, y = L.mats(data, 'VL0', sf, fields)
    for ds in ['TS0', 'bpnew']:
        st, ct, _ = L.mats(data, ds, sf, fields)
        choices = controls.fit_predict(s, c, y, np.ones(len(y)), st, ct, 'ridge')
        result[ds] = compare(data, ds, choices, reference[ds]['means']['consensus, no learning'])
        assert np.isclose(result[ds]['learned'], reference[ds]['means']['selector: all uncertainty'])
        print(ds, flush=True)
    cf.save(OUT/'bcb_diagnostics.json', result)
    print('Complete',flush=True)


if __name__ == '__main__':
    main()
