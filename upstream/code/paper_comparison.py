"""Compare the same nine candidates and agreement definition across the three benchmarks."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
import lofo_unc_ablation as L
import rna_selector_controls as controls
import rna_significance as significance
from archive_sensitivity import recompute_agreement
from gate_analysis import boot
import lofo_disagreement_ablation as ablations

OUT = L.A / 'extended'
ALL = 'selector: all uncertainty'
CONSENSUS = 'consensus, no learning'
BEST = 'baseline: best single tool (on fitting set)'


def paired(values):
    a, b = values[ALL], values[CONSENSUS]
    delta, ci = boot(a, b)
    return dict(n=len(a), means={key: float(x.mean()) for key, x in values.items()},
                delta=delta, ci=ci)


def main():
    L.LEAKFREE = True
    L.A = OUT
    families = {}
    for fam in L.FAMS:
        L._CACHE.clear()
        data = L.fold_data(fam)
        values, oracle = significance.variants(data, None, None, lofo_fam=fam)
        values['oracle'] = oracle
        # Match the selector's equal-family weighting for the fixed tool choice.
        fit = np.array([L.mats(data, h, [], [])[2].mean(0) for h in L.FAMS if h != fam])
        values[BEST] = L.mats(data, fam, [], [])[2][:, fit.mean(0).argmax()]
        families[fam] = paired(values)
    delta = np.array([r['delta'] for r in families.values()])
    result = dict(ArchiveII=dict(families=families, family_means={
        key: float(np.mean([r['means'][key] for r in families.values()])) for key in families[L.FAMS[0]]['means']},
        wins=int((delta > 0).sum()), ties=int((delta == 0).sum()),
        sign_p=binomtest(int((delta > 0).sum()), int((delta != 0).sum())).pvalue))
    L.GROUPS['Distance to training data'] = (['sw_max', 'sw_top5', 'len_z'], [])
    source = OUT.parent / 'smith_waterman'
    bp = {}
    for ds in ['VL0', 'TS0', 'bpnew']:
        bp[ds] = json.loads((source / f'lofo_tools_bp_{ds}.json').read_text())['recs']
        for rec in bp[ds]:
            recompute_agreement(rec)
        assert controls.groups_present(bp, ds).keys() == L.GROUPS.keys()
    for ds in ['TS0', 'bpnew']:
        values, oracle = significance.variants(bp, 'VL0', ds)
        values['oracle'] = oracle
        result[ds] = paired(values)
        sets, _ = ablations.build_sets(L.GROUPS)
        extra = {}
        for name, (sf, cf) in sets.items():
            args = (L.BASE[1] + sf, L.BASE[2] + cf)
            S, C, Y = L.mats(bp, 'VL0', *args)
            St, Ct, Yt = L.mats(bp, ds, *args)
            choices = controls.fit_predict(S, C, Y, np.ones(len(Y)), St, Ct, 'ridge')
            extra[name] = Yt[np.arange(len(Yt)), choices]
        ref = next(name for name in sets if ' ALONE' in name)
        assert np.allclose(extra[ref], values['selector: Tool disagreement alone'])
        assert np.allclose(extra['Tool disagreement + everything else'], values[ALL])
        result[ds]['ablations'] = {key: float(x.mean()) for key, x in extra.items()}
        result[ds]['tests'] = ablations.comparisons(extra, ref)
    (OUT / 'paper_comparison.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    for k, data in result.items():
        print(k, data.get('family_means', data.get('means')), data.get('ci'), data.get('wins'))


if __name__ == '__main__':
    main()
