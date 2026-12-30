"""Compare selector and consensus on crossing pairs in the fixed ArchiveII test predictions."""
import json
import numpy as np
import crossfit_report as cf
import lofo_unc_ablation as L
import rna_selector_controls as controls
from rna_pseudoknot import knotted
from hfold_pipeline import prf
from eval_homology_splits import save

OUT = cf.PREVIOUS


def measure(rows):
    tp = sum(r['tp'] for r in rows)
    pred = sum(r['pred'] for r in rows)
    truth = sum(r['truth'] for r in rows)
    pos = [r for r in rows if r['truth']]
    neg = [r for r in rows if not r['truth']]
    return dict(n=len(rows), n_crossing=len(pos), predicted=pred, truth=truth, matched=tp,
                pair_precision=tp/pred if pred else None, pair_recall=tp/truth if truth else None,
                pair_f1=2*tp/(pred+truth) if pred+truth else None,
                detected=sum(r['tp']>0 for r in pos), false_positive=sum(r['pred']>0 for r in neg),
                mean_f1_crossing=float(np.mean([r['f1'] for r in pos])) if pos else None,
                mean_f1_nested=float(np.mean([r['f1'] for r in neg])) if neg else None,
                mean_f1=float(np.mean([r['f1'] for r in rows])))


def main():
    L.A, L.LEAKFREE = OUT, True
    records = {f:cf.read(cf.ROOT/'data_raw/ArchiveII_famfold'/f'{f}_test.json') for f in L.FAMS}
    ref = cf.read(cf.OUT/'crossfit_comparison.json')
    per, pooled = {}, {}
    selected = []
    for fam in L.FAMS:
        L._CACHE.clear()
        original = L.fold_data(fam)
        data, _ = cf.load_inner(fam, records, original)
        sf, fields, *_ = controls.all_unc(L.GROUPS)
        learned = L.select(data, fam, sf, fields)[1]
        prior = L.select(original, fam, sf, fields)[1]
        consensus = np.array([[r['cands'][c]['agree_mean'] for c in L.CANDS] for r in data[fam]]).argmax(1)
        chosen = dict(consensus=consensus, out_of_fold=learned, original=prior)
        for name in ['ufold','cparty_noinput','blend_const_w0.3_g1.0','rs_probknot']:
            chosen[name] = np.full(len(learned), L.CANDS.index(name))
        rows = {name:[] for name in chosen}
        for i, (record, features) in enumerate(zip(records[fam],data[fam],strict=True)):
            true = record['true_pairs']
            cross = knotted(true)
            report = dict(family=fam, name=record['name'], length=len(record['seq']), crossing_pairs=len(cross))
            for name, winners in chosen.items():
                candidate = L.CANDS[winners[i]]
                pairs = features['structs'][candidate]
                pred = knotted(pairs)
                score = prf(pairs,true)[2]
                assert np.isclose(score,features['cands'][candidate]['f1'])
                entry = dict(tp=len(pred & cross),pred=len(pred),truth=len(cross),f1=score)
                rows[name].append(entry)
                if name in ('consensus','out_of_fold','original'):
                    report[name] = dict(candidate=candidate, **entry)
            selected.append(report)
        per[fam] = {name: measure(v) for name,v in rows.items()}
        for name, vals in rows.items():
            pooled.setdefault(name, []).extend(vals)
        for key, refkey in [('consensus','Consensus'),('out_of_fold',cf.FULL),('original','Original fit')]:
            assert np.isclose(per[fam][key]['mean_f1'],ref['families'][fam]['means'][refkey])
        print(fam,len(learned),per[fam]['consensus']['n_crossing'],flush=True)
    assert len(selected) == len({row['name'] for row in selected}) == 3865
    total = {name:measure(v) for name,v in pooled.items()}
    assert all(v['n_crossing']==1008 and v['truth']==38377 for v in total.values())
    save(OUT/'journal_structure.json',dict(families=per,pooled=total))
    save(OUT/'journal_decisions.json',selected)
    print('Complete',flush=True)


if __name__=='__main__':
    main()
