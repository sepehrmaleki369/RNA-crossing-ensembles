"""Recompute all Table 2 alternatives and 72 omission fits after the feature replay."""
from pathlib import Path
import csv,json,os,sys,time,gzip
import numpy as np
base=Path(__file__).resolve().parents[2]
finished=base/'out'
import mfe_refit as m
import review_analysis as review
import robustness
from deadline_experiments import cat
from review_analysis import arrays,read,FAMILIES,METHODS
from pathlib import Path

def evaluate(ds,data,train,test,train_rows,test_rows,ref,weights,groups,store):
    corrected=dict(data)
    for key,val in zip(('sequence','candidate','f1'),test,strict=True):
        corrected[key]=val
    rows=[(set(map(tuple,r['true_pairs'])),s) for r,s in zip(ref,test_rows,strict=True)]
    review.evaluate(ds,rows,corrected,train,weights,groups)
    store[ds]=robustness.assess(ds,corrected,train,weights,train_rows,test_rows,ref)

def bp(ds):
    data=arrays(ds)
    refs=read('pred_scored2e_'+ds+'.json')['records']
    old=read('lofo_tools_bp_VL0.json') if ds=='VL0' else json.loads((base/'data'/('results__analysis__lofo_tools_bp_'+ds+'.json')).read_text())
    structures=cat([r['structs'] for r in old['recs']])
    changes=json.loads((m.mfe/('features_'+ds+'.json')).read_text())
    corrected=m.transform(m.blocks(data),refs,structures,changes,m.bp_mfe,True)
    return data,refs,structures,corrected

def run():
    out=finished/'all_selectors'
    out.mkdir(exist_ok=True)
    review.OUT=out/'diagnostics'
    review.OUT.mkdir(exist_ok=True)
    robustness.OUT=out/'deadline_results'
    robustness.OUT.mkdir(exist_ok=True)
    review.MFE=robustness.MFE=True
    store={}
    vl=arrays('VL0')
    m.sn,m.cn=vl['sequence_columns'].tolist(),vl['candidate_columns'].tolist()
    m.bp_mfe=json.loads((m.mfe/'bp_mfe.json').read_text())
    _,_,tr,train=bp('VL0')
    for ds in ['TS0','bpnew']:
        data,refs,ts,test=bp(ds)
        evaluate(ds,data,train,test,tr,ts,refs,np.ones(len(tr)),None,store)
    cp=json.loads((base/'data/cparty_mfe.json').read_text())
    ref={f:read(f+'_test.json') for f in FAMILIES}
    with gzip.open(base/'analysis/selectors/benchmarks/archiveii_pairs.json.gz') as stream:
        test_rows={r['name']:r['predictions'] for r in json.load(stream)}
    for ds in FAMILIES:
        data=arrays('ArchiveII_'+ds)
        m.sn,m.cn=data['sequence_columns'].tolist(),data['candidate_columns'].tolist()
        order=list(data['training_families'])
        train_refs=[r for f in order for r in ref[f]]
        with gzip.open(base/'analysis/selectors/data'/('inner_'+ds+'.json.gz')) as stream:
            inner=json.load(stream)
        tr=cat([inner[r['name']] for r in train_refs])
        ts=cat([test_rows[r['name']] for r in ref[ds]])
        changes={}
        for f in FAMILIES:
            changes.update(json.loads((m.mfe/f'features_{ds}_{f}.json').read_text()))
        train=m.transform(m.blocks(data,'out_of_fold_'),train_refs,tr,{k:changes[k] for k in inner if k in changes},cp,True)
        test=m.transform(m.blocks(data),ref[ds],ts,{r['name']:changes[r['name']] for r in ref[ds] if r['name'] in changes},cp,True)
        weights=np.repeat(1/data['training_counts'],data['training_counts'])
        groups=np.repeat(data['training_families'],data['training_counts'])
        evaluate(ds,data,train,test,tr,ts,ref[ds],weights/weights.mean(),groups,store)
        print(ds,'complete',flush=True)
    for key,rows in review.tables.items():
        with (review.OUT/(key+'.csv')).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    robustness.summarize(store)
    results=json.loads((finished/'mfe_refit.json').read_text())
    summary={}
    for rule in ['ridge','interaction','ranker','boosting','consensus','blend_const_w0.3_g1.0','pair_majority']:
        rows={r['dataset']:float(r['f1']) for r in review.tables['scores'] if r['rule']==rule}
        assert len(rows)==11
        summary[rule]=[rows['TS0'],rows['bpnew'],float(np.mean([rows[f] for f in FAMILIES]))]
    np.testing.assert_allclose(summary['ridge'],[results['results'][f]['full']['f1'] for f in ('TS0','bpnew')]+[results['summary']['full']],atol=1e-10)
    res=json.loads((robustness.OUT/'robustness.json').read_text())
    assert int(res['means']['omit_n'])==72
    (out/'summary.json').write_text(json.dumps(dict(table2=summary,omission_wins=int(res['means']['omit_wins']),omission_count=72),indent=2))
    print('Complete selector analysis verified',flush=True)
if __name__=='__main__':
    run()
