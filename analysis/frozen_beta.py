"""Evaluate the frozen beta schedules on new Rfam seed families."""
from pathlib import Path
import hashlib
import json
import numpy as np
from rnacore import FAMILIES,CANDS
from cross_benchmark import combine,metrics,relation_count
from fastcross import crossing_set_np as cross

root=Path(__file__).resolve().parent
source=root/'frozen'
read=lambda path:json.loads((source/path).read_text())
records=read('cohort.json')
manifest=read('manifest.json')['records']
assert len(records)==len(manifest)==302
for r,expected in zip(records,manifest,strict=True):
    assert r['name']==expected['name'] and hashlib.sha256(r['seq'].encode()).hexdigest()==expected['sha256']
reference=[set(map(tuple,r['truth'])) for r in records]
assert sum(bool(cross(t)) for t in reference)==2
assert len({r['sha256'] for r in records})==302
n=len(reference)
summary={}
folds={}
outcomes={key:{method:[] for method in ('soft','consensus','majority','two_votes')} for key in ('primary','expanded')}
for fold in FAMILIES:
    data=read('frozen_'+fold+'.json')
    assert [r['name'] for r in data]==[r['name'] for r in records]
    folds[fold]={}
    for arm in outcomes:
        scores={k:[] for k in outcomes[arm]}
        for r,t in zip(data,reference,strict=True):
            pool={k:set(map(tuple,v)) for k,v in r['candidates'].items()}
            if arm=='expanded':pool['softcore_rawprob']=set(map(tuple,r['expanded']))
            predictions=combine(pool,CANDS)
            predictions['soft']=pool['softcore_rawprob']
            for method,pred in predictions.items():
                scores[method].append(metrics(pred,t,cross(t),relation_count(t)))
        folds[fold][arm]={}
        for method,rows in scores.items():
            outcomes[arm][method].append(rows)
            folds[fold][arm][method]={key:float(np.mean([r[key] for r in rows])) if key=='f1' else int(sum(r[key] for r in rows)) for key in ('f1','status','partner','nested_flag')}
for method in outcomes['primary']:
    scores={arm:np.array([[r['f1'] for r in rows] for rows in outcomes[arm][method]]).mean(axis=0) for arm in outcomes}
    delta=scores['expanded']-scores['primary']
    draws=np.random.default_rng(20261231).integers(0,n,size=(10000,n))
    summary[method]={arm:float(v.mean()) for arm,v in scores.items()}
    summary[method].update(delta=float(delta.mean()),interval=np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist(),
                           improved=int(sum(delta>0)),worse=int(sum(delta<0)))
    for arm in outcomes:
        summary[method][arm+'_counts']={key:sum(folds[f][arm][method][key] for f in FAMILIES) for key in ('status','partner','nested_flag')}
result=dict(n=n,reference_crossings=sum(len(cross(t)) for t in reference),positive=sum(bool(cross(t)) for t in reference),summary=summary,folds=folds)
(root.parent/'out/frozen_beta.json').write_text(json.dumps(result,indent=2))
print(json.dumps(summary,indent=2))
