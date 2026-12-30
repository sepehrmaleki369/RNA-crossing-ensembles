"""Training-only fixed selectors for all-pair F1 and crossing recovery."""
from pathlib import Path
import gzip, json, pickle
import numpy as np
from rnacore import CANDS, FAMILIES
from fastcross import crossing_set_np as cross

root=Path(__file__).resolve().parents[1]
sel=root/'analysis/selectors'
out=root/'out'
rows=pickle.loads((out/'rnas.pkl').read_bytes())
scores={}
for family in FAMILIES:
    data=np.load(sel/'benchmarks'/('ArchiveII_'+family+'.npz'))
    with gzip.open(sel/'data'/('inner_'+family+'.json.gz')) as f:
        inner=json.load(f)
    groups=[r for r in rows if r['family']!=family]
    assert set(inner)=={r['name'] for r in groups}
    train=[]
    for f in data['training_families']:
        group=[r for r in groups if r['family']==f]
        stats=[]
        for r in group:
            ref=r['cross_truth']
            pred=[cross(set(map(tuple,inner[r['name']][k]))) for k in CANDS]
            stats.append([len(s&ref)/len(ref) if ref else -float(bool(s)) for s in pred])
        train.append(np.mean(stats,axis=0))
    weights=np.repeat(1/data['training_counts'],data['training_counts'])
    choices={'all_pair':np.average(data['out_of_fold_f1'],axis=0,weights=weights).argmax(),
             'crossing':np.mean(train,axis=0).argmax()}
    test=[r for r in rows if r['family']==family]
    scores[family]={}
    test_f1=data['f1']
    for label,index in choices.items():
        k=CANDS[index]
        chosen=[cross(r['cands'][k]) for r in test]
        scores[family][label]=dict(candidate=k,f1=float(test_f1[:,index].mean()),
             hits=sum(len(s&r['cross_truth']) for s,r in zip(chosen,test)),
             flags=sum(bool(s) and not r['cross_truth'] for s,r in zip(chosen,test)))
for label in choices:
    values=[x[label] for x in scores.values()]
    print(label,np.mean([v['f1'] for v in values]),sum(v['hits'] for v in values),sum(v['flags'] for v in values))
(out/'holdout_controls.json').write_text(json.dumps(scores,indent=2))
