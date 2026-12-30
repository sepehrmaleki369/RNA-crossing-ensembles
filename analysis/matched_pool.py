"""Hold pool size fixed and vary which candidate IPknot replaces."""
import json
from pathlib import Path
import numpy as np
from cross_benchmark import load,combine,metrics,aggregate,relation_count
from rnacore import CANDS,CROSS_CAPABLE
from fastcross import crossing_set_np as cross
root=Path(__file__).resolve().parents[1]
rows=[]
for dataset,f,r,p,ip in load():
    if dataset!='ArchiveII':break
    truth=set(map(tuple,r['true_pairs']))
    c={k:set(map(tuple,p[k])) for k in CANDS}
    c['ipknot']=ip
    ref=cross(truth)
    methods={}
    for omit in CANDS:
        keys=[k for k in CANDS if k!=omit]+['ipknot']
        assert len(keys)==9
        for rule,s in combine(c,keys).items():
            methods[omit+'_'+rule]=metrics(s,truth,ref,0)
    rows.append(dict(family=f,n_cross=len(ref),relations=relation_count(truth),methods=methods))
assert len(rows)==3865
out={}
for omit in CANDS:
    out[omit]={}
    for rule in ['consensus','majority','two_votes']:
        k=omit+'_'+rule
        result=aggregate(rows,k)
        result['family_mean_f1']=float(np.mean([np.mean([x['methods'][k]['f1'] for x in rows if x['family']==fam]) for fam in sorted({r['family'] for r in rows})]))
        out[omit][rule]=result
    a=out[omit]['two_votes']
    print(omit,'three' if omit in CROSS_CAPABLE else 'four',a['status'],a['partner'],a['nested_flag'],round(a['family_mean_f1'],4))
(root/'out/matched_pool.json').write_text(json.dumps(out,indent=2))
