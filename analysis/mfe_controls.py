"""Recalculate TS0 and IPknot substitutions with named CParty predictions."""
from pathlib import Path
import json
import numpy as np
from cross_benchmark import load,combine,metrics,aggregate,relation_count
from rnacore import CANDS
from fastcross import crossing_set_np as cross
base=Path(__file__).resolve().parents[1]
out=base/'out'
cparty=json.loads((base/'data/cparty_mfe.json').read_text())
bp=json.loads((base/'analysis/mfe/bp_mfe.json').read_text())
ts0=[]
archive=[]
for ds,f,r,p,ip in load():
    if ds not in ['ArchiveII','TS0']:continue
    truth=set(map(tuple,r['true_pairs']))
    pool={k:set(map(tuple,p[k])) for k in CANDS}
    pool['cparty_noinput']=set(map(tuple,(cparty if ds=='ArchiveII' else bp)[r['name']]['pairs']))
    methods=combine(pool,CANDS)
    if ds=='ArchiveII':
        pool['ipknot']=ip
        for omit in CANDS:
            keys=[k for k in CANDS if k!=omit]+['ipknot']
            methods[omit]=combine(pool,keys)['two_votes']
    tc=cross(truth)
    output=dict(family=f,n_cross=len(tc),relations=relation_count(truth),
                methods={k:metrics(s,truth,tc,0) for k,s in methods.items()})
    (archive if ds=='ArchiveII' else ts0).append(output)
report={}
for key,rows in [('ArchiveII',archive),('TS0',ts0)]:
    report[key]={}
    for k in rows[0]['methods']:
        m=aggregate(rows,k)
        m['family_mean_f1']=float(np.mean([np.mean([r['methods'][k]['f1'] for r in rows if r['family']==fam]) for fam in sorted({r['family'] for r in rows})]))
        report[key][k]=m
(out/'mfe_controls.json').write_text(json.dumps(report,indent=2))
