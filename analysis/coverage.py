"""Agreement-based selective prediction, using pooled and family-specific cutoffs."""
from pathlib import Path
from collections import defaultdict
import csv, json, pickle
import numpy as np
from rnacore import CANDS, consensus_pick
from fastcross import crossing_set_np

root=Path(__file__).resolve().parents[1]
out=root/'out'
rows=pickle.loads((out/'rnas.pkl').read_bytes())
families=defaultdict(list)
pool=[]
for r in rows:
    k,a=consensus_pick(r['cands'],CANDS)
    truth=r['cross_truth']
    pred=crossing_set_np(r['cons'])
    record=(a[k],r['cons_f1'],len(truth),len(pred&truth),len(pred))
    families[r['family']].append(record)
    pool.append(record)

def point(rows):
    a=np.asarray(rows)
    total,hits,pred=a[:,2:].sum(0)
    return dict(n=len(a),all_pair_risk=1-a[:,1].mean(),crossing_risk=1-hits/total if total else None,
                crossing_positive=int(sum(a[:,2]>0)),reference_pairs=int(total),hits=int(hits),
                predicted=int(pred),precision=hits/pred if pred else None)

half=[sorted(v,key=lambda r:-r[0])[:len(v)//2] for v in families.values()]
family=point([r for group in half for r in group])
family['mean_f1']=np.mean([np.mean([r[1] for r in group]) for group in half])
scores=np.array([r[0] for r in pool])
curve=[]
for cutoff in sorted(set(scores),reverse=True):
    subset=[r for r in pool if r[0]>=cutoff]
    curve.append(dict(cutoff=cutoff,coverage=len(subset)/len(pool),**point(subset)))
pooled=min(curve,key=lambda v:abs(v['coverage']-.5))
with (out/'coverage.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=curve[0])
    writer.writeheader()
    writer.writerows(curve)
summary=dict(family_half=family,pooled_half=pooled)
(out/'coverage_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
