"""Paired comparison of the two nesting rules against the fixed ArchiveII references."""
from pathlib import Path
import json, gzip, numpy as np
from itertools import combinations
root=Path(__file__).resolve().parent
original=root
pred=root/'results'
saved={r['name']:r for r in json.load(gzip.open(original/'ufold_reference.json.gz'))}
splits=json.loads((root/'splits.json').read_text())
sequences=json.loads((root/'records.json').read_text())
def crossing(st):
    return {p for p in st if any(p[0]<q[0]<p[1]<q[1] or q[0]<p[0]<q[1]<p[1] for q in st)}
def f1(a,b):
    return 2*len(a&b)/(len(a)+len(b)) if a or b else 1.
def summarize(values):
    return dict(n=len(values),f1=np.mean([r[0] for r in values]),predicted=sum(r[1] for r in values),
                matched=sum(r[2] for r in values),reference=sum(r[3] for r in values))
out={}
for fam,split in splits.items():
    path=pred/fam/'predictions.json'
    if not path.exists():continue
    records=json.loads(path.read_text())
    assert set(records)==set(split['test'])
    a,b=[],[]
    assert all(0 <= i < j < len(sequences[key][0]) for key,pairs in records.items() for i,j in pairs)
    for key,pairs in records.items():
        ref=set(map(tuple,saved[key]['truth']))
        reference_crossing=crossing(ref)
        for values,p in [(a,saved[key]['predictions']['ufold']),(b,pairs)]:
            st=set(map(tuple,p))
            pred_crossing=crossing(st)
            values.append((f1(st,ref),len(pred_crossing),len(pred_crossing&reference_crossing),len(reference_crossing)))
    out[fam]=dict(original=summarize(a),optimal=summarize(b),changed=int(sum(v!=w for v,w in zip(a,b,strict=True))))
    print(fam,out[fam])
if not out:raise SystemExit('No optimal-label predictions yet')
if len(out)==9:
    assert sum(v['optimal']['n'] for v in out.values())==3865
    summary={}
    for key in ['original','optimal']:
        rows=[r[key] for r in out.values()]
        totals={m:sum(r[m] for r in rows) for m in ['predicted','matched','reference']}
        summary[key]=dict(f1=np.mean([r['f1'] for r in rows]),**totals,precision=totals['matched']/totals['predicted'] if totals['predicted'] else None,recall=totals['matched']/totals['reference'])
    out['summary']=summary
    print(summary)
tmp=root/'results/summary.tmp'
tmp.write_text(json.dumps(out,indent=2))
tmp.replace(root/'results/ufold_optimal.json')
