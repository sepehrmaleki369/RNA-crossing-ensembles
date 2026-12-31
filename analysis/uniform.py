"""Uniform MFE scoring, paired family analysis and inputs for Figures 1 and 2."""
import json
import pickle
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import numpy as np
from rnacore import CANDS, FAMILIES, NESTED_ONLY, load, f1, consensus_pick
from fastcross import crossing_set_np as cross
from cross_benchmark import combine
from mfe_sensitivity import interval

out = Path('out')
refs = load()
preds = json.loads(Path('data/cparty_mfe.json').read_text())
fit = json.loads((out/'mfe_refit.json').read_text())['results']
saved = json.loads((out/'mfe_sensitivity.json').read_text())['mfe']
by_family = defaultdict(list)
for row in refs:
    by_family[row['family']].append(row)
for fam, block in by_family.items():
    idx = json.loads((Path('analysis/selectors/data')/(fam+'_test.json')).read_text())
    assert [r['name'] for r in idx] == [r['name'] for r in block]
    for r, choice in zip(block,fit[fam]['full']['choices'],strict=True):
        r['ridge_pick'] = choice

data = defaultdict(list)
overlaps = Counter()
plain = Counter()
for r in refs:
    t, c = r['truth'], r['cands']
    tc = r['cross_truth'] = cross(t)
    c['cparty_noinput'] = set(map(tuple,preds[r['name']]['pairs']))
    methods = combine(c,CANDS)
    r['cons_pick'], ag = consensus_pick(c,CANDS)
    r['cons'],r['vote'] = methods['consensus'],methods['majority']
    r['ridge'] = methods['ridge'] = c[r['ridge_pick']]
    voters = [s for k,s in c.items() if k not in NESTED_ONLY]
    for sets, counter in [(voters,plain),([cross(s) for s in voters],overlaps)]:
        counter.update(sum(pair in s for s in sets) for pair in tc)
    for name,s in {**methods,**c}.items():
        x = cross(s)
        hit = cross(t&s)
        data[name].append(dict(family=r['family'],f1=f1(s,t),nested_f1=f1(s-x,t-tc),
            x_f1=f1(x,tc),called=len(x),status=len(x&tc),partner=len(hit),
            ref=len(tc),retained=len(s&tc),flag=int(not tc and bool(x)),
            complete=int(bool(tc) and tc==hit),agreement=ag[r['cons_pick']]))

def summarize(rows):
    pos = [r for r in rows if r['ref']]
    res = {k:sum(r[k] for r in rows) for k in ('status','partner','called','ref','flag','complete','retained')}
    for k in ('status','partner'):
        res['any_'+k] = sum(r[k]>0 for r in pos)
    res['any_call_pos'] = sum(r['called']>0 for r in pos)
    res['calls_pos'] = sum(r['called'] for r in pos)
    for k in ('f1','nested_f1','x_f1'):
        res[k+'_positive'] = float(np.mean([r[k] for r in pos])) if pos else None
    res['pooled_f1'] = float(np.mean([r['f1'] for r in rows]))
    res['nested_ref_f1'] = float(np.mean([r['f1'] for r in rows if not r['ref']])) if len(pos)<len(rows) else None
    return res

result = dict(overlaps=dict(overlaps),plain=dict(plain),scores={},contrasts={})
for k,rows in data.items():
    s = summarize(rows)
    fams = {f:summarize([r for r in rows if r['family']==f]) for f in FAMILIES}
    s['family_f1'] = float(np.mean([q['pooled_f1'] for q in fams.values()]))
    s['families'] = fams
    for key in ['partner','status']:
        s['family_'+key] = float(np.mean([q[key]/q['ref'] for q in fams.values() if q['ref']]))
    if k in ('consensus','majority','two_votes'):
        for key in ('called','partner','status'):
            assert s[key]==saved[k][key]
        assert abs(s['family_f1']-saved[k]['family_f1'])<1e-10
    result['scores'][k]=s

scores=result['scores']
for fam in FAMILIES:
    assert abs(scores['ridge']['families'][fam]['pooled_f1']-fit[fam]['full']['f1'])<1e-10
    assert abs(scores['consensus']['families'][fam]['pooled_f1']-fit[fam]['consensus'])<1e-10
for left,right,keys in [('two_votes','consensus',['status','partner']),('two_votes','majority',['status','partner']),
                        ('consensus','ridge',['pooled_f1']),('majority','ridge',['pooled_f1']),('majority','consensus',['pooled_f1'])]:
    for key in keys:
        def value(q):
            return q[key] if key=='pooled_f1' else q[key]/q['ref']
        x,y = [scores[k]['families'] for k in (left,right)]
        fams = [f for f in FAMILIES if key=='pooled_f1' or x[f]['ref']]
        delta = np.array([value(x[f])-value(y[f]) for f in fams])
        result['contrasts'][left+'-'+right+'_'+key] = dict(
            families=fams,effects=delta.tolist(),mean=float(delta.mean()),interval=interval(delta),
            leave_one_out={f:float(np.delete(delta,i).mean()) for i,f in enumerate(fams)})
result['ridge_nested']=sum(bool(r['cross_truth']) and r['ridge_pick'] in NESTED_ONLY for r in refs)
result['partner_improvements']=sum(a['partner']>b['partner'] for a,b in zip(data['two_votes'],data['consensus'],strict=True))
half=[]
for f in FAMILIES:
    rows=sorted((r for r in data['consensus'] if r['family']==f),key=lambda r:-r['agreement'])
    half.append(summarize(rows[:(len(rows)+1)//2]))
result['family_half']={'f1':float(np.mean([v['pooled_f1'] for v in half])),
                       'status':sum(v['status'] for v in half),'ref':sum(v['ref'] for v in half)}
(out/'uniform.json').write_text(json.dumps(result,indent=2))
(out/'uniform.pkl').write_bytes(pickle.dumps(refs))
print(result['contrasts'])
