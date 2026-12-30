"""Check record identity, feature provenance, selector refits and review sensitivities."""
from pathlib import Path
import csv, json, pickle, statistics
from collections import Counter
import numpy as np
from rnacore import CANDS, agreement, f1, consensus_pick, fam_mean
from fastcross import crossing_set_np as cross

root = Path(__file__).resolve().parents[1]
sel = root / 'analysis/selectors'
data = sel / 'data'
out = root / 'out'
def read(path):
    return json.loads(path.read_text())

def check_bp(ds):
    arr = np.load(sel/'benchmarks'/(ds+'.npz'))
    ref = read(data/('pred_scored2e_'+ds+'.json'))['records']
    path = data/'lofo_tools_bp_VL0.json' if ds=='VL0' else root/'data'/('results__analysis__lofo_tools_bp_'+ds+'.json')
    rows = read(path)['recs']
    observed=arr['f1']
    candidate=arr['candidate']
    sequence=arr['sequence']
    assert list(arr['methods']) == CANDS
    col = list(arr['candidate_columns']).index('agree_mean')
    cm = list(arr['sequence_columns']).index('committee')
    diffs = 0
    for i,(r,t) in enumerate(zip(rows,ref,strict=True)):
        pairs = {k:set(map(tuple,v)) for k,v in r['structs'].items()}
        truth = set(map(tuple,t['true_pairs']))
        a = agreement(pairs,CANDS)
        b = agreement(pairs,CANDS+['cf_mea'])
        x = np.array([a[k] for k in CANDS])
        y = np.array([b[k] for k in CANDS])
        np.testing.assert_allclose(x,candidate[i,:,col],atol=1e-9,rtol=0)
        np.testing.assert_allclose(x.mean(),sequence[i,cm],atol=1e-9,rtol=0)
        np.testing.assert_allclose(y,[r['cands'][k]['agree_mean'] for k in CANDS],atol=1e-9,rtol=0)
        np.testing.assert_allclose([f1(pairs[k],truth) for k in CANDS],observed[i],atol=1e-9,rtol=0)
        diffs += int(np.max(abs(x-y))>1e-9)
    return dict(n=len(rows),ten_way_differs=diffs)

def stage(cands,base):
    votes = Counter(p for k in ('ufold','rs_probknot','cparty_noinput') for p in cross(cands[k]))
    used = {i for p in base for i in p}
    result = set(base)
    for p in sorted(votes,key=lambda p:(-votes[p],p)):
        if votes[p]>=2 and used.isdisjoint(p):
            result.add(p)
            used.update(p)
    return result

def metrics(rows,mode):
    hits,partner,pred,flags=0,0,0,0
    scores=[]
    for r in rows:
        c=r['cands']
        primary= c[consensus_pick(c,CANDS)[0]]
        s=stage(c,primary) if mode=='two_votes' else c['ufold'] if mode=='ufold' else primary
        t=r['truth']
        x=cross(s)
        ref=cross(t)
        scores.append(dict(family=r.get('family','TS0'),score=f1(s,t)))
        hits+=len(x&ref)
        partner+=len(cross(s&t))
        pred+=len(x)
        flags+=int(not ref and bool(x))
    return dict(family_f1=fam_mean(scores,'score')[0],predicted=pred,hits=hits,partner=partner,flags=flags)

results={'features':{ds:check_bp(ds) for ds in ['VL0','TS0','bpnew']}}
rows=pickle.loads((out/'rnas.pkl').read_bytes())
ts=pickle.loads((out/'ts0.pkl').read_bytes())
results['ts0']={mode:metrics(ts,mode) for mode in ['consensus','two_votes','ufold']}
assert results['ts0']['two_votes']['hits']==111
results['original']={mode:metrics(rows,mode) for mode in ['consensus','two_votes','ufold']}
mfe=read(root/'data/cparty_mfe.json')
assert set(mfe)=={r['name'] for r in rows}
corrected=[dict(r,cands=dict(r['cands'],cparty_noinput=set(map(tuple,mfe[r['name']]['pairs'])))) for r in rows]
results['named_mfe']={mode:metrics(corrected,mode) for mode in ['consensus','two_votes']}
results['changed_cparty']=sum(r['cands']['cparty_noinput']!=a['cands']['cparty_noinput'] for r,a in zip(rows,corrected))
scores = list(csv.DictReader((sel/'diagnostics/scores.csv').open()))
table={}
for rule in ['ridge','interaction','ranker','boosting','consensus','blend_const_w0.3_g1.0','pair_majority']:
    series=[float(r['f1']) for r in scores if r['rule']==rule]
    assert len(series)==11
    table[rule]=series[:2]+[statistics.mean(series[2:])]
results['table2']=table
assert [round(v,3) for v in table['ridge']]==[.622,.634,.561]
assert [round(v,3) for v in table['ranker']]==[.621,.638,.541]
assert [round(v,3) for v in table['boosting']]==[.616,.635,.540]
assert [round(v,3) for v in table['interaction']]==[.622,.634,.562]
refits=read(sel/'deadline_results/robustness.json')['means']
assert (refits['omit_wins'],refits['omit_n'])==(23,72)
results['refits']=[23,72]
est=np.load(sel/'diagnostics/srp_estimates.npz')['estimates']
q=est[est.argmax(1)==0,0]
assert len(q)==309 and sum(q>1)==7
results['srp']=dict(mean=q.mean(),median=np.median(q),maximum=q.max(),clipped=np.minimum(q,1).mean(),without_seven=q[q<=1].mean(),changed=int(sum(est.argmax(1)!=np.clip(est,0,1).argmax(1))))
d=Counter()
for r in rows:
    if r['cons_pick']!=r['cons_pick_paper']:
        d['label']+=1
        saved=r['cands'][r['cons_pick_paper']]
        d['identical']+=int(saved==r['cons'])
        d['changed_f1']+=int(abs(f1(saved,r['truth'])-r['cons_f1'])>1e-9)
        d['changed_hits']+=int(len(cross(saved)&r['cross_truth'])!=len(cross(r['cons'])&r['cross_truth']))
results['ties']=dict(d)
results['majority_pooled']=statistics.mean(r['vote_f1'] for r in rows)
rec={r['name']:r for r in rows}
beta=[]
for f in sorted(data.glob('updated_*.json')):
    group=read(f)
    original=[]; expanded=[]; consensus=[]
    for entry in group:
        r=rec[entry['name']]
        old=r['cands']['softcore_rawprob']
        new=set(map(tuple,entry['new_pairs']))
        original.append(f1(old,r['truth']))
        expanded.append(f1(new,r['truth']))
        c=dict(r['cands'],softcore_rawprob=new)
        consensus.append(f1(c[consensus_pick(c,CANDS)[0]],r['truth']))
    beta.append([statistics.mean(x) for x in [original,expanded,consensus]])
assert len(beta)==9
grids=[read(f) for f in data.glob('beta_*.json') if 'VL0' not in f.name]
assert len(grids)==9
results['beta_validation_gain']=np.mean([g['grid'][str(g['chosen'])]-g['grid']['0.4'] for g in grids])
results['beta_family_mean']=dict(zip(['original','wider','wider_consensus'],np.mean(beta,axis=0)))
(out/'review_checks.json').write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
