"""ISMB comparison audit on frozen RNA structures, without tuning thresholds."""
from pathlib import Path
import json,csv,collections,itertools
import numpy as np
from rnacore import CANDS,FAMILIES,consensus_pick,majority_vote,f1
from fastcross import crossing_set_np as cross
root=Path(__file__).resolve().parents[1]
data=root/'data'
def read(name):
    return json.loads((data/name).read_text())

def db(text):
    stacks={k:[] for k in '(['}
    pairs=set()
    for i,ch in enumerate(text):
        if ch in stacks:stacks[ch].append(i)
        elif ch in ')]':pairs.add((stacks['(['[')]'.index(ch)]].pop(),i))
        else:assert ch=='.'
    assert not any(stacks.values())
    return pairs

def load():
    base=[]
    for f in FAMILIES:
        refs=read('data_raw__ArchiveII_famfold__'+f+'_test.json')
        models=read('results__analysis__extended__leakfree__outer_'+f+'__lofo_tools_'+f+'.json')
        assert models['names']==[x['name'] for x in refs]
        for r,p in zip(refs,models['recs'],strict=True):
            base.append((f,r,p['structs']))
    ip=read('ipknot_archiveii.json')['pairs']
    assert len(ip)==len(base)==3865
    for (f,r,p),s in zip(base,ip,strict=True):
        yield 'ArchiveII',f,r,p,set(map(tuple,s))
    ts=json.loads((root/'analysis/selectors/data/pred_scored2e_TS0.json').read_text())['records']
    pred=read('results__analysis__lofo_tools_bp_TS0.json')['recs']
    for r,p in zip(ts,pred,strict=True):
        assert abs(len(r['seq'])-np.exp(p['seq']['loglen']))<1e-7
        r['truth']=r['true_pairs']
        t=set(map(tuple,r['truth']))
        assert all(abs(f1(t,set(map(tuple,p['structs'][k])))-p['cands'][k]['f1'])<1e-9 for k in CANDS)
        yield 'TS0','TS0',r,p['structs'],None
    for name in ['pseudobase','pdb']:
        ip=read(name+'_ipknot.json')
        for r in read(name+'_pool.json'):
            assert len(r['seq'])==len(ip[r['name']])
            yield name,r['part'],r,r['predictions'],db(ip[r['name']])

def relation_count(st):
    if len(st)<2:return 0
    a=np.array(sorted(st))
    i,j=a[:,0,None],a[:,1,None]
    return int(np.count_nonzero((i<a[:,0])&(a[:,0]<j)&(j<a[:,1])))

def combine(c,keys):
    best=consensus_pick(c,keys)[0]
    base=c[best]
    votes=collections.Counter(p for k in keys if k in ['ufold','cparty_noinput','rs_probknot','ipknot'] for p in cross(c[k]))
    used={i for p in base for i in p}
    two=set(base)
    for p in sorted(votes,key=lambda p:(-votes[p],p)):
        if votes[p]>=2 and used.isdisjoint(p):
            used.update(p)
            two.add(p)
    return {'consensus':base,'majority':majority_vote(c,keys),'two_votes':two}

def metrics(s,t,tc,rel):
    sc=cross(s)
    match=tc&sc
    correct=cross(s&t)
    return dict(f1=f1(s,t),called=len(sc),status=len(match),partner=len(correct),relation=relation_count(s&t),
        pred_relation=relation_count(s),nested_flag=int(not tc and bool(sc)),any_status=int(bool(match)),
        any_partner=int(bool(correct)),complete=int(bool(tc) and tc==correct),
        any_call=int(bool(sc)),valid=int(len({i for p in s for i in p})==2*len(s)),
        retained=len(tc&s),cross_f1=2*len(match)/(len(tc)+len(sc)) if tc or sc else 1.,
        partner_f1=2*len(correct)/(len(tc)+len(sc)) if tc or sc else 1.)

def aggregate(rows,m):
    v=[r['methods'][m] for r in rows]
    pos=[r['methods'][m] for r in rows if r['n_cross']]
    n=sum(r['n_cross'] for r in rows)
    total=sum(r['relations'] for r in rows)
    out={'n':len(rows),'positive':len(pos),'reference_pairs':n,'reference_relations':total}
    for key in ['called','status','partner','relation','pred_relation','nested_flag','any_status','any_partner','complete','any_call','retained']:
        out[key]=sum(x[key] for x in v)
    out['f1']=float(np.mean([x['f1'] for x in v]))
    out['positive_f1']=float(np.mean([x['f1'] for x in pos])) if pos else None
    out['macro_cross_f1']=float(np.mean([x['cross_f1'] for x in pos])) if pos else None
    out['macro_partner_f1']=float(np.mean([x['partner_f1'] for x in pos])) if pos else None
    out['status_precision']=out['status']/out['called'] if out['called'] else None
    out['partner_precision']=out['partner']/out['called'] if out['called'] else None
    out['status_recall']=out['status']/n if n else None
    out['partner_recall']=out['partner']/n if n else None
    out['relation_recall']=out['relation']/total if total else None
    out['relation_precision']=out['relation']/out['pred_relation'] if out['pred_relation'] else None
    return out

def main():
    sets=collections.defaultdict(list)
    cp={'ArchiveII':read('cparty_mfe.json'),'TS0':json.loads((root/'analysis/mfe/bp_mfe.json').read_text())}
    spans=collections.defaultdict(lambda:collections.Counter())
    for dataset,f,r,p,ip in load():
        truth=set(map(tuple,r.get('truth',r.get('true_pairs'))))
        tc=cross(truth)
        nrel=relation_count(truth)
        c={k:set(map(tuple,p[k])) for k in CANDS}
        if dataset in cp:
            c['cparty_noinput']=set(map(tuple,cp[dataset][r['name']]['pairs']))
        methods=combine(c,CANDS)
        methods.update(ufold=c['ufold'],probknot=c['rs_probknot'],cparty=c['cparty_noinput'])
        if ip is not None:
            assert all(0<=a<b<len(r['seq']) for a,b in ip)
            c['ipknot']=ip
            methods['ipknot']=ip
            methods.update({k+'_plus_ipknot':v for k,v in combine(c,CANDS+['ipknot']).items()})
        row=dict(name=r['name'],family=f,dataset=dataset,length=len(r['seq']),n_cross=len(tc),relations=nrel,
                 unique_partner_ref=len({i for p in truth for i in p})==2*len(truth),
                 methods={k:metrics(s,truth,tc,nrel) for k,s in methods.items()})
        sets[dataset].append(row)
        if dataset=='ArchiveII':
            for method in ['consensus','two_votes','ufold','ipknot']:
                s=methods[method]
                for edge in tc:
                    i,j=edge
                    band='1–49' if j-i<50 else '50–99' if j-i<100 else '100–199' if j-i<200 else '200+'
                    z=spans[method,band]
                    z['reference']+=1
                for key,edges in [('status',tc&cross(s)),('partner',cross(s&truth))]:
                    for i,j in edges:
                        band='1–49' if j-i<50 else '50–99' if j-i<100 else '100–199' if j-i<200 else '200+'
                        spans[method,band][key]+=1
    assert [len(sets[k]) for k in ['ArchiveII','TS0','pseudobase','pdb']]==[3865,1288,329,101]
    groups=dict(sets)
    a=sets['ArchiveII']
    groups['ArchiveII_without_tmRNA_RNaseP']=[r for r in a if r['family'] not in ['tmRNA','RNaseP']]
    groups['pdb_unique_partners']=[r for r in sets['pdb'] if r['unique_partner_ref']]
    for f in FAMILIES:groups[f]=[r for r in a if r['family']==f]
    summaries={g:{k:aggregate(rows,k) for k in rows[0]['methods']} for g,rows in groups.items()}
    assert summaries['ArchiveII']['two_votes']['partner']==361
    assert summaries['ArchiveII']['consensus']['status']==39
    assert summaries['ArchiveII']['ipknot']['status']==4389
    assert summaries['TS0']['two_votes']['status']==121
    assert summaries['TS0']['consensus']['reference_pairs']==2973
    assert summaries['pseudobase']['ufold']['status']==720
    assert summaries['pdb_unique_partners']['consensus']['n']==48
    paired={}
    for g in ['ArchiveII','TS0','pseudobase','pdb','pdb_unique_partners','ArchiveII_without_tmRNA_RNaseP']:
        pos=[r for r in groups[g] if r['n_cross']]
        paired[g]={}
        for k in ['status','partner','relation','f1']:
            delta=np.array([r['methods']['two_votes'][k]-r['methods']['consensus'][k] for r in pos])
            paired[g][k]=dict(improved=int(sum(delta>1e-12)),tied=int(sum(abs(delta)<=1e-12)),worse=int(sum(delta< -1e-12)))
    families=[f for f in FAMILIES if summaries[f]['consensus']['positive']]
    contrasts={}
    for key in ['status_recall','partner_recall','relation_recall','macro_partner_f1']:
        delta=np.array([summaries[f]['two_votes'][key]-summaries[f]['consensus'][key] for f in families])
        perm=np.array(list(itertools.product([-1,1],repeat=len(delta))))@delta/len(delta)
        contrasts[key]=dict(families=families,mean=float(delta.mean()),effects=delta.tolist(),
            two_sided_sign_flip_p=float(np.mean(np.abs(perm)>=abs(delta.mean())-1e-12)),
            leave_one_out=[float(np.delete(delta,i).mean()) for i in range(len(delta))])
    result=dict(metrics=summaries,paired=paired,family_contrasts=contrasts,
        spans=[dict(method=m,span=b,**q) for (m,b),q in spans.items()])
    (root/'out/cross_benchmark.json').write_text(json.dumps(result,indent=2))
    with (root/'out/cross_benchmark_per_rna.csv').open('w') as file:
        writer=csv.writer(file)
        writer.writerow(['dataset','family','name','length','reference_crossings','reference_relations','method',*next(iter(a[0]['methods'].values())).keys()])
        for rows in sets.values():
            for r in rows:
                for k,v in r['methods'].items():
                    writer.writerow([r['dataset'],r['family'],r['name'],r['length'],r['n_cross'],r['relations'],k,*v.values()])
    assert summaries['ArchiveII']['consensus']['partner']==24
    assert summaries['ArchiveII']['two_votes']['partner']==361
    assert summaries['ArchiveII']['ipknot']['partner']==1872
    assert paired['ArchiveII']['partner']['improved']==31
    assert paired['TS0']['partner']['improved']==7
    assert paired['pseudobase']['partner']['improved']==76
    assert paired['pdb_unique_partners']['partner']['improved']==1
    assert summaries['pseudobase']['two_votes']['partner']==800
    assert summaries['TS0']['two_votes']['partner']==84
    assert summaries['pdb_unique_partners']['two_votes']['partner']==15
    for g in list(groups)[:6]:
        print(g,[(m,s['status'],s['partner'],s['any_partner'],s['relation'],s['reference_relations']) for m,s in summaries[g].items() if m in ['consensus','two_votes','ufold','ipknot','two_votes_plus_ipknot']])
    print('paired ArchiveII',paired['ArchiveII'])
    print('families',contrasts['partner_recall'])
if __name__=='__main__':main()
