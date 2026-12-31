"""Refit all selectors with named CParty MFE and deterministic consensus ties."""
from pathlib import Path
import json,gzip
import numpy as np
from review_analysis import arrays,read,FAMILIES,METHODS,score,selected,f1
from deadline_experiments import agreement,cat
root=Path(__file__).resolve().parents[2]
out=root/'out'
mfe=root/'analysis/mfe'
cp='cparty_noinput'
i=METHODS.index(cp)
CAND=list(range(9))

def transform(block,refs,structures,changes,predictions,full):
    seq,cand,observed=[v.copy() for v in block]
    assert len(refs)==len(structures)==len(seq)
    replaced=[]
    for ref,struct in zip(refs,structures,strict=True):
        name=ref['name']
        new=set(map(tuple,predictions[name]['pairs']))
        if new!=struct[i]:
            replaced.append(name)
            struct[i]=new
    if full:assert set(replaced)==set(changes)
    for j,(ref,struct) in enumerate(zip(refs,structures,strict=True)):
        if ref['name'] not in changes and full:continue
        observed[j,i]=f1(struct[i],set(map(tuple,ref['true_pairs'])))
        cand[j,i,cn.index('pairs_per_nt')]=len(struct[i])/len(ref['seq'])
        if full:
            vals=changes[ref['name']]
            assert set(vals)==set(cn)-{'agree_mean'}
            for key,val in vals.items():cand[j,i,cn.index(key)]=val
    a=agreement(structures,CAND)
    cand[:,:,cn.index('agree_mean')]=a
    seq[:,sn.index('committee')]=a.mean(1)
    return seq,cand,observed

def scores(train,test,weights,full):
    s,c,y=train
    xs,xc,xy=test
    names=sn+cn
    x=np.concatenate([np.repeat(s[:,None,:],9,axis=1),c],axis=2)
    z=np.concatenate([np.repeat(xs[:,None,:],9,axis=1),xc],axis=2)
    keep=[names.index(k) for k in ('loglen','gc','pairs_per_nt','committee','agree_mean')]
    opts={'five':keep}
    if full:opts['full']=list(range(len(names)))
    output={}
    for label,ix in opts.items():
        predictions=score(x[:,:,ix],y,weights,z[:,:,ix])
        chosen=predictions.argmax(axis=1)
        output[label]=dict(f1=float(selected(xy,chosen).mean()),choices=[METHODS[j] for j in chosen],
                           selected_cp=int(sum(chosen==i)))
        np.savez_compressed(out/('mfe_'+ds+'_'+label+'.npz'),estimates=predictions,observed=xy)
    agree=xc[:,:,cn.index('agree_mean')]
    base=selected(xy,(agree>=agree.max(1,keepdims=True)-1e-12).argmax(1))
    output['consensus']=float(base.mean())
    if full and ds in ('TS0','bpnew'):
        delta=selected(xy,np.array([METHODS.index(k) for k in output['full']['choices']]))-base
        rng=np.random.default_rng(20261231)
        means=[np.mean(rng.choice(delta,len(delta))) for _ in range(10000)]
        output['paired']=dict(delta=float(delta.mean()),interval=np.quantile(means,[.025,.975]).tolist())
    output['cparty']=float(xy[:,i].mean())
    output['oracle']=float(xy.max(axis=1).mean())
    return output

def blocks(data,prefix=''):
    return tuple(data[prefix+k] for k in ('sequence','candidate','f1'))

def bp_inputs(ds):
    data=arrays(ds)
    ref=read('pred_scored2e_'+ds+'.json')['records']
    if ds=='VL0':pred=read('lofo_tools_bp_VL0.json')
    else:pred=json.loads((root/'data'/('results__analysis__lofo_tools_bp_'+ds+'.json')).read_text())
    rows=cat([r['structs'] for r in pred['recs']])
    changes=json.loads((mfe/('features_'+ds+'.json')).read_text())
    return transform(blocks(data),ref,rows,changes,bp_mfe,True)

def main():
    global sn,cn,ds,bp_mfe
    results={}
    data=arrays('VL0')
    sn,cn=data['sequence_columns'].tolist(),data['candidate_columns'].tolist()
    bp_mfe=json.loads((mfe/'bp_mfe.json').read_text())
    train=bp_inputs('VL0')
    for ds in ('TS0','bpnew'):
        test=bp_inputs(ds)
        results[ds]=scores(train,test,np.ones(len(train[0])),True)
    a=json.loads((root/'data/cparty_mfe.json').read_text())
    refs={f:read(f+'_test.json') for f in FAMILIES}
    with gzip.open(root/'analysis/selectors/benchmarks/archiveii_pairs.json.gz') as stream:
        test_rows={r['name']:r['predictions'] for r in json.load(stream)}
    for ds in FAMILIES:
        data=arrays('ArchiveII_'+ds)
        sn,cn=data['sequence_columns'].tolist(),data['candidate_columns'].tolist()
        order=list(data['training_families'])
        train_refs=[r for f in order for r in refs[f]]
        with gzip.open(root/'analysis/selectors/data'/('inner_'+ds+'.json.gz')) as stream:
            inner=json.load(stream)
        training=cat([inner[r['name']] for r in train_refs])
        testing=cat([test_rows[r['name']] for r in refs[ds]])
        full=all((mfe/f'features_{ds}_{f}.json').is_file() for f in FAMILIES)
        assert full, 'Missing MFE feature block'
        changes={}
        if full:
            for f in FAMILIES:
                changes.update(json.loads((mfe/f'features_{ds}_{f}.json').read_text()))
        train=transform(blocks(data,'out_of_fold_'),train_refs,training,{k:changes[k] for k in inner if k in changes},a,full)
        test=transform(blocks(data),refs[ds],testing,{r['name']:changes[r['name']] for r in refs[ds] if r['name'] in changes},a,full)
        weights=np.repeat(1/data['training_counts'],data['training_counts'])
        results[ds]=scores(train,test,weights/weights.mean(),full)
        print(ds,full,flush=True)
    summary={k:float(np.mean([results[f][k] for f in FAMILIES])) for k in ('cparty','consensus','oracle')}
    for label in ('five','full'):
        if all(label in results[f] for f in FAMILIES):
            summary[label]=float(np.mean([results[f][label]['f1'] for f in FAMILIES]))
    if 'full' in summary:
        delta=np.array([results[f]['full']['f1']-results[f]['consensus'] for f in FAMILIES])
        rng=np.random.default_rng(20261231)
        summary['full_delta']=float(delta.mean())
        summary['full_interval']=np.quantile(delta[rng.integers(0,9,(10000,9))].mean(axis=1),[.025,.975]).tolist()
    (out/'mfe_refit.json').write_text(json.dumps(dict(results=results,summary=summary),indent=2))
    print(summary)

if __name__=='__main__':main()
