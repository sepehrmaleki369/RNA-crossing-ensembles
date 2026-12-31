"""Post-review diagnostics for the frozen nine-candidate predictions.
Run with the bundled feature matrices and reference records.
The ArchiveII fitting features here are sequence-disjoint, not family-disjoint.
"""
from pathlib import Path
import csv, json, gzip
from collections import Counter
import numpy as np
MFE = False
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
import os
BENCH = Path(os.environ.get("RNA_BENCHMARKS", HERE / "benchmarks"))
OUT = HERE / "diagnostics"
OUT.mkdir(exist_ok=True)
FAMILIES = ['telomerase', '23s', 'grp1', '16s', 'RNaseP', 'tmRNA', 'tRNA', 'srp', '5s']
METHODS = np.load(BENCH / 'TS0.npz')['methods'].tolist()
RNG = np.random.default_rng(20261227)
tables = {}


def add(table, **row):
    tables.setdefault(table, []).append(row)


def read(name):
    return json.loads((DATA / name).read_text())


def arrays(name):
    with np.load(BENCH / (name+'.npz')) as data:
        return dict(data)


def f1(a,b):
    return 2*len(a & b)/(len(a)+len(b)) if a or b else 1.


def crossing(pairs):
    result = set()
    for i,j in pairs:
        for k,l in pairs:
            if i < k < j < l:
                result.update([(i,j),(k,l)])
    return result


def helices(pairs):
    for i,j in pairs:
        if (i-1,j+1) not in pairs:
            helix = set()
            while (i,j) in pairs:
                helix.add((i,j))
                i,j = i+1,j-1
            yield helix


def slippage(pred,ref):
    def count(a,b):
        return sum(any((i+x,j+y) in b for x,y in [(0,0),(1,0),(-1,0),(0,1),(0,-1)]) for i,j in a)
    if not pred or not ref:
        return float(pred==ref)
    p,r = count(pred,ref)/len(pred),count(ref,pred)/len(ref)
    return 2*p*r/(p+r) if p+r else 0.


def ridge(x,y,w,z,penalty=3):
    mean,sd = x.mean(0), x.std(0)+1e-9
    train = np.c_[(x-mean)/sd,np.ones(len(x))]
    reg = np.eye(train.shape[1])*penalty
    reg[-1,-1] = 0
    coef = np.linalg.solve(train.T @ (w[:,None]*train)+reg,train.T @ (w*y))
    return np.c_[(z-mean)/sd,np.ones(len(z))] @ coef,coef[:-1]


def score(x,y,w,z,penalty=3):
    return np.stack([ridge(x[:,j],y[:,j],w,z[:,j],penalty)[0] for j in range(9)],1)


def selected(values,choices):
    return values[np.arange(len(choices)),choices]


def tune(x,y,w,groups):
    scores = {}
    for penalty in [0.1,1.,3.,10.,30.,100.,300.]:
        cv = np.zeros(len(y))
        for fit,val in GroupKFold(n_splits=4).split(x,groups=groups):
            weight = w[fit]/w[fit].mean()
            guess = score(x[fit],y[fit],weight,x[val],penalty)
            cv[val] = selected(y[val],guess.argmax(1))
        scores[penalty] = np.average(cv,weights=w)
    return max(scores,key=scores.get)


def evaluate(ds, rows, data, train, weights, groups):
    y = data['f1']
    n = len(y)
    sn,cn = data['sequence_columns'].tolist(),data['candidate_columns'].tolist()
    s,c = data['sequence'],data['candidate']
    ts,tc,ty = train
    names = sn+cn
    x = np.concatenate([np.repeat(ts[:,None,:],9,1),tc],2)
    z = np.concatenate([np.repeat(s[:,None,:],9,1),c],2)
    agreement = c[:,:,cn.index('agree_mean')]
    base = (agreement>=agreement.max(1,keepdims=True)-1e-12).argmax(1) if MFE else agreement.argmax(1)
    pred = score(x,ty,weights,z)
    np.savez_compressed(OUT/(ds+"_estimates.npz"), estimates=pred, observed=y, agreement=agreement)
    full = pred.argmax(1)
    oracle = y.argmax(1)
    assert len(rows)==n
    sets = [r[1] for r in rows]
    references = [r[0] for r in rows]
    actual = np.array([[f1(p,r) for p in ps] for r,ps in rows])
    np.testing.assert_allclose(actual,y,atol=1e-9,rtol=0)
    alternate = np.array([[slippage(p,r) for p in ps] for r,ps in rows])
    crossed = [crossing(r) for r in references]
    true_n = np.array(list(map(len,crossed)))
    crossings = [[crossing(p) for p in ps] for ps in sets]
    found = np.array([[len(k & r) for k in ks] for ks,r in zip(crossings,crossed)])
    n_pred = np.array([[len(k) for k in ks] for ks in crossings])
    print(ds,'records',n,'crossing references',sum(true_n>0),'pairs',sum(true_n),flush=True)
    valid = np.array([[len({i for p in st for i in p})==2*len(st) for st in ps] for ps in sets])
    assert valid[:,1:].all()
    valid_agreement = np.array([[np.mean([f1(ps[j],ps[k]) for k in range(9) if k!=j and valid[i,k]]) if valid[i,j] else -1
                                  for j in range(9)] for i,ps in enumerate(sets)])
    rules = {'valid_consensus':valid_agreement.argmax(1),'valid_ridge':np.where(valid,pred,-np.inf).argmax(1),
             'valid_oracle':np.where(valid,y,-np.inf).argmax(1),'consensus':base,'ridge':full,'oracle':oracle,'crossing_oracle':found.argmax(1)}
    for name, indices in [('balanced',[0,1,8]),('reduced',[0,1,3,8]),('no_cparty',[0,1,2,4,5,6,7,8])]:
        sub = np.array([[np.mean([f1(ps[j],ps[k]) for k in indices if j!=k]) for j in indices] for ps in sets])
        rules[name]=np.array(indices)[sub.argmax(1)]
    for name, indices in [('basic',['loglen','gc','pairs_per_nt']),('disagreement',['loglen','gc','pairs_per_nt','committee','agree_mean'])]:
        keep = [names.index(k) for k in indices]
        rules[name] = score(x[:,:,keep],ty,weights,z[:,:,keep]).argmax(1)
    if groups is not None:
        best = tune(x,ty,weights,groups)
        add('tuning',dataset=ds,penalty=best)
        rules['tuned_ridge'] = score(x,ty,weights,z,best).argmax(1)
    distance = sn.index('fam_max' if 'fam_max' in sn else 'sw_max')
    conf = names.index('ef1_raw')
    def interactions(a):
        return np.dstack([a,a[:,:,distance]*a[:,:,conf],a[:,:,distance]*a[:,:,names.index('agree_mean')]])
    rules['interaction'] = score(interactions(x),ty,weights,interactions(z)).argmax(1)
    nonlinear = []
    for j in range(9):
        model = HistGradientBoostingRegressor(max_iter=100,max_depth=3,learning_rate=.06,
                                               l2_regularization=1,early_stopping=False,random_state=0)
        nonlinear.append(model.fit(x[:,j],ty[:,j],sample_weight=weights).predict(z[:,j]))
        _,coefficients = ridge(x[:,j],ty[:,j],weights,z[:,j])
        for feature,value in zip(names,coefficients):
            add('coefficients',dataset=ds,method=METHODS[j],feature=feature,coefficient=value)
    rules['boosting'] = np.stack(nonlinear,1).argmax(1)
    # Pairwise ranker with a shared linear score and method-specific intercepts.
    train_x = np.dstack([x,np.broadcast_to(np.eye(9),(len(x),9,9))])
    test_x = np.dstack([z,np.broadcast_to(np.eye(9),(n,9,9))])
    scaler = StandardScaler().fit(train_x.reshape(-1,train_x.shape[-1]))
    train_x = scaler.transform(train_x.reshape(-1,train_x.shape[-1])).reshape(train_x.shape)
    test_x = scaler.transform(test_x.reshape(-1,test_x.shape[-1])).reshape(test_x.shape)
    i,j = np.triu_indices(9,1)
    diff = ty[:,i]-ty[:,j]
    mask = abs(diff)>1e-12
    pairwise = LogisticRegression(C=1.,fit_intercept=False,max_iter=500)
    pairwise.fit((train_x[:,i]-train_x[:,j])[mask],(diff[mask]>0).astype(int),
                 sample_weight=np.broadcast_to(weights[:,None],diff.shape)[mask])
    rules['ranker'] = (test_x @ pairwise.coef_[0]).argmax(1)
    # Remove a complete feature group at a time.
    for label,keys in [('raw',['raw']),('svd',['svd']),('dropout',['mc']),('ensemble',['ens_div_ens','_ens','div_ens']),
                       ('thermodynamics',['vienna','_rs','mfe_freq','logprob']),('distance',['fam_','sw_','len_z'])]:
        keep=[i for i,k in enumerate(names) if not any(t in k for t in keys)]
        assert len(keep)<len(names)
        rules['minus_'+label]=score(x[:,:,keep],ty,weights,z[:,:,keep]).argmax(1)
        if ds=='TS0':
            add('features',group=label,count=len(names)-len(keep),features=' '.join(k for i,k in enumerate(names) if i not in keep))
    for j,name in enumerate(METHODS):
        rules[name] = np.full(n,j)
    for rule,choice in rules.items():
        values = selected(y,choice)
        delta = values - selected(y,base)
        ci = np.quantile(delta[RNG.integers(n,size=(2000,n))].mean(1),[.025,.975])
        add('scores',dataset=ds,rule=rule,n=n,f1=values.mean(),shift1=selected(alternate,choice).mean(),
            invalid=int((~selected(valid,choice)).sum()),delta=delta.mean(),lower=ci[0],upper=ci[1],precision=np.mean([len(ps[j]&r)/len(ps[j]) if ps[j] else float(not r) for (r,ps),j in zip(rows,choice)]),
            recall=np.mean([len(ps[j]&r)/len(r) if r else float(not ps[j]) for (r,ps),j in zip(rows,choice)]))
        if rule in ['ridge','consensus','oracle']:
            for j,name in enumerate(METHODS):
                add('choices',dataset=ds,rule=rule,method=name,count=int((choice==j).sum()))
        if rule.startswith('valid_') or rule in METHODS or rule in ['ridge','consensus','oracle','crossing_oracle','balanced']:
            hits = selected(found,choice)
            predicted = selected(n_pred,choice)
            helices_total = complete = half = 0
            for k,(ref,idx) in enumerate(zip(crossed,choice)):
                for helix in helices(ref):
                    helices_total+=1
                    fraction = len(helix & crossings[k][idx])/len(helix)
                    complete+=fraction==1
                    half+=fraction>=.5
            add('crossing',dataset=ds,rule=rule,truth=true_n.sum(),predicted=predicted.sum(),matched=hits.sum(),
                precision=hits.sum()/predicted.sum() if predicted.sum() else None,recall=hits.sum()/true_n.sum() if true_n.sum() else None,
                rnas_detected=sum(hits>0),false_crossing_rnas=sum((true_n==0)&(predicted>0)),helices=helices_total,complete=complete,half=half)
    majority = [set(p for p,cnt in Counter(pair for st in ps for pair in st).items() if cnt>=5) for ps in sets]
    conflict_count=0
    for index,st in enumerate(majority):
        incidence=Counter(i for p in st for i in p)
        if max(incidence.values(),default=0)>1:
            conflict_count+=1
            majority[index]={p for p in st if all(incidence[i]==1 for i in p)}
    assert all(len({i for p in st for i in p})==2*len(st) for st in majority)
    vals = np.array([f1(p,r) for p,r in zip(majority,references)])
    delta=vals-selected(y,base)
    ci=np.quantile(delta[RNG.integers(n,size=(2000,n))].mean(1),[.025,.975])
    add('scores',dataset=ds,rule='pair_majority',n=n,f1=vals.mean(),shift1=np.mean([slippage(p,r) for p,r in zip(majority,references)]),invalid=0,delta=delta.mean(),lower=ci[0],upper=ci[1],precision=None,recall=None)
    add('ties',dataset=ds,n=n,majority_conflicts=conflict_count,consensus_ties=int(((agreement==agreement.max(1,keepdims=True)).sum(1)>1).sum()),oracle_ties=int(((y==y.max(1,keepdims=True)).sum(1)>1).sum()))
    for rule,choice in [('consensus',base),('ridge',full)]:
        signals = {'agreement':selected(agreement,choice),'estimated_f1':selected(pred,choice)}
        signals.update({key:-s[:,sn.index(key)] for key in ['div_ens','div_svd','div_mc','ens_div_ens','ens_div_svd_s','ens_div_mc_s','ens_div_vienna','ens_div_rs']})
        values=selected(y,choice)
        for signal,confidence in signals.items():
            order = np.argsort(-confidence,kind='stable')
            v = values[order].copy()
            start = np.r_[0,np.flatnonzero(np.diff(confidence[order]))+1,n]
            for left,right in zip(start,start[1:]):
                if right-left>1:v[left:right]=v[left:right].mean()
            risks = 1-np.cumsum(v)/np.arange(1,n+1)
            add('ranking',dataset=ds,rule=rule,signal=signal,aurc=risks.mean(),spearman=spearmanr(values,confidence).statistic,
                f1_half=1-risks[max(0,n//2-1)],full=values.mean())
            for pct in range(10,101):
                k=max(1,int(n*pct/100))
                add('coverage',dataset=ds,rule=rule,signal=signal,coverage=pct,risk=risks[k-1])
    nested = true_n==0
    add('diagnostic',dataset=ds,n=n,nested=nested.sum(),nested_gap_sum=(selected(y,base)-selected(y,full))[nested].sum(),
        ufold_invalid=sum(~valid[:,0]),ufold_choices=sum(full==0),ufold_overestimate=(pred[:,0]-y[:,0]).mean(),ufold_mean=y[:,0].mean(),
        ufold_estimated=pred[:,0].mean(),ufold_chosen_error=(pred[:,0]-y[:,0])[full==0].mean() if sum(full==0) else None,
        ufold_chosen_agreement=agreement[full==0,0].mean() if sum(full==0) else None)
    for i in range(n):
        add('paired',dataset=ds,index=i,consensus=METHODS[base[i]],ridge=METHODS[full[i]],oracle=METHODS[oracle[i]],
            consensus_f1=y[i,base[i]],ridge_f1=y[i,full[i]],ufold_f1=y[i,0],ufold_estimate=pred[i,0],
            ufold_agreement=agreement[i,0],ufold_estimated_margin=pred[i,0]-np.max(pred[i,1:]),crossing_truth=true_n[i],ufold_valid=valid[i,0])
    return rules


def main():
    OUT.mkdir(exist_ok=True)
    vl=arrays('VL0')
    train=[vl[k] for k in ('sequence','candidate','f1')]
    for ds in ['TS0','bpnew']:
        refs=[r for r in read('pred_scored2e_'+ds+'.json')['records'] if set(r['seq'])<=set('ACGU')]
        predictions=json.loads((HERE.parents[1]/'data'/('results__analysis__lofo_tools_bp_'+ds+'.json')).read_text())['recs']
        rows=[(set(map(tuple,r['true_pairs'])),[set(map(tuple,p['structs'][k])) for k in METHODS]) for r,p in zip(refs,predictions,strict=True)]
        evaluate(ds,rows,arrays(ds),train,np.ones(len(train[0])),None)
    pair_data = json.load(gzip.open(BENCH/'archiveii_pairs.json.gz'))
    by_name = {r['name']:r for r in pair_data}
    for fam in FAMILIES:
        data=arrays('ArchiveII_'+fam)
        train=[data['out_of_fold_'+k] for k in ('sequence','candidate','f1')]
        groups=np.repeat(data['training_families'],data['training_counts'])
        weights=np.repeat(1/data['training_counts'],data['training_counts'])
        refs=read(fam+'_test.json')
        rows=[]
        for r in refs:
            p=by_name[r['name']]
            assert p['truth']==r['true_pairs']
            rows.append((set(map(tuple,p['truth'])),[set(map(tuple,p['predictions'][k])) for k in METHODS]))
        evaluate(fam,rows,data,train,weights/weights.mean(),groups)
    for name,rows in tables.items():
        with (OUT/(name+'.csv')).open('w',newline='') as output:
            writer=csv.DictWriter(output,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__=='__main__':
    main()

