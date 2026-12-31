"""Pool and fitting-family sensitivity for the frozen test predictions."""
from collections import Counter
import gzip, json, csv
import numpy as np
MFE = False
from review_analysis import arrays, read, DATA, BENCH, FAMILIES, METHODS, selected, f1
from deadline_experiments import OUT, cat, fit_pool

def vote(structures, reference):
    counts = Counter(pair for s in structures for pair in s)
    winners = {p for p,count in counts.items() if 2*count>len(structures)}
    partners = Counter(i for p in winners for i in p)
    valid = {p for p in winners if all(partners[i]==1 for i in p)}
    return f1(valid,reference)

def assess(dataset, data, train, w, training, test, refs):
    y = data['f1']
    truth = [set(map(tuple,r['true_pairs'])) for r in refs]
    assert len(test)==len(y)==len(truth)
    np.testing.assert_allclose(y,[[f1(s,r) for s in row] for row,r in zip(test,truth,strict=True)],atol=1e-9)
    results = {}
    for label,pool in [('full',list(range(9))),('balanced',[0,1,3,6,7,8]),('three',[0,1,8])]:
        agreement, estimates = fit_pool(data,train,w,training,test,pool)
        if label=='full':
            agreement = data['candidate'][:,:,list(data['candidate_columns']).index('agree_mean')]
        votes = np.array([vote([row[j] for j in pool],r) for row,r in zip(test,truth,strict=True)])
        consensus = selected(y,np.array(pool)[(agreement>=agreement.max(1,keepdims=True)-1e-12).argmax(1) if MFE else agreement.argmax(1)])
        ridge = selected(y,np.array(pool)[estimates.argmax(1)])
        results[label] = dict(vote=votes.mean(),consensus=consensus.mean(),ridge=ridge.mean())
        if label=='full':
            baseline = consensus
            full_choice = estimates.argmax(1)
            results['full']['vote_minus_consensus'] = (votes-consensus).mean()
            results['full']['vote_minus_ridge'] = (votes-ridge).mean()
            results['full']['voting_wins'] = int((votes>consensus+1e-12).sum())
            results['full']['voting_losses'] = int((votes<consensus-1e-12).sum())
    unique = [list(dict.fromkeys(map(frozenset,row))) for row in test]
    results['dedup_vote'] = float(np.mean([vote(row,r) for row,r in zip(unique,truth,strict=True)]))
    results['duplicate_n'] = sum(len(row)<9 for row in unique)
    results['n'] = len(y)
    if dataset in FAMILIES:
        labels = np.repeat(data['training_families'],data['training_counts'])
        results['omit'] = {}
        for family in data['training_families']:
            mask = labels != family
            sub = [t[mask] for t in train]
            weights = w[mask]/w[mask].mean()
            _,pred = fit_pool(data,sub,weights,[s for s,keep in zip(training,mask,strict=True) if keep],test,list(range(9)))
            choice = pred.argmax(1)
            results['omit'][family] = dict(ridge=selected(y,choice).mean(),changed=int((choice!=full_choice).sum()))
    return results

def main():
    out = {}
    for ds in ['TS0','bpnew']:
        vl = arrays('VL0')
        train = [vl[k] for k in ('sequence','candidate','f1')]
        training = cat([r['structs'] for r in read('lofo_tools_bp_VL0.json')['recs']])
        test = cat([r['structs'] for r in json.loads((DATA.parents[2]/'data'/('results__analysis__lofo_tools_bp_'+ds+'.json')).read_text())['recs']])
        refs = [r for r in read('pred_scored2e_'+ds+'.json')['records'] if set(r['seq'])<=set('ACGU')]
        out[ds] = assess(ds,arrays(ds),train,np.ones(len(training)),training,test,refs)
    saved = {r['name']:r for r in json.load(gzip.open(BENCH/'archiveii_pairs.json.gz'))}
    for family in FAMILIES:
        data = arrays('ArchiveII_'+family)
        train = [data['out_of_fold_'+k] for k in ('sequence','candidate','f1')]
        weights = np.repeat(1/data['training_counts'],data['training_counts'])
        inner = json.load(gzip.open(DATA/f'inner_{family}.json.gz'))
        names = [r['name'] for f in data['training_families'] for r in read(f+'_test.json')]
        training = cat([inner[k] for k in names])
        refs = read(family+'_test.json')
        test = cat([saved[r['name']]['predictions'] for r in refs])
        out[family] = assess(family,data,train,weights/weights.mean(),training,test,refs)
        print(family,flush=True)
    summarize(out)

def summarize(out):
    baseline = list(csv.DictReader((OUT.parent/'diagnostics'/'scores.csv').open()))
    for ds,record in out.items():
        for rule,metric in [('pair_majority','vote'),('consensus','consensus'),('ridge','ridge')]:
            orig = next(r for r in baseline if r['rule']==rule and r['dataset']==ds)
            assert abs(record['full'][metric]-float(orig['f1']))<1e-10,(ds,rule,record['full'][metric],orig['f1'])
    means = {p:{key:np.mean([out[f][p][key] for f in FAMILIES]) for key in ['vote','consensus','ridge']} for p in ['full','three','balanced']}
    means['dedup_vote'] = np.mean([out[f]['dedup_vote'] for f in FAMILIES])
    means['duplicate_n'] = sum(out[f]['duplicate_n'] for f in FAMILIES)
    means['omit_best'] = np.mean([max(v['ridge'] for v in out[f]['omit'].values()) for f in FAMILIES])
    means['omit_worst'] = np.mean([min(v['ridge'] for v in out[f]['omit'].values()) for f in FAMILIES])
    means['omit_wins'] = sum(v['ridge']>out[f]['full']['consensus'] for f in FAMILIES for v in out[f]['omit'].values())
    means['omit_n'] = sum(len(out[f]['omit']) for f in FAMILIES)
    means['vote_wins'] = sum(out[f]['full']['vote']>out[f]['full']['consensus'] for f in FAMILIES)
    print(means)
    (OUT/'robustness.json').write_text(json.dumps(dict(details=out,means=means),indent=2,default=int))
if __name__=='__main__':
    main()


