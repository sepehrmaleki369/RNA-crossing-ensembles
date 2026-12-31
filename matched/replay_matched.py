"""Refit the paired selectors on CPU from the compact numeric matrices."""
import argparse
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
families=['telomerase','23s','grp1','16s','RNaseP','tmRNA','tRNA','srp','5s']
arms=['family','sequence']
labels=['ufold','vienna_mfe','vienna_mea_g0.5','cparty_noinput','softcore_rawprob','blend_const_w0.3_g1.0','rs_mfe','rs_mea','rs_probknot']

def fit(x, y, w, test):
    """Ridge with unpenalized intercept and per-candidate scaling."""
    mu=x.mean(0)
    sd=x.std(0)+1e-9
    design=np.c_[(x-mu)/sd,np.ones(len(x))]
    penalty=np.eye(design.shape[1])*3
    penalty[-1,-1]=0
    coef=np.linalg.solve(design.T @ (w[:,None]*design)+penalty,design.T @ (w*y))
    return np.c_[(test-mu)/sd,np.ones(len(test))] @ coef

def replay(partial=False):
    source=json.loads((root/'matched_mfe_results.json').read_text())
    plans=json.loads((root/'matched_splits.json').read_text())
    expected={f+'_'+a for f in families for a in arms}
    assert len(plans)==72 and set(source)<=expected
    if not partial:assert set(source)==expected
    verified={}
    consensus={}
    test_ids_seen=set()
    for f in families:
        comparable=None
        group=[p for p in plans if p['outer']==f]
        assert len(group)==8
        for i in range(4):
            pair=[p for p in group if p['index']==i]
            assert {p['arm'] for p in pair}==set(arms)
            for k in ('train','valid','fit'):assert len(pair[0][k])==len(pair[1][k])
        for a in arms:
            key=f+'_'+a
            if key not in source:continue
            with np.load(root/'matrices'/(key+'.npz'),allow_pickle=False) as h:
                x,y,w=h['training'],h['training_f1'],h['weights']
                z,t=h['test'],h['test_f1']
                ids,test_ids=h['fit_ids'],h['test_ids']
                assert list(h['candidate_order'])==labels
            assert x.shape==(len(ids),9,8) and z.shape==(len(test_ids),9,8)
            assert y.shape==x.shape[:2] and t.shape==z.shape[:2]
            assert all(np.isfinite(e).all() for e in (x,y,z,w,t))
            assert len(set(ids)|set(test_ids))==len(ids)+len(test_ids)==3865
            parts=[p for p in group if p['arm']==a]
            fit_ids=[name for p in parts for name in p['fit']]
            assert sorted(fit_ids)==sorted(ids)
            for p in parts:assert sorted(p['train']+p['valid']+p['fit'])==sorted(ids)
            if comparable is None:comparable=(ids,test_ids,z,t,w)
            else:
                for v,ref in zip((ids,test_ids,z,t,w),comparable,strict=True):
                    np.testing.assert_array_equal(v,ref)
            if a=='family':
                assert not test_ids_seen.intersection(test_ids)
                test_ids_seen.update(test_ids)
                agreement=z[:,:,4]
                selected=(agreement>=agreement.max(1,keepdims=True)-1e-12).argmax(1)
                consensus[f]=float(t[np.arange(len(t)),selected].mean())
            item={}
            for n in (5,8):
                pred=np.stack([fit(x[:,j,:n],y[:,j],w,z[:,j,:n]) for j in range(9)],axis=1)
                choice=pred.argmax(1)
                value=float(t[np.arange(len(t)),choice].mean())
                assert choice.tolist()==source[key]['choices_'+str(n)],key
                assert abs(source[key]['f1_'+str(n)]-value)<1e-10,key
                item['f1_'+str(n)]=value
            verified[key]=item
    print('Verified',len(verified),'of 18 size-matched arms')
    if len(verified)<18:return
    summary={}
    for n in (5,8):
        series={a:np.array([verified[f+'_'+a]['f1_'+str(n)] for f in families]) for a in arms}
        delta=series['family']-series['sequence']
        draws=np.random.default_rng(20261230).choice(delta,(10000,9)).mean(axis=1)
        summary[str(n)]={'delta':float(delta.mean()),'wins':int(sum(delta>0)),
                         'interval':np.percentile(draws,[2.5,97.5]).tolist(),
                         'family_mean':float(series['family'].mean()),'sequence_mean':float(series['sequence'].mean())}
    reference=json.loads((root/'matched_mfe_summary.json').read_text())
    for n,d in summary.items():
        for k,v in d.items():np.testing.assert_allclose(v,reference[n][k],atol=1e-10,rtol=0)
    assert len(test_ids_seen)==3865
    for n in ('5','8'):
        delta=np.array([verified[f+'_family']['f1_'+n]-consensus[f] for f in families])
        draws=np.random.default_rng(20261230).choice(delta,(10000,9)).mean(axis=1)
        summary[n]['versus_consensus']=dict(delta=float(delta.mean()),interval=np.percentile(draws,[2.5,97.5]).tolist())
    result=root/'verified_matched.json'
    result.write_text(json.dumps(dict(results=verified,summary=summary,consensus=consensus),indent=2))
    print(summary)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--partial',action='store_true',help='Check the available arms only, without reporting any interim aggregate.')
    replay(parser.parse_args().partial)
