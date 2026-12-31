"""Uniform CParty MFE, paired comparisons, and valid UFold decoding on ArchiveII."""
from collections import Counter, defaultdict
from itertools import combinations_with_replacement
from math import factorial, prod
from pathlib import Path
import csv, json, pickle
import numpy as np
import networkx as nx
from rnacore import CANDS,FAMILIES,f1,consensus_pick,majority_vote
from fastcross import crossing_set_np as cross
from cross_benchmark import combine,metrics,relation_count
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
out=root/'out'
read=lambda p:json.loads((root/p).read_text())
cparty=read('data/cparty_mfe.json')
conflicts=read('analysis/decoder_postprocessed.json')
rows=pickle.loads((out/'rnas.pkl').read_bytes())
assert len(rows)==3865 and len(conflicts)==530
assert set(cparty)=={r['name'] for r in rows}


def decode(name,edges):
    if name not in conflicts:
        assert len({i for p in edges for i in p})==2*len(edges)
        return set(edges)
    rec=conflicts[name]
    assert rec['same_edges']
    graph=nx.Graph()
    for (i,j),w in sorted(zip(sorted(edges),rec['post_scores'],strict=True)):
        assert np.isfinite(w) and w>=0
        graph.add_edge(i,j,weight=round(w*1e9))
    chosen={tuple(sorted(p)) for p in nx.max_weight_matching(graph)}
    assert chosen==set(map(tuple,rec['selected']))
    assert len({i for p in chosen for i in p})==2*len(chosen)
    return chosen


def add(base,proposals,threshold):
    result=set(base)
    used={i for p in base for i in p}
    for pair in sorted(proposals,key=lambda p:(-proposals[p],p)):
        if proposals[pair]>=threshold and used.isdisjoint(pair):
            result.add(pair)
            used.update(pair)
    return result


def interval(delta):
    # Exact distribution of the mean over nine draws with replacement.
    n=len(delta)
    values=[]
    for draw in combinations_with_replacement(range(n),n):
        weight=factorial(n)//prod(factorial(k) for k in Counter(draw).values())
        values.append((float(np.mean(delta[list(draw)])),weight))
    values.sort()
    cdf=np.cumsum([v[1] for v in values])
    assert cdf[-1]==n**n
    return [values[np.searchsorted(cdf,p*cdf[-1])][0] for p in (.025,.975)]


def summarize(group):
    by=defaultdict(list)
    for fam,values in group:
        by[fam].append(values)
    totals={k:sum(v[k] for _,v in group) for k in ('called','status','partner','nested_flag','any_partner','any_status','retained')}
    totals['family_f1']=float(np.mean([np.mean([v['f1'] for v in by[f]]) for f in FAMILIES]))
    totals['pooled_f1']=float(np.mean([v['f1'] for _,v in group]))
    totals['family_scores']={f:float(np.mean([v['f1'] for v in by[f]])) for f in FAMILIES}
    totals['families']={f:{k:sum(v[k] for v in by[f]) for k in ('status','partner','nested_flag','any_partner')} for f in FAMILIES}
    return totals


def matched(base,control,target):
    # Match nested-reference flags in expectation by a predeclared random mixture.
    assert base['nested_flag']<=target<=control['nested_flag']
    weight=(target-base['nested_flag'])/(control['nested_flag']-base['nested_flag'])
    return {'weight':weight,**{k:float(base[k]+weight*(control[k]-base[k]))
          for k in ('status','partner','called','nested_flag','family_f1')}}


def plot_risk(points):
    plt.rcParams.update({'font.family':'STIXGeneral','font.size':11,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.7),layout='constrained')
    for i,(axis,key,title) in enumerate(zip(axes,['all_pair_risk','crossing_risk'],['A   All-pair risk','B   Crossing risk'])):
        x=[p['coverage'] for p in points if p[key] is not None]
        y=[p[key] for p in points if p[key] is not None]
        axis.plot(x,y,color='black',linewidth=1.1)
        axis.set(xlabel='Coverage',ylabel='1 − mean F1' if i==0 else '1 − status recall',xlim=(0,1))
        axis.set_title(title,loc='left')
        axis.spines[['top','right']].set_visible(False)
        axis.set_xticks([0,.25,.5,.75,1])
        if i==1:axis.set_ylim(0,1.04)
        axis.axvline(.5,color='0.6',linewidth=.7,ls=':')
    folder=out/'figures'
    folder.mkdir(exist_ok=True)
    fig.savefig(folder/'risk_coverage.pdf')
    fig.savefig(folder/'risk_coverage.png',dpi=240)


def main():
    scores=defaultdict(list)
    points=[]
    family_counts=Counter()
    changes=Counter()
    mechanisms=Counter()
    agreements=defaultdict(list)
    joint=Counter()
    group_data=defaultdict(list)
    for r in rows:
        name=r['name']
        f=r['family']
        truth=r['truth']
        tc=cross(truth)
        nrel=relation_count(truth)
        family_counts[f]+=len(tc)
        inputs=r['cands']
        fixed=dict(inputs,cparty_noinput=set(map(tuple,cparty[name]['pairs'])))
        if fixed['cparty_noinput']!=inputs['cparty_noinput']:changes['cparty']+=1
        decoded=decode(name,inputs['ufold'])
        for label,pool in [('mixed',inputs),('mfe',fixed),('valid_mfe',dict(fixed,ufold=decoded)),
                           ('valid_mixed',dict(inputs,ufold=decoded))]:
            methods=combine(pool,CANDS)
            methods.update(ufold=pool['ufold'],cparty=pool['cparty_noinput'])
            base=methods['consensus']
            voters=['ufold','rs_probknot','cparty_noinput']
            calls={k:cross(pool[k]) for k in voters}
            counts=Counter(p for s in calls.values() for p in s)
            methods['one_vote']=add(base,counts,1)
            methods['ufold_only']=add(base,Counter(calls['ufold']),1)
            methods['three_votes']=add(base,counts,3)
            for rule,s in methods.items():
                scores[label,rule].append((f,metrics(s,truth,tc,nrel)))
            if label!='mfe':continue
            for k,v in pool.items():
                group_data[k].append((f,f1(v,truth)))
            win,agreement=consensus_pick(pool,CANDS)
            points.append((agreement[win],f1(base,truth),len(tc),len(tc&cross(base)),len(cross(base))))
            changes['nested_choice']+=int(bool(tc) and win not in voters)
            changes['triple_proposals']+=sum(n==3 for n in counts.values())
            changes['triple_rnas']+=int(any(n==3 for n in counts.values()))
            changes['triple_new']+=sum(n==3 and p not in base for p,n in counts.items())
            two=methods['two_votes']
            gained=(cross(two)-cross(base))&tc
            partners=cross(two&truth)-cross(base&truth)
            mechanisms['added_pairs']+=len(two-base)
            mechanisms['changed_rnas']+=int(two!=base)
            mechanisms['status_new']+=len(gained-base)
            mechanisms['status_retained']+=len(gained&base)
            mechanisms['partner_new']+=len(partners-base)
            mechanisms['partner_retained']+=len(partners&base)
            mechanisms['base_retained']+=len(tc&base)
            mechanisms['base_omitted']+=len(tc-base)
            if tc:
                for i,k in enumerate(voters):
                    for other in voters[:i]:
                        s,t=calls[k],calls[other]
                        agreements[k+'_'+other].append((len(s),len(t),len(s&t),f1(s,t)))
                vote=methods['majority']
                for i,j in vote:
                    for k,l in vote:
                        if i<k<j<l:
                            joint[sum((i,j) in s and (k,l) in s for s in pool.values())]+=1
    result={label:{k:summarize(v) for (arm,k),v in scores.items() if arm==label} for label in ('mixed','mfe','valid_mfe','valid_mixed')}
    mf=result['mfe']
    a,b=mf['consensus'],mf['two_votes']
    delta=np.array([b['family_scores'][k]-a['family_scores'][k] for k in FAMILIES])
    result['paired']={'delta':float(delta.mean()),'interval':interval(delta),'declining':int(sum(delta<0)),
                      'matched_flags':{k:matched(a,mf[k],b['nested_flag']) for k in ['one_vote','ufold_only']}}
    result['mechanisms']=dict(mechanisms)
    result['changes']=dict(changes)
    result['joint']=dict(joint)
    result['agreement']={}
    for key,vals in agreements.items():
        arr=np.array(vals)
        nonempty=arr[:,0]+arr[:,1]>0
        result['agreement'][key]=dict(both_empty=int(sum(~nonempty)),both_called=int(sum((arr[:,0]>0)&(arr[:,1]>0))),
            shared=int(sum(arr[:,2]>0)),mean=float(arr[:,3].mean()),conditional=float(arr[nonempty,3].mean()),
            pooled=float(2*arr[:,2].sum()/arr[:,:2].sum()))
    result['candidate_scores']={key:float(np.mean([np.mean([v for g,v in vals if g==f]) for f in FAMILIES])) for key,vals in group_data.items()}
    assert changes['cparty']==1013 and a['status']==39 and b['status']==509 and b['partner']==361 and b['nested_flag']==70
    assert result['valid_mixed']['ufold']['status']==8422 and result['valid_mixed']['ufold']['partner']==2946
    assert sum(family_counts.values())==38377
    data=np.array(sorted(points,key=lambda p:-p[0]))
    cumul=np.cumsum(data[:,1:],axis=0)
    ends=np.r_[np.where(np.diff(data[:,0])!=0)[0],len(data)-1]
    curve=[]
    for idx in ends:
        total,ref,hits,pred=cumul[idx]
        curve.append(dict(cutoff=data[idx,0],coverage=(idx+1)/len(data),all_pair_risk=1-total/(idx+1),
                          crossing_risk=1-hits/ref if ref else None,ref=int(ref),hits=int(hits),called=int(pred)))
    result['pooled_half']=min(curve,key=lambda row:abs(row['coverage']-.5))
    with (out/'mfe_coverage.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=curve[0])
        writer.writeheader()
        writer.writerows(curve)
    plot_risk(curve)
    (out/'mfe_sensitivity.json').write_text(json.dumps(result,indent=2))
    print(result['paired'],result['changes'],result['mechanisms'],result['joint'],result['pooled_half'])

if __name__=='__main__':main()
