"""Post hoc exact crossing-component and length checks. Run after restoring the v1.2 inputs."""
from cross_benchmark import read,root,CANDS,FAMILIES,combine,db,cross
import json,collections,csv,statistics
def parts(pairs):
    # vertices are paired coordinates, edges join interleaving endpoints
    adj=collections.defaultdict(set)
    v=sorted(cross(pairs))
    for k,(i,j) in enumerate(v):
        for u,w in v[k+1:]:
            if u>=j: break
            if i<u<j<w:
                adj[i,j].add((u,w));adj[u,w].add((i,j))
    seen=set();cc=set()
    for p in adj:
        if p in seen:continue
        todo=[p];c=set()
        while todo:
            q=todo.pop()
            if q in c:continue
            c.add(q);todo.extend(adj[q]-c)
        seen.update(c);cc.add(frozenset(c))
    assert seen==set(v)
    return cc
assert parts([(1,5),(2,4),(6,9)])==set()
assert len(parts([(1,4),(2,5),(8,11),(9,12)]))==2
assert len(parts([(1,4),(2,7),(5,9)]))==1
def data():
    cp=read('cparty_mfe.json')
    ip=iter(read('ipknot_archiveii.json')['pairs'])
    for f in FAMILIES:
        alt=json.loads((root/'ufold_sensitivity'/'results'/f/'predictions.json').read_text())
        rows=read('data_raw__ArchiveII_famfold__'+f+'_test.json')
        models=read('results__analysis__extended__leakfree__outer_'+f+'__lofo_tools_'+f+'.json')
        assert models['names']==[r['name'] for r in rows] and set(alt)==set(models['names'])
        for r,p in zip(rows,models['recs'],strict=True):
            c=dict(p['structs']);c['cparty_noinput']=cp[r['name']]['pairs']
            yield 'ArchiveII',f,r,c,set(map(tuple,next(ip))),alt[r['name']]
    assert next(ip,None) is None
    ip=read('pseudobase_ipknot.json')
    for r in read('pseudobase_pool.json'):
        yield 'PseudoBase',r['part'],r,r['predictions'],db(ip[r['name']]),None
import json,functools,sys
sys.setrecursionlimit(4000)
alt=json.load(open('ufold_sensitivity/records.json'))
num=0
for path in (root/'data').glob('data_raw__ArchiveII_famfold__*_test.json'):
 for r in json.load(open(path)):
    s,p=alt[r['name']]; assert s==r['seq']
    p=set(map(tuple,p));t=set(map(tuple,r['true_pairs']))
    assert p<=t and not any(i<k<j<l for i,j in p for k,l in p)
    d=dict(t);assert len(d)==len(t)
    @functools.lru_cache(None)
    def opt(i,j):
        while i<=j and (i not in d or d[i]>j):i+=1
        if i>j:return 0
        k=d[i]
        return max(opt(i+1,j),1+opt(i+1,k-1)+opt(k+1,j))
    assert len(p)==opt(0,len(s)-1),(r['name'],len(p),opt(0,len(s)-1))
    num+=1
assert num==3865
print("Verified maximum-cardinality labels",num)

rows=[]
for dataset,f,r,c,ip,alt in data():
    t=set(map(tuple,r.get('truth',r.get('true_pairs'))))
    ct=parts(t);tc=cross(t)
    cand={k:set(map(tuple,c[k])) for k in CANDS}
    methods=combine(cand,CANDS)
    methods.update(ufold=cand['ufold'],ipknot=ip)
    if alt is not None: methods['alternative']=set(map(tuple,alt))
    for m,p in methods.items():
        cp=parts(p);pr=cross(p&t)
        rows.append(dict(dataset=dataset,family=f,name=r['name'],length=len(r['seq']),method=m,
          ref=len(ct),called=len(cp),exact=len(ct&cp),covered=sum(a<=p for a in ct),
          any_edge=sum(bool(a&pr) for a in ct),ref_pairs=len(tc),status=len(tc&cross(p)),partner=len(pr),
          complete=int(bool(tc) and tc==pr),relations=sum(i<u<j<w for i,j in tc for u,w in tc),
          f1=2*len(t&p)/(len(t)+len(p)) if t or p else 1.))
with open(root/'out/components.csv','w') as out:
    w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def report(n,rs):
    v={k:sum(x[k] for x in rs) for k in ['ref','called','exact','covered','any_edge','ref_pairs','status','partner','complete']}
    print(n,len(rs),'median length',statistics.median(x['length'] for x in rs),'median edges',statistics.median(x['relations'] for x in rs),v)
    return v
for d in ('ArchiveII','PseudoBase'):
    for m in ('consensus','majority','two_votes','ufold','ipknot','alternative'):
        s=[x for x in rows if x['dataset']==d and x['method']==m]
        if not s:continue
        v=report((d,m),s)
        if d=='ArchiveII' and m in ('ufold','alternative'):
            print('family F1',statistics.mean(statistics.mean(x['f1'] for x in s if x['family']==f) for f in FAMILIES))
        if m!='two_votes':continue
        assert (v['partner'],v['ref_pairs'])==((361,38377) if d=='ArchiveII' else (800,4293))
        z=[x for x in s if x['ref']]
        print(len(z),statistics.median(x['length'] for x in z),statistics.median(x['relations'] for x in z))
        for short in [True,False]:
            q=[x for x in z if (x['length']<=100)==short]
            if q:
                report('short' if short else 'long',q)
