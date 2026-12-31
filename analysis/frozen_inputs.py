"""Rebuild the frozen Rfam test references locally from the provider release."""
from pathlib import Path
import gzip, hashlib, json, re
from collections import defaultdict

SEED_SHA256 = '41f014f4ab5628620935f089b1bb77987ebc162fda7c72bff368a32c9cccabac'
CANONICAL = {'AU','UA','GC','CG','GU','UG'}


def project(aligned, annotation):
    assert len(aligned)==len(annotation)
    delimiters='([{<ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    stacks={c:[] for c in delimiters}
    closes=dict(zip(')]}>'+'abcdefghijklmnopqrstuvwxyz',stacks))
    edges=[]
    for j,symbol in enumerate(annotation):
        if symbol in stacks:
            stacks[symbol].append(j)
        elif symbol in closes:
            edges.append((stacks[closes[symbol]].pop(),j))
        elif symbol not in '._-,:~':
            raise ValueError(symbol)
    assert not any(stacks.values())
    indices={i:j for j,i in enumerate(k for k,v in enumerate(aligned) if v in 'ACGUT')}
    seq=aligned.replace('-','').replace('.','').replace('T','U')
    assert len(seq)==len(indices)
    pairs=[(indices[i],indices[j]) for i,j in edges if i in indices and j in indices
           and seq[indices[i]]+seq[indices[j]] in CANONICAL]
    return seq,pairs


def restore_frozen(directory, sources):
    seed=next((f for f in sources.rglob('*.gz') if f.stat().st_size==5928432 and
               hashlib.sha256(f.read_bytes()).hexdigest()==SEED_SHA256),None)
    if seed is None:
        raise ValueError('Rfam 15.1 seed archive required. See DATA-SOURCES.md.')
    manifest=json.loads((directory/'manifest.json').read_text())['records']
    entries={r['name']:r for r in manifest}
    result={}
    with gzip.open(seed,'rt',encoding='latin1') as f:
        blocks=f.read().split('//\n')
    for block in blocks:
        key=re.search(r'^#=GF AC\s+(RF\d+)',block,re.M)
        if not key or key.group(1) not in entries:continue
        item=entries[key.group(1)]
        aligned=''.join(line.split()[1] for line in block.splitlines()
                        if line.split() and line.split()[0]==item['source']).upper()
        annotation=''.join(line.split()[-1] for line in block.splitlines() if line.startswith('#=GC SS_cons'))
        seq,truth=project(aligned,annotation)
        assert hashlib.sha256(seq.encode()).hexdigest()==item['sha256']
        result[item['name']]=dict(item,seq=seq,truth=truth)
    rows=[result[item['name']] for item in manifest]
    assert len(rows)==302
    (directory/'cohort.json').write_text(json.dumps(rows))
