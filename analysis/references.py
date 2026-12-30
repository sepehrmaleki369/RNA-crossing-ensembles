"""Read reference records locally and verify their identities before scoring."""
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil

CANON={frozenset('AU'),frozenset('GC'),frozenset('GU')}

def parse_st(p):
    lines=p.read_text().splitlines(); seq=None
    for l in lines:
        if l.startswith('#'): continue
        seq=l.strip().upper().replace('T','U'); break
    pairs=set()
    for l in lines:
        m=re.match(r'^S\d+(?:\.\d+)?\s+(\d+)\.\.(\d+)\s+"[^"]*"\s+(\d+)\.\.(\d+)\s+"[^"]*"',l)
        if m:
            a,b,c,d=(int(x) for x in m.groups())
            for k in range(b-a+1):
                x,y=a-1+k,d-1-k
                if x!=y: pairs.add((min(x,y),max(x,y)))  # stems may list the same span twice
        m2=re.match(r'^PK\d+\.\d+\s+(\d+)\s+\S\s+(\d+)\s+\S',l)
        if m2:
            i,j=(int(x) for x in m2.groups()); pairs.add((min(i,j)-1,max(i,j)-1))
    pairs={(i,j) for (i,j) in pairs if 0<=i<len(seq) and 0<=j<len(seq)
           and frozenset((seq[i],seq[j])) in CANON}
    return p.stem, seq, pairs

def digest(seq, pairs):
    ordered = sorted(tuple(sorted(pair)) for pair in pairs)
    return hashlib.sha256(json.dumps([seq, ordered], separators=(',', ':')).encode()).hexdigest()


def read_record(path, dataset, name):
    if dataset in ('TS0', 'VL0'):
        _, seq, pairs = parse_st(path)
        return seq, pairs
    if dataset.startswith('PDB_'):
        labels = path.parent.parent / (dataset[4:] + '_labels') / name
        seq = ''.join(path.read_text().splitlines()[1:])
        pairs = [tuple(int(v)-1 for v in line.split()[:2])
                 for line in labels.read_text().splitlines()[2:] if line.strip()]
    else:
        lines = [line.split() for line in path.read_text().splitlines() if line.strip()]
        column = 4 if path.suffix == '.ct' else 2
        rows = [row for row in lines if row[0].isdigit() and len(row) > column]
        if path.suffix == '.ct':
            rows = [row for row in lines[1:] if row[0].isdigit() and len(row) >= 6][:int(lines[0][0])]
        seq = ''.join(row[1] for row in rows)
        pairs = [(int(row[0])-1, int(row[column])-1) for row in rows
                 if int(row[column]) > int(row[0])]
    seq = seq.upper().replace('T', 'U')
    return seq, [(i,j) for i,j in pairs if frozenset((seq[i], seq[j])) in CANON]


def restore(root, sources):
    """Restore only the verified test and fitting records in a fresh work folder."""
    index = json.loads((root/'reference-index.json').read_text())
    from .provider_inputs import read_bpnew, read_pseudobase
    files = {p.name: p for p in sources.rglob('*') if p.is_file()}
    pdb = {p.name: p for folder in sources.rglob('TS*_sequences') for p in folder.iterdir()}
    supplied = {}
    for source in sources.glob('*.json'):
        records = json.loads(source.read_text())
        if isinstance(records, dict):
            records = records.get('records', [])
        for row in records:
            if isinstance(row, dict) and 'seq' in row and ('true_pairs' in row or 'truth' in row):
                supplied[row['name']] = (row['seq'], row.get('true_pairs', row.get('truth')))
    if 'bpnew.cPickle' in files:
        supplied.update(read_bpnew(files['bpnew.cPickle']))
    missing = []
    tables = {}
    for dataset, entries in index['records'].items():
        table = []
        for name, checksum in entries:
            if dataset.startswith('PDB_'):
                path = pdb.get(name)
            elif dataset == 'PseudoBase' and name+'.HTML' in files:
                path = files[name+'.HTML']
            else:
                suffix = '.ct' if dataset.startswith('ArchiveII_') else '.st' if dataset in ('TS0','VL0') else '.bpseq'
                path = files.get(name if name.endswith(suffix) else name + suffix)
            if path and path.is_file():
                seq, pairs = (read_pseudobase(path) if dataset == 'PseudoBase'
                              else read_record(path, dataset, name))
            elif name in supplied:
                seq, pairs = supplied[name]
            else:
                missing.append(f'{dataset}/{name}')
                continue
            if digest(seq, pairs) != checksum:
                raise ValueError(f'Reference mismatch for {dataset}/{name}')
            table.append(dict(name=name, seq=seq, true_pairs=sorted(map(list, pairs))))
        tables[dataset] = table
    if missing:
        raise ValueError(f'Missing {len(missing)} source records, starting with {missing[:5]}')
    ts0 = root/'data/ts0_st'
    ts0.mkdir()
    for name, checksum in index['ts0_files'].items():
        path = files.get(name)
        if not path or hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f'Missing or changed TS0 annotation {name}')
        shutil.copyfile(path, ts0/name)

    def write(path, obj):
        (root/path).write_text(json.dumps(obj, separators=(',', ':')))

    archive = {}
    for dataset, rows in tables.items():
        if dataset.startswith('ArchiveII_'):
            family = dataset.split('_', 1)[1]
            write('data/data_raw__ArchiveII_famfold__'+family+'_test.json', rows)
            write('analysis/selectors/data/'+family+'_test.json', rows)
            archive.update({r['name']: r for r in rows})
        elif dataset in ('TS0','VL0','bpnew'):
            write('analysis/selectors/data/pred_scored2e_'+dataset+'.json', {'records': rows})
    for name in ('pseudobase','pdb'):
        path = 'data/'+name+'_pool.json'
        pool = json.loads((root/path).read_text())
        records = {r['name']: r for key, rows in tables.items()
                   if key.lower().startswith(name) for r in rows}
        for record in pool:
            ref = records[record['name']]
            record.update(seq=ref['seq'], truth=ref['true_pairs'])
        write(path, pool)
    for name in ('analysis/selectors/benchmarks/archiveii_pairs.json.gz',
                 'ufold_sensitivity/ufold_reference.json.gz'):
        with gzip.open(root/name, 'rt') as stream:
            rows = json.load(stream)
        for record in rows:
            record['truth'] = archive[record['name']]['true_pairs']
        with gzip.open(root/name, 'wt') as stream:
            json.dump(rows, stream, separators=(',', ':'))
    order = json.loads((root/'analysis/inputs.json').read_text())
    write('analysis/inputs.json', [{'name': r['name'], 'seq': archive[r['name']]['seq']} for r in order])
    write('ufold_sensitivity/records.json', {k: [archive[k]['seq'], pairs]
          for k, pairs in json.loads((root/'ufold_sensitivity/records.json').read_text()).items()})
    print(f'Validated {sum(map(len, tables.values()))} reference records and {len(index["ts0_files"])} TS0 files.')
