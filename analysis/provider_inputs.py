"""Convert the pinned UFold test data and PseudoBase pages to local records."""
import collections
import hashlib
import pickle
import re

import numpy as np
from .references import CANON

BPNEW_SHA256 = 'a1981bc17ca4bf90e68c548452d9de028915d69237ed6daee2b64cebc92b28f0'


class UFoldReader(pickle.Unpickler):
    """Read only the documented UFold record and NumPy array types."""
    def find_class(self, module, name):
        if (module, name) == ('__main__','RNA_SS_data'):
            return collections.namedtuple('RNA_SS_data', 'seq ss_label length name pairs')
        if (module, name) in {('copy_reg','_reconstructor'), ('__builtin__','tuple'),
                              ('numpy.core.multiarray','_reconstruct'), ('numpy','ndarray'),
                              ('numpy','dtype')}:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f'Unexpected UFold type {module}.{name}')


def read_bpnew(path):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != BPNEW_SHA256:
            raise ValueError('bpnew.cPickle differs from the UFold file used in this study')
        stream.seek(0)
        rows = UFoldReader(stream, encoding='latin1').load()
    result = {}
    for row in rows:
        seq = ''.join('AUCG'[i] if active else 'N' for i, active in
                      zip(row.seq[:row.length].argmax(axis=1), row.seq[:row.length].any(axis=1)))
        pairs = [(i,j) for i,j in row.pairs if i < j]
        result[row.name] = (seq, pairs)
    return result


def read_pseudobase(path):
    page = path.read_text(encoding='latin1')
    blocks = re.findall(r'<pre[^>]*>(.*?)</pre>', page, re.I | re.S)
    plain = re.sub(r'<[^>]*>', '', '\n'.join(blocks))
    seq = ''.join(re.findall(r'(?m)^\s*\$\s*\S+\s+([A-Za-z]+)', plain)).upper().replace('T','U')
    db = ''.join(re.findall(r'(?m)^\s*%\s*\S+\s+([^\s]+)', plain))
    if len(seq) != len(db):
        raise ValueError(f'Unaligned sequence and structure in {path.name}')
    stacks = {c: [] for c in '([{<'}
    pairs = []
    for j, c in enumerate(db):
        if c in stacks:
            stacks[c].append(j)
        elif c in ')]}>':
            i = stacks['([{<'[')]}>'.index(c)]].pop()
            if frozenset((seq[i], seq[j])) in CANON:
                pairs.append((i, j))
        elif c not in ':.-':
            raise ValueError(f'Unknown symbol {c} in {path.name}')
    if any(stacks.values()):
        raise ValueError(f'Unpaired bracket in {path.name}')
    return seq, pairs
