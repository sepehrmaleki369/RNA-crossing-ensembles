"""Additional sensitivity analyses on saved predictions. No test labels enter fitting."""
from collections import Counter
import csv, gzip, json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata, binomtest
from review_analysis import arrays, read, METHODS, FAMILIES, DATA, BENCH, f1, crossing, ridge, selected

OUT = Path(__file__).parent / 'deadline_results'
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(20261227)
results = {}
def save(key, **values):
    results.setdefault(key, []).append(values)

def cat(records):
    return [[set(map(tuple, r[m])) for m in METHODS] for r in records]

def agreement(rows, pool):
    scores = np.zeros((len(rows),len(pool)))
    for j, p in enumerate(pool):
        for k in range(j):
            values = [f1(r[p],r[pool[k]]) for r in rows]
            scores[:,j] += values
            scores[:,k] += values
    return scores/(len(pool)-1)

def fit_pool(data, train, weights, training, testing, pool):
    s,c,y=train
    sn,cn=data['sequence_columns'].tolist(),data['candidate_columns'].tolist()
    xs,xc=data['sequence'],data['candidate']
    a,b=agreement(training,pool),agreement(testing,pool)
    if len(pool)==9:
        np.testing.assert_allclose(a,c[:,:,cn.index('agree_mean')],atol=1e-12)
        np.testing.assert_allclose(b,xc[:,:,cn.index('agree_mean')],atol=1e-12)
    s=s.copy()
    xs=xs.copy()
    s[:,sn.index('committee')]=a.mean(1)
    xs[:,sn.index('committee')]=b.mean(1)
    estimates=[]
    for j,p in enumerate(pool):
        x,z=c[:,p].copy(),xc[:,p].copy()
        x[:,cn.index('agree_mean')]=a[:,j]
        z[:,cn.index('agree_mean')]=b[:,j]
        estimates.append(ridge(np.c_[s,x],y[:,p],weights,np.c_[xs,z])[0])
    return b,np.stack(estimates,axis=1)

