"""Uncertainty-guided hierarchical folding: does giving Iterative HFold / Spark only the CONFIDENT
deep-learning base pairs improve pseudoknotted structure prediction?

Input structure given to the folding tool (restricted pairs), per sequence:
    pure tool          no input structure (pure Iterative HFold / pure Spark; no deep learning)
    HFold on MFE       Spark given the ViennaRNA MFE structure (classic HFold usage; no deep learning)
    UFold, all pairs   every pair UFold predicts
    SVD-confident      UFold pairs whose SVD-perturbation variance is below a threshold (ours)
    prob-confident     UFold pairs whose own probability is above a threshold
    MC-confident       UFold pairs whose MC-dropout variance is below a threshold
    Ensemble-confident UFold pairs whose variance over 5 independently trained UFold models is
                       below a threshold (only if pred_ens_*.json from ensemble_pairs.py is used)
    random subset      each UFold pair kept with probability q (control: "fewer pairs")
  v3 scores from analysis_selection.py (pred_scored_*.json; higher = more confident):
    SVD-helix (ours)            SVD score averaged over the predicted helix
    SVD+ViennaRNA-helix (ours)  logistic regression on SVD + ViennaRNA bpp, pair and helix level,
                                fitted on VL0 only
    ViennaRNA-confident, ViennaRNA-helix, MC+ViennaRNA-helix   the matching baselines
Thresholds are global (same for all sequences): the q-quantile of the score over all pairs
predicted on VL0, with q chosen per method and tool by mean F1 on VL0 only. The kept pairs are
made pseudoknot-free greedily in order of confidence (the tools require a nested input).
Evaluation on TS0 and PDB TS1+TS2 against the true structure INCLUDING pseudoknots:
mean base-pair F1, and precision/recall/F1 on pseudoknotted pairs (pairs crossing another pair).
Paired bootstrap over sequences for the difference SVD-confident minus prob-confident.
"""

import argparse
import json
import random
import subprocess
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'tools'
IHF_DIR = TOOLS / 'Iterative-HFold'
SPARK = TOOLS / 'Spark' / 'build' / 'Spark'
Q_GRID = [0.2, 0.4, 0.6, 0.8, 0.9]
SELECT = {'SVD-confident': ('var_svd', 'low'), 'prob-confident': ('p', 'high'), 'MC-confident': ('var_mcd', 'low'),
          'Ensemble-confident': ('var_ens', 'low'),
          'SVD-helix (ours)': ('svd_helix', 'high'), 'SVD+ViennaRNA-helix (ours)': ('svd_vienna_helix_lr', 'high'),
          'ViennaRNA-confident': ('vienna', 'high'), 'ViennaRNA-helix': ('vienna_helix_lr', 'high'),
          'MC+ViennaRNA-helix': ('mcd_vienna_helix_lr', 'high'),
          # v2 scores on UFold's raw output (score_pairs_v2.py); raw-prob-confident is the fair probability baseline
          'raw-prob-confident': ('raw_prob', 'high'),
          'SVD+rawprob (ours v2, no thermo)': ('rawprob_svd_lr', 'high'),
          'MC+rawprob': ('rawprob_mc_lr', 'high'),
          'rawprob+ViennaRNA-helix': ('rawprob_vienna_helix_lr', 'high'),
          'SVD+rawprob+ViennaRNA-helix (ours v2)': ('rawprob_vienna_svd_helix_lr', 'high'),
          'MC+rawprob+ViennaRNA-helix': ('rawprob_vienna_mc_helix_lr', 'high')}
OURS = ['SVD-confident', 'SVD-helix (ours)', 'SVD+ViennaRNA-helix (ours)',
        'SVD+rawprob (ours v2, no thermo)', 'SVD+rawprob+ViennaRNA-helix (ours v2)']
COL = {}                                                  # column name -> index, set from the loaded file


# ---------------------------------------------------------------- structures and metrics
def crossing(a, b):
    (i, j), (k, l) = a, b
    return i < k < j < l or k < i < l < j


def nestify(pairs):
    """Greedy pseudoknot-free, one-partner-per-base subset, in the given (confidence) order."""
    kept, used = [], set()
    for i, j in pairs:
        if i in used or j in used or any(crossing((i, j), q) for q in kept):
            continue
        kept.append((i, j))
        used.update((i, j))
    return sorted(kept)


def restricted(L, pairs, free):
    s = [free] * L
    for i, j in pairs:
        s[i], s[j] = '(', ')'
    return ''.join(s)


def parse_db(db):
    stacks, pairs = {}, []
    for i, c in enumerate(db):
        if c in '([{<' or (c.isalpha() and c.isupper()):
            stacks.setdefault(c, []).append(i)
        elif c in ')]}>':
            pairs.append((stacks['([{<'[')]}>'.index(c)]].pop(), i))
        elif c.isalpha() and c.islower():
            pairs.append((stacks[c.upper()].pop(), i))
    return sorted(pairs)


def pk_pairs(pairs):
    return {p for p in pairs if any(crossing(p, q) for q in pairs if q != p)}


def prf(pred, true):
    pred, true = set(map(tuple, pred)), set(map(tuple, true))
    tp = len(pred & true)
    p = tp / len(pred) if pred else (1.0 if not true else 0.0)
    r = tp / len(true) if true else (1.0 if not pred else 0.0)
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


# ---------------------------------------------------------------- folding tools
def run_tool(job):
    tool, seq, struct = job
    try:
        if tool == 'IHFold':
            cmd = [str(IHF_DIR / 'build' / 'Iterative-HFold'), seq] + (['-r', struct] if struct else [])
            pr = subprocess.run(cmd, cwd=IHF_DIR, capture_output=True, timeout=600)
        else:
            cmd = [str(SPARK)] + (['-r', struct] if struct else []) + [seq]
            pr = subprocess.run(cmd, capture_output=True, timeout=600)
        out = pr.stdout.decode('utf-8', 'replace')        # the tools can print non-UTF-8 bytes
        lines = [l for l in out.splitlines() if l and l[0] in '.()[]{}<>_' and len(l.split()[0]) == len(seq)]
        if not lines:
            err = pr.stderr.decode('utf-8', 'replace').strip().splitlines()
            return f'no structure (exit {pr.returncode}): ' + (err[-1][:80] if err else 'no stderr')
        try:
            return parse_db(lines[0].split()[0])
        except (IndexError, KeyError) as e:              # unbalanced / unknown brackets: keep the text
            return f'parse {type(e).__name__}: {lines[0].split()[0][:120]}'
    except subprocess.TimeoutExpired:                     # failures are strings: recorded as an empty
        return 'timeout (600 s)'                          # prediction and counted by reason below
    except Exception as e:
        return f'error: {type(e).__name__}'


def vienna_mfe(seq):
    import RNA
    return RNA.fold(seq)[0]


# ---------------------------------------------------------------- inputs per variant
def inputs_for(rec, variant, thr, q, rng):
    pred = rec['pred']                                    # [i, j, p, var_svd, var_mcd]
    if variant == 'UFold, all pairs':
        return nestify([(i, j) for i, j, *_ in sorted(pred, key=lambda r: -r[2])])
    if variant == 'random subset':
        return nestify([(i, j) for i, j, *_ in sorted(pred, key=lambda r: -r[2]) if rng.random() < q])
    name, side = SELECT[variant]
    col = COL[name]
    keep = [r for r in pred if (r[col] <= thr if side == 'low' else r[col] >= thr)]
    keep.sort(key=lambda r: r[col] if side == 'low' else -r[col])
    return nestify([(r[0], r[1]) for r in keep])


def thresholds(val_recs, select):
    pooled = {v: np.array([r[COL[c]] for rec in val_recs for r in rec['pred']]) for v, (c, _) in select.items()}
    th = {}
    for v, (c, side) in select.items():
        th[v] = {q: float(np.quantile(pooled[v], q if side == 'low' else 1 - q)) for q in Q_GRID}
    return th


def evaluate(recs, tool, variant, thr=None, q=None, pool=None, seed=0):
    rng = random.Random(seed)
    jobs, idx = [], []
    for k, rec in enumerate(recs):
        L = len(rec['seq'])
        if variant == 'pure tool (no input)':
            struct = None
        elif variant == 'HFold on ViennaRNA MFE':
            struct = rec['mfe']
        elif variant == 'UFold alone':
            idx.append(k)
            jobs.append(None)
            continue
        else:
            struct = restricted(L, inputs_for(rec, variant, thr, q, rng), '_' if tool == 'IHFold' else '.')
        jobs.append((tool, rec['seq'], struct))
        idx.append(k)
    outs = pool.map(run_tool, [j for j in jobs if j is not None]) if any(jobs) else []
    it = iter(outs)
    preds = []
    for j, k in zip(jobs, idx):
        preds.append([(i, jj) for i, jj, *_ in recs[k]['pred']] if j is None else next(it))
    failed_idx = [k for k, p in enumerate(preds) if isinstance(p, str)]
    reasons = {}
    for k in failed_idx:
        reasons[preds[k]] = reasons.get(preds[k], 0) + 1
    preds = [[] if isinstance(p, str) else p for p in preds]
    out = metrics(preds, recs, failed_idx, reasons)
    out['preds'] = preds
    return out


RESCUE_F = [0.2, 0.4, 0.6, 0.8, 1.0]                   # fraction of VL0 pairs (by score) allowed to be rescued


def rescue(out_pairs, rec, col, side, thr):
    """Add UFold pairs whose two bases are unpaired in the tool output and whose score passes thr,
    most confident first (crossing pairs allowed, so this can also add pseudoknots)."""
    used = {b for p in out_pairs for b in p}
    cand = [r for r in rec['pred'] if (r[col] <= thr if side == 'low' else r[col] >= thr)]
    cand.sort(key=lambda r: r[col] if side == 'low' else -r[col])
    out = list(out_pairs)
    for r in cand:
        if r[0] not in used and r[1] not in used:
            out.append((r[0], r[1]))
            used.update((r[0], r[1]))
    return sorted(out)


def rescue_score(variant):
    """Score used to rank rescued pairs: the variant's own score, else UFold's probability."""
    return SELECT.get(variant, ('p', 'high'))


def rescue_thresholds(val_recs):
    th = {}
    for v, (c, side) in list(SELECT.items()) + [('p', ('p', 'high'))]:
        if c not in COL:
            continue
        pooled = np.array([r[COL[c]] for rec in val_recs for r in rec['pred']])
        th[c] = {f: float(np.quantile(pooled, f if side == 'low' else 1 - f)) for f in RESCUE_F}
    return th


def metrics(preds, recs, failed_idx, reasons):
    f1 = [prf(p, rec['true_pairs'])[2] for p, rec in zip(preds, recs)]
    pkrows = [(pk_pairs(p), pk_pairs([tuple(t) for t in rec['true_pairs']])) for p, rec in zip(preds, recs)]
    pk_true_seqs = [k for k, (_, t) in enumerate(pkrows) if t]
    tp = sum(len(pp & t) for pp, t in pkrows)
    npred = sum(len(pp) for pp, _ in pkrows)
    ntrue = sum(len(t) for _, t in pkrows)
    pk_p = tp / npred if npred else 0.0
    pk_r = tp / ntrue if ntrue else 0.0
    return {'mean_f1': float(np.mean(f1)), 'per_seq_f1': f1,
            'pk_precision': pk_p, 'pk_recall': pk_r, 'pk_f1': 2 * pk_p * pk_r / (pk_p + pk_r) if pk_p + pk_r else 0.0,
            'mean_f1_on_pk_sequences': float(np.mean([f1[k] for k in pk_true_seqs])) if pk_true_seqs else None,
            'n_pk_sequences': len(pk_true_seqs), 'n': len(recs), 'tool_failures': len(failed_idx),
            'failure_reasons': reasons, 'failed_idx': failed_idx}


def with_rescue(raw, recs, variant, rth, f):
    c, side = rescue_score(variant)
    preds = [p if k in set(raw['failed_idx']) else rescue(p, rec, COL[c], side, rth[c][f])
             for k, (p, rec) in enumerate(zip(raw['preds'], recs))]
    return metrics(preds, recs, raw['failed_idx'], raw['failure_reasons'])


def paired_boot(a, b, B=2000, seed=0):
    a, b = np.array(a), np.array(b)
    rng = np.random.default_rng(seed)
    d = [np.mean(a[i] - b[i]) for i in (rng.integers(0, len(a), len(a)) for _ in range(B))]
    return float(np.mean(a - b)), [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def load(ds, max_seqs, prefix='pred'):
    d = json.load(open(ROOT / 'results' / 'hfold' / f'{prefix}_{ds}.json'))
    recs = [r for r in d['records'] if set(r['seq']) <= set('ACGU')]   # tools accept ACGU only
    if max_seqs:
        recs = recs[:max_seqs]
    cols = d.get('columns') or (['i', 'j', 'p', 'var_svd', 'var_mcd'] + (['var_ens', 'p_ens'] if prefix == 'pred_ens' else []))
    return recs, len(d['records']) - len(recs), cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=16)
    ap.add_argument('--max_seqs', type=int, default=0)
    ap.add_argument('--pred_prefix', default='pred', help="'pred_ens' adds the deep-ensemble variant")
    ap.add_argument('--summary', default='hfold_summary.json')
    ap.add_argument('--variants', nargs='*', default=None, help='subset of SELECT names (default: all available)')
    a = ap.parse_args()
    out = ROOT / 'results' / 'hfold'
    val, val_drop, cols = load('VL0', a.max_seqs, a.pred_prefix)
    COL.update({c: k for k, c in enumerate(cols)})
    select = {k: v for k, v in SELECT.items() if v[0] in COL and (a.variants is None or k in a.variants)}
    tests = {}
    drops = {'VL0': val_drop}
    for ds in ['TS0', 'PDB_TS1', 'PDB_TS2']:
        tests[ds], drops[ds], c2 = load(ds, a.max_seqs, a.pred_prefix)
        assert c2 == cols, (ds, c2, cols)
    tests['PDB_TS1+TS2'] = tests.pop('PDB_TS1') + tests.pop('PDB_TS2')
    with Pool(a.procs) as pool:
        for recs in [val] + list(tests.values()):
            mfes = pool.map(vienna_mfe, [r['seq'] for r in recs])
            for r, m in zip(recs, mfes):
                r['mfe'] = m
        th = thresholds(val, select)
        rth = rescue_thresholds(val)
        summary = {'columns': cols, 'thresholds_from_VL0': th, 'rescue_thresholds_from_VL0': rth,
                   'sequences_dropped_non_ACGU': drops, 'chosen': {}, 'validation': {}, 'test': {}}
        variants = list(select) + ['random subset']
        per_seq = {'VL0': {'names': [r['name'] for r in val]}}    # per-sequence F1, for the gating analysis
        per_seq['VL0'].setdefault('IHFold', {})
        per_seq['VL0'].setdefault('Spark', {})
        ufa = evaluate(val, 'Spark', 'UFold alone', pool=pool)
        per_seq['VL0']['UFold alone (no folding tool)'] = ufa['per_seq_f1']
        fixed = ['pure tool (no input)', 'HFold on ViennaRNA MFE', 'UFold, all pairs']   # no threshold
        for tool in ['IHFold', 'Spark']:
            summary['chosen'][tool], summary['validation'][tool] = {}, {}
            for v in [x for x in fixed if tool == 'Spark' or x != 'HFold on ViennaRNA MFE'] + variants:
                raw, resc, seqf = {}, {}, {}
                for q in (Q_GRID if v in variants else [None]):
                    r = evaluate(val, tool, v, th.get(v, {}).get(q), q, pool)
                    raw[q] = r['mean_f1']
                    seqf[q] = r['per_seq_f1']
                    for f in RESCUE_F:
                        rr = with_rescue(r, val, v, rth, f)
                        resc[(q, f)] = rr['mean_f1']
                        seqf[(q, f)] = rr['per_seq_f1']
                bq, (rq, rf) = max(raw, key=raw.get), max(resc, key=resc.get)
                per_seq['VL0'][tool][v] = seqf[bq]
                per_seq['VL0'][tool][v + ' + rescue'] = seqf[(rq, rf)]
                summary['chosen'][tool][v] = {'q': bq, 'rescue_q': rq, 'rescue_f': rf}
                summary['validation'][tool][v] = {'raw': {str(k): x for k, x in raw.items()},
                                                  'rescue': {f'{k[0]}|{k[1]}': x for k, x in resc.items()}}
                print(f'[VL0] {tool} {v:28s} raw best {raw[bq]:.4f} (q={bq}) | rescue best {resc[(rq, rf)]:.4f} (q={rq}, f={rf})', flush=True)
            for ds, recs in tests.items():
                res = {'UFold alone (no folding tool)': evaluate(recs, tool, 'UFold alone', pool=pool)}
                for v in summary['chosen'][tool]:
                    ch = summary['chosen'][tool][v]
                    r = evaluate(recs, tool, v, th.get(v, {}).get(ch['q']), ch['q'], pool)
                    res[v] = r
                    rr = r if ch['rescue_q'] == ch['q'] else evaluate(recs, tool, v, th.get(v, {}).get(ch['rescue_q']), ch['rescue_q'], pool)
                    res[v + ' + rescue'] = with_rescue(rr, recs, v, rth, ch['rescue_f'])
                # Failures count as F1 = 0 above. Also report every variant on the sequences where NO
                # variant of this tool failed, so the comparison is not driven by which runs failed.
                bad = set().union(*(set(r['failed_idx']) for r in res.values()))
                common = [k for k in range(len(recs)) if k not in bad]
                for r in res.values():
                    r['mean_f1_common_subset'] = float(np.mean([r['per_seq_f1'][k] for k in common])) if common else None
                summary['test'].setdefault(ds, {})[tool] = {
                    k: {kk: vv for kk, vv in r.items() if kk not in ('per_seq_f1', 'failed_idx', 'preds')} for k, r in res.items()}
                summary['test'][ds][tool]['n_common_subset (no variant failed)'] = len(common)
                diffs = {}
                for o in [v for v in OURS + [x + ' + rescue' for x in OURS] if v in res]:
                    for b in res:
                        if b == o:
                            continue
                        d, ci = paired_boot(res[o]['per_seq_f1'], res[b]['per_seq_f1'])
                        dc, cic = paired_boot([res[o]['per_seq_f1'][k] for k in common], [res[b]['per_seq_f1'][k] for k in common])
                        diffs[f'{o} minus {b}'] = {'all': [d, ci], 'common_subset': [dc, cic]}
                summary['test'][ds][tool]['paired_differences_mean_f1_95ci'] = diffs
                ps = per_seq.setdefault(ds, {'names': [r['name'] for r in recs]})
                ps[tool] = {k: r['per_seq_f1'] for k, r in res.items()}
                json.dump(per_seq, open(out / ('per_seq_' + a.summary), 'w'))
                print(f'[{ds}] {tool}: ' + ', '.join(f'{k}: F1 {r["mean_f1"]:.3f} PK-F1 {r["pk_f1"]:.3f}' for k, r in res.items()), flush=True)
                json.dump(summary, open(out / a.summary, 'w'), indent=2)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
