"""Evaluate the fixed VL0 selector on external sets. Report exact and shifted F1 and routing."""
import json
import math
import sys
from collections import Counter

import numpy as np
import lofo_unc_ablation as selector
import rna_metrics as metrics
import rna_pseudoknot as knots
import rna_selector_controls as controls
import soft_constraints as constraints


def evaluate(ds):
    constraints.PREFIX = 'pred_scored2e'
    raw = constraints.load([ds])
    data = {name: json.loads((selector.A / f'lofo_tools_bp_{name}.json').read_text())['recs']
            for name in ['VL0', ds]}
    recs = data[ds]
    assert len(raw) == len(recs) > 0
    truths = [r['true_pairs'] for r in raw]
    lengths = [len(r['seq']) for r in raw]
    groups = controls.groups_present(data, 'VL0')
    assert groups.keys() == selector.GROUPS.keys()
    sets = metrics.feature_sets(groups)
    best = selector.CANDS[int(selector.mats(data, 'VL0', [], [])[2].mean(0).argmax())]
    named = knots.named_bp(data, ds, sets, best)
    routes = {}
    for name, (sf, cf) in sets.items():
        seq, cand = selector.BASE[1] + sf, selector.BASE[2] + cf
        sv, cv, yv = selector.mats(data, 'VL0', seq, cand)
        st, ct, _ = selector.mats(data, ds, seq, cand)
        chosen = controls.fit_predict(sv, cv, yv, np.ones(len(yv)), st, ct, 'ridge')
        tools = [selector.CANDS[k] for k in chosen]
        assert named[name] == [r['structs'][tool] for r, tool in zip(recs, tools)]
        routes[name] = dict(Counter(tools))
    scores = {name: metrics.row(structures, truths, lengths) for name, structures in named.items()}
    for tool in selector.CANDS:
        assert np.isclose(scores[f'tool: {tool}']['F1'], np.mean([r['cands'][tool]['f1'] for r in recs]))
    by_knot = {}
    for name, structures in named.items():
        values = knots.knot_row(structures, truths)
        by_knot[name] = {k: v if math.isfinite(v) else None for k, v in values.items()}
    result = dict(dataset=ds, n=len(raw), fit='VL0', best_tool_on_VL0=best, metrics=scores,
                  routing=routes, crossing=knots.knotted_prevalence(truths), pseudoknots=by_knot)
    path = selector.A / f'selector_{ds}.json'
    path.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(ds, len(raw), best, scores['selector: all uncertainty'], routes['selector: all uncertainty'])


if __name__ == '__main__':
    for dataset in sys.argv[1:]:
        evaluate(dataset)
