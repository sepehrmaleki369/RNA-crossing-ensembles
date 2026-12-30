"""Run the three bpRNA comparisons with SW on both validation and test sets."""
import json
from pathlib import Path

import homology_sw as sw
import lofo_unc_ablation as selector
import lofo_disagreement_ablation as disagreement
import rna_selector_controls as controls
import rna_significance as significance
import soft_constraints as constraints

OUT = selector.A / 'smith_waterman'
FEATURES = ['sw_max', 'sw_top5', 'len_z']


def main():
    OUT.mkdir(exist_ok=True)
    constraints.PREFIX = 'pred_scored2e'
    distances = json.loads((selector.A / 'homology_sw_bp.json').read_text())
    for ds in ['VL0', 'TS0', 'bpnew']:
        name = f'lofo_tools_bp_{ds}.json'
        data = json.loads((selector.A / name).read_text())
        rows = data['recs']
        raw = constraints.load([ds])
        assert len(rows) == len(raw)
        if ds == 'VL0':
            path = OUT / 'homology_sw_VL0.json'
            if not path.exists():
                seqs = [(str(r['name']), r['seq']) for r in raw]
                scores = [max(r['cands'][c]['f1'] for c in selector.CANDS) for r in rows]
                block = sw.run(seqs, scores, sw.train_sequences_bp(), ds)
                path.write_text(json.dumps(block))
            block = json.loads(path.read_text())
        else:
            block = distances['bpRNA ' + ds]
        assert block['topk_prefilter'] == sw.TOPK
        for r, x, s in zip(rows, raw, block['per_sequence'], strict=True):
            assert str(x['name']) == s['id']
            for key in FEATURES[:2]:
                r['seq'][key] = s[key]
        (OUT / name).write_text(json.dumps(data))
        print(ds, len(rows), FEATURES, flush=True)
    selector.GROUPS['Distance to training data'] = (FEATURES, [])
    for module in (disagreement, significance, controls):
        module.A = OUT
        print('Starting', module.__name__, flush=True)
        module.main()
        file = OUT / (module.__name__ + '_bp.json')
        result = json.loads(file.read_text())
        result['distance_features'] = FEATURES
        result['topk_prefilter'] = sw.TOPK
        file.write_text(json.dumps(result, indent=1))
    print('SW comparisons complete')


if __name__ == '__main__':
    import sys
    if '--bp' not in sys.argv:
        raise SystemExit('Use --bp for these bpRNA comparisons')
    main()
