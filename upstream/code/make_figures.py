"""Talk figures (CPU only). Output: results/figures_2026-10-09/*.png

fig1_arcs.png        arc diagrams for 3 example RNAs: true pairs above, UFold pairs below coloured by
                     calibrated confidence (SVD + raw prob + ViennaRNA score, fitted on VL0); wrong pairs dashed
fig2_structures.png  2D drawings of the same RNAs: truth | UFold (nucleotides coloured by uncertainty) |
                     our uncertainty-gated pipeline output
fig3_flagging.png    per-sequence predicted failure risk (SVD gate) vs UFold F1, on TS0 / PDB / bpRNA-new
fig4_summary.png     mean F1 per method on familiar (TS0) vs new families (PDB, bpRNA-new)
Example selection rule (fixed in advance, sequences of 60-110 nt):
    A works            TS0, UFold F1 >= 0.9, lowest predicted risk
    B fails, flagged   bpRNA-new, UFold F1 <= 0.3, highest predicted risk
    C fails silently   bpRNA-new, UFold F1 <= 0.3, lowest predicted risk
"""

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                           # noqa: E402
from matplotlib.colors import LinearSegmentedColormap    # noqa: E402
from matplotlib.patches import Arc                        # noqa: E402
import numpy as np                                        # noqa: E402
from scipy.stats import spearmanr                         # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import soft_constraints as SC                             # noqa: E402
from hfold_pipeline import prf, nestify, crossing         # noqa: E402
from analysis_selection import fit_logreg                 # noqa: E402
from gate_soft import seqfeat, GATES                      # noqa: E402

OUT = ROOT / 'results' / 'figures_2026-10-09'
SURF, INK, INK2, MUTED, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']   # validated categorical slots 1-4 (light)
BLUE = LinearSegmentedColormap.from_list('conf', ['#86b6ef', '#3987e5', '#256abf', '#184f95', '#0d366b'])   # sequential, step 250 -> 700
UNPAIRED = '#e1e0d9'
fl = lambda v: f'{math.floor(v * 1000) / 1000:.3f}'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'figure.facecolor': SURF, 'axes.facecolor': SURF,
                     'savefig.facecolor': SURF, 'text.color': INK})


def sig(x):
    return 1 / (1 + math.exp(-x))


def load_all():
    SC.PREFIX = 'pred_scored2b'
    sets = {'VL0': SC.load(['VL0']), 'TS0': SC.load(['TS0']), 'PDB': SC.load(['PDB_TS1', 'PDB_TS2']), 'bpRNA-new': SC.load(['bpnew'])}
    F = {k: [seqfeat(r) for r in v] for k, v in sets.items()}
    uf = {k: [prf([(p[0], p[1]) for p in r['pred']], [tuple(t) for t in r['true_pairs']])[2] for r in v] for k, v in sets.items()}
    g, _ = fit_logreg(np.array([[x[f] for f in GATES['SVD']] for x in F['VL0']]), np.array([int(x < 0.5) for x in uf['VL0']]))
    risk = {k: 1 / (1 + np.exp(-g(np.array([[x[f] for f in GATES['SVD']] for x in F[k]])))) for k in sets}
    return sets, uf, risk


def gated_outputs(ds_file, names):
    d = json.load(open(ROOT / 'results' / 'hfold' / f'gatecore_kVL1_raw-prob_core_SVD_{ds_file}.json'))
    assert d['names'] == names
    return d['cores']


def pick(sets, uf, risk):
    def cand(ds, cond):
        return [k for k, r in enumerate(sets[ds]) if 60 <= len(r['seq']) <= 110 and r['pred'] and cond(uf[ds][k])]
    a = min(cand('TS0', lambda f: f >= 0.9), key=lambda k: risk['TS0'][k])
    bc = cand('bpRNA-new', lambda f: f <= 0.3)
    return [('A  works (familiar family, TS0)', 'TS0', a),
            ('B  fails, and the uncertainty flags it (new family)', 'bpRNA-new', max(bc, key=lambda k: risk['bpRNA-new'][k])),
            ('C  fails silently: confident but wrong (new family)', 'bpRNA-new', min(bc, key=lambda k: risk['bpRNA-new'][k]))]


def arc(ax, i, j, up, **kw):
    c, w = (i + j) / 2, j - i
    ax.add_patch(Arc((c, 0), w, w, theta1=0 if up else 180, theta2=180 if up else 360, **kw))


def fig_arcs(sets, uf, risk, ex):
    fig, axes = plt.subplots(len(ex), 1, figsize=(13, 3.8 * len(ex)))
    fig.subplots_adjust(hspace=0.62, right=0.9)
    for ax, (title, ds, k) in zip(axes, ex):
        r = sets[ds][k]
        C, L, T = r['_C'], len(r['seq']), {tuple(t) for t in r['true_pairs']}
        for i, j in T:
            arc(ax, i, j, True, color=MUTED, lw=1.3)
        for p in sorted(r['pred'], key=lambda p: sig(p[C['rawprob_vienna_svd_helix_lr']])):
            conf = sig(p[C['rawprob_vienna_svd_helix_lr']])
            ok = (p[0], p[1]) in T
            arc(ax, p[0], p[1], False, color=BLUE(conf), lw=2.2, linestyle='-' if ok else (0, (2.5, 1.8)))
        h = max([j - i for i, j in T] + [j - i for i, j, *_ in r['pred']] + [10]) / 2 + 2
        ax.set_xlim(-2, L + 1)
        ax.set_ylim(-h, h)
        ax.axhline(0, color=AXIS, lw=1)
        ax.text(-1.5, h * 0.82, 'true structure', color=INK2, fontsize=10)
        ax.text(-1.5, -h * 0.9, 'UFold prediction', color=INK2, fontsize=10)
        ax.set_yticks([])
        for s in ['left', 'right', 'top']:
            ax.spines[s].set_visible(False)
        ax.set_title(f"{title}\n{r['name'][:40]}  ·  {L} nt  ·  UFold F1 {fl(uf[ds][k])}  ·  predicted failure risk {fl(risk[ds][k])}",
                     loc='left', fontsize=11.5, color=INK)
    sm = plt.cm.ScalarMappable(cmap=BLUE, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, cax=fig.add_axes([0.92, 0.3, 0.012, 0.4]))
    cb.set_label('confidence that the pair is correct', color=INK2)
    cb.outline.set_edgecolor(AXIS)
    fig.text(0.01, 0.005, 'Solid = correct pair, dashed = wrong pair. Grey arcs above = true pairs. '
             'Examples picked by a fixed rule (see make_figures.py), not by hand.', color=MUTED, fontsize=9)
    fig.savefig(OUT / 'fig1_arcs.png', dpi=200, bbox_inches='tight')
    plt.close(fig)


def draw_structure(ax, seq, pairs, colors, title):
    import RNA
    nested = nestify(sorted(pairs))
    s = ['.'] * len(seq)
    for i, j in nested:
        s[i], s[j] = '(', ')'
    xy = RNA.simple_xy_coordinates(''.join(s))
    X = np.array([[c.X, c.Y] for c in xy][:len(seq)])
    ax.plot(X[:, 0], X[:, 1], color=AXIS, lw=1, zorder=1)
    for i, j in pairs:
        cr = (i, j) not in set(nested)
        ax.plot([X[i, 0], X[j, 0]], [X[i, 1], X[j, 1]], color=INK2 if not cr else SERIES[1], lw=0.9 if not cr else 1.2,
                linestyle='-' if not cr else (0, (2, 1.5)), zorder=2)
    ax.scatter(X[:, 0], X[:, 1], s=36, c=colors, edgecolors=SURF, linewidths=0.8, zorder=3)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, fontsize=10.5, color=INK)


def fig_structures(sets, uf, risk, ex):
    gated = {ds: gated_outputs('bpnew' if ds == 'bpRNA-new' else ds, [r['name'] for r in sets[ds]]) for ds in {d for _, d, _ in ex}}
    fig, axes = plt.subplots(len(ex), 3, figsize=(13, 5.0 * len(ex)))
    fig.subplots_adjust(right=0.86, hspace=0.5, wspace=0.08)
    for row, (title, ds, k) in zip(axes, ex):
        r = sets[ds][k]
        C, L, T = r['_C'], len(r['seq']), [tuple(t) for t in r['true_pairs']]
        draw_structure(row[0], r['seq'], T, [MUTED if any(b in p for p in T) else UNPAIRED for b in range(L)], 'true structure')
        unc = {}
        for p in r['pred']:
            conf = sig(p[C['rawprob_vienna_svd_helix_lr']])
            unc[p[0]] = unc[p[1]] = conf
        cols = [BLUE(unc[b]) if b in unc else UNPAIRED for b in range(L)]
        draw_structure(row[1], r['seq'], [(p[0], p[1]) for p in r['pred']], cols, f'UFold (F1 {fl(uf[ds][k])}), coloured by confidence')
        g = [tuple(p) for p in gated[ds][k]]
        draw_structure(row[2], r['seq'], g, [MUTED if any(b in p for p in g) else UNPAIRED for b in range(L)],
                       f'uncertainty-gated pipeline (F1 {fl(prf(g, T)[2])})')
        fig.text(0.02, row[0].get_position().y1 + 0.045, title, fontsize=12, color=INK, weight='bold')
    sm = plt.cm.ScalarMappable(cmap=BLUE, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, cax=fig.add_axes([0.89, 0.35, 0.012, 0.3]))
    cb.set_label('confidence that the pair is correct (middle column)', color=INK2)
    cb.outline.set_edgecolor(AXIS)
    fig.text(0.01, 0.005, 'Orange dashed lines = pseudoknotted (crossing) pairs. Light grey = unpaired. '
             'Same examples as fig1.', color=MUTED, fontsize=9)
    fig.savefig(OUT / 'fig2_structures.png', dpi=200, bbox_inches='tight')
    plt.close(fig)


def fig_flagging(sets, uf, risk):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, ds in zip(axes, ['TS0', 'PDB', 'bpRNA-new']):
        x, y = np.array(risk[ds]), np.array(uf[ds])
        ax.scatter(x, y, s=10 if len(x) < 2000 else 5, color=SERIES[0], alpha=0.35 if len(x) < 2000 else 0.18, linewidths=0)
        qs = np.quantile(x, np.linspace(0, 1, 11))
        mid, mean = [], []
        for lo, hi in zip(qs[:-1], qs[1:]):
            m = (x >= lo) & (x <= hi)
            if m.sum():
                mid.append(x[m].mean())
                mean.append(y[m].mean())
        ax.plot(mid, mean, color='#0d366b', lw=2.2)
        ax.set_title(f'{ds}  (n={len(x)})', loc='left', fontsize=11.5)
        rho = spearmanr(x, y)[0]
        rho_t = math.copysign(math.floor(abs(rho) * 100) / 100, rho)     # truncated toward zero
        ax.text(0.97, 0.95, f'Spearman ρ = {rho_t:.2f}', transform=ax.transAxes, ha='right', va='top', color=INK2, fontsize=10)
        ax.set_xlabel('predicted failure risk (SVD-based)')
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ['right', 'top']:
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel('UFold F1')
    fig.text(0.01, -0.03, 'Each dot is one RNA; the dark line is the mean F1 in 10 equal-count bins. '
             'Risk model fitted on bpRNA VL0 only.', color=MUTED, fontsize=9)
    fig.savefig(OUT / 'fig3_flagging.png', dpi=200, bbox_inches='tight')
    plt.close(fig)


def fig_summary(n_bpnew):
    d = json.load(open(ROOT / 'results' / 'analysis' / 'gate_soft_kVL1.json'))
    keys = [('TS0', 'TS0'), ('PDB_TS1+TS2', 'PDB'), ('bpnew', 'bpRNA-new')]
    rows = [('UFold alone', [d['UFold alone'][k] for k, _ in keys]),
            ('ViennaRNA (thermodynamics only)', [d['ViennaRNA MFE'][k] for k, _ in keys]),
            ('UFold confidence as soft constraints', [d['raw-prob core, raw gate'][k]['mean_f1'] for k, _ in keys]),
            ('+ SVD uncertainty gate (ours)', [d['raw-prob core, SVD gate (ours)'][k]['mean_f1'] for k, _ in keys])]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    w = 0.2
    for n, (lab, vals) in enumerate(rows):
        xs = np.arange(3) + (n - 1.5) * w
        ax.bar(xs, vals, width=w, color=SERIES[n], edgecolor=SURF, linewidth=2, label=lab, zorder=2)
        for xv, v in zip(xs, vals):
            ax.text(xv, v + 0.008, fl(v), ha='center', va='bottom', fontsize=8.5, color=INK2)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(['TS0\n(familiar families)', 'PDB TS1+TS2\n(new families, 101 RNAs)', f'bpRNA-new\n(new families, {n_bpnew:,} RNAs)'], color=INK)
    ax.set_ylabel('mean base-pair F1')
    ax.set_ylim(0.4, 0.84)
    ax.grid(axis='y', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ['right', 'top']:
        ax.spines[s].set_visible(False)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=9.5)
    fig.text(0.01, -0.04, 'All settings chosen on validation data (bpRNA VL0; gate strength on PDB VL1). '
             'Values rounded down. y-axis starts at 0.4.', color=MUTED, fontsize=9)
    fig.savefig(OUT / 'fig4_summary.png', dpi=200, bbox_inches='tight')
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sets, uf, risk = load_all()
    ex = pick(sets, uf, risk)
    for t, ds, k in ex:
        print(t, '|', ds, sets[ds][k]['name'], len(sets[ds][k]['seq']), 'F1', fl(uf[ds][k]), 'risk', fl(risk[ds][k]), flush=True)
    fig_arcs(sets, uf, risk, ex)
    fig_structures(sets, uf, risk, ex)
    fig_flagging(sets, uf, risk)
    fig_summary(len(sets['bpRNA-new']))
    print('saved to', OUT)


if __name__ == '__main__':
    main()
