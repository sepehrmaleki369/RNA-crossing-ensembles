"""New figures: pool-composition sweep and the all-pair / crossing rank inversion."""
import os as _os, pathlib as _pl, sys as _sys
_HERE = _pl.Path(__file__).resolve().parent
_sys.path.insert(0, str(_HERE))
_os.chdir(_HERE.parent)            # deposit root: data/ and out/ live here
_pl.Path('out/figures').mkdir(parents=True, exist_ok=True)
import json, pickle, sys
from statistics import mean
from rnacore import *
from fastcross import crossing_set_np
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BLUE, ORANGE, GREEN, GRAY = '#1065b0', '#b04817', '#0f7a52', '#596777'
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#94a1ae','pdf.fonttype':42,'axes.axisbelow':True,
                     'font.family':'sans-serif'})
FIG = 'out/figures/'
def save(fig,name):
    fig.savefig(FIG+name+'.pdf', bbox_inches='tight', pad_inches=.08); plt.close(fig)
    print('wrote', name+'.pdf')

# ---------------- Figure: pool composition sweep ----------------
sweep = json.load(open('out/uniform_sweep.json'))
fig, axes = plt.subplots(1, 2, figsize=(4.8, 1.80), layout='constrained')
rng = np.random.default_rng(0)
for ax, (ckey, vkey, ylab, title) in zip(axes, [
        ('cons_xrec','vote_xrec','Crossing-pair recall','A   Crossing-pair recovery'),
        ('cons_f1','vote_f1','Mean base-pair F1','B   All-pair accuracy')]):
    for series, col, mk, off in [(ckey, BLUE, 'o', -.13), (vkey, ORANGE, 's', .13)]:
        xs, ys = [], []
        for r in sweep:
            xs.append(r['ncross'] + off + rng.uniform(-.055, .055)); ys.append(r[series])
        ax.scatter(xs, ys, s=9, color=col, alpha=.45, linewidths=0,
                   marker=mk, zorder=2)
        mx = sorted({r['ncross'] for r in sweep})
        my = [mean(r[series] for r in sweep if r['ncross']==k) for k in mx]
        ax.plot([k+off for k in mx], my, color=col, lw=2, zorder=3,
                marker=mk, ms=5, markeredgecolor='white', markeredgewidth=.8)
    ax.set_xticks([0,1,2,3])
    ax.set_ylabel(ylab); ax.set_title(title, loc='left', weight='bold', fontsize=9)
    ax.grid(axis='y', alpha=.25)
fig.supxlabel('Crossing-capable candidates in the pool (pool size fixed at 5)', fontsize=9)
axes[0].set_ylim(-.0015, .0300)
axes[1].set_ylim(.555, .625)
axes[1].set_yticks([.56,.58,.60,.62])
axes[1].annotate('means flat to within 0.002', xy=(1.5,.617), ha='center', fontsize=8,
                 color=GRAY, style='italic')
axes[0].legend(handles=[Line2D([],[],color=BLUE,marker='o',lw=2,ms=5,label='Consensus'),
                        Line2D([],[],color=ORANGE,marker='s',lw=2,ms=5,label='Majority voting')],
               frameon=False, fontsize=8, loc='upper left')
save(fig,'sweep')

# The rank-inversion figure (Fig. 1) is built by f_inversion2.py, which supersedes the
# earlier two-colour linear-axis version that used to live here. Do not re-add it:
# this script must not write inversion.pdf, or it will clobber the redesign.
