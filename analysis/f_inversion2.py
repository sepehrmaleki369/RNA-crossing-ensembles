"""Fig 1 redesign: separate structural zeros from chosen zeros; log counts in panel B."""
import os as _os, pathlib as _pl, sys as _sys
_HERE = _pl.Path(__file__).resolve().parent
_sys.path.insert(0, str(_HERE))
_os.chdir(_HERE.parent)            # deposit root: data/ and out/ live here
_pl.Path('out/figures').mkdir(parents=True, exist_ok=True)
import pickle, sys
from statistics import mean
from rnacore import *
from fastcross import crossing_set_np
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

CORAL, BLUE, GREY = '#b04817', '#1065b0', '#8a949f'
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#94a1ae','pdf.fonttype':42,'axes.axisbelow':True,
                     'font.family':'sans-serif'})

rnas = pickle.load(open('out/uniform.pkl','rb'))
for r in rnas: r['xc']={c:crossing_set_np(r['cands'][c]) for c in CANDS}
cross_refs=[r for r in rnas if r['cross_truth']]
TOTC=sum(len(r['cross_truth']) for r in cross_refs)

RULES={'Consensus','Majority voting','Ridge'}
meths=[('Consensus',lambda r:r['cons'],lambda r:crossing_set_np(r['cons'])),
       ('Majority voting',lambda r:r['vote'],lambda r:crossing_set_np(r['vote'])),
       ('Ridge',lambda r:r['ridge'],lambda r:crossing_set_np(r['ridge']))]
meths+=[(PRETTY[c],(lambda c:(lambda r:r['cands'][c]))(c),(lambda c:(lambda r:r['xc'][c]))(c))
        for c in CANDS]
pts=[]
for lbl,get,getx in meths:
    ap=mean(f1(get(r),r['truth']) for r in cross_refs)
    tp=sum(len(getx(r)&r['cross_truth']) for r in cross_refs)
    nested_only = lbl in {PRETTY[c] for c in NESTED_ONLY}
    pts.append(dict(lbl=lbl, ap=ap, n=tp, rule=lbl in RULES, structural=nested_only))
for p in pts:
    p['col'] = CORAL if p['rule'] else (GREY if p['structural'] else BLUE)
assert all(p['n']==0 for p in pts if p['structural']), 'a nested-only decoder emitted a crossing pair'
assert all(p['n']>0 for p in pts if not p['structural']), 'a crossing-capable entry scored exactly zero'

order=sorted(pts,key=lambda x:x['ap'])          # best all-pair F1 at top
y=np.arange(len(order))
fig,axes=plt.subplots(1,2,figsize=(4.8,1.92),sharey=True,layout='constrained')

ax=axes[0]
ax.barh(y,[p['ap'] for p in order],color=[p['col'] for p in order],height=.62)
for k,p in enumerate(order):
    ax.text(p['ap']+.012,k,f"{p['ap']:.3f}",va='center',ha='left',fontsize=6.4,color='#22303c')
ax.set_xlim(0,.66); ax.set_xlabel('Mean all-pair F1')
ax.set_title('A   Ranked by all-pair F1',loc='left',weight='bold',fontsize=8)
ax.set_yticks(y,[p['lbl'] for p in order],fontsize=7); ax.grid(axis='x',alpha=.25)

ax=axes[1]
XMIN=18
ax.set_xscale('log'); ax.set_xlim(XMIN,46000)
for k,p in enumerate(order):
    if p['structural']:
        ax.plot([XMIN],[k],marker='x',ms=4.2,mew=1.3,color=GREY,clip_on=False,zorder=4)
    else:
        ax.hlines(k,XMIN,p['n'],color=p['col'],lw=4.2,zorder=3)
        ax.plot([p['n']],[k],marker='o',ms=0,color=p['col'])
        ax.text(p['n']*1.25,k,f"{p['n']:,}",va='center',ha='left',fontsize=6.6,color='#22303c')
ax.set_xticks([100,1000,10000]); ax.set_xticklabels(['100','1,000','10,000'])
ax.set_xlabel('Crossing pairs matched (of 38,377)')
ax.set_title('B   Same order, crossing recovery',loc='left',weight='bold',fontsize=8)
ax.grid(axis='x',alpha=.25)

# legend goes in panel B's empty upper-right block (rows 6-11 hold nothing beyond x~300)
axes[1].legend(handles=[Line2D([],[],color=CORAL,lw=4,label='Combination rule'),
                        Line2D([],[],color=BLUE,lw=4,label='Crossing-capable'),
                        Line2D([],[],color=GREY,lw=4,label='Nested-only'),
                        Line2D([],[],color=GREY,lw=0,marker='x',ms=4,mew=1.2,
                               label='cannot represent')],
               frameon=False,fontsize=6.3,loc='upper right',handlelength=1.3,
               labelspacing=.3,borderaxespad=.25)
fig.savefig('out/figures/inversion.pdf',bbox_inches='tight',pad_inches=.06)
print('wrote inversion.pdf')
for p in order[::-1]: print(f"  {p['lbl']:18s} F1 {p['ap']:.3f}  matched {p['n']:6d}  {'structural zero' if p['structural'] else ''}")
