"""Plot the observed partner precision and recall and count RNAs with a hit."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
metrics = json.loads((root / 'out/cross_benchmark.json').read_text())['metrics']
mfe = json.loads((root / 'out/mfe_controls.json').read_text())['ArchiveII']
for rule in ('consensus','two_votes'):
    metrics['ArchiveII'][rule] = mfe[rule]
uniform=json.loads((root / 'out/uniform.json').read_text())['scores']
for key in ('tmRNA','RNaseP','grp1','telomerase','16s','23s'):
    for rule in ('consensus','two_votes','ufold'):
        metrics[key][rule]['any_partner']=uniform[rule]['families'][key]['any_partner']
out = root / 'out/figures'
out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'STIXGeneral', 'font.size': 12, 'pdf.fonttype': 42,
                     'axes.linewidth': 0.8, 'xtick.major.size': 3, 'ytick.major.size': 3})
methods = [('consensus', 'Consensus', 'o', 'white'),
           ('two_votes', 'Two votes', 'D', 'black'),
           ('ipknot', 'IPknot', '^', 'white'),
           ('ufold', 'UFold', 's', 'black')]
families = [('tmRNA', 'tmRNA'), ('RNaseP', 'RNase P'), ('grp1', 'Group I intron'),
            ('telomerase', 'Telomerase'), ('16s', '16S rRNA'), ('23s', '23S rRNA')]
fig = plt.figure(figsize=(10.6, 3.25))
for i, (dataset, title, xmax, ymax, xstep, ystep) in enumerate([
        ('ArchiveII', 'A   ArchiveII', 10, 15, 2, 5),
        ('pseudobase', 'B   PseudoBase', 20, 80, 5, 20)]):
    ax = fig.add_axes([0.068 + 0.291*i, 0.195, 0.212, 0.70])
    ax.set_title(title, loc='left', fontsize=13, pad=9)
    ax.spines[['right', 'top']].set_visible(False)
    if dataset == 'ArchiveII':
        # Keep the near-zero consensus point clear of the vertical axis.
        ax.spines['left'].set_position(('outward', 6))
    ax.set_xticks(range(0, xmax+1, xstep))
    ax.set_yticks(range(0, ymax+1, ystep))
    ax.set(xlim=(0, xmax), ylim=(0, ymax), xlabel='Partner recall (%)',
           ylabel='Partner precision (%)')
    # The IPknot and UFold operating points are close on PseudoBase.
    marker_size = 6.5 if dataset == 'ArchiveII' else 4.5
    for key, name, symbol, fill in methods:
        row = metrics[dataset][key]
        x = 100 * row['partner_recall']
        y = 100 * row['partner_precision']
        ax.plot(x, y, marker=symbol, ms=marker_size, mec='black', mfc=fill,
                mew=1, linestyle='none', clip_on=False)
        left = key in ('ipknot', 'two_votes') and i == 1
        center = i == 0 and key in ('ipknot', 'ufold')
        dy = {'ipknot': 11, 'ufold': -11}.get(key, 0) if center else 0
        ax.annotate(name, (x, y), xytext=(0 if center else -8 if left else 8, dy),
                    textcoords='offset points', va='center', ha='center' if center else 'right' if left else 'left')

table = fig.add_axes([0.613, 0.05, 0.382, 0.845])
table.set_axis_off()
table.set_title('C   ArchiveII by family', loc='left', fontsize=13, pad=9)
columns = [0.322, 0.523, 0.723, 0.866, 0.994]
for x, label in zip(columns, ['Total'] + [entry[1] for entry in methods]):
    table.text(x, .93, label, ha='right', va='center', fontsize=11)
table.text(0, .93, 'Family', va='center', fontsize=11)
for y in (1, .86, .19, .065):
    table.plot([0, 1], [y, y], color='black', lw=.65, clip_on=False)
for i, (key, name) in enumerate(families + [('ArchiveII', 'All families')]):
    y = .80 - .11*i
    table.text(0, y, name, va='center')
    counts = [metrics[key]['consensus']['positive']]
    counts.extend(metrics[key][method]['any_partner'] for method, *_ in methods)
    for x, value in zip(columns, counts):
        table.text(x, y, f'{value:,}', va='center', ha='right')
table.set(xlim=(0, 1), ylim=(0, 1))

for ext in ('pdf', 'png'):
    fig.savefig(out / f'partner_comparison.{ext}', dpi=240)
