"""Plot full-sequence audit and descriptive anchor/range standardization."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
raw = json.loads((root/'velocity_density_audit.json').read_text(encoding='utf-8'))
adjusted = json.loads((root/'stratified_summary.json').read_text(encoding='utf-8'))
colors = {'-30': '#88929e', '0': '#146eb4', '30': '#da8a35'}
fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout='constrained')
for col, (name, seq) in enumerate(raw['sequences'].items()):
    action = name.split('_move_')[1].split('_001')[0]
    ax = axes[0, col]
    for lag in ['-30', '0', '30']:
        rows = seq['by_lag'][lag]['by_radius']['0.15']['associations']['nearest']['speed_bins']
        ax.plot(range(5), [b['detected_probability']*100 for b in rows], marker='o',
                c=colors[lag], label={'-30':'Velocity -1.98s', '0':'Aligned', '30':'Velocity +1.98s'}[lag])
    ax.set(title=f'{action}: raw local occupancy', ylabel='P(at least one point) (%)',
           xticks=range(5), xticklabels=['0-.1','.1-.3','.3-.7','.7-1.5','1.5+'], ylim=(0,65),
           xlabel='Anchor radial speed (m/s)')
    ax.grid(alpha=.2); ax.legend(fontsize=8)
    ax = axes[1,col]
    for i, lag in enumerate(['-30','0','30']):
        vals = [adjusted['sequences'][name][r+'_nearest'][lag]['adjusted_probability_difference']*100
                for r in ['0.1','0.15','0.25']]
        ax.bar(np.arange(3)+(i-1)*.24, vals, width=.24, color=colors[lag])
    ax.axhline(0, c='black', lw=.8)
    ax.set(title=f'{action}: same anchor / range strata', ylabel='Fast minus slow occupancy (percentage points)',
           xticks=range(3), xticklabels=['10 cm','15 cm','25 cm'], ylim=(-8,13), xlabel='Association radius')
    ax.grid(axis='y',alpha=.2)
fig.suptitle('Velocity-density audit | full backfall, bend and walking sequences (one subject)\n'
             'Unique nearest-anchor assignment; fast >=0.3 m/s, slow <0.1 m/s; descriptive results', fontsize=12)
fig.savefig(root/'velocity_density_summary.png', dpi=150)
plt.close(fig)
