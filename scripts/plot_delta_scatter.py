"""
plot_delta_scatter.py — Figure 2: ΔBLEU vs ΔCOMET scatter across all conditions.

Reads: results/pooled_bootstrap.csv
Writes: latex/figures/delta_bleu_comet.pdf / .png
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV  = os.path.join(PROJECT_DIR, 'results/pooled_bootstrap.csv')
OUT  = os.path.join(PROJECT_DIR, 'latex/figures')
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(CSV)
df = df[(df['test_set'] == 'regular') & (df['rep'] != 'baseline')]

REP_STYLE = {
    'morphemes':    {'color': '#2166ac', 'label': 'Morphemes'},
    'sentencepiece':{'color': '#4dac26', 'label': 'SentencePiece'},
    'radicals':     {'color': '#d6604d', 'label': 'Radicals'},
}
SIZE_MARKER = {50: 'o', 250: 's', 1000: '^'}
SIZE_LABEL  = {50: '$n=50$', 250: '$n=250$', 1000: '$n=1000$'}
MODEL_ALPHA = {'nllb-600M': 0.85, 'opus-mt': 0.85}

plt.rcParams.update({
    'font.family':     'serif',
    'font.size':       8,
    'axes.labelsize':  8.5,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
    'legend.fontsize': 7.5,
})

fig, ax = plt.subplots(figsize=(5.0, 3.4))

# Plot points
for (rep, size), grp in df.groupby(['rep', 'train_size']):
    if rep not in REP_STYLE:
        continue
    style  = REP_STYLE[rep]
    marker = SIZE_MARKER.get(size, 'D')
    for _, row in grp.iterrows():
        edgecolor = '#333333' if row['model'] == 'nllb-600M' else 'none'
        ax.scatter(row['bleu_delta'], row['comet_delta'],
                   color=style['color'], marker=marker, s=45,
                   edgecolors=edgecolor, linewidths=0.6, alpha=0.9, zorder=3)

# Reference lines
ax.axhline(0, color='#888888', linewidth=0.8, linestyle='--', zorder=1)
ax.axvline(0, color='#888888', linewidth=0.8, linestyle='--', zorder=1)

# Legends: colour = representation, marker = train size
rep_handles = [
    plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=s['color'],
               markersize=7, label=s['label'])
    for s in REP_STYLE.values()
]
size_handles = [
    plt.Line2D([0], [0], marker=m, color='#444444', markersize=6, linestyle='none',
               label=SIZE_LABEL[sz])
    for sz, m in SIZE_MARKER.items()
]
model_handles = [
    plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#666666',
               markeredgecolor='#333333', markeredgewidth=0.8,
               markersize=7, label='NLLB-600M (outlined)'),
    plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#666666',
               markersize=7, label='opus-mt (filled)'),
]

leg1 = ax.legend(handles=rep_handles,   loc='upper left',  framealpha=0.92,
                 edgecolor='none', title='Representation', title_fontsize=7.5)
leg2 = ax.legend(handles=size_handles,  loc='lower right', framealpha=0.92,
                 edgecolor='none', title='Train size', title_fontsize=7.5)
ax.add_artist(leg1)
ax.legend(handles=model_handles, loc='upper right', framealpha=0.92,
          edgecolor='none', title='Model', title_fontsize=7.5)

ax.set_xlabel('$\\Delta$BLEU vs.\ baseline')
ax.set_ylabel('$\\Delta$COMET vs.\ baseline')
ax.spines[['top', 'right']].set_visible(False)
ax.grid(True, alpha=0.25, linewidth=0.5, zorder=0)

fig.tight_layout(pad=0.5)

for ext in ('pdf', 'png'):
    path = os.path.join(OUT, f'delta_bleu_comet.{ext}')
    fig.savefig(path, dpi=200, bbox_inches='tight')
    print(f'Saved {path}')

plt.close()
