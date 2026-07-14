"""
plot_erasure_layers.py — Compact bar chart: ΔCOMET by erasure layer.

Reads:  results/concept_erasure_results.csv
Writes: latex/figures/erasure_layers.pdf
        latex/figures/erasure_layers.png
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import csv

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH    = os.path.join(PROJECT_DIR, 'results', 'concept_erasure_results.csv')
OUT_DIR     = os.path.join(PROJECT_DIR, 'latex', 'figures')
os.makedirs(OUT_DIR, exist_ok=True)

# ── Load data ─────────────────────────────────────────────────────────────────

rows = {}
with open(CSV_PATH) as f:
    for r in csv.DictReader(f):
        rows[r['condition']] = float(r['comet'])

baseline    = rows['baseline']
layer_comet = [rows[f'erased_layer{i}'] for i in range(7)]
all_comet   = rows['erased_all']

deltas      = [c - baseline for c in layer_comet]  # all negative
delta_all   = all_comet - baseline                  # reference line

# ── Style (matches rest of paper figures) ─────────────────────────────────────

LAYER0_COLOR = '#d6604d'   # red-orange: catastrophic damage — validated PASS
OTHER_COLOR  = '#4393c3'   # mid blue: minor-moderate damage — validated PASS
REFLINE_COL  = '#555555'

plt.rcParams.update({
    'font.family':     'serif',
    'font.size':       7,
    'axes.labelsize':  7,
    'axes.titlesize':  7.5,
    'xtick.labelsize': 6.5,
    'ytick.labelsize': 6.5,
    'legend.fontsize': 6,
})

fig, ax = plt.subplots(figsize=(3.3, 1.15))

x      = np.arange(7)
labels = ['Emb\n(L0)', 'L1', 'L2', 'L3', 'L4', 'L5', 'L6']
colors = [LAYER0_COLOR if i == 0 else OTHER_COLOR for i in range(7)]

bars = ax.bar(x, deltas, color=colors, width=0.6, linewidth=0, zorder=3)

# Direct label on layer 0 (most important) and layer 6 (largest non-embed drop)
ax.text(0, deltas[0] - 0.015, f'{deltas[0]:.2f}', ha='center', va='top',
        fontsize=6, color=LAYER0_COLOR, fontweight='bold')
ax.text(6, deltas[6] - 0.015, f'{deltas[6]:.2f}', ha='center', va='top',
        fontsize=6, color=OTHER_COLOR)

# "Erase all" reference dashed line
ax.axhline(delta_all, color=REFLINE_COL, linewidth=0.9, linestyle='--', zorder=2)
ax.text(6.45, delta_all + 0.015, 'All', ha='right', va='bottom',
        fontsize=5.5, color=REFLINE_COL)

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel('ΔCOMET')
ax.set_xlabel('Erasure layer')
ax.set_ylim(delta_all - 0.06, 0.04)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:+.2f}' if v != 0 else '0'))
ax.axhline(0, color='black', linewidth=0.5, zorder=4)
ax.grid(axis='y', linewidth=0.4, color='#cccccc', zorder=0)
ax.spines[['top', 'right']].set_visible(False)

# Legend: highlight encoding
patch0 = mpatches.Patch(color=LAYER0_COLOR, label='Embedding layer')
patch1 = mpatches.Patch(color=OTHER_COLOR,  label='Transformer layers')
ax.legend(handles=[patch0, patch1], loc='lower right',
          framealpha=0.9, edgecolor='none', fontsize=5.5)

fig.tight_layout(pad=0.3)

for stem, ext in [('erasure_layers', 'pdf'), ('erasure_layers', 'png')]:
    out = os.path.join(OUT_DIR, f'{stem}.{ext}')
    fig.savefig(out, dpi=200, bbox_inches='tight')
    print(f'Saved {out}')

plt.close()
