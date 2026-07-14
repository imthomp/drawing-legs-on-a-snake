"""
plot_combined_figure.py — Two-panel summary figure for the paper.

Panel A (left): Cross-script radical probe accuracy (×chance), mBERT vs XLM-R.
Panel B (right): Concept-erasure COMET drops, opus-mt vs NLLB-600M.

Output: figures/combined_figure.{pdf,png}
"""
import os, warnings
warnings.filterwarnings('ignore')
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

PROJECT_DIR = Path(__file__).resolve().parent.parent
FIG_DIR     = PROJECT_DIR / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── Data ──────────────────────────────────────────────────────────────────────

# Panel A: ×chance multipliers from crossscript_probe_results.csv
PARTITIONS   = ['Chinese', 'Ja-all', 'Ja-excl\n(unseen)', 'Ko-all', 'Ko-excl\n(unseen)']
MBERT_MULT   = [14, 11, 9, 14, 12]
XLMR_MULT    = [12, 11, 9, 14, 12]
# raw probe accuracy and chance for error bar / annotation
MBERT_ACC    = [0.1246, 0.1144, 0.0937, 0.1604, 0.1287]
XLMR_ACC     = [0.1125, 0.1136, 0.0916, 0.1517, 0.1280]
MBERT_STD    = [0.0212, 0.0088, 0.0136, 0.0219, 0.0061]
XLMR_STD     = [0.0109, 0.0065, 0.0129, 0.0091, 0.0115]
CHANCE       = [0.009,  0.0101, 0.0103, 0.0111, 0.0105]   # per-partition 1/n_radicals
SCRAMBLE_MB  = [0.038,  0.0508, 0.0447, 0.0486, 0.0465]
SCRAMBLE_XL  = [0.0394, 0.0500, 0.0419, 0.0493, 0.0601]

# Panel B: concept erasure absolute COMET *drops* (positive = worse)
# Conditions: embed(layer 0), layer 1, layer 6/mid, all layers
CE_LABELS  = ['Embed\n(layer 0)', 'Layer 1', 'Layer 6', 'All\nlayers']
OPUS_DROP  = [0.652, 0.025, 0.356, 0.684]   # abs(delta COMET)
NLLB_DROP  = [0.066, 0.094, 0.586, 0.619]


# ── Style ─────────────────────────────────────────────────────────────────────
MBERT_COLOR = '#2166ac'    # blue
XLMR_COLOR  = '#74add1'    # lighter blue
OPUS_COLOR  = '#d73027'    # red
NLLB_COLOR  = '#fdae61'    # orange

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.8,
    'xtick.major.size': 3,
    'ytick.major.size': 3,
})


# ── Figure ────────────────────────────────────────────────────────────────────
fig, (ax_a, ax_b) = plt.subplots(
    1, 2, figsize=(7.0, 2.8),
    gridspec_kw={'width_ratios': [3, 2], 'wspace': 0.38}
)

n = len(PARTITIONS)
x = np.arange(n)
W = 0.36   # bar width


# ── Panel A ───────────────────────────────────────────────────────────────────
bars_m = ax_a.bar(x - W/2, MBERT_MULT, W, color=MBERT_COLOR, label='mBERT', zorder=2)
bars_x = ax_a.bar(x + W/2, XLMR_MULT,  W, color=XLMR_COLOR,  label='XLM-R-L', zorder=2)

ax_a.axhline(1, color='black', linewidth=1.0, linestyle='--', zorder=1, label='Chance (1×)')

# Light background on the two "unseen" columns
for i in [2, 4]:
    ax_a.axvspan(i - 0.5, i + 0.5, color='#f0f0f0', zorder=0, linewidth=0)

# Annotate the "unseen" bracket
ax_a.annotate('', xy=(4.45, -2.8), xytext=(1.55, -2.8),
               xycoords=('data', 'axes points'),
               textcoords=('data', 'axes points'),
               annotation_clip=False,
               arrowprops=dict(arrowstyle='-', color='#888', lw=0.8))

ax_a.set_xticks(x)
ax_a.set_xticklabels(PARTITIONS, fontsize=7.5)
ax_a.set_ylabel('Probe accuracy (× chance)', fontsize=8)
ax_a.set_ylim(0, 18)
ax_a.set_yticks([1, 4, 7, 10, 13, 16])
ax_a.yaxis.set_tick_params(labelsize=7.5)
ax_a.set_title('(a) Cross-script radical probe', fontsize=8.5, fontweight='bold', pad=4)
ax_a.legend(fontsize=7.5, framealpha=0.9, loc='upper right')
ax_a.grid(axis='y', linewidth=0.4, alpha=0.6, zorder=0)

# Value labels on top of bars
for bar in list(bars_m) + list(bars_x):
    h = bar.get_height()
    ax_a.text(bar.get_x() + bar.get_width()/2, h + 0.3, f'{int(h)}×',
              ha='center', va='bottom', fontsize=6.5, color='#333')


# ── Panel B ───────────────────────────────────────────────────────────────────
m = len(CE_LABELS)
y = np.arange(m)

bars_o = ax_b.bar(y - W/2, OPUS_DROP, W, color=OPUS_COLOR, label='opus-mt (6L)', zorder=2)
bars_n = ax_b.bar(y + W/2, NLLB_DROP, W, color=NLLB_COLOR, label='NLLB-600M (12L)', zorder=2)

ax_b.set_xticks(y)
ax_b.set_xticklabels(CE_LABELS, fontsize=7.5)
ax_b.set_ylabel('COMET drop (↑ = more damage)', fontsize=8)
ax_b.set_ylim(0, 0.80)
ax_b.yaxis.set_tick_params(labelsize=7.5)
ax_b.set_title('(b) Concept erasure causal test', fontsize=8.5, fontweight='bold', pad=4)
ax_b.legend(fontsize=7.5, framealpha=0.9, loc='lower right')
ax_b.grid(axis='y', linewidth=0.4, alpha=0.6, zorder=0)

# Value labels
for bar in list(bars_o) + list(bars_n):
    h = bar.get_height()
    ax_b.text(bar.get_x() + bar.get_width()/2, h + 0.012, f'{h:.2f}',
              ha='center', va='bottom', fontsize=6.0, color='#333')

# Bracket annotation: opus-mt concentrates damage at embedding
ax_b.annotate('opus-mt:\nfront-loaded', xy=(0 - W/2, 0.652), xytext=(0 - W/2 - 0.55, 0.74),
               fontsize=5.5, color=OPUS_COLOR, ha='center', va='bottom',
               arrowprops=dict(arrowstyle='->', color=OPUS_COLOR, lw=0.7, shrinkA=2, shrinkB=2))
ax_b.annotate('NLLB:\ndistributed', xy=(2 + W/2, 0.586), xytext=(2 + W/2 + 0.48, 0.72),
               fontsize=5.5, color='#b35900', ha='center', va='bottom',
               arrowprops=dict(arrowstyle='->', color='#b35900', lw=0.7, shrinkA=2, shrinkB=2))

plt.savefig(FIG_DIR / 'combined_figure.pdf', bbox_inches='tight', dpi=200)
plt.savefig(FIG_DIR / 'combined_figure.png', bbox_inches='tight', dpi=200)
print(f"Saved figures/combined_figure.{{pdf,png}}")
plt.close()
