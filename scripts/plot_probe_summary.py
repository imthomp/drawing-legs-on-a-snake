"""
plot_probe_summary.py — 3-panel combined figure: layer probe + freq control + generalist.

Reads:
  results/probing/probe_layers_results.csv
  results/probing/frequency_control_results.csv
  results/probing/generalist_probe_results.csv

Writes:
  latex/figures/probe_layers_plot.pdf   (replaces existing single-panel layers plot)
  latex/figures/probe_layers_plot.png
  latex/figures/probe_summary.pdf       (kept for reference)
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAYERS_CSV  = os.path.join(PROJECT_DIR, 'results/probing/probe_layers_results.csv')
FREQ_CSV    = os.path.join(PROJECT_DIR, 'results/probing/frequency_control_results.csv')
GEN_CSV     = os.path.join(PROJECT_DIR, 'results/probing/generalist_probe_results.csv')
OUT_DIR     = os.path.join(PROJECT_DIR, 'latex/figures')
os.makedirs(OUT_DIR, exist_ok=True)

# ── Load data ──────────────────────────────────────────────────────────────────

layers_df = pd.read_csv(LAYERS_CSV)
freq_df   = pd.read_csv(FREQ_CSV)
gen_df    = pd.read_csv(GEN_CSV)

chance = 0.0049

freq_rows = freq_df[freq_df['analysis'] == 'full'][['model', 'probe_acc', 'probe_std']].rename(
    columns={'probe_acc': 'full_acc', 'probe_std': 'full_std'})
fo_rows   = freq_df[freq_df['analysis'] == 'freq_only'][['model', 'probe_acc', 'probe_std']].rename(
    columns={'probe_acc': 'fo_acc', 'probe_std': 'fo_std'})
fc = freq_rows.merge(fo_rows, on='model')
fc['label'] = fc['model'].map({'opus-mt': 'opus-mt', 'nllb-600M': 'NLLB-600M'})
gen_df['label'] = gen_df['model']

# ── Style ──────────────────────────────────────────────────────────────────────

OPUS_COLOR  = '#2166ac'
NLLB_COLOR  = '#d6604d'
FULL_COLOR  = '#2166ac'
FO_COLOR    = '#92c5de'
PROBE_COLOR = '#d6604d'
SCRAM_COLOR = '#f4a582'
CHANCE_COL  = '#555555'

plt.rcParams.update({
    'font.family':    'serif',
    'font.size':      7,
    'axes.labelsize': 7,
    'axes.titlesize': 7.5,
    'xtick.labelsize': 6.5,
    'ytick.labelsize': 6.5,
    'legend.fontsize': 6,
})

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(6.8, 1.85))

# ── Panel (a): Encoder layers ──────────────────────────────────────────────────

colors = {'opus-mt': OPUS_COLOR, 'nllb-600M': NLLB_COLOR}
labels = {'opus-mt': 'opus-mt', 'nllb-600M': 'NLLB-600M'}
for model, grp in layers_df.groupby('model'):
    ax1.plot(grp['layer_idx'], grp['probe_acc'] * 100, marker='o', markersize=3,
             linewidth=1.2, color=colors[model], label=labels[model])
ax1.axhline(chance * 100, color=CHANCE_COL, linewidth=0.9, linestyle='--')
ax1.set_xlabel('Layer (0 = embed)')
ax1.set_ylabel('Probe accuracy (%)')
ax1.set_title('(a) By encoder layer')
ax1.legend(loc='lower right', framealpha=0.9, edgecolor='none')
ax1.spines[['top', 'right']].set_visible(False)

# ── Panel (b): Frequency control ──────────────────────────────────────────────

models  = fc['label'].tolist()
x       = np.arange(len(models))
w       = 0.33

ax2.bar(x - w/2, fc['full_acc'] * 100, w, color=FULL_COLOR, label='Full repr.',
        yerr=fc['full_std']*100, capsize=2.5, error_kw={'linewidth': 0.8})
ax2.bar(x + w/2, fc['fo_acc'] * 100, w, color=FO_COLOR, label='Freq-only',
        yerr=fc['fo_std']*100, capsize=2.5, error_kw={'linewidth': 0.8})
ax2.axhline(chance * 100, color=CHANCE_COL, linewidth=0.9, linestyle='--')
ax2.set_xticks(x); ax2.set_xticklabels(models)
ax2.set_ylabel('Probe accuracy (%)')
ax2.set_title('(b) Frequency control')
ax2.set_ylim(0, 24)
ax2.legend(loc='upper right', framealpha=0.9, edgecolor='none')
ax2.spines[['top', 'right']].set_visible(False)

# ── Panel (c): Generalist MLMs ─────────────────────────────────────────────────

models2   = gen_df['label'].tolist()
x2        = np.arange(len(models2))
tick_lbls = [m.replace('XLM-R-L', 'XLM-R').replace('mDeBERTa', 'mDeBERTa') for m in models2]

ax3.bar(x2 - w/2, gen_df['probe_acc'] * 100, w, color=PROBE_COLOR, label='Probe',
        yerr=gen_df['probe_std']*100, capsize=2.5, error_kw={'linewidth': 0.8})
ax3.bar(x2 + w/2, gen_df['scrambled_acc'] * 100, w, color=SCRAM_COLOR, label='Scrambled',
        yerr=gen_df['scrambled_std']*100, capsize=2.5, error_kw={'linewidth': 0.8})
ax3.axhline(chance * 100, color=CHANCE_COL, linewidth=0.9, linestyle='--')
ax3.set_xticks(x2)
ax3.set_xticklabels(tick_lbls, rotation=20, ha='right', fontsize=6)
ax3.set_ylabel('Probe accuracy (%)')
ax3.set_title('(c) Generalist MLMs')
ax3.set_ylim(0, 24)
ax3.legend(loc='upper right', framealpha=0.9, edgecolor='none')
ax3.spines[['top', 'right']].set_visible(False)

fig.tight_layout(pad=0.4)

for stem, ext in [('probe_layers_plot', 'pdf'), ('probe_layers_plot', 'png'),
                   ('probe_summary', 'pdf'), ('probe_summary', 'png')]:
    out = os.path.join(OUT_DIR, f'{stem}.{ext}')
    fig.savefig(out, dpi=200, bbox_inches='tight')
    print(f'Saved {out}')

plt.close()
