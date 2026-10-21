"""plot_fewshot.py — Few-shot figure: sentences judged correct (LLM judge) vs mined pairs per held-out character, for
the mean, static gloss + pinyin (2:1) and radical initializations. Panels: NLLB-600M / NLLB-3.3B x name-only
sentences / other sentences. Prior markers filled: Holm p<.05 vs mean at the same n (mean always filled). Reads results/fewshot_judge.csv.
Output: latex/figures/fewshot_judge.pdf (+ .png)"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
F = pd.read_csv(ROOT / 'results' / 'fewshot_judge.csv')
NS = sorted(F.n.unique()); X = {n: k for k, n in enumerate(NS)}
SER = [('mean', 'mean', '#2a78d6', 'o', '-'), ('gloss_mapped2_pinyin1', 'static gloss + pinyin', '#eb6834', 's', '-'),
       ('radical', 'radical', '#1baf7a', '^', '--')]
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#52514e', 'axes.labelcolor': '#0b0b0b', 'xtick.color': '#52514e', 'ytick.color': '#52514e'})
fig, axes = plt.subplots(2, 2, figsize=(3.3, 3.0), sharex=True)
for i, (m, mn) in enumerate([('nllb-600M', 'NLLB-600M'), ('nllb-3.3B', 'NLLB-3.3B')]):
    for j, (sub, sn) in enumerate([('name_only', 'name-only'), ('other', 'other words')]):
        ax = axes[j, i]; ax.grid(axis='y', color='#e4e3df', lw=0.5); ax.set_axisbelow(True)
        for init, lab, c, mk, ls in SER:
            d = F[(F.model == m) & (F.init == init) & (F.subset == sub)].sort_values('n')
            if d.empty: continue
            x = [X[n] for n in d.n]; y = 100 * d.correct
            ax.plot(x, y, color=c, lw=1.5, ls=ls, zorder=2)
            sig = (d.p_holm.fillna(1).values < .05) | (init == 'mean')  # the reference series is drawn filled
            ax.scatter([a for a, s in zip(x, sig) if s], [b for b, s in zip(y, sig) if s], color=c, marker=mk, s=18, zorder=3,
                       edgecolors='#fcfcfb', linewidths=0.8)
            ax.scatter([a for a, s in zip(x, sig) if not s], [b for b, s in zip(y, sig) if not s], facecolors='#fcfcfb', edgecolors=c,
                       marker=mk, s=16, linewidths=1.0, zorder=3)
        if j == 0: ax.set_title(mn, fontsize=8, color='#0b0b0b')
        ax.set_xticks(range(len(NS))); ax.set_xticklabels(NS)
        ax.set_ylim(0, None)
        if i == 0: ax.set_ylabel(f'{sn}\njudged correct (%)', fontsize=7)
        if j == 1: ax.set_xlabel('pairs per character')
h = [plt.Line2D([], [], color=c, ls=ls, marker=mk, ms=4, label=lab) for _, lab, c, mk, ls in SER]
fig.legend(handles=h, loc='upper center', ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=0.6, w_pad=0.6)
for ext in ['pdf', 'png']:
    fig.savefig(ROOT / 'latex' / 'figures' / f'fewshot_judge.{ext}', dpi=200, bbox_inches='tight')
print('wrote latex/figures/fewshot_judge.pdf')
