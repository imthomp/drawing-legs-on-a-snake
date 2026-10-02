"""
plot_v2_figures.py — Figures for paper v2, drawn only from corrected result files.
  latex/figures/v2_decomp.pdf   ΔCOMET vs train size per representation (results/v8_stats.csv)
  latex/figures/v2_erasure.pdf  COMET under radical / random / shuffled-probe erasure (results/concept_erasure_v2)
  latex/figures/v2_unk.pdf      trained <unk>-character embeddings, COMET vs step (results/unk_train*)
Palette: reference categorical slots in fixed order (validated light-mode; markers + direct labels as relief).
"""
import glob
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R, OUT = ROOT / 'results', ROOT / 'latex' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
SLOT = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#4a3aa7', '#e34948']
MARK = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e6e5e1'
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                     'legend.frameon': False, 'lines.linewidth': 1.5, 'lines.markersize': 4.5,
                     'pdf.fonttype': 42})
MODELS = [('nllb-600M', 'NLLB-600M'), ('opus-mt', 'opus-mt')]


def label_ends(ax, x, items, min_gap):
    """Direct labels at line ends, nudged apart vertically (data units) to avoid collisions."""
    items = sorted(items, key=lambda t: t[0])
    placed = []
    for y, text in items:
        yy = y if not placed or y - placed[-1] >= min_gap else placed[-1] + min_gap
        placed.append(yy)
        ax.annotate(text, (x, y), xytext=(x + 0.12, yy), textcoords='data', va='center', fontsize=7, color=INK)


def fig_decomp():
    v = pd.read_csv(R / 'v8_stats.csv')
    v = v[v.split == 'test']
    sizes = sorted(v.train_size.unique())
    xs = range(len(sizes))
    rows = [(['radicals', 'cangjie', 'wubi', 'pinyin', 'byte', 'random_index'], 'Character replacement'),
            (['morphemes', 'sentencepiece', 'selective_radicals'], 'Segmentation / selective')]
    names = {'radicals': 'radicals', 'cangjie': 'Cangjie', 'wubi': 'Wubi', 'pinyin': 'pinyin', 'byte': 'byte',
             'random_index': 'random index', 'morphemes': 'morphemes', 'sentencepiece': 'SentencePiece',
             'selective_radicals': 'selective radicals'}
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 3.9), sharex=True)
    for c, (m, mlab) in enumerate(MODELS):
        for r, (reps, rlab) in enumerate(rows):
            ax = axes[r, c]
            ax.axhline(0, color=MUTED, lw=0.8, ls='--')
            ends = []
            for i, rep in enumerate(reps):
                s = v[(v.model == m) & (v.rep == rep)].set_index('train_size').reindex(sizes)
                ax.plot(xs, s.d_comet, color=SLOT[i], marker=MARK[i], label=names[rep])
                ax.fill_between(xs, s.d_comet_lo, s.d_comet_hi, color=SLOT[i], alpha=0.12, lw=0)
                ends.append((s.d_comet.iloc[-1], names[rep]))
            if r == 1:
                lo, hi = ax.get_ylim()
                label_ends(ax, len(sizes) - 1, ends, 0.07 * (hi - lo))
            ax.set_title(f'{mlab} — {rlab}', fontsize=8, color=INK, loc='left')
            ax.set_xticks(list(xs), [('0 (zero-shot)' if s == 0 else f'{s:,}') for s in sizes])
            if r == 1:
                ax.set_xlabel('Fine-tuning pairs')
                ax.set_xlim(-0.2, len(sizes) - 1 + 1.4)
    fig.supylabel('ΔCOMET vs. raw characters (95% CI shaded)', fontsize=8, color=INK)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=6, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, 1.0), handlelength=1.8)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / 'v2_decomp.pdf')
    fig.savefig(OUT / 'v2_decomp.png', dpi=200)


def fig_erasure():
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.1), sharey=True)
    for ax, (m, mlab) in zip(axes, [('opus-mt', 'opus-mt (6 layers)'), ('nllb-600M', 'NLLB-600M (12 layers)')]):
        d = pd.read_csv(R / 'concept_erasure_v2' / f'{m}_results.csv')
        base = d[d.condition == 'baseline'].comet.iloc[0]
        pts = [p for p in d.point.unique() if p not in ('none', 'all')]
        xl = [p.replace('in', 'L') if p != 'final' else 'out' for p in pts]
        ax.axhline(base, color=MUTED, lw=0.8, ls='--')
        ax.annotate('no erasure', (len(pts) - 1, base), xytext=(0, 3), textcoords='offset points', ha='right', fontsize=6.5, color=MUTED)
        for i, (cond, lab) in enumerate([('radical', 'radical-probe subspace'), ('scrambled', 'shuffled-label-probe subspace'), ('random', 'random subspace')]):
            s = d[d.condition == cond].set_index('point').reindex(pts).comet
            ax.plot(range(len(pts)), s, color=SLOT[i], marker=MARK[i], label=lab)
        ax.set_xticks(range(len(pts)), xl, fontsize=6.5)
        ax.set_title(mlab, fontsize=8, color=INK, loc='left')
    fig.supxlabel('Erased hidden state (L$k$ = input to encoder layer $k$; out = encoder output)', fontsize=8, color=INK)
    axes[0].set_ylabel('COMET')
    axes[1].legend(fontsize=6.5, loc='lower left')
    fig.tight_layout()
    fig.savefig(OUT / 'v2_erasure.pdf')
    fig.savefig(OUT / 'v2_erasure.png', dpi=200)


def fig_unk():
    d = pd.concat([pd.read_csv(f) for f in glob.glob(str(R / 'unk_train_k50' / '*_results.csv'))])
    u = pd.read_csv(R / 'unk_train' / 'unk_results.csv')
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.4))
    conds = [('random', 'random init'), ('mean_cjk', 'mean-of-characters init'),
             ('comp_nbrs', 'component-neighbour init'), ('comp_phon', 'component+pronunciation init')]
    for ax, (ev, lab) in zip(axes, [('newstest_affected', 'newstest, affected sentences'),
                                    ('unseen_affected', 'rare-character set, affected sentences')]):
        b = u[u['eval'] == ev].comet.iloc[0]
        ax.axhline(b, color=MUTED, lw=0.8, ls='--')
        ax.annotate('<unk> (no new embeddings)', (30.7, b), xytext=(0, -9), textcoords='offset points', ha='right', fontsize=6.5, color=MUTED)
        for i, (c, cl) in enumerate(conds):
            s = d[(d['init'] == c) & (d['eval'] == ev)].sort_values('step')
            ax.plot(s.step / 1000, s.comet, color=SLOT[i], marker=MARK[i], label=cl)
        ax.set_title(lab, fontsize=8, color=INK, loc='left')
    fig.supxlabel('Training steps (thousands); model frozen, only the new embedding rows are trained', fontsize=8, color=INK)
    axes[0].set_ylabel('COMET')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(OUT / 'v2_unk.pdf')
    fig.savefig(OUT / 'v2_unk.png', dpi=200)


if __name__ == '__main__':
    fig_decomp(); fig_erasure(); fig_unk()
    print('figures written to', OUT)
