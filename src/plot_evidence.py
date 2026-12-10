"""plot_evidence.py — Main-text figure: what teaches a new row without parallel data. Pooled recovered share of the
full-data reading gain (4 pilot cells, NLLB-600M and NLLB-3.3B on two splits) for every condition of the
information-matching experiment and its follow-ups, under both judges, with character-clustered 95% CIs.
Colour = kind of evidence (meaning blue, use orange; the same slots as read_write.pdf); marker = judge.
0 = the mean-initialized row (where every form prior lands, Section 5.1); 100 = every real pair.
Reads results/coverage_matched.json, followup_abc.json, followup_a2.json, followup_focus.json.
Output: latex/figures/evidence.pdf (+ .png). Usage: python src/plot_evidence.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / 'results'
MEANING, USE, REAL, INK, MUTED = '#257de0', '#f47230', '#00b894', '#0b0b0b', '#52514e'  # validated slots (dataviz palette)
# (key, source, label, colour), top to bottom
ROWS = [('gm_full_ctx_py', 'cm', 'dictionary prior (init.)', MEANING),
        ('def10_mean', 'cm', 'definitions', MEANING),
        ('defsent10_mean', 'abc', 'definitional sentences', MEANING),
        ('defsentnp10_mean', 'a2', '... no pinyin', MEANING),
        ('focus_bert', 'focus', 'monolingual (FOCUS)', USE),
        ('synth10_mean', 'cm', '10 examples', USE),
        ('nodict10_mean', 'cm', '... no dictionary', USE),
        ('gsynth10_mean', 'abc', '... Gemma-4 teacher', USE)]
JUDGES = [('qwen', 'o', 'Qwen', -0.17), ('gemma', 'D', 'Gemma', 0.17)]


def share(key, src, judge):
    """(point, lo, hi) of the pooled recovered share, in percent."""
    if src == 'cm':
        x = json.load(open(R / 'coverage_matched.json'))[judge]['all']['shares'][key]
        p, (lo, hi) = x['point'], x['ci']
    else:
        f = {'abc': 'followup_abc.json', 'a2': 'followup_a2.json', 'focus': 'followup_focus.json'}[src]
        d = json.load(open(R / f))['judges'][judge]
        p, (lo, hi) = d['point'][key], d['ci'][key]
    return 100 * p, 100 * lo, 100 * hi


def main():
    plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.spines.left': False, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                         'xtick.color': MUTED, 'ytick.color': INK})
    fig, ax = plt.subplots(figsize=(3.03, 2.35))
    ax.grid(axis='x', color='#e4e3df', lw=0.5)
    ax.set_axisbelow(True)
    for x, lab in [(0, 'mean row'), (100, 'every real pair')]:
        ax.axvline(x, color=MUTED if x == 0 else REAL, lw=1, ls='--', zorder=1)
        ax.text(x + 2 if x == 0 else x - 2, -0.72, lab, ha='left' if x == 0 else 'right', va='top', fontsize=7, color=INK)
    for i, (key, src, _, c) in enumerate(ROWS):
        for judge, mk, _, dy in JUDGES:
            p, lo, hi = share(key, src, judge)
            ax.plot([lo, hi], [i + dy, i + dy], color=c, lw=1.2, alpha=0.55, zorder=2)
            ax.scatter([p], [i + dy], color=c if mk == 'o' else '#ffffff', edgecolors=c, marker=mk, s=20 if mk == 'o' else 14,
                       linewidths=1.1, zorder=3)
    ax.axhline(3.5, color='#c9c8c3', lw=0.6)
    ax.set_yticks(range(len(ROWS)), [r[2] for r in ROWS], fontsize=7)
    ax.tick_params(axis='y', length=0, pad=2)
    ax.set_ylim(len(ROWS) - 0.4, -1.1)
    ax.set_xlim(-6, 128)
    ax.set_xticks([0, 25, 50, 75, 100, 125])
    ax.tick_params(axis='x', labelsize=7)
    ax.set_xlabel('Full-data reading gain recovered (%)', fontsize=7.5)
    handles = [ax.scatter([], [], color=MUTED if mk == 'o' else '#ffffff', edgecolors=MUTED, marker=mk, s=16, linewidths=1.1, label=lab)
               for _, mk, lab, _ in JUDGES]
    handles += [plt.Line2D([], [], color=c, lw=3, label=lab) for c, lab in [(MEANING, 'meaning'), (USE, 'use')]]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=7, frameon=False,
               handletextpad=0.3, columnspacing=1.4, handlelength=1.2, borderaxespad=0.1)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.93))
    out = ROOT / 'latex' / 'figures' / 'evidence'
    fig.savefig(f'{out}.pdf')
    fig.savefig(f'{out}.png', dpi=200)
    print('wrote', out)


if __name__ == '__main__':
    main()
