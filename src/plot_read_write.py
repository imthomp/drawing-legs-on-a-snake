"""plot_read_write.py — Main-text figure: reading vs writing per kind of zero-data evidence, every arm trained the same
way (mean start, ten pairs per held-out character). x: pooled recovered share of the full-data reading gain (Qwen judge,
4 pilot cells, character-clustered 95% CI); y: recall of the held-out characters when translating English->Chinese
with rows trained into Chinese (mean over the 4 cells, bars = min-max over cells). The real-data point trains on every
real pair (reading share 1 by definition; writing from results/reviewer_writing.json few50).
Reads results/followup_a2.json, followup_abc.json, reviewer_information.json, writing_trained.json, reviewer_writing.json.
Output: latex/figures/read_write.pdf (+ .png). Usage: python src/plot_read_write.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / 'results'
DEF, USE, REAL = '#257de0', '#f47230', '#00b894'  # validated categorical slots 1-3 (dataviz palette)
ARMS = [('def10', 'def10_mean', 'definitions', DEF, 's'), ('defsent10', 'defsent10_mean', 'def. sentences', DEF, 's'),
        ('defsentnp10', 'defsentnp10_mean', 'def. sentences,\nno pinyin', DEF, 's'),
        ('synth10', 'synth10_mean', 'examples', USE, 'o'), ('nodict10', 'nodict10_mean', 'examples, no dict.', USE, 'o'),
        ('gsynth10', 'gsynth10_mean', 'examples, Gemma-4', USE, 'o')]


def reading():
    """{arm: (point, lo, hi)} under the Qwen judge, from the pre-registered analyses."""
    out = {}
    for f in ['reviewer_information.json', 'followup_abc.json', 'followup_a2.json']:
        d = json.load(open(R / f))
        q = d['pooled']['qwen'] if 'pooled' in d else d['judges']['qwen']['point']
        ci = d['judges']['qwen']['ci'] if 'judges' in d else {}
        for k, v in q.items():
            if k in ci:
                out[k] = (v, *ci[k])
            elif k not in out:
                out[k] = (v, None, None)
    return out


def main():
    rd = reading()
    wt = json.load(open(R / 'writing_trained.json'))['cells']
    rw = json.load(open(R / 'reviewer_writing.json'))['cells']
    plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#52514e', 'axes.labelcolor': '#0b0b0b', 'xtick.color': '#52514e', 'ytick.color': '#52514e'})
    fig, ax = plt.subplots(figsize=(3.03, 2.3))
    ax.grid(color='#e4e3df', lw=0.5); ax.set_axisbelow(True)
    pts = []
    for w_arm, r_arm, lab, c, mk in ARMS:
        ys = [100 * wt[cell][w_arm]['recall'] for cell in wt]
        x, lo, hi = rd[r_arm]
        pts.append((100 * x, sum(ys) / len(ys), min(ys), max(ys), lo and 100 * lo, hi and 100 * hi, lab, c, mk))
    ys = [100 * rw[cell]['few50']['recall'] for cell in rw]
    pts.append((100, sum(ys) / len(ys), min(ys), max(ys), None, None, 'every real pair', REAL, 'D'))
    for x, y, ylo, yhi, xlo, xhi, lab, c, mk in pts:
        ax.plot([x, x], [ylo, yhi], color=c, lw=1, zorder=2)
        if xlo is not None:
            ax.plot([xlo, xhi], [y, y], color=c, lw=1, alpha=0.5, zorder=2)
        ax.scatter([x], [y], color=c, marker=mk, s=28, zorder=3, edgecolors='#ffffff', linewidths=0.8)
    OFF = {'definitions': (-7, 4), 'def. sentences': (-4, 6), 'def. sentences,\nno pinyin': (4, -10), 'examples': (-6, 6),
           'examples, no dict.': (4, -9), 'examples, Gemma-4': (-6, 6), 'every real pair': (-6, -9)}
    for x, y, *_, lab, c, mk in pts:
        dx, dy = OFF[lab]
        ax.annotate(lab, (x, y), xytext=(dx, dy), textcoords='offset points', fontsize=7.5, color='#0b0b0b',
                    ha='left' if dx > 0 else 'right', va='center')
    ax.set_xlabel('Reading: share of the full-data gain (%)')
    ax.set_ylabel('Writing: recall (%)')
    ax.set_xlim(15, 125); ax.set_ylim(0, 36)
    fig.tight_layout(pad=0.3)
    out = ROOT / 'latex' / 'figures' / 'read_write'
    fig.savefig(f'{out}.pdf'); fig.savefig(f'{out}.png', dpi=200)
    print('wrote', out)


if __name__ == '__main__':
    main()
