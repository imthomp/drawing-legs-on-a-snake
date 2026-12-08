"""recovered_ci.py — Character-clustered 95% CIs for the recovered share (variant - mean) / (full50 - mean), per cell and
pooled, for the pilot (_s1/_s2) and the confirmation (_s3/_s4), both judges. Each sentence is assigned to its first
marked held-out character (as in the paper's other clustered statistics, cluster_bootstrap); characters are resampled with
replacement and the same draw is applied to every system, so the ratio is computed within one resample. Pooled: one
shared character draw for all cells (joint_resamples; cells share sentences and characters), then sum of gains over sum
of full-training gains. 4,000 resamples, seed 0.
Writes results/recovered_ci.json. Usage: PYTHONPATH=src python src/recovered_ci.py"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from cluster_bootstrap import cluster_groups

ROOT = Path(__file__).resolve().parent.parent
JUDGES = {'qwen': '', 'gemma': '_gemma-2-27b-it'}
B = 4000


def cell_resamples(ok, clusters, systems, n, rng):
    """{system: array of n resampled judged-correct rates}, all systems sharing one character-clustered draw."""
    groups = cluster_groups(clusters)
    counts = np.array([len(g) for g in groups])
    draw = rng.integers(0, len(groups), (n, len(groups)))
    den = counts[draw].sum(1)
    return {s: np.array([ok[s][g].sum() for g in groups])[draw].sum(1) / den for s in systems}


def joint_resamples(cells, systems, n, rng):
    """Resampled judged-correct rates for several cells from ONE shared character draw (cells share sentences and
    characters: both model sizes of a split, and splits overlap). Each character of the union of all cells' clusters gets
    a multinomial weight per resample; a cell's rate is the weighted sum of its clusters' correct counts over the weighted
    sum of their sizes. Returns [{system: array of n rates}] in cell order. cells: [(ok, cluster labels)]."""
    keys = sorted(set().union(*[set(cl) for _, cl in cells]))
    pos = {k: i for i, k in enumerate(keys)}
    W = rng.multinomial(len(keys), np.full(len(keys), 1 / len(keys)), size=n).astype(float)
    out = []
    for ok, cl in cells:
        cl = np.asarray(cl)
        labels = sorted(set(cl.tolist()))
        Wg = W[:, [pos[k] for k in labels]]
        den = Wg @ np.array([np.sum(cl == k) for k in labels])
        with np.errstate(divide='ignore', invalid='ignore'):
            out.append({s: (Wg @ np.array([ok[s][cl == k].sum() for k in labels])) / den for s in systems})
    return out


def share(rates, v):
    """Recovered share from (resampled) rates; NaN where full50 does not exceed mean."""
    den = rates['full50'] - rates['mean']
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(den != 0, (rates[v] - rates['mean']) / den, np.nan)


def load_cell(path):
    by = defaultdict(dict)
    for line in open(path, encoding='utf-8'):
        it = json.loads(line)
        by[it['idx']][it['system']] = float(it['p_yes'] > .5)
        by[it['idx']]['_c'] = (re.findall(r'【(.)', it['src']) or ['?'])[0]
    idx = sorted(by)
    systems = [s for s in by[idx[0]] if s != '_c']
    return {s: np.array([by[i][s] for i in idx]) for s in systems}, [by[i]['_c'] for i in idx]


def ci(x):
    x = x[~np.isnan(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def main():
    out = {}
    for run, splits in [('pilot', ['_s1', '_s2']), ('confirmation', ['_s3', '_s4']), ('all8', ['_s1', '_s2', '_s3', '_s4'])]:
        for j, jt in JUDGES.items():
            rng = np.random.default_rng(0)
            gains, fulls, res, cells = defaultdict(lambda: np.zeros(B)), np.zeros(B), {}, {}
            for m in ['nllb-600M', 'nllb-3.3B']:
                for sp in splits:
                    cells[f'{m}{sp}'] = load_cell(ROOT / 'results' / f'llm_word_judge_items_zsteach{sp}_{m}{jt}.jsonl')
            for name, (ok, cl) in cells.items():  # per-cell CIs: each cell resampled on its own
                systems = list(ok)
                r = cell_resamples(ok, cl, systems, B, rng)
                variants = [v for v in systems if v not in ('mean', 'full50')]
                res[name] = {v: dict(point=float(share({s: ok[s].mean() for s in systems}, v)), ci=ci(share(r, v))) for v in variants}
            common = set.intersection(*[set(c) for c in res.values()])
            joint = joint_resamples(list(cells.values()), ['mean', 'full50', *common], B, np.random.default_rng(0))
            for r in joint:  # pooled CIs: one shared character draw for all cells
                for v in common:
                    gains[v] = gains[v] + (r[v] - r['mean'])
                fulls = fulls + (r['full50'] - r['mean'])
            pooled = {v: ci(gains[v] / fulls) for v in common}
            rates = {name: {s_: float(ok[s_].mean()) for s_ in ok} for name, (ok, _) in cells.items()}
            mean_rates = {s_: float(np.mean([r[s_] for r in rates.values()])) for s_ in ['mean', 'full50', *common]}
            out[f'{run}|{j}'] = {'cells': res, 'pooled_ci': pooled, 'rates': rates, 'mean_rates': mean_rates}
            print(run, j, {v: [round(x, 3) for x in c] for v, c in pooled.items()}, flush=True)
    json.dump(out, open(ROOT / 'results' / 'recovered_ci.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
