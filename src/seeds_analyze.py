"""seeds_analyze.py — Pre-registered readings of s (notes/prereg_seeds.md), written before any seed output.
Seeds 0 (existing runs), 1, 2. Confirmation cells (NLLB-600M / 3.3B x _s3/_s4, items _zsteach<sp>[r<seed>]_<m>) and
pilot cells (_s1/_s2, items _zsinfo<sp>[r<seed>]_<m>). Per judge: pooled recovered share (sum of gains over the mean row
/ sum of full50 gains over 4 cells); point = mean over seeds of the per-seed pooled share. Seed-aware 95% CI: each
resample draws, independently per (cell, training run), one of the 3 seeds with replacement (mean row and prior share
the zero-data run), then one shared character draw for all cells (multinomial weights over the union of clusters, as
recovered_ci.joint_resamples). Readings s1-s4 as pre-registered. Writes results/seeds.json.
Usage: PYTHONPATH=src python src/seeds_analyze.py"""
import json
from pathlib import Path

import numpy as np

from recovered_ci import B, JUDGES, ci

ROOT = Path(__file__).resolve().parent.parent
MODELS, SEEDS = ['nllb-600M', 'nllb-3.3B'], [0, 1, 2]
RUN = {'mean': 'zs', 'gm_full_ctx_py': 'zs', 'full50': 'few50', 'synth10_prior': 'synth10_prior', 'synth20_prior': 'synth20_prior',
       'synth10_mean': 'synth10_mean', 'def10_mean': 'def10_mean'}
SETS = {'confirmation': (['_s3', '_s4'], '_zsteach', ['mean', 'gm_full_ctx_py', 'full50', 'synth10_prior', 'synth20_prior']),
        'pilot': (['_s1', '_s2'], '_zsinfo', ['mean', 'gm_full_ctx_py', 'full50', 'synth10_mean', 'def10_mean'])}


def load(path, systems):
    """({system: 0/1 array by idx}, cluster label per idx (first marked character), sources by idx)."""
    by = {}
    for line in open(path, encoding='utf-8'):
        it = json.loads(line)
        if it['system'] in systems:
            d = by.setdefault(it['idx'], {'_src': it['src']})
            d[it['system']] = float(it['p_yes'] > .5)
    idx = sorted(by)
    import re
    return ({s: np.array([by[i][s] for i in idx]) for s in systems},
            [(re.findall(r'【(.)', by[i]['_src']) or ['?'])[0] for i in idx], [by[i]['_src'] for i in idx])


def cells_for(name, jt, seeds=SEEDS):
    sps, tag, systems = SETS[name]
    out = []
    for m in MODELS:
        for sp in sps:
            per = []
            for r in seeds:
                s = sp + (f'r{r}' if r else '')
                per.append(load(ROOT / 'results' / f'llm_word_judge_items{tag}{s}_{m}{jt}.jsonl', systems))
            assert all(p[2] == per[0][2] for p in per), f'sentences differ across seeds {m}{sp}'
            out.append({'ok': [p[0] for p in per], 'clusters': per[0][1]})
    return out


def pooled_share(rates, v):
    """rates: list over cells of {system: rate (scalar or array)}."""
    return sum(r[v] - r['mean'] for r in rates) / sum(r['full50'] - r['mean'] for r in rates)


def seed_aware(cells, systems, rng, n=B):
    """List over cells of {system: array of n resampled rates} with seed and character resampling."""
    keys = sorted(set().union(*[set(c['clusters']) for c in cells]))
    pos = {k: i for i, k in enumerate(keys)}
    W = rng.multinomial(len(keys), np.full(len(keys), 1 / len(keys)), size=n).astype(float)
    runs = sorted({RUN[s] for s in systems})
    out = []
    for c in cells:
        cl = np.asarray(c['clusters']); labels = sorted(set(cl.tolist()))
        Wg = W[:, [pos[k] for k in labels]]
        den = Wg @ np.array([np.sum(cl == k) for k in labels])
        pick = {u: rng.integers(0, len(c['ok']), n) for u in runs}
        res = {}
        for s in systems:
            num = np.stack([Wg @ np.array([ok[s][cl == k].sum() for k in labels]) for ok in c['ok']], 1)  # n x seeds
            res[s] = num[np.arange(n), pick[RUN[s]]] / den
        out.append(res)
    return out


def summarize(cells, systems, arms, contrasts, rng):
    per_seed = [{v: float(pooled_share([{s: ok[i][s].mean() for s in systems} for ok in [c['ok'] for c in cells]], v)) for v in arms}
                for i in range(len(cells[0]['ok']))]
    rs = seed_aware(cells, systems, rng)
    out = {'per_seed': per_seed}
    for v in arms:
        out[f'share_{v}'] = {'point': float(np.mean([p[v] for p in per_seed])), 'ci': ci(pooled_share(rs, v))}
    for a, b in contrasts:
        out[f'{a}-{b}'] = {'point': float(np.mean([p[a] - p[b] for p in per_seed])), 'ci': ci(pooled_share(rs, a) - pooled_share(rs, b))}
    out['seed_sd'] = {f'{c_i}': {s: float(np.std([ok[s].mean() for ok in c['ok']], ddof=1)) for s in systems} for c_i, c in enumerate(cells)}
    return out


def readings(R):
    js = list(R)
    return {'s1_three_quarters': all(0.65 <= R[j]['confirmation']['share_synth10_prior']['point'] <= 0.85 for j in js),
            's2_ten_beats_twenty': all(R[j]['confirmation']['synth10_prior-synth20_prior']['ci'][0] > 0 for j in js),
            's3_usage_beats_definitions': all(R[j]['pilot']['synth10_mean-def10_mean']['ci'][0] > 0 for j in js),
            's4_usage_beats_prior': all(R[j]['confirmation']['synth10_prior-gm_full_ctx_py']['ci'][0] > 0 for j in js)}


def main():
    R = {}
    for j, jt in JUDGES.items():
        conf = cells_for('confirmation', jt); pil = cells_for('pilot', jt)
        R[j] = {'confirmation': summarize(conf, SETS['confirmation'][2], ['gm_full_ctx_py', 'synth10_prior', 'synth20_prior'],
                                          [('synth10_prior', 'synth20_prior'), ('synth10_prior', 'gm_full_ctx_py')], np.random.default_rng(0)),
                'pilot': summarize(pil, SETS['pilot'][2], ['gm_full_ctx_py', 'synth10_mean', 'def10_mean'],
                                   [('synth10_mean', 'def10_mean')], np.random.default_rng(0))}
    out = {'judges': R} | readings(R)
    json.dump(out, open(ROOT / 'results' / 'seeds.json', 'w'), indent=1)
    for j in R:
        for k, v in R[j].items():
            print(j, k, {a: (round(x['point'], 3), [round(y, 3) for y in x['ci']]) for a, x in v.items() if isinstance(x, dict) and 'ci' in x})
    print({k: out[k] for k in out if k.startswith('s')})


if __name__ == '__main__':
    main()
