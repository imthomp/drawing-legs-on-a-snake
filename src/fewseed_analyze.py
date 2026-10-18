"""fewseed_analyze.py — Does the small structure benefit at one or two pairs replicate across seeds? For n = 1, 2 and
inits radical / pred_struct vs mean at the same n and seed: per-seed difference in judged-correct sentences (seed 0 from
the original few-shot judge items, seeds 1-2 from the new runs with fresh pair samples), and the seed-averaged difference
with a character-clustered bootstrap CI. Both judges. Output: results/fewseed.csv"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / 'results'
rng = np.random.default_rng(0)
rows = []
for judge, suf in [('qwen', ''), ('gemma', '_gemma-2-27b-it')]:
    for m in ['nllb-600M', 'nllb-3.3B']:
        f0 = R / f'llm_word_judge_items_few_{m}{suf}.jsonl'
        f1 = R / f'llm_word_judge_items_fewseed_{m}{suf}.jsonl'
        if not f1.exists(): continue
        d1 = pd.DataFrame([json.loads(l) for l in open(f1)])
        parts = [d1]
        if f0.exists():
            d0 = pd.DataFrame([json.loads(l) for l in open(f0)])
            d0 = d0[d0.system.isin([f'few{n}_{v}' for n in [1, 2] for v in ['mean', 'radical', 'pred_struct']])].copy()
            d0['system'] = d0.system + '_ps0'; parts.append(d0)
        d = pd.concat(parts); d['ok'] = (d.p_yes > .5).astype(float)
        W = d.pivot(index='idx', columns='system', values='ok')
        key = d.drop_duplicates('idx').set_index('idx').src.map(lambda s: re.findall(r'【(.)', s)[0]).loc[W.index].values
        groups = pd.Series(np.arange(len(W))).groupby(key).apply(list).tolist(); B = rng.integers(0, len(groups), (5000, len(groups)))
        seeds = sorted({int(c.split('_ps')[1]) for c in W.columns})
        for n in [1, 2]:
            for v in ['radical', 'pred_struct']:
                per = {}
                for s in seeds:
                    a, b = f'few{n}_{v}_ps{s}', f'few{n}_mean_ps{s}'
                    if a in W and b in W: per[s] = (W[a] - W[b]).values
                if not per: continue
                avg = np.mean(list(per.values()), axis=0)
                gs = np.array([avg[g].sum() for g in groups]); gc = np.array([len(g) for g in groups])
                cb = gs[B].sum(1) / gc[B].sum(1)
                rows.append(dict(judge=judge, model=m, n_pairs=n, init=v, seeds=len(per), **{f'delta_s{s}': x.mean() for s, x in per.items()},
                                 delta_avg=avg.mean(), ci_lo=np.percentile(cb, 2.5), ci_hi=np.percentile(cb, 97.5),
                                 p=float(min(1, 2 * min((cb <= 0).mean(), (cb >= 0).mean())))))
out = pd.DataFrame(rows); out.to_csv(R / 'fewseed.csv', index=False); print(out.round(3).to_string(index=False))
