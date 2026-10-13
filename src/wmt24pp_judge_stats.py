"""wmt24pp_judge_stats.py — WMT24++ judged-correct comparisons within model: each NLLB fix vs the same model untouched,
and Qwen2.5-7B vs each untouched NLLB (paired sentence bootstrap, SE-based p, Holm over the family). judge_extra.py
compared every system to NLLB-3.3B untouched only. Reads results/judge_extra_items.jsonl; writes
results/wmt24pp_judge_stats.csv"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
it = pd.DataFrame([json.loads(l) for l in open(ROOT / 'results' / 'judge_extra_items.jsonl')])
it = it[it.set == 'wmt24pp']; it['ok'] = (it.p_yes > .5).astype(float)
W = it.pivot(index='idx', columns='system', values='ok')
bi = np.random.default_rng(0).integers(0, len(W), (10_000, len(W)))
pairs = [('nllb-600M|new_embeddings', 'nllb-600M|untouched'), ('nllb-3.3B|new_embeddings', 'nllb-3.3B|untouched'),
         ('qwen2.5-7b|zero-shot', 'nllb-600M|new_embeddings'), ('qwen2.5-7b|zero-shot', 'nllb-3.3B|new_embeddings')]
rows = []
for a, b in pairs:
    d = (W[a] - W[b]).values; bm = d[bi].mean(1)
    rows.append(dict(a=a, b=b, n=len(d), delta=d.mean(), p=2 * norm.sf(abs(d.mean()) / bm.std(ddof=1))))
f = pd.DataFrame(rows); o = np.argsort(f.p.values); adj = np.empty(len(f)); run = 0
for r, i in enumerate(o):
    run = max(run, min(1, (len(f) - r) * f.p.values[i])); adj[i] = run
f['p_holm'] = adj; f.to_csv(ROOT / 'results' / 'wmt24pp_judge_stats.csv', index=False); print(f.round(4).to_string())
