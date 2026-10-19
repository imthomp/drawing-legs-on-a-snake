"""forget_analyze.py — Paper B pilot results: per setting and judge, sentences judged correct for each initialization of
the held-out (zero-data) forgotten characters, the difference from the mean init with a character-clustered bootstrap
95% CI (sentence -> its first held-out character), and the share of the mean-to-oracle gap each init closes.
Reads data/forget/<setting>/{judge*.csv,test.jsonl,meta.json}. Output: results/forget_pilot.csv"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(0)
rows = []
import re
WORD = re.compile(r'\b[^\W\d_]{3,}\b')
for st in ['zh-nllb', 'zh-madlad', 'zh-m2m', 'ja-nllb', 'de-nllb']:
    d = ROOT / 'data' / 'forget' / st
    if not (d / 'meta.json').exists(): continue
    meta = json.load(open(d / 'meta.json')); H = meta['H']; Hs = set(H)
    test = [json.loads(l) for l in open(d / 'test.jsonl', encoding='utf-8')]
    key = np.array([next(w for w in WORD.findall(x['zh_orig']) if w in Hs) if meta['lang'] == 'de' else next(c for c in x['zh_orig'] if c in Hs) for x in test])
    cos = json.load(open(d / 'inits_stats.json'))['cos_to_oracle'] if (d / 'inits_stats.json').exists() else {}
    for jf in sorted(d.glob('judge*.csv')):
        judge = 'qwen' if jf.stem == 'judge' else jf.stem.replace('judge_', '')
        J = pd.read_csv(jf); J['ok'] = (J.p_yes > .5).astype(float)
        W = J.pivot(index='idx', columns='init', values='ok').sort_index(); no = J.drop_duplicates('idx').set_index('idx').name_only.sort_index().values
        groups = pd.Series(np.arange(len(W))).groupby(key[W.index]).apply(list).tolist()
        idx = rng.integers(0, len(groups), (5000, len(groups)))
        gap = W['oracle'].mean() - W['mean'].mean()
        for init in W.columns:
            for sub, mk in [('all', np.ones(len(W), bool))] + ([('name_only', no), ('other', ~no)] if no.any() else []):
                diff = (W[init] - W['mean']).values * mk
                s = np.array([diff[g].sum() for g in groups]); c = np.array([mk[g].sum() for g in groups])
                cb = s[idx].sum(1) / np.maximum(c[idx].sum(1), 1)
                rows.append(dict(setting=st, judge=judge, init=init, subset=sub, n=int(mk.sum()), n_chars=len(groups), correct=W[init].values[mk].mean(),
                                 delta=diff.sum() / mk.sum(), ci_lo=np.percentile(cb, 2.5), ci_hi=np.percentile(cb, 97.5),
                                 gap_closed=(W[init].mean() - W['mean'].mean()) / gap if sub == 'all' and gap else np.nan, cos_to_oracle=cos.get(init)))
out = pd.DataFrame(rows); out.to_csv(ROOT / 'results' / 'forget_pilot.csv', index=False)
for (st, j), g in out[out.subset == 'all'].groupby(['setting', 'judge']):
    print(f'\n== {st} [{j}] n={g.n.iloc[0]} sentences, {g.n_chars.iloc[0]} held-out chars')
    print(g[['init', 'correct', 'delta', 'ci_lo', 'ci_hi', 'gap_closed', 'cos_to_oracle']].sort_values('correct').round(3).to_string(index=False))
