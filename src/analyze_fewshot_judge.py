"""analyze_fewshot_judge.py — Few-shot curve on the LLM judge (dictionary-independent). For each model, budget n and
init, the judged-correct rate (P(yes) > .5) on all held-out-char sentences, name-only, and other; each prior is tested
against the mean init at the SAME n (paired sentence bootstrap, SE-based p, Holm within model). Reads
results/llm_word_judge_items_few_<model>.jsonl (+ _few50_ for the matched n=50 runs, replacing the old few50_mean). Output: results/fewshot_judge.csv"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent


def holm(p):
    o = np.argsort(p); a = np.empty(len(p)); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (len(p) - r) * p[i])); a[i] = run
    return a


rows = []
for m in ['nllb-600M', 'nllb-3.3B']:
    it = pd.DataFrame([json.loads(l) for l in open(ROOT / 'results' / f'llm_word_judge_items_few_{m}.jsonl')])
    f50 = ROOT / 'results' / f'llm_word_judge_items_few50_{m}.jsonl'  # matched n=50 runs, judged separately (same judge, deterministic)
    if f50.exists():
        it = pd.concat([it[it.system != 'few50_mean'], pd.DataFrame([json.loads(l) for l in open(f50)])])
    it['ok'] = (it.p_yes > .5).astype(float)
    W = it.pivot(index='idx', columns='system', values='ok'); no = it.drop_duplicates('idx').set_index('idx').name_only.loc[W.index].values
    bi = np.random.default_rng(0).integers(0, len(W), (10_000, len(W)))
    fam = []
    for sysname in W.columns:
        n, init = re.match(r'few(\d+)_(.+)', sysname).groups()
        for sub, mk in [('all', np.ones(len(W), bool)), ('name_only', no), ('other', ~no)]:
            r = dict(model=m, n=int(n), init=init, subset=sub, n_sent=int(mk.sum()), correct=float(W[sysname][mk].mean()))
            ref = f'few{n}_mean'
            if init != 'mean' and ref in W:
                d = (W[sysname] - W[ref]).values * mk; bm = d[bi].sum(1) / mk[bi].sum(1); dd = d.sum() / mk.sum()
                r.update(delta_vs_mean=float(dd), p=float(2 * norm.sf(abs(dd) / bm.std(ddof=1))) if bm.std() > 0 else 1.0)
            fam.append(r)
    f = pd.DataFrame(fam); t = f.p.notna(); f.loc[t, 'p_holm'] = holm(f.loc[t, 'p'].values); rows.append(f)
out = pd.concat(rows); out.to_csv(ROOT / 'results' / 'fewshot_judge.csv', index=False)
for sub in ['all', 'name_only', 'other']:
    t = out[out.subset == sub].copy()
    t['cell'] = (100 * t.correct).round(1).astype(str) + np.where(t.p_holm < .05, '*', '')
    print(f'\n== {sub} (judged correct %, * = Holm p<.05 vs mean at same n)')
    print(t.pivot_table(index=['model', 'init'], columns='n', values='cell', aggfunc='first').fillna('').to_string())
