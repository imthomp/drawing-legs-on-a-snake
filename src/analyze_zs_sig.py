"""analyze_zs_sig.py — Paired bootstrap (sentence COMET, vs raw characters) for the zero-shot decomposition runs
on NLLB-3.3B (predictions_v8_nllb33, newstest split) and Qwen2.5-7B (predictions_llm_zs); Holm within each model.
Same bootstrap/Holm as analyze_v8.py. Output: results/zs_stats.csv"""
import glob
import json

import numpy as np
import pandas as pd

from analyze_v8 import boot, holm

SRC = {'nllb-3.3B': 'results/predictions_v8_nllb33/nllb-3.3B_*_0_s42_preds.json',
       'qwen2.5-7b': 'results/predictions_llm_zs/qwen2.5-7b_*_preds.json'}
rows = []
for m, pat in SRC.items():
    runs = {}
    for f in glob.glob(pat):
        j = json.load(open(f))
        if j.get('split', 'test') == 'test':
            runs[j['rep']] = (j['sources'], np.array(j['comet_scores']))
    bs, b = runs.pop('baseline')
    part = []
    for rep, (s, x) in sorted(runs.items()):
        assert s == bs, (m, rep)
        lo, hi, p = boot(x - b)
        part.append(dict(model=m, rep=rep, n=len(x), d_comet=float((x - b).mean()), lo=lo, hi=hi, p=p))
    for r, ph in zip(part, holm(np.array([r['p'] for r in part]))):
        r['p_holm'] = ph
    rows += part
df = pd.DataFrame(rows)
df.to_csv('results/zs_stats.csv', index=False)
print(df.round(4).to_string(index=False))
