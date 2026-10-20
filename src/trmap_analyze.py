"""trmap_analyze.py — Pre-registered test (notes/prereg_trained_map.md): dictionary map fit on trained new rows
(tr_full_ctx_py) vs the paper's prior (gm_full_ctx_py), all cells at once. Per model x split x judge: judged-correct
rates, tr - gm with a character-clustered bootstrap (sentence -> first marked held-out character; 4000 resamples),
recovered share of the matched 50-pair reference for both priors (split 1: the few50 judge run on the same sentences),
pooled shares on splits 2-3, and the decision rule. Writes results/trmap.json.
Usage: PYTHONPATH=src python src/trmap_analyze.py"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / 'results'; MARGIN = 0.03
CELLS = [('nllb-600M', ''), ('nllb-600M', '_s1'), ('nllb-600M', '_s2'), ('nllb-3.3B', ''), ('nllb-3.3B', '_s1'), ('nllb-3.3B', '_s2'), ('nllb-1.3B', '')]
out = {'cells': {}}
for jt, J in [('', 'qwen'), ('_gemma-2-27b-it', 'gemma')]:
    for m, sp in CELLS:
        it = pd.DataFrame([json.loads(l) for l in open(R / f'llm_word_judge_items_zstr{sp}_{m}{jt}.jsonl')]); it['ok'] = (it.p_yes > .5).astype(float)
        W = it.pivot(index='idx', columns='system', values='ok')
        key = it.drop_duplicates('idx').set_index('idx').src.map(lambda s: (re.findall(r'【(.)', s) or ['?'])[0]).loc[W.index]
        if 'full50' not in W and sp == '' and (R / f'llm_word_judge_items_few50_{m}{jt}.jsonl').exists():
            f = pd.DataFrame([json.loads(l) for l in open(R / f'llm_word_judge_items_few50_{m}{jt}.jsonl')]); f = f[f.system == 'few50_mean']
            assert f.sort_values('idx').src.tolist() == it[it.system == 'mean'].sort_values('idx').src.tolist()
            W['full50'] = (f.set_index('idx').p_yes > .5).astype(float).loc[W.index]
        d = (W['tr_full_ctx_py'] - W['gm_full_ctx_py']).values
        grp = pd.Series(np.arange(len(d))).groupby(key.values).apply(list).tolist()
        sm, ct = np.array([d[g].sum() for g in grp]), np.array([len(g) for g in grp])
        b = np.random.default_rng(0).integers(0, len(grp), (4000, len(grp))); cb = sm[b].sum(1) / ct[b].sum(1)
        c = dict(n=len(W), mean=W['mean'].mean(), gm=W['gm_full_ctx_py'].mean(), tr=W['tr_full_ctx_py'].mean(), tr_minus_gm=d.mean(),
                 ci=[float(np.percentile(cb, 2.5)), float(np.percentile(cb, 97.5))], p=float(min(1, 2 * min((cb <= 0).mean(), (cb >= 0).mean()))))
        if 'full50' in W:
            c['full50'] = W['full50'].mean(); den = c['full50'] - c['mean']
            c['rec_gm'], c['rec_tr'] = (c['gm'] - c['mean']) / den, (c['tr'] - c['mean']) / den
        out['cells'][f'{J}|{m}{sp or "_s0"}'] = c
        print(J, m, sp or '_s0', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items()}, flush=True)
    conf = [out['cells'][f'{J}|{m}{s}'] for m in ['nllb-600M', 'nllb-3.3B'] for s in ['_s1', '_s2']]
    for v in ['gm', 'tr']:
        out[f'{J}_pooled_{v}'] = sum(c[v] - c['mean'] for c in conf) / sum(c['full50'] - c['mean'] for c in conf)
qc = [c for k, c in out['cells'].items() if k.startswith('qwen|')]
out['decision'] = dict(pooled_better=bool(out['qwen_pooled_tr'] > out['qwen_pooled_gm']), worst_cell=float(min(c['tr_minus_gm'] for c in qc)),
                       no_cell_worse_than_margin=bool(all(c['tr_minus_gm'] >= -MARGIN for c in qc)))
out['decision']['adopt'] = out['decision']['pooled_better'] and out['decision']['no_cell_worse_than_margin']
print({k: v for k, v in out.items() if k != 'cells'})
json.dump(out, open(R / 'trmap.json', 'w'), indent=1, default=float)
