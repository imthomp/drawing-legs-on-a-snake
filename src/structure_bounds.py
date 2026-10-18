"""structure_bounds.py — Bounds instead of non-significance for the structure null (and the same machinery for the priors).
Zero-data and few-shot judged-correct differences vs the mean init, with CHARACTER-clustered bootstrap CIs (each sentence
is assigned to its first marked held-out character; characters are resampled with replacement), the sentence-level
bootstrap for comparison, TOST equivalence at a +/-MARGIN-point margin (equivalent if the 90% clustered CI lies inside),
and the minimum detectable effect (2.8 x clustered SE: 80% power, two-sided alpha .05). Both judges.
Output: results/structure_bounds.csv"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / 'results'
MARGIN, B = 0.03, 5000
rng = np.random.default_rng(0)


def load(fp, sysfilter=None):
    d = pd.DataFrame([json.loads(l) for l in open(fp)])
    d['ok'] = (d.p_yes > .5).astype(float)
    W = d.pivot(index='idx', columns='system', values='ok')
    first = d.drop_duplicates('idx').set_index('idx')
    key = first.src.map(lambda s: (re.findall(r'【(.)', s) or ['?'])[0]).loc[W.index] if 'src' in first else None
    return W, first.name_only.loc[W.index].values.astype(bool), key


def bounds(diff, key, mask):
    diff, key = diff[mask], key[mask]
    groups = pd.Series(np.arange(len(diff))).groupby(key.values).apply(list).tolist()
    n = len(groups); sums = np.array([diff[g].sum() for g in groups]); cnts = np.array([len(g) for g in groups])
    idx = rng.integers(0, n, (B, n))
    cb = sums[idx].sum(1) / cnts[idx].sum(1)
    sb = diff[rng.integers(0, len(diff), (B, len(diff)))].mean(1)
    d = diff.mean(); se = cb.std(ddof=1)
    lo90, hi90 = np.percentile(cb, [5, 95])
    return dict(n_sent=int(mask.sum()), n_chars=n, delta=d, ci95_lo=np.percentile(cb, 2.5), ci95_hi=np.percentile(cb, 97.5),
                ci95_lo_sent=np.percentile(sb, 2.5), ci95_hi_sent=np.percentile(sb, 97.5), se_cluster=se, se_sent=sb.std(ddof=1),
                mde=2.8 * se, equivalent=bool(lo90 > -MARGIN and hi90 < MARGIN),
                p_cluster=float(min(1, 2 * min((cb <= 0).mean(), (cb >= 0).mean()))))


rows = []
for judge, suf in [('qwen', ''), ('gemma', '_gemma-2-27b-it')]:
    for m in ['nllb-600M', 'nllb-1.3B', 'nllb-3.3B']:
        for run, sp in [('zs', ''), ('zs', '_s1'), ('zs', '_s2'), ('zsextra', ''), ('zsknown', '')]:
            fp = R / f'llm_word_judge_items_{run}_{m}{sp}{suf}.jsonl'
            if not fp.exists(): continue
            W, no, key = load(fp)
            vs = ['radical', 'pred_struct', 'pred_struct2', 'pred_stroke', 'pred_glyph', 'pinyin', 'gloss_mapped', 'gloss_mapped_pinyin',
                  'gloss_mapped2_pinyin1', 'perchar', 'shuffled_gloss_mapped'] if run == 'zs' else \
                 (['phon_series', 'phon_comp', 'sem_radical'] if run == 'zsextra' else ['struct_known', 'stroke_known', 'glyph_known', 'variant_copy'])
            for v in vs:
                if v not in W: continue
                diff = (W[v] - W['mean']).values
                for sub, mk in [('all', np.ones(len(W), bool)), ('name_only', no), ('other', ~no)]:
                    rows.append(dict(judge=judge, exp='zero-data', run=run, model=m, split=sp or '_s0', n_pairs=0, init=v, subset=sub, **bounds(diff, key, mk)))
    if judge == 'qwen':
        for m in ['nllb-600M', 'nllb-3.3B']:
            d = pd.concat([pd.DataFrame([json.loads(l) for l in open(R / f'llm_word_judge_items_few_{m}.jsonl')]).query("system != 'few50_mean'"),
                           pd.DataFrame([json.loads(l) for l in open(R / f'llm_word_judge_items_few50_{m}.jsonl')])])
            d['ok'] = (d.p_yes > .5).astype(float); W = d.pivot(index='idx', columns='system', values='ok')
            first = d.drop_duplicates('idx').set_index('idx'); no = first.name_only.loc[W.index].values.astype(bool)
            key = first.src.map(lambda s: (re.findall(r'【(.)', s) or ['?'])[0]).loc[W.index]
            for col in W.columns:
                n, v = re.match(r'few(\d+)_(.+)', col).groups()
                if v == 'mean' or int(n) == 0: continue
                diff = (W[col] - W[f'few{n}_mean']).values
                for sub, mk in [('all', np.ones(len(W), bool)), ('name_only', no), ('other', ~no)]:
                    rows.append(dict(judge=judge, exp='few-shot', model=m, split='_s0', n_pairs=int(n), init=v, subset=sub, **bounds(diff, key, mk)))
out = pd.DataFrame(rows); out.to_csv(R / 'structure_bounds.csv', index=False)
S = out[out.init.isin(['radical', 'pred_struct', 'pred_struct2', 'pred_stroke', 'pred_glyph', 'phon_series', 'phon_comp', 'sem_radical', 'struct_known', 'stroke_known', 'glyph_known'])]
print('STRUCTURE inits vs mean:')
print(S.groupby(['judge', 'exp', 'subset']).agg(cells=('delta', 'size'), equivalent=('equivalent', 'sum'), sig_cluster=('p_cluster', lambda p: int((p < .05).sum())),
      max_hi95=('ci95_hi', 'max'), min_lo95=('ci95_lo', 'min'), median_mde=('mde', 'median')).round(3).to_string())
print('\nratio clustered/sentence SE (median):', round(float((out.se_cluster / out.se_sent).median()), 2))
P = out[(out.init == 'gloss_mapped2_pinyin1') & (out.exp == 'zero-data')]
print('\nweighted prior, zero-data, clustered:'); print(P[['judge', 'model', 'split', 'subset', 'delta', 'ci95_lo', 'ci95_hi', 'p_cluster']].round(3).to_string(index=False))
