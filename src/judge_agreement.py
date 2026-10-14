"""judge_agreement.py — Second judge (Gemma-2-27B-it, a different model family) vs the Qwen2.5-32B judge on the same items.
Per set: per-item agreement and Cohen's kappa on the correct/incorrect decision; each system's judged rate under both
judges; the key comparisons re-tested under Gemma (paired sign-flip permutation); and self-preference: the Qwen2.5-7B
system's lead over the best NLLB remedy under each judge. Output: results/judge_agreement.csv, results/judge_compare.csv"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / 'results'
G = '_gemma-2-27b-it'


def items(fp, key='system', setcol=None, setval=None):
    d = pd.DataFrame([json.loads(l) for l in open(fp)])
    if setcol: d = d[d[setcol] == setval]
    d['ok'] = (d.p_yes > .5).astype(float)
    return d.pivot(index='idx', columns=key, values='ok'), d.drop_duplicates('idx').set_index('idx').get('name_only')


def perm(a, b, mask=None, B=20000):
    d = (a - b).values if mask is None else (a - b).values[mask]
    s = np.random.default_rng(1).choice([-1., 1.], (B, len(d)))
    return d.mean(), (np.sum(np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12) + 1) / (B + 1)


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b); po = (a == b).mean(); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


agree, comp = [], []
sets = [('main', m, R / f'judge_main_items_{m}.jsonl', R / f'judge_main_items_{m}{G}.jsonl', None, 'unk') for m in ['nllb-600M', 'nllb-3.3B']]
sets += [('zs', m, R / f'llm_word_judge_items_zs_{m}.jsonl', R / f'llm_word_judge_items_zs_{m}{G}.jsonl', None, 'mean') for m in ['nllb-600M', 'nllb-3.3B']]
sets += [(st, '', R / 'judge_extra_items.jsonl', R / f'judge_extra_items{G}.jsonl', st, None) for st in
         ['wmt24pp', 'hant_nllb-600M_cmn', 'hant_nllb-600M_yue', 'hant_nllb-3.3B_cmn', 'hant_nllb-3.3B_yue']]
for name, m, fq, fg, st, ref in sets:
    Q, no = items(fq, setcol='set' if st else None, setval=st); Gm, _ = items(fg, setcol='set' if st else None, setval=st)
    cols = [c for c in Q.columns if c in Gm.columns]
    allq = np.concatenate([Q[c].values for c in cols]); allg = np.concatenate([Gm[c].values for c in cols])
    agree.append(dict(set=name, model=m, n_items=len(allq), agreement=(allq == allg).mean(), kappa=kappa(allq, allg),
                      qwen_rate=allq.mean(), gemma_rate=allg.mean()))
    for c in cols:
        comp.append(dict(set=name, model=m, system=c, n=len(Q), qwen=Q[c].mean(), gemma=Gm[c].mean(), kappa=kappa(Q[c], Gm[c])))
    tests = []
    if name == 'main':
        tests = [('lora_unk', 'unk', None), ('mean_cjk', 'unk', None), ('lora_mean_cjk', 'unk', None), ('lora_compemb', 'lora_mean_cjk', None),
                 ('lora_selpinyin', 'unk', 'name'), ('lora_selpinyin', 'unk', 'other'), ('lora_mean_cjk', 'lora_selpinyin', 'other'),
                 ('lora_mean_cjk', 'lora_selpinyin', 'name'), ('selpinyin', 'unk', 'other'), ('lora_selrad', 'unk', None)]
    if name == 'zs':
        tests = [(v, 'mean', s) for v in ['gloss_mapped2_pinyin1', 'gloss_mapped_pinyin', 'gloss_mapped', 'pinyin', 'radical', 'pred_struct', 'pred_glyph', 'shuffled_gloss_mapped']
                 for s in [None, 'name', 'other']]
    if name == 'wmt24pp':
        tests = [('nllb-600M|new_embeddings', 'nllb-600M|untouched', None), ('nllb-3.3B|new_embeddings', 'nllb-3.3B|untouched', None),
                 ('qwen2.5-7b|zero-shot', 'nllb-3.3B|new_embeddings', None)]
    if name.startswith('hant'):
        tests = [(c, 'unk', None) for c in ['lora_unk', 'mean_cjk', 'lora_mean_cjk', 'lora_selpinyin'] if c in Gm]
    for a, b, sub in tests:
        mk = None if sub is None else (no.loc[Q.index].values.astype(bool) if sub == 'name' else ~no.loc[Q.index].values.astype(bool))
        for jn, J in [('qwen', Q), ('gemma', Gm)]:
            d, p = perm(J[a], J[b], mk)
            comp.append(dict(set=name, model=m, system=f'{a} - {b}', subset=sub or 'all', judge=jn, delta=d, p=p))
A = pd.DataFrame(agree); C = pd.DataFrame(comp)
A.to_csv(R / 'judge_agreement.csv', index=False); C.to_csv(R / 'judge_compare.csv', index=False)
print(A.round(3).to_string(index=False))
t = C[C.judge.notna()].pivot_table(index=['set', 'model', 'system', 'subset'], columns='judge', values=['delta', 'p']).round(4)
print(t.to_string())
r = C[C.judge.isna()]
print(r[r.set.isin(['main', 'wmt24pp'])].round(3).to_string(index=False))
