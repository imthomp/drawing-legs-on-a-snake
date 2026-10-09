"""name_seen_unseen.py — Is name recovery memorization of names in the mined training pairs?
A name target (name_recovery.targets) is SEEN if the same word occurs in the English side of the model's mined
training pairs (data/unk_train_pairs_k50*.jsonl), UNSEEN otherwise. Reports recovery per condition for each subset,
and the new-embedding gain over the untouched model on UNSEEN targets (bootstrap over sentences, SE-based p).
Output: results/name_seen_unseen.csv"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from transformers import AutoTokenizer

import name_recovery as N
import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent
DATA = {'nllb-600M': 'unk_train_pairs_k50.jsonl', 'nllb-3.3B': 'unk_train_pairs_k50.jsonl',
        'opus-mt': 'unk_train_pairs_k50_opus-mt.jsonl', 'm2m100-1.2B': 'unk_train_pairs_k50_m2m100-1.2B.jsonl'}
CONDS = ['unk', 'lora_unk', 'mean_cjk', 'lora_mean_cjk', 'lora_comp_nbrs', 'selrad', 'lora_selrad', 'selpinyin', 'lora_selpinyin', 'lora_compemb', 'qwen', 'lora_pinyin_str', 'lora_pinyin_shuf', 'lora_mean_pinyin']


def main():
    held = U.load_heldout()
    rows = []
    for m, f in DATA.items():
        seen_words = set()
        for l in open(ROOT / 'data' / f, encoding='utf-8'):
            seen_words |= set(re.findall(r"\b[A-Z][a-z]+\b", json.loads(l)['en']))
        cfg = U.MODELS[m]
        tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
        unknown = {c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']}
        df = held[[bool(unknown & set(z)) for z in held.zh]].reset_index(drop=True)
        T = [N.targets(z, e, unknown) for z, e in zip(df.zh, df.en)]
        preds = {c: N.final(m, c) for c in CONDS}
        preds = {c: p for c, p in preds.items() if p is not None}
        for subset in ['seen', 'unseen']:
            keep = [{w for w in t if (w in seen_words) == (subset == 'seen')} for t in T]
            idx = [i for i, t in enumerate(keep) if t]
            tot = np.array([len(keep[i]) for i in idx])
            hits = {c: np.array([sum(bool(re.search(rf'\b{re.escape(w)}\b', p[i])) for w in keep[i]) for i in idx]) for c, p in preds.items()}
            bi = np.random.default_rng(0).integers(0, len(idx), (10_000, len(idx)))
            for c in preds:
                row = dict(model=m, subset=subset, cond=c, n_targets=int(tot.sum()), recovered=int(hits[c].sum()),
                           rate=float(hits[c].sum() / tot.sum()))
                if c != 'unk' and 'unk' in preds:
                    d = hits[c] - hits['unk']
                    bm = d[bi].sum(1) / tot[bi].sum(1)
                    row['d_vs_unk'] = float(d.sum() / tot.sum())
                    row['p_vs_unk'] = float(2 * norm.sf(abs(row['d_vs_unk']) / bm.std(ddof=1))) if bm.std() > 0 else 1.0
                rows.append(row)
        print(m, {s: int(sum(r['n_targets'] for r in rows if r['model'] == m and r['subset'] == s and r['cond'] == 'unk')) for s in ['seen', 'unseen']}, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / 'results' / 'name_seen_unseen.csv', index=False)
    print(out.pivot_table(index=['model', 'cond'], columns='subset', values='rate').round(3).to_string())


if __name__ == '__main__':
    main()
