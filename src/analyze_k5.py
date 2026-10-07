"""analyze_k5.py — Low-budget sweep (5 mined pairs per unknown char, data/unk_train_pairs_k5.jsonl), NLLB-600M + LoRA:
initialization from the mean (mean_cjk), from component neighbours (comp_nbrs = radical structure), or from the model's
own embedding of the char's pinyin (pinyin_str); LoRA alone (unk) as the no-embedding reference. Name recovery overall
and on names unseen in the k5 mined pairs, COMET; paired bootstrap over sentences (SE-based p, Holm over the family).
Output: results/k5_stats.csv"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from transformers import AutoTokenizer

import name_recovery as N
import unk_embedding_init as U
from analyze_v8 import holm

ROOT = Path(__file__).resolve().parent.parent
N.R = ROOT / 'results' / 'unk_v3_k5'
M = 'nllb-600M'
CONDS = ['unk', 'lora_unk', 'lora_mean_cjk', 'lora_comp_nbrs', 'lora_pinyin_str']
PAIRS = [('lora_comp_nbrs', 'lora_mean_cjk'), ('lora_pinyin_str', 'lora_mean_cjk'), ('lora_mean_cjk', 'lora_unk'),
         ('lora_pinyin_str', 'lora_comp_nbrs')]


def comet(c):
    f = max((N.R / M).glob(f'{c}_heldout_affected_step*.json'), key=lambda x: int(re.search(r'step(\d+)', x.name).group(1)))
    return np.array(json.load(open(f))['comet_scores'])


def main():
    cfg = U.MODELS[M]
    tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
    unknown = {c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']}
    held = U.load_heldout()
    df = held[[bool(unknown & set(z)) for z in held.zh]].reset_index(drop=True)
    seen_words = set()
    for l in open(ROOT / 'data' / 'unk_train_pairs_k5.jsonl', encoding='utf-8'):
        seen_words |= set(re.findall(r"\b[A-Z][a-z]+\b", json.loads(l)['en']))
    T = [N.targets(z, e, unknown) for z, e in zip(df.zh, df.en)]
    P = {c: N.final(M, c) for c in CONDS}
    rows = []
    rng = np.random.default_rng(0)
    for sub in ['all', 'unseen']:
        keep = [t if sub == 'all' else {w for w in t if w not in seen_words} for t in T]
        idx = [i for i, t in enumerate(keep) if t]
        tot = np.array([len(keep[i]) for i in idx])
        H = {c: np.array([sum(bool(re.search(rf'\b{re.escape(w)}\b', P[c][i])) for w in keep[i]) for i in idx]) for c in CONDS}
        bi = rng.integers(0, len(idx), (10_000, len(idx)))
        for c in CONDS:
            rows.append(dict(metric='names', subset=sub, cond=c, n=int(tot.sum()), value=float(H[c].sum() / tot.sum())))
        for a, b in PAIRS:
            d = H[a] - H[b]; bm = d[bi].sum(1) / tot[bi].sum(1); dd = d.sum() / tot.sum()
            rows.append(dict(metric='names', subset=sub, cond=f'{a}-{b}', n=int(tot.sum()), value=float(dd),
                             p=float(2 * norm.sf(abs(dd) / bm.std(ddof=1))) if bm.std() > 0 else 1.0))
    C = {c: comet(c) for c in CONDS}
    bi = rng.integers(0, len(df), (10_000, len(df)))
    for c in CONDS:
        rows.append(dict(metric='comet', subset='all', cond=c, n=len(df), value=float(C[c].mean())))
    for a, b in PAIRS:
        d = C[a] - C[b]; bm = d[bi].mean(1)
        rows.append(dict(metric='comet', subset='all', cond=f'{a}-{b}', n=len(df), value=float(d.mean()),
                         p=float(2 * norm.sf(abs(d.mean()) / bm.std(ddof=1)))))
    out = pd.DataFrame(rows)
    t = out.p.notna()
    out.loc[t, 'p_holm'] = holm(out.loc[t, 'p'].values)
    out.to_csv(ROOT / 'results' / 'k5_stats.csv', index=False)
    print(out.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
