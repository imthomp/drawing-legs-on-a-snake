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
DATA5 = {'nllb-600M': 'unk_train_pairs_k5.jsonl', 'nllb-3.3B': 'unk_train_pairs_k5.jsonl',
         'opus-mt': 'unk_train_pairs_k5_opus-mt.jsonl', 'm2m100-1.2B': 'unk_train_pairs_k5_m2m100-1.2B.jsonl'}
M = None
ARMS = ['lora_unk', 'lora_mean_cjk', 'lora_comp_nbrs', 'lora_pinyin_str', 'lora_pinyin_shuf', 'lora_mean_pinyin']
CONDS = ['unk'] + ARMS
PAIRS = [('lora_comp_nbrs', 'lora_mean_cjk'), ('lora_pinyin_str', 'lora_mean_cjk'), ('lora_mean_cjk', 'lora_unk'),
         ('lora_pinyin_str', 'lora_comp_nbrs'), ('lora_pinyin_str', 'lora_pinyin_shuf'), ('lora_pinyin_shuf', 'lora_mean_cjk'),
         ('lora_mean_pinyin', 'lora_mean_cjk'), ('lora_mean_pinyin', 'lora_pinyin_str')]


def seeds(arm):
    """Available seed tags for an arm (seed 0 = bare tag; extra seeds tagged _s1, _s2)."""
    return [t for t in [arm, arm + '_s1', arm + '_s2'] if list((N.R / M).glob(f'{t}_heldout_affected_step*.json'))]


def comet(c):
    f = max((N.R / M).glob(f'{c}_heldout_affected_step*.json'), key=lambda x: int(re.search(r'step(\d+)', x.name).group(1)))
    return np.array(json.load(open(f))['comet_scores'])


def run(model):
    global M
    M = model
    cfg = U.MODELS[M]
    tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
    unknown = {c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']}
    held = U.load_heldout()
    df = held[[bool(unknown & set(z)) for z in held.zh]].reset_index(drop=True)
    seen_words = set()
    for l in open(ROOT / 'data' / DATA5[M], encoding='utf-8'):
        seen_words |= set(re.findall(r"\b[A-Z][a-z]+\b", json.loads(l)['en']))
    T = [N.targets(z, e, unknown) for z, e in zip(df.zh, df.en)]
    S_ = {c: seeds(c) for c in CONDS}
    S_ = {c: v for c, v in S_.items() if v}
    P = {c: [N.final(M, t) for t in v] for c, v in S_.items()}  # list of seed predictions
    CONDS_ = list(P)
    rows = []
    rng = np.random.default_rng(0)
    for sub in ['all', 'unseen']:
        keep = [t if sub == 'all' else {w for w in t if w not in seen_words} for t in T]
        idx = [i for i, t in enumerate(keep) if t]
        tot = np.array([len(keep[i]) for i in idx])
        H = {c: np.mean([[sum(bool(re.search(rf'\b{re.escape(w)}\b', pr[i])) for w in keep[i]) for i in idx] for pr in P[c]], 0) for c in CONDS_}
        bi = rng.integers(0, len(idx), (10_000, len(idx)))
        for c in CONDS_:
            rows.append(dict(metric='names', subset=sub, cond=c, n=int(tot.sum()), value=float(H[c].sum() / tot.sum()), seeds=len(P[c])))
        for a, b in PAIRS:
            if a not in H or b not in H:
                continue
            d = H[a] - H[b]; bm = d[bi].sum(1) / tot[bi].sum(1); dd = d.sum() / tot.sum()
            rows.append(dict(metric='names', subset=sub, cond=f'{a}-{b}', n=int(tot.sum()), value=float(dd),
                             p=float(2 * norm.sf(abs(dd) / bm.std(ddof=1))) if bm.std() > 0 else 1.0))
    C = {c: np.mean([comet(t) for t in S_[c]], 0) for c in CONDS_}
    bi = rng.integers(0, len(df), (10_000, len(df)))
    for c in CONDS_:
        rows.append(dict(metric='comet', subset='all', cond=c, n=len(df), value=float(C[c].mean()), seeds=len(S_[c])))
    for a, b in PAIRS:
        if a not in C or b not in C:
            continue
        d = C[a] - C[b]; bm = d[bi].mean(1)
        rows.append(dict(metric='comet', subset='all', cond=f'{a}-{b}', n=len(df), value=float(d.mean()),
                         p=float(2 * norm.sf(abs(d.mean()) / bm.std(ddof=1)))))
    import content_words as CW
    items = CW.content_items(list(df.zh), list(df.en), unknown)
    sent = np.array([i for i, *_ in items]); us = np.unique(sent); posd = {x: np.where(sent == x)[0] for x in us}
    HC = {c: np.mean([[any(CW.gloss_re(g).search(pr[i]) for g in tg) for i, _, _, tg in items] for pr in P[c]], 0) for c in CONDS_}
    bb = rng.integers(0, len(us), (10_000, len(us)))
    for c in CONDS_:
        rows.append(dict(metric='content', subset='all', cond=c, n=len(items), value=float(HC[c].mean()), seeds=len(P[c])))
    for a, b in PAIRS:
        if a in HC and b in HC:
            d = HC[a] - HC[b]; per = np.array([d[posd[x]].sum() for x in us]); cnt = np.array([len(posd[x]) for x in us])
            bm = per[bb].sum(1) / cnt[bb].sum(1)
            rows.append(dict(metric='content', subset='all', cond=f'{a}-{b}', n=len(items), value=float(d.mean()),
                             p=float(2 * norm.sf(abs(d.mean()) / bm.std(ddof=1))) if bm.std() > 0 else 1.0))
    for r in rows:
        r['model'] = M
    return rows


def main():
    rows = []
    for m in DATA5:
        rows += run(m)
        print(m, 'done', flush=True)
    out = pd.DataFrame(rows)
    for m in DATA5:  # Holm within each model's family
        t = out.p.notna() & (out.model == m)
        out.loc[t, 'p_holm'] = holm(out.loc[t, 'p'].values)
    out.to_csv(ROOT / 'results' / 'k5_stats.csv', index=False)


if __name__ == '__main__':
    main()
