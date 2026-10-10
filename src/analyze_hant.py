"""analyze_hant.py — Breadth: traditional-script test sets (FLORES+ cmn_Hant = Taiwanese Mandarin, yue_Hant = Cantonese),
affected sentences only, for the runs in results/unk_hant/<model>/ (trained on WMT19 pairs converted to traditional).
Metrics: COMET; content words (CC-CEDICT indexed by TRADITIONAL headword, same rule as content_words.py); names
(pinyin-based, Mandarin only). Paired sentence-level bootstrap vs the untouched model and vs LoRA alone (SE-based p,
Holm within model x variety). Output: results/hant_stats.csv"""
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from transformers import AutoTokenizer

import content_words as CW
import name_recovery as N
import unk_embedding_init as U
from analyze_v8 import holm

ROOT = Path(__file__).resolve().parent.parent
CONDS = ['unk', 'lora_unk', 'mean_cjk', 'lora_mean_cjk', 'lora_selpinyin', 'lora_comp_nbrs']


def final(m, c, v):
    fs = glob.glob(str(ROOT / 'results' / 'unk_hant' / m / f'{c}_hant_{v}_affected_step*.json'))
    return json.load(open(max(fs, key=lambda x: int(re.search(r'step(\d+)', x).group(1))))) if fs else None


def main():
    ced = CW.load_cedict('trad'); maxlen = max(map(len, ced))
    rows = []
    for m in ['nllb-600M', 'nllb-3.3B']:
        cfg = U.MODELS[m]; tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
        unknown = {c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']}
        for v in ['cmn', 'yue']:
            df = U.load_hant(v); df = df[[bool(unknown & set(s)) for s in df.zh]].reset_index(drop=True)
            D = {c: final(m, c, v) for c in CONDS}; D = {c: d for c, d in D.items() if d}
            items = CW.content_items(list(df.zh), list(df.en), unknown, ced=ced, maxlen=maxlen)
            names = [N.targets(z, e, unknown) for z, e in zip(df.zh, df.en)] if v == 'cmn' else [set()] * len(df)
            ntot = np.array([len(t) for t in names]); sidx = np.array([i for i, *_ in items]); us = np.unique(sidx)
            pos = {x: np.where(sidx == x)[0] for x in us}
            rng = np.random.default_rng(0); bi = rng.integers(0, len(df), (10_000, len(df))); bu = rng.integers(0, len(us), (10_000, len(us)))
            M = {}
            for c, d in D.items():
                pr = d['predictions']
                M[c] = dict(comet=np.array(d['comet_scores']),
                            content=np.array([float(any(CW.gloss_re(g).search(pr[i]) for g in tg)) for i, _, _, tg in items]),
                            names=np.array([sum(bool(re.search(rf'\b{re.escape(w)}\b', pr[i])) for w in names[i]) for i in range(len(df))]))
                rows.append(dict(model=m, variety=v, cond=c, metric='comet', n=len(df), value=float(M[c]['comet'].mean())))
                rows.append(dict(model=m, variety=v, cond=c, metric='content', n=len(items), value=float(M[c]['content'].mean())))
                if ntot.sum():
                    rows.append(dict(model=m, variety=v, cond=c, metric='names', n=int(ntot.sum()), value=float(M[c]['names'].sum() / ntot.sum())))
            fam = []
            for c in M:
                for ref in ['unk', 'lora_unk']:
                    if c == ref or ref not in M:
                        continue
                    d = M[c]['comet'] - M[ref]['comet']; bm = d[bi].mean(1)
                    fam.append(dict(model=m, variety=v, cond=f'{c}-{ref}', metric='comet', value=float(d.mean()), p=float(2 * norm.sf(abs(d.mean()) / bm.std(ddof=1)))))
                    d = M[c]['content'] - M[ref]['content']; per = np.array([d[pos[x]].sum() for x in us]); cnt = np.array([len(pos[x]) for x in us])
                    bm = per[bu].sum(1) / cnt[bu].sum(1)
                    fam.append(dict(model=m, variety=v, cond=f'{c}-{ref}', metric='content', value=float(d.mean()), p=float(2 * norm.sf(abs(d.mean()) / bm.std(ddof=1))) if bm.std() > 0 else 1.0))
                    if ntot.sum():
                        d = M[c]['names'] - M[ref]['names']; bm = d[bi].sum(1) / ntot[bi].sum(1); dd = d.sum() / ntot.sum()
                        fam.append(dict(model=m, variety=v, cond=f'{c}-{ref}', metric='names', value=float(dd), p=float(2 * norm.sf(abs(dd) / bm.std(ddof=1))) if bm.std() > 0 else 1.0))
            f = pd.DataFrame(fam); f['p_holm'] = holm(f.p.values); rows += f.to_dict('records')
            print(m, v, 'sentences', len(df), 'content items', len(items), 'name targets', int(ntot.sum()), flush=True)
    out = pd.DataFrame(rows); out.to_csv(ROOT / 'results' / 'hant_stats.csv', index=False)
    print(out[~out.cond.str.contains('-')].pivot_table(index=['model', 'variety', 'cond'], columns='metric', values='value').round(3).to_string())


if __name__ == '__main__':
    main()
