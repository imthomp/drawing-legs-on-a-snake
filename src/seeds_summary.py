"""seeds_summary.py — Main remedies across 3 training seeds (0, 1, 2) on the held-out affected sentences: name recovery,
content words (CC-CEDICT), COMET; mean and SD across seeds. Output: results/seeds_summary.csv"""
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

import content_words as CW
import name_recovery as N
import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent


def last(p):
    fs = glob.glob(str(p))
    return json.load(open(max(fs, key=lambda x: int(re.search(r'step(\d+)', x).group(1))))) if fs else None


rows = []
held = U.load_heldout()
for m in ['nllb-600M', 'nllb-3.3B']:
    cfg = U.MODELS[m]; tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
    unknown = {c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']}
    df = held[[bool(unknown & set(z)) for z in held.zh]].reset_index(drop=True)
    T = [N.targets(z, e, unknown) for z, e in zip(df.zh, df.en)]; ntot = sum(len(t) for t in T)
    items = CW.content_items(list(df.zh), list(df.en), unknown)
    for c in ['lora_unk', 'lora_selpinyin', 'mean_cjk', 'lora_mean_cjk']:
        for s in ['', '_s1', '_s2']:
            d = last(ROOT / 'results' / 'unk_v3' / m / f'{c}{s}_heldout_affected_step*.json')
            if d is None:
                continue
            p = d['predictions']
            rows.append(dict(model=m, cond=c, seed=s or '_s0',
                             names=sum(sum(bool(re.search(rf'\b{re.escape(w)}\b', p[i])) for w in T[i]) for i in range(len(df))) / ntot,
                             content=float(np.mean([any(CW.gloss_re(g).search(p[i]) for g in tg) for i, _, _, tg in items])),
                             comet=float(np.mean(d['comet_scores']))))
out = pd.DataFrame(rows); out.to_csv(ROOT / 'results' / 'seeds_summary.csv', index=False)
g = out.groupby(['model', 'cond'])[['names', 'content', 'comet']].agg(['mean', 'std', 'count']).round(4)
print(g.to_string())
