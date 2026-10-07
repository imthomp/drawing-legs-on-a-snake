"""init_distance.py — Is radical initialization actually different from mean initialization? (power check for the
radical null). For every new (unknown) character: cosine of its comp_nbrs (radical) init and of its pinyin_str init to
the shared mean_cjk init; all inits are norm-rescaled identically (build_inits). Also the spread among radical inits
(mean pairwise cosine on a sample). Output: results/init_distance.csv"""
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

import unk_embedding_init as U

rows = []
for m in ['nllb-600M', 'nllb-3.3B']:
    cfg = U.MODELS[m]
    tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
    E = AutoModelForSeq2SeqLM.from_pretrained(cfg['id']).get_input_embeddings().weight.detach().float()
    new = [c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']]
    inits, cover, _ = U.build_inits(E, tok, new)
    mean = inits['mean_cjk'][new[0]]
    for s in ['comp_nbrs', 'pinyin_str', 'phonetic']:
        V = torch.stack([inits[s][c] for c in new])
        cos = torch.nn.functional.cosine_similarity(V, mean.unsqueeze(0)).numpy()
        idx = np.random.default_rng(0).choice(len(new), 2000, replace=False)
        Vs = torch.nn.functional.normalize(V[idx], dim=1); pw = (Vs @ Vs.T)[np.triu_indices(2000, 1)].numpy()
        rows.append(dict(model=m, init=s, n=len(new), coverage=float(cover.get(s, np.nan)), cos_to_mean_median=float(np.median(cos)),
                         cos_to_mean_p10=float(np.percentile(cos, 10)), cos_to_mean_p90=float(np.percentile(cos, 90)),
                         pairwise_cos_mean=float(pw.mean())))
    print(m, flush=True)
df = pd.DataFrame(rows); df.to_csv('results/init_distance.csv', index=False); print(df.round(3).to_string(index=False))
