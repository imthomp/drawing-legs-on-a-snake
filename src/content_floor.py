"""content_floor.py — Is the content-word metric's high floor (untouched models score ~49%) a giveaway from the known
character of a two-character dictionary word? Re-score Table 1 on content items whose dictionary entry is the unknown
character alone (word length 1), where no known character can supply the gloss. Merges into results/paperA_checks.json."""
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

import content_words as CW
import name_recovery as N
import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent
res = json.load(open(ROOT / 'results' / 'paperA_checks.json'))
for m in ['nllb-3.3B', 'nllb-600M']:
    cfg = U.MODELS[m]; tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
    unknown = {c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']}
    held = U.load_heldout(); df = held[[bool(unknown & set(z)) for z in held.zh]].reset_index(drop=True)
    items = CW.content_items(list(df.zh), list(df.en), unknown)
    single = [it for it in items if len(it[2]) == 1]  # (sentence_idx, char, word, glosses)
    res[f'content_single_n_{m}'] = len(single); res[f'content_all_n_{m}'] = len(items)
    for c in ['unk', 'lora_unk', 'lora_selpinyin', 'lora_compemb', 'mean_cjk', 'lora_mean_cjk', 'qwen']:
        p = N.final(m, c)
        if p is None: continue
        hit = lambda its: float(np.mean([any(CW.gloss_re(g).search(p[i]) for g in tg) for i, _, _, tg in its]))
        res[f'content_single_{m}_{c}'] = hit(single); res[f'content_multi_{m}_{c}'] = hit([it for it in items if len(it[2]) > 1])
        print(m, c, 'single-char', round(res[f'content_single_{m}_{c}'], 3), 'multi', round(res[f'content_multi_{m}_{c}'], 3), flush=True)
    print(m, 'single-char items', len(single), 'of', len(items))
json.dump(res, open(ROOT / 'results' / 'paperA_checks.json', 'w'), indent=1, ensure_ascii=False)
