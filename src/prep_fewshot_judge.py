"""prep_fewshot_judge.py — Package few-shot predictions (held-out-char sentences, same order as eval_swapped) as
zs_preds_<variant>.json under results/unk_v3_zs_fewjudge/<model>/ so llm_word_judge.py (--suffix _fewjudge) can judge
them. Variants: few<n>_<init> for n in 0,1,2,5,10,20 and init in mean / gloss_mapped_pinyin /
gloss_mapped2_pinyin1 / perchar; n in 0,1,2,5 for the structure inits radical / pred_struct / pred_glyph; n=50 = all mined pairs, same pipeline as n<=20;
plus fewfull_mean (the main-experiment fix, for reference only)."""
import glob
import json
import re
import shutil
import sys
from pathlib import Path

from transformers import AutoTokenizer

import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent
for m in ['nllb-600M', 'nllb-3.3B']:
    out = ROOT / 'results' / 'unk_v3_zs_fewjudge' / m; out.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / 'data' / f'zs_heldout_chars_{m}.json', ROOT / 'data' / f'zs_heldout_chars_{m}_fewjudge.json')
    cfg = U.MODELS[m]; tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
    unknown = {c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']}
    held = U.load_heldout(); aff = held[[bool(unknown & set(z)) for z in held.zh]].reset_index(drop=True)
    H = set(json.load(open(ROOT / 'data' / f'zs_heldout_chars_{m}.json'))['heldout_chars'])
    sel = [i for i, z in enumerate(aff.zh) if H & set(z)]
    variants = []
    for v, ns in [(v, [1, 2, 5, 10, 20, 50]) for v in ['mean', 'gloss_mapped_pinyin', 'gloss_mapped2_pinyin1', 'perchar']] + \
                 [(v, [1, 2, 5]) for v in ['radical', 'pred_struct', 'pred_glyph']]:
        z = json.load(open(ROOT / 'results' / 'unk_v3_zs' / m / f'zs_preds_{v}.json'))
        json.dump({'variant': f'few0_{v}', 'predictions': z['predictions']}, open(out / f'zs_preds_few0_{v}.json', 'w'), ensure_ascii=False)
        variants.append(f'few0_{v}')
        for n in ns:
            tag = f'mean_cjk_few{n}' + ('' if v == 'mean' else f'_{v}')
            fs = glob.glob(str(ROOT / 'results' / 'unk_v3_few' / m / f'{tag}_heldout_affected_step*.json'))
            if not fs and n == 50:  # matched n=50 runs may still be training for the other model
                print('skip (not finished):', m, tag); continue
            d = json.load(open(max(fs, key=lambda x: int(re.search(r'step(\d+)', x).group(1)))))
            json.dump({'variant': f'few{n}_{v}', 'predictions': [d['predictions'][i] for i in sel]}, open(out / f'zs_preds_few{n}_{v}.json', 'w'), ensure_ascii=False)
            variants.append(f'few{n}_{v}')
    fs = glob.glob(str(ROOT / 'results' / 'unk_v3_rows' / m / 'mean_cjk_heldout_affected_step*.json'))
    d = json.load(open(max(fs, key=lambda x: int(re.search(r'step(\d+)', x).group(1)))))
    json.dump({'variant': 'fewfull_mean', 'predictions': [d['predictions'][i] for i in sel]}, open(out / 'zs_preds_fewfull_mean.json', 'w'), ensure_ascii=False)
    variants.append('fewfull_mean')  # the main-experiment fix (different pipeline); n=50 now comes from the matched held-out runs
    assert len(json.load(open(out / 'zs_preds_few0_mean.json'))['predictions']) == len(sel)
    print(m, len(sel), ' '.join(variants))
