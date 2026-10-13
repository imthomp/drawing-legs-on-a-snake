"""analyze_fewshot.py — Few-shot curve for held-out characters: 0 / 1 / 2 / 5 / 50 mined pairs per character, starting
from the mean vs mapped gloss+pinyin (gloss_mapped_pinyin) vs per-character prior (perchar). Frozen model, new embeddings.
n=0: zero-data swap (results/unk_v3_zs/<m>/zs_preds_<v>.json); n=1,2,5: results/unk_v3_few/<m>/mean_cjk_few<n>[_<v>];
n=50: the full fix (results/unk_v3_rows/<m>/mean_cjk, trained with all pairs, mean init).
Metrics on the held-out-character test sentences: name targets, content words (CC-CEDICT), COMET.
Output: results/fewshot_curve.csv"""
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


def last(pattern):
    fs = glob.glob(str(pattern))
    return json.load(open(max(fs, key=lambda x: int(re.search(r'step(\d+)', x).group(1))))) if fs else None


def main():
    rows = []
    held = U.load_heldout()
    for m in ['nllb-600M', 'nllb-3.3B']:
        cfg = U.MODELS[m]; tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
        unknown = {c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']}
        aff = held[[bool(unknown & set(z)) for z in held.zh]].reset_index(drop=True)      # order of *_heldout_affected files
        H = set(json.load(open(ROOT / 'data' / f'zs_heldout_chars_{m}.json'))['heldout_chars'])
        sel = [i for i, z in enumerate(aff.zh) if H & set(z)]
        df = aff.iloc[sel].reset_index(drop=True)
        names = [N.targets(z, e, H) for z, e in zip(df.zh, df.en)]; ntot = sum(len(t) for t in names)
        items = CW.content_items(list(df.zh), list(df.en), H)

        def score(preds, comet):
            nh = sum(sum(bool(re.search(rf'\b{re.escape(w)}\b', preds[i])) for w in names[i]) for i in range(len(df)))
            ch = np.mean([any(CW.gloss_re(g).search(preds[i]) for g in tg) for i, _, _, tg in items])
            return nh / ntot, float(ch), float(np.mean(comet)) if comet is not None else np.nan
        for v in ['mean', 'gloss_mapped_pinyin', 'gloss_mapped2_pinyin1', 'perchar', 'radical', 'pred_struct', 'pred_glyph']:
            z = json.load(open(ROOT / 'results' / 'unk_v3_zs' / m / f'zs_preds_{v}.json'))   # n=0 (already the H-sentence subset)
            rows.append(dict(model=m, n=0, init=v, **dict(zip(['names', 'content', 'comet'], score(z['predictions'], None)))))
            for n in [1, 2, 5, 10, 20]:
                tag = f'mean_cjk_few{n}' + ('' if v == 'mean' else f'_{v}')
                d = last(ROOT / 'results' / 'unk_v3_few' / m / f'{tag}_heldout_affected_step*.json')
                if d is None:
                    continue
                preds = [d['predictions'][i] for i in sel]; com = [d['comet_scores'][i] for i in sel]
                rows.append(dict(model=m, n=n, init=v, **dict(zip(['names', 'content', 'comet'], score(preds, com)))))
        d = last(ROOT / 'results' / 'unk_v3_rows' / m / 'mean_cjk_heldout_affected_step*.json')
        if d is not None:
            preds = [d['predictions'][i] for i in sel]; com = [d['comet_scores'][i] for i in sel]
            rows.append(dict(model=m, n=50, init='mean', **dict(zip(['names', 'content', 'comet'], score(preds, com)))))
        print(m, 'held-out sentences', len(df), 'name targets', ntot, 'content items', len(items), flush=True)
    out = pd.DataFrame(rows); out.to_csv(ROOT / 'results' / 'fewshot_curve.csv', index=False)
    print(out.pivot_table(index=['model', 'init'], columns='n', values=['names', 'content']).round(3).to_string())


if __name__ == '__main__':
    main()
