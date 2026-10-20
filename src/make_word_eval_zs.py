"""make_word_eval_zs.py — Zero-data extension of the blinded word-level human evaluation (same annotators, same
instructions). NLLB-3.3B, held-out characters with NO training data (heldout_chars.py split, seed 0): 30 name items +
30 content-word items on held-out chars, distinct sentences, excluding sentences already in human_eval/word_eval.
Systems (shuffled A/B/C/D per row, amendment 5): mean, radical, static mapped first gloss, encoder-read full entry + pinyin.
Writes human_eval/word_eval/items_zerodata.csv and key_zerodata.csv (same columns as items.csv / key.csv)."""
import csv
import json
import random
import re
from pathlib import Path

import opencc

import content_words as CW
import name_recovery as N
import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'human_eval' / 'word_eval'
SYS = ['mean', 'radical', 'gloss_mapped', 'gm_full_ctx_py']  # amendment 5: structure, static meaning, the paper's method (encoder-read entry + pinyin)


def main():
    rng = random.Random(1)
    H = set(json.load(open(ROOT / 'data' / 'zs_heldout_chars_nllb-3.3B.json'))['heldout_chars'])
    held = U.load_heldout(); df = held[[bool(H & set(z)) for z in held.zh]].reset_index(drop=True)
    P = {v: json.load(open(ROOT / 'results' / 'unk_v3_zs' / 'nllb-3.3B' / f'zs_preds_{v}.json'))['predictions'] for v in SYS}
    used = {r['chinese (word in 【】)'].replace('【', '').replace('】', '') for r in csv.DictReader(open(OUT / 'items.csv', encoding='utf-8'))}
    ced = CW.load_cedict()
    names, content = [], []
    for i, (z, e) in enumerate(zip(df.zh, df.en)):
        if z in used:
            continue
        for w in sorted(N.targets(z, e, H)):
            names.append(dict(i=i, kind='name', word=w, target=w))
        for _, ch, w, tg in CW.content_items([z], [e], H, ced=ced):
            content.append(dict(i=i, kind='content', word=w, target='|'.join(tg), ch=ch))
    pick, taken = [], set()
    for pool in (names, content):
        cand = pool[:]; rng.shuffle(cand); k = 0
        for c in cand:
            if c['i'] in taken:
                continue
            pick.append(c); taken.add(c['i']); k += 1
            if k == 30:
                break
    rng.shuffle(pick)
    s2t = opencc.OpenCC('s2tw')
    with open(OUT / 'items_zerodata.csv', 'w', newline='', encoding='utf-8') as fi, open(OUT / 'key_zerodata.csv', 'w', newline='', encoding='utf-8') as fk:
        wi, wk = csv.writer(fi), csv.writer(fk)
        wi.writerow(['item', 'chinese (word in 【】)', 'traditional (Taiwan)', 'word', 'reference', 'output_A', 'output_B', 'output_C', 'output_D',
                     'A_correct (yes/partly/no)', 'B_correct', 'C_correct', 'D_correct', 'dictionary_target (content items)', 'target_ok (yes/no)', 'notes'])
        wk.writerow(['item', 'sentence_index', 'kind', 'word', 'auto_target', 'A', 'B', 'C', 'D'])
        for n, it in enumerate(pick, 101):
            z = df.zh[it['i']]
            z_m = z.replace(it['word'], '【' + it['word'] + '】', 1) if it['kind'] == 'content' else ''.join('【' + c + '】' if c in H else c for c in z)
            order = SYS[:]; rng.shuffle(order)
            wi.writerow([n, z_m, s2t.convert(z_m), it['word'] if it['kind'] == 'content' else '(name: see 【】)', df.en[it['i']]]
                        + [P[s][it['i']] for s in order] + ['', '', '', '', it['target'] if it['kind'] == 'content' else '', '', ''])
            wk.writerow([n, it['i'], it['kind'], it['word'], it['target']] + order)
    print(len(pick), {k: sum(1 for p in pick if p['kind'] == k) for k in ['name', 'content']}, 'items numbered 101-160')


if __name__ == '__main__':
    main()
