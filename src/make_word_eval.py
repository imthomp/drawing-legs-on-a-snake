"""make_word_eval.py — Blinded word-level human evaluation (one native Chinese speaker), NLLB-3.3B held-out affected set.
100 items: 50 name targets (name_recovery.targets) + 50 content-word targets (content_words.py), each 40 seen + 10
unseen in the mined training pairs (fewer if not available). Per item, three outputs — untouched (unk), pinyin + LoRA
(lora_selpinyin), new embeddings + LoRA (lora_mean_cjk) — shuffled per item and labeled A/B/C. The judge marks, for the
underlined word, whether each output renders it correctly (yes / partly / no); for content words also whether the
dictionary target is a correct translation (validates the automatic metric). Writes human_eval/word_eval/."""
import csv
import json
import random
import re
from pathlib import Path

from transformers import AutoTokenizer

import content_words as CW
import name_recovery as N
import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'human_eval' / 'word_eval'
M, SYS = 'nllb-3.3B', ['unk', 'lora_selpinyin', 'lora_mean_cjk', 'qwen']  # qwen added in amendment 3 (judge calibration incl. the LLM)


def main():
    rng = random.Random(0)
    cfg = U.MODELS[M]
    tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
    unknown = {c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']}
    held = U.load_heldout()
    df = held[[bool(unknown & set(z)) for z in held.zh]].reset_index(drop=True)
    P = {c: N.final(M, c) for c in SYS}
    mined = [json.loads(l) for l in open(ROOT / 'data' / 'unk_train_pairs_k50.jsonl', encoding='utf-8')]
    mined_en = set(w for p in mined for w in re.findall(r"\b[A-Z][a-z]+\b", p['en']))
    mined_zh = '\n'.join(p['zh'] for p in mined)
    ced = CW.load_cedict(); maxlen = max(map(len, ced))
    names, content = {'seen': [], 'unseen': []}, {'seen': [], 'unseen': []}
    for i, (z, e) in enumerate(zip(df.zh, df.en)):
        T = N.targets(z, e, unknown)
        for w in sorted(T):
            names['seen' if w in mined_en else 'unseen'].append(dict(i=i, kind='name', word=w, target=w))
        name_syl = {s for w in T for seg in N.pinyin_segmentations(w.lower()) for s in seg}
        for p, ch in enumerate(z):
            if ch not in unknown:
                continue
            reads = {re.sub(r'[^a-z]', '', r) for r in CW.pinyin(ch, style=CW.Style.NORMAL, heteronym=True)[0]}
            if reads & name_syl:
                continue
            best = next((z[a:a + L] for L in range(min(maxlen, len(z)), 0, -1)
                         for a in range(max(0, p - L + 1), min(p, len(z) - L) + 1) if z[a:a + L] in ced), None)
            if best:
                tg = sorted({g for g in ced[best] if CW.gloss_re(g).search(e)})
                if tg:
                    content['seen' if best in mined_zh else 'unseen'].append(dict(i=i, kind='content', word=best, target='|'.join(tg), ch=ch))
    pick = []
    for pool in (names, content):
        for sub, k in [('seen', 40), ('unseen', 10)]:
            cand = pool[sub][:]; rng.shuffle(cand); used = set()
            for c in cand:
                if c['i'] in used or any(x['i'] == c['i'] for x in pick):
                    continue
                c['seen'] = sub; pick.append(c); used.add(c['i'])
                if len(used) == k:
                    break
    rng.shuffle(pick)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'items.csv', 'w', newline='', encoding='utf-8') as fi, open(OUT / 'key.csv', 'w', newline='', encoding='utf-8') as fk:
        wi, wk = csv.writer(fi), csv.writer(fk)
        import opencc
        s2t = opencc.OpenCC('s2tw')
        wi.writerow(['item', 'chinese (word in 【】)', 'traditional (Taiwan)', 'word', 'reference', 'output_A', 'output_B', 'output_C', 'output_D',
                     'A_correct (yes/partly/no)', 'B_correct', 'C_correct', 'D_correct', 'dictionary_target (content items)', 'target_ok (yes/no)', 'notes'])
        wk.writerow(['item', 'sentence_index', 'kind', 'seen', 'word', 'auto_target', 'A', 'B', 'C', 'D'])
        for n, it in enumerate(pick, 1):
            z = df.zh[it['i']]
            if it['kind'] == 'content':
                z_m = z.replace(it['word'], '【' + it['word'] + '】', 1)
            else:
                z_m = ''.join('【' + c + '】' if c in unknown else c for c in z)
            order = SYS[:]; rng.shuffle(order)
            wi.writerow([n, z_m, s2t.convert(z_m), it['word'] if it['kind'] == 'content' else '(name: see 【】)', df.en[it['i']]] + [P[s][it['i']] for s in order]
                        + ['', '', '', '', it['target'] if it['kind'] == 'content' else '', '', ''])
            wk.writerow([n, it['i'], it['kind'], it['seen'], it['word'], it['target']] + order)
    (OUT / 'INSTRUCTIONS.md').write_text("""# Word-level check (native Chinese speaker)

Each row is one Chinese sentence from a news or Wikipedia test set. The word or name in 【】 contains a character that
some MT systems cannot read. Four English translations (A, B, C, D) are shown in random order; they come from different
systems and the order changes from row to row.

For each of A, B, C, D, decide only whether the 【】 word is translated correctly in context:
- **yes**: correct (any acceptable translation or romanization; for names, the standard romanization or English name),
- **partly**: recognizably right but flawed (e.g. one syllable of a name wrong, or a near-synonym that changes meaning slightly),
- **no**: wrong, missing, or garbled.

Ignore the quality of the rest of the sentence. The English reference is only a guide; it may itself be loose.

For rows with a `dictionary_target`, also say whether that English word/phrase is a correct translation of the 【】 word
in this sentence (yes/no). Leave it blank for name rows.

The `traditional (Taiwan)` column shows the same sentence in traditional characters, if that is easier to read.
You may use a dictionary (e.g. Pleco or MDBG) for unfamiliar characters: the question is whether the translation is
correct, not whether you knew the character. Please do all rows.

Before starting, please fill in `proficiency.md` (first language, years of Chinese, which script you read).
There are two files with the same columns: `items.csv` (rows 1–100) and `items_zerodata.csv` (rows 101–160). Please do
both, in either order, the same way.

Please don't try to find out which system is which. About 160 rows; roughly 3–3.5 hours, fine to split across sittings.
""", encoding='utf-8')
    print(len(pick), {k: sum(1 for p in pick if p['kind'] == k) for k in ['name', 'content']},
          {s: sum(1 for p in pick if p['seen'] == s) for s in ['seen', 'unseen']})


if __name__ == '__main__':
    main()
