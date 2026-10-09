"""
mine_unk_pairs_hant.py — Like mine_unk_pairs.py, but the WMT19 Chinese side is first converted to TRADITIONAL characters
(OpenCC s2tw), so the mined pairs cover the characters NLLB cannot read in traditional script. Test sentences from
FLORES+ cmn_Hant / yue_Hant (dev+devtest) are excluded. Training text is converted; test text is real.
(Original:) Mine WMT19 zh-en training pairs containing characters NLLB maps to <unk>.

Per unknown character: reservoir-sample K pairs uniformly over the whole 26M-pair corpus
(so no sub-corpus dominates). Characters with < MIN_FREQ occurrences are dropped. Pairs whose
Chinese side equals any test sentence (newstest sample or unseen set) are excluded.
Output: data/unk_train_pairs.jsonl, data/unk_train_stats.json
"""
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent
import sys
K = int(sys.argv[1]) if len(sys.argv) > 1 else 10
MODEL = sys.argv[2] if len(sys.argv) > 2 else 'nllb-600M'
MIN_FREQ, MAX_ZH, MAX_EN = 5, 150, 400
SUF = f'_hant_k{K}' + ('' if MODEL == 'nllb-600M' else '_' + MODEL)
import opencc
S2T = opencc.OpenCC('s2tw')


def main():
    tok = AutoTokenizer.from_pretrained(U.MODELS[MODEL]['id'], **U.MODELS[MODEL]['tok_kw'])
    new = [c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']]
    pat = re.compile('[' + ''.join(new) + ']')
    sets = {v: U.load_hant(v) for v in ['cmn', 'yue']}
    test_zh = {s.strip() for df in sets.values() for s in df['zh']}

    d = load_dataset('wmt19', 'zh-en', split='train')
    rng = random.Random(42)
    freq, seen, res = Counter(), Counter(), defaultdict(list)
    in_train = 0
    idx = 0
    for batch in d.iter(batch_size=50_000):
        for tr in batch['translation']:
            zh, en = tr['zh'], tr['en']
            if len(zh) > MAX_ZH:
                idx += 1
                continue
            zh = S2T.convert(zh)
            if zh.strip() in test_zh:
                in_train += 1
            elif len(zh) <= MAX_ZH and len(en) <= MAX_EN and en.strip():
                for ch in sorted(set(pat.findall(zh))):  # sorted: hash-seed-independent reservoir order
                    freq[ch] += 1
                    seen[ch] += 1
                    r = res[ch]
                    if len(r) < K:
                        r.append(idx)
                    else:
                        j = rng.randrange(seen[ch])
                        if j < K:
                            r[j] = idx
            idx += 1
        if idx % 2_000_000 < 50_000:
            print(f"  {idx:,} pairs scanned, {len(freq)} unknown chars seen", flush=True)

    keep = sorted({i for ch, r in res.items() if freq[ch] >= MIN_FREQ for i in r})
    rows = d.select(keep)
    out = ROOT / 'data' / f'unk_train_pairs{SUF}.jsonl'
    with open(out, 'w', encoding='utf-8') as f:
        for tr in rows['translation']:
            f.write(json.dumps({'zh': S2T.convert(tr['zh']), 'en': tr['en']}, ensure_ascii=False) + '\n')
    test_new = Counter(c for df in sets.values() for s in df['zh'] for c in set(pat.findall(s)))
    covered = sum(1 for c in test_new if freq[c] >= MIN_FREQ)
    stats = dict(n_unknown_chars=len(new), chars_in_corpus=len(freq),
                 chars_kept=sum(1 for c in freq if freq[c] >= MIN_FREQ), pairs=len(keep),
                 test_sentences_found_verbatim_in_train=in_train,
                 test_unknown_chars=len(test_new), test_unknown_chars_with_training_data=covered)
    json.dump(stats, open(ROOT / 'data' / f'unk_train_stats{SUF}.json', 'w'), indent=1)
    print(stats)


if __name__ == '__main__':
    main()
