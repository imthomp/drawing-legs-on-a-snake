"""export_benchmark.py — Release package: an out-of-vocabulary character benchmark for Chinese->English MT.
One JSONL line per held-out test sentence that contains a character at least one studied model maps to <unk>:
source, reference, origin (wmt20/wmt21/flores_dev/flores_devtest), per-model unknown characters, name targets and
content-word targets (with CC-CEDICT word and glosses) under the NLLB vocabulary, and whether each target occurs in the
NLLB mined training pairs. Human word-level labels are merged in later (human_eval/word_eval) when available.
Output: release/oov_benchmark_zh_en.jsonl, release/README.md"""
import json
import re
from pathlib import Path

from transformers import AutoTokenizer

import content_words as CW
import name_recovery as N
import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent


def main():
    held = U.load_heldout()
    unk = {}
    for m, cfg in U.MODELS.items():
        tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
        unk[m] = {c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']}
    ref = unk['nllb-3.3B']
    mined = [json.loads(l) for l in open(ROOT / 'data' / 'unk_train_pairs_k50.jsonl', encoding='utf-8')]
    seen_en = {w for p in mined for w in re.findall(r"\b[A-Z][a-z]+\b", p['en'])}
    mined_zh = '\n'.join(p['zh'] for p in mined)
    ced = CW.load_cedict()
    allu = set().union(*unk.values())
    rows = []
    for i, (z, e, src) in enumerate(zip(held.zh, held.en, held.source)):
        if not (allu & set(z)):
            continue
        names = sorted(N.targets(z, e, ref))
        content = CW.content_items([z], [e], ref, ced=ced)
        rows.append(dict(id=i, origin=src, source=z, reference=e,
                         unknown_chars={m: sorted(set(z) & u) for m, u in unk.items()},
                         name_targets=[dict(word=w, in_training_pairs=w in seen_en) for w in names],
                         content_targets=[dict(char=ch, word=w, glosses=tg, in_training_pairs=w in mined_zh) for _, ch, w, tg in content]))
    out = ROOT / 'release'; out.mkdir(exist_ok=True)
    with open(out / 'oov_benchmark_zh_en.jsonl', 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    n_aff = sum(1 for r in rows if r['unknown_chars']['nllb-3.3B'])
    (out / 'README.md').write_text(f"""# Out-of-vocabulary Chinese characters in pretrained MT: a Zh->En benchmark

{len(rows)} sentences from WMT20, WMT21 and FLORES+ dev/devtest (Zh->En) that contain at least one character mapped to
`<unk>` by NLLB-200, M2M-100 or opus-mt-zh-en ({n_aff} affected for NLLB). Each line lists the out-of-vocabulary
characters per model, name targets (romanized reference words containing an unknown character's reading) and
content-word targets (CC-CEDICT glosses of the word containing an unknown character that occur in the reference),
and whether each target occurs in the mined WMT19 training pairs used in the paper.

Licenses: sources/references come from WMT20/21 news test sets and FLORES+ (CC BY-SA 4.0); CC-CEDICT is CC BY-SA 4.0.
Check each upstream license before redistribution. [PENDING: human word-level labels; final license statement]
""", encoding='utf-8')
    print(len(rows), 'sentences;', n_aff, 'NLLB-affected')


if __name__ == '__main__':
    main()
