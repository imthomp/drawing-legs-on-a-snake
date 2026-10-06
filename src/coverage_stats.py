"""
coverage_stats.py — Vocabulary coverage of CJK characters for the two MT models and the probed encoders.
Output: results/coverage_stats.json
"""
import json
from pathlib import Path

from transformers import AutoTokenizer

import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent


def main():
    sets = U.load_eval_sets()
    out = {}
    for mk, cfg in U.MODELS.items():
        tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
        vocab = tok.get_vocab()
        unk = tok.unk_token_id
        cjk = U.cjk_range()
        unknown = {c for c in cjk if unk in tok(c, add_special_tokens=False)['input_ids']}
        known = [c for c in cjk if U.char_token_id(tok, vocab, c) is not None]
        r = dict(cjk_range_size=len(cjk), unknown_cjk=len(unknown), known_cjk_single_token=len(known))
        for split, df in sets.items():
            ids = [tok(s)['input_ids'] for s in df['zh']]
            tot = sum(map(len, ids))
            r[split] = dict(
                n_sentences=len(df),
                unk_token_share=sum(i == unk for q in ids for i in q) / tot,
                sentences_with_unk_token=sum(any(i == unk for i in q) for q in ids),
                sentences_with_unknown_cjk=sum(bool(unknown & set(s)) for s in df['zh']),
                # share of characters (non-space) that are unknown CJK, within sentences containing one
                unknown_char_share_affected=(lambda A: sum(c in unknown for s in A for c in s)
                                             / max(1, sum(not c.isspace() for s in A for c in s)))(
                    [s for s in df['zh'] if unknown & set(s)]),
            )
        out[mk] = r
        print(mk, r, flush=True)
    json.dump(out, open(ROOT / 'results' / 'coverage_stats.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
