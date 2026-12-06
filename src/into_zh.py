"""into_zh.py — Pieces for translating INTO Chinese with new character rows (pre-registered in
notes/prereg_into_zh.md). The zh->en experiments only read the new rows; here the decoder must also write them.

encode_target   Chinese reference -> NLLB target ids, with each <unk>-mapped span expanded to per-character new ids
decode_with_new generated ids (possibly including new ids beyond the original vocabulary) -> text
char_scores     recall and precision of a set of characters (e.g. the unknown or held-out ones) against references
writable_ids    new ids the decoder may emit: characters with training data in this run, plus those under test
"""
from collections import Counter


def encode_target(tok, text, newmap, max_len=128):
    """Target ids for `text` (tokenizer's tgt_lang prefix and eos included), with every <unk> piece whose span holds
    characters in newmap replaced by one new id per such character, as the source-side encoder does."""
    e = tok(text_target=text, return_offsets_mapping=True, truncation=True, max_length=max_len)
    ids = []
    for i, (a, b) in zip(e['input_ids'], e['offset_mapping']):
        if i == tok.unk_token_id and newmap and any(c in newmap for c in text[a:b]):
            ids.extend(newmap.get(c, tok.unk_token_id) for c in text[a:b] if not c.isspace())
        else:
            ids.append(i)
    return ids[:max_len]


def decode_with_new(tok, ids, inv_newmap):
    """Text for generated ids: original-vocabulary pieces through the tokenizer's piece->string decoding, new ids as
    their characters, special tokens dropped."""
    special = set(tok.all_special_ids)
    pieces = [inv_newmap[i] if i in inv_newmap else tok.convert_ids_to_tokens(int(i)) for i in ids if int(i) not in special]
    return tok.convert_tokens_to_string(pieces).strip()


def char_scores(hyps, refs, chars):
    """Occurrence-level recall (matched / reference occurrences) and precision (matched / hypothesis occurrences) of the
    characters in `chars`, matching within each sentence (min of counts per character)."""
    ref_n = hyp_n = match = 0
    for h, r in zip(hyps, refs):
        rc = Counter(c for c in r if c in chars); hc = Counter(c for c in h if c in chars)
        ref_n += sum(rc.values()); hyp_n += sum(hc.values())
        match += sum(min(n, hc[c]) for c, n in rc.items())
    return dict(recall=match / ref_n if ref_n else None, precision=match / hyp_n if hyp_n else None,
                ref_occurrences=ref_n, hyp_occurrences=hyp_n, matched=match)


def writable_ids(newmap, train_targets, extra_chars=()):
    """New ids the decoder may generate: characters that occur in the run's training targets (so their rows were trained)
    plus `extra_chars` (e.g. held-out characters under test). Every other new row stays at its untrained initialization
    and would compete at the tied output layer with thousands of identical rows, so it is masked as in the zh->en fix."""
    seen = {c for t in train_targets for c in t if c in newmap}
    return sorted(newmap[c] for c in seen | {c for c in extra_chars if c in newmap})
