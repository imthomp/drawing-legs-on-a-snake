"""Target-side encoding, decoding with new ids, and the character recall/precision metric (src/into_zh.py)."""
import pytest

from into_zh import char_scores, decode_with_new, encode_target, writable_ids


def test_char_scores_matches_within_sentence_with_counts():
    s = char_scores(['大鹏鹏飞', '没有'], ['大鹏飞了', '赣南'], {'鹏', '赣'})
    assert s['ref_occurrences'] == 2 and s['hyp_occurrences'] == 2 and s['matched'] == 1
    assert s['recall'] == pytest.approx(0.5) and s['precision'] == pytest.approx(0.5)
    assert char_scores(['a'], ['b'], {'鹏'})['recall'] is None


@pytest.fixture(scope='module')
def nllb():
    transformers = pytest.importorskip('transformers')
    try:
        return transformers.AutoTokenizer.from_pretrained('facebook/nllb-200-distilled-600M', src_lang='eng_Latn', tgt_lang='zho_Hans')
    except Exception:
        pytest.skip('NLLB tokenizer not available offline')


def test_target_encoding_expands_unknown_characters_and_decodes_back(nllb):
    unknown = [c for c in '鹏赣' if nllb.unk_token_id in nllb(c, add_special_tokens=False)['input_ids']]
    assert unknown, 'test needs characters NLLB cannot read'
    start = len(nllb)
    newmap = {c: start + k for k, c in enumerate(unknown)}
    text = '大鹏去了赣南。'
    ids = encode_target(nllb, text, newmap)
    assert nllb.unk_token_id not in ids and all(newmap[c] in ids for c in unknown)
    assert ids[0] == nllb.convert_tokens_to_ids('zho_Hans') and ids[-1] == nllb.eos_token_id
    assert decode_with_new(nllb, ids, {v: k for k, v in newmap.items()}) == text


def test_target_encoding_without_newmap_keeps_unk(nllb):
    assert nllb.unk_token_id in encode_target(nllb, '大鹏去了赣南。', None)


def test_writable_ids_are_trained_characters_plus_those_under_test():
    newmap = {'鹏': 100, '赣': 101, '亩': 102, '乍': 103}
    assert writable_ids(newmap, ['大鹏飞', '五亩地', 'no new chars']) == [100, 102]
    assert writable_ids(newmap, ['大鹏飞'], extra_chars='乍X') == [100, 103]  # characters outside newmap are ignored
