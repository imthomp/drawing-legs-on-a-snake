"""Breadth-audit counting (src/unk_audit.py)."""
import pytest

from unk_audit import audit_language, is_letter, unreadable


def test_audit_language_counts_sentences_chars_and_distinct():
    r = audit_language(['ab c', 'xx', 'ax'], bad={'x'})
    assert r['n_sent'] == 3 and r['affected_share'] == pytest.approx(2 / 3)
    assert r['unk_per_1k_chars'] == pytest.approx(1000 * 3 / 7)  # 3 x's among 7 non-space characters
    assert r['distinct_unreadable'] == 1 and r['examples'] == 'x'


def test_unreadable_uses_the_unknown_token_of_a_lone_character():
    class Tok:
        unk_token_id = 3

        def __call__(self, s, add_special_tokens=False):
            return {'input_ids': [3] if s in {'鹏', '赣'} else [10]}
    assert unreadable(Tok(), {'鹏', '大', '赣'}) == {'鹏', '赣'}


def test_letter_only_counts_ignore_punctuation():
    r = audit_language(['a“b', 'ӐӑӖ'], bad={'“', 'Ӑ'})
    assert r['affected_share'] == 1.0 and r['letter_affected_share'] == 0.5
    assert r['distinct_unreadable_letters'] == 1 and r['letter_examples'] == 'Ӑ'
    assert is_letter('Ӑ') and is_letter('鹏') and is_letter('\u0301') and not is_letter('“') and not is_letter('7')


def test_renamed_flores_codes_map_to_nllb_codes():
    from unk_audit import NLLB_ALIAS
    assert NLLB_ALIAS['cmn_Hans'] == 'zho_Hans' and NLLB_ALIAS['fil_Latn'] == 'tgl_Latn'
    assert 'sat_Olck' not in NLLB_ALIAS  # different script from NLLB's sat_Beng: genuinely unsupported
