"""Breadth-audit counting (src/unk_audit.py)."""
import pytest

from unk_audit import audit_language, unreadable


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
