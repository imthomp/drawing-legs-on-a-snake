"""Parsing and filtering of LLM-written example pairs (src/llm_teacher_data.py)."""
from llm_teacher_data import filter_pairs, ngrams, parse_pairs


def test_parse_pairs_tolerates_fences_and_prose():
    text = 'Sure!\n```json\n[{"zh": "他很高兴。", "en": "He is happy."}, {"zh": "", "en": "x"}, {"en": "no zh"}]\n```'
    assert parse_pairs(text) == [('他很高兴。', 'He is happy.')]
    assert parse_pairs('no json here') == [] and parse_pairs('[not json') == []


def test_filter_requires_the_character_and_drops_duplicates():
    kept, drops = filter_pairs('鹏', [('大鹏展翅。', 'a'), ('大鹏展翅。', 'b'), ('没有那个字。', 'c')], set())
    assert kept == [('大鹏展翅。', 'a')] and drops == {'no_char': 1, 'leak': 0, 'dup': 1}


def test_leak_guard_drops_twelve_character_overlap_with_test_sentences():
    test = '国有企业和优势民营企业走进赣南革命老区。'
    leak = ngrams(test)
    copy = test[:14] + '。'  # shares a 12-character substring
    novel = '赣南的橙子很好吃，我们常常买。'
    kept, drops = filter_pairs('赣', [(copy, 'x'), (novel, 'y')], leak)
    assert kept == [(novel, 'y')] and drops['leak'] == 1
