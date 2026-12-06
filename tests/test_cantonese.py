"""Dictionary lookup order, romanization and the written-Cantonese register check (src/cantonese.py)."""
from cantonese import ZERO_CHARS, dictionary_text, jyutping_plain, parse_cccanto, register_score

CANTO = parse_cccanto([
    '# comment line',
    '揸 揸 [zha1] {zaa1} /to hold/to drive (a car)/',
    '揸車 揸车 [zha1 che1] {zaa1 ce1} /to drive a car/',
    '孭 孭 [mie1] {me1} /to carry on the back/ # adapted from cc-cedict',
    '喐手 喐手 [yu4 shou3] {juk1 sau2} /to start doing; to make a move/',
    'malformed line',
])


def test_parse_skips_comments_and_malformed_lines():
    assert [e[0] for e in CANTO] == ['揸', '揸車', '孭', '喐手']
    assert CANTO[0][3] == 'zaa1' and CANTO[0][4] == ['to hold', 'to drive (a car)']


def test_dictionary_order_single_then_cedict_then_words_then_none():
    assert dictionary_text('揸', CANTO, {'揸': ['cedict sense']}) == ('to hold; to drive (a car)', 'cc-canto')
    assert dictionary_text('攰', CANTO, {'攰': ['tired']}) == ('tired', 'cc-cedict')
    assert dictionary_text('喐', CANTO, {}) == ('喐手: to start doing; to make a move', 'cc-canto-words')
    assert dictionary_text('㤿', CANTO, {}) == (None, None)


def test_jyutping_without_tones():
    assert jyutping_plain('揸', CANTO) == 'zaa' and jyutping_plain('喐', CANTO) is None


def test_register_score_separates_cantonese_from_mandarin():
    assert register_score('佢係我嘅朋友，唔好咁講。') == (5, 0)
    assert register_score('他是我的朋友，不要這麼說。') == (0, 6)  # 他 是 的 不 這 麼
    assert register_score('你要什麼？') == (0, 1)  # 什麼 counts once, not also as 麼


def test_zero_chars_are_the_27_preregistered():
    assert len(ZERO_CHARS) == 27 and len(set(ZERO_CHARS)) == 27
