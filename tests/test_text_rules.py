"""Character, name and marking rules the experiments are built on. These modules import torch/transformers, so the
tests skip where those are not installed (CI)."""
import pytest

pytest.importorskip('torch')
pytest.importorskip('transformers')

import json  # noqa: E402
from pathlib import Path  # noqa: E402

import unk_embedding_init as U  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def test_cjk_range_is_the_unified_block_plus_extension_a():
    r = U.cjk_range()
    assert r[0] == '一' and '鿿' in r and '㐀' in r and '䶿' in r
    assert len(r) == len(set(r)) == 0x9FFF - 0x4E00 + 1 + 0x4DBF - 0x3400 + 1


def test_cjk_range_size_is_the_paper_number():
    ssot = json.load(open(ROOT / 'results' / 'ssot.json'))
    assert ssot['CovCjkRange']['raw'] == len(U.cjk_range())


def test_ids_decomposition_parsing():
    comps = U.load_ids()
    assert set(comps['好']) == {'女', '子'} and set(comps['鹏']) >= {'朋', '鸟'}
    marks = set('⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻&;[]^$')
    assert not any(marks & set(v) for v in comps.values())
    assert not any(c in v for c, v in comps.items())  # a character is never its own component


def test_name_targets_need_a_pinyin_reading_of_an_unknown_character():
    import name_recovery as N
    assert N.targets('导演大鹏', 'Director Da Peng spoke in Paris.', {'鹏'}) == {'Peng'}
    assert N.targets('导演大鹏', 'Director Da Peng spoke.', {'赣'}) == set()


def test_judge_marks_every_unknown_character():
    from llm_word_judge import mark
    assert mark('大鹏在赣南', {'鹏', '赣'}) == '大【鹏】在【赣】南'
