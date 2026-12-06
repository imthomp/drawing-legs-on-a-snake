"""Into-Chinese analysis helpers (src/into_zh_analyze.py)."""
import pytest

from into_zh_analyze import per_sentence_counts, recall_diff_ci, subset


def test_per_sentence_counts_and_recall_difference():
    refs = ['大鹏飞', '赣南赣']
    m, r = per_sentence_counts(['大鹏', '赣'], refs, {'鹏', '赣'})
    assert list(m) == [1, 1] and list(r) == [1, 2]
    d = recall_diff_ci(['大鹏', '赣南赣'], ['大', '赣'], refs, {'鹏', '赣'}, B=200)
    assert d['diff'] == pytest.approx((3 - 1) / 3) and d['ci'][0] <= d['diff'] <= d['ci'][1]
    assert recall_diff_ci(['a'], ['b'], ['c'], {'鹏'}) is None


def test_subset_matches_untouched_predictions_by_english_source():
    un = {'en': ['A', 'B', 'C'], 'predictions': {'untouched': ['甲', '乙', '丙']}}
    assert subset(un, ['C', 'A']) == ['丙', '甲']
