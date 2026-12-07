"""Similarity measures of the contamination check (src/contamination_check.py)."""
from contamination_check import lcs_len, near_duplicate


def test_lcs_len():
    assert lcs_len('国有企业走进赣南', '我们走进赣南了') == 4 and lcs_len('abc', 'xyz') == 0


def test_near_duplicate_thresholds_are_fixed():
    assert near_duplicate(8, 0.0) and near_duplicate(0, 50.0)
    assert not near_duplicate(7, 49.9)
