"""Coverage matching for the information-matching robustness check."""
from coverage_matched import covered_chars, marked


def test_covered_chars_needs_a_low_rank_pair_in_every_arm():
    rows = {'synth': [{'char': 'a', 'rank': 0}, {'char': 'b', 'rank': 0}, {'char': 'c', 'rank': 0}],
            'nodict': [{'char': 'a', 'rank': 3}, {'char': 'b', 'rank': 12}, {'char': 'c', 'rank': 0}],
            'def': [{'char': 'a', 'rank': 9}, {'char': 'b', 'rank': 0}]}
    assert covered_chars(rows) == {'a'}  # b only beyond rank 10 in nodict; c missing in def


def test_marked_returns_every_bracketed_character():
    assert marked('走进【赣】南，【鹏】飞') == ['赣', '鹏'] and marked('没有') == []
