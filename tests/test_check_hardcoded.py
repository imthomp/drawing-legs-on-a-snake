"""The hand-typed-number scanner (scripts/check_hardcoded.py) and the rule it enforces on the paper."""
from pathlib import Path

from scripts import check_hardcoded as ch

ROOT = Path(__file__).resolve().parent.parent


def test_flags_literal_numbers_but_not_macros_comments_or_allowed_names(tmp_path):
    f = tmp_path / 'x.tex'
    f.write_text('The gain is 4.2 points.\nThe gain is \\ZRConfMin{} points. % 99 in a comment\n'
                 'We use NLLB-3.3B and COMET-22.\n', encoding='utf-8')
    flagged, pend = ch.scan(f, whole=True)
    assert [num for _, _, num, _ in flagged] == ['4.2'] and pend == []


def test_pending_markers_are_reported(tmp_path):
    f = tmp_path / 'x.tex'
    f.write_text('\\PENDINGNOTE{fill me}\n', encoding='utf-8')
    assert len(ch.scan(f, whole=True)[1]) == 1


def test_paper_has_no_hand_typed_numbers():
    flagged, _ = ch.scan(ch.TEX)
    for f in ch.EXTRA:
        flagged += ch.scan(f, whole=True)[0]
    assert flagged == []
