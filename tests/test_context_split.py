"""context_split: the bigram and seen/new labelling rules."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
import context_split as cs  # noqa: E402


def test_bigrams_are_cjk_pairs_containing_the_character():
    assert cs.bigrams('含有钾、【镁】等元素', '镁') == {'镁等'}  # 、镁 is not two CJK characters
    assert cs.bigrams('【镁】', '镁') == set()


def test_label_seen_new_and_fresh():
    ex = {'镁': ['补充镁等矿物质']}
    assert cs.label('含有钾、【镁】等元素', ex, set()) == ('seen', 'fresh')
    assert cs.label('镁合金：【镁】合金很轻', {'镁': ['他吃了镁片']}, {'镁'}) == ('new', 'reused')
    assert cs.label('【镁】和【钙】', ex, set()) is None
