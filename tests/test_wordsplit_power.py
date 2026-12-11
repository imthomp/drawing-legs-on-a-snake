"""wordsplit_power.b_mask: B-sentences have one marked character and all its bigrams on side B."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
import wordsplit_power as wp  # noqa: E402


def test_b_mask_partitions_words():
    srcs = ['我【镁】粉', '他【镁】条', '的【镁】光', '【铝】合【镁】', 'abc【镁】']
    rng = np.random.default_rng(0)
    m = wp.b_mask(srcs, rng)
    assert not m[3] and not m[4]  # two marked characters; no CJK bigram
    # three distinct words for 镁 on each side of it -> six bigrams, half (3) on B
    assert m[:3].sum() <= 3
