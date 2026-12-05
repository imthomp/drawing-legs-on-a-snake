"""Helpers of the pre-registered hinge check (src/hinge_check.py)."""
import numpy as np
import pytest

pytest.importorskip('sklearn')
from hinge_check import boot_diff, holm, stat  # noqa: E402


def test_stat_is_mean_or_pooled_ratio():
    assert stat(np.array([1.0, 0.0, 1.0])) == pytest.approx(2 / 3)
    assert stat((np.array([1.0, 0.0]), np.array([2.0, 1.0]))) == pytest.approx(1 / 3)  # 1 hit over 3 targets, not mean of 1/2 and 0


def test_boot_diff_matches_direct_difference_on_identity_resample():
    a, b = np.array([1.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0])
    assert boot_diff(a, b, np.array([[0, 1, 2]]))[0] == pytest.approx(stat(a) - stat(b))
    ta, tb = (np.array([1.0, 1.0]), np.array([2.0, 1.0])), (np.array([0.0, 1.0]), np.array([2.0, 1.0]))
    assert boot_diff(ta, tb, np.array([[0, 1]]))[0] == pytest.approx(stat(ta) - stat(tb))


def test_holm():
    assert np.allclose(holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])
