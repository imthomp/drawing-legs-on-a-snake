"""Toy-data regression tests for the zero-data prior row arithmetic."""

import numpy as np
import pytest

from prior_math import combine_meaning_pinyin, rescale_row, stack_variant_rows


def test_rescale_row_matches_the_original_inline_expression():
    row = np.array([3.0, 4.0, 0.0], dtype=np.float32)
    target = 7.5
    old = row * (target / max(np.linalg.norm(row), 1e-6))
    np.testing.assert_array_equal(rescale_row(row, target), old)


def test_rescale_row_clamps_a_zero_norm():
    np.testing.assert_array_equal(rescale_row(np.zeros(3), 2.0), np.zeros(3))


def test_meaning_pinyin_combination_is_two_to_one_after_unit_normalization():
    meaning = np.array([[3.0, 4.0], [0.0, 2.0]])
    pinyin = np.array([[0.0, 5.0], [4.0, 0.0]])
    old = 2 * meaning / np.linalg.norm(meaning, axis=1, keepdims=True)
    old += pinyin / np.linalg.norm(pinyin, axis=1, keepdims=True)
    np.testing.assert_array_equal(combine_meaning_pinyin(meaning, pinyin), old)


def test_variant_stacking_replaces_only_covered_rows_and_rescales_them():
    base = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    got = stack_variant_rows(base, {1: np.array([3.0, 4.0])}, target_norm=10.0)
    np.testing.assert_array_equal(got[[0, 2]], base[[0, 2]])
    np.testing.assert_allclose(got[1], [6.0, 8.0])
    np.testing.assert_array_equal(base[1], [2.0, 2.0])


def test_torch_path_matches_the_original_inline_expression_if_available():
    torch = pytest.importorskip('torch')
    meaning = torch.tensor([[3.0, 4.0], [0.0, 2.0]])
    pinyin = torch.tensor([[0.0, 5.0], [4.0, 0.0]])
    old = 2 * meaning / meaning.norm(dim=1, keepdim=True) + pinyin / pinyin.norm(dim=1, keepdim=True)
    assert torch.equal(combine_meaning_pinyin(meaning, pinyin), old)
