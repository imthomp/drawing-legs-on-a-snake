"""Regression tests for the character-clustered mean bootstrap."""

import numpy as np
import pandas as pd

from cluster_bootstrap import cluster_groups, clustered_mean_resamples


def legacy_resamples(values, clusters, n_resamples, seed):
    groups = pd.Series(np.arange(len(values))).groupby(clusters).apply(list).tolist()
    sums = np.array([values[group].sum() for group in groups])
    counts = np.array([len(group) for group in groups])
    sampled = np.random.default_rng(seed).integers(0, len(groups), (n_resamples, len(groups)))
    return sums[sampled].sum(1) / counts[sampled].sum(1)


def test_cluster_groups_match_pandas_sorted_group_order():
    clusters = np.array(['鹏', '安', '鹏', '中', '安'])
    assert [group.tolist() for group in cluster_groups(clusters)] == [[3], [1, 4], [0, 2]]


def test_clustered_resamples_are_byte_identical_to_inline_implementation():
    values = np.array([1.0, -1.0, 0.0, 1.0, 1.0, -1.0])
    clusters = np.array(['乙', '甲', '乙', '丙', '甲', '丁'])
    expected = legacy_resamples(values, clusters, 100, seed=17)
    got = clustered_mean_resamples(values, clusters, 100, np.random.default_rng(17))
    np.testing.assert_array_equal(got, expected)


def test_clustered_resamples_preserve_cluster_sizes():
    values = np.array([1.0, 1.0, 0.0])
    clusters = np.array(['large', 'large', 'small'])
    got = clustered_mean_resamples(values, clusters, 200, np.random.default_rng(0))
    assert set(got) <= {0.0, 0.5, 2 / 3, 1.0}


def test_empty_input_is_rejected():
    try:
        clustered_mean_resamples([], [], 10, np.random.default_rng(0))
    except ValueError as error:
        assert 'at least one observation' in str(error)
    else:
        raise AssertionError('empty clustered bootstrap should fail')
