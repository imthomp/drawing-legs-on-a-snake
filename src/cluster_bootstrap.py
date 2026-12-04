"""Character-clustered bootstrap primitives shared by paper analyses."""

import numpy as np


def cluster_groups(clusters):
    """Return index groups in the same sorted-key order as pandas ``groupby``."""
    clusters = np.asarray(clusters)
    return [np.flatnonzero(clusters == key) for key in sorted(set(clusters.tolist()))]


def clustered_mean_resamples(values, clusters, n_resamples, rng):
    """Bootstrap a mean by resampling clusters and retaining their full contents."""
    values = np.asarray(values)
    groups = cluster_groups(clusters)
    if not groups:
        raise ValueError('clustered bootstrap requires at least one observation')
    sums = np.array([values[group].sum() for group in groups])
    counts = np.array([len(group) for group in groups])
    sampled = rng.integers(0, len(groups), (n_resamples, len(groups)))
    return sums[sampled].sum(1) / counts[sampled].sum(1)
