"""Clustered recovered-share CIs (src/recovered_ci.py)."""
import numpy as np

from recovered_ci import cell_resamples, share


def test_shared_draw_makes_identical_systems_identical_in_every_resample():
    ok = {'mean': np.array([0, 0, 1, 0.]), 'full50': np.array([1, 1, 1, 0.]), 'v': np.array([1, 1, 1, 0.])}
    r = cell_resamples(ok, ['a', 'a', 'b', 'c'], list(ok), 200, np.random.default_rng(0))
    assert np.array_equal(r['v'], r['full50'])
    s = share(r, 'v')
    assert np.allclose(s[~np.isnan(s)], 1.0)  # variant == full data -> recovered share 1 whenever defined


def test_share_point_value():
    rates = {'mean': np.array([0.1]), 'full50': np.array([0.3]), 'v': np.array([0.25])}
    assert np.isclose(share(rates, 'v')[0], 0.75)
