"""Agreement and multiple-testing statistics used for the human evaluation (src/analyze_human_eval.py)."""
from itertools import permutations

import numpy as np
import pytest

from analyze_human_eval import ckappa, fleiss, holm, kripp_ordinal, norm_label, wkappa


def test_norm_label_aliases():
    assert [norm_label(x) for x in ['Y', ' p ', 'partial', 'No', None, '']] == ['yes', 'partly', 'partly', 'no', '', '']


def test_holm_known_values_and_order_preserved():
    assert np.allclose(holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])
    assert np.allclose(holm(np.array([0.5, 0.9])), [1.0, 1.0])  # capped at 1


def test_fleiss_matches_textbook_example():
    # Fleiss' kappa worked example (10 subjects, 14 raters, 5 categories): kappa = 0.210
    M = np.array([[0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6], [0, 3, 9, 2, 0], [2, 2, 8, 1, 1],
                  [7, 7, 0, 0, 0], [3, 2, 6, 3, 0], [2, 5, 3, 2, 2], [6, 5, 2, 1, 0], [0, 2, 2, 3, 7]])
    assert fleiss(M) == pytest.approx(0.210, abs=5e-4)


def _kripp_reference(R):
    """Ordinal Krippendorff's alpha from the coincidence matrix (independent of the code under test)."""
    vals = sorted(set(R.flatten())); ix = {v: i for i, v in enumerate(vals)}; k = len(vals)
    o = np.zeros((k, k))
    for u in range(R.shape[1]):
        col = R[:, u]; m = len(col)
        for i, j in permutations(range(m), 2):
            o[ix[col[i]], ix[col[j]]] += 1 / (m - 1)
    n_c = o.sum(1); n = n_c.sum()
    d2 = np.array([[(n_c[min(a, b):max(a, b) + 1].sum() - (n_c[a] + n_c[b]) / 2) ** 2 for b in range(k)] for a in range(k)])
    Do = (o * d2).sum() / n; De = (np.outer(n_c, n_c) * d2).sum() / (n * (n - 1))
    return 1 - Do / De


@pytest.mark.parametrize('seed', range(5))
def test_kripp_ordinal_matches_coincidence_matrix_definition(seed):
    rng = np.random.default_rng(seed)
    truth = rng.integers(0, 3, 60)
    R = np.stack([np.where(rng.random(60) < 0.7, truth, rng.integers(0, 3, 60)) for _ in range(3)])
    assert kripp_ordinal(R) == pytest.approx(_kripp_reference(R), abs=1e-9)


def test_kripp_and_kappas_are_one_under_perfect_agreement():
    a = np.array([0, 1, 2, 2, 1, 0, 2])
    assert kripp_ordinal(np.stack([a, a, a])) == pytest.approx(1.0)
    assert wkappa(a, a) == pytest.approx(1.0)
    assert ckappa(a > 0, a > 0) == pytest.approx(1.0)


def test_wkappa_matches_sklearn_linear_weights():
    sk = pytest.importorskip('sklearn.metrics')
    rng = np.random.default_rng(1); a = rng.integers(0, 3, 80); b = np.where(rng.random(80) < 0.6, a, rng.integers(0, 3, 80))
    assert wkappa(a, b) == pytest.approx(sk.cohen_kappa_score(a, b, weights='linear'), abs=1e-9)


def test_ckappa_matches_sklearn():
    sk = pytest.importorskip('sklearn.metrics')
    rng = np.random.default_rng(2); a = rng.random(80) < 0.4; b = np.where(rng.random(80) < 0.7, a, rng.random(80) < 0.5)
    assert ckappa(a, b) == pytest.approx(sk.cohen_kappa_score(a, b), abs=1e-9)
