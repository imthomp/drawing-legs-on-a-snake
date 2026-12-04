"""Small, testable vector operations used to construct zero-data priors.

The experiment driver remains responsible for choosing source vectors and the
target norm.  This module only implements the paper-facing row arithmetic.
"""

import numpy as np


def rescale_row(row, target_norm, eps=1e-6):
    """Return a NumPy row with norm ``target_norm`` (or the epsilon-clamped analogue)."""
    row = np.asarray(row)
    return row * (target_norm / max(np.linalg.norm(row), eps))


def unit_normalize_rows(rows):
    """Unit-normalize a matrix row-wise, preserving NumPy or torch arithmetic."""
    if isinstance(rows, np.ndarray):
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)
    return rows / rows.norm(dim=1, keepdim=True)


def combine_meaning_pinyin(meaning_rows, pinyin_rows, meaning_weight=2):
    """Combine unit meaning and pinyin rows at the paper's default 2:1 weighting."""
    return meaning_weight * unit_normalize_rows(meaning_rows) + unit_normalize_rows(pinyin_rows)


def stack_variant_rows(base_rows, replacements, target_norm):
    """Copy ``base_rows`` and overwrite selected rows with norm-matched variants.

    ``replacements`` maps integer row indices to NumPy-compatible vectors.  The
    function intentionally operates on NumPy arrays because the source rows in
    the experiment are frozen CPU embedding rows.
    """
    rows = np.asarray(base_rows).copy()
    for index, row in replacements.items():
        rows[index] = rescale_row(row, target_norm)
    return rows
