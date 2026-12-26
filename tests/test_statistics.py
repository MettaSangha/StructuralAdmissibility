"""Regression tests for fold-aware block bootstrap/permutation."""

import numpy as np
import pytest

from sa.statistics import block_permutation_incremental, moving_block_bootstrap_incremental


def _paired_data():
    rng = np.random.default_rng(7)
    n = 120
    y = rng.normal(size=n)
    baseline = y + rng.normal(scale=0.5, size=n)
    candidate = y + rng.normal(scale=0.35, size=n)
    return y, candidate, baseline


def test_fold_bootstrap_handles_fold_shorter_than_block():
    """A short final fold must not reduce the block length to zero."""

    y, candidate, baseline = _paired_data()
    folds = np.r_[np.zeros(100, dtype=int), np.ones(20, dtype=int)]
    result = moving_block_bootstrap_incremental(
        y,
        candidate,
        baseline,
        kind="regression",
        primary_metric="r2",
        block_length=10,
        n_boot=200,
        seed=0,
        fold_ids=folds,
    )
    assert np.isfinite([result.estimate, result.ci_low, result.ci_high]).all()
    assert result.ci_low < result.ci_high


def test_fold_permutation_handles_fold_shorter_than_block():
    y, candidate, baseline = _paired_data()
    folds = np.r_[np.zeros(100, dtype=int), np.ones(20, dtype=int)]
    result = block_permutation_incremental(
        y,
        candidate,
        baseline,
        kind="regression",
        primary_metric="r2",
        block_length=10,
        n_permutations=200,
        seed=1,
        fold_ids=folds,
    )
    assert np.isfinite(result.statistic)
    assert 0.0 <= result.p_value <= 1.0


def test_fold_bootstrap_rejects_mismatched_fold_ids():
    y, candidate, baseline = _paired_data()
    folds = np.zeros(len(y) - 1, dtype=int)
    with pytest.raises(ValueError):
        moving_block_bootstrap_incremental(
            y,
            candidate,
            baseline,
            kind="regression",
            primary_metric="r2",
            block_length=10,
            n_boot=50,
            seed=0,
            fold_ids=folds,
        )