import numpy as np
import pytest

import sa
from sa.validation import (
    benjamini_hochberg,
    bootstrap_ci,
    holm_bonferroni,
    permutation_test_correlation,
    permutation_test_two_sample,
    phase_randomized_surrogate,
    surrogate_test,
)


def test_bootstrap_ci_covers_known_mean():
    rng = np.random.default_rng(0)
    x = rng.normal(0.5, 1.0, 500)
    result = bootstrap_ci(x, n_boot=500, seed=0)
    assert result.ci_low < 0.5 < result.ci_high
    assert result.standard_error > 0.0
    assert result.n_boot == 500


def test_block_bootstrap_runs_and_is_finite():
    rng = np.random.default_rng(1)
    x = rng.normal(size=500)
    result = bootstrap_ci(x, block_length=20, n_boot=200, seed=0)
    assert np.isfinite([result.estimate, result.ci_low, result.ci_high]).all()


def test_permutation_test_two_sample_detects_shift():
    rng = np.random.default_rng(2)
    x = rng.normal(1.0, 1.0, 500)
    y = rng.normal(0.0, 1.0, 500)
    result = permutation_test_two_sample(x, y, n_permutations=500, seed=0)
    assert result.p_value < 0.01
    assert result.statistic > 0.0


def test_permutation_test_correlation_detects_relationship():
    rng = np.random.default_rng(3)
    x = rng.normal(size=500)
    y = x + 0.1 * rng.normal(size=500)
    result = permutation_test_correlation(x, y, n_permutations=500, seed=0)
    assert result.p_value < 0.01
    assert result.statistic > 0.5


def test_bh_and_holm_known_adjustments():
    p = np.array([0.01, 0.02, 0.03, 0.04])
    bh = benjamini_hochberg(p)
    np.testing.assert_allclose(bh, np.array([0.04, 0.04, 0.04, 0.04]))
    holm = holm_bonferroni(p)
    np.testing.assert_allclose(holm, np.array([0.04, 0.06, 0.06, 0.06]))


def test_phase_surrogate_preserves_variance_and_autocorrelation():
    rng = np.random.default_rng(4)
    x = np.zeros(2000)
    for t in range(1, len(x)):
        x[t] = 0.8 * x[t - 1] + rng.normal()
    sur = phase_randomized_surrogate(x, seed=0)
    assert np.var(sur) == pytest.approx(np.var(x), rel=0.05)
    ac_obs = np.corrcoef(x[:-1], x[1:])[0, 1]
    ac_sur = np.corrcoef(sur[:-1], sur[1:])[0, 1]
    assert abs(ac_sur - ac_obs) < 0.15
    assert not np.allclose(x, sur)


def test_surrogate_test_detects_periodicity():
    n = 2000
    t = np.arange(n)
    x = np.sin(2 * np.pi * 0.1 * t) + 0.01 * np.random.default_rng(5).normal(size=n)
    statistic = lambda v: np.corrcoef(
        v, np.sin(2 * np.pi * 0.1 * t)
    )[0, 1]
    result = surrogate_test(x, statistic, n_surrogates=200, seed=0)
    assert result.observed > 0.9
    assert result.p_value < 0.01


def test_surrogate_test_mean_is_preserved():
    rng = np.random.default_rng(6)
    x = rng.normal(1.0, 1.0, 500)
    result = surrogate_test(x, np.mean, n_surrogates=100, seed=0)
    assert result.p_value == pytest.approx(1.0)