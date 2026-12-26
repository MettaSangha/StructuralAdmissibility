"""Uncertainty, null models, and multiple-testing utilities.

These helpers support the methodology required by the research plan: bootstrap
uncertainty, permutation/surrogate nulls, and false-discovery control.  They do
not make a predictive claim; they quantify uncertainty under explicit null
models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np


@dataclass(frozen=True)
class BootstrapResult:
    estimate: float
    standard_error: float
    ci_low: float
    ci_high: float
    n_boot: int
    alpha: float
    block_length: int | None


@dataclass(frozen=True)
class PermutationResult:
    statistic: float
    p_value: float
    null_samples: np.ndarray
    n_permutations: int
    alternative: str


@dataclass(frozen=True)
class SurrogateTestResult:
    observed: float
    p_value: float
    surrogate_statistics: np.ndarray
    n_surrogates: int
    alternative: str


def bootstrap_ci(
    values: np.ndarray,
    *,
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    block_length: int | None = None,
) -> BootstrapResult:
    """Percentile bootstrap CI for a scalar statistic.

    If ``block_length`` is provided, a moving-block bootstrap is used; otherwise
    an i.i.d. bootstrap is used.  Block bootstrap is appropriate for
    weakly dependent time series, but the block length is a tuning choice.
    """

    x = np.asarray(values, dtype=float).ravel()
    if x.size < 2:
        raise ValueError("at least two observations are required")
    if not np.isfinite(x).all():
        raise ValueError("values contain non-finite values")
    if n_boot < 10:
        raise ValueError("n_boot must be at least 10")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    n = x.size
    if block_length is not None and (block_length < 2 or block_length > n):
        raise ValueError("block_length must be in [2, n]")

    rng = np.random.default_rng(seed)
    estimates = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        if block_length is None:
            idx = rng.integers(0, n, size=n)
            sample = x[idx]
        else:
            n_blocks = int(np.ceil(n / block_length))
            starts = rng.integers(0, n - block_length + 1, size=n_blocks)
            idx = np.concatenate([np.arange(s, s + block_length) for s in starts])[:n]
            sample = x[idx]
        estimates[b] = statistic(sample)
    estimate = float(statistic(x))
    low, high = np.quantile(estimates, [alpha / 2, 1 - alpha / 2])
    return BootstrapResult(
        estimate=estimate,
        standard_error=float(np.std(estimates, ddof=1)),
        ci_low=float(low),
        ci_high=float(high),
        n_boot=int(n_boot),
        alpha=float(alpha),
        block_length=block_length,
    )


def permutation_test_two_sample(
    x: np.ndarray,
    y: np.ndarray,
    *,
    statistic: Callable[[np.ndarray, np.ndarray], float] | None = None,
    n_permutations: int = 2000,
    alternative: str = "two-sided",
    seed: int = 0,
) -> PermutationResult:
    """Permutation test for a two-sample statistic.

    The default statistic is ``mean(x) - mean(y)``.  The null permutes group
    labels on the pooled sample.  This is not a time-series surrogate test;
    use block/phase surrogates for dependent data.
    """

    if alternative not in {"two-sided", "greater", "less"}:
        raise ValueError("alternative must be 'two-sided', 'greater', or 'less'")
    a = np.asarray(x, dtype=float).ravel()
    b = np.asarray(y, dtype=float).ravel()
    if a.size < 2 or b.size < 2:
        raise ValueError("each sample must contain at least two observations")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("inputs contain non-finite values")
    if statistic is None:
        def _default_statistic(u: np.ndarray, v: np.ndarray) -> float:
            return float(np.mean(u) - np.mean(v))

        statistic = _default_statistic

    observed = statistic(a, b)
    pooled = np.concatenate([a, b])
    n_a = a.size
    rng = np.random.default_rng(seed)
    null = np.empty(n_permutations, dtype=float)
    for i in range(n_permutations):
        rng.shuffle(pooled)
        null[i] = statistic(pooled[:n_a], pooled[n_a:])
    if alternative == "two-sided":
        p = float((np.sum(np.abs(null) >= abs(observed)) + 1) / (n_permutations + 1))
    elif alternative == "greater":
        p = float((np.sum(null >= observed) + 1) / (n_permutations + 1))
    else:
        p = float((np.sum(null <= observed) + 1) / (n_permutations + 1))
    return PermutationResult(
        statistic=float(observed),
        p_value=min(1.0, p),
        null_samples=null,
        n_permutations=int(n_permutations),
        alternative=alternative,
    )


def permutation_test_correlation(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_permutations: int = 2000,
    alternative: str = "two-sided",
    seed: int = 0,
) -> PermutationResult:
    """Permutation test for Pearson correlation (shuffles one variable)."""

    if alternative not in {"two-sided", "greater", "less"}:
        raise ValueError("alternative must be 'two-sided', 'greater', or 'less'")
    a = np.asarray(x, dtype=float).ravel()
    b = np.asarray(y, dtype=float).ravel()
    if a.size != b.size or a.size < 4:
        raise ValueError("x and y must have the same length >= 4")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("inputs contain non-finite values")
    if np.unique(a).size < 2 or np.unique(b).size < 2:
        raise ValueError("correlation is undefined for a constant variable")

    def corr(u: np.ndarray, v: np.ndarray) -> float:
        return float(np.corrcoef(u, v)[0, 1])

    observed = corr(a, b)
    rng = np.random.default_rng(seed)
    null = np.empty(n_permutations, dtype=float)
    for i in range(n_permutations):
        null[i] = corr(a, rng.permutation(b))
    if alternative == "two-sided":
        p = float((np.sum(np.abs(null) >= abs(observed)) + 1) / (n_permutations + 1))
    elif alternative == "greater":
        p = float((np.sum(null >= observed) + 1) / (n_permutations + 1))
    else:
        p = float((np.sum(null <= observed) + 1) / (n_permutations + 1))
    return PermutationResult(
        statistic=observed,
        p_value=min(1.0, p),
        null_samples=null,
        n_permutations=int(n_permutations),
        alternative=alternative,
    )


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (FDR control)."""

    p = np.asarray(pvals, dtype=float).ravel()
    if p.size == 0:
        return np.array([], dtype=float)
    if not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1):
        raise ValueError("p-values must be finite and in [0, 1]")
    n = p.size
    order = np.argsort(p)
    ranked = p[order]
    adjusted = ranked * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    out = np.empty(n, dtype=float)
    out[order] = adjusted
    return out


def holm_bonferroni(pvals: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (FWER control)."""

    p = np.asarray(pvals, dtype=float).ravel()
    if p.size == 0:
        return np.array([], dtype=float)
    if not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1):
        raise ValueError("p-values must be finite and in [0, 1]")
    n = p.size
    order = np.argsort(p)
    adjusted = np.empty(n, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        value = (n - rank) * p[idx]
        running = max(running, value)
        adjusted[idx] = min(1.0, running)
    return adjusted


def phase_randomized_surrogate(x: np.ndarray, *, seed: int = 0) -> np.ndarray:
    """Fourier phase-randomized surrogate with the same amplitude spectrum.

    The surrogate preserves the power spectrum (and hence approximately the
    linear autocorrelation) while destroying nonlinear/phase structure.  It is
    not a substitute for an appropriate economic null model.
    """

    v = np.asarray(x, dtype=float).ravel()
    if v.size < 4:
        raise ValueError("series must contain at least four observations")
    if not np.isfinite(v).all():
        raise ValueError("series contains non-finite values")
    n = v.size
    fft = np.fft.rfft(v - v.mean())
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0, 2 * np.pi, size=fft.size)
    phase[0] = 0.0
    if n % 2 == 0:
        phase[-1] = 0.0
    surrogate = np.fft.irfft(np.abs(fft) * np.exp(1j * phase), n=n)
    return surrogate + v.mean()


def surrogate_test(
    x: np.ndarray,
    statistic_fn: Callable[[np.ndarray], float],
    *,
    n_surrogates: int = 200,
    alternative: str = "greater",
    seed: int = 0,
    surrogate_fn: Callable[..., np.ndarray] = phase_randomized_surrogate,
) -> SurrogateTestResult:
    """Compare an observed statistic with phase-randomized surrogates."""

    if alternative not in {"greater", "less", "two-sided"}:
        raise ValueError("alternative must be 'greater', 'less', or 'two-sided'")
    v = np.asarray(x, dtype=float).ravel()
    if not np.isfinite(v).all():
        raise ValueError("series contains non-finite values")
    observed = float(statistic_fn(v))
    rng = np.random.default_rng(seed)
    stats = np.empty(n_surrogates, dtype=float)
    for i in range(n_surrogates):
        # The surrogate helper takes its own seed; derive one per replicate.
        s = surrogate_fn(v, seed=seed + 1 + i)
        stats[i] = statistic_fn(s)
    if alternative == "greater":
        p = (np.sum(stats >= observed) + 1) / (n_surrogates + 1)
    elif alternative == "less":
        p = (np.sum(stats <= observed) + 1) / (n_surrogates + 1)
    else:
        p = (np.sum(np.abs(stats) >= abs(observed)) + 1) / (n_surrogates + 1)
    return SurrogateTestResult(
        observed=observed,
        p_value=min(1.0, float(p)),
        surrogate_statistics=stats,
        n_surrogates=int(n_surrogates),
        alternative=alternative,
    )