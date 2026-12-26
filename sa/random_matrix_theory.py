"""Random matrix theory (RMT) for correlation/covariance spectra.

This module implements the Marchenko-Pastur (MP) law, noise-edge detection,
simple eigenvalue denoising, and eigenvector participation diagnostics.  It is
designed for independently testable simulations, not for a claim that any
particular denoising rule improves forecasts.

Conventions
-----------
For an ``n x p`` data matrix ``X`` with centered columns and
``S = X^T X / n`` (biased covariance), the MP law applies when rows are
i.i.d. with covariance ``sigma^2 I`` and ``q = p / n``.  The support is
``[(1 - sqrt(q))^2 sigma^2, (1 + sqrt(q))^2 sigma^2]``.  For ``q > 1`` there
is an additional point mass at zero; this module's CDF accounts for it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
from scipy.integrate import quad
from scipy.stats import ks_1samp


def _support(q: float, sigma2: float = 1.0) -> tuple[float, float]:
    if q <= 0:
        raise ValueError("q must be positive")
    root = np.sqrt(q)
    return ((1.0 - root) ** 2 * sigma2, (1.0 + root) ** 2 * sigma2)


def noise_edge(q: float, sigma2: float = 1.0) -> tuple[float, float]:
    """MP lower/upper edges for ``q = p/n``."""

    return _support(q, sigma2)


def marchenko_pastur_pdf(
    x: float | np.ndarray,
    q: float,
    sigma2: float = 1.0,
) -> float | np.ndarray:
    """Marchenko-Pastur density (continuous part).

    For ``q > 1`` the density is the continuous part; the remaining
    probability is a point mass at zero.  The formula is evaluated as zero
    outside the support.
    """

    if q <= 0:
        raise ValueError("q must be positive")
    a, b = _support(q, sigma2)

    def pdf_one(t: float) -> float:
        if t <= 0 or t < a or t > b:
            return 0.0
        return float(
            np.sqrt((b - t) * (t - a)) / (2.0 * np.pi * sigma2 * q * t)
        )

    arr = np.asarray(x, dtype=float)
    if arr.ndim == 0:
        return pdf_one(float(arr))
    out = np.zeros_like(arr, dtype=float)
    flat = out.reshape(-1)
    for i, t in enumerate(arr.reshape(-1)):
        flat[i] = pdf_one(float(t))
    return out if arr.ndim else out[()]


def marchenko_pastur_cdf(
    x: float | np.ndarray,
    q: float,
    sigma2: float = 1.0,
) -> float | np.ndarray:
    """CDF of the Marchenko-Pastur distribution (including the zero mass)."""

    if q <= 0:
        raise ValueError("q must be positive")
    a, b = _support(q, sigma2)
    mass_zero = max(0.0, 1.0 - 1.0 / q) if q > 1 else 0.0

    def cdf_one(t: float) -> float:
        if t <= 0:
            return mass_zero
        if t < a:
            return mass_zero
        if t >= b:
            return 1.0
        integral, _ = quad(
            lambda u: marchenko_pastur_pdf(u, q, sigma2),
            a,
            t,
            limit=100,
        )
        # For q > 1 the density integrates to 1/q; add the zero mass.
        return float(min(1.0, mass_zero + integral))

    arr = np.asarray(x, dtype=float)
    if arr.ndim == 0:
        return cdf_one(float(arr))
    out = np.array([cdf_one(float(t)) for t in arr.reshape(-1)], dtype=float)
    return out.reshape(arr.shape)


def sample_covariance(X: np.ndarray, *, bias: bool = True) -> np.ndarray:
    """Sample covariance with a clear divisor convention.

    ``bias=True`` divides by ``n`` (the convention used by the MP law);
    ``bias=False`` divides by ``n - 1``.
    """

    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be 2-D")
    n, p = X.shape
    if n < 2 or p < 1:
        raise ValueError("X must have at least 2 rows and 1 column")
    if not np.isfinite(X).all():
        raise ValueError("X contains non-finite values")
    centered = X - X.mean(axis=0, keepdims=True)
    denom = n if bias else n - 1
    cov = centered.T @ centered / denom
    return (cov + cov.T) / 2.0


def correlation_matrix(X: np.ndarray) -> np.ndarray:
    """Pearson correlation matrix from centered columns."""

    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be 2-D")
    cov = sample_covariance(X, bias=True)
    sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    if np.any(sd <= 0) or not np.isfinite(sd).all():
        raise ValueError("correlation matrix requires positive column variances")
    corr = cov / np.outer(sd, sd)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return (corr + corr.T) / 2.0


def eigenvector_participation_ratio(vector: np.ndarray) -> float:
    """Participation ratio ``1 / sum(p_i^2)`` for ``p_i = v_i^2 / sum(v^2)``."""

    v = np.asarray(vector, dtype=float).ravel()
    if not np.isfinite(v).all():
        raise ValueError("vector contains non-finite values")
    s = float(np.sum(v * v))
    if s <= 0:
        return 0.0
    p = (v * v) / s
    return float(1.0 / np.sum(p * p))


@dataclass(frozen=True)
class SpectralSummary:
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    condition_number: float
    eigenvalue_participation_ratio: float
    top_eigenvalue_share: float

    def as_dict(self) -> dict[str, float | np.ndarray]:
        return {
            "eigenvalues": self.eigenvalues,
            "eigenvectors": self.eigenvectors,
            "condition_number": float(self.condition_number),
            "eigenvalue_participation_ratio": float(
                self.eigenvalue_participation_ratio
            ),
            "top_eigenvalue_share": float(self.top_eigenvalue_share),
        }


def spectral_summary(cov: np.ndarray) -> SpectralSummary:
    """Eigen-decomposition summary of a symmetric covariance/correlation matrix."""

    cov = np.asarray(cov, dtype=float)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError("cov must be a square matrix")
    if not np.isfinite(cov).all():
        raise ValueError("cov contains non-finite values")
    eigvals, eigvecs = np.linalg.eigh((cov + cov.T) / 2.0)
    eigvals = eigvals[::-1]
    eigvecs = eigvecs[:, ::-1]
    total = float(eigvals.sum())
    if total <= 0:
        cond = 1.0
        pr = 0.0
        share = 0.0
    else:
        cond = float(eigvals[0] / eigvals[-1]) if eigvals[-1] > 0 else float("inf")
        p = np.clip(eigvals, 0.0, None) / total
        pr = float(1.0 / np.sum(p * p))
        share = float(eigvals[0] / total)
    return SpectralSummary(
        eigenvalues=eigvals,
        eigenvectors=eigvecs,
        condition_number=cond,
        eigenvalue_participation_ratio=pr,
        top_eigenvalue_share=share,
    )


def denoise_covariance(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    q: float,
    *,
    sigma2: float = 1.0,
    method: str = "clip",
) -> tuple[np.ndarray, np.ndarray]:
    """Simple MP-edge eigenvalue denoising.

    ``clip`` replaces bulk eigenvalues below the lower MP edge with that edge;
    ``shrink`` moves them halfway to the edge.  Eigenvalues above the upper
    edge are retained as putative signal.  This is a heuristic, not a universal
    estimator; validate it out of sample.
    """

    if method not in {"clip", "shrink"}:
        raise ValueError("method must be 'clip' or 'shrink'")
    eigvals = np.asarray(eigenvalues, dtype=float).ravel()
    eigvecs = np.asarray(eigenvectors, dtype=float)
    if eigvecs.ndim != 2 or eigvecs.shape[0] != eigvals.size or eigvecs.shape[1] != eigvals.size:
        raise ValueError("eigenvalues/eigenvectors are dimensionally inconsistent")
    if not np.isfinite(eigvals).all() or not np.isfinite(eigvecs).all():
        raise ValueError("inputs contain non-finite values")
    a, b = _support(q, sigma2)
    if method == "clip":
        denoised = np.where(eigvals < a, a, eigvals)
    else:
        denoised = np.where(eigvals < a, 0.5 * (eigvals + a), eigvals)
    # Keep the output ordered descending as supplied.
    reconstructed = (eigvecs * denoised) @ eigvecs.T
    return denoised, (reconstructed + reconstructed.T) / 2.0


def spiked_covariance_data(
    n: int,
    p: int,
    spike: float,
    *,
    noise_sigma: float = 1.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Simulate ``X = noise_sigma * Z + sqrt(spike) * f u^T``.

    The population covariance is ``noise_sigma^2 I + spike * u u^T`` with
    ``u`` a fixed unit vector.  Returns ``(X, u, spike)``.
    """

    if n < 5 or p < 2:
        raise ValueError("n must be >= 5 and p >= 2")
    if spike <= 0 or noise_sigma <= 0:
        raise ValueError("spike and noise_sigma must be positive")
    rng = np.random.default_rng(seed)
    u = rng.standard_normal(p)
    u /= np.linalg.norm(u)
    factors = rng.standard_normal(n)
    X = noise_sigma * rng.standard_normal((n, p)) + np.sqrt(spike) * np.outer(factors, u)
    return X, u, float(spike)


def mp_ks_test(
    eigenvalues: np.ndarray,
    q: float,
    *,
    sigma2: float = 1.0,
) -> Any:
    """Kolmogorov-Smirnov test of eigenvalues against the MP CDF.

    This is a goodness-of-fit diagnostic for a pure-noise null.  With a spiked
    population, rejection is expected; the test is not a formal market test.
    """

    eigvals = np.asarray(eigenvalues, dtype=float).ravel()
    if eigvals.size == 0:
        raise ValueError("eigenvalues must be non-empty")
    if not np.isfinite(eigvals).all():
        raise ValueError("eigenvalues contain non-finite values")
    return ks_1samp(eigvals, lambda x: marchenko_pastur_cdf(x, q, sigma2))