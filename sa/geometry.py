"""Local covariance geometry.

The original prototype called a variance-of-covariance-eigenvalues statistic
"Fisher-Rao curvature".  That statistic is not a curvature tensor and does not
require a probability model.  This module implements explicit, scale-aware
descriptors of the local second-moment geometry instead.

All descriptors here are functions of the centered second-moment matrix:
eigenvalues are invariant to orthogonal rotations, while participation ratio
and effective rank are normalized, scale-free summaries of the eigenvalue
spectrum.  They are diagnostics, not estimates of a market-state probability
distribution.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .config import GeometryConfig


@dataclass(frozen=True)
class GeometryFeatures:
    eigenvalues: np.ndarray
    participation_ratio: float
    effective_rank: float
    condition_number: float
    total_variance: float
    n_samples: int
    n_features: int

    def vector(self) -> np.ndarray:
        """Scale-free geometric descriptors used by regime states."""

        cond = self.condition_number
        cond_term = np.log1p(np.nan_to_num(cond, posinf=1e12, neginf=0.0))
        return np.array(
            [
                np.log1p(self.participation_ratio),
                np.log1p(self.effective_rank),
                cond_term,
            ],
            dtype=float,
        )


def local_covariance_geometry(
    X: np.ndarray,
    *,
    config: GeometryConfig | None = None,
    ridge: float | None = None,
    eigen_floor: float | None = None,
) -> GeometryFeatures:
    """Compute local covariance eigengeometry for a window of observations.

    Parameters
    ----------
    X:
        Array of shape ``(n_samples, n_features)``.  Rows are observations;
        no column is a time index.
    config:
        Optional :class:`~sa.config.GeometryConfig`.
    ridge, eigen_floor:
        Overrides for the relative ridge and eigenvalue floor.
    """

    cfg = config or GeometryConfig()
    ridge = cfg.ridge if ridge is None else ridge
    eigen_floor = cfg.eigen_floor if eigen_floor is None else eigen_floor

    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2-D array of shape (n_samples, n_features)")
    n, d = X.shape
    if n < 2:
        raise ValueError("at least two observations are required")
    if not np.isfinite(X).all():
        raise ValueError("X contains non-finite values")

    centered = X - X.mean(axis=0, keepdims=True)
    if d == 1:
        cov = np.atleast_2d(np.cov(centered, rowvar=False, bias=False))
    else:
        cov = np.cov(centered, rowvar=False, bias=False)
        cov = np.atleast_2d(cov)

    trace = float(np.trace(cov))
    scale = max(trace / d, np.finfo(float).eps)
    cov_reg = cov + ridge * scale * np.eye(d)

    eigvals = np.linalg.eigvalsh(cov_reg)[::-1]  # descending
    eigvals = np.clip(eigvals, 0.0, None)
    total = float(eigvals.sum())

    # Treat numerically zero spectra (e.g. constant windows) as exactly zero,
    # rather than letting a tiny ridge produce a fake participation ratio.
    data_scale = max(1.0, float(np.max(np.abs(X))) if X.size else 1.0)
    zero_tol = 1e-24 * data_scale**2 * max(n, 1)
    if total <= zero_tol:
        eigvals = np.zeros_like(eigvals)
        total = 0.0
        participation = 0.0
        effective_rank = 0.0
        condition = 1.0
    elif total > 0:
        p = eigvals / total
        participation = float(1.0 / np.sum(p * p))
        max_eig = float(eigvals[0])
        effective_rank = float(np.sum(eigvals > eigen_floor * max_eig))
        min_eig = float(eigvals[-1])
        condition = float(max_eig / min_eig) if min_eig > 0 else float("inf")
    else:
        participation = 0.0
        effective_rank = 0.0
        condition = 1.0

    return GeometryFeatures(
        eigenvalues=eigvals,
        participation_ratio=participation,
        effective_rank=effective_rank,
        condition_number=condition,
        total_variance=total,
        n_samples=n,
        n_features=d,
    )


def geometry_features(X: np.ndarray, **kwargs) -> np.ndarray:
    """Return the scale-free geometry vector for a window."""

    return local_covariance_geometry(X, **kwargs).vector()