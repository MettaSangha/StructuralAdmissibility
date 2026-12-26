"""Nonlinear/dynamical measurements.

Two independently usable estimators are provided:

``estimate_max_lyapunov`` / ``estimate_max_lyapunov_series``
    Rosenstein-style finite-time divergence estimation from observed states or
    a scalar time series.  It is an estimator, not an exact invariant: results
    depend on embedding/neighbor parameters and on the deterministic/stochastic
    nature of the data.

``benettin_lyapunov``
    Benettin/QR tangent-space estimation for a known discrete-time map with an
    analytic or numerical Jacobian.  This is the standard algorithm for a
    Lyapunov spectrum of a map.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np
from sklearn.neighbors import NearestNeighbors

from .config import DynamicsConfig


@dataclass(frozen=True)
class LyapunovEstimate:
    exponent: float
    curve: np.ndarray
    fit_start: int
    fit_end: int
    saturation_index: int
    n_pairs: int
    n_valid_pairs: int
    sufficient: bool

    def as_dict(self) -> dict[str, float | int | bool]:
        return {
            "exponent": float(self.exponent),
            "fit_start": int(self.fit_start),
            "fit_end": int(self.fit_end),
            "saturation_index": int(self.saturation_index),
            "n_pairs": int(self.n_pairs),
            "n_valid_pairs": int(self.n_valid_pairs),
            "sufficient": bool(self.sufficient),
        }


def embed_series(
    series: np.ndarray, *, dimension: int = 2, delay: int = 1
) -> np.ndarray:
    """Build a delay-embedding state matrix.

    Row ``i`` is ``[x_i, x_{i+delay}, ..., x_{i+(dimension-1)*delay}]``.
    """

    x = np.asarray(series, dtype=float)
    if x.ndim != 1:
        raise ValueError("series must be one-dimensional")
    if not np.isfinite(x).all():
        raise ValueError("series contains non-finite values")
    if dimension < 1:
        raise ValueError("dimension must be at least 1")
    if delay < 1:
        raise ValueError("delay must be at least 1")
    n_states = len(x) - (dimension - 1) * delay
    if n_states < 20:
        raise ValueError("series is too short for delay embedding")
    return np.column_stack(
        [x[i * delay : i * delay + n_states] for i in range(dimension)]
    )


def _rolling_median(values: np.ndarray, window: int = 3) -> np.ndarray:
    out = np.empty_like(values, dtype=float)
    half = window // 2
    for i in range(len(values)):
        lo = max(0, i - half)
        hi = min(len(values), i + half + 1)
        out[i] = np.median(values[lo:hi])
    return out


def _saturation_index(curve: np.ndarray, drop: float = 0.95) -> int:
    """Find the first lag after which the divergence curve is at a plateau.

    The curve is assumed to be non-negative.  The plateau level is the median of
    the last tenth of the curve.  If no plateau is found, the full curve is used.
    """

    n = len(curve)
    if n < 5:
        return n - 1
    tail = max(5, n // 10)
    plateau = float(np.median(curve[-tail:]))
    if not np.isfinite(plateau) or plateau <= 0:
        return n - 1
    threshold = drop * plateau
    valid = curve >= 0.8 * plateau
    for k in range(n):
        if curve[k] >= threshold and np.all(valid[k:]):
            return k
    return n - 1


def _neighbor_pairs(
    X: np.ndarray, max_skip: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (valid_indices, neighbor_indices, initial_distances)."""

    n = len(X)
    nn = NearestNeighbors(n_neighbors=min(20, n)).fit(X)
    _, idx = nn.kneighbors(X)
    neighbors = np.full(n, -1, dtype=int)
    for i in range(n):
        for j in idx[i, 1:]:
            j = int(j)
            if abs(i - j) > max_skip:
                neighbors[i] = j
                break
    valid = neighbors >= 0
    vi = np.where(valid)[0]
    vj = neighbors[valid]
    d0 = np.linalg.norm(X[vi] - X[vj], axis=1)
    keep = d0 > 0
    return vi[keep], vj[keep], d0[keep]


def _divergence_curve(
    X: np.ndarray,
    vi: np.ndarray,
    vj: np.ndarray,
    t_max: int,
    statistic: str = "median",
) -> np.ndarray:
    values = []
    for k in range(t_max + 1):
        ok = (vi + k < len(X)) & (vj + k < len(X))
        if not np.any(ok):
            break
        diff = X[vi[ok] + k] - X[vj[ok] + k]
        dist = np.linalg.norm(diff, axis=1)
        values.append(float(np.median(dist)) if statistic == "median" else float(np.mean(dist)))
    return np.asarray(values, dtype=float)


def estimate_max_lyapunov(
    states: np.ndarray,
    *,
    max_skip: int = 20,
    t_max: int | None = None,
    fit_start: int = 5,
    saturation_drop: float = 0.90,
    min_fit_points: int = 5,
    statistic: str = "median",
) -> LyapunovEstimate:
    """Estimate the maximal Lyapunov exponent from state observations.

    Parameters
    ----------
    states:
        Array of shape ``(n, d)`` state observations, or a 1-D series that is
        treated as a one-dimensional state.  For a scalar time series, prefer
        :func:`estimate_max_lyapunov_series` with a delay embedding.
    max_skip:
        Minimum temporal separation between a point and its neighbor, which
        reduces tangential/temporal-neighbor contamination.
    t_max:
        Maximum divergence lag.  Defaults to ``min(n - 1, 200)``.
    fit_start:
        First lag used in the linear fit.  Skipping the first few lags avoids
        finite-sample nearest-neighbor transients.
    saturation_drop:
        Fraction of the plateau level used to detect saturation.
    min_fit_points:
        Minimum number of lags in the linear region.  If the curve plateaus
        before this, the estimate is reported as 0 with ``sufficient=False``
        (no sustained exponential divergence).

    The returned exponent is the slope of ``log(mean/median separation)``
    versus lag.  It is a finite-time estimate and should be interpreted with
    diagnostics, not as a universal market constant.
    """

    X = np.asarray(states, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2:
        raise ValueError("states must be a 1-D series or a 2-D state matrix")
    n, d = X.shape
    if n < max(20, fit_start + min_fit_points + 5):
        raise ValueError("not enough states for Lyapunov estimation")
    if not np.isfinite(X).all():
        raise ValueError("states contain non-finite values")
    if statistic not in {"median", "mean"}:
        raise ValueError("statistic must be 'median' or 'mean'")
    if not 0.0 < saturation_drop < 1.0:
        raise ValueError("saturation_drop must be in (0, 1)")

    vi, vj, _ = _neighbor_pairs(X, max_skip)
    n_valid = len(vi)
    if n_valid < 10:
        # Degenerate cloud (e.g. constant or nearly constant states): no
        # neighbor pairs are available.  Return a conservative zero with a
        # diagnostic flag instead of crashing a research pipeline.
        return LyapunovEstimate(
            exponent=0.0,
            curve=np.array([1.0]),
            fit_start=0,
            fit_end=0,
            saturation_index=0,
            n_pairs=int(n),
            n_valid_pairs=int(n_valid),
            sufficient=False,
        )

    if t_max is None:
        t_max = min(n - 1, 200)
    t_max = int(min(t_max, n - 1))
    if t_max < 5:
        raise ValueError("t_max must be at least 5")

    curve = _divergence_curve(X, vi, vj, t_max, statistic=statistic)
    if len(curve) < 5:
        raise ValueError("divergence curve is too short")
    if np.any(curve <= 0):
        # A zero separation means identical trajectories; exclude those lags
        # from the log fit by flooring only for numerical stability.
        curve = np.maximum(curve, np.finfo(float).tiny)

    sat = _saturation_index(curve, drop=saturation_drop)
    fit_end = sat - 1
    sufficient = fit_end - fit_start >= min_fit_points

    if sufficient:
        lags = np.arange(fit_start, fit_end + 1)
        exponent = float(np.polyfit(lags, np.log(curve[fit_start : fit_end + 1]), 1)[0])
    else:
        # No sustained exponential region after the initial transient.  A
        # genuinely stable/decaying curve is identifiable by a monotonic
        # decline over the early lags; otherwise return zero with a warning
        # flag rather than fitting a nearest-neighbor transient.
        early_end = min(len(curve) - 1, max(fit_start + 5, 20))
        early = curve[: early_end + 1]
        monotonically_declining = bool(np.all(np.diff(early) <= 0))
        much_lower = bool(early[-1] < 0.5 * early[0])
        if monotonically_declining and much_lower:
            lags = np.arange(0, early_end + 1)
            exponent = float(np.polyfit(lags, np.log(early), 1)[0])
            fit_start = 0
            fit_end = early_end
            sufficient = True
        else:
            exponent = 0.0
            fit_end = fit_start

    return LyapunovEstimate(
        exponent=exponent,
        curve=curve,
        fit_start=int(fit_start),
        fit_end=int(fit_end),
        saturation_index=int(sat),
        n_pairs=int(n),
        n_valid_pairs=int(n_valid),
        sufficient=bool(sufficient),
    )


def estimate_max_lyapunov_series(
    series: np.ndarray,
    *,
    dimension: int = 2,
    delay: int = 1,
    **kwargs,
) -> LyapunovEstimate:
    """Embed a scalar series and estimate its maximal Lyapunov exponent."""

    X = embed_series(series, dimension=dimension, delay=delay)
    return estimate_max_lyapunov(X, **kwargs)


def benettin_lyapunov(
    map_func: Callable[[np.ndarray], np.ndarray],
    jacobian_func: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    *,
    n_steps: int = 1000,
) -> np.ndarray:
    """Estimate Lyapunov exponents of a discrete-time map via Benettin/QR.

    Parameters
    ----------
    map_func:
        Maps a state vector to the next state.
    jacobian_func:
        Maps a state vector to its Jacobian matrix.
    x0:
        Initial state vector.
    n_steps:
        Number of iterations.

    Returns
    -------
    np.ndarray
        Time-averaged logarithms of the diagonal R factors, i.e. the Lyapunov
        spectrum.  For a linear map ``x -> A x`` with Jacobian ``A``, the
        exponents are ``log(abs(eig(A)))`` (or the log singular values if the
        map is non-normal but the QR algorithm converges to the spectrum).
    """

    x = np.asarray(x0, dtype=float)
    if x.ndim != 1:
        raise ValueError("x0 must be one-dimensional")
    if not np.isfinite(x).all():
        raise ValueError("x0 contains non-finite values")
    if n_steps < 1:
        raise ValueError("n_steps must be positive")

    d = len(x)
    Q = np.eye(d)
    log_logs = np.empty((n_steps, d), dtype=float)

    for k in range(n_steps):
        J = np.asarray(jacobian_func(x), dtype=float)
        if J.shape != (d, d):
            raise ValueError("jacobian_func must return a square matrix matching x0")
        Q, R = np.linalg.qr(J @ Q)
        diag = np.abs(np.diag(R))
        if np.any(diag == 0):
            raise ValueError("zero Jacobian diagonal encountered; map may be singular")
        log_logs[k] = np.log(diag)
        next_x = np.asarray(map_func(x), dtype=float)
        if next_x.shape != x.shape or not np.isfinite(next_x).all():
            raise ValueError("map_func returned an invalid state")
        x = next_x

    return np.mean(log_logs, axis=0)