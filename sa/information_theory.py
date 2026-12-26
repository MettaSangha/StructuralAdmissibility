"""Information-theoretic measurements.

All estimators are plug-in/finite-sample estimators.  They are useful for
hypothesis generation and diagnostic comparisons, but plug-in entropy/mutual
information/transfer entropy are biased upward in small samples; use surrogate
or permutation nulls and report sample sizes.  Continuous variables require
binning or a separate density/KSG estimator; this module uses quantile binning
by default for transparency.
"""

from __future__ import annotations

import numpy as np


def _validate_pairs(*arrays: np.ndarray) -> list[np.ndarray]:
    out = [np.asarray(a, dtype=float).ravel() for a in arrays]
    n = len(out[0])
    if any(len(a) != n for a in out):
        raise ValueError("all input arrays must have the same length")
    if n == 0:
        raise ValueError("inputs must be non-empty")
    if not all(np.isfinite(a).all() for a in out):
        raise ValueError("inputs contain non-finite values")
    return out


def _bin_values(values: np.ndarray, bins: int | None) -> np.ndarray:
    """Return integer bin codes using quantiles or unique values.

    ``bins=None`` uses unique values when there are at most 100 distinct
    values, otherwise 10 quantile bins.  Quantile binning with duplicate edges
    falls back to unique values.
    """

    v = np.asarray(values, dtype=float).ravel()
    uniq = np.unique(v)
    if bins is None:
        if len(uniq) <= 100:
            if len(uniq) <= 1:
                return np.zeros(len(v), dtype=int)
            return np.searchsorted(uniq, v).astype(int)
        bins = 10
    if isinstance(bins, (int, np.integer)):
        if bins < 2:
            raise ValueError("bins must be at least 2 when provided")
        if len(uniq) <= bins:
            return np.searchsorted(uniq, v).astype(int)
        # Quantile bins via numpy; unique edges handle duplicate quantiles.
        edges = np.unique(np.quantile(v, np.linspace(0.0, 1.0, int(bins) + 1)))
        if len(edges) < 3:
            return np.searchsorted(uniq, v).astype(int)
        codes = np.searchsorted(edges, v, side="right") - 1
        return np.clip(codes, 0, len(edges) - 2).astype(int)
    raise TypeError("bins must be None or an integer")


def _dense_table(*coded: np.ndarray) -> np.ndarray:
    """Dense contingency table from integer codes."""

    if not coded:
        raise ValueError("at least one code array is required")
    shapes = [int(c.max()) + 1 if len(c) else 1 for c in coded]
    table = np.zeros(shapes, dtype=float)
    np.add.at(table, tuple(coded), 1.0)
    return table


def shannon_entropy(
    probabilities: np.ndarray | list[float],
    *,
    base: float = 2.0,
    is_counts: bool = False,
) -> float:
    """Shannon entropy in bits (default) or nats (``base=e``).

    Parameters
    ----------
    probabilities:
        Non-negative probabilities summing to one, or non-negative counts when
        ``is_counts=True``.
    base:
        Logarithm base; 2 gives bits, ``np.e`` gives nats.
    is_counts:
        Treat the input as counts and normalize.
    """

    if base <= 0 or base == 1:
        raise ValueError("base must be positive and not 1")
    p = np.asarray(probabilities, dtype=float).ravel()
    if np.any(~np.isfinite(p)):
        raise ValueError("probabilities contain non-finite values")
    if np.any(p < 0):
        raise ValueError("probabilities must be non-negative")
    if is_counts:
        total = p.sum()
        if total <= 0:
            raise ValueError("counts sum to zero")
        p = p / total
    else:
        total = p.sum()
        if not np.isclose(total, 1.0, atol=1e-10):
            raise ValueError(
                f"probabilities sum to {total!r}; pass is_counts=True for counts"
            )
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    return float(-np.sum(p * np.log(p) / np.log(base)))


def mutual_information(
    x: np.ndarray,
    y: np.ndarray,
    *,
    bins: int | None = 10,
    base: float = 2.0,
    bias_correction: str | None = None,
) -> float:
    """Plug-in mutual information ``I(X;Y)``.

    Continuous inputs are binned with quantile bins (``bins``) or unique values
    when there are at most 100.  The plug-in estimator is biased upward; use
    ``bias_correction="mm"`` for the Miller-Madow correction or, better, a
    permutation/surrogate null.
    """

    x, y = _validate_pairs(x, y)
    if base <= 0 or base == 1:
        raise ValueError("base must be positive and not 1")
    if bias_correction not in {None, "none", "mm"}:
        raise ValueError("bias_correction must be None, 'none', or 'mm'")
    bx = _bin_values(x, bins)
    by = _bin_values(y, bins)
    table = _dense_table(bx, by)
    n = len(x)
    p = table / n
    px = table.sum(axis=1) / n
    py = table.sum(axis=0) / n
    mask = table > 0
    mi = float(np.sum(p[mask] * np.log2(p[mask] / (np.outer(px, py)[mask]))))
    if bias_correction == "mm":
        nx = int(table.shape[0])
        ny = int(table.shape[1])
        mi += (nx - 1) * (ny - 1) / (2.0 * n * np.log(2.0))
    return float(mi)


def conditional_mutual_information(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    bins: int | None = 10,
    base: float = 2.0,
) -> float:
    """Plug-in ``I(X;Y|Z)`` from a three-way contingency table."""

    x, y, z = _validate_pairs(x, y, z)
    if base <= 0 or base == 1:
        raise ValueError("base must be positive and not 1")
    bx = _bin_values(x, bins)
    by = _bin_values(y, bins)
    bz = _bin_values(z, bins)
    table_xyz = _dense_table(bx, by, bz)
    table_xz = _dense_table(bx, bz)
    table_yz = _dense_table(by, bz)
    table_z = _dense_table(bz)
    n = len(x)
    p_xyz = table_xyz / n
    p_xz = table_xz / n
    p_yz = table_yz / n
    p_z = table_z / n
    mask = table_xyz > 0
    denom = p_xz[:, None, :] * p_yz[None, :, :]
    ratio = np.zeros_like(p_xyz)
    np.divide(
        p_xyz * p_z[None, None, :],
        denom,
        out=ratio,
        where=denom > 0,
    )
    vals = p_xyz[mask] * np.log2(ratio[mask])
    return float(np.sum(vals))


def transfer_entropy(
    x: np.ndarray,
    y: np.ndarray,
    *,
    bins: int | None = 10,
    base: float = 2.0,
    lag: int = 1,
) -> float:
    """Transfer entropy ``T_{Y->X}`` from ``y`` to ``x``.

    ``T_{Y->X} = I(X_t; Y_{t-lag} | X_{t-lag})`` estimated with lag-one
    conditional histories.  Positive values indicate that Y improves prediction
    of X beyond X's own past.  Plug-in finite-sample bias can be positive even
    under independence; use a permutation/surrogate null.
    """

    x, y = _validate_pairs(x, y)
    if base <= 0 or base == 1:
        raise ValueError("base must be positive and not 1")
    if lag < 1:
        raise ValueError("lag must be at least 1")
    n = len(x)
    if n <= lag + 10:
        raise ValueError("series is too short for transfer entropy")
    x_cur = x[lag:]
    x_prev = x[:-lag]
    y_prev = y[:-lag]
    # Common bins for current and lagged x so the same value maps to the same
    # bin; y is binned separately (it only appears in the past).
    x_all = np.concatenate([x_cur, x_prev])
    x_codes_all = _bin_values(x_all, bins)
    codes_x = x_codes_all[: len(x_cur)]
    codes_xp = x_codes_all[len(x_cur) :]
    codes_yp = _bin_values(y_prev, bins)

    nx = int(codes_x.max()) + 1
    nxp = int(codes_xp.max()) + 1
    ny = int(codes_yp.max()) + 1
    table3 = np.zeros((nx, nxp, ny), dtype=float)
    table2 = np.zeros((nx, nxp), dtype=float)
    np.add.at(table3, (codes_x, codes_xp, codes_yp), 1.0)
    np.add.at(table2, (codes_x, codes_xp), 1.0)
    total = len(x_cur)
    p3 = table3 / total
    p_xp_yp = table3.sum(axis=0)  # sum over x_t
    p_xp = table2.sum(axis=0)  # sum over x_t
    with np.errstate(divide="ignore", invalid="ignore"):
        cond_xp_yp = np.where(
            p_xp_yp[:, :, None] > 0,
            table3 / np.maximum(p_xp_yp[:, :, None], 1e-300),
            0.0,
        )
        cond_xp = np.where(
            p_xp[None, :] > 0,
            table2 / np.maximum(p_xp[None, :], 1e-300),
            0.0,
        )
        ratio = np.divide(
            cond_xp_yp,
            cond_xp[:, :, None],
            out=np.zeros_like(cond_xp_yp),
            where=(cond_xp[:, :, None] > 0),
        )
        terms = p3 * np.log2(ratio)
        terms = np.where(np.isfinite(terms), terms, 0.0)
        te_bits = float(terms.sum())
    return float(te_bits / np.log2(base))


def gaussian_mutual_information(rho: float, *, base: float = 2.0) -> float:
    """Mutual information of standardized Gaussian variables with correlation ``rho``."""

    if not -1.0 < rho < 1.0:
        raise ValueError("rho must be strictly between -1 and 1")
    if base <= 0 or base == 1:
        raise ValueError("base must be positive and not 1")
    return float(-np.log(1.0 - rho * rho) / (2.0 * np.log(base)))