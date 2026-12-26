"""Causal market-state features for H1-H3.

The twelve OHLCV features come from :mod:`sa.features`.  This module adds the
family-specific measurements used by the experiment runner:

* H1: rolling covariance geometry (participation ratio, effective rank, log
  condition number, log total variance).
* H2: rolling Rosenstein-style maximal Lyapunov estimates.
* H3: persistence descriptors from Vietoris-Rips persistent homology.

All functions are causal: a value at time ``t`` uses data through ``t`` only.
They do not use the forward 24-hour target.  Targets are computed separately in
``experiments/analysis.py``.
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from sa.dynamics import estimate_max_lyapunov_series
from sa.features import FEATURE_NAMES, build_features
from sa.geometry import local_covariance_geometry
from sa.topology import topology_features

__all__ = [
    "FEATURE_NAMES",
    "build_features",
    "h1_geometry_features",
    "h2_lyapunov_features",
    "h3_persistence_features",
    "family_feature_columns",
]


def _finite_row(values: Sequence[float]) -> bool:
    arr = np.asarray(values, dtype=float)
    return arr.size > 0 and bool(np.isfinite(arr).all())


def h1_geometry_features(
    full: pd.DataFrame,
    sample_index: pd.DatetimeIndex,
    *,
    windows: Iterable[int] = (256, 512, 1024),
    eps: float = 1e-12,
) -> pd.DataFrame:
    """Rolling covariance geometry at each sample time.

    Parameters
    ----------
    full:
        Hourly causal feature frame containing ``FEATURE_NAMES``.
    sample_index:
        Timestamps at which to evaluate the rolling window.  Each window ends
        at the sample timestamp and includes that bar.
    """

    windows = tuple(int(w) for w in windows)
    if not windows:
        raise ValueError("windows must contain at least one integer")
    if any(w < 2 for w in windows):
        raise ValueError("all H1 windows must be at least 2")

    missing = [c for c in FEATURE_NAMES if c not in full.columns]
    if missing:
        raise ValueError(f"full frame missing H1 feature columns: {missing}")

    values = full.loc[:, list(FEATURE_NAMES)].to_numpy(dtype=float)
    index = full.index
    out = pd.DataFrame(index=sample_index)

    for window in windows:
        cols = [
            f"h1_w{window}_participation_ratio",
            f"h1_w{window}_effective_rank",
            f"h1_w{window}_log_condition_number",
            f"h1_w{window}_log_total_variance",
        ]
        rows = np.full((len(sample_index), len(cols)), np.nan, dtype=float)
        for i, ts in enumerate(sample_index):
            pos = index.get_loc(ts)
            if not isinstance(pos, int) or pos + 1 < window:
                continue
            window_values = values[pos - window + 1 : pos + 1]
            if not np.isfinite(window_values).all():
                continue
            try:
                geom = local_covariance_geometry(window_values)
            except Exception:
                continue
            rows[i, 0] = float(geom.participation_ratio)
            rows[i, 1] = float(geom.effective_rank)
            rows[i, 2] = float(np.log(max(float(geom.condition_number), eps)))
            rows[i, 3] = float(np.log(max(float(geom.total_variance), eps)))
        out[cols] = rows
    return out


H2_CACHE_VERSION = "1"


def _h2_combo_cache_path(
    full: pd.DataFrame,
    sample_index: pd.DatetimeIndex,
    window: int,
    dimension: int,
    delay: int,
    saturation_drop: float,
    statistic: str,
) -> tuple[Path, str]:
    data_sha = hashlib.sha256(
        pd.util.hash_pandas_object(full[["log_return"]], index=True).values.tobytes()
    ).hexdigest()
    payload = {
        "version": H2_CACHE_VERSION,
        "data_sha": data_sha,
        "window": int(window),
        "dimension": int(dimension),
        "delay": int(delay),
        "saturation_drop": float(saturation_drop),
        "statistic": str(statistic),
        "n_samples": int(len(sample_index)),
        "first": str(sample_index[0]) if len(sample_index) else "",
        "last": str(sample_index[-1]) if len(sample_index) else "",
    }
    key = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    path = Path(__file__).resolve().parents[1] / "data/cache/features" / f"h2_{key}.pkl"
    return path, key


def _load_h2_combo_cache(
    path: Path,
    sample_index: pd.DatetimeIndex,
    columns: list[str],
) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        cached = payload["features"]
        if not cached.index.equals(sample_index):
            return None
        if list(cached.columns) != list(columns):
            return None
        return cached
    except (OSError, KeyError, pickle.PickleError, ValueError, TypeError):
        return None


def _write_h2_combo_cache(path: Path, features: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": H2_CACHE_VERSION, "features": features}
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    Path.replace(tmp, path)


def h2_lyapunov_features(
    full: pd.DataFrame,
    sample_index: pd.DatetimeIndex,
    *,
    windows: Iterable[int] = (1000, 2000),
    dimensions: Iterable[int] = (2, 3),
    delay: int = 1,
    saturation_drop: float = 0.90,
    statistic: str = "median",
) -> pd.DataFrame:
    """Rolling maximal Lyapunov estimates at each sample time.

    The estimator is run on the trailing return window ending at the sample
    timestamp.  The exponent is per-sample at the 1h sampling interval; the
    caller must not compare it directly to a continuous-time exponent.
    """

    windows = tuple(int(w) for w in windows)
    dimensions = tuple(int(d) for d in dimensions)
    if not windows or not dimensions:
        raise ValueError("windows and dimensions must be non-empty")
    if any(w < 10 for w in windows):
        raise ValueError("H2 windows must be at least 10 observations")
    if any(d < 1 for d in dimensions):
        raise ValueError("H2 embedding dimensions must be positive")

    if "log_return" not in full.columns:
        raise ValueError("full frame missing log_return")
    series = full["log_return"].to_numpy(dtype=float)
    index = full.index
    out = pd.DataFrame(index=sample_index)

    for window in windows:
        for dimension in dimensions:
            prefix = f"h2_w{window}_d{dimension}"
            cols = [f"{prefix}_lyapunov", f"{prefix}_sufficient", f"{prefix}_invalid"]
            cache_path, _ = _h2_combo_cache_path(
                full,
                sample_index,
                window,
                dimension,
                delay,
                saturation_drop,
                statistic,
            )
            cached = _load_h2_combo_cache(cache_path, sample_index, cols)
            if cached is not None:
                out[cols] = cached.to_numpy(dtype=float)
                continue
            rows = np.full((len(sample_index), 3), np.nan, dtype=float)
            for i, ts in enumerate(sample_index):
                pos = index.get_loc(ts)
                if not isinstance(pos, int) or pos + 1 < window:
                    continue
                window_values = series[pos - window + 1 : pos + 1]
                if not np.isfinite(window_values).all():
                    rows[i, 2] = 1.0
                    continue
                try:
                    estimate = estimate_max_lyapunov_series(
                        window_values,
                        dimension=dimension,
                        delay=delay,
                        saturation_drop=saturation_drop,
                        statistic=statistic,
                    )
                except Exception:
                    rows[i, 2] = 1.0
                    continue
                rows[i, 0] = float(estimate.exponent)
                rows[i, 1] = 1.0 if bool(estimate.sufficient) else 0.0
                if not np.isfinite(rows[i, 0]):
                    rows[i, 2] = 1.0
            frame = pd.DataFrame(rows, index=sample_index, columns=cols)
            out[cols] = frame.to_numpy(dtype=float)
            _write_h2_combo_cache(cache_path, frame)
    return out


H3_CACHE_VERSION = "1"


def _h3_window_cache_path(
    full: pd.DataFrame,
    sample_index: pd.DatetimeIndex,
    window: int,
    maxdim: int,
) -> tuple[Path, str]:
    required = ["log_return", "log_rv24_past", "log_volume_z"]
    data_sha = hashlib.sha256(
        pd.util.hash_pandas_object(full[required], index=True).values.tobytes()
    ).hexdigest()
    payload = {
        "version": H3_CACHE_VERSION,
        "data_sha": data_sha,
        "window": int(window),
        "maxdim": int(maxdim),
        "n_samples": int(len(sample_index)),
        "first": str(sample_index[0]) if len(sample_index) else "",
        "last": str(sample_index[-1]) if len(sample_index) else "",
    }
    key = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    path = Path(__file__).resolve().parents[1] / "data/cache/features" / f"h3_{key}.pkl"
    return path, key


def _load_h3_window_cache(
    path: Path,
    sample_index: pd.DatetimeIndex,
    columns: list[str],
) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        cached = payload["features"]
        if not cached.index.equals(sample_index):
            return None
        if list(cached.columns) != list(columns):
            return None
        return cached
    except (OSError, KeyError, pickle.PickleError, ValueError, TypeError):
        return None


def _write_h3_window_cache(
    path: Path,
    features: pd.DataFrame,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": H3_CACHE_VERSION, "features": features}
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    Path.replace(tmp, path)


def h3_persistence_features(
    full: pd.DataFrame,
    sample_index: pd.DatetimeIndex,
    *,
    windows: Iterable[int] = (500, 1000),
    maxdim: int = 1,
) -> pd.DataFrame:
    """Persistence descriptors for causal return/volatility/volume point clouds.

    The point cloud at time ``t`` uses the trailing ``W`` hourly observations of
    ``[log_return, log_rv24_past, log_volume_z]``.  These are persistence
    descriptors, not topological entropy.
    """

    windows = tuple(int(w) for w in windows)
    if not windows:
        raise ValueError("windows must contain at least one integer")
    if any(w < 10 for w in windows):
        raise ValueError("H3 windows must be at least 10 observations")
    if maxdim < 0:
        raise ValueError("maxdim must be non-negative")

    required = ["log_return", "log_rv24_past", "log_volume_z"]
    missing = [c for c in required if c not in full.columns]
    if missing:
        raise ValueError(f"full frame missing H3 point-cloud columns: {missing}")

    values = full.loc[:, required].to_numpy(dtype=float)
    index = full.index
    out = pd.DataFrame(index=sample_index)

    descriptor_names = (
        "log1p_n_intervals",
        "persistence_entropy",
        "log1p_total_persistence_over_diameter",
        "max_lifetime_over_diameter",
        "mean_lifetime_over_diameter",
    )
    for window in windows:
        cols = [
            f"h3_w{window}_d{d}_{suffix}"
            for d in range(maxdim + 1)
            for suffix in descriptor_names
        ]
        window_cols = cols + [f"h3_w{window}_invalid"]
        cache_path, _ = _h3_window_cache_path(full, sample_index, window, maxdim)
        cached = _load_h3_window_cache(cache_path, sample_index, window_cols)
        if cached is not None:
            out[window_cols] = cached.to_numpy(dtype=float)
            continue
        rows = np.full((len(sample_index), len(cols)), np.nan, dtype=float)
        invalid = np.zeros(len(sample_index), dtype=float)
        for i, ts in enumerate(sample_index):
            pos = index.get_loc(ts)
            if not isinstance(pos, int) or pos + 1 < window:
                invalid[i] = 1.0
                continue
            cloud = values[pos - window + 1 : pos + 1]
            if not np.isfinite(cloud).all():
                invalid[i] = 1.0
                continue
            try:
                features = topology_features(cloud, maxdim=maxdim)
            except Exception:
                invalid[i] = 1.0
                continue
            features = np.asarray(features, dtype=float)
            if features.size != len(cols) or not np.isfinite(features).all():
                invalid[i] = 1.0
                continue
            rows[i, :] = features
        window_frame = pd.DataFrame(rows, index=sample_index, columns=cols)
        window_frame[f"h3_w{window}_invalid"] = invalid
        out[window_cols] = window_frame.to_numpy(dtype=float)
        _write_h3_window_cache(cache_path, window_frame)
    return out


def family_feature_columns(
    family: str,
    *,
    windows: Sequence[int] | None = None,
    dimensions: Sequence[int] | None = None,
    maxdim: int = 1,
) -> list[str]:
    """Return the expected feature-column names for a measurement family."""

    family = family.lower()
    if family == "h1_geometry":
        ws = list(windows or (256, 512, 1024))
        cols: list[str] = []
        for w in ws:
            cols.extend(
                [
                    f"h1_w{w}_participation_ratio",
                    f"h1_w{w}_effective_rank",
                    f"h1_w{w}_log_condition_number",
                    f"h1_w{w}_log_total_variance",
                ]
            )
        return cols
    if family == "h2_lyapunov":
        ws = list(windows or (1000, 2000))
        ds = list(dimensions or (2, 3))
        cols = []
        for w in ws:
            for d in ds:
                prefix = f"h2_w{w}_d{d}"
                cols.extend([f"{prefix}_lyapunov", f"{prefix}_sufficient", f"{prefix}_invalid"])
        return cols
    if family == "h3_persistence":
        ws = list(windows or (500, 1000))
        descriptor_names = (
            "log1p_n_intervals",
            "persistence_entropy",
            "log1p_total_persistence_over_diameter",
            "max_lifetime_over_diameter",
            "mean_lifetime_over_diameter",
        )
        cols = []
        for w in ws:
            for d in range(maxdim + 1):
                cols.extend(f"h3_w{w}_d{d}_{suffix}" for suffix in descriptor_names)
            cols.append(f"h3_w{w}_invalid")
        return cols
    raise ValueError(f"unknown measurement family: {family!r}")