"""Causal feature construction.

Every feature in :func:`build_features` is a function of the current and past
bars only.  The optional ``lag`` shifts the whole table backwards so that a
model using row ``t`` is actually trading on information available before bar
``t``.  Scaling is intentionally not performed here: scalers must be fit on
training data only in an experiment.
"""

from __future__ import annotations

from typing import Iterable, Sequence
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .data import DataValidationError

FEATURE_NAMES: tuple[str, ...] = (
    "log_return",
    "realized_vol",
    "realized_vol_change",
    "realized_vol_acceleration",
    "range_pct",
    "body_pct",
    "upper_shadow_pct",
    "lower_shadow_pct",
    "log_volume",
    "log_volume_change",
    "log_volume_z",
    "range_pct_vol",
)


def feature_names() -> tuple[str, ...]:
    return FEATURE_NAMES


def build_features(
    df: pd.DataFrame,
    *,
    vol_window: int = 20,
    volume_window: int = 20,
    lag: int = 0,
    eps: float = 1e-12,
) -> pd.DataFrame:
    """Build causal OHLCV-derived features.

    Parameters
    ----------
    df:
        OHLCV data indexed by a UTC-aware (or tz-naive) DatetimeIndex.  A
        ``timestamp`` column is accepted and converted.
    vol_window:
        Window for realized volatility and range volatility.
    volume_window:
        Window for the log-volume z-score.
    lag:
        Number of bars to shift features backward.  Zero means the current bar's
        close is available; one means the features are from the previous bar.
    eps:
        Numerical stabilizer for divisions/standard deviations.
    """

    required = {"open", "high", "low", "close", "volume"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise DataValidationError(f"missing required OHLCV columns: {missing}")

    out_df = df.copy()
    if "timestamp" in out_df.columns:
        ts = pd.to_datetime(out_df["timestamp"], utc=True, errors="coerce")
        if ts.isna().any():
            raise DataValidationError("invalid timestamps in feature input")
        out_df = out_df.drop(columns=["timestamp"]).set_index(ts)
    if not isinstance(out_df.index, pd.DatetimeIndex):
        raise DataValidationError("feature input must have a DatetimeIndex")

    for col in required:
        out_df[col] = pd.to_numeric(out_df[col], errors="coerce")
    values = out_df[list(required)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise DataValidationError("feature input contains non-finite OHLCV values")
    if (out_df[["open", "high", "low", "close"]] <= 0).any().any():
        raise DataValidationError("feature input contains non-positive prices")

    close = out_df["close"]
    log_return = np.log(close).diff()
    realized_vol = log_return.rolling(vol_window, min_periods=vol_window).std()
    vol_change = realized_vol.diff()
    vol_acceleration = vol_change.diff()

    log_volume = np.log1p(out_df["volume"].clip(lower=0))
    volume_mean = log_volume.rolling(volume_window, min_periods=volume_window).mean()
    volume_std = log_volume.rolling(volume_window, min_periods=volume_window).std()

    out = pd.DataFrame(index=out_df.index)
    out["log_return"] = log_return
    out["realized_vol"] = realized_vol
    out["realized_vol_change"] = vol_change
    out["realized_vol_acceleration"] = vol_acceleration
    out["range_pct"] = (out_df["high"] - out_df["low"]) / close
    out["body_pct"] = (close - out_df["open"]) / out_df["open"]
    out["upper_shadow_pct"] = (
        out_df["high"] - np.maximum(out_df["open"], close)
    ) / close
    out["lower_shadow_pct"] = (
        np.minimum(out_df["open"], close) - out_df["low"]
    ) / close
    out["log_volume"] = log_volume
    out["log_volume_change"] = log_volume.diff()
    out["log_volume_z"] = (log_volume - volume_mean) / (volume_std + eps)
    out["range_pct_vol"] = out["range_pct"].rolling(
        vol_window, min_periods=vol_window
    ).std()

    if lag:
        out = out.shift(lag)

    return out.dropna()


def fit_feature_scaler(train_df: pd.DataFrame) -> StandardScaler:
    """Fit a standard scaler on training features only."""

    if train_df.empty:
        raise ValueError("cannot fit a scaler on an empty feature frame")
    arr = train_df.loc[:, list(FEATURE_NAMES)].to_numpy(dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError("training features contain non-finite values")
    return StandardScaler().fit(arr)


def transform_features(
    df: pd.DataFrame,
    scaler: StandardScaler,
    *,
    feature_columns: Sequence[str] | None = None,
) -> np.ndarray:
    """Transform features with a pre-fit scaler, preserving column order."""

    cols = list(feature_columns) if feature_columns is not None else list(FEATURE_NAMES)
    missing = sorted(set(cols) - set(df.columns))
    if missing:
        raise ValueError(f"missing feature columns: {missing}")
    arr = df.loc[:, cols].to_numpy(dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError("features contain non-finite values")
    return scaler.transform(arr)