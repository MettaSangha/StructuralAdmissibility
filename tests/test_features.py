import numpy as np
import pandas as pd
import pytest

import sa
from sa.data import synthetic_ohlcv
from sa.features import build_features, feature_names, fit_feature_scaler, transform_features


def _frame(n=400, seed=0):
    return synthetic_ohlcv(n, seed=seed)


def test_build_features_columns_finiteness_and_warmup():
    df = _frame()
    feats = build_features(df, vol_window=20, volume_window=20)
    assert list(feats.columns) == list(feature_names())
    # The warm-up is driven by the longest chain: 20 returns for volatility,
    # plus two differences for change/acceleration.
    assert len(feats) == len(df) - 22
    assert np.isfinite(feats.to_numpy(dtype=float)).all()
    assert feats.index.equals(df.index[22:])


def test_features_are_causal_to_the_past():
    df = _frame(500, seed=21)
    full = build_features(df, vol_window=20)
    t = df.index[250]
    modified = df.copy()
    future = df.index > t
    modified.loc[future, "close"] *= 1.7
    modified.loc[future, "volume"] *= 0.3
    alt = build_features(modified, vol_window=20)
    common = full.index[full.index <= t]
    pd.testing.assert_frame_equal(full.loc[common], alt.loc[common])


def test_lag_shifts_features_backward():
    df = _frame(400, seed=22)
    f0 = build_features(df, vol_window=20, lag=0)
    f1 = build_features(df, vol_window=20, lag=1)
    assert np.allclose(f1.to_numpy(), f0.to_numpy()[:-1], atol=1e-12)


def test_scaler_is_fit_on_training_only():
    df = _frame(500, seed=23)
    feats = build_features(df, vol_window=20)
    split = len(feats) // 2
    scaler = fit_feature_scaler(feats.iloc[:split])
    assert np.allclose(scaler.mean_, feats.iloc[:split].to_numpy().mean(axis=0))
    arr = transform_features(feats, scaler)
    assert arr.shape == (len(feats), len(feature_names()))
    # The scaler must not have seen the test portion: compare against a scaler
    # fit on the full sample (which should differ somewhere).
    full_scaler = fit_feature_scaler(feats)
    assert not np.allclose(scaler.mean_, full_scaler.mean_)


def test_constant_price_series_is_finite():
    idx = pd.date_range("2022-01-01", periods=100, freq="h", tz="UTC")
    df = pd.DataFrame(
        {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "volume": 1000.0,
        },
        index=idx,
    )
    feats = build_features(df, vol_window=20, volume_window=20)
    assert len(feats) == 78
    assert np.isfinite(feats.to_numpy(dtype=float)).all()
    assert np.allclose(feats["log_return"].to_numpy(), 0.0)
    assert np.allclose(feats["log_volume_z"].to_numpy(), 0.0)