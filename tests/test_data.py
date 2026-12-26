import numpy as np
import pandas as pd
import pytest

from sa.data import (
    DataValidationError,
    audit_ohlcv,
    clean_ohlcv,
    fetch_ohlcv,
    load_ohlcv_csv,
    save_ohlcv_csv,
    synthetic_ohlcv,
)


def test_synthetic_ohlcv_is_consistent_and_deterministic():
    a = synthetic_ohlcv(200, seed=7)
    b = synthetic_ohlcv(200, seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 200
    assert a.index.is_unique and a.index.is_monotonic_increasing
    assert (a[["open", "high", "low", "close"]] > 0).all().all()
    assert (a["volume"] > 0).all()
    assert (a["high"] >= a[["open", "close"]].max(axis=1) - 1e-12).all()
    assert (a["low"] <= a[["open", "close"]].min(axis=1) + 1e-12).all()


def test_clean_ohlcv_sorts_and_drops_duplicates():
    df = synthetic_ohlcv(120, seed=11)
    duplicated = pd.concat([df, df.iloc[[10, 20]]])
    shuffled = duplicated.sample(frac=1.0, random_state=0)
    clean = clean_ohlcv(shuffled)
    assert clean.index.is_unique
    assert clean.index.is_monotonic_increasing
    assert len(clean) == len(df)


def test_clean_ohlcv_rejects_ohlc_violation():
    df = synthetic_ohlcv(80, seed=12)
    df.iloc[10, df.columns.get_loc("high")] = df.iloc[10]["low"] - 1.0
    with pytest.raises(DataValidationError, match="OHLC"):
        clean_ohlcv(df)


def test_clean_ohlcv_rejects_nonpositive_price():
    df = synthetic_ohlcv(80, seed=13)
    df.iloc[5, df.columns.get_loc("close")] = 0.0
    with pytest.raises(DataValidationError, match="non-positive"):
        clean_ohlcv(df)


def test_audit_ohlcv_counts_gaps():
    df = synthetic_ohlcv(100, seed=14)
    dropped = df.drop(df.index[10:20])
    report = audit_ohlcv(dropped, freq="1h")
    assert report.n_gaps == 10
    assert report.n_rows == 90
    assert report.is_clean  # gaps are reported, not automatically severe


def test_fetch_ohlcv_paginates_deduplicates_and_validates():
    class FakeExchange:
        def __init__(self, n=250):
            self.candles = [
                [i * 3600_000, 100.0, 101.0, 99.0, 100.5, 100.0]
                for i in range(n)
            ]

        def fetch_ohlcv(self, symbol, timeframe, since=None, limit=1000):
            if since is None:
                since = self.candles[0][0]
            return [c for c in self.candles if c[0] >= since][:limit]

    df = fetch_ohlcv(FakeExchange(), "BTC/USDT", "1h", since=0, limit=100)
    assert len(df) == 250
    assert df.index.is_unique
    assert df.index.is_monotonic_increasing


def test_csv_roundtrip(tmp_path):
    df = synthetic_ohlcv(60, seed=15)
    path = tmp_path / "ohlcv.csv"
    save_ohlcv_csv(df, path)
    loaded = load_ohlcv_csv(path)
    pd.testing.assert_frame_equal(
        loaded.reset_index(drop=True), df.reset_index(drop=True)
    )
    assert loaded.index.name == "timestamp"