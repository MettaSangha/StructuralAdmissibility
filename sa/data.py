"""Market data ingestion and validation.

The module deliberately separates *fetching* (network, exchange-specific) from
*validation* (pure data integrity).  Tests use synthetic data or injected fake
exchanges and never require credentials or a market connection.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence
import numpy as np
import pandas as pd

OHLCV_REQUIRED = ("open", "high", "low", "close", "volume")
OHLCV_ALL = ("open", "high", "low", "close", "volume")


class DataValidationError(ValueError):
    """Raised when an OHLCV table fails integrity checks."""


@dataclass(frozen=True)
class DataQualityReport:
    n_rows: int
    n_duplicates: int
    n_nonfinite: int
    n_nonpositive_prices: int
    n_ohlc_violations: int
    n_negative_volume: int
    n_gaps: int
    is_clean: bool

    def as_dict(self) -> dict[str, int | bool]:
        return {
            "n_rows": self.n_rows,
            "n_duplicates": self.n_duplicates,
            "n_nonfinite": self.n_nonfinite,
            "n_nonpositive_prices": self.n_nonpositive_prices,
            "n_ohlc_violations": self.n_ohlc_violations,
            "n_negative_volume": self.n_negative_volume,
            "n_gaps": self.n_gaps,
            "is_clean": self.is_clean,
        }


def _to_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "timestamp" in out.columns:
        ts = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
        if ts.isna().any():
            raise DataValidationError(
                f"{int(ts.isna().sum())} rows have invalid or unparseable timestamps"
            )
        out = out.drop(columns=["timestamp"]).assign(timestamp=ts)
        out = out.set_index("timestamp")
    elif not isinstance(out.index, pd.DatetimeIndex):
        raise DataValidationError(
            "input must have a 'timestamp' column or a DatetimeIndex"
        )
    return out


def audit_ohlcv(
    df: pd.DataFrame,
    *,
    check_ohlc: bool = True,
    freq: Optional[str] = None,
) -> DataQualityReport:
    """Return a data-quality report without modifying the input.

    Parameters
    ----------
    df:
        DataFrame with a timestamp column/index and OHLCV columns.
    check_ohlc:
        Whether to check ``high >= max(open, close)`` and
        ``low <= min(open, close)``.
    freq:
        Optional pandas frequency (e.g. ``"1h"``) used to count missing bars.
        Gaps are reported, not treated as errors: market closures and exchange
        outages can be legitimate.
    """

    required = set(OHLCV_REQUIRED)
    missing = sorted(required - set(df.columns))
    if missing:
        raise DataValidationError(f"missing required OHLCV columns: {missing}")

    work = _to_datetime_index(df)
    for col in OHLCV_REQUIRED:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    n_rows = int(len(work))
    n_duplicates = int(work.index.duplicated().sum())
    finite_mask = np.isfinite(work[list(OHLCV_REQUIRED)].to_numpy(dtype=float))
    n_nonfinite = int((~finite_mask).any(axis=1).sum())

    price_cols = ["open", "high", "low", "close"]
    n_nonpositive = int((work[price_cols] <= 0).any(axis=1).sum())
    n_negative_volume = int((work["volume"] < 0).sum())

    n_ohlc_violations = 0
    if check_ohlc:
        tol = 1e-9 * np.maximum(1.0, work[price_cols].abs().max(axis=1).to_numpy())
        bad_high = work["high"].to_numpy() < (
            np.maximum(work["open"].to_numpy(), work["close"].to_numpy()) - tol
        )
        bad_low = work["low"].to_numpy() > (
            np.minimum(work["open"].to_numpy(), work["close"].to_numpy()) + tol
        )
        n_ohlc_violations = int((bad_high | bad_low).sum())

    n_gaps = 0
    if freq is not None and n_rows > 1:
        expected = pd.date_range(
            work.index.min(), work.index.max(), freq=freq, tz="UTC"
        )
        n_gaps = int(len(expected) - n_rows)

    severe = (
        n_nonfinite
        + n_nonpositive
        + n_negative_volume
        + n_ohlc_violations
    )
    return DataQualityReport(
        n_rows=n_rows,
        n_duplicates=n_duplicates,
        n_nonfinite=n_nonfinite,
        n_nonpositive_prices=n_nonpositive,
        n_ohlc_violations=n_ohlc_violations,
        n_negative_volume=n_negative_volume,
        n_gaps=n_gaps,
        is_clean=bool(severe == 0),
    )


def clean_ohlcv(
    df: pd.DataFrame,
    *,
    check_ohlc: bool = True,
    drop_duplicates: bool = True,
    freq: Optional[str] = None,
    strict: bool = True,
) -> pd.DataFrame:
    """Return a sorted, de-duplicated, validated OHLCV frame.

    Duplicates are removed with the last observation kept by default.  Severe
    integrity problems (non-finite values, non-positive prices, negative volume,
    OHLC inconsistencies) raise :class:`DataValidationError` when ``strict`` is
    true; otherwise they are dropped and the cleaned frame is returned.
    """

    required = set(OHLCV_REQUIRED)
    missing = sorted(required - set(df.columns))
    if missing:
        raise DataValidationError(f"missing required OHLCV columns: {missing}")

    work = _to_datetime_index(df)
    for col in OHLCV_REQUIRED:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    n_rows_before = len(work)
    n_duplicates = int(work.index.duplicated().sum())
    if n_duplicates and not drop_duplicates:
        raise DataValidationError(f"{n_duplicates} duplicate timestamps")

    finite_mask = np.isfinite(work[list(OHLCV_REQUIRED)].to_numpy(dtype=float))
    keep = finite_mask.all(axis=1)
    if not keep.all():
        if strict:
            raise DataValidationError(
                f"{int((~keep).sum())} rows contain non-finite OHLCV values"
            )
        work = work.loc[keep]

    price_cols = ["open", "high", "low", "close"]
    n_nonpositive = int((work[price_cols] <= 0).any(axis=1).sum())
    if n_nonpositive:
        if strict:
            raise DataValidationError(
                f"{n_nonpositive} rows have non-positive OHLC prices"
            )
        work = work[(work[price_cols] > 0).all(axis=1)]

    n_negative_volume = int((work["volume"] < 0).sum())
    if n_negative_volume:
        if strict:
            raise DataValidationError(
                f"{n_negative_volume} rows have negative volume"
            )
        work = work[work["volume"] >= 0]

    n_ohlc_violations = 0
    if check_ohlc and len(work):
        tol = 1e-9 * np.maximum(1.0, work[price_cols].abs().max(axis=1).to_numpy())
        bad_high = work["high"].to_numpy() < (
            np.maximum(work["open"].to_numpy(), work["close"].to_numpy()) - tol
        )
        bad_low = work["low"].to_numpy() > (
            np.minimum(work["open"].to_numpy(), work["close"].to_numpy()) + tol
        )
        bad = bad_high | bad_low
        n_ohlc_violations = int(bad.sum())
        if n_ohlc_violations:
            if strict:
                raise DataValidationError(
                    f"{n_ohlc_violations} rows violate OHLC consistency "
                    "(high >= max(open, close), low <= min(open, close))"
                )
            work = work.loc[~bad]

    work = work.sort_index()
    if n_duplicates:
        work = work[~work.index.duplicated(keep="last")]
    if freq is not None and len(work) > 1:
        expected = pd.date_range(
            work.index.min(), work.index.max(), freq=freq, tz="UTC"
        )
        n_gaps = int(len(expected) - len(work))
    else:
        n_gaps = 0

    if len(work) < 2:
        raise DataValidationError("fewer than two usable OHLCV rows")

    # Re-audit the cleaned frame and report the final quality.
    report = audit_ohlcv(work, check_ohlc=check_ohlc, freq=freq)
    if strict and not report.is_clean:
        raise DataValidationError(f"cleaned data still fails audit: {report.as_dict()}")
    return work


def synthetic_ohlcv(
    n: int = 2000,
    *,
    start: str = "2022-01-01",
    freq: str = "1h",
    seed: int = 0,
    volatility: Union[float, Sequence[float]] = 0.01,
    drift: float = 0.0,
    volume_mu: float = 3.0,
    volume_sigma: float = 0.5,
    base_price: float = 100.0,
) -> pd.DataFrame:
    """Generate a deterministic, OHLC-consistent synthetic price path.

    ``volatility`` may be a scalar or a per-bar sequence.  The generator is
    intended for tests and pipeline smoke tests, not as a realistic market
    model.  OHLC values are constructed so that high/low bracket open/close.
    """

    if n < 10:
        raise ValueError("n must be at least 10")
    rng = np.random.default_rng(seed)
    if np.isscalar(volatility):
        vols = np.full(n, float(volatility), dtype=float)
    else:
        vols = np.asarray(volatility, dtype=float)
        if vols.ndim != 1 or len(vols) != n:
            raise ValueError("volatility sequence must be one-dimensional with length n")
    if np.any(~np.isfinite(vols)) or np.any(vols <= 0):
        raise ValueError("volatility values must be finite and positive")

    rets = drift + vols * rng.normal(size=n)
    close = base_price * np.exp(np.cumsum(rets))
    open_ = np.empty(n)
    open_[0] = close[0]
    open_[1:] = close[:-1]

    # Range scale proportional to bar displacement; guaranteed to bracket O/C.
    spread = np.abs(rng.normal(0.0, 0.6, size=n)) * np.maximum(
        np.abs(rets), 1e-6
    ) + 1e-6
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * (1.0 - spread)

    log_vol_scale = np.log(vols / np.median(vols))
    volume = np.exp(
        volume_mu
        + volume_sigma * rng.normal(size=n)
        + 0.5 * log_vol_scale
    )
    volume = np.maximum(volume, 1e-12)

    idx = pd.date_range(start=start, periods=n, freq=freq, tz="UTC")
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        },
        index=idx,
    )


def _exchange_ms(exchange, value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value)
    parser = getattr(exchange, "parse8601", None)
    if parser is not None:
        try:
            return int(parser(value))
        except Exception:
            pass
    return int(pd.Timestamp(value).timestamp() * 1000)


def _fetch_page(
    fetch_fn: Callable[..., Sequence[Sequence[float]]],
    symbol: str,
    timeframe: str,
    since: Optional[int],
    limit: int,
) -> list[list[float]]:
    return list(fetch_fn(symbol=symbol, timeframe=timeframe, since=since, limit=limit))


def fetch_ohlcv(
    exchange: Any,
    symbol: str,
    timeframe: str,
    since: str | int | None = None,
    until: str | int | None = None,
    *,
    limit: int = 1000,
    max_retries: int = 3,
) -> pd.DataFrame:
    """Paginate OHLCV from an exchange-like object and validate the result.

    ``exchange`` must expose ``fetch_ohlcv`` and optionally ``parse8601``.  The
    function accepts an injected fake in tests.  It deduplicates, sorts, and
    validates OHLCV data; it does not manage API keys.
    """

    since_ms = _exchange_ms(exchange, since) if since is not None else None
    until_ms = _exchange_ms(exchange, until) if until is not None else None
    rows: list[list[float]] = []
    seen: set[int] = set()
    pages = 0

    while True:
        params_since = since_ms
        last_error: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            try:
                page = _fetch_page(
                    exchange.fetch_ohlcv,
                    symbol,
                    timeframe,
                    params_since,
                    limit,
                )
                last_error = None
                break
            except Exception as exc:  # network/rate-limit errors
                last_error = exc
                if attempt < max_retries:
                    import time

                    time.sleep(0.25 * (2**attempt))
        if last_error is not None:
            raise RuntimeError(f"exchange fetch failed after retries: {last_error}") from last_error

        if not page:
            break

        new_rows = [c for c in page if int(c[0]) not in seen]
        rows.extend(new_rows)
        seen.update(int(c[0]) for c in new_rows)
        pages += 1

        last_ts = max(int(c[0]) for c in page)
        if until_ms is not None and last_ts >= until_ms:
            break
        if len(page) < limit:
            break
        since_ms = last_ts + 1
        if since_ms <= (int(page[0][0]) if page else 0):
            # Prevent a malformed exchange from looping forever.
            raise RuntimeError("exchange did not advance pagination cursor")

    if not rows:
        raise DataValidationError("exchange returned no OHLCV data")

    raw = pd.DataFrame(
        rows, columns=["timestamp", "open", "high", "low", "close", "volume"]
    )
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], unit="ms", utc=True)
    return clean_ohlcv(raw)


def fetch_ccxt_ohlcv(
    exchange_id: str,
    symbol: str,
    timeframe: str,
    since: str | None = None,
    until: str | None = None,
    *,
    cache_dir: str | Path | None = None,
    limit: int = 1000,
) -> pd.DataFrame:
    """Fetch public OHLCV through ccxt, with an optional CSV cache.

    No API keys are requested or stored.  If ``ccxt`` is not installed this
    raises an actionable ImportError.
    """

    try:
        import ccxt
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "ccxt is required for fetch_ccxt_ohlcv; install it with "
            "'pip install ccxt'"
        ) from exc

    cache_path = None
    if cache_dir is not None:
        cache = Path(cache_dir)
        cache.mkdir(parents=True, exist_ok=True)
        safe_symbol = symbol.replace("/", "_")
        tag = f"{exchange_id}_{safe_symbol}_{timeframe}"
        if since is not None:
            tag += f"_{pd.Timestamp(since).strftime('%Y%m%dT%H%M%SZ')}"
        if until is not None:
            tag += f"_{pd.Timestamp(until).strftime('%Y%m%dT%H%M%SZ')}"
        cache_path = cache / f"{tag}.csv"
        if cache_path.exists():
            return load_ohlcv_csv(cache_path)

    exchange = getattr(ccxt, exchange_id)({"enableRateLimit": True})
    df = fetch_ohlcv(
        exchange,
        symbol,
        timeframe,
        since=since,
        until=until,
        limit=limit,
    )
    if cache_path is not None:
        save_ohlcv_csv(df, cache_path)
    return df


def save_ohlcv_csv(df: pd.DataFrame, path: str | Path) -> Path:
    out = df.reset_index()
    first = str(out.columns[0])
    if first != "timestamp":
        out = out.rename(columns={first: "timestamp"})
    out.to_csv(path, index=False)
    return Path(path)


def load_ohlcv_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return clean_ohlcv(df)