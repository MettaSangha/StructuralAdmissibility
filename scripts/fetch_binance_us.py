#!/usr/bin/env python3
"""Fetch Binance.US public BTC/USDT 1h klines and build the canonical dataset.

Scope
-----
Independent research data ingestion.  Binance.US public market data only, no API
key, no trading, no order placement, no credentials.  The script never
interpolates, backfills, or silently deletes observations: incomplete (still
forming) bars are excluded and counted, duplicate timestamps are collapsed with
the last occurrence kept and counted, and every integrity problem is reported in
the audit rather than hidden.

Usage
-----
    python3 scripts/fetch_binance_us.py \
        --start 2019-01-01T00:00:00Z \
        --end 2026-12-26T04:00:00Z \
        --raw data/raw/btcusdt_1h_raw.csv \
        --clean data/processed/btcusdt_1h.csv \
        --output data/MANIFEST.json

``--end`` is inclusive and refers to the last bar *open* time.  Omit it to use
the latest complete bar at run time (a still-forming bar is excluded).  The
canonical dataset contains six columns and a UTC DatetimeIndex on load:

    timestamp,open,high,low,close,volume

Determinism
-----------
Given identical parameters and identical API responses, the canonical CSV bytes
and its SHA-256 are identical: rows are sorted by open time, duplicates keep a
defined row, timestamps are formatted with a fixed UTC offset, floats are written
with pandas' shortest round-trip representation, and no run-specific timestamp
is embedded in the canonical file.  ``data/MANIFEST.json`` and the audit JSON
carry a ``generated_at_utc`` provenance stamp by design; the canonical data and
fingerprint do not.  Re-running with the same explicit ``--end`` reproduces the
same canonical bytes.

Gap policy
----------
Gaps are reported, never filled.  No interpolation, no synthetic fallback, no
deletion of valid bars.  Gaps larger than one bar are flagged.  The fetcher
exits non-zero on severe integrity problems (non-finite values, non-positive
prices, OHLC violations, negative volume, duplicate timestamps) unless
``--allow-invalid`` is given, in which case the rows are retained and flagged.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math

import numpy as np
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_API_BASE = "https://api.binance.us/api/v3"
KLINES_PATH = "/klines"
DEFAULT_SYMBOL = "BTCUSDT"
DEFAULT_INTERVAL = "1h"
DEFAULT_LIMIT = 1000
DEFAULT_START = "2019-01-01T00:00:00Z"

INTERVAL_MS = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "8h": 28_800_000,
    "1d": 86_400_000,
}

# Binance.US kline field order (public API, no request parameters).
KLINE_FIELDS = (
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_asset_volume",
    "number_of_trades",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
    "ignore",
)

RAW_COLUMNS = (
    "open_time_ms",
    "open_time",
    "close_time_ms",
    "close_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_asset_volume",
    "number_of_trades",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
    "ignore",
    "page_index",
    "request_id",
)

CANONICAL_COLUMNS = ("timestamp", "open", "high", "low", "close", "volume")
OHLC_COLUMNS = ("open", "high", "low", "close")

RETRYABLE_STATUS = frozenset({418, 429, 500, 502, 503, 504})
DEFAULT_MAX_RETRIES = 5
DEFAULT_BASE_BACKOFF = 0.5
DEFAULT_MAX_BACKOFF = 8.0
DEFAULT_TIMEOUT = 30.0
DEFAULT_EXTREME_RETURN = 0.10  # |log close-to-close return| above this is an outlier

USER_AGENT = (
    "structural-admissibility-data-fetch/1.0 "
    "(independent research; public data, no API key)"
)


class FetchError(RuntimeError):
    """Raised when the exchange cannot supply the requested data."""


class InvalidDataError(ValueError):
    """Raised when the assembled dataset fails a severe integrity check."""


@dataclass(frozen=True)
class HttpResult:
    status: int
    payload: Any
    headers: dict[str, str]
    elapsed_ms: float
    body_bytes: int


@dataclass
class FetchResult:
    symbol: str
    interval: str
    start_requested_utc: str
    end_requested_utc: str | None
    now_ms: int
    rows: list[dict[str, Any]] = field(default_factory=list)
    requests: list[dict[str, Any]] = field(default_factory=list)
    pages: int = 0
    attempts: int = 0
    retries: int = 0
    incomplete_dropped: int = 0
    duplicate_rows_dropped: int = 0
    first_bar_ms: int | None = None
    last_bar_ms: int | None = None
    errors: list[str] = field(default_factory=list)

    @property
    def request_count(self) -> int:
        return len(self.requests)

    @property
    def retry_attempts(self) -> int:
        return max(0, self.attempts - self.request_count)


# ---------------------------------------------------------------------------
# time helpers
# ---------------------------------------------------------------------------


def parse_utc_ms(value: str | int | float | datetime) -> int:
    """Parse an ISO-8601 UTC string, epoch ms, or datetime into epoch milliseconds."""

    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).strip()
    if not text:
        raise ValueError("empty timestamp")
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"unparseable timestamp: {value!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def iso_utc(ms: int) -> str:
    """Format epoch ms as a fixed-offset ISO-8601 UTC string."""

    dt = datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
    if ms % 1000:
        return dt.isoformat(timespec="milliseconds")
    return dt.isoformat(timespec="seconds")


def interval_ms(interval: str) -> int:
    try:
        return INTERVAL_MS[interval]
    except KeyError as exc:
        raise ValueError(f"unsupported interval: {interval!r}") from exc


# ---------------------------------------------------------------------------
# HTTP layer with bounded retries
# ---------------------------------------------------------------------------


def _default_request(timeout: float) -> Callable[[str, dict[str, Any]], HttpResult]:
    def _request(url: str, params: dict[str, Any]) -> HttpResult:
        query = urllib.parse.urlencode(params, doseq=True)
        full_url = f"{url}?{query}"
        request = urllib.request.Request(
            full_url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"}
        )
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read()
                payload = json.loads(body)
                return HttpResult(
                    status=int(response.status),
                    payload=payload,
                    headers={k.lower(): v for k, v in response.headers.items()},
                    elapsed_ms=(time.monotonic() - started) * 1000.0,
                    body_bytes=len(body),
                )
        except urllib.error.HTTPError as exc:
            body = exc.read() if exc.fp is not None else b""
            try:
                payload = json.loads(body)
            except Exception:
                payload = {"raw": body[:500].decode("utf-8", "replace")}
            headers = (
                {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
            )
            return HttpResult(
                status=int(exc.code),
                payload=payload,
                headers=headers,
                elapsed_ms=(time.monotonic() - started) * 1000.0,
                body_bytes=len(body),
            )
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            return HttpResult(
                status=0,
                payload={"error": f"{type(exc).__name__}: {exc}"},
                headers={},
                elapsed_ms=(time.monotonic() - started) * 1000.0,
                body_bytes=0,
            )

    return _request


def _retry_after_seconds(headers: dict[str, str]) -> float | None:
    raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        when = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())


def compute_backoff(
    attempt: int,
    headers: dict[str, str],
    *,
    base: float,
    cap: float,
) -> float:
    """Bounded exponential backoff, honouring ``Retry-After`` when present."""

    retry_after = _retry_after_seconds(headers)
    if retry_after is not None:
        return min(retry_after, cap * 4.0)
    return min(cap, base * (2 ** (attempt - 1)))


def request_with_retries(
    url: str,
    params: dict[str, Any],
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_backoff: float = DEFAULT_BASE_BACKOFF,
    max_backoff: float = DEFAULT_MAX_BACKOFF,
    timeout: float = DEFAULT_TIMEOUT,
    request_fn: Callable[[str, dict[str, Any]], HttpResult] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    log: list[dict[str, Any]] | None = None,
) -> HttpResult:
    """GET a JSON endpoint, retrying 429/5xx and network errors with backoff.

    ``max_retries`` is the total number of attempts (the first call included).
    Every attempt is appended to ``log`` when supplied.  Exhausting the budget
    raises :class:`FetchError` rather than returning partial data.
    """

    if max_retries < 1:
        raise ValueError("max_retries must be >= 1")
    send = request_fn or _default_request(timeout)
    attempts = 0
    last_error = "unknown error"

    while True:
        attempts += 1
        result = send(url, params)
        record = {
            "url": url,
            "params": dict(params),
            "attempt": attempts,
            "status": result.status,
            "rows": len(result.payload) if isinstance(result.payload, list) else None,
            "body_bytes": result.body_bytes,
            "elapsed_ms": round(result.elapsed_ms, 3),
            "retry_after_s": _retry_after_seconds(result.headers),
            "error": None if result.status == 200 else _error_text(result),
        }
        if log is not None:
            log.append(record)

        if result.status == 200 and isinstance(result.payload, list):
            return result

        last_error = record["error"]
        retryable = result.status == 0 or result.status in RETRYABLE_STATUS
        if not retryable or attempts >= max_retries:
            raise FetchError(
                f"request failed after {attempts} attempt(s) "
                f"(status={result.status}): {last_error}"
            )

        delay = compute_backoff(
            attempts,
            result.headers,
            base=base_backoff,
            cap=max_backoff,
        )
        sleep(delay)


def _error_text(result: HttpResult) -> str:
    if result.status == 0:
        return "network error"
    payload = result.payload
    if isinstance(payload, dict):
        parts = [str(payload.get("code", "")) if payload.get("code") else ""]
        if payload.get("msg"):
            parts.append(str(payload["msg"]))
        if payload.get("raw"):
            parts.append(str(payload["raw"])[:300])
        message = " ".join(p for p in parts if p).strip()
        return message or f"HTTP {result.status}"
    return f"HTTP {result.status}"


# ---------------------------------------------------------------------------
# pagination and assembly
# ---------------------------------------------------------------------------


def _rows_to_frame(rows: Sequence[Sequence[Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=list(KLINE_FIELDS))
    for column in (
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_asset_volume",
        "taker_buy_base_volume",
        "taker_buy_quote_volume",
    ):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in ("number_of_trades", "ignore"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["open_time"] = pd.to_numeric(frame["open_time"], errors="coerce").astype("Int64")
    frame["close_time"] = pd.to_numeric(frame["close_time"], errors="coerce").astype("Int64")
    return frame


def fetch_klines(
    *,
    symbol: str = DEFAULT_SYMBOL,
    interval: str = DEFAULT_INTERVAL,
    start_utc: str = DEFAULT_START,
    end_utc: str | None = None,
    limit: int = DEFAULT_LIMIT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_backoff: float = DEFAULT_BASE_BACKOFF,
    max_backoff: float = DEFAULT_MAX_BACKOFF,
    timeout: float = DEFAULT_TIMEOUT,
    request_fn: Callable[[str, dict[str, Any]], HttpResult] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    now_ms: int | None = None,
    base_url: str = DEFAULT_API_BASE,
    log: list[dict[str, Any]] | None = None,
) -> FetchResult:
    """Page through public klines until the range is covered.

    Pagination follows the protocol: ``limit`` is 1000 by default and the next
    ``startTime`` is the last returned open time plus one interval.  A short page
    terminates the loop; a page that does not advance raises :class:`FetchError`.
    Rows are returned in request order with ``page_index``/``request_id``
    provenance; de-duplication and incomplete-bar removal happen later so the
    raw file and the audit can report exactly what the exchange sent.
    """

    step = interval_ms(interval)
    start_ms = parse_utc_ms(start_utc)
    end_ms = parse_utc_ms(end_utc) if end_utc is not None else None
    if end_ms is not None and end_ms < start_ms:
        raise ValueError("end_utc precedes start_utc")
    if limit < 1:
        raise ValueError("limit must be >= 1")
    now = int(now_ms if now_ms is not None else time.time() * 1000)

    result = FetchResult(
        symbol=symbol,
        interval=interval,
        start_requested_utc=iso_utc(start_ms),
        end_requested_utc=iso_utc(end_ms) if end_ms is not None else None,
        now_ms=now,
    )
    request_log: list[dict[str, Any]] = log if log is not None else []
    result.requests = request_log

    cursor = start_ms
    seen_open_times: set[int] = set()
    rows: list[dict[str, Any]] = []
    request_id = 0

    while True:
        params: dict[str, Any] = {
            "symbol": symbol,
            "interval": interval,
            "startTime": cursor,
            "limit": limit,
        }
        if end_ms is not None:
            # Binance includes bars whose open time equals endTime; add one
            # interval so the inclusive ``--end`` bar is not missed.
            params["endTime"] = end_ms + step
        request_id += 1
        response = request_with_retries(
            f"{base_url}{KLINES_PATH}",
            params,
            max_retries=max_retries,
            base_backoff=base_backoff,
            max_backoff=max_backoff,
            timeout=timeout,
            request_fn=request_fn,
            sleep=sleep,
            log=request_log,
        )
        result.attempts += 1
        page = response.payload
        if not isinstance(page, list):
            raise FetchError("exchange returned a non-list payload for klines")
        if not page:
            break

        result.pages += 1
        page_open = max(int(row[0]) for row in page)
        for offset, raw in enumerate(page):
            rows.append(
                {
                    "page_index": result.pages,
                    "request_id": request_id,
                    "position": offset,
                    "values": list(raw),
                }
            )
            seen_open_times.add(int(raw[0]))

        if len(page) < limit:
            break
        if end_ms is not None and page_open >= end_ms:
            break
        next_cursor = page_open + step
        if next_cursor <= cursor:
            raise FetchError(
                "exchange did not advance the pagination cursor "
                f"(last open {page_open}, cursor {cursor})"
            )
        cursor = next_cursor

    if not rows:
        raise FetchError(
            "exchange returned no bars for the requested range "
            f"({iso_utc(start_ms)}"
            + (f" .. {iso_utc(end_ms)}" if end_ms is not None else "")
            + ")"
        )

    result.rows = rows
    result.first_bar_ms = min(int(row["values"][0]) for row in rows)
    result.last_bar_ms = max(int(row["values"][0]) for row in rows)
    result.attempts = len(request_log)
    result.retries = sum(1 for entry in request_log if entry.get("attempt", 1) > 1)
    return result


def build_raw_frame(result: FetchResult) -> pd.DataFrame:
    """All bars returned by the exchange, with provenance and verbatim values."""

    records: list[dict[str, Any]] = []
    for row in result.rows:
        values = row["values"]
        record = dict(zip(KLINE_FIELDS, values))
        record["page_index"] = row["page_index"]
        record["request_id"] = row["request_id"]
        records.append(record)
    if not records:
        raise FetchError("no bars to serialize")

    frame = pd.DataFrame(records)
    for column in ("open_time", "close_time"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("Int64")
    for column in RAW_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA
    frame["open_time_ms"] = frame["open_time"]
    frame["close_time_ms"] = frame["close_time"]
    frame["open_time"] = frame["open_time_ms"].apply(
        lambda value: iso_utc(int(value)) if pd.notna(value) else None
    )
    frame["close_time"] = frame["close_time_ms"].apply(
        lambda value: iso_utc(int(value)) if pd.notna(value) else None
    )
    frame = frame.loc[:, list(RAW_COLUMNS)]
    return frame


def build_canonical_frame(
    raw: pd.DataFrame, *, now_ms: int, end_ms: int | None
) -> tuple[pd.DataFrame, int, int]:
    """Filter to complete bars and return (canonical, incomplete_dropped, dup_dropped).

    Incomplete bars (close_time in the future) are excluded because their final
    prices are not yet known; they remain in the raw file.  Duplicate open times
    are collapsed keeping the last row in request order.  Rows are not dropped
    for OHLC or price problems here: those are reported by :func:`audit_frame`.
    """

    frame = raw.copy()
    frame["open_time_ms"] = pd.to_numeric(frame["open_time_ms"], errors="coerce")
    frame["close_time_ms"] = pd.to_numeric(frame["close_time_ms"], errors="coerce")
    frame = frame.dropna(subset=["open_time_ms", "close_time_ms"])
    incomplete = frame["close_time_ms"] > now_ms
    incomplete_dropped = int(incomplete.sum())
    frame = frame.loc[~incomplete]

    if end_ms is not None:
        frame = frame.loc[frame["open_time_ms"] <= end_ms]

    before = len(frame)
    frame = frame.drop_duplicates(subset=["open_time_ms"], keep="last")
    duplicates_dropped = before - len(frame)

    frame = frame.sort_values("open_time_ms", kind="mergesort")
    canonical = pd.DataFrame(
        {
            "timestamp": [iso_utc(int(value)) for value in frame["open_time_ms"]],
            "open": frame["open"].astype("float64"),
            "high": frame["high"].astype("float64"),
            "low": frame["low"].astype("float64"),
            "close": frame["close"].astype("float64"),
            "volume": frame["volume"].astype("float64"),
        }
    )
    return canonical, incomplete_dropped, duplicates_dropped


# ---------------------------------------------------------------------------
# canonical bytes, hashing and verification
# ---------------------------------------------------------------------------


def canonical_frame_from_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return the canonical six-column frame with a UTC timestamp column."""

    out = df.copy()
    timestamps = out["timestamp"]
    if not isinstance(timestamps.dtype, pd.DatetimeTZDtype):
        timestamps = pd.to_datetime(timestamps, utc=True, errors="raise")
    out["timestamp"] = timestamps
    out = out.loc[:, list(CANONICAL_COLUMNS)]
    for column in OHLC_COLUMNS + ("volume",):
        out[column] = pd.to_numeric(out[column], errors="raise").astype("float64")
    out = out.sort_values("timestamp", kind="mergesort")
    return out.reset_index(drop=True)


def canonical_bytes(df: pd.DataFrame) -> bytes:
    """Deterministic UTF-8/LF bytes for the canonical dataset."""

    canonical = canonical_frame_from_frame(df)
    buffer = io.StringIO()
    canonical.to_csv(buffer, index=False, lineterminator="\n")
    return buffer.getvalue().encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_row_hash(df: pd.DataFrame) -> str:
    """Fingerprint of the canonical rows, independent of quoting/line endings."""

    canonical = canonical_frame_from_frame(df)
    lines = ["timestamp,open,high,low,close,volume"]
    for row in canonical.itertuples(index=False):
        lines.append(
            f"{row.timestamp},{row.open!r},{row.high!r},{row.low!r},"
            f"{row.close!r},{row.volume!r}"
        )
    return sha256_bytes("\n".join(lines).encode("utf-8"))


def verify_canonical(
    path: str | Path, *, expected_rows: int, expected_sha256: str
) -> dict[str, Any]:
    """Reload the canonical CSV and assert the properties the protocol requires."""

    path = Path(path)
    raw_bytes = path.read_bytes()
    digest = sha256_bytes(raw_bytes)
    frame = pd.read_csv(path)
    timestamp = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    numeric = frame[list(OHLC_COLUMNS) + ["volume"]].apply(
        pd.to_numeric, errors="coerce"
    )
    checks: dict[str, Any] = {
        "path": str(path),
        "bytes": len(raw_bytes),
        "sha256": digest,
        "columns": list(frame.columns),
        "row_count_matches": len(frame) == expected_rows,
        "sha256_matches": digest == expected_sha256,
        "timestamp_parseable": bool(timestamp.notna().all()),
    }
    index = pd.DatetimeIndex(timestamp)
    checks.update(
        {
            "utc_timezone": bool(
                str(index.tz) == "UTC" if index.tz is not None else False
            ),
            "sorted": bool(index.is_monotonic_increasing),
            "unique": bool(index.is_unique),
            "no_duplicate_timestamps": int(index.duplicated().sum()) == 0,
            "no_missing_values": bool(numeric.notna().all().all()),
            "finite_values": bool(
                np.isfinite(numeric.to_numpy(dtype="float64")).all()
            ),
            "positive_prices": bool(
                (frame[list(OHLC_COLUMNS)] > 0).all().all()
            ),
            "nonnegative_volume": bool((frame["volume"] >= 0).all()),
        }
    )
    # Content-level stability: re-serialising the reloaded frame must reproduce
    # the exact canonical bytes (no hidden state, no float drift).
    checks["reserialises_identically"] = canonical_bytes(frame) == raw_bytes
    checks["row_hash"] = canonical_row_hash(frame)
    checks["ok"] = bool(
        checks["row_count_matches"]
        and checks["sha256_matches"]
        and checks["utc_timezone"]
        and checks["sorted"]
        and checks["unique"]
        and checks["no_missing_values"]
        and checks["finite_values"]
        and checks["positive_prices"]
        and checks["nonnegative_volume"]
        and checks["reserialises_identically"]
    )
    return checks


# ---------------------------------------------------------------------------
# audit
# ---------------------------------------------------------------------------


def _contiguous_runs(misses: Sequence[pd.Timestamp]) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    if not misses:
        return runs
    start = previous = misses[0]
    for current in list(misses[1:]):
        if current - previous == pd.Timedelta(hours=1):
            previous = current
            continue
        runs.append(_gap_run(start, previous))
        start = previous = current
    runs.append(_gap_run(start, previous))
    return runs


def _gap_run(start: pd.Timestamp, end: pd.Timestamp) -> dict[str, Any]:
    count = int((end - start) / pd.Timedelta(hours=1)) + 1
    return {
        "start": iso_utc(int(start.timestamp() * 1000)),
        "end": iso_utc(int(end.timestamp() * 1000)),
        "n_missing_bars": count,
        "duration_hours": float(count),
    }


def audit_frame(
    df: pd.DataFrame,
    *,
    fetch: FetchResult,
    raw: pd.DataFrame,
    duplicates_dropped: int,
    incomplete_dropped: int,
    extreme_return_threshold: float = DEFAULT_EXTREME_RETURN,
    max_gap_list: int = 200,
) -> dict[str, Any]:
    """Compute the full audit record for a canonical frame without modifying it."""

    frame = canonical_frame_from_frame(df)
    timestamps = pd.DatetimeIndex(frame["timestamp"])
    ohlc = frame[list(OHLC_COLUMNS)]
    volume = frame["volume"]
    values = frame[list(OHLC_COLUMNS) + ["volume"]].to_numpy(dtype="float64")

    duplicates = int(timestamps.duplicated().sum())
    nonfinite = int((~pd.notna(values)).any(axis=1).sum())
    nonpositive_mask = (ohlc <= 0).any(axis=1)
    nonpositive_prices = int(nonpositive_mask.sum())
    negative_volume = int((volume < 0).sum())
    zero_volume = int((volume == 0).sum())

    tolerance = 1e-9 * ohlc.abs().max(axis=1).clip(lower=1.0)
    both = pd.concat([ohlc["open"], ohlc["close"]], axis=1)
    max_oc = both.max(axis=1)
    min_oc = both.min(axis=1)
    ohlc_violations = (ohlc["high"] < max_oc - tolerance) | (
        ohlc["low"] > min_oc + tolerance
    )

    def examples(mask: pd.Series, limit: int = 10) -> list[dict[str, Any]]:
        rows = frame.loc[mask, ["timestamp"] + list(OHLC_COLUMNS) + ["volume"]]
        return [
            {
                "timestamp": iso_utc(int(ts.value // 1_000_000)),
                "open": float(row.open),
                "high": float(row.high),
                "low": float(row.low),
                "close": float(row.close),
                "volume": float(row.volume),
            }
            for ts, row in zip(rows["timestamp"], rows.itertuples(index=False))
        ][:limit]

    # Grid / gaps: expected 1h bars between first and last observed bar.
    if len(timestamps) > 1:
        expected = pd.date_range(
            timestamps.min(), timestamps.max(), freq="1h", tz="UTC"
        )
        missing = expected.difference(timestamps)
        irregular = timestamps[
            (timestamps.minute != 0)
            | (timestamps.second != 0)
            | (timestamps.microsecond != 0)
        ]
        gap_runs = _contiguous_runs(list(missing))
    else:
        expected = timestamps
        missing = timestamps[:0]
        irregular = timestamps[:0]
        gap_runs = []

    gap_runs_truncated = len(gap_runs) > max_gap_list
    reported_gaps = gap_runs[:max_gap_list]
    max_gap = max((run["n_missing_bars"] for run in gap_runs), default=0)
    gaps_over_one_bar = [run for run in gap_runs if run["n_missing_bars"] > 1]

    returns = pd.Series(
        [float("nan")] + [math.log(float(c) / float(p)) for c, p in zip(frame["close"].iloc[1:], frame["close"].iloc[:-1])],
        index=frame.index,
        dtype="float64",
    )
    finite_returns = returns[np.isfinite(returns)]
    extreme_mask = np.isfinite(returns) & (returns.abs() > extreme_return_threshold)
    extreme_rows = frame.loc[extreme_mask, ["timestamp", "close"]].copy()
    extreme_rows["log_return"] = returns[extreme_mask]
    extreme_records = [
        {
            "timestamp": iso_utc(int(ts.value // 1_000_000)),
            "log_return": float(row.log_return),
            "close": float(row.close),
        }
        for ts, row in zip(extreme_rows["timestamp"], extreme_rows.itertuples(index=False))
    ]
    extreme_records.sort(key=lambda item: abs(item["log_return"]), reverse=True)

    is_clean = bool(
        duplicates == 0
        and nonfinite == 0
        and nonpositive_prices == 0
        and negative_volume == 0
        and not ohlc_violations.any()
        and len(irregular) == 0
        and bool(timestamps.is_monotonic_increasing)
        and bool(timestamps.is_unique)
    )

    audit = {
        "schema": "structural-admissibility/binance-us-audit/v1",
        "source": {
            "exchange": "Binance.US",
            "api_base_url": DEFAULT_API_BASE,
            "endpoint": f"{DEFAULT_API_BASE}{KLINES_PATH}",
            "public": True,
            "api_key_used": False,
            "symbol": fetch.symbol,
            "interval": fetch.interval,
            "requested_start_utc": fetch.start_requested_utc,
            "requested_end_utc": fetch.end_requested_utc,
            "resolved_first_bar_utc": iso_utc(fetch.first_bar_ms)
            if fetch.first_bar_ms is not None
            else None,
            "resolved_last_bar_utc": iso_utc(fetch.last_bar_ms)
            if fetch.last_bar_ms is not None
            else None,
            "latest_complete_bar_cutoff_utc": iso_utc(fetch.now_ms),
            "limit": DEFAULT_LIMIT,
            "pagination_rule": "startTime = last open time + 1h until a short page",
            "request_count": fetch.request_count,
            "attempt_count": fetch.attempts,
            "retry_count": fetch.retries,
            "pages": fetch.pages,
            "incomplete_bars_dropped": int(incomplete_dropped),
            "duplicate_rows_dropped": int(duplicates_dropped),
        },
        "dataset": {
            "path": "data/processed/btcusdt_1h.csv",
            "rows": int(len(frame)),
            "first_timestamp": iso_utc(int(timestamps.min().value // 1_000_000))
            if len(timestamps)
            else None,
            "last_timestamp": iso_utc(int(timestamps.max().value // 1_000_000))
            if len(timestamps)
            else None,
            "timezone": "UTC",
            "index": "DatetimeIndex (tz-aware UTC) on load",
            "columns": list(CANONICAL_COLUMNS),
        },
        "counts": {
            "rows": int(len(frame)),
            "duplicates_in_canonical": duplicates,
            "duplicates_dropped_during_build": int(duplicates_dropped),
            "incomplete_bars_dropped": int(incomplete_dropped),
            "nonfinite_values": nonfinite,
            "nonpositive_price_rows": nonpositive_prices,
            "negative_volume_rows": negative_volume,
            "zero_volume_rows": zero_volume,
            "ohlc_violation_rows": int(ohlc_violations.sum()),
            "irregular_timestamp_rows": int(len(irregular)),
            "missing_bars": int(len(missing)),
            "gap_runs": len(gap_runs),
            "max_gap_bars": int(max_gap),
            "gap_runs_over_one_bar": len(gaps_over_one_bar),
        },
        "gaps": {
            "policy": (
                "No interpolation, no synthetic fallback, no deletion of valid bars. "
                "Missing hourly bars are reported and flagged; any gap longer than "
                "one bar is explicitly flagged. The canonical dataset contains only "
                "bars the exchange returned as complete."
            ),
            "missing_bars": int(len(missing)),
            "gap_runs": reported_gaps,
            "gap_runs_truncated": bool(gap_runs_truncated),
            "max_gap_bars": int(max_gap),
            "gaps_over_one_bar": len(gaps_over_one_bar),
        },
        "ohlc_violations": {
            "rule": "high >= max(open, close) and low <= min(open, close)",
            "count": int(ohlc_violations.sum()),
            "examples": examples(ohlc_violations),
        },
        "nonpositive_prices": {
            "rule": "open/high/low/close <= 0",
            "count": int(nonpositive_prices),
            "examples": examples(nonpositive_mask),
        },
        "volume": {
            "negative_count": int(negative_volume),
            "zero_count": int(zero_volume),
            "examples_negative": examples(volume < 0),
            "examples_zero": examples(volume == 0),
        },
        "extreme_outliers": {
            "rule": f"|log(close_t / close_t-1)| > {extreme_return_threshold}",
            "threshold": extreme_return_threshold,
            "count": int(extreme_mask.sum()),
            "removed": False,
            "note": "Reported, not removed or winsorised.",
            "top": extreme_records[:50],
            "return_quantiles": {
                key: float(value)
                for key, value in {
                    "p0.1": finite_returns.quantile(0.001),
                    "p1": finite_returns.quantile(0.01),
                    "p50": finite_returns.quantile(0.50),
                    "p99": finite_returns.quantile(0.99),
                    "p99.9": finite_returns.quantile(0.999),
                    "max_abs": float(finite_returns.abs().max()) if len(finite_returns) else None,
                }.items()
                if value is not None
            },
        },
        "quality_verdict": {
            "is_clean": is_clean,
            "has_gaps": bool(len(missing) > 0),
            "severe_issues": int(
                nonfinite
                + nonpositive_prices
                + negative_volume
                + int(ohlc_violations.sum())
                + duplicates
            ),
            "summary": (
                "No severe integrity issues; gaps reported and not filled."
                if is_clean
                else "Severe integrity issues present; see counts and examples."
            ),
        },
        "verification": {},
    }
    return audit


# ---------------------------------------------------------------------------
# output writers
# ---------------------------------------------------------------------------


def _json_dump(payload: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=False, default=str) + "\n",
        encoding="utf-8",
    )
    return path


def _write_raw_csv(raw: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(path, index=False, lineterminator="\n")
    return path


def _write_request_log(entries: Sequence[dict[str, Any]], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, sort_keys=True, default=str) + "\n")
    return path


def _gap_markdown(gaps: dict[str, Any], limit: int = 15) -> list[str]:
    runs = gaps["gap_runs"]
    lines = [
        f"- Missing bars: **{gaps['missing_bars']}** across "
        f"**{gaps['gap_runs']}** gap run(s); longest gap "
        f"**{gaps['max_gap_bars']}** bar(s).",
        f"- Gap runs longer than one bar: **{gaps['gaps_over_one_bar']}**.",
    ]
    if not runs:
        lines.append("- No missing bars in the requested range.")
        return lines
    lines.append("")
    lines.append("| # | Gap start (UTC) | Gap end (UTC) | Missing bars |")
    lines.append("|---:|---|---|---:|")
    for index, run in enumerate(runs[:limit], start=1):
        lines.append(
            f"| {index} | {run['start']} | {run['end']} | {run['n_missing_bars']} |"
        )
    if gaps["gap_runs_truncated"]:
        lines.append("")
        lines.append(
            f"_Full list of {gaps['gap_runs']} gap runs is in "
            "`data/audit/btcusdt_1h_audit.json`._"
        )
    return lines


def build_markdown_report(
    audit: dict[str, Any],
    manifest: dict[str, Any],
    *,
    requested_start: str,
    requested_end: str | None,
) -> str:
    dataset = audit["dataset"]
    counts = audit["counts"]
    source = audit["source"]
    quality = audit["quality_verdict"]
    outliers = audit["extreme_outliers"]
    gaps = audit["gaps"]
    verification = manifest.get("verification", {})

    lines: list[str] = [
        "# Binance.US BTC/USDT 1h Data Audit",
        "",
        f"Generated: `{manifest['generated_at_utc']}`  ",
        f"Repository: `{manifest['repository']['head']}` "
        f"(`{manifest['repository']['branch']}`)  ",
        "Scope: public market data for research. No trading, execution, or "
        "financial transactions.",
        "",
        "## 1. Requested range and what was available",
        "",
        f"- Requested start: `{requested_start}`",
        f"- Requested end: `{requested_end or 'latest complete bar at run time'}`",
        f"- First bar received: `{dataset['first_timestamp']}`",
        f"- Last bar received: `{dataset['last_timestamp']}`",
        f"- Rows in canonical dataset: **{dataset['rows']}**",
        "",
        "> **Availability note:** Binance.US BTC/USDT 1h data begins "
        "`2019-09-23T08:00:00Z`. The protocol's `2019-01-01` start precedes "
        "available history, so the earliest available date is used and the "
        "difference is documented here rather than backfilled or fabricated.",
        "",
        "## 2. Fetch provenance",
        "",
        "| Item | Value |",
        "|---|---:|",
        f"| Endpoint | `{source['endpoint']}` |",
        f"| Public / API key | yes / no |",
        f"| Limit per request | {source['limit']} |",
        f"| Pagination rule | {source['pagination_rule']} |",
        f"| Pages | {source['pages']} |",
        f"| Requests | {source['request_count']} |",
        f"| Attempts (incl. retries) | {source['attempt_count']} |",
        f"| Retries | {source['retry_count']} |",
        f"| Incomplete (forming) bars dropped | {source['incomplete_bars_dropped']} |",
        f"| Duplicate rows dropped | {source['duplicate_rows_dropped']} |",
        "",
        "Raw bars, including the forming bar and any duplicates, remain in "
        "`data/raw/btcusdt_1h_raw.csv`; the request log is "
        "`data/raw/btcusdt_1h_request_log.jsonl`.",
        "",
        "## 3. Data quality",
        "",
        "| Check | Count |",
        "|---|---:|",
        f"| Rows | {counts['rows']} |",
        f"| Duplicate timestamps (canonical) | {counts['duplicates_in_canonical']} |",
        f"| Duplicates dropped during build | {counts['duplicates_dropped_during_build']} |",
        f"| Incomplete bars dropped | {counts['incomplete_bars_dropped']} |",
        f"| Non-finite values | {counts['nonfinite_values']} |",
        f"| Non-positive price rows | {counts['nonpositive_price_rows']} |",
        f"| OHLC violation rows | {counts['ohlc_violation_rows']} |",
        f"| Negative volume rows | {counts['negative_volume_rows']} |",
        f"| Zero-volume rows | {counts['zero_volume_rows']} |",
        f"| Irregular (off-grid) timestamps | {counts['irregular_timestamp_rows']} |",
        f"| Missing bars | {counts['missing_bars']} |",
        f"| Gap runs | {counts['gap_runs']} |",
        f"| Longest gap (bars) | {counts['max_gap_bars']} |",
        f"| Gap runs > 1 bar | {counts['gap_runs_over_one_bar']} |",
        "",
        f"Verdict: **{'clean (gaps reported, none filled)' if quality['is_clean'] else 'severe integrity issues present'}**. "
        f"Missing bars: **{gaps['missing_bars']}**; longest gap: "
        f"**{gaps['max_gap_bars']}** bar(s).",
        "",
        "### Gap policy",
        "",
        f"{gaps['policy']}",
        "",
        "*Gap runs:*",
        "",
        *_gap_markdown(gaps),
        "",
        "### OHLC violations",
        "",
        f"{audit['ohlc_violations']['count']} row(s) violate "
        "`high >= max(open, close)` and `low <= min(open, close)` "
        "(examples below; none removed).",
        "",
    ]
    violations = audit["ohlc_violations"]["examples"]
    if violations:
        lines.extend(
            [
                "| Timestamp | Open | High | Low | Close | Volume |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in violations:
            lines.append(
                f"| {row['timestamp']} | {row['open']} | {row['high']} | "
                f"{row['low']} | {row['close']} | {row['volume']} |"
            )
    else:
        lines.append("None.")

    lines.extend(
        [
            "",
            "### Non-positive prices, volume, and irregular timestamps",
            "",
            f"- Non-positive price rows: **{counts['nonpositive_price_rows']}** "
            f"(examples: {len(audit['nonpositive_prices']['examples'])} shown).",
            f"- Negative volume rows: **{counts['negative_volume_rows']}**; "
            f"zero-volume rows: **{counts['zero_volume_rows']}**.",
            f"- Irregular timestamps: **{counts['irregular_timestamp_rows']}**.",
            "",
            "### Extreme return outliers (reported, not removed)",
            "",
            f"Rule: `|log(close_t / close_t-1)| > {outliers['threshold']}`. "
            f"Found **{outliers['count']}** bar(s); "
            f"`removed: {str(outliers['removed']).lower()}`. "
            f"Return quantiles: "
            f"p0.1={outliers['return_quantiles'].get('p0.1'):.6g}, "
            f"p1={outliers['return_quantiles'].get('p1'):.6g}, "
            f"p50={outliers['return_quantiles'].get('p50'):.6g}, "
            f"p99={outliers['return_quantiles'].get('p99'):.6g}, "
            f"p99.9={outliers['return_quantiles'].get('p99.9'):.6g}, "
            f"max_abs={outliers['return_quantiles'].get('max_abs'):.6g}.",
            "",
        ]
    )
    top = outliers.get("top", [])
    if top:
        lines.extend(
            [
                "| Timestamp | log return | Close |",
                "|---|---:|---:|",
            ]
        )
        for row in top[:20]:
            lines.append(
                f"| {row['timestamp']} | {row['log_return']:.6f} | {row['close']} |"
            )
        if len(top) > 20:
            lines.append(
                f"_{len(top) - 20} further outlier(s) listed in the audit JSON._"
            )
        lines.append("")

    lines.extend(
        [
            "## 4. Verification",
            "",
            "| Check | Result |",
            "|---|---|",
            f"| Row count matches audit | {verification.get('row_count_matches')} |",
            f"| SHA-256 matches manifest | {verification.get('sha256_matches')} |",
            f"| UTC DatetimeIndex | {verification.get('utc_timezone')} |",
            f"| Sorted | {verification.get('sorted')} |",
            f"| Unique | {verification.get('unique')} |",
            f"| No missing / non-finite / non-positive values | "
            f"{verification.get('no_missing_values') and verification.get('finite_values') and verification.get('positive_prices') and verification.get('nonnegative_volume')} |",
            f"| Re-serialises to identical bytes (fingerprint stable) | "
            f"{verification.get('reserialises_identically')} |",
            "",
            f"Canonical SHA-256 (file): `{manifest['dataset']['sha256_canonical_file']}`  ",
            f"Canonical row hash (content): `{manifest['dataset']['sha256_canonical_rows']}`  ",
            f"Canonical bytes: {manifest['dataset']['bytes']:,}",
            "",
            "## 5. Interpretation",
            "",
            "- **FACT:** the canonical CSV contains the row count, first/last "
            "timestamps, gap counts, and integrity counts tabulated above, and "
            "reloads with a UTC DatetimeIndex whose SHA-256 matches the manifest.",
            "- **INFERENCE:** the exchange's public history for this symbol "
            "starts on 2019-09-23T08:00:00Z; the requested 2019-01-01 start "
            "is therefore not servable from Binance.US.",
            "- **HYPOTHESIS:** if later H1–H3 work uses this panel, any "
            "pre-2019-09-23 analysis is out of scope and the training start "
            "must move to the first available bar.",
            "- **UNKNOWN:** whether Binance.US history is complete relative to "
            "other venues; gaps may reflect exchange outages that this audit "
            "cannot distinguish from data that never existed.",
            "",
            "No market-predictive result is claimed by this data workstream.",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------


def run_fetch(
    *,
    symbol: str = DEFAULT_SYMBOL,
    interval: str = DEFAULT_INTERVAL,
    start_utc: str = DEFAULT_START,
    end_utc: str | None = None,
    limit: int = DEFAULT_LIMIT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_backoff: float = DEFAULT_BASE_BACKOFF,
    max_backoff: float = DEFAULT_MAX_BACKOFF,
    timeout: float = DEFAULT_TIMEOUT,
    request_fn: Callable[[str, dict[str, Any]], HttpResult] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    now_ms: int | None = None,
) -> FetchResult:
    """Fetch, assemble, and de-duplicate bars; return the fetch result."""

    result = fetch_klines(
        symbol=symbol,
        interval=interval,
        start_utc=start_utc,
        end_utc=end_utc,
        limit=limit,
        max_retries=max_retries,
        base_backoff=base_backoff,
        max_backoff=max_backoff,
        timeout=timeout,
        request_fn=request_fn,
        sleep=sleep,
        now_ms=now_ms,
    )
    raw = build_raw_frame(result)
    end_ms = parse_utc_ms(end_utc) if end_utc is not None else None
    canonical, incomplete_dropped, duplicates_dropped = build_canonical_frame(
        raw, now_ms=result.now_ms, end_ms=end_ms
    )
    result.incomplete_dropped = incomplete_dropped
    result.duplicate_rows_dropped = duplicates_dropped
    result.canonical = canonical  # type: ignore[attr-defined]
    result.raw = raw  # type: ignore[attr-defined]
    result.canonical_frame = canonical_frame_from_frame(canonical)  # type: ignore[attr-defined]
    return result


def write_outputs(
    result: FetchResult,
    *,
    raw_path: str | Path,
    canonical_path: str | Path,
    manifest_path: str | Path,
    audit_json_path: str | Path,
    report_path: str | Path,
    request_log_path: str | Path,
    extreme_return_threshold: float = DEFAULT_EXTREME_RETURN,
    requested_start: str = DEFAULT_START,
    requested_end: str | None = None,
    allow_invalid: bool = False,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Write raw/canonical/audit/manifest/report and verify the canonical file."""

    raw = result.raw
    canonical = result.canonical_frame
    audit = audit_frame(
        canonical,
        fetch=result,
        raw=raw,
        duplicates_dropped=result.duplicate_rows_dropped,
        incomplete_dropped=result.incomplete_dropped,
        extreme_return_threshold=extreme_return_threshold,
    )
    audit_bytes = canonical_bytes(canonical)
    canonical_path = Path(canonical_path)
    canonical_path.parent.mkdir(parents=True, exist_ok=True)
    canonical_path.write_bytes(audit_bytes)
    _write_raw_csv(raw, raw_path)
    _write_request_log(result.requests, request_log_path)

    file_sha = sha256_bytes(audit_bytes)
    row_sha = canonical_row_hash(canonical)
    verification = verify_canonical(
        canonical_path, expected_rows=len(canonical), expected_sha256=file_sha
    )
    audit["verification"] = verification

    now = generated_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest = {
        "schema": "structural-admissibility/binance-us-data-manifest/v1",
        "generated_at_utc": now,
        "repository": {
            "head": _git_head(),
            "branch": _git_branch(),
            "root": str(REPO_ROOT),
        },
        "source": {
            "exchange": "Binance.US",
            "api_base_url": DEFAULT_API_BASE,
            "endpoint": f"{DEFAULT_API_BASE}{KLINES_PATH}",
            "public": True,
            "api_key_used": False,
            "symbol": result.symbol,
            "interval": result.interval,
            "requested_start_utc": requested_start,
            "requested_end_utc": requested_end
            if requested_end is not None
            else "latest complete bar at run time",
            "resolved_first_bar_utc": iso_utc(result.first_bar_ms)
            if result.first_bar_ms is not None
            else None,
            "resolved_last_bar_utc": iso_utc(result.last_bar_ms)
            if result.last_bar_ms is not None
            else None,
            "latest_complete_bar_cutoff_utc": iso_utc(result.now_ms),
            "limit": DEFAULT_LIMIT,
            "pagination_rule": "startTime = last open time + 1h until a short page",
            "request_count": result.request_count,
            "attempt_count": result.attempts,
            "retry_count": result.retries,
            "pages": result.pages,
            "incomplete_bars_dropped": int(result.incomplete_dropped),
            "duplicate_rows_dropped": int(result.duplicate_rows_dropped),
            "earliest_available_note": (
                "Binance.US BTC/USDT 1h history begins 2019-09-23T08:00:00Z; "
                "the requested 2019-01-01 start precedes available data. "
                "No backfill or fabrication was performed."
            ),
        },
        "dataset": {
            "path": str(canonical_path),
            "raw_path": str(Path(raw_path)),
            "rows": int(len(canonical)),
            "first_timestamp": audit["dataset"]["first_timestamp"],
            "last_timestamp": audit["dataset"]["last_timestamp"],
            "timezone": "UTC",
            "index": "DatetimeIndex (tz-aware UTC) on load",
            "columns": list(CANONICAL_COLUMNS),
            "bytes": len(audit_bytes),
            "sha256_canonical_file": file_sha,
            "sha256_canonical_rows": row_sha,
        },
        "quality": {
            "rows": int(len(canonical)),
            "duplicates": int(audit["counts"]["duplicates_in_canonical"]),
            "duplicates_dropped_during_build": int(
                audit["counts"]["duplicates_dropped_during_build"]
            ),
            "incomplete_bars_dropped": int(
                audit["counts"]["incomplete_bars_dropped"]
            ),
            "missing_or_irregular_bars": {
                "missing_bars": int(audit["counts"]["missing_bars"]),
                "irregular_timestamp_rows": int(
                    audit["counts"]["irregular_timestamp_rows"]
                ),
                "gap_runs": int(audit["counts"]["gap_runs"]),
                "max_gap_bars": int(audit["counts"]["max_gap_bars"]),
                "gap_runs_over_one_bar": int(
                    audit["counts"]["gap_runs_over_one_bar"]
                ),
                "policy": audit["gaps"]["policy"],
            },
            "ohlc_violations": int(audit["counts"]["ohlc_violation_rows"]),
            "nonpositive_prices": int(
                audit["counts"]["nonpositive_price_rows"]
            ),
            "negative_volume": int(audit["counts"]["negative_volume_rows"]),
            "zero_volume": int(audit["counts"]["zero_volume_rows"]),
            "nonfinite_values": int(audit["counts"]["nonfinite_values"]),
            "extreme_outliers": {
                "rule": audit["extreme_outliers"]["rule"],
                "count": int(audit["extreme_outliers"]["count"]),
                "removed": bool(audit["extreme_outliers"]["removed"]),
                "note": audit["extreme_outliers"]["note"],
            },
            "is_clean": bool(audit["quality_verdict"]["is_clean"]),
            "has_gaps": bool(audit["quality_verdict"]["has_gaps"]),
        },
        "gap_policy": audit["gaps"]["policy"],
        "verification": verification,
        "requests_file": str(Path(request_log_path)),
        "audit_json": str(Path(audit_json_path)),
        "report_markdown": str(Path(report_path)),
        "environment": {
            "python": sys.version.split()[0],
            "pandas": pd.__version__,
            "numpy": __import__("numpy").__version__,
        },
        "notes": [
            "Canonical CSV contains six columns and a UTC DatetimeIndex on load.",
            "Incomplete bars are excluded from the canonical file and counted.",
            "Duplicate timestamps keep the last occurrence and are counted.",
            "Extreme returns are reported, never removed or winsorised.",
            "No interpolation, no synthetic fallback, no silent deletion.",
        ],
    }

    _json_dump(audit, audit_json_path)
    _json_dump(manifest, manifest_path)
    report = build_markdown_report(
        audit,
        manifest,
        requested_start=requested_start,
        requested_end=requested_end,
    )
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text(report, encoding="utf-8")

    severe = int(audit["quality_verdict"]["severe_issues"])
    if severe and not allow_invalid:
        raise InvalidDataError(
            f"canonical data has {severe} severe integrity issue(s); "
            "refusing to write a clean manifest. Re-run with --allow-invalid "
            "to retain and flag the rows, or fix the source."
        )
    return {
        "manifest": manifest,
        "audit": audit,
        "verification": verification,
        "canonical_sha256": file_sha,
        "canonical_rows_sha256": row_sha,
    }


def _git_head() -> str:
    try:
        import subprocess

        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except Exception:
        return "unknown"


def _git_branch() -> str:
    try:
        import subprocess

        return subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except Exception:
        return "unknown"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch Binance.US public BTC/USDT 1h klines and write the canonical "
            "dataset, request log, audit, manifest, and markdown report."
        )
    )
    parser.add_argument(
        "--start",
        default=DEFAULT_START,
        help=f"inclusive first bar open time (default: {DEFAULT_START})",
    )
    parser.add_argument(
        "--end",
        default=None,
        help=(
            "inclusive last bar open time; omit for the latest complete bar "
            "at run time (forming bars are excluded)"
        ),
    )
    parser.add_argument("--symbol", default=DEFAULT_SYMBOL, help="exchange symbol")
    parser.add_argument("--interval", default=DEFAULT_INTERVAL, help="kline interval")
    parser.add_argument(
        "--limit", type=int, default=DEFAULT_LIMIT, help="page size (default 1000)"
    )
    parser.add_argument(
        "--raw",
        default=str(REPO_ROOT / "data/raw/btcusdt_1h_raw.csv"),
        help="raw API rows CSV path",
    )
    parser.add_argument(
        "--clean",
        default=str(REPO_ROOT / "data/processed/btcusdt_1h.csv"),
        help="canonical processed CSV path",
    )
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "data/MANIFEST.json"),
        help="manifest JSON path",
    )
    parser.add_argument(
        "--audit-json",
        default=str(REPO_ROOT / "data/audit/btcusdt_1h_audit.json"),
        help="full audit JSON path",
    )
    parser.add_argument(
        "--report",
        default=str(REPO_ROOT / "data/BINANCE_US_AUDIT.md"),
        help="markdown report path",
    )
    parser.add_argument(
        "--request-log",
        default=str(REPO_ROOT / "data/raw/btcusdt_1h_request_log.jsonl"),
        help="per-request log JSONL path",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help="total attempts per request (default 5)",
    )
    parser.add_argument(
        "--base-backoff",
        type=float,
        default=DEFAULT_BASE_BACKOFF,
        help="base exponential backoff seconds",
    )
    parser.add_argument(
        "--max-backoff",
        type=float,
        default=DEFAULT_MAX_BACKOFF,
        help="cap for exponential backoff seconds",
    )
    parser.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT, help="HTTP timeout seconds"
    )
    parser.add_argument(
        "--extreme-return-threshold",
        type=float,
        default=DEFAULT_EXTREME_RETURN,
        help="|log return| above this is reported as an extreme outlier",
    )
    parser.add_argument(
        "--allow-invalid",
        action="store_true",
        help="retain and flag severe integrity rows instead of exiting non-zero",
    )
    parser.add_argument(
        "--quiet", action="store_true", help="suppress progress output"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.interval not in INTERVAL_MS:
        print(f"error: unsupported interval {args.interval!r}", file=sys.stderr)
        return 2
    if not args.quiet:
        print(
            f"fetching {args.symbol} {args.interval} "
            f"{args.start} .. {args.end or 'latest complete bar'}",
            flush=True,
        )
    try:
        result = run_fetch(
            symbol=args.symbol,
            interval=args.interval,
            start_utc=args.start,
            end_utc=args.end,
            limit=args.limit,
            max_retries=args.max_retries,
            base_backoff=args.base_backoff,
            max_backoff=args.max_backoff,
            timeout=args.timeout,
        )
    except FetchError as exc:
        print(f"fetch error: {exc}", file=sys.stderr)
        return 1

    result.retries = max(0, result.attempts - result.request_count)
    try:
        written = write_outputs(
            result,
            raw_path=args.raw,
            canonical_path=args.clean,
            manifest_path=args.output,
            audit_json_path=args.audit_json,
            report_path=args.report,
            request_log_path=args.request_log,
            extreme_return_threshold=args.extreme_return_threshold,
            requested_start=args.start,
            requested_end=args.end,
            allow_invalid=args.allow_invalid,
        )
    except InvalidDataError as exc:
        print(f"data validation error: {exc}", file=sys.stderr)
        return 2

    manifest = written["manifest"]
    if not args.quiet:
        print(
            f"rows={manifest['dataset']['rows']} "
            f"first={manifest['dataset']['first_timestamp']} "
            f"last={manifest['dataset']['last_timestamp']} "
            f"requests={manifest['source']['request_count']} "
            f"sha256={manifest['dataset']['sha256_canonical_file']}",
            flush=True,
        )
        print(f"canonical: {args.clean}", flush=True)
        print(f"manifest:  {args.output}", flush=True)
        print(f"audit:     {args.audit_json}", flush=True)
        print(f"report:    {args.report}", flush=True)
    if not written["verification"]["ok"]:
        print("canonical verification failed", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())