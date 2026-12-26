# Binance.US BTC/USDT 1h Data Audit

Generated: `2026-12-26T06:30:55+00:00`  
Repository: `3ae3cd195c46fb4b4d4cbe108125fb402de36603` (`main`)  
Scope: public market data for research. No trading, execution, or financial transactions.

## 1. Requested range and what was available

- Requested start: `2019-01-01T00:00:00Z`
- Requested end: `latest complete bar at run time`
- First bar received: `2019-09-23T08:00:00+00:00`
- Last bar received: `2026-12-26T05:00:00+00:00`
- Rows in canonical dataset: **63568**

> **Availability note:** Binance.US BTC/USDT 1h data begins `2019-09-23T08:00:00Z`. The protocol's `2019-01-01` start precedes available history, so the earliest available date is used and the difference is documented here rather than backfilled or fabricated.

## 2. Fetch provenance

| Item | Value |
|---|---:|
| Endpoint | `https://api.binance.us/api/v3/klines` |
| Public / API key | yes / no |
| Limit per request | 1000 |
| Pagination rule | startTime = last open time + 1h until a short page |
| Pages | 64 |
| Requests | 64 |
| Attempts (incl. retries) | 64 |
| Retries | 0 |
| Incomplete (forming) bars dropped | 1 |
| Duplicate rows dropped | 0 |

Raw bars, including the forming bar and any duplicates, remain in `data/raw/btcusdt_1h_raw.csv`; the request log is `data/raw/btcusdt_1h_request_log.jsonl`.

## 3. Data quality

| Check | Count |
|---|---:|
| Rows | 63568 |
| Duplicate timestamps (canonical) | 0 |
| Duplicates dropped during build | 0 |
| Incomplete bars dropped | 1 |
| Non-finite values | 0 |
| Non-positive price rows | 0 |
| OHLC violation rows | 0 |
| Negative volume rows | 0 |
| Zero-volume rows | 33 |
| Irregular (off-grid) timestamps | 0 |
| Missing bars | 54 |
| Gap runs | 8 |
| Longest gap (bars) | 10 |
| Gap runs > 1 bar | 8 |

Verdict: **clean (gaps reported, none filled)**. Missing bars: **54**; longest gap: **10** bar(s).

### Gap policy

No interpolation, no synthetic fallback, no deletion of valid bars. Missing hourly bars are reported and flagged; any gap longer than one bar is explicitly flagged. The canonical dataset contains only bars the exchange returned as complete.

*Gap runs:*

- Missing bars: **54** across **[{'start': '2019-09-23T09:00:00+00:00', 'end': '2019-09-23T12:00:00+00:00', 'n_missing_bars': 4, 'duration_hours': 4.0}, {'start': '2020-04-28T03:00:00+00:00', 'end': '2020-04-28T11:00:00+00:00', 'n_missing_bars': 9, 'duration_hours': 9.0}, {'start': '2020-07-09T02:00:00+00:00', 'end': '2020-07-09T11:00:00+00:00', 'n_missing_bars': 10, 'duration_hours': 10.0}, {'start': '2020-08-07T17:00:00+00:00', 'end': '2020-08-07T21:00:00+00:00', 'n_missing_bars': 5, 'duration_hours': 5.0}, {'start': '2021-01-11T06:00:00+00:00', 'end': '2021-01-11T08:00:00+00:00', 'n_missing_bars': 3, 'duration_hours': 3.0}, {'start': '2021-06-22T02:00:00+00:00', 'end': '2021-06-22T08:00:00+00:00', 'n_missing_bars': 7, 'duration_hours': 7.0}, {'start': '2023-02-06T05:00:00+00:00', 'end': '2023-02-06T11:00:00+00:00', 'n_missing_bars': 7, 'duration_hours': 7.0}, {'start': '2026-08-31T04:00:00+00:00', 'end': '2026-08-31T12:00:00+00:00', 'n_missing_bars': 9, 'duration_hours': 9.0}]** gap run(s); longest gap **10** bar(s).
- Gap runs longer than one bar: **8**.

| # | Gap start (UTC) | Gap end (UTC) | Missing bars |
|---:|---|---|---:|
| 1 | 2019-09-23T09:00:00+00:00 | 2019-09-23T12:00:00+00:00 | 4 |
| 2 | 2020-04-28T03:00:00+00:00 | 2020-04-28T11:00:00+00:00 | 9 |
| 3 | 2020-07-09T02:00:00+00:00 | 2020-07-09T11:00:00+00:00 | 10 |
| 4 | 2020-08-07T17:00:00+00:00 | 2020-08-07T21:00:00+00:00 | 5 |
| 5 | 2021-01-11T06:00:00+00:00 | 2021-01-11T08:00:00+00:00 | 3 |
| 6 | 2021-06-22T02:00:00+00:00 | 2021-06-22T08:00:00+00:00 | 7 |
| 7 | 2023-02-06T05:00:00+00:00 | 2023-02-06T11:00:00+00:00 | 7 |
| 8 | 2026-08-31T04:00:00+00:00 | 2026-08-31T12:00:00+00:00 | 9 |

### OHLC violations

0 row(s) violate `high >= max(open, close)` and `low <= min(open, close)` (examples below; none removed).

None.

### Non-positive prices, volume, and irregular timestamps

- Non-positive price rows: **0** (examples: 0 shown).
- Negative volume rows: **0**; zero-volume rows: **33**.
- Irregular timestamps: **0**.

### Extreme return outliers (reported, not removed)

Rule: `|log(close_t / close_t-1)| > 0.1`. Found **6** bar(s); `removed: false`. Return quantiles: p0.1=-0.041781, p1=-0.0190067, p50=5.06086e-05, p99=0.0184933, p99.9=0.0385649, max_abs=0.192508.

| Timestamp | log return | Close |
|---|---:|---:|
| 2020-03-12T10:00:00+00:00 | -0.192508 | 6067.7 |
| 2020-03-12T23:00:00+00:00 | -0.184165 | 4824.58 |
| 2020-03-13T02:00:00+00:00 | 0.163367 | 4889.12 |
| 2020-03-15T21:00:00+00:00 | 0.129159 | 5891.36 |
| 2021-01-29T08:00:00+00:00 | 0.119091 | 36265.84 |
| 2020-03-13T01:00:00+00:00 | -0.115406 | 4152.23 |

## 4. Verification

| Check | Result |
|---|---|
| Row count matches audit | True |
| SHA-256 matches manifest | True |
| UTC DatetimeIndex | True |
| Sorted | True |
| Unique | True |
| No missing / non-finite / non-positive values | True |
| Re-serialises to identical bytes (fingerprint stable) | True |

Canonical SHA-256 (file): `a9c9a0cbe49cb592e535ecfae2629dce6bff077dabe783d79bfc56298f42a2cb`  
Canonical row hash (content): `c22bff43f22601cd66fd72ff37dc0d1cc2e79cbaa93a830ce5039bdc49dacd68`  
Canonical bytes: 4,448,956

## 5. Interpretation

- **FACT:** the canonical CSV contains the row count, first/last timestamps, gap counts, and integrity counts tabulated above, and reloads with a UTC DatetimeIndex whose SHA-256 matches the manifest.
- **INFERENCE:** the exchange's public history for this symbol starts on 2019-09-23T08:00:00Z; the requested 2019-01-01 start is therefore not servable from Binance.US.
- **HYPOTHESIS:** if later H1–H3 work uses this panel, any pre-2019-09-23 analysis is out of scope and the training start must move to the first available bar.
- **UNKNOWN:** whether Binance.US history is complete relative to other venues; gaps may reflect exchange outages that this audit cannot distinguish from data that never existed.

No market-predictive result is claimed by this data workstream.
