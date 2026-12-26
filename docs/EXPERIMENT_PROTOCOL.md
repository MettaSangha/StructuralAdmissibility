# StructuralAdmissibility — H1–H3 Experimental Protocol

**Status:** pre-registered protocol for the empirical validation phase.
**Date:** 2026-12-26
**Repository:** `C:/Users/metta/Desktop/StructuralAdmissibility`
**Scope:** predictive information only. No trading strategy, execution, live trading,
or financial transactions are evaluated or authorized.

This protocol is deliberately specific. If a definition, split, metric, or acceptance
threshold is changed after seeing results, the change must be recorded as a
post-hoc deviation and the original result must remain reported.

---

## 1. Data

- Source: Binance.US public market data, BTC/USDT, 1-hour bars.
- Endpoint: `https://api.binance.us/api/v3/klines` (public; no API key).
- Requested range: `2019-01-01T00:00:00Z` through the latest complete bar as of
  the run date. If Binance.US has no data before a later date, use the earliest
  available date and document it; do not fabricate or backfill.
- Timezone: UTC. Timestamp = bar open time in milliseconds, converted to tz-aware
  UTC.
- Pagination: `limit=1000`, advance `startTime` to the last candle open time + 1h
  (or the last close + 1h, consistently) until fewer than 1000 rows are returned.
- Handle HTTP 429/5xx with bounded retries and exponential backoff; record requests.
- No interpolation, no synthetic fallback, no silent deletion. Gaps are reported.
  If a gap exceeds one bar, flag it; do not fill it unless the analysis explicitly
  documents a gap rule.

Canonical dataset: `data/processed/btcusdt_1h.csv` with columns
`timestamp,open,high,low,close,volume` and a UTC DatetimeIndex. Raw API pages are
retained under `data/raw/` for provenance.

Required audit fields: row count, first/last timestamp, duplicate timestamps,
missing/irregular bars, OHLC violations, non-positive prices, negative volume,
zero-volume bars, extreme-return outliers (reported, not automatically removed),
and a SHA-256 fingerprint of the canonical dataset.

---

## 2. Targets and labels

Let `r_t = log(C_t / C_{t-1})`.

**Primary target (H1, H2, H3):**

- Forward 24-hour realized variance:
  `RV24_t = sum_{i=1..24} r_{t+i}^2`.
- Regression target: `y_t = log(RV24_t + eps)`, with `eps` fixed in the config
  (e.g. `1e-12`).
- Classification target: high-volatility flag `h_t = 1` if `RV24_t` is at or above
  the 80th percentile of `RV24` in the training fold only; otherwise `0`. The
  threshold is computed on the training fold's **evaluation-stride**
  (non-overlapping 24-hour) `RV24` values, not on overlapping hourly values, and
  is frozen for the test fold.

**H3 secondary labels:**

- Volatility-regime transition: `1` if the sign of `(RV24_t - q50_train)` differs
  from the sign of `(RV24_{t+24} - q50_train)`, where `q50_train` is the training
  median of `RV24`; otherwise `0`.
- Drawdown (exploratory only): `1` if the forward 5-day return is below `-5%`.
  Report event counts and power; do not make a definitive claim if events are too
  few.

All targets use data strictly after time `t`. Features use data through `t` only.

---

## 3. Measurements

All measurements are computed causally at time `t` using data through `t`. Evaluation
uses non-overlapping 24-hour blocks: sample times are `t = t0, t0+24, t0+48, ...`
within each split. This avoids overlapping 24-hour targets inflating effective sample
size.

### 3.1 H1 — local covariance geometry

- Input: the 12 causal features from `sa.features.build_features` (returns,
  realized volatility, volatility change/acceleration, range/body/shadows,
  log-volume/volume change/z, range volatility).
- Window: rolling covariance of the feature matrix over `W ∈ {256, 512, 1024}`
  hourly observations, ending at `t` (inclusive).
- Candidate features:
  - participation ratio `(sum λ)^2 / sum λ^2`;
  - effective rank `2 log(sum λ) / log(sum λ^2)`;
  - log condition number `log(λ_max / λ_min)`;
  - optional log total variance (scale diagnostic, not a curvature claim).
- These are covariance-geometry descriptors. They are **not** Fisher–Rao curvature.
- Standardize each candidate feature using training-fold mean/std only. Missing/
  degenerate values use a training-fold median plus a missing-indicator column,
  documented in the config.

### 3.2 H2 — rolling Lyapunov estimate

- Input: univariate hourly log returns, delay-embedded with dimension `m ∈ {2,3}`
  and delay 1 (configurable).
- Estimator: Rosenstein-style maximal Lyapunov estimate with median statistic,
  saturation drop `0.90`, fit region determined by the estimator, and a
  `sufficient` flag. Optionally Benettin/QR for known maps is a unit-test check,
  not a market-data estimator.
- Window: `W ∈ {1000, 2000}` hourly observations ending at `t`; sample stride 24.
- Candidate features: Lyapunov exponent, `sufficient` flag, and (if available)
  fit/saturation diagnostics. If the estimate is not sufficient or non-finite,
  use the training median plus a missing/invalid indicator; do not silently
  replace a failed estimate with zero.
- Report whether the value is per-sample or per-unit-time; the sampling interval is
  1h. Do not compare it directly to a continuous-time exponent without conversion.

### 3.3 H3 — topological descriptors

- Input: a point cloud per evaluation time. Use a 3-D delay embedding of
  `[r_t, log RV24_t, log volume_z_t]` (or a config-specified feature vector) over
  `W ∈ {500, 1000}` hourly observations ending at `t`; stride 24.
- Compute Vietoris–Rips persistent homology with `maxdim=1`; extract five
  descriptors per dimension (log1p interval count, persistence entropy,
  log1p total persistence/diameter, max lifetime/diameter, mean lifetime/diameter).
- Candidate features: H0 and H1 descriptors. Document that these are persistence
  descriptors, not topological entropy. Distances that ignore essential classes are
  not used as targets.
- Standardize using training-fold statistics; missing/invalid diagrams use a
  training median plus an invalid indicator.

### 3.4 Baselines

The same target and split are used for every model.

- **ATR:** ATR(14)/close, plus optionally lagged ATR changes, as a volatility
  baseline.
- **Realized volatility:** log RV24_t and lags (e.g. 1, 2, 3 periods) as a
  conventional volatility baseline.
- **PCA:** fit PCA on training feature data; use reconstruction error of the
  current window and/or the top-k principal-component scores as a baseline feature
  or model. Document the PCA variant.
- **HMM:** fit a 2-state Gaussian HMM on training data using standardized
  `[r_t, log RV24_t]` (configurable covariance type/iterations, fixed
  `random_state`). Use a **causal filtered probability** of the high-volatility
  state at time `t`, using data through `t` only (recursive filtering or
  expanding-prefix scoring). Full-sequence Viterbi/smoothing is not allowed for
  the test feature because it can use future test observations. If hmmlearn is
  unavailable or the fit fails, use a documented two-state volatility heuristic
  baseline and report the substitution.
- **No-candidate model:** baseline features only.

Candidate models add the H1/H2/H3 features to the baseline set. The incremental
comparison is always candidate vs. the same baseline, not candidate vs. a weaker
model.

---

## 4. Splits and walk-forward

- Initial training: 2019-01-01 through 2021-12-31 (or the first available date plus
  the configured minimum).
- Walk-forward: expanding training window; refit every 6 months; test the next
  6 months; 24-hour gap/purge between the last training observation and the first
  test observation to prevent target overlap/leakage.
- Folds continue through the latest available data. The final fold is included.
- No shuffling, no random splits, no use of test data for fitting, scaling,
  threshold selection, PCA fit, HMM fit, or feature standardization.
- If a fold has insufficient rows or a degenerate target, report it and skip it
  rather than silently merging folds. Aggregate only completed, pre-registered
  folds.

---

## 5. Models and metrics

- Regression: ridge regression (standardized features, fixed regularization or
  inner-validated on training only). Report OOS R², MAE, RMSE, and Spearman
  correlation for `log RV24`.
- Classification: logistic/ridge classifier for `h_t`; report AUC, PR-AUC, log
  loss, Brier, and confusion counts at the default 0.5 threshold plus the
  training-optimal threshold (report both; the pre-registered primary is AUC).
- Incremental metrics: ΔR², ΔAUC, ΔPR-AUC, Δlog loss relative to the no-candidate
  baseline on identical folds/predictions. Report effect sizes and confidence
  intervals, not only p-values.
- H3 transition/drawdown: report AUC/PR-AUC and event counts; if events are too
  few for a stable estimate, mark inconclusive.

### Statistical inference

- Block bootstrap: moving/stationary block bootstrap over evaluation
  observations, with block length 5 or 20 daily samples (equivalently 120 or
  480 hours), 2,000 replications, fixed seed. Resample blocks of the OOS
  prediction/target pairs, recompute the incremental metric, and report a 95%
  percentile CI. Because evaluation uses non-overlapping 24-hour blocks, a
  24-hour block would be a single observation and is not an appropriate
  dependence block.
- Permutation test: permute target blocks (or use a matched null) 2,000 times with
  a fixed seed; use block lengths of 5 or 20 daily observations, preserving the
  evaluation grid; report a two-sided p-value. Use a null that preserves temporal
  dependence where possible.
- Multiple testing: Benjamini–Hochberg across the three pre-registered primary
  tests (H1 ΔR², H2 ΔR², H3 ΔAUC). Secondary/sensitivity analyses are exploratory
  and labeled as such; do not use them to manufacture significance.
- Power/MDE: report the minimum detectable effect at the achieved sample size and
  autocorrelation structure. An underpowered null is inconclusive, not evidence of
  zero edge.

### Acceptance criteria (pre-registered)

A hypothesis is **supported** only if all of the following hold:

1. The candidate improves the pre-registered primary OOS metric over the identical
   baseline by at least the minimum practical effect: H1/H2 ΔR² ≥ 0.005; H3 ΔAUC
   ≥ 0.01 (or a config-specified equivalent).
2. The 95% block-bootstrap CI for the incremental metric excludes zero.
3. The BH-adjusted p-value for the primary test is < 0.05.
4. The sign/magnitude is stable under at least one pre-registered sensitivity
   analysis (e.g. an alternate window or feature set), with no sign reversal.
5. The result is not explained by a leakage/control failure: shuffled-candidate,
   wrong-window, and future-perturbation controls behave as expected.

Otherwise the result is **negative** (no evidence) or **inconclusive** (underpowered,
unstable, or blocked). Negative and inconclusive results are deliverables.

---

## 6. Controls and leakage checks

- Perturb only future data; past features/predictions must not change.
- Shuffle candidate features within each training fold and confirm the candidate
  loses its advantage (or at least does not retain it out-of-sample).
- Replace candidate features with a wrong-window/permuted version and confirm
  degradation.
- Verify scalers/PCA/HMM/thresholds are fit on training data only.
- Verify folds are chronological, non-overlapping in test, and have the required
  gap.
- Verify no target/future value enters a feature; unit tests must assert this.
- Record data fingerprint, git HEAD, config hash, package versions, seeds, and
  artifact paths in every run manifest.

---

## 7. Artifacts and reproducibility

Each run writes to `outputs/<run_id>/`:

- `config.json` (exact config, including any post-hoc deviations);
- `data_manifest.json` (source, range, row count, SHA-256, fetch params);
- `run_manifest.json` (git HEAD/branch, package versions, seeds, timestamps,
  code paths, environment notes);
- `predictions.parquet` or `.csv` (timestamp, fold, target, baseline/candidate
  predictions, flags);
- `metrics.json` (OOS metrics, incremental metrics, bootstrap CIs, permutation
  p-values, BH-adjusted values, event counts, power/MDE);
- `controls.json` (shuffled/wrong-window/future-perturbation results);
- `run.log` and any warnings.

Determinism: fixed seeds, fixed fold boundaries, deterministic estimators where
possible, and a repeat run with the same config must produce identical metrics and
prediction hashes (or a documented numerical exception).

Do not commit generated `outputs/` unless a specific deliverable requires it. Commit
code, configs, protocols, audits, and reports; preserve large raw/processed data
according to the repository policy.

---

## 8. Hypotheses (restated)

- **H1:** Local covariance geometry of causal OHLCV features adds incremental
  out-of-sample information for forward 24-hour realized volatility beyond ATR,
  realized volatility, and PCA baselines.
- **H2:** A validated rolling Lyapunov estimate of return/state dynamics adds
  incremental out-of-sample information for forward 24-hour realized volatility
  beyond ATR, realized volatility, and PCA/HMM baselines.
- **H3:** Persistence-diagram descriptors of causal return/volatility point clouds
  add incremental out-of-sample information for forward high-volatility states and,
  secondarily, volatility-regime transitions, beyond PCA/HMM/rolling baselines.

**UNKNOWN:** whether any of these is true. The protocol is designed to produce a
negative or inconclusive result if the measurements do not carry incremental
information.

---

## 9. Pre-registration and deviations

This protocol was fixed before H1–H3 results were inspected. The three primary
tests and acceptance thresholds are locked as written. Any change made after
results are seen must be recorded in `outputs/<run_id>/config.json` and in the
final report as a post-hoc deviation, with the original result retained.

No trading strategy, execution, live trading, or financial transactions are
evaluated. Therefore transaction costs are not applied to the primary predictive
metrics. If a strategy/execution metric is added later, turnover, slippage,
fees, and drawdown assumptions become mandatory and must be reported separately.