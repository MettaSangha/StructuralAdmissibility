# StructuralAdmissibility — Experimental Validation of H1–H3

**Status:** IN PROGRESS — protocol pre-registered in `docs/EXPERIMENT_PROTOCOL.md`
(commit `b1508cb`); worker integration and results are pending. This file is a
living report and must not be treated as a result until every table is filled
from stored artifacts.

**Date:** 2026-12-26  
**Repository:** `C:/Users/metta/Desktop/StructuralAdmissibility`  
**Scope:** Predictive information only. No trading strategy, execution, live
trading, or financial transactions.

**Evidence legend:** FACT (verified command/artifact), INFERENCE (interpretation
supported by evidence), HYPOTHESIS (unvalidated proposition), UNKNOWN (not
established).

---

## 1. Bottom line

PENDING — after integration, state for each hypothesis whether the pre-registered
primary metric was supported, negative, or inconclusive, with the effect size,
95% block-bootstrap CI, BH-adjusted p-value, and the number of completed folds.

Do not summarize this section from theory or from in-sample fit.

---

## 2. Data and integrity

- Source: Binance.US public BTC/USDT 1h bars, requested 2019-01-01 through the
  latest complete bar as of 2026-12-26.
- Canonical dataset: `data/processed/btcusdt_1h.csv`.
- Audit: `data/BINANCE_US_AUDIT.md`; manifest: `data/MANIFEST.json`.

FACT — the canonical file has 63,568 rows from 2019-09-23T08:00:00Z through
2026-12-26T05:00:00Z (UTC), SHA-256
`a9c9a0cbe49cb592e535ecfae2629dce6bff077dabe783d79bfc56298f42a2cb`, with no
duplicates, missing values, non-positive prices, negative volume, non-finite
values, or OHLC violations. The exchange's available history starts
2019-09-23T08:00:00Z; the requested 2019-01-01 start is therefore partially
unmet, with no backfill or fabrication. The fetch used 64 paginated requests
(limit 1000), dropped 1 incomplete bar, and retained 54 missing hourly bars in
8 gap runs (maximum 10 bars); gaps are reported, not interpolated. There are 33
zero-volume bars and 6 absolute log-return outliers above 0.1 (reported, not
removed). Zero volume and gaps do not invalidate the canonical file, but they
are data-quality facts for the results.

---

## 3. Hypotheses and pre-registered acceptance

- **H1:** Local covariance geometry of causal OHLCV features adds incremental
  out-of-sample information for forward 24-hour realized volatility beyond ATR,
  realized volatility, and PCA baselines.
- **H2:** A validated rolling Lyapunov estimate of return/state dynamics adds
  incremental out-of-sample information for forward 24-hour realized volatility
  beyond ATR, realized volatility, and PCA/HMM baselines.
- **H3:** Persistence-diagram descriptors of causal return/volatility point clouds
  add incremental out-of-sample information for forward high-volatility states and,
  secondarily, volatility-regime transitions, beyond PCA/HMM/rolling baselines.

Acceptance: candidate improves the primary metric by at least the pre-registered
minimum (H1/H2 ΔR² ≥ 0.005; H3 ΔAUC ≥ 0.01), the 95% block-bootstrap CI excludes
zero, BH-adjusted p < 0.05 across the three primary tests, the result is stable
under at least one pre-registered sensitivity analysis, and leakage/control checks
behave as expected. Otherwise: negative or inconclusive.

Full definitions, folds, metrics, and controls: `docs/EXPERIMENT_PROTOCOL.md`.

---

## 4. Methods and artifacts

- Experiment runner: `experiments/runner.py`, with configs `configs/h1.json`,
  `h2.json`, `h3.json`.
- Measurements: `experiments/features.py`; statistics/baselines:
  `experiments/analysis.py`, `experiments/baselines.py`, `sa/statistics.py`.
- Each run writes `outputs/<run_id>/` with config, data/run manifests, predictions,
  metrics, controls, and log.

FACT — the runner CLI is
`python3 -m experiments.runner --config configs/h1.json --analysis-module experiments.analysis`;
`--dry-run`, `--validate-config`, `--self-test`, `--overwrite`, and
`--determinism-check` are implemented. The self-test passes 23/23 checks,
including two synthetic runs, same run id, artifact completeness, control/
deferred entries, prediction hash manifest, and error paths (missing config,
invalid config, missing data, missing analysis module, existing output). The
self-test documents a numerical determinism exception at ~1e-13 when BLAS
threading differs; it uses a 1e-9 tolerance and does not claim bitwise identity
in that case.

FACT — a short-split H1 smoke run on the full data (initial train through
2020-06-30, 13 successive 6-month test folds through 2026-12, 200
bootstrap/permutation reps) completed with no skipped folds. Per-fold H1
results were centered on zero: median ΔR² = -0.00014 (range -0.0273 to
+4.4336, with one unstable fold where both models had negative R²) and median
ΔAUC = 0.0000 (range -0.0074 to +0.0021). The pooled ΔR² was +0.3003, but that
pooled value is dominated by the one unstable fold and is not a robust effect.
This smoke run is not the final full-config result; the full H1/H2/H3 runs use
the shipped 2019-2021 initial train, 6-month blocks, 2,000 reps, and block
length 120 hours.

---

## 5. Results

### H1 — covariance geometry → forward 24h realized volatility

PENDING — baseline vs candidate OOS R²/MAE/RMSE/Spearman; ΔR²; block-bootstrap 95%
CI; permutation p; BH-adjusted p; sensitivity result; controls; fold count; event/
sample counts; power/MDE.

### H2 — rolling Lyapunov → forward 24h realized volatility

PENDING — same table, plus Lyapunov estimator settings, sufficiency/missing rates,
per-sample vs per-unit-time caveat, and sensitivity.

### H3 — topology descriptors → high-volatility / regime transition

PENDING — baseline vs candidate AUC/PR-AUC/log loss/Brier; ΔAUC; CI; permutation p;
BH-adjusted p; transition-label counts and power; H3 secondary results; controls;
sensitivity.

Include negative and inconclusive findings explicitly. Do not replace a null with
“no effect” if the test was underpowered; report the MDE.

---

## 6. Leakage, overfitting, and comparison validity

PENDING — results of future-perturbation, shuffled-candidate, wrong-window, and
train-only fitting controls; fold chronology/gap audit; scaler/PCA/HMM/threshold
fit checks; multiple-comparison accounting; any evidence of leakage or invalid
comparison. If a control fails, the corresponding result is invalid regardless of
its point estimate.

---

## 7. Independent audit

PENDING — the independent auditor's findings, disagreements, and resolution.
Distinguish auditor-verified FACTS from parent inferences. Include any
methodological, leakage, overfitting, invalid-comparison, or unsupported-conclusion
issues and whether they change the H1–H3 verdicts.

---

## 8. Interpretation

PENDING — a compact FACT/INFERENCE/HYPOTHESIS/UNKNOWN summary:

- Which measurements, if any, have incremental OOS information.
- Which are negative/inconclusive and why (power, instability, leakage, data).
- What remains UNKNOWN and what experiment/artifact would resolve it.
- Whether the results support, refute, or fail to test the original research
  questions. Do not claim predictive superiority without OOS evidence.

---

## 9. Reproducibility

PENDING — exact commands, environment/versions, data fingerprint, git HEAD,
config hashes, seeds, run IDs, artifact paths, and repeat-run determinism check.
State any warnings (including persim essential-class behavior) and whether they
affect results.

---

## 10. Prioritized research roadmap

PENDING — updated from results:

1. If supported: independent replication across assets/timeframes, ablation of
   individual measurements, calibration/decision use only with labels, and
   pre-registered extensions.
2. If negative/inconclusive: diagnose power/estimator/feature sensitivity; do not
   add complexity; test alternative measurements or conclude no evidence.
3. Cross-domain intersections only after individual measurements are validated.
4. Engineering: data coverage, multi-asset/multi-timeframe, HMM/PCA variants,
   extended topology distances, landscapes/images, and a stable experiment runner.

---

## 11. Next execution sequence

1. Integrate worker outputs; run the full suite and the runner end-to-end.
2. Re-read every result from stored artifacts; reconcile aggregates.
3. Run the independent auditor; reconcile findings.
4. Update this report with verified numbers and Git state.
5. Commit coherent, verified code/docs/results; do not push or rewrite history.
6. State the final verdict and remaining decisions.