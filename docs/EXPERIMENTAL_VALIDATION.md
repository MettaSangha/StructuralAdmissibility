# StructuralAdmissibility — Experimental Validation of H1–H3

**Status:** SUPERSEDED for Phase B by `docs/PHASE_B_REPORT.md` (final corrected-run
report). This file remains the historical pre-correction validation record;
its PENDING sections are not current conclusions. Phase B reruns and audit
findings are in `docs/PHASE_B_REPORT.md`.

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

FACT — final runner run `72e97b13ca2b38bdca95` (HEAD `0b3a068`, clean tree) used
10 configured folds, 10,854 OOS rows, no skipped folds, and all six configured
models. Primary regression metric ΔR² (candidate `h1_geometry` minus
`no_candidate`):

- per-fold median **+0.000301**, mean **+0.443355**, 6/10 folds positive,
  1 unstable fold (fold 3: baseline R² −9.8801, candidate −5.4465, ΔR² +4.4336);
  the other nine folds are within ±0.002.
- block-bootstrap 95% CI **[−0.000185, +1.076290]**, SE 0.286509, 2,000 valid
  replicates; the interval is dominated by the unstable fold and is very wide.
- permutation p = 0.639680; BH-adjusted p = 0.639680 (alpha 0.05).
- controls: `pass_with_deferred` (2 checks, 0 failures, 1 deferred optional
  future-perturbation control); the wrong-window check is not applicable
  because the candidate has no positive practical advantage.
- acceptance: **fail / not supported**; `sensitivity_stable` is `not_run`
  because the analysis module did not report sensitivity results.
- power/MDE: not estimable (“too few valid bootstrap replicates”); the wide CI
  and one unstable fold mean the run is underpowered/ill-conditioned for a
  small effect, not a clean null.
- classification secondary: ΔAUC = 0.0 exactly (permutation p = 0.589205), while
  per-model AUCs differ (candidate 0.983199 vs no-candidate 0.984534). The
  zero incremental classification value is a metric-reconciliation issue for
  the statistics workstream, not evidence of identical models.

INFERENCE — the H1 regression result is inconclusive/negative for a robust
incremental effect: the median per-fold ΔR² is essentially zero, the mean is
driven by one unstable fold, and the bootstrap CI includes both zero and large
positive values. The data do not establish H1 geometry as a robust incremental
predictor. The classification secondary is degenerate in the aggregate and
should not be interpreted until reconciled.

### H2 — rolling Lyapunov → forward 24h realized volatility

FACT — final runner run `b01b39e87bed1d234cc7` (HEAD `0b3a068`, clean tree) used 10 folds, 10,854 OOS rows, no skipped folds, all six models. Primary
ΔR²:

- per-fold median **−0.000144**, mean **−0.054199**, 2/10 folds positive,
  1 unstable fold (fold 3: baseline R² −9.8801, candidate −10.4188, ΔR²
  −0.5387); the other nine folds are within ±0.0025.
- block-bootstrap 95% CI **[−0.133129, −0.000238]**, SE 0.035461, 2,000 valid
  replicates; the interval excludes zero only by a narrow lower bound and is
  wide.
- permutation p = 0.811594; BH-adjusted p = 0.811594 (alpha 0.05).
- controls: `pass_with_deferred` (2 checks, 0 failures, 1 deferred optional
  future-perturbation control); wrong-window not applicable (no positive
  practical advantage).
- acceptance: **fail / not supported**; `sensitivity_stable` is `not_run`.
- power/MDE: not estimable (too few valid bootstrap replicates).
- classification secondary: ΔAUC = 0.0 exactly (p = 0.740630), with per-model
  AUCs differing (candidate 0.983950 vs no-candidate 0.984534); same
  metric-reconciliation issue as H1.

INFERENCE — H2 shows no robust incremental Lyapunov effect; the median is
slightly negative, the mean is negative, and the bootstrap CI is wide with one
unstable fold. The run is underpowered/ill-conditioned for a small effect. The
classification aggregate is degenerate and unreconciled.

### H3 — topology descriptors → high-volatility / regime transition

FACT — final H3 run `1652667a411d0c28312a` (HEAD `0b3a068`, clean tree)
completed with 10 folds, 32,562 prediction rows, no skipped folds, all models,
and controls `pass_with_deferred` (4 checks, 0 failures, 1 deferred optional
control). The valid primary is the high-volume classification AUC
(`h3_persistence|high_vol`, `dauc`): per-fold median **−0.001427**, mean
**−0.001494**, 1/10 positive, 3 zero, 6 negative; block-bootstrap 95% CI
**[−0.002955, −0.000412]**; block-permutation p = BH-adjusted p = **0.512244**.
The point estimate is below the 0.01 practical-effect threshold. The inapplicable
regression `rv24_log`/AUC test is excluded from `primary_tests` and acceptance.
Sensitivity is `not_run`; MDE is not estimable. The runner log previously
showed the inapplicable regression AUC test and a missing CI; those were fixed
(null pooled estimate, valid-primary selection, metric-specific CI lookup).

INFERENCE — H3 shows a small negative AUC increment that is not significant by
the block-permutation test (p = 0.512) and is below the practical-effect
threshold; the bootstrap CI excludes zero on the negative side. The CI/p
disagreement and the `not_run` sensitivity/MDE limitations mean H3 is
inconclusive/negative for a robust incremental effect, not evidence of
predictive harm. The earlier background H3 exit 70 was the null pooled-estimate
crash; it is fixed and the run above completes normally.

Include negative and inconclusive findings explicitly. Do not replace a null with
“no effect” if the test was underpowered; report the MDE.

---

## 6. Leakage, overfitting, and comparison validity

FACT — H1 and H2 both report `pass_with_deferred`: the shuffled-candidate
control passes (the candidate's practical advantage does not survive permutation)
and the wrong-window control is not applicable because the candidate has no
positive practical advantage (ΔR² median ≈ 0); the optional future-perturbation
control is deferred to the leakage/control workstream. There are 0 control
failures in both runs. Fold chronology/gap metadata shows 10 completed folds and
an observed 24-hour gap for each; no skipped folds or missing models. Train-only
fitting is implemented in the analysis boundary (PCA/HMM/imputation/thresholds
fit on training folds; candidate features are causal). No future-perturbation
result is available because the optional control was deferred.

The H1/H2 classification aggregates have a reconciliation issue: ΔAUC is exactly
0.0 while per-model AUCs differ (H1 candidate 0.983199 vs no-candidate 0.984534;
H2 candidate 0.983950 vs no-candidate 0.984534). The regression incremental
metrics are the primary reported quantities. This must be resolved before any
classification claim. H3 controls were not run because no H3 predictions were
accepted.

INFERENCE — no control failure invalidates the H1/H2 regression aggregates, but
the deferred optional control and the unreconciled classification metric mean
the H1/H2 evidence is not fully audited. The unstable fold (fold 3) and wide
bootstrap intervals are material limitations.

---

## 7. Independent audit

PENDING — the independent auditor's findings, disagreements, and resolution.
Distinguish auditor-verified FACTS from parent inferences. Include any
methodological, leakage, overfitting, invalid-comparison, or unsupported-conclusion
issues and whether they change the H1–H3 verdicts.

---

## 8. Interpretation

FACT — H1 and H2 regression incremental effects are not robust: per-fold
medians are +0.000301 (H1) and −0.000144 (H2); means (+0.443355, −0.054199)
are driven by one unstable fold (fold 3); bootstrap 95% CIs are wide
(H1 [−0.000185, +1.076290], H2 [−0.133129, −0.000238]); permutation/BH p-values
are 0.639680/0.811594. Controls pass with a deferred optional future-
perturbation control. Sensitivity is `not_run`; MDE is not estimable; the
classification ΔAUC aggregate is exactly 0.0 despite differing per-model AUCs.
H3 final run `1652667a411d0c28312a` (HEAD `0b3a068`, clean) reports a valid
high-volume AUC primary: median ΔAUC **−0.001427**, mean **−0.001494**,
1/10 positive, bootstrap 95% CI **[−0.002955, −0.000412]**, permutation/BH
p = **0.512244**, below the 0.01 practical-effect threshold; controls
`pass_with_deferred` (4 checks, 0 failures, 1 deferred), sensitivity `not_run`,
MDE not estimable; acceptance fail. The inapplicable regression AUC test is
excluded. The runner log/acceptance previously showed the inapplicable test
and a missing CI; those were fixed (null pooled estimate, valid-primary
selection, metric-specific CI lookup, selected-primary logging).

INFERENCE — the data do not support a robust incremental effect for H1 geometry
or H2 Lyapunov on forward 24h realized volatility. The H1/H2 runs are
underpowered/ill-conditioned for small effects (wide CIs, one unstable fold,
MDE not estimable), so “no robust evidence” is the correct reading, not proof
of no effect. The classification aggregates cannot support a claim until the
ΔAUC reconciliation is resolved. H3 shows a small negative AUC increment that
is not significant by permutation (p = 0.512) and is below the practical
threshold; the bootstrap CI excludes zero on the negative side, creating a
CI/p disagreement. H3 is therefore inconclusive/negative for a robust incremental
effect, not evidence of predictive harm.

HYPOTHESIS — the original hypothesis that these measurements add incremental
out-of-sample information is not supported by the current regression evidence;
it remains untested/refuted only to the extent of these runs and their
limitations. The H1/H2 classification and H3 hypotheses remain unresolved.

UNKNOWN — (a) whether a larger/cleaner sample or a different unstable-fold
handling would change H1/H2; (b) the source of the classification ΔAUC = 0
aggregate vs differing per-model AUCs; (c) why sensitivity is not reported;
(d) the source of the H3 CI/p disagreement and whether a different block/permutation
scheme changes the small negative AUC estimate; (e) the deferred
future-perturbation control. Resolve by fixing the classification aggregation,
adding sensitivity, reconciling CI/p, and completing the optional control.

---

## 9. Reproducibility

FACT — H1 final run `72e97b13ca2b38bdca95` at HEAD `0b3a068` (clean tree),
10 folds, 10,854 OOS rows, 2,000 bootstrap/permutation replicates, data SHA-256
`a9c9a0cbe49cb592e535ecfae2629dce6bff077dabe783d79bfc56298f42a2cb`. H2 final
run `b01b39e87bed1d234cc7` at HEAD `0b3a068` (clean tree), same data/folds/reps.
H3 final run `1652667a411d0c28312a` at HEAD `0b3a068` (clean tree), 10 folds,
32,562 prediction rows, 44 features, 3 targets. Commands:

```bash
python3 -m experiments.runner --config configs/h1.json \
  --analysis-module experiments.analysis --overwrite
python3 -m experiments.runner --config configs/h2.json \
  --analysis-module experiments.analysis --overwrite
python3 -m experiments.runner --self-test
python3 -m pytest -q
```

`--self-test` passes 23/23 (two synthetic runs, same run id, artifact
completeness, control/deferred entries, prediction hash manifest, numerical
determinism within 1e-9, and error paths: missing config exit 2, invalid config
exit 2, missing data exit 4, missing analysis exit 3, existing output exit 2).
The repository pytest suite passes **67/67** (8 warnings from persim's handling
of infinite death times). Determinism: repeated synthetic runs produce identical
config/data manifests and metrics; prediction hashes are stable with a maximum
numeric difference ~1.94e-13 (BLAS/threading), documented as a numerical
exception within the 1e-9 tolerance. Real-run repeats are not bitwise guaranteed
unless thread counts are fixed.

Warnings/notes: HMM convergence messages (delta ~1e-7 to 1e-8) and all-NaN
median warnings occur in H2 feature/fit paths but did not change the reported
primary aggregates; persim ignores infinite-death-time points in Wasserstein
distances (used only by topology tests/helpers, not the H1/H2 regression
primary). The H1/H2 classification aggregate ΔAUC = 0.0 is a reconciliation
issue, not a determinism warning. H3 completed after fixing three runner
defects found by a background run: a null pooled estimate crashed metrics
(exit 70), an inapplicable regression AUC test could become the primary, and
acceptance/log CI lookup assumed a flat bootstrap mapping. The final H3 run
uses the high-volume AUC primary and reports a small negative, non-significant
increment. The stale background H2 SIGTERM and the old `--overwrite` smoke
failure were superseded by the clean final runs; current `--overwrite` was
verified by the H1/H2/H3 reruns. The H2 per-combo/per-window feature caches
make clean reruns practical; the final H2 run `b01b39e87bed1d234cc7` uses them.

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