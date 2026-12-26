# Independent Auditor Checklist — StructuralAdmissibility H1–H3

Use this checklist when reviewing the integrated experiment results. Do not modify
experiment code or results to make a verdict pass. Report findings with exact
commands, file paths, artifact hashes, and FACT/INFERENCE/HYPOTHESIS/UNKNOWN
labels. If a claim cannot be reproduced, mark it UNKNOWN and identify the missing
record.

## 1. Pre-registration and scope

- [ ] `docs/EXPERIMENT_PROTOCOL.md` was committed before results were inspected
      (currently `b1508cb`); any later change is a documented post-hoc deviation.
- [ ] H1–H3 definitions, primary metrics, acceptance thresholds, folds, and
      sensitivity analyses are fixed and readable.
- [ ] No trading strategy, execution, live trading, or financial transactions
      were evaluated; if any strategy metric appears, transaction costs/slippage/
      turnover/drawdown are mandatory and reported separately.
- [ ] The original prototype and unrelated repositories were not replaced or
      modified.

## 2. Data provenance and integrity

- [ ] Source, endpoint, parameters, request count, fetch time, and row range are
      recorded; the canonical dataset has a SHA-256 fingerprint.
- [ ] Binance.US availability is stated; if 2019 data is absent, the actual
      earliest date is used and the shortfall is explicit.
- [ ] Timestamps are UTC, sorted, unique, and 1-hour aligned (gaps flagged, not
      silently filled).
- [ ] OHLC consistency, positive prices, non-negative volume, duplicates, and
      zero-volume bars are audited; outliers are reported, not silently removed.
- [ ] The canonical CSV row count matches the audit/manifest; the loader and
      fingerprint are reproducible.
- [ ] No synthetic/default data is substituted for real data in a real-data run.

## 3. Feature causality and leakage

- [ ] Every feature uses data through time `t`; targets use only `t+1..t+24`
      (or the configured forward window).
- [ ] Future perturbation leaves past features/predictions unchanged (test or
      direct evidence).
- [ ] Standardization, PCA fit, HMM fit, threshold selection, and any imputation
      use training-fold data only.
- [ ] Rolling windows end at `t` and do not include future bars; stride/horizon
      are consistent with non-overlapping 24-hour evaluation blocks.
- [ ] High-vol thresholds use training-fold evaluation-stride `RV24`, not
      overlapping hourly values.
- [ ] HMM baseline uses causal filtered probability, not full-sequence Viterbi/
      smoothing that can use future test observations.
- [ ] Lyapunov estimates use past returns only; per-sample vs per-unit-time is
      stated; failed/zero/insufficient estimates are flagged, not silently
      replaced by zero.
- [ ] Topology computations use the documented metric, window, `maxdim`, and
      point cloud; persistence entropy is not called topological entropy; finite-
      persistence-only distance limitations are respected.

## 4. Splits, models, and comparisons

- [ ] Initial train and walk-forward test blocks are chronological; test blocks
      do not overlap; the 24-hour purge/gap is present between train and test.
- [ ] Refit/retraining uses only data available before each test block; no test
      data enters fitting, scaling, PCA/HMM, thresholds, or hyperparameter choice.
- [ ] All compared models use identical folds, targets, and prediction rows.
- [ ] Baselines are strong and pre-specified: ATR, realized volatility, PCA, HMM;
      the no-candidate model is the same baseline without the candidate features.
- [ ] Candidate-vs-baseline is incremental on identical folds, not candidate vs.
      a weaker model.
- [ ] No hyperparameter tuning, feature selection, or threshold choice on the
      test/OOS data; any such choice is on training/validation only.
- [ ] Sensitivity analyses are pre-registered or labeled exploratory; they are
      not used to manufacture significance.

## 5. Metrics and inference

- [ ] Regression metrics: OOS R², MAE, RMSE, Spearman; classification: AUC,
      PR-AUC, log loss, Brier, confusion counts; report both 0.5 and training-
      optimal thresholds where relevant.
- [ ] Incremental metrics (ΔR², ΔAUC, etc.) are computed on identical predictions
      and defined explicitly.
- [ ] Block bootstrap respects temporal dependence (block length/seed/report); CI
      is a percentile or otherwise documented interval.
- [ ] Permutation null preserves or appropriately breaks temporal dependence; p-
      value definition and two-sided/one-sided choice are stated.
- [ ] BH correction is applied across the three pre-registered primary tests;
      secondary/sensitivity results are labeled exploratory.
- [ ] Effect sizes, sample counts, event counts, power/MDE, and negative/
      inconclusive results are reported. An underpowered null is not “zero edge.”
- [ ] Acceptance criteria are applied exactly: minimum effect, CI excludes zero,
      BH-adjusted p < 0.05, sensitivity stability, and controls pass.

## 6. Controls and overfitting

- [ ] Shuffled-candidate control removes the candidate advantage (or fails to
      retain it OOS).
- [ ] Wrong-window/permuted-candidate control degrades as expected.
- [ ] Future-perturbation control confirms no leakage.
- [ ] Fold count, skipped/degenerate folds, and any exclusions are reported; no
      cherry-picking folds.
- [ ] Repeat runs with the same config produce identical metrics/prediction hashes
      or a documented numerical exception.
- [ ] Artifacts are internally consistent: predictions, metrics, manifests, config,
      data fingerprint, and git HEAD reconcile.

## 7. Reporting and conclusions

- [ ] Every material number resolves to a command/artifact; missing records are
      UNKNOWN, not estimates.
- [ ] Negative and inconclusive findings are reported, not buried.
- [ ] FACT/INFERENCE/HYPOTHESIS/UNKNOWN labels are used consistently.
- [ ] No claim of predictive superiority without OOS evidence; no heuristic score
      is presented as a calibrated probability.
- [ ] The independent auditor's disagreements with the parent are reconciled, and
      any verdict-changing issue is stated explicitly.
- [ ] `docs/EXPERIMENTAL_VALIDATION.md` matches the stored artifacts and Git state.