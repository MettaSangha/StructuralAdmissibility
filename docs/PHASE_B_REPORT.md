# StructuralAdmissibility — Phase B Final Report (Corrected Reruns and Audit)

**Status:** FINAL for the corrected H1 run; H2/H3 final runs were in progress at
the time of this draft and are filled from stored artifacts when complete.
This report replaces the pending sections of `docs/EXPERIMENTAL_VALIDATION.md`
for Phase B. The old run `72e97b13ca2b38bdca95`, `b01b39e87bed1d234cc7`, and
`1652667a411d0c28312a` remain preserved as immutable historical evidence.

**Date:** 2026-12-26  
**Repository:** `C:/Users/metta/Desktop/StructuralAdmissibility` (local only)  
**Scope:** Predictive information only. No live trading, order execution, financial
transactions, remote pushes, publishing, credentials, or destructive cleanup.

**Evidence legend:** FACT (verified command/artifact), INFERENCE (interpretation
supported by evidence), HYPOTHESIS (unvalidated proposition), UNKNOWN (not
established). The hypothesis is not assumed true; the experiments are designed
to reject it.

---

## 1. Audit findings

### A1. Historical metric/methodology defects (pre-correction runs)

FACT — the stored pre-correction runs exposed the following issues:

1. **Primary estimate used the per-fold median, not the pooled estimate.** In
   `outputs/72e97b13ca2b38bdca95/metrics.json`, the H1 regression primary test
   reported `estimate = +0.00030139025378167483` while
   `estimate_pooled = +0.43108463909145345`; the bootstrap CI and permutation
   statistic were computed for the pooled value. H2 showed the same pattern
   (`estimate = -0.00014385233074976078`, `estimate_pooled = -0.052642739398837346`).
2. **The classification aggregate was degenerate.** H1/H2 reported
   `dauc` primary estimates of exactly `0.0` while per-model AUCs differed
   (H1 candidate `0.983199` vs baseline `0.984534`; H2 candidate `0.983950`
   vs baseline `0.984534`). The zero was the per-fold median, not evidence of
   identical models.
3. **Primary-test p-values used a flat permutation dictionary.** After the
   per-key bootstrap/permutation refactor, `compute_metrics` looked up
   `perm.get("p_value")` although the new structure is keyed by metric; the
   lookup returned `None`, so primary tests were silently skipped. This was
   caught by a synthetic 8,000-row run and fixed by
   `perm.get(primary_key, {}).get("p_value")`.
4. **The acceptance effect gate used the pooled estimate.** The old
   `effect_size` check compared the unstable-fold-dominated pooled delta with
   the practical threshold, while `per_fold_stability` separately used the
   median. A single fold could make the practical-effect gate appear met.
5. **Sensitivity was `not_run` in all three pre-correction runs**, despite the
   protocol requiring a sensitivity analysis. The optional future-perturbation
   control was deferred; the runner could not supply a feature-level control.
6. **CI/p disagreements existed.** H2's old CI `[−0.133129, −0.000238]` excluded
   zero while its permutation p was `0.811594`; H3's old CI
   `[−0.002955, −0.000412]` excluded zero while p was `0.512244`. Some of this
   came from mixing pooled CIs with per-fold-median p-values and from
   fold-unaware resampling; the corrected code computes each key's bootstrap
   and permutation with the same pooled estimate and fold-aware blocks.
7. **Fold 3 is unstable in H1/H2** (baseline/candidate R² ≈ −9.88/−5.45 for H1;
   −9.88/−10.42 for H2), producing large deltas and wide intervals. This is a
   data/model-conditioning fact, not evidence of a positive effect.
8. **MDE was not estimable** because the bootstrap had too few valid replicates
   for a stable minimum detectable effect; the wide CIs and one unstable fold
   mean the runs are underpowered/ill-conditioned for small effects.

INFERENCE — these defects were material to interpretation: the old H1/H2
primary point estimates were per-fold medians (≈0), while the pooled estimates
were large and unstable-fold-dominated; the old classification zeros were
aggregation artifacts. The corrected runs separate the pooled significance
estimate from the robust per-fold median and gate the practical-effect claim on
the latter.

### A2. Corrections implemented and verified

FACT — the working tree now contains:

- `sa/statistics.py`: explicit fold-size computation and a floor on the block
  length so a fold shorter than the requested 120 h block does not raise
  `ValueError: block_length must be positive`.
- `experiments/runner.py`: fold-aligned per-key bootstrap/permutation; pooled
  `estimate` with `estimate_per_fold_median`/`estimate_per_fold_mean` diagnostics;
  keyed primary-test p extraction; robust per-fold median practical-effect gate
  plus a fold-consistency gate (>= 80% positive folds, <= 20% unstable); configured
  sensitivity analyses; `not_run` acceptance notes; self-test checks for primary
  tests and pooled estimates.
- `experiments/analysis.py`: `future_perturbation_control(df, config, seed)`,
  which perturbs only OHLCV/volume strictly after an 80%-history cutoff and
  recomputes enabled causal families at the last 50 pre-cutoff sample times,
  requiring NaN-pattern equality and max absolute difference <= 1e-12.
- `experiments/fixtures/self_test_analysis.py`: exports the new control so the
  self-test exercises it.
- `configs/h1.json`, `h2.json`, `h3.json`: `future_perturbation: required` and
  explicit sensitivity specs (H1 512-window and alpha 0.1; H2 1000-window and
  alpha 10; H3 1000-window and C 0.1).
- `tests/test_statistics.py`, `tests/test_runner_corrections.py`: regression
  tests for fold-short-block bootstrap/permutation, sensitivity application,
  pooled-estimate reporting, robust effect gating, and a real-data
  future-perturbation control.
- `scripts/generate_visuals.py`: deterministic figures/summary from stored
  metrics/predictions; no refitting.
- `.gitignore`: `outputs_rerun/` so corrected-run working files are not
  mistaken for tracked changes.

VERIFIED — `python3 -m pytest -q` → **75 passed, 8 warnings** in 8.79 s
(persim non-finite death-time warnings); `--self-test` → **25/25 checks passed**,
including “metrics has primary tests (n=2)”, “primary estimate is pooled”,
controls shuffled/wrong-window/future-perturbation, and error paths.
`future_perturbation_control` on real data passed with max abs diff `0.0`,
50 samples, cutoff `2025-07-14T02:00:00+00:00`, for H1 (12 columns), H2
(12 columns), and H3 (22 columns). The new H1 run reports controls status
`pass`, 3 checks, 0 failures, 0 deferred.

### A3. Remaining limitations / unknowns

UNKNOWN — (a) whether the pooled vs robust-median gap is driven by fold 3 alone
or by other unstable folds in H2/H3 (H2 is complete; H3 final run pending);
(b) the exact source of the remaining CI/p disagreements for the secondary
classification targets, and whether a different block/permutation scheme
changes them; (c) MDE remains not estimable under the current 120 h
block/10-fold design; (d) the future-perturbation control is feature-level
only; it does not prove the full prediction pipeline is leak-free, although
the runner's shuffled and wrong-window controls plus the analysis boundary
support the causal-feature claim; (e) sensitivity is a sign/practical check,
not a formal replication with its own confidence interval; (f) whether a
larger/cleaner sample or different unstable-fold handling would change H1/H2.

INFERENCE — the corrected H1 run is a clean negative/inconclusive result for a
robust incremental effect: the pooled ΔR² is large but its CI includes zero and
the per-fold median is far below the practical threshold; the mean is driven by
one unstable fold. The classification secondary is a small negative increment
whose CI excludes zero but whose permutation/BH p-values do not; it is not
significant after multiplicity. The old classification zero is reconciled by
using the pooled estimate, but the secondary target still does not support a
positive claim.

---

## 2. Implementation status

FACT — local commits (no remote push, no publish):

- `9eba5f5` — fold-aware block inference and future-perturbation control.
- `d10d599` — pooled estimates, robust fold-median gate, sensitivity runs,
  regression tests.
- `2843ea5` — automated evidence figures.
- `90296f3` — H1 corrected-run figures and summary.
- `9b01538` — ignore `outputs_rerun/`.

The working tree is clean for tracked files; `outputs/` and `outputs_rerun/` are
ignored local evidence directories. No commits were rewritten, no remote push
was performed, and no existing final run was overwritten. Historical runs
remain in `outputs/`; corrected runs are in `outputs_rerun/`.

IMPLEMENTED — runner fixes, statistics fold floor, future-perturbation control,
sensitivity configs, visualization script, tests.

TESTED — 75 pytest tests; 25/25 self-test checks; real-data future-perturbation
control for H1/H2/H3; independent recomputation of H1 per-fold deltas from
`predictions.csv` (median/mean match the metrics exactly; pooled estimates are
row-weighted and differ from the unweighted fold mean by construction).

VERIFIED — corrected H1 run `febb51ce33b289486c21` completed with 21,708
prediction rows (10,854 per target), 10 folds, 0 skipped folds, 2,000
bootstrap/permutation replicates, controls pass 3/3, sensitivity 2/2 passed,
acceptance fail (see §3). Corrected H2 run `26f20dda00ab727b2a20` completed
with the same row/fold/replicate counts, controls pass 3/3, sensitivity 2/2
passed (one sign reversal), acceptance fail; its metrics are in §3.2. The H3
corrected run is executing and will be verified from its stored artifacts.

COMMITTED — code, configs, tests, figure script, and H1 figures/summary are
committed locally. H2/H3 figures and this final report will be committed after
their runs complete.

PUBLISHED — nothing. No remote push, publish, or external distribution was
performed.

---

## 3. Consolidated results

### 3.1 Corrected H1 run `febb51ce33b289486c21`

Run metadata: HEAD `d10d599`, clean tree, data SHA-256
`a9c9a0cbe49cb592e535ecfae2629dce6bff077dabe783d79bfc56298f42a2cb`,
10 folds, 21,708 prediction rows, 2,000 reps, 120 h block, 24 h gap,
initial train 2019-01-01→2021-12-31, 6-month refit/test blocks.

| Target / metric | Pooled estimate | 95% bootstrap CI | Permutation p | BH adj. p | Per-fold median | Per-fold mean | Positive / unstable | Sensitivity (pooled) | Acceptance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `rv24_log` / ΔR² (primary) | **+0.431085** | **[−0.000302, +0.972489]** | 0.753623 | 0.753623 | +0.000301 | +0.443355 | 6/10 positive, 1 unstable | 0.324322 (median +0.000039); 0.301665 (median −0.000025) | **fail / not supported** |
| `high_vol` / ΔAUC (secondary) | −0.001335 | [−0.002608, −0.000318] | 0.465767 | 0.753623 | 0.000000 | −0.000987 | 3/10 positive, 0 unstable | not applicable to primary check | secondary only |

FACT — secondary classification metrics for the same H1 run (`all_incremental`,
with bootstrap/permutation entries):

| Metric | Pooled estimate | 95% bootstrap CI | Permutation p | Status |
|---|---:|---:|---:|---|
| ΔAUC (`dauc`) | −0.001335 | [−0.002608, −0.000318] | 0.465767 | null; CI excludes zero, p/BH do not |
| ΔLog loss (`dlog_loss`) | +0.002560 | [−0.000734, +0.006273] | 0.716642 | null |
| ΔPR-AUC (`dpr_auc`) | −0.008006 | [−0.017121, −0.000146] | 0.00049975 | exploratory negative; CI excludes zero, minimal p; not a pre-registered primary test and no BH family adjustment is reported for it |

The `dpr_auc` p is the minimum attainable with 2,000 permutations; it is
nominally small but the metric is exploratory/secondary, its direction is
negative (candidate worse), and the pre-registered primary family is the
regression ΔR². It must not be reported as confirmatory evidence of predictive
value. The `dauc` CI/p disagreement is a secondary-target limitation, not a
primary claim.

Acceptance checks (primary regression): BH p < 0.05 **false** (0.7536); CI
excludes zero **false** ([−0.000302, +0.972489]); effect-size gate **false**
(robust per-fold median +0.000301 < 0.005; pooled +0.431085 is reported but
not used for the practical-effect gate); fold consistency **false**
(6/10 positive < 0.8; 1 unstable > 0.2 fraction); sensitivity **true**
(both sensitivity estimates preserve the positive pooled sign); controls
**true** (status `pass`, 3 checks, 0 failures, 0 deferred). Overall **fail**.

FACT — the pooled ΔR² +0.431085 is dominated by fold 3 (ΔR² +4.433577; baseline
R² −9.8801, candidate −5.4465). The other nine folds are within ±0.002. The
per-fold median +0.000301 and the mean +0.443355 are both reported; the mean
is the unweighted fold mean, while the pooled estimate is row-weighted. The
classification secondary is a small negative increment: per-fold median 0,
mean −0.000987, 3/10 positive; its bootstrap CI excludes zero but its
permutation p (0.4658) and BH p (0.7536) do not, so it is not significant after
multiplicity. This is a CI/p disagreement for a secondary target, not a primary
claim.

FACT — sensitivity analyses both completed with 10 folds:
`h1_window_512` pooled +0.324322 (per-fold median +0.000039; 5 positive/5
negative) and `h1_alpha_0.1` pooled +0.301665 (per-fold median −0.000025;
4 positive/6 negative). Both preserve the positive pooled sign, so the
sensitivity gate is true; their robust medians are near zero, so sensitivity
does not establish a robust practical effect.

FACT — controls: shuffled candidate observed +0.431085, shuffled incremental
−1.267896, `retains_advantage = false`; wrong-window observed +0.431085,
wrong-window incremental +0.382653, `degraded = true`; future perturbation
passed with max abs diff 0.0 over 50 samples and 12 feature columns, cutoff
`2025-07-14T02:00:00+00:00`. The shuffled control confirms the candidate's
apparent advantage is not preserved under permutation; the wrong-window control
shows degradation; the future-perturbation control shows no feature-level
look-ahead at the checked pre-cutoff samples.

INFERENCE — H1 geometry does **not** provide robust out-of-sample incremental
information for forward 24h realized volatility beyond the baselines. The large
pooled estimate is an unstable-fold artifact; the robust median is essentially
zero and below the pre-registered practical threshold; the CI includes zero;
the permutation/BH p-values are far from 0.05; and the sensitivity medians are
near zero. This is a negative/inconclusive result for the pre-registered
hypothesis, not proof that no effect exists in a different sample or
specification. The secondary classification result is a small negative,
non-significant increment; it should not be interpreted as predictive harm.

### 3.2 Corrected H2 run `26f20dda00ab727b2a20`

Run metadata: HEAD `9b01538`, clean tree, same data SHA-256, 10 folds,
21,708 prediction rows, 2,000 reps, 120 h block, 24 h gap, initial train
2019-01-01→2021-12-31, 6-month blocks.

| Target / metric | Pooled estimate | 95% bootstrap CI | Permutation p | BH adj. p | Per-fold median | Per-fold mean | Positive / unstable | Sensitivity (pooled) | Acceptance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `rv24_log` / ΔR² (primary) | **−0.052643** | **[−0.115746, −0.000149]** | 0.638181 | 0.757621 | −0.000144 | −0.054199 | 2/10 positive, 1 unstable | +0.019592 (median −0.000076); −0.075401 (median −0.000172) | **fail / not supported** |
| `high_vol` / ΔAUC (secondary) | −0.000583 | [−0.001881, +0.000430] | 0.757621 | 0.757621 | 0.000000 | −0.000795 | 2/10 positive, 0 unstable | not applicable to primary check | secondary only |

FACT — secondary H2 classification metrics:

| Metric | Pooled estimate | 95% bootstrap CI | Permutation p | Status |
|---|---:|---:|---:|---|
| ΔAUC (`dauc`) | −0.000583 | [−0.001881, +0.000430] | 0.757621 | null; CI includes zero |
| ΔLog loss (`dlog_loss`) | +0.001211 | [−0.001936, +0.004759] | 0.718141 | null |
| ΔPR-AUC (`dpr_auc`) | −0.004054 | [−0.014366, +0.003506] | 0.00049975 | exploratory negative; minimal p, CI includes zero; not a pre-registered primary test |

The `dpr_auc` is negative (candidate worse) with the minimal 2,000-permutation
p, but its CI includes zero and it is exploratory/secondary; it is not
confirmatory evidence of predictive value. The `dauc` is null. The H2
sensitivity window (+0.019592) reverses the sign of the negative primary
estimate, while alpha 10 (−0.075401) preserves it; the sensitivity gate is
true only because at least one sensitivity estimate preserves the sign
(protocol wording), so H2 stability is weak. The wrong-window control is
`not_applicable` (the candidate has no positive practical advantage), the
shuffled control passes (shuffled −1.714486, `retains_advantage = false`), and
the future-perturbation control passes (max abs diff 0.0, 50 samples, 12
columns); controls status `pass`, 3 checks, 0 failures, 0 deferred.

Acceptance checks: BH p **false** (0.7576); CI excludes zero **true**
([−0.115746, −0.000149]) but the permutation p is 0.6382 and BH 0.7576, so
the CI/p disagreement remains; effect-size gate **false** (robust median
−0.000144 < 0.005; pooled −0.052643 is not used for the practical-effect
gate); fold consistency **false** (2/10 positive < 0.8; 1 unstable);
sensitivity **true** (at least one sign-preserving sensitivity); controls
**true**. Overall **fail**.

INFERENCE — H2 Lyapunov does not provide robust incremental information for
forward 24h realized volatility. The pooled CI excludes zero only by a narrow
lower bound, but the permutation/BH p-values are far from 0.05, the robust
per-fold median is essentially zero, 2/10 folds are positive, and one
sensitivity reverses sign. The result is negative/inconclusive, not evidence
of a harmful or useful Lyapunov effect. The secondary classification metrics
are null except an exploratory negative PR-AUC with a minimal p and a
CI that includes zero; that is not a positive finding.

### 3.3 Corrected H3 run

PLACEHOLDER — fill from `outputs_rerun/<h3_run_id>/metrics.json` after the H3
run completes. Include the primary high-vol ΔAUC (pooled, CI, p, BH, per-fold
median/mean, positive/zero/negative counts, unstable folds), the secondary
`rv24_log`/AUC inapplicability, sensitivity entries, controls, acceptance, and
the secondary `dlog_loss`/`dpr_auc` metrics if present. Do not copy the old
H3 run `1652667a411d0c28312a` into the current table without labeling it
historical.

### 3.4 Historical pre-correction runs (preserved, not current conclusions)

FACT — old runs at HEAD `0b3a068` (clean tree) used the same data and 10 folds,
2,000 reps, but predate the pooled/primary/sensitivity fixes:

| Run | H1/H2 primary regression | Classification ΔAUC | Controls | Sensitivity | Acceptance |
|---|---|---|---|---|---|
| `72e97b13ca2b38bdca95` (H1) | per-fold median +0.000301; pooled +0.431085; CI [−0.000185, +1.076290]; p/BH 0.639680 | 0.0 exactly (p 0.589205); per-model AUCs differed | pass_with_deferred (2 checks, 1 deferred optional) | not_run | fail |
| `b01b39e87bed1d234cc7` (H2) | per-fold median −0.000144; pooled −0.052643; CI [−0.133129, −0.000238]; p/BH 0.811594 | 0.0 exactly (p 0.740630); per-model AUCs differed | pass_with_deferred | not_run | fail |
| `1652667a411d0c28312a` (H3) | primary high-vol ΔAUC per-fold median −0.001427; pooled −0.001488; CI [−0.002955, −0.000412]; p/BH 0.512244 | 1/10 positive, 3 zero, 6 negative | pass_with_deferred (4 checks, 1 deferred) | not_run | fail |

INFERENCE — the old table is retained for audit traceability. The old H1/H2
regression pooled estimates match the corrected H1 pooled estimate
(+0.431085) but the old primary tests used the per-fold median; the old
classification zeros are aggregation artifacts; the old H2/H3 CI/p
disagreements were partly due to mixed estimate/p bases and fold-unaware
resampling. The corrected runs are the current evidence; the old runs remain
negative historical records.

---

## 4. Visual deliverables

FACT — `scripts/generate_visuals.py` reads only `metrics.json`/`predictions.csv`
and writes, without refitting:

- per-fold delta strip/box plots with unstable/undefined fold markers,
  median line, fold count, positive/unstable counts, and zero/practical
  reference lines;
- a primary forest plot of pooled estimates with 95% block-bootstrap CIs and
  permutation/BH annotations;
- a sensitivity plot of pooled estimates vs per-fold medians;
- `summary.csv` with estimate, CI, p, BH, fold counts, per-fold median/mean,
  and acceptance status; and `manifest.json` listing inputs/outputs.

H1 corrected artifacts are committed under `docs/figures/`:
`fold_deltas_..._high_vol_dauc.png`,
`fold_deltas_..._rv24_log_dr2.png`,
`primary_forest_....png`, `sensitivity_....png`, `summary.csv`, and
`manifest.json`. H2 corrected figures (`26f20dda00ab727b2a20`) are also
committed. H3 figures will be generated from its completed run and added; the
combined `summary.csv` will include all three corrected runs.

INFERENCE — the figures are visual summaries of stored metrics, not new
statistical evidence. The per-fold plot makes the unstable fold and the
near-zero robust median visible; the forest plot distinguishes the pooled
estimate from the CI/p. Attractive graphs are not treated as proof.

---

## 5. Independent verification

FACT — verification performed:

1. **Test suite:** `python3 -m pytest -q` → 75 passed, 8 warnings (persim
   non-finite death-time warnings; non-fatal).
2. **Self-test:** `python3 -m experiments.runner --self-test` → 25/25 checks
   passed, including primary tests present, pooled estimate equality,
   controls (shuffled/wrong-window/future-perturbation), determinism, artifact
   completeness, and error exits 2/3/4.
3. **Future-perturbation control:** real data, H1/H2/H3 all `passed`,
   max abs diff 0.0, 50 pre-cutoff samples; H1 12 columns, H2 12, H3 22.
4. **Independent recomputation from H1 `predictions.csv`:** per-fold ΔR² and
   ΔAUC recomputed with sklearn match the metrics' per-fold median/mean
   exactly; the pooled estimates are row-weighted and differ from the unweighted
   fold mean (H1 ΔR² 0.431085 vs mean 0.443355; ΔAUC −0.001335 vs mean
   −0.000987), as expected for pooled OOS estimation.
5. **Run manifests/data:** corrected H1 manifest records HEAD `d10d599`, clean
   tree, data SHA-256, seeds, versions, code hashes; controls JSON records
   3 checks/0 failures/0 deferred; metrics record 21,708 predictions/10 folds/0
   skipped.
6. **Determinism:** synthetic self-test runs produce identical run IDs, config/
   data manifests, and metrics; prediction hashes stable within the documented
   ~1e-13 BLAS/threading numerical exception and 1e-9 tolerance. Real-run
   repeats are not bitwise guaranteed unless thread counts are fixed.

INDEPENDENT AUDIT — an independent read-only audit was requested. Its findings
are recorded below when the audit returns; until then, the verification above
is the parent's evidence and any subagent result is a self-report to be
re-checked against artifacts. (If the audit is unavailable, state that
explicitly rather than implying independent review.)

FACT — no audit finding has yet changed the H1 verdict: the corrected H1
regression is a robust negative/inconclusive result for a practical incremental
effect. Any audit disagreement about the pooled vs median interpretation should
be resolved by the recorded definitions, not by changing the data.

---

## 6. Next milestone

1. Complete and verify the corrected H2/H3 runs from stored artifacts; generate
   their figures and append them to the consolidated table.
2. Reconcile any remaining CI/p disagreements and report them as limitations;
   do not convert a CI exclusion into significance when the permutation/BH
   p-values are large.
3. Update `docs/PHASE_B_REPORT.md` with final H2/H3 numbers, commit the report
   and figures locally, and record the final Git HEAD/run IDs.
4. Decide the next experiment from the negative/inconclusive result: increase
   power/reduce unstable-fold conditioning, test alternative pre-registered
   measurements, or conclude no robust evidence. Do not assume the original
   hypothesis is true and do not add complexity without a falsifiable test.
5. Continue local-only; no remote push, publish, live trading, or credential
   handling.

---

## Appendix — reproduction

```bash
python3 -m pytest -q
python3 -m experiments.runner --self-test
python3 -m experiments.runner --config configs/h1.json \
  --analysis-module experiments.analysis --output-root outputs_rerun
python3 -m experiments.runner --config configs/h2.json \
  --analysis-module experiments.analysis --output-root outputs_rerun
python3 -m experiments.runner --config configs/h3.json \
  --analysis-module experiments.analysis --output-root outputs_rerun
python3 scripts/generate_visuals.py \
  --runs outputs_rerun/<h1_id> outputs_rerun/<h2_id> outputs_rerun/<h3_id> \
  --output-dir docs/figures
```

The corrected H1 run is `febb51ce33b289486c21`; H2/H3 run IDs are filled from
their completed manifests. Historical runs remain in `outputs/`. The
`outputs/` and `outputs_rerun/` directories are ignored by git but retained
locally as evidence.