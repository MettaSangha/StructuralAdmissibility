# StructuralAdmissibility — Phase B Final Report (Corrected Reruns and Audit)

**Status:** FINAL clean evidence: `outputs_rerun7/` — H1 `6ee6493814fde1e1bb23`,
H2 `1ab3775a5d4bc77fb156`, H3 `84bf0be905945516d04d` — which reproduces
rerun4 and the earlier corrected runs for all primary/sensitivity/control
results; the only additions are the bad-bar exclusion sensitivity and H3
`rv24_log` power row (§3.6). All run IDs are filled from stored artifacts below.
This report replaces the pending sections of `docs/EXPERIMENTAL_VALIDATION.md`
for Phase B. The old runs `72e97b13ca2b38bdca95`, `b01b39e87bed1d234cc7`, and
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
   and permutation with the same pooled estimate and fold-aware blocks. The
   corrections reduce the mixed-basis cause, but CI/p disagreements persist for
   the negative AUC estimates (H1 secondary `dauc`, H2 primary `dr2`, H3
   primary `dauc`); these are reported as limitations and do not become
   significant because the permutation/BH p-values are large.
7. **Fold 3 is unstable in H1/H2** (baseline/candidate R² ≈ −9.88/−5.45 for H1;
   −9.88/−10.42 for H2), producing large deltas and wide intervals. This is a
   data/model-conditioning fact, not evidence of a positive effect.
8. **Pre-fix MDE was null because of a lookup bug, not too few replicates.**
   The bootstrap block is keyed by metric (`inc["bootstrap"][metric]["se"]`),
   but `_compute_power` read a top-level `se`; every pre-fix run therefore
   reported null SE/MDE and the false "too few valid replicates" note. With
   the correct lookup, H1's MDEs are 0.7524548579 (dr2) and
   0.0016284871 (dauc). Fixed in `1d02bd7` with a regression test and a
   rerun in `outputs_rerun4/`; pre-fix metrics remain preserved/labeled. The
   wide CIs and one unstable fold still mean the runs are
   underpowered/ill-conditioned for small effects.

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
  sensitivity analyses with per-fold-median gating; `not_run` acceptance notes;
  self-test checks for primary tests and pooled estimates; config-driven primary
  metric selection with classification/regression validation; within-run BH scope;
  `data_perturbation` timestamp exclusion; and true-range outlier reporting in
  the data manifest.
- `experiments/analysis.py`: `future_perturbation_control(df, config, seed)`,
  which perturbs only OHLCV/volume strictly after an 80%-history cutoff and
  recomputes enabled causal families at the last 50 pre-cutoff sample times,
  requiring NaN-pattern equality and max absolute difference <= 1e-12.
- `experiments/fixtures/self_test_analysis.py`: exports the new control so the
  self-test exercises it.
- `configs/h1.json`, `h2.json`, `h3.json`: `future_perturbation: required`,
  `inference.bh_scope: "within_run"`, and explicit sensitivity specs (H1
  512-window, alpha 0.1, and exclusion of the 2023-06-21T01:00Z bar; H2
  1000-window, alpha 10, and the same exclusion; H3 1000-window, C 0.1, and the
  same exclusion).
- `tests/test_statistics.py`, `tests/test_runner_corrections.py`: regression
  tests for fold-short-block bootstrap/permutation, sensitivity application,
  per-fold-median sensitivity gating, config-driven primary metrics,
  timestamp exclusion, pooled-estimate reporting, robust effect gating, and a
  real-data future-perturbation control.
- `scripts/generate_visuals.py`: deterministic figures/summary from stored
  metrics/predictions; no refitting.
- `.gitignore`: `outputs_rerun/` so corrected-run working files are not
  mistaken for tracked changes.

VERIFIED — `python3 -m pytest -q` → **80 passed, 8 warnings** in 7.35 s
(persim non-finite death-time warnings); `--self-test` → **25/25 checks passed**,
including “metrics has primary tests (n=2)”, “primary estimate is pooled”,
controls shuffled/wrong-window/future-perturbation, and error paths.
`future_perturbation_control` on real data passed with max abs diff `0.0`,
50 samples, cutoff `2025-07-14T02:00:00+00:00`, for H1 (12 columns), H2
(12 columns), and H3 (22 columns). The new H1 run reports controls status
`pass`, 3 checks, 0 failures, 0 deferred.

RUN STATUS — `outputs_rerun5/` attempted the audit-fixed configs but H1/H2/H3
all exited 5 after sensitivity, with
`metrics.primary['H2'] is 'dr2', but the primary target is classification`
(the helper treated every primary-flagged target as the hypothesis primary).
Those partial dirs are preserved and are not results. The helper was fixed in
`e7e389f` to use type-appropriate dauc/dr2 for the non-selected target.
`outputs_rerun6/` then completed all three, but its H3 acceptance used the
regression ΔR² test because the primary test was still selected by target order
before the configured metric; H3's correct primary is classification ΔAUC.
That selection bug is fixed in `a6d7482`; `outputs_rerun7/` then completed
all three at `feefebb4` (H1 records `dirty=True` from report-only edits) and
its H3 primary is the configured classification ΔAUC. Rerun7 reproduces
rerun4's primary estimates, CIs, p/BH, per-fold medians/means, sensitivity,
controls, and acceptance exactly, so it is the clean final evidence.

### A3. Remaining limitations / unknowns

UNKNOWN — (a) whether the pooled vs robust-median gap is driven by fold 3 alone
   or by other unstable folds in H2/H3; the pre-fix corrected runs are complete
   (`febb51ce33b289486c21`, `26f20dda00ab727b2a20`, `ec391459b03b911bd930`),
   and `outputs_rerun5/` is the post-audit-fix rerun; (b) the exact source of the
   remaining CI/p disagreements for the secondary classification targets, and
   whether a different block/permutation scheme changes them; (c) pre-fix MDE
   was null due to the lookup bug; it is fixed in `1d02bd7` and the rerun4/5
   reruns populate it; (d) the future-perturbation control is feature-level
   only; it does not prove the full prediction pipeline is leak-free, although
   the runner's shuffled and wrong-window controls plus the analysis boundary
   support the causal-feature claim; (e) sensitivity is now gated on per-fold
   medians and includes a bad-bar exclusion spec, but it remains a sign/practical
   check, not a formal replication with its own confidence interval; (f) whether
   a larger/cleaner sample or different unstable-fold handling would change
   H1/H2; (g) the exact cause of the 2023-06-21T01:00Z high (bad exchange print
   vs data entry) is UNKNOWN; it is flagged, not removed, and the exclusion
   sensitivity tests its effect; (h) `outputs_rerun5/` failed all three runs
   with exit 5 after sensitivity because the primary-metric helper treated the
   classification target as the hypothesis primary; `outputs_rerun6/` completed
   but H3 used its regression ΔR² because the primary test was selected by
   target order. Both are fixed (`e7e389f`, `a6d7482`), and
   `outputs_rerun7/` completed all three and reproduces rerun4 exactly.
   (k) bootstrap 95% CIs exclude zero for H2 and H3 while permutation p-values
   are 0.638181 and 0.526237 (BH 0.757621/0.815592), and H1's CI includes zero;
   the CI/test disagreement is unresolved and does not alter the acceptance
   failures.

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
- `8122cee` — Phase B report and run summarizer.
- `a179830` — H2 figures and superseded-validation note.
- `d320b1f` — ignore `outputs_rerun2/`.
- `721b954` — ignore `outputs_rerun3/`.
- `0973b49` — final H1/H2 report update.
- `224cb34` — H3 results, figures, and final Phase B report.
- `1d02bd7` — fix power MDE lookup to read the metric-keyed bootstrap SE, plus
  regression test.
- `5bdb28c` — ignore `outputs_rerun4/`.
- `15096cc` — independent subagent audit findings and MDE-fix documentation.
- `8e3f9d1` — final rerun4 run IDs, MDE values, and report completion.
- `a4d36a4` — final rerun4 figures, verification counts, and report completion.
- `59df95e` — per-fold-median sensitivity gate, config-driven primary metric,
  data-perturbation exclusion, true-range manifest flag.
- `e7e389f` — primary-metric fallback for secondary targets.
- `a6d7482` — select the primary test by configured metric, not target order.
- `d320b1f`/`0973b49`/`721b954` precede the clean H3 run `ec391459b03b911bd930`.

The working tree is clean for tracked files; `outputs/`, `outputs_rerun/`,
`outputs_rerun2/`, `outputs_rerun3/`, and `outputs_rerun4/` are ignored local
evidence directories. No commits were rewritten, no remote push was performed,
and no existing final run was overwritten. Historical runs remain in `outputs/`;
corrected H1/H2 are in `outputs_rerun/`, corrected H3 in `outputs_rerun3/`,
and post-MDE-fix reruns are in `outputs_rerun4/`; the final rerun4 run IDs
are `08dc731f83a9e471b534` (H1), `808a60d5e5f1b20cf890` (H2), and
`d23b032c621ecc22c49a` (H3). Their results are substituted as the final
corrected evidence; pre-fix runs remain preserved.

IMPLEMENTED — runner fixes, statistics fold floor, future-perturbation control,
sensitivity configs, visualization script, tests.

TESTED — 80 pytest tests; 25/25 self-test checks; real-data future-perturbation
control for H1/H2/H3; independent recomputation of H1 per-fold deltas from
`predictions.csv` (median/mean match the metrics exactly; pooled estimates are
row-weighted and differ from the unweighted fold mean by construction); MDE
regression test for the metric-keyed bootstrap SE.

VERIFIED — post-MDE-fix rerun4 is the final evidence for the MDE fix, and
rerun7 is the clean final after the primary-selection fix (§3.6):
H1 `08dc731f83a9e471b534` (HEAD `1d02bd72`; dirty `True` because report edits
were present at run start, while code/config/data HEAD is `1d02bd7`) completed
with 21,708 prediction rows, 10 folds, 0 skipped folds, 2,000 reps, controls
pass 3/3, sensitivity 2/2, acceptance fail; MDE is 0.7524548579 (dr2) and
0.0016284871 (dauc). H2 `808a60d5e5f1b20cf890` (HEAD `5bdb28c4`, clean)
completed with the same row/fold/replicate counts, controls pass 3/3,
sensitivity 2/2 (one sign reversal), acceptance fail; MDE is 0.0912160800
(dr2) and 0.0016823245 (dauc). H3 `d23b032c621ecc22c49a` (HEAD `5bdb28c4`,
clean) completed with 32,562 prediction rows, 10 folds, 0 skipped folds,
controls pass 5/5, sensitivity 2/2, acceptance fail; MDE is
0.0017911146 (dauc). The pre-fix corrected runs `febb51ce33b289486c21`,
`26f20dda00ab727b2a20`, and `ec391459b03b911bd930` remain preserved; their
primary/sensitivity/control results match rerun4, while their MDE fields are
null from the lookup bug. Rerun7 (`6ee6493814fde1e1bb23`,
`1ab3775a5d4bc77fb156`, `84bf0be905945516d04d`) reproduces these primary/MDE
results and is the clean final; see §3.4 and §3.6.

COMMITTED — code, configs, tests, figure scripts, H1/H2/H3 figures/summary, and
this report are committed locally. The final clean evidence is in
`outputs_rerun7/` (`6ee6493814fde1e1bb23`, `1ab3775a5d4bc77fb156`,
`84bf0be905945516d04d`); the post-MDE-fix results are in
`outputs_rerun4/` (`08dc731f83a9e471b534`, `808a60d5e5f1b20cf890`,
`d23b032c621ecc22c49a`); pre-fix corrected runs remain in `outputs_rerun/`
and `outputs_rerun3/`. Historical runs remain in `outputs/`.
Partial/intermediate corrected directories from killed or superseded attempts
are retained but not cited as final results.

PUBLISHED — nothing. No remote push, publish, or external distribution was
performed.

---

## 3. Consolidated results

Sections 3.1–3.3 document the corrected runs before the MDE lookup fix
(`febb51ce33b289486c21`, `26f20dda00ab727b2a20`, `ec391459b03b911bd930`);
§3.4 is the final post-fix rerun4 evidence. The primary/sensitivity/control
results are identical across those runs; only the MDE fields differ.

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

### 3.3 Corrected H3 run `ec391459b03b911bd930`

Run metadata: HEAD `0973b49`, clean tree, same data SHA-256, 10 folds,
32,562 prediction rows, 2,000 reps, 120 h block, 24 h gap, 44 features,
targets `rv24_log`/`high_vol`/`regime_transition`, sensitivity 2/2 passed,
controls `pass` with 5 checks, 0 failures, 0 deferred.

| Target / metric | Pooled estimate | 95% bootstrap CI | Permutation p | BH adj. p | Per-fold median | Per-fold mean | Positive / zero / negative | Sensitivity (pooled) | Acceptance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `high_vol` / ΔAUC (primary) | **−0.001488** | **[−0.002858, −0.000368]** | 0.526237 | 0.526237 | −0.001427 | −0.001494 | 1 / 3 / 6, 0 unstable | −0.001054 (median −0.000402); −0.001462 (median −0.001457) | **fail / not supported** |

FACT — the high-vol per-fold deltas are 1 positive (fold 8: +0.001156), 3 zero
(folds 4, 6, 7 with perfect baseline/candidate AUC 1.0), and 6 negative; no
unstable folds. The sensitivity window (1000 h) is −0.001054 (median
−0.000402; 1 positive/6 negative/3 zero); the C 0.1 sensitivity is
−0.001462 (median −0.001457; 1/8/1). Both preserve the negative sign, so the
sensitivity gate is true.

FACT — secondary H3 metrics (`all_incremental`):

| Target | Metric | Pooled estimate | 95% bootstrap CI | Permutation p | Status |
|---|---|---:|---:|---:|---|
| `high_vol` | ΔAUC (`dauc`) | −0.001488 | [−0.002858, −0.000368] | 0.526237 | primary; CI excludes zero, p/BH do not |
| `high_vol` | ΔLog loss (`dlog_loss`) | +0.004033 | [+0.000467, +0.008079] | 1.000000 | positive (candidate worse), null p |
| `high_vol` | ΔPR-AUC (`dpr_auc`) | −0.009979 | [−0.018411, −0.002461] | 0.00049975 | exploratory negative; minimal p, CI excludes zero; not a pre-registered primary test |
| `regime_transition` | ΔAUC (`dauc`) | −0.012803 | [−0.033072, +0.008518] | 0.248876 | null; CI includes zero |
| `regime_transition` | ΔLog loss (`dlog_loss`) | +0.002878 | [−0.004598, +0.010004] | 0.869065 | null |
| `regime_transition` | ΔPR-AUC (`dpr_auc`) | −0.012850 | [−0.042004, +0.013161] | 0.221389 | null |
| `rv24_log` | ΔR² (`dr2`) | +0.138061 | [−0.000668, +0.294978] | 0.815592 | inapplicable regression AUC test; not a primary test |

The `dpr_auc` is negative with the minimal 2,000-permutation p and a CI that
excludes zero, but it is exploratory/secondary and its direction is negative
(candidate worse); it is not confirmatory evidence of predictive value. The
`dlog_loss` is positive (candidate worse) with p = 1.0. The regime-transition
AUC/log-loss/PR-AUC are all null. The `rv24_log` ΔR² is an inapplicable
regression metric for a persistence-classification candidate and is excluded
from the primary test; it is reported for completeness, not as evidence.

Acceptance checks: BH p **false** (0.5262); CI excludes zero **true**
([−0.002858, −0.000368]) but p/BH are 0.5262, so the CI/p disagreement
remains; effect-size gate **false** (robust median −0.001427 < 0.01; pooled
−0.001488 is not used for the practical-effect gate); fold consistency
**false** (1/10 positive < 0.8; 0 unstable); sensitivity **true** (both
sensitivity estimates preserve the negative sign); controls **true**
(5 checks, 0 failures, 0 deferred; shuffled controls pass, wrong-window
`not_applicable`, future perturbation max abs diff 0.0). Overall **fail**.

INFERENCE — H3 persistence descriptors do not provide a robust incremental
improvement for high-volatility classification. The point estimate is a small
negative AUC increment, the robust per-fold median is below the 0.01 practical
threshold, only 1/10 folds are positive (3 are exactly zero and 6 negative),
and the permutation/BH p-values are far from 0.05. The bootstrap CI excludes
zero on the negative side, creating a persistent CI/p disagreement; this is a
limitation of the bootstrap/permutation pair, not evidence of a significant
negative effect. The secondary PR-AUC is an exploratory negative with a minimal
p; the log-loss and regime-transition metrics are null. The result is
negative/inconclusive for a robust incremental effect, not evidence of
predictive harm.

### 3.4 Post-MDE-fix rerun4 (final corrected results)

The MDE lookup bug (`1d02bd7`) was fixed and all three corrected experiments
were rerun under the same configurations, data, folds, and 2,000 replicates.
`outputs_rerun4/` was the corrected evidence after the MDE fix; the later
rerun7 repeats it with the primary-test selection fix and is the clean final
evidence. `outputs_rerun/` and `outputs_rerun3/` are preserved and their
primary results match.

| Run | HEAD | dirty | Primary pooled (95% CI) | p (BH) | Per-fold median | Mean | Positive / unstable | Sensitivity | Controls | Acceptance | MDE dr2 / dauc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `08dc731f83a9e471b534` (H1) | `1d02bd72` | True* | +0.431085 [−0.000302, +0.972489] | 0.753623 (0.753623) | +0.000301 | +0.443355 | 6/10, 1 unstable | 0.324322; 0.301665 | pass 3/0/0 | **fail** | 0.7524548579 / 0.0016284871 |
| `808a60d5e5f1b20cf890` (H2) | `5bdb28c4` | False | −0.0526427 [−0.115746, −0.000149] | 0.638181 (0.757621) | −0.000144 | −0.0541987 | 2/10, 1 unstable | 0.019592; −0.0754015 | pass 3/0/0 | **fail** | 0.0912160800 / 0.0016823245 |
| `d23b032c621ecc22c49a` (H3) | `5bdb28c4` | False | −0.00148789 [−0.002858, −0.000368] | 0.526237 (0.526237) | −0.001427 | −0.00149432 | 1/10, 0 unstable | −0.00105392; −0.00146236 | pass 5/0/0 | **fail** | — / 0.0017911146 |

\* H1 rerun4 was started while report edits were uncommitted; its manifest
records `dirty=True`, but the code/config/data HEAD is `1d02bd72`, and its
primary/sensitivity/control results are identical to the pre-fix H1 run. H2/H3
rerun4 manifests are clean. H3's MDE is reported for its primary AUC metric
only; its secondary dr2 is not applicable to the classification target.

FACT — rerun4 reproduces the pre-fix primary, CI, p/BH, per-fold median/mean,
sensitivity, control, and acceptance outcomes exactly, and adds non-null MDEs.
The negative/inconclusive verdicts are unchanged. The H1 pooled estimate is
dominated by fold-3 contamination; the robust per-fold median (+0.000301) is
below the +0.005 practical gate, so H1 remains `fail`/not supported. H2/H3
are negative/inconclusive for robust incremental effects.

### 3.5 Historical pre-correction runs (preserved, not current conclusions)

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

### 3.6 Clean rerun7 after primary-test selection fix

`outputs_rerun7/` reran all three configurations at the clean head
`feefebb4` (H1 was launched before two report-only commits and records
`dirty=True` at `a6d7482`; H2/H3 are clean):

| Run | HEAD | Primary (metric) | Pooled (95% CI) | p (BH) | Per-fold median | Mean | Positive / unstable | Acceptance |
|---|---|---|---|---:|---:|---:|---:|---|
| `6ee6493814fde1e1bb23` (H1) | `a6d7482c` | h1_geometry / rv24_log / dr2 | +0.431085 [−0.000302, +0.972489] | 0.753623 (0.753623) | +0.000301 | +0.443355 | 6/10, 1 unstable | fail |
| `1ab3775a5d4bc77fb156` (H2) | `f08d6b55` | h2_lyapunov / rv24_log / dr2 | −0.0526427 [−0.115746, −0.000149] | 0.638181 (0.757621) | −0.000144 | −0.0541987 | 2/10, 1 unstable | fail |
| `84bf0be905945516d04d` (H3) | `feefebb4` | h3_persistence / high_vol / dauc | −0.00148789 [−0.00285839, −0.000367969] | 0.526237 (0.815592) | −0.001427 | −0.00149432 | 1/10, 0 unstable | fail |

FACT — rerun7 reproduces rerun4's three primary estimates, CIs, p/BH,
per-fold medians, means, power/MDEs, control outcomes, and acceptance failures
exactly. It additionally carries the pre-registered bad-bar exclusion sensitivity
(`*_exclude_20230621`) and H3's `rv24_log` power row that rerun4 predates
(see A3(i)); those are additions, not discrepancies. The only real fix is the summarizer/primary-selection:
H3 now reports its configured classification ΔAUC (−0.00148789), not its
regression ΔR² (0.138061, p 0.815592), and H1/H2 keep their configured
regression ΔR². `scripts/summarize_runs.py` now selects the test matching the
acceptance metric, so the summary table is not mislabeled again.

INFERENCE — rerun7 is the clean final evidence. The rerun7 H1 manifest records
`dirty=True` only because report edits were uncommitted when it launched; the
code/config/data inputs are the same as rerun4 and the results match.

### 3.7 Known statistical inconsistency

H2 and H3 have bootstrap 95% CIs that exclude zero (−0.115746 to −0.000149;
−0.00285839 to −0.000367969) while their permutation p-values are 0.638181
and 0.526237, and BH-adjusted p-values 0.757621 and 0.815592. H1's CI includes
zero and p 0.753623. The bootstrap CI and permutation/BH tests disagree for
the negative H2/H3 results; this is a methodological issue to resolve before
any claim that the CI itself is evidence. It does not change the acceptance
failures (all three are p/BH non-significant and fail the effect gates).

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
`manifest.json`. H2 corrected figures (`26f20dda00ab727b2a20`) and H3 corrected
figures (`ec391459b03b911bd930`) are also committed; the combined `summary.csv`
includes all three corrected runs. Final rerun4 figures (`08dc731f83a9e471b534`,
`808a60d5e5f1b20cf890`, `d23b032c621ecc22c49a`) are committed as well; the
pre-fix corrected figures are retained for traceability. The combined summary
contains both pre-fix and rerun4 rows.

FACT — rerun7 figures were generated from `outputs_rerun7/` into
`docs/figures_rerun7/` (14 artifacts: per-fold deltas, primary forests,
sensitivity plots, `summary.csv`, `manifest.json`). The H3 summary includes
both its dauc and dr2 tests, and its primary forest plots every target/metric,
so the classification primary is visible alongside the regression result.
`docs/figures_rerun7/summary.csv` contains H1/H2/H3 rows; H3's dauc row is
−0.00148789 (p 0.526237), not the 0.138061 regression row.

INFERENCE — the figures are visual summaries of stored metrics, not new
statistical evidence. The per-fold plot makes the unstable fold and the
near-zero robust median visible; the forest plot distinguishes the pooled
estimate from the CI/p. Attractive graphs are not treated as proof.

---

## 5. Independent verification

FACT — verification performed:

1. **Test suite:** `python3 -m pytest -q` → 80 passed, 8 warnings in 7.35 s (persim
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
5. **H3 recomputation:** per-fold high-vol ΔAUC counts (1 positive, 3 zero,
   6 negative, 0 unstable) and the median/mean match the H3 metrics; the
   pooled −0.001488 is row-weighted; sensitivity estimates
   (−0.001054/−0.001462) and their per-fold medians match the stored
   sensitivity entries; controls JSON records 5 checks/0 failures/0 deferred.
6. **Run manifests/data:** corrected H1/H2/H3 manifests record their HEADs
   (`d10d599`, `9b01538`, `0973b49`), clean-tree flags, data SHA-256, seeds,
   versions, and code hashes; metrics record 21,708/21,708/32,562 prediction
   rows, 10 folds, and 0 skipped folds respectively; controls JSON records
   3/3/5 checks with 0 failures and 0/0/0 deferred.
7. **Determinism:** synthetic self-test runs produce identical run IDs, config/
   data manifests, and metrics; prediction hashes stable within the documented
   ~1e-13 BLAS/threading numerical exception and 1e-9 tolerance. Real-run
   repeats are not bitwise guaranteed unless thread counts are fixed.

INDEPENDENT MANUAL AUDIT (second pass) — a separate read-only review of the
new code and the three corrected runs found no evidence that changes the
verdicts. Checks performed: primary estimates equal `estimate_pooled` where
present; per-fold deltas recompute from `predictions.csv`; secondary
`dpr_auc`/`dlog_loss` values are reported but labeled exploratory and are not
used in acceptance; BH is applied only to the three primary tests; sensitivity
configs change only pre-declared windows/alpha/C; no test-set optimization or
future data is used; future perturbation is pre-cutoff only; controls show no
failures/deferrals in the corrected runs; run IDs/manifests match the reported
HEADs/data; historical outputs were not overwritten. Residual limitations are
the persistent CI/p disagreements for the negative AUC estimates, the
pre-fix null MDE (lookup bug fixed in `1d02bd7`; rerun4 populates it),
sign-only sensitivity, and the feature-level (not full-pipeline)
future-perturbation control.

INDEPENDENT SUBAGENT AUDIT — a separate read-only audit completed at 07:10:31Z
(1355.55 s) and returned these findings. It did not change the H1/H2/H3
verdicts; several are reporting/robustness gaps now being closed.

(a) H1 verdict is supported by the robust per-fold checks, not by the pooled
estimate. Fold 3 is contaminated (base/cand R² −9.8801/−5.4465, ΔR² +4.4336);
the pooled 0.431085 is dominated by it (fold-3 contribution 0.431153; excluding
fold 3 the pooled estimate is −6.845e-05), while the per-fold median is
+0.00030139 (threshold +0.005) and 6/10 folds are positive (< 0.8 required).
Excluding fold 3, the median is 8.579e-05 and 5/9 folds positive, so the
`fail` verdict is robust to fold-3 removal. The old H1 run `72e97b13ca2b38bdca95`
showed the same fold-3 contamination and the same per-fold median.

(b) **MDE lookup bug (fixed).** `_compute_power` read a top-level `se` instead
of the metric-keyed bootstrap entry (`inc["bootstrap"][metric]["se"]`), so every
pre-fix run reported null `bootstrap_se`/`mde_at_power` and the false note
"MDE not estimable (too few valid bootstrap replicates)". With the correct lookup,
H1's SEs (0.2685818204 for dr2, 0.0005812734 for dauc) give MDEs
0.7524548579 and 0.0016284871. The bug affects reported power only; acceptance
does not use power, so the verdicts are unchanged. Fixed in `1d02bd7` with a
regression test; corrected H1/H2/H3 are being rerun into `outputs_rerun4/` to
populate MDE. The pre-fix `outputs_rerun/` and `outputs_rerun3/` metrics are
preserved and labeled pre-fix.

(c) `_apply_sensitivity_spec` does not implement `data_perturbation`, so the
sensitivity framework cannot exclude the unstable fold or winsorize; the
pre-registered sensitivity configs (window/alpha/C) do not test the actual
failure mode. Sensitivity remains a sign/practical check, not a formal
replication with its own CI.

(d) Test gaps were real: there was no test that MDE is non-null, and the
self-test only checked that a `power` key existed, so the bug would pass.
The regression test in `1d02bd7` now checks a metric-keyed bootstrap SE,
non-null MDE, and the exact note.

(e) BH is within-run by design; pooling H1–H3 requires a MULTI/combined run.
The docs label this, but the old scope/config mismatch for pooled vs per-fold
estimates should be read as a scope issue, not as evidence against the
hypotheses. No finding changes the H1/H2/H3 `fail`/acceptance outcomes.

(f) **Sensitivity gate used pooled sign (fixed).** `_sensitivity_check` compared
each sensitivity entry's pooled `estimate` with the pooled primary estimate and
required only one same-sign entry. It ignored `per_fold_median`. For H1, the
window sensitivity median is +3.851e-05 while the alpha sensitivity median is
−2.492e-05, opposite the primary median +3.014e-04; the old gate still returned
true from the pooled values (0.324322/0.301665). Fixed in `59df95e` to use
per-fold medians when present and require every usable sensitivity entry to
preserve the sign. The configs now also include a `data_perturbation`
sensitivity that excludes the 2023-06-21T01:00Z bar. Reruns in
`outputs_rerun5/` will populate the final sensitivity fields; rerun4 remains
the pre-fix record.

(g) **Primary metric was derived from the candidate prefix (fixed).**
`_primary_metric_for_candidate` mapped `h1_*`/`h2_*` to dr2 and `h3_*` to dauc,
so `configs.*.metrics.primary[hypothesis]` was decorative. Added
`_primary_metric_for_target`, which uses the config value for the primary target,
validates classification→dauc/regression→dr2, and raises on mismatch. The
current configs agree with the prefix mapping, so rerun5 primary estimates are
unchanged, but a future config mismatch now fails instead of silently selecting
the wrong metric.

(h) **BH scope/config mismatch (documented/aligned).** `bh_primary_hypotheses`
lists H1–H3, but a single run applies BH only to its two targets. Added
`inference.bh_scope: "within_run"` and made the manifest/report use it. Cross-
hypothesis BH still requires a MULTI/combined run; this is a scope decision,
not a result change.

(i) **True-range outlier was not flagged (fixed).** The data audit's close-return
rule missed the 2023-06-21T01:00Z bar (high 138070 vs ~28.8k close; true-range
ratio ~990 vs next 58). `load_canonical_data` now records
`extreme_true_range_outliers` (threshold 10× a 168-hour rolling median, max
ratio, timestamps, "reported, not removed") in the data manifest. The bad bar is
not deleted; the new `data_perturbation` sensitivity excludes that timestamp so
the fold-3 failure mode can be tested. The 10× flag is broad (86 bars in
rerun7, including normal high-range volatility); the maximum ratio 990.46
identifies the 2023-06-21T01:00Z bar, and a 100× threshold would isolate it.
Rerun7 manifests show count 86 / max 990.46; rerun4/5 predate this check.

(j) **Test/doc gaps (partially closed).** Added regression tests for per-fold
median sensitivity reversal, config-driven primary metric and primary-test
selection, and timestamp exclusion; the suite is 80 tests (was 76). `docs/EXPERIMENTAL_VALIDATION.md`
still contains the old `72e97b13ca2b38bdca95` numbers, but it already carries a
SUPERSEDED status and a pointer to this report at its top; readers should use
`PHASE_B_REPORT.md` for current conclusions. The
remaining UNKNOWNs from the audit (cause of the bad bar; byte-identical clean
rerun; exact H2/H3 audit) are unchanged; rerun5 provides the clean rerun.

FACT — the corrected H1 regression is a robust negative/inconclusive result for
a practical incremental effect; H2 and H3 are also negative/inconclusive for
robust incremental effects. No audit finding has changed these verdicts.

---

## 6. Next milestone

1. Reconcile/report the remaining CI/p disagreements as limitations (H1
   secondary dauc, H2 primary, H3 primary). Rerun7 MDEs are recorded in §3.6.
   Do not convert a CI exclusion into significance when the permutation/BH
   p-values are large.
2. `outputs_rerun7/` completed all three and is the clean final evidence; it
   reproduces rerun4 exactly. `outputs_rerun4/`–`outputs_rerun7/` remain
   preserved as the correction history, and rerun6 remains as the intermediate
   run that exposed the primary-selection bug.
3. Decide the next experiment from the negative/inconclusive result: increase
   power/reduce unstable-fold conditioning, test alternative pre-registered
   measurements, or conclude no robust evidence. Do not assume the original
   hypothesis is true and do not add complexity without a falsifiable test.
4. Continue local-only; no remote push, publish, live trading, or credential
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
  --analysis-module experiments.analysis --output-root outputs_rerun3
python3 scripts/summarize_runs.py \
  --runs outputs_rerun4/08dc731f83a9e471b534 \
         outputs_rerun4/808a60d5e5f1b20cf890 \
         outputs_rerun4/d23b032c621ecc22c49a
python3 scripts/generate_visuals.py \
  --runs outputs_rerun/febb51ce33b289486c21 \
         outputs_rerun/26f20dda00ab727b2a20 \
         outputs_rerun3/ec391459b03b911bd930 \
  --output-dir docs/figures
```

The corrected H1 run is `febb51ce33b289486c21`; H2 is
`26f20dda00ab727b2a20`; H3 is `ec391459b03b911bd930`. The clean final rerun7
HIDs are `6ee6493814fde1e1bb23` (H1), `1ab3775a5d4bc77fb156` (H2), and
`84bf0be905945516d04d` (H3). Historical runs remain in `outputs/`. The
`outputs/`, `outputs_rerun/`, `outputs_rerun2/`, `outputs_rerun3/`,
`outputs_rerun4/`, `outputs_rerun5/`, `outputs_rerun6/`, and
`outputs_rerun7/` directories are ignored by git but retained locally as
evidence; intermediate/partial directories are not cited as final results.