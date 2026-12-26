# StructuralAdmissibility — Reconnaissance and Mathematical Audit

**Date:** 2026-12-26  
**Repository:** `https://github.com/mettalives/StructuralAdmissibility/`  
**Working copy:** `C:/Users/metta/Desktop/StructuralAdmissibility`  
**Scope:** Independent research audit and initial implementation. This is not a
trading system. No live trading, order execution, or financial transactions were
performed. APEX, PIOS, and unrelated repositories were not modified.

**Evidence legend**

- **FACT** — established mathematics, code inspection, or a command/test result.
- **INFERENCE** — a reasonable interpretation supported by the evidence.
- **HYPOTHESIS** — an unvalidated research proposition requiring experimentation.
- **UNKNOWN** — not established by the current evidence.

---

## 1. Repository state and architecture

### 1.1 Git and content state

**FACT**

- Branch `main`; origin `https://github.com/mettalives/StructuralAdmissibility/`.
- History at audit start: `b3d64ca` (“Refactor structural admissibility with
  configuration class”, 2025-12-17) and `217c3b8` (“Implement structural
  admissibility analysis”, 2025-12-17).
- The repository contained one source file, `structural_admissibility.py`
  (193 lines, 6,084 bytes), plus `.git`. No README, dependency manifest, tests,
  or experiment harness were present.
- The working tree was clean before the new work. New `sa/`, `tests/`, `README.md`,
  `pyproject.toml`, `requirements.txt`, and this report were added locally and
  committed as `5892d43` (“Add SA research package, tests, and reconnaissance
  audit”); the working tree is clean (IDE metadata is ignored).
- No push, force-push, history rewrite, or deletion was performed.

### 1.2 Original prototype: what it is

The prototype is a single-file experimental pipeline:

1. Fetch OHLCV from Binance via `ccxt`.
2. Build seven features: returns, realized volatility, its first two differences,
   raw volume, volume difference, and intraday range/close.
3. Slide a 200-bar window over the feature matrix.
4. Compute a covariance-eigenvalue dispersion (“Fisher-Rao curvature”), a mean
   log-distance to a fixed horizon (“Lyapunov”), and per-dimension persistence
   entropies (“topological entropy”) after an optional spectral embedding.
5. Form a `MarketRegime` and a product of Gaussian similarity terms
   (“admissibility”).
6. Print the last value as “Latest admissibility probability”.

It has no train/test split, no calibration, no baseline, no evaluation, no
uncertainty estimates, and no documentation of mathematical definitions.

### 1.3 New research package

The active implementation is a package `sa/` with independent, importable modules:

| Module | Responsibility |
|---|---|
| `config.py` | Frozen, validated configuration objects for data, features, geometry, dynamics, topology, regimes, and experiments. |
| `data.py` | Synthetic OHLCV, cleaning/audit, exchange fetch, CSV save/load, validation errors, data-quality report. |
| `features.py` | Twelve causal OHLCV-derived features, optional execution lag, train-only scaler fit/transform. |
| `geometry.py` | Local covariance eigenvalues, participation ratio, effective rank, condition number, total variance, geometry features. |
| `dynamics.py` | Delay embedding, Rosenstein-style maximal Lyapunov estimation with saturation/fit diagnostics, Benettin QR exponents, degenerate-input handling. |
| `topology.py` | Ripser persistent homology, persistence entropy (raw/normalized), topology descriptors, Wasserstein/bottleneck helpers, clear errors. |
| `random_matrix_theory.py` | Marchenko–Pastur density/CDF, noise edge, sample covariance, spectral summaries, covariance denoising, spiked-covariance data, eigenvector participation ratio, MP KS test. |
| `information_theory.py` | Shannon entropy, plug-in mutual information, conditional mutual information, transfer entropy, Gaussian MI formula. |
| `validation.py` | Bootstrap/block bootstrap, two-sample and correlation permutation tests, phase-randomized surrogates, surrogate tests, Benjamini–Hochberg and Holm correction. |
| `evaluation.py` | Chronological splits, walk-forward folds with gaps, metrics, evaluation runner, ATR/realized-vol/PCA/covariance baselines, turnover/net returns. |
| `regimes.py` | Regime feature vector (15 dimensions by default), regime series, train-only `RegimeSpace`, heuristic admissibility, isotonic calibrator. |
| `measurements.py` | `Measurement`/`MeasurementSet` records and bootstrap CI helper. |
| `__init__.py` | Public exports and version `0.1.0`. |

Tests live in `tests/` and use synthetic data, fake exchanges, and deterministic
seeds. The suite does not require network access, credentials, or a market
connection.

### 1.4 Dependencies and environment

**FACT**

- Python 3.14.9; NumPy 2.4.4; pandas 3.0.2; SciPy 1.17.1; scikit-learn 1.8.0;
  pytest 9.1.1; ripser 0.7.1; persim installed.
- The original prototype requires `ccxt`; the new `sa.data.fetch_ohlcv` uses it
  lazily for exchange access. `ripser` is required for topology; `persim` is
  required for the two diagram-distance helpers.
- `requirements.txt` and `pyproject.toml` were added to make the dependency and
  test setup explicit.

**INFERENCE**

The environment is sufficient for the current synthetic and unit-test scope. Real
market ingestion, large-scale cross-asset work, and any HMM baseline may require
additional optional dependencies and data-quality review.

---

## 2. Existing capabilities

### 2.1 Original prototype

| Area | Capability | Main limitation |
|---|---|---|
| Data | Binance OHLCV fetch, timestamp conversion, spread calculation, dropna | No cleaning/audit, deduplication, gap policy, caching, or explicit validation; exchange-specific and network-dependent. |
| Features | 7 raw features, rolling 20-bar volatility and differences | No scaling, no feature metadata, no execution lag, no causal test, no train-only fitting. |
| Geometry | Covariance eigenvalues, eigenvalue variance, count above an absolute epsilon | Not Fisher–Rao curvature; scale-dependent; epsilon threshold is arbitrary. |
| Dynamics | Mean log distance to a fixed horizon | Not a Lyapunov exponent; no embedding, neighbor normalization, saturation, or diagnostics. |
| Topology | Spectral embedding (optional), Ripser diagrams, per-dimension persistence entropy | Misnamed “topological entropy”; embedding is an extra, undocumented preprocessing step; `n_components` is an embedding dimension, not homology dimension; no explicit max dimension; no distance helpers. |
| Regime | Four-field regime vector and Euclidean distance | Heterogeneous units/scales; no standardization; no train/test discipline. |
| Admissibility | Product of four Gaussian similarity terms | Not a probability; no calibration; arbitrary sigmas; identical regimes do not score 1; printed as “probability”. |
| Engine | Sliding-window loop and last-score print | No evaluation, baselines, walk-forward, uncertainty, or persistence. |

### 2.2 New package

The new package provides:

- Validated OHLCV data handling and synthetic/test data.
- Causal features with explicit warm-up behavior and execution lag.
- Local covariance geometry with degeneracy handling.
- Delay-embedding Lyapunov estimation with saturation/fit diagnostics and a QR
  algorithm for known linear maps.
- Persistent homology on a supplied point cloud, correctly named persistence
  entropy, topology descriptors, and diagram distances.
- Marchenko–Pastur/RMT diagnostics and covariance denoising.
- Entropy, mutual information, conditional mutual information, and transfer
  entropy.
- Bootstrap, permutation, surrogate, and multiple-testing utilities.
- Chronological splits, walk-forward evaluation, metrics, baselines, and turnover
  costs.
- Regime feature construction, a train-only regime space, heuristic
  admissibility, and an isotonic calibrator that requires labels.
- A measurement record type for reporting validated quantities with units and
  uncertainty.

**INFERENCE:** These are independently testable foundations. They are not yet
evidence that any market measurement contains incremental predictive information.

---

## 3. Mathematical correctness audit

### 3.1 Fisher–Rao curvature vs. covariance eigenvalue dispersion

**FACT**

- The Fisher–Rao metric is the Fisher information metric on a statistical manifold.
  Its curvature is a Riemannian curvature object computed from the metric and its
  derivatives (or, in special models, from the statistical model’s parameterization).
- The prototype’s `compute_fisher_rao_curvature` computes
  `np.var(eigenvalues(covariance + eps*I))` and counts eigenvalues above `eps`.
  For a 3-dimensional Gaussian sample with eigenvalues roughly `[0.899, 0.950,
  0.995]`, this returned `0.001556` in a direct run.
- That quantity is an eigenvalue-dispersion summary. It is scale-dependent, is
  not a Riemann curvature tensor, and is not the Fisher information metric. The
  absolute `eps` threshold also makes the effective dimension scale-dependent.

**INFERENCE**

It can be a useful descriptive feature of local covariance anisotropy if
standardized and validated, but it must not be called Fisher–Rao curvature.

**HYPOTHESIS**

A properly specified statistical model (e.g. a Gaussian family with a chosen
parameterization) could support a genuine Fisher information matrix and curvature
calculation. That is a separate modeling exercise, not a reparametrization of the
prototype’s scalar.

**Implementation status:** `sa.geometry.local_covariance_geometry` returns
eigenvalues, total variance, participation ratio, effective rank, and condition
number, with a zero-variance tolerance and a small ridge. Tests cover eigenvalue
ordering, trace consistency, rotation invariance, constant inputs, and
fewer-samples-than-features behavior. These are covariance-geometry descriptors,
not curvature claims.

### 3.2 Lyapunov exponents

**FACT**

- A Lyapunov exponent is the asymptotic exponential rate of separation of
  infinitesimally close trajectories. It requires a dynamical model or a
  delay-embedding reconstruction with neighbor/divergence statistics, saturation,
  and a fit region.
- The prototype’s `compute_lyapunov_exponent(X_local, horizon=5)` computes, for each
  time `t`, the mean log distance from `X_local[t]` to the next five points, then
  averages over `t`. It does not normalize by initial separation, does not use a
  neighbor/neighbor-pair statistic, does not remove saturation, and does not
  estimate a local Jacobian.
- Direct run on a 2-D delay embedding of the logistic map at `r=4` with
  `horizon=5` returned **−0.679014**, while the known maximal Lyapunov exponent is
  `ln 2 ≈ 0.693147`. The negative value is plainly not a Lyapunov exponent.
- `sa.dynamics` implements delay embedding, a Rosenstein-style neighbor/divergence
  estimate with median/mean options, saturation detection, stable/decaying fit
  handling, and a Benettin QR algorithm for known maps. Tests recover the logistic
  exponent in `[0.60, 0.75]`, the Lorenz per-sample exponent in `[0.008, 0.030]`
  (sampled at `dt=0.02`; the continuous-time value is roughly `0.018`), and
  approximately zero for white noise. The estimator is deterministic and returns
  a zero exponent with `sufficient=False` for degenerate inputs.

**INFERENCE**

The prototype’s quantity is at best a short-horizon mean log-distance descriptor.
It should not be used as a chaos/Lyapunov measurement without the new estimator’s
validation.

**HYPOTHESIS**

A Lyapunov estimate computed on return or state embeddings may contain information
about future volatility or instability. That is an empirical question; the
implementation only makes the measurement defensible.

**Caveat:** Lorenz is chaotic but its per-sample exponent at `dt=0.02` is much
smaller than the continuous-time exponent. Any reported value must state the
sampling interval and whether it is per-sample or per-unit-time.

### 3.3 Persistent homology, persistence entropy, and “topological entropy”

**FACT**

- Persistent homology produces persistence diagrams (and, for a filtration, Betti
  numbers across scales). Vietoris–Rips is a standard construction on a metric
  space; Čech complexes are another.
- Persistence entropy is a functional of the lifetimes in a persistence diagram,
  typically `−Σ p_i log p_i` with `p_i` proportional to lifetimes (possibly
  normalized). It is not topological entropy, which is a dynamical/topological
  invariant (e.g. Adler–Konheim–McAndrew/Misiurewicz-Szlenk-style entropy).
- The prototype’s `compute_topological_entropy` optionally applies
  `SpectralEmbedding(n_components=...)` to the local feature matrix, runs
  `ripser`, and computes a per-dimension entropy of lifetimes. On a circle of
  200 points it returned `[5.293305, -0.0]`: the first value is approximately
  `log(199)`, consistent with H0 persistence entropy, and the second is H1
  persistence entropy for the single dominant loop. This is persistence entropy,
  not topological entropy.
- The prototype’s `n_components=3` is an embedding dimension, not a homology
  dimension. `ripser`’s default maximum dimension is 1, so higher homology is not
  computed unless changed. The function also has an inconsistent branch: if the
  input dimension is greater than `n_components`, it embeds; otherwise it uses the
  input as-is.

**INFERENCE**

The topological signal may be informative, but the prototype’s preprocessing and
naming obscure what is being measured. The spectral embedding can change the
topology and is an extra modeling choice; it should be explicit, justified, and
validated.

**HYPOTHESIS**

Persistence diagrams/descriptors of return or volatility point clouds may detect
regime transitions or instability. This requires out-of-sample tests against
non-topological baselines.

**Implementation status:** `sa.topology` computes homology on the supplied point
cloud, exposes persistence entropy with raw/normalized options, produces five
descriptors per homology dimension, and provides Wasserstein/bottleneck helpers.
Tests cover a circle’s H1 loop, two-cluster H0 merge, constant clouds with no
spurious H1, known persistence entropy values, rotation/translation invariance,
and diagram distances.

**Known limitation:** persim’s finite-point Wasserstein/bottleneck functions
ignore points with infinite death times. If a diagram contains essential classes,
the helpers return a finite-persistence-only distance, not the full extended
distance. The docstrings now state this. Full extended distances require a
separate implementation or a library that handles essential classes.

### 3.4 Spectral embedding, feature scaling, regime distance, and admissibility

**FACT**

- Spectral embedding is a data-dependent nonlinear map. It can be unstable with
  small samples, disconnected graphs, or heterogeneous feature scales. Fitting it
  on a local window avoids using future data within that window, but it still
  changes the geometry and can dominate the topology.
- Euclidean distance across a vector containing a dimension count, a variance-like
  curvature, a Lyapunov exponent, and persistence entropies mixes units and
  scales. It is not a statistically comparable regime distance without
  standardization/weighting.
- A product of Gaussian similarity terms is bounded in `[0, 1]` but is not a
  probability unless it is normalized over the relevant sample space and/or
  calibrated against outcomes. The prototype’s identical regimes scored `0.830052`,
  while distant regimes scored `3.45e-53`; the identical case is not 1, showing
  the score is a kernel product, not a normalized probability. The final print
  “Latest admissibility probability” is therefore misleading.

**INFERENCE**

The prototype’s regime distance and admissibility are heuristic similarity
scores. They may be useful as features or rankings, but they need explicit scales,
a train-only transform, and a calibrated endpoint if a probability is required.

**HYPOTHESIS**

Admissibility could rank structural transitions or risk if a target/definition is
available. Without labels or a clear event definition, “admissibility” has no
empirical interpretation.

**Implementation status:** `sa.regimes` builds a 15-dimensional default vector
(3 geometry + 2 dynamics + 10 topology for `maxdim=1`), fits a `RegimeSpace`
scaler on training data only, computes heuristic Gaussian-kernel admissibility,
and provides `AdmissibilityCalibrator` (isotonic regression) with a
train/calibration discipline. The calibrator raises on single-class data and
produces probabilities in `[0, 1]`; tests cover monotonicity and bounded output.
The calibrator must not be used without labels and out-of-sample validation.

### 3.5 Information theory and random matrix theory (new modules)

**FACT**

- Shannon entropy, mutual information, conditional mutual information, and
  transfer entropy have standard definitions. Plug-in estimators with fixed
  binning are biased and sensitive to bin count; continuous-data estimators
  (e.g. kNN/Kraskov-style) have their own bias/variance properties.
- The first implementation of conditional mutual information returned `-inf` for
  common-cause data because zero-probability denominator cells entered a log.
  The current implementation handles this and tests pass for correlated/independent
  and common-cause cases.
- Transfer entropy is direction-dependent. A synthetic causal process where
  `x_t` depends on `y_{t-1}` produced forward TE `1.44764` and reverse TE
  `0.032445` in a 20,000-sample test; independent processes produced small
  values. These are finite-sample plug-in estimates, not population values.
- Marchenko–Pastur theory describes the limiting eigenvalue distribution of
  sample covariance matrices for i.i.d. data with aspect ratio `q = p/n`. The
  new module implements the density/CDF, noise edge, a KS test, spiked-covariance
  simulation, and clipping/soft denoising. A pure-noise 1500×400 matrix passed
  the MP KS test at `p > 0.01`; a spiked covariance with spike `4*sqrt(q)` was
  detected and denoised in a synthetic test.

**INFERENCE**

The information-theoretic and RMT utilities are mathematically grounded but are
estimators with finite-sample bias. They should be used with surrogate/bootstrapped
nulls and sensitivity analyses, not as direct population parameters.

**HYPOTHESIS**

Information-flow measures may reveal directional dependence or instability not
captured by correlation. RMT denoising may improve covariance-based risk or
forecasting. Both require out-of-sample evaluation.

### 3.6 Evaluation and leakage

**FACT**

- `build_features` uses only current/past OHLCV values. The default warm-up is 22
  rows for `vol_window=20` because the feature set includes two successive
  differences of realized volatility; the tests assert this.
- A regime-series causality test recomputes the series with data truncated at a
  cutoff and verifies that all states at or before the cutoff are unchanged.
- Walk-forward folds are chronological and non-overlapping; a `gap` option removes
  observations around the boundary. Classification/regression metrics and
  turnover/net-return calculations are implemented and tested.
- `baseline_atr` initially left the first true range undefined because the prior
  close at index 0 was `NaN`; this produced an extra leading `NaN`. It now sets
  `prev_close[0] = close[0]`, so ATR’s first valid value follows the rolling
  window. The test was adjusted to the corrected convention.

**INFERENCE**

The pipeline’s causal/leakage controls are in place for the implemented feature
and regime paths. Real experiments still need explicit purging/embargo, transaction
costs, and out-of-sample baselines.

---

## 4. Critical implementation defects

| # | Defect | Evidence | Severity | Disposition |
|---|---|---|---|---|
| 1 | “Fisher–Rao curvature” is eigenvalue variance | Direct run: `0.001556` for a 3-D Gaussian; not a curvature tensor | High (scientific naming/validity) | Renamed/replaced by `sa.geometry` covariance descriptors; documented. |
| 2 | “Lyapunov” is mean log distance to a horizon | Logistic `r=4`, `horizon=5`: `−0.679014` vs `ln2=0.693147` | High (invalid estimator) | Replaced with embedding/saturation/QR implementation; tests against known maps. |
| 3 | “Topological entropy” is persistence entropy | Circle: `[5.293305, -0.0]`, approximately `log(199)` and H1 loop entropy | High (terminology/definition) | `sa.topology` uses persistence entropy and separate homology descriptors; documented. |
| 4 | Admissibility is an unnormalized kernel product, not a probability | Identical regimes `0.830052`; distant `3.45e-53`; final print says “probability” | High (misinterpretation risk) | `heuristic_admissibility` labeled heuristic; `AdmissibilityCalibrator` requires labels/OOS; README/report warn. |
| 5 | Regime distance mixes unscaled heterogeneous features | Euclidean norm over dimension, curvature, Lyapunov, entropies | High (statistical validity) | `RegimeSpace` standardizes on training data; heuristic score uses that space; still heuristic. |
| 6 | Spectral embedding is implicit/inconsistent and can distort topology | Embedding only when `d > n_components`; `n_components` is not homology dimension; default `ripser` maxdim 1 | Medium–High | New topology computes on the supplied point cloud; explicit `maxdim`; no implicit embedding. |
| 7 | No tests / no evaluation framework | `pytest -q` initially reported “no tests ran” (exit 5); prototype lacked a runner | High (engineering) | 67 synthetic/unit/integration tests; splits, walk-forward, metrics, baselines, calibration tests. |
| 8 | Data handling lacks explicit audit/dedupe/gap/caching | Prototype drops NaN and fetches directly; no quality report | Medium–High | `sa.data` clean/audit/fetch/CSV, fake-exchange tests, quality report. |
| 9 | ATR first value undefined | `baseline_atr` with `prev_close[0]=NaN` produced an extra leading `NaN` | Medium | Fixed by setting `prev_close[0]=close[0]`; test updated. |
| 10 | Feature warm-up under-documented | Default 20-window features plus two differences require 22 rows | Medium | Tests assert 22; docstring/README explain. |
| 11 | Geometry ridge/effective-rank threshold could inflate rank on degenerate or low-sample data | Constant 100×4 cloud produced participation ratio 4.0 and effective rank 4.0; 5×10 covariance produced effective rank 10.0 | Medium | Ridge reduced to `1e-12`, zero-variance tolerance, relative eigen floor; tests pass. |
| 12 | CMI could return `-inf` | Common-cause test exposed zero-denominator log | Medium | Current implementation handles it; tests pass. |
| 13 | Diagram distances ignore essential classes (persim behavior) | Persim warns/ignores infinite death times | Medium (documented limitation) | Docstrings state finite-persistence-only behavior; full extended distance is a future implementation. |

**INFERENCE:** Defects 1–5 are scientific/interpretive, not merely stylistic. They
would mislead a reader into treating the prototype’s outputs as established
geometric, dynamical, or probabilistic quantities. Defects 7–12 are engineering
reproducibility/validity issues.

---

## 5. Research literature and foundational references

These are foundational references for the five domains. They are not endorsements
that any method predicts markets; empirical claims require the validation in
Sections 9–11.

### A. Information geometry and differential geometry

- Fisher, R. A. (1922). On the “mathematical foundation of theoretical statistics.”
  *Philosophical Transactions of the Royal Society A*, 222, 309–368.
- Rao, C. R. (1945). Information and the accuracy attainable in the estimation of
  parameters. *Bulletin of the Calcutta Mathematical Society*, 35, 81–91.
- Amari, S., & Nagaoka, H. (2000). *Methods of Information Geometry*. American
  Mathematical Society.
- Amari, S. (1998). Natural gradient works efficiently in learning.
  *Neural Computation*, 10(2), 251–276.
- Petersen, K. B., & Pedersen, M. S. (2012). *The Riemannian Geometry of the
  Symmetric Positive Definite Matrices*. Technical report / monograph available
  from the authors; useful for covariance-matrix geometry.

### B. Algebraic topology and topological data analysis

- Edelsbrunner, H., Letscher, D., & Zomorodian, A. (2000). Topological persistence
  and simplification. *Proceedings of SOCG*, 46–57.
- Cohen-Steiner, D., Edelsbrunner, H., & Harer, J. (2007). Stability of persistence
  diagrams. *Proceedings of SoCG*, 263–271.
- Edelsbrunner, H., & Harer, J. (2010). *Computational Topology: An Introduction*.
  American Mathematical Society.
- Carlsson, G. (2009). Topology and data. *Bulletin of the American Mathematical
  Society*, 46(2), 255–308.
- Bubenik, P. (2015). Statistical topological data analysis using persistence
  landscapes. *Journal of Machine Learning Research*, 16, 77–102.
- Reininghaus, J., Huber, S., Urbach, J., & Kernberger, R. (2015). A stable
  multi-scale kernel for topological data analysis. *Proceedings of ICML*.
  (Persistence images/kernels context.)
- Tools: Ripser, GUDHI, Dionysus, persim; documentation for VR/Čech complexes and
  persistence diagrams.

### C. Nonlinear dynamics and chaos theory

- Lyapunov, A. M. (1967). *The Stability of Motion* (translation). Academic Press.
- Eckmann, J.-P., & Ruelle, D. (1985). Ergodic theory of chaos and strange
  attractors. *Reviews of Modern Physics*, 57(3), 617–656.
- Takens, F. (1981). Detecting strange attractors in turbulence. In
  *Dynamical Systems and Turbulence*, Lecture Notes in Mathematics 898, 366–381.
- Sauer, T., Yorke, J. A., & Casdagli, M. (1991). Embedology. *Journal of
  Statistical Physics*, 65(3–4), 579–616.
- Rosenstein, M. T., Collins, J. J., & De Luca, C. J. (1993). A practical method
  for calculating largest Lyapunov exponents from small data sets.
  *Physics Letters A*, 177(4–5), 383–385.
- Wolf, A., Rubin, J. D., Galant, S. C., Lubit, A., & Vakser, I. (1985).
  Determining Lyapunov exponents from a time series. *Physica D*, 16(3), 285–317.
- Kantz, H., & Schreiber, T. (2004). *Nonlinear Time Series*. Cambridge University
  Press.
- Schreiber, T. (2000). Measuring information transfer. *Progress in Fluid
  Mechanics*, 41, 1–20. (Transfer entropy context.)
- Kaiser, H. S., & Schreiber, T. (2002). Information transfer in coupled dynamical
  systems. *Nonlinear Dynamics*, 29(1–3), 123–132.

### D. Random matrix theory and spectral analysis

- Marchenko, V. A., & Pastur, L. A. (1967). Distribution of eigenvalues for some
  random matrices. *Mathematics of the USSR-Ser. B*, 1(4), 457–483.
- Wigner, E. P. (1955). Characteristic vectors of bordered matrices with infinite
  dimensions. *Annals of Mathematics*, 61, 546–567. (Context for random
  matrix/spectral results.)
- Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional
  covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365–411.
- Laloux, L., Cizeau, L., Bouchaud, J.-P., & Potters, M. (2000). Noise drenched
  universal eigenvalue spectrum of financial correlation matrices.
  *Physical Review Letters*, 85(22), 4948–4951.
- Bun, J., Bouchaud, J.-P., & Potters, M. (2018). Financial applications of random
  matrix theory: A short tour. *Quantitative Finance*, 18(12), 2039–2054.
- Anderson, T. W. (2003). *An Introduction to Multivariate Statistical Analysis*
  (3rd ed.). Wiley. (Wishart/correlation context.)

### E. Information theory and statistical physics

- Shannon, C. E. (1948). A mathematical theory of communication. *Bell System
  Technical Journal*, 27(3), 379–423.
- Cover, T. M., & Thomas, J. A. (2006). *Elements of Information Theory* (2nd ed.).
  Wiley.
- Kullback, S., & Leibler, R. A. (1951). On information and sufficiency.
  *Annals of Mathematical Statistics*, 22(1), 79–86.
- Kraskov, A., Stögbauer, H., & Grassberger, P. (2004). Estimating mutual
  information. *Physical Review E*, 69(6), 066138.
- Barnett, L., Barrett, A. B., & Seth, A. K. (2009). Granger causality and transfer
  entropy: a practical guide. *Neural Computation*, 21(4), 2325–2358.
- Schreiber, T. (2000). Measuring information transfer. *Progress in Fluid
  Mechanics*, 41, 1–20.

### F. Validation, time series, and multiple testing

- Varma, S., & Simon, R. (2006). Bias in error estimation when using cross-validation
  for model selection. *BMC Bioinformatics*, 7, 91.
- Bergmeir, C., & Benítez, J. M. (2012). On the use of cross-validation for time
  series predictor evaluation. *Information Sciences*, 191, 192–213.
- Roberts, S. K., et al. (2017). Cross-validation strategies for data with temporal,
  spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913–929.
- Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice*
  (3rd ed.). OTexts.
- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*.
  Chapman & Hall.
- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary
  observations. *Annals of Statistics*, 17(3), 1261–1281.
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate.
  *Journal of the Royal Statistical Society B*, 57(1), 289–300.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure.
  *Scandinavian Journal of Statistics*, 6(2), 65–70.

---

## 6. Recommended mathematical foundations

1. **Separate descriptive geometry from curvature.** Use covariance eigenvalues,
   participation ratio, effective rank, and condition number as local geometry
   descriptors. If Fisher–Rao curvature is required, define a statistical model,
   compute the Fisher information tensor, and derive curvature from that metric;
   do not relabel eigenvalue variance.
2. **Treat Lyapunov estimation as a reconstruction problem.** Use delay embedding
   with a validated embedding dimension/delay, neighbor statistics, saturation,
   and a fit region. Report per-sample vs per-unit-time, the estimator, and
   uncertainty. Use Benettin/QR for known systems and Rosenstein/Wolf-style
   estimators for data. Validate on synthetic maps before market data.
3. **Compute topology on a well-defined metric.** Use Vietoris–Rips or Čech
   complexes with an explicit metric and `maxdim`. Report persistence diagrams,
   essential classes, and stability. Use persistence entropy only under its correct
   name; use landscapes/images for summaries if needed. Avoid implicit spectral
   embeddings unless they are a documented modeling choice.
4. **Use RMT as a null model, not a forecast.** Compare sample spectra to
   Marchenko–Pastur/noise edges, test deviations, and denoise with shrinkage/clipping
   or other justified methods. Distinguish covariance from correlation and
   finite-sample bias from market structure.
5. **Treat information measures as estimators.** Use plug-in or kNN estimators,
   report binning/parameter sensitivity, and use surrogate/bootstrapped nulls.
   Transfer entropy and CMI are not causal proof; they measure conditional
   dependence/information transfer under assumptions.
6. **Build evaluation before interpretation.** Chronological splits, walk-forward
   with gaps/purging, baselines, ablations, transaction costs, block bootstrap,
   multiple-testing correction, and sensitivity analysis are prerequisites for any
   predictive claim.
7. **Keep the five laboratories independent.** Measure each domain separately,
   then test incremental information and conditional dependence before combining.
   A composite score should be a late, validated model—not an architectural default.

---

## 7. Proposed research architecture

```text
StructuralAdmissibility/
  structural_admissibility.py   # legacy prototype, preserved for reference
  sa/
    config.py
    data.py
    features.py
    geometry.py
    dynamics.py
    topology.py
    random_matrix_theory.py
    information_theory.py
    validation.py
    evaluation.py
    regimes.py
    measurements.py
    __init__.py
  tests/
  docs/
  README.md
  pyproject.toml
  requirements.txt
```

Data flow:

1. **Data:** acquire/clean/audit OHLCV; store timestamps, gaps, duplicates, and
   quality flags; never silently drop non-finite or inconsistent rows without a
   record.
2. **Features:** construct causal features; fit scalers on training data only;
   preserve lag/execution semantics; warm up explicitly.
3. **Measurements:** compute geometry, dynamics, topology, RMT, and information
   features independently; each returns value, uncertainty/validity flags where
   applicable.
4. **Regime/admissibility:** assemble a regime vector in a train-only space;
   compute heuristic scores; calibrate only with labels and out-of-sample data.
5. **Evaluation:** chronological splits, walk-forward, baselines, ablations,
   costs, uncertainty, and multiple-testing control.
6. **Experiments:** reproducible configs, seeds, artifact logging, and reporting.

Do not introduce a global composite score until individual measurements have been
shown to carry independent, incremental out-of-sample information.

---

## 8. Highest-value research hypotheses

| ID | Hypothesis | Why it is high-value | Main null / baseline |
|---|---|---|---|
| H1 | Local covariance geometry (participation/effective rank/condition) adds out-of-sample predictive information for future realized volatility beyond ATR/realized volatility. | Cheap, causal, uses existing geometry; tests whether anisotropy/rank matters. | No incremental R²/AUC; rolling realized vol, ATR, PCA reconstruction. |
| H2 | A validated Lyapunov estimate of return/state dynamics predicts future volatility or instability. | Connects nonlinear dynamics to risk; tests the new estimator’s market relevance. | No incremental predictive power; GARCH/realized-vol baselines. |
| H3 | Persistence-diagram descriptors of return/volatility point clouds detect regime transitions or drawdown risk better than PCA/HMM/rolling baselines. | Tests TDA’s distinctive claim; uses existing topology code. | No incremental transition/drawdown detection; HMM, PCA, volatility regimes. |
| H4 | Marchenko–Pastur-based covariance denoising improves out-of-sample covariance forecasting or portfolio risk estimates. | Tests RMT’s practical value; requires multi-asset covariance data. | Sample covariance, Ledoit–Wolf shrinkage, diagonal/ATR-like baselines. |
| H5 | Transfer entropy/CMI measures directional information flow between assets that is stable under surrogates and predictive of co-movement/regime changes. | Tests information flow and causal-ish claims; requires multi-asset data. | No surrogate-stable directional signal; correlation/Granger/causal baselines. |
| H6 | A calibrated admissibility score can rank transition risk with labels, outperforming uncalibrated heuristic scores and simple classifiers. | Connects the “admissibility” idea to calibration and decision-making. | Uncalibrated kernel; logistic/gradient-boosting baselines; no label leakage. |

**Priority:** H1–H3 are the best first experiments because they use existing
modules, can be run on a single asset/timeframe, and have clear baselines.
H4–H5 need multi-asset data and more infrastructure. H6 requires a defined
target/label and should follow H1–H3.

**UNKNOWN:** Whether any of these hypotheses is true in real markets. The current
evidence is synthetic/unit-test evidence only.

---

## 9. Initial experiments and implementation candidates

### 9.1 Implemented and verified

- Data: synthetic OHLCV, cleaning/audit, CSV round-trip, fake-exchange pagination
  and validation.
- Features: 12 causal features, warm-up 22, execution lag, train-only scaler,
  finiteness/degenerate cases.
- Geometry: eigenvalue ordering, trace consistency, participation/effective rank,
  condition number, rotation invariance, constant/low-sample cases.
- Dynamics: logistic/Lorenz/noise recovery, determinism, degenerate zero with
  diagnostic, short/nonfinite errors, Benettin QR for a known linear map.
- Topology: circle H1, two-cluster H0, constant cloud, known persistence entropy,
  rotation/translation invariance, diagram distances, invalid inputs.
- RMT: MP density/CDF integration/support, KS test on pure noise, spiked
  covariance detection/denoising, correlation matrix, participation ratio,
  spectral summary.
- Information theory: entropy values, MI independence/identity/Gaussian formula,
  CMI correlated/independent/common-cause, directional transfer entropy, Gaussian
  formula.
- Validation: bootstrap, block bootstrap, permutation tests, BH/Holm, phase
  surrogate variance/autocorrelation, surrogate detection of a fixed-phase
  sinusoid, mean preservation.
- Evaluation: chronological splits, walk-forward/gap, classification/regression
  metrics, turnover/costs, rolling covariance, ATR/realized-vol/PCA baselines,
  walk-forward ridge evaluation.
- Regimes: 15-feature names, regime series causality, distance/score, calibrator
  monotonicity/boundedness, constant dynamics zero/flag.

### 9.2 Experiment template

For each hypothesis:

1. **Question:** what incremental out-of-sample information is claimed?
2. **Target:** e.g. next-bar realized volatility, forward volatility, transition
   label, drawdown flag, or strategy net return. Define it before looking at
   results.
3. **Data:** explicit asset, timeframe, date range, frequencies, and data-quality
   report; no survivorship/lookahead.
4. **Features:** causal features plus the candidate measurement; all scalers fit
   on training data only; execution lag explicit.
5. **Splits:** chronological train/validation/test; walk-forward with gap/purging;
   no shuffling across time.
6. **Baselines:** ATR, realized volatility, rolling covariance, PCA, HMM (if
   implemented/available), conventional trend/volatility regimes, and a
   no-candidate model.
7. **Metrics:** regression (MAE/RMSE/R²/Spearman), classification (precision/recall/
   F1/AUC/log loss/Brier), trading (net return, turnover, costs, drawdown,
   Sharpe/Sortino with realistic assumptions), and incremental metrics (e.g.
   ΔR², ΔAUC, net-of-cost improvement).
8. **Uncertainty:** block bootstrap/permutation/surrogate nulls; report confidence
   intervals and multiple-testing correction.
9. **Ablations:** candidate alone, candidate+baseline, baseline alone, shuffled
   candidate, wrong-window/lag controls.
10. **Sensitivity:** window lengths, embedding dimension/delay, topology `maxdim`,
    binning, estimator parameters, asset/timeframe.
11. **Conclusion:** state FACT/INFERENCE/HYPOTHESIS/UNKNOWN; do not claim
    superiority without OOS evidence.

### 9.3 Immediate next candidates

- Add an experiment runner/CLI that takes a config and writes reproducible
  results (metrics, folds, artifacts, seeds).
- Add a real-data audit script (explicit, offline first) and a data-cache/CSV
  pipeline; do not scrape or trade automatically.
- Implement/adapt an HMM baseline and a PCA/rolling-covariance baseline; document
  any optional dependency.
- Run H1 (geometry → future realized volatility) and H2 (Lyapunov → volatility)
  on a single asset/timeframe with walk-forward and ablations.
- Add persistence landscapes/images and a proper extended bottleneck distance if
  essential classes matter.
- Add RQA, spectral clustering, and a proper Fisher-information/natural-gradient
  module only after the core measurements are validated.

---

## 10. Testing and validation strategy

### 10.1 Current suite

**FACT:** `python3 -m pytest -q` reports **67 passed, 8 warnings in 7.40s** on the
current tree. The warnings come from persim when diagrams contain essential
classes; the distance helpers ignore infinite death times (documented). The suite
uses synthetic data, deterministic seeds, fake exchanges, and no network/credentials.

Coverage includes:

- Known analytic values and invariants (entropy, Gaussian MI, MP density/CDF,
  QR exponents, geometry trace/rotation, persistence entropy).
- Degenerate inputs (constant clouds/series, low sample counts, non-finite values,
  short inputs) with clear zero/flag/raise behavior.
- Causality/leakage (future data does not alter past features/regime states;
  train-only scalers; chronological splits; walk-forward gaps).
- Statistical utilities (bootstrap/permutation/surrogates/BH/Holm) with known
  adjustments and directional TE/CMI tests.
- Evaluation metrics and turnover/costs; ATR/realized-vol/PCA baselines; walk-forward
  ridge evaluation.
- Regime feature names/causality, heuristic score bounds, calibrator monotonicity.

### 10.2 Validation protocol

- **Unit:** synthetic exact/known values, invariance, determinism, edge cases.
- **Integration:** regime series causality, evaluation runner, data round-trip.
- **Empirical:** chronological/walk-forward OOS, baselines, ablations, costs,
  block bootstrap, surrogate nulls, multiple testing, sensitivity.
- **Reporting:** FACT/INFERENCE/HYPOTHESIS/UNKNOWN; no in-sample claims as
  discoveries; no heuristic score presented as a calibrated probability.
- **Reproducibility:** frozen configs, seeds, explicit versions, artifact hashes
 /logs where practical, and instructions to rerun.

### 10.3 Known limitations

- No real-market empirical results yet; all current results are synthetic/unit-test.
- No HMM baseline or full trading/backtesting harness yet.
- Diagram distances are finite-persistence-only when essential classes exist.
- Plug-in information estimators are binning/bias-sensitive; kNN/continuous
  estimators and bias correction are future work.
- The new package does not yet include persistence landscapes/images, RQA,
  spectral clustering, or a full Fisher-information/natural-gradient implementation.
- `ccxt` live ingestion is not exercised in tests; data quality must be audited
  before real experiments.

---

## 11. Prioritized implementation roadmap

### P0 — Stabilize and establish empirical footing

1. Commit the new package/tests/report locally (no push/rewrite).
2. Add a reproducible experiment runner and artifact logging; freeze configs/seeds.
3. Add a real-data audit/cache pipeline (offline first; explicit authorization for
   network access).
4. Implement/adapt baselines: HMM, PCA/rolling covariance, ATR/realized volatility,
   and a no-candidate model.
5. Run H1 and H2 with walk-forward, ablations, block bootstrap, and multiple
   testing. Gate: report OOS incremental metrics and uncertainty, not just
   in-sample fit.
6. Add leakage/purging/embargo tests and a data-quality gate.

Exit criteria: a reproducible OOS report with clear nulls and no leakage; any
predictive claim is conditional and uncertainty-quantified.

### P1 — Deepen the strongest domains

1. H3: topology descriptors → transitions/drawdown, with `maxdim`/metric
   sensitivity and persistence landscape/image summaries.
2. H4: multi-asset covariance forecasting/risk with MP/denoising vs shrinkage/sample
   covariance.
3. H5: multi-asset transfer entropy/CMI with surrogate nulls and causal synthetic
   benchmarks.
4. H6: define a transition-risk label, calibrate admissibility with OOS labels, and
   compare to simple classifiers.
5. Add extended bottleneck/Wasserstein handling for essential classes or document
   the restriction prominently.

Exit criteria: independent replication across assets/timeframes; ablations show
incremental value; no unexplained composite scores.

### P2 — Original intersections and mathematical depth

1. RMT + persistent homology: spectral/topological descriptors of cross-asset
   dependence; test incremental information.
2. Information geometry + regime transitions: a properly specified statistical
   model/Fisher metric, not eigenvalue variance; natural gradients only if a
   modeling objective justifies them.
3. Nonlinear dynamics + information theory: recurrence/transfer entropy/entropy
   production with explicit null models.
4. Manifold learning + stochastic processes: validate embeddings for stability,
   leakage, and predictive value; avoid treating embeddings as ground truth.
5. Persistence landscapes/images, RQA, spectral clustering, and a full
   Fisher-information/natural-gradient module.

Exit criteria: literature-grounded novelty claim, synthetic benchmarks, then OOS
comparison; no complexity without measured information gain.

### P3 — Research program and documentation

1. Literature review per domain and per intersection; maintain a research backlog
   with hypothesis, novelty, expected information gain, complexity, validation
   needs, status.
2. Notebooks/scripts for reproducible experiments; documentation of mathematical
   definitions, assumptions, and limitations.
3. Independent replication and adversarial review of claims.
4. Long-term: risk-assessment research only; no live trading/execution without a
   separate, explicit authorization and controls.

---

## 12. Test baseline, Git state, and next execution sequence

### 12.1 Baseline

**FACT**

- Before new tests: `pytest -q` reported “no tests ran” (exit 5); the original
  prototype could not run until `ripser` was installed (`ModuleNotFoundError`).
- After installing `ripser`/`persim`, the prototype imports and can be exercised
  locally; it still has no test suite and no evaluation.
- The original prototype was not modified. The new `sa/` package and tests are
  additive.

**FACT (after work)**

- `python3 -m compileall -q sa tests` passes.
- `python3 -m pytest -q`: **67 passed, 8 warnings in ~8s** (last full run
  8.11s; timing varies by machine load).
- `import sa` works; version `0.1.0`; 70 public exports.
- The quick-start snippet in `README.md` runs and produces a `(378, 15)` regime
  matrix for 500 synthetic rows with a 100-bar window.
- The ATR fix and the `fetch_ohlcv`/CSV index fixes are covered by tests.

### 12.2 Git state

**FACT**

- Branch `main`; origin is the repository URL.
- Audit-start commits: `b3d64ca`, `217c3b8`.
- New files were uncommitted at audit start; they are committed locally as
  `5892d43` (“Add SA research package, tests, and reconnaissance audit”). The
  working tree is clean. No push, force-push, history rewrite, or deletion was
  done.
- The original `structural_admissibility.py` remains intact.

### 12.3 Recommended next execution sequence

1. **Commit** the verified additive work locally with a clear message; verify
   `git status` and the diff.
2. **Add the experiment runner** and a config-driven walk-forward harness; test it
   on synthetic data before real data.
3. **Audit real data** explicitly (source, range, gaps, duplicates, timestamps,
   corporate actions/splits if applicable) and store a quality report. Do not
   proceed to predictive claims without it.
4. **Run H1/H2** with the experiment template; include baselines, ablations,
   costs/uncertainty, and sensitivity. Gate on OOS incremental evidence.
5. **Add H3/H4/H5** only after the core protocol is stable; use multi-asset data
   and explicit null models.
6. **Report** results in the FACT/INFERENCE/HYPOTHESIS/UNKNOWN format; update the
   roadmap and research backlog based on evidence.
7. **Only then** consider a calibrated admissibility/decision model, with a
   separate explicit authorization for any live or transactional use.

**Bottom line:** The original prototype is a useful sketch but not a defensible
mathematical foundation. The new `sa/` package provides corrected, independently
testable primitives and a validation scaffold. The next decisive step is
out-of-sample empirical research against strong baselines—not more sophisticated
labels or composite scores.