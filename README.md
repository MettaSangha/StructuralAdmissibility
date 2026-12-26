# StructuralAdmissibility

Independent quantitative research platform for studying market structure through
differential geometry, nonlinear dynamics, topological data analysis, random matrix
theory, and information theory.

This is a research laboratory, not a trading bot. The repository deliberately does
not present heuristic scores as probabilities and does not claim predictive
superiority without out-of-sample evidence.

## Status

- The original single-file prototype is preserved as `structural_admissibility.py`
  for reference and is not the active implementation.
- The active implementation is the `sa/` package, with independently testable
  modules for data validation, causal features, covariance geometry, Lyapunov
  estimation, persistent homology, random-matrix diagnostics, information theory,
  validation/surrogates, walk-forward evaluation, and regime/admissibility
  research.
- Test baseline: `67 passed` with `python3 -m pytest -q` (Python 3.14, NumPy 2.4,
  pandas 3.0, SciPy 1.17, scikit-learn 1.8, ripser 0.7, persim).
- No network access or credentials are required for the test suite. Synthetic data
  is used for unit tests.

## Install and test

```bash
python3 -m pip install -r requirements.txt
python3 -m pip install -e ".[dev]"
python3 -m pytest -q
```

`ccxt` is optional and is only needed for live exchange data ingestion.

## Quick start

```python
import numpy as np
import sa

df = sa.synthetic_ohlcv(500, seed=0)
X = sa.build_features(df, vol_window=20, volume_window=20)
dynamics = np.log(df["close"]).diff().reindex(X.index)

rs = sa.compute_regime_series(X, dynamics, window=100)
print(rs.features.shape)  # (n_states, 15) with the default geometry/dynamics/topology blocks

# A local covariance-geometry summary (not a Fisher-Rao curvature).
G = sa.local_covariance_geometry(X.iloc[-200:].to_numpy())
print(G.eigenvalues)
print(G.participation_ratio, G.effective_rank, G.condition_number)

# Lyapunov estimate on a delay embedding (median statistic, saturation-aware).
est = sa.estimate_max_lyapunov_series(X["log_return"].to_numpy(), dimension=2)
print(est.exponent, est.sufficient)

# Persistent homology and a correctly named persistence-entropy summary.
diagrams = sa.persistent_homology(X.iloc[-200:].to_numpy(), maxdim=1)
features = sa.topology_features(X.iloc[-200:].to_numpy(), maxdim=1)
print(features.shape)
```

## Layout

```text
sa/
  config.py                 frozen dataclass configurations
  data.py                   OHLCV cleaning/audit, synthetic data, CSV and exchange fetch
  features.py               causal OHLCV features and train-only scaling
  geometry.py               local covariance eigenvalues and spectral summaries
  dynamics.py               Takens embedding, Rosenstein, Benettin QR, diagnostics
  topology.py               Ripser persistent homology, persistence entropy, distances
  random_matrix_theory.py   Marchenko-Pastur, spiked covariance, denoising, KS tests
  information_theory.py     entropy, mutual information, CMI, transfer entropy
  validation.py             bootstrap, permutation, surrogates, BH/Holm
  evaluation.py             chronological splits, walk-forward, metrics, baselines
  regimes.py                regime feature vectors, space, heuristic admissibility, calibration
  measurements.py           measurement records and bootstrap CIs
tests/                      synthetic, deterministic, invariance, and validation tests
docs/RECON_AUDIT.md         reconnaissance and mathematical audit
```

## Core mathematical distinctions

- **Fisher-Rao geometry** is a Riemannian metric on a statistical manifold. The
  prototype's `np.var(eigvals(covariance))` is a scale-dependent eigenvalue
  dispersion, not a Fisher-Rao curvature. `sa.geometry` labels it as covariance
  geometry.
- **A Lyapunov exponent** is an asymptotic divergence rate of nearby trajectories.
  The prototype's mean log distance to a fixed horizon is not a Lyapunov exponent;
  `sa.dynamics` uses delay embeddings, neighbor statistics, saturation, and
  diagnostics, and validates against known maps.
- **Persistent homology** produces persistence diagrams. **Persistence entropy**
  is a functional of diagram lifetimes. **Topological entropy** is a dynamical
  invariant. The prototype's `compute_topological_entropy` is persistence entropy;
  `sa.topology` uses the correct names and computes homology on the supplied point
  cloud rather than an implicit spectral embedding.
- **Heuristic admissibility** is not a calibrated probability. `sa.regimes`
  provides an explicitly heuristic Gaussian-kernel score and a separate
  `AdmissibilityCalibrator` that requires labels and out-of-sample calibration.

## Safety and scope

- Standalone project. Do not integrate with APEX, PIOS, or unrelated repositories.
- No live trading, order execution, or financial transactions.
- No credentials, private configuration, or secrets are stored or printed.
- No force-push, history rewrite, or deletion of research artifacts.
- Keep real-data experiments explicitly separated from synthetic unit tests, and
  report out-of-sample evidence before making predictive claims.