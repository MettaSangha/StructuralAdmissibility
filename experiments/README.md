# H1–H3 experiment runner and analysis

This directory implements the pre-registered H1–H3 experiment described in
`docs/EXPERIMENT_PROTOCOL.md`. It is a **plumbing and estimation harness**, not
a trading system. It uses no network, credentials, live trading, or execution.

The runner is config-driven and deterministic. The analysis boundary is
pluggable; the default implementation is `experiments.analysis`, which uses
causal feature builders in `experiments/features.py`, leakage-safe baselines in
`experiments/baselines.py`, and the package measurements in `sa/`.

## Quick start

```bash
# Validate the shipped configs and the analysis boundary.
python3 -m experiments.runner --validate-config --config configs/h1.json

# Dry run: resolve data, compute run id, and print the plan without writing.
python3 -m experiments.runner --config configs/h1.json \
  --analysis-module experiments.analysis --dry-run

# Full H1 run (writes outputs/<run_id>/).
python3 -m experiments.runner --config configs/h1.json \
  --analysis-module experiments.analysis

# Synthetic plumbing self-test (not a research result).
python3 -m experiments.runner --self-test
```

Run from the repository root so that `sa`, `experiments`, and the canonical
data path resolve. The runner writes to `outputs/<run_id>/`; `outputs/` is
gitignored. Use `--overwrite` only when deliberately replacing a run with the
same run id.

## CLI

| Flag | Meaning |
| --- | --- |
| `--config PATH` | JSON config (`configs/h1.json`, `h2.json`, `h3.json`). |
| `--analysis-module MODULE` | Dotted module or `.py` path exposing `build_dataset` and `run_walk_forward`. Default: `experiments.analysis`. |
| `--output-root PATH` | Override the output root. |
| `--run-id ID` | Diagnostic override; normally derived from config + data hash + git HEAD. |
| `--overwrite` | Replace an existing run directory with the same run id. |
| `--dry-run` | Validate config/data and print the plan without writing. |
| `--validate-config` | Validate and print the effective config. |
| `--self-test` | Synthetic CLI/artifact/determinism/error-path test (23 checks). |
| `--fixture-analysis MODULE` | Analysis module used by `--self-test`. |
| `--deviation TEXT` | Record a post-hoc deviation in the effective config. |
| `--determinism-check` | Run twice in temporary directories and compare artifacts. |

Exit codes: `0` success, `2` config/output error, `3` analysis-boundary error,
`4` data error, `70` internal/run failure. A failed run writes a
`run_manifest.json` with the error and does not claim a result.

## Config schema

All shipped configs use schema version `1.0`. Key sections:

- `run`: name, hypothesis (`H1`/`H2`/`H3`), seed, output root.
- `data`: canonical CSV path, required OHLCV columns, bar frequency, minimum
  rows, cleaning/synthetic allowances. The runner does not fetch data.
- `target`: regression `rv24_log` (24h forward log realized variance),
  classification `high_vol` (train-fold 80th percentile), and the optional
  exploratory `regime_transition` secondary target.
- `features`: volatility/volume windows and lag for the causal baseline frame.
- `measurement.families`: enabled H1/H2/H3 families with windows, dimensions,
  delay, saturation drop, maxdim, and stride. Disabled families are ignored.
  The primary H1 windows are 256/512/1024 hours; H2 uses 1000/2000 hours and
  dimensions 2/3; H3 uses 500/1000-hour point clouds with maxdim 1.
- `models`: candidate names, baseline names (`atr`, `realized_vol`, `pca`,
  `hmm`, `no_candidate`), ridge alpha, logistic C/max_iter, and HMM settings.
  The candidate always adds its family features to the same baseline feature
  set used by `no_candidate`.
- `split`: initial train start/end, 6-month refit/test interval, 24-hour gap,
  minimum rows, and short-initial-train policy. The analysis constructs
  expanding-window folds and enforces the gap.
- `metrics`: primary metric per hypothesis (`dr2` for H1/H2, `dauc` for H3),
  regression/classification metrics, incremental metrics, practical-effect
  thresholds, event counts, and minimum events.
- `inference`: bootstrap/permutation replications, block length in hours
  (120 = 5 daily samples; 480 = 20 daily samples), alpha, power beta, and the
  BH hypotheses. The runner uses 120 hours in the shipped configs.
- `controls`: shuffled-candidate and wrong-window controls, optional
  future-perturbation hook, and minimum control rows.
- `artifacts`: CSV/parquet predictions and which artifacts to write.

The analysis returns a dataset with `frame` (timestamp-indexed), explicit
`feature_columns`, `target_columns` (logical target to frame column), and
`metadata` (candidate/baseline column lists, sample stride, horizon, data
range). It returns predictions with columns
`timestamp, fold, model, target, prediction, y_true, status, threshold` plus
`metadata.folds`, `metadata.skipped_folds`, and `skipped_folds`. Every model
must cover identical out-of-sample rows for a target; the runner enforces this.

## Analysis boundary

```python
def build_dataset(df, config) -> dict:
    # df: canonical OHLCV DataFrame (timestamp column or UTC DatetimeIndex)
    # returns: {"frame": DataFrame, "feature_columns": [...],
    #           "target_columns": {...}, "metadata": {...}}

def run_walk_forward(dataset, config) -> dict:
    # returns: {"predictions": DataFrame, "metadata": {...},
    #           "skipped_folds": [...]}
```

`experiments/analysis.py` implements this boundary. It fits PCA/HMM,
imputation, scaling, and classification thresholds on training folds only;
candidate features are causal (a value at `t` uses data through `t`); and all
targets are forward-looking but never used as features. The runner adds
integrity checks for fold chronology/gaps, row-set consistency, duplicate
keys, numeric/timestamp coercion, and missing models/targets.

## Determinism and self-test

- Fixed seeds: run seed for bootstrap, seed+1 for permutation, seed+2 for
  controls. HMM/random_state and model fitting use the run seed.
- Causal family features are cached under `data/cache/features/` keyed by the
  data SHA-256, sample stride, and enabled family configuration; H2 Lyapunov
  combos and H3 persistence windows are additionally cached per component. The
  cache is a derived artifact, is gitignored, and is ignored when its
  key/index/columns do not match; delete it to force recomputation. The cache
  stores features, not results.
- The runner writes a run id from the effective config, canonical data SHA-256,
  and git HEAD. It records package versions, code paths, seeds, data manifest,
  artifact hashes, and warnings in `run_manifest.json`.
- `--self-test` validates the three configs, runs the synthetic fixture twice,
  checks the same run id, compares predictions/metrics/config/data manifests,
  verifies required artifacts and control/deferred entries, and exercises
  missing-config, invalid-config, missing-data, missing-analysis, and
  existing-output error paths. The latest run passes 23/23 checks.
- The synthetic fixture reuses the real analysis boundary. It is plumbing only
  and must not be cited as a research result.
- Two real runs can differ at ~1e-13 in predictions due to BLAS/threading
  non-determinism. The self-test documents this as a numerical exception within
  a 1e-9 tolerance; bitwise determinism is expected when thread counts are
  fixed. The runner records warnings and numerical notes rather than hiding
  them.

## Current status

- Data: Binance.US BTC/USDT 1h, 2019-09-23T08:00Z through 2026-12-26T05:00Z,
  63,568 rows; see `data/MANIFEST.json` and `data/BINANCE_US_AUDIT.md`.
- H1: runner end-to-end verified on the full data with a short-split smoke
  config; per-fold summary shows no meaningful incremental ΔR²/ΔAUC (median
  ≈ 0), while the pooled ΔR² is inflated by one unstable fold. Final full-config
  H1 artifacts are generated by the command above.
- H2/H3: analysis paths are implemented and smoke-tested; full runs use the
  shipped configs. H2 is compute-heavy (four Lyapunov window/dimension
  combinations); H3 computes persistence descriptors for two windows.
- This README does not report a hypothesis verdict. Read `metrics.json`,
  `controls.json`, and `docs/EXPERIMENTAL_VALIDATION.md` from the stored run
  artifacts.

## Files

- `runner.py` — config loading/validation, execution, integrity, metrics,
  controls, acceptance, artifacts, self-test.
- `analysis.py` — dataset assembly, fold construction, baseline fitting,
  model training, prediction rows.
- `features.py` — H1 covariance geometry, H2 Lyapunov, H3 persistence features.
- `baselines.py` — ATR/RV/PCA/HMM baselines, train-only fitting, causal HMM
  filter, documented heuristic fallback.
- `fixtures/self_test_analysis.py` — synthetic plumbing fixture (real analysis
  boundary, not a result).
- `../configs/h1.json`, `h2.json`, `h3.json` — pre-registered configs.