"""Walk-forward experiment analysis for H1-H3.

This module is the pluggable analysis boundary used by ``experiments/runner.py``.
It owns feature assembly, fold construction, baseline fitting, model training,
and prediction rows.  The runner owns configuration, integrity checks,
inference, artifacts, and acceptance logic.

All transformations that learn parameters (PCA, HMM, imputation, scaling,
thresholds) are fit on training folds only.  Candidate features are causal:
a value at time ``t`` uses data through ``t``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

from experiments.baselines import BaselineFitted, baseline_features, causal_feature_frame, fit_baselines
from experiments.features import (
    h1_geometry_features,
    h2_lyapunov_features,
    h3_persistence_features,
)

OHLCV = ("open", "high", "low", "close", "volume")
BASELINE_COLUMNS = [
    "log_atr_close",
    "log_rv24_past",
    "log_rv24_past_l1",
    "log_rv24_past_l2",
    "log_rv24_past_l3",
    "pca_pc1",
    "pca_pc2",
    "pca_pc3",
    "pca_recon_err",
    "log_pca_recon_err",
    "hmm_high_prob",
]
MODEL_FEATURE_SETS = {
    "atr": ["log_atr_close"],
    "realized_vol": [
        "log_rv24_past",
        "log_rv24_past_l1",
        "log_rv24_past_l2",
        "log_rv24_past_l3",
    ],
    "pca": ["pca_pc1", "pca_pc2", "pca_pc3", "log_pca_recon_err"],
    "hmm": ["hmm_high_prob", "log_atr_close", "log_rv24_past"],
    "no_candidate": list(BASELINE_COLUMNS),
}


# ---------------------------------------------------------------------------
# Data assembly
# ---------------------------------------------------------------------------


def _prepare_full(df: pd.DataFrame, config: Mapping[str, Any]) -> pd.DataFrame:
    """Return a UTC DatetimeIndex OHLCV frame, rejecting dirty inputs."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("build_dataset expects a pandas DataFrame")
    out = df.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
        if out["timestamp"].isna().any():
            raise ValueError("data contains invalid timestamps")
        out = out.set_index("timestamp")
    if not isinstance(out.index, pd.DatetimeIndex):
        raise ValueError("data must be indexed by timestamp or contain a timestamp column")
    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC")
    else:
        out.index = out.index.tz_convert("UTC")

    required = list(config.get("data", {}).get("required_columns", [*OHLCV, "timestamp"]))
    if "timestamp" not in out.columns:
        required = [c for c in required if c != "timestamp"]
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"data is missing required columns: {missing}")

    for col in OHLCV:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if not bool(config.get("data", {}).get("allow_cleaning", False)):
        bad = out[list(OHLCV)].isna().any()
        if bad.any():
            raise ValueError(f"data contains missing OHLCV values: {list(bad[bad].index)}")
    if out.index.has_duplicates:
        out = out[~out.index.duplicated(keep="last")]
    out = out.sort_index()
    if len(out) < int(config.get("data", {}).get("min_rows", 1)):
        raise ValueError(
            f"data has {len(out)} rows, below the configured minimum "
            f"{config.get('data', {}).get('min_rows', 1)}"
        )
    return out


def _add_forward_targets(full: pd.DataFrame, horizon_hours: int) -> None:
    """Add trailing/forward 24h realized-variance columns in place."""

    horizon = int(horizon_hours)
    if horizon <= 0:
        raise ValueError("horizon_hours must be positive")
    squared = full["log_return"].to_numpy(dtype=float) ** 2
    forward = (
        pd.Series(squared, index=full.index)
        .shift(-1)
        .rolling(horizon, min_periods=horizon)
        .sum()
    )
    full["rv24_forward"] = forward.to_numpy(dtype=float)
    full["rv24_forward_log"] = np.log(full["rv24_forward"].clip(lower=1e-300).to_numpy(dtype=float))


def _family_features(
    full: pd.DataFrame,
    sample_index: pd.DatetimeIndex,
    family: str,
    family_config: Mapping[str, Any],
) -> pd.DataFrame:
    family = str(family).lower()
    if family == "h1_geometry":
        return h1_geometry_features(
            full,
            sample_index,
            windows=tuple(family_config.get("windows", (256, 512, 1024))),
        )
    if family == "h2_lyapunov":
        return h2_lyapunov_features(
            full,
            sample_index,
            windows=tuple(family_config.get("windows", (1000, 2000))),
            dimensions=tuple(family_config.get("dimensions", (2, 3))),
            delay=int(family_config.get("delay", 1)),
            saturation_drop=float(family_config.get("saturation_drop", 0.90)),
        )
    if family == "h3_persistence":
        return h3_persistence_features(
            full,
            sample_index,
            windows=tuple(family_config.get("windows", (500, 1000))),
            maxdim=int(family_config.get("maxdim", 1)),
        )
    raise ValueError(f"unknown measurement family: {family!r}")


FEATURE_CACHE_VERSION = "1"


def _data_signature(full: pd.DataFrame) -> str:
    """Stable hash of the canonical OHLCV columns and index."""
    ohlcv = ["open", "high", "low", "close", "volume"]
    values = pd.util.hash_pandas_object(full[ohlcv], index=True).values.tobytes()
    return hashlib.sha256(values).hexdigest()


def _family_config_payload(config: Mapping[str, Any], name: str, family_config: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "stride_hours": int(config["measurement"]["stride_hours"]),
        "family": str(name),
        "config": dict(family_config),
    }


def _family_cache_paths(
    config: Mapping[str, Any], full: pd.DataFrame, name: str, family_config: Mapping[str, Any]
) -> tuple[Path, str]:
    payload = {
        "version": FEATURE_CACHE_VERSION,
        "data_sha": _data_signature(full),
        "family": _family_config_payload(config, name, family_config),
    }
    key = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    path = Path(__file__).resolve().parents[1] / "data/cache/features" / f"{key}.pkl"
    return path, key


def _load_family_cache(
    path: Path, full: pd.DataFrame, stride: int, sample_index: pd.DatetimeIndex
) -> tuple[pd.DataFrame, list[str]] | None:
    if not path.exists():
        return None
    try:
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        if payload.get("version") != FEATURE_CACHE_VERSION:
            return None
        if payload.get("data_sha") != _data_signature(full):
            return None
        if int(payload.get("sample_stride", -1)) != int(stride):
            return None
        fam_features = payload["family_full"]
        if not fam_features.index.equals(sample_index):
            return None
        return fam_features, list(payload["candidate_columns"])
    except (OSError, KeyError, pickle.PickleError, ValueError, TypeError):
        return None


def _write_family_cache(
    path: Path,
    full: pd.DataFrame,
    stride: int,
    family_full: pd.DataFrame,
    candidate_columns: Sequence[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": FEATURE_CACHE_VERSION,
        "data_sha": _data_signature(full),
        "sample_stride": int(stride),
        "family_full": family_full,
        "candidate_columns": list(candidate_columns),
    }
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def build_dataset(df: pd.DataFrame, config: Mapping[str, Any]) -> dict[str, Any]:
    """Build the full hourly frame and attach causal family features.

    The returned frame is indexed by timestamp.  ``is_sample`` marks the
    non-overlapping 24-hour evaluation grid.  Family features are computed at
    those sample times and are NaN elsewhere.  The runner passes this frame to
    ``run_walk_forward``; the analysis selects sample rows for model training
    and prediction.
    """

    full = _prepare_full(df, config)
    from experiments.baselines import causal_feature_frame

    full = causal_feature_frame(full)
    horizon = int(config["target"]["regression"]["horizon_hours"])
    _add_forward_targets(full, horizon)

    stride = int(config["measurement"]["stride_hours"])
    if stride <= 0:
        raise ValueError("measurement.stride_hours must be positive")
    sample_index = full.index[::stride]

    family_full = pd.DataFrame(index=full.index)
    candidate_columns: dict[str, list[str]] = {}
    cache_entries: list[dict[str, Any]] = []
    for name, family_config in config.get("measurement", {}).get("families", {}).items():
        if not bool(family_config.get("enabled", False)):
            continue
        path, key = _family_cache_paths(config, full, name, family_config)
        cached = _load_family_cache(path, full, stride, sample_index)
        if cached is not None:
            fam_features, columns = cached
            family_full.loc[sample_index, columns] = fam_features.to_numpy(dtype=float)
            candidate_columns[str(name)] = columns
            cache_entries.append(
                {"family": str(name), "path": str(path), "key": key, "hit": True}
            )
        else:
            features = _family_features(full, sample_index, name, family_config)
            family_full.loc[sample_index, features.columns] = features.to_numpy(dtype=float)
            candidate_columns[str(name)] = list(features.columns)
            _write_family_cache(path, full, stride, features, list(features.columns))
            cache_entries.append(
                {"family": str(name), "path": str(path), "key": key, "hit": False}
            )

    full["is_sample"] = False
    full.loc[sample_index, "is_sample"] = True
    full = full.join(family_full, how="left")

    target_columns = {
        "rv24_log": "rv24_forward_log",
        "high_vol": "rv24_forward",
    }
    secondary = config.get("target", {}).get("secondary", {})
    if bool(secondary.get("enabled", False)):
        target_columns["regime_transition"] = "rv24_forward"

    excluded = {"is_sample", "rv24_forward", "rv24_forward_log"}
    feature_columns = [c for c in full.columns if c not in excluded]

    metadata = {
        "n_rows": int(len(full)),
        "n_samples": int(len(sample_index)),
        "sample_stride_hours": stride,
        "horizon_hours": horizon,
        "data_start": str(full.index.min()),
        "data_end": str(full.index.max()),
        "candidate_columns": candidate_columns,
        "feature_cache": cache_entries,
        "baseline_columns": list(BASELINE_COLUMNS),
        "model_feature_sets": {k: list(v) for k, v in MODEL_FEATURE_SETS.items()},
        "target_columns": dict(target_columns),
    }
    return {
        "frame": full,
        "feature_columns": feature_columns,
        "target_columns": target_columns,
        "metadata": metadata,
    }


# ---------------------------------------------------------------------------
# Fold construction
# ---------------------------------------------------------------------------


def _utc(ts: Any) -> pd.Timestamp:
    out = pd.Timestamp(ts)
    if out.tzinfo is None:
        return out.tz_localize("UTC")
    return out.tz_convert("UTC")


def _fold_specs(
    data_index: pd.DatetimeIndex,
    sample_index: pd.DatetimeIndex,
    config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    split = config["split"]
    initial_start = _utc(split["initial_train_start"])
    initial_end = _utc(split["initial_train_end"])
    gap = int(split["gap_hours"])
    interval = pd.DateOffset(months=int(split["test_interval_months"]))
    min_train = int(split["min_train_rows"])
    min_test = int(split["min_test_rows"])
    data_start = min(data_index.min(), sample_index.min())
    data_end = data_index.max()

    specs: list[dict[str, Any]] = []
    fold = 0
    test_start = initial_end + pd.Timedelta(hours=1)
    while test_start < data_end:
        fold += 1
        train_start = max(initial_start, data_start)
        train_end = test_start - pd.Timedelta(hours=gap)
        test_end = test_start + interval
        if test_end > data_end + pd.Timedelta(hours=1):
            test_end = data_end + pd.Timedelta(hours=1)
        train_mask = (sample_index >= train_start) & (sample_index <= train_end)
        test_mask = (sample_index >= test_start) & (sample_index < test_end)
        n_train = int(train_mask.sum())
        n_test = int(test_mask.sum())
        status = "completed" if n_train >= min_train and n_test >= min_test else "skipped"
        specs.append(
            {
                "fold": fold,
                "train_start": str(train_start),
                "train_end": str(train_end),
                "test_start": str(test_start),
                "test_end": str(test_end),
                "n_train": n_train,
                "n_test": n_test,
                "status": status,
                "reason": None
                if status == "completed"
                else f"insufficient rows (train={n_train}<{min_train}, test={n_test}<{min_test})",
            }
        )
        if test_end >= data_end + pd.Timedelta(hours=1):
            break
        test_start = test_end
    return specs


# ---------------------------------------------------------------------------
# Model fitting
# ---------------------------------------------------------------------------


class _Preprocessor:
    """Train-only median imputation, mean centering, and scaling."""

    def __init__(self, train: np.ndarray):
        arr = np.asarray(train, dtype=float)
        if arr.ndim != 2 or arr.size == 0:
            raise ValueError("training matrix must be non-empty and two-dimensional")
        with np.errstate(invalid="ignore"):
            median = np.nanmedian(arr, axis=0)
        median = np.where(np.isfinite(median), median, 0.0)
        imputed = np.where(np.isfinite(arr), arr, median)
        mean = imputed.mean(axis=0)
        scale = imputed.std(axis=0)
        scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
        self.median = median
        self.mean = mean
        self.scale = scale

    def transform(self, values: np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=float)
        imputed = np.where(np.isfinite(arr), arr, self.median)
        z = (imputed - self.mean) / self.scale
        return np.where(np.isfinite(z), z, 0.0)


def _model_columns(model: str, candidate_columns: Mapping[str, Sequence[str]]) -> list[str]:
    model = str(model)
    if model == "no_candidate":
        return list(BASELINE_COLUMNS)
    if model in MODEL_FEATURE_SETS:
        return list(MODEL_FEATURE_SETS[model])
    if model in candidate_columns:
        return list(BASELINE_COLUMNS) + list(candidate_columns[model])
    raise ValueError(f"unknown model: {model!r}")


def _fit_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    *,
    model_name: str,
    target_kind: str,
    config: Mapping[str, Any],
) -> np.ndarray:
    if x_train.shape[1] != x_test.shape[1]:
        raise ValueError("train/test feature width mismatch")
    if not np.isfinite(y_train).all():
        raise ValueError("training targets contain non-finite values")
    if x_train.shape[0] < 10 or x_test.shape[0] < 1:
        raise ValueError("insufficient rows for model fit")
    pre = _Preprocessor(x_train)
    z_train = pre.transform(x_train)
    z_test = pre.transform(x_test)

    if target_kind == "regression":
        alpha = float(config["models"]["regularizer"].get("alpha", 1.0))
        model = Ridge(alpha=alpha)
        model.fit(z_train, y_train)
        return np.asarray(model.predict(z_test), dtype=float)

    if target_kind == "classification":
        if np.unique(y_train).size < 2:
            raise ValueError("training target has a single class")
        classifier = config["models"].get("classifier", {})
        C = float(classifier.get("C", 1.0))
        max_iter = int(classifier.get("max_iter", 1000))
        model = LogisticRegression(C=C, max_iter=max_iter, solver="lbfgs")
        model.fit(z_train, y_train.astype(int))
        return np.asarray(model.predict_proba(z_test)[:, 1], dtype=float)

    raise ValueError(f"unknown target kind: {target_kind!r}")


def _target_arrays(
    sample: pd.DataFrame,
    target: str,
    train_sample: pd.DataFrame,
    test_sample: pd.DataFrame,
    config: Mapping[str, Any],
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (kind, y_train, y_test, train_valid, test_valid)."""

    horizon = int(config["target"]["regression"]["horizon_hours"])
    if target == "rv24_log":
        kind = "regression"
        col = "rv24_forward_log"
        y_train_all = train_sample[col].to_numpy(dtype=float)
        y_test_all = test_sample[col].to_numpy(dtype=float)
        train_valid = np.isfinite(y_train_all) & (
            train_sample.index + pd.Timedelta(hours=horizon) <= pd.Timestamp(train_sample.index.max())
        )
        # The end bound is supplied by the caller through the fold's train_end;
        # this helper only drops rows without a forward target.
        test_valid = np.isfinite(y_test_all)
        return kind, y_train_all, y_test_all, train_valid, test_valid

    if target == "high_vol":
        kind = "classification"
        quantile = float(config["target"]["classification"]["quantile"])
        train_raw = train_sample["rv24_forward"].to_numpy(dtype=float)
        test_raw = test_sample["rv24_forward"].to_numpy(dtype=float)
        finite_train = np.isfinite(train_raw)
        if not finite_train.any():
            raise ValueError("no finite training volatility targets")
        threshold = float(np.quantile(train_raw[finite_train], quantile))
        y_train_all = (train_raw >= threshold).astype(int)
        y_test_all = (test_raw >= threshold).astype(int)
        train_valid = np.isfinite(train_raw)
        test_valid = np.isfinite(test_raw)
        return kind, y_train_all, y_test_all, train_valid, test_valid

    if target == "regime_transition":
        kind = "classification"
        median = float(train_sample["rv24_forward"].median())
        rv = sample["rv24_forward"]
        nxt = rv.shift(-1)
        y_series = pd.Series(np.nan, index=sample.index, dtype=float)
        valid = np.isfinite(rv.to_numpy(dtype=float)) & np.isfinite(nxt.to_numpy(dtype=float))
        y_series.loc[valid] = (
            np.sign(rv.to_numpy(dtype=float)[valid] - median)
            != np.sign(nxt.to_numpy(dtype=float)[valid] - median)
        ).astype(float)
        y_train_all = y_series.reindex(train_sample.index).to_numpy(dtype=float)
        y_test_all = y_series.reindex(test_sample.index).to_numpy(dtype=float)
        train_valid = np.isfinite(y_train_all)
        test_valid = np.isfinite(y_test_all)
        return kind, y_train_all, y_test_all, train_valid, test_valid

    raise ValueError(f"unknown target: {target!r}")


# ---------------------------------------------------------------------------
# Walk-forward execution
# ---------------------------------------------------------------------------


def run_walk_forward(dataset: Mapping[str, Any] | Any, config: Mapping[str, Any]) -> dict[str, Any]:
    """Fit baselines and candidate models fold by fold, returning predictions."""

    if isinstance(dataset, Mapping):
        frame = dataset["frame"]
        metadata = dict(dataset.get("metadata", {}))
    else:
        frame = dataset.frame
        metadata = dict(getattr(dataset, "metadata", {}) or {})

    frame = frame.copy()
    if "is_sample" in frame.columns:
        sample = frame.loc[frame["is_sample"].astype(bool)].copy()
    else:
        sample = frame.copy()
    sample = sample.sort_index()
    if sample.empty:
        raise ValueError("dataset has no sample rows")

    candidate_columns = metadata.get("candidate_columns", {})
    baseline_columns = metadata.get("baseline_columns", list(BASELINE_COLUMNS))
    # Keep the metadata baseline list authoritative but validate that the
    # baseline_features contract columns exist in the full frame.
    missing_baseline = [c for c in BASELINE_COLUMNS if c not in frame.columns]
    if missing_baseline:
        # These are produced by baseline_features(), not the raw frame; the
        # fold-level computation supplies them.
        pass

    candidates = [str(m) for m in config["models"]["candidates"]]
    baselines = [str(m) for m in config["models"]["baselines"]]
    models = candidates + [m for m in baselines if m not in candidates]
    targets = _configured_targets(config)

    specs = _fold_specs(frame.index, sample.index, config)
    rows: list[dict[str, Any]] = []
    fold_records: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    seed = int(config["run"]["seed"])
    hmm_cfg = config["models"].get("hmm", {})
    fold_specs = {int(s["fold"]): s for s in specs}

    for spec in specs:
        fold = int(spec["fold"])
        train_start = _utc(spec["train_start"])
        train_end = _utc(spec["train_end"])
        test_start = _utc(spec["test_start"])
        test_end = _utc(spec["test_end"])
        train_sample = sample.loc[(sample.index >= train_start) & (sample.index <= train_end)]
        test_sample = sample.loc[(sample.index >= test_start) & (sample.index < test_end)]
        if spec["status"] != "completed" or len(train_sample) < int(config["split"]["min_train_rows"]) or len(test_sample) < int(config["split"]["min_test_rows"]):
            skipped.append(
                {
                    "fold": fold,
                    "status": "skipped",
                    "reason": spec.get("reason") or "insufficient rows",
                    "n_train": int(len(train_sample)),
                    "n_test": int(len(test_sample)),
                }
            )
            fold_records.append(spec)
            continue

        train_full = frame.loc[(frame.index >= train_start) & (frame.index <= train_end)]
        if len(train_full) < 2:
            skipped.append({"fold": fold, "status": "skipped", "reason": "too few hourly training rows"})
            fold_records.append(spec)
            continue

        try:
            fitted: BaselineFitted = fit_baselines(
                train_full,
                n_components=int(config["models"].get("pca_components", 3))
                if "pca_components" in config["models"]
                else 3,
                pca_window=256,
                use_hmm=bool(hmm_cfg.get("enabled", True)),
                random_state=seed,
                hmm_cov_type=str(hmm_cfg.get("covariance_type", "full")),
                hmm_n_iter=int(hmm_cfg.get("n_iter", 100)),
            )
            base_all = baseline_features(frame, fitted)
            family_cols = [c for cols in candidate_columns.values() for c in cols]
            if family_cols:
                base_all = base_all.join(frame.loc[:, family_cols], how="left")
            base_train = base_all.loc[train_sample.index]
            base_test = base_all.loc[test_sample.index]
        except Exception as exc:
            skipped.append(
                {
                    "fold": fold,
                    "status": "skipped",
                    "reason": f"baseline fitting failed: {exc}",
                    "n_train": int(len(train_sample)),
                    "n_test": int(len(test_sample)),
                }
            )
            fold_records.append(spec)
            continue

        fold_rows: list[dict[str, Any]] = []
        fold_error: str | None = None
        for target in targets:
            try:
                kind, y_train, y_test, train_valid, test_valid = _target_arrays(
                    sample, target, train_sample, test_sample, config
                )
                # Enforce the fold's end boundary for forward-horizon targets.
                horizon = int(config["target"]["regression"]["horizon_hours"])
                train_valid = train_valid & (
                    train_sample.index + pd.Timedelta(hours=horizon) <= train_end
                )
                test_valid = test_valid & (
                    test_sample.index + pd.Timedelta(hours=horizon) <= test_end
                )
                x_train = base_train.loc[train_sample.index[train_valid]]
                x_test = base_test.loc[test_sample.index[test_valid]]
                y_tr = y_train[train_valid]
                y_te = y_test[test_valid]
                if len(y_tr) < int(config["split"]["min_train_rows"]) or len(y_te) < int(config["split"]["min_test_rows"]):
                    raise ValueError(
                        f"insufficient valid rows (train={len(y_tr)}, test={len(y_te)})"
                    )
                for model in models:
                    cols = _model_columns(model, candidate_columns)
                    missing = [c for c in cols if c not in base_train.columns]
                    if missing:
                        raise ValueError(f"model {model!r} missing feature columns: {missing[:10]}")
                    pred = _fit_predict(
                        x_train[cols].to_numpy(dtype=float),
                        y_tr,
                        x_test[cols].to_numpy(dtype=float),
                        model_name=model,
                        target_kind=kind,
                        config=config,
                    )
                    threshold = 0.5 if kind == "classification" else np.nan
                    for ts, yt, yp in zip(
                        test_sample.index[test_valid], y_te, pred
                    ):
                        fold_rows.append(
                            {
                                "timestamp": ts,
                                "fold": fold,
                                "model": model,
                                "target": target,
                                "prediction": float(yp),
                                "y_true": float(yt),
                                "status": "ok",
                                "threshold": threshold,
                            }
                        )
            except Exception as exc:
                fold_error = f"{target}: {exc}"
                break

        if fold_error is not None:
            skipped.append(
                {
                    "fold": fold,
                    "status": "skipped",
                    "reason": fold_error,
                    "n_train": int(len(train_sample)),
                    "n_test": int(len(test_sample)),
                }
            )
            fold_records.append(spec)
            continue

        rows.extend(fold_rows)
        fold_records.append(
            {
                **spec,
                "status": "completed",
                "n_train": int(len(train_sample)),
                "n_test": int(len(test_sample)),
                "models": models,
                "targets": targets,
                "hmm_backend": str(fitted.hmm_backend),
                "warnings": list(fitted.warnings),
            }
        )

    predictions = pd.DataFrame(
        rows,
        columns=[
            "timestamp",
            "fold",
            "model",
            "target",
            "prediction",
            "y_true",
            "status",
            "threshold",
        ],
    )
    if predictions.empty:
        raise ValueError(f"walk-forward produced no predictions; skipped={skipped[:5]}")

    metadata_out = {
        **metadata,
        "folds": fold_records,
        "skipped_folds": skipped,
        "models": models,
        "targets": targets,
        "n_predictions": int(len(predictions)),
        "n_completed_folds": sum(1 for f in fold_records if f.get("status") == "completed"),
        "n_skipped_folds": len(skipped),
        "sample_stride_hours": int(metadata.get("sample_stride_hours", 24)),
        "horizon_hours": int(metadata.get("horizon_hours", 24)),
    }
    return {
        "predictions": predictions,
        "metadata": metadata_out,
        "skipped_folds": skipped,
    }


def future_perturbation_control(
    df: pd.DataFrame,
    config: Mapping[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Test causal feature construction by perturbing only future bars.

    The control recomputes the enabled measurement families at the last 50
    sample times before a cutoff.  Features at those times must be unchanged
    when every OHLCV value strictly after the cutoff is perturbed.  This is a
    feature-level leakage test; the runner's prediction-level controls cover
    model/control behaviour.
    """

    full = _prepare_full(df, config)
    full = causal_feature_frame(full)
    if len(full) < 100:
        return {"status": "failed", "reason": "too few rows for a future-perturbation control"}
    cutoff = full.index[int(0.8 * (len(full) - 1))]
    perturbed = full.copy()
    future = perturbed.index > cutoff
    if not future.any():
        return {"status": "failed", "reason": "no future rows to perturb"}
    for col in ("open", "high", "low", "close"):
        perturbed.loc[future, col] = perturbed.loc[future, col].astype(float) * 1.01
    perturbed.loc[future, "volume"] = perturbed.loc[future, "volume"].astype(float) * 1.05
    perturbed = causal_feature_frame(perturbed)

    stride = int(config["measurement"]["stride_hours"])
    sample_index = pd.DatetimeIndex(full.index[::stride])
    check_index = pd.DatetimeIndex(sample_index[sample_index < cutoff][-50:])
    if check_index.empty:
        return {"status": "failed", "reason": "no pre-cutoff sample times for the control"}

    checks: list[dict[str, Any]] = []
    for name, family_config in config.get("measurement", {}).get("families", {}).items():
        if not bool(family_config.get("enabled", False)):
            continue
        try:
            original = _family_features(full, check_index, name, family_config)
            perturbed_features = _family_features(perturbed, check_index, name, family_config)
        except Exception as exc:
            checks.append({"name": str(name), "status": "failed", "error": str(exc)})
            continue
        common = [c for c in original.columns if c in perturbed_features.columns]
        if not common:
            checks.append({"name": str(name), "status": "failed", "reason": "no comparable feature columns"})
            continue
        diff = (original[common] - perturbed_features[common]).abs()
        finite = diff.replace([np.inf, -np.inf], np.nan).dropna(how="all")
        max_diff = float(finite.max().max()) if finite.size else 0.0
        nan_equal = bool(original[common].isna().equals(perturbed_features[common].isna()))
        status = "passed" if (max_diff <= 1e-12 and nan_equal) else "failed"
        checks.append(
            {
                "name": str(name),
                "status": status,
                "max_abs_diff": max_diff,
                "nan_pattern_equal": nan_equal,
                "n_columns": len(common),
                "n_samples": int(len(check_index)),
            }
        )

    failures = [c for c in checks if c.get("status") != "passed"]
    return {
        "status": "passed" if not failures else "failed",
        "checks": checks,
        "failures": failures,
        "cutoff": str(cutoff),
        "n_checked_samples": int(len(check_index)),
        "max_abs_diff": max([float(c.get("max_abs_diff", 0.0)) for c in checks], default=0.0),
        "note": (
            "Future-only perturbation; pre-cutoff causal features must be identical. "
            "This is a feature-level leakage check."
        ),
    }


def _configured_targets(config: Mapping[str, Any]) -> list[str]:
    targets: list[str] = []
    regression = config.get("target", {}).get("regression")
    classification = config.get("target", {}).get("classification")
    if regression and regression.get("name"):
        targets.append(str(regression["name"]))
    if classification and classification.get("name"):
        targets.append(str(classification["name"]))
    secondary = config.get("target", {}).get("secondary", {})
    if bool(secondary.get("enabled", False)):
        targets.append(str(secondary.get("name", "regime_transition")))
    # Preserve the canonical order used by the runner configs.
    ordered = ["rv24_log", "high_vol", "regime_transition"]
    return [t for t in ordered if t in targets]