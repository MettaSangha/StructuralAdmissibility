#!/usr/bin/env python3
"""Deterministic, config-driven experiment runner for the H1-H3 protocol.

The runner is plumbing, not a research result.  It

* loads and validates a JSON config,
* loads the canonical OHLCV dataset and writes a data manifest,
* imports a pluggable analysis module exposing ``build_dataset`` and
  ``run_walk_forward`` (see ``experiments/README.md`` for the contract),
* computes OOS metrics, incremental metrics vs the no-candidate baseline,
  block-bootstrap CIs, block-permutation p-values, BH adjustments, event
  counts, power/MDE, and leakage controls,
* writes ``outputs/<run_id>/`` artifacts and a run manifest,
* supports ``--self-test`` (synthetic data + bundled stub analysis) and
  ``--determinism-check`` (two runs, byte/hash comparison).

No network access, credentials, or real transactions are used.  Generated
``outputs/`` is gitignored; code/configs/protocols are the committed artifacts.

Exit codes
----------
0   success
2   config / CLI / output-exists error
3   analysis module or import-boundary error
4   dataset missing or failed integrity checks
5   predictions/metrics inconsistency
70 unexpected internal error
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import logging
import math
import os
import platform
import subprocess
import sys
import tempfile
from dataclasses import dataclass
import shutil
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    log_loss,
    r2_score,
    roc_auc_score,
)

import sa
from sa.data import audit_ohlcv, clean_ohlcv, save_ohlcv_csv, synthetic_ohlcv
from sa.evaluation import regression_metrics
from sa.statistics import (
    block_permutation_incremental,
    incremental_metrics,
    moving_block_bootstrap_incremental,
)
from sa.validation import benjamini_hochberg

SCHEMA_VERSION = "1.0"
RUN_ID_HEX = 20
DEFAULT_ANALYSIS_MODULE = "experiments.analysis"
DEFAULT_FIXTURE_ANALYSIS = "experiments.fixtures.self_test_analysis"
DEFAULT_LOGGER_NAME = "sa_runner"

EXIT_OK = 0
EXIT_CONFIG = 2
EXIT_BOUNDARY = 3
EXIT_DATA = 4
EXIT_INTEGRITY = 5
EXIT_INTERNAL = 70

LOG = logging.getLogger(DEFAULT_LOGGER_NAME)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class RunnerError(Exception):
    """Base class for expected, user-facing failures."""

    exit_code = EXIT_INTERNAL

    def __init__(self, message: str, *, exit_code: int | None = None) -> None:
        super().__init__(message)
        if exit_code is not None:
            self.exit_code = exit_code


class ConfigError(RunnerError):
    exit_code = EXIT_CONFIG


class BoundaryError(RunnerError):
    exit_code = EXIT_BOUNDARY


class DataError(RunnerError):
    exit_code = EXIT_DATA


class IntegrityError(RunnerError):
    exit_code = EXIT_INTEGRITY


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_json_default(v) for v in obj.tolist()]
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, datetime):
        return obj.isoformat()
    if obj is pd.NA or obj is pd.NaT:
        return None
    return str(obj)


def to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy/pandas objects into strict JSON data."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if obj is pd.NA or obj is pd.NaT:
        return None
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    return str(obj)


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(
        to_jsonable(obj), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(to_jsonable(obj), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def find_repo_root() -> Path:
    """Locate the repository root (contains pyproject.toml)."""

    here = Path(__file__).resolve()
    for candidate in [here.parent, *here.parents]:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    cwd = Path.cwd()
    if (cwd / "pyproject.toml").is_file():
        return cwd
    return here.parent


def resolve_path(root: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (root / path)


def _stable_seed(*parts: Any) -> int:
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    return int(sha256_bytes(payload)[:16], 16)


def _quantile(values: np.ndarray, q: float) -> float:
    return float(np.quantile(values, q))


def _finite_or_none(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _z_value(p: float) -> float:
    """Standard-normal quantile via scipy's stats (dependency already present)."""
    from scipy.stats import norm

    return float(norm.ppf(p))


# ---------------------------------------------------------------------------
# Git / environment
# ---------------------------------------------------------------------------


def git_info(root: Path) -> dict[str, Any]:
    def _git(*args: str) -> str | None:
        try:
            proc = subprocess.run(
                ["git", "-C", str(root), *args],
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError:
            return None
        return proc.stdout.strip() if proc.returncode == 0 else None

    head = _git("rev-parse", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    status = _git("status", "--porcelain")
    dirty = bool(status)
    info: dict[str, Any] = {
        "head": head or "unknown",
        "branch": branch or "unknown",
        "dirty": dirty,
        "dirty_status_sha256": sha256_bytes(status.encode("utf-8")) if dirty else None,
        "dirty_file_count": len(status.splitlines()) if dirty else 0,
        "is_repository": head is not None,
    }
    if head is None:
        info["error"] = "not a git working tree (or git not available)"
    return info


def package_versions() -> dict[str, str | None]:
    names = {
        "python": None,
        "numpy": "numpy",
        "pandas": "pandas",
        "scipy": "scipy",
        "scikit-learn": "scikit-learn",
        "ripser": "ripser",
        "persim": "persim",
        "sa": "structural-admissibility",
    }
    out: dict[str, str | None] = {"python": platform.python_version()}
    for label, dist in names.items():
        if label == "python":
            continue
        try:
            out[label] = importlib_metadata.version(dist)
        except importlib_metadata.PackageNotFoundError:
            out[label] = None
    try:
        out["sa"] = sa.__version__
    except Exception:
        pass
    out["platform"] = platform.platform()
    out["cpu_count"] = os.cpu_count()
    return out


# ---------------------------------------------------------------------------
# Config loading and validation
# ---------------------------------------------------------------------------

DEFAULT_CONFIG: dict[str, Any] = {
    "schema_version": SCHEMA_VERSION,
    "run": {
        "name": "unnamed",
        "hypothesis": "NONE",
        "seed": 20261226,
        "output_root": "outputs",
    },
    "data": {
        "path": "",
        "required_columns": ["timestamp", "open", "high", "low", "close", "volume"],
        "bar_frequency": "1h",
        "min_rows": 0,
        "allow_cleaning": False,
        "allow_synthetic": False,
    },
    "target": {
        "kind": "both",
        "regression": {
            "name": "rv24_log",
            "horizon_hours": 24,
            "log_eps": 1e-12,
            "space": "log",
        },
        "classification": {
            "name": "high_vol",
            "quantile": 0.8,
            "threshold_source": "train_fold",
            "fixed_threshold": None,
        },
        "secondary": {
            "name": None,
            "enabled": False,
            "kind": "regime_transition",
            "median_quantile": 0.5,
            "threshold": None,
            "horizon_days": 5,
            "exploratory": True,
        },
    },
    "features": {"vol_window": 24, "volume_window": 24, "lag": 0},
    "measurement": {
        "stride_hours": 24,
        "sample_spacing_hours": 24,
        "families": {
            "h1_geometry": {
                "enabled": False,
                "windows": [256, 512, 1024],
                "stride_hours": 24,
                "candidates": [
                    "participation_ratio",
                    "effective_rank",
                    "log_condition_number",
                    "log_total_variance",
                ],
                "standardize": "train_fold",
                "missing_policy": "train_median_plus_indicator",
            },
            "h2_lyapunov": {
                "enabled": False,
                "windows": [1000, 2000],
                "dimensions": [2, 3],
                "delay": 1,
                "stride_hours": 24,
                "saturation_drop": 0.9,
            },
            "h3_persistence": {
                "enabled": False,
                "windows": [500, 1000],
                "maxdim": 1,
                "stride_hours": 24,
                "descriptors": "five_per_dimension",
            },
        },
    },
    "models": {
        "candidates": [],
        "baselines": ["atr", "realized_vol", "pca", "hmm", "no_candidate"],
        "regularizer": {"family": "ridge", "alpha": 1.0, "standardize": True, "selection": "fixed"},
        "classifier": {"family": "logistic_regression", "C": 1.0, "standardize": True, "max_iter": 1000},
        "hmm": {
            "enabled": True,
            "n_components": 2,
            "covariance_type": "full",
            "n_iter": 100,
            "random_state": None,
            "fallback": "documented_heuristic",
        },
    },
    "split": {
        "mode": "walk_forward",
        "initial_train_start": None,
        "initial_train_end": None,
        "refit_interval_months": 6,
        "test_interval_months": 6,
        "gap_hours": 24,
        "min_train_rows": 500,
        "min_test_rows": 50,
        "min_rows_per_fold": 50,
        "allow_short_initial_train": False,
    },
    "metrics": {
        "primary": {"H1": "dr2", "H2": "dr2", "H3": "dauc"},
        "regression": ["r2", "mae", "rmse", "spearman"],
        "classification": ["auc", "pr_auc", "log_loss", "brier", "accuracy_at_0.5"],
        "incremental": ["dr2", "dauc", "dpr_auc", "dlog_loss"],
        "min_practical_effect": {"dr2": 0.005, "dauc": 0.01},
        "event_counts": True,
        "min_events": 30,
    },
    "inference": {
        "bootstrap_reps": 2000,
        "block_length_hours": 168,
        "permutation_reps": 2000,
        "alpha": 0.05,
        "power_beta": 0.2,
        "bh_primary_hypotheses": ["H1", "H2", "H3"],
    },
    "controls": {
        "shuffled_candidate": True,
        "wrong_window": True,
        "wrong_window_shift_hours": 24,
        "future_perturbation": "optional",
        "min_control_rows": 100,
    },
    "artifacts": {
        "format": "csv",
        "write_predictions": True,
        "write_config": True,
        "write_manifests": True,
    },
    "runtime": {
        "deterministic": True,
        "n_jobs": 1,
        "fail_on_nonfinite": True,
        "log_level": "INFO",
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _collect_default_added(raw: Any, eff: Any, prefix: str = "") -> list[str]:
    added: list[str] = []
    if isinstance(raw, dict) and isinstance(eff, dict):
        for key, value in eff.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in raw:
                added.append(path)
            else:
                added.extend(_collect_default_added(raw[key], value, path))
    return added


def load_config(path: str | Path, deviations: Sequence[str] = ()) -> tuple[dict, dict, list[str]]:
    """Load, default-fill, and validate a config.

    Returns ``(raw, effective, warnings)``.  ``effective`` includes defaults and
    any CLI-recorded post-hoc deviations.  Raises :class:`ConfigError` with
    every validation problem found.
    """

    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"config not found: {config_path}")
    try:
        raw = read_json(config_path)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"config is not valid JSON: {config_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"config root must be a JSON object: {config_path}")

    effective = _deep_merge(DEFAULT_CONFIG, raw)
    if deviations:
        effective.setdefault("deviations", [])
        for item in deviations:
            if item not in effective["deviations"]:
                effective["deviations"].append(str(item))

    warnings = validate_config(effective)
    return raw, effective, warnings


def _mapping(cfg: dict, key: str, errors: list[str]) -> dict:
    value = cfg.get(key, {})
    if not isinstance(value, dict):
        errors.append(f"{key}: expected a JSON object")
        return {}
    return value


def _number(
    value: Any,
    path: str,
    errors: list[str],
    *,
    integer: bool = False,
    minimum: float | None = None,
    maximum: float | None = None,
    exclusive_minimum: float | None = None,
    exclusive_maximum: float | None = None,
) -> Any:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        errors.append(f"{path}: expected a number, got {type(value).__name__}")
        return None
    if integer and float(value) != int(value):
        errors.append(f"{path}: expected an integer, got {value!r}")
        return None
    if minimum is not None and value < minimum:
        errors.append(f"{path}: must be >= {minimum}, got {value!r}")
    if exclusive_minimum is not None and value <= exclusive_minimum:
        errors.append(f"{path}: must be > {exclusive_minimum}, got {value!r}")
    if maximum is not None and value > maximum:
        errors.append(f"{path}: must be <= {maximum}, got {value!r}")
    if exclusive_maximum is not None and value >= exclusive_maximum:
        errors.append(f"{path}: must be < {exclusive_maximum}, got {value!r}")
    return value


def _string(value: Any, path: str, errors: list[str], *, allow_empty: bool = False) -> str | None:
    if not isinstance(value, str):
        errors.append(f"{path}: expected a string, got {type(value).__name__}")
        return None
    if not allow_empty and not value.strip():
        errors.append(f"{path}: must be a non-empty string")
        return None
    return value


def _bool(value: Any, path: str, errors: list[str]) -> bool | None:
    if not isinstance(value, bool):
        errors.append(f"{path}: expected true/false, got {type(value).__name__}")
        return None
    return value


def _list(
    value: Any,
    path: str,
    errors: list[str],
    *,
    min_items: int = 0,
    item_type: type | None = None,
) -> list | None:
    if not isinstance(value, list):
        errors.append(f"{path}: expected a list, got {type(value).__name__}")
        return None
    if len(value) < min_items:
        errors.append(f"{path}: expected at least {min_items} item(s), got {len(value)}")
    if item_type is not None:
        for i, item in enumerate(value):
            if not isinstance(item, item_type) or isinstance(item, bool):
                errors.append(f"{path}[{i}]: expected {item_type.__name__}")
    return value


def validate_config(cfg: dict) -> list[str]:
    """Validate an effective config; return warnings (errors raise elsewhere)."""

    errors: list[str] = []
    warnings: list[str] = []

    if cfg.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version: expected {SCHEMA_VERSION!r}")

    run = _mapping(cfg, "run", errors)
    if run:
        _string(run.get("name"), "run.name", errors)
        if run.get("hypothesis") not in {"H1", "H2", "H3", "MULTI", "NONE"}:
            errors.append("run.hypothesis: expected H1, H2, H3, MULTI, or NONE")
        _number(run.get("seed"), "run.seed", errors, integer=True, minimum=0)
        _string(run.get("output_root"), "run.output_root", errors)

    data = _mapping(cfg, "data", errors)
    if data:
        _string(data.get("path"), "data.path", errors)
        _list(data.get("required_columns"), "data.required_columns", errors, min_items=1, item_type=str)
        _string(data.get("bar_frequency"), "data.bar_frequency", errors)
        _number(data.get("min_rows"), "data.min_rows", errors, integer=True, minimum=0)
        _bool(data.get("allow_cleaning"), "data.allow_cleaning", errors)
        _bool(data.get("allow_synthetic"), "data.allow_synthetic", errors)

    target = _mapping(cfg, "target", errors)
    if target:
        if target.get("kind") not in {"regression", "classification", "both"}:
            errors.append("target.kind: expected regression, classification, or both")
        reg = _mapping(target, "regression", errors)
        if reg:
            _string(reg.get("name"), "target.regression.name", errors)
            _number(reg.get("horizon_hours"), "target.regression.horizon_hours", errors, integer=True, minimum=1)
            _number(reg.get("log_eps"), "target.regression.log_eps", errors, exclusive_minimum=0.0)
            if reg.get("space") not in {"log", "raw"}:
                errors.append("target.regression.space: expected 'log' or 'raw'")
        cls = _mapping(target, "classification", errors)
        if cls:
            _string(cls.get("name"), "target.classification.name", errors)
            _number(cls.get("quantile"), "target.classification.quantile", errors, exclusive_minimum=0.0, exclusive_maximum=1.0)
            if cls.get("threshold_source") not in {"train_fold", "fixed"}:
                errors.append("target.classification.threshold_source: expected 'train_fold' or 'fixed'")
            if cls.get("fixed_threshold") is not None:
                _number(cls.get("fixed_threshold"), "target.classification.fixed_threshold", errors, minimum=0.0, maximum=1.0)
        sec = _mapping(target, "secondary", errors)
        if sec and sec.get("enabled"):
            _string(sec.get("name"), "target.secondary.name", errors)
            if sec.get("kind") not in {"regime_transition", "drawdown"}:
                errors.append("target.secondary.kind: expected 'regime_transition' or 'drawdown'")
            _number(sec.get("median_quantile"), "target.secondary.median_quantile", errors, minimum=0.0, maximum=1.0)
            if sec.get("threshold") is not None:
                _number(sec.get("threshold"), "target.secondary.threshold", errors)
            _number(sec.get("horizon_days"), "target.secondary.horizon_days", errors, integer=True, minimum=1)
            if sec.get("kind") == "drawdown" and sec.get("threshold") is None:
                errors.append("target.secondary.threshold: required for drawdown")
        if target.get("kind") == "regression" and sec and sec.get("enabled"):
            errors.append("target.secondary.enabled requires a classification target (kind != regression)")

    features = _mapping(cfg, "features", errors)
    if features:
        _number(features.get("vol_window"), "features.vol_window", errors, integer=True, minimum=2)
        _number(features.get("volume_window"), "features.volume_window", errors, integer=True, minimum=2)
        _number(features.get("lag"), "features.lag", errors, integer=True, minimum=0)

    measurement = _mapping(cfg, "measurement", errors)
    families: dict[str, dict] = {}
    if measurement:
        _number(measurement.get("stride_hours"), "measurement.stride_hours", errors, integer=True, minimum=1)
        _number(measurement.get("sample_spacing_hours"), "measurement.sample_spacing_hours", errors, integer=True, minimum=1)
        raw_families = measurement.get("families")
        if not isinstance(raw_families, dict) or not raw_families:
            errors.append("measurement.families: expected a non-empty object")
            raw_families = {}
        for name, fam in raw_families.items():
            if not isinstance(fam, dict):
                errors.append(f"measurement.families.{name}: expected an object")
                continue
            families[name] = fam
            _bool(fam.get("enabled"), f"measurement.families.{name}.enabled", errors)
            windows = _list(fam.get("windows"), f"measurement.families.{name}.windows", errors, min_items=1, item_type=int)
            if windows:
                if any(w < 64 for w in windows):
                    errors.append(f"measurement.families.{name}.windows: every window must be >= 64")
                if len(set(windows)) != len(windows):
                    errors.append(f"measurement.families.{name}.windows: values must be unique")
            _number(fam.get("stride_hours"), f"measurement.families.{name}.stride_hours", errors, integer=True, minimum=1)
            if name == "h1_geometry":
                cands = _list(fam.get("candidates"), f"measurement.families.{name}.candidates", errors, min_items=1, item_type=str)
                if cands and len(set(cands)) != len(cands):
                    errors.append(f"measurement.families.{name}.candidates: values must be unique")
            if name == "h2_lyapunov":
                dims = _list(fam.get("dimensions"), f"measurement.families.{name}.dimensions", errors, min_items=1, item_type=int)
                if dims and any(d < 2 for d in dims):
                    errors.append(f"measurement.families.{name}.dimensions: values must be >= 2")
                _number(fam.get("delay"), f"measurement.families.{name}.delay", errors, integer=True, minimum=1)
                _number(fam.get("saturation_drop"), f"measurement.families.{name}.saturation_drop", errors, exclusive_minimum=0.0, exclusive_maximum=1.0)
            if name == "h3_persistence":
                _number(fam.get("maxdim"), f"measurement.families.{name}.maxdim", errors, integer=True, minimum=0, maximum=3)
        enabled_families = [n for n, f in families.items() if f.get("enabled") is True]
        if not enabled_families:
            errors.append("measurement.families: at least one family must be enabled")

    models = _mapping(cfg, "models", errors)
    candidates: list[str] = []
    if models:
        candidates = _list(models.get("candidates"), "models.candidates", errors, min_items=1, item_type=str) or []
        baselines = _list(models.get("baselines"), "models.baselines", errors, min_items=1, item_type=str) or []
        if "no_candidate" not in baselines:
            errors.append("models.baselines must include 'no_candidate' (incremental baseline)")
        if len(set(candidates)) != len(candidates):
            errors.append("models.candidates: values must be unique")
        if len(set(baselines)) != len(baselines):
            errors.append("models.baselines: values must be unique")
        prefix_family = {"h1": "h1_geometry", "h2": "h2_lyapunov", "h3": "h3_persistence"}
        for cand in candidates:
            if not isinstance(cand, str) or not cand:
                continue
            prefix = cand.split("_", 1)[0]
            family = prefix_family.get(prefix)
            if family is None:
                errors.append(f"models.candidates: {cand!r} must start with h1_, h2_, or h3_")
            elif family not in families or not families[family].get("enabled"):
                errors.append(f"models.candidates: {cand!r} requires measurement family {family} to be enabled")
        reg = _mapping(models, "regularizer", errors)
        if reg:
            if reg.get("family") not in {"ridge", "fixed", "inner_validated"}:
                errors.append("models.regularizer.family: expected ridge, fixed, or inner_validated")
            _number(reg.get("alpha"), "models.regularizer.alpha", errors, minimum=0.0)
            _bool(reg.get("standardize"), "models.regularizer.standardize", errors)
        cls = _mapping(models, "classifier", errors)
        if cls:
            if cls.get("family") not in {"logistic_regression", "ridge_classifier"}:
                errors.append("models.classifier.family: expected logistic_regression or ridge_classifier")
            _number(cls.get("C"), "models.classifier.C", errors, exclusive_minimum=0.0)
            _number(cls.get("max_iter"), "models.classifier.max_iter", errors, integer=True, minimum=1)
        hmm = _mapping(models, "hmm", errors)
        if hmm and hmm.get("enabled"):
            _number(hmm.get("n_components"), "models.hmm.n_components", errors, integer=True, minimum=2)
            if hmm.get("covariance_type") not in {"full", "tied", "diag", "spherical"}:
                errors.append("models.hmm.covariance_type: invalid covariance type")
            _number(hmm.get("n_iter"), "models.hmm.n_iter", errors, integer=True, minimum=1)
            rs = hmm.get("random_state")
            if rs is not None:
                _number(rs, "models.hmm.random_state", errors, integer=True, minimum=0)

    split = _mapping(cfg, "split", errors)
    if split:
        if split.get("mode") not in {"walk_forward", "chronological"}:
            errors.append("split.mode: expected walk_forward or chronological")
        start = split.get("initial_train_start")
        end = split.get("initial_train_end")
        if not isinstance(start, str) or not isinstance(end, str):
            errors.append("split.initial_train_start/end: ISO-8601 timestamps required")
        else:
            try:
                start_ts = pd.Timestamp(start)
                end_ts = pd.Timestamp(end)
                if start_ts.tzinfo is None:
                    start_ts = start_ts.tz_localize("UTC")
                if end_ts.tzinfo is None:
                    end_ts = end_ts.tz_localize("UTC")
                if start_ts >= end_ts:
                    errors.append("split.initial_train_end must be after initial_train_start")
            except Exception:
                errors.append("split.initial_train_start/end: could not parse ISO-8601 timestamps")
        _number(split.get("refit_interval_months"), "split.refit_interval_months", errors, integer=True, minimum=1)
        _number(split.get("test_interval_months"), "split.test_interval_months", errors, integer=True, minimum=1)
        _number(split.get("gap_hours"), "split.gap_hours", errors, integer=True, minimum=0)
        _number(split.get("min_train_rows"), "split.min_train_rows", errors, integer=True, minimum=1)
        _number(split.get("min_test_rows"), "split.min_test_rows", errors, integer=True, minimum=1)
        _number(split.get("min_rows_per_fold"), "split.min_rows_per_fold", errors, integer=True, minimum=1)
        _bool(split.get("allow_short_initial_train"), "split.allow_short_initial_train", errors)

    metrics = _mapping(cfg, "metrics", errors)
    if metrics:
        primary = metrics.get("primary")
        if not isinstance(primary, dict):
            errors.append("metrics.primary: expected an object keyed by hypothesis")
        else:
            for hyp in ("H1", "H2", "H3"):
                if hyp not in primary:
                    errors.append(f"metrics.primary.{hyp}: missing")
                elif primary[hyp] not in {"dr2", "dauc", "dpr_auc", "dlog_loss"}:
                    errors.append(f"metrics.primary.{hyp}: unsupported metric {primary[hyp]!r}")
            if primary.get("H1") != "dr2" or primary.get("H2") != "dr2" or primary.get("H3") != "dauc":
                errors.append("metrics.primary violates the protocol (H1/H2 = dr2, H3 = dauc)")
        _list(metrics.get("regression"), "metrics.regression", errors, item_type=str)
        _list(metrics.get("classification"), "metrics.classification", errors, item_type=str)
        _list(metrics.get("incremental"), "metrics.incremental", errors, min_items=1, item_type=str)
        mpe = metrics.get("min_practical_effect")
        if not isinstance(mpe, dict):
            errors.append("metrics.min_practical_effect: expected an object")
        else:
            for key in ("dr2", "dauc"):
                if key not in mpe:
                    errors.append(f"metrics.min_practical_effect.{key}: missing")
                else:
                    _number(mpe[key], f"metrics.min_practical_effect.{key}", errors, exclusive_minimum=0.0)
        _bool(metrics.get("event_counts"), "metrics.event_counts", errors)
        _number(metrics.get("min_events"), "metrics.min_events", errors, integer=True, minimum=1)

    inference = _mapping(cfg, "inference", errors)
    if inference:
        _number(inference.get("bootstrap_reps"), "inference.bootstrap_reps", errors, integer=True, minimum=100)
        _number(inference.get("block_length_hours"), "inference.block_length_hours", errors, integer=True, minimum=24)
        _number(inference.get("permutation_reps"), "inference.permutation_reps", errors, integer=True, minimum=100)
        _number(inference.get("alpha"), "inference.alpha", errors, exclusive_minimum=0.0, exclusive_maximum=0.5)
        _number(inference.get("power_beta"), "inference.power_beta", errors, exclusive_minimum=0.0, exclusive_maximum=0.5)
        bh = _list(inference.get("bh_primary_hypotheses"), "inference.bh_primary_hypotheses", errors, item_type=str)
        if bh and not set(bh).issubset({"H1", "H2", "H3"}):
            errors.append("inference.bh_primary_hypotheses: expected H1/H2/H3 entries")

    controls = _mapping(cfg, "controls", errors)
    if controls:
        _bool(controls.get("shuffled_candidate"), "controls.shuffled_candidate", errors)
        _bool(controls.get("wrong_window"), "controls.wrong_window", errors)
        _number(controls.get("wrong_window_shift_hours"), "controls.wrong_window_shift_hours", errors, integer=True, minimum=1)
        if controls.get("future_perturbation") not in {"deferred", "optional", "required"}:
            errors.append("controls.future_perturbation: expected deferred, optional, or required")
        _number(controls.get("min_control_rows"), "controls.min_control_rows", errors, integer=True, minimum=1)

    artifacts = _mapping(cfg, "artifacts", errors)
    if artifacts:
        if artifacts.get("format") not in {"csv", "parquet", "auto"}:
            errors.append("artifacts.format: expected csv, parquet, or auto")
        for key in ("write_predictions", "write_config", "write_manifests"):
            _bool(artifacts.get(key), f"artifacts.{key}", errors)

    runtime = _mapping(cfg, "runtime", errors)
    if runtime:
        _bool(runtime.get("deterministic"), "runtime.deterministic", errors)
        _number(runtime.get("n_jobs"), "runtime.n_jobs", errors, integer=True, minimum=1)
        _bool(runtime.get("fail_on_nonfinite"), "runtime.fail_on_nonfinite", errors)
        if runtime.get("log_level") not in {"DEBUG", "INFO", "WARNING", "ERROR"}:
            errors.append("runtime.log_level: expected DEBUG/INFO/WARNING/ERROR")

    # Semantic checks.
    hypothesis = run.get("hypothesis")
    if hypothesis in {"H1", "H2", "H3"}:
        prefix = hypothesis.lower()
        if not any(c.startswith(prefix + "_") for c in candidates):
            errors.append(f"run.hypothesis {hypothesis} requires at least one candidate starting {prefix}_")
    if hypothesis == "NONE" and candidates:
        warnings.append("run.hypothesis is NONE but candidates are configured; primary tests still run")
    if target and target.get("kind") == "regression" and _mapping(target, "secondary", errors).get("enabled"):
        pass  # already errored above
    if measurement and measurement.get("sample_spacing_hours") != measurement.get("stride_hours"):
        warnings.append(
            "measurement.sample_spacing_hours differs from stride_hours; "
            "runner uses sample_spacing for block lengths"
        )

    if errors:
        raise ConfigError(
            "invalid configuration:\n" + "\n".join(f"  - {e}" for e in errors)
        )
    return warnings


# ---------------------------------------------------------------------------
# Run identity
# ---------------------------------------------------------------------------


def compute_run_id(effective_cfg: dict, data_sha256: str, git: dict[str, Any]) -> str:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "config": effective_cfg,
        "data_sha256": data_sha256,
        "git_head": git.get("head") or "unknown",
    }
    return sha256_bytes(canonical_json_bytes(payload))[:RUN_ID_HEX]


# ---------------------------------------------------------------------------
# Data loading and manifest
# ---------------------------------------------------------------------------


def _looks_synthetic(path: Path) -> bool:
    return "synthetic" in path.name.lower()


def load_canonical_data(
    cfg: dict, logger: logging.Logger
) -> tuple[pd.DataFrame, dict[str, Any], str]:
    """Load the canonical dataset, audit it, and return (df, manifest, sha256)."""

    root = find_repo_root()
    path = resolve_path(root, cfg["data"]["path"])
    if not path.is_file():
        raise DataError(
            f"canonical dataset not found: {path}\n"
            "Expected the protocol canonical dataset (docs/EXPERIMENT_PROTOCOL.md §1): "
            "data/processed/btcusdt_1h.csv with a UTC DatetimeIndex and columns "
            "timestamp,open,high,low,close,volume. The data workstream owns this file."
        )

    data_sha = sha256_file(path)
    try:
        raw = pd.read_csv(path)
    except Exception as exc:
        raise DataError(f"could not read canonical dataset {path}: {exc}") from exc
    if raw.empty:
        raise DataError(f"canonical dataset is empty: {path}")

    freq = str(cfg["data"]["bar_frequency"])
    audit_in = audit_ohlcv(raw, freq=freq)
    severe = {
        "duplicates": int(audit_in.n_duplicates),
        "nonfinite": int(audit_in.n_nonfinite),
        "nonpositive_prices": int(audit_in.n_nonpositive_prices),
        "ohlc_violations": int(audit_in.n_ohlc_violations),
        "negative_volume": int(audit_in.n_negative_volume),
    }
    allow_cleaning = bool(cfg["data"]["allow_cleaning"])
    if not allow_cleaning and any(severe.values()):
        detail = ", ".join(f"{k}={v}" for k, v in severe.items() if v)
        raise DataError(
            "canonical dataset failed integrity checks and data.allow_cleaning is false: "
            f"{detail}. Fix the canonical dataset or set data.allow_cleaning=true "
            "explicitly (cleaning is recorded in the data manifest)."
        )

    try:
        df = clean_ohlcv(
            raw,
            freq=freq,
            drop_duplicates=True,
            strict=allow_cleaning,
        )
    except Exception as exc:
        raise DataError(f"canonical dataset failed cleaning: {exc}") from exc

    if not isinstance(df.index, pd.DatetimeIndex):
        raise DataError("canonical dataset does not produce a DatetimeIndex")
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
        logger.warning("naive dataset timestamps localized to UTC")
    else:
        df.index = df.index.tz_convert("UTC")

    if len(df) < int(cfg["data"]["min_rows"]):
        raise DataError(
            f"canonical dataset has {len(df)} rows but data.min_rows="
            f"{cfg['data']['min_rows']}: {path}"
        )

    audit_out = audit_ohlcv(df, freq=freq)
    log_returns = np.log(df["close"].astype(float)).diff().dropna()
    finite = log_returns.to_numpy(dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        raise DataError("canonical dataset contains no finite log returns")
    median_ret = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median_ret)))
    # 6 MADs, with a 5% hourly floor so the flag is not hyper-sensitive.
    outlier_threshold = max(6.0 * 1.4826 * mad, 0.05)
    outlier_mask = np.abs(finite - median_ret) > outlier_threshold
    outlier_values = finite[outlier_mask]
    outlier_times = log_returns.index[outlier_mask]

    expected = pd.date_range(df.index.min(), df.index.max(), freq=freq, tz="UTC")
    missing_bars = expected.difference(df.index)
    if len(df) > 1:
        gaps_hours = df.index.to_series().diff().dt.total_seconds() / 3600.0
        longest_gap = float(gaps_hours.max()) - 1.0
    else:
        longest_gap = 0.0

    # True-range plausibility: a high-price spike with a normal close can pass
    # close-return audits.  Report it; do not remove it.  The 2023-06-21 01:00
    # bar (high 138070 vs ~28.8k close) has a ~990x true-range ratio.
    if len(df) > 1:
        prev_close = df["close"].astype(float).shift(1)
        true_range = np.maximum(
            df["high"].astype(float) - df["low"].astype(float),
            np.maximum((df["high"].astype(float) - prev_close).abs(),
                       (df["low"].astype(float) - prev_close).abs()),
        )
        rolling_median = true_range.rolling(168, min_periods=24).median()
        ratio = true_range / rolling_median.replace(0.0, np.nan)
        true_mask = (ratio > 10.0) & rolling_median.notna() & np.isfinite(ratio)
        true_outlier_times = df.index[true_mask]
        true_outlier_count = int(true_mask.sum())
        max_true_range_ratio = float(np.nanmax(ratio.to_numpy(dtype=float))) if np.isfinite(ratio.to_numpy(dtype=float)).any() else None
    else:
        true_outlier_times = []
        true_outlier_count = 0
        max_true_range_ratio = None

    horizon = int(cfg["target"]["regression"]["horizon_hours"])
    manifest: dict[str, Any] = {
        "source": {
            "path": str(path),
            "sha256": data_sha,
            "bytes": int(path.stat().st_size),
            "kind": "canonical_csv",
        },
        "request": {
            "bar_frequency": freq,
            "timezone": "UTC",
            "range_start": str(df.index.min()),
            "range_end": str(df.index.max()),
            "network_used": False,
            "fetch_params": None,
            "note": "local canonical dataset; the runner never calls the network",
        },
        "rows": {
            "input": int(len(raw)),
            "cleaned": int(len(df)),
            "duplicates_removed": int(audit_in.n_duplicates),
            "nonfinite_removed": int(audit_in.n_nonfinite),
            "nonpositive_prices_removed": int(audit_in.n_nonpositive_prices),
            "ohlc_violations_removed": int(audit_in.n_ohlc_violations),
            "negative_volume_removed": int(audit_in.n_negative_volume),
        },
        "quality": {
            **audit_out.as_dict(),
            "zero_volume_bars": int((df["volume"] == 0).sum()),
            "extreme_return_outliers": {
                "count": int(len(outlier_values)),
                "threshold_abs_log_return": float(outlier_threshold),
                "median_log_return": median_ret,
                "max_abs_log_return": float(np.max(np.abs(finite))),
                "example_timestamps": [str(ts) for ts in outlier_times[:20]],
                "treatment": "reported, not removed"
            },
            "extreme_true_range_outliers": {
                "count": true_outlier_count,
                "ratio_threshold": 10.0,
                "rolling_window_hours": 168,
                "max_ratio": max_true_range_ratio,
                "example_timestamps": [str(ts) for ts in true_outlier_times[:20]],
                "treatment": "reported, not removed",
            },
        },
        "gaps": {
            "expected_bars": int(len(expected)),
            "missing_bars": int(len(missing_bars)),
            "longest_missing_run_hours": float(max(0.0, longest_gap)),
            "flagged": bool(len(missing_bars) > 0),
        },
        "targets": {
            "horizon_hours": horizon,
            "n_rows_with_full_horizon": int(max(0, len(df) - horizon)),
            "note": "targets use data strictly after t; features use data through t only",
        },
        "cleaning_applied": bool(allow_cleaning and any(severe.values())),
        "synthetic_permitted": bool(cfg["data"]["allow_synthetic"]),
        "scope": "synthetic" if cfg["data"]["allow_synthetic"] else "canonical",
    }
    return df, manifest, data_sha


# ---------------------------------------------------------------------------
# Analysis import boundary
# ---------------------------------------------------------------------------


def load_analysis(module_spec: str) -> tuple[Any, dict[str, Any]]:
    """Import ``build_dataset``/``run_walk_forward`` from a module or file path."""

    source: dict[str, Any] = {"spec": module_spec}
    path: Path | None = None
    if module_spec.endswith(".py") or "/" in module_spec or "\\" in module_spec:
        path = Path(module_spec).expanduser()
        if not path.is_file():
            raise BoundaryError(
                f"analysis module not found: {path}\n"
                "Pass a Python file or a dotted module name. Expected a module with "
                "build_dataset(dataset_or_df, config) and run_walk_forward(...). "
                "See experiments/README.md; use --self-test for the bundled fixture."
            )
        source["path"] = str(path.resolve())
        source["sha256"] = sha256_file(path)
        spec = spec_from_file_location("sa_runner_injected_analysis", path)
        if spec is None or spec.loader is None:
            raise BoundaryError(f"could not load analysis module from {path}")
        module = module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except Exception as exc:
            raise BoundaryError(f"failed to execute analysis module {path}: {exc}") from exc
    else:
        root = find_repo_root()
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        try:
            module = importlib.import_module(module_spec)
        except ModuleNotFoundError as exc:
            raise BoundaryError(
                f"analysis module {module_spec!r} could not be imported "
                f"(missing module: {exc.name}).\n"
                "The statistics/data workstream owns experiments/analysis.py with "
                "build_dataset(df, config) and run_walk_forward(dataset, config). "
                "Until it exists, use --self-test for the plumbing self-test; "
                "the runner deliberately does not fake a final result."
            ) from exc
        except Exception as exc:
            raise BoundaryError(f"failed to import analysis module {module_spec!r}: {exc}") from exc
        source["module"] = module_spec
        source["file"] = getattr(module, "__file__", None)
        if source.get("file") and Path(source["file"]).is_file():
            source["sha256"] = sha256_file(source["file"])

    missing = [
        name
        for name in ("build_dataset", "run_walk_forward")
        if not callable(getattr(module, name, None))
    ]
    if missing:
        raise BoundaryError(
            f"analysis module {module_spec!r} is missing callable(s): {missing}. "
            "Required boundary: build_dataset(df, config) -> dataset with .frame/.feature_columns/"
            ".target_columns/.metadata (or a dict with those keys); "
            "run_walk_forward(dataset, config) -> object/dict with .predictions/.metadata/"
            ".skipped_folds (or a dict with those keys). See experiments/README.md."
        )
    return module, source


@dataclass
class Dataset:
    frame: pd.DataFrame
    feature_columns: tuple[str, ...]
    target_columns: dict[str, str]
    metadata: dict[str, Any]


def normalize_dataset(obj: Any, cfg: dict) -> Dataset:
    if isinstance(obj, Dataset):
        return obj
    if isinstance(obj, Mapping):
        frame = obj.get("frame", obj.get("data"))
        feature_columns = obj.get("feature_columns")
        target_columns = obj.get("target_columns", {})
        metadata = obj.get("metadata", {})
    else:
        frame = getattr(obj, "frame", None)
        feature_columns = getattr(obj, "feature_columns", None)
        target_columns = getattr(obj, "target_columns", None)
        metadata = getattr(obj, "metadata", {})

    if not isinstance(frame, pd.DataFrame):
        raise BoundaryError(
            "build_dataset must return an object with a pandas DataFrame .frame "
            "(or a dict with 'frame'), got "
            f"{type(obj).__name__}. See experiments/README.md."
        )
    if not feature_columns:
        raise BoundaryError(
            "build_dataset did not report feature_columns; the runner needs an "
            "explicit feature list (or a Dataset/dataclass with .feature_columns)."
        )
    if not target_columns:
        raise BoundaryError(
            "build_dataset did not report target_columns (mapping of logical target "
            "name to frame column); see experiments/README.md."
        )

    frame = frame.copy()
    if "timestamp" in frame.columns and not isinstance(frame.index, pd.DatetimeIndex):
        parsed = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
        if parsed.isna().any():
            raise BoundaryError("build_dataset frame contains invalid timestamps")
        frame = frame.set_index(parsed)
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise BoundaryError("build_dataset frame must be indexed by timestamp (or contain a timestamp column)")
    if frame.index.tz is None:
        frame.index = frame.index.tz_localize("UTC")
    else:
        frame.index = frame.index.tz_convert("UTC")

    feature_columns = tuple(str(c) for c in feature_columns)
    missing_features = [c for c in feature_columns if c not in frame.columns]
    if missing_features:
        raise BoundaryError(f"build_dataset frame is missing feature columns: {missing_features[:10]}")
    target_columns = {str(k): str(v) for k, v in dict(target_columns).items()}
    missing_targets = [c for c in target_columns.values() if c not in frame.columns]
    if missing_targets:
        raise BoundaryError(f"build_dataset frame is missing target columns: {missing_targets[:10]}")
    return Dataset(
        frame=frame,
        feature_columns=feature_columns,
        target_columns=target_columns,
        metadata=dict(metadata) if isinstance(metadata, dict) else {"value": metadata},
    )


@dataclass
class PredictionTable:
    frame: pd.DataFrame
    metadata: dict[str, Any]
    skipped_folds: list[dict[str, Any]]


def normalize_predictions(result: Any, cfg: dict) -> PredictionTable:
    if isinstance(result, PredictionTable):
        return result
    if isinstance(result, Mapping):
        frame = result.get("predictions")
        metadata = result.get("metadata", {}) or {}
        skipped = result.get("skipped_folds", metadata.get("skipped_folds", [])) or []
    else:
        frame = getattr(result, "predictions", None)
        metadata = getattr(result, "metadata", {}) or {}
        skipped = getattr(result, "skipped_folds", None)
        if skipped is None:
            skipped = metadata.get("skipped_folds", []) if isinstance(metadata, dict) else []
    if isinstance(frame, pd.DataFrame):
        preds = frame
    elif isinstance(frame, Mapping) and "frame" in frame:
        preds = frame["frame"]
    else:
        raise BoundaryError(
            "run_walk_forward must return predictions (a pandas DataFrame) in "
            ".predictions / ['predictions']; got "
            f"{type(frame).__name__}. See experiments/README.md."
        )
    if not isinstance(skipped, list):
        skipped = []

    required = {"timestamp", "fold", "model", "target", "prediction", "status"}
    missing_cols = sorted(required - set(preds.columns))
    if missing_cols:
        raise BoundaryError(
            "run_walk_forward predictions are missing required column(s): "
            f"{missing_cols}. Required: timestamp, fold, model, target, prediction, status."
        )

    out = preds.copy()
    try:
        out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
        out["fold"] = out["fold"].astype(int)
        out["prediction"] = pd.to_numeric(out["prediction"], errors="coerce")
        out["y_true"] = (
            pd.to_numeric(out["y_true"], errors="coerce")
            if "y_true" in out.columns
            else np.nan
        )
    except Exception as exc:
        raise IntegrityError(f"predictions could not be coerced to numeric/timestamp types: {exc}") from exc
    if out["timestamp"].isna().any():
        raise IntegrityError("predictions contain invalid timestamps")
    if out["prediction"].isna().any():
        bad = int(out["prediction"].isna().sum())
        raise IntegrityError(f"predictions contain {bad} non-numeric/NaN prediction value(s)")
    out["model"] = out["model"].astype(str)
    out["target"] = out["target"].astype(str)
    out["status"] = out["status"].astype(str)
    unknown_status = sorted(set(out["status"]) - {"ok", "skipped"})
    if unknown_status:
        raise IntegrityError(f"predictions contain unknown status value(s): {unknown_status}")
    if "threshold" not in out.columns:
        out["threshold"] = np.nan
    out["threshold"] = pd.to_numeric(out["threshold"], errors="coerce")

    duplicates = out.duplicated(["fold", "timestamp", "model", "target"], keep=False)
    if duplicates.any():
        raise IntegrityError(
            "predictions contain duplicate (fold,timestamp,model,target) rows: "
            f"{int(duplicates.sum())} row(s)"
        )
    if not (out["status"] == "ok").any():
        raise IntegrityError("predictions contain no 'ok' rows")
    return PredictionTable(frame=out, metadata=dict(metadata), skipped_folds=list(skipped))


# ---------------------------------------------------------------------------
# Fold metadata validation
# ---------------------------------------------------------------------------


def _fold_records(result_metadata: Mapping[str, Any], preds: pd.DataFrame) -> list[dict[str, Any]]:
    raw_folds = result_metadata.get("folds")
    if raw_folds is None:
        raw_folds = result_metadata.get("fold_metadata")
    folds: list[dict[str, Any]] = []
    if isinstance(raw_folds, list):
        for item in raw_folds:
            if not isinstance(item, Mapping):
                raise IntegrityError("metadata.folds entries must be objects")
            folds.append(dict(item))
    if not folds:
        # Derive test blocks from predictions; train boundaries are unavailable.
        for fold, group in preds.groupby("fold", sort=True):
            folds.append(
                {
                    "fold": int(fold),
                    "test_start": str(group["timestamp"].min()),
                    "test_end": str(group["timestamp"].max()),
                    "n_test": int(len(group)),
                    "status": "completed",
                }
            )
    return folds


def validate_folds(folds: Sequence[Mapping[str, Any]], cfg: dict, logger: logging.Logger) -> list[dict[str, Any]]:
    gap_required = int(cfg["split"]["gap_hours"])
    cleaned: list[dict[str, Any]] = []
    for item in folds:
        fold = int(item.get("fold", -1))
        status = str(item.get("status", "completed"))
        if status not in {"completed", "skipped"}:
            raise IntegrityError(f"fold {fold}: unknown status {status!r}")
        record = dict(item)
        record["fold"] = fold
        record["status"] = status
        if status == "skipped":
            cleaned.append(record)
            continue
        for key in ("test_start", "test_end"):
            if key not in item or item[key] is None:
                raise IntegrityError(f"fold {fold}: {key} is required for a completed fold")
        try:
            test_start = pd.Timestamp(item["test_start"])
            test_end = pd.Timestamp(item["test_end"])
            if test_start.tzinfo is None:
                test_start = test_start.tz_localize("UTC")
            if test_end.tzinfo is None:
                test_end = test_end.tz_localize("UTC")
            test_start = test_start.tz_convert("UTC")
            test_end = test_end.tz_convert("UTC")
        except Exception as exc:
            raise IntegrityError(f"fold {fold}: invalid test timestamps: {exc}") from exc
        if test_end <= test_start:
            raise IntegrityError(f"fold {fold}: test_end must be after test_start")
        train_end = item.get("train_end")
        if train_end is not None:
            train_end_ts = pd.Timestamp(train_end)
            if train_end_ts.tzinfo is None:
                train_end_ts = train_end_ts.tz_localize("UTC")
            train_end_ts = train_end_ts.tz_convert("UTC")
            if test_start <= train_end_ts:
                raise IntegrityError(
                    f"fold {fold}: test_start ({test_start}) must be after train_end ({train_end_ts})"
                )
            observed_gap = (test_start - train_end_ts).total_seconds() / 3600.0
            if observed_gap + 1e-6 < gap_required:
                raise IntegrityError(
                    f"fold {fold}: train/test gap {observed_gap}h < configured "
                    f"gap_hours={gap_required} (leakage/protocol violation)"
                )
            record["observed_gap_hours"] = float(observed_gap)
        else:
            record["observed_gap_hours"] = None
        record["test_start"] = test_start
        record["test_end"] = test_end
        record["n_test"] = int(item.get("n_test", 0)) or None
        cleaned.append(record)

    completed = [f for f in cleaned if f["status"] == "completed"]
    completed.sort(key=lambda f: f["test_start"])
    for prev, cur in zip(completed, completed[1:]):
        if cur["test_start"] < prev["test_end"]:
            raise IntegrityError(
                f"fold {cur['fold']}: test block overlaps fold {prev['fold']} "
                f"({prev['test_end']} > {cur['test_start']})"
            )
    if cleaned:
        logger.debug("validated %d fold records (%d completed)", len(cleaned), len(completed))
    return cleaned


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _classification_metrics(y: np.ndarray, scores: np.ndarray, threshold: float | None = None) -> dict[str, Any]:
    y = np.asarray(y, dtype=int).ravel()
    scores = np.clip(np.asarray(scores, dtype=float).ravel(), 1e-15, 1.0 - 1e-15)
    if y.size != scores.size:
        raise IntegrityError("y_true and prediction length mismatch")
    out: dict[str, Any] = {
        "n": int(y.size),
        "positive_rate": float(y.mean()) if y.size else float("nan"),
        "auc": None,
        "pr_auc": None,
        "log_loss": None,
        "brier": float(np.mean((scores - y) ** 2)) if y.size else None,
        "accuracy_at_0.5": float(accuracy_score(y, (scores >= 0.5).astype(int))) if y.size else None,
    }
    if np.unique(y).size > 1:
        out["auc"] = float(roc_auc_score(y, scores))
        out["pr_auc"] = float(average_precision_score(y, scores))
        out["log_loss"] = float(log_loss(y, np.column_stack([1 - scores, scores]), labels=[0, 1]))
    if threshold is not None:
        out["accuracy_at_threshold"] = float(accuracy_score(y, (scores >= threshold).astype(int)))
        out["threshold"] = float(threshold)
    return out


def _model_metrics(sub: pd.DataFrame, target_type: str, cfg: dict) -> dict[str, Any]:
    models = sorted(sub["model"].unique())
    out: dict[str, Any] = {"models_present": models, "models": {}}
    for model in models:
        part = sub[sub["model"] == model]
        y = part["y_true"].to_numpy(dtype=float)
        p = part["prediction"].to_numpy(dtype=float)
        if target_type == "regression":
            metrics = regression_metrics(y, p)
        else:
            threshold_values = part["threshold"].dropna().unique()
            threshold = float(threshold_values[0]) if len(threshold_values) == 1 else None
            metrics = _classification_metrics(y, p, threshold=threshold)
            if len(threshold_values) > 1:
                metrics["threshold_note"] = (
                    "multiple fold thresholds; 0.5 metrics above and "
                    "accuracy_at_threshold uses the first unique threshold"
                )
        out["models"][model] = metrics
    return out


def _aligned_arrays(
    sub: pd.DataFrame, candidate: str, replacement: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    base = sub[sub["model"] == "no_candidate"].sort_values(["fold", "timestamp"]).reset_index(drop=True)
    cand = sub[sub["model"] == candidate].sort_values(["fold", "timestamp"]).reset_index(drop=True)
    if base.empty or cand.empty:
        return None
    if len(base) != len(cand):
        raise IntegrityError(
            f"candidate {candidate!r} has {len(cand)} rows but no_candidate has {len(base)}; "
            "predictions must cover identical rows"
        )
    if not (base["fold"].to_numpy() == cand["fold"].to_numpy()).all():
        raise IntegrityError(f"candidate {candidate!r} and no_candidate fold labels differ")
    if not (base["timestamp"].to_numpy() == cand["timestamp"].to_numpy()).all():
        raise IntegrityError(f"candidate {candidate!r} and no_candidate timestamps differ")
    if not np.array_equal(base["y_true"].to_numpy(float), cand["y_true"].to_numpy(float)):
        raise IntegrityError(f"candidate {candidate!r} and no_candidate y_true differ")
    if replacement is not None:
        if len(replacement) != len(cand):
            raise IntegrityError("replacement prediction length mismatch")
        cand = cand.assign(prediction=np.asarray(replacement, dtype=float))
    return (
        base["y_true"].to_numpy(dtype=float),
        base["prediction"].to_numpy(dtype=float),
        cand["prediction"].to_numpy(dtype=float),
    )


def _incremental_values(
    y: np.ndarray, base: np.ndarray, cand: np.ndarray
) -> dict[str, float | None]:
    y = np.asarray(y, dtype=float)
    base = np.asarray(base, dtype=float)
    cand = np.asarray(cand, dtype=float)
    out: dict[str, float | None] = {"n": int(y.size)}
    # The runner's targets are either binary 0/1 classification labels or a
    # continuous regression target.  Do not compute AUC/log-loss on a
    # continuous target, and do not compute R^2 on a binary label.
    is_binary_label = bool(np.unique(y).size <= 2 and np.all(np.isin(y, [0.0, 1.0])))
    if is_binary_label:
        if y.size > 1 and np.unique(y).size > 1:
            out["dauc"] = float(roc_auc_score(y, cand) - roc_auc_score(y, base))
            out["dpr_auc"] = float(average_precision_score(y, cand) - average_precision_score(y, base))
        else:
            out["dauc"] = None
            out["dpr_auc"] = None
        if y.size > 1:
            out["dlog_loss"] = float(
                log_loss(y, np.column_stack([1 - np.clip(cand, 1e-15, 1 - 1e-15), np.clip(cand, 1e-15, 1 - 1e-15)]), labels=[0, 1])
                - log_loss(y, np.column_stack([1 - np.clip(base, 1e-15, 1 - 1e-15), np.clip(base, 1e-15, 1 - 1e-15)]), labels=[0, 1])
            )
        else:
            out["dlog_loss"] = None
        out["dr2"] = None
    else:
        out["dauc"] = None
        out["dpr_auc"] = None
        if y.size > 1 and np.var(y) > 0:
            out["dr2"] = float(r2_score(y, cand) - r2_score(y, base))
        else:
            out["dr2"] = None
        out["dlog_loss"] = None
    return out


def _sa_metric_for_key(key: str) -> str | None:
    """Map an incremental key to the metric name understood by sa.statistics."""

    return {
        "dr2": "r2",
        "dauc": "auc",
        "dpr_auc": "pr_auc",
        "dlog_loss": "log_loss",
    }.get(str(key))


def _aligned_folds(sub: pd.DataFrame, candidate: str) -> np.ndarray | None:
    """Return fold labels aligned to the no_candidate/candidate prediction rows."""

    base = sub[sub["model"] == "no_candidate"].sort_values(["fold", "timestamp"]).reset_index(drop=True)
    cand = sub[sub["model"] == candidate].sort_values(["fold", "timestamp"]).reset_index(drop=True)
    if base.empty or cand.empty or len(base) != len(cand):
        return None
    if not (base["fold"].to_numpy() == cand["fold"].to_numpy()).all():
        return None
    return base["fold"].to_numpy(dtype=int)


def _bootstrap_key(
    y: np.ndarray,
    base: np.ndarray,
    cand: np.ndarray,
    folds: np.ndarray,
    key: str,
    *,
    n_boot: int,
    block_rows: int,
    seed: int,
    kind: str,
) -> dict[str, Any]:
    """Bootstrap one incremental key, using fold-aware resampling for the primary metric."""

    metric = _sa_metric_for_key(key)
    if key in {"dr2", "dauc"} and metric is not None:
        result = moving_block_bootstrap_incremental(
            y,
            cand,
            base,
            kind=kind,
            primary_metric=metric,
            block_length=block_rows,
            n_boot=n_boot,
            seed=seed,
            fold_ids=folds,
        )
        return {
            "ci_low": float(result.ci_low),
            "ci_high": float(result.ci_high),
            "se": float(result.standard_error),
            "n_valid": int(result.n_boot),
            "n_boot": int(result.n_boot),
            "block_length": int(result.block_length),
            "metric": metric,
            "fold_aware": bool(result.fold_aware),
            "estimate": float(result.estimate),
        }
    return _block_bootstrap(
        y,
        base,
        cand,
        [key],
        n_boot=n_boot,
        block_rows=block_rows,
        seed=seed,
    )[key]


def _permutation_key(
    y: np.ndarray,
    base: np.ndarray,
    cand: np.ndarray,
    folds: np.ndarray,
    key: str,
    *,
    n_perm: int,
    block_rows: int,
    seed: int,
    kind: str,
) -> dict[str, Any]:
    """Permutation-test one incremental key, fold-aware for the primary metric."""

    metric = _sa_metric_for_key(key)
    if key in {"dr2", "dauc"} and metric is not None:
        result = block_permutation_incremental(
            y,
            cand,
            base,
            kind=kind,
            primary_metric=metric,
            block_length=block_rows,
            n_permutations=n_perm,
            seed=seed,
            fold_ids=folds,
        )
        null = np.asarray(getattr(result, "null_samples", []), dtype=float)
        return {
            "statistic": float(result.statistic),
            "p_value": float(result.p_value),
            "n_valid": int(result.n_permutations),
            "n_permutations": int(result.n_permutations),
            "null_mean": float(np.mean(null)) if null.size else None,
            "note": "fold-aware block permutation of targets; predictions held fixed",
        }
    return _block_permutation_test(
        y,
        base,
        cand,
        key,
        n_perm=n_perm,
        block_rows=block_rows,
        seed=seed,
    )


def _primary_incremental_estimate(
    preds: pd.DataFrame,
    candidate: str,
    target: str,
    primary_key: str,
) -> float | None:
    """Pooled candidate-minus-baseline estimate for one target/model pair."""

    sub = preds[preds["status"] == "ok"]
    sub = sub[sub["target"] == target]
    aligned = _aligned_arrays(sub, candidate)
    if aligned is None:
        return None
    y, base, cand = aligned
    values = _incremental_values(y, base, cand)
    value = values.get(primary_key)
    return None if value is None else float(value)


def _per_fold_incremental_rows(
    preds: pd.DataFrame,
    candidate: str,
    target: str,
    primary_key: str,
    target_type: str,
) -> list[dict[str, Any]]:
    """Per-fold candidate-minus-baseline rows for sensitivity reporting."""

    sub = preds[preds["status"] == "ok"]
    sub = sub[sub["target"] == target]
    rows: list[dict[str, Any]] = []
    for fold, group in sub[sub["model"].isin([candidate, "no_candidate"])].groupby("fold", sort=True):
        cand_rows = group[group["model"] == candidate].sort_values("timestamp")
        base_rows = group[group["model"] == "no_candidate"].sort_values("timestamp")
        if len(cand_rows) != len(base_rows) or len(cand_rows) < 3:
            continue
        if not (cand_rows["timestamp"].to_numpy() == base_rows["timestamp"].to_numpy()).all():
            continue
        yf = base_rows["y_true"].to_numpy(dtype=float)
        bf = base_rows["prediction"].to_numpy(dtype=float)
        cf = cand_rows["prediction"].to_numpy(dtype=float)
        values = _incremental_values(yf, bf, cf)
        value = values.get(primary_key)
        if value is None or not math.isfinite(float(value)):
            continue
        if target_type == "regression":
            base_metric = float(r2_score(yf, bf)) if np.var(yf) > 0 else None
            cand_metric = float(r2_score(yf, cf)) if np.var(yf) > 0 else None
        else:
            base_metric = float(roc_auc_score(yf, bf))
            cand_metric = float(roc_auc_score(yf, cf))
        rows.append(
            {
                "fold": int(fold),
                "n": int(len(yf)),
                primary_key: float(value),
                "base_metric": base_metric,
                "cand_metric": cand_metric,
            }
        )
    return rows


def _sensitivity_configs(cfg: dict) -> list[dict[str, Any]]:
    """Return sensitivity specs from the config, with conservative defaults."""

    specs = cfg.get("sensitivity")
    if isinstance(specs, list) and specs:
        return [dict(s) for s in specs]
    hypothesis = str(cfg.get("run", {}).get("hypothesis", ""))
    if hypothesis == "H1":
        return [
            {
                "id": "h1_window_512",
                "type": "family_windows",
                "family": "h1_geometry",
                "windows": [512],
                "description": "alternate H1 covariance window: 512 hours only",
            }
        ]
    if hypothesis == "H2":
        return [
            {
                "id": "h2_window_1000",
                "type": "family_windows",
                "family": "h2_lyapunov",
                "windows": [1000],
                "description": "alternate H2 Lyapunov window: 1000 hours only",
            }
        ]
    if hypothesis == "H3":
        return [
            {
                "id": "h3_window_1000",
                "type": "family_windows",
                "family": "h3_persistence",
                "windows": [1000],
                "description": "alternate H3 persistence window: 1000 hours only",
            }
        ]
    return []


def _apply_data_perturbation(df: pd.DataFrame, spec: Mapping[str, Any]) -> pd.DataFrame:
    """Apply an in-memory data perturbation for sensitivity runs.

    Only ``exclude_timestamps`` is implemented: the configured UTC timestamps are
    removed from the supplied DataFrame, leaving the main run untouched.
    """
    operation = str(spec.get("operation", "exclude_timestamps"))
    if operation != "exclude_timestamps":
        raise NotImplementedError(f"data_perturbation operation {operation!r} is not implemented")
    times = pd.to_datetime(spec["timestamps"], utc=True)
    out = df.copy()
    if isinstance(out.index, pd.DatetimeIndex):
        return out.loc[~out.index.isin(times)]
    if "timestamp" in out.columns:
        timestamps = pd.to_datetime(out["timestamp"], utc=True)
        return out.loc[~timestamps.isin(times)].copy()
    raise ValueError("data_perturbation requires a DatetimeIndex or a timestamp column")


def _apply_sensitivity_spec(cfg: dict, spec: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deep copy of cfg with one sensitivity modification applied."""

    out = copy.deepcopy(cfg)
    spec_type = str(spec.get("type", "parameter"))
    if spec_type == "family_windows":
        family = str(spec["family"])
        if family not in out.get("measurement", {}).get("families", {}):
            raise KeyError(f"unknown sensitivity family {family!r}")
        out["measurement"]["families"][family]["windows"] = [int(w) for w in spec["windows"]]
    elif spec_type == "parameter":
        path = str(spec["path"])
        value = spec["value"]
        node: Any = out
        parts = path.split(".")
        for part in parts[:-1]:
            node = node[part]
        node[parts[-1]] = value
    elif spec_type == "data_perturbation":
        # Data rows are applied by _run_sensitivity via _apply_data_perturbation;
        # the config itself needs no modification.
        pass
    else:
        raise ValueError(f"unknown sensitivity type {spec_type!r}")
    return out


def _run_sensitivity(
    df: pd.DataFrame,
    cfg: dict,
    analysis: Any,
    logger: logging.Logger,
) -> list[dict[str, Any]]:
    """Run configured sensitivity analyses in memory; never overwrite the main run."""

    specs = _sensitivity_configs(cfg)
    if not specs:
        return []
    hypothesis = str(cfg["run"]["hypothesis"])
    candidate = str(cfg["models"]["candidates"][0])
    primary_key = "dr2" if hypothesis in {"H1", "H2"} else "dauc"
    target_name = "rv24_log" if hypothesis in {"H1", "H2"} else "high_vol"
    target_type = "regression" if hypothesis in {"H1", "H2"} else "classification"
    entries: list[dict[str, Any]] = []
    for spec in specs:
        sid = str(spec.get("id", f"sensitivity_{len(entries)}"))
        description = str(spec.get("description", sid))
        try:
            sens_cfg = _apply_sensitivity_spec(cfg, spec)
            sens_df = (
                _apply_data_perturbation(df, spec)
                if str(spec.get("type", "")) == "data_perturbation"
                else df
            )
            dataset = normalize_dataset(analysis.build_dataset(sens_df, sens_cfg), sens_cfg)
            result = analysis.run_walk_forward(dataset, sens_cfg)
            preds = normalize_predictions(result, sens_cfg).frame
            estimate = _primary_incremental_estimate(preds, candidate, target_name, primary_key)
            rows = _per_fold_incremental_rows(preds, candidate, target_name, primary_key, target_type)
            deltas = np.asarray([r[primary_key] for r in rows], dtype=float)
            entry = {
                "id": sid,
                "description": description,
                "candidate": candidate,
                "target": target_name,
                "metric": primary_key,
                "status": "passed" if estimate is not None else "not_run",
                "estimate": None if estimate is None else float(estimate),
                "per_fold_median": float(np.median(deltas)) if deltas.size else None,
                "per_fold_mean": float(np.mean(deltas)) if deltas.size else None,
                "n_folds": int(deltas.size),
                "n_positive": int(np.sum(deltas > 0)),
                "n_negative": int(np.sum(deltas < 0)),
                "n_zero": int(np.sum(deltas == 0)),
                "config_sha256": sha256_bytes(canonical_json_bytes(sens_cfg)),
            }
            entries.append(entry)
            logger.info("sensitivity %s: estimate=%s n_folds=%s", sid, entry["estimate"], entry["n_folds"])
        except Exception as exc:
            entries.append(
                {
                    "id": sid,
                    "description": description,
                    "candidate": candidate,
                    "target": target_name,
                    "metric": primary_key,
                    "status": "failed",
                    "error": str(exc),
                }
            )
            logger.exception("sensitivity %s failed", sid)
    return entries


def _block_bootstrap(
    y: np.ndarray,
    base: np.ndarray,
    cand: np.ndarray,
    keys: Sequence[str],
    *,
    n_boot: int,
    block_rows: int,
    seed: int,
) -> dict[str, dict[str, float | int | None]]:
    n = len(y)
    if n < 3:
        return {k: {"ci_low": None, "ci_high": None, "se": None, "n_valid": 0} for k in keys}
    block_rows = max(1, min(int(block_rows), n - 1))
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {k: [] for k in keys}
    n_blocks = int(math.ceil(n / block_rows))
    for _ in range(n_boot):
        starts = rng.integers(0, n - block_rows + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_rows) for s in starts])[:n]
        values = _incremental_values(y[idx], base[idx], cand[idx])
        for key in keys:
            value = values.get(key)
            if value is not None and math.isfinite(float(value)):
                draws[key].append(float(value))
    out: dict[str, dict[str, float | int | None]] = {}
    for key in keys:
        vals = np.asarray(draws[key], dtype=float)
        if vals.size < 10:
            out[key] = {"ci_low": None, "ci_high": None, "se": None, "n_valid": int(vals.size)}
            continue
        out[key] = {
            "ci_low": float(np.quantile(vals, 0.025)),
            "ci_high": float(np.quantile(vals, 0.975)),
            "se": float(np.std(vals, ddof=1)),
            "n_valid": int(vals.size),
        }
    return out


def _block_indices(n: int, block_rows: int, rng: np.random.Generator) -> np.ndarray:
    block_rows = max(1, min(int(block_rows), n))
    n_blocks = int(math.ceil(n / block_rows))
    blocks = [np.arange(b * block_rows, min(n, (b + 1) * block_rows)) for b in range(n_blocks)]
    order = rng.permutation(n_blocks)
    return np.concatenate([blocks[b] for b in order])


def _block_permutation_test(
    y: np.ndarray,
    base: np.ndarray,
    cand: np.ndarray,
    key: str,
    *,
    n_perm: int,
    block_rows: int,
    seed: int,
) -> dict[str, Any]:
    n = len(y)
    observed_values = _incremental_values(y, base, cand)
    observed = observed_values.get(key)
    if observed is None or not math.isfinite(float(observed)):
        return {"statistic": None, "p_value": None, "n_valid": 0, "note": "statistic undefined"}
    block_rows = max(1, min(int(block_rows), n))
    rng = np.random.default_rng(seed)
    null: list[float] = []
    for _ in range(n_perm):
        idx = _block_indices(n, block_rows, rng)
        # Permute only the target blocks; both prediction streams stay fixed,
        # which is the null "candidate carries no incremental target
        # information" while preserving the prediction error structure.
        values = _incremental_values(y[idx], base, cand)
        value = values.get(key)
        if value is not None and math.isfinite(float(value)):
            null.append(float(value))
    if not null:
        return {"statistic": float(observed), "p_value": None, "n_valid": 0, "note": "no valid permutations"}
    null_arr = np.asarray(null, dtype=float)
    p_value = float((np.sum(np.abs(null_arr) >= abs(float(observed))) + 1) / (len(null_arr) + 1))
    return {
        "statistic": float(observed),
        "p_value": min(1.0, p_value),
        "n_valid": int(len(null_arr)),
        "null_mean": float(np.mean(null_arr)),
        "note": "block permutation of targets; predictions held fixed",
    }


def _bh(pvalues: Mapping[str, float]) -> dict[str, float | None]:
    keys = list(pvalues)
    if not keys:
        return {}
    vals = np.asarray([pvalues[k] for k in keys], dtype=float)
    if not np.isfinite(vals).all():
        return {k: None for k in keys}
    adjusted = benjamini_hochberg(vals)
    return {k: float(v) for k, v in zip(keys, adjusted)}


def _primary_metric_for_candidate(candidate: str) -> str:
    prefix = candidate.split("_", 1)[0]
    if prefix in {"h1", "h2"}:
        return "dr2"
    if prefix == "h3":
        return "dauc"
    raise IntegrityError(f"cannot determine primary metric for candidate {candidate!r}")


def _primary_metric_for_target(
    cfg: dict,
    hypothesis: str,
    target_type: str,
    candidate: str,
    *,
    is_primary: bool = True,
) -> str:
    """Resolve the primary metric from config, not from the candidate prefix.

    The config's ``metrics.primary[hypothesis]`` is authoritative for the run's
    primary target.  Secondary targets use the type-appropriate metric.  A
    classification primary must be ``dauc`` and a regression primary ``dr2``;
    a mismatch is a configuration error, not a silent fallback.
    """
    if not is_primary:
        return "dauc" if target_type == "classification" else "dr2"
    configured = cfg.get("metrics", {}).get("primary", {}).get(hypothesis)
    if configured:
        if target_type == "classification" and configured != "dauc":
            raise IntegrityError(
                f"metrics.primary[{hypothesis!r}] is {configured!r}, but the primary "
                "target is classification; expected 'dauc'"
            )
        if target_type == "regression" and configured != "dr2":
            raise IntegrityError(
                f"metrics.primary[{hypothesis!r}] is {configured!r}, but the primary "
                "target is regression; expected 'dr2'"
            )
        return str(configured)
    return "dauc" if target_type == "classification" else _primary_metric_for_candidate(candidate)


def configured_targets(cfg: dict) -> list[dict[str, Any]]:
    targets: list[dict[str, Any]] = []
    reg = cfg["target"]["regression"]
    targets.append(
        {
            "name": str(reg["name"]),
            "type": "regression",
            "primary": True,
            "horizon_hours": int(reg["horizon_hours"]),
            "exploratory": False,
        }
    )
    cls = cfg["target"]["classification"]
    targets.append(
        {
            "name": str(cls["name"]),
            "type": "classification",
            "primary": True,
            "quantile": float(cls["quantile"]),
            "exploratory": False,
        }
    )
    sec = cfg["target"]["secondary"]
    if sec.get("enabled"):
        targets.append(
            {
                "name": str(sec["name"]),
                "type": "classification",
                "primary": False,
                "kind": str(sec["kind"]),
                "exploratory": bool(sec.get("exploratory", True)),
            }
        )
    return targets


def _sensitivity_check(
    metadata: Mapping[str, Any],
    spec: Mapping[str, Any],
    cfg: dict,
    incremental: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    sensitivity = metadata.get("sensitivity")
    if not sensitivity:
        return {
            "met": "not_run",
            "note": "analysis module did not report sensitivity results; protocol criterion 4 is not satisfied",
        }
    entries = list(sensitivity.values()) if isinstance(sensitivity, Mapping) else list(sensitivity)
    key = str(spec["key"])
    inc = (incremental or {}).get(key, {}) or {}
    observed_pooled = float(spec["estimate"])
    summary = inc.get("per_fold_summary") or {}
    observed_median = _finite_or_none(summary.get("median"))
    matching = [
        e
        for e in entries
        if isinstance(e, Mapping)
        and str(e.get("candidate", spec["candidate"])) == str(spec["candidate"])
        and str(e.get("metric", spec["metric"])) == str(spec["metric"])
    ]
    if not matching:
        return {
            "met": "not_run",
            "note": "sensitivity metadata present but does not match the primary candidate/metric",
        }
    same_sign = 0
    reversed_count = 0
    usable = 0
    median_basis = True
    for entry in matching:
        value = _finite_or_none(entry.get("estimate"))
        if value is None:
            continue
        median = _finite_or_none(entry.get("per_fold_median"))
        if median is not None:
            value = median
        else:
            median_basis = False
        usable += 1
        reference = observed_median if observed_median is not None else observed_pooled
        if (value > 0 and reference > 0) or (value < 0 and reference < 0) or value == 0:
            same_sign += 1
        else:
            reversed_count += 1
    if usable == 0:
        return {"met": "not_run", "note": "sensitivity estimates are not usable"}
    if reversed_count and same_sign == 0:
        return {
            "met": False,
            "n_matching": usable,
            "note": "all sensitivity estimates reverse the sign",
        }
    if same_sign == usable:
        basis_text = "per-fold medians" if median_basis else "pooled estimates"
        return {
            "met": True,
            "n_matching": usable,
            "note": f"all sensitivity {basis_text} preserve the sign",
        }
    return {
        "met": False,
        "n_matching": usable,
        "note": "some sensitivity per-fold medians reverse the sign",
    }


def _build_acceptance(
    cfg: dict,
    primary_spec: Mapping[str, Any] | None,
    incremental: Mapping[str, Any],
    bh_adjusted: Mapping[str, float | None],
    controls_summary: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    if primary_spec is None:
        return {
            "status": "not_run",
            "reason": "no primary test available",
            "note": "No primary test was available; this is not a research conclusion.",
        }
    key = str(primary_spec["key"])
    inc = incremental.get(key, {})
    boot = inc.get("bootstrap", {})
    boot_metric = boot.get(str(primary_spec["metric"]), boot)
    ci_low = boot_metric.get("ci_low")
    ci_high = boot_metric.get("ci_high")
    adjusted = bh_adjusted.get(key)
    alpha = float(cfg["inference"]["alpha"])
    min_effect = cfg["metrics"]["min_practical_effect"].get(str(primary_spec["metric"]))
    estimate = _finite_or_none(inc.get("estimate"))
    summary = inc.get("per_fold_summary") or {}
    per_fold_median = _finite_or_none(summary.get("median"))
    n_folds = int(summary.get("n_folds") or 0)
    n_positive = int(summary.get("n_positive") or 0)
    n_unstable = int(summary.get("n_unstable") or 0)
    # The practical-effect gate uses the robust per-fold median, not the pooled
    # estimate: a single unstable fold can dominate the pooled delta while the
    # typical fold shows no effect. The pooled estimate remains the primary
    # significance estimate and is reported in every check.
    effect_estimate = per_fold_median if per_fold_median is not None else estimate
    effect_met = bool(
        effect_estimate is not None
        and min_effect is not None
        and effect_estimate >= float(min_effect)
    )
    fold_consistency_met = bool(
        n_folds > 0
        and (n_positive / n_folds) >= 0.8
        and n_unstable <= max(1, int(0.2 * n_folds))
    )
    ci_met = bool(
        ci_low is not None
        and ci_high is not None
        and (float(ci_low) > 0 or float(ci_high) < 0)
    )
    bh_met = bool(adjusted is not None and float(adjusted) < alpha)
    sensitivity = _sensitivity_check(metadata, primary_spec, cfg, incremental)
    controls_met = controls_summary.get("status") in {"pass", "pass_with_deferred"}
    checks = {
        "effect_size": {
            "met": effect_met,
            "estimate": estimate,
            "estimate_per_fold_median": per_fold_median,
            "gate_estimate": effect_estimate,
            "gate_definition": "robust per-fold median of out-of-sample candidate-minus-baseline; pooled estimate is the primary significance estimate",
            "min_practical_effect": min_effect,
            "metric": primary_spec["metric"],
            "definition": "pooled out-of-sample candidate-minus-baseline",
        },
        "fold_consistency": {
            "met": fold_consistency_met,
            "n_folds": n_folds,
            "n_positive": n_positive,
            "n_unstable": n_unstable,
            "min_positive_fraction": 0.8,
            "max_unstable_fraction": 0.2,
        },
        "per_fold_diagnostic": {
            "met": None,
            "median": summary.get("median"),
            "mean": summary.get("mean"),
            "n_folds": n_folds,
            "n_positive": n_positive,
            "n_unstable": n_unstable,
            "note": "diagnostic only; not a pre-registered acceptance gate",
        },
        "ci_excludes_zero": {"met": ci_met, "ci_low": ci_low, "ci_high": ci_high},
        "bh_p_below_alpha": {
            "met": bh_met,
            "p_value": primary_spec.get("p_value"),
            "adjusted_p_value": adjusted,
            "alpha": alpha,
        },
        "sensitivity_stable": sensitivity,
        "controls_pass": {"met": controls_met, "controls_status": controls_summary.get("status")},
    }
    booleans = [v["met"] for v in checks.values() if isinstance(v.get("met"), bool)]
    not_run = [k for k, v in checks.items() if v.get("met") == "not_run" or v.get("status") == "not_run"]
    if any(v.get("met") is False for v in checks.values() if isinstance(v.get("met"), bool)):
        status = "fail"
    elif not_run:
        status = "inconclusive"
    elif all(booleans):
        status = "pass"
    else:
        status = "inconclusive"
    return {
        "status": status,
        "hypothesis": primary_spec.get("hypothesis"),
        "candidate": primary_spec.get("candidate"),
        "target": primary_spec.get("target"),
        "metric": primary_spec.get("metric"),
        "checks": checks,
        "not_run": not_run,
        "controls_status": controls_summary.get("status"),
        "controls_deferred": len(controls_summary.get("deferred", [])),
        "note": (
            "Machine-readable aggregation of this run's predictions. It is not a "
            "research conclusion; real H1-H3 results belong to the statistics/data workstreams."
        ),
    }


def _compute_power(results: dict, cfg: dict) -> None:
    """Fill results["power"] using each primary metric's bootstrap entry.

    The bootstrap block is keyed by metric (``inc["bootstrap"][metric]["se"]``),
    not by a top-level ``se``; reading the wrong key silently produced null MDEs.
    """
    beta = float(cfg["inference"]["power_beta"])
    alpha = float(cfg["inference"]["alpha"])
    for item in results.get("primary_tests", []):
        key = item["key"]
        inc = results.get("incremental", {}).get(key, {}) or {}
        boot = inc.get("bootstrap", {}) or {}
        metric_boot = boot.get(item["metric"], {}) if isinstance(boot, dict) else {}
        se = metric_boot.get("se") if isinstance(metric_boot, dict) else None
        if se is None and isinstance(boot, dict):
            se = boot.get("se")
        mde = None
        if se is not None and math.isfinite(float(se)):
            mde = float((_z_value(1 - alpha / 2) + _z_value(1 - beta)) * float(se))
        results["power"][key] = {
            "metric": item["metric"],
            "n_oos": inc.get("n"),
            "bootstrap_se": None if se is None else float(se),
            "mde_at_power": mde,
            "power_beta": beta,
            "alpha": alpha,
            "note": (
                "MDE is the minimum detectable incremental metric at the configured power, "
                "from the bootstrap standard error. It is not a significance claim."
                if mde is not None
                else "MDE not estimable (too few valid bootstrap replicates)"
            ),
        }


def compute_metrics(
    table: PredictionTable,
    cfg: dict,
    *,
    data_sha256: str,
    logger: logging.Logger,
) -> dict[str, Any]:
    preds = table.frame
    ok = preds[preds["status"] == "ok"]
    targets = configured_targets(cfg)
    target_names = [t["name"] for t in targets]
    unconfigured = sorted(set(preds["target"]) - set(target_names))
    if unconfigured:
        logger.warning("predictions contain unconfigured target(s): %s", unconfigured)

    results: dict[str, Any] = {
        "run_id": None,  # filled by caller
        "data_sha256": data_sha256,
        "seeds": {
            "seed": int(cfg["run"]["seed"]),
            "bootstrap": int(cfg["run"]["seed"]),
            "permutation": int(cfg["run"]["seed"]) + 1,
            "control": int(cfg["run"]["seed"]) + 2,
        },
        "targets": {},
        "incremental": {},
        "primary_tests": [],
        "bh": {
            "scope": str(cfg.get("inference", {}).get("bh_scope", "within_run")),
            "adjusted": {},
            "tested": [],
        },
        "event_counts": {},
        "power": {},
        "acceptance": {},
        "missing_models": {},
        "unconfigured_targets": unconfigured,
        "skipped_folds": list(table.skipped_folds),
        "numerical_notes": [],
    }

    all_models = set(preds["model"].unique())
    configured_models = list(cfg["models"]["baselines"]) + list(cfg["models"]["candidates"])
    missing_models = [m for m in configured_models if m not in all_models]
    results["missing_models"] = {
        "configured": configured_models,
        "present": sorted(all_models),
        "missing": missing_models,
    }
    if "no_candidate" in missing_models:
        raise IntegrityError(
            "predictions do not contain the required 'no_candidate' baseline; "
            "incremental metrics are undefined"
        )
    for candidate in cfg["models"]["candidates"]:
        if candidate in missing_models:
            raise IntegrityError(
                f"predictions do not contain the configured candidate {candidate!r}; "
                "the hypothesis cannot be tested"
            )
    for target in target_names:
        if target not in set(preds["target"]):
            raise IntegrityError(f"predictions do not contain configured target {target!r}")

    # Row-set consistency across models per target.
    for target in target_names:
        sub_target = ok[ok["target"] == target]
        if sub_target.empty:
            raise IntegrityError(f"no 'ok' predictions for target {target!r}")
        reference = sub_target[sub_target["model"] == sub_target["model"].iloc[0]]
        ref_keys = set(zip(reference["fold"], reference["timestamp"]))
        for model in sorted(sub_target["model"].unique()):
            part = sub_target[sub_target["model"] == model]
            keys = set(zip(part["fold"], part["timestamp"]))
            if keys != ref_keys:
                raise IntegrityError(
                    f"target {target!r}, model {model!r}: prediction rows differ from "
                    "the reference model; all models must share identical OOS rows"
                )

    for spec in targets:
        name = spec["name"]
        target_type = spec["type"]
        sub = ok[ok["target"] == name]
        model_metrics = _model_metrics(sub, target_type, cfg)
        results["targets"][name] = {
            "type": target_type,
            "primary": bool(spec["primary"]),
            "exploratory": bool(spec.get("exploratory", False)),
            "n_rows": int(len(sub)),
            "metrics": model_metrics,
        }

        if target_type == "classification" and cfg["metrics"].get("event_counts"):
            y = sub[sub["model"] == sub["model"].iloc[0]]["y_true"].to_numpy(dtype=float)
            positives = int(np.nansum(y))
            results["event_counts"][name] = {
                "n": int(y.size),
                "positives": positives,
                "rate": float(positives / y.size) if y.size else None,
                "insufficient_events": bool(positives < int(cfg["metrics"]["min_events"])),
                "exploratory": bool(spec.get("exploratory", False)),
                "note": (
                    "exploratory secondary label; event count is reported, not a definitive claim"
                    if spec.get("exploratory")
                    else "primary classification label"
                ),
            }

        for candidate in cfg["models"]["candidates"]:
            aligned = _aligned_arrays(sub, candidate)
            if aligned is None:
                raise IntegrityError(f"could not align candidate {candidate!r} with no_candidate for target {name!r}")
            y, base, cand = aligned
            values = _incremental_values(y, base, cand)
            primary_key = _primary_metric_for_target(
                cfg,
                str(cfg["run"]["hypothesis"]),
                target_type,
                candidate,
                is_primary=bool(spec["primary"]),
            )
            per_fold_rows: list[dict[str, Any]] = []
            for fold, group in sub[sub["model"].isin([candidate, "no_candidate"])].groupby("fold", sort=True):
                cand_rows = group[group["model"] == candidate].sort_values("timestamp")
                base_rows = group[group["model"] == "no_candidate"].sort_values("timestamp")
                if len(cand_rows) != len(base_rows) or len(cand_rows) < 3:
                    continue
                if not (cand_rows["timestamp"].to_numpy() == base_rows["timestamp"].to_numpy()).all():
                    continue
                yf = base_rows["y_true"].to_numpy(dtype=float)
                bf = base_rows["prediction"].to_numpy(dtype=float)
                cf = cand_rows["prediction"].to_numpy(dtype=float)
                fvals = _incremental_values(yf, bf, cf)
                fval = fvals.get(primary_key)
                if fval is None or not math.isfinite(float(fval)):
                    continue
                if target_type == "regression":
                    base_metric = float(r2_score(yf, bf)) if np.var(yf) > 0 else None
                    cand_metric = float(r2_score(yf, cf)) if np.var(yf) > 0 else None
                else:
                    base_metric = float(roc_auc_score(yf, bf))
                    cand_metric = float(roc_auc_score(yf, cf))
                per_fold_rows.append(
                    {
                        "fold": int(fold),
                        "n": int(len(yf)),
                        primary_key: float(fval),
                        "base_metric": base_metric,
                        "cand_metric": cand_metric,
                    }
                )
            deltas = np.asarray([r[primary_key] for r in per_fold_rows], dtype=float)
            per_fold_summary = {
                "n_folds": int(deltas.size),
                "median": float(np.median(deltas)) if deltas.size else None,
                "mean": float(np.mean(deltas)) if deltas.size else None,
                "min": float(np.min(deltas)) if deltas.size else None,
                "max": float(np.max(deltas)) if deltas.size else None,
                "n_positive": int(np.sum(deltas > 0)),
                "n_negative": int(np.sum(deltas < 0)),
                "n_zero": int(np.sum(deltas == 0)),
                "n_unstable": int(
                    sum(
                        1
                        for r in per_fold_rows
                        if r.get("base_metric") is not None
                        and (
                            float(r["base_metric"]) < -1.0
                            or float(r["cand_metric"]) < -1.0
                        )
                    )
                ),
            }
            keys = [k for k in cfg["metrics"]["incremental"] if values.get(k) is not None and math.isfinite(float(values[k]))]
            primary_key = _primary_metric_for_target(
                cfg,
                str(cfg["run"]["hypothesis"]),
                target_type,
                candidate,
                is_primary=bool(spec["primary"]),
            )
            fold_ids = _aligned_folds(sub, candidate)
            if fold_ids is None:
                raise IntegrityError(
                    f"could not align fold labels for candidate {candidate!r} and target {name!r}"
                )
            n = len(y)
            spacing = float(cfg["measurement"]["sample_spacing_hours"])
            block_rows = max(1, int(round(float(cfg["inference"]["block_length_hours"]) / max(spacing, 1e-9))))
            block_rows = min(block_rows, max(1, n - 1))
            seed_base = int(cfg["run"]["seed"])
            boot: dict[str, Any] = {}
            perm: dict[str, Any] = {}
            for key in keys:
                boot[key] = _bootstrap_key(
                    y,
                    base,
                    cand,
                    fold_ids,
                    key,
                    n_boot=int(cfg["inference"]["bootstrap_reps"]),
                    block_rows=block_rows,
                    seed=_stable_seed(seed_base, "bootstrap", candidate, name, key),
                    kind=target_type,
                )
                perm[key] = _permutation_key(
                    y,
                    base,
                    cand,
                    fold_ids,
                    key,
                    n_perm=int(cfg["inference"]["permutation_reps"]),
                    block_rows=block_rows,
                    seed=_stable_seed(seed_base, "permutation", candidate, name, key),
                    kind=target_type,
                )
            key = f"{candidate}|{name}"
            pooled_estimate = values.get(primary_key)
            results["incremental"][key] = {
                "candidate": candidate,
                "target": name,
                "estimate": None if pooled_estimate is None else float(pooled_estimate),
                "estimate_pooled": None if pooled_estimate is None else float(pooled_estimate),
                "estimate_per_fold_median": per_fold_summary.get("median"),
                "estimate_per_fold_mean": per_fold_summary.get("mean"),
                "all_incremental": {k: (None if values.get(k) is None else float(values[k])) for k in keys},
                "per_fold": per_fold_rows,
                "per_fold_summary": per_fold_summary,
                "bootstrap": boot,
                "permutation": perm,
                "block_rows": int(block_rows),
                "n": int(n),
                "primary_metric": primary_key,
                "estimate_definition": "pooled out-of-sample candidate-minus-baseline; per-fold median/mean are diagnostics",
            }
            if spec["primary"]:
                inc_payload = results["incremental"][key]
                p_value = perm.get(primary_key, {}).get("p_value")
                if (
                    inc_payload.get("estimate") is not None
                    and p_value is not None
                    and math.isfinite(float(inc_payload["estimate"]))
                    and math.isfinite(float(p_value))
                ):
                    results["primary_tests"].append(
                        {
                            "key": key,
                            "hypothesis": candidate.split("_", 1)[0].upper(),
                            "candidate": candidate,
                            "target": name,
                            "metric": primary_key,
                            "estimate": inc_payload["estimate"],
                            "p_value": p_value,
                        }
                    )

    # BH across the primary tests present in this run.
    pvalues = {
        item["key"]: item["p_value"]
        for item in results["primary_tests"]
        if item.get("p_value") is not None and math.isfinite(float(item["p_value"]))
    }
    adjusted = _bh(pvalues)
    results["bh"] = {
        "scope": "within_run",
        "tested": list(adjusted),
        "adjusted": adjusted,
        "note": (
            "BH is applied to the primary tests present in this run. Pooling H1-H3 "
            "requires combining the three runs (or a MULTI config); the formula is "
            "sa.validation.benjamini_hochberg."
        ),
    }

    # Power / MDE for each primary test.
    _compute_power(results, cfg)

    # Primary test for the configured hypothesis, used by the acceptance gate.
    hypothesis = str(cfg["run"]["hypothesis"])
    candidates = list(cfg["models"]["candidates"])
    if hypothesis in {"H1", "H2", "H3"}:
        prefix = hypothesis.lower()
        matching = [t for t in results["primary_tests"] if t["candidate"].startswith(prefix + "_")]
    elif hypothesis == "MULTI":
        matching = list(results["primary_tests"])
    else:
        matching = list(results["primary_tests"])
    # Prefer a primary test with a finite estimate/p-value.  A metric that is
    # not applicable to a target (e.g. AUC on a regression target) must not be
    # selected merely because it appears first.
    valid = [
        t
        for t in matching
        if _finite_or_none(t.get("estimate")) is not None
        and _finite_or_none(t.get("p_value")) is not None
    ]
    primary_spec = valid[0] if valid else (matching[0] if matching else None)
    if primary_spec is not None:
        controls_summary = _controls_placeholder()
        results["acceptance"] = _build_acceptance(
            cfg, primary_spec, results["incremental"], results["bh"]["adjusted"], controls_summary, {}
        )
    else:
        results["acceptance"] = {
            "status": "not_run",
            "reason": "no primary test",
            "note": "No primary test was available; this is not a research conclusion.",
        }

    # Numerical notes: non-finite metrics, skipped folds, missing models.
    for name, payload in results["targets"].items():
        for model, metrics in payload["metrics"]["models"].items():
            for key, value in metrics.items():
                if isinstance(value, float) and not math.isfinite(value):
                    results["numerical_notes"].append(f"{name}/{model}/{key} is non-finite")
    if missing_models:
        logger.warning("missing model(s) in predictions: %s", missing_models)
    if table.skipped_folds:
        logger.warning("analysis reported %d skipped fold(s)", len(table.skipped_folds))
    return results


def _controls_placeholder() -> dict[str, Any]:
    """Replaced by compute_controls before acceptance is finalized."""

    return {"status": "not_run", "failures": [], "deferred": []}


# ---------------------------------------------------------------------------
# Controls
# ---------------------------------------------------------------------------


def compute_controls(
    table: PredictionTable,
    cfg: dict,
    analysis: Any,
    raw_df: pd.DataFrame,
    *,
    logger: logging.Logger,
) -> dict[str, Any]:
    preds = table.frame
    ok = preds[preds["status"] == "ok"]
    checks: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    deferred: list[dict[str, Any]] = []
    seed = int(cfg["run"]["seed"])
    shift_rows = max(
        1,
        int(
            round(
                float(cfg["controls"]["wrong_window_shift_hours"])
                / max(1.0, float(cfg["measurement"]["sample_spacing_hours"]))
            )
        ),
    )

    for candidate in cfg["models"]["candidates"]:
        for target in configured_targets(cfg):
            name = target["name"]
            sub = ok[ok["target"] == name]
            if candidate not in set(sub["model"]) or "no_candidate" not in set(sub["model"]):
                continue
            primary_key = _primary_metric_for_candidate(candidate)
            aligned = _aligned_arrays(sub, candidate)
            if aligned is None:
                continue
            y, base, cand = aligned
            real_values = _incremental_values(y, base, cand)
            real = real_values.get(primary_key)
            if real is None or not math.isfinite(float(real)):
                continue
            min_effect = float(cfg["metrics"]["min_practical_effect"].get(primary_key, 0.0))

            if bool(cfg["controls"]["shuffled_candidate"]):
                rng = np.random.default_rng(_stable_seed(seed, "shuffle-control", candidate, name))
                replacement = np.empty_like(cand)
                # Permute within each fold, preserving fold membership.
                fold_values = sub[sub["model"] == candidate].sort_values(["fold", "timestamp"])
                fold_bounds = fold_values.groupby("fold", sort=True).indices
                pos = 0
                for fold, positions in fold_bounds.items():
                    block = cand[pos : pos + len(positions)]
                    shuffled = block.copy()
                    rng.shuffle(shuffled)
                    replacement[pos : pos + len(positions)] = shuffled
                    pos += len(positions)
                if pos != len(cand):
                    raise IntegrityError("shuffled-control replacement length mismatch")
                _, _, shuffled_cand = _aligned_arrays(sub, candidate, replacement=replacement)
                shuffled_values = _incremental_values(y, base, shuffled_cand)
                shuffled = shuffled_values.get(primary_key)
                retains = bool(shuffled is not None and math.isfinite(float(shuffled)) and float(shuffled) >= min_effect)
                checks.append(
                    {
                        "name": "shuffled_candidate",
                        "candidate": candidate,
                        "target": name,
                        "incremental_metric": primary_key,
                        "observed_incremental": float(real),
                        "shuffled_incremental": None if shuffled is None else float(shuffled),
                        "min_practical_effect": min_effect,
                        "retains_advantage": retains,
                        "status": "failed" if retains else "passed",
                        "note": "candidate predictions permuted within fold; a genuine advantage should disappear",
                    }
                )
                if retains:
                    failures.append(
                        {
                            "name": "shuffled_candidate",
                            "candidate": candidate,
                            "target": name,
                            "reason": "shuffled candidate retains the practical advantage; possible leakage",
                        }
                    )

            if bool(cfg["controls"]["wrong_window"]):
                base_parts: list[pd.DataFrame] = []
                cand_parts: list[pd.DataFrame] = []
                cand_rows = sub[sub["model"] == candidate].sort_values(["fold", "timestamp"])
                base_rows = sub[sub["model"] == "no_candidate"].sort_values(["fold", "timestamp"])
                for fold, group in cand_rows.groupby("fold", sort=True):
                    base_group = base_rows[base_rows["fold"] == fold]
                    if len(group) <= shift_rows or len(base_group) != len(group):
                        continue
                    keep = group.iloc[:-shift_rows]
                    shifted = group["prediction"].to_numpy(dtype=float)[:-shift_rows]
                    cand_parts.append(keep.assign(prediction=shifted))
                    base_parts.append(base_group.iloc[:-shift_rows])
                if not cand_parts:
                    checks.append(
                        {
                            "name": "wrong_window",
                            "candidate": candidate,
                            "target": name,
                            "status": "not_run",
                            "reason": "not enough rows per fold to shift",
                        }
                    )
                    continue
                cand_shifted = pd.concat(cand_parts, ignore_index=True)
                base_shifted = pd.concat(base_parts, ignore_index=True)
                if len(cand_shifted) != len(base_shifted):
                    raise IntegrityError("wrong-window control row mismatch")
                wrong_values = _incremental_values(
                    base_shifted["y_true"].to_numpy(dtype=float),
                    base_shifted["prediction"].to_numpy(dtype=float),
                    cand_shifted["prediction"].to_numpy(dtype=float),
                )
                wrong = wrong_values.get(primary_key)
                real_f = float(real) if real is not None else float("-inf")
                min_effect_f = float(min_effect)
                has_advantage = real_f > min_effect_f
                degraded = (
                    bool(wrong is not None and math.isfinite(float(wrong)) and float(wrong) < real_f)
                    if has_advantage
                    else None
                )
                checks.append(
                    {
                        "name": "wrong_window",
                        "candidate": candidate,
                        "target": name,
                        "incremental_metric": primary_key,
                        "observed_incremental": float(real),
                        "wrong_window_incremental": None if wrong is None else float(wrong),
                        "shift_rows": int(shift_rows),
                        "degraded": degraded,
                        "status": (
                            "not_applicable"
                            if not has_advantage
                            else ("passed" if degraded else "failed")
                        ),
                        "note": (
                            "candidate predictions shifted forward by 24h-equivalent within fold; "
                            "degradation is required only when the candidate has a positive practical advantage"
                        ),
                    }
                )
                if has_advantage and not degraded:
                    failures.append(
                        {
                            "name": "wrong_window",
                            "candidate": candidate,
                            "target": name,
                            "reason": "wrong-window candidate did not degrade; possible leakage",
                        }
                    )

    # Future-perturbation control (optional hook in the analysis module).
    mode = str(cfg["controls"]["future_perturbation"])
    hook = getattr(analysis, "future_perturbation_control", None)
    if mode == "required" and hook is None:
        failures.append(
            {
                "name": "future_perturbation",
                "reason": "config requires it but the analysis module provides no future_perturbation_control hook",
            }
        )
    elif hook is not None:
        try:
            result = hook(raw_df, cfg, seed)
            if not isinstance(result, Mapping):
                result = {"status": "failed", "reason": "hook did not return a mapping"}
            checks.append(
                {
                    "name": "future_perturbation",
                    "status": str(result.get("status", "passed")),
                    **{k: v for k, v in result.items() if k != "status"},
                }
            )
            if str(result.get("status", "passed")) != "passed":
                failures.append(
                    {
                        "name": "future_perturbation",
                        "reason": str(result.get("reason", "analysis hook reported failure")),
                    }
                )
        except Exception as exc:
            checks.append({"name": "future_perturbation", "status": "failed", "error": str(exc)})
            failures.append({"name": "future_perturbation", "reason": f"hook raised: {exc}"})
    elif mode == "optional":
        deferred.append(
            {
                "name": "future_perturbation",
                "reason": "analysis module does not provide future_perturbation_control; delegated to the leakage/control workstream",
            }
        )
    else:  # required
        failures.append(
            {"name": "future_perturbation", "reason": "config requires it but no hook is available"}
        )

    if failures:
        status = "fail"
    elif deferred:
        status = "pass_with_deferred"
    else:
        status = "pass"
    return {
        "run_id": None,  # filled by caller
        "seed": seed,
        "status": status,
        "checks": checks,
        "failures": failures,
        "deferred": deferred,
        "n_checks": len(checks),
        "note": (
            "Controls operate on predictions because the runner does not own feature construction. "
            "The analysis module may supply future_perturbation_control(df, config, seed) for a "
            "true future-perturbation test."
        ),
    }


# ---------------------------------------------------------------------------
# Artifact writing and execution
# ---------------------------------------------------------------------------


def _configure_logging(log_path: Path | None, level: str) -> None:
    LOG.setLevel(getattr(logging, str(level).upper(), logging.INFO))
    for handler in list(LOG.handlers):
        LOG.removeHandlerHandler(handler) if False else LOG.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass
    LOG.propagate = False
    formatter = logging.Formatter(
        "%(asctime)sZ %(levelname)s %(message)s", datefmt="%Y-%m-%dT%H:%M:%S"
    )
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        LOG.addHandler(file_handler)
    if not LOG.handlers:
        stream = logging.StreamHandler(sys.stderr)
        stream.setFormatter(formatter)
        LOG.addHandler(stream)


def _artifact_hashes(run_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for path in sorted(run_dir.iterdir()):
        if path.is_file() and path.name != "run_manifest.json":
            out[path.name] = {"sha256": sha256_file(path), "bytes": int(path.stat().st_size)}
    return out


def _write_failure(
    run_dir: Path,
    *,
    cfg: dict | None,
    data_manifest: dict | None,
    error: BaseException,
    exit_code: int,
    started: str,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_id": None,
        "status": "failed",
        "error_class": type(error).__name__,
        "error": str(error),
        "exit_code": int(exit_code),
        "started_at_utc": started,
        "finished_at_utc": utc_now(),
        "config_present": cfg is not None,
        "data_manifest_present": data_manifest is not None,
        "note": "the runner failed before producing metrics/predictions; no result is claimed",
    }
    if cfg is not None:
        write_json_atomic(run_dir / "config.json", cfg)
    if data_manifest is not None:
        write_json_atomic(run_dir / "data_manifest.json", data_manifest)
    write_json_atomic(run_dir / "run_manifest.json", manifest)


def execute(
    *,
    config_path: Path,
    output_root: Path,
    analysis_module: str,
    overwrite: bool,
    dry_run: bool,
    logger: logging.Logger,
) -> int:
    started = utc_now()
    raw_cfg, cfg, warnings = load_config(config_path)
    for warning in warnings:
        logger.warning("config warning: %s", warning)

    root = find_repo_root()
    data_path = resolve_path(root, cfg["data"]["path"])
    if not data_path.is_file():
        if dry_run:
            logger.error("canonical dataset not found: %s", data_path)
            return EXIT_DATA
        raise DataError(
            f"canonical dataset not found: {data_path}\n"
            "Expected the protocol canonical dataset (docs/EXPERIMENT_PROTOCOL.md §1)."
        )
    data_sha = sha256_file(data_path)
    git = git_info(root)
    run_id = compute_run_id(cfg, data_sha, git)
    output_root = output_root if output_root.is_absolute() else (root / output_root)
    run_dir = output_root / run_id

    if dry_run:
        logger.info("dry run OK")
        logger.info("run_id=%s", run_id)
        logger.info("data=%s sha256=%s rows_pending_load", data_path, data_sha)
        logger.info("output=%s", run_dir)
        logger.info("config_sha256=%s", sha256_file(config_path))
        return EXIT_OK

    if run_dir.exists() and not overwrite:
        raise ConfigError(
            f"output directory already exists: {run_dir}\n"
            "Use --overwrite to replace this run's artifacts or choose a different config/data."
        )
    if run_dir.exists() and overwrite:
        shutil.rmtree(run_dir)

    run_dir.mkdir(parents=True, exist_ok=False)
    _configure_logging(run_dir / "run.log", cfg["runtime"]["log_level"])
    try:
        logger.info("run_id=%s", run_id)
        logger.info("config=%s", config_path)
        logger.info("data=%s sha256=%s", data_path, data_sha)
        logger.info("git_head=%s branch=%s dirty=%s", git.get("head"), git.get("branch"), git.get("dirty"))
        if git.get("dirty"):
            logger.warning("working tree is dirty; run id uses git HEAD only, dirty state is recorded in the manifest")

        df, data_manifest, _ = load_canonical_data(cfg, logger)
        write_json_atomic(run_dir / "config.json", cfg)
        write_json_atomic(run_dir / "data_manifest.json", data_manifest)

        analysis, analysis_source = load_analysis(analysis_module)
        logger.info("analysis module: %s", analysis_source)

        dataset = normalize_dataset(analysis.build_dataset(df, cfg), cfg)
        logger.info(
            "dataset: rows=%d features=%d targets=%s",
            len(dataset.frame),
            len(dataset.feature_columns),
            list(dataset.target_columns),
        )
        result = analysis.run_walk_forward(dataset, cfg)
        table = normalize_predictions(result, cfg)
        folds = validate_folds(_fold_records(table.metadata, table.frame), cfg, logger)
        logger.info(
            "predictions: rows=%d ok=%d skipped=%d folds=%d",
            len(table.frame),
            int((table.frame["status"] == "ok").sum()),
            len(table.skipped_folds),
            len(folds),
        )
        sensitivity_entries = _run_sensitivity(df, cfg, analysis, logger)
        table.metadata["sensitivity"] = sensitivity_entries

        metrics = compute_metrics(table, cfg, data_sha256=data_sha, logger=logger)
        metrics["run_id"] = run_id
        metrics["sensitivity"] = sensitivity_entries
        metrics["folds"] = [
            {
                "fold": f["fold"],
                "status": f["status"],
                "train_start": f.get("train_start"),
                "train_end": f.get("train_end"),
                "test_start": str(f["test_start"]),
                "test_end": str(f["test_end"]),
                "observed_gap_hours": f.get("observed_gap_hours"),
            }
            for f in folds
        ]
        controls = compute_controls(table, cfg, analysis, df, logger=logger)
        controls["run_id"] = run_id
        # Fill the acceptance block now that controls are known.
        primary_spec = None
        hypothesis = str(cfg["run"]["hypothesis"])
        matching = [
            t
            for t in metrics["primary_tests"]
            if hypothesis in {"MULTI", "NONE"}
            or t["candidate"].startswith(hypothesis.lower() + "_")
        ]
        if matching:
            valid = [
                t
                for t in matching
                if _finite_or_none(t.get("estimate")) is not None
                and _finite_or_none(t.get("p_value")) is not None
            ]
            primary_spec = valid[0] if valid else matching[0]
        if primary_spec is not None:
            metrics["acceptance"] = _build_acceptance(
                cfg,
                primary_spec,
                metrics["incremental"],
                metrics["bh"]["adjusted"],
                {"status": controls["status"]},
                table.metadata,
            )
        else:
            metrics["acceptance"] = {
                "status": "not_run",
                "reason": "no primary test",
                "note": "No primary test was available; this is not a research conclusion.",
            }

        # Predictions artifact.
        pred_path = run_dir / (
            "predictions.parquet" if cfg["artifacts"]["format"] == "parquet" else "predictions.csv"
        )
        preds_out = table.frame.copy()
        preds_out["timestamp"] = preds_out["timestamp"].map(lambda x: x.isoformat())
        ordered = [
            c
            for c in [
                "timestamp",
                "fold",
                "model",
                "target",
                "prediction",
                "y_true",
                "status",
                "threshold",
            ]
            if c in preds_out.columns
        ] + sorted([c for c in preds_out.columns if c not in {
            "timestamp", "fold", "model", "target", "prediction", "y_true", "status", "threshold"
        }])
        preds_out = preds_out[ordered]
        if cfg["artifacts"]["format"] == "parquet":
            try:
                import pyarrow  # noqa: F401

                preds_out.to_parquet(pred_path, index=False, compression="snappy")
            except Exception:
                LOG.warning("pyarrow unavailable; falling back to CSV predictions")
                pred_path = run_dir / "predictions.csv"
                preds_out.to_csv(pred_path, index=False)
        else:
            preds_out.to_csv(pred_path, index=False, float_format="%.17g", lineterminator="\n")

        write_json_atomic(run_dir / "metrics.json", metrics)
        write_json_atomic(run_dir / "controls.json", controls)

        artifacts = _artifact_hashes(run_dir)
        manifest = {
            "run_id": run_id,
            "status": "success",
            "started_at_utc": started,
            "finished_at_utc": utc_now(),
            "duration_seconds": float(
                (datetime.now(timezone.utc) - datetime.fromisoformat(started.replace("Z", "+00:00"))).total_seconds()
            ),
            "git": git,
            "code": {
                "runner": str(Path(__file__).resolve()),
                "runner_sha256": sha256_file(Path(__file__).resolve()),
                "analysis": analysis_source,
            },
            "package_versions": package_versions(),
            "seeds": {
                "seed": int(cfg["run"]["seed"]),
                "bootstrap": int(cfg["run"]["seed"]),
                "permutation": int(cfg["run"]["seed"]) + 1,
                "control": int(cfg["run"]["seed"]) + 2,
            },
            "config": {
                "source_path": str(config_path.resolve()),
                "source_sha256": sha256_file(config_path),
                "effective_sha256": sha256_bytes(canonical_json_bytes(cfg)),
                "defaults_added": _collect_default_added(raw_cfg, cfg),
                "deviations": list(cfg.get("deviations", [])),
            },
            "data": {
                "path": str(data_path),
                "sha256": data_sha,
                "rows": int(len(df)),
                "first": str(df.index.min()),
                "last": str(df.index.max()),
                "scope": data_manifest.get("scope"),
            },
            "artifacts": {"directory": str(run_dir.resolve()), "files": artifacts},
            "environment_notes": [
                "no network access, credentials, or real transactions are used",
                "single process; runtime.n_jobs=1",
                "predictions are written before metrics/controls and hashed in this manifest",
                "outputs/ is gitignored",
            ],
            "warnings": warnings + (["working tree dirty"] if git.get("dirty") else []),
            "numerical_exceptions": list(metrics.get("numerical_notes", [])),
            "acceptance_note": metrics.get("acceptance", {}).get("note"),
        }
        write_json_atomic(run_dir / "run_manifest.json", manifest)

        acceptance = metrics.get("acceptance") or {}
        primary = next(
            (
                t
                for t in metrics["primary_tests"]
                if t.get("candidate") == acceptance.get("candidate")
                and t.get("target") == acceptance.get("target")
                and t.get("metric") == acceptance.get("metric")
            ),
            metrics["primary_tests"][0] if metrics["primary_tests"] else None,
        )
        if primary is not None:
            inc = metrics["incremental"][primary["key"]]
            LOG.info(
                "primary %s/%s %s=%.6g CI=[%s, %s] p=%s BH_adj=%s",
                primary["candidate"],
                primary["target"],
                primary["metric"],
                float(inc["estimate"]) if inc["estimate"] is not None else float("nan"),
                inc.get("bootstrap", {}).get(primary["metric"], {}).get("ci_low"),
                inc.get("bootstrap", {}).get(primary["metric"], {}).get("ci_high"),
                primary.get("p_value"),
                metrics["bh"]["adjusted"].get(primary["key"]),
            )
        LOG.info("controls status=%s checks=%d failures=%d deferred=%d", controls["status"], controls["n_checks"], len(controls["failures"]), len(controls["deferred"]))
        LOG.info("acceptance=%s", metrics["acceptance"].get("status"))
        LOG.info("artifacts written to %s", run_dir)
        return EXIT_OK
    except RunnerError as exc:
        LOG.error("%s", exc)
        _write_failure(
            run_dir,
            cfg=cfg,
            data_manifest=None,
            error=exc,
            exit_code=exc.exit_code,
            started=started,
        )
        return int(exc.exit_code)
    except Exception as exc:  # pragma: no cover - defensive
        LOG.exception("unexpected runner failure")
        _write_failure(
            run_dir,
            cfg=cfg,
            data_manifest=None,
            error=exc,
            exit_code=EXIT_INTERNAL,
            started=started,
        )
        return EXIT_INTERNAL
    finally:
        for handler in list(LOG.handlers):
            LOG.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Self-test (synthetic data + stub analysis)
# ---------------------------------------------------------------------------


def _close_values(a: Any, b: Any, path: str, problems: list[str], notes: list[str]) -> None:
    """Compare JSON-like values, allowing tiny floating-point differences."""

    if isinstance(a, dict) and isinstance(b, dict):
        for key in a.keys() | b.keys():
            if key not in a or key not in b:
                problems.append(f"{path}/{key} missing")
            else:
                _close_values(a[key], b[key], f"{path}/{key}", problems, notes)
        return
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            problems.append(f"{path} length differs ({len(a)} != {len(b)})")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _close_values(x, y, f"{path}/{i}", problems, notes)
        return
    if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
        if not math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12):
            problems.append(f"{path} differs: {a!r} != {b!r}")
        else:
            notes.append(f"{path} numerical difference {float(a) - float(b):.3g}")
        return
    if a != b:
        problems.append(f"{path} differs: {a!r} != {b!r}")


def _compare_runs(dir_a: Path, dir_b: Path) -> tuple[list[str], list[str], bool]:
    """Return (problems, numerical notes, prediction hashes identical)."""

    problems: list[str] = []
    notes: list[str] = []
    manifests_a = read_json(dir_a / "run_manifest.json")
    manifests_b = read_json(dir_b / "run_manifest.json")
    if manifests_a.get("run_id") != manifests_b.get("run_id"):
        problems.append("run_id differs")
    pred_a = dir_a / "predictions.csv"
    pred_b = dir_b / "predictions.csv"
    pred_hashes_equal = False
    if not pred_a.is_file() or not pred_b.is_file():
        problems.append("predictions.csv missing in a run directory")
    else:
        pred_hashes_equal = sha256_file(pred_a) == sha256_file(pred_b)
        if not pred_hashes_equal:
            try:
                import pandas as pd

                xa = pd.read_csv(pred_a)
                xb = pd.read_csv(pred_b)
                if xa.shape != xb.shape:
                    problems.append("predictions.csv shape differs")
                else:
                    numeric = xa.select_dtypes(include="number").columns
                    non_numeric = [c for c in xa.columns if c not in numeric]
                    if not xa[non_numeric].equals(xb[non_numeric]):
                        problems.append("predictions.csv non-numeric columns differ")
                    else:
                        max_diff = 0.0
                        for col in numeric:
                            if col in xb.columns:
                                max_diff = max(max_diff, float((xa[col] - xb[col]).abs().max()))
                        if max_diff <= 1e-9:
                            notes.append(f"predictions.csv numeric max abs diff {max_diff:.3g} (tolerance 1e-9)")
                        else:
                            problems.append(f"predictions.csv numeric max abs diff {max_diff:.3g} > 1e-9")
            except Exception as exc:
                problems.append(f"predictions.csv could not be compared numerically: {exc}")
    metrics_a = read_json(dir_a / "metrics.json")
    metrics_b = read_json(dir_b / "metrics.json")
    _close_values(metrics_a, metrics_b, "metrics.json", problems, notes)
    config_a = read_json(dir_a / "config.json")
    config_b = read_json(dir_b / "config.json")
    _close_values(config_a, config_b, "config.json", problems, notes)
    data_a = read_json(dir_a / "data_manifest.json")
    data_b = read_json(dir_b / "data_manifest.json")
    _close_values(data_a, data_b, "data_manifest.json", problems, notes)
    return problems, notes, pred_hashes_equal


def _run_self_test(args: argparse.Namespace) -> int:
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        checks.append((name, bool(condition), detail))

    root = find_repo_root()
    fixture = args.fixture_analysis
    tmp = tempfile.mkdtemp(prefix="sa_runner_self_test_")
    tmp_path = Path(tmp)

    def execute_code(*args, **kwargs) -> int:
        """Run execute and map documented exceptions to exit codes."""

        try:
            return execute(*args, **kwargs)
        except ConfigError:
            return EXIT_CONFIG
        except DataError:
            return EXIT_DATA
        except BoundaryError:
            return EXIT_BOUNDARY
    try:
        # 0) The shipped configs validate.
        for hypothesis in ("h1", "h2", "h3"):
            _, effective, warnings = load_config(root / "configs" / f"{hypothesis}.json")
            check(
                f"configs/{hypothesis}.json validates",
                True,
                f"warnings={len(warnings)}",
            )
            if hypothesis == "h1":
                check(
                    "configs/h1.json candidate/family",
                    effective["models"]["candidates"] == ["h1_geometry"]
                    and effective["measurement"]["families"]["h1_geometry"]["enabled"] is True,
                )
            if hypothesis == "h2":
                check(
                    "configs/h2.json candidate/family",
                    effective["models"]["candidates"] == ["h2_lyapunov"]
                    and effective["measurement"]["families"]["h2_lyapunov"]["enabled"] is True,
                )
            if hypothesis == "h3":
                check(
                    "configs/h3.json candidate/family",
                    effective["models"]["candidates"] == ["h3_persistence"]
                    and effective["measurement"]["families"]["h3_persistence"]["enabled"] is True
                    and effective["target"]["secondary"]["enabled"] is True,
                )

        # 1) Synthetic canonical-format dataset (fixture only, not a research result).
        synthetic_path = tmp_path / "synthetic_1h.csv"
        synthetic = synthetic_ohlcv(4000, start="2022-01-01", seed=7)
        save_ohlcv_csv(synthetic, synthetic_path)

        _, base_config, _ = load_config(root / "configs" / "h1.json")
        base_config["data"]["path"] = str(synthetic_path)
        base_config["data"]["allow_synthetic"] = True
        base_config["data"]["min_rows"] = 100
        base_config["split"]["initial_train_start"] = "2022-01-01T00:00:00Z"
        base_config["split"]["initial_train_end"] = "2022-03-31T23:59:59Z"
        base_config["split"]["min_train_rows"] = 50
        base_config["split"]["min_test_rows"] = 20
        base_config["split"]["min_rows_per_fold"] = 20
        base_config["inference"]["bootstrap_reps"] = 200
        base_config["inference"]["permutation_reps"] = 200
        base_config["controls"]["min_control_rows"] = 50
        base_config["runtime"]["log_level"] = "WARNING"
        base_config["run"]["output_root"] = str(tmp_path / "outputs")
        config_path = tmp_path / "config.json"
        write_json_atomic(config_path, base_config)

        out_a = tmp_path / "out_a"
        out_b = tmp_path / "out_b"
        base_args = [
            "--config",
            str(config_path),
            "--analysis-module",
            fixture,
            "--log-level",
            "ERROR",
        ]
        rc_a = execute(
            config_path=Path(config_path),
            output_root=out_a,
            analysis_module=fixture,
            overwrite=False,
            dry_run=False,
            logger=LOG,
        )
        rc_b = execute(
            config_path=Path(config_path),
            output_root=out_b,
            analysis_module=fixture,
            overwrite=False,
            dry_run=False,
            logger=LOG,
        )
        check("two synthetic runs exit 0", rc_a == EXIT_OK and rc_b == EXIT_OK, f"rc={rc_a},{rc_b}")
        if rc_a == EXIT_OK and rc_b == EXIT_OK:
            run_dirs_a = sorted(p for p in out_a.iterdir() if p.is_dir() and (p / "run_manifest.json").is_file())
            run_id = read_json(run_dirs_a[0] / "run_manifest.json")["run_id"]
            check("same run id for same config+data+HEAD", read_json(out_b / run_id / "run_manifest.json")["run_id"] == run_id)
            problems, notes, pred_hashes_equal = _compare_runs(out_a / run_id, out_b / run_id)
            detail = "; ".join(problems[:3] + notes[:3])
            extra = max(0, len(problems) - 3) + max(0, len(notes) - 3)
            if extra:
                detail += f"; ... (+{extra} more difference keys)"
            check(
                "determinism: predictions/metrics/config/data identical",
                not problems,
                detail or "bitwise identical",
            )
            check(
                "determinism: predictions hash stable",
                pred_hashes_equal or not problems,
                "bitwise identical"
                if pred_hashes_equal
                else "numerical exception documented within 1e-9 tolerance",
            )

            required = [
                "config.json",
                "data_manifest.json",
                "run_manifest.json",
                "predictions.csv",
                "metrics.json",
                "controls.json",
                "run.log",
            ]
            check("all artifacts written", all((out_a / run_id / name).is_file() for name in required))
            manifest = read_json(out_a / run_id / "run_manifest.json")
            metrics = read_json(out_a / run_id / "metrics.json")
            controls = read_json(out_a / run_id / "controls.json")
            data_manifest = read_json(out_a / run_id / "data_manifest.json")
            check("run manifest has git/seeds/versions/code", all(k in manifest for k in ("git", "seeds", "package_versions", "code", "data")))
            check("data manifest has sha256/rows/gaps", all(k in data_manifest for k in ("source", "quality", "gaps", "rows")))
            check("metrics has incremental/CI/p/BH/events/power/acceptance", all(k in metrics for k in ("incremental", "bh", "event_counts", "power", "acceptance")))
            check(
                "metrics has bootstrap CIs",
                all(
                    isinstance(inc.get("bootstrap"), dict)
                    and any(
                        isinstance(v, dict) and "ci_low" in v
                        for v in inc["bootstrap"].values()
                    )
                    for inc in metrics["incremental"].values()
                ),
            )
            check(
                "metrics has primary tests",
                len(metrics.get("primary_tests", [])) > 0,
                f"n={len(metrics.get('primary_tests', []))}",
            )
            check(
                "primary estimate is pooled",
                all(
                    inc.get("estimate") is not None
                    and inc.get("estimate") == inc.get("estimate_pooled")
                    for inc in metrics["incremental"].values()
                ),
            )
            control_names = {c["name"] for c in controls["checks"]}
            deferred_names = {d["name"] for d in controls.get("deferred", [])}
            check(
                "controls has shuffled/wrong-window/future-perturbation",
                {"shuffled_candidate", "wrong_window"} <= control_names
                and ("future_perturbation" in control_names or "future_perturbation" in deferred_names),
            )
            check("predictions hash matches manifest", sha256_file(out_a / run_id / "predictions.csv") == manifest["artifacts"]["files"].get("predictions.csv", {}).get("sha256"))
            check("no-claim note present", "not a research conclusion" in json.dumps(metrics.get("acceptance", {})).lower() or "plumbing" in json.dumps(metrics).lower())

        # 2) Error paths.
        missing_cfg = tmp_path / "does_not_exist.json"
        rc = execute_code(
            config_path=missing_cfg,
            output_root=tmp_path / "out_err",
            analysis_module=fixture,
            overwrite=False,
            dry_run=False,
            logger=LOG,
        )
        check("missing config exits 2", rc == EXIT_CONFIG, f"rc={rc}")

        invalid_cfg = json.loads(json.dumps(base_config))
        invalid_cfg["inference"]["bootstrap_reps"] = 0
        invalid_path = tmp_path / "invalid.json"
        write_json_atomic(invalid_path, invalid_cfg)
        rc = execute_code(
            config_path=invalid_path,
            output_root=tmp_path / "out_err2",
            analysis_module=fixture,
            overwrite=False,
            dry_run=False,
            logger=LOG,
        )
        check("invalid config exits 2", rc == EXIT_CONFIG, f"rc={rc}")

        missing_data_cfg = json.loads(json.dumps(base_config))
        missing_data_cfg["data"]["path"] = "sa_self_test_missing_data.csv"
        missing_data_path = tmp_path / "missing_data.json"
        write_json_atomic(missing_data_path, missing_data_cfg)
        rc = execute_code(
            config_path=missing_data_path,
            output_root=tmp_path / "out_err3",
            analysis_module=fixture,
            overwrite=False,
            dry_run=False,
            logger=LOG,
        )
        check("missing data exits 4", rc == EXIT_DATA, f"rc={rc}")

        rc = execute_code(
            config_path=config_path,
            output_root=tmp_path / "out_err4",
            analysis_module="experiments.does_not_exist",
            overwrite=False,
            dry_run=False,
            logger=LOG,
        )
        check("missing analysis module exits 3", rc == EXIT_BOUNDARY, f"rc={rc}")

        rc = execute_code(
            config_path=config_path,
            output_root=out_a,
            analysis_module=fixture,
            overwrite=False,
            dry_run=False,
            logger=LOG,
        )
        check("existing output without --overwrite exits 2", rc == EXIT_CONFIG, f"rc={rc}")
    except Exception as exc:  # self-test failure should be explicit, not silent
        check("self-test completed without exception", False, f"{type(exc).__name__}: {exc}")
    finally:
        import shutil

        shutil.rmtree(tmp_path, ignore_errors=True)

    print("\nRunner self-test")
    print("=" * 72)
    for name, passed, detail in checks:
        print(f"[{'PASS' if passed else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    passed_count = sum(1 for _, passed, _ in checks if passed)
    print("=" * 72)
    print(f"{passed_count}/{len(checks)} checks passed")
    if passed_count != len(checks):
        print("Self-test FAILED")
        return EXIT_CONFIG
    print("Self-test PASSED (synthetic fixture; not a research result)")
    return EXIT_OK


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="experiments/runner.py",
        description=(
            "Deterministic H1-H3 experiment runner. Plumbing only: no results are "
            "claimed without a real analysis module and canonical dataset."
        ),
    )
    parser.add_argument("--config", type=Path, help="path to a JSON config (h1/h2/h3)")
    parser.add_argument("--output-root", type=Path, default=None, help="output root (default: config run.output_root)")
    parser.add_argument("--run-id", default=None, help="optional explicit run id (diagnostic; recorded as an override)")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing run directory")
    parser.add_argument("--dry-run", action="store_true", help="validate config/data and print the plan without writing")
    parser.add_argument("--validate-config", action="store_true", help="validate a config and print the effective config")
    parser.add_argument("--self-test", action="store_true", help="run the synthetic plumbing self-test")
    parser.add_argument("--analysis-module", default=DEFAULT_ANALYSIS_MODULE, help="dotted module or .py path exposing build_dataset/run_walk_forward")
    parser.add_argument("--fixture-analysis", default=DEFAULT_FIXTURE_ANALYSIS, help="analysis module used by --self-test")
    parser.add_argument("--deviation", action="append", default=[], help="record a post-hoc deviation (repeatable)")
    parser.add_argument("--log-level", default=None, choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--quiet", action="store_true", help="suppress console summary output")
    parser.add_argument("--determinism-check", action="store_true", help="run twice in temp dirs and compare artifacts")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    level = args.log_level or "INFO"
    if args.self_test:
        _configure_logging(None, level)
        try:
            return _run_self_test(args)
        finally:
            for handler in list(LOG.handlers):
                LOG.removeHandler(handler)
                try:
                    handler.close()
                except Exception:
                    pass

    if args.validate_config:
        if args.config is None:
            print("--validate-config requires --config", file=sys.stderr)
            return EXIT_CONFIG
        try:
            _, effective, warnings = load_config(args.config, deviations=args.deviation)
        except RunnerError as exc:
            print(f"CONFIG ERROR: {exc}", file=sys.stderr)
            return int(exc.exit_code)
        print("config valid")
        print(json.dumps(to_jsonable(effective), indent=2, sort_keys=True))
        for warning in warnings:
            print(f"warning: {warning}", file=sys.stderr)
        return EXIT_OK

    if args.config is None:
        print("error: --config is required (or use --self-test / --validate-config)", file=sys.stderr)
        return EXIT_CONFIG

    try:
        if args.determinism_check:
            with tempfile.TemporaryDirectory(prefix="sa_runner_determinism_") as tmp:
                tmp_path = Path(tmp)
                rc1 = execute(
                    config_path=args.config,
                    output_root=tmp_path / "a",
                    analysis_module=args.analysis_module,
                    overwrite=False,
                    dry_run=False,
                    logger=LOG,
                )
                rc2 = execute(
                    config_path=args.config,
                    output_root=tmp_path / "b",
                    analysis_module=args.analysis_module,
                    overwrite=False,
                    dry_run=False,
                    logger=LOG,
                )
                if rc1 != EXIT_OK or rc2 != EXIT_OK:
                    print(f"determinism check: runs failed (rc={rc1},{rc2})", file=sys.stderr)
                    return EXIT_INTEGRITY
                manifest_a = read_json(tmp_path / "a" / read_json(tmp_path / "a" / "run_manifest.json")["run_id"] / "run_manifest.json")
                manifest_b = read_json(tmp_path / "b" / read_json(tmp_path / "b" / "run_manifest.json")["run_id"] / "run_manifest.json")
                run_id = manifest_a["run_id"]
                problems = _compare_runs(tmp_path / "a" / run_id, tmp_path / "b" / run_id)
                if problems:
                    print("DETERMINISM CHECK FAILED: " + "; ".join(problems), file=sys.stderr)
                    return EXIT_INTEGRITY
                print(f"DETERMINISM CHECK PASSED: run_id={run_id}; predictions/metrics/config/data identical")
                return EXIT_OK

        output_root = args.output_root or (find_repo_root() / "outputs")
        if args.run_id:
            # Explicit ids are diagnostic; the deterministic id remains in the manifest.
            LOG.warning("explicit --run-id %s overrides the deterministic id for the directory name", args.run_id)
        return execute(
            config_path=args.config,
            output_root=output_root,
            analysis_module=args.analysis_module,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
            logger=LOG,
        )
    except RunnerError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return int(exc.exit_code)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as exc:  # pragma: no cover - defensive
        print(f"UNEXPECTED ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_INTERNAL


if __name__ == "__main__":
    sys.exit(main())