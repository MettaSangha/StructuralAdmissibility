"""Regression tests for runner metric/acceptance corrections and controls."""

import numpy as np
import pandas as pd
import pytest

from experiments.analysis import future_perturbation_control
from experiments.runner import (
    _apply_data_perturbation,
    _apply_sensitivity_spec,
    _build_acceptance,
    _compute_power,
    _primary_metric_for_target,
    _select_primary_spec,
)
from sa.data import synthetic_ohlcv


def _acceptance_cfg():
    return {
        "inference": {"alpha": 0.05},
        "metrics": {"min_practical_effect": {"dauc": 0.01}},
    }


def _primary_spec():
    return {
        "key": "candidate|high_vol",
        "hypothesis": "H3",
        "candidate": "candidate",
        "target": "high_vol",
        "metric": "dauc",
        "estimate": 0.02,
        "p_value": 0.01,
    }


def _incremental_with_pooled_estimate():
    return {
        "candidate|high_vol": {
            "estimate": 0.02,
            "per_fold_summary": {
                "median": 0.0,
                "mean": 0.01,
                "n_folds": 10,
                "n_positive": 9,
                "n_unstable": 0,
            },
            "bootstrap": {
                "dauc": {"ci_low": 0.001, "ci_high": 0.03, "se": 0.01}
            },
        }
    }


def test_acceptance_reports_pooled_estimate_but_gates_on_fold_median():
    cfg = _acceptance_cfg()
    incremental = _incremental_with_pooled_estimate()
    metadata = {
        "sensitivity": [
            {"candidate": "candidate", "metric": "dauc", "estimate": 0.015, "per_fold_median": 0.0}
        ]
    }
    controls = {"status": "pass", "deferred": []}
    result = _build_acceptance(
        cfg,
        _primary_spec(),
        incremental,
        {"candidate|high_vol": 0.02},
        controls,
        metadata,
    )
    assert result["status"] == "fail"
    assert result["checks"]["effect_size"]["estimate"] == pytest.approx(0.02)
    assert result["checks"]["effect_size"]["estimate_per_fold_median"] == 0.0
    assert result["checks"]["effect_size"]["gate_estimate"] == 0.0
    assert "robust per-fold median" in result["checks"]["effect_size"]["gate_definition"]
    assert result["checks"]["per_fold_diagnostic"]["met"] is None
    assert result["checks"]["sensitivity_stable"]["met"] is True


def test_acceptance_passes_when_fold_median_exceeds_min_effect():
    cfg = _acceptance_cfg()
    incremental = _incremental_with_pooled_estimate()
    incremental["candidate|high_vol"]["per_fold_summary"]["median"] = 0.02
    metadata = {
        "sensitivity": [
            {"candidate": "candidate", "metric": "dauc", "estimate": 0.02}
        ]
    }
    controls = {"status": "pass", "deferred": []}
    result = _build_acceptance(
        cfg,
        _primary_spec(),
        incremental,
        {"candidate|high_vol": 0.02},
        controls,
        metadata,
    )
    assert result["status"] == "pass"
    assert result["checks"]["effect_size"]["estimate"] == pytest.approx(0.02)
    assert result["checks"]["effect_size"]["gate_estimate"] == pytest.approx(0.02)


def test_acceptance_is_inconclusive_when_sensitivity_not_run():
    cfg = _acceptance_cfg()
    incremental = _incremental_with_pooled_estimate()
    incremental["candidate|high_vol"]["per_fold_summary"]["median"] = 0.02
    result = _build_acceptance(
        cfg,
        _primary_spec(),
        incremental,
        {"candidate|high_vol": 0.02},
        {"status": "pass", "deferred": []},
        {},
    )
    assert result["status"] == "inconclusive"
    assert "sensitivity_stable" in result["not_run"]


def test_sensitivity_spec_deep_copies_and_applies_window_or_parameter():
    cfg = {
        "measurement": {"families": {"h1_geometry": {"windows": [256, 512, 1024]}}},
        "models": {"regularizer": {"alpha": 1.0}},
    }
    windowed = _apply_sensitivity_spec(
        cfg,
        {"type": "family_windows", "family": "h1_geometry", "windows": [512]},
    )
    assert windowed["measurement"]["families"]["h1_geometry"]["windows"] == [512]
    assert cfg["measurement"]["families"]["h1_geometry"]["windows"] == [256, 512, 1024]

    parameterized = _apply_sensitivity_spec(
        cfg,
        {"type": "parameter", "path": "models.regularizer.alpha", "value": 0.1},
    )
    assert parameterized["models"]["regularizer"]["alpha"] == 0.1
    assert cfg["models"]["regularizer"]["alpha"] == 1.0


def test_future_perturbation_control_passes_for_synthetic_ohlc():
    df = synthetic_ohlcv(800, start="2022-01-01", seed=0)
    cfg = {
        "data": {
            "required_columns": ["timestamp", "open", "high", "low", "close", "volume"],
            "min_rows": 100,
        },
        "measurement": {
            "stride_hours": 24,
            "families": {"h1_geometry": {"enabled": True, "windows": [64]}},
        },
    }
    result = future_perturbation_control(df, cfg, seed=0)
    assert result["status"] == "passed"
    assert all(c["status"] == "passed" for c in result["checks"])
    assert result["max_abs_diff"] == 0.0

def test_compute_power_reads_metric_keyed_bootstrap_se():
    """Regression: bootstrap SE is keyed by metric, so null MDEs must not occur."""
    import math
    from statistics import NormalDist

    results = {
        "primary_tests": [_primary_spec()],
        "incremental": _incremental_with_pooled_estimate(),
        "power": {},
    }
    cfg = {"inference": {"alpha": 0.05, "power_beta": 0.2}}
    _compute_power(results, cfg)
    entry = results["power"]["candidate|high_vol"]
    expected_se = 0.01
    expected_mde = (NormalDist().inv_cdf(1 - 0.05 / 2) + NormalDist().inv_cdf(1 - 0.2)) * expected_se
    assert entry["bootstrap_se"] == pytest.approx(expected_se)
    assert entry["mde_at_power"] == pytest.approx(expected_mde)
    assert entry["note"] == (
        "MDE is the minimum detectable incremental metric at the configured power, "
        "from the bootstrap standard error. It is not a significance claim."
    )
    assert math.isfinite(entry["mde_at_power"])


def test_sensitivity_uses_per_fold_median_not_pooled_sign():
    """A pooled-positive sensitivity with a negative fold median must not pass."""
    cfg = _acceptance_cfg()
    incremental = _incremental_with_pooled_estimate()
    incremental["candidate|high_vol"]["per_fold_summary"]["median"] = 0.02
    metadata = {
        "sensitivity": [
            {
                "candidate": "candidate",
                "metric": "dauc",
                "estimate": 0.015,
                "per_fold_median": -0.01,
            }
        ]
    }
    result = _build_acceptance(
        cfg,
        _primary_spec(),
        incremental,
        {"candidate|high_vol": 0.02},
        {"status": "pass", "deferred": []},
        metadata,
    )
    assert result["checks"]["sensitivity_stable"]["met"] is False
    assert "reverse" in result["checks"]["sensitivity_stable"]["note"]


def test_primary_metric_comes_from_config_not_candidate_prefix():
    cfg = {"metrics": {"primary": {"H1": "dr2"}}}
    assert _primary_metric_for_target(cfg, "H1", "regression", "h3_candidate") == "dr2"
    # A hypothesis-level config metric for the primary target does not force the
    # other (secondary) target to use the wrong type-appropriate metric.
    assert _primary_metric_for_target(
        {"metrics": {"primary": {"H2": "dr2"}}}, "H2", "classification", "h2_candidate"
    ) == "dauc"
    assert _primary_metric_for_target(
        {"metrics": {"primary": {"H3": "dauc"}}}, "H3", "regression", "h3_candidate"
    ) == "dr2"


def test_data_perturbation_excludes_configured_timestamps():
    index = pd.date_range("2023-01-01", periods=5, freq="h", tz="UTC")
    frame = pd.DataFrame({"close": np.arange(5.0)}, index=index)
    out = _apply_data_perturbation(
        frame,
        {
            "type": "data_perturbation",
            "operation": "exclude_timestamps",
            "timestamps": ["2023-01-01T02:00:00Z"],
        },
    )
    assert len(out) == 4
    assert pd.Timestamp("2023-01-01T02:00:00Z") not in out.index


def test_select_primary_spec_uses_configured_metric_not_target_order():
    def test(key, candidate, metric):
        return {
            "key": key,
            "candidate": candidate,
            "metric": metric,
            "target": "high_vol" if metric == "dauc" else "rv24_log",
            "estimate": 0.01,
            "p_value": 0.2,
        }

    h3_tests = [
        test("h3|rv24_log", "h3_persistence", "dr2"),
        test("h3|high_vol", "h3_persistence", "dauc"),
    ]
    h3_cfg = {"run": {"hypothesis": "H3"}, "metrics": {"primary": {"H3": "dauc"}}}
    assert _select_primary_spec(h3_tests, h3_cfg)["metric"] == "dauc"

    h1_tests = [
        test("h1|rv24_log", "h1_geometry", "dr2"),
        test("h1|high_vol", "h1_geometry", "dauc"),
    ]
    h1_cfg = {"run": {"hypothesis": "H1"}, "metrics": {"primary": {"H1": "dr2"}}}
    assert _select_primary_spec(h1_tests, h1_cfg)["metric"] == "dr2"
