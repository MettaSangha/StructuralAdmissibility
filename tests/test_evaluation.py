import numpy as np
import pandas as pd
import pytest

import sa
from sa.evaluation import (
    baseline_atr,
    baseline_realized_vol,
    chronological_split,
    classification_metrics,
    evaluate_walk_forward,
    pca_reconstruction_error,
    regression_metrics,
    rolling_covariance,
    turnover_net_returns,
    validate_walk_forward,
    walk_forward_folds,
)


def test_chronological_split_is_contiguous_and_exhaustive():
    s = chronological_split(1000)
    assert np.array_equal(s["train"], np.arange(500))
    assert np.array_equal(s["val"], np.arange(500, 750))
    assert np.array_equal(s["test"], np.arange(750, 1000))
    assert len(np.intersect1d(s["train"], s["val"])) == 0
    assert len(np.intersect1d(s["train"], s["test"])) == 0
    assert len(np.intersect1d(s["val"], s["test"])) == 0
    assert np.array_equal(
        np.concatenate([s["train"], s["val"], s["test"]]), np.arange(1000)
    )


def test_walk_forward_folds_are_chronological_and_nonoverlapping():
    folds = walk_forward_folds(1000, n_folds=4, min_train=500)
    assert len(folds) == 4
    for train, test in folds:
        assert train.max() < test.min()
        assert len(np.intersect1d(train, test)) == 0
    validate_walk_forward(folds, n=1000)


def test_walk_forward_gap_embraces_boundary():
    folds = walk_forward_folds(1000, n_folds=3, min_train=500, gap=20)
    for train, test in folds:
        assert train.max() < test.min() - 20


def test_classification_metrics_perfect_and_single_class():
    y = np.array([0, 0, 1, 1])
    score = np.array([0.1, 0.2, 0.8, 0.9])
    m = classification_metrics(y, score)
    assert m["auc"] == pytest.approx(1.0)
    assert m["accuracy_at_0.5"] == pytest.approx(1.0)
    assert m["brier"] < 0.1
    single = classification_metrics(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3]))
    assert np.isnan(single["auc"])


def test_regression_metrics_known_values():
    y = np.array([1.0, 2.0, 3.0])
    pred = np.array([1.0, 2.0, 4.0])
    m = regression_metrics(y, pred)
    assert m["mae"] == pytest.approx(1 / 3)
    assert m["rmse"] == pytest.approx(np.sqrt(1 / 3))
    assert m["mean_error"] == pytest.approx(1 / 3)


def test_turnover_and_transaction_costs():
    positions = np.array([0.0, 1.0, 1.0])
    returns = np.array([0.1, 0.2, 0.3])
    gross = turnover_net_returns(positions, returns, cost_bps=0.0)
    assert gross["gross_return"] == pytest.approx(0.5)
    assert gross["net_return"] == pytest.approx(0.5)
    assert gross["turnover"] == pytest.approx(1.0)
    cost = turnover_net_returns(positions, returns, cost_bps=100.0)
    assert cost["cost"] == pytest.approx(0.01)
    assert cost["net_return"] == pytest.approx(0.5 - 0.01)


def test_rolling_covariance_shape_and_symmetry():
    rng = np.random.default_rng(0)
    returns = pd.DataFrame(rng.normal(size=(500, 3)))
    cov = rolling_covariance(returns, window=60)
    assert cov.shape == (441, 3, 3)
    assert np.allclose(cov, np.transpose(cov, (0, 2, 1)), equal_nan=True)


def test_baselines_and_pca():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(size=1000))
    vol = baseline_realized_vol(r, window=20)
    assert np.isnan(vol[:19]).all()
    assert np.isfinite(vol[19:]).all()

    high = 100 + np.abs(rng.normal(size=300))
    low = 99 + np.abs(rng.normal(size=300))
    close = 100 + rng.normal(size=300)
    atr = baseline_atr(high, low, close, window=14)
    assert np.isnan(atr[:13]).all()
    assert np.isfinite(atr[13:]).all()

    err = pca_reconstruction_error(rng.normal(size=(300, 5)), n_components=2)
    assert err >= 0.0
    with pytest.raises(ValueError):
        pca_reconstruction_error(np.ones((100, 5)), n_components=5)


def test_evaluate_walk_forward_ridge():
    rng = np.random.default_rng(2)
    n = 800
    X = np.column_stack([rng.normal(size=n), rng.normal(size=n)])
    y = np.sin(X[:, 0]) + 0.1 * rng.normal(size=n)
    folds = walk_forward_folds(n, n_folds=4, min_train=400)

    def fit_predict(X_train, y_train, X_test):
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler().fit(X_train)
        model = Ridge().fit(scaler.transform(X_train), y_train)
        return model.predict(scaler.transform(X_test))

    out = evaluate_walk_forward(
        fit_predict, X, y, folds, metric_fn=regression_metrics
    )
    assert len(out["y_pred"]) == sum(len(test) for _, test in folds)
    assert "overall" in out
    assert out["overall"]["rmse"] >= 0.0
    assert len(out["per_fold"]) == len(folds)