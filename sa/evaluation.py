"""Chronological evaluation, baselines, and walk-forward utilities.

All splitting is chronological.  Callers are responsible for fitting any
scaler/model on training data only; :func:`evaluate_walk_forward` calls a
supplied ``fit_predict`` function with explicit train/test arrays so leakage
is visible in the experiment code.
"""

from __future__ import annotations

from typing import Callable, Iterable, Sequence
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    r2_score,
)


def _validate_binary(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y).ravel()
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y_true must contain only 0/1")
    return y.astype(int)


def chronological_split(
    n: int,
    *,
    train_frac: float = 0.5,
    val_frac: float = 0.25,
    test_frac: float = 0.25,
) -> dict[str, np.ndarray]:
    """Return contiguous train/validation/test index arrays.

    The fractions must sum to one.  No shuffling is performed.  The test block
    is the remainder after rounding the train/validation sizes, which keeps the
    three blocks exhaustive and non-overlapping.
    """

    if n < 3:
        raise ValueError("n must be at least 3")
    total = train_frac + val_frac + test_frac
    if not abs(total - 1.0) < 1e-9:
        raise ValueError("split fractions must sum to 1")
    if min(train_frac, val_frac, test_frac) <= 0:
        raise ValueError("all split fractions must be positive")

    n_train = int(np.floor(n * train_frac))
    n_val = int(np.floor(n * val_frac))
    n_test = n - n_train - n_val
    if n_train <= 0 or n_val <= 0 or n_test <= 0:
        raise ValueError("split produces an empty block; increase n or adjust fractions")

    return {
        "train": np.arange(0, n_train, dtype=int),
        "val": np.arange(n_train, n_train + n_val, dtype=int),
        "test": np.arange(n_train + n_val, n, dtype=int),
    }


def walk_forward_folds(
    n: int,
    *,
    n_folds: int = 4,
    min_train: int | None = None,
    gap: int = 0,
    expanding: bool = True,
    train_size: int | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return contiguous walk-forward train/test index pairs.

    The first ``min_train`` observations (default: half the sample) form the
    initial training pool.  The remaining observations are divided into
    ``n_folds`` contiguous test blocks.  With ``expanding=True``, each fold
    trains on all observations before its test block (minus ``gap``).  With
    ``expanding=False``, a fixed-size sliding training window is used.
    """

    if n < 10:
        raise ValueError("n must be at least 10")
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")
    if gap < 0:
        raise ValueError("gap must be non-negative")
    if min_train is None:
        min_train = int(np.ceil(0.5 * n))
    if min_train < 2 or min_train >= n:
        raise ValueError("min_train must be in [2, n-1]")
    if not expanding and train_size is None:
        raise ValueError("train_size is required when expanding=False")
    if not expanding and train_size is not None and train_size < 2:
        raise ValueError("train_size must be at least 2")

    residual = n - min_train
    if residual < n_folds:
        raise ValueError("not enough observations for the requested folds")
    edges = np.linspace(min_train, n, n_folds + 1).astype(int)
    folds: list[tuple[np.ndarray, np.ndarray]] = []

    for k in range(n_folds):
        start, end = int(edges[k]), int(edges[k + 1])
        if end <= start:
            continue
        test = np.arange(start, end, dtype=int)
        train_end = start - gap
        if expanding:
            train_stop = max(0, train_end)
            train = np.arange(0, train_stop, dtype=int)
        else:
            assert train_size is not None
            train_start = max(0, train_end - train_size)
            train = np.arange(train_start, train_stop, dtype=int)
        if len(train) == 0:
            continue
        folds.append((train, test))
    if not folds:
        raise ValueError("no valid walk-forward folds; adjust min_train/n_folds/gap")
    return folds


def validate_walk_forward(
    folds: Iterable[tuple[np.ndarray, np.ndarray]], n: int | None = None
) -> None:
    """Assert that each train block precedes its test block and has no overlap."""

    for k, (train, test) in enumerate(folds):
        train = np.asarray(train)
        test = np.asarray(test)
        if len(train) == 0 or len(test) == 0:
            raise ValueError(f"fold {k} has an empty train or test block")
        if train.max() >= test.min():
            raise ValueError(f"fold {k} train/test overlap or train starts after test")
        if np.intersect1d(train, test).size:
            raise ValueError(f"fold {k} has train/test index overlap")
    if n is not None:
        for train, test in folds:
            if train.max() >= n or test.max() >= n:
                raise ValueError("fold index out of bounds")


def classification_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    y_true = _validate_binary(y_true)
    y_score = np.asarray(y_score, dtype=float).ravel()
    if len(y_true) != len(y_score):
        raise ValueError("y_true and y_score must have the same length")
    if not np.isfinite(y_score).all():
        raise ValueError("y_score contains non-finite values")
    if np.unique(y_true).size < 2:
        return {
            "n": float(len(y_true)),
            "positive_rate": float(y_true.mean()),
            "auc": float("nan"),
            "brier": float(brier_score_loss(y_true, y_score)),
            "log_loss": float("nan"),
            "accuracy_at_0.5": float(accuracy_score(y_true, (y_score >= 0.5).astype(int))),
            "precision": float("nan"),
            "recall": float("nan"),
            "f1": float("nan"),
        }
    out: dict[str, float] = {
        "n": float(len(y_true)),
        "positive_rate": float(y_true.mean()),
        "auc": float(roc_auc_score(y_true, y_score)),
        "brier": float(brier_score_loss(y_true, y_score)),
        "log_loss": float(log_loss(y_true, np.column_stack([1 - y_score, y_score]), labels=[0, 1])),
        "accuracy_at_0.5": float(accuracy_score(y_true, (y_score >= 0.5).astype(int))),
        "precision": float(precision_score(y_true, (y_score >= 0.5).astype(int), zero_division=0)),
        "recall": float(recall_score(y_true, (y_score >= 0.5).astype(int), zero_division=0)),
        "f1": float(f1_score(y_true, (y_score >= 0.5).astype(int), zero_division=0)),
    }
    return out


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if not (np.isfinite(y_true).all() and np.isfinite(y_pred).all()):
        raise ValueError("inputs contain non-finite values")
    err = y_pred - y_true
    out = {
        "n": float(len(y_true)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mean_error": float(np.mean(err)),
    }
    out["r2"] = float(r2_score(y_true, y_pred)) if np.unique(y_true).size > 1 else float("nan")
    if len(y_true) > 2 and np.unique(y_true).size > 1 and np.unique(y_pred).size > 1:
        out["spearman"] = float(spearmanr(y_true, y_pred).statistic)
    else:
        out["spearman"] = float("nan")
    return out


def turnover_net_returns(
    positions: np.ndarray,
    returns: np.ndarray,
    *,
    cost_bps: float = 0.0,
) -> dict[str, float | np.ndarray]:
    """Simple backtest accounting for linear transaction costs.

    ``positions`` are target holdings per period (e.g. 0/1 or weights in
    [-1, 1]); ``returns`` are simple returns for the same periods.  Costs are
    charged on absolute position changes at ``cost_bps`` basis points per unit
    traded.  This is a bookkeeping baseline, not a full market-impact model.
    """

    p = np.asarray(positions, dtype=float).ravel()
    r = np.asarray(returns, dtype=float).ravel()
    if len(p) != len(r):
        raise ValueError("positions and returns must have the same length")
    if not (np.isfinite(p).all() and np.isfinite(r).all()):
        raise ValueError("inputs contain non-finite values")
    if cost_bps < 0:
        raise ValueError("cost_bps must be non-negative")
    trades = np.abs(np.diff(p, prepend=p[:1]))
    cost = trades * (cost_bps / 10_000.0)
    gross = p * r
    net = gross - cost
    return {
        "gross_return": float(gross.sum()),
        "cost": float(cost.sum()),
        "net_return": float(net.sum()),
        "turnover": float(trades.sum()),
        "gross_series": gross,
        "net_series": net,
        "trade_series": trades,
    }


def rolling_covariance(
    returns: pd.DataFrame, *, window: int = 60, bias: bool = False
) -> np.ndarray:
    """Rolling covariance matrices for a returns DataFrame.

    Returns an array of shape ``(n_windows, n_columns, n_columns)``.  Warm-up
    rows are NaN.  This is a covariance estimator, not a forecast.
    """

    if not isinstance(returns, pd.DataFrame):
        raise ValueError("returns must be a pandas DataFrame")
    if window < 2:
        raise ValueError("window must be at least 2")
    arr = returns.to_numpy(dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError("returns contain non-finite values")
    n, k = arr.shape
    out = np.full((max(0, n - window + 1), k, k), np.nan)
    for i in range(n - window + 1):
        block = arr[i : i + window]
        out[i] = np.cov(block, rowvar=False, bias=bias)
    return out


def baseline_realized_vol(
    returns: pd.Series | np.ndarray, *, window: int = 20
) -> np.ndarray:
    """Rolling standard deviation of simple/log returns (a persistence baseline)."""

    r = pd.Series(returns, dtype=float) if not isinstance(returns, pd.Series) else returns
    if window < 2:
        raise ValueError("window must be at least 2")
    return r.rolling(window, min_periods=window).std().to_numpy()


def baseline_atr(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    *,
    window: int = 14,
) -> np.ndarray:
    """Average true range (ATR) for OHLC data."""

    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    if not (len(h) == len(l) == len(c)):
        raise ValueError("high, low, and close must have the same length")
    if window < 1:
        raise ValueError("window must be positive")
    prev_close = np.empty_like(c)
    prev_close[0] = c[0]
    prev_close[1:] = c[:-1]
    tr = np.maximum(
        h - l,
        np.maximum(np.abs(h - prev_close), np.abs(l - prev_close)),
    )
    return pd.Series(tr).rolling(window, min_periods=window).mean().to_numpy()


def pca_reconstruction_error(X: np.ndarray, n_components: int = 2) -> float:
    """Mean squared reconstruction error from a PCA fit (no train/test split here)."""

    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be 2-D")
    if n_components < 1 or n_components >= X.shape[1]:
        raise ValueError("n_components must be in [1, n_features-1]")
    centered = X - X.mean(axis=0, keepdims=True)
    # Full SVD to avoid sklearn's optional dependency surface here.
    _, s, vh = np.linalg.svd(centered, full_matrices=False)
    recon = centered @ vh[:n_components].T @ vh[:n_components]
    return float(np.mean((centered - recon) ** 2))


FitPredict = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def evaluate_walk_forward(
    fit_predict: FitPredict,
    X: np.ndarray,
    y: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    metric_fn: Callable[[np.ndarray, np.ndarray], dict[str, float]] | None = None,
) -> dict[str, object]:
    """Run a caller-supplied fit/predict function over walk-forward folds.

    ``fit_predict(X_train, y_train, X_test)`` must fit any preprocessing on
    ``X_train`` only.  Predictions are concatenated in fold order.
    """

    X = np.asarray(X, dtype=float)
    y = np.asarray(y).ravel()
    if X.ndim != 2:
        raise ValueError("X must be 2-D")
    if len(X) != len(y):
        raise ValueError("X and y must have the same length")
    validate_walk_forward(folds, n=len(X))

    preds: list[np.ndarray] = []
    truths: list[np.ndarray] = []
    fold_ids: list[int] = []
    per_fold: list[dict[str, object]] = []
    for k, (train, test) in enumerate(folds):
        pred = np.asarray(fit_predict(X[train], y[train], X[test]), dtype=float).ravel()
        if len(pred) != len(test):
            raise ValueError(f"fold {k} returned {len(pred)} predictions for {len(test)} rows")
        preds.append(pred)
        truths.append(y[test])
        fold_ids.append(np.full(len(test), k))
        if metric_fn is not None:
            per_fold.append({"fold": k, "metrics": metric_fn(y[test], pred)})

    y_pred = np.concatenate(preds) if preds else np.array([])
    y_true = np.concatenate(truths) if truths else np.array([])
    out: dict[str, object] = {
        "y_true": y_true,
        "y_pred": y_pred,
        "fold_id": np.concatenate(fold_ids) if fold_ids else np.array([]),
        "per_fold": per_fold,
    }
    if metric_fn is not None and len(y_true):
        out["overall"] = metric_fn(y_true, y_pred)
    return out