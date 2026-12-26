"""Baselines for the H1-H3 experiment protocol.

Baselines are always compared against the *same* baseline set.  The baseline
feature block contains:

* ATR(14)/close and its log (trailing volatility level);
* log trailing 24-hour realized variance and lags 1-3 (a conventional
  volatility persistence baseline);
* PCA reconstruction error of a trailing 256-row window and the top-3 PC
  scores, with the PCA fit on the training fold only;
* the causal filtered probability of the high-volatility state from a 2-state
  Gaussian HMM (or a documented heuristic fallback), fit on the training fold
  only.

Implementation decisions recorded for the protocol
-------------------------------------------------
1. ``RV24_t`` in protocol section 2 is the *forward* 24-hour realized variance
   and is the regression target.  The protocol's "log RV24_t and lags" baseline
   is therefore implemented as **log trailing 24-hour realized variance**
   (``rv24_past_t = sum_{i=0..23} r_{t-i}^2``), never the forward target.
   Using ``RV24_t`` as a feature would be direct target leakage.
2. The HMM is fitted on training-fold observations only.  Test-time values come
   from a causal **filtered** (forward-recursive) probability that at time ``t``
   uses only observations through ``t``.  Viterbi decoding and forward-backward
   smoothing are deliberately not used for the test feature, because they use
   future observations within a sequence.
3. If ``hmmlearn`` is unavailable, the HMM fit fails, or the fit produces
   non-finite parameters, a documented two-state volatility heuristic is used:
   a two-state Markov/Gaussian model whose high state is the upper half of the
   training-fold log trailing realized variance.  The substitution is recorded
   in ``BaselineFitted.hmm_backend`` and in every run manifest.
4. PCA is fit on the training fold's 12 causal features after train-median
   imputation and train standardization.  The reconstruction error is computed
   exactly for a trailing window in that standardized space; PC scores are the
   current row's projections.
5. Missing values are not imputed here.  The fold-level preprocessor fits a
   training median and adds missing indicators on training data only.

This module contains no model fitting on test data and no target values.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .features import FEATURE_NAMES

try:  # pragma: no cover - availability depends on the environment
    from hmmlearn.hmm import GaussianHMM

    _HAS_HMMLEARN = True
except Exception:  # pragma: no cover
    GaussianHMM = None  # type: ignore[assignment]
    _HAS_HMMLEARN = False


__all__ = [
    "BaselineFitted",
    "add_derived_features",
    "baseline_features",
    "fit_baselines",
    "filtered_high_probability",
    "hmm_available",
    "heuristic_two_state_params",
]


# Columns carried by the feature frame.  The 12 causal OHLCV features are the
# protocol's H1 input; the remaining columns are baseline inputs.
REQUIRED_BASE_COLUMNS: tuple[str, ...] = (
    "log_return",
    "log_rv24_past",
    "atr_close",
    *FEATURE_NAMES,
)


@dataclass(frozen=True)
class BaselineFitted:
    """Training-fold-fitted baseline components.

    All fitted quantities are available without importing hmmlearn at transform
    time; the HMM is stored as plain parameters plus the backend label.
    """

    pca_median: np.ndarray
    pca_mean: np.ndarray
    pca_scale: np.ndarray
    pca_components: np.ndarray
    pca_mean_centered: np.ndarray
    pca_explained_variance: np.ndarray
    pca_n_components: int
    pca_window: int
    hmm_backend: str
    hmm_obs_median: np.ndarray
    hmm_obs_mean: np.ndarray
    hmm_obs_scale: np.ndarray
    hmm_means: np.ndarray
    hmm_covars: np.ndarray
    hmm_transmat: np.ndarray
    hmm_startprob: np.ndarray
    high_state: int
    hmm_random_state: int
    hmm_n_iter: int
    hmm_tol: float
    hmm_cov_type: str
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        """JSON-friendly summary (no arrays)."""

        return {
            "pca_n_components": self.pca_n_components,
            "pca_window": self.pca_window,
            "pca_explained_variance": [float(v) for v in self.pca_explained_variance],
            "hmm_backend": self.hmm_backend,
            "high_state": int(self.high_state),
            "hmm_random_state": int(self.hmm_random_state),
            "hmm_n_iter": int(self.hmm_n_iter),
            "hmm_tol": float(self.hmm_tol),
            "hmm_cov_type": self.hmm_cov_type,
            "warnings": list(self.warnings),
        }


# ---------------------------------------------------------------------------
# Causal derived series
# ---------------------------------------------------------------------------


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add trailing volatility and ATR features to an OHLCV DataFrame.

    Every added column is a function of data through the current bar only.
    ``log_rv24_past_t`` is the log of the sum of squared returns over the
    trailing 24 hours including bar ``t`` (i.e. ``r_{t-23}^2 + ... + r_t^2``).
    ``atr_close_t`` is ATR(14)/close using the current bar's OHLC.
    """

    required = {"open", "high", "low", "close", "volume"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"missing OHLCV columns: {missing}")

    out = df.copy()
    if "timestamp" in out.columns:
        ts = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
        if ts.isna().any():
            raise ValueError("invalid timestamps in derived-feature input")
        out = out.drop(columns=["timestamp"]).set_index(ts)
    if not isinstance(out.index, pd.DatetimeIndex):
        raise ValueError("feature input must have a DatetimeIndex")

    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    values = out[["open", "high", "low", "close", "volume"]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("OHLCV input contains non-finite values")
    if (out[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLCV input contains non-positive prices")

    close = out["close"]
    log_return = np.log(close).diff()
    out["log_return"] = log_return

    # Trailing 24-hour realized variance, including the current return.
    out["rv24_past"] = log_return.pow(2).rolling(24, min_periods=24).sum()
    out["log_rv24_past"] = np.log(out["rv24_past"].clip(lower=1e-300))

    # ATR(14)/close.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - prev_close).abs(),
            (out["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()
    out["atr"] = atr
    out["atr_close"] = atr / close
    out["log_atr_close"] = np.log(out["atr_close"].clip(lower=1e-300))

    return out


def causal_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Full hourly frame with OHLCV, derived baselines, and 12 causal features.

    The 12 ``sa.features`` features are reindexed to the full OHLCV index, so
    warm-up rows are NaN rather than dropped.  Imputation is left to the
    fold-level trainer, which fits medians on training data only.
    """

    derived = add_derived_features(df)
    from .features import build_features

    feats = build_features(df, lag=0)
    # build_features returns a frame whose index is a subset (warm-up dropped).
    # Reindexing restores the full hourly index with NaNs for warm-up rows.
    feats = feats.reindex(derived.index)
    missing = [c for c in FEATURE_NAMES if c not in feats.columns]
    if missing:
        raise ValueError(f"build_features output missing columns: {missing}")
    out = derived.join(feats.loc[:, [c for c in FEATURE_NAMES if c not in derived.columns]], how="left")
    # ``derived`` already carries a causal log_return; do not duplicate it.
    return out


# ---------------------------------------------------------------------------
# Train-only preprocessing and fitting
# ---------------------------------------------------------------------------


def _median_impute_standardize(
    train: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (median, mean, scale, imputed+standardized train matrix).

    A column that is constant or all-NaN in train gets scale 1 and mean equal
    to its (imputed) train value, so the standardized column is zero rather
    than undefined.  The same statistics are reused at transform time.
    """

    if train.ndim != 2:
        raise ValueError("train must be a 2-D array")
    if train.size == 0:
        raise ValueError("train must not be empty")
    with np.errstate(invalid="ignore"):
        median = np.nanmedian(train, axis=0)
    median = np.where(np.isfinite(median), median, 0.0)
    imputed = np.where(np.isfinite(train), train, median)
    mean = imputed.mean(axis=0)
    scale = imputed.std(axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    z = (imputed - mean) / scale
    # Guard against pathological non-finite values after standardization.
    z = np.where(np.isfinite(z), z, 0.0)
    return median, mean, scale, z


def _impute_standardize(
    arr: np.ndarray,
    *,
    median: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    imputed = np.where(np.isfinite(arr), arr, median)
    z = (imputed - mean) / scale
    return np.where(np.isfinite(z), z, 0.0)


def _full_covars(covars: np.ndarray, n_states: int, n_obs: int) -> np.ndarray:
    """Normalize hmmlearn covariance arrays to shape (n_states, n_obs, n_obs)."""

    covars = np.asarray(covars, dtype=float)
    if covars.ndim == 3:
        return covars
    if covars.ndim == 2:
        # Diagonal covariance stored as (n_states, n_obs).
        return np.array([np.diag(covars[j]) for j in range(n_states)], dtype=float)
    raise ValueError(f"unrecognized covariance array shape: {covars.shape}")


def _heuristic_two_state_params(
    obs: np.ndarray,
    *,
    high_state: int = 1,
) -> dict[str, np.ndarray] | None:
    """Fit a transparent two-state Markov/Gaussian volatility heuristic.

    The high state is the upper half of the second observation dimension
    (log trailing realized variance).  Emissions are Gaussian per state;
    transitions are smoothed maximum-likelihood counts from the hard state
    sequence.  This is a fallback, not a hidden HMM fit.
    """

    obs = np.asarray(obs, dtype=float)
    if obs.ndim != 2 or obs.shape[1] < 2:
        return None
    if not np.isfinite(obs).all():
        return None
    n = obs.shape[0]
    if n < 20:
        return None
    median = float(np.median(obs[:, 1]))
    labels = (obs[:, 1] >= median).astype(int)
    if np.unique(labels).size < 2:
        return None

    k = 2
    d = obs.shape[1]
    means = np.empty((k, d), dtype=float)
    covars = np.empty((k, d, d), dtype=float)
    for j in range(k):
        block = obs[labels == j]
        if len(block) < 2:
            return None
        means[j] = block.mean(axis=0)
        cov = np.cov(block, rowvar=False)
        cov = np.atleast_2d(cov)
        # Regularize a singular covariance slightly.
        cov = cov + np.eye(d) * (1e-9 * max(1.0, float(np.trace(cov)) / d))
        covars[j] = cov

    trans = np.full((k, k), 1e-3, dtype=float)
    np.add.at(trans, (labels[:-1], labels[1:]), 1.0)
    trans /= trans.sum(axis=1, keepdims=True)
    start = np.bincount(labels, minlength=k).astype(float)
    start /= start.sum()
    if not (np.isfinite(means).all() and np.isfinite(covars).all()):
        return None
    return {
        "means": means,
        "covars": covars,
        "transmat": trans,
        "startprob": start,
        "high_state": np.int64(high_state),
    }


def _regularize_hmm_params(params: dict[str, np.ndarray], eps: float = 1e-6) -> dict[str, np.ndarray]:
    """Add a small ridge to HMM covariances so the filter remains PD."""

    out = dict(params)
    covars = np.asarray(out.get("covars"), dtype=float)
    if covars.ndim != 3:
        return out
    n_states, n_obs, _ = covars.shape
    regularised = np.empty_like(covars)
    for j in range(n_states):
        cov = 0.5 * (covars[j] + covars[j].T)
        scale = max(1.0, float(np.trace(cov)) / max(1, n_obs))
        cov = cov + eps * scale * np.eye(n_obs)
        try:
            vals, vecs = np.linalg.eigh(cov)
            vals = np.maximum(vals, eps * scale)
            regularised[j] = (vecs * vals) @ vecs.T
        except np.linalg.LinAlgError:
            regularised[j] = cov
    out["covars"] = regularised
    return out


def _try_hmmlearn(
    obs: np.ndarray,
    *,
    random_state: int,
    cov_type: str,
    n_iter: int,
    tol: float,
) -> dict[str, np.ndarray] | None:
    if not _HAS_HMMLEARN or GaussianHMM is None:
        return None
    try:
        model = GaussianHMM(
            n_components=2,
            covariance_type=cov_type,
            n_iter=n_iter,
            tol=tol,
            random_state=random_state,
            init_params="stmc",
            params="stmc",
        )
        model.fit(obs)
        means = np.asarray(model.means_, dtype=float)
        covars = _full_covars(np.asarray(model.covars_, dtype=float), 2, obs.shape[1])
        trans = np.asarray(model.transmat_, dtype=float)
        start = np.asarray(model.startprob_, dtype=float)
        if not (
            np.isfinite(means).all()
            and np.isfinite(covars).all()
            and np.isfinite(trans).all()
            and np.isfinite(start).all()
        ):
            return None
        if trans.shape != (2, 2) or start.shape != (2,):
            return None
        # The high-volatility state is the one with the larger mean log RV.
        high_state = int(np.argmax(means[:, 1]))
        return {
            "means": means,
            "covars": covars,
            "transmat": trans,
            "startprob": start,
            "high_state": np.int64(high_state),
        }
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Public fitting / transformation API
# ---------------------------------------------------------------------------


def fit_baselines(
    train_df: pd.DataFrame,
    *,
    n_components: int = 3,
    pca_window: int = 256,
    use_hmm: bool = True,
    random_state: int = 0,
    hmm_cov_type: str = "full",
    hmm_n_iter: int = 100,
    hmm_tol: float = 1e-3,
    eps: float = 1e-12,
) -> BaselineFitted:
    """Fit PCA and the 2-state HMM on training rows only.

    Parameters
    ----------
    train_df:
        Training rows.  Must contain the 12 causal features, ``log_return``,
        and ``log_rv24_past``.  No test or future data may be passed here.
    """

    if train_df is None or len(train_df) < 10:
        raise ValueError("train_df must contain at least 10 rows")
    missing = [c for c in REQUIRED_BASE_COLUMNS if c not in train_df.columns]
    if missing:
        raise ValueError(f"training frame missing columns: {missing}")
    if hmm_cov_type not in {"full", "diag", "spherical", "tied"}:
        raise ValueError(f"unsupported hmmlearn covariance type: {hmm_cov_type!r}")

    warnings: list[str] = []

    # PCA on the 12 causal features, train-median imputed and train-standardized.
    raw_feats = train_df.loc[:, list(FEATURE_NAMES)].to_numpy(dtype=float)
    pca_median, pca_mean, pca_scale, pca_z = _median_impute_standardize(raw_feats)
    k = int(min(max(1, n_components), len(FEATURE_NAMES), max(1, len(train_df) - 1)))
    try:
        from sklearn.decomposition import PCA

        pca = PCA(n_components=k, whiten=False, random_state=random_state)
        pca_z_fit = pca.fit_transform(pca_z)
        components = np.asarray(pca.components_, dtype=float)
        explained = np.asarray(pca.explained_variance_, dtype=float)
        pca_centered = np.zeros(k, dtype=float)  # PCA centers internally; store
        # PCA's own center in the standardized space (approximately zero, but
        # use the actual value for exact reconstruction-error arithmetic).
        pca_centered = np.asarray(pca.mean_, dtype=float)
    except Exception as exc:  # pragma: no cover - defensive
        raise RuntimeError(f"PCA fit failed: {exc}") from exc

    # HMM observations: [log return, log trailing 24h RV].
    obs_raw = train_df.loc[:, ["log_return", "log_rv24_past"]].to_numpy(dtype=float)
    hmm_median, hmm_mean, hmm_scale, obs = _median_impute_standardize(obs_raw)
    hmm_backend = "unavailable"
    params: dict[str, np.ndarray] | None = None
    if use_hmm:
        params = _try_hmmlearn(
            obs,
            random_state=int(random_state),
            cov_type=hmm_cov_type,
            n_iter=int(hmm_n_iter),
            tol=float(hmm_tol),
        )
        if params is not None:
            params = _regularize_hmm_params(params)
        if params is None and _HAS_HMMLEARN:
            warnings.append(
                "hmmlearn GaussianHMM fit failed or produced non-finite parameters; "
                "using the documented two-state heuristic"
            )
        elif params is None and not _HAS_HMMLEARN:
            warnings.append("hmmlearn is not installed; using the documented two-state heuristic")
        if params is None:
            params = _heuristic_two_state_params(obs, high_state=1)
            if params is not None:
                hmm_backend = "heuristic_two_state_volatility"
            else:
                hmm_backend = "unavailable"
                warnings.append(
                    "two-state heuristic is degenerate (insufficient rows or one state); "
                    "hmm_high_prob will be NaN and imputed by the fold preprocessor"
                )
        else:
            hmm_backend = "hmmlearn_gaussian"
    else:
        warnings.append("use_hmm=False; HMM baseline disabled")

    if params is None:
        # Degenerate HMM: store neutral parameters so transforms stay finite
        # and the backend flag makes the substitution explicit.
        params = {
            "means": np.zeros((2, 2), dtype=float),
            "covars": np.tile(np.eye(2, dtype=float) * 1e-12, (2, 1, 1)),
            "transmat": np.array([[0.5, 0.5], [0.5, 0.5]], dtype=float),
            "startprob": np.array([0.5, 0.5], dtype=float),
            "high_state": np.int64(1),
        }
        hmm_backend = "unavailable"

    return BaselineFitted(
        pca_median=pca_median,
        pca_mean=pca_mean,
        pca_scale=pca_scale,
        pca_components=components,
        pca_mean_centered=pca_centered,
        pca_explained_variance=explained,
        pca_n_components=k,
        pca_window=int(pca_window),
        hmm_backend=hmm_backend,
        hmm_obs_median=hmm_median,
        hmm_obs_mean=hmm_mean,
        hmm_obs_scale=hmm_scale,
        hmm_means=np.asarray(params["means"], dtype=float),
        hmm_covars=np.asarray(params["covars"], dtype=float),
        hmm_transmat=np.asarray(params["transmat"], dtype=float),
        hmm_startprob=np.asarray(params["startprob"], dtype=float),
        high_state=int(params["high_state"]),
        hmm_random_state=int(random_state),
        hmm_n_iter=int(hmm_n_iter),
        hmm_tol=float(hmm_tol),
        hmm_cov_type=hmm_cov_type,
        warnings=tuple(warnings),
    )


def filtered_high_probability(
    params: Mapping[str, np.ndarray],
    observations: np.ndarray,
) -> np.ndarray:
    """Causal filtered probability of the high-volatility HMM state.

    This is a forward recursive filter: at each time ``t`` the posterior uses
    only observations ``0..t``.  No future observations, Viterbi paths, or
    forward-backward smoothing enter the calculation.  Probabilities are
    normalized at every step, so the result is a proper filtered posterior.
    """

    obs = np.asarray(observations, dtype=float)
    if obs.ndim != 2:
        raise ValueError("observations must be a 2-D array")
    n = obs.shape[0]
    if n == 0:
        return np.array([], dtype=float)
    means = np.asarray(params["means"], dtype=float)
    covars = np.asarray(params["covars"], dtype=float)
    trans = np.asarray(params["transmat"], dtype=float)
    start = np.asarray(params["startprob"], dtype=float)
    high_state = int(params.get("high_state", 1))
    if means.ndim != 2 or covars.shape[0] != 2 or trans.shape != (2, 2):
        raise ValueError("HMM parameters must describe two states")
    if not (
        np.isfinite(means).all()
        and np.isfinite(covars).all()
        and np.isfinite(trans).all()
        and np.isfinite(start).all()
    ):
        raise ValueError("HMM parameters contain non-finite values")
    if obs.shape[1] != means.shape[1]:
        raise ValueError("observation dimension does not match HMM parameters")

    log_start = np.log(np.clip(start, 1e-300, 1.0))
    log_trans = np.log(np.clip(trans, 1e-300, 1.0))

    # Log Gaussian emissions per state.
    k, d = means.shape
    log_emit = np.empty((n, k), dtype=float)
    for j in range(k):
        diff = obs - means[j]
        cov = covars[j]
        sign, logdet = np.linalg.slogdet(cov)
        if sign <= 0 or not np.isfinite(logdet):
            raise ValueError("HMM covariance is not positive definite")
        solved = np.linalg.solve(cov, diff.T)
        log_emit[:, j] = -0.5 * (
            d * np.log(2.0 * np.pi) + logdet + np.einsum("ij,ij->i", diff, solved.T)
        )

    from scipy.special import logsumexp

    log_alpha = log_start + log_emit[0]
    log_alpha -= logsumexp(log_alpha)
    out = np.empty(n, dtype=float)
    out[0] = float(np.exp(log_alpha[high_state]))
    for t in range(1, n):
        # alpha_t(j) = [sum_i alpha_{t-1}(i) a_ij] * emit_t(j)
        log_pred = log_alpha[:, None] + log_trans.T  # [i, j]
        log_alpha = logsumexp(log_pred, axis=0) + log_emit[t]
        log_alpha -= logsumexp(log_alpha)
        out[t] = float(np.exp(log_alpha[high_state]))
    return out


def baseline_features(
    df: pd.DataFrame,
    fitted: BaselineFitted,
    *,
    include_hmm: bool = True,
) -> pd.DataFrame:
    """Build baseline features for every row using training-fold-fitted objects.

    The returned frame is aligned to ``df.index``.  Values may be NaN during
    warm-up; the fold-level preprocessor applies train-median imputation and
    missing indicators.  ATR/log trailing RV are causal and need no fitting.
    """

    missing = [c for c in ("log_return", "log_rv24_past", "atr_close") if c not in df.columns]
    if missing:
        raise ValueError(f"input frame missing baseline columns: {missing}")
    missing_feats = [c for c in FEATURE_NAMES if c not in df.columns]
    if missing_feats:
        raise ValueError(f"input frame missing feature columns: {missing_feats}")

    out = pd.DataFrame(index=df.index)
    out["log_atr_close"] = np.log(df["atr_close"].to_numpy(dtype=float).clip(1e-300))
    out["log_rv24_past"] = df["log_rv24_past"].to_numpy(dtype=float)
    for lag in (1, 2, 3):
        out[f"log_rv24_past_l{lag}"] = (
            pd.Series(out["log_rv24_past"], index=df.index).shift(lag).to_numpy()
        )

    # PCA reconstruction error and scores in the train-standardized space.
    feats = df.loc[:, list(FEATURE_NAMES)].to_numpy(dtype=float)
    z = _impute_standardize(
        feats,
        median=fitted.pca_median,
        mean=fitted.pca_mean,
        scale=fitted.pca_scale,
    )
    scores = z @ fitted.pca_components.T
    for j in range(fitted.pca_n_components):
        out[f"pca_pc{j + 1}"] = scores[:, j]

    # Exact trailing-window reconstruction error using cumulative sums.
    n = len(df)
    window = int(fitted.pca_window)
    recon = np.full(n, np.nan, dtype=float)
    if n >= window and window >= 2:
        valid_raw = np.isfinite(feats).all(axis=1)
        valid_cum = np.cumsum(valid_raw.astype(np.int64))
        c1 = np.cumsum(z, axis=0)
        c2 = np.cumsum(z[:, :, None] * z[:, None, :], axis=0)
        components = fitted.pca_components
        projection = components.T @ components  # d x d
        for i in range(window - 1, n):
            start = i - window + 1
            if valid_cum[i] - (valid_cum[start - 1] if start > 0 else 0) != window:
                continue
            s1 = c1[i] - (c1[start - 1] if start > 0 else 0.0)
            s2 = c2[i] - (c2[start - 1] if start > 0 else 0.0)
            mean_w = s1 / window
            cov_w = s2 / window - np.outer(mean_w, mean_w)
            cov_w = 0.5 * (cov_w + cov_w.T)
            center = mean_w - fitted.pca_mean_centered
            # Per-sample reconstruction error in the PCA basis.
            proj_var = np.sum((cov_w @ components.T) * components.T)
            err = float(np.sum(center * center) + np.trace(cov_w) - proj_var)
            recon[i] = max(0.0, err)
    out["pca_recon_err"] = recon
    out["log_pca_recon_err"] = np.log1p(np.clip(recon, 0.0, None))

    if include_hmm:
        obs_raw = df.loc[:, ["log_return", "log_rv24_past"]].to_numpy(dtype=float)
        obs = _impute_standardize(
            obs_raw,
            median=fitted.hmm_obs_median,
            mean=fitted.hmm_obs_mean,
            scale=fitted.hmm_obs_scale,
        )
        params = {
            "means": fitted.hmm_means,
            "covars": fitted.hmm_covars,
            "transmat": fitted.hmm_transmat,
            "startprob": fitted.hmm_startprob,
            "high_state": fitted.high_state,
        }
        out["hmm_high_prob"] = filtered_high_probability(params, obs)
    else:
        out["hmm_high_prob"] = np.nan

    return out


def hmm_available() -> bool:
    """Whether hmmlearn's GaussianHMM can be imported."""

    return _HAS_HMMLEARN


def heuristic_two_state_params(
    observations: np.ndarray,
    *,
    high_state: int = 1,
) -> dict[str, np.ndarray] | None:
    """Public wrapper around the documented heuristic fallback."""

    return _heuristic_two_state_params(observations, high_state=high_state)