"""Regime states, distances, and admissibility scoring.

A regime state is a vector of independently computed structural measurements:
local covariance geometry, a finite-time maximal Lyapunov estimate, and
persistence-descriptors.  The modules are kept separate so that each block can
be validated before any combination.

The heuristic admissibility score is a similarity kernel in standardized
state space.  It is not a probability.  Use
:class:`AdmissibilityCalibrator` only with labeled data and an
out-of-sample calibration protocol.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler

from .config import (
    GeometryConfig,
    DynamicsConfig,
    RegimeConfig,
    TopologyConfig,
)
from .dynamics import estimate_max_lyapunov_series
from .geometry import local_covariance_geometry
from .topology import topology_features


@dataclass(frozen=True)
class RegimeState:
    features: np.ndarray
    names: tuple[str, ...]
    timestamp: pd.Timestamp | None = None
    metadata: dict = field(default_factory=dict)

    def vector(self) -> np.ndarray:
        return np.asarray(self.features, dtype=float)


def regime_feature_names(config: RegimeConfig) -> tuple[str, ...]:
    names: list[str] = []
    if config.include_geometry:
        names.extend(
            [
                "geo_participation_ratio",
                "geo_effective_rank",
                "geo_condition_number",
            ]
        )
    if config.include_dynamics:
        names.extend(["dyn_lyapunov_max", "dyn_sufficient"])
    if config.include_topology:
        # topology_features emits five descriptors per homology dimension.
        descriptors = (
            "log1p_n_intervals",
            "persistence_entropy",
            "log1p_total_persistence_over_diameter",
            "max_lifetime_over_diameter",
            "mean_lifetime_over_diameter",
        )
        for d in range(config.topology_maxdim + 1):
            names.extend(f"topo_d{d}_{suffix}" for suffix in descriptors)
    return tuple(names)


def build_regime_features(
    window: np.ndarray,
    dynamics_series: np.ndarray,
    *,
    config: RegimeConfig | None = None,
    geometry_config: GeometryConfig | None = None,
    dynamics_config: DynamicsConfig | None = None,
    topology_config: TopologyConfig | None = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Build one regime-state vector from a causal window.

    Parameters
    ----------
    window:
        ``(n_samples, n_features)`` observations.  The window must be causal
        with respect to the timestamp at which the state is used.
    dynamics_series:
        Scalar series (e.g. log returns) aligned with ``window``.  The Lyapunov
        estimate is computed from a delay embedding of this series, not from
        heterogeneous raw columns.
    config:
        Which blocks to include.
    geometry_config, dynamics_config, topology_config:
        Component settings.  Topology defaults to
        :class:`~sa.config.TopologyConfig` with the config's max dimension.
    """

    cfg = config or RegimeConfig()
    window = np.asarray(window, dtype=float)
    dynamics_series = np.asarray(dynamics_series, dtype=float)
    if window.ndim != 2:
        raise ValueError("window must be a 2-D array")
    if dynamics_series.ndim != 1:
        raise ValueError("dynamics_series must be one-dimensional")
    if len(window) != len(dynamics_series):
        raise ValueError("window and dynamics_series must have the same length")
    if len(window) < 20:
        raise ValueError("window must contain at least 20 observations")
    if not np.isfinite(window).all() or not np.isfinite(dynamics_series).all():
        raise ValueError("window/dynamics_series contain non-finite values")

    topology_cfg = topology_config or TopologyConfig(
        maxdim=cfg.topology_maxdim
    )
    if topology_cfg.maxdim != cfg.topology_maxdim:
        raise ValueError(
            "topology_config.maxdim must equal RegimeConfig.topology_maxdim"
        )
    parts: list[np.ndarray] = []
    names: list[str] = []

    if cfg.include_geometry:
        geo = local_covariance_geometry(
            window, config=geometry_config or GeometryConfig()
        )
        parts.append(geo.vector())
        names.extend(
            [
                "geo_participation_ratio",
                "geo_effective_rank",
                "geo_condition_number",
            ]
        )

    if cfg.include_dynamics:
        dcfg = dynamics_config or DynamicsConfig()
        dyn = estimate_max_lyapunov_series(
            dynamics_series,
            dimension=dcfg.dimension,
            delay=dcfg.delay,
            max_skip=dcfg.max_skip,
            t_max=dcfg.t_max,
            fit_start=dcfg.fit_start,
            saturation_drop=dcfg.saturation_drop,
            min_fit_points=dcfg.min_fit_points,
            statistic=dcfg.statistic,
        )
        parts.append(np.array([dyn.exponent, float(dyn.sufficient)]))
        names.extend(["dyn_lyapunov_max", "dyn_sufficient"])

    if cfg.include_topology:
        parts.append(
            topology_features(
                window,
                maxdim=topology_cfg.maxdim,
                min_persistence=topology_cfg.min_persistence,
                normalize_entropy=topology_cfg.normalize_entropy,
            )
        )
        descriptors = (
            "log1p_n_intervals",
            "persistence_entropy",
            "log1p_total_persistence_over_diameter",
            "max_lifetime_over_diameter",
            "mean_lifetime_over_diameter",
        )
        for d in range(topology_cfg.maxdim + 1):
            names.extend(f"topo_d{d}_{suffix}" for suffix in descriptors)

    features = np.concatenate(parts) if parts else np.array([], dtype=float)
    if not np.isfinite(features).all():
        raise ValueError("regime features contain non-finite values")
    if tuple(names) != regime_feature_names(cfg):
        # Internal consistency guard: the concatenated vector must match the
        # declared names for a given configuration.
        raise AssertionError("regime feature names/length mismatch")
    return features, tuple(names)


@dataclass(frozen=True)
class RegimeSeries:
    features: np.ndarray
    timestamps: pd.Index
    feature_names: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.features)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.features, columns=list(self.feature_names), index=self.timestamps)


def compute_regime_series(
    X: np.ndarray | pd.DataFrame,
    dynamics_series: np.ndarray,
    *,
    window: int = 120,
    timestamps: pd.Index | None = None,
    config: RegimeConfig | None = None,
    geometry_config: GeometryConfig | None = None,
    dynamics_config: DynamicsConfig | None = None,
    topology_config: TopologyConfig | None = None,
) -> RegimeSeries:
    """Compute a causal sequence of regime states.

    For each timestamp ``t`` (from ``window`` to ``n-1``), the state uses
    ``X[t-window:t]`` and ``dynamics_series[t-window:t]``; the current row is
    excluded.  This is intentionally conservative: a state at ``t`` uses data
    strictly before ``t``.

    If ``X`` is a DataFrame with a DatetimeIndex, that index is used by
    default.  Otherwise, pass ``timestamps`` or use a ``RangeIndex``.
    """

    if window < 20:
        raise ValueError("window must be at least 20")
    X_array = np.asarray(X, dtype=float)
    dynamics_series = np.asarray(dynamics_series, dtype=float)
    if X_array.ndim != 2:
        raise ValueError("X must be a 2-D array")
    if dynamics_series.ndim != 1:
        raise ValueError("dynamics_series must be one-dimensional")
    if len(X_array) != len(dynamics_series):
        raise ValueError("X and dynamics_series must have the same length")
    if len(X_array) <= window:
        raise ValueError("series is too short for the requested window")

    if isinstance(X, pd.DataFrame):
        index = X.index
    elif timestamps is not None:
        index = pd.Index(timestamps)
        if len(index) != len(X_array):
            raise ValueError("timestamps length must match X")
    else:
        index = pd.RangeIndex(len(X_array))
    if not isinstance(index, pd.DatetimeIndex):
        index = pd.RangeIndex(len(X_array))

    features: list[np.ndarray] = []
    names: tuple[str, ...] | None = None
    for t in range(window, len(X_array)):
        vec, names = build_regime_features(
            X_array[t - window : t],
            dynamics_series[t - window : t],
            config=config,
            geometry_config=geometry_config,
            dynamics_config=dynamics_config,
            topology_config=topology_config,
        )
        features.append(vec)
    assert names is not None
    return RegimeSeries(
        features=np.vstack(features),
        timestamps=index[window:],  # type: ignore[index]
        feature_names=names,
    )


class RegimeSpace:
    """Standardized regime state space with a distance and heuristic kernel."""

    def __init__(
        self,
        scaler: StandardScaler,
        feature_names: Sequence[str] | tuple[str, ...],
    ):
        self.scaler = scaler
        self.feature_names = tuple(feature_names)
        if len(self.feature_names) != getattr(scaler, "n_features_in_", -1):
            raise ValueError("feature_names length does not match the scaler")

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        feature_names: Sequence[str] | tuple[str, ...] | None = None,
    ) -> "RegimeSpace":
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2:
            raise ValueError("X must be a 2-D array of regime states")
        if len(arr) < 2:
            raise ValueError("at least two regime states are required to fit a space")
        if not np.isfinite(arr).all():
            raise ValueError("regime states contain non-finite values")
        names = (
            tuple(feature_names)
            if feature_names is not None
            else tuple(range(arr.shape[1]))
        )
        if len(names) != arr.shape[1]:
            raise ValueError("feature_names length does not match X")
        scaler = StandardScaler().fit(arr)
        return cls(scaler, names)

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            raise ValueError("X must be 1-D or 2-D")
        if arr.shape[1] != len(self.feature_names):
            raise ValueError("feature count does not match the fitted regime space")
        if not np.isfinite(arr).all():
            raise ValueError("regime states contain non-finite values")
        return self.scaler.transform(arr)

    def distance(self, a: np.ndarray, b: np.ndarray) -> float:
        aa = self.transform(a)
        bb = self.transform(b)
        if aa.shape[0] != 1 or bb.shape[0] != 1:
            raise ValueError("distance expects one state at a time")
        return float(np.linalg.norm(aa[0] - bb[0]))

    def heuristic_score(
        self, prev: np.ndarray, curr: np.ndarray, *, length_scale: float = 1.0
    ) -> float:
        """Gaussian similarity in standardized space.

        This is a heuristic score in (0, 1], not a calibrated probability.
        """

        if length_scale <= 0:
            raise ValueError("length_scale must be positive")
        d = self.distance(prev, curr)
        return float(np.exp(-0.5 * (d / length_scale) ** 2))


def heuristic_admissibility(
    prev: np.ndarray | None,
    curr: np.ndarray,
    space: RegimeSpace,
    *,
    length_scale: float = 1.0,
) -> float:
    """Heuristic admissibility/similarity for a transition.

    Returns ``NaN`` when there is no previous state.  The result is not a
    probability and must not be reported as one.
    """

    if prev is None:
        return float("nan")
    return space.heuristic_score(prev, curr, length_scale=length_scale)


class AdmissibilityCalibrator:
    """Monotone isotonic calibration of heuristic scores to binary labels.

    Calibration must be fit on data that was not used to fit the underlying
    score/model and evaluated out of sample.  Isotonic regression produces a
    monotone mapping in [0, 1]; it does not guarantee calibration on future
    distributions.
    """

    def __init__(self):
        self.isotonic_: IsotonicRegression | None = None

    def fit(
        self, scores: np.ndarray, labels: np.ndarray
    ) -> "AdmissibilityCalibrator":
        s = np.asarray(scores, dtype=float).ravel()
        y = np.asarray(labels).ravel()
        if len(s) != len(y):
            raise ValueError("scores and labels must have the same length")
        if len(s) < 2:
            raise ValueError("at least two calibration observations are required")
        if not np.isfinite(s).all():
            raise ValueError("scores contain non-finite values")
        if not set(np.unique(y)).issubset({0, 1}):
            raise ValueError("labels must be binary 0/1")
        if np.unique(y).size < 2:
            raise ValueError("calibration labels must contain both classes")
        self.isotonic_ = IsotonicRegression(
            y_min=0.0, y_max=1.0, out_of_bounds="clip"
        ).fit(s, y.astype(float))
        return self

    def predict_score(self, scores: np.ndarray) -> np.ndarray:
        if self.isotonic_ is None:
            raise RuntimeError("calibrator is not fitted")
        s = np.asarray(scores, dtype=float).ravel()
        if not np.isfinite(s).all():
            raise ValueError("scores contain non-finite values")
        return np.asarray(self.isotonic_.predict(s), dtype=float)

    def predict_proba(self, scores: np.ndarray) -> np.ndarray:
        p = self.predict_score(scores)
        return np.column_stack([1.0 - p, p])