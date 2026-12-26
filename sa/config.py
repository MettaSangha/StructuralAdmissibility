"""Configuration objects for reproducible research runs.

Configurations are frozen dataclasses with explicit validation.  Keeping them
separate from algorithms makes experiment settings inspectable and testable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union


def _require_positive(name: str, value: float) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")


def _require_nonnegative(name: str, value: float) -> None:
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")


@dataclass(frozen=True)
class DataConfig:
    """Market data request settings.

    Parameters are deliberately explicit: a research run should not depend on
    ambient exchange defaults or a hard-coded symbol/timeframe.
    """

    symbol: str = "BTC/USDT"
    timeframe: str = "1h"
    since: Union[str, None] = None
    until: Union[str, None] = None
    exchange_id: str = "binanceus"
    cache_dir: Union[str, None] = None

    def __post_init__(self) -> None:
        if not self.symbol:
            raise ValueError("symbol must be non-empty")
        if not self.timeframe:
            raise ValueError("timeframe must be non-empty")
        if not self.exchange_id:
            raise ValueError("exchange_id must be non-empty")


@dataclass(frozen=True)
class FeatureConfig:
    """Causal feature configuration.

    ``lag`` shifts features backwards by that many bars.  A lag of 0 means the
    features use the current bar's close (a decision at the bar close).  A lag
    of 1 makes them available at the next bar and is safer for execution-aware
    backtests.
    """

    vol_window: int = 20
    volume_window: int = 20
    lag: int = 0

    def __post_init__(self) -> None:
        if self.vol_window < 2:
            raise ValueError("vol_window must be at least 2")
        if self.volume_window < 2:
            raise ValueError("volume_window must be at least 2")
        if self.lag < 0:
            raise ValueError("lag must be non-negative")


@dataclass(frozen=True)
class GeometryConfig:
    """Local covariance geometry settings.

    ``eigen_floor`` is relative to the largest eigenvalue.  It controls the
    effective-rank estimate only; it is not a curvature estimate.
    """

    ridge: float = 1e-12
    eigen_floor: float = 1e-12

    def __post_init__(self) -> None:
        _require_nonnegative("ridge", self.ridge)
        _require_nonnegative("eigen_floor", self.eigen_floor)


@dataclass(frozen=True)
class DynamicsConfig:
    """Delay-embedding and nearest-neighbor settings for Rosenstein estimation."""

    dimension: int = 2
    delay: int = 1
    max_skip: int = 20
    t_max: Union[int, None] = None
    fit_start: int = 5
    saturation_drop: float = 0.90
    min_fit_points: int = 5
    statistic: str = "median"

    def __post_init__(self) -> None:
        if self.dimension < 1:
            raise ValueError("dimension must be at least 1")
        if self.delay < 1:
            raise ValueError("delay must be at least 1")
        if self.max_skip < 1:
            raise ValueError("max_skip must be at least 1")
        if self.fit_start < 1:
            raise ValueError("fit_start must be at least 1")
        if self.min_fit_points < 2:
            raise ValueError("min_fit_points must be at least 2")
        if not 0.0 < self.saturation_drop < 1.0:
            raise ValueError("saturation_drop must be in (0, 1)")
        if self.statistic not in {"median", "mean"}:
            raise ValueError("statistic must be 'median' or 'mean'")


@dataclass(frozen=True)
class TopologyConfig:
    """Persistent homology settings.

    ``maxdim`` is the maximum homology dimension computed by Ripser.  ``min_persistence``
    filters intervals before summary statistics; it does not change the diagram
    used for persistence entropy unless explicitly documented by the caller.
    """

    maxdim: int = 1
    min_persistence: float = 0.0
    normalize_entropy: bool = True

    def __post_init__(self) -> None:
        if self.maxdim < 0:
            raise ValueError("maxdim must be non-negative")
        _require_nonnegative("min_persistence", self.min_persistence)


@dataclass(frozen=True)
class RegimeConfig:
    """Which blocks of structure enter a regime-state vector."""

    include_geometry: bool = True
    include_dynamics: bool = True
    include_topology: bool = True
    topology_maxdim: int = 1

    def __post_init__(self) -> None:
        if not any(
            (self.include_geometry, self.include_dynamics, self.include_topology)
        ):
            raise ValueError("at least one regime block must be enabled")
        if self.topology_maxdim < 0:
            raise ValueError("topology_maxdim must be non-negative")


@dataclass(frozen=True)
class ExperimentConfig:
    """Chronological split and walk-forward defaults.

    Fractions refer to the number of observations.  They are not shuffled.
    """

    train_frac: float = 0.5
    val_frac: float = 0.25
    test_frac: float = 0.25
    n_folds: int = 4
    min_train_frac: float = 0.5
    gap: int = 0

    def __post_init__(self) -> None:
        total = self.train_frac + self.val_frac + self.test_frac
        if not abs(total - 1.0) < 1e-9:
            raise ValueError(f"split fractions must sum to 1, got {total}")
        for name, value in (
            ("train_frac", self.train_frac),
            ("val_frac", self.val_frac),
            ("test_frac", self.test_frac),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.n_folds < 2:
            raise ValueError("n_folds must be at least 2")
        if not 0.0 < self.min_train_frac < 1.0:
            raise ValueError("min_train_frac must be in (0, 1)")
        if self.gap < 0:
            raise ValueError("gap must be non-negative")