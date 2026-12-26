"""Persistent homology and persistence summaries.

The original prototype named persistence entropy "topological entropy".  They
are different objects: persistence entropy is a functional of a persistence
diagram, while topological entropy is a dynamical/topological invariant.  This
module computes persistence diagrams with Ripser and summarizes them without
using that misnomer.

All functions operate on a point cloud in a metric space.  No spectral embedding
is performed here; the topology is computed on the supplied state/features so
that the result is not an artifact of an unsupervised embedding.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

try:
    from ripser import ripser
except ImportError as exc:  # pragma: no cover - dependency guard
    raise ImportError(
        "ripser is required for topological data analysis; install it with "
        "'pip install ripser'"
    ) from exc

try:
    from persim import wasserstein as persim_wasserstein
except ImportError:  # pragma: no cover - persim is optional for distances
    persim_wasserstein = None


class TopologyError(ValueError):
    """Raised when a point cloud cannot be analyzed."""


@dataclass(frozen=True)
class PersistenceSummary:
    dimension: int
    n_intervals: int
    n_persistent: int
    persistence_entropy: float
    persistence_entropy_normalized: float
    total_persistence: float
    max_lifetime: float
    lifetimes: np.ndarray

    def as_dict(self) -> dict[str, float | int]:
        return {
            "dimension": int(self.dimension),
            "n_intervals": int(self.n_intervals),
            "n_persistent": int(self.n_persistent),
            "persistence_entropy": float(self.persistence_entropy),
            "persistence_entropy_normalized": float(
                self.persistence_entropy_normalized
            ),
            "total_persistence": float(self.total_persistence),
            "max_lifetime": float(self.max_lifetime),
            "n_lifetimes": int(len(self.lifetimes)),
        }


def persistence_entropy(
    dgm: np.ndarray,
    *,
    eps: float = 1e-12,
    normalize: bool = False,
    min_persistence: float = 0.0,
) -> float:
    """Persistence entropy of a persistence diagram.

    For finite intervals with lifetimes ``l_i`` (death minus birth, excluding
    essential classes), this computes ``-sum p_i log(p_i)`` where
    ``p_i = l_i / sum(l_j)``.  If ``normalize`` is true, the result is divided
    by ``log(n_intervals)`` when that is positive, giving a value in roughly
    [0, 1].  This is persistence entropy, not topological entropy.
    """

    dgm = np.asarray(dgm, dtype=float)
    if dgm.ndim != 2 or dgm.shape[1] < 2:
        raise ValueError("a persistence diagram must have shape (n_intervals, 2)")
    finite = np.isfinite(dgm[:, 0]) & np.isfinite(dgm[:, 1])
    if not np.any(finite):
        return 0.0
    births = dgm[finite, 0]
    deaths = dgm[finite, 1]
    lifetimes = deaths - births
    lifetimes = lifetimes[lifetimes > max(eps, min_persistence)]
    if lifetimes.size == 0:
        return 0.0
    p = lifetimes / lifetimes.sum()
    entropy = float(-np.sum(p * np.log(p + eps)))
    if normalize:
        if lifetimes.size > 1:
            entropy = float(entropy / np.log(lifetimes.size))
        else:
            entropy = 0.0
    return float(entropy)


def summarize_diagrams(
    dgms: list[np.ndarray] | tuple[np.ndarray, ...],
    *,
    min_persistence: float = 0.0,
) -> list[PersistenceSummary]:
    """Summarize one persistence diagram per homology dimension."""

    summaries: list[PersistenceSummary] = []
    for dimension, dgm in enumerate(dgms):
        dgm = np.asarray(dgm, dtype=float)
        finite = np.isfinite(dgm[:, 0]) & np.isfinite(dgm[:, 1])
        lifetimes = dgm[finite, 1] - dgm[finite, 0]
        lifetimes = lifetimes[lifetimes > max(1e-15, min_persistence)]
        if lifetimes.size == 0:
            summaries.append(
                PersistenceSummary(
                    dimension=dimension,
                    n_intervals=0,
                    n_persistent=0,
                    persistence_entropy=0.0,
                    persistence_entropy_normalized=0.0,
                    total_persistence=0.0,
                    max_lifetime=0.0,
                    lifetimes=np.array([], dtype=float),
                )
            )
            continue
        entropy_raw = persistence_entropy(
            dgm,
            min_persistence=min_persistence,
            normalize=False,
        )
        entropy_norm = persistence_entropy(
            dgm,
            min_persistence=min_persistence,
            normalize=True,
        )
        summaries.append(
            PersistenceSummary(
                dimension=dimension,
                n_intervals=int(lifetimes.size),
                n_persistent=int(lifetimes.size),
                persistence_entropy=entropy_raw,
                persistence_entropy_normalized=entropy_norm,
                total_persistence=float(lifetimes.sum()),
                max_lifetime=float(lifetimes.max()),
                lifetimes=lifetimes,
            )
        )
    return summaries


def persistent_homology(
    X: np.ndarray,
    *,
    maxdim: int = 1,
    metric: str = "euclidean",
) -> list[np.ndarray]:
    """Compute persistence diagrams for a point cloud with Ripser.

    Parameters
    ----------
    X:
        ``(n_points, n_features)`` point cloud.  Rows are points.
    maxdim:
        Maximum homology dimension.  Ripser's default is 1; use 2 or higher
        only when the point cloud and memory budget justify it.
    metric:
        Metric passed to Ripser (default Euclidean).

    Returns
    -------
    list[np.ndarray]
        One ``(n_intervals, 2)`` diagram per dimension, including the
        infinite essential interval for H0 when present.
    """

    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2-D point cloud")
    n, d = X.shape
    if n < 2:
        raise TopologyError("at least two points are required")
    if d < 1:
        raise TopologyError("point clouds must have at least one feature")
    if not np.isfinite(X).all():
        raise TopologyError("point cloud contains non-finite values")
    if maxdim < 0:
        raise TopologyError("maxdim must be non-negative")

    try:
        # Ripser 0.7.x does not expose a workers argument; older versions may.
        result = ripser(X, maxdim=int(maxdim), metric=metric)
    except Exception as exc:
        raise TopologyError(f"persistent homology computation failed: {exc}") from exc
    dgms = result.get("dgms")
    if dgms is None:
        raise TopologyError("Ripser returned no persistence diagrams")
    return [np.asarray(dgm, dtype=float) for dgm in dgms]


def _diameter(X: np.ndarray) -> float:
    """Euclidean diameter; exact for small clouds, bounded fallback otherwise."""

    n = len(X)
    if n < 2:
        return 0.0
    if n <= 2000:
        from scipy.spatial.distance import pdist

        return float(np.max(pdist(X)))
    # Large clouds: bounding-box diagonal is a cheap upper bound, not the
    # exact diameter.  Feature values remain finite and interpretable.
    return float(np.linalg.norm(X.max(axis=0) - X.min(axis=0)))


def topology_features(
    X: np.ndarray,
    *,
    maxdim: int = 1,
    min_persistence: float = 0.0,
    normalize_entropy: bool = True,
) -> np.ndarray:
    """Fixed-length topological descriptors for a point cloud.

    For each dimension 0..maxdim, five descriptors are emitted: log(1+n
    intervals), (normalized) persistence entropy, log(1+total persistence /
    diameter), max lifetime / diameter, and the fraction of intervals above
    ``min_persistence``.  Normalizing persistence by the point-cloud diameter
    makes the descriptors comparable across scales, though not across different
    metrics or dimensions.

    H0 is included because cluster count/cohesion is often useful, but its
    interval count scales with the number of points.  Use the normalized
    descriptors and a fixed window size when comparing regimes.
    """

    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2-D point cloud")
    if X.shape[0] < 2:
        raise TopologyError("at least two points are required")
    if maxdim < 0:
        raise TopologyError("maxdim must be non-negative")

    dgms = persistent_homology(X, maxdim=maxdim)
    scale = _diameter(X)
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0

    features: list[float] = []
    for dimension, dgm in enumerate(dgms[: maxdim + 1]):
        finite = np.isfinite(dgm[:, 0]) & np.isfinite(dgm[:, 1])
        lifetimes = dgm[finite, 1] - dgm[finite, 0]
        lifetimes = lifetimes[lifetimes > max(1e-15, min_persistence)]
        n_intervals = int(lifetimes.size)
        entropy = persistence_entropy(
            dgm,
            min_persistence=min_persistence,
            normalize=normalize_entropy,
        )
        total = float(lifetimes.sum()) if n_intervals else 0.0
        max_life = float(lifetimes.max()) if n_intervals else 0.0
        mean_life = total / n_intervals if n_intervals else 0.0
        features.extend(
            [
                float(np.log1p(n_intervals)),
                float(entropy),
                float(np.log1p(total / scale)),
                float(max_life / scale),
                float(mean_life / scale),
            ]
        )
    # If Ripser returned fewer diagrams than maxdim+1 (rare, but possible for
    # degenerate clouds), pad with zeros to keep the feature length fixed.
    expected = (maxdim + 1) * 5
    if len(features) < expected:
        features.extend([0.0] * (expected - len(features)))
    return np.asarray(features[:expected], dtype=float)


def wasserstein_distance(dgm1: np.ndarray, dgm2: np.ndarray) -> float:
    """1-Wasserstein distance between persistence diagrams via persim.

    Note: persim's finite-point distance functions ignore points with infinite
    death times.  If either diagram contains essential classes, the returned
    value is a finite-persistence-only distance, not the full extended
    Wasserstein distance.  Use this helper only when essential classes are
    absent or deliberately ignored; implement an extended distance otherwise.
    """

    if persim_wasserstein is None:
        raise ImportError(
            "persim is required for wasserstein_distance; install it with "
            "'pip install persim'"
        )
    d1 = np.asarray(dgm1, dtype=float)
    d2 = np.asarray(dgm2, dtype=float)
    if d1.ndim != 2 or d2.ndim != 2:
        raise ValueError("persistence diagrams must be 2-D arrays")
    return float(persim_wasserstein(d1, d2))


def bottleneck_distance(dgm1: np.ndarray, dgm2: np.ndarray) -> float:
    """Bottleneck distance between persistence diagrams via persim.

    Note: persim's finite-point distance functions ignore points with infinite
    death times.  If either diagram contains essential classes, the returned
    value is a finite-persistence-only distance, not the full extended
    bottleneck distance.  Use this helper only when essential classes are
    absent or deliberately ignored; implement an extended distance otherwise.
    """

    try:
        from persim import bottleneck as persim_bottleneck
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "persim is required for bottleneck_distance; install it with "
            "'pip install persim'"
        ) from exc
    d1 = np.asarray(dgm1, dtype=float)
    d2 = np.asarray(dgm2, dtype=float)
    if d1.ndim != 2 or d2.ndim != 2:
        raise ValueError("persistence diagrams must be 2-D arrays")
    return float(persim_bottleneck(d1, d2))