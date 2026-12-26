import numpy as np
import pytest

import sa
from sa.topology import (
    TopologyError,
    bottleneck_distance,
    persistence_entropy,
    persistent_homology,
    topology_features,
    wasserstein_distance,
)


def _circle(n=240, radius=1.0):
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([radius * np.cos(theta), radius * np.sin(theta)])


def _two_clusters(n_per_cluster=120, seed=0):
    rng = np.random.default_rng(seed)
    return np.vstack(
        [
            rng.normal([-2.0, 0.0], 0.15, (n_per_cluster, 2)),
            rng.normal([2.0, 0.0], 0.15, (n_per_cluster, 2)),
        ]
    )


def test_circle_has_dominant_h1_interval():
    dgms = persistent_homology(_circle(), maxdim=1)
    assert len(dgms) == 2
    h1 = dgms[1]
    finite = h1[np.isfinite(h1[:, 1])]
    assert len(finite) >= 1
    lifetimes = finite[:, 1] - finite[:, 0]
    assert lifetimes.max() > 1.0
    features = topology_features(_circle(), maxdim=1)
    assert len(features) == 10
    assert np.isfinite(features).all()


def test_two_clusters_have_large_h0_merge():
    dgms = persistent_homology(_two_clusters(), maxdim=1)
    h0 = dgms[0]
    finite = h0[np.isfinite(h0[:, 1])]
    assert (finite[:, 1] - finite[:, 0]).max() > 3.0
    # H1 should be much weaker than the H0 cluster merge for well-separated
    # Gaussian clusters.
    assert (dgms[1][:, 1] - dgms[1][:, 0]).max() < 1.0


def test_constant_cloud_has_no_spurious_h1():
    X = np.ones((120, 2))
    dgms = persistent_homology(X, maxdim=1)
    h1 = dgms[1]
    finite = h1[np.isfinite(h1[:, 1])]
    assert len(finite) == 0 or np.max(finite[:, 1] - finite[:, 0]) < 1e-8
    assert np.allclose(topology_features(X, maxdim=1), 0.0)


def test_persistence_entropy_known_values():
    two_equal = np.array([[0.0, 1.0], [2.0, 3.0], [np.inf, np.inf]])
    assert persistence_entropy(two_equal) == pytest.approx(np.log(2))
    assert persistence_entropy(two_equal, normalize=True) == pytest.approx(1.0)
    single = np.array([[0.0, 1.0], [np.inf, np.inf]])
    assert persistence_entropy(single) == pytest.approx(0.0, abs=1e-9)


def test_topology_features_rotation_translation_invariance():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(180, 3)) @ rng.normal(size=(3, 3))
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    f1 = topology_features(X, maxdim=1)
    f2 = topology_features(X @ q + np.array([10.0, -5.0, 2.0]), maxdim=1)
    assert np.allclose(f1, f2, atol=1e-10)


def test_diagram_distances():
    d1 = np.array([[0.0, 1.0], [1.0, 2.0], [np.inf, np.inf]])
    d2 = np.array([[0.0, 1.2], [1.1, 2.1], [np.inf, np.inf]])
    assert wasserstein_distance(d1, d1) == 0.0
    assert bottleneck_distance(d1, d1) == 0.0
    assert wasserstein_distance(d1, d2) > 0.0
    assert bottleneck_distance(d1, d2) > 0.0


def test_invalid_point_clouds_raise():
    with pytest.raises(TopologyError):
        persistent_homology(np.zeros((1, 2)), maxdim=1)
    with pytest.raises(TopologyError):
        persistent_homology(np.array([[0.0, np.nan], [1.0, 2.0]]), maxdim=1)
    with pytest.raises(TopologyError):
        topology_features(np.zeros((0, 2)), maxdim=1)