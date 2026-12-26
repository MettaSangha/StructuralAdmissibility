import numpy as np
import pytest

from sa.geometry import geometry_features, local_covariance_geometry


def _data(n=300, d=5, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, d))
    b = rng.normal(size=(d, d))
    return a @ b


def test_eigenvalues_sorted_and_descriptors_valid():
    X = _data()
    g = local_covariance_geometry(X)
    assert np.all(np.diff(g.eigenvalues) <= 1e-12)
    assert np.isclose(g.eigenvalues.sum(), np.cov(X, rowvar=False, bias=False).trace())
    assert 1.0 <= g.participation_ratio <= X.shape[1] + 1e-9
    assert 1.0 <= g.effective_rank <= X.shape[1]
    assert g.condition_number >= 1.0
    assert np.isfinite(g.vector()).all()


def test_rotation_invariance():
    X = _data(seed=3)
    rng = np.random.default_rng(4)
    q, _ = np.linalg.qr(rng.normal(size=(X.shape[1], X.shape[1])))
    f1 = geometry_features(X)
    f2 = geometry_features(X @ q)
    assert np.allclose(f1, f2, atol=1e-10)


def test_constant_input_is_finite_and_zero_variance():
    X = np.ones((100, 4))
    g = local_covariance_geometry(X)
    assert g.total_variance < 1e-20
    assert g.participation_ratio == 0.0
    assert g.effective_rank == 0.0
    assert np.isfinite(g.vector()).all()


def test_fewer_samples_than_features_is_allowed():
    X = np.random.default_rng(5).normal(size=(5, 10))
    g = local_covariance_geometry(X)
    assert g.effective_rank <= 4
    assert np.isfinite(g.vector()).all()


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        local_covariance_geometry(np.ones((1, 3)))
    with pytest.raises(ValueError):
        local_covariance_geometry(np.array([[1.0, np.nan], [2.0, 3.0]]))
    with pytest.raises(ValueError):
        local_covariance_geometry(np.ones(5))