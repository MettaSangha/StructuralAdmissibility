import numpy as np
import pytest

from sa.information_theory import (
    conditional_mutual_information,
    gaussian_mutual_information,
    mutual_information,
    shannon_entropy,
    transfer_entropy,
)


def _causal_coupling(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.normal(size=n)
    x = np.empty(n)
    x[0] = 0.0
    for t in range(1, n):
        x[t] = 0.9 * y[t - 1] + 0.3 * rng.normal()
    return x, y


def test_shannon_entropy_known_values():
    assert shannon_entropy([0.5, 0.5]) == pytest.approx(1.0)
    assert shannon_entropy([0.5, 0.25, 0.25]) == pytest.approx(1.5)
    assert shannon_entropy([1.0, 0.0]) == pytest.approx(0.0)
    assert shannon_entropy(np.array([1, 2, 3]), is_counts=True) == pytest.approx(
        shannon_entropy(np.array([1, 2, 3]) / 6.0)
    )
    with pytest.raises(ValueError):
        shannon_entropy([0.2, 0.2])


def test_mutual_information_independent_is_small():
    rng = np.random.default_rng(0)
    x = rng.normal(size=20000)
    y = rng.normal(size=20000)
    assert mutual_information(x, y, bins=10) < 0.02


def test_mutual_information_identical_equals_entropy():
    rng = np.random.default_rng(1)
    z = rng.integers(0, 5, size=20000)
    assert mutual_information(z, z, bins=None) == pytest.approx(
        shannon_entropy(np.bincount(z) / len(z))
    )


def test_mutual_information_gaussian_matches_formula():
    rng = np.random.default_rng(2)
    n = 20000
    x = rng.normal(size=n)
    y = 0.5 * x + np.sqrt(0.75) * rng.normal(size=n)
    rho = 0.5
    assert mutual_information(x, y, bins=20) == pytest.approx(
        gaussian_mutual_information(rho), abs=0.02
    )


def test_conditional_mutual_information():
    rng = np.random.default_rng(3)
    n = 20000
    x = rng.normal(size=n)
    y = rng.normal(size=n)
    z = rng.normal(size=n)
    # X,Y dependent; Z independent: CMI should be close to I(X;Y).
    y2 = 0.8 * x + 0.6 * rng.normal(size=n)
    cmi = conditional_mutual_information(x, y2, z, bins=10)
    mi = mutual_information(x, y2, bins=10)
    assert cmi == pytest.approx(mi, abs=0.05)
    assert cmi > 0.05
    # Conditionally independent given Z should be near zero apart from bias.
    c = rng.normal(size=n)
    a = c + 0.2 * rng.normal(size=n)
    b = c + 0.2 * rng.normal(size=n)
    assert conditional_mutual_information(a, b, c, bins=10) < 0.05


def test_transfer_entropy_causal_direction():
    x, y = _causal_coupling()
    forward = transfer_entropy(x, y, bins=10)
    reverse = transfer_entropy(y, x, bins=10)
    assert forward > 0.5
    assert reverse < 0.10
    assert forward > reverse


def test_gaussian_mutual_information_formula():
    assert gaussian_mutual_information(0.5) == pytest.approx(
        -np.log(1.0 - 0.25) / (2.0 * np.log(2.0))
    )
    with pytest.raises(ValueError):
        gaussian_mutual_information(1.0)