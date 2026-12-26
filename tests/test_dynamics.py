import numpy as np
import pytest

from sa.dynamics import (
    benettin_lyapunov,
    embed_series,
    estimate_max_lyapunov,
    estimate_max_lyapunov_series,
)


@pytest.fixture(scope="module")
def logistic4():
    def logistic(r, x0=0.123456789, n=20000, burn=1000):
        x = x0
        out = []
        for _ in range(n):
            x = r * x * (1.0 - x)
            if _ >= burn:
                out.append(x)
        return np.array(out)

    return logistic(4.0)


@pytest.fixture(scope="module")
def lorenz():
    def lorenz(n=12000, dt=0.02, burn=1000):
        s = np.array([0.1, 0.1, 0.1])
        out = []

        def f(y):
            return np.array(
                [10.0 * (y[1] - y[0]), y[0] * (28.0 - y[2]) - y[1], y[0] * y[1] - 8.0 / 3.0 * y[2]]
            )

        for i in range(n + burn):
            k1 = f(s)
            k2 = f(s + dt * k1 / 2)
            k3 = f(s + dt * k2 / 2)
            k4 = f(s + dt * k3)
            s = s + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            if i >= burn:
                out.append(s[0])
        return np.array(out)

    return lorenz()


def test_embed_series_shape_and_validation():
    x = np.arange(100, dtype=float)
    X = embed_series(x, dimension=3, delay=2)
    assert X.shape == (96, 3)
    assert np.allclose(X[0], [0, 2, 4])
    with pytest.raises(ValueError):
        embed_series(np.arange(10, dtype=float), dimension=3)


def test_logistic_map_recovers_known_maximal_exponent(logistic4):
    estimate = estimate_max_lyapunov_series(
        logistic4, dimension=2, t_max=100
    )
    assert estimate.sufficient
    # The logistic map at r=4 has maximal Lyapunov exponent ln(2) ~= 0.6931.
    assert 0.60 <= estimate.exponent <= 0.75


def test_lorenz_recovers_order_of_magnitude(lorenz):
    estimate = estimate_max_lyapunov_series(
        lorenz, dimension=3, t_max=200
    )
    assert estimate.sufficient
    # Sampled at dt=0.02; the continuous-time exponent is ~0.9056, so the
    # per-sample exponent is ~0.0181.
    assert 0.008 <= estimate.exponent <= 0.030


def test_white_noise_has_no_sustained_divergence():
    rng = np.random.default_rng(0)
    noise = rng.normal(size=12000)
    estimate = estimate_max_lyapunov_series(noise, dimension=2, t_max=100)
    assert abs(estimate.exponent) < 0.05


def test_estimator_is_deterministic(logistic4):
    a = estimate_max_lyapunov_series(logistic4, dimension=2, t_max=100)
    b = estimate_max_lyapunov_series(logistic4, dimension=2, t_max=100)
    assert a.exponent == b.exponent
    np.testing.assert_array_equal(a.curve, b.curve)


def test_degenerate_series_returns_zero_with_diagnostic():
    estimate = estimate_max_lyapunov_series(np.ones(500), dimension=2)
    assert estimate.exponent == 0.0
    assert not estimate.sufficient


def test_short_and_nonfinite_inputs_raise():
    with pytest.raises(ValueError):
        estimate_max_lyapunov(np.ones((10, 2)))
    with pytest.raises(ValueError):
        estimate_max_lyapunov(np.array([[1.0, np.nan], [2.0, 3.0]]))


def test_benettin_qr_recovers_linear_map_exponents():
    d = np.diag([2.0, 0.5])
    exponents = benettin_lyapunov(
        lambda x: d @ x,
        lambda x: d,
        np.ones(2),
        n_steps=1000,
    )
    expected = np.sort(np.log(np.abs(np.diag(d))))
    np.testing.assert_allclose(np.sort(exponents), expected, atol=1e-10)