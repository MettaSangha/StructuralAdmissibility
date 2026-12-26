import numpy as np
import pytest
from scipy.integrate import quad

from sa.random_matrix_theory import (
    correlation_matrix,
    denoise_covariance,
    eigenvector_participation_ratio,
    marchenko_pastur_cdf,
    marchenko_pastur_pdf,
    mp_ks_test,
    noise_edge,
    sample_covariance,
    spectral_summary,
    spiked_covariance_data,
)


def test_marchenko_pastur_density_integrates_and_support():
    q = 0.4
    a, b = noise_edge(q)
    assert a > 0 and b > a
    integral, _ = quad(lambda x: marchenko_pastur_pdf(x, q), 0, max(b * 2, 10))
    assert integral == pytest.approx(1.0, abs=1e-8)
    assert marchenko_pastur_pdf(a * 0.5, q) == 0.0
    assert marchenko_pastur_pdf(b * 1.5, q) == 0.0


def test_marchenko_pastur_cdf_endpoints():
    q = 0.4
    assert marchenko_pastur_cdf(0.0, q) == 0.0
    assert marchenko_pastur_cdf(noise_edge(q)[1] * 2, q) == 1.0
    xs = np.linspace(0, noise_edge(q)[1] * 1.2, 50)
    cdf = np.array([marchenko_pastur_cdf(x, q) for x in xs])
    assert np.all(np.diff(cdf) >= -1e-12)


def test_mp_ks_test_accepts_pure_noise():
    rng = np.random.default_rng(0)
    n, p = 1500, 400
    X = rng.standard_normal((n, p))
    cov = sample_covariance(X, bias=True)
    eigvals = np.linalg.eigvalsh(cov)[::-1]
    result = mp_ks_test(eigvals, p / n)
    assert result.pvalue > 0.01


def test_spiked_covariance_detected_and_denoised():
    rng = np.random.default_rng(1)
    n, p = 1500, 400
    q = p / n
    X, u, spike = spiked_covariance_data(
        n, p, spike=4.0 * np.sqrt(q), noise_sigma=1.0, seed=2
    )
    cov = sample_covariance(X, bias=True)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = eigvals[::-1]
    eigvecs = eigvecs[:, ::-1]
    lower, upper = noise_edge(q)
    assert eigvals[0] > upper * 1.05
    assert abs(eigvecs[:, 0] @ u) > 0.80

    denoised, reconstructed = denoise_covariance(
        eigvals, eigvecs, q, method="clip"
    )
    assert denoised.min() >= lower - 1e-9
    assert denoised[0] == pytest.approx(eigvals[0])
    assert np.allclose(reconstructed, (reconstructed + reconstructed.T) / 2)


def test_correlation_matrix_and_participation_ratio():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(800, 8)) @ rng.normal(size=(8, 8))
    corr = correlation_matrix(X)
    assert np.allclose(corr, corr.T)
    assert np.allclose(np.diag(corr), 1.0)
    assert np.all(np.linalg.eigvalsh(corr) >= -1e-10)

    p = 500
    dense = rng.standard_normal(p)
    dense /= np.linalg.norm(dense)
    # A dense random unit vector has participation ratio near p/3, not p.
    assert eigenvector_participation_ratio(dense) == pytest.approx(
        p / 3.0, rel=0.30
    )
    sparse = np.zeros(p)
    sparse[7] = 1.0
    assert eigenvector_participation_ratio(sparse) == pytest.approx(1.0)


def test_spectral_summary_top_share():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(600, 50))
    cov = sample_covariance(X, bias=True)
    summary = spectral_summary(cov)
    assert summary.eigenvalues[0] >= summary.eigenvalues[-1]
    assert 0.0 <= summary.top_eigenvalue_share <= 1.0
    assert np.isfinite(summary.eigenvalue_participation_ratio)