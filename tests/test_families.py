"""Tests for laplace_dust.families: every closed form equals the numerical Laplace transform of its density."""
import numpy as np
import pytest
from scipy import integrate, stats

from laplace_dust import families as F

K = np.array([0.1, 0.5, 1.0, 3.0, 6.0])  # normalized opacities from the near-infrared to the far-UV


def numeric_transform(pdf, k, upper=200.0):
    """Laplace transform of a density by quadrature: int_0^inf pdf(tau) exp(-k tau) dtau."""
    return np.array([integrate.quad(lambda t: pdf(t) * np.exp(-kk * t), 0, upper, limit=500)[0] for kk in k])


def test_gamma_matches_quadrature():
    tau, th = 0.85, 0.10  # the fiducial diffuse layer: mean column and clumpiness
    pdf = stats.gamma(a=tau / th, scale=th).pdf
    assert np.allclose(F.gamma(K, tau, th), numeric_transform(pdf, K), atol=1e-6)


def test_gamma_theta_to_zero_is_screen():
    assert np.allclose(F.gamma(K, 0.85, 1e-12), F.screen(K, 0.85), rtol=1e-6)
    assert np.all(np.isfinite(F.gamma(K, 0.85, 1e-300)))


def test_gamma_unobscured_adds_a_spike_at_zero():
    assert np.allclose(F.gamma_unobscured(K, 0.85, 0.1, 0.13), 0.13 + 0.87 * F.gamma(K, 0.85, 0.1))


def test_lognormal_matches_quadrature():
    mu, sig = 0.0, 0.7
    pdf = stats.lognorm(s=sig, scale=np.exp(mu)).pdf
    assert np.allclose(F.lognormal(K, mu, sig), numeric_transform(pdf, K), atol=1e-5)


def test_slab_and_sphere_match_quadrature_and_limit():
    tau0 = 1.3
    slab_pdf = lambda t: (1 / tau0) * (t <= tau0)  # noqa: E731
    sphere_pdf = lambda t: 3 / (4 * tau0) * (1 - (t / (2 * tau0)) ** 2) * (t <= 2 * tau0)  # noqa: E731
    assert np.allclose(F.slab(K, tau0), numeric_transform(slab_pdf, K), atol=1e-6)
    assert np.allclose(F.sphere(K, tau0), numeric_transform(sphere_pdf, K), atol=1e-6)
    assert np.isclose(F.slab(np.array([0.0]), tau0)[0], 1.0)
    assert np.isclose(F.sphere(np.array([0.0]), tau0)[0], 1.0)


def test_poisson_covering_stable_forms():
    assert np.allclose(F.poisson_clumps(K, 2.0, 0.7), np.exp(-2.0 * (1 - np.exp(-0.7 * K))))
    assert np.allclose(F.covering(K, 1.0, 0.2), 0.2 + 0.8 * np.exp(-K))
    assert np.allclose(F.tempered_stable(K, 1.0, 0.0, 0.5), F.stable(K, 1.0, 0.5))


def test_worked_example_of_section_2():
    """Half the light behind tau_V = 0.1 and half behind 3: T = 0.48, A_V = 0.80, A_FUV = 1.08, ratio 1.34 (not 3)."""
    T = F.laplace_numeric(np.array([1.0, 3.0]), np.array([0.1, 3.0]), np.array([0.5, 0.5]))
    A = F.attenuation(T)
    assert np.isclose(T[0], 0.48, atol=0.005) and np.isclose(A[0], 0.80, atol=0.01)
    assert np.isclose(A[1], 1.08, atol=0.01) and np.isclose(A[1] / A[0], 1.34, atol=0.01)


def test_laplace_numeric_broadcasts_over_k_shape():
    k = np.linspace(0.1, 5.0, 7).reshape(7, 1)
    assert F.laplace_numeric(k, np.array([0.1, 3.0]), np.array([0.5, 0.5])).shape == (7, 1)


def test_layers_and_mixture():
    T1, T2 = F.screen(K, 0.5), F.gamma(K, 1.0, 0.3)
    assert np.allclose(F.layers(T1, T2), T1 * T2)
    assert np.allclose(F.mixture([0.3, 0.7], T1, T2), 0.3 * T1 + 0.7 * T2)
    with pytest.raises(ValueError):
        F.mixture([0.3, 0.3], T1, T2)
