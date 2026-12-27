"""Any column distribution per stellar age, against direct integrals and the closed forms."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import hyp1f1
from scipy.stats import gamma as gamma_distribution

import laplace_dust as ld

K = np.array([0.0, 1e-6, 0.01, 0.5, 1.0, 3.0, 8.0])


def test_beta_is_kummer():
    for a, b, tau_max in ((1, 1, 2.0), (0.5, 3, 5.0), (2, 0.4, 20.0)):
        assert np.allclose(ld.beta(K, tau_max, a, b), hyp1f1(a, a + b, -tau_max * K), rtol=1e-12)
    with pytest.raises(ValueError):
        ld.beta(K, 1000.0, 1, 1)


def test_mega_grains_against_the_integral_over_one_clump():
    through = np.array([quad(lambda tau: tau / (2 * 0.7**2) * np.exp(-k * tau), 0, 1.4)[0] for k in K])
    assert np.allclose(ld.mega_grains(K, 2.0, 0.7, 0.3), np.exp(-0.3 * K - 2.0 * (1 - through)), rtol=1e-9)


def test_clump_spectrum_limits_and_integral():
    assert np.allclose(ld.clump_spectrum(K, 1.5, 0.8, 0.0), ld.gamma(K, 1.5, 0.8), rtol=1e-14)
    alpha, theta = -0.5, 0.8
    norm = 1.5 / quad(lambda c: c**-alpha * np.exp(-c / theta), 0, 50)[0]
    removed = [norm * quad(lambda c: c ** (-1 - alpha) * np.exp(-c / theta) * (1 - np.exp(-k * c)), 0, 50)[0] for k in K]
    assert np.allclose(ld.clump_spectrum(K, 1.5, theta, alpha), np.exp(-np.array(removed)), rtol=1e-8)


def test_histogram_per_age_gives_the_galaxy_curve_of_the_closed_form():
    grid, ssp, grains, p = ld.paper_grid(), ld.load_ssp(), ld.load_wd01("MW"), ld.FIDUCIAL.replace(m_bc=0.0)
    k = ld.effective_opacity(grains, grid.wavelength_A, eta=p.eta, f_C=p.f_C)
    mass = ld.sfh_weights(ssp.age_yr, ld.sfh_constant(ssp.age_yr, 1e9))
    edges = np.concatenate([[0.0], np.geomspace(1e-6, 60, 3000)])
    m, theta = ld.mean_column(ssp.age_yr, p), ld.column_width(ssp.age_yr, p)
    P = np.array([np.diff(gamma_distribution.cdf(edges, mi / ti, scale=ti)) for mi, ti in zip(m, theta)])
    T = ld.histogram(k, edges, P)
    assert np.allclose(ld.galaxy_attenuation(k, ssp.age_yr, ssp.L_lambda, mass, T),
                       ld.galaxy_attenuation(k, ssp.age_yr, ssp.L_lambda, mass, p), atol=1e-4)
    assert abs(ld.summarize(k, grid, ssp, mass, T).S - ld.summarize(k, grid, ssp, mass, p).S) < 1e-4
    with pytest.raises(ValueError):
        ld.galaxy_attenuation(k, ssp.age_yr, ssp.L_lambda, mass, T.T)
    with pytest.raises(ValueError):
        ld.histogram(k, edges, np.vstack([P[0], 0 * P[0]]))


def test_absorption_opacity():
    grains, wave = ld.load_wd01("MW"), np.array([1500.0, 5500.0, 9000.0])
    ext, albedo, _ = ld.mix(grains, 0.1)
    omega_V = 1 - np.exp(np.interp(np.log(5500.0), np.log(1e4 * grains["wavelength_um"]), np.log1p(-albedo)))
    k_abs = ld.absorption_opacity(grains, wave, eta=0.5, f_C=0.1)
    assert np.isclose(k_abs[1], (1 - omega_V) ** 0.5, rtol=1e-12)
    assert np.allclose(ld.absorption_opacity(grains, wave, eta=1.0), ld.effective_opacity(grains, wave, eta=1.0))
    assert np.isclose(ld.dust_surface_density(2.0, 1e4, grains, eta=0.5, f_C=0.1), 2e-4 / k_abs[1])


def test_general_functions_have_gradients():
    jax = pytest.importorskip("jax")
    with jax.enable_x64(True) if hasattr(jax, "enable_x64") else jax.experimental.enable_x64():
        k = jax.numpy.asarray(K)
        for f, x in ((lambda t: ld.beta(k, t, 2.0, 3.0), 2.0), (lambda n: ld.mega_grains(k, n, 0.7, 0.3), 2.0),
                     (lambda t: ld.clump_spectrum(k, 1.5, t, 0.0), 0.8), (lambda a: ld.clump_spectrum(k, 1.5, 0.8, a), 0.0),
                     (lambda f_u: ld.histogram(k, np.linspace(0, 3, 9), np.ones(8), f_u), 0.2)):
            exact = jax.jacfwd(f)(x)
            assert np.allclose(exact, (f(x + 1e-5) - f(x - 1e-5)) / 2e-5, atol=1e-7)
