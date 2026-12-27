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
    assert np.isclose(ld.dust_surface_density(2.0, 1e4, grains, eta=1.0, f_C=0.1), 2e-4 / (1 - omega_V))


def test_general_functions_have_gradients():
    jax = pytest.importorskip("jax")
    with jax.enable_x64(True) if hasattr(jax, "enable_x64") else jax.experimental.enable_x64():
        k = jax.numpy.asarray(K)
        for f, x in ((lambda t: ld.beta(k, t, 2.0, 3.0), 2.0), (lambda n: ld.mega_grains(k, n, 0.7, 0.3), 2.0),
                     (lambda t: ld.clump_spectrum(k, 1.5, t, 0.0), 0.8), (lambda a: ld.clump_spectrum(k, 1.5, 0.8, a), 0.0),
                     (lambda f_u: ld.histogram(k, np.linspace(0, 3, 9), np.ones(8), f_u), 0.2)):
            exact = jax.jacfwd(f)(x)
            assert np.allclose(exact, (f(x + 1e-5) - f(x - 1e-5)) / 2e-5, atol=1e-7)


def test_drawn_columns_match_the_transmission_of_every_geometry():
    from laplace_dust.plotting import GEOMETRIES

    k = np.array([0.3, 1.0, 3.0])
    for name, g in GEOMETRIES.items():
        tau = g.draw(np.random.default_rng(1), 400_000, **g.parameters)
        assert np.isclose(tau.mean(), 1.0, atol=0.01), name
        assert np.allclose(np.exp(-k[:, None] * tau).mean(axis=1), g.transmission(k, **g.parameters), atol=3e-3), name


def test_plots():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from laplace_dust.plotting import plot_geometry, plot_table1

    fig = plot_table1()
    assert len(fig.axes) == 24
    A_V = [float(ax.get_legend().get_texts()[1].get_text().split("=")[1]) for ax in fig.axes[1::2]]
    assert max(A_V) == A_V[0] == 1.09                         # at equal mean column the uniform screen has the largest A_V
    assert len(plot_geometry("gamma", theta=2.0)) == 2
    with pytest.raises(ValueError):
        plot_geometry("gamma", tau0=2.0)
    matplotlib.pyplot.close("all")


def test_columns_by_age_matches_the_sum_over_particles():
    rng = np.random.default_rng(3)
    grid, ssp = ld.paper_grid(), ld.load_ssp()
    index = rng.integers(20, 90, 20_000)                      # particles exactly at SSP ages; none at the youngest or oldest ones
    tau, mass = rng.gamma(0.8, 1.0, index.size), rng.random(index.size)
    edges, P, formed = ld.columns_by_age(ssp.age_yr[index], tau, mass, ssp.age_yr)
    assert P.shape == (ssp.age_yr.size, edges.size - 1) and np.allclose(P.sum(axis=1), 1)
    assert np.array_equal(P[0], P[20]) and np.array_equal(P[-1], P[89])
    k = ld.extinction_curve(ld.load_wd01("MW"), grid.wavelength_A)
    assert np.allclose(formed, np.bincount(index, weights=mass, minlength=ssp.age_yr.size))
    direct = ((mass * np.exp(-k[:, None] * tau)) * ssp.L_lambda[index].T).sum(axis=1)
    assert np.allclose(ld.galaxy_sed(k, ssp.age_yr, ssp.L_lambda, formed, ld.histogram(k, edges, P)), direct, rtol=1e-3)


def test_own_grain_table():
    wd01, wave = ld.load_wd01("MW"), ld.paper_grid().wavelength_A
    ext, albedo, g = ld.mix(wd01)
    own = ld.grain_table(1e4 * wd01["wavelength_um"][::-1], 7.0 * ext[::-1], albedo[::-1], g[::-1])
    assert np.allclose(ld.effective_opacity(own, wave, eta=0.5), ld.effective_opacity(wd01, wave, eta=0.5), rtol=1e-12)
    assert np.allclose(ld.absorption_opacity(own, wave, eta=0.5), ld.absorption_opacity(wd01, wave, eta=0.5), rtol=1e-12)
    no_albedo = ld.grain_table(1e4 * wd01["wavelength_um"], ext)
    assert np.allclose(ld.effective_opacity(no_albedo, wave, eta=0.5), ld.extinction_curve(wd01, wave), rtol=1e-12)
    for bad in ({"albedo": 1.0}, {"extinction": -ext}, {"wavelength_A": 1e2 * wd01["wavelength_um"]}):
        with pytest.raises(ValueError):
            ld.grain_table(**{"wavelength_A": 1e4 * wd01["wavelength_um"], "extinction": ext, **bad})
    with pytest.raises(ValueError):
        ld.effective_opacity(own, wave, f_C=0.1)


def test_particles_go_to_the_nearest_age_and_bad_input_raises():
    ages, good = [1e6, 1e8, 1e9], ([2e8, 5e8, 1e5, 1e12], [1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 2.0, 5.0])
    _, _, formed = ld.columns_by_age(*good, ages)             # 2e8 is nearer to 1e8 in log age, 5e8 to 1e9
    assert np.array_equal(formed, [2.0, 1.0, 6.0])
    for bad in ((*good, ages[::-1]), ([np.nan, 1, 1, 1], *good[1:], ages), (*good[:2], [-1.0, 1, 1, 1], ages), (good[0], [-1.0, 1, 1, 1], good[2], ages)):
        with pytest.raises(ValueError):
            ld.columns_by_age(*bad)


def test_histogram_shapes_and_bad_edges():
    edges, one = [0.0, 1.0, 2.0, 3.0], [0.2, 0.3, 0.5]
    k = np.arange(9.0).reshape(3, 3)
    assert np.allclose(ld.histogram(k, edges, one), [[ld.histogram(x, edges, one) for x in row] for row in k])
    assert ld.histogram(1.0, edges, one).shape == () and ld.histogram(k, edges, [one, one]).shape == (2, 3, 3)
    for bad in ((edges[::-1], one), ([-1.0, 1, 2, 3], one), (edges, [0.5, -0.1, 0.6])):
        with pytest.raises(ValueError):
            ld.histogram(k, *bad)


def test_limits_and_invalid_parameters():
    assert np.allclose(ld.clump_spectrum(K, 1.5, 0.0, 0.3), ld.screen(K, 1.5))
    for call in (lambda: ld.clump_spectrum(K, 1.0, 1.0, 1.5), lambda: ld.beta(K, 1.0, -0.5, 1.0)):
        with pytest.raises(ValueError):
            call()


def test_plots_refuse_an_unnormalized_curve():
    pytest.importorskip("matplotlib").use("Agg")
    from laplace_dust.plotting import plot_geometry

    wave = np.geomspace(1250, 10000, 50)
    k = ld.extinction_curve(ld.load_wd01("MW"), wave)
    for bad in (dict(wavelength_A=wave, extinction=3 * k), dict(wavelength_A=wave[:20], extinction=k[:20]), dict(tau0=0.0)):
        with pytest.raises(ValueError):
            plot_geometry("screen", **bad)


def test_jax_with_an_own_grain_table():
    jax = pytest.importorskip("jax")
    wave = np.geomspace(1000, 30000, 50)
    own = ld.grain_table(wave, 1e-40 * (wave / 5500) ** -1.2, 0.5)
    assert np.allclose(ld.effective_opacity(own, jax.numpy.asarray(wave[1:-1])), (wave[1:-1] / 5500) ** -1.2, rtol=1e-3)
    with pytest.raises(ValueError):
        jax.jit(lambda f_C: ld.effective_opacity(own, [2175.0], f_C=f_C))(0.037)
    assert np.isclose(jax.grad(lambda t: ld.beta(1.0, t, 2.0, 3.0))(0.0), -0.4)
    assert np.isfinite(jax.grad(lambda t: ld.clump_spectrum(1.0, 1.5, t, 0.3))(0.0))
