"""The same functions with JAX inputs: the values of numpy, derivatives that match finite differences, and jit and vmap."""
import subprocess
import sys

import numpy as np
import pytest

import laplace_dust as ld

GRID, SSP, MW = ld.paper_grid(), ld.load_ssp(), ld.load_wd01("MW")
WEIGHTS = ld.sfh_weights(SSP.age_yr, ld.sfh_constant(SSP.age_yr, 1e10))
NAMES = ("m0", "beta_age", "theta_rel", "m_bc", "theta_bc_rel", "s_old", "f_C", "eta")
START = np.array([0.5, 0.13, 1.7, 2.7, 0.7, 0.5, 0.3, 0.5])  # s_old = 0.5 keeps R off its floor


@pytest.fixture
def jax():
    jax = pytest.importorskip("jax")
    before = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield jax
    jax.config.update("jax_enable_x64", before)


def summary(theta):
    """A_V, S and the nebular to stellar reddening as functions of all eight parameters."""
    p = ld.FIDUCIAL.replace(**dict(zip(NAMES, theta)))
    s = ld.summarize(ld.effective_opacity(MW, GRID.wavelength_A, eta=p.eta, f_C=p.f_C), GRID, SSP, WEIGHTS, p)
    return s.A_V, s.S, s.ebv_ratio


def test_package_does_not_import_jax():
    code = "import sys, laplace_dust as ld; ld.gamma(1.0, 1.0, 1.0); assert 'jax' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_numpy_in_numpy_out(jax):
    assert type(ld.gamma(np.array([1.0]), 1.0, 0.5)) is np.ndarray  # also when jax is imported


def test_values_and_derivatives_of_every_parameter(jax):
    jnp = jax.numpy
    f = jax.jit(lambda theta: jnp.array(summary(theta)))
    assert np.allclose(f(jnp.array(START)), summary(START), rtol=1e-12)
    J = np.array(jax.jacobian(f)(jnp.array(START)))
    for i in range(len(START)):
        step = np.eye(len(START))[i] * 1e-5
        numeric = (np.array(summary(START + step)) - np.array(summary(START - step))) / 2e-5
        assert np.allclose(J[:, i], numeric, rtol=1e-5, atol=1e-7), NAMES[i]


def test_every_family_matches_numpy_under_jit_and_grad(jax):
    k = np.array([0.0, 0.01, 1.0, 5.0])
    cases = [(ld.screen, (1.0,)), (ld.covering, (1.0, 0.2)), (ld.gamma, (1.0, 0.7)), (ld.gamma, (1.0, 0.0)), (ld.slab, (1.5,)),
             (ld.gamma_unobscured, (1.0, 0.7, 0.2)), (ld.poisson_clumps, (2.0, 0.5)), (ld.sphere, (1.5,)),
             (ld.tempered_stable, (1.0, 0.5, 0.6)), (ld.lognormal, (0.0, 0.8)), (ld.dlnT_dtau, (1.0, 0.7)), (ld.dlnT_dtheta, (1.0, 0.7))]
    for f, args in cases:
        traced = tuple(jax.numpy.array(a) for a in args)
        assert np.allclose(jax.jit(f)(k, *traced), f(k, *args), rtol=1e-12), f.__name__
        slopes = jax.grad(lambda *a: f(k, *a).sum(), argnums=tuple(range(len(args))))(*traced)
        assert np.all(np.isfinite(slopes)), f.__name__
    slope = jax.grad(lambda theta: ld.gamma(2.0, 1.0, theta))(0.0)  # at theta = 0, dT/dtheta = <tau> k^2 / 2 exp(-<tau> k)
    assert np.isclose(slope, 2.0 * np.exp(-2.0))


def test_vmap_and_star_formation_history(jax):
    jnp = jax.numpy

    def A_V(m0, tau):
        w = ld.sfh_weights(SSP.age_yr, ld.sfh_delayed(SSP.age_yr, 1e10, tau))
        k = ld.effective_opacity(MW, GRID.wavelength_A)
        return ld.galaxy_attenuation(k, SSP.age_yr, SSP.L_lambda, w, ld.FIDUCIAL.replace(m0=m0))[GRID.index["V"]]

    m0, tau = np.array([0.3, 0.6]), np.array([1e9, 5e9])
    assert np.allclose(jax.vmap(A_V)(jnp.array(m0), jnp.array(tau)), [A_V(*pair) for pair in zip(m0, tau)], rtol=1e-12)


def test_out_of_range_is_nan_when_traced(jax):
    k = jax.jit(lambda lam: ld.effective_opacity(MW, lam))(jax.numpy.array([500.0, 5500.0]))
    assert np.isnan(k[0]) and np.isclose(k[1], 1.0)
    assert np.isnan(jax.jit(lambda s: ld.FIDUCIAL.replace(s_old=s).R)(5.0))
    with pytest.raises(ValueError):
        ld.FIDUCIAL.replace(s_old=5.0).R


def test_default_32_bit_precision():
    jax = pytest.importorskip("jax")
    values = jax.jit(lambda theta: jax.numpy.array(summary(theta)))(jax.numpy.array(START, dtype="float32"))
    assert np.allclose(values, summary(START), rtol=1e-3)
