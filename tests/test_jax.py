"""The fiducial path runs unchanged under jax.numpy, jit and grad."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from laplace_dust import grains as G  # noqa: E402
from laplace_dust import model as M  # noqa: E402
from laplace_dust import ssp as S  # noqa: E402
from laplace_dust.grid import paper_grid  # noqa: E402


def test_fiducial_path_under_jit_and_grad():
    jax.config.update("jax_enable_x64", True)
    grid, ssp, mw = paper_grid(), S.load_ssp(), G.load_wd01("MW")
    w = S.sfh_weights(ssp.age_yr, S.sfh_constant(ssp.age_yr, 1e9))

    def A_V(tau_d):  # A_V as a function of the diffuse column, everything else fiducial
        p = M.FIDUCIAL.replace(tau_d=tau_d)
        k = G.effective_opacity(mw, grid.wavelength_A, eta=p.eta, f_C=p.f_C, xp=jnp)
        A = M.galaxy_attenuation(k, jnp.asarray(ssp.age_yr), jnp.asarray(ssp.L_lambda), jnp.asarray(w), p, xp=jnp)
        return A[grid.index["V"]]

    gradient = jax.jit(jax.grad(A_V))(0.85)
    assert np.isfinite(float(gradient)) and float(gradient) > 0  # more dust, more attenuation
    k_np = G.effective_opacity(mw, grid.wavelength_A, eta=1.0, f_C=0.34)
    reference = M.summarize(k_np, grid, ssp, w, M.FIDUCIAL).A_V
    assert np.isclose(float(jax.jit(A_V)(0.85)), float(reference), atol=1e-8)
