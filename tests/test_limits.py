"""The limits where a layer is off (no column, no clumps, no diffuse dust) and the range of the grain table."""
import numpy as np
import pytest

from laplace_dust import FIDUCIAL, effective_opacity, gamma, load_ssp, load_wd01, paper_grid, sfh_constant, sfh_weights, summarize

MW = load_wd01("MW")


def test_gamma_limits_are_the_screen_and_no_column():
    k = np.array([0.1, 1.0, 3.0])
    assert np.allclose(gamma(k, 1.0, 0.0), np.exp(-k))  # theta = 0: uniform screen
    assert np.allclose(gamma(k, 0.0, 0.3), 1.0)  # no column: transparent
    assert np.allclose(gamma(k, 0.0, 0.0), 1.0)


@pytest.mark.parametrize("change", [dict(m_bc=0.0), dict(m0=0.0), dict(theta_bc_rel=0.0), dict(theta_rel=0.0)])
def test_galaxy_is_finite_with_one_layer_off(change):
    ssp, grid = load_ssp(), paper_grid()
    k = effective_opacity(MW, grid.wavelength_A, eta=0.5, f_C=0.037)
    weights = sfh_weights(ssp.age_yr, sfh_constant(ssp.age_yr, 1e9))
    A_V = summarize(k, grid, ssp, weights, FIDUCIAL.replace(**change)).A_V
    assert np.isfinite(A_V) and A_V >= 0


def test_grain_table_range_is_enforced():
    assert np.all(np.isfinite(effective_opacity(MW, np.array([1250.0, 10000.0]))))
    with pytest.raises(ValueError):
        effective_opacity(MW, np.array([500.0]))  # below the table's 0.1 um
