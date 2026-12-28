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


def test_defaults_are_table_3_and_lie_in_the_recommended_ranges():
    from laplace_dust import JOINT_FIT, RECOMMENDED_RANGES

    table = dict(m0=0.42, beta_age=0.05, theta_rel=1.25, m_bc=5.3, theta_bc_rel=0.75, s_old=0.05, f_C=0.5, eta=0.6)
    limits = dict(m0=(0.01, 10), beta_age=(0, 0.3), theta_rel=(0.6, 5.5), m_bc=(0.4, 14), theta_bc_rel=(0.3, 1.9), s_old=(0, 1.8), f_C=(0, 1), eta=(0, 1.6))
    assert set(RECOMMENDED_RANGES) == set(table)
    for name, (kind, low, high) in RECOMMENDED_RANGES.items():
        low, high = (10**low, 10**high) if kind == "log" else (low, high)
        assert np.allclose((low, high), limits[name]) and getattr(FIDUCIAL, name) == table[name] and low <= table[name] <= high
    assert np.isclose(FIDUCIAL.replace(s_old=1.8, theta_rel=0.6).R, 5.4)  # the corner of the ranges with the largest R
    assert JOINT_FIT.m_bc == 2.7 and FIDUCIAL.s_old == JOINT_FIT.s_old == 0.05
