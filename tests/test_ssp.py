"""Tests for laplace_dust.grid and laplace_dust.ssp: the paper's wavelength grid and the reduced SSP table."""
import numpy as np

from laplace_dust import ssp as S
from laplace_dust.grid import paper_grid


def test_paper_grid():
    g = paper_grid()
    assert g.wavelength_A.shape == (146,) and g.n_curve == 140
    assert g.wavelength_A[g.index["V"]] == 5500.0 and g.wavelength_A[g.index["1500"]] == 1500.0
    assert np.isclose(g.curve[0], 1250.0) and np.isclose(g.curve[-1], 10000.0)


def test_shipped_table_shape_and_physics():
    t = S.load_ssp()
    assert t.L_lambda.shape == (107, 146) and np.allclose(t.wavelength_A, paper_grid().wavelength_A)
    assert np.all(t.L_lambda > 0) and np.all(np.diff(t.age_yr) > 0)
    assert t.Q_ion[0] > 1e46 and t.Q_ion[-1] < t.Q_ion[0] * 1e-3  # the ionizing output dies with age


def test_sfh_helpers():
    t = S.load_ssp()
    w = S.sfh_weights(t.age_yr, S.sfh_constant(t.age_yr, 1e9))
    assert np.isclose(w.sum(), 1e9, rtol=0.1)  # a constant SFR of 1 Msun/yr for 1 Gyr forms about 1e9 Msun
    assert S.sfh_delayed(t.age_yr, 1e9, 5e8)[t.age_yr > 1e9].max() == 0.0


def test_halpha_follows_the_ionizing_photons():
    t = S.load_ssp()
    assert np.allclose(S.halpha_luminosity(t), 1.37e-12 * t.Q_ion / 3.828e33)
