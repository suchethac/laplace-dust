"""Tests for laplace_dust.model: the fiducial model against the paper's own figure data."""
import json
from importlib.resources import files

import numpy as np
import pytest

from laplace_dust import grains as G
from laplace_dust import model as M
from laplace_dust import ssp as S
from laplace_dust.grid import paper_grid

GRID, MW, SSP = paper_grid(), G.load_wd01("MW"), S.load_ssp()
K = G.effective_opacity(MW, GRID.wavelength_A, eta=M.FIDUCIAL.eta, f_C=M.FIDUCIAL.f_C)


def test_fiducial_and_support():
    assert M.FIDUCIAL == M.DustParams(0.34, 1.0, 0.85, 0.10, 0.13, 2.05, 0.31, 1e7)
    assert M.validate(M.FIDUCIAL) == []
    bad = M.FIDUCIAL.replace(f_u=1.2, tau_d=-1)
    assert len(M.validate(bad)) == 2 and M.FIDUCIAL.f_u == 0.13  # replace never mutates the original
    assert set(M.PRIOR_SUPPORT) == {"f_C", "eta", "tau_d", "theta_d", "f_u", "tau_bc", "theta_bc", "t_bc"}


def test_step_in_age():
    T = M.transmission_by_age(K, SSP.age_yr, M.FIDUCIAL)
    young, old = SSP.age_yr < 1e7, SSP.age_yr >= 1e7
    both = M.transmission_diffuse(K, M.FIDUCIAL) * M.transmission_birthcloud(K, M.FIDUCIAL)
    assert np.allclose(T[young], both[None]) and np.allclose(T[old], M.transmission_diffuse(K, M.FIDUCIAL)[None])
    assert np.allclose(M.transmission_lines(K, M.FIDUCIAL), both)


def test_diffuse_layer_is_gamma_plus_unobscured():
    T_d = M.transmission_diffuse(np.array([1.0]), M.FIDUCIAL)
    expected = 0.13 + 0.87 * (1 + 0.10) ** (-0.85 / 0.10)  # eq:Td at k = 1
    assert np.isclose(T_d[0], expected)


def test_fiducial_curve_matches_paper_figure():
    """fig:params, the fiducial line of the f_C panel: constant SFH over the last 1 Gyr, fiducial grains."""
    d = json.loads((files("laplace_dust") / "data" / "figdata" / "04_params.json").read_text())
    panel = d["panels"][0]
    ref = np.array(panel["curves"][panel["i_fiducial"]])
    w = S.sfh_weights(SSP.age_yr, S.sfh_constant(SSP.age_yr, 1e9))
    s = M.summarize(K, GRID, SSP, w, M.FIDUCIAL)
    smooth = np.convolve(np.pad(s.curve, 3, mode="edge"), np.ones(7) / 7, mode="valid")  # the figure smooths over 7 bins
    assert np.max(np.abs(smooth - ref)) < 1e-3
    assert panel["S_range"][0] <= s.S <= panel["S_range"][1]
    assert panel["AV_range"][0] <= s.A_V <= panel["AV_range"][1]


def test_summary_fields_are_physical():
    w = S.sfh_weights(SSP.age_yr, S.sfh_constant(SSP.age_yr, 1e9))
    s = M.summarize(K, GRID, SSP, w, M.FIDUCIAL)
    assert s.A.shape == GRID.wavelength_A.shape and s.curve.shape == (GRID.n_curve,)
    assert 0 < s.A_V < 2 and s.S > 1 and s.ebv_ratio > 1  # the lines also see the birth clouds, so they are redder
    assert np.all((0 <= s.young_fraction) & (s.young_fraction <= 1))


def test_errors():
    with pytest.raises(ValueError):
        M.galaxy_attenuation(K, SSP.age_yr, SSP.L_lambda, np.zeros(SSP.age_yr.size), M.FIDUCIAL)
    with pytest.raises(ValueError):
        M.galaxy_attenuation(K[:10], SSP.age_yr, SSP.L_lambda, np.ones(SSP.age_yr.size), M.FIDUCIAL)
