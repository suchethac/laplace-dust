"""Tests for laplace_dust.grains: the shipped WD01 tables and the effective opacity with the scattering index eta."""
import numpy as np
import pytest

from laplace_dust import grains as G

MW = G.load_wd01("MW")


def test_components_and_grid():
    assert set(MW.components) == {"small_carbonaceous", "graphite", "silicate"}
    assert MW.wavelength_um.shape == (300,) and np.isclose(MW.wavelength_um[0], 0.1)


def test_landmarks_at_fC_1():
    """Numbers quoted in the paper (Section on grain properties) for WD01 MW grains, f_C = 1."""
    lam = np.array([1500.0, 2175.0, 5500.0])
    k_ext = G.extinction_curve(MW, lam)  # eta = 0: the extinction curve itself
    assert np.isclose(k_ext[0], 2.8, atol=0.15) and np.isclose(k_ext[1], 3.1, atol=0.15)
    assert k_ext[2] == 1.0  # normalized at V by construction
    k_abs = G.effective_opacity(MW, lam, eta=1.0)  # eta = 1: the absorption opacity
    assert np.isclose(k_abs[0], 5.5, atol=0.3)
    i_v = np.argmin(abs(MW.wavelength_um - 0.55))
    assert np.isclose(G.mix(MW).albedo[i_v], 0.69, atol=0.02)


def test_fC_scales_only_small_grains():
    lam = np.array([2175.0, 5500.0])
    assert G.extinction_curve(MW, lam, f_C=0.0)[0] < G.extinction_curve(MW, lam, f_C=1.5)[0]
    without = G.mix(MW, {"small_carbonaceous": 0.0}).ext
    assert np.allclose(without, MW.components["graphite"].ext + MW.components["silicate"].ext)


def test_smc_bar_has_no_bump():
    smc = G.load_wd01("SMC_bar")
    k = G.extinction_curve(smc, np.array([2000.0, 2175.0, 2400.0]))
    assert k[1] < max(k[0], k[2]) * 1.02  # no local maximum at 2175 A


def test_wavelength_range_is_checked():
    with pytest.raises(ValueError, match="1000"):
        G.effective_opacity(MW, np.array([900.0]))


def test_effective_opacity_accepts_jax_arrays():
    jnp = pytest.importorskip("jax.numpy")
    k = G.effective_opacity(MW, np.array([1500.0, 5500.0]), eta=1.0, f_C=0.34, xp=jnp)
    assert float(k[1]) == 1.0 and float(k[0]) > 4.0


def test_against_draine_table():
    """The rebuilt MW extinction curve matches Draine's published table (the paper quotes an rms of 0.051)."""
    dust_extinction = pytest.importorskip("dust_extinction")
    import os

    path = os.path.join(os.path.dirname(dust_extinction.__file__), "data", "kext_albedo_WD_MW_3.1_60_D03.dat")
    rows = []
    for line in open(path):
        parts = line.split()
        if len(parts) >= 5:
            try:  # keep only the numeric rows (lambda, albedo, g, C_ext/H, K_abs)
                rows.append([float(v) for v in parts[:5]])
            except ValueError:
                pass
    table = np.array(sorted(rows))
    lam_A = table[:, 0] * 1e4
    sel = (lam_A >= 1250) & (lam_A <= 10000)
    ours = G.extinction_curve(MW, lam_A[sel])
    ref = table[sel, 3] / np.interp(5500.0, lam_A, table[:, 3])
    assert np.sqrt(np.mean((ours - ref) ** 2)) < 0.06
