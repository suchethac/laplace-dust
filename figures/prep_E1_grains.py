"""Recompute the data of Figure E1 (E1_grains, fig:grains), its grain panels: the WD01 dust grain model.

The eta band of panel (c), 0.1 to 1.6 across galaxies, is not recomputed here: it ships in E1_grains.json.

Writes figures/output/data/E1_grains.json: extinction by grain population, albedo and asymmetry parameter, and the
effective extinction curves for different treatments of scattering, all from the shipped grain tables.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))  # the figures/ folder
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # so that the sibling modules are found from any working directory
from common import save_data  # noqa: E402
from laplace_dust.grains import V_BAND_A, effective_opacity, extinction_curve, load_wd01, mix  # noqa: E402
from laplace_dust.grid import paper_grid  # noqa: E402

F_C_FIDUCIAL = 0.34  # the fiducial abundance of small carbonaceous grains
PLOT_RANGE_A = (1000, 20000)  # wavelength range of panels (a) and (b) [Angstrom]


def diffusion_limit(grains, wavelength_A):
    """The diffusion-limit opacity kappa sqrt((1 - omega)(1 - omega g)) normalized at V, interpolated log-log."""
    ext, albedo, g = mix(grains)  # the published mixture
    log_k = np.log(ext * np.sqrt((1 - albedo) * (1 - albedo * g)))  # the limit on the table grid
    log_table = np.log(grains["wavelength_um"] * 1e4)  # the table grid in log(Angstrom)
    k = np.exp(np.interp(np.log(wavelength_A), log_table, log_k))  # at the requested wavelengths
    k_v = np.exp(np.interp(np.log(V_BAND_A), log_table, log_k))  # at V
    return k / k_v


def main():
    """Write the panels' data."""
    mw = load_wd01("MW")
    smc = load_wd01("SMC_bar")
    table_A = mw["wavelength_um"] * 1e4  # the table grid [Angstrom]
    i_v = int(np.argmin(np.abs(table_A - V_BAND_A)))  # the table point nearest V
    mw_ext, mw_albedo, mw_g = mix(mw)  # the published MW mixture
    smc_ext, smc_albedo, _ = mix(smc)  # and the SMC bar
    in_range = (table_A >= PLOT_RANGE_A[0]) & (table_A <= PLOT_RANGE_A[1])  # the range of panels (a) and (b)
    norm = mw_ext[i_v]  # the MW total at V
    curve_A = paper_grid().curve  # the 140-point grid of panel (c)
    return save_data("E1_grains", dict(
        inv_lam=1e4 / table_A[in_range],
        extinction=dict(  # (a) extinction by population, normalized to the MW total at V
            MW_total=mw_ext[in_range] / norm,
            silicate=mw["silicate"]["ext"][in_range] / norm,
            carbon=mw["graphite"]["ext"][in_range] / norm,
            pah_vsg=mw["small_carbonaceous"]["ext"][in_range] / norm,
            SMC_total=smc_ext[in_range] / smc_ext[i_v],
        ),
        albedo_MW=mw_albedo[in_range], albedo_SMC=smc_albedo[in_range], g_MW=mw_g[in_range],  # (b)
        inv_lam_eff=1e4 / curve_A,
        effective=dict(  # (c) effective extinction curves (eq:eta)
            MW_ext=extinction_curve(mw, curve_A),  # eta = 0
            MW_eff=diffusion_limit(mw, curve_A),  # the diffusion limit
            MW_abs=effective_opacity(mw, curve_A, eta=1.0),  # eta = 1
            MW35_abs=effective_opacity(mw, curve_A, eta=1.0, f_C=F_C_FIDUCIAL),  # eta = 1 with the fiducial grains
            SMC_ext=extinction_curve(smc, curve_A),  # the SMC bar
        ),
    ))


if __name__ == "__main__":
    main()
