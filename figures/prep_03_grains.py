"""Recompute the data of Figure 3 (fig:grains): the WD01 dust grain model.

Writes figures/output/data/03_grains.json: extinction by grain population, albedo and asymmetry parameter, and the
effective extinction curves for different treatments of scattering, all from the shipped grain tables.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from common import save_data  # noqa: E402
from laplace_dust.grains import V_BAND_A, effective_opacity, extinction_curve, load_wd01, mix  # noqa: E402
from laplace_dust.grid import paper_grid  # noqa: E402

F_C_FIDUCIAL = 0.34  # the fiducial abundance of small carbonaceous grains


def diffusion_limit(grains, wavelength_A: np.ndarray) -> np.ndarray:
    """The diffusion-limit opacity kappa sqrt((1 - omega)(1 - omega g)) normalized at V, interpolated log-log."""
    ext, albedo, g = mix(grains)
    log_k = np.log(ext * np.sqrt((1 - albedo) * (1 - albedo * g)))  # the limit on the table grid
    log_table = np.log(grains["wavelength_um"] * 1e4)
    k = np.exp(np.interp(np.log(wavelength_A), log_table, log_k))
    return k / np.exp(np.interp(np.log(V_BAND_A), log_table, log_k))


def main() -> str:
    """Write the panels' data."""
    MW, SMC = load_wd01("MW"), load_wd01("SMC_bar")
    lam_A = MW["wavelength_um"] * 1e4  # the table grid
    i_v = int(np.argmin(np.abs(lam_A - V_BAND_A)))  # the table point nearest V
    mw_ext, mw_albedo, mw_g = mix(MW)  # the published MW mixture
    smc_ext, smc_albedo, _ = mix(SMC)  # and the SMC bar
    sel = (lam_A >= 1000) & (lam_A <= 20000)  # the range of panels (a) and (b)
    norm = mw_ext[i_v]  # the MW total at V
    curve = paper_grid().curve  # the 140-point grid of panel (c)
    return save_data("03_grains", dict(
        inv_lam=1e4 / lam_A[sel],
        extinction=dict(  # (a) extinction by population, normalized to the MW total at V
            MW_total=mw_ext[sel] / norm,
            silicate=MW["silicate"]["ext"][sel] / norm,
            carbon=MW["graphite"]["ext"][sel] / norm,
            pah_vsg=MW["small_carbonaceous"]["ext"][sel] / norm,
            SMC_total=smc_ext[sel] / smc_ext[i_v],
        ),
        albedo_MW=mw_albedo[sel], albedo_SMC=smc_albedo[sel], g_MW=mw_g[sel],  # (b)
        inv_lam_eff=1e4 / curve,
        effective=dict(  # (c) effective extinction curves (eq:eta)
            MW_ext=extinction_curve(MW, curve),  # eta = 0
            MW_eff=diffusion_limit(MW, curve),  # the diffusion limit
            MW_abs=effective_opacity(MW, curve, eta=1.0),  # eta = 1
            MW35_abs=effective_opacity(MW, curve, eta=1.0, f_C=F_C_FIDUCIAL),  # eta = 1 with the fiducial grains
            SMC_ext=extinction_curve(SMC, curve),  # the SMC bar
        ),
    ))


if __name__ == "__main__":
    main()
