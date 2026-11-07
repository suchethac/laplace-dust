"""Recompute the data of Figure 4 (fig:params): the effect of each parameter of the fiducial model, one at a time.

Writes figures/output/data/04_params.json: galaxy attenuation curves for a constant SFH over the last 1 Gyr with each
parameter swept about its fiducial value, with the ranges of S = A_1500 / A_V and A_V of each sweep.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from common import save_data  # noqa: E402
from laplace_dust import FIDUCIAL, effective_opacity, load_ssp, load_wd01, paper_grid, sfh_constant, sfh_weights, summarize  # noqa: E402

FID = FIDUCIAL
PANELS = [  # parameter, title, sweep values (the fiducial value is among them)
    ("f_C", r"small carbonaceous grains $f_{\rm C}$", [0.0, FID.f_C, 0.6, 1.0, 1.5]),
    ("tau_d", r"diffuse column $\langle\tau_V\rangle_{\rm d}$", [0.2, 0.5, FID.tau_d, 1.5, 3.0]),
    ("theta_d", r"diffuse clumpiness $\theta_{\rm d}$", [0.01, FID.theta_d, 0.5, 2.0, 10.0]),
    ("f_u", r"unobscured fraction $f_{\rm u}$", [0.0, FID.f_u, 0.3, 0.5]),
    ("tau_bc", r"birth-cloud column $\langle\tau_V\rangle_{\rm bc}$", [0.0, 0.5, FID.tau_bc, 4.0]),
    ("theta_bc", r"birth-cloud clumpiness $\theta_{\rm bc}$", [0.01, FID.theta_bc, 1.0, 5.0]),
    ("t_bc", r"birth-cloud dispersal time $t_{\rm bc}$", [3e6, 1e7, 3e7]),
    ("eta", r"scattering index $\eta$", [0.0, 0.4, 1.0, 1.6, 2.0]),
    ("age", r"SFH: constant over the last", [3e7, 3e8, 1e9, 1e10]),
]
SFH_AGE_FIDUCIAL = 1e9  # the constant SFH of the figure lasts 1 Gyr


def smooth(y: np.ndarray, n: int = 7) -> np.ndarray:
    """A running mean over n wavelength bins, for display."""
    return np.convolve(np.pad(y, n // 2, mode="edge"), np.ones(n) / n, mode="valid")


def fmt(key: str, v: float) -> str:
    """Legend label of a sweep value."""
    if key in ("t_bc", "age"):
        return f"{v / 1e6:.0f} Myr" if v < 1e9 else f"{v / 1e9:.0f} Gyr"
    return f"{v:g}"


def main() -> str:
    """Sweep every parameter and write the curves."""
    grid, ssp, MW = paper_grid(), load_ssp(), load_wd01("MW")

    def galaxy_curve(p, sfh_age: float = SFH_AGE_FIDUCIAL):  # A_lambda/A_V, A_V and S for parameters p
        k = effective_opacity(MW, grid.wavelength_A, eta=p.eta, f_C=p.f_C)  # the grains of this sweep point
        w = sfh_weights(ssp.age_yr, sfh_constant(ssp.age_yr, sfh_age))  # the SFH weights
        s = summarize(k, grid, ssp, w, p)  # the galaxy attenuation curve and its summary numbers
        return s.curve, s.A_V, s.S

    panels = []
    for key, title, values in PANELS:
        fid_value = SFH_AGE_FIDUCIAL if key == "age" else getattr(FID, key)
        i_fid = int(np.argmin([abs(np.log10(max(v, 1e-9)) - np.log10(fid_value)) for v in values]))  # the fiducial entry
        curves, S, AV = [], [], []
        for v in values:
            if key == "age":  # the last panel sweeps the SFH instead of a dust parameter
                c, av, s15 = galaxy_curve(FID, v)
            else:
                c, av, s15 = galaxy_curve(FID.replace(**{key: v}))
            curves.append(smooth(c))
            S.append(s15)
            AV.append(av)
            print(key, fmt(key, v), f"S={s15:.2f} A_V={av:.2f}")
        panels.append(dict(key=key, title=title, labels=[fmt(key, v) for v in values], i_fiducial=i_fid,
                           curves=np.array(curves), S_range=[min(S), max(S)], AV_range=[min(AV), max(AV)]))
    k_fid = effective_opacity(MW, grid.curve, eta=FID.eta, f_C=FID.f_C)  # the effective extinction curve in gray
    return save_data("04_params", dict(lam_um=grid.curve / 1e4, extinction_curve=smooth(k_fid), panels=panels,
                                       note="curves are smoothed over 7 wavelength bins for display"))


if __name__ == "__main__":
    main()
