"""Recompute the data of Figure 4 (fig:params): the effect of each parameter of the fiducial model, one at a time.

Writes figures/output/data/04_params.json: galaxy attenuation curves for a constant SFH over the last 1 Gyr with each
parameter swept about its fiducial value, with the ranges of S = A_1500 / A_V and A_V of each sweep.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))  # the figures/ folder
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # so that the sibling modules are found from any working directory
from common import save_data  # noqa: E402
from laplace_dust import (  # noqa: E402
    FIDUCIAL, effective_opacity, load_ssp, load_wd01, paper_grid, sfh_constant, sfh_weights, summarize,
)

SFH_AGE_FIDUCIAL = 1e9  # the constant SFH of the figure lasts 1 Gyr
SHIPPED_KEY = {  # key names of the shipped 04_params.json, which the plot script reads
    "f_C": "fC", "tau_d": "tau_d", "theta_d": "th_d", "f_u": "fu", "tau_bc": "tau_bc", "theta_bc": "th_bc",
    "t_bc": "t_bc", "eta": "eta", "age": "age",
}
SMOOTH_BINS = 7  # the attenuation curves are smoothed over this many wavelength bins for display
PANELS = [  # parameter, title, sweep values (the fiducial value is among them)
    ("f_C", r"small carbonaceous grains $f_{\rm C}$", [0.0, FIDUCIAL.f_C, 0.6, 1.0, 1.5]),
    ("tau_d", r"diffuse column $\langle\tau_V\rangle_{\rm d}$", [0.2, 0.5, FIDUCIAL.tau_d, 1.5, 3.0]),
    ("theta_d", r"diffuse clumpiness $\theta_{\rm d}$", [0.01, FIDUCIAL.theta_d, 0.5, 2.0, 10.0]),
    ("f_u", r"unobscured fraction $f_{\rm u}$", [0.0, FIDUCIAL.f_u, 0.3, 0.5]),
    ("tau_bc", r"birth-cloud column $\langle\tau_V\rangle_{\rm bc}$", [0.0, 0.5, FIDUCIAL.tau_bc, 4.0]),
    ("theta_bc", r"birth-cloud clumpiness $\theta_{\rm bc}$", [0.01, FIDUCIAL.theta_bc, 1.0, 5.0]),
    ("t_bc", r"birth-cloud dispersal time $t_{\rm bc}$", [3e6, 1e7, 3e7]),
    ("eta", r"scattering index $\eta$", [0.0, 0.4, 1.0, 1.6, 2.0]),
    ("age", r"SFH: constant over the last", [3e7, 3e8, 1e9, 1e10]),
]


def smooth(y, n=SMOOTH_BINS):
    """A running mean over n wavelength bins, for display."""
    padded = np.pad(y, n // 2, mode="edge")  # repeat the end values so the attenuation curve keeps its length
    return np.convolve(padded, np.ones(n) / n, mode="valid")


def format_value(key, value):
    """Legend label of a sweep value."""
    if key in ("t_bc", "age"):
        return f"{value / 1e6:.0f} Myr" if value < 1e9 else f"{value / 1e9:.0f} Gyr"
    return f"{value:g}"


def main():
    """Sweep every parameter and write the attenuation curves."""
    grid = paper_grid()
    ssp = load_ssp()
    grains = load_wd01("MW")

    def galaxy_curve(params, sfh_age=SFH_AGE_FIDUCIAL):
        """A_lambda / A_V, A_V and S of the galaxy for these dust parameters and a constant SFH of this duration."""
        k = effective_opacity(grains, grid.wavelength_A, eta=params.eta, f_C=params.f_C)  # the grains of this sweep point
        weights = sfh_weights(ssp.age_yr, sfh_constant(ssp.age_yr, sfh_age))  # the mass formed in each age bin
        summary = summarize(k, grid, ssp, weights, params)  # the galaxy attenuation curve and its summary numbers
        return summary.curve, summary.A_V, summary.S

    panels = []
    for key, title, values in PANELS:
        fiducial_value = SFH_AGE_FIDUCIAL if key == "age" else getattr(FIDUCIAL, key)
        distance = [abs(np.log10(max(v, 1e-9)) - np.log10(fiducial_value)) for v in values]  # in dex
        i_fiducial = int(np.argmin(distance))  # the fiducial entry of the sweep
        curves, slopes, a_vs = [], [], []
        for value in values:
            if key == "age":  # the last panel sweeps the SFH instead of a dust parameter
                curve, a_v, slope = galaxy_curve(FIDUCIAL, value)
            else:
                curve, a_v, slope = galaxy_curve(FIDUCIAL.replace(**{key: value}))
            curves.append(smooth(curve))
            slopes.append(slope)
            a_vs.append(a_v)
            print(key, format_value(key, value), f"S={slope:.2f} A_V={a_v:.2f}")
        panels.append(dict(key=SHIPPED_KEY[key], title=title, labels=[format_value(key, v) for v in values], i_fiducial=i_fiducial,
                           curves=np.array(curves), S_range=[min(slopes), max(slopes)], AV_range=[min(a_vs), max(a_vs)]))
    fiducial_k = effective_opacity(grains, grid.curve, eta=FIDUCIAL.eta, f_C=FIDUCIAL.f_C)  # the extinction curve, in gray
    return save_data("04_params", dict(lam_um=grid.curve / 1e4, extinction_curve=smooth(fiducial_k), panels=panels,
                                       note="attenuation curves are smoothed over 7 wavelength bins for display"))


if __name__ == "__main__":
    main()
