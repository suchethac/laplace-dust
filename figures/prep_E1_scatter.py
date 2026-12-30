"""Recompute the data of Figure E1 (E1_scatter): scattering as an effective absorption.

Writes figures/output/data/E1_scatter.json: the orientation-averaged Monte Carlo attenuation curves of the mixed and dust
layer slabs, the best effective-absorption fit (scattering index eta*) and the eta = 0 treatment, as drawn in Figure E1.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))  # the figures/ folder
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # so that the sibling modules are found from any working directory
import montecarlo_slab  # noqa: E402
from common import save_data  # noqa: E402

SEED = 42  # fixes the Monte Carlo realization
DRAWN_KEYS = ("key", "geometry", "tau_V", "best_eta", "mc_curve", "fit_curve", "eta0_curve")  # the fields Figure E1 uses


def main():
    """Run the Monte Carlo (about 10 s), fit eta*, and write the figure data."""
    results = montecarlo_slab.simulate(seed=SEED)  # escape fractions per inclination bin and in total, per wavelength and geometry
    runs = montecarlo_slab.fit_eta_orientation_averaged(results)  # the four runs of the figure with their fits
    for run in runs:
        print(run["key"], f"eta* = {run['best_eta']:.2f}")
    drawn = [{k: run[k] for k in DRAWN_KEYS} for run in runs]  # the per-inclination fits are not drawn
    return save_data("E1_scatter", dict(inv_lam=1e4 / np.array(results["lams"]), runs=drawn))


if __name__ == "__main__":
    main()
