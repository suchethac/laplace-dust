"""Recompute the data of Figure D1 (D1_scatter, fig:scatter): scattering as an effective absorption.

Writes figures/output/data/D1_scatter.json: the Monte Carlo attenuation curves of mixed and screen slabs, the best
effective-absorption fit (scattering index eta*), the eta = 0 extinction treatment, and eta* against inclination.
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


def main():
    """Run the Monte Carlo (about 10 s), fit eta*, and write the figure data."""
    results = montecarlo_slab.simulate(seed=SEED)  # escape fractions per inclination bin and in total, per wavelength and geometry
    runs = montecarlo_slab.fit_eta_orientation_averaged(results)  # the four runs of the figure with their fits
    for run in runs:
        print(run["key"], f"eta* = {run['best_eta']:.2f}")
    return save_data("D1_scatter", dict(inv_lam=1e4 / np.array(results["lams"]), runs=runs))


if __name__ == "__main__":
    main()
