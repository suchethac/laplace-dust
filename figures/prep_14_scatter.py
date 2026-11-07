"""Recompute the data of Figure 14 (fig:scatter): scattering as an effective absorption.

Writes figures/output/data/14_scatter.json: the Monte Carlo attenuation curves of mixed and screen slabs, the best
effective-absorption fit (scattering index eta*), the eta = 0 extinction treatment, and eta* against inclination.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import montecarlo_slab as MC  # noqa: E402
from common import save_data  # noqa: E402


def main() -> str:
    """Run the Monte Carlo (seed 42, about 10 s), fit eta*, and write the figure data."""
    R = MC.simulate(seed=42)  # escape fractions per inclination bin and in total, per wavelength and geometry
    runs = MC.fit_eta_orientation_averaged(R)  # the four runs of the figure with their fits
    for run_ in runs:
        print(run_["key"], f"eta* = {run_['best_eta']:.2f}")
    return save_data("14_scatter", dict(inv_lam=1e4 / np.array(R["lams"]), runs=runs))


if __name__ == "__main__":
    main()
