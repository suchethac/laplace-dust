"""Recompute the data of Figure 1 (fig:schematic): where the dust and the stars of different ages sit.

Writes figures/output/data/01_schematic.json: the V-band dust column map of the synthetic galaxy, and the mass maps of
its stars younger than 100 Myr and older than 1 Gyr.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import toy_galaxy as TG  # noqa: E402
from common import save_data  # noqa: E402


def star_map(G: dict, sel: np.ndarray, sigma: float) -> np.ndarray:
    """A smoothed mass map of the selected star particles on the dust map's pixels."""
    H, _, _ = np.histogram2d(G["y_p"][sel], G["x_p"][sel], bins=G["n"], range=[[-1, 1], [-1, 1]], weights=G["mass_p"][sel])
    return gaussian_filter(H, sigma)  # smoothed for display


def main() -> str:
    """Build the synthetic galaxy and write the three maps."""
    G = TG.build()  # the seeded synthetic galaxy
    return save_data("01_schematic", dict(
        tau_d=np.round(G["tau_d"], 4),  # (a) the V-band dust column through the disk
        tau_d_vmax=float(np.quantile(G["tau_d"], 0.995)),  # the color scale's top
        young=np.round(star_map(G, G["lt_p"] < 8.0, 1.2), 5),  # (b) stars younger than 100 Myr
        old=np.round(star_map(G, G["lt_p"] > 9.0, 2.0), 5),  # (c) stars older than 1 Gyr
        young_label="(b) Young stars (${<}100$ Myr)",
        old_label="(c) Old stars (${>}1$ Gyr)",
    ))


if __name__ == "__main__":
    main()
