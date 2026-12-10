"""Recompute the data of Figure 01 (01_galaxy_age, fig:schematic), its face-on maps: where the dust and the stars of different ages sit.

Writes figures/output/data/01_galaxy_age.json: the V-band dust column map of the synthetic galaxy, and the mass maps of
its stars younger than 100 Myr and older than 1 Gyr (the keys tau_d, young, old of the shipped 01_galaxy_age.json;
the edge-on panel is an image composed from these and ships as drawn).
"""
import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))  # the figures/ folder
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # so that the sibling modules are found from any working directory
import toy_galaxy  # noqa: E402
from common import save_data  # noqa: E402

YOUNG_LOG_AGE_MAX = 8.0  # "young" is younger than 100 Myr
OLD_LOG_AGE_MIN = 9.0  # "old" is older than 1 Gyr
YOUNG_BLUR = 1.2  # smoothing of the young map in pixels
OLD_BLUR = 2.0  # smoothing of the old map in pixels


def star_map(galaxy, selected, blur):
    """A smoothed mass map of the selected star particles on the dust map's pixels."""
    sky_range = [[-1, 1], [-1, 1]]  # the galaxy fills the square from -1 to 1 in both directions
    mass_map, _, _ = np.histogram2d(galaxy["y_p"][selected], galaxy["x_p"][selected], bins=galaxy["n"],
                                    range=sky_range, weights=galaxy["mass_p"][selected])  # mass in each pixel
    return gaussian_filter(mass_map, blur)  # smoothed for display


def main():
    """Build the synthetic galaxy and write the three maps."""
    galaxy = toy_galaxy.build()  # the seeded synthetic galaxy
    log_age = galaxy["lt_p"]  # log10 age in years of every star particle
    young = star_map(galaxy, log_age < YOUNG_LOG_AGE_MAX, YOUNG_BLUR)
    old = star_map(galaxy, log_age > OLD_LOG_AGE_MIN, OLD_BLUR)
    return save_data("01_galaxy_age", dict(
        tau_d=np.round(galaxy["tau_d"], 4),  # (a) the V-band dust column through the disk
        tau_d_vmax=float(np.quantile(galaxy["tau_d"], 0.995)),  # the top of the color scale
        young=np.round(young, 5),  # (b) stars younger than 100 Myr
        old=np.round(old, 5),  # (c) stars older than 1 Gyr
        young_label="(b) Young stars (${<}100$ Myr)",
        old_label="(c) Old stars (${>}1$ Gyr)",
    ))


if __name__ == "__main__":
    main()
