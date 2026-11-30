"""Build the shipped reduced SSP table from the full FSPS MIST+C3K grid (run once by the authors).

Usage:  python3 build_reduced_table.py <fsps_mist_c3k_a_chabrier.h5> [<output_dir>]

The full grid (12 metallicities x 107 ages x 11149 wavelengths, 115 MB) is hosted at
https://halos.as.arizona.edu/suchethacooray/ssp-spectra/ .  The reduced table keeps the solar-metallicity slice on
the paper's 146-point wavelength grid, plus the ionizing photon rate of each age, in about 100 KB.
"""
from __future__ import annotations

import os
import sys

import numpy as np

from laplace_dust.ssp import SHIPPED_TABLE, SOLAR_METALLICITY, load_ssp_grid

SOURCE = "FSPS MIST+C3K Chabrier IMF grid fsps_mist_c3k_a_chabrier.h5 (Conroy et al. 2009, 2010; Choi et al. 2016)"


def main(grid_path: str, output_dir: str) -> None:
    """Read the solar slice of the grid and write the compressed archive next to this script by default."""
    smooth_grid = np.linspace(0.3, 8.0, 300)  # the 1/lambda grid [1/um] of the paper's synthetic galaxy (Figs 1-2)
    table = load_ssp_grid(grid_path, metallicity=SOLAR_METALLICITY, smooth_inv_lam_um=smooth_grid)  # paper grid + smoothed
    out = os.path.join(output_dir, SHIPPED_TABLE)
    np.savez_compressed(
        out,
        wavelength_A=table.wavelength_A,
        age_yr=table.age_yr,
        L_lambda=table.L_lambda,
        Q_ion=table.Q_ion,
        metallicity=table.metallicity,
        L_lambda_smooth=table.L_lambda_smooth,
        smooth_inv_lam_um=table.smooth_inv_lam_um,
        source=SOURCE,
    )
    print(f"wrote {out} ({os.path.getsize(out) // 1024} KB)")


if __name__ == "__main__":
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))
    main(sys.argv[1], out_dir)
