"""Export the WD01 grain tables shipped with this package from the paper's grain code (run once by the authors).

Usage:  python3 build_wd01_tables.py <analysis_dir> [<output_dir>]

``analysis_dir`` is the paper's analysis folder holding ``wd01_model.py`` and its Mie cache ``mie_cache.npz``.
That module rebuilds the Weingartner & Draine (2001) carbonaceous-silicate model component by component (size
distributions of WD01 Table 1 for the MW with R_V = 3.1 and Table 3 for the SMC bar; Draine 2003 optical constants
for astronomical silicate and graphite as distributed with optool; Li & Draine 2001 PAH cross sections; Mie theory
with miepython).  This script only writes its per-component cross sections per H atom to CSV, so that the package
itself never needs Mie code or optical constants.
"""
from __future__ import annotations

import os
import sys

import numpy as np

PUBLIC_NAMES = {"MW": "MW31", "SMC_bar": "SMCbar"}  # file suffix -> name inside wd01_model.MODELS
COMPONENT_NAMES = {"pah_vsg": "small_carbonaceous", "carbon": "graphite", "silicate": "silicate"}  # old -> public
QUANTITIES = ("ext", "sca", "gsca")  # extinction, scattering and g-weighted scattering cross sections per H [cm^2]
HEADER = """# WD01 {name} grain model, cross sections per H atom in cm^2 on a 300-point wavelength grid (0.1-3 um).
# Computed by the authors of 'A Laplace-Transform Formulation of Galaxy Dust Attenuation' from the size
# distributions of Weingartner & Draine (2001), the Draine (2003) optical constants (optool distribution,
# Dominik et al. 2021), the Li & Draine (2001) PAH cross sections and Mie theory (miepython).
# Columns: wavelength_um, then <component>_ext, <component>_sca, <component>_gsca for the components
# small_carbonaceous (PAHs and very small carbonaceous grains, the 2175 A bump; scaled by f_C),
# graphite (the larger carbonaceous grains) and silicate.  gsca = g * sca, with g the asymmetry parameter.
"""


def main(analysis_dir: str, output_dir: str) -> None:
    """Write wd01_mw.csv and wd01_smc_bar.csv into ``output_dir``."""
    sys.path.insert(0, analysis_dir)  # so that ``import wd01_model`` finds the paper's module
    os.chdir(analysis_dir)  # wd01_model reads mie_cache.npz from the current directory
    import wd01_model as W  # noqa: E402  (the paper's grain code; needs miepython)

    for public, internal in PUBLIC_NAMES.items():  # one table per grain model
        comp = W.components(internal)  # dict: component -> dict of ext/abs/sca/gsca arrays on W.lam_um
        columns, names = [W.lam_um], ["wavelength_um"]  # the first column is the wavelength grid
        for old, new in COMPONENT_NAMES.items():  # keep the paper's component order, with public names
            for q in QUANTITIES:  # three cross sections per component
                columns.append(comp[old][q])  # the array on the 300-point grid
                names.append(f"{new}_{q}")  # e.g. silicate_ext
        path = os.path.join(output_dir, f"wd01_{public.lower()}.csv")  # wd01_mw.csv or wd01_smc_bar.csv
        with open(path, "w") as f:  # a few comment lines, a header row, then the numbers
            f.write(HEADER.format(name=public.replace("_", " ")))
            f.write(",".join(names) + "\n")
            np.savetxt(f, np.column_stack(columns), delimiter=",", fmt="%.8e")
        print(f"wrote {path}")


if __name__ == "__main__":
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))
    main(os.path.abspath(sys.argv[1]), os.path.abspath(out))
