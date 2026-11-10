"""Write web/data.json: the tables the interactive explorer needs, and reference numbers for its JavaScript test.

The page ports the package's equations to JavaScript (web/model.js), so it needs the same inputs: the paper's
wavelength grid, the raw WD01 grain tables (6 significant digits; the page does the same log-log interpolation), the shipped SSP table, the
fiducial parameters and their prior supports.  The "reference" block holds numbers computed here by the Python package,
which web/test_model.mjs compares with model.js.

Run from the repository root:  python3 web/export_data.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))  # the web/ folder
ROOT = os.path.dirname(HERE)  # the repository root
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)  # use this checkout of the package, installed or not

from laplace_dust import (  # noqa: E402
    FIDUCIAL, PRIOR_SUPPORT, attenuation, effective_opacity, laplace_numeric, load_ssp, load_wd01, paper_grid,
    sfh_constant, sfh_delayed, sfh_weights, summarize, transmission_birthcloud, transmission_diffuse,
)
from laplace_dust.grains import COMPONENTS  # noqa: E402

OUT = os.path.join(HERE, "data.json")  # where the page reads its data
DIGITS = 5  # significant digits kept in the SSP table
GRAIN_DIGITS = 6  # one more for the grain tables: 1 - albedo amplifies their rounding near albedo 1 (by about 20x)
GRAIN_MODELS = {"MW": "MW", "SMC_bar": "SMC_bar"}  # name in the page -> name of the shipped table
ONE_GYR = 1.0e9  # duration of the reference constant star formation history [yr]


def rounded(values, digits=DIGITS):
    """A list of floats rounded to a number of significant digits (keeps the file small)."""
    return [float(f"{v:.{digits}g}") for v in np.ravel(values)]


def full(values):
    """A list of floats at full precision (for the reference numbers and the small grids)."""
    return [float(v) for v in np.ravel(values)]


def grain_tables():
    """The raw 300-point WD01 tables (6 significant digits): wavelength and, per population, ext/sca/gsca per H atom."""
    out = {}
    for name, table in GRAIN_MODELS.items():
        g = load_wd01(table)  # the package's own reader
        out[name] = {"wavelength_um": rounded(g["wavelength_um"], GRAIN_DIGITS)}
        for c in COMPONENTS:  # small carbonaceous grains, graphite, silicate
            out[name][c] = {q: rounded(g[c][q], GRAIN_DIGITS) for q in ("ext", "sca", "gsca")}
    return out


def reference_block(grid, ssp):
    """Numbers computed by the Python package, for web/test_model.mjs."""
    mw, smc = load_wd01("MW"), load_wd01("SMC_bar")
    k = effective_opacity(mw, grid.wavelength_A, eta=FIDUCIAL.eta, f_C=FIDUCIAL.f_C)  # fiducial grains
    w_const = sfh_weights(ssp.age_yr, sfh_constant(ssp.age_yr, ONE_GYR))  # constant SFH over the last 1 Gyr
    s = summarize(k, grid, ssp, w_const, FIDUCIAL)  # the fiducial galaxy
    w_delayed = sfh_weights(ssp.age_yr, sfh_delayed(ssp.age_yr, 5.0e9, 1.0e9))  # delayed tau = 1 Gyr at age 5 Gyr
    s_delayed = summarize(k, grid, ssp, w_delayed, FIDUCIAL)
    A_worked = attenuation(laplace_numeric(np.array([1.0, 3.0]), [0.1, 3.0], [0.5, 0.5]))  # Section 2 worked example
    return {
        "k_fiducial_MW": full(k),  # effective opacity, eta = 1, f_C = 0.34, on the 146-point grid
        "k_SMC_bar_eta0.5_fC1.2": full(effective_opacity(smc, grid.wavelength_A, eta=0.5, f_C=1.2)),  # a second case
        "T_d_fiducial": full(transmission_diffuse(k, FIDUCIAL)),  # diffuse layer
        "T_bc_fiducial": full(transmission_birthcloud(k, FIDUCIAL)),  # birth clouds
        "A_galaxy_fiducial_const1Gyr": full(s.A),  # galaxy A_lambda [mag]
        "A_galaxy_fiducial_delayed": full(s_delayed.A),  # the same grains and geometry, delayed SFH
        "A_V": float(s.A_V),
        "S": float(s.S),
        "ebv_ratio": float(s.ebv_ratio),
        "worked_example": {"A_V": float(A_worked[0]), "A_FUV": float(A_worked[1]),
                           "ratio": float(A_worked[1] / A_worked[0])},  # 0.80, 1.08, 1.34
    }


def main():
    grid, ssp = paper_grid(), load_ssp()
    data = {
        "wavelength_A": full(grid.wavelength_A),  # 140 attenuation-curve points, then six landmarks
        "n_curve": grid.n_curve,
        "index": dict(grid.index),  # landmark name -> position
        "grains": grain_tables(),
        "ssp": {"age_yr": full(ssp.age_yr), "L_lambda": [rounded(row) for row in ssp.L_lambda]},  # Lsun/A per Msun
        "fiducial": {f: float(getattr(FIDUCIAL, f)) for f in FIDUCIAL.__dataclass_fields__},
        "prior_support": {name: list(bounds) for name, bounds in PRIOR_SUPPORT.items()},
        "reference": reference_block(grid, ssp),
    }
    with open(OUT, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    print(f"wrote {OUT} ({os.path.getsize(OUT) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
