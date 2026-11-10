"""Write web/data.json, the tables the interactive explorer needs, and web/tests/reference.json, numbers for its test.

The page ports the package's equations to JavaScript (web/core.js), so it needs the same inputs:
- the 300-point 1/lambda grid of the smoothed SSP spectra (0.3 to 8 per micron) and those spectra (R ~ 50, 107 ages),
- the raw WD01 grain tables (the page does the same log-log interpolation),
- the fiducial parameters and their prior supports.
It also writes web/galaxy.json, the synthetic galaxy of the paper's Figures 1 and 2 (see export_galaxy.py), which the
page loads when its tab opens.  web/tests/reference.json holds numbers computed here by the Python package, which
web/test_model.mjs compares with core.js and galaxy_core.js; the page never fetches it.

Run from the repository root:  python3 web/export_data.py   (needs scipy for the maps of Figure 1)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))  # the web/ folder
ROOT = os.path.dirname(HERE)  # the repository root
for path in (ROOT, os.path.join(ROOT, "figures"), HERE):
    if path not in sys.path:
        sys.path.insert(0, path)  # this checkout of the package, figures/toy_galaxy.py and export_galaxy.py

import export_galaxy  # noqa: E402
from laplace_dust import (  # noqa: E402
    FIDUCIAL, PRIOR_SUPPORT, attenuation, effective_opacity, galaxy_attenuation, gamma, laplace_numeric, load_ssp, load_wd01,
    layers, lognormal, poisson_clumps, screen, slab, sphere, stable, tempered_stable,
    sfh_constant, sfh_delayed, sfh_weights, transmission_birthcloud, transmission_diffuse, transmission_lines,
)
from laplace_dust.grains import COMPONENTS  # noqa: E402

OUT = os.path.join(HERE, "data.json")  # where the page reads its data
OUT_GALAXY = os.path.join(HERE, "galaxy.json")  # the synthetic galaxy, loaded when its tab opens
OUT_REFERENCE = os.path.join(HERE, "tests", "reference.json")  # numbers for test_model.mjs only (never fetched by the page)
DIGITS = 5  # significant digits kept in the spectra and the wavelength grid
GRAIN_DIGITS = 6  # one more for the grain tables: 1 - albedo amplifies their rounding near albedo 1 (by about 20x)
GRAIN_MODELS = {"MW": "MW", "SMC_bar": "SMC_bar"}  # name in the page -> name of the shipped table
LANDMARKS_A = {"V": 5500.0, "B": 4400.0, "Hbeta": 4861.0, "Halpha": 6563.0, "1500": 1500.0, "2175": 2175.0}
ONE_GYR = 1.0e9  # duration of the reference constant star formation history [yr]


def rounded(values, digits=DIGITS):
    """A list of floats rounded to a number of significant digits (keeps the file small)."""
    return [float(f"{v:.{digits}g}") for v in np.ravel(values)]


def table(values, digits=DIGITS):
    """A 2-d array as a list of rounded rows."""
    return [rounded(row, digits) for row in np.asarray(values)]


def full(values):
    """A list of floats at full precision (for the reference numbers and the small grids)."""
    return [float(v) for v in np.ravel(values)]


def grain_tables():
    """The raw 300-point WD01 tables (6 significant digits): wavelength and, per population, ext/sca/gsca per H atom."""
    out = {}
    for name, label in GRAIN_MODELS.items():
        g = load_wd01(label)  # the package's own reader
        out[name] = {"wavelength_um": rounded(g["wavelength_um"], GRAIN_DIGITS)}
        for c in COMPONENTS:  # small carbonaceous grains, graphite, silicate
            out[name][c] = {q: rounded(g[c][q], GRAIN_DIGITS) for q in ("ext", "sca", "gsca")}
    return out


def fiducial_readouts(inv, A, k_land, p, ssp, weights):
    """The readout of the fiducial tab: values of A read at the exact landmark wavelengths by interpolation in 1/lambda."""
    at = lambda lam_A, y=A: float(np.interp(1e4 / lam_A, inv, y))  # noqa: E731
    lines = attenuation(transmission_lines(np.array([k_land[n] for n in ("Hbeta", "Halpha")]), p))  # the gas sees both layers
    tau_gas = (lines[0] - lines[1]) / (k_land["Hbeta"] - k_land["Halpha"])  # V-band optical depth of the gas
    ebv_neb = tau_gas * (k_land["B"] - k_land["V"])  # its color excess
    ebv_star = at(4400) - at(5500)  # the stellar color excess
    w = np.asarray(weights)[:, None]
    young = ssp.age_yr < p.t_bc
    frac = (w[young] * ssp.L_lambda_smooth[young]).sum(0) / (w * ssp.L_lambda_smooth).sum(0)  # light from young stars
    excess = at(2175) - (at(2500) + (at(1900) - at(2500)) * (1e4 / 2175 - 1e4 / 2500) / (1e4 / 1900 - 1e4 / 2500))
    return {"A_V": at(5500), "S": at(1500) / at(5500), "ebv_ratio": ebv_neb / ebv_star, "bump": excess,
            "young_1500": at(1500, frac), "young_V": at(5500, frac)}


def families_block(ssp, inv, k, w_const):
    """The column families of families.py on a k grid (alone and with f_u = 0.13), and two composite galaxies computed
    independently here: the Charlot & Fall preset and a smooth escape f_esc(t) = 1 - exp(-t / 5 Myr)."""
    kg = np.linspace(0, 10, 41)
    f_u = 0.13
    fams = {
        "screen": screen(kg, 0.85), "gamma": gamma(kg, 0.85, 0.1), "poisson": poisson_clumps(kg, 3.0, 0.5),
        "slab": slab(kg, 2.0), "sphere": sphere(kg, 1.5), "lognormal": lognormal(kg, np.log(1.0) - 0.5, 1.0),
        "two": laplace_numeric(kg, [0.1, 3.0], [0.5, 0.5]), "stable": stable(kg, 0.8, 0.7),
        "tempered": tempered_stable(kg, 1.0, 1.0, 0.5), "product": layers(screen(kg, 0.5), poisson_clumps(kg, 3.0, 0.5)),
    }
    out = {"k": full(kg), "f_u": f_u}
    for name, T in fams.items():
        out[name] = full(T)
        out[f"{name}_fu"] = full(f_u + (1 - f_u) * T)
    L = ssp.L_lambda_smooth
    W = np.asarray(w_const)[:, None] * L  # light of each age bin

    def galaxy(T_age):
        return full(-2.5 * np.log10((W * T_age).sum(0) / W.sum(0)))

    td, tbc = screen(k, 0.3), screen(k, 0.7)  # the Charlot & Fall preset: two screens, a step at 10 Myr
    young = (ssp.age_yr < 1e7)[:, None]
    out["A_charlot_fall_const1Gyr"] = galaxy(np.where(young, td * tbc, td))
    td, tbc = transmission_diffuse(k, FIDUCIAL), transmission_birthcloud(k, FIDUCIAL)  # fiducial layers, smooth escape
    f_esc = (1 - np.exp(-ssp.age_yr / 5e6))[:, None]
    out["A_smooth_escape_5Myr_const1Gyr"] = galaxy(td * (f_esc + (1 - f_esc) * tbc))
    return out


def reference_block(ssp, inv):
    """Numbers computed by the Python package on the 300-point grid with the smoothed spectra, for web/test_model.mjs."""
    mw, smc = load_wd01("MW"), load_wd01("SMC_bar")
    lam = 1e4 / inv  # the grid in Angstrom
    k = effective_opacity(mw, lam, eta=FIDUCIAL.eta, f_C=FIDUCIAL.f_C)  # fiducial grains
    k_land = dict(zip(LANDMARKS_A, effective_opacity(mw, np.array(list(LANDMARKS_A.values())), FIDUCIAL.eta, FIDUCIAL.f_C)))
    w_const = sfh_weights(ssp.age_yr, sfh_constant(ssp.age_yr, ONE_GYR))  # constant SFH over the last 1 Gyr
    w_delayed = sfh_weights(ssp.age_yr, sfh_delayed(ssp.age_yr, 5.0e9, 1.0e9))  # delayed tau = 1 Gyr at age 5 Gyr
    A_const = galaxy_attenuation(k, ssp.age_yr, ssp.L_lambda_smooth, w_const, FIDUCIAL)
    A_delayed = galaxy_attenuation(k, ssp.age_yr, ssp.L_lambda_smooth, w_delayed, FIDUCIAL)
    A_worked = attenuation(laplace_numeric(np.array([1.0, 3.0]), [0.1, 3.0], [0.5, 0.5]))  # Section 2 worked example
    return {
        "k_fiducial_MW": full(k),  # effective opacity, eta = 1, f_C = 0.34, on the 300-point grid
        "k_SMC_bar_eta0.5_fC1.2": full(effective_opacity(smc, lam, eta=0.5, f_C=1.2)),  # a second case
        "T_d_fiducial": full(transmission_diffuse(k, FIDUCIAL)),  # diffuse layer
        "T_bc_fiducial": full(transmission_birthcloud(k, FIDUCIAL)),  # birth clouds
        "A_galaxy_fiducial_const1Gyr": full(A_const),  # galaxy A_lambda [mag]
        "A_galaxy_fiducial_delayed": full(A_delayed),  # the same grains and geometry, delayed SFH
        "readout_const1Gyr": fiducial_readouts(inv, A_const, k_land, FIDUCIAL, ssp, w_const),
        "families": families_block(ssp, inv, k, w_const),
        "worked_example": {"A_V": float(A_worked[0]), "A_FUV": float(A_worked[1]),
                           "ratio": float(A_worked[1] / A_worked[0])},  # 0.80, 1.08, 1.34
    }


def main():
    ssp = load_ssp()
    inv = ssp.smooth_inv_lam_um  # linspace(0.3, 8, 300) per micron
    reference = reference_block(ssp, inv)
    data = {
        "inv_lam_um": rounded(inv),  # the wavelength grid of every panel, 1/lambda in 1/um, increasing
        "landmarks_A": LANDMARKS_A,  # wavelengths read exactly by interpolation for the readout
        "grains": grain_tables(),
        "ssp": {"age_yr": full(ssp.age_yr), "L_smooth": table(ssp.L_lambda_smooth)},  # Lsun/A per Msun, R ~ 50
        "fiducial": {f: float(getattr(FIDUCIAL, f)) for f in FIDUCIAL.__dataclass_fields__},
        "prior_support": {name: list(bounds) for name, bounds in PRIOR_SUPPORT.items()},
    }
    with open(OUT, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    print(f"wrote {OUT} ({os.path.getsize(OUT) / 1024:.0f} KB)")
    print("fiducial readout (constant SFH, 1 Gyr):", {k: round(float(v), 3) for k, v in reference["readout_const1Gyr"].items()})

    with open(os.path.join(ROOT, "laplace_dust", "data", "figdata", "02_laplace.json")) as f:
        paper = json.load(f)["numbers"]  # the numbers the paper quotes from Figure 2
    paper = {"ratio_galaxy": paper["ratio_galaxy"], "ratio_extinction": paper["ratio_extinction"],
             "ratio_3Myr": paper["ratio_slices"]["3 Myr"], "ratio_3Gyr": paper["ratio_slices"]["3 Gyr"]}
    galaxy, r = export_galaxy.galaxy_json(ssp, paper)
    with open(OUT_GALAXY, "w") as f:
        json.dump(galaxy, f, separators=(",", ":"))
    print(f"wrote {OUT_GALAXY} ({os.path.getsize(OUT_GALAXY) / 1024:.0f} KB)")
    os.makedirs(os.path.dirname(OUT_REFERENCE), exist_ok=True)
    with open(OUT_REFERENCE, "w") as f:
        json.dump({"data": reference, "galaxy": r}, f, separators=(",", ":"))
    print(f"wrote {OUT_REFERENCE} ({os.path.getsize(OUT_REFERENCE) / 1024:.0f} KB)")
    show = lambda d: {k: round(v, 4) for k, v in d.items() if k.startswith("ratio")}  # noqa: E731
    print("Figure 2, all particles:", show(r), "| subsample at the defaults:", show(r["default_subsample"]),
          "| subsample, tweaked:", show(r["tweaked"]))


if __name__ == "__main__":
    main()
