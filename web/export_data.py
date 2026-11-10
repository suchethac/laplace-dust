"""Write web/data.json: the tables the interactive explorer needs, and reference numbers for its JavaScript test.

The page ports the package's equations to JavaScript (web/model.js), so it needs the same inputs:
- the 300-point 1/lambda grid of the smoothed SSP spectra (0.3 to 8 per micron) and those spectra (R ~ 50, 107 ages),
- the raw WD01 grain tables (the page does the same log-log interpolation),
- the fiducial parameters and their prior supports,
- the synthetic galaxy of Figures 1 and 2 (figures/toy_galaxy.py): its age bins, P(tau_V | t), the transform T(k, t)
  from its particle columns, its SFH, and the three maps of Figure 1.
The "reference" block holds numbers computed here by the Python package, which web/test_model.mjs compares with model.js.

Run from the repository root:  python3 web/export_data.py   (needs scipy for the maps of Figure 1)
"""
import json
import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))  # the web/ folder
ROOT = os.path.dirname(HERE)  # the repository root
for path in (ROOT, os.path.join(ROOT, "figures")):
    if path not in sys.path:
        sys.path.insert(0, path)  # this checkout of the package, and figures/toy_galaxy.py

import toy_galaxy  # noqa: E402
from laplace_dust import (  # noqa: E402
    FIDUCIAL, PRIOR_SUPPORT, attenuation, effective_opacity, galaxy_attenuation, laplace_numeric, load_ssp, load_wd01,
    sfh_constant, sfh_delayed, sfh_weights, transmission_birthcloud, transmission_diffuse, transmission_lines,
)
from laplace_dust.grains import COMPONENTS  # noqa: E402

OUT = os.path.join(HERE, "data.json")  # where the page reads its data
DIGITS = 5  # significant digits kept in the spectra, the wavelength grid and the synthetic galaxy's tables
GRAIN_DIGITS = 6  # one more for the grain tables: 1 - albedo amplifies their rounding near albedo 1 (by about 20x)
MAP_DIGITS = 3  # the maps of Figure 1 are only pictures
GRAIN_MODELS = {"MW": "MW", "SMC_bar": "SMC_bar"}  # name in the page -> name of the shipped table
LANDMARKS_A = {"V": 5500.0, "B": 4400.0, "Hbeta": 4861.0, "Halpha": 6563.0, "1500": 1500.0, "2175": 2175.0}
ONE_GYR = 1.0e9  # duration of the reference constant star formation history [yr]
K_MAX, N_K = 10.0, 401  # the synthetic galaxy's transform is evaluated on linspace(0, 10, 401) (the paper's 0.025 step)
MAP_BLOCK = 3  # the 360 x 360 maps are averaged over 3 x 3 pixels to 120 x 120
V_UM, FUV_UM = 0.551, 0.1528  # the V and GALEX FUV wavelengths of Figure 2 (prep_02_laplace.py)
SLICE_BINS = (4, 34)  # the age bins of the paper's 3 Myr and 3 Gyr slices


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


def galaxy_block(ssp):
    """The synthetic galaxy of Figures 1 and 2, and the numbers its Figure 2 quotes."""
    g = toy_galaxy.build()  # seeded; the same realization as the paper
    n_bins = g["lt_c"].size
    kgrid = np.linspace(0, K_MAX, N_K)
    Tk = np.array([[np.exp(-k * g["tau_p"][g["bin_p"] == b]).mean() for k in kgrid] for b in range(n_bins)])  # exact sum
    maps = {}
    for name, selected, blur in (("young", g["lt_p"] < 8.0, 1.2), ("old", g["lt_p"] > 9.0, 2.0)):  # as prep_01_schematic.py
        image, _, _ = np.histogram2d(g["y_p"][selected], g["x_p"][selected], bins=g["n"], range=[[-1, 1], [-1, 1]],
                                     weights=g["mass_p"][selected])
        maps[name] = gaussian_filter(image, blur)
    maps["tau_d"] = g["tau_d"]
    small = {name: img.reshape(g["n"] // MAP_BLOCK, MAP_BLOCK, -1, MAP_BLOCK).mean(axis=(1, 3)) for name, img in maps.items()}
    small["young"] /= small["young"].max()  # pictures: scaled to their maximum
    small["old"] /= small["old"].max()
    block = {
        "lt_edges": full(g["lt_edges"]), "lt_c": full(g["lt_c"]), "tau_edges": full(g["tau_edges"]),
        "P2": table(g["P2"]), "k_max": K_MAX, "n_k": N_K, "Tk": table(Tk), "mass_per_dex": full(g["mass_per_dex"]),
        "maps": {name: table(img, MAP_DIGITS) for name, img in small.items()},
        "tau_d_vmax": float(np.quantile(g["tau_d"], 0.995)),
    }
    # the reference: Figure 2 with eta = 0, f_C = 1 and the galaxy's own SFH, as prep_02_laplace.py computes it
    xg = ssp.smooth_inv_lam_um
    kh = toy_galaxy.extinction_curve(xg)
    Tl = np.array([np.interp(kh, kgrid, Tk[b]) for b in range(n_bins)])  # T_lambda(t) = T(k_lambda, t)
    W = g["mass_per_dex"][:, None] * toy_galaxy.ssp_luminosity(xg, g["lt_c"])  # light of each age bin
    A = -2.5 * np.log10((W * Tl).sum(0) / W.sum(0))
    a_v = np.interp(1 / V_UM, xg, A)

    def ratio_of_age(b):
        av_b = -2.5 * np.log10(np.interp(1.0, kgrid, Tk[b]))  # A_V of this age, at k = 1
        return float(np.interp(1 / FUV_UM, xg, -2.5 * np.log10(Tl[b]) / av_b))

    reference = {"A_galaxy": full(A), "ratio_galaxy": float(np.interp(1 / FUV_UM, xg, A) / a_v),
                 "ratio_extinction": float(np.interp(1 / FUV_UM, xg, kh)),
                 "ratio_3Myr": ratio_of_age(SLICE_BINS[0]), "ratio_3Gyr": ratio_of_age(SLICE_BINS[1])}
    return block, reference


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
        "worked_example": {"A_V": float(A_worked[0]), "A_FUV": float(A_worked[1]),
                           "ratio": float(A_worked[1] / A_worked[0])},  # 0.80, 1.08, 1.34
    }


def main():
    ssp = load_ssp()
    inv = ssp.smooth_inv_lam_um  # linspace(0.3, 8, 300) per micron
    galaxy, galaxy_reference = galaxy_block(ssp)
    reference = reference_block(ssp, inv)
    with open(os.path.join(ROOT, "laplace_dust", "data", "figdata", "02_laplace.json")) as f:
        paper = json.load(f)["numbers"]  # the numbers the paper quotes from Figure 2
    reference["figure2"] = {**galaxy_reference, "paper": {"ratio_galaxy": paper["ratio_galaxy"],
                                                         "ratio_extinction": paper["ratio_extinction"],
                                                         "ratio_3Myr": paper["ratio_slices"]["3 Myr"],
                                                         "ratio_3Gyr": paper["ratio_slices"]["3 Gyr"]}}
    data = {
        "inv_lam_um": rounded(inv),  # the wavelength grid of every panel, 1/lambda in 1/um, increasing
        "landmarks_A": LANDMARKS_A,  # wavelengths read exactly by interpolation for the readout
        "grains": grain_tables(),
        "ssp": {"age_yr": full(ssp.age_yr), "L_smooth": table(ssp.L_lambda_smooth)},  # Lsun/A per Msun, R ~ 50
        "fiducial": {f: float(getattr(FIDUCIAL, f)) for f in FIDUCIAL.__dataclass_fields__},
        "prior_support": {name: list(bounds) for name, bounds in PRIOR_SUPPORT.items()},
        "galaxy": galaxy,
        "reference": reference,
    }
    with open(OUT, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    print(f"wrote {OUT} ({os.path.getsize(OUT) / 1024:.0f} KB)")
    print("fiducial readout (constant SFH, 1 Gyr):", {k: round(v, 3) for k, v in reference["readout_const1Gyr"].items()})
    print("Figure 2:", {k: round(v, 4) for k, v in galaxy_reference.items() if k != "A_galaxy"})


if __name__ == "__main__":
    main()
