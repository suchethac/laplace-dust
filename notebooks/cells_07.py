# %% [markdown]
r"""
# 7. NGC 628 in CIGALE: the Laplace dust model and the modified Calzetti attenuation

This notebook fits the integrated SED of the nearby spiral NGC 628 with [CIGALE](https://cigale.lam.fr), twice. One run uses the Laplace dust model (`dustatt_laplace`), the other the modified Calzetti attenuation law (`dustatt_modified_starburst`). The two runs are identical except for the dust module. The point is to show that the model runs on real photometry in a standard SED code. The notebook makes no claim about the galaxy, and it does not say that one dust model fits better.

Notebook 4 explains the set-up with mock galaxies, and this notebook follows it. You need CIGALE 2025.1 with the Laplace dust module installed (section 4.1 of notebook 4) and `pip install laplace-dust` in the same environment.

The full grids of the analysis took 1059 s and 155 s with two cores. This notebook runs a reduced grid of each, which takes about a minute and a half on two cores, and loads the full-grid results from small files in `data/ngc628/`.
"""
# %%
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import configobj
import matplotlib.pyplot as plt
import numpy as np
import pcigale
import scienceplots  # noqa: F401  (the plotting style)
from astropy.table import Table
from pcigale.data import SimpleDatabase

from laplace_dust import FIDUCIAL, RECOMMENDED_RANGES, extinction_curve, load_wd01
from laplace_dust.plotting import DARK, LIGHT, ORANGE

plt.style.use(["science", "no-latex"])
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "legend.fontsize": 9, "legend.frameon": False, "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5})
DATA = Path("data/ngc628")
PCIGALE = shutil.which("pcigale")
assert PCIGALE and (Path(pcigale.__file__).parent / "sed_modules" / "dustatt_laplace.py").exists(), "install CIGALE and the Laplace module first (notebook 4, section 4.1)"
# %% [markdown]
r"""
## 7.1 The photometry

The data are the integrated flux densities of NGC 628 (NGC 0628, M74) in Table 2 of Dale et al. (2017, ApJ 837, 90), from GALEX to SPIRE. The file `data/ngc628/ngc628_dale2017_table2.txt` holds the rows of this galaxy in Jy, with the citation in its header.

The fluxes are corrected for Galactic extinction only. With $E(B-V) = 0.060$ and $R_V = 3.1$ (Table 1 of Dale et al., from Schlafly and Finkbeiner 2011), $A_V = 0.186$ mag, and each band is corrected by its $A_\lambda/A_V$ from the header of Table 2. Nothing is corrected for dust inside the galaxy, which is the job of the dust models. The distance is 7.20 Mpc (Table 1 of Dale et al.) and the redshift is zero.

The uncertainties are the statistical and calibration errors of Table 2. CIGALE adds 10% of each flux in quadrature (`additionalerror = 0.1`), and the fits use that total error.

Of the bands in Table 2, 22 are used. The Johnson and Cousins B, V, Rc and Ic bands are left out because SDSS covers the same wavelengths. WISE W1, W2 and W4, and MIPS 70 and 160 micron, repeat IRAC, MIPS 24 and PACS. SCUBA, Planck at 850 micron and the 20 cm VLA flux lie outside the range from the UV to SPIRE 500 micron. Swift/UVOT gives only one global UV flux, for another aperture and masking, so it is not used. The 2MASS H flux was flagged for this galaxy by Enia et al. (2020), but the Dale values show no clear discrepancy with J and Ks, so H is kept.
"""
# %%
DISTANCE_MPC, E_BV, R_V, ADDITIONAL_ERROR = 7.20, 0.060, 3.1, 0.1
photometry = Table.read(DATA / "ngc628_dale2017_table2.txt", format="ascii.basic")
bands = list(photometry["band"])
correction = 10 ** (0.4 * R_V * E_BV * np.asarray(photometry["A_over_AV"]))   # A_lambda = (A_lambda/A_V) A_V
flux, error = 1e3 * np.asarray(photometry["flux_Jy"]) * correction, 1e3 * np.asarray(photometry["error_Jy"]) * correction  # mJy
with SimpleDatabase("filters") as db:
    pivot_um = np.array([db.get(name=band).pivot for band in bands]) / 1e3  # the filter database gives nm
total_error = np.hypot(error, ADDITIONAL_ERROR * flux)
print(f"{len(bands)} bands")
for band, wave, f, e in zip(bands, pivot_um, flux, total_error):
    print(f"{band:24s} {wave:9.4f} um  {f:10.4g} +- {e:8.3g} mJy")
# %% [markdown]
r"""
## 7.2 Two runs that differ in the dust module

Both runs use the same models for everything except dust. The star formation history is delayed-$\tau$ with an age of 10 Gyr, no burst, and $\tau$ of 1 to 20 Gyr. The stellar populations are BC03 with a Chabrier initial mass function and solar metallicity, the nebular emission is the CIGALE default, and the infrared emission is Dale et al. (2014), with $\alpha$ from 2.0 to 4.0. The redshift is zero.

The Laplace dust model has six free parameters. The recommended range of each comes from `RECOMMENDED_RANGES`, and the two parameters that the paper holds fixed for one galaxy, `theta_bc_rel` and `s_old`, take the values in `FIDUCIAL`. The modified Calzetti law has four free parameters, and its bump is held at 217.5 nm with a width of 35 nm.

CIGALE gives every value of a grid the same weight, so a grid is also a prior. The grids of the analysis cover the recommended ranges, except that $m_0$ stops at 2.5 where the recommended range goes to 10. They have 816480 models for the Laplace dust model and 980000 for the modified Calzetti law. The reduced grids below keep some of the values of the full grids, so each value in them is also in the full grid.
"""
# %%
full = json.loads((DATA / "ngc628_full_grid.json").read_text())
laplace_free = ["m0", "eta", "beta_age", "theta_rel", "f_C", "m_bc"]
calzetti_free = ["E_BV_lines", "E_BV_factor", "powerlaw_slope", "uv_bump_amplitude"]
full_values = {"laplace": {p: full["laplace"]["marginals"][p]["values"] for p in laplace_free},
               "calzetti": {p: full["calzetti"]["marginals"][p]["values"] for p in calzetti_free}}
full_values["laplace"]["tau_main"] = full["laplace"]["marginals"]["sfh.tau_main"]["values"]
full_values["laplace"]["alpha"] = full["laplace"]["marginals"]["dale2014.alpha"]["values"]
full_values["calzetti"]["tau_main"] = full["calzetti"]["marginals"]["sfh.tau_main"]["values"]
full_values["calzetti"]["alpha"] = full["calzetti"]["marginals"]["dale2014.alpha"]["values"]
for run, values in full_values.items():
    print(run, "full grid:", int(np.prod([len(v) for v in values.values()])), "models")
PICK = {  # indices into the full grid, in the order of the full-grid values above
    "laplace": {"m0": [0, 3, 6, 9, 11, 13], "eta": [0, 2, 4, 6, 8], "beta_age": [0, 1, 2], "theta_rel": [0, 1, 2], "f_C": [0, 1, 2],
                "m_bc": [0, 2, 4], "tau_main": [0, 3, 4, 5, 6], "alpha": [0, 1, 2]},
    "calzetti": {"E_BV_lines": [0, 4, 8, 12, 16, 19], "E_BV_factor": [0, 2, 4, 6], "powerlaw_slope": [0, 5, 10, 15, 20, 24],
                 "uv_bump_amplitude": [0, 2, 4, 6], "tau_main": [0, 3, 4, 5, 6], "alpha": [0, 1, 2]},
}
reduced = {run: {p: [full_values[run][p][i] for i in idx] for p, idx in picks.items()} for run, picks in PICK.items()}
for run, grid in reduced.items():
    print(run, "reduced grid:", int(np.prod([len(v) for v in grid.values()])), "models")
print({p: [round(x, 3) + 0.0 for x in v] for p, v in reduced["laplace"].items()})
print({p: [round(x, 3) + 0.0 for x in v] for p, v in reduced["calzetti"].items()})
# %% [markdown]
r"""
## 7.3 Run the reduced grids

Each run is written to a temporary folder. The configuration is made in the usual way, with `pcigale init` and `pcigale genconf`, and then the grid of values is written into `pcigale.ini`. `pcigale run` writes its progress to a terminal, which is captured here, so the notebook shows only the results. The run uses two cores, like the analysis.
"""
# %%
CORES, SFH = 2, {"age_main": 10000, "f_burst": 0.0}
MODULES = {
    "laplace": ("dustatt_laplace", {"theta_bc_rel": FIDUCIAL.theta_bc_rel, "s_old": FIDUCIAL.s_old}),
    "calzetti": ("dustatt_modified_starburst", {"uv_bump_wavelength": 217.5, "uv_bump_width": 35.0, "Rv": 3.1, "Ext_law_emission_lines": 1}),
}
PROPERTIES = ["attenuation.generic.bessell.V", "sfh.tau_main", "dust.alpha"]
galaxy = Table({"id": ["NGC0628"], "redshift": [0.0], "distance": [DISTANCE_MPC],
                **{c: [v] for band, f, e in zip(bands, flux, error) for c, v in ((band, f), (band + "_err", e))}})  # CIGALE adds the 10%


def run_cigale(run, grid, folder):
    """Write the configuration of one run in folder, run CIGALE on it, and return the run time in seconds."""
    module, fixed = MODULES[run]
    folder.mkdir(parents=True, exist_ok=True)
    galaxy.write(folder / "galaxy.txt", format="ascii.commented_header", overwrite=True)
    subprocess.run([PCIGALE, "init"], cwd=folder, check=True, capture_output=True)
    ini = configobj.ConfigObj(str(folder / "pcigale.ini"), encoding="utf8", write_empty_values=True)
    ini.update({"data_file": "galaxy.txt", "analysis_method": "pdf_analysis", "cores": CORES,
                "sed_modules": ["sfhdelayed", "bc03", "nebular", module, "dale2014", "redshifting"]})
    ini.write()
    subprocess.run([PCIGALE, "genconf"], cwd=folder, check=True, capture_output=True)
    ini = configobj.ConfigObj(str(folder / "pcigale.ini"), encoding="utf8", write_empty_values=True)
    ini["bands"] = [c for band in bands for c in (band, band + "_err")]
    ini["additionalerror"] = ADDITIONAL_ERROR
    modules = ini["sed_modules_params"]
    modules["sfhdelayed"].update(SFH | {"tau_main": grid["tau_main"]})
    modules["bc03"].update({"imf": 1, "metallicity": 0.02})
    modules[module].update({k: v for k, v in grid.items() if k not in ("tau_main", "alpha")} | fixed)
    modules["dale2014"]["alpha"] = grid["alpha"]
    modules["redshifting"]["redshift"] = 0.0
    ini["analysis_params"].update({"variables": PROPERTIES + [f"attenuation.{p}" for p in grid if p not in ("tau_main", "alpha")],
                                   "bands": bands, "save_best_sed": True, "save_chi2": "properties"})
    ini.write()
    start = time.perf_counter()
    subprocess.run([PCIGALE, "run"], cwd=folder, check=True, capture_output=True)
    return time.perf_counter() - start


OUT = Path(tempfile.mkdtemp(prefix="ngc628_"))  # the output of the reduced grids; not kept
timing = {}
for run in MODULES:
    timing[run] = run_cigale(run, reduced[run], OUT / run)
    print(f"{run}: {int(np.prod([len(v) for v in reduced[run].values()]))} models in {timing[run]:.0f} s with {CORES} cores")
# %% [markdown]
r"""
## 7.4 The results: reduced grid and full grid

Each run gives a $\chi^2$ for every model, and the posterior of a parameter is the sum of $e^{-\chi^2/2}$ over the models with each value of that parameter. The cell below turns the output of each run into the posterior weight of each grid value of each free parameter. For the reduced runs it reads the output folders. For the full grids it reads the same posterior, saved from the analysis in `ngc628_full_grid.json`.
"""
# %%
LOG = {"m0", "theta_rel", "m_bc"}  # log-spaced parameters: mean and spread in log10, as the analysis gives them


def posterior_from_run(folder, free):
    """The posterior weight of each grid value of each free parameter, read from one CIGALE output folder."""
    out = folder / "out"
    chi2 = np.array(Table.read(out / "NGC0628_chi2-block-0.fits")["chi2"])
    weight = np.nan_to_num(np.exp(-0.5 * (chi2 - np.nanmin(chi2))))
    weight /= weight.sum()
    marginal = {}
    for name, column in free.items():
        values = np.array(Table.read(out / f"NGC0628_{column}-block-0.fits")[column])
        grid = np.unique(values)
        marginal[name] = (grid, np.array([weight[np.isclose(values, g, rtol=1e-4, atol=1e-6)].sum() for g in grid]))
    return marginal


def summarize(name, grid, weight):
    """Posterior mean and spread, the spread of the grid itself (the prior), their ratio, and the weight at the two ends of the grid."""
    x, prior_x = (np.log10(grid), np.log10(grid)) if name in LOG else (grid, grid)
    mean = np.sum(weight * x)
    sd = np.sqrt(np.sum(weight * (x - mean) ** 2))
    prior_sd = prior_x.std()
    return mean, sd, prior_sd, sd / prior_sd, weight[0], weight[-1]


def table(run, marginal):
    print(f"{run}: posterior mean, posterior sd, prior sd (spread of the grid), sd ratio, weight at lowest and highest value")
    for name, (grid, weight) in marginal.items():
        if name in ("tau_main", "alpha"):
            continue
        mean, sd, prior_sd, ratio, low, high = summarize(name, grid, weight)
        label = f"log10 {name}" if name in LOG else name
        print(f"  {label:18s} {mean:8.3g} {sd:8.2g} {prior_sd:8.2g} {ratio:6.2f}   {low:.2f} / {high:.2f}")


FULL_KEYS = {"sfh.tau_main": "tau_main", "dale2014.alpha": "alpha"}  # the names of the full-grid file, as in the list above
posterior = {}
for run in MODULES:
    free = laplace_free if run == "laplace" else calzetti_free
    column = {p: f"attenuation.{p}" for p in free} | {"tau_main": "sfh.tau_main", "alpha": "dust.alpha"}
    posterior[run] = {"reduced": posterior_from_run(OUT / run, column),
                      "full": {FULL_KEYS.get(p, p): (np.array(m["values"]), np.array(m["weights"])) for p, m in full[run]["marginals"].items()}}
    print(run, "reduced chi2 =", round(float(Table.read(OUT / run / "out" / "results.fits")[0]["best.reduced_chi_square"]), 2),
          "full chi2 =", round(full[run]["reduced_chi2"], 2))
    table(f"{run}, reduced grid", posterior[run]["reduced"])
    table(f"{run}, full grid", posterior[run]["full"])
# %% [markdown]
r"""
For the Laplace dust model the reduced grid gives the same picture as the full grid. The ratios of posterior to prior spread agree (0.41 for log10 $m_0$ in both, 0.89 against 0.91 for $\eta$), and the means move by about a quarter of a posterior width (log10 $m_0$ of $-1.69$ against $-1.61$). The reduced $\chi^2$ is higher in both runs, 0.74 against 0.71 and 0.85 against 0.78. That must be so, because the best model of a subset of the grid cannot fit better than the best model of the full grid.

For the modified Calzetti law the six values of `E_BV_lines` leave one value next to the posterior, 0.22. The reduced posterior sits on that value, and its spread of 0.004 comes from the grid spacing, not from a tighter constraint. `E_BV_factor` puts 0.98 of its weight on its lowest value, against 0.24 in the full grid. The bump amplitude moves from 2.67 to 3.12 and has 0.45 of its weight at 4.5, the edge of its grid. Use the full-grid numbers for any statement about the data.
"""
# %% [markdown]
r"""
## 7.5 The best fits

The figure shows the best-fit SED of each run, from the full grids, against the photometry. The residuals are the difference between the data and the model in units of the total uncertainty of each band. A residual of 0 is a perfect fit, and a residual of 2 is two uncertainties above the model.
"""
# %%
sed = Table.read(DATA / "ngc628_full_grid_sed.ecsv")
fig, (ax, rax) = plt.subplots(2, 1, figsize=(6.4, 4.8), sharex=True, gridspec_kw={"height_ratios": [2.6, 1]}, layout="constrained")
ax.errorbar(pivot_um, flux, total_error, fmt="o", color="k", ms=3.5, lw=0.8, label="photometry", zorder=5)
ax.plot(sed["wavelength_um"], sed["laplace_Fnu_mJy"], color=DARK, lw=1.4, label="Laplace dust model")
ax.plot(sed["wavelength_um"], sed["calzetti_Fnu_mJy"], color=ORANGE, lw=1.2, ls="--", label="modified Calzetti")
ax.set(xscale="log", yscale="log", xlim=(0.09, 1000), ylim=(1, 3e5), ylabel="flux density [mJy]")
ax.legend(loc="upper left")
for run, color, marker, face, dx in (("laplace", DARK, "o", DARK, 1.0), ("calzetti", ORANGE, "s", "white", 1.06)):
    model = np.array([full[run]["best_fluxes_mJy"][band] for band in bands])
    rax.plot(pivot_um * dx, (flux - model) / total_error, marker, color=color, mfc=face, ms=3.2, lw=0)
rax.axhline(0, color="k", lw=0.6)
rax.set(xscale="log", ylim=(-4, 4), xlim=(0.09, 1000), ylabel="residual [sigma]", xlabel=r"wavelength [$\mu$m]")
for name, x in (("GALEX FUV", 0.25), ("IRAC 8", 7.9), ("SPIRE 500", 500.0)):
    ax.text(x, 2e2, name, ha="center")
ax.text(0.97, 0.95, "(a)", transform=ax.transAxes, ha="right", va="top")
rax.text(0.97, 0.9, "(b)", transform=rax.transAxes, ha="right", va="top")
plt.show()
# %% [markdown]
r"""
Every band except WISE W3 lies within 1.5 uncertainties of both models. W3 lies 2.5 uncertainties below both, which is the largest residual of either fit. The two models differ by about 1.5 uncertainties at most in the UV and the infrared. Their $\chi^2$ values are below 1 because CIGALE adds 10% of each flux to the uncertainties. The photometry does not separate the two dust models, and this notebook does not prefer either.
"""
# %% [markdown]
r"""
## 7.6 The attenuation curves

The attenuation curve is $A_\lambda/A_V$, the attenuation at each wavelength in magnitudes divided by the attenuation at V. It is the shape of the dust law, and it depends on the geometry and the age of the stars, not only on the grains. The attenuation curves below are for the stellar light, young and old, without the nebular lines and continuum. Each band is the 16% to 84% range of the posterior. The dotted line is the extinction curve of the Milky Way grains with the default value of $f_C$, which is the starting point of the Laplace dust model. The bump at 2175 Å is the feature of small carbonaceous grains.
"""
# %%
curves = Table.read(DATA / "ngc628_full_grid_curves.ecsv")
grains = load_wd01("MW")
wavelength_A = np.asarray(curves["wavelength_um"]) * 1e4
fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
for run, color, band_color, ls, label in (("laplace", DARK, LIGHT, "-", "Laplace dust model"), ("calzetti", ORANGE, "#fdd0a2", "--", "modified Calzetti")):
    ax.fill_between(curves["wavelength_um"], curves[f"{run}_A_over_AV_p16"], curves[f"{run}_A_over_AV_p84"], color=band_color, lw=0)
    ax.plot(curves["wavelength_um"], curves[f"{run}_A_over_AV_p50"], color=color, ls=ls, lw=1.6, label=label)
ax.plot(curves["wavelength_um"], extinction_curve(grains, wavelength_A, f_C=FIDUCIAL.f_C), color="0.3", ls=":", lw=1.4, label="Milky Way grains, extinction curve")
ax.set(xscale="log", yscale="log", xlim=(0.1, 2.0), ylim=(0.05, 60), xlabel=r"wavelength [$\mu$m]", ylabel=r"$A_\lambda/A_V$")
ax.set_xticks([0.1, 0.2, 0.5, 1, 2], ["0.1", "0.2", "0.5", "1", "2"])
ax.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
ax.legend(loc="lower left")
plt.show()
# %% [markdown]
r"""
At 0.55 µm both attenuation curves equal 1 by definition. They differ most at the ends of the plot. At 0.1 µm the Laplace dust model gives $A_\lambda/A_V$ of 21 and the modified Calzetti law 33, and at 2 µm they give 0.12 and 0.02. The modified Calzetti attenuation curve shows the 2175 Å bump, and the median of the Laplace dust attenuation curve has no clear bump after the smoothing.
"""
# %% [markdown]
r"""
## 7.7 What the photometry constrains

Each panel shows one free parameter of the Laplace dust model. The dashed line is the prior, flat over the recommended range in `RECOMMENDED_RANGES`. The blue histogram is the posterior from the full grid, as a density per unit of the axis. A posterior that is much narrower than the range says that the photometry constrains the parameter. A posterior that fills the range says it does not. The numbers of the reduced and full grids for both dust modules are in the table printed in section 7.4. Those use the spread of the grid itself as the prior, as CIGALE does, so they differ from the panels.
"""
# %%
PANELS = [("m0", "log10 m0, diffuse dust"), ("eta", "eta, scattering index"), ("beta_age", "beta_age, age slope"),
          ("theta_rel", "log10 theta_rel, young width"), ("f_C", "f_C, small grains"), ("m_bc", "log10 m_bc, birth clouds")]
fig, axes = plt.subplots(2, 3, figsize=(6.6, 4.6), layout="constrained")
for ax, (name, label) in zip(axes.ravel(), PANELS):
    kind, lo, hi = RECOMMENDED_RANGES[name]
    grid, weight = posterior["laplace"]["full"][name]
    x = np.log10(grid) if name in LOG else grid
    mid = (x[1:] + x[:-1]) / 2
    edges = np.clip(np.r_[x[0] - (x[1] - x[0]) / 2, mid, x[-1] + (x[-1] - x[-2]) / 2], lo, hi)
    density = weight / np.diff(edges)
    ax.hlines(1 / (hi - lo), lo, hi, colors="k", linestyles="--", lw=1.1, label="prior")
    ax.stairs(density, edges, fill=True, color=LIGHT, lw=0)
    ax.stairs(density, edges, color=DARK, lw=1.4, label="posterior")
    ax.set(xlim=(lo, hi), ylim=(0, 1.25 * max(density.max(), 1 / (hi - lo))), xlabel=label, yticks=[])
axes[0, 0].legend(loc="upper left")
plt.show()
# %% [markdown]
r"""
The photometry narrows $m_0$, the diffuse dust, by a factor of about 2.4 against its grid prior (a ratio of 0.41). The scattering index $\eta$ (0.91), the age slope (0.99), the width of the young columns (1.00) and the small-grain fraction $f_C$ (0.96) stay close to their priors. The birth-cloud dust $m_{\rm bc}$ is somewhat narrower (0.81). Section 7.4 gives the same ratios in numbers.

For the modified Calzetti law the photometry narrows `E_BV_lines`, the extinction of the nebular lines (ratio 0.25), and the power-law slope (0.42). It does not narrow `E_BV_factor` (1.00) or the bump amplitude (0.96).
"""
# %% [markdown]
r"""
## 7.8 Caveats

These are the limits of this demonstration. Each is listed once, with its number.

- The grids are coarse and the best fits sit on some of their edges. The lowest value of $m_0$ holds 0.21 of the posterior weight, and the highest value of the bump amplitude holds 0.20. The best fits of the Laplace dust model lie on the edges $m_{\rm bc} = 0.4$, $\theta_{\rm rel} = 0.6$, $\beta_{\rm age} = 0.3$ and $f_C = 1$, and the best fit of the Calzetti law has the bump at 4.5.
- The parameters $\eta$, $\beta_{\rm age}$, $\theta_{\rm rel}$ and $f_C$ of the Laplace dust model, and `E_BV_factor` and the bump amplitude of the Calzetti law, return their priors (ratio of the posterior spread to the prior spread above 0.9). The data do not constrain them here.
- The inclination does not enter the fit. The paper's relation $\eta(i) = 0.34 + 0.78\cos i$ needs the inclination, so $\eta$ is not tied to it here.
- The Dale et al. (2014) $\alpha$ sits on 2.5 with a posterior width of 0.013 on a grid step of 0.5. This value is the grid, not a measurement.
- WISE W3 lies 2.5 sigma below both best models.
- CIGALE keeps the uncertainty of the mass, SFR and dust luminosity above 5% (`pcigale/managers/results.py`). The mass and SFR uncertainties here do not include the choice of star formation history, which is delayed-$\tau$ with an age of 10 Gyr, no burst and solar metallicity.
- The SPIRE bands are the CIGALE filters PSW, PMW and PLW, without color corrections.
- The energy balance: the attenuation along our line of sight and the infrared emission in all directions are equal only on average.
- The fits use 22 bands. The excluded bands and the reasons are in section 7.1.
"""
