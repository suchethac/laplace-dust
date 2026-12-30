# %% [markdown]
r"""
# 7. NGC 628 in CIGALE: the Laplace dust model and the modified Calzetti attenuation

This notebook fits the integrated SED of the spiral galaxy NGC 628 with [CIGALE](https://cigale.lam.fr) twice. One run uses the Laplace dust model (`dustatt_laplace`) and the other the modified Calzetti attenuation law (`dustatt_modified_starburst`). The two runs differ only in the dust module. The notebook shows that the model runs on real photometry in a standard SED code. It makes no claim about the galaxy and does not say which dust model fits better.

Notebook 4 explains the CIGALE set-up with mock galaxies, and this notebook follows it. You need CIGALE 2025.1 with the Laplace dust module installed (section 4.1 of notebook 4) and `pip install laplace-dust` in the same environment.

The full grids took 1059 s and 155 s on two cores. The notebook runs a reduced grid of each, which takes about a minute and a half on two cores, and loads the full-grid results from `data/ngc628/`.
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
from matplotlib.ticker import NullFormatter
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

The data are the integrated flux densities of NGC 628 (NGC 0628, M74) in Table 2 of Dale et al. (2017, ApJ 837, 90), from GALEX to SPIRE. The comment of Table 2 in Dale et al. gives the unit as Jy. The file `data/ngc628/ngc628_dale2017_table2.txt` holds the 22 rows of this galaxy, with the citation in its header.

The fluxes are corrected for Galactic extinction only, with $E(B-V) = 0.060$ and $R_V = 3.1$ (Table 1 of Dale et al., from Schlafly and Finkbeiner 2011). Each band is corrected with the $A_\lambda/A_V$ printed in the header of Table 2, and $A_V = 0.186$ mag. Nothing is corrected for dust inside the galaxy, which is the job of the dust models. The paper applies no color corrections. The distance is 7.20 Mpc and the redshift is zero.

The uncertainties are the statistical and systematic errors of Table 2. CIGALE adds 10% of each flux in quadrature (`additionalerror = 0.1`), and the fits use that total error.

Table 2 has 22 bands that are used here. The Johnson and Cousins B, V, Rc and Ic bands repeat the SDSS wavelengths. WISE W1, W2 and W4 and MIPS 70 and 160 micron repeat IRAC, MIPS 24 and PACS. SCUBA, Planck at 850 micron and the 20 cm VLA flux lie outside the range from the UV to SPIRE 500 micron. The Swift/UVOT data give one global UV flux for another aperture and masking, so they are not used. Enia et al. (2020) flagged the 2MASS H flux of this galaxy. The Dale values show no clear discrepancy with J and Ks, so H is kept.
"""
# %%
DISTANCE_MPC, E_BV, R_V, ADDITIONAL_ERROR = 7.20, 0.060, 3.1, 0.1
photometry = Table.read(DATA / "ngc628_dale2017_table2.txt", format="ascii.basic")
bands = list(photometry["band"])
correction = 10 ** (0.4 * R_V * E_BV * np.asarray(photometry["A_over_AV"]))  # 10^(0.4 A_lambda), A_lambda = (A_lambda/A_V) A_V
flux = 1e3 * np.asarray(photometry["flux_Jy"]) * correction  # mJy
error = 1e3 * np.asarray(photometry["error_Jy"]) * correction
with SimpleDatabase("filters") as db:
    pivot_um = np.array([db.get(name=band).pivot for band in bands]) / 1e3  # the filter database gives nm
total_error = np.hypot(error, ADDITIONAL_ERROR * flux)
print(f"{len(bands)} bands")
for band, wave, f, e in zip(bands, pivot_um, flux, total_error):
    print(f"{band:24s} {wave:9.4f} um  {f:10.4g} +- {e:8.3g} mJy")
# %% [markdown]
r"""
## 7.2 Two runs that differ in the dust module

Both runs share everything except the dust. The star formation history is delayed-$\tau$ with an age of 10 Gyr, no burst and $\tau$ from 1 to 20 Gyr. The stellar populations are BC03 with a Chabrier initial mass function and solar metallicity. The nebular emission is the CIGALE default. The infrared emission is Dale et al. (2014), with $\alpha$ from 2.0 to 4.0. The redshift is zero.

The Laplace dust model has six free parameters, and the grid of each spans its recommended range in `RECOMMENDED_RANGES`. The exception is $m_0$, which stops at 2.5 where the recommended range goes to 10. The two parameters that the paper holds at one galaxy's default values, `theta_bc_rel` and `s_old`, take the values of `FIDUCIAL`. The modified Calzetti law has four free parameters, and its bump is fixed at 217.5 nm with a width of 35 nm.

CIGALE gives each value of a grid the same weight, so a grid is also a prior. The full grids have 816480 models for the Laplace dust model and 980000 for the modified Calzetti law. The reduced grids below keep some values of the full grids, so each of their values is also in the full grid.
"""
# %%
full = json.loads((DATA / "ngc628_full_grid.json").read_text())
laplace_free = ["m0", "eta", "beta_age", "theta_rel", "f_C", "m_bc"]
calzetti_free = ["E_BV_lines", "E_BV_factor", "powerlaw_slope", "uv_bump_amplitude"]
full_values = {"laplace": {p: full["laplace"]["marginals"][p]["values"] for p in laplace_free},
               "calzetti": {p: full["calzetti"]["marginals"][p]["values"] for p in calzetti_free}}
for run in full_values:
    full_values[run]["tau_main"] = full[run]["marginals"]["sfh.tau_main"]["values"]
    full_values[run]["alpha"] = full[run]["marginals"]["dale2014.alpha"]["values"]
    print(run, "full grid:", int(np.prod([len(v) for v in full_values[run].values()])), "models")
PICK = {  # indices into the full-grid values
    "laplace": {"m0": [0, 3, 6, 9, 11, 13], "eta": [0, 2, 4, 6, 8], "beta_age": [0, 1, 2], "theta_rel": [0, 1, 2], "f_C": [0, 1, 2],
                "m_bc": [0, 2, 4], "tau_main": [0, 3, 4, 5, 6], "alpha": [0, 1, 2]},
    "calzetti": {"E_BV_lines": [0, 4, 8, 12, 16, 19], "E_BV_factor": [0, 2, 4, 6], "powerlaw_slope": [0, 5, 10, 15, 20, 24],
                 "uv_bump_amplitude": [0, 2, 4, 6], "tau_main": [0, 3, 4, 5, 6], "alpha": [0, 1, 2]},
}
reduced = {run: {p: [full_values[run][p][i] for i in idx] for p, idx in picks.items()} for run, picks in PICK.items()}
for run, grid in reduced.items():
    print(run, "reduced grid:", int(np.prod([len(v) for v in grid.values()])), "models")
    print({p: [round(x, 3) + 0.0 for x in v] for p, v in grid.items()})
# %% [markdown]
r"""
## 7.3 Run the reduced grids

Each run is written to a temporary folder. The configuration is made as usual, with `pcigale init` and `pcigale genconf`, and then the grid is written into `pcigale.ini`. The output of `pcigale run` is captured, so the notebook shows only the results. The runs use two cores, as the analysis did.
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
for run in MODULES:
    seconds = run_cigale(run, reduced[run], OUT / run)
    print(f"{run}: {int(np.prod([len(v) for v in reduced[run].values()]))} models in {seconds:.0f} s with {CORES} cores")
# %% [markdown]
r"""
## 7.4 Reduced and full grid: the posteriors

The $\chi^2$ of each model gives its weight $e^{-\chi^2/2}$. The posterior weight of a grid value is the sum of the weights of the models with that value. The reduced runs give these weights from their output folders. The full-grid weights are stored in `ngc628_full_grid.json`, written from the full CIGALE runs. The table prints the posterior mean and spread, the spread of the grid (the prior), their ratio, and the weight at the two ends of the grid.
"""
# %%
LOG = {"m0", "theta_rel", "m_bc"}  # log-spaced parameters: mean and spread in log10, as in the analysis


def posterior_from_run(folder, free):
    """The posterior weight of each grid value of each free parameter, from one CIGALE output folder."""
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
    """Posterior mean and spread, the spread of the grid, their ratio, and the weight at the two ends of the grid."""
    x = np.log10(grid) if name in LOG else grid
    mean = np.sum(weight * x)
    sd = np.sqrt(np.sum(weight * (x - mean) ** 2))
    prior_sd = x.std()
    return mean, sd, prior_sd, sd / prior_sd, weight[0], weight[-1]


def table(label, marginal):
    print(f"{label}: posterior mean, posterior sd, prior sd, sd ratio, weight at lowest and highest value")
    for name, (grid, weight) in marginal.items():
        if name in ("tau_main", "alpha"):
            continue
        mean, sd, prior_sd, ratio, low, high = summarize(name, grid, weight)
        print(f"  {('log10 ' + name) if name in LOG else name:18s} {mean:8.3g} {sd:8.2g} {prior_sd:8.2g} {ratio:6.2f}   {low:.2f} / {high:.2f}")


FULL_KEYS = {"sfh.tau_main": "tau_main", "dale2014.alpha": "alpha"}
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
The Laplace dust model gives the same picture with both grids. The ratios of posterior to prior spread agree, 0.41 for log10 $m_0$ in both and 0.89 against 0.91 for $\eta$. The means move by about a quarter of a posterior width, from $-1.61$ to $-1.69$ for log10 $m_0$. The reduced $\chi^2$ is higher in both runs, 0.74 against 0.71 and 0.85 against 0.78. The best model of a subset of the grid cannot fit better than the best model of the full grid.

The modified Calzetti law shows where the coarse grid misleads. Its six values of `E_BV_lines` leave one value near the posterior, 0.22, so the reduced posterior sits on that value. Its spread of 0.004 comes from the spacing of the grid, not from a tighter constraint. `E_BV_factor` puts 0.98 of its weight on its lowest value, against 0.24 in the full grid. The bump amplitude moves from 2.67 to 3.12 and has 0.45 of its weight at its highest value. Use the full-grid numbers for statements about the data.
"""
# %% [markdown]
r"""
## 7.5 The best fits

The figure shows the best-fit SED of each full-grid run against the photometry. Figure 9 of the paper (Example Fit of NGC 628 with CIGALE) shows the full-grid fit of this galaxy. The residual panel gives the data minus the model, in units of the uncertainty of each band. A positive residual means the data lie above the model.
"""
# %%
sed = Table.read(DATA / "ngc628_full_grid_sed.ecsv")
SURVEYS = [("GALEX", 0.17), ("SDSS", 0.6), ("2MASS", 1.6), ("IRAC", 5.0), ("WISE, MIPS", 16.0), ("PACS", 110.0), ("SPIRE", 350.0)]
fig, (ax, rax) = plt.subplots(2, 1, figsize=(6.4, 4.9), sharex=True, gridspec_kw={"height_ratios": [2.6, 1]}, layout="constrained")
ax.errorbar(pivot_um, flux, total_error, fmt="o", color="k", ms=3.5, lw=0.8, label="photometry", zorder=5)
ax.plot(sed["wavelength_um"], sed["laplace_Fnu_mJy"], color=DARK, lw=1.4, label="Laplace dust model")
ax.plot(sed["wavelength_um"], sed["calzetti_Fnu_mJy"], color=ORANGE, lw=1.2, ls="--", label="modified Calzetti")
ax.set(xscale="log", yscale="log", xlim=(0.09, 1000), ylim=(1, 3e5), ylabel="flux density [mJy]")
ax.legend(loc="lower right")
for name, x in SURVEYS:
    ax.text(x, 2e5, name, ha="center", va="center")
ax.text(0.98, 0.95, "(a)", transform=ax.transAxes, ha="right", va="top")
rax.axhline(0, color="k", lw=0.6)
rax.axhline(1, color="0.4", lw=0.7, ls=":")
rax.axhline(-1, color="0.4", lw=0.7, ls=":")
for run, marker, face, dx in (("laplace", "o", DARK, 1.0), ("calzetti", "s", "white", 1.06)):
    model = np.array([full[run]["best_fluxes_mJy"][band] for band in bands])
    rax.plot(pivot_um * dx, (flux - model) / total_error, marker, color=DARK if run == "laplace" else ORANGE, mfc=face,
             mew=1.2, ms=4, lw=0)
rax.set(xscale="log", ylim=(-4, 4), xlim=(0.09, 1000), ylabel="(data - model) / uncertainty", xlabel=r"wavelength [$\mu$m]")
rax.text(0.98, 0.9, "(b)", transform=rax.transAxes, ha="right", va="top")
plt.show()
# %% [markdown]
r"""
Every band except WISE W3 lies within 1.5 uncertainties of both models. W3 lies 2.5 uncertainties below both, which is the largest residual of either fit. The two models differ by about 1 uncertainty at most, in the far UV, and the per-band differences are printed below. Both $\chi^2$ values are below 1 because the 10% term enlarges the uncertainties. The photometry does not separate the two dust models, and this notebook prefers neither.

Between 0.10 and 0.13 µm the step-to-step rms of $\ln F_\nu$ is 0.15 for the unattenuated stellar light of the BC03 spectra and 0.007 for the Laplace transmission at one age. The wiggles in the Laplace line therefore come from the stellar spectrum before any dust is applied, and the notebook does not smooth them.
"""
# %%
diff = (np.array([full["laplace"]["best_fluxes_mJy"][b] for b in bands]) - np.array([full["calzetti"]["best_fluxes_mJy"][b] for b in bands])) / total_error
for band, d in zip(bands, diff):
    print(f"{band:24s} Laplace minus Calzetti model: {d:+.2f} uncertainties")
print(f"largest difference: {bands[int(np.argmax(np.abs(diff)))]}, {np.abs(diff).max():.2f} uncertainties")
# %% [markdown]
r"""
## 7.6 The attenuation curves

Panel (a) is the attenuation in magnitudes, $A_\lambda$, of the stellar light, young and old, without the nebular lines and continuum. This is the quantity that the photometry constrains. Panel (b) divides it by the attenuation at V, $A_\lambda/A_V$, which gives the normalized attenuation curve. The bands are the 16% to 84% ranges of the posterior. The dotted line in panel (b) is the extinction curve of the Milky Way grains with the default $f_C$. It is a reference shape, not a fit.

The y axis of panel (a) is linear. At the FUV band the two models differ by 0.27 mag, 1.20 against 1.47 mag, and a linear axis shows that difference directly. A logarithmic axis compresses it. The ratio in panel (b) is large in the far UV because the stellar $A_V$ is small, about 0.10 mag in both runs. The ticks at the bottom mark the photometric bands. Between the ticks and beyond the outermost ones, the curves are the models' extrapolations.
"""
# %%
curves = Table.read(DATA / "ngc628_full_grid_curves.ecsv")
wl = np.asarray(curves["wavelength_um"])
STYLE = [("laplace", DARK, LIGHT, "-", "Laplace dust model"), ("calzetti", ORANGE, "#fdd0a2", "--", "modified Calzetti")]
fig, (abs_ax, ax) = plt.subplots(1, 2, figsize=(7.0, 3.6), layout="constrained")
for run, color, band_color, ls, label in STYLE:
    for panel, key in ((abs_ax, "A"), (ax, "A_over_AV")):
        panel.fill_between(wl, curves[f"{run}_{key}_p16"], curves[f"{run}_{key}_p84"], color=band_color, lw=0)
        panel.plot(wl, curves[f"{run}_{key}_p50"], color=color, ls=ls, lw=1.6, label=label)
ax.plot(wl, extinction_curve(load_wd01("MW"), wl * 1e4, f_C=FIDUCIAL.f_C), color="0.3", ls=":", lw=1.4, label="Milky Way grains, extinction curve")
abs_ax.set(ylabel=r"$A_\lambda$ [mag]", ylim=(0, 4.5))
ax.set(ylabel=r"$A_\lambda/A_V$", ylim=(0.05, 60), yscale="log")
ticks = [0.1, 0.2, 0.5, 1, 2]
for panel, tag in ((abs_ax, "(a)"), (ax, "(b)")):
    panel.set(xscale="log", xlim=(0.1, 2.0), xlabel=r"wavelength [$\mu$m]")
    panel.set_xticks(ticks, [str(t) for t in ticks])
    panel.xaxis.set_minor_formatter(NullFormatter())
    panel.plot(pivot_um[(pivot_um > 0.1) & (pivot_um < 2)], np.full(np.sum((pivot_um > 0.1) & (pivot_um < 2)), 0.03), "|", color="k",
               ms=7, transform=panel.get_xaxis_transform(), clip_on=False)
    panel.text(0.97, 0.96, tag, transform=panel.transAxes, ha="right", va="top")
abs_ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.85), fontsize=8)
ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.9), fontsize=8)
plt.show()
# %%
fuv = pivot_um[0]  # the GALEX FUV band, the shortest band of the photometry
for run in ("laplace", "calzetti"):
    print(f"{run}: stellar A_lambda at the FUV band ({fuv:.3f} um) {float(np.interp(fuv, wl, curves[run + '_A_p50'])):.2f} mag "
          f"[{float(np.interp(fuv, wl, curves[run + '_A_p16'])):.2f}, {float(np.interp(fuv, wl, curves[run + '_A_p84'])):.2f}]; "
          f"CIGALE FUV attenuation {full[run]['bayes']['attenuation.galex.FUV'][0]:.3f} +- {full[run]['bayes']['attenuation.galex.FUV'][1]:.3f} mag "
          f"; CIGALE V band {full[run]['bayes']['attenuation.generic.bessell.V'][0]:.3f} mag")
# %% [markdown]
r"""
Both attenuation curves equal 1 at 0.55 µm by definition. At the FUV band the stellar attenuation is about 1.2 mag for the Laplace dust model and 1.5 mag for the modified Calzetti law. The CIGALE FUV value is the attenuation that the fit reports for the GALEX FUV filter. It is the number that the photometry constrains directly, and for the Laplace dust model it lies 0.04 mag above the stellar value. The modified Calzetti attenuation curve shows the 2175 Å bump, and the Laplace attenuation curve has a broad shoulder near the bump wavelength.
"""
# %% [markdown]
r"""
## 7.7 What the photometry constrains

Each panel shows one free parameter of the Laplace dust model. The posterior is the weight of each grid value, drawn as a dot with a line down to zero. The dashed line is the prior, which gives each grid value the same weight. A posterior that is much narrower than the prior says the photometry constrains the parameter. A posterior that stays near the dashed line does not.

Each row has its own scale, and the sums of the weights are checked to equal 1.
"""
# %%
LABELS = {"m0": r"column at 1 Gyr, $\log m_0$", "eta": r"scattering index, $\eta$", "beta_age": r"age slope, $\beta_{\rm age}$",
          "theta_rel": r"relative width, $\log(\theta_0/m_0)$", "f_C": r"small carbonaceous grains, $f_C$", "m_bc": r"birth-cloud column, $\log m_{\rm bc}$"}
PANELS = list(LABELS)
for name in PANELS:
    assert abs(posterior["laplace"]["full"][name][1].sum() - 1) < 1e-6, name
fig, axes = plt.subplots(2, 3, figsize=(6.8, 5.0), layout="constrained")
for row in range(2):
    names = PANELS[3 * row: 3 * row + 3]
    top = 1.2 * max(posterior["laplace"]["full"][name][1].max() for name in names)
    for ax, name in zip(axes[row], names):
        kind, lo, hi = RECOMMENDED_RANGES[name]
        margin = 0.04 * (hi - lo)
        grid, weight = posterior["laplace"]["full"][name]
        x = np.log10(grid) if name in LOG else grid
        ax.hlines(1 / len(grid), x[0], x[-1], colors="k", linestyles="--", lw=1.1, label="prior: equal mass per grid value")
        ax.vlines(x, 0, weight, color=DARK, lw=1.0)
        ax.plot(x, weight, "o", color=DARK, ms=4, label="posterior")
        ax.set(xlim=(lo - margin, hi + margin), ylim=(0, top), xlabel=LABELS[name])
        if name == "m0":
            q95 = grid[np.searchsorted(np.cumsum(weight), 0.95)]
            ax.axvline(np.log10(q95), color="0.3", ls=":", lw=1.0)
            ax.text(np.log10(q95) + 0.05, 0.6 * top, f"95%: {q95:.3f}", ha="left", va="top")
        if ax is axes[row, 0]:
            ax.set_ylabel("posterior probability per grid value")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False)
plt.show()
# %%
from laplace_dust.grains import scattering_index  # noqa: E402
print(f"scattering index for the inclination of NGC 628 (7 deg): eta = {scattering_index(np.cos(np.radians(7.0))):.2f}")
# %%
def quantile(name, run, q):
    grid, weight = posterior[run]["full"][name]
    return grid[np.searchsorted(np.cumsum(weight), q)]


print("percentiles computed here from the stored full-grid marginals (results.md gives only means and sds):")
for name, run in (("m0", "laplace"), ("E_BV_lines", "calzetti"), ("powerlaw_slope", "calzetti")):
    print(f"{run} {name}: 16% {quantile(name, run, 0.16):.3g}, 50% {quantile(name, run, 0.5):.3g}, "
          f"84% {quantile(name, run, 0.84):.3g}, 95% {quantile(name, run, 0.95):.3g}")
A_FUV = full["laplace"]["bayes"]["attenuation.galex.FUV"]
print(f"Laplace dust model, full grid: A_FUV {A_FUV[0]:.3f} +- {A_FUV[1]:.3f} mag (Bayesian estimate)")
# %% [markdown]
r"""
The photometry constrains $m_0$, the diffuse dust at 1 Gyr, only from above. The posterior is largest at the lowest grid value, 0.01, which is the bottom of its recommended range, and it falls to almost zero by 0.2. The grid of $m_0$ is spaced evenly in the logarithm, so giving each value the same weight is a prior flat in $\log m_0$ from 0.01. For that prior, 95% of the posterior lies below 0.084 (V-band optical depth at 1 Gyr). The percentiles are computed in this notebook from the stored full-grid weights. Do not read the posterior mean of $m_0$ as a measurement.

This does not mean that no dust is measured. The total attenuation in the FUV is determined, $A_{\rm FUV} = 1.24 \pm 0.09$ mag (full grid, Bayesian estimate). In these fits the diffuse column is the part bounded from above. The birth-cloud column, $\log_{10} m_{\rm bc} = 0.46 \pm 0.43$, carries the attenuation of the youngest stars.

The scattering index $\eta$ (ratio 0.91), the age slope (0.99), the width of the young columns (1.00) and the small-grain fraction $f_C$ (0.96) stay close to their priors. The birth-cloud column $m_{\rm bc}$ (0.81) is somewhat narrower. The ratios are in the table of section 7.4.

For the modified Calzetti law the photometry narrows `E_BV_lines`, the extinction of the nebular lines (ratio 0.25), and the power-law slope (ratio 0.42). Both posteriors lie inside their grids, with the percentiles printed above, so the narrowing is not an edge effect. `E_BV_factor` (1.00) and the bump amplitude (0.96) are not narrowed.
"""
# %% [markdown]
r"""
## 7.8 Caveats

These are the limits of this demonstration. Each is listed once.

- The grids are coarse, and the best fits sit on some of their edges. The lowest value of $m_0$ holds 0.21 of the posterior weight, and the highest value of the bump amplitude holds 0.20. The best fits of the Laplace dust model lie on the edges $m_{\rm bc} = 0.4$, $\theta_{\rm rel} = 0.6$, $\beta_{\rm age} = 0.3$ and $f_C = 1$. The best fit of the Calzetti law has the bump at 4.5.
- The inclination is known, 7 degrees (Walter et al. 2008, Table 1), and the paper's relation $\eta(i) = 0.34 + 0.78\cos i$ gives $\eta$ of about 1.1 for it. A fit with a known inclination could use a narrower range of $\eta$ around that value. This fit keeps the full range from 0 to 1.6, as it would for an unknown inclination.
- The Dale et al. (2014) $\alpha$ sits on 2.5, with a posterior width of 0.013 on a grid step of 0.5. The value reflects the grid.
- CIGALE keeps the uncertainty of the mass, SFR and dust luminosity above 5% (`pcigale/managers/results.py`). The star formation history is delayed-$\tau$ with an age of 10 Gyr, no burst and solar metallicity, and the uncertainties do not include that choice.
- The SPIRE bands are the CIGALE filters PSW, PMW and PLW, without color corrections.
- The energy balance: the attenuation along our line of sight and the infrared emission in all directions are equal only on average.
"""
