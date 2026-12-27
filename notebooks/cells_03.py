# %% [markdown]
r"""
# 3. Use the Laplace dust model in CIGALE

[CIGALE](https://cigale.lam.fr) fits photometry with a grid of models. You list a few values for each parameter, it computes every combination, and it returns the mean
and the uncertainty of each property from the $\chi^2$ of all models. This notebook adds the Laplace dust model to CIGALE as one more attenuation module and
then runs CIGALE in the usual way: `pcigale.ini`, `pcigale run`, `results.fits`.

You need CIGALE installed (tested with version 2025.1) and `pip install laplace-dust` in the same environment.
"""
# %%
import shutil
from pathlib import Path

import configobj
import matplotlib.pyplot as plt
import numpy as np
import pcigale
from astropy.table import Table
from IPython.display import Image, display
from pcigale.sed import SED
from pcigale.sed_modules import get_module

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3, "legend.frameon": False})
# %% [markdown]
r"""
## 3.1 Install the module

A CIGALE module is one Python file. Copy `dustatt_laplace.py` from this repository next to the other modules.
"""
# %%
shutil.copy("../cigale/dustatt_laplace.py", Path(pcigale.__file__).parent / "sed_modules")
print("copied")
# %% [markdown]
r"""
### What the module does

The usual CIGALE attenuation modules multiply two spectra, the young and the old stars, by one curve each. In the Laplace dust model each stellar age has its own transmission, so the module

1. takes the star formation history from the SED and the BC03 spectra from the CIGALE database,
2. sums them in about 60 age bins,
3. multiplies each bin by `transmission_by_age` from the `laplace_dust` package,
4. attenuates the nebular emission with the transmission weighted by the ionizing photons, and
5. adds the absorbed energy to `dust.luminosity`, so that the dust emission module re-emits it.

It has seven parameters, with the fiducial values of the paper as defaults:

| parameter | meaning | suggestion for a grid |
|---|---|---|
| `m0` | amount of diffuse dust (V-band optical depth at 1 Gyr) | 8 or so values from 0.1 to 3. Takes the place of `Av_ISM` or `E_BV_lines` |
| `eta` | scattering, changes the UV slope | 0, 0.25, 0.5, 0.75, 1 |
| `m_bc` | amount of dust in the birth clouds | 3 to 5 values from 0.5 to 12, or fixed |
| `f_C` | strength of the 2175 Å bump | fixed, unless you have bands there |
| `beta_age`, `theta_rel`, `theta_bc_rel` | age slope and widths of the columns | fixed at the defaults |
"""
# %% [markdown]
r"""
## 3.2 One model

Modules can also be called from Python, which is a quick way to look at what the new one does.
"""
# %%
BASE = [("sfhdelayed", dict(tau_main=3000.0, age_main=10000)), ("bc03", dict(imf=1, metallicity=0.02)), ("nebular", dict(line_list=""))]


def model(attenuation, **parameters):
    sed = SED()
    for name, kwargs in [*BASE, (attenuation, parameters), ("dale2014", {})]:
        get_module(name, **kwargs).process(sed)
    return sed


fig, ax = plt.subplots(figsize=(7, 4))
for m0, color in zip((0.2, 0.6, 1.8), ("#9ecae1", "#4292c6", "#08306b")):
    sed = model("dustatt_laplace", m0=m0)
    wl = sed.wavelength_grid
    ax.loglog(wl / 1e3, wl * sed.luminosity, color=color, label=f"m0 = {m0}, $A_V$ = {sed.info['attenuation.generic.bessell.V']:.2f}")
ax.set(xlim=(0.1, 1000), ylim=(3e24, 1e27), xlabel=r"wavelength [$\mu$m]", ylabel=r"$\lambda L_\lambda$ [W] per M$_\odot$ formed"); ax.legend();
# %% [markdown]
r"""
More dust removes light in the UV and the same energy comes back in the infrared.

## 3.3 A catalog

CIGALE reads a table with a name, a redshift, and fluxes with errors in mJy. Here are 40 mock galaxies in 14 bands from GALEX to Herschel, made with random dust and SFH parameters
that do not lie on the grid used below. A second catalog has the same galaxies without the four Herschel bands. With your own catalog, start at the next step.
"""
# %%
BANDS = ["galex.FUV", "galex.NUV", *[f"sloan.sdss.{b}" for b in "ugriz"], "2mass.J", "2mass.H", "2mass.Ks",
         "herschel.pacs.green", "herschel.pacs.red", "herschel.spire.PSW", "herschel.spire.PMW"]
rng = np.random.default_rng(3)
catalog, truth = [], []
for i in range(40):
    tau, m0, eta = rng.uniform(1500, 8000), 10 ** rng.uniform(-0.7, 0.3), rng.uniform(0.15, 0.85)
    m_bc, mass = 10 ** rng.uniform(0, 0.9), 10 ** rng.uniform(9.8, 10.8)
    sed = SED()
    for name, kwargs in [("sfhdelayed", dict(tau_main=tau, age_main=10000)), *BASE[1:], ("dustatt_laplace", dict(m0=m0, eta=eta, m_bc=m_bc, f_C=0.1)),
                         ("dale2014", {}), ("redshifting", dict(redshift=0.05))]:
        get_module(name, **kwargs).process(sed)
    flux = mass * np.array([sed.compute_fnu(band) for band in BANDS])
    error = flux * np.where([band.startswith("herschel") for band in BANDS], 0.10, 0.05)
    catalog.append([f"mock{i:02d}", 0.05, *np.column_stack([rng.normal(flux, error), error]).ravel()])
    truth.append([np.log10(mass * sed.info["stellar.m_star"]), np.log10(mass * sed.info["sfh.sfr100Myrs"]), sed.info["attenuation.generic.bessell.V"], m0, eta, m_bc])
truth = np.array(truth)
columns = ["id", "redshift", *[c for band in BANDS for c in (band, band + "_err")]]
with_ir = Table(rows=catalog, names=columns)
without_ir = with_ir[[c for c in columns if not c.startswith("herschel")]]
RUNS = {"with_ir": with_ir, "without_ir": without_ir}                  # one folder per run
for folder, table in RUNS.items():
    Path(folder).mkdir(exist_ok=True)
    table.write(f"{folder}/galaxies.txt", format="ascii.commented_header", overwrite=True)
# %% [markdown]
r"""
## 3.4 Set up CIGALE

The usual three commands are `pcigale init`, `pcigale genconf` and `pcigale run`. You normally edit `pcigale.ini` in a text editor between them. The cells below make the same edits from Python.
"""
# %%
for folder in RUNS:
    !cd {folder} && pcigale init > /dev/null
    ini = configobj.ConfigObj(f"{folder}/pcigale.ini", encoding="utf8", write_empty_values=True)
    ini["data_file"] = "galaxies.txt"
    ini["sed_modules"] = ["sfhdelayed", "bc03", "nebular", "dustatt_laplace", "dale2014", "redshifting"]     # the new module replaces dustatt_modified_*
    ini["analysis_method"] = "pdf_analysis"
    ini["cores"] = 4
    ini.write()
    !cd {folder} && pcigale genconf > /dev/null
# %% [markdown]
r"""
`pcigale.ini` now has a section `[[dustatt_laplace]]` next to the others. Give each parameter the values of the grid.
"""
# %%
for folder in RUNS:
    ini = configobj.ConfigObj(f"{folder}/pcigale.ini", encoding="utf8", write_empty_values=True)
    modules = ini["sed_modules_params"]
    modules["sfhdelayed"]["tau_main"] = [1000, 1500, 2000, 2500, 3000, 4000, 5000, 6500, 8000, 10000]
    modules["sfhdelayed"]["age_main"] = 10000
    modules["bc03"]["imf"] = 1
    modules["dustatt_laplace"]["m0"] = [0.10, 0.14, 0.18, 0.22, 0.27, 0.33, 0.40, 0.48, 0.58, 0.70, 0.85, 1.0, 1.2, 1.45, 1.75, 2.1, 2.5]
    modules["dustatt_laplace"]["eta"] = [0.0, 0.25, 0.5, 0.75, 1.0]
    modules["dustatt_laplace"]["m_bc"] = [1.0, 3.0, 9.0]
    modules["dustatt_laplace"]["f_C"] = 0.1
    modules["dale2014"]["alpha"] = [1.5, 2.0, 2.5]
    ini["analysis_params"]["variables"] = ["stellar.m_star", "sfh.sfr100Myrs", "attenuation.generic.bessell.V", "attenuation.m0", "attenuation.eta", "attenuation.m_bc"]
    ini["analysis_params"]["save_best_sed"] = True
    ini.write()
print("".join(line for line in open("with_ir/pcigale.ini") if line.strip() and not line.strip().startswith("#")).split("[[dustatt_laplace]]")[1].split("[[")[0])
# %% [markdown]
r"""
## 3.5 Run it
"""
# %%
for folder in RUNS:
    print(folder)
    !cd {folder} && pcigale run | grep -E "Number of models|Total duration"
    !cd {folder} && pcigale-plots sed --format png --xrange 0.1:600 > /dev/null
# %% [markdown]
r"""
## 3.6 The fit of one galaxy

`pcigale-plots sed` draws the best model of every galaxy. Here is one of them, fitted with and without the infrared bands. The dashed blue line is the starlight before dust and the black line is the full model. The light missing between
them in the UV and optical is the red dust emission in the infrared. The lower panel shows the residuals.
"""
# %%
results = {folder: Table.read(f"{folder}/out/results.fits") for folder in RUNS}


def summary(folder, i):
    row = results[folder][i]
    print(f"{row['id']}, {folder}: reduced chi^2 of the best model = {row['best.reduced_chi_square']:.2f}")
    for name, label in {"stellar.m_star": "stellar mass [Msun]", "sfh.sfr100Myrs": "SFR, 100 Myr [Msun/yr]", "attenuation.generic.bessell.V": "A_V [mag]",
                        "attenuation.m0": "m0", "attenuation.eta": "eta", "attenuation.m_bc": "m_bc"}.items():
        print(f"  {label:24s} {row['bayes.' + name]:10.3g} +- {row['bayes.' + name + '_err']:.2g}")


for folder in RUNS:
    summary(folder, 6)
    display(Image(f"{folder}/out/mock06_best_model.png", width=720))
# %% [markdown]
r"""
The $\chi^2$ values are below 1 because CIGALE adds 10% of the flux to every error by default (`additionalerror` in `pcigale.ini`).

Without the infrared bands CIGALE still predicts the dust emission, from the light that the dust absorbed, but nothing checks it. The error bars on the SFR and $A_V$ are
larger.

### The attenuation curve

The best model is also saved as a table with every component, so the attenuation curve of each galaxy is the ratio of the starlight with and without dust. The dust parameters are not the only
reason that the curves differ: the star formation history matters as well (notebook 1).
"""
# %%
def calzetti(um):
    '''The Calzetti et al. (2000) curve divided by its value at 0.55 um.'''
    def k(um):
        return np.where(um < 0.63, 2.659 * (-2.156 + 1.509 / um - 0.198 / um**2 + 0.011 / um**3), 2.659 * (-1.857 + 1.040 / um)) + 4.05
    return k(um) / k(0.55)


fig, ax = plt.subplots(figsize=(6.4, 4))
for i, color, ls in zip((0, 2, 6), ("#9ecae1", "#4292c6", "#08306b"), ("-.", "--", "-")):
    best = Table.read(f"with_ir/out/mock{i:02d}_best_model.fits")
    um = np.array(best["wavelength"]) / 1e3 / 1.05                                     # rest frame [um], z = 0.05
    before = np.array(best["stellar.young"]) + np.array(best["stellar.old"])
    after = before + np.array(best["attenuation.stellar.young"]) + np.array(best["attenuation.stellar.old"])
    use = (um > 0.125) & (um < 1.0)
    A = -2.5 * np.log10(after[use] / before[use])
    A_V = np.interp(0.55, um[use], A)
    ax.plot(1 / um[use], A / A_V, color=color, ls=ls, label=f"mock{i:02d}, $A_V$ = {A_V:.2f}")
one_over = np.linspace(1, 8, 200)
ax.plot(one_over, calzetti(1 / one_over), color="#e6550d", lw=1.2, label="Calzetti")
ax.set(xlabel=r"$1/\lambda$ [$\mu$m$^{-1}$]", ylabel=r"$A_\lambda/A_V$"); ax.legend();
# %% [markdown]
r"""
## 3.7 All galaxies, with and without the infrared

`out/results.fits` has the Bayesian estimate (`bayes.*`) and the best model (`best.*`) of every galaxy. The dust parameters are in the same table as the mass and the SFR.
"""
# %%
PANELS = [("stellar.m_star", r"log M$_*$ [M$_\odot$]", True), ("sfh.sfr100Myrs", r"log SFR [M$_\odot$/yr]", True), ("attenuation.generic.bessell.V", r"$A_V$ [mag]", False),
          ("attenuation.m0", r"$m_0$", False), ("attenuation.eta", r"$\eta$", False), ("attenuation.m_bc", r"$m_{\rm bc}$", False)]
fig, axes = plt.subplots(2, 3, figsize=(10, 6.6))
print(f"{'':32s}{'bias':>8s}{'scatter':>9s}{'error bar':>11s}")
for ax, (name, label, log), true in zip(axes.flat, PANELS, truth.T):
    for (folder, table), color, marker in zip(results.items(), ("#08306b", "#fd8d3c"), ("o", "s")):
        value, error = np.array(table["bayes." + name]), np.array(table["bayes." + name + "_err"])
        if log:
            value, error = np.log10(value), error / value / np.log(10)
        ax.errorbar(true, value, error, fmt=marker, color=color, ms=3.5, lw=0.8, alpha=0.8, label=folder.replace("_", " ").replace("ir", "IR"))
        print(f"{name:30s}{'  ' if folder == 'with_ir' else ' *'}{np.mean(value - true):8.3f}{np.std(value - true):9.3f}{np.mean(error):11.3f}")
    ends = [true.min(), true.max()]
    ax.plot(ends, ends, "k:", lw=1); ax.set(title=label, xlabel="true", ylabel="CIGALE")
axes[0, 0].legend(); plt.tight_layout()
print("* without the infrared bands. Masses and SFRs are in dex.")
# %% [markdown]
r"""
**Bias.** The mass, the SFR, $A_V$ and $m_0$ are recovered with almost no bias, with or without the infrared: the mean offset is about 0.01 dex in mass and SFR and 0.03 mag or less in $A_V$.

**Precision.** This is what the infrared adds. It measures the energy that the dust absorbed, and the error bars on the SFR, $A_V$ and $m_0$ become two to four times smaller.

**What photometry cannot measure.** $\eta$ has error bars almost as wide as its prior, and $m_{\rm bc}$ simply returns the middle of the grid, whatever its true value. The infrared does not help with either. For a large
catalog, fix `m_bc` and save a factor of three in the number of models.

**Error bars and the grid.** With the infrared, the scatter of the SFR is somewhat larger than the error bars. The data are then so precise that few models of the grid fit, so use closely spaced values of `tau_main` and `m0` when you
have infrared data.

The mock galaxies were made with the same model that fits them, so these numbers show what the data can constrain. They are not a test of the model against real galaxies.

## Limits of the module

- It works with the `bc03` stellar populations. Other SSP libraries need a small change where the module reads the database.
- The grain opacities of the package end at 3 µm. The module continues them as a power law, where the attenuation is already small.
- The Lyman continuum is not attenuated, as in the other CIGALE modules.
"""
