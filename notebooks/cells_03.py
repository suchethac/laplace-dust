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

CIGALE reads a table with a name, a redshift, and fluxes with errors in mJy. Here are 12 mock galaxies in 14 bands from GALEX to Herschel, made with random dust and SFH parameters
that do not lie on the grid used below. With your own catalog, start at the next step.
"""
# %%
BANDS = ["galex.FUV", "galex.NUV", *[f"sloan.sdss.{b}" for b in "ugriz"], "2mass.J", "2mass.H", "2mass.Ks",
         "herschel.pacs.green", "herschel.pacs.red", "herschel.spire.PSW", "herschel.spire.PMW"]
rng = np.random.default_rng(3)
catalog, truth = [], []
for i in range(12):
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
Table(rows=catalog, names=columns).write("galaxies.txt", format="ascii.commented_header", overwrite=True)
# %% [markdown]
r"""
## 3.4 Set up CIGALE

The usual three commands are `pcigale init`, `pcigale genconf` and `pcigale run`. You normally edit `pcigale.ini` in a text editor between them. The cells below make the same edits from Python.
"""
# %%
!pcigale init > /dev/null
ini = configobj.ConfigObj("pcigale.ini", encoding="utf8", write_empty_values=True)
ini["data_file"] = "galaxies.txt"
ini["sed_modules"] = ["sfhdelayed", "bc03", "nebular", "dustatt_laplace", "dale2014", "redshifting"]     # the new module takes the place of dustatt_modified_*
ini["analysis_method"] = "pdf_analysis"
ini["cores"] = 4
ini.write()
!pcigale genconf > /dev/null
# %% [markdown]
r"""
`pcigale.ini` now has a section `[[dustatt_laplace]]` next to the others. Give each parameter the values of the grid.
"""
# %%
ini = configobj.ConfigObj("pcigale.ini", encoding="utf8", write_empty_values=True)
modules = ini["sed_modules_params"]
modules["sfhdelayed"]["tau_main"] = [1000, 2000, 3000, 4000, 6000, 9000]
modules["sfhdelayed"]["age_main"] = 10000
modules["bc03"]["imf"] = 1
modules["dustatt_laplace"]["m0"] = [0.1, 0.2, 0.3, 0.45, 0.65, 0.9, 1.3, 1.9, 2.7]
modules["dustatt_laplace"]["eta"] = [0.0, 0.25, 0.5, 0.75, 1.0]
modules["dustatt_laplace"]["m_bc"] = [0.5, 1.5, 3.0, 6.0, 12.0]
modules["dustatt_laplace"]["f_C"] = 0.1
modules["dale2014"]["alpha"] = [1.5, 2.0, 2.5]
ini["analysis_params"]["variables"] = ["stellar.m_star", "sfh.sfr100Myrs", "attenuation.generic.bessell.V", "attenuation.m0", "attenuation.eta", "attenuation.m_bc"]
ini["analysis_params"]["save_best_sed"] = True
ini.write()
print("".join(line for line in open("pcigale.ini") if line.strip() and not line.strip().startswith("#")).split("[[dustatt_laplace]]")[1].split("[[")[0])
# %% [markdown]
r"""
## 3.5 Run it
"""
# %%
!pcigale run | grep -E "Number of models|Total duration"
!pcigale-plots sed > /dev/null
# %% [markdown]
r"""
## 3.6 Results

`out/results.fits` has the Bayesian estimate (`bayes.*`) and the best model (`best.*`) of every galaxy, and `pcigale-plots sed` draws the best fits. The dust parameters are
in the same table as the mass and the SFR.
"""
# %%
results = Table.read("out/results.fits")
PANELS = [("stellar.m_star", r"log M$_*$ [M$_\odot$]", True), ("sfh.sfr100Myrs", r"log SFR [M$_\odot$/yr]", True), ("attenuation.generic.bessell.V", r"$A_V$ [mag]", False),
          ("attenuation.m0", r"$m_0$", False), ("attenuation.eta", r"$\eta$", False), ("attenuation.m_bc", r"$m_{\rm bc}$", False)]
fig, axes = plt.subplots(2, 3, figsize=(10, 6.4))
for ax, (name, label, log), true in zip(axes.flat, PANELS, truth.T):
    value, error = np.array(results["bayes." + name]), np.array(results["bayes." + name + "_err"])
    if log:
        value, error = np.log10(value), error / value / np.log(10)
    ax.errorbar(true, value, error, fmt="o", color="#08306b", ms=4, capsize=2)
    ends = [min(true.min(), (value - error).min()), max(true.max(), (value + error).max())]
    ax.plot(ends, ends, "k:", lw=1); ax.set(title=label, xlabel="true", ylabel="CIGALE")
plt.tight_layout();
# %% [markdown]
r"""
The mass, the SFR, $A_V$ and $m_0$ are recovered well, helped by the far-infrared bands, which measure the absorbed energy. $\eta$ is only loosely constrained, and $m_{\rm bc}$ hardly at all: its
error bars are as wide as the grid. For a large catalog, fix `m_bc` and save a factor of five in the number of models.

## Limits of the module

- It works with the `bc03` stellar populations. Other SSP libraries need a small change where the module reads the database.
- The grain opacities of the package end at 3 µm. The module continues them as a power law, where the attenuation is already small.
- The Lyman continuum is not attenuated, as in the other CIGALE modules.
"""
