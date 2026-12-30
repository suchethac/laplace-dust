# %% [markdown]
r"""
# 4. Use the Laplace dust model in CIGALE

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
import scienceplots  # noqa: F401  (the plotting style)
from astropy.table import Table
from IPython.display import Image, display
from pcigale.data import SimpleDatabase
from pcigale.sed import SED
from pcigale.sed_modules import get_module

plt.style.use(["science", "no-latex"])
plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "legend.frameon": False})
# %% [markdown]
r"""
## 4.1 Install the module

A CIGALE module is one Python file. Copy `dustatt_laplace.py` from this repository next to the other modules.
"""
# %%
shutil.copy("../sed_codes/dustatt_laplace.py", Path(pcigale.__file__).parent / "sed_modules")
print("copied")
# %% [markdown]
r"""
### What the module does

The usual CIGALE attenuation modules multiply two spectra, the young and the old stars, by one curve each. In the Laplace dust model each stellar age has its own transmission, so the module

1. takes the star formation history from the SED and the BC03 spectra from the CIGALE database,
2. sums them in about 60 age bins,
3. multiplies each bin by `transmission_by_age` from the `laplace_dust` package,
4. attenuates the nebular emission with the transmission weighted by the ionizing photons, and
5. adds the absorbed energy to `dust.luminosity`, so that the dust emission module re-emits it. Scattered light does not heat the dust, so this step uses the absorption opacity.

It has seven parameters. The ranges are those that the paper recommends for one galaxy (its Table 3). The defaults are in `laplace_dust.FIDUCIAL`, and `pcigale genconf` writes them in `pcigale.ini`:

| parameter | meaning | range | suggestion for a grid |
|---|---|---|---|
| `m0` | amount of diffuse dust (V-band optical depth at 1 Gyr) | 0.01 to 10 | always free. 12 or so values from 0.1 to 2.5, and wider for very little or very much dust. Takes the place of `Av_ISM` or `E_BV_lines` |
| `eta` | scattering, changes the UV slope | 0 to 1.6 | 0.2, 0.6, 1.0, 1.4 |
| `beta_age` | age slope of the diffuse columns | 0 to 0.3 | 0.05, 0.15, 0.25 |
| `theta_rel` | width of the young stars' diffuse columns | 0.6 to 5.5 | 0.87, 1.8, 3.8 |
| `f_C` | strength of the 2175 Å bump | 0 to 1 | held at the default for photometry, else 0.05, 0.35, 0.65, 0.95 |
| `m_bc` | amount of dust in the birth clouds | 0.4 to 14 | held at the default without Balmer lines, else 0.7, 2.4, 7.7 |
| `theta_bc_rel` | width of the birth-cloud columns | 0.3 to 1.9 | held at the default without Balmer lines, else 0.48, 1.2 |

A grid is a prior: CIGALE gives every value of the list the same weight. The paper recommends flat priors over these ranges, in the logarithm for `m0`, `theta_rel`, `m_bc` and `theta_bc_rel`. Apart from `m0`, the values above are spread evenly over each range in that sense.

With broadband photometry, free `m0`, `beta_age`, `theta_rel` and `eta`, even if your data do not constrain all of them, and hold the others at their defaults. A faster option frees only `m0`, `beta_age` and `theta_rel`. Free the birth-cloud parameters if you have Balmer lines, and `f_C` if you have
a spectrum that constrains the 2175 Å bump. Section 4.8 tests this choice.
"""
# %% [markdown]
r"""
## 4.2 One model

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
ax.set(xlim=(0.1, 1000), ylim=(1e24, 2e27), xlabel=r"wavelength [$\mu$m]", ylabel=r"$\lambda L_\lambda$ [W] per M$_\odot$ formed"); ax.legend();
# %% [markdown]
r"""
More dust removes light in the UV, and the part that is absorbed comes back in the infrared.

## 4.3 A catalog

CIGALE reads a table with a name, a redshift, and fluxes with errors in mJy. Here are 40 mock galaxies in 14 bands from GALEX to Herschel, made with random values of $\tau$, `m0`, `eta` and `m_bc`
that do not lie on the grid used below. The other four dust parameters (`beta_age`, `theta_rel`, `theta_bc_rel` and `f_C`) have their default values, which section 4.4 prints. A second catalog has the same galaxies without the four Herschel bands. With your own catalog, start at the next step.
"""
# %%
BANDS = ["galex.FUV", "galex.NUV", *[f"sloan.sdss.{b}" for b in "ugriz"], "2mass.J", "2mass.H", "2mass.Ks",
         "herschel.pacs.green", "herschel.pacs.red", "herschel.spire.PSW", "herschel.spire.PMW"]
rng = np.random.default_rng(3)
catalog, truth = [], []
for i in range(40):
    tau, m0, eta = rng.uniform(1500, 8000), 10 ** rng.uniform(-0.7, 0.3), rng.uniform(0.1, 1.5)
    m_bc, mass = 10 ** rng.uniform(0, 0.9), 10 ** rng.uniform(9.8, 10.8)
    sed = SED()
    for name, kwargs in [("sfhdelayed", dict(tau_main=tau, age_main=10000)), *BASE[1:], ("dustatt_laplace", dict(m0=m0, eta=eta, m_bc=m_bc)),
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
## 4.4 Set up CIGALE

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
`pcigale.ini` now has a section `[[dustatt_laplace]]` next to the others. Give each parameter the values of the grid. This first example is small: it frees `m0`, `eta` and `m_bc`. The other dust parameters keep their defaults,
which are the true values of these mock galaxies. You do not know them for real galaxies, so choose the free parameters as in section 4.8. `m_bc` is free here to show what happens to a parameter that photometry does not measure.
"""
# %%
for folder in RUNS:
    ini = configobj.ConfigObj(f"{folder}/pcigale.ini", encoding="utf8", write_empty_values=True)
    modules = ini["sed_modules_params"]
    modules["sfhdelayed"]["tau_main"] = [1000, 1500, 2000, 2500, 3000, 4000, 5000, 6500, 8000, 10000]
    modules["sfhdelayed"]["age_main"] = 10000
    modules["bc03"]["imf"] = 1
    modules["dustatt_laplace"]["m0"] = [0.10, 0.14, 0.18, 0.22, 0.27, 0.33, 0.40, 0.48, 0.58, 0.70, 0.85, 1.0, 1.2, 1.45, 1.75, 2.1, 2.5]
    modules["dustatt_laplace"]["eta"] = [0.0, 0.4, 0.8, 1.2, 1.6]
    modules["dustatt_laplace"]["m_bc"] = [0.7, 2.4, 7.7]
    modules["dale2014"]["alpha"] = [1.5, 2.0, 2.5]
    ini["analysis_params"]["variables"] = ["stellar.m_star", "sfh.sfr100Myrs", "attenuation.generic.bessell.V", "attenuation.m0", "attenuation.eta", "attenuation.m_bc"]
    ini["analysis_params"]["bands"] = BANDS                            # also predict the infrared fluxes in the fit without them
    ini["analysis_params"]["save_best_sed"] = True
    ini.write()
print("".join(line for line in open("with_ir/pcigale.ini") if line.strip() and not line.strip().startswith("#")).split("[[dustatt_laplace]]")[1].split("[[")[0])
# %% [markdown]
r"""
## 4.5 Run it
"""
# %%
for folder in RUNS:
    print(folder)
    !cd {folder} && pcigale run | grep -E "Number of models|Total duration"
    !cd {folder} && pcigale-plots sed --format png --xrange 0.1:1000 --yrange 0.01:9000 > /dev/null
# %% [markdown]
r"""
## 4.6 The fit of one galaxy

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

### Six galaxies

The same information for six galaxies, from little dust to much dust, drawn from the saved best models. The blue area is the starlight that the dust removes from the line of sight. The orange area is the dust emission, powered by the part that is absorbed rather than scattered.
Emission lines are left out of the model curve. SFRs are in M$_\odot$/yr and masses in M$_\odot$.
"""
# %%
with SimpleDatabase("filters") as db:
    band_um = np.array([db.get(name=band).pivot for band in BANDS]) / 1e3          # pivot wavelength of each band [um]
flux = np.array([[row[band] for band in BANDS] for row in with_ir])                # the data [mJy]
flux_error = np.array([[row[band + "_err"] for band in BANDS] for row in with_ir])
infrared = np.array([band.startswith("herschel") for band in BANDS])


def best_model(folder, i):
    '''Observed wavelength [um], and in mJy: starlight before dust, starlight after dust, and dust emission.'''
    t = Table.read(f"{folder}/out/mock{i:02d}_best_model.fits")
    scale = np.array(t["Fnu"]) / np.array(t["L_lambda_total"])                     # from W/nm to mJy at each wavelength
    before = np.array(t["stellar.young"]) + np.array(t["stellar.old"])
    after = before + np.array(t["attenuation.stellar.young"]) + np.array(t["attenuation.stellar.old"])
    return np.array(t["wavelength"]) / 1e3, before * scale, after * scale, np.array(t["dust"]) * scale


def values(folder, i):
    row = results[folder][i]
    return (f"$A_V={row['bayes.attenuation.generic.bessell.V']:.2f}\\pm{row['bayes.attenuation.generic.bessell.V_err']:.2f}$\n"
            f"log SFR $={np.log10(row['bayes.sfh.sfr100Myrs']):.2f}$\n" rf"log M$_*={np.log10(row['bayes.stellar.m_star']):.1f}$")


fig, axes = plt.subplots(4, 3, figsize=(11, 7.6), sharex=True, gridspec_kw={"height_ratios": [3, 1, 3, 1], "hspace": 0.08, "wspace": 0.22})
for n, i in enumerate((0, 4, 16, 6, 26, 8)):                                       # from little dust to much dust
    ax, res = axes[2 * (n // 3), n % 3], axes[2 * (n // 3) + 1, n % 3]
    um, before, after, dust = best_model("with_ir", i)
    ax.fill_between(um, after, before, where=before > after, color="#c6dbef", label="light removed by dust")
    ax.fill_between(um, 1e-9, dust, color="#fdd0a2", label="dust emission")
    ax.plot(um, before, color="#2171b5", ls="--", lw=0.9, label="stars, before dust")
    ax.plot(um, after + dust, color="k", lw=1.1, label="best model")
    ax.errorbar(band_um, flux[i], flux_error[i], fmt="o", ms=4.5, color="#e6550d", mec="k", mew=0.5, capsize=2, zorder=5, label="data")
    ax.set(xscale="log", yscale="log", xlim=(0.12, 600), ylim=(0.4 * flux[i].min(), 6 * flux[i].max()))
    ax.text(0.04, 0.95, f"mock{i:02d}\n" + values("with_ir", i), transform=ax.transAxes, va="top", fontsize=9)
    model = np.array([results["with_ir"][i]["best." + band] for band in BANDS])
    res.errorbar(band_um, (flux[i] - model) / flux[i], flux_error[i] / flux[i], fmt="o", ms=3.5, color="#e6550d", mec="k", mew=0.4)
    res.axhline(0, color="k", lw=0.8); res.set(ylim=(-0.45, 0.45)); res.set_yticks([-0.3, 0, 0.3])
for ax in axes[:, 0]:
    ax.set_ylabel("residual" if ax in axes[1::2, 0] else r"$S_\nu$ [mJy]")
for ax in axes[-1]:
    ax.set_xlabel(r"observed wavelength [$\mu$m]")
axes[0, 0].legend(*[h[::1] for h in axes[0, 0].get_legend_handles_labels()], ncols=5, loc="lower left", bbox_to_anchor=(0, 1.02), fontsize=9);
# %% [markdown]
r"""
### Can the fit without the infrared predict it?

Without the infrared bands CIGALE still predicts the dust emission, from the light that the dust absorbed. The left panel compares the two fits of one galaxy. The best model without the infrared and the Bayesian estimate (blue bars) need not agree, because
many models fit the UV to near-infrared data equally well. The right panel compares the predicted and the observed flux at 160 µm for all 40 galaxies.
"""
# %%
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.22})
i = 6
for folder, color, ls, label in (("with_ir", "k", "-", "fit with the infrared"), ("without_ir", "#2171b5", "--", "fit without the infrared")):
    um, before, after, dust = best_model(folder, i)
    left.plot(um, after + dust, color=color, ls=ls, lw=1.2, label=label)
left.errorbar(band_um[~infrared], flux[i][~infrared], flux_error[i][~infrared], fmt="o", ms=5, color="#e6550d", mec="k", mew=0.5, capsize=2, label="data, in both fits")
left.errorbar(band_um[infrared], flux[i][infrared], flux_error[i][infrared], fmt="s", ms=5, color="w", mec="#e6550d", ecolor="#e6550d", mew=1.2, capsize=2, label="data, only in the fit with IR")
predicted = np.array([results["without_ir"][i]["bayes." + b] for b in np.array(BANDS)[infrared]])
predicted_error = np.array([results["without_ir"][i]["bayes." + b + "_err"] for b in np.array(BANDS)[infrared]])
left.errorbar(band_um[infrared] * 1.07, predicted, predicted_error, fmt="none", ecolor="#2171b5", elinewidth=5, alpha=0.4, label="predicted without IR")
left.set(xscale="log", yscale="log", xlim=(0.12, 600), ylim=(0.4 * flux[i].min(), 6 * flux[i].max()), xlabel=r"observed wavelength [$\mu$m]", ylabel=r"$S_\nu$ [mJy]")
left.legend(loc="upper left", fontsize=9)

band = "herschel.pacs.red"                                                         # 160 um, near the peak of the dust emission
seen, seen_error = np.array(with_ir[band]), np.array(with_ir[band + "_err"])
guess, guess_error = np.array(results["without_ir"]["bayes." + band]), np.array(results["without_ir"]["bayes." + band + "_err"])
right.errorbar(seen, guess, guess_error, seen_error, fmt="o", ms=4, color="#2171b5", mec="k", mew=0.4, lw=0.8)
ends = np.array([0.6 * seen.min(), 1.6 * seen.max()])
right.plot(ends, ends, "k:", lw=1)
right.set(xscale="log", yscale="log", xlim=ends, ylim=ends, xlabel=r"observed flux at 160 $\mu$m [mJy]", ylabel="predicted from the UV to near-IR [mJy]")
offset = np.log10(guess / seen)
print(f"predicted / observed flux at 160 um: mean offset {offset.mean():+.2f} dex, scatter {offset.std():.2f} dex, mean error bar {np.mean(guess_error / guess) / np.log(10):.2f} dex");
# %% [markdown]
r"""
The predictions follow the observed fluxes, but each one is uncertain by about 0.25 dex. The mock galaxies obey the same energy balance and the same dust model as the fit, so real galaxies will scatter more.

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
## 4.7 All galaxies, with and without the infrared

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
    ax.plot(ends, ends, "k:", lw=1); ax.set(xlabel=f"true {label}", ylabel=f"CIGALE {label}")
axes[0, 0].legend(); plt.tight_layout()
print("* without the infrared bands. Masses and SFRs are in dex.")
# %% [markdown]
r"""
**Bias.** The mass, the SFR and $A_V$ are recovered with almost no bias, with or without the infrared: the mean offset is less than 0.02 dex in mass and SFR and about 0.03 mag or less in $A_V$. `m0` is too low by 0.03 with the infrared and by 0.01 without it.

**Precision.** This is what the infrared adds. It measures the energy that the dust absorbed, and the error bars on the SFR, $A_V$ and $m_0$ become about two to four times smaller.

**What photometry cannot measure.** $m_{\rm bc}$ returns values near the middle of the grid, whatever its true value, and the infrared does not help. You can fix it at the default in fits to photometry.
This also saves a factor of three in the number of models. $\eta$ follows the true values, but its error bars are wide, about half to two thirds of the standard deviation of the grid values. This holds when the other dust parameters are known, as they are here.

**Error bars and the grid.** With the infrared, the scatter of the SFR is somewhat larger than the error bars. The data are then so precise that few models of the grid fit, so use closely spaced values of `tau_main` and `m0` when you
have infrared data.

The mock galaxies were made with the same model that fits them, so these numbers show what the data can constrain. They are not a test of the model against real galaxies.

## 4.8 Which dust parameters to free

A parameter that is held at its default makes the grid smaller. What does this cost if real galaxies differ from the defaults? Here are two new sets of 40 mock galaxies in which all seven parameters vary.
In both, `m0` is drawn from 0.2 to 2 and `eta` from 0.1 to 1.6. The other five differ:

- **calibrated:** drawn from the posterior of the paper's calibration of the fiducial model with galaxy populations (`load_posterior`), and `m_bc` also has its scatter between galaxies. The medians of that posterior (`laplace_dust.POSTERIOR`) are close to the default values, and `f_C` is 0.5 for all galaxies, as in the calibration.
- **wide:** drawn from 0 to 0.3 for `beta_age`, 0.5 to 5 for `theta_rel`, 0 to 0.6 for `f_C`, 1 to 10 for `m_bc` and 0.2 to 1.2 for `theta_bc_rel`.

Both sets have the infrared bands. Each galaxy is fitted four times, with different free parameters:

- **2 free:** `m0` and `eta`,
- **3 free:** `m0`, `beta_age` and `theta_rel`, the faster option of the paper,
- **4 free:** these three and `eta`, the choice that the paper recommends for photometry,
- **7 free:** all of them.
"""
# %%
from laplace_dust import FIDUCIAL, load_posterior

DUST = ["m0", "eta", "beta_age", "theta_rel", "f_C", "m_bc", "theta_bc_rel"]
LOG = ["m0", "theta_rel", "m_bc", "theta_bc_rel"]                                    # estimated in log10
PROPERTIES = {"stellar.m_star_log": "log mass", "sfh.sfr100Myrs_log": "log SFR", "attenuation.generic.bessell.V": "A_V"}
draws, rng = load_posterior(), np.random.default_rng(11)
catalog, true = [], []
for i in range(80):
    p = dict(m0=10 ** rng.uniform(-0.7, 0.3), eta=rng.uniform(0.1, 1.6))
    if i < 40:                                                                       # calibrated
        j = rng.integers(len(draws["m0"]))
        p |= {name: float(draws[name][j]) for name in ("beta_age", "theta_rel", "theta_bc_rel", "f_C")}
        p["m_bc"] = float(draws["m_bc"][j] * 10 ** rng.normal(0, draws["sigma_bc"][j]))
    else:                                                                            # wide
        p |= dict(beta_age=rng.uniform(0, 0.3), theta_rel=10 ** rng.uniform(-0.3, 0.7), theta_bc_rel=rng.uniform(0.2, 1.2), f_C=rng.uniform(0, 0.6), m_bc=10 ** rng.uniform(0, 1))
    mass, sed = 10 ** rng.uniform(9.8, 10.8), SED()
    for name, kwargs in [("sfhdelayed", dict(tau_main=rng.uniform(1500, 8000), age_main=10000)), *BASE[1:], ("dustatt_laplace", p), ("dale2014", {}), ("redshifting", dict(redshift=0.05))]:
        get_module(name, **kwargs).process(sed)
    flux = mass * np.array([sed.compute_fnu(band) for band in BANDS])
    error = flux * np.where(infrared, 0.10, 0.05)
    catalog.append([f"dust{i:02d}", 0.05, *np.column_stack([rng.normal(flux, error), error]).ravel()])
    true.append([np.log10(mass * sed.info["stellar.m_star"]), np.log10(mass * sed.info["sfh.sfr100Myrs"]), sed.info["attenuation.generic.bessell.V"], *[np.log10(p[k]) if k in LOG else p[k] for k in DUST]])
true = np.array(true)
# %% [markdown]
r"""
The fits share one `pcigale.ini` and differ only in the list of free dust parameters. A held parameter has its default value, `FIDUCIAL`.
The grids of the free parameters are those of the table in section 4.1, with two values each for the birth-cloud parameters. They cover the recommended ranges, not only the values of the mock galaxies.
The fit with seven free parameters uses coarser grids. The others keep the closely spaced `tau_main` and `m0` of section 4.4 and use six values of `eta` when it is free.
"""
# %%
GRID = {"m0": [0.10, 0.15, 0.21, 0.28, 0.37, 0.48, 0.62, 0.80, 1.05, 1.4, 1.85, 2.5], "eta": [0.2, 0.6, 1.0, 1.4], "beta_age": [0.05, 0.15, 0.25], "theta_rel": [0.87, 1.8, 3.8],
        "f_C": [0.05, 0.35, 0.65, 0.95], "m_bc": [1.0, 5.8], "theta_bc_rel": [0.48, 1.2]}
FREE = {"two_free": ["m0", "eta"], "three_free": ["m0", "beta_age", "theta_rel"], "four_free": ["m0", "eta", "beta_age", "theta_rel"], "seven_free": DUST}
for folder, free in FREE.items():
    Path(folder).mkdir(exist_ok=True)
    Table(rows=catalog, names=columns).write(f"{folder}/galaxies.txt", format="ascii.commented_header", overwrite=True)
    ini = configobj.ConfigObj("with_ir/pcigale.ini", encoding="utf8", write_empty_values=True)
    modules = ini["sed_modules_params"]
    for name in DUST[1:]:
        modules["dustatt_laplace"][name] = GRID[name] if name in free else getattr(FIDUCIAL, name)
    if folder == "seven_free":
        modules["dustatt_laplace"]["m0"] = GRID["m0"]
        modules["sfhdelayed"]["tau_main"] = [1000, 1500, 2200, 3200, 4500, 6500, 10000]
    elif "eta" in free:
        modules["dustatt_laplace"]["eta"] = [0.1, 0.4, 0.7, 1.0, 1.3, 1.6]
    ini["analysis_params"]["variables"] = [*PROPERTIES, *["attenuation." + name + "_log" * (name in LOG) for name in DUST]]
    ini["analysis_params"]["save_best_sed"] = False
    ini.filename = f"{folder}/pcigale.ini"
    ini.write()
    shutil.copy("with_ir/pcigale.ini.spec", folder)
    print(folder)
    !cd {folder} && pcigale run | grep -E "Number of models|Total duration"
# %%
fits = {folder: Table.read(f"{folder}/out/results.fits") for folder in FREE}
SETS = {"calibrated": slice(0, 40), "wide": slice(40, 80)}
STYLE = {"two_free": ("#fd8d3c", "s", "2 free"), "three_free": ("#9ecae1", "D", "3 free"), "four_free": ("#08306b", "o", "4 free"), "seven_free": ("w", "^", "7 free")}


def estimate(folder, name):
    return np.array(fits[folder]["bayes." + name]), np.array(fits[folder]["bayes." + name + "_err"])


print(f"{'':28s}{'bias':>8s}{'scatter':>9s}{'error bar':>11s}")
for label, use in SETS.items():
    for k, name in enumerate(PROPERTIES):
        for folder in FREE:
            value, error = estimate(folder, name)
            offset = (value - true[:, k])[use]
            print(f"{label:16s}{PROPERTIES[name]:10s}{len(FREE[folder])}{offset.mean():9.3f}{offset.std():9.3f}{error[use].mean():11.3f}")
    print(f"{label:16s}galaxies with a best reduced chi^2 above 1:", ", ".join(f"{(fits[folder]['best.reduced_chi_square'][use] > 1).sum()} ({len(FREE[folder])} free)" for folder in FREE))
PAPER = (0.10, 0.88, 0.94, 0.84, 0.71, 0.87, 0.72)                                   # forecast of the paper (Table 4), photometry with the infrared luminosity
print("\nseven free, wide set: error bar / width of the prior (here and in the paper), and correlation with the true value")
for k, name in enumerate(DUST):
    value, error = estimate("seven_free", "attenuation." + name + "_log" * (name in LOG))
    grid = np.log10(GRID[name]) if name in LOG else GRID[name]
    print(f"{name:14s}{error[40:].mean() / np.std(grid):6.2f}{PAPER[k]:8.2f}{np.corrcoef(true[40:, 3 + k], value[40:])[0, 1]:8.2f}")

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, gridspec_kw={"wspace": 0.05})
for ax, (label, use) in zip(axes, SETS.items()):
    for shift, (folder, (color, marker, text)) in zip((-0.018, -0.006, 0.006, 0.018), STYLE.items()):      # side by side
        value, error = estimate(folder, "sfh.sfr100Myrs_log")
        ax.errorbar(true[use, 2] + shift, (value - true[:, 1])[use], error[use], fmt=marker, color=color, ecolor="0.6" if color == "w" else color, mec="k", mew=0.4, ms=4.5, lw=0.9, label=text)
    ax.axhline(0, color="k", ls=":", lw=1)
    ax.text(0.03, 0.05, label, transform=ax.transAxes)
    ax.set_xlabel(r"true $A_V$ [mag]")
axes[0].set_ylabel("log SFR, estimated $-$ true [dex]")
axes[0].legend(loc="lower right");
# %% [markdown]
r"""
**What photometry measures.** Only `m0` has an error bar smaller than half the width of its prior, in agreement with the forecast of the paper. The other ratios are not the same numbers, because the forecast uses wider priors for `m0`,
`theta_rel`, `m_bc` and `theta_bc_rel` and also frees the age and the metallicity of the stars. The two birth-cloud parameters have ratios of 0.97 and 0.99 here and 0.87 and 0.72 in the paper: the data say little about them.

**`m0` and `eta` free.** For the calibrated set, whose galaxies are close to the held values, this fit is about as good as the larger ones. For the wide set it is not. The SFR is too low by 0.11 dex on average with a scatter
of 0.20 dex, and the error bar of 0.04 dex does not show the problem. The $\chi^2$ is a partial warning: 9 of the 40 galaxies have a best reduced $\chi^2$ above 1, against 1 of 40 in the calibrated set.

**`m0`, `beta_age` and `theta_rel` free.** This fit has only 1.5 times as many models. In the wide set the average offset of the SFR disappears, and in the calibrated set it is 0.03 dex. The error bar is still too small: the scatter is about twice as large in both sets.

**These three and `eta` free.** The offset is 0.02 dex or less in both sets, and the scatter now matches the error bar (both about 0.055 dex in the wide set). `f_C` is held at 0.5 here, although the wide mock galaxies have values from 0 to 0.6.

**All seven free.** The result for the SFR is about the same as with four, with five times as many models. Freeing the birth clouds and `f_C` gains nothing here.

The mock galaxies and the fits share the dust model, the form of the SFH and the metallicity, which favors all the fits.

**More galaxies and other data.** The paper makes this test with 150 wide mock galaxies (its Table G1). With the same bands as here, it finds offsets of $-0.17$, $+0.01$ and $-0.02$ dex with these two, three and four free parameters, and scatters of 0.29, 0.08 and 0.06 dex.
The numbers for two free parameters depend on a few galaxies with large errors, so a set of 40 gives them only roughly. The paper also tests other choices and other bands:

- With only `m0` free and UV data, the SFR is too low by 0.20 dex with the far-infrared and by 0.40 dex without it.
- Without UV data, the far-infrared sets the SFR, and the choice of free dust parameters matters little.
- With optical and near-infrared data only, the SFR is weakly constrained and too low by 0.11 to 0.23 dex on average for every choice.

**Recommendation.** For broadband photometry, free `m0`, `beta_age`, `theta_rel` and `eta`, and hold the other parameters at their defaults. If this is too slow, hold `eta` too, but then do not trust the error bar of the SFR when you have far-infrared data. Free `m_bc` and `theta_bc_rel` if you have Balmer lines, and `f_C` if you have a
spectrum that constrains the bump. Freeing a parameter does not mean that you can measure it. The means of `beta_age`, `theta_rel` and `eta` depend on the grid, so do not read them as measurements.

## Limits of the module

- It works with the `bc03` stellar populations. Other SSP libraries need a small change where the module reads the database.
- The grain opacities of the package end at 3 µm. The module continues them as a power law, where the attenuation is already small.
- The Lyman continuum is not attenuated, as in the other CIGALE modules.
"""
