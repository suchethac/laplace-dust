# %% [markdown]
r"""
# 5. Use the Laplace dust model in BAGPIPES

[BAGPIPES](https://bagpipes.readthedocs.io) (Carnall et al. 2018) builds a model galaxy from a dictionary, `model_components`, and fits it with a nested sampler.
This notebook adds the Laplace dust model as one more dust `type`. It shows one model, its attenuation curve, a mock galaxy, the fit object and a best fit. It does not run the sampler.

You need `pip install bagpipes laplace-dust` (tested with BAGPIPES 1.5.1) and the file `sed_codes/bagpipes_laplace.py` from this repository.

### How it plugs in

Importing `bagpipes_laplace` registers the type `"Laplace"`. No BAGPIPES file is edited. In the Laplace dust model each stellar age has its own transmission, so two curves for young and old stars are not enough. For each model the adapter

1. sums the stellar grid over metallicity, keeping every age bin of BAGPIPES,
2. multiplies each age bin by `transmission_by_age` and adds them up,
3. attenuates the nebular emission with the transmission weighted by the ionizing photons, and
4. adds the absorbed energy to the Draine & Li (2007) dust emission. Scattered light does not heat the dust, so this step uses the absorption opacity.

Everything else (SFH, metallicity, nebular grids, IGM, filters) is BAGPIPES as usual. Models with another dust type are not changed.

The dust parameters go in `model_components["dust"]`. Those you leave out take the default values of the paper (its Table 3), which are in `laplace_dust.FIDUCIAL` and are printed below. There is no `Av` here: $A_V$ follows from the parameters and the SFH.

| parameter | meaning |
|---|---|
| `m0` | amount of diffuse dust (mean V-band optical depth at 1 Gyr) |
| `beta_age` | how fast the diffuse column falls with stellar age |
| `theta_rel` | relative width of the young stars' columns |
| `m_bc` | amount of dust in the birth clouds (V-band optical depth) |
| `theta_bc_rel` | width of the birth-cloud columns, relative to `m_bc` |
| `f_C` | strength of the 2175 Å bump |
| `eta` | scattering (0 extinction, 1 absorption only). Not the `eta` of the other BAGPIPES dust types |
"""
# %%
import sys
import time
from pathlib import Path

import bagpipes as pipes
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401  (the plotting style)
from scipy.optimize import least_squares

plt.style.use(["science", "no-latex"])
plt.rcParams.update({"figure.dpi": 150, "font.size": 11, "legend.fontsize": 10, "lines.linewidth": 1.5, "legend.frameon": False})
sys.path.insert(0, "../sed_codes")                    # the folder with the adapter; not needed if the file is next to your script

import bagpipes_laplace  # registers dust type "Laplace"
from laplace_dust import FIDUCIAL, RECOMMENDED_RANGES

print(FIDUCIAL)
# %% [markdown]
r"""
## 5.1 One model, with and without dust

A star forming galaxy with a delayed SFH. All seven dust parameters are written out. The two of the birth clouds have their default values. `spec_wavs` asks for a spectrum from 1200 Å to 2 µm. The full model, out to the far infrared, is in `spectrum_full`.
"""
# %%
galaxy_model = {"redshift": 0.1,
                "delayed": {"massformed": 10.5, "metallicity": 1.0, "age": 5.0, "tau": 3.0},
                "nebular": {"logU": -3.0}}
with_dust = {**galaxy_model, "dust": {"type": "Laplace", "m0": 0.8, "eta": 0.5, "beta_age": 0.1, "theta_rel": 2.0, "f_C": 0.3, "m_bc": FIDUCIAL.m_bc, "theta_bc_rel": FIDUCIAL.theta_bc_rel}}
spec_wavs = np.arange(1200.0, 20000.0, 5.0)
dusty = pipes.model_galaxy(with_dust, spec_wavs=spec_wavs)
clear = pipes.model_galaxy(galaxy_model, spec_wavs=spec_wavs)

wl = dusty.wavelengths * (1 + galaxy_model["redshift"])                 # observed wavelength [A]
before, after = wl * clear.spectrum_full, wl * dusty.spectrum_full
fig, ax = plt.subplots(figsize=(7.4, 4.4))
ax.fill_between(wl / 1e4, after, before, where=before > after, color="#c6dbef", lw=0, label="light removed by dust")
ax.fill_between(wl / 1e4, before, after, where=after > before, color="#fdd0a2", lw=0, label="dust emission")
ax.loglog(wl / 1e4, before, color="#2171b5", ls="--", lw=0.9, label="no dust")
ax.loglog(wl / 1e4, after, color="k", lw=1.1, label=f"Laplace dust model, $A_V$ = {dusty.dust_atten.A_V:.2f}")
ax.set(xlim=(0.1, 1000), ylim=(3e-15, 1.5e-10), xlabel=r"observed wavelength [$\mu$m]", ylabel=r"$\lambda f_\lambda$ [erg s$^{-1}$ cm$^{-2}$]"); ax.legend(ncols=2, loc="upper right");
# %% [markdown]
r"""
Dust removes light in the UV and optical. The part that it absorbs returns in the infrared. The rest is scattered out of this line of sight, so the total is below 1 for $\eta<1$. With $\eta=1$ only absorption removes light, and the two totals should be equal.
We check this at redshift zero, where no intergalactic absorption gets in the way:
"""
# %%
def total(components):
    model = pipes.model_galaxy({**components, "redshift": 0.0}, spec_wavs=spec_wavs)
    return np.trapezoid(model.spectrum_full, model.wavelengths)


for eta in (0.5, 1.0):
    dusty_model = {**with_dust, "dust": {**with_dust["dust"], "eta": eta}}
    print(f"eta = {eta}: total with dust / total without dust = {total(dusty_model) / total(galaxy_model):.6f}")

# %% [markdown]
r"""
## 5.2 The attenuation curve

The curve of the whole galaxy is $-2.5\log_{10}$ of the stellar light with dust over the light without. BAGPIPES stores $A_\lambda/A_V$ in `dust_atten.A_cont`, so it is there for the Laplace dust model too.
The dust parameters are the same in the two Laplace curves below. Only the SFH differs. The small wiggles are stellar absorption lines: the mix of ages changes across a line.
"""
# %%
calzetti = pipes.model_galaxy({**galaxy_model, "dust": {"type": "Calzetti", "Av": 1.0}}, spec_wavs=spec_wavs)
young = pipes.model_galaxy({**with_dust, "delayed": {**galaxy_model["delayed"], "age": 1.0, "tau": 1.0}}, spec_wavs=spec_wavs)

fig, ax = plt.subplots(figsize=(6.6, 4.4))
for model, color, ls, label in ((dusty, "#08306b", "-", "Laplace, age 5 Gyr"), (young, "#4292c6", "--", "Laplace, age 1 Gyr"), (calzetti, "#e6550d", "-", "Calzetti")):
    use = (model.wavelengths > 1250) & (model.wavelengths < 10000)
    label += f", $A_V$ = {model.dust_atten.A_V:.2f}" if label.startswith("Laplace") else ""
    ax.plot(1e4 / model.wavelengths[use], model.dust_atten.A_cont[use], color=color, ls=ls, label=label)
ax.set(xlabel=r"$1/\lambda$ [$\mu$m$^{-1}$]", ylabel=r"$A_\lambda/A_V$"); ax.legend();
# %% [markdown]
r"""
### Cost

The age-by-age sum takes more time than one fixed curve. The time grows with the number of wavelengths, so photometry alone is faster than the spectrum used here.
"""
# %%
for name, dust in (("Calzetti", {"type": "Calzetti", "Av": 1.0}), ("Laplace", with_dust["dust"])):
    components = {**galaxy_model, "dust": dict(dust)}
    model = pipes.model_galaxy(components, spec_wavs=spec_wavs)
    start = time.perf_counter()
    for _ in range(100):
        model.update(components)
    print(f"{name:9s}{(time.perf_counter() - start) / 100 * 1e3:6.1f} ms per model")
# %% [markdown]
r"""
## 5.3 A mock galaxy

Sixteen bands from GALEX to Herschel. To keep the notebook self-contained they are top-hat filters; use the real curves of your survey with your own data.
The galaxy is the one of section 5.1, so those are the true values. We add 5% noise (10% in the infrared) to the model photometry and load it as any BAGPIPES galaxy.
"""
# %%
BANDS = {"FUV": (1340, 1800), "NUV": (1700, 3000), "u": (3050, 4000), "g": (4000, 5400), "r": (5400, 7000), "i": (6950, 8400), "z": (8400, 10000),
         "J": (11700, 13300), "H": (15000, 17800), "Ks": (20000, 23200), "IRAC1": (31800, 39200), "IRAC2": (40000, 50000),
         "IRAC4": (65000, 93000), "MIPS24": (208000, 261000), "PACS100": (850000, 1250000), "PACS160": (1300000, 2100000)}
Path("filters").mkdir(exist_ok=True)
for name, (low, high) in BANDS.items():
    wave = np.concatenate([[low * 0.999], np.linspace(low, high, 200), [high * 1.001]])
    np.savetxt(f"filters/{name}.txt", np.column_stack([wave, np.r_[0.0, np.ones(200), 0.0]]))
filt_list = [f"filters/{name}.txt" for name in BANDS]

truth = pipes.model_galaxy({**with_dust, "dust": dict(with_dust["dust"])}, filt_list=filt_list, phot_units="mujy").photometry
error = truth * np.where(np.arange(len(BANDS)) >= 10, 0.10, 0.05)
observed = np.random.default_rng(1).normal(truth, error)


def load_data(ID):
    return np.column_stack([observed, error])  # flux and error in microjansky


galaxy = pipes.galaxy("mock", load_data, spectrum_exists=False, filt_list=filt_list)

fig, ax = plt.subplots(figsize=(7.4, 4.2))
ax.plot(wl / 1e4, dusty.spectrum_full * wl**2 / 2.998e18 * 1e29, color="k", lw=1, label="model")     # erg/s/cm2/A to microjansky
ax.errorbar(galaxy.filter_set.eff_wavs / 1e4, observed, error, fmt="o", ms=5, color="#e6550d", mec="k", mew=0.5, capsize=2, zorder=5, label="mock photometry")
ax.set(xscale="log", yscale="log", xlim=(0.1, 500), ylim=(0.3 * observed.min(), 5 * observed.max()), xlabel=r"observed wavelength [$\mu$m]", ylabel=r"flux [$\mu$Jy]"); ax.legend(loc="upper left");
# %% [markdown]
r"""
## 5.4 Fit instructions

A tuple is a parameter to fit, with a flat prior between the limits (or flat in the logarithm, `log_10`). The dust limits are the ranges that the paper recommends for one galaxy, `RECOMMENDED_RANGES`.
The set-up below gives every dust parameter except `s_old` a prior, to show the ranges. For photometry, `f_C`, `m_bc` and `theta_bc_rel` can be left out, which holds them at their defaults (section 5.6).
The range of `eta` is for an unknown inclination. If you know the inclination $i$, use a narrower one around $0.34+0.78\cos i$.
"""
# %%
dust = {"type": "Laplace"}
for name, (kind, low, high) in RECOMMENDED_RANGES.items():
    if name == "s_old":
        continue                        # held at the default
    if kind == "log":
        dust[name], dust[name + "_prior"] = (round(10**low, 6), round(10**high, 6)), "log_10"
    else:
        dust[name] = (low, high)

fit_instructions = {"redshift": 0.1,
                    "delayed": {"massformed": (8.0, 12.0), "metallicity": (0.1, 2.0), "age": (0.1, 12.0), "tau": (0.3, 10.0)},
                    "nebular": {"logU": -3.0},
                    "dust": dust}
for key, value in dust.items():
    print(f"{key:20s}{value}")
# %% [markdown]
r"""
A number in place of a tuple fixes a parameter, and leaving it out holds it at the default. Which ones to free:

- With broadband photometry, free `m0`, `beta_age`, `theta_rel` and `eta`, even if your data do not constrain all of them. Holding them can bias the SFR or make its error too small (notebook 4).
- A faster option frees only `m0`, `beta_age` and `theta_rel`. With UV data the SFR is then right on average, but with far-infrared data its error is too small.
- Free `m_bc` and `theta_bc_rel` if you have Balmer lines, and `f_C` if you have a spectrum that constrains the 2175 Å bump. Otherwise hold them at the defaults.
- Hold `s_old`, the scatter of the old stars' columns, at its default of 0.05. The other defaults go with this value.
- Do not free only `m0` if you have UV data: the SFR is then too low on average for galaxies whose dust differs from the defaults.

The dust emission parameters `qpah`, `umin` and `gamma` are BAGPIPES's own. They are fixed here (at 2, 1 and 0.01); fit them as you usually would.

## 5.5 The likelihood

Creating the `fit` object checks the instructions. We can call its likelihood without a sampler.
"""
# %%
fit = pipes.fit(galaxy, fit_instructions, run="laplace")
model = fit.fitted_model
print(model.ndim, "free parameters:", ", ".join(model.params))

values = {"delayed:massformed": 10.5, "delayed:metallicity": 1.0, "delayed:age": 5.0, "delayed:tau": 3.0,
          **{f"dust:{name}": value for name, value in with_dust["dust"].items()}}
true_x = np.array([values[name] for name in model.params])
for label, x in (("true values", true_x), ("half the dust", np.where(np.array(model.params) == "dust:m0", 0.4, true_x))):
    lnlike = model.lnlike(x)
    print(f"{label:14s} ln L = {lnlike:10.1f}   chi^2 = {model.chisq_phot:7.1f} for {len(BANDS)} bands")
# %% [markdown]
r"""
## 5.6 A best fit

Here we fit eight parameters: the mass formed, the metallicity, the age and $\tau$ of the SFH, and the dust parameters `m0`, `beta_age`, `theta_rel` and `eta`. The other dust parameters stay at their defaults, as the paper recommends for photometry. The mock galaxy has `f_C` = 0.3, so the fit has a small mismatch, as it would with a real galaxy.

BAGPIPES has samplers but no optimizer, so we minimize $\chi^2$ with `least_squares` from scipy. The search runs in the unit cube that BAGPIPES gives its sampler, and `prior.transform` turns a point of the cube into parameters.
The limits and the logarithmic priors are then the same as in a full fit. All priors are flat in the cube, so the point of lowest $\chi^2$ is also the point of highest posterior density there. We start from six random points.
"""
# %%
free = {key: value for key, value in dust.items() if not key.startswith(("m_bc", "theta_bc", "f_C"))}
best_fit = pipes.fit(galaxy, {**fit_instructions, "dust": free}, run="best_fit")
model = best_fit.fitted_model


def to_parameters(u):
    return model.prior.transform(np.array(u))  # a copy, because BAGPIPES changes the array in place


def residuals(v):
    model.lnlike(to_parameters(v - 1))
    _, flux, flux_error = galaxy.photometry.T
    return (model.model_galaxy.photometry - flux) / flux_error


def chi2(x):
    model.lnlike(x)
    return model.chisq_phot


start, solutions = time.perf_counter(), []
for u in np.random.default_rng(0).random((6, model.ndim)):
    # the cube runs from 1 to 2 because the numerical derivative uses relative steps, which vanish at 0
    end = least_squares(residuals, u + 1, bounds=(1, 2), diff_step=1e-3)
    solutions.append(to_parameters(end.x - 1))
    print(f"chi^2 at the start {chi2(to_parameters(u)):9.1f}, at the end {chi2(solutions[-1]):.3f}")
print(f"{time.perf_counter() - start:.0f} s for all six")
# %% [markdown]
r"""
All six starts end at the same $\chi^2$. The table compares the best one with the true values.
"""
# %%
def evaluate(fitted, x):
    """chi^2, and the parameters with A_V and the SFR that follow from them."""
    fitted.lnlike(x)
    galaxy_model = fitted.model_galaxy
    return fitted.chisq_phot, {**dict(zip(fitted.params, x)), "A_V": galaxy_model.dust_atten.A_V, "SFR [Msun/yr]": float(galaxy_model.sfh.sfr)}


true_chi2, true = evaluate(fit.fitted_model, true_x)                  # with all dust parameters at their true values
best_chi2, best = evaluate(model, min(solutions, key=chi2))           # `model` now holds the best fit
print(f"{'':22s}{'true':>8s}{'best fit':>10s}")
for name in best:
    print(f"{name:22s}{true[name]:8.2f}{best[name]:10.2f}")
print(f"{'chi^2 (' + str(len(BANDS)) + ' bands)':22s}{true_chi2:8.2f}{best_chi2:10.2f}")
# %%
components = {key: value for key, value in model.model_components.items() if key != "dust"}
best_sed = pipes.model_galaxy(model.model_components, spec_wavs=spec_wavs)
best_clear = pipes.model_galaxy(components, spec_wavs=spec_wavs)


def to_mujy(flux, wavelength):
    return flux * wavelength**2 / 2.998e18 * 1e29                      # erg/s/cm2/A, the units inside the fit object, to microjansky


bands = galaxy.filter_set.eff_wavs                                     # [A]
band_um, best_phot = bands / 1e4, to_mujy(model.model_galaxy.photometry, bands)
residual = (observed - best_phot) / error

fig, (ax, res) = plt.subplots(2, 1, figsize=(7.4, 5.4), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.06})
ax.plot(wl / 1e4, to_mujy(best_clear.spectrum_full, wl), color="#4292c6", ls="--", lw=0.9, label="best fit without dust")
ax.plot(wl / 1e4, to_mujy(best_sed.spectrum_full, wl), color="#08306b", lw=1.1, label="best fit")
ax.plot(band_um, best_phot, "s", ms=8, mfc="none", mec="k", mew=0.9, label="best fit in the bands")
ax.errorbar(band_um, observed, error, fmt="o", ms=5, color="#e6550d", mec="k", mew=0.5, capsize=2, zorder=5, label="mock photometry")
ax.set(xscale="log", yscale="log", xlim=(0.1, 500), ylim=(0.3 * observed.min(), 5 * observed.max()), ylabel=r"flux [$\mu$Jy]"); ax.legend(loc="upper left")
res.axhspan(-1, 1, color="#c6dbef", lw=0); res.axhline(0, color="#08306b", lw=0.9)
res.errorbar(band_um, residual, 1, fmt="o", ms=5, color="#e6550d", mec="k", mew=0.5, capsize=2)
res.set(ylim=(-3.5, 3.5), yticks=(-2, 0, 2), xlabel=r"observed wavelength [$\mu$m]", ylabel="(data $-$ fit) / error"); fig.align_ylabels()
print(f"sum of the squared residuals = {np.sum(residual**2):.2f}")
# %% [markdown]
r"""
The best fit has $\chi^2=3.8$ for 16 bands and eight free parameters. The true values give 5.9, so the search did not stop at a worse point.

`m0` is 0.68 instead of 0.80. The other dust parameters are not measured by these bands. `beta_age` sits at its lower limit and `eta` at its upper limit, and `theta_rel` is 3.2 instead of 2.0.
Do not read them as properties of the galaxy. They are free because their uncertainty is part of the uncertainty of the SFR and the mass. The SFR is 5.8 instead of 6.7 M$_\odot$/yr, the mass formed is 0.14 dex too high and $A_V$ is 0.63 instead of 0.80 mag.
The stars are not measured well either. The metallicity is 1.6 times solar instead of 1.0, the age is 10.4 instead of 5.0 Gyr, and $\tau$ sits at its upper limit of 10 Gyr.

A best fit has no error bars, and here it needs them. For those run `fit.fit`, which is the nested sampling of BAGPIPES. It takes many thousands of likelihood calls, so we do not run it here:
"""
# %%
# best_fit.fit(verbose=True, sampler="nautilus")
# %% [markdown]
r"""
After that, `best_fit.posterior` works as for any BAGPIPES model. Its `dust_curve` samples are $A_\lambda/A_V$ of the whole galaxy. $A_V$ is not a fitted parameter: read it from `best_fit.fitted_model.model_galaxy.dust_atten.A_V` for the parameters you evaluate.

## Limits

- **Age bins.** The transmission is taken at the center of each BAGPIPES age bin (0.1 dex wide). Compared with an average over a constant SFR inside the bin, this changes the transmission by about 1% or less, except in the first bin (0 to 1.1 Myr), where it is about 16% at 1500 Å for the default parameters.
- **Metallicity.** The transmission does not depend on the stellar metallicity. The dust grains are one Milky Way mix, with `f_C` setting the small carbon grains.
- **Wavelengths.** The grain opacities cover 1000 Å to 3 µm. The adapter holds the 1000 Å value down to 912 Å, continues a power law beyond 3 µm, and does not attenuate the Lyman continuum.
- **Not supported:** escape fraction (`fesc` > 0) and the PyTorch/pocoMC sampler of BAGPIPES, which has its own model code.
- **Parallel fits.** With `pool` > 1, run from a script that imports `bagpipes_laplace` at the top, so that each process registers the model.
- **Versions.** The adapter replaces one internal method of `model_galaxy`. Check it again after you upgrade BAGPIPES.

The mock galaxy was made with the same model that would fit it. This notebook shows that the model runs inside BAGPIPES. It is not a test against real galaxies.
"""
