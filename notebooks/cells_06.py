# %% [markdown]
r"""
# 6. Use the Laplace dust model in Prospector

[Prospector](https://github.com/bd-j/prospector) (Johnson et al. 2021) fits SEDs by sampling a model built on FSPS. This notebook puts the Laplace dust model into it and
finds the best fit to mock photometry. The sampling itself is not run here.

You need FSPS with `SPS_HOME` set, and `pip install laplace-dust astro-prospector fsps astro-sedpy`. The adapter is `sed_codes/prospector_laplace.py` in this repository.

## 6.1 How it plugs in

FSPS attenuates two spectra, young and old stars, with one curve each. In the Laplace dust model every stellar age has its own transmission, so the dust has to be applied before
the ages are summed. `LaplaceStepBasis` is a subclass of Prospector's `FastStepBasis` (binned star formation history). At each call it

1. gets the composite spectrum from Prospector with all FSPS dust off, and reads the SFH weights that FSPS used,
2. gets the dust-free spectrum of the SSP at each age (with its nebular emission),
3. multiplies each one by `transmission_by_age` and sums them with those weights,
4. does the same for the emission line luminosities,
5. adds dust emission: the absorbed energy, with the Draine & Li (2007) spectrum that comes with FSPS. Scattered light does not heat the dust, so this step uses the absorption opacity.

No file of Prospector or FSPS is changed.
"""
# %%
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401  (the plotting style)
from prospect.fitting import lnprobfn
from prospect.models import SpecModel
from prospect.models.templates import TemplateLibrary
from prospect.utils.obsutils import fix_obs
from scipy.optimize import least_squares
from sedpy.observate import load_filters

plt.style.use(["science", "no-latex"])
plt.rcParams.update({"figure.dpi": 150, "font.size": 11, "legend.fontsize": 10, "lines.linewidth": 1.5, "legend.frameon": False})
sys.path.insert(0, "../sed_codes")                    # the folder with the adapter; not needed if the file is next to your script
warnings.filterwarnings("ignore")

from prospector_laplace import LaplaceStepBasis, laplace_model_params
# %% [markdown]
r"""
## 6.2 The model and its priors

Start from the usual Prospector templates. Remove `dust2` (and `dust1`, if your setup has it), and add the seven Laplace parameters. They are ordinary Prospector parameters: fix any of them
with `isfree=False`, or give it another prior.

| parameter | meaning |
|---|---|
| `m0` | amount of diffuse dust (V-band optical depth at 1 Gyr) |
| `beta_age` | age slope of the diffuse dust |
| `theta_rel` | relative width of the young stars' diffuse columns |
| `m_bc` | amount of dust in the birth clouds |
| `theta_bc` | width of the birth-cloud columns (the package's `theta_bc_rel` is `theta_bc / m_bc`) |
| `f_C` | strength of the 2175 Å bump |
| `eta` | scattering index, changes the UV slope |

The priors are the broad ranges of the paper, and 0.1 to 1.6 for `eta`, which the paper recommends for one galaxy of unknown inclination. Do not use the fitted ranges of the paper as priors: they describe the average of many galaxies.
"""
# %%
model_params = TemplateLibrary["continuity_sfh"]      # binned SFH
model_params.update(TemplateLibrary["nebular"])
model_params.update(TemplateLibrary["dust_emission"])  # duste_umin, duste_qpah, duste_gamma (fixed)
model_params["zred"]["init"] = 0.1
del model_params["dust2"]
model_params.update(laplace_model_params())

model = SpecModel(model_params)
model.set_parameters(model.theta)                     # fill in the masses of the age bins from logmass
sps = LaplaceStepBasis(zcontinuous=1)

print("free parameters:", model.theta_labels())
for name in laplace_model_params():
    prior = model_params[name]["prior"]
    print(f"{name:10s} start {model_params[name]['init']:6.3g}   {type(prior).__name__:10s} {prior.range[0]:.3g} to {prior.range[1]:.3g}")
# %% [markdown]
r"""
## 6.3 One spectrum, with and without dust
"""
# %%
wave, spec, mfrac = sps.get_galaxy_spectrum(**model.params)            # L_sun/Hz per solar mass formed
nu_L = 2.998e18 / wave * 10 ** model.params["logmass"]                 # to nu L_nu [L_sun]
um = wave / 1e4

before, after = nu_L * sps.spec_intrinsic, nu_L * spec
fig, ax = plt.subplots(figsize=(7.4, 4.4))
ax.fill_between(um, after, before, where=before > after, color="#c6dbef", lw=0, label="light removed by dust")
ax.fill_between(um, before, after, where=after > before, color="#fdd0a2", lw=0, label="dust emission")
ax.loglog(um, before, color="#2171b5", ls="--", lw=0.9, label="without dust")
ax.loglog(um, after, color="k", lw=1.1, label="Laplace dust model")
ax.set(xlim=(0.1, 1000), ylim=(1e7, 3e11), xlabel=r"rest wavelength [$\mu$m]", ylabel=r"$\nu L_\nu$ [L$_\odot$]"); ax.legend(ncols=2, loc="upper right");
# %% [markdown]
r"""
Part of the light removed in the UV and optical is absorbed, and comes back in the infrared. The rest is scattered out of the line of sight.

## 6.4 The attenuation curve

The curve is the ratio of the light with and without dust. It is not an input: it follows from the dust parameters and the star formation history. Here nebular emission is
switched off, to get the curve of the stars alone.
"""
# %%
def calzetti(um):
    '''The Calzetti et al. (2000) curve divided by its value at 0.55 um.'''
    def k(um):
        return np.where(um < 0.63, 2.659 * (-2.156 + 1.509 / um - 0.198 / um**2 + 0.011 / um**3), 2.659 * (-1.857 + 1.040 / um)) + 4.05
    return k(um) / k(0.55)


fig, ax = plt.subplots(figsize=(6.6, 4.4))
for m0, color, ls in ((0.2, "#9ecae1", "-."), (0.5, "#4292c6", "--"), (1.5, "#08306b", "-")):
    sps.get_galaxy_spectrum(**dict(model.params, m0=m0, add_neb_emission=False))
    use = (um > 0.125) & (um < 1.0)
    A = -2.5 * np.log10(sps.spec_attenuated[use] / sps.spec_intrinsic[use])
    A_V = np.interp(0.55, um[use], A)
    ax.plot(1 / um[use], A / A_V, color=color, ls=ls, label=f"m0 = {m0}, $A_V$ = {A_V:.2f}")
one_over = np.linspace(1, 8, 200)
ax.plot(one_over, calzetti(1 / one_over), color="#e6550d", lw=1.2, label="Calzetti")
ax.set(xlabel=r"$1/\lambda$ [$\mu$m$^{-1}$]", ylabel=r"$A_\lambda/A_V$"); ax.legend();
# %% [markdown]
r"""
## 6.5 Mock photometry

`SpecModel.predict` takes the model, the source object and a dictionary of data, as for any Prospector fit. We predict 14 bands from GALEX to Herschel and add 5% noise.
"""
# %%
filters = load_filters(["galex_FUV", "galex_NUV", *[f"sdss_{b}0" for b in "ugriz"], "twomass_J", "twomass_H", "twomass_Ks",
                        "herschel_pacs_100", "herschel_pacs_160", "herschel_spire_250", "herschel_spire_350"])
obs = dict(filters=filters, wavelength=None, spectrum=None)
truth = model.theta.copy()                                      # the starting values are our "true" galaxy
_, true_maggies, _ = model.predict(truth, obs=obs, sps=sps)

rng = np.random.default_rng(1)
error = 0.05 * true_maggies
obs.update(maggies=rng.normal(true_maggies, error), maggies_unc=error, unc=None)
obs = fix_obs(obs)

wave_eff = np.array([f.wave_effective for f in filters]) / 1e4
fig, ax = plt.subplots(figsize=(7.4, 4.2))
ax.errorbar(wave_eff, obs["maggies"], error, fmt="o", ms=5, color="#e6550d", mec="k", mew=0.5, capsize=2, zorder=5, label="mock photometry")
spec_maggies, _, _ = model.predict(truth, obs=obs, sps=sps)
ax.loglog(sps.wavelengths * (1 + model.params["zred"]) / 1e4, spec_maggies, color="k", lw=1, label="model")
ax.set(xlim=(0.1, 500), ylim=(0.3 * obs["maggies"].min(), 3 * obs["maggies"].max()), xlabel=r"observed wavelength [$\mu$m]", ylabel="flux [maggies]"); ax.legend();
# %% [markdown]
r"""
## 6.6 The posterior

`lnprobfn` is the function that the samplers call: log prior plus log likelihood. We evaluate it at the true parameters, at three times the diffuse dust, and outside the prior.
"""
# %%
for label, factor in (("true parameters", 1), ("m0 x 3", 3), ("m0 outside the prior", 1000)):
    theta = truth.copy()
    theta[model.theta_index["m0"]] *= factor
    print(f"{label:22s} ln P = {lnprobfn(theta, model=model, obs=obs, sps=sps):.1f}")
# %% [markdown]
r"""
That is all the setup. This one line would start a nested sampling fit (not run here):

```python
from prospect.fitting import fit_model
output = fit_model(obs, model, sps, lnprobfn=lnprobfn, dynesty=True)
```

## 6.7 A best fit

A best fit is the maximum of the posterior. We free the metallicity, the stellar mass, the two SFR ratios, `m0` and `eta`. The other dust parameters stay at the paper's values. This is the cheap
option: 14 bands are too few to constrain all eleven parameters well, but the result is biased if the galaxy is far from those values (notebook 4 shows how much).

Prospector's own `lm` optimizer ignores the priors, so we use `least_squares` from scipy. It minimizes the sum of the squared residuals of `lnprobfn`, plus one more term for the prior.
We start it from six random draws from the priors.
"""
# %%
fit_params = {name: dict(p) for name, p in model_params.items()}
for name in ("beta_age", "theta_rel", "m_bc", "theta_bc", "f_C"):
    fit_params[name]["isfree"] = False
fit = SpecModel(fit_params)
true = fit.theta.copy()
data = dict(model=fit, obs=obs, sps=sps)

peak = true.copy()
peak[fit.theta_index["logsfr_ratios"]], peak[fit.theta_index["m0"]] = 0, 0.01   # where the prior is highest


def residuals(theta):
    '''Half the sum of their squares is -ln P, up to a constant.'''
    chi = lnprobfn(theta, residuals=True, **data)
    return np.append(chi, np.sqrt(2 * (fit.prior_product(peak) - fit.prior_product(theta))))


np.random.seed(1)                                               # the priors draw from numpy's global generator
low, high = np.array(fit.theta_bounds()).T
runs = []
for i in range(6):
    start = np.concatenate([np.atleast_1d(fit_params[name]["prior"].sample()) for name in fit.free_params])
    runs.append(least_squares(residuals, start, bounds=(low, high), x_scale="jac", diff_step=1e-4))
    print(f"start {i + 1}: logmass {start[fit.theta_index['logmass']][0]:5.2f} -> {runs[-1].x[fit.theta_index['logmass']][0]:.3f}   ln P = {lnprobfn(runs[-1].x, **data):.2f}")
best = min(runs, key=lambda run: run.cost).x
print(f"true parameters:                ln P = {lnprobfn(true, **data):.2f}")
# %%
def V_attenuation(theta):
    fit.set_parameters(theta)
    sps.get_galaxy_spectrum(**dict(fit.params, add_neb_emission=False))
    return -2.5 * np.log10(np.interp(5500, sps.wavelengths, sps.spec_attenuated) / np.interp(5500, sps.wavelengths, sps.spec_intrinsic))


print(f"{'':16s} {'true':>7s} {'best fit':>9s}")
for name, a, b in zip([*fit.theta_labels(), "A_V"], [*true, V_attenuation(true)], [*best, V_attenuation(best)]):
    print(f"{name:16s} {a:7.2f} {b:9.2f}")
for label, theta in (("true parameters", true), ("best fit", best)):
    print(f"chi^2 = {np.sum(lnprobfn(theta, residuals=True, **data) ** 2):.1f} for {len(filters)} bands, {label}")

likelihood_only = least_squares(lambda theta: lnprobfn(theta, residuals=True, **data), best + 0.05, bounds=(low, high), x_scale="jac", diff_step=1e-4)
print(f"without the priors: chi^2 = {2 * likelihood_only.cost:.1f}, " + ", ".join(f"{name} = {value:.2f}" for name, value in zip(fit.theta_labels(), likelihood_only.x)))
# %%
best_spec, best_maggies, _ = fit.predict(best, obs=obs, sps=sps)
_, spec, _ = sps.get_galaxy_spectrum(**fit.params)
to_maggies = np.median(best_spec / spec)                        # from L_sun/Hz per solar mass
sps.get_galaxy_spectrum(**dict(fit.params, add_neb_emission=False))
stars = sps.spec_intrinsic * to_maggies
um = sps.wavelengths * (1 + fit.params["zred"]) / 1e4

fig, (ax, res) = plt.subplots(2, 1, figsize=(7.4, 5.4), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.06})
ax.loglog(um, stars, color="#2171b5", ls="--", lw=0.9, label="stars, before dust")
ax.loglog(um, best_spec, color="k", lw=1, label="best fit")
ax.errorbar(wave_eff, obs["maggies"], error, fmt="o", ms=5, color="#e6550d", mec="k", mew=0.5, capsize=2, zorder=5, label="mock photometry")
ax.set(xlim=(0.1, 500), ylim=(0.3 * obs["maggies"].min(), 3 * obs["maggies"].max()), ylabel="flux [maggies]"); ax.legend(loc="upper left")
res.errorbar(wave_eff, (obs["maggies"] - best_maggies) / error, 1, fmt="o", ms=5, color="#e6550d", mec="k", mew=0.5, capsize=2)
res.axhline(0, color="k", lw=0.8)
res.set(ylim=(-3.5, 3.5), yticks=[-2, 0, 2], xlabel=r"observed wavelength [$\mu$m]", ylabel="residual / error");
# %% [markdown]
r"""
All six starts end at the same point, and its posterior is higher than at the true parameters. The fit recovers the stellar mass to 0.01 dex. The metallicity is the least accurate:
it is 0.16 dex too high. `m0` is 0.42 instead of 0.50, and $A_V$ is 0.51 instead of 0.57 mag. The best fit follows the noise in the data, so its $\chi^2$ is lower than that of the true parameters.

The priors matter here. Without them the best fit has $\chi^2=2.5$, but with extreme SFR ratios (about 5 and $-5$), and `m0` and `eta` change to 0.21 and 0.99. These bands cannot separate the dust from the
star formation history on their own, so state the priors when you report dust parameters.

A best fit has no error bars. To get them, run the sampler line of Section 6.6 (not run here).

## Limits

- Only the binned SFH of `FastStepBasis`. A parametric SFH (`CSPSpecBasis`) needs the same few lines in a subclass of that class.
- One stellar metallicity per galaxy, as in `FastStepBasis`.
- Nebular emission is FSPS's own, attenuated with the transmission of the age that emits it. Light below 912 Å is not attenuated.
- Dust emission uses the energy balance and the Draine & Li spectrum of FSPS. Its shape is set by `duste_umin`, `duste_qpah` and `duste_gamma`, not by the Laplace parameters, and self-absorption in the infrared is neglected.
- The grain opacities of the package cover 1000 Å to 3 µm. Between 912 and 1000 Å the value at 1000 Å is used; beyond 3 µm a power law.
- AGN and IGM options of FSPS have not been tested with this class.
- A model takes a few times longer than with the built-in FSPS dust, because the SSPs are attenuated one age at a time in Python.
"""
