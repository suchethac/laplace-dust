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

from laplace_dust import FIDUCIAL
from prospector_laplace import LaplaceStepBasis, laplace_model_params
# %% [markdown]
r"""
## 6.2 The model and its priors

Start from the usual Prospector templates. Remove `dust2` (and `dust1`, if your setup has it), and add the Laplace parameters. They are ordinary Prospector parameters: fix any of them
with `isfree=False`, or give it another prior.

| parameter | meaning |
|---|---|
| `m0` | amount of diffuse dust (V-band optical depth at 1 Gyr) |
| `beta_age` | age slope of the diffuse dust |
| `theta_rel` | relative width of the young stars' diffuse columns |
| `m_bc` | amount of dust in the birth clouds (V-band optical depth) |
| `theta_bc_rel` | width of the birth-cloud columns, relative to `m_bc` |
| `s_old` | scatter of the old stars' diffuse columns, fixed unless you free it |
| `f_C` | strength of the 2175 Å bump |
| `eta` | scattering index, changes the UV slope |

The starting values are the defaults of the paper (its Table 3), and the priors are flat over the ranges that it recommends for one galaxy, in the logarithm for `m0`, `theta_rel`, `m_bc` and `theta_bc_rel`.
A starting value may lie at a limit of its prior: the prior includes its limits. The set-up below frees every dust parameter except `s_old`, to show the ranges. For photometry, `f_C`, `m_bc` and `theta_bc_rel` can be held with `isfree=False` (section 6.7).

Which ones to free:

- With broadband photometry, free `m0`, `beta_age`, `theta_rel` and `eta`, even if your data do not constrain all of them. Holding them can bias the SFR or make its error too small (notebook 4).
- A faster option frees only `m0`, `beta_age` and `theta_rel`. With UV data the SFR is then right on average, but with far-infrared data its error is too small.
- Free `m_bc` and `theta_bc_rel` if you have Balmer lines, and `f_C` if you have a spectrum that constrains the 2175 Å bump. Otherwise hold them at the defaults (`isfree=False`).
- Hold `s_old` at its default of 0.05, as `laplace_model_params()` does. The other defaults go with this value.
- Do not free only `m0` if you have UV data: the SFR is then too low on average for galaxies whose dust differs from the defaults.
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
    print(f"{name:13s} start {model_params[name]['init']:6.3g}   {type(prior).__name__:10s} {prior.range[0]:.3g} to {prior.range[1]:.3g}")
# %% [markdown]
r"""
## 6.3 One spectrum, with and without dust

This is the model at the starting values.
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
for m0, color, ls in ((0.15, "#9ecae1", "-."), (0.5, "#4292c6", "--"), (1.5, "#08306b", "-")):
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
The true values of the mock galaxy are written out below. Its SFR is constant (both ratios are 0). The two birth-cloud parameters have their default values.
"""
# %%
filters = load_filters(["galex_FUV", "galex_NUV", *[f"sdss_{b}0" for b in "ugriz"], "twomass_J", "twomass_H", "twomass_Ks",
                        "herschel_pacs_100", "herschel_pacs_160", "herschel_spire_250", "herschel_spire_350"])
obs = dict(filters=filters, wavelength=None, spectrum=None)
true_values = {"logzsol": -0.3, "logmass": 10.0, "logsfr_ratios": 0.0,
               "m0": 0.6, "beta_age": 0.1, "theta_rel": 2.0, "f_C": 0.3, "eta": 0.5,
               "m_bc": FIDUCIAL.m_bc, "theta_bc_rel": FIDUCIAL.theta_bc_rel}
truth = model.theta.copy()
for name, value in true_values.items():
    truth[model.theta_index[name]] = value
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

A best fit is the maximum of the posterior. We free the metallicity, the stellar mass, the two SFR ratios, and the dust parameters `m0`, `beta_age`, `theta_rel` and `eta`. The other dust parameters stay at their defaults, as the paper recommends for photometry. The mock galaxy has `f_C` = 0.3, so the fit has a small mismatch, as it would with a real galaxy.

Prospector's own `lm` optimizer ignores the priors, so we use `least_squares` from scipy. The dust priors are flat in `beta_age`, `eta`, log `m0` and log `theta_rel`, so we search in those variables, each scaled to its range.
The limits then do the work of the priors. Only the prior on the SFR ratios is not flat, and it adds one term per ratio to $\chi^2$. We start from six random points.

Always use several starts. FSPS interpolates linearly between the metallicities of its grid, so $\chi^2$ has a kink at each of them (at `logzsol` = $-0.5$, for example), and a gradient search can stop there. If the starts end at different values, take the lowest and
try more starts, or fix the metallicity.
"""
# %%
fit_params = {name: dict(p) for name, p in model_params.items()}
for name in ("m_bc", "theta_bc_rel", "f_C"):
    fit_params[name]["isfree"] = False
fit = SpecModel(fit_params)
true = truth[np.isin(model.theta_labels(), fit.theta_labels())]
data = dict(model=fit, obs=obs, sps=sps)

in_log, ratios = np.isin(fit.theta_labels(), ["m0", "theta_rel"]), fit.theta_index["logsfr_ratios"]
low, high = np.array(fit.theta_bounds()).T
low[ratios], high[ratios] = -5, 5                               # this prior has no limits
ratio_prior = fit_params["logsfr_ratios"]["prior"]


def to_theta(v):
    '''Parameters from v, which runs from 1 to 2: the numerical derivative uses relative steps, which vanish at 0.'''
    theta = low + (v - 1) * (high - low)
    theta[in_log] = low[in_log] * (high[in_log] / low[in_log]) ** (v[in_log] - 1)
    return np.clip(theta, low, high)


def prior_terms(theta):
    '''Half the sum of their squares is -ln(prior) of the SFR ratios, up to a constant.'''
    return np.sign(theta[ratios]) * np.sqrt(2 * (ratio_prior(np.zeros(2)) - ratio_prior(theta[ratios])))


def residuals(v, use_prior=True):
    theta = to_theta(v)
    chi = lnprobfn(theta, residuals=True, **data)
    return np.append(chi, prior_terms(theta)) if use_prior else chi


runs = []
for i, start in enumerate(1 + np.random.default_rng(1).random((6, fit.ndim))):
    runs.append(least_squares(residuals, start, bounds=(1, 2), x_scale="jac", diff_step=1e-3))
    print(f"start {i + 1}: chi^2 + prior terms {np.sum(residuals(start) ** 2):11.1f} -> {2 * runs[-1].cost:.3f}")
best_run = min(runs, key=lambda run: run.cost)
best = to_theta(best_run.x)
# %%
def V_attenuation(fitted, theta):
    fitted.set_parameters(theta)
    sps.get_galaxy_spectrum(**dict(fitted.params, add_neb_emission=False))
    return -2.5 * np.log10(np.interp(5500, sps.wavelengths, sps.spec_attenuated) / np.interp(5500, sps.wavelengths, sps.spec_intrinsic))


print(f"{'':16s} {'true':>7s} {'best fit':>9s}")
for name, a, b in zip([*fit.theta_labels(), "A_V"], [*true, V_attenuation(model, truth)], [*best, V_attenuation(fit, best)]):
    print(f"{name:16s} {a:7.2f} {b:9.2f}")
for label, fitted, theta in (("true parameters", model, truth), ("best fit", fit, best)):
    print(f"chi^2 = {np.sum(lnprobfn(theta, residuals=True, **{**data, 'model': fitted}) ** 2):.1f} for {len(filters)} bands, {label}")

without_prior = least_squares(residuals, best_run.x, bounds=(1, 2), x_scale="jac", diff_step=1e-3, args=(False,), max_nfev=100)
extreme = to_theta(without_prior.x)
print(f"without the prior on the SFR ratios: chi^2 = {2 * without_prior.cost:.1f}, A_V = {V_attenuation(fit, extreme):.2f}, " + ", ".join(f"{name} = {value:.2f}" for name, value in zip(fit.theta_labels(), extreme)))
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
All six starts end at the same value. The fit recovers the stellar mass to 0.04 dex. `m0` is 0.52 instead of 0.60, and $A_V$ is 0.55 instead of 0.66 mag. The metallicity is 0.27 dex too high. The best fit follows the noise in the data, so its $\chi^2$ is lower than that of the true parameters.

The other dust parameters are not measured by these bands. `beta_age` sits at its lower limit, `theta_rel` is 3.3 instead of 2.0, and `eta` is 1.33 instead of 0.50. Do not read them as properties of the galaxy. They are free because their uncertainty is part of the uncertainty of the SFR.

The prior on the SFR ratios matters here. Without it the search moves to $\chi^2=2.7$ with ratios of about 3 and $-3$, which means almost no star formation between 0.1 and 1 Gyr ago. It stops after 100 steps (`max_nfev`), because $\chi^2$ is nearly flat there. `m0` falls to 0.15, $A_V$ to 0.31 mag, and `eta` moves to its upper limit.
These bands cannot separate the dust from the star formation history on their own, so state the priors when you report dust parameters.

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
