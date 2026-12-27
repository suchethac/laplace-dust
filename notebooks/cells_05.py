# %% [markdown]
r"""
# 5. Use the Laplace dust model in BAGPIPES

[BAGPIPES](https://bagpipes.readthedocs.io) (Carnall et al. 2018) builds a model galaxy from a dictionary, `model_components`, and fits it with a nested sampler.
This notebook adds the Laplace dust model as one more dust `type`. It shows the setup only: one model, its attenuation curve, a mock galaxy and the fit object. It does not run a fit.

You need `pip install bagpipes laplace-dust` (tested with BAGPIPES 1.5.1) and the file `sed_codes/bagpipes_laplace.py` from this repository.

### How it plugs in

Importing `bagpipes_laplace` registers the type `"Laplace"`. No BAGPIPES file is edited. In the Laplace dust model each stellar age has its own transmission, so two curves for young and old stars are not enough. For each model the adapter

1. sums the stellar grid over metallicity, keeping every age bin of BAGPIPES,
2. multiplies each age bin by `transmission_by_age` and adds them up,
3. attenuates the nebular emission with the transmission weighted by the ionizing photons, and
4. adds the absorbed energy to the Draine & Li (2007) dust emission. Scattered light does not heat the dust, so this step uses the absorption opacity.

Everything else (SFH, metallicity, nebular grids, IGM, filters) is BAGPIPES as usual. Models with another dust type are not changed.

The dust parameters go in `model_components["dust"]`. Those you leave out take the fiducial values of the paper. There is no `Av` here: $A_V$ follows from the parameters and the SFH.

| parameter | meaning |
|---|---|
| `m0` | amount of diffuse dust (mean V-band optical depth at 1 Gyr) |
| `beta_age` | how fast the diffuse column falls with stellar age |
| `theta_rel` | relative width of the young stars' columns |
| `m_bc` | amount of dust in the birth clouds |
| `theta_bc_rel` or `theta_bc` | width of the birth-cloud columns, relative to `m_bc` or absolute |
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

plt.style.use(["science", "no-latex"])
plt.rcParams.update({"figure.dpi": 150, "font.size": 11, "legend.fontsize": 10, "lines.linewidth": 1.5, "legend.frameon": False})
sys.path.insert(0, "../sed_codes")                    # the folder with the adapter; not needed if the file is next to your script

import bagpipes_laplace  # registers dust type "Laplace"
from laplace_dust import FIDUCIAL, PRIOR_SUPPORT
# %% [markdown]
r"""
## 5.1 One model, with and without dust

A star forming galaxy with a delayed SFH. `spec_wavs` asks for a spectrum from 1200 Å to 2 µm. The full model, out to the far infrared, is in `spectrum_full`.
"""
# %%
galaxy_model = {"redshift": 0.1,
                "delayed": {"massformed": 10.5, "metallicity": 1.0, "age": 5.0, "tau": 3.0},
                "nebular": {"logU": -3.0}}
with_dust = {**galaxy_model, "dust": {"type": "Laplace", "m0": 0.8, "eta": 0.5}}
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
We add 5% noise (10% in the infrared) to the model photometry and load it as any BAGPIPES galaxy.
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

A tuple is a parameter to fit, with a flat prior between the limits (or flat in the logarithm, `log_10`). The dust limits are those of the paper, `PRIOR_SUPPORT`.
The paper's prior on the birth-cloud width is on `theta_bc` itself, so we fit that one.
"""
# %%
dust = {"type": "Laplace"}
for name in ("m0", "beta_age", "theta_rel", "m_bc", "theta_bc", "f_C", "eta"):
    kind, low, high = PRIOR_SUPPORT[name]
    if kind == "log":
        dust[name], dust[name + "_prior"] = (10**low, 10**high), "log_10"
    else:
        dust[name] = (low, high)

fit_instructions = {"redshift": 0.1,
                    "delayed": {"massformed": (8.0, 12.0), "metallicity": (0.1, 2.0), "age": (0.1, 12.0), "tau": (0.3, 10.0)},
                    "nebular": {"logU": -3.0},
                    "dust": dust}
for key, value in dust.items():
    print(f"{key:16s}{value}")
# %% [markdown]
r"""
Fitting all seven dust parameters is possible, but photometry does not constrain all of them. In notebook 2 the birth-cloud column returns its prior even with Hα and Hβ. A fixed number in place of a tuple fixes a parameter, and leaving it out keeps the fiducial value.

The dust emission parameters `qpah`, `umin` and `gamma` are BAGPIPES's own. They are fixed here (at 2, 1 and 0.01); fit them as you usually would.

## 5.5 The likelihood

Creating the `fit` object checks the instructions. We can call its likelihood without a sampler.
"""
# %%
fit = pipes.fit(galaxy, fit_instructions, run="laplace")
model = fit.fitted_model
print(model.ndim, "free parameters:", ", ".join(model.params))

values = {"delayed:massformed": 10.5, "delayed:metallicity": 1.0, "delayed:age": 5.0, "delayed:tau": 3.0,
          **{f"dust:{name}": getattr(FIDUCIAL, name) for name in ("beta_age", "theta_rel", "m_bc", "theta_bc", "f_C")},
          "dust:m0": 0.8, "dust:eta": 0.5}
true_x = np.array([values[name] for name in model.params])
for label, x in (("true values", true_x), ("half the dust", np.where(np.array(model.params) == "dust:m0", 0.4, true_x))):
    lnlike = model.lnlike(x)
    print(f"{label:14s} ln L = {lnlike:10.1f}   chi^2 = {model.chisq_phot:7.1f} for {len(BANDS)} bands")
# %% [markdown]
r"""
To fit the galaxy, run the line below. It is commented out because a fit takes many thousands of likelihood calls.
"""
# %%
# fit.fit(verbose=True, sampler="nautilus")
# %% [markdown]
r"""
After the fit, `fit.posterior` works as for any BAGPIPES model. Its `dust_curve` samples are $A_\lambda/A_V$ of the whole galaxy. $A_V$ is not a fitted parameter: read it from `fit.fitted_model.model_galaxy.dust_atten.A_V` for the parameters you evaluate.

## Limits

- **Age bins.** The transmission is taken at the center of each BAGPIPES age bin (0.1 dex wide). Compared with an average over a constant SFR inside the bin, this changes the transmission by about 1% or less, except in the first bin (0 to 1.1 Myr), where it is about 12% at 1500 Å for the fiducial parameters.
- **Metallicity.** The transmission does not depend on the stellar metallicity. The dust grains are one Milky Way mix, with `f_C` setting the small carbon grains.
- **Wavelengths.** The grain opacities cover 1000 Å to 3 µm. The adapter holds the 1000 Å value down to 912 Å, continues a power law beyond 3 µm, and does not attenuate the Lyman continuum.
- **Not supported:** escape fraction (`fesc` > 0) and the PyTorch/pocoMC sampler of BAGPIPES, which has its own model code.
- **Parallel fits.** With `pool` > 1, run from a script that imports `bagpipes_laplace` at the top, so that each process registers the model.
- **Versions.** The adapter replaces one internal method of `model_galaxy`. Check it again after you upgrade BAGPIPES.

The mock galaxy was made with the same model that would fit it. This notebook shows that the model runs inside BAGPIPES. It is not a test against real galaxies.
"""
