# laplace-dust

[![PyPI version](https://img.shields.io/pypi/v/laplace-dust)](https://pypi.org/project/laplace-dust/)
[![Downloads per month](https://img.shields.io/pypi/dm/laplace-dust)](https://pypistats.org/packages/laplace-dust)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://pypi.org/project/laplace-dust/)
[![Tests](https://github.com/suchethac/laplace-dust/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/suchethac/laplace-dust/actions/workflows/tests.yml)
[![License](https://img.shields.io/pypi/l/laplace-dust)](https://github.com/suchethac/laplace-dust/blob/main/LICENSE)

laplace-dust computes the dust attenuation of a galaxy from its star-dust geometry. It takes **any distribution of dust columns at each
stellar age**: a histogram from a simulation, particle columns, or a closed form. The attenuation curve is a result, so you do not choose one
beforehand. The package is in Python, needs only numpy, and also works with JAX.

There are two ways to use it:

- **The formulation**, for any geometry and any grains: [from your own extinction curve](#with-your-own-grain-model) or
  [a simulated galaxy](#with-a-simulated-galaxy).
- **The Laplace dust model**, the paper's fiducial choice for fitting SEDs, in **CIGALE**, **BAGPIPES** and **Prospector**
  ([how to](#use-it-in-cigale-bagpipes-or-prospector)) or in [your own code](#use-it-in-your-own-code).

This is the companion code of the paper "A Laplace-Transform Formulation of Galaxy Dust Attenuation" (S. Cooray, submitted to ApJ; [arXiv:2612.49034](https://arxiv.org/abs/2612.49034)).
To see what each parameter does without installing anything, open the [interactive explorer](https://suchethacooray.com/laplace-dust-explorer/).

## Install

```bash
pip install laplace-dust              # needs only numpy
pip install "laplace-dust[jax]"       # with JAX, for gradients and jit
pip install "laplace-dust[plot]"      # with matplotlib, for the plotting functions
```

## Quick start

The attenuation curve of a galaxy with the Laplace dust model:

```python
from laplace_dust import FIDUCIAL, effective_opacity, load_ssp, load_wd01, paper_grid, sfh_constant, sfh_weights, summarize

grid, ssp, grains = paper_grid(), load_ssp(), load_wd01("MW")         # wavelengths, stellar spectra, Milky Way grains
mass_formed = sfh_weights(ssp.age_yr, sfh_constant(ssp.age_yr, 1e9))  # constant star formation over the last 1 Gyr

dust = FIDUCIAL.replace(m0=0.8)                                       # more diffuse dust than the default
k = effective_opacity(grains, grid.wavelength_A, eta=dust.eta, f_C=dust.f_C)
galaxy = summarize(k, grid, ssp, mass_formed, dust)

print(galaxy.A_V)    # attenuation at V [mag]: a result, not an input
print(galaxy.S)      # UV-to-optical slope, A_1500 / A_V
print(galaxy.curve)  # A_lambda / A_V from 1250 to 10000 A
```

## How it works

1. Stars of one age are seen through many different dust columns. The fraction of their light that escapes is the average of
   $e^{-\hat\kappa_\lambda\tau_V}$ over those columns, which is the Laplace transform of their distribution $P(\tau_V\,|\,t)$.
2. The galaxy SED is the sum over stellar ages, each dimmed by its own transmission. $A_V$ and the shape of the curve are results of that sum.
3. Scattering enters through an effective opacity with one index, $\eta$.

This holds for any $P(\tau_V\,|\,t)$. The **Laplace dust model** is one choice of it: gamma distributions for the diffuse dust and for birth
clouds that disappear in about 10 Myr, which give a closed form. Its equations and parameters are [below](#the-laplace-dust-model).

## Any column distribution

Each function returns the transmission $T$ at the opacities `k`:

| Column distribution | Function |
|---|---|
| a histogram, for one or for all stellar ages | `histogram(k, tau_edges, fractions)` |
| the columns of star particles, with their light as weights | `laplace_numeric(k, tau, weights)` |
| uniform screen, covering fraction | `screen`, `covering` |
| stars mixed with dust: slab, sphere, beta distribution | `slab`, `sphere`, `beta` |
| clumps: Poisson, gamma, gamma plus unobscured, mega-grains, a spectrum of clump depths | `poisson_clumps`, `gamma`, `gamma_unobscured`, `mega_grains`, `clump_spectrum` |
| lognormal | `lognormal` |
| layers one behind the other, or a mixture of geometries | `layers`, `mixture` |

`galaxy_sed`, `galaxy_attenuation`, `transmission_lines` and `summarize` take the transmissions of any of these, as an array of shape `(n_age, n_wavelength)`.

To see them all, with the attenuation curve each one gives (needs `pip install "laplace-dust[plot]"`):

```python
from laplace_dust.plotting import plot_geometry, plot_table1

plot_table1()                     # every geometry of the paper's Table 1, at the same mean column
plot_geometry("gamma", theta=2)   # one geometry, with your parameters
```

### With your own grain model

If you have an extinction curve, you can calculate the attenuation curve of a galaxy with those grains. Give the albedo too if you have it.
The units of the extinction do not matter.

```python
import numpy as np
from laplace_dust import attenuation, effective_opacity, gamma, grain_table

# replace these three arrays with your grain model; the table must include 5500 A
wavelength_A = np.geomspace(1000, 30000, 300)
extinction = (wavelength_A / 5500) ** -1.2
albedo = np.full(300, 0.6)

grains = grain_table(wavelength_A, extinction, albedo)
k = effective_opacity(grains, wavelength_A, eta=0.5)   # eta = 0: extinction, eta = 1: absorption only
A = attenuation(gamma(k, tau_mean=1.0, theta=1.0))     # attenuation [mag] behind clumpy dust
```

`grains` can be used in place of `load_wd01("MW")` everywhere in this package.

### With a simulated galaxy

You need the age, mass and V-band dust column of each star particle. The dust column is a sum along the line of sight, so no radiative
transfer is run:

```python
import numpy as np
from laplace_dust import columns_by_age, effective_opacity, galaxy_sed, histogram, load_ssp, load_wd01, paper_grid, scattering_index, summarize

# star particles: replace these three arrays with your simulation
rng = np.random.default_rng(1)
age_yr = 10 ** rng.uniform(6, 10, 100_000)
mass = age_yr / age_yr.sum()                              # a constant star formation rate
tau_V = rng.gamma(1.0, np.where(age_yr < 1e8, 1.5, 0.5))  # V-band optical depth in front of each star

grid, ssp, grains = paper_grid(), load_ssp(), load_wd01("MW")
k = effective_opacity(grains, grid.wavelength_A, eta=scattering_index(cos_i=0.5))

tau_edges, P, mass_formed = columns_by_age(age_yr, tau_V, mass, ssp.age_yr)  # the table P(tau_V | t)
T = histogram(k, tau_edges, P)                                               # (n_age, n_wavelength)
L_observed = galaxy_sed(k, ssp.age_yr, ssp.L_lambda, mass_formed, T)         # the attenuated SED
galaxy = summarize(k, grid, ssp, mass_formed, T)
print(galaxy.A_V, galaxy.S)
```

`P` can be any table with one row per stellar age, also one that you write by hand.

`tau_V` is the optical depth at the effective opacity. If your columns are extinction optical depths, multiply them by $(1-\omega_V)^\eta$ first.

## Use it in CIGALE, BAGPIPES or Prospector

These use the Laplace dust model. There is one file for each code in [`sed_codes/`](https://github.com/suchethac/laplace-dust/tree/main/sed_codes). It replaces the attenuation step of that code. The star
formation history, stellar and nebular models, dust emission templates, filters and fitting are those of the code you already use.
No existing file of these codes is changed.

| Code | File | Where it goes | What you change | Tested with | Example |
|---|---|---|---|---|---|
| CIGALE | `dustatt_laplace.py` | in `pcigale/sed_modules/` | the attenuation module in `pcigale.ini` | 2025.1 | [notebook 4](https://github.com/suchethac/laplace-dust/blob/main/notebooks/04_use_in_cigale.ipynb), with full fits |
| BAGPIPES | `bagpipes_laplace.py` | next to your script | the dust `type` | 1.5.1 | [notebook 5](https://github.com/suchethac/laplace-dust/blob/main/notebooks/05_use_in_bagpipes.ipynb), up to a best fit |
| Prospector | `prospector_laplace.py` | next to your script | the source object and the dust parameters | 1.4.1 (FSPS 0.5.0) | [notebook 6](https://github.com/suchethac/laplace-dust/blob/main/notebooks/06_use_in_prospector.ipynb), up to a best fit |

All three attenuate the starlight and the nebular emission age by age, and power the dust emission with the light that
is absorbed (scattered light does not heat the dust). `pip install laplace-dust` does not include these files. Download the one you need as
shown below. They need version 0.1.2 or later of the package.

### CIGALE

1. With `laplace-dust` installed in the environment of CIGALE, add the module to it:

   ```bash
   cd "$(python -c 'import pcigale, os; print(os.path.dirname(pcigale.__file__))')/sed_modules"
   curl -O https://raw.githubusercontent.com/suchethac/laplace-dust/main/sed_codes/dustatt_laplace.py
   ```

2. In `pcigale.ini`, use it in place of `dustatt_modified_starburst` or another attenuation module:

   ```ini
   sed_modules = sfhdelayed, bc03, nebular, dustatt_laplace, dale2014, redshifting
   ```

3. Run `pcigale genconf`, then give the grid of values in the new section:

   ```ini
   [[dustatt_laplace]]
     m0 = 0.1, 0.2, 0.4, 0.8, 1.6
     eta = 0.2, 0.6, 1.0, 1.4
     beta_age = 0.05, 0.15, 0.25
     theta_rel = 0.8, 1.8, 4.0
   ```

   Give the star formation history a grid of values too, because `genconf` writes a single value for its parameters.

4. Run `pcigale run` as usual. $A_V$ is in the results as `bayes.attenuation.generic.bessell.V`.

It needs the `bc03` stellar populations.

### BAGPIPES

```bash
curl -O https://raw.githubusercontent.com/suchethac/laplace-dust/main/sed_codes/bagpipes_laplace.py
```

Import the file once, then choose the dust type `"Laplace"`:

```python
import bagpipes as pipes
import numpy as np
import bagpipes_laplace  # adds the dust type "Laplace"

model_components = {"redshift": 0.1,
                    "delayed": {"massformed": 10.5, "metallicity": 1.0, "age": 5.0, "tau": 3.0},
                    "nebular": {"logU": -3.0},
                    "dust": {"type": "Laplace", "m0": 0.8, "eta": 0.5}}
model = pipes.model_galaxy(model_components, spec_wavs=np.arange(1200.0, 20000.0, 5.0))
print(model.dust_atten.A_V)
```

Dust parameters that you leave out take the default values. There is no `Av` to set. To fit a parameter, give its limits as for
any BAGPIPES parameter:

```python
dust = {"type": "Laplace",
        "m0": (0.01, 10.0), "m0_prior": "log_10",
        "eta": (0.0, 1.6),
        "beta_age": (0.0, 0.3),
        "theta_rel": (0.6, 5.5), "theta_rel_prior": "log_10"}
```

A nebular escape fraction above zero (`fesc`) is not supported.

### Prospector

```bash
curl -O https://raw.githubusercontent.com/suchethac/laplace-dust/main/sed_codes/prospector_laplace.py
```

Use `LaplaceStepBasis` in place of `FastStepBasis`, and the Laplace parameters in place of `dust2`:

```python
from prospect.models import SpecModel
from prospect.models.templates import TemplateLibrary
from prospector_laplace import LaplaceStepBasis, laplace_model_params

model_params = TemplateLibrary["continuity_sfh"]
model_params.update(TemplateLibrary["nebular"])
model_params.update(TemplateLibrary["dust_emission"])
del model_params["dust2"]
model_params.update(laplace_model_params())                       # dust parameters with broad priors; s_old is held fixed
for name in ("m_bc", "theta_bc_rel", "f_C"):                      # held at the defaults for photometry
    model_params[name]["isfree"] = False

model = SpecModel(model_params)
sps = LaplaceStepBasis(zcontinuous=1)
```

Pass `model` and `sps` to `fit_model` as usual. It needs a binned star formation history, and FSPS with `SPS_HOME` set.

### Which parameters to fit

The paper gives a default value and a range for each parameter. Use flat priors over these ranges:

| Parameter | Default | Range of the flat prior | |
|---|---|---|---|
| `m0` | 0.42 | 0.01 to 10, in the logarithm | always free; the default is a starting value |
| `eta` | 0.6 | 0 to 1.6 | narrower if you know the inclination, see below |
| `beta_age` | 0.05 | 0 to 0.3 | |
| `theta_rel` | 1.25 | 0.6 to 5.5, in the logarithm | |
| `f_C` | 0.5 | 0 to 1 | can be held at the default for photometry |
| `m_bc` | 5.3 | 0.4 to 14, in the logarithm | can be held at the default without Balmer lines |
| `theta_bc_rel` | 0.75 | 0.3 to 1.9, in the logarithm | can be held at the default without Balmer lines |
| `s_old` | 0.05 | 0 to 1.8 | hold at the default unless you study old stars; the other defaults go with 0.05 |

In Python these are `FIDUCIAL` and `RECOMMENDED_RANGES`.

- **Photometry: free `m0`, `beta_age`, `theta_rel` and `eta`.** The others can be held at their defaults. Free these four even if your data do not constrain them,
  because holding them can bias the star formation rate or make its error too small.
- **Faster: free `m0`, `beta_age` and `theta_rel`.** With ultraviolet data the star formation rate is then right on average (to about 0.01 dex), but with far-infrared data its scatter is about
  twice its error. Freeing `eta` corrects the error.
- **Free the two birth-cloud parameters** if you have Balmer lines, and **`f_C`** if you have a spectrum that constrains the 2175 A bump.
- **Do not free only `m0`** if you have ultraviolet data: the star formation rate is then too low by 0.20 dex on average with far-infrared data, and by 0.40 dex without.
- **Without ultraviolet data**, the far-infrared sets the star formation rate, and the choice of free dust parameters matters little. With optical and near-infrared data only,
  the star formation rate is weakly constrained and 0.08 to 0.30 dex too low on average for every choice.
- **Do not read the median of an unconstrained parameter as a measurement.** It depends on the prior.

These numbers come from CIGALE fits to 150 mock galaxies whose dust varied widely (Table G1 of the paper; all 64 choices of free parameters are in `figures/data/table_G1_all_sets.csv`). The fits used the same dust model, form of the star formation history and
infrared template as the mock galaxies, with the age and metallicity at their true values.

## Use it in your own code

You need the spectrum of your stellar population at each age, and the mass formed at each age:

```python
from laplace_dust import FIDUCIAL, effective_opacity, load_ssp, load_wd01, paper_grid, sfh_constant, sfh_weights, transmission_by_age

grid, ssp, grains = paper_grid(), load_ssp(), load_wd01("MW")          # replace ssp with your own spectra
mass_formed = sfh_weights(ssp.age_yr, sfh_constant(ssp.age_yr, 1e9))   # (n_age,)
k = effective_opacity(grains, grid.wavelength_A, eta=FIDUCIAL.eta, f_C=FIDUCIAL.f_C)

T = transmission_by_age(k, ssp.age_yr, FIDUCIAL)                       # (n_age, n_wavelength)
light = mass_formed[:, None] * ssp.L_lambda
L_observed = (light * T).sum(axis=0)                                   # the attenuated SED
```

The light that heats the dust uses the absorption opacity, because scattered light is not absorbed:

```python
from laplace_dust import absorption_opacity

k_abs = absorption_opacity(grains, grid.wavelength_A, eta=FIDUCIAL.eta, f_C=FIDUCIAL.f_C)
L_absorbed = (light * (1 - transmission_by_age(k_abs, ssp.age_yr, FIDUCIAL))).sum(axis=0)
```

For nebular lines, `transmission_lines(k, ssp.age_yr, ssp.Q_ion, mass_formed, FIDUCIAL)` weights the ages by their ionizing photons.
The grain tables cover 1000 A to 3 um.

### With JAX

The same functions accept JAX values, and `jit`, `grad` and `vmap` work for every parameter:

```python
import jax
from laplace_dust import FIDUCIAL, effective_opacity, galaxy_attenuation, load_ssp, load_wd01, paper_grid, sfh_constant, sfh_weights

jax.config.update("jax_enable_x64", True)                       # recommended: JAX uses 32-bit numbers by default
grid, ssp, grains = paper_grid(), load_ssp(), load_wd01("MW")
mass_formed = sfh_weights(ssp.age_yr, sfh_constant(ssp.age_yr, 1e9))


def A_1500(m0, eta):
    k = effective_opacity(grains, grid.wavelength_A, eta=eta, f_C=FIDUCIAL.f_C)
    return galaxy_attenuation(k, ssp.age_yr, ssp.L_lambda, mass_formed, FIDUCIAL.replace(m0=m0, eta=eta))[grid.index["1500"]]


value_and_gradient = jax.jit(jax.value_and_grad(A_1500, argnums=(0, 1)))
print(value_and_gradient(0.5, 0.5))
```

Inside `jit` a function cannot raise an error, so a wavelength outside the grain table or an $s_{\rm old}$ too large for
$\theta_0/m_0$ gives NaN. The gradient with respect to $s_{\rm old}$ is zero at the default of 0.05, where $R$ is at its lower limit.

## Notebooks

1. [From an extinction curve to a galaxy SED](https://github.com/suchethac/laplace-dust/blob/main/notebooks/01_from_extinction_to_sed.ipynb): the package step by step, with sliders.
2. [Fit a spectrum with JAX and BlackJAX](https://github.com/suchethac/laplace-dust/blob/main/notebooks/02_fit_a_spectrum_with_jax.ipynb): the dust parameters of one galaxy, with a corner plot.
3. [From your grains and dust columns to a galaxy SED](https://github.com/suchethac/laplace-dust/blob/main/notebooks/03_from_dust_columns_to_sed.ipynb): your own extinction curve, the geometries of the paper's Table 1, and any histogram of dust columns.
4. [CIGALE](https://github.com/suchethac/laplace-dust/blob/main/notebooks/04_use_in_cigale.ipynb): fits of 40 mock galaxies, with and without infrared data.
5. [BAGPIPES](https://github.com/suchethac/laplace-dust/blob/main/notebooks/05_use_in_bagpipes.ipynb): the setup and a best fit to mock photometry.
6. [Prospector](https://github.com/suchethac/laplace-dust/blob/main/notebooks/06_use_in_prospector.ipynb): the setup and a best fit to mock photometry.
7. [NGC 628 in CIGALE](https://github.com/suchethac/laplace-dust/blob/main/notebooks/07_ngc628_in_cigale.ipynb): the Laplace dust model and the modified Calzetti form fitted to the photometry of NGC 628 (Dale et al. 2017), the NGC 628 example of the paper.

`pip install "laplace-dust[notebooks]"` installs what notebooks 1 and 2 need. Notebooks 4 to 7 also need the SED code itself.

## The Laplace dust model

The transmission of stars of age $t$ is the product of two gamma layers, with width $\theta(t) = {\rm Var}(\tau_V)/\langle\tau_V\rangle$:

$$T(\hat\kappa, t) = \left[1+\theta(t)\,\hat\kappa\right]^{-m(t)/\theta(t)}\left[1+\theta_{\rm bc}\,\hat\kappa\right]^{-m_{\rm bc}e^{-t/10\,{\rm Myr}}/\theta_{\rm bc}},$$

$$m(t) = m_0\,(t/1\,{\rm Gyr})^{-\beta_{\rm age}}, \qquad
\theta(t) = \theta_0\left[1 + (R-1)\left(1-e^{-t/1\,{\rm Gyr}}\right)\right],$$

with $\theta_0 = m_0\,(\theta_0/m_0)$ and $R = s_{\rm old}^2/(\theta_0/m_0)$, so that $s_{\rm old}$ is the relative scatter of the
old-star columns.  The effective opacity is $\hat\kappa_\lambda = \kappa_\lambda(1-\omega_\lambda)^\eta/[\kappa_V(1-\omega_V)^\eta]$ for
the WD01 grains with the small carbonaceous grains scaled by $f_C$.  The paper's inference interpolates this opacity
linearly between mixtures tabulated every 0.05 in $f_C$; this package mixes the grains at $f_C$ itself, a difference of
about $10^{-4}$ of $\hat\kappa_\lambda$.

| Parameter | Symbol | Default | Meaning |
|---|---|---|---|
| `m0` | $m_0$ | 0.42 | mean diffuse column at 1 Gyr (V-band optical depth) |
| `beta_age` | $\beta_{\rm age}$ | 0.05 | age slope of the diffuse column |
| `theta_rel` | $\theta_0/m_0$ | 1.25 | relative width of the youngest stars' diffuse columns |
| `m_bc` | $m_{\rm bc}$ | 5.3 | mean birth-cloud column of the youngest stars (V-band optical depth) |
| `theta_bc_rel` | $\theta_{\rm bc}/m_{\rm bc}$ | 0.75 | relative width of the birth-cloud columns; constant in age |
| `s_old` | $s_{\rm old}$ | 0.05 | relative scatter of the old-star columns, a nearly uniform screen |
| `f_C` | $f_C$ | 0.5 | small carbonaceous grains relative to the MW (the 2175 A bump) |
| `eta` | $\eta$ | 0.6 | scattering index of the effective opacity |

These are the values of `FIDUCIAL`. When the inclination $i$ of a galaxy is known, the paper recommends $\eta(i) = 0.34 + 0.78\cos i$, with a band of
$-0.50/+0.69$ about the line (`scattering_index`).

`PRIOR_SUPPORT` and `POSTERIOR` have the priors and the result of the paper's calibration of the fiducial model (a fit to galaxy populations), and `load_posterior()` gives 2000 of its draws. The calibration
holds `f_C` at 0.5 and has a prior on `beta_age` from the TNG50 images. Use them to reproduce the paper, not as priors for one galaxy. `POSTERIOR["sigma_bc"]` is the scatter of $\log m_{\rm bc}$
between galaxies. It applies to models of galaxy populations (default 0.43 dex, range 0.15 to 0.8 in the paper), so `DustParams`, which describes one galaxy, does not have it.

**Changed in version 0.1.2:** `FIDUCIAL` and the defaults of `DustParams` have the values above. Versions 0.1.0 and 0.1.1 had the values of an earlier calibration, which the paper
does not use. To reproduce results of those versions, use `JOINT_FIT`, or `FIDUCIAL_Z1` for z ~ 1.

## What is in the repository

| Folder | Contents |
|---|---|
| `laplace_dust/` | the package: the model (`model.py`), the column distributions of the paper (`families.py`), grains, stellar populations, and their data |
| `sed_codes/` | the files for CIGALE, BAGPIPES and Prospector |
| `notebooks/` | the seven notebooks |
| `figures/` | the scripts and data of the paper's figures |
| `tests/` | checks against the numbers in the paper and against the paper's analysis code |

## Reproducing the figures and tables

From a copy of the repository, with `pip install "laplace-dust[figures]"`, `sh figures/make_all.sh` draws the 18 figures of the paper (18 PDFs) into `figures/output/`; with matplotlib 3.10.9, all of them are pixel-identical to the printed figures at 100 dpi (see `figures/README.md`).
`figures/README.md` gives the script, its inputs, and whether the data are recomputed here or shipped:

- **Recomputed with this package** (`prep_*` then `plot_*`): the data that need only the model, the grain tables and
  the SSP table: the synthetic galaxy (Figures 01 and 02), the Monte Carlo scattering slabs (Figure E1) and the grain
  model (Figure D1, grain panels).
- **Drawn from shipped data** (`plot_*` only): the comparisons with radiative transfer on the TNG50-SKIRT images, with
  published attenuation curves, and with galaxy populations and simulated star formation histories. Those pipelines
  need data that cannot be shipped (the images require a TNG API key) and are not rerun here; their results ship as
  one JSON file per figure in `figures/data/`.

The fixed inputs are the grain tables (`data/grains/`), the SSP table (`data/ssp/`) and the figure data; where each
comes from, how to rebuild it and what to cite is in `laplace_dust/data/PROVENANCE.md`.

The tables of the paper map to the code as follows: the table of column distributions and their transforms is
`laplace_dust/families.py`; the table of default values and recommended ranges is `FIDUCIAL` and `RECOMMENDED_RANGES` in
`laplace_dust/model.py`, and the table of the calibration is `PRIOR_SUPPORT` and `POSTERIOR`. The inference behind the posterior is not rerun here.

`figures/data/attenuation_curves.json` has the 36 published attenuation curves that the paper fits, with the reference, formula and
wavelength range of each. Figure H1 draws eight of them (`figures/data/H1_lit.json`).

## Citing

Please cite the paper and this repository (`CITATION.cff`). The grain tables derive from Weingartner & Draine (2001),
Draine (2003) and Li & Draine (2001); the SSP table from FSPS (Conroy et al. 2009, 2010) with MIST (Choi et al.
2016) and C3K; see `laplace_dust/data/PROVENANCE.md` for what to cite when you use them.

## License

BSD 3-Clause.
