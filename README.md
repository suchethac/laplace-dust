# laplace-dust

laplace-dust computes galaxy dust attenuation as a Laplace transform of the star-dust geometry, with closed-form gamma
distributions of the dust columns at each stellar age.  It is the companion code of the paper "A Laplace-Transform Formulation
of Galaxy Dust Attenuation" (S. Cooray, ApJ, in review), with a tutorial and the scripts behind its figures.

The production implementation for SED inference is in the `tengri` code (Cooray, in preparation); this repository is
the version meant to be read.

## The model in three lines

1. Stars of age $t$ are seen through a distribution of V-band optical depths $P(\tau_V\,|\,t)$, and the fraction of
   their light that escapes at wavelength $\lambda$ is the Laplace transform of that distribution at the opacity
   normalized at V: $T_\lambda(t) = \langle e^{-\hat\kappa_\lambda\tau_V}\rangle$.
2. Two independent gamma layers per stellar age: the diffuse dust has mean $m(t) = m_0\,(t/1\,{\rm Gyr})^{-\beta_{\rm age}}$
   and width $\theta(t)$; the birth clouds have mean $m_{\rm bc}\,e^{-t/10\,{\rm Myr}}$ and constant width $\theta_{\rm bc}$.
   The two transmissions are multiplied, each in the closed gamma form $[1+\theta\hat\kappa_\lambda]^{-m/\theta}$.
3. The galaxy SED is the sum over stellar ages weighted by the star formation history, so it stays linear in the SFH
   and $A_V$ is an outcome of the geometry; scattering enters through the effective opacity
   $\kappa_\lambda(1-\omega_\lambda)^\eta$ with a scattering index $\eta$, and small carbonaceous grains through $f_C$.

## Install

```bash
pip install laplace-dust              # needs only numpy
pip install "laplace-dust[jax]"       # with JAX, for gradients and jit
pip install "laplace-dust[notebooks]" # with what the notebooks need
```

Start with the notebooks:

1. [From an extinction curve to a galaxy SED](https://github.com/suchethac/laplace-dust/blob/main/notebooks/01_from_extinction_to_sed.ipynb): the package step by step, with sliders.
2. [Fit a spectrum with JAX and BlackJAX](https://github.com/suchethac/laplace-dust/blob/main/notebooks/02_fit_a_spectrum_with_jax.ipynb): constrain the dust parameters of one galaxy.
3. [Use it in CIGALE](https://github.com/suchethac/laplace-dust/blob/main/notebooks/03_use_in_cigale.ipynb): a CIGALE module, and fits of 40 mock galaxies with and without infrared data.
4. [Use it in BAGPIPES](https://github.com/suchethac/laplace-dust/blob/main/notebooks/04_use_in_bagpipes.ipynb) and 5. [in Prospector](https://github.com/suchethac/laplace-dust/blob/main/notebooks/05_use_in_prospector.ipynb): the setup, up to the likelihood.

The adapters for the three codes are single files in [`sed_codes/`](https://github.com/suchethac/laplace-dust/tree/main/sed_codes). None of them changes the code it plugs into.

An interactive explorer of the model is at https://suchethacooray.com/laplace-dust-explorer/ .

## Using the model in your SED code

```python
from laplace_dust import FIDUCIAL, effective_opacity, load_ssp, load_wd01, paper_grid, sfh_constant, sfh_weights, transmission_by_age

grid = paper_grid()                                                                   # the paper's wavelengths, 1250 to 10000 A
ssp = load_ssp()                                                                      # shipped SSP spectra per unit mass formed; use your own instead
grains = load_wd01("MW")                                                              # WD01 MW grains, or any tabulated opacity and albedo
k = effective_opacity(grains, grid.wavelength_A, eta=FIDUCIAL.eta, f_C=FIDUCIAL.f_C)  # opacity normalized at V, with scattering
T = transmission_by_age(k, ssp.age_yr, FIDUCIAL)                                      # (n_age, n_wavelength): one gamma transform per age
mass_formed = sfh_weights(ssp.age_yr, sfh_constant(ssp.age_yr, 1e9))                  # constant star formation over the last 1 Gyr
L_observed = (mass_formed[:, None] * ssp.L_lambda * T).sum(axis=0)                    # the attenuated SED, linear in the SFH
L_absorbed = (mass_formed[:, None] * ssp.L_lambda * (1 - T)).sum(axis=0)              # what the dust absorbs, for your dust emission model
```

Nebular lines see `transmission_lines(k, ssp.age_yr, ssp.Q_ion, mass_formed, FIDUCIAL)`, the transmission weighted by
the ionizing photons of each age.  The gradients of $\ln T$ with respect to the gamma parameters are closed forms
(`dlnT_dtau`, `dlnT_dtheta`).

### With JAX

The same functions accept JAX values. They use `jax.numpy` when an input is a JAX array and numpy otherwise, so `jit`, `grad` and
`vmap` work for every parameter, and JAX is not needed if you do not use it.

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

Inside `jit` a function cannot raise an error, so a wavelength outside the grain table or an $s_{\rm old}$ outside the range of the
paper gives NaN. The gradient with respect to $s_{\rm old}$ is zero at the paper's value of 0.05, where $R$ is at its lower limit.

## The model

The transmission of stars of age $t$ is the product of two gamma layers, with width $\theta(t) = {\rm Var}(\tau_V)/\langle\tau_V\rangle$:

$$T(\hat\kappa, t) = \left[1+\theta(t)\,\hat\kappa\right]^{-m(t)/\theta(t)}\left[1+\theta_{\rm bc}\,\hat\kappa\right]^{-m_{\rm bc}e^{-t/10\,{\rm Myr}}/\theta_{\rm bc}},$$

$$m(t) = m_0\,(t/1\,{\rm Gyr})^{-\beta_{\rm age}}, \qquad
\theta(t) = \theta_0\left[1 + (R-1)\left(1-e^{-t/1\,{\rm Gyr}}\right)\right],$$

with $\theta_0 = m_0\,(\theta_0/m_0)$ and $R = s_{\rm old}^2/(\theta_0/m_0)$, so that $s_{\rm old}$ is the relative scatter of the
old-star columns.  The effective opacity is $\hat\kappa_\lambda = \kappa_\lambda(1-\omega_\lambda)^\eta/[\kappa_V(1-\omega_V)^\eta]$ for
the WD01 grains with the small carbonaceous grains scaled by $f_C$.  The paper's inference interpolates this opacity
linearly between mixtures tabulated every 0.05 in $f_C$; this package mixes the grains at $f_C$ itself, a difference of
about $10^{-4}$ of $\hat\kappa_\lambda$.

| Parameter | Symbol | Prior | Default | Posterior (median, 16% and 84% offsets) | Meaning |
|---|---|---|---|---|---|
| `m0` | $m_0$ | log-uniform, $10^{-2}$ to $10$ | 0.50 | 0.50 +0.08 -0.08 | column at 1 Gyr |
| `beta_age` | $\beta_{\rm age}$ | 0 to 0.3 | 0.13 | 0.13 +0.08 -0.08 | age slope of the diffuse column |
| `theta_rel` | $\theta_0/m_0$ | log-uniform, $10^{-0.6}$ to $10^{0.9}$ | 1.7 | 1.7 +0.9 -0.6 | relative width of the youngest stars' diffuse columns |
| `m_bc` | $m_{\rm bc}$ | log-uniform, $10^{-2.5}$ to $10^{1.5}$ | 2.7 | 2.7 +1.9 -1.8 | mean birth-cloud column of the youngest stars (absolute V-band optical depth) |
| `theta_bc_rel` | $\theta_{\rm bc}/m_{\rm bc}$ | log-uniform prior on $\theta_{\rm bc}$, $10^{-2}$ to $10^{2}$ | 0.70 | 0.65 +0.18 -0.30 | birth-cloud clump depth in units of $m_{\rm bc}$; constant in age |
| `sigma_bc` | $\sigma_{\rm bc}$ | $[0, 0.8]$ | not in `DustParams` | 0.44 +0.12 -0.09 | scatter of $\log_{10} m_{\rm bc}$ (galaxy to galaxy; not a field of `DustParams`) |
| `s_old` | $s_{\rm old}$ | fixed, no prior | 0.05 | fixed | relative scatter of the old-star columns, a nearly uniform screen |
| `f_C` | $f_C$ | 0 to 1 | 0.037 (z ~ 0), 0.43 (z ~ 1) | 0.04 +0.05 -0.03 (z ~ 0), 0.43 +0.04 -0.03 (z ~ 1) | small carbonaceous grains relative to the MW (the 2175 A bump) |
| `eta` | $\eta$ | 0 to 1 | 0.50 | 0.50 +0.12 -0.11 | scattering index of the effective opacity |

`FIDUCIAL` is the paper's reference point, the point at which its figures are drawn, with values rounded to two significant
figures; `FIDUCIAL_Z1` has the z ~ 1 grains. `POSTERIOR` holds the joint inference of the final model (the medians and
16% and 84% values of the paper's Table 3, unrounded from the chains). The medians agree with `FIDUCIAL` except for the
ratio $\theta_{\rm bc}/m_{\rm bc}$ (0.70 at the reference point, 0.65 as the posterior median of the ratio).
The priors are those of the paper's table of parameters (`PRIOR_SUPPORT`), and the joint inference of the final model gives
the reference point.
For one galaxy, the paper recommends an inclination prior on $\eta$ from the TNG50-SKIRT images:
$\eta(i) = 0.34 + 0.78\cos i$, with a band of $-0.50/+0.69$ about the line. When the inclination is unknown, it
recommends a flat prior from 0.1 to 1.6. (The prior from 0 to 1 in the table is that of the paper's joint fit.)

## What is here

```
laplace_dust/
  families.py   transmissions of the column distributions of the paper's table of geometries: screen, covering fraction,
                slab, sphere, Poisson clumps, gamma, gamma plus unobscured, lognormal (numerical), independent layers, and
                clumps with a spectrum of depths (tempered_stable; stable is its untempered limit); mixtures, a numerical
                transform of any tabulated distribution (laplace_numeric, which covers the beta and mega-grain rows), and the
                gradients of the gamma family
  grains.py     the WD01 grain tables and the effective opacity with scattering index eta and bump abundance f_C
  grid.py       the paper's wavelength grid (140 points 1250-10000 A plus six landmarks)
  ssp.py        the shipped solar-metallicity MIST+C3K SSP table and simple star formation histories
  model.py      the model of the paper: DustParams, FIDUCIAL, m(t) and theta(t), the transmissions by age, the galaxy
                attenuation curve
  data/         grain tables, the SSP table, the posterior draws, and PROVENANCE.md (where every number comes from)
notebooks/      the notebooks, built from cells_*.py by build_notebooks.py
sed_codes/      the model as a CIGALE module, a BAGPIPES dust type and a Prospector source
figures/        prep_* recompute a figure's data with this package; plot_* draw the figures from the shipped data;
                make_all.sh runs everything; README.md says what each figure needs
tests/          the numbers that pin the implementation to the paper, and the model against the paper's analysis code
                on a grid of parameters (reference.json, written by make_reference.py)
```

## Reproducing the figures and tables

From a copy of the repository, with `pip install "laplace-dust[figures]"`, `sh figures/make_all.sh` draws the 19 figures of the paper (19 PDFs) into `figures/output/`; with matplotlib 3.10.9, 17 of them are pixel-identical to the printed figures at 100 dpi, and Figures 8 and 9 differ in under 1% of pixels (see `figures/README.md`).
`figures/README.md` gives the script, its inputs, and whether the data are recomputed here or shipped:

- **Recomputed with this package** (`prep_*` then `plot_*`): the data that need only the model, the grain tables and
  the SSP table: the synthetic galaxy (Figures 01 and 02), the Monte Carlo scattering slabs (Figure D1) and the grain
  model (Figure E1, grain panels).
- **Drawn from shipped data** (`plot_*` only): the comparisons with radiative transfer on the TNG50-SKIRT images, with
  published attenuation curves, and with galaxy populations and simulated star formation histories. Those pipelines
  need data that cannot be shipped (the images require a TNG API key) and are not rerun here; their results ship as
  one JSON file per figure in `figures/data/`.

The fixed inputs are the grain tables (`data/grains/`), the SSP table (`data/ssp/`) and the figure data; where each
comes from, how to rebuild it and what to cite is in `laplace_dust/data/PROVENANCE.md`.

The tables of the paper map to the code as follows: the table of column distributions and their transforms is
`laplace_dust/families.py`; the table of parameters is `PRIOR_SUPPORT` (priors) and `FIDUCIAL` (posterior medians) in
`laplace_dust/model.py`. The joint inference behind the posterior is not rerun here.

## Citing

Please cite the paper and this repository (`CITATION.cff`). The grain tables derive from Weingartner & Draine (2001),
Draine (2003) and Li & Draine (2001); the SSP table from FSPS (Conroy et al. 2009, 2010) with MIST (Choi et al.
2016) and C3K; see `laplace_dust/data/PROVENANCE.md` for what to cite when you use them.

## License

BSD 3-Clause.
