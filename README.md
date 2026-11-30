# laplace-dust

Companion code for **A Laplace-Transform Formulation of Galaxy Dust Attenuation** (S. Cooray, *ApJ*, in review):
a minimal, readable implementation of the model, a tutorial notebook, and the scripts behind every figure of the paper.
The production implementation for SED inference is in the `tengri` code (Cooray, in preparation); this repository is
the version meant to be read.

## The idea in five lines

1. Stars of age $t$ are seen through a distribution of V-band optical depths $P(\tau_V\,|\,t)$.
2. The fraction of their light that escapes at wavelength $\lambda$ is the Laplace transform of that distribution,
   evaluated at the opacity normalized at V: $T_\lambda(t) = \langle e^{-\hat\kappa_\lambda\tau_V}\rangle$.
   A gamma distribution of columns gives the closed form $(1+\theta\hat\kappa)^{-\langle\tau_V\rangle/\theta}$.
3. In the paper's model the columns at each stellar age are gamma distributed, with a mean $m(t)$ that falls with age and
   carries a birth-cloud term, and a width $\theta(t)$ that grows from the youngest to the old stars.
4. The galaxy SED is the sum over stellar ages weighted by the star formation history, so it stays linear in the SFH,
   and $A_V$ is an outcome of the geometry rather than a parameter.
5. Scattering enters through an effective opacity $\kappa_\lambda(1-\omega_\lambda)^\eta$; the fit gives $\eta=0.90$.

## Install

```bash
pip install git+https://github.com/suchethac/laplace-dust            # the package: numpy only
pip install "laplace-dust[figures] @ git+https://github.com/suchethac/laplace-dust"   # plus matplotlib, scipy, scienceplots for the figures
```

Start with `notebooks/01_laplace_dust_tutorial.ipynb`, which builds the model step by step in the order of the paper's
formulation and reproduces its worked numbers.

## Ten lines for your own SED code

```python
from laplace_dust import load_wd01, effective_opacity, FIDUCIAL, transmission_by_age

grains = load_wd01("MW")                                                        # WD01 MW grains, or any tabulated opacity + albedo
k = effective_opacity(grains, wavelength_A, eta=FIDUCIAL.eta, f_C=FIDUCIAL.f_C)  # opacity normalized at V, with scattering (eq. for eta)
T = transmission_by_age(k, ssp_age_yr, FIDUCIAL)                                 # (n_age, n_lambda): one gamma transform per age
L_observed = (mass_formed[:, None] * L_ssp * T).sum(axis=0)                      # the attenuated SED, linear in the SFH
L_absorbed = (mass_formed[:, None] * L_ssp * (1 - T)).sum(axis=0)                # what the dust absorbs, for your dust emission model
```

Here `L_ssp` are your SSP spectra per unit mass formed on `wavelength_A`, and `mass_formed` is the mass formed in each
age bin. Nebular lines see `transmission_lines(k, FIDUCIAL)`. The functions use only `exp`, `log1p`, powers and sums,
so porting them to `jax.numpy` for automatic differentiation is a matter of replacing `np` with `jax.numpy`; the
gradients of $\ln T$ for the gamma family are also closed forms (`dlnT_dtau`, `dlnT_dtheta`). The production
implementation for SED inference is in the `tengri` code.

## The model

Stars of age $t$ see gamma-distributed V-band columns with mean $m(t)$ and width $\theta(t) = {\rm Var}(\tau_V)/\langle\tau_V\rangle$,
so the transmitted fraction of their light is the Laplace transform of that distribution at the effective opacity $\hat\kappa_\lambda$:

$$T(\hat\kappa, t) = \left[1+\theta(t)\,\hat\kappa\right]^{-m(t)/\theta(t)},$$

$$m(t) = m_0\left[(t/1\,{\rm Gyr})^{-\beta} + A_{\rm bc}\,e^{-t/10\,{\rm Myr}}\right], \qquad
\theta(t) = \theta_0\left[1 + (R-1)\left(1-e^{-t/1\,{\rm Gyr}}\right)\right],$$

with $\theta_0 = m_0\,(\theta_0/m_0)$ and $R = s_{\rm old}^2/(\theta_0/m_0)$, so that $s_{\rm old}$ is the relative scatter of the
old-star columns.  The effective opacity is $\hat\kappa_\lambda = \kappa_\lambda(1-\omega_\lambda)^\eta/[\kappa_V(1-\omega_V)^\eta]$ for
the WD01 grains with the small carbonaceous grains scaled by $f_C$ (the paper's fits interpolate this opacity linearly
between mixtures tabulated every 0.05 in $f_C$; this package mixes the grains at $f_C$ itself, a difference below
$1.2\times10^{-4}$ of $\hat\kappa_\lambda$).  The galaxy SED is $L^{\rm obs}_\lambda = \sum_t w_t L_\lambda(t)
T_\lambda(t)$, so $A_V$ is an outcome of the geometry and the star formation history.

| Parameter | Symbol | Prior | Default | Meaning |
|---|---|---|---|---|
| `m0` | $m_0$ | log-uniform, $10^{-2}$ to $10$ | 0.53 | column at 1 Gyr |
| `beta` | $\beta$ | 0 to 0.3 | 0.19 | age slope of the column |
| `A_bc` | $A_{\rm bc}$ | log-uniform, $10^{-0.2}$ to $10$ | 4.3 | birth-cloud column in units of $m_0$ |
| `theta_rel` | $\theta_0/m_0$ | log-uniform, $10^{-0.6}$ to $10^{0.9}$ | 3.4 | relative width of the youngest stars' columns |
| `s_old` | $s_{\rm old}$ | 0 to 1.73 | 0.54 | relative scatter of the old-star columns (the paper's 95% limit is 1.05) |
| `f_C` | $f_C$ | 0 to 1.5 | 0.18 (z ~ 0), 0.49 (z ~ 1) | small carbonaceous grains relative to the MW (the 2175 A bump) |
| `eta` | $\eta$ | 0 to 2 | 0.90 | scattering index of the effective opacity |

The defaults are the joint posterior medians of the paper (`FIDUCIAL`, with the z ~ 0 grains; `FIDUCIAL_Z1` has the z ~ 1
grains); $s_{\rm old}$ is only bounded from above by the data, and 0.54 is the value drawn in the paper's figures.  The
priors are the uniform ranges of the paper's table of parameters (`PRIOR_SUPPORT`).
For one galaxy, the paper recommends an inclination prior on $\eta$ from the TNG50-SKIRT images:
$\eta(i) = 0.344 + 0.776\cos i$, with a band of $-0.50/+0.69$ about the line, and a flat prior of 0.1 to 1.6
when the inclination is unknown.

## What is here

```
laplace_dust/
  families.py   closed-form transmissions of the column distributions (screen, covering, gamma, Poisson clumps, slab,
                sphere, stable, tempered stable, lognormal), layers and mixtures, and the gradients of the gamma family
  grains.py     the WD01 grain tables and the effective opacity with scattering index eta and bump abundance f_C
  grid.py       the paper's wavelength grid (140 points 1250-10000 A plus six landmarks)
  ssp.py        the shipped solar-metallicity MIST+C3K SSP table and simple star formation histories
  model.py      the model of the paper: DustParams, FIDUCIAL, m(t) and theta(t), the transmissions by age, the galaxy
                attenuation curve
  data/         grain tables, the SSP table, one JSON per paper figure, and PROVENANCE.md (where every number comes from)
notebooks/      01_laplace_dust_tutorial.ipynb (built by build_tutorial.py)
figures/        prep_* recompute a figure's data with this package; plot_* draw all 14 figures from the shipped data;
                make_all.sh runs everything; README.md says what each figure needs
tests/          the numbers that pin the implementation to the paper, and the model against the paper's analysis code
                on a grid of parameters (reference_model_e.json, written by make_reference.py)
```

## The figures of the paper

`sh figures/make_all.sh` draws all 14 figures of the manuscript into `figures/output/` from the shipped data, and
recomputes Figures 1, 2, 3, 4, 12 and 14 from scratch with this package (the synthetic galaxy, the grain model, the
one-parameter-at-a-time sweep, the column distributions, and the Monte Carlo scattering slabs). The other figures
compare with radiative transfer on the TNG50-SKIRT images, with the Narayanan et al. (2018) attenuation curves, and
with populations built on simulated star formation histories; those pipelines need data that cannot be shipped (the
images are behind a TNG API key) and are not rerun here, so their results ship as data with their provenance in
`laplace_dust/data/PROVENANCE.md`.

## Citing

Please cite the paper and this repository (`CITATION.cff`). The grain tables derive from Weingartner & Draine (2001),
Draine (2003) and Li & Draine (2001); the SSP table from FSPS (Conroy et al. 2009, 2010) with MIST (Choi et al.
2016) and C3K; see `laplace_dust/data/PROVENANCE.md` for what to cite when you use them.

## License

BSD 3-Clause.
