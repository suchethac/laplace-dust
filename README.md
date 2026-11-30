# laplace-dust

Companion code for **A Laplace-Transform Formulation of Galaxy Dust Attenuation** (S. Cooray, *ApJ*, in review):
a minimal, readable implementation of the model, a tutorial notebook, and the scripts behind the figures of the paper.
The production implementation for SED inference is in the `tengri` code (Cooray, in preparation); this repository is
the version meant to be read.

## The model in three lines

1. Stars of age $t$ are seen through a distribution of V-band optical depths $P(\tau_V\,|\,t)$, and the fraction of
   their light that escapes at wavelength $\lambda$ is the Laplace transform of that distribution at the opacity
   normalized at V: $T_\lambda(t) = \langle e^{-\hat\kappa_\lambda\tau_V}\rangle$.
2. The columns at each stellar age are gamma distributed, which gives the closed form
   $T = [1+\theta(t)\hat\kappa_\lambda]^{-m(t)/\theta(t)}$, with a mean column $m(t)$ that falls with age and carries a
   birth-cloud term, and a clump depth $\theta(t)$ that differs between the youngest and the old stars.
3. The galaxy SED is the sum over stellar ages weighted by the star formation history, so it stays linear in the SFH
   and $A_V$ is an outcome of the geometry; scattering enters through the effective opacity
   $\kappa_\lambda(1-\omega_\lambda)^\eta$ with a scattering index $\eta$.

## Install

```bash
pip install git+https://github.com/suchethac/laplace-dust            # the package: numpy only
pip install "laplace-dust[figures] @ git+https://github.com/suchethac/laplace-dust"   # plus matplotlib, scipy, scienceplots for the figures
```

Start with `notebooks/01_laplace_dust_tutorial.ipynb`, which builds the model step by step in the order of the paper's
formulation.

## Ten lines for your own SED code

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
the ionizing photons of each age. The functions use only `exp`, `log1p`, powers and sums, so porting them to
`jax.numpy` for automatic differentiation is a matter of replacing `np` with `jax.numpy`; the gradients of $\ln T$ for
the gamma family are also closed forms (`dlnT_dtau`, `dlnT_dtheta`).

## The model

Stars of age $t$ see gamma-distributed V-band columns with mean $m(t)$ and width $\theta(t) = {\rm Var}(\tau_V)/\langle\tau_V\rangle$,
so the transmitted fraction of their light is the Laplace transform of that distribution at the effective opacity $\hat\kappa_\lambda$:

$$T(\hat\kappa, t) = \left[1+\theta(t)\,\hat\kappa\right]^{-m(t)/\theta(t)},$$

$$m(t) = m_0\left[(t/1\,{\rm Gyr})^{-\beta} + A_{\rm bc}\,e^{-t/10\,{\rm Myr}}\right], \qquad
\theta(t) = \theta_0\left[1 + (R-1)\left(1-e^{-t/1\,{\rm Gyr}}\right)\right],$$

with $\theta_0 = m_0\,(\theta_0/m_0)$ and $R = s_{\rm old}^2/(\theta_0/m_0)$, so that $s_{\rm old}$ is the relative scatter of the
old-star columns.  The effective opacity is $\hat\kappa_\lambda = \kappa_\lambda(1-\omega_\lambda)^\eta/[\kappa_V(1-\omega_V)^\eta]$ for
the WD01 grains with the small carbonaceous grains scaled by $f_C$ (the paper's inference interpolates this opacity
linearly between mixtures tabulated every 0.05 in $f_C$; this package mixes the grains at $f_C$ itself, a difference of
about $10^{-4}$ of $\hat\kappa_\lambda$).  The galaxy SED is $L^{\rm obs}_\lambda = \sum_t w_t L_\lambda(t)
T_\lambda(t)$, so $A_V$ is an outcome of the geometry and the star formation history.

| Parameter | Symbol | Prior | Default | Meaning |
|---|---|---|---|---|
| `m0` | $m_0$ | log-uniform, $10^{-2}$ to $10$ | 0.53 | column at 1 Gyr |
| `beta` | $\beta$ | 0 to 0.3 | 0.19 | age slope of the column |
| `A_bc` | $A_{\rm bc}$ | log-uniform, $10^{-0.2}$ to $10$ | 4.3 | birth-cloud column in units of $m_0$ |
| `theta_rel` | $\theta_0/m_0$ | log-uniform, $10^{-0.6}$ to $10^{0.9}$ | 3.4 | relative width of the youngest stars' columns |
| `s_old` | $s_{\rm old}$ | 0 to 1.73 | 0.54 | relative scatter of the old-star columns (the paper's 95% limit is 1.05) |
| `f_C` | $f_C$ | 0 to 1 | 0.18 (z ~ 0), 0.49 (z ~ 1) | small carbonaceous grains relative to the MW (the 2175 A bump) |
| `eta` | $\eta$ | 0 to 2 | 0.90 | scattering index of the effective opacity |

The defaults are the joint posterior medians of the paper (`FIDUCIAL`, with the z ~ 0 grains; `FIDUCIAL_Z1` has the z ~ 1
grains); $s_{\rm old}$ is only bounded from above by the data, and 0.54 is the value drawn in the paper's figures.  The
priors are the uniform ranges of the paper's table of parameters (`PRIOR_SUPPORT`).  They correspond to the manuscript at
commit `f9ea0c90` of the paper's repository and to its final joint inference of the z ~ 0 and z ~ 1 data (run
`Eeta_ixxf05600`, with the z ~ 0 prior on $f_C$ starting at 0).
For one galaxy, the paper recommends an inclination prior on $\eta$ from the TNG50-SKIRT images:
$\eta(i) = 0.344 + 0.776\cos i$, with a band of $-0.50/+0.69$ about the line, and a flat prior of 0.1 to 1.6
when the inclination is unknown.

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
  data/         grain tables, the SSP table, one JSON per paper figure, and PROVENANCE.md (where every number comes from)
notebooks/      01_laplace_dust_tutorial.ipynb (built by build_tutorial.py)
figures/        prep_* recompute a figure's data with this package; plot_* draw the figures from the shipped data;
                make_all.sh runs everything; README.md says what each figure needs
tests/          the numbers that pin the implementation to the paper, and the model against the paper's analysis code
                on a grid of parameters (reference_model_e.json, written by make_reference.py)
```

## Reproducing the figures and tables

`sh figures/make_all.sh` draws all 20 figures of the paper (22 PDFs) into `figures/output/`, each as printed. For each figure,
`figures/README.md` gives the script, its inputs, and whether the data are recomputed here or shipped:

- **Recomputed with this package** (`prep_*` then `plot_*`): the data that need only the model, the grain tables and
  the SSP table: the synthetic galaxy (Figures 1 and 2), the Monte Carlo scattering slabs (Figure 16) and the grain
  model (Figure 17).
- **Drawn from shipped data** (`plot_*` only): the comparisons with radiative transfer on the TNG50-SKIRT images, with
  published attenuation curves, and with galaxy populations and simulated star formation histories. Those pipelines
  need data that cannot be shipped (the images require a TNG API key) and are not rerun here; their results ship as
  one JSON file per figure in `laplace_dust/data/figdata/`.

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
