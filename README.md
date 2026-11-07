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
3. Independent dust layers multiply (birth cloud $\times$ diffuse dust); an unobscured fraction $f_u$ is a spike at $\tau_V=0$.
4. The galaxy SED is the sum over stellar ages weighted by the star formation history, so it stays linear in the SFH,
   and $A_V$ is an outcome of the geometry rather than a parameter.
5. Scattering enters through an effective opacity $\kappa_\lambda(1-\omega_\lambda)^\eta$, with $\eta=1$ for orientation-averaged light.

## Install

```bash
pip install git+https://github.com/suchethac/laplace-dust            # the package: numpy only
pip install "laplace-dust[figures] @ git+https://github.com/suchethac/laplace-dust"   # plus matplotlib, scipy, scienceplots for the figures
```

Start with `notebooks/01_laplace_dust_tutorial.ipynb`, which builds the model step by step in the order of Sections 2 and 3
of the paper and reproduces its worked numbers.

## Ten lines for your own SED code

```python
from laplace_dust import load_wd01, effective_opacity, FIDUCIAL, transmission_by_age

grains = load_wd01("MW")                                                        # WD01 MW grains, or any tabulated opacity + albedo
k = effective_opacity(grains, wavelength_A, eta=FIDUCIAL.eta, f_C=FIDUCIAL.f_C)  # opacity normalized at V, with scattering (eq. for eta)
T = transmission_by_age(k, ssp_age_yr, FIDUCIAL)                                 # (n_age, n_lambda): T_d T_bc below t_bc, T_d above
L_observed = (mass_formed[:, None] * L_ssp * T).sum(axis=0)                      # the attenuated SED, linear in the SFH
L_absorbed = (mass_formed[:, None] * L_ssp * (1 - T)).sum(axis=0)                # what the dust absorbs, for your dust emission model
```

Here `L_ssp` are your SSP spectra per unit mass formed on `wavelength_A`, and `mass_formed` is the mass formed in each
age bin. Nebular lines see `transmission_lines(k, FIDUCIAL)`. The functions use only `exp`, `log1p`, powers and sums,
so porting them to `jax.numpy` for automatic differentiation is a matter of replacing `np` with `jax.numpy`; the
gradients of $\ln T$ for the gamma family are also closed forms (`dlnT_dtau`, `dlnT_dtheta`). The production
implementation for SED inference is in the `tengri` code.

## The model

| Parameter | Symbol | Prior support | Fiducial | Meaning |
|---|---|---|---|---|
| `f_C` | $f_C$ | 0 to 1.5 | 0.34 | abundance of small carbonaceous grains relative to the MW (the 2175 A bump) |
| `eta` | $\eta$ | 0.4 to 1.6 | 1 | scattering index of the effective opacity; 1 for orientation-averaged light |
| `tau_d` | $\langle\tau_V\rangle_d$ | 0 to 3 | 0.85 | mean V-band column of the diffuse dust |
| `theta_d` | $\theta_d$ | 0.01 to 10 | 0.10 | clumpiness (width) of the diffuse columns |
| `f_u` | $f_u$ | 0 to 1 | 0.13 | fraction of light that bypasses the diffuse dust |
| `tau_bc` | $\langle\tau_V\rangle_{\rm bc}$ | 0 to 5 | 2.05 | mean V-band column of the birth clouds |
| `theta_bc` | $\theta_{\rm bc}$ | 0.01 to 10 | 0.31 | clumpiness of the birth-cloud columns |
| `t_bc` | $t_{\rm bc}$ | 1 to 10 Myr | 10 Myr | stars younger than this still sit in their birth clouds |

Diffuse dust seen by all stars: $T_d = f_u + (1-f_u)(1+\theta_d\hat\kappa)^{-\langle\tau_V\rangle_d/\theta_d}$.
Birth clouds seen by stars younger than $t_{\rm bc}$: $T_{\rm bc} = (1+\theta_{\rm bc}\hat\kappa)^{-\langle\tau_V\rangle_{\rm bc}/\theta_{\rm bc}}$.
Effective opacity: $\hat\kappa_\lambda = \kappa_\lambda(1-\omega_\lambda)^\eta/[\kappa_V(1-\omega_V)^\eta]$.
The fiducial values were calibrated on the Kriek & Conroy (2013) stacks; the prior supports are suggested ranges.

## What is here

```
laplace_dust/
  families.py   closed-form transmissions of the column distributions (screen, covering, gamma, Poisson clumps, slab,
                sphere, stable, tempered stable, lognormal), layers and mixtures, and the gradients of the gamma family
  grains.py     the WD01 grain tables and the effective opacity with scattering index eta and bump abundance f_C
  grid.py       the paper's wavelength grid (140 points 1250-10000 A plus six landmarks)
  ssp.py        the shipped solar-metallicity MIST+C3K SSP table and simple star formation histories
  model.py      the fiducial model: DustParams, FIDUCIAL, the transmissions by age, the galaxy attenuation curve
  data/         grain tables, the SSP table, one JSON per paper figure, and PROVENANCE.md (where every number comes from)
notebooks/      01_laplace_dust_tutorial.ipynb (built by build_tutorial.py)
figures/        prep_* recompute a figure's data with this package; plot_* draw all 14 figures from the shipped data;
                make_all.sh runs everything; README.md says what each figure needs
tests/          the four numbers that pin the implementation to the paper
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
