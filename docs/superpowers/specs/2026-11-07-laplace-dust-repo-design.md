# Laplace dust companion repository: design

Date: 2026-11-07. Source paper: "A Laplace-Transform Formulation of Galaxy Dust Attenuation" (S. Cooray, ApJ,
in review), worktree `~/writing-workspace/.claude/worktrees/paper-laplace-dust/projects/laplace_dust_attenuation/`
at commit c2e9bfc. Facts below were read from `2-formulation.tex`, `3-fiducial.tex`, `tables/params.tex`,
`tables/families.tex`, `analysis/sfh_model.py`, `analysis/wd01_model.py`, `analysis/figures/` and from the two
live paper sessions.

## 1. Intent

A public companion repository that makes the paper's model easy for astronomers to understand and to adopt:

1. a **minimal implementation** (numpy, JAX-compatible) with a comment on nearly every line;
2. a **tutorial notebook** that builds the idea step by step and reproduces the paper's worked numbers;
3. the **scripts behind every figure in the paper**, runnable from shipped data with one command.

The paper's `[CONFIRM]` placeholder for the repository URL and Zenodo DOI will point here. The paper says the
production implementation for SED inference comes in `tengri` (Cooray, in preparation); this repository is the
readable reference version, not an SED-fitting code.

## 2. Goals, non-goals, anti-goals

Goals

- A reader drops the fiducial model into their own SED code in about ten lines (`pip install`, then
  `effective_opacity` + `transmission`), with numpy arrays in and out; JAX works by swapping the array module.
- The notebook runs offline in under a minute with only numpy, scipy and matplotlib.
- `sh figures/make_all.sh` redraws all 14 figures of the manuscript from shipped data in under a minute; the
  figures whose inputs are the minimal implementation also recompute from scratch.
- Tests pin the code to the paper: closed forms against numerical Laplace transforms, the Section 2 worked
  example, the fiducial curves against the paper's own figure data, analytic gradients against finite differences.

Non-goals

- No filters, likelihoods, samplers, or SED fitting (point to `tengri`).
- No rerun of the heavy pipelines: TNG50-SKIRT images (6 GB, API key), Narayanan et al. 2018 populations,
  UniverseMachine/TNG300 SFH libraries, literature-law fits (they import `tengri`'s law registry). Their outputs
  ship as figure data with provenance notes.
- Nothing from the forthcoming high-z paper (fig_jwst, two-size grains, dust mass), and none of the figures that
  were cut from the manuscript (fig_grainmodels, fig_population, fig_tng, fig_fischera, fig_quad).

Anti-goals (would make it a failure even if it ran)

- Importing `tengri`, or needing the 1 GB SSP grid, to run the notebook or the tests.
- Any coined label from the drafting history in public text or identifiers: "Atlas" (say "TNG50-SKIRT images"),
  "Sightline Model", "UV ceiling", "ledger", "pooled", "corner solution", "pilot", "Paper I/II". Always
  "attenuation curve" or "extinction curve" (never bare "curve"), "small carbonaceous grains", "S18 priors",
  "KC13 priors", "N18 priors". American spelling, no em dashes.
- The TNG API key, any `~/.claude/jobs/...` path, or the owner's Gmail address anywhere in the repository.

## 3. Constraints

- Python >= 3.10. Core dependency: numpy only. `scipy` for the lognormal family and the tests; extras:
  `[figures]` matplotlib + scienceplots, `[jax]` jax, `[ssp]` h5py (full grid), `[grains]` dust_extinction
  (SMC-bar validation table and THEMIS; optional).
- Code style (owner's global rules): small functions, files under 400 lines, frozen dataclasses for parameters,
  never mutate inputs, explicit errors at the boundaries (wavelength range, parameter support).
- Comment on nearly every line, in plain astronomical language; equation labels of the paper quoted where a line
  implements one (e.g. `# eq:Td`).
- Figure scripts keep the paper's prep/plot split: `prep_*` computes and writes JSON, `plot_*` only draws.
- The paper is still being edited: cite figure labels, not numbers, inside the code; the figure number appears only
  in the file name and the README table, which is regenerated at the end.

## 4. The model the code implements (from the paper)

- Attenuation `A = -2.5 log10(L_obs / L_int)` (eq:Adef). Transmission of stars of age t is the Laplace transform
  of their column distribution at the opacity: `T(k) = <exp(-k tau_V)>` (eq:T, eq:Tlaplace), with
  `k = kappa_lambda / kappa_V` the opacity normalized at 5500 A.
- Scattering as an effective opacity (eq:eta): `k_eff = kappa (1-omega)^eta / [kappa_V (1-omega_V)^eta]`,
  eta = 1 for populations and orientation-averaged light; prior 0.4-1.6 for a single galaxy.
- Closed forms (Table tab:families): screen `exp(-tau0 k)`; covering `fu + (1-fu) exp(-tau0 k)`; gamma
  `(1+theta k)^(-<tau>/theta)` computed as `exp(-(<tau>/theta) log1p(theta k))`; gamma plus unobscured; Poisson
  clumps `exp[-N(1-exp(-tau_c k))]`; slab `(1-exp(-tau0 k))/(tau0 k)`; sphere; one-sided stable `exp(-a k^p)`;
  tempered stable; lognormal by Gauss-Hermite quadrature. Independent layers multiply; mixtures add.
- Fiducial geometry: `T_d = fu + (1-fu)(1+theta_d k)^(-tau_d/theta_d)` (eq:Td);
  `T_bc = (1+theta_bc k)^(-tau_bc/theta_bc)` (eq:Tbc); `T(t) = T_d T_bc` for `t < t_bc`, else `T_d`
  (eq:agemodel with a step); nebular lines see `T_d T_bc`.
- Galaxy attenuation curve: `A_gal = -2.5 log10[sum_t w_t L_lambda(t) T_lambda(t) / sum_t w_t L_lambda(t)]`
  with `w_t = psi(t) dt` (eq:Agal). `A_V` is an output, not a parameter.
- Analytic gradients of `ln T` for the gamma family (Section sec:compute).
- Parameters (tab:params): symbol, prior support, fiducial:
  `f_C` 0-1.5, 0.34; `eta` 0.4-1.6, 1; `<tau_V>_d` 0-3, 0.85; `theta_d` 0.01-10, 0.10; `f_u` 0-1, 0.13;
  `<tau_V>_bc` 0-5, 2.05; `theta_bc` 0.01-10, 0.31; `t_bc` 1-10 Myr, 10 Myr. Grains: WD01 MW (own rebuild).
  Naming: "fiducial grains" = WD01 MW with f_C = 0.34, eta = 1; "WD01 MW grains" alone means f_C = 1.
- Grains: the WD01 MW model rebuilt component by component (small carbonaceous grains "pah_vsg", graphite
  "carbon", "silicate") on `lam = geomspace(0.1, 3.0, 300) um`; a mixture is the linear sum of the components'
  extinction and scattering cross sections, `f_C` scales the pah_vsg component, and the albedo is formed after the
  sum. The repository ships this table (our own computed cross sections; no Mie code or optool data needed) and
  the SMC-bar table the same way.
- Wavelength grid of the paper's curves: `geomspace(1250, 10000, 140) A` plus the landmarks
  V 5500, B 4400, Hbeta 4861, Halpha 6563, 1500, 2175 A.

## 5. Layout

```
laplace-dust/
  README.md                      the idea in five lines; install; ten-line usage; figure table; citation
  LICENSE                        owner's call (default BSD-3-Clause)
  CITATION.cff                   paper + Zenodo DOI placeholder
  pyproject.toml                 package laplace_dust; extras figures, jax, ssp, grains, dev
  laplace_dust/
    __init__.py                  the public names
    families.py                  closed-form transmissions of tab:families; laplace_numeric(); layers(); mixture()
    grains.py                    GrainModel (frozen); load_wd01("MW"|"SMC_bar"); effective_opacity(model, eta, f_C, lam)
    model.py                     DustParams (frozen); FIDUCIAL; PRIOR_SUPPORT; transmission_diffuse/_birthcloud/_by_age;
                                 galaxy_attenuation(); summary (A_V, S = A_1500/A_V, nebular-to-stellar E(B-V))
    ssp.py                       load_ssp(): shipped reduced table or full h5 grid; sfh_constant(); sfh_delayed(); weights
    gradients.py                 analytic d lnT / d<tau>, d lnT / d theta
    backend.py                   array module switch (numpy default, jax.numpy on request)
  data/
    grains/wd01_mw.csv, wd01_smc_bar.csv       300 rows: lam_um, ext, sca, gsca per H atom, per component
    ssp/mist_c3k_solar_reduced.npz             107 ages x 146 wavelengths, solar Z, L_lambda per Msun formed, plus
                                               the ionizing photon rate; derived from the public FSPS MIST+C3K grid
    figdata/*.json                             one file per manuscript figure (14), copied from the analysis
    PROVENANCE.md                              where every data file comes from, how to rebuild it, licence notes
  notebooks/
    01_laplace_dust_tutorial.ipynb
    02_paper_figures.ipynb                     generated from figures/plot_*.py
  figures/
    common.py                                  paths, palette, save/load helpers (ported)
    style.py                                   paper style (scienceplots "science", no LaTeX)
    plot_fig01_schematic.py ... plot_fig14_scatter.py   one per manuscript figure, named <number>_<label>
    prep_fig01_schematic.py, prep_fig02_laplace.py (toy galaxy), prep_fig03_grains.py, prep_fig04_params.py,
    prep_fig12_ptau.py, prep_fig14_scatter.py  the preps that run on the minimal implementation
    toy_galaxy.py, montecarlo_slab.py          ported modules those preps need
    make_all.sh                                preps that can run here, then every plot
    README.md                                  label, number, plot, prep (recompute | shipped data), inputs
  tests/
    test_families.py, test_model.py, test_grains.py, test_gradients.py, test_ssp.py, test_figures.py
  docs/superpowers/specs/2026-11-07-laplace-dust-repo-design.md   this document
  .github/workflows/tests.yml                  pytest on 3.10 and 3.12, figures job on 3.12
```

## 6. Figures (manuscript order at c2e9bfc)

| # | Label | Content | Prep here | Data shipped |
|---|---|---|---|---|
| 1 | fig:schematic | synthetic two-armed spiral: dust column, young and old stars | recompute (toy galaxy + reduced SSP) | fig01 |
| 2 | fig:laplace | extinction curve, P(tau|t), T(k,t), A_lambda(t), galaxy curve | recompute | fig02 |
| 3 | fig:grains | WD01 extinction by population, albedo, effective curves | recompute (grain table) | fig06 |
| 4 | fig:params | one parameter at a time | recompute | fig03 |
| 5 | fig:atlas_views | five TNG50-SKIRT views, fiducial inference per view | shipped data only | atlas_views_599865 |
| 6 | fig:atlas | residuals and best eta over 120 views | shipped data only | fig17_atlas_final |
| 7 | fig:n18pop | N18 attenuation curve populations at z = 0, 2, 4, 6 | shipped data only | fig12 |
| 8 | fig:fits | eight literature attenuation curves with fits | shipped data only | fig08_extended |
| 9 | fig:kc | bump against slope vs KC13 and N18 | shipped data only | fig10 |
| 10 | fig:sfh | one grain model, a diversity of attenuation curves | shipped data only | fig09 |
| 11 | fig:local | slope against A_V vs the local Universe | shipped data only | fig14 |
| 12 | fig:ptau | examples of P(tau_V) and their attenuation curves | recompute (analytic) | fig04 |
| 13 | fig:atlas_ptau | V-weighted column distribution of one galaxy at two inclinations | shipped data only | fig_atlas_ptau_final |
| 14 | fig:scatter | Monte Carlo slabs vs effective absorption | recompute (Monte Carlo, 2 s) | figA1 |

Shipped JSON keys that carry banned words (e.g. `pooled_rms`) are renamed on copy; the plot scripts are rewritten
with the repository's comment style, not copied.

## 7. The notebook

Follows Section 2 of the paper: (1) attenuation and one sightline; (2) many sightlines, the light-weighted
average; (3) the Laplace transform and the paper's worked example (half the light at tau_V = 0.1, half at 3:
T = 0.48, A_V = 0.80 mag, A_FUV = 1.08 mag, ratio 1.34 instead of 3); (4) the gamma family and what theta does;
(5) the unobscured fraction and its cap; (6) scattering as an effective opacity (eta); (7) birth clouds and the age
step; (8) the galaxy attenuation curve for a constant SFH with the shipped SSP table, A_V as an output; (9) the
ten-line drop-in for your own SED code, numpy and JAX; (10) where the paper's figures come from.

## 8. Tests (the bar)

- Every closed form in `families.py` equals the numerical Laplace transform of its density to 1e-6; limits
  (theta -> 0 is the screen; eta = 0 is the extinction curve).
- The worked example numbers of Section 2 reproduce to the quoted precision.
- The fiducial curves of `prep_fig04_params` match `data/figdata/fig03_params.json` to 1e-3 in A_lambda/A_V.
- Grain landmarks at f_C = 1: k_1500 about 2.8, k_2175 about 3.1, k_1500(eta = 1) about 5.5; albedo 0.69 at V.
- Gradients match finite differences to 1e-6.
- Every `plot_*` runs headless and writes a PDF; `make_all.sh` finishes in the CI job.

## 9. Open decisions for the owner

1. Repository name and home: default `suchethac/laplace-dust`, created private, made public at submission; the
   paper's `[CONFIRM]` placeholder then gets this URL and a Zenodo DOI.
2. Licence: default BSD-3-Clause.
3. Redistributing in `figdata` the values read from published figures (Narayanan et al. 2018 Fig. 9 bands,
   Salim et al. 2018 Fig. 5, Trayford et al. 2020 Fig. 5), needed by Figs 7 and 11. Default: ship them with a
   provenance note ("read from their Figure N"), and never the raster scans.
4. Shipping the reduced solar-metallicity SSP table derived from the owner's public FSPS MIST+C3K grid
   (about 250 KB). Default: ship it, with the download link to the full grid.
5. README wording that the production implementation is in `tengri` (Cooray, in preparation), as in the paper.

## 10. Left to the builder

Exact comment wording; notebook cell boundaries; the colour palette (ported from `figures/common.py`); whether a
plot script reads one or several JSON files; the CI matrix beyond 3.10 and 3.12.

## 11. Settled after the builder check (the builder's calls, for the owner to glance at)

- **Source data.** Every shipped figure file is already JSON in
  `<paper worktree>/analysis/figures/figdata/` (6.2 MB total; the existing `plot_*` scripts read nothing else).
  The "fig06"-style names in Section 6 are those file names (old numbering); they are copied to
  `data/figdata/<new number>_<label>.json`. No npz or h5 conversion is needed for any figure.
- **Reduced SSP table.** Does not exist yet. Recipe = `analysis/sfh_model.py::ssp_table(Z=0.0142, lam=X)`: pick the
  solar-metallicity slice of `~/Projects/tengri/data/fsps_mist_c3k_a_chabrier.h5` (114 MB, present), convert
  `L_nu` to `L_lambda` (Lsun per A per Msun formed), interpolate linearly onto the paper's 146-point grid `X`, and
  integrate the ionizing photon rate `Q` below 912 A on the native grid. The builder writes `data/ssp/build.py`
  that does this from the full grid, so anyone with the public grid can rebuild the file.
- **Wavelength grids.** Grain tables on 300 points (0.1-3 um) are interpolated log-log onto the curve grid, as
  `sfh_model.grain_k` does; SSP spectra are interpolated linearly onto the same grid. The curve grid is the
  paper's: `geomspace(1250, 10000, 140)` plus the six landmarks, with the landmarks at known indices. The
  nebular-to-stellar reddening ratio follows `sfh_model.galaxy`: line transmission `T_d T_bc` at Hbeta and
  Halpha converted to E(B-V) through `k`, over the stellar `A_B - A_V`. The paper is the authority for the
  equations and `sfh_model.py` for the numerical conventions; if the two ever disagree the paper wins and the
  disagreement is reported to the owner, not patched silently.
- **Grain table.** Produced once by running `wd01_model.components("MW31")` and `("SMCbar")` in the paper's
  environment (miepython and `mie_cache.npz` are present here) and writing per-component `ext`, `sca`, `gsca`
  per H atom (cm^2) on the 300-point grid. The repository never runs Mie code. Test targets (k_1500 about 2.8,
  k_2175 about 3.1, albedo 0.69 at V, rms 0.051 against Draine's table) are the numbers the paper quotes, used
  with tolerances of a few percent; the Draine-table comparison runs only when `dust_extinction` is installed.
- **Families not spelled out in Section 4.** Sphere and tempered-stable transmissions are in `tables/families.tex`
  verbatim; lognormal uses 40-node Gauss-Hermite quadrature; eq:agemodel with a continuous `f_esc(t)` is offered as
  one optional function, the fiducial step is the default; nebular lines are a separate output (line transmission),
  never mixed into the continuum sum.
- **JAX scope.** The fiducial path (`effective_opacity`, gamma/screen/covering/Poisson/slab/sphere/stable
  transmissions, `galaxy_attenuation`) is written with elementary array operations only, so it works under
  `jax.numpy`, `jit` and `grad` when the caller passes `xp=jax.numpy`; the lognormal family and scipy-based tests
  are numpy only. One CI job runs the JAX tests.
- **Recompute vs shipped data.** The shipped JSON (the paper's numbers) is the source of truth. Recompute tests:
  fig 4 to 1e-3 in A_lambda/A_V; figs 1 and 2 (seeded toy galaxy, seed ported) to 1e-6; fig 3 to 1e-6; fig 12 to
  1e-9; fig 14 Monte Carlo with the same seed (42) and sample count, 1e-6 if the RNG stream is reproduced,
  otherwise 0.01 in A_lambda/A_V with the difference reported.
- **Ported modules.** `toy_galaxy.py` imports `sfh_model` (for the SSP and grains) and `wd01_model`; the port
  replaces those with `laplace_dust.ssp` and `laplace_dust.grains`. `mc_scatter.py` imports only `wd01_model`.
  Neither needs `tengri`.
- **Grain-table provenance.** The shipped WD01 tables are our own Mie computation from the published WD01 size
  distributions (Weingartner & Draine 2001), Draine (2003) optical constants and the Li & Draine (2001) PAH cross
  sections; `PROVENANCE.md` cites them and the optool distribution of the constants. THEMIS and Draine's own
  tables are never shipped; they load at runtime from `dust_extinction` when installed.
- **Phasing.** (1) core package + tests, (2) data export (grains, SSP, figdata), (3) tutorial notebook,
  (4) plot scripts for all 14 figures + README table, (5) recompute preps for figs 1-4, 12, 14, (6) CI, citation,
  licence. The minimum viable release is (1)-(4).
