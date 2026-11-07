# Provenance of the shipped data

Every data file in this package is derived data computed or assembled by the authors of the paper. Nothing here is
copied from another package or from a published figure as an image. This file says where each file comes from, what
it depends on, and how to rebuild it.

## Grain tables (`grains/`)

`wd01_mw.csv`, `wd01_smc_bar.csv`: cross sections per H atom (cm^2) of the three populations of the
Weingartner & Draine (2001) carbonaceous-silicate model on a 300-point wavelength grid from 0.1 to 3 um:
`small_carbonaceous` (PAHs and very small carbonaceous grains, which produce the 2175 A bump and are scaled by the
parameter f_C), `graphite` and `silicate`. The SMC-bar table has no small carbonaceous grains (b_C = 0).

Computed by the paper's `wd01_model.py` from the published size distributions (Weingartner & Draine 2001, Table 1
for the MW with R_V = 3.1 and Table 3 for the SMC bar), the Draine (2003) dielectric functions of astronomical
silicate and graphite (1/3-2/3 approximation, Draine & Lee 1984) as distributed with `optool` (Dominik et al. 2021),
the Li & Draine (2001) PAH cross sections, and Mie theory (`miepython`). The rebuilt MW extinction curve matches the
table that Draine distributes (also shipped in `dust_extinction`, Gordon 2024) with an rms of 0.051 in
kappa_lambda/kappa_V over 1250-10000 A, and the albedo and asymmetry parameter to within 0.05.

Rebuild: `python3 grains/build_wd01_tables.py <paper analysis folder>` (needs the paper's `wd01_model.py`, its Mie
cache and `miepython`).

Citations when you use them: Weingartner & Draine (2001, ApJ 548, 296); Draine (2003, ARA&A 41, 241);
Li & Draine (2001, ApJ 554, 778); Dominik et al. (2021, optool); the paper itself.
