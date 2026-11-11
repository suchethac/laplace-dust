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

## Reduced SSP table (`ssp/`)

`mist_c3k_solar_reduced.npz`: the solar-metallicity slice (Z = 0.0142) of the FSPS MIST+C3K Chabrier-IMF grid
`fsps_mist_c3k_a_chabrier.h5` (12 metallicities x 107 ages x 11149 wavelengths), interpolated linearly onto the
paper's 146-point wavelength grid, plus the hydrogen-ionizing photon rate of each age integrated below 912 A on the
native grid. Luminosities are in Lsun per Angstrom per Msun formed. The full grid is hosted by the author at
https://halos.as.arizona.edu/suchethacooray/ssp-spectra/ .

Rebuild: `python3 ssp/build_reduced_table.py <path to fsps_mist_c3k_a_chabrier.h5>` (needs h5py).

Citations when you use it: FSPS (Conroy, Gunn & White 2009, ApJ 699, 486; Conroy & Gunn 2010, ApJ 712, 833);
MIST isochrones (Choi et al. 2016, ApJ 823, 102); C3K spectra (Conroy et al. 2019); Chabrier (2003) IMF.

## Figure data (`figdata/`)

One JSON file per manuscript figure, `<number>_<label>.json`, written by the `prep_*` scripts of the paper's
analysis and copied here, with a few keys and strings renamed to the paper's final vocabulary. Every number in these
files was computed by the authors, with this model or as stated below;
where a figure compares with published work, the published values entered as follows.

| File | Figure | Computed from | Published inputs |
|---|---|---|---|
| `01_schematic` | 1 | the synthetic galaxy of `figures/toy_galaxy.py` and the reduced SSP table (recomputable here) | none |
| `02_laplace` | 2 | the same synthetic galaxy, WD01 MW grains (recomputable here) | none |
| `03_grains` | 3 | the shipped WD01 tables (recomputable here) | Draine's tabulated MW and SMC-bar extinction curves enter only as a check |
| `04_params` | 4 | the fiducial model on a 1 Gyr constant SFH (recomputable here) | none |
| `05_views` | 5 | the fiducial model fitted to all 16 bands of each of five views of galaxy 599865 of the TNG50-SKIRT images (Baes et al. 2024), THEMIS grains (Jones et al. 2013, 2017) | band attenuation measured on the public TNG50-SKIRT images; the images themselves are not shipped (a TNG API key is needed to download them) |
| `06_tng50_skirt` | 6 | particle-column predictions for 120 views of 24 TNG50-SKIRT galaxies, scattering index and the MAPPINGS III PDR clearing time tau_clear of stars younger than 10 Myr (the images use 3 Myr), fitted per view to all 16 bands; `eta_fit` holds the line eta = 0.32 + 1.15 cos i with its 68% band, the sampling prior (s = 0.29, Student-t, nu = 4) and the 68% band of the views | same as above |
| `07_n18pop` | 7 | populations of the two-population form compared with the attenuation curves of Narayanan et al. (2018) | the N18 median attenuation curves and the bands of their Figure 9 (values read from the published figure) |
| `08_fits` | 8 | fits of the single-population, fiducial and SMC-bar geometries to eight published attenuation curves | Calzetti et al. (2000), Kriek & Conroy (2013), Reddy et al. (2015), Narayanan et al. (2018), Battisti et al. (2016, 2017), Conroy et al. (2010), Shivaei et al. (2020), Lo Faro et al. (2017), as published parameterizations |
| `09_kc` | 9 | bump strength against slope for the fiducial grains over SFH libraries and drawn geometries | the Kriek & Conroy (2013) relation; N18 points |
| `10_sfh` | 10 | the fiducial grains with five SFH shapes, stochastic SFHs, UniverseMachine (Behroozi et al. 2019) and IllustrisTNG300 SFHs | SFH libraries derived by the authors from those simulations |
| `11_local` | 11 | z = 0 populations with the fiducial and the S18 priors | the slope against A_V of Salim et al. (2018, their Figure 5) and Trayford et al. (2020, their Figure 5), values read from the published figures |
| `12_ptau` | 12 | four analytic column distributions and their attenuation curves (recomputable here) | none |
| `13_column_distribution` | 13 | the V-band-weighted dust column distribution of TNG50-SKIRT galaxy 599865, view O4 (i = 84 deg), by stellar age group, with the attenuation it predicts at the scattering index fitted to all 16 bands (eta = 0.56, tau_clear = 2.5 Myr) | particle data of the TNG50-SKIRT release |
| `14_scatter` | 14 | Monte Carlo multiple scattering in plane-parallel slabs with the WD01 MW albedo and asymmetry (recomputable here) | none |

Values read from published figures are the authors' readings and carry the precision of that reading; the
original figures are not reproduced here. When you use these comparisons, cite the original papers.
