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

One JSON file per figure of the paper, `<NN>_<label>.json`, numbered in the order of the paper. Each holds exactly what
its plot script draws: the figure data written by the paper's analysis, and, where the paper's plot script computes
from larger inputs (posterior chains, image cubes, data tables), only the numbers it draws, computed the same way.
The authors exported them from the paper's analysis, with working labels renamed to the paper's vocabulary; every
plot script reproduces its figure as printed. Every number was computed by the authors, with this model or as stated
below; where a figure compares with published work, the published values entered as listed.

The joint inference is the posterior of the paper (four chains, 230400 samples after burn-in, the z ~ 0 f_C prior from
0); the defaults of this package (`FIDUCIAL`) are its medians.

| File | Figure | Computed from | Published inputs |
|---|---|---|---|
| `01_galaxy_age` | 1 | the synthetic galaxy of `figures/toy_galaxy.py` (face-on maps recomputable here); the edge-on panel is an illustration composed from seeded random fields and ships as the drawn image | none |
| `02_laplace` | 2 | the same synthetic galaxy with WD01 MW grains (recomputable here) | none |
| `03_tng50_skirt_views` | 3 | five images of TNG50 galaxy 599865 from the TNG50-SKIRT radiative transfer, the measured attenuation in all bands, and the model prediction from the particle column at the scattering index of the joint inference; the thumbnails ship as the drawn 8-bit images | the TNG50-SKIRT images (Baes et al. 2024, A&A 683, A181) of TNG50 (Nelson et al. 2019; Pillepich et al. 2019) |
| `04_tng50_skirt` | 4 | the best scattering index and the band residuals for the TNG50-SKIRT images with dust | the TNG50-SKIRT images (Baes et al. 2024) |
| `05_age_columns` | 5 | the mean column and the dust-optical-depth fraction of the TNG50 columns against stellar age, with the model's m(t) | TNG50 particle data (Nelson et al. 2019) with the dust model of Baes et al. (2024) |
| `06_ptau_age` | 6 | P(tau_V \| t) of the model at the posterior medians, s_old drawn at 0.54 | none |
| `07_param_intuition` | 7 | the model's column distributions for young and old stars, one parameter at a time | none |
| `08_params` | 8 | galaxy attenuation curves of the model, one parameter at a time, on a 600-point grid with the stellar light smoothed by 0.01 dex | none |
| `09_local` | 9 | the joint inference against the z ~ 0 and z ~ 1 data, with model populations | GSWLC (Salim et al. 2016, 2018), the KC13 stacks (Kriek & Conroy 2013), the TNG50-SKIRT images, EAGLE-SKIRT (Trayford et al. 2020), Calzetti et al. (2000), Salim & Narayanan (2020) |
| `10_tng_params` | 10 | the relative width of the 186 dusty TNG50 views and the percentiles of the joint posterior | TNG50 particle data (Nelson et al. 2019) with the dust model of Baes et al. (2024) |
| `11_n18pop` | 11 | model populations at the N18 grains (f_C = 1) | the median attenuation curve of Narayanan et al. (2018) and its band, as read by the authors |
| `12_sfh` | 12 | the model at the reference geometry under named and stochastic star formation histories, and the scatter of the slope at fixed A_V | GSWLC (Salim et al. 2016, 2018) |
| `13_irxb` | 13 | the model population of the joint inference, held out from the fit | Takeuchi et al. (2012, Table 1), Bourne et al. (2017, Fig. 14), Heinis et al. (2013, Table A2) |
| `14_clumps` | 14 | column distributions, unobscured fractions and attenuation curves of the clump family | none |
| `15_cloud_population` | 15 | the clump family from a population of independent clouds (analytic and Monte Carlo) | none |
| `16_scatter` | 16 | Monte Carlo multiple scattering in plane-parallel slabs with the WD01 MW albedo and asymmetry (recomputable here) | none |
| `17_effext` | 17 | effective extinction curves of the scattering index and the WD01 grain model (grain panels recomputable here) | Draine's tabulated MW and SMC-bar extinction curves |
| `18_column_distribution` | 18 | the V-band-weighted dust column distribution of one TNG50-SKIRT image (galaxy 599865, edge-on) and the attenuation it predicts | the TNG50-SKIRT image and particle data (Baes et al. 2024; Nelson et al. 2019) |
| `19_joint_contours` | 19 | one- and two-dimensional histograms, contour levels, medians, limits and the best fit of the joint posterior (the chains are not shipped) | the KC13 stacks and GSWLC, through the inference |
| `20_lit` | 20 | the model fit at eta = 0.90 to eight published attenuation curves | Calzetti et al. (2000), Kriek & Conroy (2013), Salim et al. (2018, star-forming and quiescent), Reddy et al. (2015), Conroy et al. (2010), Shivaei et al. (2020), Lo Faro et al. (2017) |

Values read from published figures are the authors' readings and carry the precision of that reading; the
original figures are not reproduced here. When you use these comparisons, cite the original papers.
