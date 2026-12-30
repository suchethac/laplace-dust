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
MIST isochrones (Dotter 2016, ApJS 222, 8; Choi et al. 2016, ApJ 823, 102); C3K spectra (Conroy et al. 2019); Chabrier (2003) IMF.

The full grid was built with FSPS (https://github.com/cconroy20/fsps) through python-fsps 0.4.7 (Johnson et al., doi:10.5281/zenodo.591505). FSPS distributes the MIST and C3K files it uses under the MIT license:

> Copyright (c) 2009-2021 Charlie Conroy & contributors.
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without
> restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
> Software is furnished to do so, subject to the following conditions: The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
> Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
> PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
> ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Posterior draws (`posterior/`)

`draws.npz`: 2000 draws of the paper's calibration of the fiducial model with galaxy populations at both epochs (float32; names as in `POSTERIOR`, physical
values). The fit holds `f_C` at 0.5 and `s_old` at 0.05, does not use the bump strengths at z ~ 0, and has a prior on `beta_age` from the TNG50
images (Gaussian, mean 0.05, standard deviation 0.075, between 0 and 0.3). The arrays `f_C` and `f_C_z1` are constant at 0.5. The posterior was sampled with importance sampling
(20000 draws, effective sample size 9880); 1993 of the 2000 draws are different from each other. `POSTERIOR` holds the medians and the 16% and 84% values of the
full sample. The medians of the shipped draws agree with them to 0.05 of the error (tested in `tests/test_paper_numbers.py`).
A separate run with NUTS (four chains of 1500 draws) gives medians within 0.1 of the error. The 16% and 84% values of `beta_age`, `theta_rel`, `m_bc` and `theta_bc` differ by up to 0.3 of the
error, and that run did not reach our convergence limits (R-hat 1.01 and 400 effective draws in the tails). Cite the paper when you use them.

## Figure data (`figures/data/`)

One JSON file per figure of the paper (and `attenuation_curves.json`, below), `<ID>_<label>.json`, with the IDs in the order of the paper (01 to 12, then D1,
E1, E2, F1, F2 and H1 for the appendix figures). Each holds exactly what its plot script draws: the figure data of
the paper's analysis, and, where the paper's plot script computes from larger inputs (posterior chains, image cubes,
data tables), only the numbers it draws, computed the same way. Every plot script reproduces its figure as printed. Every number was
computed by the authors, with this model or as stated below; where a figure compares with published work, the published
values entered as listed.

The model figures use the default values of the paper's Table 3 (`FIDUCIAL` in `laplace_dust/model.py`) unless the table says otherwise, and the
calibration is the one of the posterior draws above.

| File | Figure | Computed from | Published inputs |
|---|---|---|---|
| `01_galaxy_age` | 01 | the synthetic galaxy of `figures/toy_galaxy.py` (face-on maps recomputable here); the edge-on panel is an illustration composed from seeded random fields and ships as the drawn image | none |
| `02_laplace` | 02 | the same synthetic galaxy with WD01 MW grains (recomputable here) | none |
| `03_tng50_skirt_views` | 03 | five images of TNG50 galaxy 599865 from the TNG50-SKIRT radiative transfer, the measured attenuation in all bands, and the model prediction from the particle column at the scattering index eta(i) = 0.49 + 0.35 cos i, fitted to all the TNG50-SKIRT images (Section 3.2 of the paper); the thumbnails ship as the drawn 8-bit images | the TNG50-SKIRT images (Baes et al. 2024, A&A 683, A181) of TNG50 (Nelson et al. 2019; Pillepich et al. 2019) |
| `04_age_columns` | 04 | the mean column and the clump depth of the TNG50 columns against stellar age, their fits, and the birth clouds of the model at the default values | TNG50-SKIRT images and TNG50 particle data (Baes et al. 2024; Nelson et al. 2019; Pillepich et al. 2019) |
| `05_param_intuition` | 05 | the model's column distributions at 10 Myr and 5 Gyr, one parameter at a time about the default values | none |
| `06_params` | 06 | galaxy attenuation curves of the model, one parameter at a time about the default values, on a 600-point grid with the stellar light smoothed by 0.01 dex | none |
| `07_tng50_skirt` | 07 | the shape-only scattering index against inclination for the dust-attenuated TNG50-SKIRT images, with the WD01 and THEMIS grains | the TNG50-SKIRT images (Baes et al. 2024) |
| `08_local` | 08 | the model at the default values and its range over the posterior of the calibration, against the z ~ 0 and z ~ 1 data | GSWLC (Salim et al. 2016, 2018), the KC13 stacks and their direct fit (Kriek & Conroy 2013), TNG50-SKIRT images and TNG50 particle data (Baes et al. 2024; Nelson et al. 2019; Pillepich et al. 2019), EAGLE-SKIRT (Trayford et al. 2020), Calzetti et al. (2000), Salim & Narayanan (2020), UniverseMachine star formation histories (Behroozi et al. 2019) |
| `09_ngc628` | 09 | two CIGALE fits, one with `sed_codes/dustatt_laplace.py` and one with `dustatt_modified_starburst`: best-fit SEDs, attenuation curves, and smoothed posterior histograms; the galaxy image ships as the drawn 8-bit image | Dale et al. (2017, Table 2); SDSS DR17 image (Abdurro'uf et al. 2022); CIGALE (Boquien et al. 2019) |
| `10_sfh` | 10 | the model at the default geometry and eta with f_C = 1, for 250 UniverseMachine star formation histories and three parametric ones | UniverseMachine star formation histories (Behroozi et al. 2019) |
| `11_n18pop` | 11 | 250 model galaxies with the grains of N18 (f_C = 1) and dust parameters drawn over the recommended ranges | the median attenuation curve of Narayanan et al. (2018) and its range, as read by the authors, UniverseMachine star formation histories (Behroozi et al. 2019) |
| `12_irxb` | 12 | model populations at the default geometry, selected and averaged like each data set; the data are not used in the fits | Takeuchi et al. (2012, Table 1), Bourne et al. (2017, Fig. 14), Heinis et al. (2013, Table A2), UniverseMachine star formation histories (Behroozi et al. 2019) |
| `D1_grains` | D1 | extinction, albedo and asymmetry parameter of the WD01 grains, and their effective extinction curve at the default eta with the range from 0 to 1.6 (grain panels recomputable here; the eta band of panel (c) ships as computed) | the WD01 grain model (Weingartner & Draine 2001), the shipped grain tables |
| `E1_scatter` | E1 | Monte Carlo multiple scattering in plane-parallel slabs with the WD01 MW albedo and asymmetry (recomputable here) | none |
| `E2_tng50_skirt_residuals` | E2 | the particle-column attenuation residuals against the radiative transfer in each band, for the 186 dusty TNG50-SKIRT images | the TNG50-SKIRT images (Baes et al. 2024) |
| `F1_calibration_posterior` | F1 | one- and two-dimensional histograms, contour levels and medians of the posterior of the calibration, and the default values (2000 posterior draws are in `posterior/`) | the KC13 stacks and GSWLC, through the inference |
| `F2_scatter_logS` | F2 | the scatter of log S at fixed A_V from the model's SFH and galaxy-to-galaxy scatter, and the same inference with one SFH for every galaxy | GSWLC (Salim et al. 2016, 2018), UniverseMachine star formation histories (Behroozi et al. 2019) |
| `H1_lit` | H1 | the model fit at the default eta = 0.6 to eight published attenuation curves | Lo Faro et al. (2017), Calzetti et al. (2000), Kriek & Conroy (2013), Salim et al. (2018, star-forming and quiescent), Reddy et al. (2015), Conroy et al. (2010), Shivaei et al. (2020) |

`attenuation_curves.json` holds the 36 published attenuation curves the paper compares with, eight of which are drawn in
Figure H1: name, reference, formula, published wavelength range, and A_lambda/A_V at 140 wavelengths from 1250 to 10000 A.
The authors evaluated them from the published formulas and coefficients. Please cite the original papers.

`table_G1_all_sets.csv` holds the results behind Table G1 of the paper, computed by the authors: CIGALE fits with `sed_codes/dustatt_laplace.py` to 150 mock galaxies, for all
64 sets of free dust parameters and four sets of bands. The paper prints 11 of the 64.

Values read from published figures are the authors' readings and carry the precision of that reading; the
original figures are not reproduced here. When you use these comparisons, cite the original papers.
