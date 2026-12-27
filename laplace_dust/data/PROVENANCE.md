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

`draws.npz`: 2000 draws of the nine free parameters of the joint inference of the final model (float32; names as in
`POSTERIOR`, physical values). The chains are the four NUTS chains `chain0`-`chain3.npz` of the paper's joint inference of the final model
(8250 post-warmup draws, no divergences); the 2000 are drawn without replacement from the combined 8250 with `numpy.random.default_rng(20261227)`. The sampled coordinates are log10 m0, sig_A
(= sigma_bc), log10(theta0/m0), log10 m_bc, f_C at z ~ 1 and z ~ 0, log10 theta_bc, beta and eta; the draws convert them to the
package's names. `POSTERIOR` holds the medians and 16% and 84% values of the run's `summary.json`, unrounded (the medians
are 10^ of the summary's log values). The medians of the shipped draws reproduce `POSTERIOR` to the paper's table precision
(tested in `tests/test_paper_numbers.py`). Cite the paper when you use them.

## Figure data (`figures/data/`)

One JSON file per figure of the paper (and `attenuation_curves.json`, below), `<ID>_<label>.json`, with the IDs in the order of the paper (01 to 10, then C1,
D1, D2, E1, F1 to F3, G1 and G2 for the appendix figures). Each holds exactly what its plot script draws: the figure data of
the paper's analysis, and, where the paper's plot script computes from larger inputs (posterior chains, image cubes,
data tables), only the numbers it draws, computed the same way. Every plot script reproduces its figure as printed. Every number was
computed by the authors, with this model or as stated below; where a figure compares with published work, the published
values entered as listed.

The joint inference is the posterior of the paper's final model, with two gamma layers per age (the diffuse dust and the
birth clouds, `laplace_dust/model.py`). Its reference point is the package defaults (`FIDUCIAL`), whose values are the
posterior medians rounded to two figures, except theta_bc/m_bc, which is 0.70 there and 0.65 as the posterior median of the ratio.

| File | Figure | Computed from | Published inputs |
|---|---|---|---|
| `01_galaxy_age` | 01 | the synthetic galaxy of `figures/toy_galaxy.py` (face-on maps recomputable here); the edge-on panel is an illustration composed from seeded random fields and ships as the drawn image | none |
| `02_laplace` | 02 | the same synthetic galaxy with WD01 MW grains (recomputable here) | none |
| `03_tng50_skirt_views` | 03 | five images of TNG50 galaxy 599865 from the TNG50-SKIRT radiative transfer, the measured attenuation in all bands, and the model prediction from the particle column at the scattering index eta(i) = 0.49 + 0.35 cos i, fitted to all the TNG50-SKIRT images (Section 3.2 of the paper); the thumbnails ship as the drawn 8-bit images | the TNG50-SKIRT images (Baes et al. 2024, A&A 683, A181) of TNG50 (Nelson et al. 2019; Pillepich et al. 2019) |
| `04_age_columns` | 04 | the mean column and the clump depth of the TNG50 columns against stellar age, with the model's m(t) | TNG50-SKIRT images and TNG50 particle data (Baes et al. 2024; Nelson et al. 2019; Pillepich et al. 2019) |
| `05_param_intuition` | 05 | the model's column distributions for young and old stars, one parameter at a time | none |
| `06_params` | 06 | galaxy attenuation curves of the model, one parameter at a time, on a 600-point grid with the stellar light smoothed by 0.01 dex | none |
| `08_local` | 08 | the joint inference against the z ~ 0 and z ~ 1 data, with model populations | GSWLC (Salim et al. 2016, 2018), the KC13 stacks (Kriek & Conroy 2013), the TNG50-SKIRT images, EAGLE-SKIRT (Trayford et al. 2020), Calzetti et al. (2000), Salim & Narayanan (2020) |
| `F3_scatter_logS` | F3 | the scatter of log S at fixed A_V from the model's SFH and galaxy-to-galaxy scatter, and the same inference with one SFH for every galaxy | GSWLC (Salim et al. 2016, 2018) |
| `G2_lit` | G2 | the model fit at eta = 0.50 (the posterior median of the joint fit) to eight published attenuation curves | Lo Faro et al. (2017), Calzetti et al. (2000), Kriek & Conroy (2013), Salim et al. (2018, star-forming and quiescent), Reddy et al. (2015), Conroy et al. (2010), Shivaei et al. (2020) |
| `G1_n18pop` | G1 | model populations at the N18 grains (f_C = 1) | the median attenuation curve of Narayanan et al. (2018) and its range, as read by the authors |
| `09_sfh` | 09 | the model at the reference geometry under three parametric and the stochastic star formation histories, with the effective extinction curve (the file holds more histories and laws than the figure draws) | the Calzetti et al. (2000) attenuation law; the file also has the SMC bar (Gordon et al. 2003) and Milky Way (Cardelli et al. 1989) laws |
| `10_irxb` | 10 | the model population of the joint inference, held out from the fit | Takeuchi et al. (2012, Table 1), Bourne et al. (2017, Fig. 14), Heinis et al. (2013, Table A2) |
| `C1_clumps` | C1 | column distributions, unobscured fractions and attenuation curves of the clump family | none |
| `D1_scatter` | D1 | Monte Carlo multiple scattering in plane-parallel slabs with the WD01 MW albedo and asymmetry (recomputable here) | none |
| `D2_tng50_skirt_residuals` | D2 | the particle-column attenuation residuals against the radiative transfer in each band, for the 186 dusty TNG50-SKIRT images | the TNG50-SKIRT images (Baes et al. 2024) |
| `07_tng50_skirt` | 07 | the shape-only scattering index against inclination for the dust-attenuated TNG50-SKIRT images, with the WD01 and THEMIS grains | the TNG50-SKIRT images (Baes et al. 2024) |
| `E1_grains` | E1 | extinction, albedo and asymmetry parameter of the WD01 grains, and the effective extinction curves of the fitted scattering index (grain panels recomputable here; the eta band of panel (c) ships as computed) | the WD01 grain model (Weingartner & Draine 2001), the shipped grain tables |
| `F2_ptau_age` | F2 | P(tau_V given t) of the model at the fiducial values, with the s_old = 0.05 width | none |
| `F1_joint_contours` | F1 | one- and two-dimensional histograms, contour levels, medians, limits and the best fit of the joint posterior (drawn from these stored histograms and grids; the posterior draws are in `posterior/`) | the KC13 stacks and GSWLC, through the inference |

`attenuation_curves.json` holds the 36 published attenuation curves the paper compares with, eight of which are drawn in
Figure G2: name, reference, formula, published wavelength range, and A_lambda/A_V at 140 wavelengths from 1250 to 10000 A.
The authors evaluated them from the published formulas and coefficients. Please cite the original papers.

Values read from published figures are the authors' readings and carry the precision of that reading; the
original figures are not reproduced here. When you use these comparisons, cite the original papers.
