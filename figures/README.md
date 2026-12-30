# The figures of the paper

`sh make_all.sh` recomputes the figure data that need only this package and draws the 18 figures of the paper (18 PDFs)
into `output/` (about a minute; the Monte Carlo of Figure E1 is most of it).

Each figure has one plot script, `plot_<ID>_<label>.py`, with the IDs in the order of the paper (01 to 12, then D1, E1,
E2, F1, F2 and H1 for the appendix figures). It reads one shipped file, `figures/data/<ID>_<label>.json`, and
draws only what is in it, with the paper's style and colors (`style.py`, `palette.py`, `common.py`). Four figures also have a `prep_<ID>_<label>.py` that
recomputes their data with this package and writes `output/data/<ID>_<label>.json`, so the shipped numbers can be checked.

Checked at 100 dpi against the printed PDFs with matplotlib 3.10.9 (the version the paper uses): all 18 figures are pixel-identical to their printed PDFs.

| Figure | What it shows | Recomputed here | Inputs beyond this package |
|---|---|---|---|
| 01_galaxy_age | a synthetic spiral seen at an inclination: its dust, its young stars (younger than 100 Myr) and its old stars (older than 1 Gyr); edge-on sightlines to young and old stars through clumps and birth clouds | the face-on maps (`prep_01_galaxy_age.py`, `toy_galaxy.py`) | none |
| 02_laplace | from the extinction curve and the geometry to the galaxy attenuation curve: P(tau_V given t), its Laplace transform, the attenuation of single ages, and the attenuation curve of the galaxy | yes (`prep_02_laplace.py`) | none |
| 03_tng50_skirt_views | five dust-attenuated images of one TNG50-SKIRT galaxy (subhalo 599865) at inclinations from 12 to 84 degrees, and the attenuation of the radiative transfer in each band against the attenuation from the particle dust columns at the scattering index $\eta(i) = 0.49 + 0.35\cos i$ | no | TNG50-SKIRT images (Baes et al. 2024) and TNG50 (Nelson et al. 2019; Pillepich et al. 2019) |
| 04_age_columns | the mean dust column and the clump depth in TNG50-SKIRT against stellar age, relative to the 2 to 4 Gyr bin of each image, with fits to TNG50 and the birth clouds of the model | no | TNG50-SKIRT images (Baes et al. 2024) and TNG50 particle data (Nelson et al. 2019; Pillepich et al. 2019) |
| 05_param_intuition | the meaning of the six geometry parameters: sketches of a low and a high value of each, above the column distributions at 10 Myr and 5 Gyr | no | none |
| 06_params | the effect of each parameter of the model and of the SFH on the galaxy attenuation curve, one at a time about the default values | no (see the note below) | none |
| 07_tng50_skirt | the shape-only scattering index against inclination for the dust-attenuated TNG50-SKIRT images, with the WD01 and THEMIS grains and the range 0.1 to 1.6 for an unknown inclination | no | TNG50-SKIRT images (Baes et al. 2024) |
| 08_local | observed attenuation relations with the Laplace dust model at the default values and its 16-84% range over the posterior: log S against A_V at z ~ 0; bump amplitude against slope, and both against the Halpha equivalent width, at z ~ 1 | no | GSWLC (Salim et al. 2016, 2018), KC13 stacks and their direct fit (Kriek & Conroy 2013), TNG50-SKIRT images (Baes et al. 2024) and TNG50 particle data (Nelson et al. 2019; Pillepich et al. 2019), EAGLE-SKIRT (Trayford et al. 2020), Calzetti et al. (2000), Salim & Narayanan (2020), UniverseMachine star formation histories (Behroozi et al. 2019) |
| 09_sfh | attenuation curves normalized at 3000 A for 250 galaxies with UniverseMachine SFHs, colored by sSFR, and for three parametric SFHs, all at the default dust parameters with the WD01 Milky Way mixture (f_C = 1) | no | UniverseMachine star formation histories (Behroozi et al. 2019) |
| 10_n18pop | attenuation curves normalized at 3000 A for the WD01 Milky Way mixture of N18 (f_C = 1): 250 model galaxies with different SFHs and dust parameters, colored by A_V, their median, the N18 median and its 1 sigma range, and the Milky Way extinction curve | no | N18 median attenuation curve and its range (Narayanan et al. 2018), as read by the authors, UniverseMachine star formation histories (Behroozi et al. 2019) |
| 11_irxb | IRX against beta_UV: the model at the default geometry against data not used in the fits, the starbursts of Takeuchi et al. (2012) at z ~ 0 (model at f_C = 0.5 and 0), and the stacks of Bourne et al. (2017) and Heinis et al. (2013) at z ~ 1 | no | Takeuchi et al. (2012, Table 1), Bourne et al. (2017, Fig. 14), Heinis et al. (2013, Table A2), UniverseMachine star formation histories (Behroozi et al. 2019) |
| 12_ngc628 | CIGALE fits to the photometry of NGC 628 with the Laplace dust model and with the modified Calzetti form: the best-fit SEDs with residuals, the attenuation curves, and the posteriors of the stellar mass, SFR and A_V | no | Dale et al. (2017, Table 2); SDSS DR17 image (Abdurro'uf et al. 2022); CIGALE (Boquien et al. 2019) |
| D1_grains | extinction, albedo and asymmetry parameter, and the effective extinction curve at the default eta of the Weingartner & Draine (2001) dust grain model, with the range of eta from 0 to 1.6 | the grain panels (`prep_D1_grains.py`); the eta band ships | none |
| E1_scatter | scattering as an effective absorption, compared with Monte Carlo radiative transfer through plane-parallel slabs: attenuation curves averaged over viewing angles for stars mixed with dust and for a dust layer in front of the stars | yes (`prep_E1_scatter.py`, `montecarlo_slab.py`) | none |
| E2_tng50_skirt_residuals | residuals of the particle-column attenuation against the radiative transfer in each band, for the 186 dusty TNG50-SKIRT images | no | TNG50-SKIRT images (Baes et al. 2024) |
| F1_calibration_posterior | the posterior of the seven free parameters of the calibration of the fiducial model with the z ~ 0 data (GSWLC) and the z ~ 1 stacks (KC13), with contours at 68% and 95%, the medians and the default values (the contours are stored, not the chains) | no | GSWLC (Salim et al. 2016, 2018), KC13 stacks (Kriek & Conroy 2013) |
| F2_scatter_logS | the scatter of log S at fixed A_V for GSWLC and for the model with the same inference and noise: one SFH for every galaxy, only the SFHs varying, and galaxy-to-galaxy scatter added | no | GSWLC (Salim et al. 2016, 2018), UniverseMachine star formation histories (Behroozi et al. 2019) |
| H1_lit | eight published attenuation curves, each with the model fit at the default eta = 0.6 | no | the eight published attenuation curves (Lo Faro et al. 2017; Calzetti et al. 2000; Kriek & Conroy 2013; Salim et al. 2018; Reddy et al. 2015; Conroy et al. 2010; Shivaei et al. 2020) |

`data/attenuation_curves.json` has all 36 published attenuation curves used in the paper, with their references and formulas;
Figure H1 draws eight of them.

`data/table_G1_all_sets.csv` is the full version of Table G1: offset, scatter and error of the star formation rate in CIGALE fits for all 64 sets of free dust parameters and
four sets of bands. Its header explains the columns.

The recomputed data agree with the shipped data to 1e-8 or better for Figures 01, 02 and E1 (the largest relative
difference is 7e-9, for Figure 02), and to 2e-4 for the grain panels of Figure D1 (from the shipped grain tables).

Note on Figure 6: its galaxy attenuation curves are evaluated on a 600-point wavelength grid with the stellar
light smoothed by 0.01 dex. The package's shipped SSP table is not smoothed, so `laplace_dust.summarize`
gives a UV slope S = A_1500/A_V about 2% below the figure's for the same parameters and star formation history (0.4% for a
30 Myr burst); A_V and the change of S with each parameter agree to better than 1%.

The figures drawn only from shipped data come from pipelines that need data that cannot be shipped (the TNG50-SKIRT
images behind an API key, the TNG50 particle data) or the inference itself. Where every number comes from is in
`laplace_dust/data/PROVENANCE.md`.
