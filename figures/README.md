# The figures of the paper

`sh make_all.sh` recomputes the figure data that need only this package and draws all 20 figures of the paper (20 PDFs)
into `output/` (about a minute; the Monte Carlo of Figure D1 is most of it).

Each figure has one plot script, `plot_<ID>_<label>.py`, with the IDs in the order of the paper (01 to 12, then C1, D1 to
D4, E1, F1 and F2 for the appendix figures). It reads one shipped file, `laplace_dust/data/figdata/<ID>_<label>.json`, and
draws only what is in it, with the paper's style and colors (`style.py`, `palette.py`, `common.py`). With matplotlib 3.10.9
(the version used for the paper), every PDF it writes is identical to the printed figure. Newer matplotlib versions draw the
same figures with slightly different text and legend placement. Four figures also have a `prep_<ID>_<label>.py` that
recomputes their data with this package and writes `output/data/<ID>_<label>.json`, so the shipped numbers can be checked.

| Figure | Label | What it shows | Recomputed here | Inputs beyond this package |
|---|---|---|---|---|
| 01_galaxy_age | `fig:schematic` | a synthetic spiral seen at an inclination: its dust, its young stars (younger than 100 Myr) and its old stars (older than 1 Gyr); edge-on sightlines to young and old stars through clumps and birth clouds | the face-on maps (`prep_01_galaxy_age.py`, `toy_galaxy.py`) | none |
| 02_laplace | `fig:laplace` | from the extinction curve and the geometry to the galaxy attenuation curve: P(tau_V given t), its Laplace transform, the attenuation of single ages, and the attenuation curve of the galaxy | yes (`prep_02_laplace.py`) | none |
| 03_tng50_skirt_views | `fig:tng50_skirt_views` | five dust-attenuated images of one TNG50-SKIRT galaxy (subhalo 599865) at inclinations from 12 to 84 degrees, and the attenuation of the radiative transfer in each band against the attenuation from the particle dust columns | no | TNG50-SKIRT images (Baes et al. 2024) and TNG50 (Nelson et al. 2019; Pillepich et al. 2019) |
| 04_age_columns | `fig:age_columns` | column distributions in TNG50-SKIRT against stellar age, relative to the 2 to 4 Gyr bin: the mean column and the clump depth, with fits to TNG50 | no | TNG50-SKIRT images and TNG50 particle data (Nelson et al. 2019; Pillepich et al. 2019) |
| 05_param_intuition | `fig:param_intuition` | the meaning of the geometry parameters: sketches of low and high values of each parameter, above the column distributions they produce, and the distributions at 10 Myr and 5 Gyr | no | none |
| 06_params | `fig:params` | the effect of each parameter of the model and of the SFH on the galaxy attenuation curve, one parameter at a time about its fiducial value | no (see the note below) | none |
| 07_local | `fig:local` | the observed attenuation relations with the Laplace dust model at the posterior median of the joint fit: the slope against A_V at z ~ 0, and the slope and bump amplitude at z ~ 1 | no | GSWLC (Salim et al. 2016, 2018), KC13 stacks (Kriek & Conroy 2013), TNG50-SKIRT images, EAGLE-SKIRT (Trayford et al. 2020), Calzetti et al. (2000), Salim & Narayanan (2020) |
| 08_scatter_logS | `fig:scatter_logS` | the scatter of log S at fixed A_V for GSWLC, the SFHs alone, the model with galaxy-to-galaxy scatter, and one SFH for every galaxy with the same inference and noise | no | GSWLC (Salim et al. 2016, 2018) |
| 09_lit | `fig:lit` | eight published attenuation curves, each with the model fit at eta = 0.50, the posterior median of the joint fit | no | the eight published attenuation curves (Lo Faro et al. 2017; Calzetti et al. 2000; Kriek & Conroy 2013; Salim et al. 2018; Reddy et al. 2015; Conroy et al. 2010; Shivaei et al. 2020) |
| 10_n18pop | `fig:n18pop` | attenuation curves normalized at 3000 A for the WD01 Milky Way mixture of N18 (f_C = 1), against the N18 median and its range, with the bands of the model with only the SFHs varying and with the geometry drawn over the prior ranges | no | N18 median attenuation curve and its range (Narayanan et al. 2018), as read by the authors |
| 11_sfh | `fig:sfh` | attenuation curves of the model for five parametric SFHs, with the Calzetti, SMC bar and Milky Way laws as thin lines, and the bands of the stochastic SFHs and of the geometry | no | the Calzetti et al. (2000), SMC bar (Gordon et al. 2003) and Milky Way (Cardelli et al. 1989) laws |
| 12_irxb | `fig:irxb` | IRX against beta_UV: the fitted model against the starbursts of Takeuchi et al. (2012) at z ~ 0, and the galaxies of Bourne et al. (2017) and the stacks of Heinis et al. (2013) at z ~ 1, data the fit never used | no | Takeuchi et al. (2012, Table 1), Bourne et al. (2017, Fig. 14), Heinis et al. (2013, Table A2) |
| C1_clumps | `fig:clumps` | four clumpy media of one family at equal mean column and relative variance: sightlines, column distributions, the unobscured fraction against nu, and attenuation curves at eta = 1 with a screen | no | none |
| D1_scatter | `fig:scatter` | scattering as an effective absorption, compared with Monte Carlo radiative transfer through plane-parallel slabs: attenuation curves averaged over viewing angles, and the best scattering index | yes (`prep_D1_scatter.py`, `montecarlo_slab.py`) | none |
| D2_tng50_skirt_residuals | `fig:tng50_skirt_residuals` | residuals of the particle-column attenuation against the radiative transfer in each band, for the 186 dusty TNG50-SKIRT images | no | TNG50-SKIRT images (Baes et al. 2024) |
| D3_tng50_skirt | `fig:tng50_skirt` | the shape-only scattering index against inclination for the dust-attenuated TNG50-SKIRT images, with the WD01 and THEMIS grains and the range 0.1 to 1.6 for an unknown inclination | no | TNG50-SKIRT images (Baes et al. 2024) |
| D4_column_distribution | `fig:column_distribution` | the attenuation of the edge-on image of subhalo 599865 at 84 degrees: the measured attenuation in 16 bands, the exact transform of the particle column histogram, and a gamma distribution for each of three age groups | no | TNG50-SKIRT image and particle data (Baes et al. 2024; Nelson et al. 2019) |
| E1_grains | `fig:grains` | extinction, albedo and asymmetry parameter, and the effective extinction curve of the Weingartner & Draine (2001) dust grain model, with the range of eta from 0.1 to 1.6 | the grain panels (`prep_E1_grains.py`); the eta band ships | none |
| F1_ptau_age | `fig:ptau_age` | the column distribution P(tau_V given t) of the model against stellar age at the fitted values, on a logarithmic color scale | no | none |
| F2_joint_contours | `fig:joint_contours` | the joint posterior of the geometry and grain parameters from the z ~ 0 data (GSWLC) and the z ~ 1 stacks (KC13), with contours at 68% and 95% (the contours are stored, not the chains) | no | GSWLC (Salim et al. 2016, 2018), KC13 stacks (Kriek & Conroy 2013) |

The recomputed data agree with the shipped data to 1e-8 or better for Figures 01, 02 and D1 (the largest relative
difference is 7e-9, for Figure 02), and to 2e-4 for the grain panels of Figure E1 (from the shipped grain tables).

Note on Figure 06 (`fig:params`): its galaxy attenuation curves are evaluated on a 600-point wavelength grid with the stellar
light smoothed by 0.01 dex. The package's shipped SSP table is not smoothed, so `laplace_dust.summarize`
gives a UV slope S = A_1500/A_V about 2% below the figure's for the same parameters and star formation history (0.4% for a
30 Myr burst); A_V and the change of S with each parameter agree to better than 1%.

The figures drawn only from shipped data come from pipelines that need data that cannot be shipped (the TNG50-SKIRT
images behind an API key, the TNG50 particle data) or the joint inference itself. Where every number comes from is in
`laplace_dust/data/PROVENANCE.md`.
