# The figures of the paper

`sh make_all.sh` recomputes the figure data that need only this package and draws all 20 figures of the paper (22 PDFs)
into `output/` (about a minute; the Monte Carlo of Figure 16 is most of it).

Each figure has one plot script, `plot_<NN>_<label>.py`, numbered in the order of the paper. It reads one shipped file,
`laplace_dust/data/figdata/<NN>_<label>.json`, and draws only what is in it, with the paper's style and colors
(`style.py`, `palette.py`, `common.py`). With matplotlib 3.10 (the version used for the paper), every PDF it writes is
the figure as printed in the paper, with identical pixels at 100 dpi; newer matplotlib versions draw the same figures with
slightly different text and legend placement. Four figures also have a `prep_<NN>_<label>.py` that recomputes their data with this package and writes
`output/data/<NN>_<label>.json`, so the shipped numbers can be checked.

| # | Label | What it shows | Recomputed here | Inputs beyond this package |
|---|---|---|---|---|
| 1 | `fig:schematic` | a synthetic disk galaxy: face-on maps of the dust, the young and the old stars, and an edge-on illustration | the face-on maps (`prep_01_galaxy_age.py`, `toy_galaxy.py`) | none |
| 2 | `fig:laplace` | from the extinction curve and the optical depth distribution to the galaxy attenuation curve | yes (`prep_02_laplace.py`) | none |
| 3 | `fig:tng50_skirt_views` | five TNG50-SKIRT images of one galaxy and their measured attenuation with the model prediction | no | TNG50-SKIRT images |
| 4 | `fig:tng50_skirt` | best scattering index against inclination for the TNG50-SKIRT images; `04_tng50_skirt_residuals.pdf`: the residuals in all bands | no | TNG50-SKIRT images |
| 5 | `fig:age_columns` | the mean column and the dust-optical-depth fraction of the TNG50 columns against stellar age | no | TNG50 particle data |
| 6 | `fig:ptau_age` | P(tau_V \| t), the distribution of the V-band optical depth against stellar age, at the final inference | no | none |
| 7 | `fig:param_intuition` | what each parameter does, for young and old stars | no | none |
| 8 | `fig:params` | the effect of each parameter, one at a time, on the galaxy attenuation curve | no (see note) | none |
| 9 | `fig:local` | the UV-optical slope against A_V at z ~ 0 and the slope and bump at z ~ 1, with the joint inference | no | GSWLC (Salim et al. 2016, 2018), KC13 stacks, TNG50-SKIRT, Trayford et al. (2020), Calzetti et al. (2000), Salim & Narayanan (2020) |
| 10 | `fig:tng_params` | the relative width of the TNG50 views against the joint posterior, and the old-star width | no | TNG50 particle data |
| 11 | `fig:n18pop` | the population model against the attenuation curves of Narayanan et al. (2018) | no | N18 median attenuation curve and its band |
| 12 | `fig:sfh` | one dust model under named and stochastic star formation histories, and the scatter of the slope at fixed A_V | no | GSWLC |
| 13 | `fig:irxb` | IRX against beta_UV: the fitted model population against data it never saw | no | Takeuchi et al. (2012), Bourne et al. (2017), Heinis et al. (2013) |
| 14 | `fig:clumps` | the clump family of dust structures | no | none |
| 15 | `fig:cloud_population` | the clump family built from a population of independent clouds | no | none |
| 16 | `fig:scatter` | scattering as an effective absorption, compared with Monte Carlo radiative transfer through plane-parallel slabs | yes (`prep_16_scatter.py`, `montecarlo_slab.py`) | none |
| 17 | `fig:effext` | effective extinction curves for the scattering index; `17_effext_grains.pdf` (`fig:grains`): the WD01 grain model | the grain panels (`prep_17_effext.py`) | none |
| 18 | `fig:column_distribution` | the attenuation of one TNG50-SKIRT image predicted from its particle column, against the measurement | no | TNG50-SKIRT image and particle data |
| 19 | `fig:joint_contours` | the joint posterior of the shared parameters (the contours are stored, not the chains) | no | KC13 stacks, GSWLC |
| 20 | `fig:lit` | eight published attenuation curves with the model fit at eta = 0.90 | no | the eight published attenuation curves |

The recomputed data agree with the shipped data to better than 1e-7 (Figures 1, 2 and 16) and 3e-4 (the grain panels
of Figure 17, from the shipped grain tables).

Note on Figure 8: its galaxy attenuation curves are evaluated on a 600-point wavelength grid with the stellar light
smoothed by 0.01 dex. The package's shipped SSP table is not smoothed, so `laplace_dust.summarize` gives a UV slope
S = A_1500/A_V about 2% below the figure's for the same parameters and star formation history (0.4% for a 30 Myr burst);
A_V and the change of S with each parameter agree to better than 1%.

The figures drawn only from shipped data come from pipelines that need data that cannot be shipped (the TNG50-SKIRT
images behind an API key, the TNG50 particle data) or the joint inference itself. Where every number
comes from is in `laplace_dust/data/PROVENANCE.md`.
