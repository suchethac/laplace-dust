# The figures of the paper

`sh make_all.sh` recomputes the figures that need only this package and draws all 14 into `output/`
(about a minute; the Monte Carlo of Figure 14 is most of it). Each figure is a pair of scripts:
`prep_<NN>_<label>.py` computes the data and writes `output/data/<NN>_<label>.json`; `plot_<NN>_<label>.py` reads the
shipped `laplace_dust/data/figdata/<NN>_<label>.json` and draws, with no physics in it. The shipped data are the
paper's numbers; a recomputed file can be compared with them directly (the six preps here agree with the shipped data
to better than 1e-8, except the effective curves of Figure 3, which agree to 2e-4).

| # | Label | What it shows | Prep | Inputs beyond this package |
|---|---|---|---|---|
| 1 | fig:schematic | the synthetic two-armed spiral: dust column, young and old stars | `prep_01_schematic.py` (`toy_galaxy.py`) | none |
| 2 | fig:laplace | from the extinction curve and the geometry to the galaxy attenuation curve | `prep_02_laplace.py` (`toy_galaxy.py`) | none |
| 3 | fig:grains | the WD01 grain model: extinction by population, albedo, effective extinction curves | `prep_03_grains.py` | none |
| 4 | fig:params | the effect of each parameter of the fiducial model, one at a time | `prep_04_params.py` | none |
| 5 | fig:atlas_views | five views of one galaxy of the TNG50-SKIRT images with the fiducial model inferred per view | shipped data | the TNG50-SKIRT images (TNG API key); the V-band thumbnails are drawn only if `05_views_thumbnails.npz` is present |
| 6 | fig:atlas | residuals and best scattering index over the TNG50-SKIRT views | shipped data | the TNG50-SKIRT images |
| 7 | fig:n18pop | populations reproducing the Narayanan et al. (2018) attenuation curves at z = 0, 2, 4, 6 | shipped data | N18 median curves and their Figure 9 bands |
| 8 | fig:fits | eight literature attenuation curves with fits of three geometries | shipped data | the published parameterizations |
| 9 | fig:kc | bump strength against slope for the fiducial grains, with KC13 and N18 | shipped data | UniverseMachine SFHs |
| 10 | fig:sfh | one grain model, a diversity of attenuation curves (SFH shapes, stochastic, UniverseMachine, TNG300) | shipped data | SFH libraries |
| 11 | fig:local | slope against A_V at z = 0 against Salim et al. (2018) | shipped data | S18 and Trayford et al. (2020) Figure 5 values |
| 12 | fig:ptau | examples of P(tau_V) and the attenuation curves they give | `prep_12_ptau.py` | none |
| 13 | fig:atlas_ptau | the V-weighted column distribution of one galaxy at two inclinations | shipped data | TNG50-SKIRT particle data |
| 14 | fig:scatter | Monte Carlo slabs against the effective absorption; best eta against inclination | `prep_14_scatter.py` (`montecarlo_slab.py`) | none |

The labels are the paper's LaTeX labels. Figures 5, 6, 7, 9, 10, 11 and 13 come from pipelines that need data that
cannot be shipped (6 GB of TNG50-SKIRT images behind an API key, SFH libraries) or the production code; their data
ship with provenance in `laplace_dust/data/PROVENANCE.md`.
