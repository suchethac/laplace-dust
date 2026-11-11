# The figures of the paper

`sh make_all.sh` recomputes the figures that need only this package and draws all 14 into `output/`
(about a minute; the Monte Carlo of Figure 14 is most of it). Each figure is a pair of scripts:
`prep_<NN>_<name>.py` computes the data and writes `output/data/<NN>_<name>.json`; `plot_<NN>_<name>.py` reads the
shipped `laplace_dust/data/figdata/<NN>_<name>.json` and draws only the shipped data, except that `plot_03_grains.py` evaluates the effective opacity of eq:eta with `laplace_dust.grains.effective_opacity` for its eta sequence, because that equation is what the figure shows. The shipped data are the
paper's numbers; a recomputed file can be compared with them directly (the six preps here agree with the shipped data
to better than 1e-7, except the effective extinction curves of Figure 3, which agree to 1e-3).

| # | What it shows | Prep | Inputs beyond this package |
|---|---|---|---|
| 1 | the synthetic two-armed spiral: dust column, young and old stars | `prep_01_schematic.py` (`toy_galaxy.py`) | none |
| 2 | from the extinction curve and the geometry to the galaxy attenuation curve | `prep_02_laplace.py` (`toy_galaxy.py`) | none |
| 3 | the WD01 grain model; the script writes two PDFs: `03_grains.pdf` (extinction by population; albedo and asymmetry parameter) and `03_effext.pdf` (the effective extinction curves of WD01 MW grains for scattering indices eta = 0, 0.5, 1 and 1.6, the eta = 0.4 to 1.6 prior band, and the diffusion limit) | `prep_03_grains.py` | none |
| 4 | the effect of each parameter of the fiducial model, one at a time | `prep_04_params.py` | none |
| 5 | five views of one TNG50-SKIRT galaxy (599865): V-band thumbnails and the measured attenuation in all 16 bands with the fiducial model fitted to all 16 bands of each view | shipped data | the TNG50-SKIRT images (TNG API key); the V-band thumbnails are drawn only if `05_views_thumbnails.npz` is present |
| 6 | `06_tng50_skirt.pdf`: best scattering index against inclination for 120 views of 24 TNG50-SKIRT galaxies with gas (circles star-forming, squares quiescent, blue disk, green spheroid, gray for A_V below 0.10, open for dust-map correlation below 0.95; medians of all constrained and of the dusty views; the fitted eta = a + b cos i with the 68% band of the line and the 68% band of the views, which is the sampling prior eta = max(0, a + b cos i + s e) with a = 0.32, b = 1.15, s = 0.29 and e Student-t with 4 degrees of freedom); `06_residuals.pdf`: residuals in all 16 bands at the best eta and tau_clear (PDR clearing time) and at eta = 1 with tau_clear refitted | shipped data | the TNG50-SKIRT images |
| 7 | populations reproducing the Narayanan et al. (2018) attenuation curves at z = 0, 2, 4, 6, with assumed and with fitted widths | shipped data | N18 median attenuation curves and their Figure 9 bands |
| 8 | eight literature attenuation curves with fits of three geometries | shipped data | the published parameterizations |
| 9 | bump strength against slope for the fiducial grains, with KC13 and N18 | shipped data | UniverseMachine SFHs |
| 10 | one grain model, a diversity of attenuation curves (SFH shapes, stochastic, UniverseMachine, TNG300) | shipped data | SFH libraries |
| 11 | slope against A_V at z = 0 for model populations against Salim et al. (2018), Trayford et al. (2020) and Chevallard et al. (2013) | shipped data | S18 and Trayford et al. (2020) Figure 5 values |
| 12 | examples of P(tau_V) and the attenuation curves they give | `prep_12_ptau.py` | none |
| 13 | attenuation of one TNG50-SKIRT view (galaxy 599865, view O4, i = 84 deg) predicted from its V-weighted dust column distribution at the eta fitted to all 16 bands, with the measured attenuation, the column histogram and a moment-matched gamma distribution | shipped data | TNG50-SKIRT particle data |
| 14 | Monte Carlo slabs against the effective absorption; best eta against inclination | `prep_14_scatter.py` (`montecarlo_slab.py`) | none |

File numbers follow the order of the manuscript when the figures were ported; the published paper may number its figures differently, so refer to the content column.

Figures 5, 6, 7, 8, 9, 10, 11 and 13 come from pipelines that need data that
cannot be shipped (6 GB of TNG50-SKIRT images behind an API key, SFH libraries) or the production code; their data
ship with provenance in `laplace_dust/data/PROVENANCE.md`.
