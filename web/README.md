# Interactive explorer of the Laplace transform chain

An interactive version of Figure 2 of the paper, in two tabs.

**Fiducial model.** Six linked panels follow the chain of the fiducial model: (a) grains, (b) the distribution of
V-band optical depths, (c) the Laplace transform in opacity space, (d) the attenuation of young and old stars, (e) the
star formation history, (f) the galaxy attenuation curve. Every control updates all panels; hovering a wavelength in
(a), (d) or (f) marks it everywhere, marks its opacity in (c), and shades in (b) the columns with tau_V < 1/k that this
wavelength sees. Pin freezes the current galaxy attenuation curve for comparison.

**Synthetic galaxy (Figure 2).** The exact version of the paper's Figure 2, from the particle columns of the synthetic
galaxy of Figures 1 and 2 (`figures/toy_galaxy.py`), with no parametric model: the three maps of Figure 1,
(a) the extinction curve, (b) P(tau_V | t), (c) the transform T(k, t) as attenuation, (d) A_lambda(t), which is (c)
read at k = k_lambda, and (e) the attenuation curves of two ages and of the galaxy. eta and f_C change only k_lambda,
so (b) and (c) stay fixed. Hovering a heat map sets the age cursor (and, in (d), the wavelength); the two dashed age
lines can be dragged. "Paper's Figure 2" restores eta = 0, f_C = 1, the galaxy's own SFH exp(-t / 6 Gyr) and the
3 Myr and 3 Gyr ages, and the readout then gives the paper's numbers (A_FUV/A_V = 2.91 for the galaxy, 2.72 for the
extinction curve, 1.65 and 1.73 at the two ages).

The page is static: no build step, no framework, no network requests other than its own files.

```
index.html, style.css   the page
app.js                  loads data.json, starts the two tabs, switches between them
fiducial.js             the fiducial tab: state, presets, panels (a) to (f), the linked cursor, Pin
synthetic.js            the Figure 2 tab: maps, heat maps, age and wavelength cursors, draggable ages, Pin
controls.js             sliders and the SFH controls shared by both tabs
sfh.js                  the star formation histories as SSP weights, as log-age bin weights, and for panel (e)
stochastic.js           the bursty SFH (see below)
plot.js                 a few lines of SVG plotting (axes, lines, stems, shaded bands, heat maps)
model.js                the package's equations ported line for line (families.py, grains.py, model.py, ssp.py),
                        the synthetic galaxy's sum over age bins (toy_galaxy.py), the Calzetti et al. (2000)
                        attenuation curve, and the readout at exact wavelengths
data.json               the 1/lambda grid, the raw WD01 tables, the smoothed SSP spectra, the fiducial parameters,
                        the synthetic galaxy, and reference numbers from the Python package (export_data.py)
test_model.mjs          compares model.js with those reference numbers
```

## Wavelength grid and spectra

Every wavelength panel uses the 300-point grid of the shipped smoothed spectra, 1/lambda = 0.3 to 8 per micron
(`load_ssp().smooth_inv_lam_um`), with the SSP spectra smoothed to R ~ 50 (`L_lambda_smooth`), as the paper's
Figure 2. The fiducial tab draws 1 to 8 per micron. The readout (A_V, S = A_1500/A_V, the 2175 A bump excess over a
straight line in 1/lambda between 1900 and 2500 A, the nebular over stellar E(B-V), and the light from stars younger
than t_bc) reads the galaxy A_lambda at the exact wavelengths (5500, 1500, 4400 A, ...) by linear interpolation in
1/lambda; the nebular E(B-V) uses the opacity at the exact Balmer-line, B and V wavelengths.

## Bursty star formation histories

Ported from the paper's analysis script `test29_stochastic.py`: the log SFR is offset from a smooth base by a Gaussian
process with the broken power-law power spectrum of Caplar & Tacchella (2019), PSD(f) = 1 / (1 + (tau_break f)^2)
(alpha = 2, a damped random walk). Complex Gaussian amplitudes with that spectrum (none at zero frequency) are
transformed to time on 1 Myr steps, divided by their standard deviation and multiplied by sigma [dex]. Inside the
window SFR = base x 10^offset; beyond it the SFR is the base. In the fiducial tab the 1 Myr steps are summed into the
SSP age bins they fall in, as in test29.

Simplified or changed relative to test29:
- the base is a constant SFR over the last 10 Gyr (test29 uses a delayed-tau base, age 10 Gyr, tau 3 Gyr);
- sigma (0 to 1 dex, default the paper's 0.35) and tau_break (10 to 3000 Myr, default 300 Myr) are controls, where
  test29 fixes sigma = 0.35 dex and draws tau_break log-uniform in 100 Myr to 1 Gyr;
- the window is 4096 steps of 1 Myr (4.096 Gyr) instead of 4000, so that a radix-2 FFT applies;
- the random numbers come from mulberry32 with Box-Muller (seeded; the same seed gives the same history), not numpy;
- the SSP bin that straddles the window edge gets the base for its part beyond the window (test29's comment says so,
  its code leaves that part empty);
- in the Figure 2 tab every SFH weights the 40 log-age bins by psi(t_c) t_c (mass per dex at the bin center, as
  `toy_galaxy.build()` does for its own SFH), so the bursty SFH is sampled at the bin centers.

## Run locally

From the repository root:

```bash
python3 -m http.server -d web 8000
```

then open http://localhost:8000. (Opening index.html as a file does not work: browsers block the data request.)

## Regenerate data.json

```bash
python3 web/export_data.py
```

It reads the package and `figures/toy_galaxy.py` in this checkout (scipy is needed for the maps of Figure 1). The
spectra, the grid and the synthetic galaxy's tables are rounded to 5 significant digits, the grain tables to 6 (one
more, because 1 - albedo amplifies their rounding near albedo 1), the maps (120 x 120, averaged from 360 x 360) to 3.
The synthetic galaxy's transform is recomputed from its particle columns on k = linspace(0, 10, 401), the paper's
0.025 step, so that the paper's Figure 2 numbers come out exactly. The file is about 850 KB.

## Test

```bash
node web/test_model.mjs
```

It recomputes, in JavaScript, the effective opacity, the diffuse and birth-cloud transmissions, the galaxy attenuation
curve for a constant SFH over 1 Gyr and for a delayed one, the readout, the worked example of Section 2, and the
synthetic galaxy's Figure 2 (attenuation curve and A_FUV/A_V of the galaxy, the extinction curve and the two ages,
also against the paper's numbers in `laplace_dust/data/figdata/02_laplace.json`), and fails if any differs from the
Python numbers by more than 1e-4 (relative). It also checks that the bursty SFH repeats for the same seed.

## Notes

- The "Half thin, half thick" preset replaces the gamma layer by the worked example of Section 2 (equal light behind
  tau_V = 0.1 and 3, evaluated with `laplaceNumeric`) and turns the birth clouds off; the readout then also shows the
  worked numbers at the opacity 3 used in the paper (A_V = 0.80, A_FUV/A_V = 1.34).
- The t_bc slider runs to 30 Myr, beyond the 1 to 10 Myr prior support, to show what longer-lived clouds do.
- In the Figure 2 tab opacities above k = 10 (reached only for large eta and f_C) read the transform at k = 10.
