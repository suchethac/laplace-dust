# Interactive explorer of the Laplace transform chain

An interactive version of Figure 2 of the paper, in two tabs.

The two tabs share one layout: a top strip (the model and its presets, or the maps; the star formation history; the
readout with Reset and Pin), a block of parameters, and five panels in the order of Figure 2 with the same axes where
the same quantity appears (1/lambda from 1 to 8 per micron, tau_V from 0 to 8, the opacity range by one rule).

**Parametric model.** The general form of the paper,

    T(t) = T_d(k) { f_esc(t) + [1 - f_esc(t)] T_bc(k) },

with the diffuse layer T_d and the birth-cloud layer T_bc each any column distribution of the paper's table of
sightline distributions (laplace_dust/families.py): uniform screen, covering fraction (screen with f_u), gamma,
gamma plus unobscured, lognormal (40-node Gauss-Hermite, mean column and sigma_ln, mu = ln(mean) - sigma^2/2), Poisson
clumps, stars mixed in a slab, stars mixed in a sphere, one-sided stable exp(-a k^p), tempered stable
exp{-a[(k + b)^p - b^p]}, and two columns; the birth clouds may also be "none". Either layer can take an unobscured
fraction f_u (for the clouds an optional extension) and, on request, a second independent sub-layer of any family
(independent layers multiply; f_u then bypasses both). Changing a family keeps the mean column where the new family has
one (screen tau_0 = gamma mean = N tau_c = lognormal mean = slab tau_0 / 2 = sphere 3 tau_0 / 4 = tempered a p
b^(p - 1)). The age dependence is none (one population: the clouds are ignored and the nebular lines see the diffuse
dust alone), a step at t_bc, or a smooth escape f_esc = 1 - exp(-t / t_esc). The fiducial model of the paper is the
default preset: gamma plus f_u, gamma, a step at 10 Myr. The presets are grouped as one population (uniform screen,
clumpy screen of Natta & Panagia, mixed slab, turbulent screen, half thin and half thick, power-law attenuation) and
with birth clouds (fiducial, Charlot & Fall, clumpy clouds, leaky clouds, slowly dispersing clouds); each button's
tooltip names its reference. Presets set the geometry and the age dependence, not the grains or the SFH.

The panels: (a) the effective extinction curve (with the eta = 0 extinction curve), (b) the column distribution of
each layer (densities as lines, point masses such as a screen, the columns of Poisson clumps or f_u as arrows whose
heights are their probabilities) with each layer's mean column and variance-to-mean ratio, (c) the transform outside
and inside the clouds, (d) the attenuation per wavelength of two age groups (step), three representative ages (1 Myr,
t_esc, 1 Gyr; smooth escape) or all stars (none), (e) the attenuation curves of the galaxy and of those populations.
Densities in closed form are drawn exactly (the stable family with p = 1/2 is the Levy density); for the stable family
with other p and for the tempered stable family the density is computed by a fixed-Talbot inversion of the transform
(drawn dashed and labeled as numerical), set to zero where the Chernoff bound puts less than 1e-8 of the light below
that column, and not drawn (with a note) where the inversion gives clearly negative or non-finite values or p > 0.95.
A layer with a sub-layer has its density not drawn (it would be a convolution); its moments are given. The stable
family with p < 1 has an infinite mean and variance, and the panel says so.

Hovering a wavelength in (a), (d) or (e) marks it everywhere, marks its opacity in (c), and shades in (b) the columns
with tau_V < 1/k that this wavelength sees. Pin freezes the current galaxy attenuation curve for comparison.

**Synthetic galaxy.** The synthetic galaxy of the paper's Figures 1 and 2 (`figures/toy_galaxy.py`), from its
particle columns with no parametric model: the three maps of Figure 1, its star formation history (with the 40 age
bins that sample it and the two chosen ages), and Figure 2: (a) the extinction curve, (b) P(tau_V | t), (c) the
transform T(k, t) as attenuation, (d) A_lambda(t), which is (c) read at k = k_lambda, and (e) the attenuation curves of
two ages and of the galaxy. eta and f_C change only k_lambda, so (b) and (c) stay fixed. Hovering a heat map or the
SFH sets the age cursor (and, in (d), the wavelength); the two dashed age lines can be dragged in the heat maps and
in the SFH. "Reset to the paper's values" restores the paper's build parameters, eta = 0, f_C = 1, the galaxy's own SFH
exp(-t / 6 Gyr) and the 3 Myr and 3 Gyr ages, and the readout then gives the paper's numbers (A_FUV/A_V = 2.91 for
the galaxy, 2.72 for the extinction curve, 1.65 and 1.73 at the two ages).

"How the galaxy is built" changes the galaxy itself: the light-weighted mean diffuse column (1.6), the log-normal
width s of the dust field (0.75), a scale on the birth-cloud columns (1), the cloud clearing time (8 Myr), the fraction
of clusters that break out at birth (0.12), and a scale on the stellar scale height of the dispersed stars (1). At the
paper's values the panels use all 160,000 particles (the exact path). As soon as one of these moves, the columns of
20,000 particles (every 8th of each age bin) are rebuilt in the browser from their stored ingredients:

    tau = column / Z(s) * smooth * exp(s g) * F_front(u * scale)  +  [cloud kept] cloud_scale * cloud * exp(-t / t_clear)

with smooth the dust pattern at the particle's pixel without its small-scale term, g the Gaussian field there, u the
unit height draw (scale 0.3 for stars still in clusters, h(age) x the height scale for the others), cloud the
cluster's Gamma(1.5, 2.0) draw and its breakout uniform (the cloud is kept when the uniform is at least f_break).
Z(s), the light-weighted mean of smooth x exp(s g) over the disk, is computed in Python on the full 360 x 360 maps
for s = 0 to 1.5 in steps of 0.01 and interpolated in log, so the mean column stays at its value for any s. Then
P(tau_V | t), T(k, t) on k = linspace(0, 10, 161) (the exact sum over the particles), A_lambda(t), the attenuation
curves and the dust map follow. At the paper's values the subsample gives A_FUV/A_V = 2.90 for the galaxy and 1.65 and
1.72 at the two ages (all particles: 2.91, 1.65, 1.73). The derived numbers next to the controls (the V light of stars
older than 1 Gyr at tau_V < 0.1, and the mean column of stars younger than 10 Myr and older than 1 Gyr, V-light
weighted) always come from the subsample.

The star maps show by default the stars "as observed through the dust" at the cursor wavelength (5500 A, V, without
a cursor), so they follow every build slider, the grains, the SFH and the cursor; "stars without dust" shows Figure 1.
An observed map is the full-resolution map of Figure 1 times a smooth transmission map from the particle subsample:
the map of mass x exp(-k_lambda tau) over the map of mass, both blurred by 3 pixels on the 120 x 120 grid (1 where
there are no stars). This reads as dimming; the raw subsample map, tried first, looked grainy.

## Using the page

- Every slider shows its value in a number field (type a value and press Enter; it is clamped to the range). A double
  click on the slider, or its ↺, returns that parameter to its default; a changed value is drawn in the accent color.
  Arrow keys move a focused slider. Each control has a one-line hint (tooltip, and shown while it has focus) saying
  what raising it does; each panel title has a tooltip saying what the panel shows.
- The star formation history has its natural parameters in both tabs: constant (duration), delayed (tau and age),
  exponential (e-folding time, and whether it rises or declines toward today), single burst (age), bursty (scatter,
  break timescale, seed). The exponential exp(-t/tau) in lookback time t, the synthetic galaxy's own SFH, rises
  toward today; the checkbox turns it into exp(+t/tau), declining toward today.
- Reset returns a tab to the paper's values (in the Synthetic galaxy tab: build, grains, SFH, ages, cursor and pin).
- The view is kept in the URL hash (the tab and every parameter that differs from its default), so copying the
  address (or "Copy link") shares it and a reload keeps it. Unknown or out-of-range values fall back to the defaults.
- The round button next to "Copy link" cycles the color theme auto -> light -> dark (auto follows the system). The
  choice is remembered in this browser (localStorage), not in the URL. In the dark theme the maps and heat maps run
  from the dark background (nothing) to light (more).

Styled after the Furo theme (the Sphinx documentation theme by Pradyun Gedam, MIT licence): its color tokens, font
stacks, thin borders, small radii, sidebar-style sections and note boxes. No Furo file is copied here.

The page is static: no build step, no framework, no network requests other than its own files.

```
index.html, style.css   the page
app.js                  loads data.json, starts the two tabs, switches between them, keeps the view in the URL hash,
                        Copy link; the Synthetic galaxy tab's code and galaxy.json load only when that tab first opens
core.js                 the physics, no DOM: the package's equations ported line for line (families.py, grains.py,
                        model.py, ssp.py), the synthetic galaxy's sum over age bins, the Calzetti et al. (2000)
                        attenuation curve, the readout at exact wavelengths; the fixed-Talbot inversion for the stable
                        and tempered stable densities; the bursty SFH; the star formation histories; the column
                        families of a layer, their moments and densities, and the presets
ui.js                   shared by both tabs: the theme button, axes and wavelength marks, SVG plotting (lines, stems,
                        bands, heat maps), sliders and SFH controls, the SFH panel, the timing hook window.__perf
parametric.js           the Parametric model tab: state, presets, the SFH, panels (a) to (e), the linked cursor, Pin
galaxy.js               the Synthetic galaxy tab: maps, SFH, heat maps, build controls, cursors, draggable ages, Pin
galaxy_core.js          the synthetic galaxy's columns rebuilt from the particles' ingredients, its T(k, t),
                        histogram and observed star maps
data.json               the 1/lambda grid, the raw WD01 tables, the smoothed SSP spectra, the fiducial parameters
                        (export_data.py)
galaxy.json             the synthetic galaxy: the exact P(tau_V | t) and T(k, t), the ingredients of 20,000 particles,
                        Z(s), the maps (export_galaxy.py, run by export_data.py)
test_model.mjs          compares core.js and galaxy_core.js with the Python numbers in tests/reference.json
tests/reference.json    reference numbers from the Python package, for the test only (the page never fetches it)
tests/budget.py         the size and speed budget; writes tests/budget.md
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
- in the Synthetic galaxy tab every SFH weights the 40 log-age bins by psi(t_c) t_c (mass per dex at the bin center, as
  `toy_galaxy.build()` does for its own SFH), so the bursty SFH is sampled at the bin centers.

## Run locally

From the repository root:

```bash
python3 -m http.server -d web 8000
```

then open http://localhost:8000. (Opening index.html as a file does not work: browsers block the data request.)

## Regenerate data.json and galaxy.json

```bash
python3 web/export_data.py
```

It reads the package and `figures/toy_galaxy.py` in this checkout (scipy is needed for the maps of Figure 1) and
writes both files and tests/reference.json. In data.json the spectra and the grid are rounded to 5 significant digits
and the grain tables to 6 (one more, because 1 - albedo amplifies their rounding near albedo 1); it is about 370 KB
(120 KB gzip). galaxy.json (about 540 KB, 345 KB gzip, loaded when its tab first opens) stores its large arrays in
base64: the exact T(k, t) from all particle columns on k = linspace(0, 10, 401), the paper's 0.025 step, as float32 so
that the paper's Figure 2 numbers come out exactly; P(tau_V | t) as 16-bit rows scaled to their peak; the particles'
ingredients as 16 bits between their extremes (the smooth column in its logarithm); and the 120 x 120 maps (averaged
from 360 x 360) as 8 bits. The Python reference for the tweaked columns is computed from the decoded 16-bit values, so
the test checks the formulas, not the storage.

## Test

```bash
node web/test_model.mjs
```

It recomputes, in JavaScript, the effective opacity, the diffuse and birth-cloud transmissions, the galaxy attenuation
curve for a constant SFH over 1 Gyr and for a delayed one, the readout, the worked example of Section 2, and the
synthetic galaxy's Figure 2 (attenuation curve and A_FUV/A_V of the galaxy, the extinction curve and the two ages,
also against the paper's numbers in `laplace_dust/data/figdata/02_laplace.json`), and fails if any differs from the
Python numbers by more than 1e-4 (relative). For the tweakable galaxy, export_galaxy.py rebuilds the subsample's
columns for one non-default set (column 2.5, s 1.2, cloud scale 2, t_clear 20 Myr, f_break 0.5, height scale 2) with
its own copy of the formulas; the test compares the JavaScript columns (max absolute difference below 1e-4) and the
galaxy's A_FUV/A_V (relative difference below 1e-3), checks the subsample at the defaults against Python, and checks
that it stays within 0.03 (galaxy) and 0.05 (the two ages) of all particles. It also checks that the bursty SFH
repeats for the same seed.

## Size and speed budget

```bash
python3 web/tests/budget.py
```

needs the python playwright package with Chromium. It serves web/, measures every file the page fetches (raw and
gzip -9), which load first, the first render, 30 slider moves in each tab (from the timing hook window.__perf) and
the animation frames requested while idle, writes tests/budget.md, and exits 1 if anything is over: first load at most
250 KB gzip and 8 files, any later single fetch at most 400 KB gzip, first render at most 500 ms, a Parametric model
slider move median 16 ms and 95th percentile 30 ms, a Synthetic galaxy rebuild median 30 ms and 95th percentile 50 ms,
no idle frames. The chain of numbers is cached per parameter set (and the numerical densities per layer), so moving
the cursor or pinning only redraws; heat maps are drawn once per data change and theme.

## Notes

- The "Half thin, half thick" preset replaces the gamma layer by the worked example of Section 2 (equal light behind
  tau_V = 0.1 and 3, evaluated with `laplaceNumeric`) and turns the birth clouds off; the readout then also shows the
  worked numbers at the opacity 3 used in the paper (A_V = 0.80, A_FUV/A_V = 1.34).
- The t_bc slider runs to 30 Myr, beyond the 1 to 10 Myr prior support, to show what longer-lived clouds do.
- In the Synthetic galaxy tab opacities above k = 10 (reached only for large eta and f_C) read the transform at k = 10.
