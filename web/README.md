# Interactive explorer of the Laplace transform chain

An interactive version of Figure 2 of the paper: from the extinction curve and the geometry to the galaxy attenuation
curve. Five linked panels follow the chain (a) grains, (b) the distribution of V-band optical depths, (c) the Laplace
transform in opacity space, (d) the attenuation of young and old stars, (e) the galaxy attenuation curve. Every
control updates all panels; hovering a wavelength in (a), (d) or (e) marks it everywhere, marks its opacity in (c), and
shades in (b) the columns with tau_V < 1/k that this wavelength sees.

The page is static: no build step, no framework, no network requests other than its own files.

```
index.html, style.css   the page
app.js                  state, controls, presets, the linked cursor, and the panels
plot.js                 a few lines of SVG plotting (axes, lines, stems, shaded bands)
model.js                the package's equations ported line for line (families.py, grains.py, model.py, ssp.py),
                        plus the Calzetti et al. (2000) attenuation curve and the 2175 A bump excess
data.json               the wavelength grid, the raw WD01 tables, the SSP table, the fiducial parameters, and
                        reference numbers from the Python package (written by export_data.py)
test_model.mjs          compares model.js with those reference numbers
```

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

It reads the package in this checkout. The SSP table is rounded to 5 significant digits and the grain tables to 6
(one more, because 1 - albedo amplifies their rounding near albedo 1). The file is about 230 KB.

## Test

```bash
node web/test_model.mjs
```

It recomputes, in JavaScript, the effective opacity, the diffuse and birth-cloud transmissions, the galaxy attenuation
curve for a constant star formation history over 1 Gyr and for a delayed one, A_V, S and the E(B-V) ratio, and the
worked example of Section 2, and fails if any differs from the Python numbers by more than 1e-4 (relative).

## Notes

- The thick galaxy attenuation curve in (e) is shown as a running mean over 7 grid points, as in the paper's figures,
  so that the stellar absorption features imprinted by the age weights do not dominate it. The readout is unsmoothed.
- The "Half thin, half thick" preset replaces the gamma layer by the worked example of Section 2 (equal light behind
  tau_V = 0.1 and 3, evaluated with `laplaceNumeric`) and turns the birth clouds off; the readout then also shows the
  worked numbers at the opacity 3 used in the paper (A_V = 0.80, A_FUV/A_V = 1.34).
- The t_bc slider runs to 30 Myr, beyond the 1 to 10 Myr prior support, to show what longer-lived clouds do.
