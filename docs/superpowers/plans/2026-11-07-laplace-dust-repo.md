# Laplace Dust Companion Repository Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A public, standalone `laplace_dust` package (numpy core, JAX-compatible) with a tutorial notebook and the scripts behind all 14 figures of the paper "A Laplace-Transform Formulation of Galaxy Dust Attenuation".

**Architecture:** Five small modules (`families`, `grains`, `grid`, `ssp`, `model` + `gradients`) implement the paper's equations on arrays; shipped data (grain cross-section tables we computed, a reduced solar-metallicity SSP table, one JSON per figure) make everything run offline; `figures/prep_*` recompute the six figures that need only this package and `figures/plot_*` draw all 14 from JSON.

**Tech Stack:** Python >= 3.10, numpy; scipy (tests, lognormal); matplotlib + scienceplots (figures); optional jax, h5py, dust_extinction; pytest; GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-11-07-laplace-dust-repo-design.md` (copied from `~/.claude/jobs/3c52b7e9/tmp/`).

**Source of truth while building:** the paper worktree `~/writing-workspace/.claude/worktrees/paper-laplace-dust/projects/laplace_dust_attenuation/` at commit c2e9bfc (read only; never edit it). `PAPER` below means that path; `ANALYSIS` means `PAPER/analysis`.

## Global Constraints

- Core package imports only `numpy` (and `dataclasses`, `importlib.resources`); `scipy` only inside `families.lognormal` and tests; never `tengri`.
- Comment on nearly every line of package code, prep and plot scripts, in plain astronomical language; where a line implements a paper equation write its label, e.g. `# eq:Td`.
- Functions under 50 lines, files under 400 lines, frozen dataclasses, no in-place mutation of inputs.
- Banned in any public text or identifier: "Atlas" (write "TNG50-SKIRT images"), "Sightline Model", "UV ceiling", "ledger", "pooled", "corner solution", "pilot", "bump carrier(s)" (write "small carbonaceous grains"), "Paper I/II", "SEDUniverseMachine". Never bare "curve": "attenuation curve" or "extinction curve". American spelling. No em dashes.
- Never copy: the TNG API key (`~/.tng_api_key`), any `~/.claude/jobs/...` path, the owner's Gmail address, any raster scan of a journal page (`ANALYSIS/*.png`).
- Wavelength grid of all curves: `np.geomspace(1250.0, 10000.0, 140)` A followed by the six landmarks `[5500, 4400, 4861, 6563, 1500, 2175]` A (146 points), identical to `ANALYSIS/sfh_model.py` lines 21-24.
- Fiducial values: `f_C=0.34, eta=1.0, tau_d=0.85, theta_d=0.10, f_u=0.13, tau_bc=2.05, theta_bc=0.31, t_bc=1e7` yr. Prior support: `f_C` 0-1.5, `eta` 0.4-1.6, `tau_d` 0-3, `theta_d` 0.01-10, `f_u` 0-1, `tau_bc` 0-5, `theta_bc` 0.01-10, `t_bc` 1e6-1e7 yr.
- Commit messages: `<type>: <description>` with the attribution lines from the session reminder.

## Review Focus

1. `effective_opacity` called with a wavelength outside the grain table (below 1000 A or above 30000 A) must raise `ValueError` naming the limits, not extrapolate silently. Test in Task 3.
2. `gamma(k, tau_mean, theta)` with `theta -> 0` (e.g. 1e-12) must return the screen `exp(-tau_mean k)` without overflow or NaN. Test in Task 2.
3. `galaxy_attenuation` with SFH weights that are all zero, or an SSP table on a different grid than `k`, must raise `ValueError`, not divide by zero. Test in Task 5.
4. `DustParams` outside the prior support (e.g. `f_u = 1.2`) must be accepted by the dataclass but `validate(params)` must list every violated range. Test in Task 5.
5. A plot script run from any working directory must find `data/figdata` through the package, not through `os.getcwd()`. Test in Task 7.

---

### Task 1: Repository skeleton, package shell, docs, GitHub remote

**Files:**
- Create: `~/Projects/laplace-dust/` with `pyproject.toml`, `LICENSE` (BSD-3-Clause, copyright 2026 Suchetha Cooray), `.gitignore` (python, `figures/output/`, `.ipynb_checkpoints`, `*.pdf` under `figures/output`), `README.md` (title + one paragraph placeholder; filled in Task 10), `laplace_dust/__init__.py` (version `0.1.0`, docstring with the five-line idea), `laplace_dust/backend.py`, `tests/__init__.py`, `tests/test_backend.py`, `docs/superpowers/specs/2026-11-07-laplace-dust-repo-design.md` (copy), `docs/superpowers/plans/2026-11-07-laplace-dust-repo.md` (this file).

**Interfaces:**
- Produces: `backend.array_module(xp=None)` returns `numpy` when `xp is None`, else `xp` unchanged (so every function takes `xp=None` and calls `xp = array_module(xp)`).
- `pyproject.toml`: name `laplace-dust`, package `laplace_dust`, `dependencies = ["numpy>=1.24"]`, extras `figures = ["matplotlib>=3.7", "scipy>=1.10", "scienceplots>=2.1"]`, `jax = ["jax>=0.4"]`, `ssp = ["h5py>=3.8"]`, `grains = ["dust_extinction>=1.2"]`, `dev = ["pytest>=7", "scipy>=1.10", "nbformat", "nbconvert", "jupyter"]`; `[tool.setuptools.package-data] laplace_dust = ["data/**/*"]` (data lives at `laplace_dust/data/` so `importlib.resources` finds it; the top-level spec path `data/` becomes `laplace_dust/data/`).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_backend.py
import numpy as np
def test_array_module_defaults_to_numpy():
    from laplace_dust.backend import array_module
    assert array_module() is np
def test_array_module_passes_through():
    from laplace_dust.backend import array_module
    class Fake: pass
    assert array_module(Fake) is Fake
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd ~/Projects/laplace-dust && python3 -m pytest tests/test_backend.py -v`
Expected: FAIL (no module `laplace_dust`)

- [ ] **Step 3: Create the skeleton files listed above; `pip install -e ".[dev]"`**

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/test_backend.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit and create the remote**

```bash
git init -b main && git add -A && git commit -m "chore: repository skeleton for the Laplace dust companion package"
gh repo create suchethac/laplace-dust --private --source . --remote origin --push \
  --description "Companion code for 'A Laplace-Transform Formulation of Galaxy Dust Attenuation' (Cooray): minimal implementation, tutorial notebook, paper figures"
```
Then work on branch `build/initial` (`git switch -c build/initial`) so `main` is never pushed to directly; open a draft PR at the end (Task 10).

---

### Task 2: Column-distribution families (`families.py`)

**Files:**
- Create: `laplace_dust/families.py`, `tests/test_families.py`

**Interfaces:**
- Produces (all take `k` array-like of normalized opacity, return the transmission `T` of the same shape; keyword `xp=None`):
  `screen(k, tau0)`, `covering(k, tau0, f_u)`, `gamma(k, tau_mean, theta)`, `gamma_unobscured(k, tau_mean, theta, f_u)`,
  `poisson_clumps(k, n_clumps, tau_clump)`, `slab(k, tau0)`, `sphere(k, tau0)`, `stable(k, a, p)`, `tempered_stable(k, a, b, p)`,
  `lognormal(k, mu, sigma, n_nodes=40)` (numpy only, Gauss-Hermite over `tau = exp(mu + sqrt(2) sigma x)`),
  `laplace_numeric(k, tau, weights)` (`T = sum_i w_i exp(-k tau_i) / sum_i w_i`, `k` and `tau` broadcast on separate axes: returns shape `k.shape`),
  `layers(*transmissions)` (product), `mixture(weights, *transmissions)` (weighted sum, weights must sum to 1 within 1e-8 else `ValueError`),
  `attenuation(T)` = `-2.5 log10 T`.
- Formulas verbatim from `PAPER/tables/families.tex`; `gamma` as `exp(-(tau_mean/theta) * log1p(theta*k))`; `slab` and `sphere` guarded at `x -> 0` with `xp.where` against the series limit 1.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_families.py
import numpy as np, pytest
from scipy import integrate, stats
from laplace_dust import families as F
K = np.array([0.1, 0.5, 1.0, 3.0, 6.0])

def numeric_transform(pdf, k, upper=200.0):           # Laplace transform of a density by quadrature
    return np.array([integrate.quad(lambda t: pdf(t) * np.exp(-kk * t), 0, upper, limit=500)[0] for kk in k])

def test_gamma_matches_quadrature():
    tau, th = 0.85, 0.10
    pdf = stats.gamma(a=tau / th, scale=th).pdf
    assert np.allclose(F.gamma(K, tau, th), numeric_transform(pdf, K), atol=1e-6)

def test_gamma_theta_to_zero_is_screen():
    assert np.allclose(F.gamma(K, 0.85, 1e-12), F.screen(K, 0.85), rtol=1e-6)
    assert np.all(np.isfinite(F.gamma(K, 0.85, 1e-300)))

def test_lognormal_matches_quadrature():
    mu, sig = 0.0, 0.7
    pdf = stats.lognorm(s=sig, scale=np.exp(mu)).pdf
    assert np.allclose(F.lognormal(K, mu, sig), numeric_transform(pdf, K), atol=1e-5)

def test_slab_and_sphere_match_quadrature_and_limit():
    tau0 = 1.3
    slab_pdf = lambda t: (1 / tau0) * (t <= tau0)
    sphere_pdf = lambda t: 3 / (4 * tau0) * (1 - (t / (2 * tau0)) ** 2) * (t <= 2 * tau0)
    assert np.allclose(F.slab(K, tau0), numeric_transform(slab_pdf, K), atol=1e-6)
    assert np.allclose(F.sphere(K, tau0), numeric_transform(sphere_pdf, K), atol=1e-6)
    assert np.isclose(F.slab(np.array([0.0]), tau0)[0], 1.0) and np.isclose(F.sphere(np.array([0.0]), tau0)[0], 1.0)

def test_poisson_covering_stable_forms():
    assert np.allclose(F.poisson_clumps(K, 2.0, 0.7), np.exp(-2.0 * (1 - np.exp(-0.7 * K))))
    assert np.allclose(F.covering(K, 1.0, 0.2), 0.2 + 0.8 * np.exp(-K))
    assert np.allclose(F.tempered_stable(K, 1.0, 0.0, 0.5), F.stable(K, 1.0, 0.5))

def test_worked_example_of_section_2():                # half the light at tau_V = 0.1, half at 3
    T = F.laplace_numeric(np.array([1.0, 3.0]), np.array([0.1, 3.0]), np.array([0.5, 0.5]))
    A = F.attenuation(T)
    assert np.isclose(T[0], 0.48, atol=0.005) and np.isclose(A[0], 0.80, atol=0.01)
    assert np.isclose(A[1], 1.08, atol=0.01) and np.isclose(A[1] / A[0], 1.34, atol=0.01)

def test_layers_and_mixture():
    T1, T2 = F.screen(K, 0.5), F.gamma(K, 1.0, 0.3)
    assert np.allclose(F.layers(T1, T2), T1 * T2)
    assert np.allclose(F.mixture([0.3, 0.7], T1, T2), 0.3 * T1 + 0.7 * T2)
    with pytest.raises(ValueError): F.mixture([0.3, 0.3], T1, T2)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_families.py -v` — Expected: FAIL (ImportError)

- [ ] **Step 3: Implement `laplace_dust/families.py` with the signatures above (line comments; module docstring quoting Table tab:families)**

- [ ] **Step 4: Run tests to verify they pass** — Expected: 7 passed

- [ ] **Step 5: Commit** — `git add laplace_dust/families.py tests/test_families.py && git commit -m "feat: closed-form transmissions of the column-distribution families"`

---

### Task 3: Grain tables and the effective opacity (`grains.py`, shipped WD01 tables)

**Files:**
- Create: `laplace_dust/grains.py`, `laplace_dust/data/grains/wd01_mw.csv`, `laplace_dust/data/grains/wd01_smc_bar.csv`, `laplace_dust/data/grains/build_wd01_tables.py`, `laplace_dust/data/PROVENANCE.md` (grain section; other sections added by later tasks), `tests/test_grains.py`

**Interfaces:**
- Consumes: `ANALYSIS/wd01_model.py` (`components("MW31")`, `components("SMCbar")`, grid `lam_um = geomspace(0.1, 3.0, 300)`), run once by the build script from inside `ANALYSIS` (it needs `mie_cache.npz` in the cwd and `miepython`); the repository never imports it afterwards.
- CSV columns: `wavelength_um`, then for each component `c` in `small_carbonaceous` (was `pah_vsg`), `graphite` (was `carbon`), `silicate`: `c_ext`, `c_sca`, `c_gsca` (cm^2 per H atom; `gsca` = g times sca). SMC bar has an all-zero `small_carbonaceous` component.
- Produces:
  `Component(ext, sca, gsca)` frozen; `GrainModel(name, wavelength_um, components: dict[str, Component])` frozen;
  `load_wd01(name="MW") -> GrainModel` (`"MW"` or `"SMC_bar"`, via `importlib.resources`);
  `Mixture(ext, albedo, g)` frozen; `mix(model, scale=None) -> Mixture` (linear sum of components, `scale` maps component name to a multiplier; albedo = sca/ext after the sum);
  `effective_opacity(model, wavelength_A, eta=1.0, f_C=1.0, xp=None) -> array` = `kappa (1-omega)^eta` interpolated log-log onto `wavelength_A` and divided by its value at 5500 A (eq:eta; `f_C` becomes `scale={"small_carbonaceous": f_C}`); raises `ValueError` outside 1000-30000 A;
  `extinction_curve(model, wavelength_A, f_C=1.0)` = `effective_opacity(..., eta=0.0)`;
  `V_BAND_A = 5500.0`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_grains.py
import numpy as np, pytest
from laplace_dust import grains as G
MW = G.load_wd01("MW")

def test_components_and_grid():
    assert set(MW.components) == {"small_carbonaceous", "graphite", "silicate"}
    assert MW.wavelength_um.shape == (300,) and np.isclose(MW.wavelength_um[0], 0.1)

def test_landmarks_at_fC_1():                           # numbers quoted in Section sec:grains
    lam = np.array([1500.0, 2175.0, 5500.0])
    k_ext = G.extinction_curve(MW, lam)
    assert np.isclose(k_ext[0], 2.8, atol=0.15) and np.isclose(k_ext[1], 3.1, atol=0.15) and k_ext[2] == 1.0
    k_abs = G.effective_opacity(MW, lam, eta=1.0)
    assert np.isclose(k_abs[0], 5.5, atol=0.3)
    assert np.isclose(G.mix(MW).albedo[np.argmin(abs(MW.wavelength_um - 0.55))], 0.69, atol=0.02)

def test_fC_scales_only_small_grains():
    lam = np.array([2175.0, 5500.0])
    assert G.extinction_curve(MW, lam, f_C=0.0)[0] < G.extinction_curve(MW, lam, f_C=1.5)[0]
    assert np.allclose(G.mix(MW, {"small_carbonaceous": 0.0}).ext, MW.components["graphite"].ext + MW.components["silicate"].ext)

def test_smc_bar_has_no_bump():
    smc = G.load_wd01("SMC_bar")
    k = G.extinction_curve(smc, np.array([2000.0, 2175.0, 2400.0]))
    assert k[1] < max(k[0], k[2]) * 1.02                 # no local maximum at 2175 A

def test_wavelength_range_is_checked():
    with pytest.raises(ValueError, match="1000"):
        G.effective_opacity(MW, np.array([900.0]))

@pytest.mark.skipif(not pytest.importorskip("dust_extinction", reason="optional"), reason="optional")
def test_against_draine_table():                        # rms 0.051 quoted in the paper; allow 0.06
    import dust_extinction, os
    p = os.path.join(os.path.dirname(dust_extinction.__file__), "data", "kext_albedo_WD_MW_3.1_60_D03.dat")
    rows = [list(map(float, l.split()[:5])) for l in open(p) if len(l.split()) >= 5 and l.split()[0][0].isdigit()]
    d = np.array(sorted(rows)); lam_A = d[:, 0] * 1e4
    sel = (lam_A >= 1250) & (lam_A <= 10000)
    ours = G.extinction_curve(MW, lam_A[sel]); ref = d[sel, 3] / np.interp(5500.0, lam_A, d[:, 3])
    assert np.sqrt(np.mean((ours - ref) ** 2)) < 0.06
```

- [ ] **Step 2: Run tests to verify they fail** — Expected: FAIL (ImportError)

- [ ] **Step 3: Write `build_wd01_tables.py`** (argument: path to `ANALYSIS`; `os.chdir` there, `sys.path.insert`, import `wd01_model`, write the two CSVs with a header comment naming the sources: Weingartner & Draine 2001 size distributions, Draine 2003 optical constants via optool, Li & Draine 2001 PAH cross sections, Mie theory with miepython). Run it: `python3 laplace_dust/data/grains/build_wd01_tables.py "$ANALYSIS"`.

- [ ] **Step 4: Implement `laplace_dust/grains.py`** (line comments; log-log interpolation with `xp.interp` on `log(wavelength)`; the V normalization interpolated the same way).

- [ ] **Step 5: Run tests** — Expected: 6 passed (the Draine comparison runs because `dust_extinction` is installed here)

- [ ] **Step 6: Write the grain section of `PROVENANCE.md`** and commit: `git commit -m "feat: WD01 grain tables and the effective opacity with scattering index eta"`

---

### Task 4: Wavelength grid and SSP table (`grid.py`, `ssp.py`, shipped reduced table)

**Files:**
- Create: `laplace_dust/grid.py`, `laplace_dust/ssp.py`, `laplace_dust/data/ssp/build_reduced_table.py`, `laplace_dust/data/ssp/mist_c3k_solar_reduced.npz`, `tests/test_ssp.py`; append the SSP section to `PROVENANCE.md`.

**Interfaces:**
- Produces in `grid.py`: `WavelengthGrid(wavelength_A, index: dict[str, int])` frozen, with `n_curve = 140`; `paper_grid() -> WavelengthGrid` with `index` keys `"V", "B", "Hbeta", "Halpha", "1500", "2175"` at positions 140..145; property `curve` = first 140 wavelengths.
- Produces in `ssp.py`: `SSPTable(wavelength_A, age_yr, L_lambda, Q_ion, metallicity)` frozen (`L_lambda` shape `(n_age, n_lam)` in Lsun/A per Msun formed; `Q_ion` photons/s per Msun formed);
  `load_ssp() -> SSPTable` (shipped file, 107 ages x 146 wavelengths, Z = 0.0142);
  `load_ssp_grid(path, metallicity=0.0142, wavelength_A=None) -> SSPTable` (h5py; converts `L_nu` to `L_lambda` with `c = 2.998e18 A/s`; linear interpolation onto the grid; `Q_ion` from the native grid below 912 A with `LSUN = 3.828e33`, `h = 6.626e-27`, `c = 3e10`; identical to `ANALYSIS/sfh_model.py::ssp_table`);
  `age_bin_widths(age_yr)` (edges at geometric midpoints, first edge 0, last edge `1.1 * age[-1]`, as `sfh_model.EDGES`);
  `sfh_constant(age_yr, duration_yr)` (1 for `age < duration`), `sfh_delayed(age_yr, age_gal_yr, tau_yr)` (`t_l exp(-t_l/tau)` for `t_l = age_gal - age > 0`);
  `sfh_weights(age_yr, psi) = psi * age_bin_widths(age_yr)`;
  `halpha_luminosity(ssp) = 1.37e-12 * Q_ion / LSUN` (Lsun per Msun formed, case B).
- Build script reads `~/Projects/tengri/data/fsps_mist_c3k_a_chabrier.h5` (path argument) and writes the npz with keys `wavelength_A, age_yr, L_lambda, Q_ion, metallicity, source`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_ssp.py
import numpy as np
from laplace_dust.grid import paper_grid
from laplace_dust import ssp as S

def test_paper_grid():
    g = paper_grid()
    assert g.wavelength_A.shape == (146,) and g.n_curve == 140
    assert g.wavelength_A[g.index["V"]] == 5500.0 and g.wavelength_A[g.index["1500"]] == 1500.0
    assert np.isclose(g.curve[0], 1250.0) and np.isclose(g.curve[-1], 10000.0)

def test_shipped_table_shape_and_physics():
    t = S.load_ssp()
    assert t.L_lambda.shape == (107, 146) and np.allclose(t.wavelength_A, paper_grid().wavelength_A)
    assert np.all(t.L_lambda > 0) and np.all(np.diff(t.age_yr) > 0)
    assert t.Q_ion[0] > 1e46 and t.Q_ion[-1] < t.Q_ion[0] * 1e-3      # ionizing output dies with age

def test_sfh_helpers():
    t = S.load_ssp()
    w = S.sfh_weights(t.age_yr, S.sfh_constant(t.age_yr, 1e9))
    assert np.isclose(w.sum(), 1e9, rtol=0.1)                       # constant SFR of 1 for 1 Gyr forms ~1e9 Msun
    assert S.sfh_delayed(t.age_yr, 1e9, 5e8)[t.age_yr > 1e9].max() == 0.0
```

- [ ] **Step 2: Run tests to verify they fail** — Expected: FAIL

- [ ] **Step 3: Implement `grid.py`, `ssp.py`, and `build_reduced_table.py`; run the build** (`python3 laplace_dust/data/ssp/build_reduced_table.py ~/Projects/tengri/data/fsps_mist_c3k_a_chabrier.h5`); check the file is under 400 KB (`np.savez_compressed`).

- [ ] **Step 4: Run tests** — Expected: 3 passed

- [ ] **Step 5: Append the SSP section to `PROVENANCE.md`** (FSPS MIST+C3K Chabrier grid hosted at `https://halos.as.arizona.edu/suchethacooray/ssp-spectra/`; cite FSPS Conroy et al. 2009, 2010; MIST Choi et al. 2016; C3K Conroy et al. 2019) and commit: `git commit -m "feat: paper wavelength grid and reduced solar-metallicity SSP table"`

---

### Task 5: The fiducial model and its gradients (`model.py`, `gradients.py`)

**Files:**
- Create: `laplace_dust/model.py`, `laplace_dust/gradients.py`, `tests/test_model.py`, `tests/test_gradients.py`, `tests/test_jax.py`; copy `ANALYSIS/figures/figdata/fig03_params.json` to `laplace_dust/data/figdata/04_params.json` (needed by the regression test; the rest of the figdata is copied in Task 6).
- Modify: `laplace_dust/__init__.py` to export `DustParams, FIDUCIAL, PRIOR_SUPPORT, effective_opacity, load_wd01, load_ssp, paper_grid, galaxy_attenuation, transmission_by_age`.

**Interfaces:**
- Consumes: Task 2 `gamma`, `gamma_unobscured`; Task 3 `effective_opacity`; Task 4 `SSPTable`, `sfh_weights`, `paper_grid`.
- Produces:
  `DustParams` frozen dataclass with fields and defaults `f_C=0.34, eta=1.0, tau_d=0.85, theta_d=0.10, f_u=0.13, tau_bc=2.05, theta_bc=0.31, t_bc=1.0e7` and method `replace(**changes)`;
  `FIDUCIAL = DustParams()`; `PRIOR_SUPPORT: dict[str, tuple[float, float]]` (values in Global Constraints);
  `validate(params) -> list[str]` (one message per field outside its support; empty list when fine);
  `transmission_diffuse(k, params, xp=None)` (eq:Td), `transmission_birthcloud(k, params, xp=None)` (eq:Tbc),
  `transmission_by_age(k, age_yr, params, xp=None) -> (n_age, n_lam)` (`T_d T_bc` where `age < t_bc`, else `T_d`),
  `transmission_lines(k, params, xp=None) = T_d T_bc`,
  `galaxy_attenuation(k, age_yr, L_lambda, weights, params, xp=None) -> A_lambda (n_lam)` (eq:Agal; `ValueError` if `weights.sum() <= 0` or shapes disagree),
  `GalaxySummary(A, A_V, S, curve, ebv_ratio, young_fraction)` frozen and `summarize(k, grid, ssp, weights, params) -> GalaxySummary` (`S = A_1500 / A_V`; `curve = A[:140] / A_V`; `ebv_ratio` = nebular over stellar E(B-V) exactly as `ANALYSIS/sfh_model.py::galaxy` lines 76-79; `young_fraction` = fraction of intrinsic light from ages `< t_bc` per wavelength).
- `gradients.py`: `dlnT_dtau(k, tau_mean, theta) = -log1p(theta k)/theta`; `dlnT_dtheta(k, tau_mean, theta) = tau/theta^2 log1p(theta k) - tau/theta * k/(1+theta k)` (Section sec:compute).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_model.py
import json, numpy as np, pytest
from importlib.resources import files
from laplace_dust import model as M, grains as G, ssp as S
from laplace_dust.grid import paper_grid
GRID, MW, SSP = paper_grid(), G.load_wd01("MW"), S.load_ssp()
K = G.effective_opacity(MW, GRID.wavelength_A, eta=M.FIDUCIAL.eta, f_C=M.FIDUCIAL.f_C)

def test_fiducial_and_support():
    assert M.FIDUCIAL == M.DustParams(0.34, 1.0, 0.85, 0.10, 0.13, 2.05, 0.31, 1e7)
    assert M.validate(M.FIDUCIAL) == []
    bad = M.FIDUCIAL.replace(f_u=1.2, tau_d=-1)
    assert len(M.validate(bad)) == 2 and M.FIDUCIAL.f_u == 0.13      # replace never mutates

def test_step_in_age():
    T = M.transmission_by_age(K, SSP.age_yr, M.FIDUCIAL)
    young, old = SSP.age_yr < 1e7, SSP.age_yr >= 1e7
    assert np.allclose(T[young], (M.transmission_diffuse(K, M.FIDUCIAL) * M.transmission_birthcloud(K, M.FIDUCIAL))[None])
    assert np.allclose(T[old], M.transmission_diffuse(K, M.FIDUCIAL)[None])

def test_fiducial_curve_matches_paper_figure():            # fig:params, fiducial line of the f_C panel, 1 Gyr constant SFH
    d = json.loads((files("laplace_dust") / "data/figdata/04_params.json").read_text())
    panel = d["panels"][0]; ref = np.array(panel["curves"][panel["i_fiducial"]])
    w = S.sfh_weights(SSP.age_yr, S.sfh_constant(SSP.age_yr, 1e9))
    s = M.summarize(K, GRID, SSP, w, M.FIDUCIAL)
    smooth = np.convolve(np.pad(s.curve, 3, mode="edge"), np.ones(7) / 7, mode="valid")   # the figure smooths over 7 bins
    assert np.max(np.abs(smooth - ref)) < 1e-3
    assert panel["S_range"][0] <= s.S <= panel["S_range"][1]

def test_errors():
    with pytest.raises(ValueError): M.galaxy_attenuation(K, SSP.age_yr, SSP.L_lambda, np.zeros(SSP.age_yr.size), M.FIDUCIAL)
    with pytest.raises(ValueError): M.galaxy_attenuation(K[:10], SSP.age_yr, SSP.L_lambda, np.ones(SSP.age_yr.size), M.FIDUCIAL)
```

```python
# tests/test_gradients.py
import numpy as np
from laplace_dust import families as F, gradients as D
def test_gradients_match_finite_differences():
    k, tau, th, h = np.array([0.3, 1.0, 4.0]), 0.85, 0.1, 1e-6
    fd_tau = (np.log(F.gamma(k, tau + h, th)) - np.log(F.gamma(k, tau - h, th))) / (2 * h)
    fd_th = (np.log(F.gamma(k, tau, th + h)) - np.log(F.gamma(k, tau, th - h))) / (2 * h)
    assert np.allclose(D.dlnT_dtau(k, tau, th), fd_tau, atol=1e-6)
    assert np.allclose(D.dlnT_dtheta(k, tau, th), fd_th, atol=1e-5)
```

```python
# tests/test_jax.py
import numpy as np, pytest
jax = pytest.importorskip("jax")
import jax.numpy as jnp
from laplace_dust import model as M, grains as G, ssp as S, families as F
from laplace_dust.grid import paper_grid
def test_fiducial_path_under_jit_and_grad():
    jax.config.update("jax_enable_x64", True)
    grid, ssp = paper_grid(), S.load_ssp()
    w = jnp.asarray(S.sfh_weights(ssp.age_yr, S.sfh_constant(ssp.age_yr, 1e9)))
    def A_V(tau_d):
        p = M.FIDUCIAL.replace(tau_d=tau_d)
        k = G.effective_opacity(G.load_wd01("MW"), grid.wavelength_A, eta=p.eta, f_C=p.f_C, xp=jnp)
        A = M.galaxy_attenuation(k, jnp.asarray(ssp.age_yr), jnp.asarray(ssp.L_lambda), w, p, xp=jnp)
        return A[grid.index["V"]]
    g = jax.jit(jax.grad(A_V))(0.85)
    assert np.isfinite(float(g)) and float(g) > 0
    assert np.isclose(float(jax.jit(A_V)(0.85)), float(M.summarize(G.effective_opacity(G.load_wd01("MW"), grid.wavelength_A, 1.0, 0.34), grid, ssp, np.asarray(w), M.FIDUCIAL).A_V), atol=1e-8)
```

- [ ] **Step 2: Run tests to verify they fail** — Expected: FAIL

- [ ] **Step 3: Implement `model.py` and `gradients.py`**; `effective_opacity` with `xp=jnp` must avoid `np.interp` on traced arrays: interpolate the table in numpy (wavelengths are static) and only the `eta`/`f_C` arithmetic in `xp` (restructure Task 3 so that `mix` + power + normalization happen in `xp` on the interpolated `ext` and `albedo` arrays).

- [ ] **Step 4: Run all tests** — `python3 -m pytest -q` Expected: all passed

- [ ] **Step 5: Commit** — `git commit -m "feat: fiducial model, galaxy attenuation curve, analytic gradients, JAX path"`

---

### Task 6: Shipped figure data with provenance

**Files:**
- Create: `laplace_dust/data/figdata/NN_<label>.json` for the 14 manuscript figures, copied from `ANALYSIS/figures/figdata/` by `laplace_dust/data/figdata/copy_from_analysis.py` (argument: `ANALYSIS`), which renames keys `pooled_rms -> rms_all_views`, `pooled -> all_views`, `pilot -> first_three` and refuses to write if any banned word remains in a key; append the figdata section to `PROVENANCE.md` (per figure: source JSON, the analysis scripts that produced it, the external data behind it with citations: Narayanan et al. 2018 Fig. 9, Salim et al. 2018 Fig. 5, Trayford et al. 2020 Fig. 5 values "read from their figure"; Kriek & Conroy 2013; TNG50-SKIRT images Baes et al. 2024; UniverseMachine Behroozi et al. 2019; IllustrisTNG).
- Mapping (number, label, source file): 01 schematic `fig01_galaxy`; 02 laplace `fig02_laplace`; 03 grains `fig06_grains`; 04 params `fig03_params` (already copied in Task 5); 05 views `atlas_views_599865`; 06 tng50_skirt `fig17_atlas_final`; 07 n18pop `fig12_n18pop`; 08 fits `fig08_fits_extended`; 09 kc `fig10_kc`; 10 sfh `fig09_sfh`; 11 local `fig14_local`; 12 ptau `fig04_ptau`; 13 column_distribution `fig_atlas_ptau_final`; 14 scatter `figA1_scatter`.
- Test: `tests/test_figdata.py` asserts the 14 files exist, parse, and contain no banned key (regex `atlas|pooled|sightline|pilot|ceiling|ledger` on keys, case-insensitive).

- [ ] **Step 1: Write the failing test**; **Step 2: run (FAIL)**; **Step 3: write and run the copy script**; **Step 4: run (PASS)**; **Step 5: commit** `git commit -m "feat: ship the data behind the 14 manuscript figures with provenance"`

---

### Task 7: Figure plotting scripts (14) and the figure runner

**Files:**
- Create: `figures/common.py` (port of `ANALYSIS/figures/common.py`: `COL` palette, `load_data(name)` reading `laplace_dust/data/figdata` via `importlib.resources`, `save_fig(fig, name)` writing `figures/output/<name>.pdf`, `style()`, `panel_label`, `grid`, `density_contours`), `figures/style.py` (port of `figstyle.py`), `figures/plot_fig01_schematic.py` ... `figures/plot_fig14_scatter.py` (ports of the scripts in the Task 6 mapping; Fig 5 from `uvfit_fiducial.py::final_figure` lines 253-340 drawing only the attenuation panels unless `laplace_dust/data/figdata/05_views_thumbnails.npz` exists; Fig 8 merges `plot_fig08_fits_extended.py` and the `draw_panel` it imports from `plot_fig08_fits.py`), `figures/make_all.sh`, `figures/README.md` (table: number, label, title, plot script, prep script or "shipped data", external inputs), `tests/test_figures.py`.
- Each plot script: header docstring with the paper label and caption summary; one statement per line with a comment; no physics; `if __name__ == "__main__": main()` and a `main(show=False)` so the notebook builder (Task 9) can call it.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_figures.py
import importlib.util, pathlib, pytest, os
pytest.importorskip("matplotlib"); pytest.importorskip("scienceplots")
ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = sorted((ROOT / "figures").glob("plot_fig*.py"))
def test_fourteen_scripts(): assert len(SCRIPTS) == 14
@pytest.mark.parametrize("script", SCRIPTS, ids=[s.stem for s in SCRIPTS])
def test_plot_script_runs_from_elsewhere(script, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                                          # Review Focus 5: no dependence on cwd
    spec = importlib.util.spec_from_file_location(script.stem, script); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.main()
    assert (ROOT / "figures" / "output" / f"{script.stem[5:]}.pdf").exists()
```

- [ ] **Step 2: Run (FAIL)**; **Step 3: port the 14 scripts, `common.py`, `style.py`, `make_all.sh`, `README.md`** (figure names in `save_fig` are the stem without `plot_`, e.g. `fig04_params`); **Step 4: run tests (15 passed)**; **Step 5: open three of the PDFs and compare by eye with `PAPER/figures/*.pdf`** (fig 4, fig 8, fig 11); **Step 6: commit** `git commit -m "feat: plotting scripts for the 14 manuscript figures"`

---

### Task 8: Recompute the figures that need only this package (preps 1, 2, 3, 4, 12, 14)

**Files:**
- Create: `figures/toy_galaxy.py` (port of `ANALYSIS/figures/toy_galaxy.py` on `laplace_dust.ssp` and `laplace_dust.grains`, seed kept), `figures/montecarlo_slab.py` (port of `ANALYSIS/mc_scatter.py` + `mc_analyze.py`, seed 42), `figures/prep_fig01_schematic.py`, `figures/prep_fig02_laplace.py`, `figures/prep_fig03_grains.py` (port of `prep_fig06_grains.py`; it also needs the `draine_refit.json` curves: copy the needed arrays into `03_grains.json` in Task 6 if the prep cannot recompute them without `tengri`, and say so in the README), `figures/prep_fig04_params.py` (port of `prep_fig03_params.py`; panel title "small carbonaceous grains $f_{\rm C}$"), `figures/prep_fig12_ptau.py`, `figures/prep_fig14_scatter.py`, `tests/test_recompute.py`.
- Each prep writes `figures/output/data/NN_<label>.json` (never overwrites the shipped file) with the same schema as the shipped JSON.

- [ ] **Step 1: Write the failing tests** (parametrized over the six preps: run `main()`, load the recomputed and the shipped JSON, compare the numeric arrays listed per figure with tolerances: 04 `panels[*].curves` 1e-3; 12 `families[*].curve` 1e-9; 03 `extinction.*`, `albedo_MW`, `effective.*` 1e-6; 01 `tau_d`, `young`, `old` 1e-6; 02 `galaxy_curve`, `A_lam` 1e-6 and `numbers.ratio_galaxy` 1e-3; 14 `runs[*].mc_curve` 1e-6 if the RNG stream reproduces, else `best_eta` within 0.05 and `mc_curve` within 0.01, with the looser branch recorded in the README).

- [ ] **Step 2: Run (FAIL)**; **Step 3: port the modules and preps**; **Step 4: run tests, record which tolerance branch Fig 14 took**; **Step 5: commit** `git commit -m "feat: recompute figures 1-4, 12 and 14 from the package"`

---

### Task 9: Tutorial notebook and the figures notebook

**Files:**
- Create: `notebooks/01_laplace_dust_tutorial.ipynb` (built by `notebooks/build_tutorial.py` from a list of `(cell_type, source)` so the content is reviewable as code; sections 1-10 of the spec Section 7; every code cell commented line by line; uses only `laplace_dust`, numpy, matplotlib), `notebooks/build_figures_notebook.py` (port of `ANALYSIS/figures/build_notebook.py`: one markdown cell with the figure's label and caption summary + one code cell calling the plot script's `main(show=True)` per figure) producing `notebooks/02_paper_figures.ipynb`, `tests/test_notebooks.py` (executes both with `nbconvert --execute --to notebook` into `tmp_path`, 300 s timeout).
- The worked numbers in the tutorial are asserted in the notebook itself (`assert abs(A_V - 0.80) < 0.01`) so execution fails if they drift.
- The ten-line drop-in cell (section 9):

```python
from laplace_dust import load_wd01, effective_opacity, FIDUCIAL, transmission_by_age
k = effective_opacity(load_wd01("MW"), wavelength_A, eta=FIDUCIAL.eta, f_C=FIDUCIAL.f_C)   # opacity normalized at V
T = transmission_by_age(k, ssp_age_yr, FIDUCIAL)                                            # (n_age, n_lam) transmission
L_observed = (sfh_weights[:, None] * L_ssp * T).sum(0)                                      # attenuated SED, linear in the SFH
```

- [ ] **Step 1: Write the failing test**; **Step 2: run (FAIL)**; **Step 3: write the builders, build both notebooks, execute them**; **Step 4: run tests (PASS)**; **Step 5: commit** `git commit -m "docs: tutorial notebook and the paper-figures notebook"`

---

### Task 10: README, citation, CI, final review, draft PR

**Files:**
- Create: `CITATION.cff` (title of the paper, author Suchetha Cooray, ORCID 0000-0002-9217-1696, affiliation Astronomical Institute, Tohoku University; `doi` placeholder "10.5281/zenodo.TBD"; `preferred-citation` the ApJ article, status "in review"), `.github/workflows/tests.yml` (jobs: `tests` on Python 3.10 and 3.12 with `pip install -e ".[dev,figures]"` then `pytest -q --ignore=tests/test_notebooks.py`; `notebooks` on 3.12 with `.[dev,figures,jax]` running `tests/test_notebooks.py` and `tests/test_jax.py`).
- Modify: `README.md`: the idea in five lines (from the spec Section 4 in plain words); install (`pip install git+https://github.com/suchethac/laplace-dust`); the ten-line usage; the parameter table (symbol, support, fiducial, meaning); the figure table (from `figures/README.md`); "The production implementation for SED inference is in `tengri` (Cooray, in preparation)"; how to cite; licence; the sentence that the TNG50-SKIRT images, the Narayanan et al. (2018) and population pipelines are not rerun here and where their outputs come from.

- [ ] **Step 1: Write README, CITATION.cff, workflow**; **Step 2: `python3 -m pytest -q` all green and `sh figures/make_all.sh` finishes**; **Step 3: scan the repository for banned words and secrets**: `grep -rniE "atlas|pooled|sightline model|pilot|uv ceiling|ledger|corner solution|paper i\b|bump.carrier|gmail|\.claude/jobs|tng_api" --include=*.py --include=*.md --include=*.json --include=*.cff --include=*.toml --include=*.sh . | grep -v "TNG50-SKIRT"` must print nothing (the word "Atlas" is allowed only inside a bibliographic citation string of Baes et al. 2024, "TNG50-SKIRT Atlas", in `PROVENANCE.md` and `CITATION.cff`; list those lines explicitly); **Step 4: commit** `git commit -m "docs: README, citation file and CI"`; **Step 5: push and open a draft PR** `git push -u origin build/initial && gh pr create --draft --title "Initial companion package, notebook and paper figures" --body-file <summary>`; **Step 6: one fresh reviewer agent on the whole branch** (superpowers:requesting-code-review), fix CRITICAL/HIGH, re-run tests, push.

---

## Self-review notes

- Spec coverage: Sections 4 (equations) -> Tasks 2-5; 5 (layout) -> Tasks 1, 6-10; 6 (figures) -> Tasks 7-8; 7 (notebook) -> Task 9; 8 (tests) -> each task; 9 (owner decisions, all approved 2026-11-07) -> Tasks 1 (name, licence), 3, 4, 6 (data); 11 (settled items) -> Tasks 3, 4, 5, 8.
- Type consistency: `effective_opacity(model, wavelength_A, eta, f_C, xp)` is used identically in Tasks 3, 5, 9; `transmission_by_age(k, age_yr, params, xp)` in 5 and 9; `load_data(name)` in 7-9 takes the `NN_label` stem.
- Review Focus: 1 -> Task 3 `test_wavelength_range_is_checked`; 2 -> Task 2 `test_gamma_theta_to_zero_is_screen`; 3 -> Task 5 `test_errors`; 4 -> Task 5 `test_fiducial_and_support`; 5 -> Task 7 `test_plot_script_runs_from_elsewhere`.
