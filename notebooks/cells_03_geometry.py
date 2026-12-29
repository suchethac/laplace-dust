# %% [markdown]
r"""
# 3. From your grains and dust columns to a galaxy SED

This notebook is for two readers. If you model dust grains, you have an extinction curve and want to know what attenuation curve a galaxy with your grains
would have. If you simulate galaxies, you have the dust column in front of each star and want the SED. Start with section 3.1 for the grains and with section 3.3 for the
columns. Section 3.5 puts the two together.

The method needs two inputs:

- the opacity of the grains relative to the V band, $\hat\kappa_\lambda=\kappa_\lambda/\kappa_V$;
- the distribution $P(\tau_V)$ of the V-band optical depths in front of the stars.

The fraction of starlight that escapes is the mean of $e^{-\hat\kappa_\lambda\tau_V}$ over that distribution,

$$T_\lambda=\int P(\tau_V)\,e^{-\hat\kappa_\lambda\tau_V}\,d\tau_V .$$

This is the Laplace transform of $P$, evaluated at $\hat\kappa_\lambda$. The attenuation is $A_\lambda=-2.5\log_{10}T_\lambda$.

```
pip install "laplace-dust[notebooks]"
```

The galaxy of section 3.3 is made by a script in the `figures/` folder of the [repository](https://github.com/suchethac/laplace-dust), so run this notebook from a copy of the repository.
"""
# %%
import sys

import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401  (registers the "science" style used for the paper's figures)
from matplotlib.colors import LogNorm
from matplotlib.ticker import NullFormatter

import laplace_dust as ld
from laplace_dust.plotting import plot_geometry, plot_table1

%config InlineBackend.figure_formats = ["png"]
plt.style.use(["science", "no-latex"])
plt.rcParams.update({"figure.dpi": 150, "font.size": 12, "legend.fontsize": 11, "lines.linewidth": 1.8, "axes.linewidth": 0.8, "legend.frameon": False})
DARK, MID, LIGHT, ORANGE = "#08306b", "#2171b5", "#9ecae1", "#e6550d"

ssp = ld.load_ssp()                                                     # spectra of simple stellar populations (SSPs), one per age
use = (ssp.smooth_inv_lam_um >= 1) & (ssp.smooth_inv_lam_um <= 8)       # 1250 A to 1 um
x = ssp.smooth_inv_lam_um[use]                                          # 1/wavelength [1/um]
wavelength = 1e4 / x                                                    # wavelength [A]
L_ssp = ssp.L_lambda_smooth[:, use]                                     # (age, wavelength) [Lsun/A per Msun formed]


def at(wavelength_A, y):
    '''The value of a curve at one wavelength [A].'''
    return np.interp(1e4 / wavelength_A, x, y)


def curve_axes(ax, ylabel, ylim=None):
    '''Axes for a curve against 1/wavelength, with the V band and the bump marked.'''
    ax.set(xlabel=r"$1/\lambda$ [$\mu$m$^{-1}$]", ylabel=ylabel, xlim=(1, 8), ylim=ylim)
    for position, name in ((1e4 / 5500, "V"), (1e4 / 2175, "2175 Å")):
        ax.axvline(position, ymax=0.7, color="0.8", lw=0.9, zorder=0)
        ax.text(position + 0.06, 0.02, name, transform=ax.get_xaxis_transform(), color="0.45", fontsize=10)
# %% [markdown]
r"""
## 3.1 Bring your own extinction curve

`grain_table` takes a wavelength grid in Å, the extinction, and the albedo $\omega_\lambda$ (the fraction of the extinction that is scattering). The units of the extinction do not matter,
because only its shape is used: a cross section, an opacity or $A_\lambda/A_V$ all work. The table must include 5500 Å, where the curve is normalized.

Here we make three tables from the grain models of Weingartner & Draine (2001) that come with the package. For the second one we keep 30% of the
small carbonaceous grains of the Milky Way model, which are the grains that make the 2175 Å bump.
"""
# %%
# With your own file (wavelength in A, extinction, albedo):
#     my_grains = ld.grain_table(*np.loadtxt("my_grains.txt", unpack=True))

wd01_mw, wd01_smc = ld.load_wd01("MW"), ld.load_wd01("SMC_bar")
table_A = 1e4 * wd01_mw["wavelength_um"]                                # both files use the same wavelengths
extinction_mw, albedo_mw, _ = ld.mix(wd01_mw)
extinction_weak, albedo_weak, _ = ld.mix(wd01_mw, f_C=0.3)
extinction_smc, albedo_smc, _ = ld.mix(wd01_smc)

grains = {
    "Milky Way": ld.grain_table(table_A, extinction_mw, albedo_mw),
    "weaker bump": ld.grain_table(table_A, extinction_weak, albedo_weak),
    "SMC bar": ld.grain_table(table_A, extinction_smc, albedo_smc),
}
STYLE = {"Milky Way": {"color": DARK, "ls": "-"}, "weaker bump": {"color": "#4292c6", "ls": "--"}, "SMC bar": {"color": ORANGE, "ls": "-."}}
# %% [markdown]
r"""
`extinction_curve` gives $\hat\kappa_\lambda$ at any wavelengths inside the table.

`effective_opacity` includes scattering. Dust that scatters light does not destroy it, and part of that light still reaches us from a galaxy. The scattering index $\eta$ sets how much:

$$\hat\kappa^{\rm eff}_\lambda=\frac{\kappa_\lambda(1-\omega_\lambda)^{\eta}}{\kappa_V(1-\omega_V)^{\eta}} .$$

At $\eta=0$ all scattered light is lost, and the effective opacity is the extinction curve. At $\eta=1$ all scattered light escapes, and only absorption removes light. 
This notebook uses $\eta=0.5$ as its example. The default value of the package is `FIDUCIAL.eta`.
"""
# %%
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
for name, table in grains.items():
    left.plot(x, ld.extinction_curve(table, wavelength), label=name, **STYLE[name])
for eta, color, ls in ((0.0, "k", ":"), (0.5, DARK, "-"), (1.0, ORANGE, "--")):
    right.plot(x, ld.effective_opacity(grains["Milky Way"], wavelength, eta=eta), color=color, ls=ls, label=rf"Milky Way, $\eta={eta:g}$")
curve_axes(left, r"extinction $\hat\kappa_\lambda$", (0, 9)); left.legend(loc="upper left")
curve_axes(right, r"effective opacity $\hat\kappa^{\rm eff}_\lambda$", (0, 9)); right.legend(loc="upper left");
# %% [markdown]
r"""
If you have no albedo, leave it out. The grains then only absorb, so $\eta$ has no effect and all the extinction counts as light lost. For the Milky Way grains this gives a
flatter curve than $\eta=0.5$:
"""
# %%
no_albedo = ld.grain_table(table_A, extinction_mw)
for eta in (0.0, 0.5):
    print(f"eta = {eta}: opacity at 1500 A relative to V = {ld.effective_opacity(grains['Milky Way'], 1500.0, eta=eta):.2f} with the albedo, "
          f"{ld.effective_opacity(no_albedo, 1500.0, eta=eta):.2f} without")
# %% [markdown]
r"""
## 3.2 The same grains in different geometries

An **extinction curve** is what one star behind one column of dust shows. An **attenuation curve** is what a galaxy shows, where every star has its own column. The two have the same shape
only if all stars are behind the same column.

`plot_table1` draws the geometries in Table 1 of the paper. For each one, the left panel is the distribution of columns and the right panel is the attenuation curve. All have a mean column of 1 and Milky Way grains.
Orange stems mark columns that a finite share of the stars has. The dotted line is the extinction curve.
"""
# %%
plot_table1();
# %% [markdown]
r"""
`plot_geometry` draws one of them with parameters you choose. This is a gamma distribution with a larger width $\theta$, the variance of the columns divided by their mean:
"""
# %%
plot_geometry("gamma", tau_mean=1.5, theta=2.0);
# %% [markdown]
r"""
The same geometry with your grains takes the wavelengths and the extinction curve. Here they are the SMC bar grains:
"""
# %%
plot_geometry("gamma", tau_mean=1.5, theta=2.0, wavelength_A=wavelength, extinction=ld.extinction_curve(grains["SMC bar"], wavelength));
# %% [markdown]
r"""
### How much of the grain signature survives?

Now put the three grain models in three geometries with the same mean column, $\langle\tau_V\rangle=1.5$. Each geometry is one function of the opacity. We use the extinction curves ($\eta=0$), so that the
geometry is the only difference between the panels.

The table lists two numbers for each curve: the UV slope $A_{1500}/A_V$, and the bump strength. The bump strength is the part of $A_{2175}$ above the baseline
$0.33\,A_{1500}+0.67\,A_{3000}$, divided by $A_{2175}$.
"""
# %%
geometries = {
    "uniform screen": lambda k: ld.screen(k, 1.5),
    "mixed slab": lambda k: ld.slab(k, 3.0),                            # a star in a slab sees half of it on average
    r"gamma, $\theta=2$": lambda k: ld.gamma(k, 1.5, 2.0),
}


def bump(A):
    return 1 - (0.33 * at(1500, A) + 0.67 * at(3000, A)) / at(2175, A)


fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3), sharey=True, layout="constrained")
print(f"{'geometry':20s}{'grains':14s}{'A_V':>6s}{'A_1500/A_V':>12s}{'bump':>7s}")
for ax, (geometry, transmission) in zip(axes, geometries.items()):
    for name, table in grains.items():
        A = ld.attenuation(transmission(ld.extinction_curve(table, wavelength)))
        ax.plot(x, A / at(5500, A), label=name, **STYLE[name])
        print(f"{geometry.split(',')[0]:20s}{name:14s}{at(5500, A):6.2f}{at(1500, A) / at(5500, A):12.2f}{bump(A):7.2f}")
    curve_axes(ax, r"$A_\lambda/A_V$" if ax is axes[0] else "", (0, 7.5))
    ax.text(0.96, 0.95, geometry, transform=ax.transAxes, ha="right", va="top")
axes[0].legend(loc="upper left", bbox_to_anchor=(0, 0.9));
# %% [markdown]
r"""
$A_V$ does not depend on the grain model, because every opacity is 1 at V.

A uniform screen returns the extinction curve. In the other two geometries much of the signature is lost:

- **Slope.** $A_{1500}/A_V$ falls from 5.29 to 2.40 (slab) and 2.23 (gamma) for the SMC bar grains, and from 2.76 to 1.84 and 1.71 for the Milky Way grains. The SMC bar grains still give the steepest curve, but the
  difference between the two models shrinks from 2.53 to 0.56 and 0.52.
- **Bump.** The bump strength of the Milky Way grains falls from 0.29 to 0.16 and 0.15. That is close to the 0.15 of the weaker-bump grains behind a screen, so the bump strength alone does not identify the grains.
  The SMC bar grains have no bump. Their values of a few hundredths come from the curvature of the curve.

The reason is that the light at short wavelengths, where the opacity is high, escapes mostly along the thin columns. The effect grows with the mean column. When all columns are thin, the attenuation curve returns to the extinction curve.
"""
# %% [markdown]
r"""
## 3.3 The dust columns of a galaxy

In a galaxy the distribution of columns also changes with stellar age. Young stars are near the clouds where they formed, and old stars have moved away from them. So we need $P(\tau_V\,|\,t)$, one distribution for each age $t$.

A simulation gives it directly. For each star particle you need three numbers: its **age**, the **V-band optical depth** between the particle and the observer, and the **mass** it formed with. The optical depth is a sum along
the line of sight, so no radiative transfer is run. Scattering enters later, through $\eta$.

The example is the spiral galaxy of Figures 1 and 2 of the paper. It is synthetic: a script draws the stars and the dust from simple formulas, and it is not a simulation. Replace the three arrays with yours.
"""
# %%
sys.path.insert(0, "../figures")
import toy_galaxy

galaxy = toy_galaxy.build()

age_yr = 10 ** galaxy["lt_p"]                                           # age of each star particle [yr]
tau_V = galaxy["tau_p"]                                                 # V-band extinction optical depth in front of it
mass = 1e10 * galaxy["mass_p"] / galaxy["mass_p"].sum()                 # mass formed [Msun], scaled to a total of 1e10

print(f"{age_yr.size} star particles, mean column {np.average(tau_V, weights=mass):.2f} weighted by mass")
for name, some in (("younger than 10 Myr", age_yr < 1e7), ("older than 1 Gyr", age_yr > 1e9)):
    print(f"  {name:20s} mean {np.average(tau_V[some], weights=mass[some]):.2f}, median {np.median(tau_V[some]):.2f}")
# %%
fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 4.6), layout="constrained")
image = left.imshow(galaxy["tau_d"], origin="lower", extent=(-1, 1, -1, 1), cmap="Blues", norm=LogNorm(0.05, 10))
fig.colorbar(image, ax=left, label=r"$\tau_V$ through the whole disk", extend="both", shrink=0.9)
rng = np.random.default_rng(0)
for some, color, marker, size, label in ((age_yr > 1e9, "#6baed6", "o", 1.5, "older than 1 Gyr"), (age_yr < 1e7, ORANGE, "^", 5, "younger than 10 Myr")):
    show = rng.choice(np.flatnonzero(some), 5000, replace=False)
    right.scatter(galaxy["x_p"][show], galaxy["y_p"][show], s=size, marker=marker, color=color, lw=0, label=label)
right.legend(loc="upper left", markerscale=3, handletextpad=0.2)
for ax in (left, right):
    ax.set(xlim=(-1, 1), ylim=(-1, 1), xlabel="x", ylabel="y", aspect="equal")
# %% [markdown]
r"""
The left panel is the dust and the right panel shows 5000 particles of each age group. The young stars follow the spiral arms, and the old stars fill the disk.
The map is the column through the whole disk. A star is behind only the part of it that lies between the star and us, plus its birth cloud if it is young.

## 3.4 From particles to $P(\tau_V\,|\,t)$

`columns_by_age` sorts the particles into a table with one row for each age of the stellar spectra. Each row sums to 1. It also returns the mass formed at each of those ages, which is the star formation history.
"""
# %%
tau_edges, P, mass_formed = ld.columns_by_age(age_yr, tau_V, mass, ssp.age_yr)
print(f"P has {P.shape[0]} ages and {P.shape[1]} bins of tau_V; total mass {mass_formed.sum():.3g} Msun")

map_edges = np.concatenate([[0], np.geomspace(0.01, 100, 41)])          # wider bins for the picture: 10 per dex
_, P_map, _ = ld.columns_by_age(age_yr, tau_V, mass, ssp.age_yr, tau_edges=map_edges)
has_stars = mass_formed > 0

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
fig.get_layout_engine().set(wspace=0.06)
image = left.pcolormesh(ssp.age_yr[has_stars], np.sqrt(map_edges[1:-1] * map_edges[2:]), 10 * P_map[has_stars, 1:].T, cmap="Blues", vmin=0)
fig.colorbar(image, ax=left, label=r"$P(\tau_V\,|\,t)$ per dex of $\tau_V$")
left.set(xscale="log", yscale="log", xlabel="stellar age [yr]", ylabel=r"optical depth $\tau_V$ in front of a star", ylim=(0.01, 30))
for age, color, ls, label in ((3e6, ORANGE, "--", "3 Myr"), (3e7, "#4292c6", "-.", "30 Myr"), (3e9, DARK, "-", "3 Gyr")):
    row = P[np.abs(np.log(ssp.age_yr / age)).argmin()]
    right.semilogx(tau_edges[1:], np.cumsum(row), color=color, ls=ls, label=label)
    print(f"{label:7s} share of the stars behind tau_V < 0.1: {np.interp(0.1, tau_edges[1:], np.cumsum(row)):.2f}, behind tau_V < 1: {np.interp(1, tau_edges[1:], np.cumsum(row)):.2f}")
right.set(xlabel=r"optical depth $\tau_V$", ylabel=r"share of the stars behind less than $\tau_V$", xlim=(0.01, 30), ylim=(0, 1)); right.legend(title="stellar age", loc="upper left");
# %% [markdown]
r"""
The distribution changes with age. At 3 Myr most stars are inside birth clouds, and only 25% are behind less than $\tau_V=1$. By 30 Myr the clouds have dispersed and the share is 86%. At 3 Gyr the distribution is
broad: 34% of the stars are behind less than 0.1, but 22% are behind more than 1, because old stars lie both in front of the dust and behind it.

## 3.5 The SED and the attenuation curve

`histogram` is the Laplace transform of the table. It returns $T_\lambda(t)$, the fraction of the light that escapes for each age and wavelength.

One conversion comes first. The columns of this galaxy are extinction optical depths, but with $\eta>0$ the $\tau_V$ of the model is measured at the effective opacity. It is lower by the factor
$(1-\omega_V)^\eta$, because part of the scattered light is not lost. `absorption_opacity` at 5500 Å with `eta=0` equals $1-\omega_V$. The factor depends on the grains but not on the age, so we multiply the edges of the bins by it.
"""
# %%
eta = 0.5


def column_factor(table):
    '''(1 - omega_V)^eta: the effective V-band optical depth per unit of extinction optical depth.'''
    return ld.absorption_opacity(table, 5500.0, eta=0.0) ** eta


k = ld.effective_opacity(grains["Milky Way"], wavelength, eta=eta)
factor = column_factor(grains["Milky Way"])
T = ld.histogram(k, factor * tau_edges, P)
print(f"tau_V (effective) = {factor:.3f} tau_V (extinction); T has shape {T.shape} (age, wavelength)")
# %% [markdown]
r"""
The table has bins, so check it against the direct sum over the particles. `laplace_numeric` does that sum. We take the particles that belong to one age, 3 Myr:
"""
# %%
i = np.abs(np.log(ssp.age_yr / 3e6)).argmin()
mine = np.abs(np.log(ssp.age_yr[:, None] / age_yr)).argmin(axis=0) == i
T_direct = ld.laplace_numeric(k, factor * tau_V[mine], mass[mine])
print(f"{mine.sum()} particles at {ssp.age_yr[i]:.2g} yr: T(1500 A) = {at(1500, T[i]):.5f} from the table, {at(1500, T_direct):.5f} from the particles")
print(f"largest relative difference at any wavelength: {np.max(np.abs(T[i] / T_direct - 1)):.1e}")
# %% [markdown]
r"""
Now add the stars. `galaxy_sed` multiplies the spectrum of each age by its mass and its transmission, and sums over age. With a transmission of 1 it gives the SED without dust. `galaxy_attenuation` gives the ratio of the two in magnitudes.
"""
# %%
L_intrinsic = ld.galaxy_sed(k, ssp.age_yr, L_ssp, mass_formed, np.ones_like(T))
L_observed = ld.galaxy_sed(k, ssp.age_yr, L_ssp, mass_formed, T)
A = ld.galaxy_attenuation(k, ssp.age_yr, L_ssp, mass_formed, T)
print(f"A_V = {at(5500, A):.2f} mag; a uniform screen with the mean column would give {1.086 * factor * np.average(tau_V, weights=mass):.2f} mag")
for name, curve in (("grains", k), ("galaxy", A), ("3 Myr stars alone", ld.attenuation(T[i])), ("3 Gyr stars alone", ld.attenuation(T[np.abs(np.log(ssp.age_yr / 3e9)).argmin()]))):
    print(f"{name:18s} 1500 A relative to V = {at(1500, curve) / at(5500, curve):.2f}, bump = {bump(curve):.2f}")


def sed_axes(ax):
    ax.set(xscale="log", yscale="log", xlabel="wavelength [Å]", ylabel=r"$\lambda L_\lambda$ [L$_\odot$]", xlim=(1250, 10000))
    ax.set_xticks((1500, 2500, 4000, 6000, 10000), labels=("1500", "2500", "4000", "6000", "10000")); ax.xaxis.set_minor_formatter(NullFormatter())


fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
left.fill_between(wavelength, wavelength * L_observed, wavelength * L_intrinsic, color=LIGHT, alpha=0.5, lw=0, label="removed by dust")
left.plot(wavelength, wavelength * L_intrinsic, color=MID, ls="--", label="without dust")
left.plot(wavelength, wavelength * L_observed, color="k", label="with dust")
sed_axes(left); left.legend(loc="lower right")
right.plot(x, k, "k:", label=r"effective opacity of the grains, $\eta=0.5$")
right.plot(x, A / at(5500, A), color=DARK, label=f"attenuation curve, $A_V={at(5500, A):.2f}$")
curve_axes(right, r"$A_\lambda/A_V$", (0, 7.5)); right.legend(loc="upper left");
# %% [markdown]
r"""
$A_V$ is 0.35 mag, less than the 0.48 mag of a uniform screen with the same mean column, because more light escapes along the thin columns.

The slope follows from two effects. Within one age the curve is flatter than the opacity of the grains (2.27 at 3 Myr and 2.33 at 3 Gyr, against 3.90), as in section 3.2. But the young stars give most of the UV light and are behind more dust than
the old stars, which give much of the optical light. This makes the curve of the whole galaxy steeper than that of any single age shown here. In this galaxy the two effects nearly cancel, and the slope of 4.03 is close to that of the grains. The bump does not recover in the same
way: its strength is 0.24, against 0.34 for the grains. The small wiggles in the curve are spectral features whose strength changes with stellar age.

### The same galaxy with other grains

To change the grains, change `k` and the column factor. The table `P` stays the same, so the dust has the same V-band extinction in front of every star.
"""
# %%
def with_grains(table):
    '''The SED and the attenuation curve of this galaxy with another grain table.'''
    k = ld.effective_opacity(table, wavelength, eta=eta)
    T = ld.histogram(k, column_factor(table) * tau_edges, P)
    return ld.galaxy_sed(k, ssp.age_yr, L_ssp, mass_formed, T), ld.galaxy_attenuation(k, ssp.age_yr, L_ssp, mass_formed, T)


fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
left.plot(wavelength, wavelength * L_intrinsic, color="0.5", ls=":", label="without dust")
for name in ("Milky Way", "SMC bar"):
    L_new, A_new = with_grains(grains[name])
    left.plot(wavelength, wavelength * L_new, label=f"{name} grains", **STYLE[name])
    right.plot(x, A_new / at(5500, A_new), label=f"{name} grains, $A_V={at(5500, A_new):.2f}$", **STYLE[name])
    print(f"{name:10s} A_V = {at(5500, A_new):.2f}, A_1500 = {at(1500, A_new):.2f}, A_1500/A_V = {at(1500, A_new) / at(5500, A_new):.2f} (grains {ld.effective_opacity(grains[name], 1500.0, eta=eta):.2f}), bump = {bump(A_new):.2f}")
sed_axes(left); left.legend(loc="lower right"); curve_axes(right, r"$A_\lambda/A_V$", (0, 7.5)); right.legend(loc="upper left");
# %% [markdown]
r"""
The optical SEDs are almost the same, and the UV shows the grains. The SMC bar grains remove more light at 1500 Å (1.89 mag against 1.42 mag), and the Milky Way grains remove more around 2175 Å. The UV slope of the SMC bar grains is reduced from
8.30 to 5.91, while that of the Milky Way grains hardly changes. So the slope that a set of grains gives in a galaxy has to be computed for each case.

### A table made by hand

$P(\tau_V\,|\,t)$ can be any table of numbers that are not negative. Here is one with three age groups and four bins of $\tau_V$. `histogram` divides each row by its sum, so the rows can be in any units. We take these columns to be
at the effective opacity already, and the star formation history is that of the galaxy above.
"""
# %%
hand_edges = np.array([0, 0.3, 1, 3, 6])
hand_P = np.array([[1, 1, 3, 5],                                        # younger than 10 Myr: mostly behind thick dust
                   [2, 5, 2, 1],                                        # 10 Myr to 1 Gyr
                   [6, 3, 1, 0]])                                       # older than 1 Gyr: mostly behind thin dust
group = np.digitize(ssp.age_yr, [1e7, 1e9])                             # the row for each age of the spectra

T_hand = ld.histogram(k, hand_edges, hand_P)[group]
T_flipped = ld.histogram(k, hand_edges, hand_P[::-1])[group]            # the same rows, with young and old exchanged

fig, ax = plt.subplots(figsize=(6.4, 4.4), layout="constrained")
ax.plot(x, k, "k:", label="effective opacity of the grains")
for name, T_any, color, ls in (("young stars behind more dust", T_hand, DARK, "-"), ("old stars behind more dust", T_flipped, ORANGE, "--")):
    A_any = ld.galaxy_attenuation(k, ssp.age_yr, L_ssp, mass_formed, T_any)
    ax.plot(x, A_any / at(5500, A_any), color=color, ls=ls, label=f"{name}, $A_V={at(5500, A_any):.2f}$")
    print(f"{name:30s} A_V = {at(5500, A_any):.2f}, A_1500/A_V = {at(1500, A_any) / at(5500, A_any):.2f}")
curve_axes(ax, r"$A_\lambda/A_V$", (0, 8)); ax.legend(loc="upper left");
# %% [markdown]
r"""
Both curves have the same grains, the same stars and the same three rows of columns. With more dust in front of the young stars, $A_{1500}/A_V$ is 3.21. With more dust in front of the old stars, it is 1.38. The only difference is which stars are behind the thick
dust.

## Use your own data

What you need:

1. **Grains:** wavelength in Å, extinction, and the albedo if you have it, for `grain_table`. Give `wavelength_A` and the opacity to every function that follows on the same wavelengths.
2. **Columns:** the age, $\tau_V$ and formed mass of each star particle, for `columns_by_age`. Or a table made in another way, for `histogram`.
3. **Stars:** the ages, spectra and wavelengths of your stellar population model, in place of `ssp.age_yr`, `L_ssp` and `wavelength`.

What to check:

- **$\tau_V$ is measured at the effective opacity.** Multiply extinction optical depths by $(1-\omega_V)^\eta$, as in section 3.5: `absorption_opacity(grains, 5500.0, eta=0.0) ** eta`. Without an albedo, or with $\eta=0$, the factor is 1.
- **Wavelengths.** The opacity functions raise an error outside the range of the grain table. The tables of the package go from 1000 Å to 3 µm.
- **Ages without particles.** In `columns_by_age` each particle goes to the nearest age of the spectra. An age without particles takes the row of the nearest age that has some. Its mass is zero, so it does not change the SED.
- **Dust heating.** Scattered light does not heat the dust. For the light that the dust absorbs, use $1-T$ with `absorption_opacity(grains, wavelength, eta=eta)` in place of `effective_opacity`, and the same columns.
"""
