# %% [markdown]
r"""
# 1. From an extinction curve to a galaxy SED

This notebook walks through the `laplace_dust` package. It starts with the extinction curve of the dust grains, puts that dust in
front of stars in different geometries, and ends with the attenuated SED of a galaxy and its attenuation curve.

The formulation works for any geometry: the light that escapes is the Laplace transform of the distribution of dust columns in front of the stars.
Sections 1.2 to 1.4 use it for several geometries. From section 1.5 on, the notebook uses the **Laplace dust model**, the choice of columns that the paper makes to fit SEDs.
Notebook 3 is about the general case: your own grains, and dust columns from a simulation.

The plots with sliders need a running kernel (Jupyter or Colab). On GitHub you see one image of each, at its starting values.

```
pip install "laplace-dust[notebooks]"
```
"""
# %%
import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401  (registers the "science" style used for the paper's figures)
from ipywidgets import interact
from matplotlib.ticker import NullFormatter

import laplace_dust as ld

%config InlineBackend.figure_formats = ["png"]
plt.style.use(["science", "no-latex"])
plt.rcParams.update({"figure.dpi": 150, "font.size": 12, "legend.fontsize": 11, "lines.linewidth": 1.8, "axes.linewidth": 0.8, "legend.frameon": False})
# %% [markdown]
r"""
## 1.1 Load the grains and the stars

The package ships two tables: the opacity of the dust grains, and the spectra of simple stellar populations (SSPs). Everything below is computed
from these two.
"""
# %%
milky_way = ld.load_wd01("MW")        # grains of Weingartner & Draine (2001), Milky Way
smc = ld.load_wd01("SMC_bar")         # the same for the SMC bar
ssp = ld.load_ssp()                   # FSPS with MIST and C3K, solar metallicity

print(f"grains: {milky_way['wavelength_um'].min():g} to {milky_way['wavelength_um'].max():g} um")
print(f"SSPs:   {ssp.age_yr.size} ages from {ssp.age_yr.min():.1e} to {ssp.age_yr.max():.1e} yr, luminosity per solar mass formed")

inv_lam = ssp.smooth_inv_lam_um                       # the package has the SSP spectra smoothed to R ~ 50 on this grid
use = (inv_lam >= 1) & (inv_lam <= 8)                 # 1250 A to 1 um
x = inv_lam[use]                                      # 1/wavelength [1/um]
wavelength = 1e4 / x                                  # wavelength [A]
L_ssp = ssp.L_lambda_smooth[:, use]                   # (age, wavelength) [Lsun/A per Msun formed]


def at_V(y):
    '''The value of a curve at 5500 A.'''
    return np.interp(1e4 / 5500, x, y)


DARK, MID, LIGHT, ORANGE = "#08306b", "#2171b5", "#9ecae1", "#e6550d"


def curve_axes(ax, ylabel, ylim=None):
    '''Axes for a curve against 1/wavelength, with the wavelength in A along the top and the V band and the bump marked.'''
    ax.set(xlabel=r"$1/\lambda$ [$\mu$m$^{-1}$]", ylabel=ylabel, xlim=(1, 8), ylim=ylim)
    ax.tick_params(axis="x", which="both", top=False)
    top = ax.secondary_xaxis("top", functions=(lambda v: v, lambda v: v))
    ticks = (10000, 5000, 3000, 2000, 1500, 1300)
    top.set_xticks([1e4 / t for t in ticks], labels=[f"{t}" for t in ticks]); top.minorticks_off()
    top.set_xlabel("wavelength [Å]", labelpad=6)
    for position, name in ((1e4 / 5500, "V"), (1e4 / 2175, "2175 Å")):
        ax.axvline(position, color="0.8", lw=0.9, zorder=0)
        ax.text(position + 0.06, 0.02, name, transform=ax.get_xaxis_transform(), color="0.5", fontsize=9.5)


def plain_wavelength_ticks(ax, ticks=(1500, 2500, 4000, 6000, 10000)):
    '''Round wavelengths in A as the only ticks of a log axis, so that the labels do not crowd.'''
    ax.set_xticks(ticks, labels=[f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
# %% [markdown]
r"""
## 1.2 The extinction curve

`extinction_curve` gives the opacity of the grains relative to the V band, $\hat\kappa_\lambda=\kappa_\lambda/\kappa_V$. For **one star behind one column of dust**
with optical depth $\tau_V$ this is all you need: the fraction of light that gets through is $T_\lambda=e^{-\tau_V\hat\kappa_\lambda}$.
"""
# %%
k_mw = ld.extinction_curve(milky_way, wavelength)
k_smc = ld.extinction_curve(smc, wavelength)

fig, ax = plt.subplots(figsize=(6.4, 4.4))
ax.plot(x, k_mw, color=DARK, label="Milky Way")
ax.plot(x, k_smc, color=ORANGE, ls="--", label="SMC bar")
curve_axes(ax, r"extinction $\hat\kappa_\lambda=\kappa_\lambda/\kappa_V$", (0, 7)); ax.legend(loc="upper left");
# %% [markdown]
r"""
## 1.3 Common dust geometries

In a galaxy the stars are not all behind the same column. Each geometry below is one function that takes the opacity and returns the
fraction of the light that escapes, $T(\hat\kappa)$. The attenuation is then `ld.attenuation(T)`, in magnitudes.

| geometry | function | picture |
|---|---|---|
| uniform screen | `ld.screen(k, tau)` | all stars behind the same column |
| partial covering | `ld.covering(k, tau, f)` | a fraction `f` of the light sees no dust |
| mixed slab | `ld.slab(k, tau)` | stars and dust mixed evenly |
| Poisson clumps | `ld.poisson_clumps(k, N, tau_clump)` | on average `N` identical clumps in front of each star |
| gamma | `ld.gamma(k, mean, theta)` | a smooth range of columns, with width `theta` |

The sketches show the stars (yellow) and the dust (brown), seen from below.
"""
# %%
def sketch_geometries():
    rng = np.random.default_rng(3)
    names = ("uniform screen", "partial covering", "mixed slab", "Poisson clumps", "gamma")
    fig, axes = plt.subplots(1, 5, figsize=(11, 2.5))
    for ax, name in zip(axes, names):
        stars = rng.uniform((0.05, 0.62), (0.95, 0.95), (16, 2))
        if name in ("uniform screen", "partial covering"):
            ax.add_patch(plt.Rectangle((0, 0.25), 1.0 if name == "uniform screen" else 0.68, 0.22, color="#8c6d4f", alpha=0.65, lw=0))
        elif name == "mixed slab":
            stars = rng.uniform((0.05, 0.27), (0.95, 0.88), (16, 2))
            ax.add_patch(plt.Rectangle((0, 0.22), 1.0, 0.71, color="#8c6d4f", alpha=0.4, lw=0))
        elif name == "Poisson clumps":                                              # identical clumps
            for cx, cy in rng.uniform((0.05, 0.2), (0.95, 0.52), (13, 2)):
                ax.add_patch(plt.Circle((cx, cy), 0.055, color="#8c6d4f", alpha=0.75, lw=0))
        else:                                                                       # clumps with a range of depths
            for (cx, cy), depth in zip(rng.uniform((0.05, 0.2), (0.95, 0.52), (26, 2)), rng.uniform(0.1, 0.95, 26)):
                ax.add_patch(plt.Circle((cx, cy), 0.03 + 0.05 * rng.random(), color="#8c6d4f", alpha=depth, lw=0))
        ax.plot(*stars.T, "*", ms=9, color="#fdae17", mec="#a65e00", mew=0.5)
        ax.annotate("", (0.5, 0.0), (0.5, 0.15), arrowprops={"arrowstyle": "-|>", "color": "0.3", "lw": 1.2})
        ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[], xlabel=name, aspect="equal"); ax.tick_params(which="both", length=0); ax.minorticks_off()
    axes[0].text(0.55, 0.04, "to us", fontsize=10, color="0.3"); plt.tight_layout()


sketch_geometries()
# %% [markdown]
r"""
To compare them fairly, all have the same mean column here, $\langle\tau_V\rangle=1.5$.
"""
# %%
def geometries(k, tau):
    '''The transmission of each geometry at the same mean column tau.'''
    return {
        "uniform screen": ld.screen(k, tau),
        "partial covering, 30% clear": ld.covering(k, tau / 0.7, 0.3),
        "mixed slab": ld.slab(k, 2 * tau),                       # a star in a slab sees half of it on average
        "Poisson clumps of 1": ld.poisson_clumps(k, tau, 1.0),
        r"gamma, $\theta=1$": ld.gamma(k, tau, 1.0),
    }


STYLES = [("k", ":"), (ORANGE, "--"), ("#74a9cf", "-"), ("#31a354", "-."), (DARK, "-")]


def plot_geometries(tau=1.5, grains="Milky Way"):
    k = {"Milky Way": k_mw, "SMC bar": k_smc}[grains]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6))
    for (name, T), (color, ls) in zip(geometries(k, tau).items(), STYLES):
        A = ld.attenuation(T)
        left.plot(x, A, color=color, ls=ls)
        right.plot(x, A / at_V(A), color=color, ls=ls, label=f"{name}, $A_V={at_V(A):.2f}$")
    curve_axes(left, r"attenuation $A_\lambda$ [mag]", (0, None)); curve_axes(right, r"shape $A_\lambda/A_V$", (0, 1.75 * k.max()))
    right.legend(loc="upper left"); plt.tight_layout(); plt.show()


interact(plot_geometries, tau=widgets.FloatSlider(value=1.5, min=0.1, max=5, step=0.1, description="mean column"),
         grains=["Milky Way", "SMC bar"]);
# %% [markdown]
r"""
Only the uniform screen gives back the extinction curve. In every other geometry the light escapes mostly through the thin sightlines, so $A_V$ is lower and
the attenuation curve is flatter, for the same grains and the same amount of dust. Raise the mean column and the difference grows.

You can also use columns of your own, for example from a simulation (see notebook 3). `laplace_numeric` takes the optical depth in front of each star particle and its light.
"""
# %%
rng = np.random.default_rng(0)
tau_particles = rng.lognormal(mean=0.0, sigma=1.0, size=5000)      # stand-in for the columns of a simulated galaxy
light_particles = np.ones(5000)
T = ld.laplace_numeric(k_mw, tau_particles, light_particles)
A = ld.attenuation(T)
print(f"mean column {tau_particles.mean():.2f}, A_V = {at_V(A):.2f} mag (a screen would give {1.086 * tau_particles.mean():.2f})")
# %% [markdown]
r"""
### The width of the gamma distribution

The gamma distribution is the one used in the Laplace dust model. Its width $\theta$ goes from a uniform screen ($\theta\to0$) to very clumpy dust. Move the slider to see
the distribution of columns next to the attenuation curve it gives.
"""
# %%
from scipy import stats


def plot_gamma(mean=1.5, theta=1.0):
    tau = np.linspace(0.01, 6, 600)
    A = ld.attenuation(ld.gamma(k_mw, mean, theta))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4))
    pdf = stats.gamma.pdf(tau, a=mean / theta, scale=theta)                 # narrow widths peak above 1
    left.fill_between(tau, pdf, color=LIGHT, alpha=0.7, lw=0); left.plot(tau, pdf, color=MID)
    left.axvline(mean, color="k", ls=":", label=f"mean = {mean:g}")
    left.set(xlabel=r"optical depth $\tau_V$ in front of a star", ylabel=r"share of the stars $P(\tau_V)$", xlim=(0, 6), ylim=(0, max(1.0, 1.1 * pdf[tau > 0.05].max())))
    left.legend(loc="upper right")
    right.fill_between(x, A / at_V(A), k_mw, color=LIGHT, alpha=0.35, lw=0)
    right.plot(x, k_mw, "k:", label="extinction curve")
    right.plot(x, A / at_V(A), color=DARK, label=f"attenuation curve, $A_V={at_V(A):.2f}$")
    curve_axes(right, r"$A_\lambda/A_V$", (0, 4.4)); right.legend(loc="upper left"); plt.tight_layout(); plt.show()


interact(plot_gamma, mean=widgets.FloatSlider(value=1.5, min=0.1, max=5, step=0.1),
         theta=widgets.FloatLogSlider(value=1, min=-1.5, max=1, step=0.1));
# %% [markdown]
r"""
## 1.4 Scattered light and the 2175 Å bump

Dust also scatters light, and part of it still reaches us. `effective_opacity` includes this with one number, $\eta$: at $\eta=0$ all scattered light is lost (the
extinction curve), at $\eta=1$ none is, and only absorption removes light. The second number, $f_{\rm C}$, scales the small carbon grains that make the bump
($f_{\rm C}=1$ is the Milky Way). The value of $\eta$ for a galaxy depends on its inclination, and can be above 1. The slider covers the range that the paper recommends, 0 to 1.6.
"""
# %%
def plot_opacity(eta, f_C):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    k_eff = ld.effective_opacity(milky_way, wavelength, eta=eta, f_C=f_C)
    low, high = (ld.effective_opacity(milky_way, wavelength, eta=value, f_C=f_C) for value in (0.0, 1.0))
    ax.fill_between(x, low, high, color=LIGHT, alpha=0.45, lw=0, label=r"from $\eta=0$ to 1")
    ax.plot(x, k_mw, "k:", label="Milky Way extinction curve")
    ax.plot(x, k_eff, color=DARK, label=rf"$\eta={eta:.2f}$, $f_{{\rm C}}={f_C:.2f}$")
    curve_axes(ax, r"effective opacity $\hat\kappa^{\rm eff}_\lambda$", (0, max(9, 1.05 * k_eff.max()))); ax.legend(loc="upper left"); plt.show()


interact(plot_opacity, eta=widgets.FloatSlider(value=ld.FIDUCIAL.eta, min=0, max=1.6, step=0.05),
         f_C=widgets.FloatSlider(value=ld.FIDUCIAL.f_C, min=0, max=1, step=0.05));
# %% [markdown]
r"""
## 1.5 The Laplace dust model

The Laplace dust model, the fiducial model of the paper, puts two gamma layers in front of the stars of each age: the **diffuse dust** of the galaxy, and the **birth clouds** around young
stars. The mean column of the birth clouds falls by a factor $e$ every 10 Myr. The parameters are in `DustParams`, and `FIDUCIAL` holds their default values. The defaults are
starting values, not measurements. In a fit, leave the parameters free over the ranges in `RECOMMENDED_RANGES`, as notebook 2 does.
"""
# %%
p = ld.FIDUCIAL
for name, meaning in {
        "m0": "mean column of the diffuse dust, for stars of 1 Gyr", "beta_age": "how fast this column falls with stellar age",
        "theta_rel": "relative width of the columns of young stars", "s_old": "relative scatter of the columns of old stars (fixed)",
        "m_bc": "mean column of the birth clouds", "theta_bc_rel": "relative width of the birth-cloud columns",
        "f_C": "small carbon grains (bump)", "eta": "scattering"}.items():
    print(f"{name:13s} = {getattr(p, name):<6g} {meaning}")
# %% [markdown]
r"""
`transmission_by_age` gives the fraction of light that escapes for every stellar age and wavelength. To change a parameter, use `p.replace(m0=1.0)`, which
returns a new set.
"""
# %%
def dust_sliders():
    '''One slider per free parameter over its recommended range, starting at the default value.'''
    kinds = {"log": widgets.FloatLogSlider, "linear": widgets.FloatSlider}      # the limits of the "log" ranges are in log10
    return {name: kinds[kind](value=getattr(p, name), min=low, max=high, step=0.01, description=name, readout_format=".2f")
            for name, (kind, low, high) in ld.RECOMMENDED_RANGES.items()}


def plot_transmission(**values):
    q = p.replace(**values)
    k = ld.effective_opacity(milky_way, wavelength, eta=q.eta, f_C=q.f_C)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6))
    ages = np.array([3e6, 1e7, 3e7, 3e8, 3e9])
    colors = plt.get_cmap("Blues")(np.linspace(1.0, 0.4, len(ages)))
    for age, row, color, ls in zip(ages, ld.transmission_by_age(k, ages, q), colors, ("-", "--", "-.", ":", (0, (6, 1.5)))):
        left.plot(x, row, color=color, ls=ls, label=f"{age / 1e6:g} Myr" if age < 1e9 else f"{age / 1e9:g} Gyr")
    curve_axes(left, "fraction of light that escapes", (0, 1)); left.legend(title="stellar age", loc="upper right", ncols=2)
    t = np.geomspace(1e6, 1.3e10, 200)
    T = ld.transmission_by_age(ld.effective_opacity(milky_way, np.array([1500.0, 5500.0]), eta=q.eta, f_C=q.f_C), t, q)
    right.axvspan(1e6, 1e7, color="#fee6ce", lw=0); right.text(1.25e6, 0.94, "birth clouds", fontsize=10.5, color="#a63603", va="top")
    right.semilogx(t, T[:, 1], color=ORANGE, ls="--", label="5500 Å"); right.semilogx(t, T[:, 0], color=DARK, label="1500 Å")
    right.set(xlabel="stellar age [yr]", ylabel="fraction of light that escapes", xlim=(1e6, 1.3e10), ylim=(0, 1)); right.legend(loc="upper right")
    plt.tight_layout(); plt.show()


interact(plot_transmission, **dust_sliders());
# %% [markdown]
r"""
## 1.6 Predict one SED

Now add the stars. A star formation history (SFH) says how much mass formed at each age. The SED is the sum of the SSP spectra with those masses, and
the dust enters as one more factor in the sum, the transmission of each age.
"""
# %%
sfr = ld.sfh_delayed(ssp.age_yr, age_gal_yr=10e9, tau_yr=3e9)          # star formation rate at each SSP age: delayed, tau = 3 Gyr
mass = ld.sfh_weights(ssp.age_yr, sfr)                                 # mass formed in each age bin
mass = 1e10 * mass / mass.sum()                                        # a galaxy that formed 1e10 Msun

k = ld.effective_opacity(milky_way, wavelength, eta=p.eta, f_C=p.f_C)  # 1. the grains
T = ld.transmission_by_age(k, ssp.age_yr, p)                           # 2. the dust in front of each age
L_intrinsic = (mass[:, None] * L_ssp).sum(axis=0)                      # 3. the stars, without dust
L_observed = (mass[:, None] * L_ssp * T).sum(axis=0)                   # 4. the stars, with dust

fig, ax = plt.subplots(figsize=(7.4, 4.6))
ax.fill_between(wavelength, wavelength * L_observed, wavelength * L_intrinsic, color=LIGHT, alpha=0.5, lw=0, label="removed by dust")
ax.loglog(wavelength, wavelength * L_intrinsic, color=MID, ls="--", label="without dust")
ax.loglog(wavelength, wavelength * L_observed, color="k", label="with dust")
ax.set(xlabel="wavelength [Å]", ylabel=r"$\lambda L_\lambda$ [L$_\odot$]", xlim=(1250, 10000)); plain_wavelength_ticks(ax); ax.legend(loc="lower right");
# %% [markdown]
r"""
## 1.7 The attenuation curve of the galaxy

The attenuation curve is the ratio of the two SEDs, in magnitudes. `galaxy_attenuation` does this in one call. Here it is next to three laws that are common in SED
fitting: the Calzetti et al. (2000) curve, and the extinction curves of the Milky Way and the SMC bar used as a screen.
"""
# %%
def calzetti(wavelength_A):
    '''The Calzetti et al. (2000) curve divided by its value at 5500 A.'''
    def k(um):
        return np.where(um < 0.63, 2.659 * (-2.156 + 1.509 / um - 0.198 / um**2 + 0.011 / um**3), 2.659 * (-1.857 + 1.040 / um)) + 4.05
    return k(np.asarray(wavelength_A) / 1e4) / k(0.55)


A = ld.attenuation(L_observed / L_intrinsic)
assert np.allclose(A, ld.galaxy_attenuation(k, ssp.age_yr, L_ssp, mass, p))         # the same in one call
print(f"A_V = {at_V(A):.2f} mag, A_1500/A_V = {np.interp(1e4 / 1500, x, A) / at_V(A):.2f}")


def add_common_laws(ax):
    ax.plot(x, calzetti(wavelength), color=ORANGE, ls="--", lw=1.5, label="Calzetti")
    ax.plot(x, k_mw, color="0.45", ls=":", lw=1.5, label="Milky Way")
    ax.plot(x, k_smc, color="0.45", ls="-.", lw=1.5, label="SMC bar")


fig, ax = plt.subplots(figsize=(6.8, 4.6))
ax.plot(x, A / at_V(A), color=DARK, lw=2.4, label=f"this galaxy, $A_V={at_V(A):.2f}$"); add_common_laws(ax)
curve_axes(ax, r"$A_\lambda/A_V$", (0, 7.5)); ax.legend(loc="upper left");
# %% [markdown]
r"""
$A_V$ was never an input. It follows from the dust in front of each age and from which ages produce the light.

## 1.8 Change the star formation history

This has a consequence that is easy to miss: with exactly the same dust, two galaxies with different SFHs have different attenuation curves.
The figure shows four SFHs, the SEDs they give, and the attenuation curves, first as a shape and then in magnitudes.
"""
# %%
histories = {
    "constant, 30 Myr": ld.sfh_constant(ssp.age_yr, 30e6),
    "constant, 1 Gyr": ld.sfh_constant(ssp.age_yr, 1e9),
    r"delayed, $\tau=3$ Gyr": ld.sfh_delayed(ssp.age_yr, 10e9, 3e9),
    r"delayed, $\tau=1$ Gyr": ld.sfh_delayed(ssp.age_yr, 10e9, 1e9),
}


def predict(sfr, q=p):
    '''SED without and with dust, for 1e10 Msun formed.'''
    mass = ld.sfh_weights(ssp.age_yr, sfr)
    mass = 1e10 * mass / mass.sum()
    T = ld.transmission_by_age(ld.effective_opacity(milky_way, wavelength, eta=q.eta, f_C=q.f_C), ssp.age_yr, q)
    return mass @ L_ssp, mass @ (L_ssp * T)


fig, axes = plt.subplots(2, 2, figsize=(11, 8.4))
(ax_sfh, ax_sed), (ax_law, ax_mag) = axes
for (name, sfr), color, ls in zip(histories.items(), (LIGHT, "#4292c6", MID, DARK), ("-", "-.", "--", "-")):
    before, after = predict(sfr)
    A = ld.attenuation(after / before)
    ax_sfh.semilogx(ssp.age_yr, sfr / sfr.max(), color=color, ls=ls, label=name)
    ax_sed.loglog(wavelength, after * wavelength, color=color, ls=ls); ax_sed.loglog(wavelength, before * wavelength, color=color, ls=ls, alpha=0.35, lw=1)
    ax_law.plot(x, A / at_V(A), color=color, ls=ls, label=f"{name}, $A_V={at_V(A):.2f}$"); ax_mag.plot(x, A, color=color, ls=ls)
ax_sfh.set(xlabel="lookback time [yr]", ylabel="star formation rate / peak", xlim=(1e6, 1.3e10), ylim=(0, 1.35)); ax_sfh.legend(loc="upper left", ncols=2, fontsize=10)
ax_sed.set(xlabel="wavelength [Å]", ylabel=r"$\lambda L_\lambda$ [L$_\odot$] (faint: without dust)", xlim=(1250, 10000)); plain_wavelength_ticks(ax_sed)
curve_axes(ax_law, r"shape $A_\lambda/A_V$", (0, 9)); ax_law.legend(loc="upper left"); curve_axes(ax_mag, r"attenuation $A_\lambda$ [mag]", (0, None)); plt.tight_layout();
# %% [markdown]
r"""
In the youngest galaxy (30 Myr) some stars are still behind thick birth clouds and others are not. Its light escapes mostly through the thin columns, and the curve is flat. In an older galaxy
the UV comes from young stars, part of them in birth clouds, and the optical mostly from old stars with less dust, and the curve is steep.

Try it with the sliders: `tau_Gyr` changes only the SFH, and the others change only the dust.
"""
# %%
def explore(tau_Gyr=3.0, age_Gyr=10.0, **values):
    before, after = predict(ld.sfh_delayed(ssp.age_yr, age_Gyr * 1e9, tau_Gyr * 1e9), p.replace(**values))
    A = ld.attenuation(after / before)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6))
    left.fill_between(wavelength, wavelength * after, wavelength * before, color=LIGHT, alpha=0.5, lw=0, label="removed by dust")
    left.loglog(wavelength, wavelength * before, color=MID, ls="--", label="without dust")
    left.loglog(wavelength, wavelength * after, color="k", label="with dust")
    lum = np.concatenate([wavelength * before, wavelength * after])
    left.set(xlabel="wavelength [Å]", ylabel=r"$\lambda L_\lambda$ [L$_\odot$]", xlim=(1250, 10000), ylim=(0.3 * lum.min(), 2 * lum.max()))
    plain_wavelength_ticks(left); left.legend(loc="lower right")
    right.plot(x, A / at_V(A), color=DARK, lw=2.4, label=f"this galaxy, $A_V={at_V(A):.2f}$"); add_common_laws(right)
    curve_axes(right, r"$A_\lambda/A_V$", (0, max(8, 1.35 * (A / at_V(A)).max()))); right.legend(loc="upper left"); plt.tight_layout(); plt.show()


interact(explore, tau_Gyr=widgets.FloatLogSlider(value=3, min=-0.7, max=1.3, step=0.1),
         age_Gyr=widgets.FloatSlider(value=10, min=0.1, max=13, step=0.1), **dust_sliders());
# %% [markdown]
r"""
## Use your own ingredients

Nothing above depends on the shipped tables. Pass your own SSP ages and spectra to `transmission_by_age` or `galaxy_attenuation`, at any wavelengths from 0.1 to 3 µm.
Nebular lines come from the youngest stars, so they see more dust than the continuum. `transmission_lines` gives their attenuation.

Next: notebook 2 fits a spectrum with this model.
"""
