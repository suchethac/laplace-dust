# %% [markdown]
r"""
# 1. From an extinction curve to a galaxy SED

This notebook walks through the `laplace_dust` package. It starts with the extinction curve of the dust grains, puts that dust in
front of stars in different geometries, and ends with the attenuated SED of a galaxy and its attenuation curve.

The plots with sliders need a running kernel (Jupyter or Colab). On GitHub you see one image of each, at its starting values.

```
pip install "laplace-dust[notebooks]"
```
"""
# %%
import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
from ipywidgets import interact

import laplace_dust as ld

%config InlineBackend.figure_formats = ["png"]
plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3, "legend.frameon": False})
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


X_LABEL = r"$1/\lambda$ [$\mu$m$^{-1}$]"
# %% [markdown]
r"""
## 1.2 The extinction curve

`extinction_curve` gives the opacity of the grains relative to the V band, $\hat\kappa_\lambda=\kappa_\lambda/\kappa_V$. For **one star behind one column of dust**
with optical depth $\tau_V$ this is all you need: the fraction of light that gets through is $T_\lambda=e^{-\tau_V\hat\kappa_\lambda}$.
"""
# %%
k_mw = ld.extinction_curve(milky_way, wavelength)
k_smc = ld.extinction_curve(smc, wavelength)

fig, ax = plt.subplots(figsize=(5.6, 3.8))
ax.plot(x, k_mw, color="#08306b", label="Milky Way")
ax.plot(x, k_smc, color="#e6550d", ls="--", label="SMC bar")
ax.set(xlabel=X_LABEL, ylabel=r"$\hat\kappa_\lambda=\kappa_\lambda/\kappa_V$"); ax.legend();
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


STYLES = [("k", ":"), ("#e6550d", "--"), ("#74a9cf", "-"), ("#31a354", "-."), ("#08306b", "-")]


def plot_geometries(tau=1.5, grains="Milky Way"):
    k = {"Milky Way": k_mw, "SMC bar": k_smc}[grains]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for (name, T), (color, ls) in zip(geometries(k, tau).items(), STYLES):
        A = ld.attenuation(T)
        left.plot(x, A, color=color, ls=ls)
        right.plot(x, A / at_V(A), color=color, ls=ls, label=f"{name}, $A_V={at_V(A):.2f}$")
    left.set(xlabel=X_LABEL, ylabel=r"$A_\lambda$ [mag]"); right.set(xlabel=X_LABEL, ylabel=r"$A_\lambda/A_V$")
    right.set_ylim(0, 1.7 * k.max()); right.legend(fontsize=8, loc="upper left"); plt.tight_layout(); plt.show()


interact(plot_geometries, tau=widgets.FloatSlider(value=1.5, min=0.1, max=5, step=0.1, description="mean column"),
         grains=["Milky Way", "SMC bar"]);
# %% [markdown]
r"""
Only the uniform screen gives back the extinction curve. In every other geometry the light escapes mostly through the thin sightlines, so $A_V$ is lower and
the attenuation curve is flatter, for the same grains and the same amount of dust. Raise the mean column and the difference grows.

You can also use columns of your own, for example from a simulation. `laplace_numeric` takes the optical depth in front of each star particle and its light.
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

The gamma distribution is the one used in the fiducial model. Its width $\theta$ goes from a uniform screen ($\theta\to0$) to very clumpy dust. Move the slider to see
the distribution of columns next to the attenuation curve it gives.
"""
# %%
from scipy import stats


def plot_gamma(mean=1.5, theta=1.0):
    tau = np.linspace(0.01, 6, 600)
    A = ld.attenuation(ld.gamma(k_mw, mean, theta))
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 3.6))
    left.fill_between(tau, stats.gamma.pdf(tau, a=mean / theta, scale=theta), color="#9ecae1")
    left.axvline(mean, color="k", ls=":"); left.set(xlabel=r"optical depth $\tau_V$ in front of a star", ylabel=r"$P(\tau_V)$", ylim=(0, 1.5))
    right.plot(x, k_mw, "k:", label="extinction curve")
    right.plot(x, A / at_V(A), color="#08306b", label=f"attenuation curve, $A_V={at_V(A):.2f}$")
    right.set(xlabel=X_LABEL, ylabel=r"$A_\lambda/A_V$", ylim=(0, 3.6)); right.legend(); plt.tight_layout(); plt.show()


interact(plot_gamma, mean=widgets.FloatSlider(value=1.5, min=0.1, max=5, step=0.1),
         theta=widgets.FloatLogSlider(value=1, min=-1.5, max=1, step=0.1));
# %% [markdown]
r"""
## 1.4 Scattered light and the 2175 Å bump

Dust also scatters light, and part of it still reaches us. `effective_opacity` includes this with one number, $\eta$: at $\eta=0$ all scattered light is lost (the
extinction curve), at $\eta=1$ none is, and only absorption removes light. The second number, $f_{\rm C}$, scales the small carbon grains that make the bump
($f_{\rm C}=1$ is the Milky Way).
"""
# %%
def plot_opacity(eta=0.5, f_C=0.43):
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.plot(x, k_mw, "k:", label="extinction curve")
    ax.plot(x, ld.effective_opacity(milky_way, wavelength, eta=eta, f_C=f_C), color="#08306b", label="effective opacity")
    ax.set(xlabel=X_LABEL, ylabel=r"$\hat\kappa^{\rm eff}_\lambda$", ylim=(0, 7.5)); ax.legend(loc="upper left"); plt.show()


interact(plot_opacity, eta=widgets.FloatSlider(value=0.5, min=0, max=1, step=0.05),
         f_C=widgets.FloatSlider(value=0.43, min=0, max=1, step=0.05));
# %% [markdown]
r"""
## 1.5 The fiducial model

The fiducial model of the paper puts two gamma layers in front of the stars of each age: the **diffuse dust** of the galaxy, and the **birth clouds** around young
stars, which disperse over 10 Myr. The parameters are in `DustParams`, and `FIDUCIAL` holds the values from the paper.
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
    '''One slider per free parameter, starting at the fiducial value.'''
    def s(name, low, high, step):
        return widgets.FloatSlider(value=getattr(p, name), min=low, max=high, step=step, description=name, readout_format=".2f")
    return {"m0": s("m0", 0, 3, 0.05), "beta_age": s("beta_age", 0, 0.3, 0.01), "theta_rel": s("theta_rel", 0.25, 8, 0.05),
            "m_bc": s("m_bc", 0, 10, 0.1), "theta_bc_rel": s("theta_bc_rel", 0.05, 5, 0.05), "eta": s("eta", 0, 1, 0.05), "f_C": s("f_C", 0, 1, 0.01)}


def plot_transmission(**values):
    q = p.replace(**values)
    ages = np.array([3e6, 3e7, 3e8, 3e9])
    T = ld.transmission_by_age(ld.effective_opacity(milky_way, wavelength, eta=q.eta, f_C=q.f_C), ages, q)
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for age, row, color, ls in zip(ages, T, ("#08306b", "#2171b5", "#e6550d", "#a63603"), ("-", "--", "-.", ":")):
        ax.plot(x, row, color=color, ls=ls, label=f"{age / 1e6:g} Myr")
    ax.set(xlabel=X_LABEL, ylabel="fraction of light that escapes", ylim=(0, 1)); ax.legend(title="stellar age"); plt.show()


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

fig, ax = plt.subplots(figsize=(6.4, 4))
ax.loglog(wavelength, wavelength * L_intrinsic, color="#9ecae1", label="without dust")
ax.loglog(wavelength, wavelength * L_observed, color="#08306b", label="with dust")
ax.set(xlabel="wavelength [Å]", ylabel=r"$\lambda L_\lambda$ [L$_\odot$]"); ax.legend();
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
    ax.plot(x, calzetti(wavelength), color="#e6550d", ls="--", lw=1.2, label="Calzetti")
    ax.plot(x, k_mw, color="0.45", ls=":", label="Milky Way")
    ax.plot(x, k_smc, color="0.45", ls="-.", lw=1.2, label="SMC bar")


fig, ax = plt.subplots(figsize=(6.4, 4))
ax.plot(x, A / at_V(A), color="#08306b", lw=2, label="this galaxy"); add_common_laws(ax)
ax.set(xlabel=X_LABEL, ylabel=r"$A_\lambda/A_V$"); ax.legend();
# %% [markdown]
r"""
$A_V$ was never an input. It follows from the dust in front of each age and from which ages produce the light.

## 1.8 Change the star formation history

This has a consequence that is easy to miss: with exactly the same dust, two galaxies with different SFHs have different attenuation curves.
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


fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
for (name, sfr), color, ls in zip(histories.items(), ("#9ecae1", "#4292c6", "#2171b5", "#08306b"), (":", "-.", "--", "-")):
    before, after = predict(sfr)
    A = ld.attenuation(after / before)
    left.loglog(wavelength, wavelength * after, color=color, ls=ls)
    left.loglog(wavelength, wavelength * before, color=color, ls=ls, alpha=0.35, lw=1)
    right.plot(x, A / at_V(A), color=color, ls=ls, label=f"{name}, $A_V={at_V(A):.2f}$")
left.set(xlabel="wavelength [Å]", ylabel=r"$\lambda L_\lambda$ [L$_\odot$], faint lines without dust")
right.set(xlabel=X_LABEL, ylabel=r"$A_\lambda/A_V$"); right.legend(); plt.tight_layout();
# %% [markdown]
r"""
In a young burst all the light comes from stars behind the same dusty clouds, and the curve is flat. In an older galaxy the UV comes from young, dusty stars and the optical
from old stars with less dust, and the curve is steep.

Try it with the sliders: `tau_Gyr` changes only the SFH, and the others change only the dust.
"""
# %%
def explore(tau_Gyr=3.0, age_Gyr=10.0, **values):
    before, after = predict(ld.sfh_delayed(ssp.age_yr, age_Gyr * 1e9, tau_Gyr * 1e9), p.replace(**values))
    A = ld.attenuation(after / before)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    left.loglog(wavelength, wavelength * before, color="#9ecae1", label="without dust")
    left.loglog(wavelength, wavelength * after, color="#08306b", label="with dust")
    left.set(xlabel="wavelength [Å]", ylabel=r"$\lambda L_\lambda$ [L$_\odot$]", ylim=(1e7, 1e11)); left.legend(loc="lower right")
    right.plot(x, A / at_V(A), color="#08306b", lw=2, label=f"this galaxy, $A_V={at_V(A):.2f}$"); add_common_laws(right)
    right.set(xlabel=X_LABEL, ylabel=r"$A_\lambda/A_V$", ylim=(0, 8)); right.legend(loc="upper left"); plt.tight_layout(); plt.show()


sliders = dust_sliders()
sliders["m0"].min = 0.05                                      # some dust is needed to define a curve relative to A_V
interact(explore, tau_Gyr=widgets.FloatLogSlider(value=3, min=-0.7, max=1.3, step=0.1),
         age_Gyr=widgets.FloatSlider(value=10, min=0.1, max=13, step=0.1), **sliders);
# %% [markdown]
r"""
## Use your own ingredients

Nothing above depends on the shipped tables. Pass your own SSP ages and spectra to `transmission_by_age` or `galaxy_attenuation`, at any wavelengths from 0.1 to 3 µm.
Nebular lines come from the youngest stars, so they see more dust than the continuum. `transmission_lines` gives their attenuation.

Next: notebook 2 fits a spectrum with this model.
"""
