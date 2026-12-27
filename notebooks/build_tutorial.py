"""Build notebooks/01_laplace_dust_tutorial.ipynb from the cells below (so the content is reviewable as plain text).

Run:  python3 build_tutorial.py            (writes the notebook)
      jupyter nbconvert --to notebook --execute --inplace 01_laplace_dust_tutorial.ipynb   (runs it, about a minute)
"""
import os

import nbformat

MD, CODE = "markdown", "code"
CELLS = [
    (MD, r"""# Dust attenuation from the star-dust geometry: a tutorial for SED fitting

If you fit galaxy SEDs, you have chosen a dust law: a Calzetti curve scaled by $A_V$, perhaps with a free slope and a
2175 Å bump, perhaps with extra attenuation for stars younger than 10 Myr. That choice changes the star formation rate
you measure, and the fit itself often cannot tell you that it was wrong.

The Laplace dust model (Cooray, *A Laplace-Transform Formulation of Galaxy Dust Attenuation*) starts one step earlier. You
describe how much dust lies in front of the stars of each age, and the attenuation curve and $A_V$ follow.

This notebook covers

1. why a galaxy's attenuation curve is not the extinction curve of its dust,
2. the two ingredients of the model, the dust columns and the grains,
3. what sets the slope, $A_V$ and the Balmer decrement of a galaxy,
4. which parameters photometry can constrain, and
5. a fit to mock photometry, compared with two common dust laws.

It assumes that you know what an SSP and a star formation history (SFH) are. It needs `numpy`, `matplotlib` and `laplace_dust`."""),
    (CODE, r"""from math import gamma as gamma_function

import numpy as np
import matplotlib.pyplot as plt

import laplace_dust as ld

grid = ld.paper_grid()            # 140 wavelengths from 1250 to 10000 A, then six single ones (V, B, Hbeta, Halpha, 1500, 2175 A)
lam = grid.curve                  # the 140 wavelengths [A]
x = 1e4 / lam                     # 1/lambda [1/um], the usual axis for attenuation curves
mw = ld.load_wd01("MW")           # Milky Way grains of Weingartner & Draine (2001)

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3, "legend.frameon": False})
X_LABEL, Y_LABEL = r"$1/\lambda$ [$\mu$m$^{-1}$]", r"$A_\lambda / A_V$"


def calzetti(wavelength_A):
    '''The Calzetti et al. (2000) attenuation curve, divided by its value at 5500 A.'''
    def k(l_um):
        blue = 2.659 * (-2.156 + 1.509 / l_um - 0.198 / l_um**2 + 0.011 / l_um**3) + 4.05
        red = 2.659 * (-1.857 + 1.040 / l_um) + 4.05
        return np.where(l_um < 0.63, blue, red)
    return k(np.asarray(wavelength_A) / 1e4) / k(np.array(0.55))"""),
    (MD, r"""## 1. Why attenuation is not extinction

Put one star behind dust with a V-band optical depth $\tau_V$. It is dimmed by $e^{-\hat\kappa_\lambda\tau_V}$, where
$\hat\kappa_\lambda=\kappa_\lambda/\kappa_V$ is the opacity of the grains relative to V. In this case attenuation and
extinction are the same thing.

A galaxy has many stars, each behind its own column of dust. Take two groups with equal light, one behind $\tau_V=0.1$ and one
behind $\tau_V=3$, and grains that are three times more opaque in the far-UV than at V."""),
    (CODE, r"""tau = np.array([0.1, 3.0])        # V-band optical depth in front of each group
light = np.array([0.5, 0.5])      # share of the light in each group
k = np.array([1.0, 3.0])          # opacity at V and in the far-UV, relative to V

T = ld.laplace_numeric(k, tau, light)      # the fraction of the light that escapes: the mean of exp(-k tau)
A_V, A_FUV = ld.attenuation(T)             # in magnitudes
print(f"A_V = {A_V:.2f} mag, A_FUV = {A_FUV:.2f} mag, A_FUV/A_V = {A_FUV / A_V:.2f} (the grains alone would give 3)")
print(f"A_V expected from the mean column: {1.086 * tau.mean():.2f} mag")
assert abs(A_FUV / A_V - 1.34) < 0.01      # the worked example of the paper"""),
    (MD, r"""Two things happened. The far-UV attenuation is only 1.34 times that at V, although the grains are three times more
opaque there: the group behind $\tau_V=3$ is already dark at V, so making the dust more opaque removes little more light. And
$A_V$ is half of what the mean column suggests, because the light we receive comes mostly from the stars with little dust.

Both effects have the same cause. **We average the transmitted light, not the optical depth.** The more the columns differ from
star to star, the flatter the attenuation curve and the lower $A_V$ for the same amount of dust.

For any distribution of columns $P(\tau_V)$ the average is

$$T(\hat\kappa)=\int_0^\infty P(\tau_V)\,e^{-\hat\kappa\tau_V}\,d\tau_V ,$$

which is the Laplace transform of $P$. This is useful in practice because many distributions have a transform that is known in
closed form, so no integral over sightlines is needed inside a fit."""),
    (MD, r"""## 2. Ingredient one: the distribution of dust columns

The model uses the gamma distribution. It has two parameters, the mean column $\langle\tau_V\rangle$ and the width
$\theta={\rm Var}(\tau_V)/\langle\tau_V\rangle$, and its transform is

$$T(\hat\kappa)=(1+\theta\hat\kappa)^{-\langle\tau_V\rangle/\theta}.$$

A small $\theta$ is close to a uniform screen. A large $\theta$ means clumpy dust: most stars see little of it and a few are deeply buried.
Below, the mean column is always 1 and only the width changes."""),
    (CODE, r"""k_ext = ld.extinction_curve(mw, lam)              # the extinction curve of the grains
i_V = np.argmin(abs(lam - 5500))
t = np.linspace(0.005, 4, 800)                    # optical depths at which to draw P(tau_V)


def gamma_pdf(t, mean, theta):
    '''Gamma distribution with this mean and this ratio of variance to mean.'''
    a = mean / theta
    return t ** (a - 1) * np.exp(-t / theta) / (gamma_function(a) * theta**a)


fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 3.6))
for theta, color, ls in ((0.05, "#08306b", "-"), (0.5, "#2171b5", "--"), (2.0, "#6baed6", "-.")):
    A = ld.attenuation(ld.gamma(k_ext, 1.0, theta))
    left.plot(t, gamma_pdf(t, 1.0, theta), color=color, ls=ls)
    right.plot(x, A / A[i_V], color=color, ls=ls, label=rf"$\theta={theta}$, $A_V={A[i_V]:.2f}$")
right.plot(x, k_ext, "k:", label="extinction curve")
left.set(xlabel=r"optical depth $\tau_V$", ylabel=r"$P(\tau_V)$", ylim=(0, 2)); right.set(xlabel=X_LABEL, ylabel=Y_LABEL)
right.legend(); plt.tight_layout();"""),
    (MD, r"""All three galaxies have the same mean amount of dust and the same grains. Clumpier dust gives a flatter curve, a weaker
bump and a lower $A_V$. A flat curve in your data is therefore not evidence for unusual grains by itself.

It also means that $\langle\tau_V\rangle$ is not $A_V/1.086$. That relation holds only for a uniform screen, and in every other
case the galaxy has more dust than $A_V$ suggests."""),
    (MD, r"""## 3. Dust in front of stars of different ages

Young stars still sit near the clouds they formed in, so they see more dust than old stars. Charlot & Fall (2000) described this
with a step at 10 Myr. Here each age has two independent gamma layers, and their transmissions multiply:

$$T(\hat\kappa,t)=\underbrace{[1+\theta(t)\hat\kappa]^{-m(t)/\theta(t)}}_{\rm diffuse\ dust}\;
\underbrace{[1+\theta_{\rm bc}\hat\kappa]^{-m_{\rm bc}(t)/\theta_{\rm bc}}}_{\rm birth\ clouds}.$$

- **Diffuse dust.** The mean column falls slowly with age, $m(t)=m_0\,(t/1\,{\rm Gyr})^{-\beta_{\rm age}}$. The width goes from $\theta_0$ for
  young stars to a much smaller value for old stars over about 1 Gyr.
- **Birth clouds.** The mean column fades as $m_{\rm bc}\,e^{-t/10\,{\rm Myr}}$, with a constant width $\theta_{\rm bc}$.

`FIDUCIAL` holds the values that the paper obtains from low- and high-redshift galaxies together."""),
    (CODE, r"""p = ld.FIDUCIAL
print(p)

age = np.geomspace(1e6, 1.3e10, 300)                                   # stellar age [yr]
k_eff = ld.effective_opacity(mw, grid.wavelength_A, eta=p.eta, f_C=p.f_C)   # opacity of the fitted grains (next section)
T_V = ld.transmission_by_age(k_eff, age, p)                            # shape (age, wavelength)

fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 3.6))
left.loglog(age, ld.mean_column(age, p), color="#08306b", label="diffuse dust, mean")
left.loglog(age, ld.birth_column(age, p), color="#e6550d", ls="--", label="birth clouds, mean")
left.loglog(age, ld.column_width(age, p), color="#6baed6", ls="-.", label=r"diffuse dust, width $\theta(t)$")
left.set(xlabel="stellar age [yr]", ylabel=r"V-band optical depth", ylim=(5e-3, 30)); left.legend(loc="upper right")
for name, color, ls in (("1500", "#08306b", "-"), ("V", "#6baed6", "--")):
    right.semilogx(age, T_V[:, grid.index[name]], color=color, ls=ls, label={"1500": "1500 Å", "V": "5500 Å"}[name])
right.set(xlabel="stellar age [yr]", ylabel="fraction of light that escapes", ylim=(0, 1)); right.legend()
plt.tight_layout();"""),
    (MD, r"""The right panel is the part to remember when you interpret a UV-based star formation rate. Of the 1500 Å light from
stars of a few Myr, only a few per cent escapes, while about a third of it escapes once the birth clouds are gone.

The far-UV transmission falls again beyond 1 Gyr although the old stars have less dust. Their columns are all nearly the same, so there
are no clear sightlines left for UV light to escape through."""),
    (MD, r"""## 4. Ingredient two: the grains

Dust scatters light as well as absorbing it, and in a galaxy part of the scattered light still reaches us. The model includes this through
the opacity,

$$\hat\kappa^{\rm eff}_\lambda=\frac{\kappa_\lambda(1-\omega_\lambda)^\eta}{\kappa_V(1-\omega_V)^\eta},$$

where $\omega$ is the albedo. With $\eta=0$ all scattered light is lost, as for a single star. With $\eta=1$ none of it is lost and only absorption
counts. The second grain parameter, $f_{\rm C}$, is the abundance of the small carbon grains that carry the 2175 Å bump, relative to the Milky Way."""),
    (CODE, r"""fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
STYLES = (("#6baed6", "-."), ("#2171b5", "--"), ("#08306b", "-"))
for eta, (color, ls) in zip((0.0, 0.5, 1.0), STYLES):
    left.plot(x, ld.effective_opacity(mw, lam, eta=eta, f_C=p.f_C), color=color, ls=ls, label=rf"$\eta={eta}$")
for f_C, (color, ls) in zip((0.0, 0.43, 1.0), STYLES):
    right.plot(x, ld.effective_opacity(mw, lam, eta=p.eta, f_C=f_C), color=color, ls=ls, label=rf"$f_{{\rm C}}={f_C}$")
left.set(xlabel=X_LABEL, ylabel=r"$\hat\kappa^{\rm eff}_\lambda$"); right.set(xlabel=X_LABEL)
left.legend(); right.legend(); plt.tight_layout();"""),
    (MD, r"""Raising $\eta$ steepens the UV. That is the opposite of what clumpy dust does, so a steep-grain, clumpy galaxy and a
shallow-grain, smooth galaxy can look alike. Keep this in mind for the fit in Section 7.

The fits in the paper give $f_{\rm C}=0.04$ at $z\sim0$ and 0.43 at $z\sim1$. If your photometry has no band near 2175 Å in the rest frame, fix it."""),
    (MD, r"""## 5. From stellar ages to a galaxy

The observed SED is the sum over ages, each with its own transmission,

$$L^{\rm obs}_\lambda=\sum_t w_t\,L_\lambda(t)\,T_\lambda(t),$$

with $w_t$ the stellar mass formed in each age bin. The attenuation of the galaxy is whatever this sum gives. To see what that implies,
keep the dust fixed and change only the SFH."""),
    (CODE, r"""ssp = ld.load_ssp()                                       # MIST+C3K, solar metallicity: 107 ages, per unit mass formed
histories = {                                             # star formation rate at each SSP age
    "constant, 30 Myr": ld.sfh_constant(ssp.age_yr, 3e7),
    "constant, 1 Gyr": ld.sfh_constant(ssp.age_yr, 1e9),
    "constant, 10 Gyr": ld.sfh_constant(ssp.age_yr, 1e10),
    r"delayed, $\tau=1$ Gyr, age 10 Gyr": ld.sfh_delayed(ssp.age_yr, 1e10, 1e9),
}
x_smooth = ssp.smooth_inv_lam_um                          # spectra smoothed to R ~ 50, which draw better than single wavelengths
in_range = (x_smooth >= 1) & (x_smooth <= 8)
k_smooth = ld.effective_opacity(mw, 1e4 / x_smooth[in_range], eta=p.eta, f_C=p.f_C)

fig, ax = plt.subplots(figsize=(6.4, 4.2))
print("same dust for every row        A_V [mag]  S = A_1500/A_V   E(B-V) nebular/stellar")
for (name, sfr), color, ls in zip(histories.items(), ("#9ecae1", "#4292c6", "#2171b5", "#08306b"), (":", "-.", "--", "-")):
    w = ld.sfh_weights(ssp.age_yr, sfr)                   # mass formed in each age bin
    s = ld.summarize(k_eff, grid, ssp, w, p)
    print(f"{name.replace('$', '').replace(chr(92) + 'tau', 'tau'):30s} {s.A_V:6.2f} {s.S:12.2f} {s.ebv_ratio:18.2f}")
    A = ld.galaxy_attenuation(k_smooth, ssp.age_yr, ssp.L_lambda_smooth[:, in_range], w, p)
    ax.plot(x_smooth[in_range], A / np.interp(1e4 / 5500, x_smooth[in_range], A), color=color, ls=ls, label=name)
ax.plot(x, calzetti(lam), color="#e6550d", lw=1, label="Calzetti et al. (2000)")
ax.set(xlabel=X_LABEL, ylabel=Y_LABEL); ax.legend();"""),
    (MD, r"""The dust has not changed, and yet $A_V$ varies by more than a factor of three and the slope $S$ by more than two. In a young burst
the light at every wavelength comes from the same buried stars, and the curve is flat. In a galaxy with many old stars the UV comes from the
young, dusty ones and the optical from the old, less dusty ones, and the curve is steep. If real
galaxies behave like this, no single attenuation curve is right for a whole sample.

The last column compares the reddening of the nebular lines, which are powered by the youngest stars, with that of the stellar continuum. Calzetti et
al. (2000) measured $E(B-V)_{\rm star}=0.44\,E(B-V)_{\rm gas}$ in starbursts, a ratio of 2.3. Here the ratio is a result, and it depends on the SFH.
If your code has a fixed ratio between line and continuum attenuation, this is what it assumes."""),
    (MD, r"""## 6. Which parameters can photometry constrain?

The model has several dust parameters, and broadband photometry of one galaxy cannot measure them all. A simple test is to move each
one across its uncertainty in the paper (16% to 84%) and see how much the galaxy changes."""),
    (CODE, r"""w = ld.sfh_weights(ssp.age_yr, ld.sfh_constant(ssp.age_yr, 1e10))
NAMES = {"m0": r"$m_0$", "eta": r"$\eta$", "beta_age": r"$\beta_{\rm age}$", "theta_rel": r"$\theta_0/m_0$",
         "m_bc": r"$m_{\rm bc}$", "theta_bc_rel": r"$\theta_{\rm bc}/m_{\rm bc}$", "f_C": r"$f_{\rm C}$"}


def galaxy(q):
    '''Attenuation summary of the 10 Gyr galaxy for dust parameters q.'''
    return ld.summarize(ld.effective_opacity(mw, grid.wavelength_A, eta=q.eta, f_C=q.f_C), grid, ssp, w, q)


reference = galaxy(p)
fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.4), sharey=True)
for row, name in enumerate(NAMES):
    _, low, high = ld.POSTERIOR[name]
    pair = [galaxy(p.replace(**{name: value})) for value in (low, high)]
    for ax, quantity in zip(axes, ("A_V", "S", "ebv_ratio")):
        a, b = (getattr(s, quantity) for s in pair)
        ax.plot([a, b], [row, row], color="#2171b5", lw=3, solid_capstyle="round")
        ax.plot(b, row, "o", color="#08306b")                      # the dot marks the high end of the parameter
for ax, quantity, label in zip(axes, ("A_V", "S", "ebv_ratio"), (r"$A_V$ [mag]", r"$S=A_{1500}/A_V$", "nebular/stellar $E(B-V)$")):
    ax.axvline(getattr(reference, quantity), color="k", ls=":", lw=1); ax.set_xlabel(label)
axes[0].set_yticks(range(len(NAMES)), NAMES.values()); axes[0].invert_yaxis(); plt.tight_layout();"""),
    (MD, r"""The dot is the upper end of each range and the dotted line is the reference galaxy.

- $m_0$ sets how much dust there is, and is the only parameter that moves $A_V$ by much.
- Every parameter except $f_{\rm C}$ changes the slope $S$, and none in a way of its own. With broadband photometry they are degenerate.
- $m_{\rm bc}$ and $\theta_{\rm bc}/m_{\rm bc}$ change the nebular reddening the most. Balmer lines, not broadband colors, are what constrains them.
- $f_{\rm C}$ appears in none of the three quantities. It changes only the 2175 Å bump.

So one amplitude and one slope are about all that the photometry of one galaxy can measure. A reasonable start is to **free $m_0$ and $\eta$**. The
first differs from galaxy to galaxy with the amount of dust, and the second with the viewing angle (the README gives the relation with inclination). Keep the
other parameters at `FIDUCIAL`, and give $m_{\rm bc}$ the galaxy-to-galaxy scatter found in the paper, so that its uncertainty enters your error bars."""),
    (MD, r"""## 7. Fitting mock photometry

Now a fit. The mock galaxy has a delayed SFH and the Laplace dust model, observed in seven rest-frame bands from the far-UV to $z$ with 5% errors.
No noise is added to the fluxes, so any offset from the truth comes from the dust law or from the priors, not from an unlucky draw.

The same photometry is fitted with three dust laws:

| dust law | free dust parameters |
|---|---|
| Laplace dust model | $m_0$, $\eta$, $m_{\rm bc}$ |
| Calzetti | $A_V$ |
| Calzetti with a free slope | $A_V$, and $\delta$ in $A_\lambda\propto k_\lambda(\lambda/5500\,{\rm \AA})^\delta$ |

The mass and the SFH timescale $\tau$ are always free. Since the mock is made with the Laplace dust model, this is not a test of whether the model is right. It
shows what happens **if** galaxies have dust like this and you fit them with something else."""),
    (CODE, r"""BANDS = {"FUV": (1350, 1750), "NUV": (1800, 2800), "u": (3300, 3900), "g": (4100, 5400),
         "r": (5600, 6900), "i": (7000, 8200), "z": (8300, 9900)}          # top-hat bands, rest frame [A]
band_mean = np.array([(lam > lo) & (lam < hi) for lo, hi in BANDS.values()], dtype=float)
band_mean /= band_mean.sum(axis=1, keepdims=True)                          # (7, 140): averages a spectrum over each band
L_ssp = ssp.L_lambda[:, :140]                                              # the SSP spectra without the six single wavelengths


def mass_weights(log_tau):
    '''Share of the mass formed at each age, for a delayed SFH that began 10 Gyr ago.'''
    w = ld.sfh_weights(ssp.age_yr, ld.sfh_delayed(ssp.age_yr, 1e10, 10**log_tau))
    return w / w.sum()


def laplace_sed(theta):
    log_M, log_tau, log_m0, eta, log_m_bc = theta
    q = p.replace(m0=10**log_m0, eta=eta, m_bc=10**log_m_bc)
    T = ld.transmission_by_age(ld.effective_opacity(mw, lam, eta=q.eta, f_C=q.f_C), ssp.age_yr, q)
    return 10**log_M * mass_weights(log_tau) @ (L_ssp * T)                 # each age has its own transmission


def calzetti_sed(theta):
    log_M, log_tau, A_V, delta = *theta, *([0.0] if len(theta) == 3 else [])
    return 10**log_M * mass_weights(log_tau) @ L_ssp * 10 ** (-0.4 * A_V * calzetti(lam) * (lam / 5500) ** delta)


log_m_bc, scatter = np.log10(p.m_bc), ld.POSTERIOR["sigma_bc"][0]          # birth clouds: the paper's median and galaxy-to-galaxy scatter
truth = np.array([10.0, 9.6, np.log10(0.8), 0.5, log_m_bc])                # log mass, log tau [yr], log m0, eta, log m_bc
flux = band_mean @ laplace_sed(truth)
error = 0.05 * flux

FITS = {  # name: (SED function, lower limits, upper limits, starting point)
    "Laplace dust model": (laplace_sed, [8, 8.5, -2, 0, -2.5], [12, 10.5, 1, 1, 1.5], truth),
    "Calzetti": (calzetti_sed, [8, 8.5, 0], [12, 10.5, 4], [10, 9.6, 0.8]),
    "Calzetti, free slope": (calzetti_sed, [8, 8.5, 0, -1.6], [12, 10.5, 4, 0.4], [10, 9.6, 0.8, -0.3]),
}


def log_posterior(theta, sed, low, high):
    if np.any(theta < low) or np.any(theta > high):                        # flat priors between the limits
        return -np.inf
    log_prior = -0.5 * ((theta[4] - log_m_bc) / scatter) ** 2 if sed is laplace_sed else 0.0
    return log_prior - 0.5 * np.sum(((band_mean @ sed(theta) - flux) / error) ** 2)"""),
    (MD, r"""The sampler below is a plain Metropolis algorithm that learns its step from the early part of the chain. It keeps the
notebook free of other packages. In your own work use the sampler you already trust."""),
    (CODE, r"""def sample(name, n_steps=120000, seed=1):
    '''Posterior draws for one dust law; the first half of the chain is discarded.'''
    sed, low, high, start = FITS[name]
    rng = np.random.default_rng(seed)
    now = np.array(start, dtype=float); logp = log_posterior(now, sed, low, high)
    step, chain = np.diag(np.full(len(now), 0.03**2)), []
    for i in range(n_steps):
        if i in (n_steps // 20, n_steps // 8, n_steps // 4):               # adapt the step, then leave it fixed
            step = np.cov(np.array(chain[i // 2:]).T) * 2.38**2 / len(now) + 1e-8 * np.eye(len(now))
        new = rng.multivariate_normal(now, step); logp_new = log_posterior(new, sed, low, high)
        if np.log(rng.random()) < logp_new - logp:
            now, logp = new, logp_new
        chain.append(now)
    return np.array(chain[n_steps // 2 :: 60])


def derived(theta, sed):
    '''log SFR over the last 100 Myr, A_V and chi^2 of one draw.'''
    mass = 10 ** theta[0] * mass_weights(theta[1])
    A_V = -2.5 * np.log10(sed(theta)[i_V] / (mass @ L_ssp)[i_V])
    return np.log10(mass[ssp.age_yr < 1e8].sum() / 1e8), A_V, np.sum(((band_mean @ sed(theta) - flux) / error) ** 2)


draws = {name: sample(name) for name in FITS}
results = {name: np.array([derived(theta, FITS[name][0]) for theta in chain]) for name, chain in draws.items()}
true_sfr, true_A_V, _ = derived(truth, laplace_sed)
print(f"{'':22s} {'log mass':>16s} {'log SFR':>18s} {'A_V [mag]':>16s} {'best chi^2':>12s}")
print(f"{'truth':22s} {truth[0]:10.2f} {true_sfr:18.2f} {true_A_V:16.2f}")
for name in FITS:
    columns = [draws[name][:, 0], results[name][:, 0], results[name][:, 1]]
    text = [f"{np.median(c):7.2f} +{np.percentile(c, 84) - np.median(c):.2f} -{np.median(c) - np.percentile(c, 16):.2f}" for c in columns]
    print(f"{name:22s} {text[0]} {text[1]} {text[2]} {results[name][:, 2].min():8.1f}")
m_bc_draws = draws["Laplace dust model"][:, 4]
print(f"\nlog m_bc: prior {log_m_bc:.2f} +- {scatter:.2f}, posterior {m_bc_draws.mean():.2f} +- {m_bc_draws.std():.2f}")"""),
    (CODE, r"""fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 3.8))
for (name, r), color, marker in zip(results.items(), ("#08306b", "#e6550d", "#9ecae1"), ("o", "^", "s")):
    (a0, a, a1), (s0, s, s1) = (np.percentile(r[:, i], [16, 50, 84]) for i in (1, 0))
    left.errorbar(a, s, xerr=[[a - a0], [a1 - a]], yerr=[[s - s0], [s1 - s]], fmt=marker, color=color, capsize=3, label=name)
    best = draws[name][np.argmin(r[:, 2])]
    model = band_mean @ FITS[name][0](best)
    right.plot([np.mean(b) for b in BANDS.values()], (model - flux) / error, marker=marker, color=color, ls=":", label=name)
left.plot(true_A_V, true_sfr, "k*", ms=13, label="truth"); left.legend(loc="upper left")
left.set(xlabel=r"$A_V$ [mag]", ylabel=r"log SFR [M$_\odot$ yr$^{-1}$]", xlim=(0.35, 1.5), ylim=(-0.5, 0.7))
right.axhspan(-1, 1, color="0.9"); right.set(xlabel="wavelength [Å]", ylabel=r"(best fit $-$ data) / error", ylim=(-3, 3))
plt.tight_layout();"""),
    (MD, r"""**The stellar mass is safe.** All three fits recover it, because most of the mass is in old stars that are seen in the red bands.

**The star formation rate is not.** The Calzetti fit gives an SFR about twice the true value and an $A_V$ of about 1.4 mag instead of 0.8 mag, with small error bars that exclude
the truth. The dust of the mock has a steeper curve than Calzetti. To redden the UV enough, the fit needs more dust at all wavelengths, and then more star formation to
make up for the lost light.

**The fit does not warn you.** The best $\chi^2$ of the Calzetti fit is about 4 for seven bands and three free parameters, which nobody would question. The residuals
in the right panel do have a pattern with wavelength, but it is about the size of the error bars. A good $\chi^2$ is not a test of the dust law.

**A free slope repairs most of it.** The third fit includes the truth, with an uncertainty as large as that of the Laplace dust model. If you only need the SFR from
broadband photometry, a free slope is a sound choice. What the Laplace dust model adds is the connection to other data. The same parameters
predict the reddening of the nebular lines and the attenuation of each stellar age, so Balmer lines or an inclination can be used in the same fit.

**The larger error bars are the honest ones.** Seven bands cannot separate the amount of dust, the slope and recent star formation. The last line of the table
shows the same for the birth clouds. The posterior of $m_{\rm bc}$ is nearly the prior, so do not report it as a measurement."""),
    (MD, r"""## 8. Using the model in your own code

The dust enters as one array, the transmission at each SSP age and wavelength. In a code that already sums SSPs over age:

1. compute `k = ld.effective_opacity(grains, wavelength, eta, f_C)` on your rest-frame grid,
2. compute `T = ld.transmission_by_age(k, ssp_age, params)`,
3. multiply your SSP spectra by `T` before the sum over age,
4. multiply your nebular lines by `ld.transmission_lines(...)`, which weights the ages by their ionizing photons, and
5. pass the absorbed light, the same sum with `1 - T`, to your dust emission model.

For fixed dust parameters the SED is linear in the mass formed at each age. A non-parametric SFH can then be solved as a linear problem, which is
much faster than sampling every bin.

Before you use it on real data:

- **Wavelengths.** The grain tables cover 0.1 to 3 µm, and the package raises an error outside this range. The SSP table shipped here covers only 1250 Å to 1 µm
  and solar metallicity. Use your own SSPs for a real fit, and do the energy balance on a grid that includes the light below 1250 Å.
- **$A_V$ is a result.** Put your prior on $m_0$, and look at the prior on $A_V$ that this implies before you compare with fits that use $A_V$ directly.
- **`s_old`.** The width for old stars has a floor. At the paper's value of 0.05 it sits on that floor, so its gradient is zero. Keep it fixed.
- **Gradients.** The derivatives of $\ln T$ of a gamma layer with respect to its mean and width are in `dlnT_dtau` and `dlnT_dtheta`. If you replace `numpy` with
  `jax.numpy` in the model, `grad` works, but `jit` fails for $\theta_0/m_0$ and $s_{\rm old}$ because of a Python comparison in `DustParams.R`.

To go further, change `truth` in Section 7 to a young burst, or remove the FUV band, and see which of the three fits still recovers the star formation rate."""),
]


def main() -> str:
    """Write the notebook next to this script."""
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.cells = [nbformat.v4.new_markdown_cell(src) if kind == MD else nbformat.v4.new_code_cell(src) for kind, src in CELLS]
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "01_laplace_dust_tutorial.ipynb")
    nbformat.write(nb, path)
    print(f"wrote {path}")
    return path


if __name__ == "__main__":
    main()
