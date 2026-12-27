# %% [markdown]
r"""
# 2. Fit a spectrum with JAX and BlackJAX

This notebook uses the fiducial model of the `laplace_dust` package in a Bayesian fit. It builds a model function in JAX, makes a mock galaxy with known
parameters, samples the posterior with the NUTS sampler of [BlackJAX](https://github.com/blackjax-devs/blackjax), and shows how well each dust parameter is measured.

The data are a low-resolution spectrum (R ~ 50, close to the NIRSpec prism) and the Hα and Hβ lines. Notebook 3 fits photometry.

```
pip install "laplace-dust[notebooks]"
```
"""
# %%
import os

os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"      # four CPU devices, one per chain; set before importing jax

import blackjax
import corner
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

import laplace_dust as ld
from laplace_dust.ssp import halpha_luminosity

jax.config.update("jax_enable_x64", True)          # 64-bit numbers; JAX uses 32 bits by default
plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "legend.frameon": False})
# %% [markdown]
r"""
## 2.1 The model function

A fit needs one function: parameters in, observables out. There are nine free parameters, two for the stars and seven for the dust. The package functions
accept JAX arrays, so this is the same code as in notebook 1, written inside a function.

The old-star scatter `s_old` stays fixed, as in the paper. The SFH is a delayed exponential that started 10 Gyr ago.
"""
# %%
ssp, grains = ld.load_ssp(), ld.load_wd01("MW")
wavelength = np.geomspace(1270.0, 9800.0, 102)                     # rest frame [A], one pixel per resolution element at R = 50
x_ssp = ssp.smooth_inv_lam_um                                      # the package has the SSP spectra at R ~ 50 on a grid in 1/lambda
L_ssp = np.array([np.interp(1e4 / wavelength, x_ssp, L) for L in ssp.L_lambda_smooth])
L_halpha = halpha_luminosity(ssp)                                  # Halpha luminosity of each SSP, from its ionizing photons
LINES = np.array([6563.0, 4861.0])                                 # Halpha, Hbeta [A]

NAMES = ["log_mass", "log_tau", "log_m0", "beta_age", "log_theta_rel", "log_m_bc", "log_theta_bc", "f_C", "eta"]


def dust_params(q):
    '''The package's DustParams from the sampled parameters.'''
    return ld.FIDUCIAL.replace(
        m0=10 ** q["log_m0"], beta_age=q["beta_age"], theta_rel=10 ** q["log_theta_rel"], m_bc=10 ** q["log_m_bc"],
        theta_bc_rel=10 ** (q["log_theta_bc"] - q["log_m_bc"]), f_C=q["f_C"], eta=q["eta"])


def mass_formed(q):
    '''Mass formed in each SSP age bin.'''
    w = ld.sfh_weights(ssp.age_yr, ld.sfh_delayed(ssp.age_yr, 10e9, 10 ** q["log_tau"]))
    return 10 ** q["log_mass"] * w / w.sum()


def spectrum(q):
    '''The attenuated stellar spectrum [Lsun/A].'''
    p = dust_params(q)
    k = ld.effective_opacity(grains, wavelength, eta=p.eta, f_C=p.f_C)
    return mass_formed(q) @ (L_ssp * ld.transmission_by_age(k, ssp.age_yr, p))


def line_luminosities(q):
    '''The attenuated Halpha and Hbeta luminosities [Lsun], for an intrinsic ratio of 2.86.'''
    p, mass = dust_params(q), mass_formed(q)
    k = ld.effective_opacity(grains, LINES, eta=p.eta, f_C=p.f_C)
    T = ld.transmission_lines(k, ssp.age_yr, ssp.Q_ion, mass, p)
    return (mass * L_halpha).sum() * jnp.array([1.0, 1 / 2.86]) * T
# %% [markdown]
r"""
## 2.2 A mock galaxy

We choose the true parameters, predict the data and add noise: S/N = 30 in each pixel of the spectrum, and 5% on each line.
"""
# %%
fid = ld.FIDUCIAL
truth = {"log_mass": 10.0, "log_tau": 9.6, "log_m0": np.log10(0.8), "beta_age": fid.beta_age, "log_theta_rel": np.log10(fid.theta_rel),
         "log_m_bc": np.log10(fid.m_bc), "log_theta_bc": np.log10(fid.theta_bc), "f_C": 0.3, "eta": fid.eta}

rng = np.random.default_rng(42)
OBSERVABLES = {"spectrum": spectrum, "lines": line_luminosities}
ERRORS = {"spectrum": 1 / 30, "lines": 0.05}                         # relative errors
data, error = {}, {}
for name, function in OBSERVABLES.items():
    true_flux = np.array(function(truth))
    error[name] = ERRORS[name] * true_flux
    data[name] = rng.normal(true_flux, error[name])

fig, ax = plt.subplots(figsize=(7, 3.8))
ax.errorbar(wavelength, wavelength * data["spectrum"], wavelength * error["spectrum"], color="#9ecae1", lw=0.8, label="data")
ax.plot(wavelength, wavelength * spectrum(truth), color="k", lw=1, label="truth")
ax.set(xscale="log", yscale="log", xlabel="rest-frame wavelength [Å]", ylabel=r"$\lambda L_\lambda$ [L$_\odot$]"); ax.legend()
print("Halpha/Hbeta =", round(data["lines"][0] / data["lines"][1], 2), "(2.86 without dust)");
# %% [markdown]
r"""
## 2.3 Priors and posterior

The dust priors are those of the paper, `PRIOR_SUPPORT`, flat between two limits. The one exception is the birth-cloud column. With a single galaxy the data can hardly tell birth clouds
from a steep age slope of the diffuse dust, because both put more dust in front of young stars. The paper measures how much $m_{\rm bc}$ varies from galaxy to galaxy, so here $\log m_{\rm bc}$
has a Gaussian prior with that center and scatter.

NUTS works best without hard edges, so each parameter is sampled as an unbounded
number $u$ and mapped into its range with a sigmoid. The prior in terms of $u$ then includes the derivative of that map.
"""
# %%
limits = {"log_mass": (8.0, 12.0), "log_tau": (8.5, 10.5)}
for name, key in {"log_m0": "m0", "beta_age": "beta_age", "log_theta_rel": "theta_rel", "log_m_bc": "m_bc",
                  "log_theta_bc": "theta_bc", "f_C": "f_C", "eta": "eta"}.items():
    limits[name] = ld.PRIOR_SUPPORT[key][1:]                       # the limits of the "log" parameters are already in log10
low, high = np.array([limits[n] for n in NAMES]).T


def to_params(u):
    '''From the unbounded vector u to a dictionary of parameters.'''
    return dict(zip(NAMES, low + (high - low) * jax.nn.sigmoid(u)))


log_m_bc, scatter = np.log10(ld.POSTERIOR["m_bc"][0]), ld.POSTERIOR["sigma_bc"][0]


def data_residuals(q):
    return jnp.concatenate([(function(q) - data[n]) / error[n] for n, function in OBSERVABLES.items()])


def log_posterior(u):
    q = to_params(u)
    log_prior = jnp.sum(jax.nn.log_sigmoid(u) + jax.nn.log_sigmoid(-u)) - 0.5 * ((q["log_m_bc"] - log_m_bc) / scatter) ** 2
    return log_prior - 0.5 * jnp.sum(data_residuals(q) ** 2)


u_true = np.log((np.array([truth[n] for n in NAMES]) - low) / (high - np.array([truth[n] for n in NAMES])))
value, gradient = jax.jit(jax.value_and_grad(log_posterior))(u_true)
print("log posterior at the truth:", round(float(value), 1))
print("gradient is finite:", bool(jnp.all(jnp.isfinite(gradient))))
# %% [markdown]
r"""
## 2.4 Find the best fit

The parameters are strongly correlated, for example the mass with the amount of dust. A sampler that starts far away and knows nothing about these correlations takes very small
steps. So first find the best fit with a least-squares solver, which needs only seconds with the derivatives from JAX. The Jacobian at the best fit
then gives a linear map from $u$ to new coordinates $z$ in which the posterior is close to round.
"""
# %%
def residuals(u):
    '''Data and prior as one vector of residuals. The flat prior is close to a Gaussian of width 1.8 in u.'''
    q = to_params(u)
    return jnp.concatenate([data_residuals(q), u / 1.8, jnp.array([(q["log_m_bc"] - log_m_bc) / scatter])])


f, jacobian = jax.jit(residuals), jax.jit(jax.jacfwd(residuals))
starts = np.random.default_rng(1).normal(size=(6, len(NAMES)))      # several starts, in case of more than one minimum
fit = min((least_squares(f, u, jac=jacobian) for u in starts), key=lambda fit: fit.cost)
eigenvalues, vectors = np.linalg.eigh(fit.jac.T @ fit.jac)
peak, scales = fit.x, vectors / np.sqrt(eigenvalues)                # u = peak + scales @ z

best = to_params(peak)
print("chi^2 of the data:", round(float(jnp.sum(data_residuals(best) ** 2)), 1), "for", sum(d.size for d in data.values()), "data points")
print("best fit:", {name: round(float(value), 2) for name, value in best.items()})
# %% [markdown]
r"""
## 2.5 Sample with NUTS

BlackJAX tunes the step size and the mass matrix during a warm-up phase, and then draws samples. Four chains run at the same time, each from its own
starting point around the best fit. This cell takes a few minutes on a laptop.
"""
# %%
def log_posterior_z(z):
    return log_posterior(peak + scales @ z)


def run_nuts(key, n_warmup=1000, n_samples=2000, n_chains=4):
    '''Posterior samples of u with shape (chain, sample, parameter), and the number of divergent steps.'''
    def one_chain(key, start):
        key_warmup, key_sample = jax.random.split(key)
        warmup = blackjax.window_adaptation(blackjax.nuts, log_posterior_z, target_acceptance_rate=0.95)
        (state, tuned), _ = warmup.run(key_warmup, start, num_steps=n_warmup)
        step = blackjax.nuts(log_posterior_z, **tuned).step

        def one_step(state, key):
            state, info = step(key, state)
            return state, (peak + scales @ state.position, info.is_divergent)

        _, (samples, divergent) = jax.lax.scan(one_step, state, jax.random.split(key_sample, n_samples))
        return samples, divergent

    key_start, key_run = jax.random.split(key)
    starts = 1.5 * jax.random.normal(key_start, (n_chains, len(NAMES)))
    samples, divergent = jax.pmap(one_chain)(jax.random.split(key_run, n_chains), starts)
    return np.array(samples), int(divergent.sum())


u, n_divergent = run_nuts(jax.random.key(1))
r_hat, ess = blackjax.diagnostics.potential_scale_reduction(u), blackjax.diagnostics.effective_sample_size(u)
print(f"largest R-hat {r_hat.max():.3f}, smallest effective sample size {ess.min():.0f}, divergent steps {n_divergent} of {u[..., 0].size}")
samples = low + (high - low) * np.array(jax.nn.sigmoid(u.reshape(-1, len(NAMES))))
# %% [markdown]
r"""
Check these numbers before looking at any result. R-hat should be close to 1 (below about 1.02), the effective sample size should be a few hundred or more, and there should be few or
no divergent steps.

## 2.6 The corner plot

Blue is the posterior and gray in the histograms is the prior. Black lines mark the true values. The axes span the full range of each dust parameter, so where blue follows gray
the data say little about that parameter.
"""
# %%
LABELS = [r"$\log M$", r"$\log\tau$", r"$\log m_0$", r"$\beta_{\rm age}$", r"$\log\theta_0/m_0$", r"$\log m_{\rm bc}$", r"$\log\theta_{\rm bc}$", r"$f_{\rm C}$", r"$\eta$"]
ranges = [(9.6, 10.4), (9.0, 10.5)] + list(zip(low[2:], high[2:]))     # zoom in on the mass and tau only
prior = rng.uniform(low, high, size=(20000, len(NAMES)))
prior[:, 5] = np.clip(rng.normal(log_m_bc, scatter, 20000), low[5], high[5])                       # log m_bc has the Gaussian prior

fig = corner.corner(samples, labels=LABELS, range=ranges, color="#08306b", bins=30, smooth=1.0, levels=(0.68, 0.95), plot_datapoints=False, plot_density=False,
                    truths=[truth[n] for n in NAMES], truth_color="k", hist_kwargs={"density": True, "lw": 1.5}, label_kwargs={"fontsize": 12}, max_n_ticks=3)
for j, ax in enumerate(np.array(fig.axes).reshape(len(NAMES), -1).diagonal()):
    ax.hist(prior[:, j], bins=30, range=ranges[j], density=True, histtype="stepfilled", color="0.85", zorder=0)
# %%
print(f"{'':15s}{'truth':>8s}{'median':>9s}{'error':>8s}{'error / prior width':>22s}")
for j, name in enumerate(NAMES):
    (a, m, b), (c, d) = np.percentile(samples[:, j], [16, 50, 84]), np.percentile(prior[:, j], [16, 84])
    print(f"{name:15s}{truth[name]:8.2f}{m:9.2f}{(b - a) / 2:8.2f}{(b - a) / (d - c):22.2f}")
# %% [markdown]
r"""
**Well measured:** the mass, the SFH timescale, the amount of diffuse dust $m_0$, and the bump strength $f_{\rm C}$. Their errors are a small fraction of the prior.

**Degenerate:** $\beta_{\rm age}$, $\theta_0/m_0$ and $\eta$ all change the UV slope, and the tilted contours show that they trade off against each other. One galaxy constrains a combination of them, not each one.
To separate them the paper fits many galaxies together.

**Not measured:** $m_{\rm bc}$ returns its prior, and $\theta_{\rm bc}$ is only loosely constrained, even with Hα and Hβ. Do not report values like these as measurements.

It is still right to keep the unconstrained parameters free. Their uncertainty then enters the error bars of the quantities you want, such as those in the next section.
"""
# %% [markdown]
r"""
## 2.7 What the fit tells you about the galaxy

Quantities such as $A_V$, the attenuation curve and the star formation rate are computed from the samples.
"""
# %%
i_V = np.argmin(abs(wavelength - 5500))


@jax.jit
@jax.vmap
def derived(theta):
    q = dict(zip(NAMES, theta))
    p, mass = dust_params(q), mass_formed(q)
    k = ld.effective_opacity(grains, wavelength, eta=p.eta, f_C=p.f_C)
    A = ld.galaxy_attenuation(k, ssp.age_yr, L_ssp, mass, p)
    return {"spectrum": spectrum(q), "curve": A / A[i_V], "A_V": A[i_V], "log SFR": jnp.log10(jnp.where(ssp.age_yr < 1e8, mass, 0).sum() / 1e8)}


true = derived(jnp.array([[truth[n] for n in NAMES]]))
result = derived(samples[::10])
for q in ("A_V", "log SFR"):
    print(f"{q:8s} = {np.median(result[q]):.2f} +- {np.std(result[q]):.2f} (true {true[q][0]:.2f})")

fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4))
inv = 1e4 / wavelength
left.errorbar(wavelength, wavelength * data["spectrum"], wavelength * error["spectrum"], fmt=".", ms=3, lw=0.6, color="0.6", label="data")
for ax, xx, y, y_true in ((left, wavelength, wavelength * result["spectrum"], wavelength * true["spectrum"][0]), (right, inv, result["curve"], true["curve"][0])):
    lo, hi = np.percentile(y, [2.5, 97.5], axis=0)
    ax.fill_between(xx, lo, hi, color="#4292c6", alpha=0.5, lw=0, label="fit, 95%"); ax.plot(xx, y_true, "k", lw=0.8, label="truth")
left.set(xscale="log", yscale="log", xlabel="rest-frame wavelength [Å]", ylabel=r"$\lambda L_\lambda$ [L$_\odot$]"); left.legend(loc="lower right")
right.set(xlabel=r"$1/\lambda$ [$\mu$m$^{-1}$]", ylabel=r"$A_\lambda/A_V$"); right.legend(loc="upper left"); plt.tight_layout();
# %% [markdown]
r"""
## 2.8 For your own data

- Redshift the model wavelengths, and convolve the model to the resolution of your spectrum.
- Replace `L_ssp` with SSPs at the resolution, metallicity and wavelength range you need. The dust functions work at any wavelength from 0.1 to 3 µm.
- The mock was made with the same model that fits it. With real data the errors on the stellar spectra and on the SFH matter as well.
- If you have only photometry, fix the parameters that stay at their prior, or use the posterior of the paper (`load_posterior()`) as your prior.
"""
