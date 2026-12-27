"""Build notebooks/01_laplace_dust_tutorial.ipynb from the cells below (so the content is reviewable as plain text).

Run:  python3 build_tutorial.py            (writes the notebook)
      jupyter nbconvert --to notebook --execute --inplace 01_laplace_dust_tutorial.ipynb   (runs it)
"""
import os

import nbformat

MD, CODE = "markdown", "code"
CELLS = [
    (MD, r"""# Galaxy dust attenuation as a Laplace transform

This tutorial builds the model of *A Laplace-Transform Formulation of Galaxy Dust Attenuation* (Cooray, ApJ) step by
step, in the order of the paper.  It uses only `numpy` and `matplotlib`, and the `laplace_dust` package of this repository.

The model in brief.  Stars of age $t$ are seen through a distribution of V-band optical depths $P(\tau_V\,|\,t)$.  The
fraction of their light that escapes at wavelength $\lambda$ is the Laplace transform of that distribution, evaluated at
the opacity normalized at V, $T_\lambda(t) = \langle e^{-\hat\kappa_\lambda \tau_V}\rangle$.  The galaxy is the sum of its
ages, weighted by the star formation history."""),
    (CODE, """import numpy as np
import matplotlib.pyplot as plt

import laplace_dust as ld

grid = ld.paper_grid()                 # the paper's wavelength grid: 140 points from 1250 to 10000 A, then six landmarks (V, B, Hb, Ha, 1500, 2175 A)
lam = grid.curve                       # the 140-point part of the grid used for attenuation curves
inv_lam = 1e4 / lam                    # 1/lambda in 1/micron, the usual x axis of attenuation curves
mw = ld.load_wd01("MW")                # the WD01 Milky Way grain model, population by population
plt.rcParams.update({"figure.dpi": 110, "font.size": 10})"""),
    (MD, r"""## 1. One sightline: attenuation equals extinction

Light from one star behind a column of V-band optical depth $\tau_V$ is dimmed by $e^{-\hat\kappa_\lambda\tau_V}$, where
$\hat\kappa_\lambda = \kappa_\lambda/\kappa_V$ is the grain opacity normalized at 5500 A, so $\tau_\lambda = \hat\kappa_\lambda\tau_V$.
For one sightline the attenuation curve is the extinction curve itself."""),
    (CODE, """k_ext = ld.extinction_curve(mw, lam)              # kappa_lambda / kappa_V, with scattered light counted as lost (eta = 0)
plt.plot(inv_lam, k_ext, color="k")
plt.xlabel(r"$1/\\lambda$ [$\\mu$m$^{-1}$]"); plt.ylabel(r"$\\hat\\kappa_\\lambda = \\kappa_\\lambda/\\kappa_V$")
plt.title("WD01 MW extinction curve: the attenuation curve of one sightline");"""),
    (MD, r"""## 2. Many sightlines: the mean of the transmissions

A galaxy has many stars behind different columns.  The observed light is the sum of their dimmed light,
$L^{\rm obs}_\lambda = \sum_i L_{\lambda,i}\, e^{-\hat\kappa_\lambda\tau_{V,i}}$.  The galaxy therefore transmits the mean of the
transmissions, not the transmission of the mean column.  Example: half the light behind $\tau_V=0.1$ and half behind $\tau_V=3$."""),
    (CODE, """tau = np.array([0.1, 3.0])                       # the two columns
weight = np.array([0.5, 0.5])                    # each carries half the light
k = np.array([1.0, 3.0])                         # the opacity at V and in the far-UV
T = ld.laplace_numeric(k, tau, weight)           # the light-weighted mean of exp(-k tau)
A = ld.attenuation(T)                            # in magnitudes
print(f"T_V = {T[0]:.2f}  ->  A_V = {A[0]:.2f} mag;   A_FUV = {A[1]:.2f} mag;   A_FUV/A_V = {A[1]/A[0]:.2f} (one sightline gives 3)")
assert abs(A[0] - 0.80) < 0.01 and abs(A[1] / A[0] - 1.34) < 0.01   # the numbers quoted in the paper"""),
    (MD, r"""The far-UV is transmitted almost only by the thin sightline (the thick one transmits about $e^{-9}$ there), so the spread
of columns makes the attenuation curve flatter, or grayer, than the extinction curve."""),
    (MD, r"""## 3. The Laplace transform

For a distribution $P(\tau_V)$ of columns the mean transmission is
$T(\hat\kappa) = \int_0^\infty P(\tau_V)\,e^{-\hat\kappa\tau_V}\,d\tau_V$, the Laplace transform of $P$ at the opacity.
A galaxy SED samples this transform from the near-infrared ($\hat\kappa\approx0.1$) to the far-UV ($\hat\kappa\approx3$, or about 6
with scattering).  A sampled distribution, a histogram or a set of star particles, goes through `laplace_numeric`.  The
analytic families have closed forms in `laplace_dust.families`."""),
    (CODE, """T_two = ld.laplace_numeric(k_ext, tau, weight)   # the two-column example at every wavelength
plt.plot(inv_lam, k_ext, "k:", label="extinction curve (one sightline)")
plt.plot(inv_lam, ld.attenuation(T_two) / ld.attenuation(T_two)[np.argmin(abs(lam - 5500))], label="half at 0.1, half at 3")
plt.xlabel(r"$1/\\lambda$ [$\\mu$m$^{-1}$]"); plt.ylabel(r"$A_\\lambda / A_V$"); plt.legend();"""),
    (MD, r"""## 4. The gamma family: a mean column and a clumpiness

The obscured light is described by a gamma distribution of columns, whose transform has the closed form
$T = (1+\theta\hat\kappa)^{-\langle\tau_V\rangle/\theta}$.  Its two parameters are the mean column $\langle\tau_V\rangle$ and the
clumpiness $\theta = {\rm Var}(\tau_V)/\langle\tau_V\rangle$.  As $\theta\to0$ the distribution is a uniform screen.  For $\theta$
equal to the mean column it is an exponential distribution.  Larger $\theta$ puts a few stars behind thick columns while most
sightlines are thin."""),
    (CODE, """for theta in (0.01, 0.1, 1.0, 10.0):
    T_gamma = ld.gamma(k_ext, 1.0, theta)                        # mean column 1, clumpiness theta
    A_gamma = ld.attenuation(T_gamma)
    plt.plot(inv_lam, A_gamma / A_gamma[np.argmin(abs(lam - 5500))], label=rf"gamma, $\\theta={theta}$")
plt.plot(inv_lam, k_ext, "k:", label="uniform screen")
plt.xlabel(r"$1/\\lambda$ [$\\mu$m$^{-1}$]"); plt.ylabel(r"$A_\\lambda / A_V$"); plt.legend()
plt.title("A wider spread of columns gives a flatter attenuation curve");"""),
    (MD, r"""## 5. The model: two gamma layers at each stellar age

Stars of age $t$ see two independent gamma layers, and their transmission is the product
$T(\hat\kappa,t) = (1+\theta(t)\hat\kappa)^{-m(t)/\theta(t)}\,(1+\theta_{\rm bc}\hat\kappa)^{-m_{\rm bc}e^{-t/10\,{\rm Myr}}/\theta_{\rm bc}}$.

The diffuse dust has a mean column that falls with age as a power law, $m(t) = m_0\,(t/1\,{\rm Gyr})^{-\beta_{\rm age}}$.  Its width
changes in one transition over about 1 Gyr, from $\theta_0$ for the youngest stars to $\theta_0 R$ for the old ones:
$\theta(t) = \theta_0\,[1 + (R-1)(1-e^{-t/1\,{\rm Gyr}})]$, with $\theta_0 = m_0\,(\theta_0/m_0)$ and $R = s_{\rm old}^2/(\theta_0/m_0)$.  Here
$s_{\rm old}$ is the relative scatter (standard deviation over mean) of the old-star columns.  The paper fixes $s_{\rm old} = 0.05$.
That value gives a width far smaller than $\theta_0$ for the old stars, so their diffuse dust is nearly a uniform screen.  $R$ is
floored at 0.01.

The birth clouds have a mean column $m_{\rm bc}e^{-t/10\,{\rm Myr}}$ and a clump depth $\theta_{\rm bc}$ that does not depend on age,
so they dim only the youngest stars.  The defaults of `DustParams` are the fitted values of the paper, and the priors are in
`PRIOR_SUPPORT`."""),
    (CODE, """p = ld.FIDUCIAL
print(p)
age = np.geomspace(1e5, 1.4e10, 300)                                                    # stellar ages in years
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
ax[0].loglog(age, ld.mean_column(age, p), "k"); ax[0].set_ylabel(r"mean diffuse column $m(t)$")
ax[1].loglog(age, ld.column_width(age, p) / ld.mean_column(age, p), "k")                  # theta / m: the relative spread of the columns
ax[1].set_ylabel(r"$\\theta(t)/m(t)$")
for a in ax: a.set_xlabel("stellar age [yr]")
plt.tight_layout();"""),
    (MD, r"""## 6. Scattering as an effective opacity

Scattered light is restored by changing the opacity that enters the transform:
$\hat\kappa^{\rm eff}_\lambda = \kappa_\lambda(1-\omega_\lambda)^\eta / [\kappa_V(1-\omega_V)^\eta]$, where $\omega$ is the albedo.
$\eta=0$ gives the extinction curve, in which all scattered light is lost.  $\eta=1$ gives the absorption opacity, in which all
scattered light escapes.  The paper's joint inference gives $\eta=0.50$.  The albedo falls toward the UV, so raising $\eta$
steepens the attenuation curve there."""),
    (CODE, """for eta in (0.0, 0.5, 1.0):
    plt.plot(inv_lam, ld.effective_opacity(mw, lam, eta=eta, f_C=1.0), label=rf"$\\eta={eta}$")
plt.plot(inv_lam, ld.effective_opacity(mw, lam, eta=p.eta, f_C=p.f_C), "--", label=rf"fitted grains ($\\eta={p.eta}$, $f_C={p.f_C}$)")
plt.xlabel(r"$1/\\lambda$ [$\\mu$m$^{-1}$]"); plt.ylabel(r"$\\hat\\kappa^{\\rm eff}_\\lambda$"); plt.legend()
plt.title("Effective extinction curve; $f_C$ scales the small carbonaceous grains (the 2175 A bump)");"""),
    (MD, r"""## 7. Transmission by age

The young stars are behind their birth clouds and the clumpy diffuse columns.  The old stars are behind a nearly uniform screen.
`transmission_by_age` evaluates $T(\hat\kappa,t)$ for every age at once."""),
    (CODE, """k_eff = ld.effective_opacity(mw, grid.wavelength_A, eta=p.eta, f_C=p.f_C)        # the fitted grains on the full grid
ages = np.array([3e6, 3e7, 3e8, 3e9])                                                # four stellar ages in years
T_by_age = ld.transmission_by_age(k_eff, ages, p)                                    # shape (4, n_wavelength)
for t, T_t in zip(ages, T_by_age):
    plt.plot(inv_lam, T_t[:140], label=f"{t / 1e6:g} Myr")
plt.xlabel(r"$1/\\lambda$ [$\\mu$m$^{-1}$]"); plt.ylabel(r"transmission $T_\\lambda$"); plt.legend();"""),
    (MD, r"""## 8. The galaxy attenuation curve and $A_V$

The observed SED is $L^{\rm obs}_\lambda = \sum_t w_t\,L_\lambda(t)\,T_\lambda(t)$, where $w_t$ is the mass formed in each age bin.  The
SED is therefore linear in the star formation history.  The galaxy attenuation curve is
$A_\lambda = -2.5\log_{10}(L^{\rm obs}_\lambda/L^{\rm int}_\lambda)$.  $A_V$ is an outcome of the geometry and the star formation
history, not a free parameter.  The package ships solar-metallicity MIST+C3K stellar population spectra on the paper's grid.

The panel below uses a 10 Gyr constant star formation rate, which has stars older than 1 Gyr, and changes the old-star spread.
With the default $s_{\rm old} = 0.05$ the curve is $S = A_{1500}/A_V = 3.90$.  With $s_{\rm old} = 0.5$ it is 3.97, and with
$s_{\rm old} = 1.48$ it is 4.46.

The small bumps and wiggles in the curve follow the stellar spectra, which are sampled at 140 wavelengths rather than smoothed to
an instrument resolution, so the features appear coarsely."""),
    (CODE, """ssp = ld.load_ssp()                                                             # 107 ages x 146 wavelengths, Lsun/A per Msun formed
w = ld.sfh_weights(ssp.age_yr, ld.sfh_constant(ssp.age_yr, 1e10))              # a constant star formation rate over the last 10 Gyr
s = ld.summarize(k_eff, grid, ssp, w, p)                                        # the galaxy attenuation curve and its summary
print(f"A_V = {s.A_V:.2f} mag,  S = A_1500/A_V = {s.S:.2f},  nebular / stellar E(B-V) = {s.ebv_ratio:.2f}")
plt.plot(inv_lam, s.curve, "k", label="galaxy, fitted model, 10 Gyr constant SFH")
plt.plot(inv_lam, k_eff[:140], color="gray", lw=0.8, label="effective extinction curve")
for change in (dict(s_old=0.5), dict(s_old=1.48)):                              # the spread of the old stars
    s2 = ld.summarize(k_eff, grid, ssp, w, p.replace(**change))
    plt.plot(inv_lam, s2.curve, "--", label=rf"$s_{{\\rm old}}={change['s_old']}$: $A_V={s2.A_V:.2f}$, $S={s2.S:.2f}$")
plt.xlabel(r"$1/\\lambda$ [$\\mu$m$^{-1}$]"); plt.ylabel(r"$A_\\lambda / A_V$"); plt.legend();"""),
    (MD, r"""## 9. Your own SED code

The model needs three inputs from your code: the wavelength grid, the SSP spectra with their ages, and the mass formed in
each age bin.  With your own spectra, use `galaxy_attenuation` (the attenuation curve on your grid) or `transmission_by_age` (the
transmission of each age) in place of `load_ssp()`.  `summarize` also needs the landmark indices of `paper_grid`.  Nebular lines
see the transmission weighted by the ionizing photons of each age, `transmission_lines`.  The gradients of $\ln T$ with respect to
the mean column and the width have closed forms (`dlnT_dtau`, `dlnT_dtheta`).

With numpy replaced by `jax.numpy` in the model, `jit` and `grad` work for $m_0$ and $\beta_{\rm age}$.  `jit` fails for
$\theta_0/m_0$ and $s_{\rm old}$, because `DustParams.R` applies a Python comparison and `max` to traced values
(`TracerBoolConversionError`).  The gradient with respect to $s_{\rm old}$ is zero at the paper's $s_{\rm old} = 0.05$, because
$R$ sits on its floor."""),
    (CODE, """wavelength_A, ssp_age_yr, L_ssp, mass_formed = ssp.wavelength_A, ssp.age_yr, ssp.L_lambda, w   # your grid, ages, SSPs, SFH weights
L_lines = ld.transmission_lines(k_eff, ssp_age_yr, ssp.Q_ion, mass_formed, p)                       # nebular transmission, photon-weighted
A_V = ld.galaxy_attenuation(k_eff, ssp_age_yr, L_ssp, mass_formed, p)[grid.index['V']]                # the light-weighted attenuation at V
print(f"nebular transmission at H-alpha: {L_lines[grid.index['Halpha']]:.3f}; continuum transmission at V: {10**(-0.4 * A_V):.3f}")"""),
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
