"""Build notebooks/01_laplace_dust_tutorial.ipynb from the cells below (so the content is reviewable as plain text).

Run:  python3 build_tutorial.py            (writes the notebook)
      jupyter nbconvert --to notebook --execute --inplace 01_laplace_dust_tutorial.ipynb   (runs it)
"""
import os

import nbformat

MD, CODE = "markdown", "code"
CELLS = [
    (MD, r"""# Galaxy dust attenuation as a Laplace transform

A tutorial for *A Laplace-Transform Formulation of Galaxy Dust Attenuation* (Cooray, ApJ).  It builds the model step
by step, in the order of the paper's formulation, and ends with the ten lines you need to put it into your own SED code.

**The idea in five lines**

1. Stars of age $t$ are seen through a distribution of V-band optical depths $P(\tau_V\,|\,t)$.
2. The fraction of their light that escapes at wavelength $\lambda$ is the Laplace transform of that distribution,
   evaluated at the opacity normalized at V: $T_\lambda(t) = \langle e^{-\hat\kappa_\lambda \tau_V}\rangle$.
   A gamma distribution of columns gives the closed form $(1+\theta\hat\kappa)^{-\langle\tau_V\rangle/\theta}$.
3. In the paper's model the columns at each stellar age are gamma distributed. The diffuse dust has a mean $m(t)$ that falls
   with age and a width $\theta(t)$ that grows from the youngest to the old stars; the birth clouds are a second, independent
   gamma layer.
4. The galaxy SED is the sum over stellar ages weighted by the star formation history, so it stays linear in the SFH,
   and $A_V$ is an outcome of the geometry rather than a parameter.
5. Scattering enters through an effective opacity $\kappa_\lambda(1-\omega_\lambda)^\eta$; the fit gives $\eta=0.50$.

Only `numpy` and `matplotlib` are needed; everything else is in the `laplace_dust` package of this repository."""),
    (CODE, """import numpy as np
import matplotlib.pyplot as plt

import laplace_dust as ld

grid = ld.paper_grid()                 # the paper's wavelength grid: 140 points 1250-10000 A, then six landmarks (V, B, Hb, Ha, 1500, 2175)
lam = grid.curve                       # the 140-point attenuation-curve part
inv_lam = 1e4 / lam                    # 1/lambda in 1/micron, the usual x axis of attenuation curves
mw = ld.load_wd01("MW")                # the WD01 Milky Way grain model, population by population
plt.rcParams.update({"figure.dpi": 110, "font.size": 10})"""),
    (MD, r"""## 1. One sightline: attenuation equals extinction

Light from one star behind a column of V-band optical depth $\tau_V$ is dimmed by $e^{-\hat\kappa_\lambda\tau_V}$, where
$\hat\kappa_\lambda = \kappa_\lambda/\kappa_V$ is the grain opacity normalized at 5500 A, so $\tau_\lambda = \hat\kappa_\lambda\tau_V$.
The attenuation curve of a single sightline is the extinction curve itself."""),
    (CODE, """k_ext = ld.extinction_curve(mw, lam)              # kappa_lambda / kappa_V with scattered light counted as lost (eta = 0)
plt.plot(inv_lam, k_ext, color="k")
plt.xlabel(r"$1/\\lambda$ [$\\mu$m$^{-1}$]"); plt.ylabel(r"$\\hat\\kappa_\\lambda = \\kappa_\\lambda/\\kappa_V$")
plt.title("WD01 MW extinction curve: the attenuation curve of one sightline");"""),
    (MD, r"""## 2. Many sightlines: the light-weighted mean transmission

A galaxy contains many stars behind different columns.  What is observed is the sum of their dimmed light,
$L^{\rm obs}_\lambda = \sum_i L_{\lambda,i}\, e^{-\hat\kappa_\lambda\tau_{V,i}}$, so the galaxy transmits the *mean of the
transmissions*, not the transmission of the mean column.  The paper's worked example: half the light behind
$\tau_V=0.1$ and half behind $\tau_V=3$."""),
    (CODE, """tau = np.array([0.1, 3.0])                       # the two columns
weight = np.array([0.5, 0.5])                    # each carries half the light
k = np.array([1.0, 3.0])                         # the opacity at V and in the far-UV
T = ld.laplace_numeric(k, tau, weight)           # the light-weighted mean of exp(-k tau)
A = ld.attenuation(T)                            # in magnitudes
print(f"T_V = {T[0]:.2f}  ->  A_V = {A[0]:.2f} mag;   A_FUV = {A[1]:.2f} mag;   A_FUV/A_V = {A[1]/A[0]:.2f} (a single sightline would give 3)")
assert abs(A[0] - 0.80) < 0.01 and abs(A[1] / A[0] - 1.34) < 0.01   # the numbers quoted in the paper"""),
    (MD, r"""The far-UV sees only the thin sightline (the thick one transmits $e^{-9}$ there), so the spread of columns makes the
attenuation curve *grayer* than the extinction curve.  This is the whole mechanism of the paper."""),
    (MD, r"""## 3. The Laplace transform

For a distribution $P(\tau_V)$ of columns the mean transmission is
$T(\hat\kappa) = \int_0^\infty P(\tau_V)\,e^{-\hat\kappa\tau_V}\,d\tau_V$: the Laplace transform of $P$, evaluated at
the opacity.  A galaxy SED reads this transform from the near-infrared ($\hat\kappa\approx0.1$) to the far-UV
($\hat\kappa\approx3$, or 6 with scattering).  Any sampled distribution, a histogram or star particles, goes through
`laplace_numeric`; the usual analytic families have closed forms in `laplace_dust.families`."""),
    (CODE, """T_two = ld.laplace_numeric(k_ext, tau, weight)   # the two-column example at every wavelength
plt.plot(inv_lam, k_ext, "k:", label="extinction curve (one sightline)")
plt.plot(inv_lam, ld.attenuation(T_two) / ld.attenuation(T_two)[np.argmin(abs(lam - 5500))], label="half at 0.1, half at 3")
plt.xlabel(r"$1/\\lambda$ [$\\mu$m$^{-1}$]"); plt.ylabel(r"$A_\\lambda / A_V$"); plt.legend();"""),
    (MD, r"""## 4. The gamma family: a mean column and a clumpiness

The paper describes the obscured light with a gamma distribution of columns, because its transform is the closed form
$T = (1+\theta\hat\kappa)^{-\langle\tau_V\rangle/\theta}$ with closed-form gradients.  Its parameters are the mean column
$\langle\tau_V\rangle$ and the clumpiness $\theta = {\rm Var}(\tau_V)/\langle\tau_V\rangle$: $\theta\to0$ is a uniform
screen, $\theta=\langle\tau_V\rangle$ is an exponential distribution, and larger $\theta$ buries a few stars behind thick
columns while most sightlines are thin."""),
    (CODE, """for theta in (0.01, 0.1, 1.0, 10.0):
    T_gamma = ld.gamma(k_ext, 1.0, theta)                        # mean column 1, clumpiness theta
    A_gamma = ld.attenuation(T_gamma)
    plt.plot(inv_lam, A_gamma / A_gamma[np.argmin(abs(lam - 5500))], label=rf"gamma, $\\theta={theta}$")
plt.plot(inv_lam, k_ext, "k:", label="uniform screen")
plt.xlabel(r"$1/\\lambda$ [$\\mu$m$^{-1}$]"); plt.ylabel(r"$A_\\lambda / A_V$"); plt.legend()
plt.title("A wider distribution of columns gives a grayer attenuation curve");"""),
    (MD, r"""## 5. The model of the paper: two gamma layers at each stellar age

Stars of age $t$ see two independent gamma layers, so their transmission is the product
$T(\hat\kappa,t) = (1+\theta(t)\hat\kappa)^{-m(t)/\theta(t)}\,(1+\theta_{\rm bc}\hat\kappa)^{-m_{\rm bc}e^{-t/10\,{\rm Myr}}/\theta_{\rm bc}}$.
The diffuse dust has a mean column that falls with age as a power law, $m(t) = m_0\,(t/1\,{\rm Gyr})^{-\beta_{\rm age}}$, and
a width that rises from $\theta_0$ for the youngest stars to $\theta_0 R$ for old stars over about 1 Gyr,
$\theta(t) = \theta_0\,[1 + (R-1)(1-e^{-t/1\,{\rm Gyr}})]$, with $\theta_0 = m_0\,(\theta_0/m_0)$ and
$R = s_{\rm old}^2/(\theta_0/m_0)$; $s_{\rm old}$ is the relative scatter (standard deviation over mean) of the old-star
columns.  $R$ has a floor of 0.01, and the paper fixes $s_{\rm old} = 0.05$, so the old-star width sits on that floor (the old stars see a nearly uniform screen).  The birth clouds have a mean $m_{\rm bc}e^{-t/10\,{\rm Myr}}$ and a constant clump depth $\theta_{\rm bc}$, so they
dim only the youngest stars.  The joint fit of the paper gives the defaults of `DustParams`; the priors are in `PRIOR_SUPPORT`."""),
    (CODE, """p = ld.FIDUCIAL
print(p)
age = np.geomspace(1e5, 1.4e10, 300)                                                    # stellar ages in years
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
ax[0].loglog(age, ld.mean_column(age, p), "k"); ax[0].set_ylabel(r"mean diffuse column $m(t)$")    # falls with age; birth clouds are a separate layer
ax[1].loglog(age, ld.column_width(age, p) / ld.mean_column(age, p), "k")                  # theta / m: the relative spread of the columns
ax[1].set_ylabel(r"$\\theta(t)/m(t)$")
for a in ax: a.set_xlabel("stellar age [yr]")
plt.tight_layout();"""),
    (MD, r"""## 6. Scattering as an effective opacity

Light scattered into the line of sight is restored by changing only the opacity that enters the transform:
$\hat\kappa^{\rm eff}_\lambda = \kappa_\lambda(1-\omega_\lambda)^\eta / [\kappa_V(1-\omega_V)^\eta]$, with $\omega$ the
albedo.  $\eta=0$ is the extinction curve (all scattered light lost, as toward one star), $\eta=1$ the absorption
opacity (all scattered light escapes); the joint fit gives $\eta=0.50$, midway between the two.  Because the albedo falls into the UV, raising $\eta$ steepens the UV."""),
    (CODE, """for eta in (0.0, 0.5, 1.0):
    plt.plot(inv_lam, ld.effective_opacity(mw, lam, eta=eta, f_C=1.0), label=rf"$\\eta={eta}$")
plt.plot(inv_lam, ld.effective_opacity(mw, lam, eta=p.eta, f_C=p.f_C), "--", label=rf"fitted grains ($\\eta={p.eta}$, $f_C={p.f_C}$)")
plt.xlabel(r"$1/\\lambda$ [$\\mu$m$^{-1}$]"); plt.ylabel(r"$\\hat\\kappa^{\\rm eff}_\\lambda$"); plt.legend()
plt.title("The effective extinction curve; $f_C$ scales the small carbonaceous grains (the 2175 A bump)");"""),
    (MD, r"""## 7. Transmission by age

The young stars sit behind the birth clouds and the clumpy diffuse columns, the old stars behind a nearly uniform screen.  `transmission_by_age` evaluates $T(\hat\kappa,t)$ for every age at once."""),
    (CODE, """k_eff = ld.effective_opacity(mw, grid.wavelength_A, eta=p.eta, f_C=p.f_C)        # the fitted grains on the full grid
ages = np.array([3e6, 3e7, 3e8, 3e9])                                                # four stellar ages in years
T_by_age = ld.transmission_by_age(k_eff, ages, p)                                    # (4, n_wavelength)
for t, T_t in zip(ages, T_by_age):
    plt.plot(inv_lam, T_t[:140], label=f"{t / 1e6:g} Myr")
plt.xlabel(r"$1/\\lambda$ [$\\mu$m$^{-1}$]"); plt.ylabel(r"transmission $T_\\lambda$"); plt.legend();"""),
    (MD, r"""## 8. The galaxy attenuation curve, and $A_V$ as an outcome

The observed SED is $L^{\rm obs}_\lambda = \sum_t w_t\,L_\lambda(t)\,T_\lambda(t)$ with $w_t=\psi(t)\,\Delta t$ the mass
formed in each age bin, so the SED is linear in the SFH.  The galaxy attenuation curve is
$A_\lambda = -2.5\log_{10}(L^{\rm obs}_\lambda/L^{\rm int}_\lambda)$, and $A_V$ follows from the geometry and the SFH.
The package ships the solar-metallicity MIST+C3K SSP spectra on the paper grid."""),
    (CODE, """ssp = ld.load_ssp()                                                             # 107 ages x 146 wavelengths, Lsun/A per Msun formed
w = ld.sfh_weights(ssp.age_yr, ld.sfh_constant(ssp.age_yr, 1e9))               # a constant SFR over the last 1 Gyr
s = ld.summarize(k_eff, grid, ssp, w, p)                                        # the galaxy attenuation curve and its summary
print(f"A_V = {s.A_V:.2f} mag,  S = A_1500/A_V = {s.S:.2f},  E(B-V)_nebular / E(B-V)_stellar = {s.ebv_ratio:.2f}")
plt.plot(inv_lam, s.curve, "k", label="galaxy, fitted model, 1 Gyr constant SFH")
plt.plot(inv_lam, k_eff[:140], color="gray", lw=0.8, label="effective extinction curve")
for change in (dict(beta_age=0.0), dict(beta_age=0.3), dict(s_old=0.5)):          # the age slope and the old-star spread
    s2 = ld.summarize(k_eff, grid, ssp, w, p.replace(**change))
    name = ", ".join(f"{key}={value}" for key, value in change.items())
    plt.plot(inv_lam, s2.curve, "--", label=rf"{name}: $A_V={s2.A_V:.2f}$, $S={s2.S:.1f}$")
plt.xlabel(r"$1/\\lambda$ [$\\mu$m$^{-1}$]"); plt.ylabel(r"$A_\\lambda / A_V$"); plt.legend();"""),
    (MD, r"""The small-scale features (Balmer limit, 4000 A break, absorption lines) are real: the share of the light that
comes from the more attenuated young stars changes across every stellar feature.  This is age-selective attenuation, and
it is why a galaxy attenuation curve can be steeper than the opacity curve that enters the transform."""),
    (MD, r"""## 9. Ten lines for your own SED code

SED codes already sum SSPs over age, so the model slots in directly: evaluate $T(\hat\kappa,t)$ at your SSP ages on your
wavelength grid, multiply each SSP by it, and feed the absorbed light $1-T$ to your dust emission model.  Nebular lines see the
transmission weighted by the ionizing photons (`transmission_lines`).  The dust parameters of the paper replace the
amplitude, slope, bump strength and birth-cloud optical depth of empirical attenuation curves."""),
    (CODE, """from laplace_dust import load_wd01, effective_opacity, FIDUCIAL, transmission_by_age

wavelength_A, ssp_age_yr, L_ssp, mass_formed = ssp.wavelength_A, ssp.age_yr, ssp.L_lambda, w    # your grid, ages, SSPs and SFH weights
grains = load_wd01("MW")                                                                        # or any model with tabulated opacity and albedo
k = effective_opacity(grains, wavelength_A, eta=FIDUCIAL.eta, f_C=FIDUCIAL.f_C)                  # opacity normalized at V, eq:eta
T = transmission_by_age(k, ssp_age_yr, FIDUCIAL)                                                 # (n_age, n_lambda): one gamma transform per age
L_observed = (mass_formed[:, None] * L_ssp * T).sum(axis=0)                                      # the attenuated SED, linear in the SFH
L_absorbed = (mass_formed[:, None] * L_ssp * (1 - T)).sum(axis=0)                                # what the dust absorbs, for a dust emission model
print(f"A_V = {-2.5 * np.log10(L_observed / (mass_formed[:, None] * L_ssp).sum(axis=0))[grid.index['V']]:.2f} mag")"""),
    (MD, r"""The functions use only `exp`, `log1p`, powers and sums, so porting them to `jax.numpy` for automatic
differentiation is a matter of replacing `np` with `jax.numpy` (the gradients of $\ln T$ with respect to the mean
column and the width are also closed forms, `dlnT_dtau` and `dlnT_dtheta`).  The production
implementation for SED inference is in the `tengri` code.

## 10. Where the paper's figures come from

`figures/make_all.sh` redraws the figures of the paper from the shipped data and recomputes the ones that need only this
package; `figures/README.md` lists what each one needs."""),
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
