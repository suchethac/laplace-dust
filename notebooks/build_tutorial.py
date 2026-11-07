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
by step, in the order of Sections 2 and 3 of the paper, and ends with the ten lines you need to put it into your own SED code.

**The idea in five lines**

1. Stars of age $t$ are seen through a distribution of V-band optical depths $P(\tau_V\,|\,t)$.
2. The fraction of their light that escapes at wavelength $\lambda$ is the Laplace transform of that distribution,
   evaluated at the opacity normalized at V: $T_\lambda(t) = \langle e^{-\hat\kappa_\lambda \tau_V}\rangle$.
   A gamma distribution of columns gives the closed form $(1+\theta\hat\kappa)^{-\langle\tau_V\rangle/\theta}$.
3. Independent dust layers multiply (birth cloud $\times$ diffuse dust); an unobscured fraction $f_u$ is a spike at $\tau_V=0$.
4. The galaxy SED is the sum over stellar ages weighted by the star formation history, so it stays linear in the SFH,
   and $A_V$ is an outcome of the geometry rather than a parameter.
5. Scattering enters through an effective opacity $\kappa_\lambda(1-\omega_\lambda)^\eta$, with $\eta=1$ for orientation-averaged light.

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
    (MD, r"""## 5. The unobscured fraction caps the attenuation

A fraction $f_u$ of the light that sees no dust always escapes, so the attenuation can never exceed
$-2.5\log_{10}f_u$, whatever the geometry of the obscured light.  With the fiducial $f_u=0.13$ the cap is 2.2 mag: a
thicker diffuse column removes the obscured light first, which flattens the galaxy attenuation curve."""),
    (CODE, """f_u = 0.13
for tau_mean in (0.3, 1.0, 3.0, 10.0):
    plt.plot(inv_lam, ld.attenuation(ld.gamma_unobscured(k_ext, tau_mean, 0.1, f_u)), label=rf"$\\langle\\tau_V\\rangle={tau_mean}$")
plt.axhline(-2.5 * np.log10(f_u), color="k", ls="--", label=rf"cap $-2.5\\log_{{10}} f_u$ for $f_u={f_u}$")
plt.xlabel(r"$1/\\lambda$ [$\\mu$m$^{-1}$]"); plt.ylabel(r"$A_\\lambda$ [mag]"); plt.legend();"""),
    (MD, r"""## 6. Scattering as an effective opacity

Light scattered into the line of sight is restored by changing only the opacity that enters the transform:
$\hat\kappa^{\rm eff}_\lambda = \kappa_\lambda(1-\omega_\lambda)^\eta / [\kappa_V(1-\omega_V)^\eta]$, with $\omega$ the
albedo.  $\eta=0$ is the extinction curve (all scattered light lost, as toward one star), $\eta=1$ the absorption
opacity (all scattered light escapes), and $\eta=1$ is adopted for orientation-averaged light.  Because the albedo
falls into the UV, raising $\eta$ steepens the UV."""),
    (CODE, """for eta in (0.0, 0.5, 1.0):
    plt.plot(inv_lam, ld.effective_opacity(mw, lam, eta=eta, f_C=1.0), label=rf"$\\eta={eta}$")
plt.plot(inv_lam, ld.effective_opacity(mw, lam, eta=1.0, f_C=0.34), "--", label=r"$\\eta=1$, fiducial grains ($f_C=0.34$)")
plt.xlabel(r"$1/\\lambda$ [$\\mu$m$^{-1}$]"); plt.ylabel(r"$\\hat\\kappa^{\\rm eff}_\\lambda$"); plt.legend()
plt.title("The effective extinction curve; $f_C$ scales the small carbonaceous grains (the 2175 A bump)");"""),
    (MD, r"""## 7. The fiducial model: diffuse dust for all stars, birth clouds for the young ones

Every star sees the diffuse dust, $T_d = f_u + (1-f_u)(1+\theta_d\hat\kappa)^{-\langle\tau_V\rangle_d/\theta_d}$, and
stars younger than $t_{\rm bc}=10$ Myr also sit inside their birth clouds,
$T_{\rm bc} = (1+\theta_{\rm bc}\hat\kappa)^{-\langle\tau_V\rangle_{\rm bc}/\theta_{\rm bc}}$.  The two columns are
independent, so the transmissions multiply.  The fiducial values (calibrated on the Kriek & Conroy 2013 stacks) are the
defaults of `DustParams`; the suggested prior ranges are in `PRIOR_SUPPORT`."""),
    (CODE, """p = ld.FIDUCIAL
print(p)
k_eff = ld.effective_opacity(mw, grid.wavelength_A, eta=p.eta, f_C=p.f_C)        # the fiducial grains on the full grid
ages = np.array([3e6, 3e7])                                                          # one young and one old age
T_by_age = ld.transmission_by_age(k_eff, ages, p)                                    # (2, n_wavelength)
plt.plot(1e4 / lam, T_by_age[0, :140], label="3 Myr: diffuse dust and birth cloud")
plt.plot(1e4 / lam, T_by_age[1, :140], label="30 Myr: diffuse dust only")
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
plt.plot(inv_lam, s.curve, "k", label="galaxy, fiducial model, 1 Gyr constant SFH")
plt.plot(inv_lam, k_eff[:140], color="gray", lw=0.8, label=r"effective extinction curve ($\\eta=1$)")
for tau_d in (0.3, 2.0):                                                       # the diffuse column changes the slope most
    s2 = ld.summarize(k_eff, grid, ssp, w, p.replace(tau_d=tau_d))
    plt.plot(inv_lam, s2.curve, "--", label=rf"$\\langle\\tau_V\\rangle_d={tau_d}$: $A_V={s2.A_V:.2f}$, $S={s2.S:.1f}$")
plt.xlabel(r"$1/\\lambda$ [$\\mu$m$^{-1}$]"); plt.ylabel(r"$A_\\lambda / A_V$"); plt.legend();"""),
    (MD, r"""The small-scale features (Balmer limit, 4000 A break, absorption lines) are real: the share of the light that
comes from the more attenuated young stars changes across every stellar feature.  This is age-selective attenuation, and
it is why a galaxy attenuation curve can be steeper than the opacity curve that enters the transform."""),
    (MD, r"""## 9. Ten lines for your own SED code

Most SED codes already treat young and old stars separately for a Charlot & Fall type model, so the fiducial model
slots in directly: evaluate $T_d$ for all stars and $T_{\rm bc}$ for the young stars and their nebular lines on your
wavelength grid, and feed the absorbed fraction $1-T$ of each component to your dust emission model.  The dust
parameters of the paper replace the amplitude, slope, bump strength and birth-cloud optical depth of an empirical
attenuation curve."""),
    (CODE, """from laplace_dust import load_wd01, effective_opacity, FIDUCIAL, transmission_by_age

wavelength_A, ssp_age_yr, L_ssp, mass_formed = ssp.wavelength_A, ssp.age_yr, ssp.L_lambda, w    # your grid, ages, SSPs and SFH weights
grains = load_wd01("MW")                                                                        # or any model with tabulated opacity and albedo
k = effective_opacity(grains, wavelength_A, eta=FIDUCIAL.eta, f_C=FIDUCIAL.f_C)                  # opacity normalized at V, eq:eta
T = transmission_by_age(k, ssp_age_yr, FIDUCIAL)                                                 # (n_age, n_lambda): T_d T_bc below t_bc, T_d above
L_observed = (mass_formed[:, None] * L_ssp * T).sum(axis=0)                                      # the attenuated SED, linear in the SFH
L_absorbed = (mass_formed[:, None] * L_ssp * (1 - T)).sum(axis=0)                                # what the dust absorbs, for a dust emission model
print(f"A_V = {-2.5 * np.log10(L_observed / (mass_formed[:, None] * L_ssp).sum(axis=0))[grid.index['V']]:.2f} mag")"""),
    (MD, r"""The functions use only `exp`, `log1p`, powers and sums, so porting them to `jax.numpy` for automatic
differentiation is a matter of replacing `np` with `jax.numpy` (the gradients of $\ln T$ with respect to
$\langle\tau_V\rangle$ and $\theta$ are also closed forms, `dlnT_dtau` and `dlnT_dtheta`).  The production
implementation for SED inference is in the `tengri` code.

## 10. Where the paper's figures come from

`figures/make_all.sh` recomputes Figures 1-4, 12 and 14 with this package and redraws all 14 figures of the paper from
the shipped data; `figures/README.md` lists what each one needs."""),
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
