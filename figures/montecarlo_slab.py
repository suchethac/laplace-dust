"""Monte Carlo multiple scattering in plane-parallel slabs, and the effective-absorption fits (Appendix on scattering).

Geometries (optical depths are extinction optical depths at V, measured vertically):
  mixed  : emitters uniform in a dust slab of total tau0
  screen : emitters below a dust slab (isotropic, emitting into the upper hemisphere; downward light is lost)
Photons scatter with the Henyey-Greenstein phase function and the albedo and asymmetry parameter of the WD01 MW grains.
The escape fraction per |cos i| bin and angle-averaged, per wavelength, is compared with the model in which scattering
is an effective absorption kappa (1 - omega)^eta.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from laplace_dust.grains import load_wd01, mix

LAMS = np.array([1250, 1500, 1800, 2000, 2175, 2400, 2800, 3500, 4400, 5500, 7000, 9000.0])  # wavelengths [A]
MUB = np.linspace(0, 1, 11)  # the |cos i| bins of the escaping photons
GEOMETRIES = (("mixed", 0.5), ("mixed", 2.0), ("screen", 0.5), ("screen", 1.5))  # geometry, vertical tau_V
I_V = int(np.where(LAMS == 5500)[0][0])  # the V-band entry
I_1500 = int(np.where(LAMS == 1500)[0][0])  # the 1500 A entry


def grain_curves() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """WD01 MW extinction (normalized at V), albedo and asymmetry parameter at LAMS, interpolated in log wavelength."""
    grains = load_wd01("MW")
    ext, albedo, g = mix(grains)  # the published mixture (f_C = 1)
    log_table = np.log(grains["wavelength_um"] * 1e4)  # the table grid in log(Angstrom)
    at = lambda y: np.interp(np.log(LAMS), log_table, y)  # noqa: E731  linear interpolation in log(lambda)
    k_ext = at(ext)
    k_ext = k_ext / k_ext[I_V]  # normalized at V
    return k_ext, at(albedo), at(g)


def henyey_greenstein(g: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw n cosines of the scattering angle from the Henyey-Greenstein phase function."""
    if abs(g) < 1e-3:  # isotropic
        return 2 * rng.random(n) - 1
    s = (1 - g * g) / (1 - g + 2 * g * rng.random(n))  # the standard inversion
    return (1 + g * g - s * s) / (2 * g)


def run(tau0: float, omega: float, g: float, geom: str, rng: np.random.Generator, N: int = 400000):
    """Follow N photons through a slab of optical depth tau0; return the escape fraction per |mu| bin and in total."""
    if geom == "mixed":  # emitters uniform in the slab, isotropic
        z = tau0 * rng.random(N)
        mu = 2 * rng.random(N) - 1
    else:  # screen: start at z = 0 moving upward; the observer is above
        z = np.zeros(N)
        mu = rng.random(N)
    out_mu = []  # the |mu| of every photon that escapes toward the observer
    while z.size:  # until every photon has escaped or been absorbed
        s = -np.log(rng.random(z.size))  # the optical path to the next interaction
        z = z + mu * s  # move
        esc_top = z > tau0  # left through the top face
        esc_bot = z < 0  # left through the bottom face
        if geom == "mixed":  # both faces face an observer
            out_mu.append(np.abs(mu[esc_top | esc_bot]))
        else:  # only the top face does
            out_mu.append(mu[esc_top])
        keep = ~(esc_top | esc_bot)  # the photons still inside
        z, mu = z[keep], mu[keep]
        sc = rng.random(z.size) < omega  # scattered (kept) or absorbed (dropped)
        z, mu = z[sc], mu[sc]
        c = henyey_greenstein(g, z.size, rng)  # the scattering angle
        phi = 2 * np.pi * rng.random(z.size)  # and its azimuth
        mu = np.clip(mu * c + np.sqrt(np.clip(1 - mu * mu, 0, 1)) * np.sqrt(np.clip(1 - c * c, 0, 1)) * np.cos(phi), -1, 1)
    m = np.concatenate(out_mu)
    h, _ = np.histogram(m, MUB)  # escaped photons per |mu| bin
    norm = N * np.diff(MUB)  # isotropic emission puts the fraction dmu into each bin
    return h / norm, m.size / N  # escape fraction per bin (relative to intrinsic), and in total


def simulate(seed: int = 42) -> dict:
    """Run every geometry at every wavelength with one seeded generator (the call order fixes the realization)."""
    rng = np.random.default_rng(seed)
    k_ext, omega, g = grain_curves()
    runs = {}
    for geom, tau0 in GEOMETRIES:
        rows, totals = [], []
        for j in range(LAMS.size):  # the slab is thicker in the UV by the extinction curve
            per_bin, total = run(tau0 * k_ext[j], omega[j], g[j], geom, rng)
            rows.append(per_bin.tolist())
            totals.append(total)
        runs[f"{geom}_{tau0}"] = dict(perbin=rows, total=totals)
    return dict(lams=LAMS.tolist(), kext=k_ext.tolist(), omega=omega.tolist(), g=g.tolist(), mub=MUB.tolist(), runs=runs)


def T_abs(k: np.ndarray, tau0: float, mu, geom: str):
    """Transmission without scattering at inclination cos i = mu: the slab average or the screen (Table of families)."""
    x = k * tau0 / mu  # the optical depth along the line of sight
    return (-np.expm1(-x)) / x if geom == "mixed" else np.exp(-x)


def k_eff(k_ext: np.ndarray, omega: np.ndarray, eta: float) -> np.ndarray:
    """The effective opacity kappa_ext (1 - omega)^eta, per unit extinction optical depth at V."""
    return k_ext * (1 - omega) ** eta


def fit_eta_per_inclination(R: dict, bins=(1, 5, 9), rms_cut: float = 0.6) -> dict:
    """Best scattering index eta* at three inclinations for every run (the analysis behind the eta-against-i panel)."""
    k_ext, omega, mub = np.array(R["kext"]), np.array(R["omega"]), np.array(R["mub"])
    out = {}
    for key, run_ in R["runs"].items():
        geom, tau0 = key.split("_")
        tau0 = float(tau0)
        H = np.array(run_["perbin"]).T  # (bin, wavelength)
        for b in bins:
            mu = 0.5 * (mub[b] + mub[b + 1])  # the bin center
            A_mc = -np.log(np.clip(H[b], 1e-6, None))  # the Monte Carlo attenuation (natural log)
            c_mc = A_mc / A_mc[I_V]  # normalized at V

            def curve(eta):  # the effective-absorption attenuation curve at this inclination
                A = -np.log(T_abs(k_eff(k_ext, omega, eta), tau0, mu, geom))
                return A / A[I_V]

            rms = lambda eta: np.sqrt(np.mean((curve(eta) - c_mc) ** 2))  # noqa: E731
            best = minimize_scalar(rms, bounds=(0, 1.5), method="bounded")
            if best.fun < rms_cut:  # keep only the inclinations the form can describe
                out[f"{key}_mu{mu:.2f}"] = dict(eta=float(best.x), rms_best=float(best.fun))
    return out


def fit_eta_orientation_averaged(R: dict) -> list:
    """Best eta* for the orientation-averaged light of every run: the four runs of the figure."""
    k_ext, omega = np.array(R["kext"]), np.array(R["omega"])
    mus = np.linspace(0.0005, 1, 2000)  # the inclinations averaged over
    per_incl = fit_eta_per_inclination(R)
    runs = []
    for key, run_ in R["runs"].items():
        geom, tau0 = key.split("_")
        tau0 = float(tau0)
        A = -np.log(np.array(run_["total"]))  # the orientation-averaged Monte Carlo attenuation
        mc = A / A[I_V]

        def curve(eta):  # the orientation-averaged effective-absorption attenuation curve
            T = np.array([np.trapezoid(T_abs(k, tau0, mus, geom), mus) for k in k_eff(k_ext, omega, eta)])
            A_model = -np.log(T)
            return A_model / A_model[I_V]

        best = minimize_scalar(lambda e: np.sqrt(np.mean((curve(e) - mc) ** 2)), bounds=(0, 1.5), method="bounded").x
        incl = sorted((float(k2.split("_mu")[1]), v["eta"]) for k2, v in per_incl.items() if k2.startswith(key + "_mu"))
        label = ("stars mixed with dust" if geom == "mixed" else "dust screen above stars") + f", $\\tau_V$={tau0}"
        runs.append(dict(key=key, geometry=geom, tau_V=tau0, label=label, mc_curve=mc, best_eta=float(best),
                         fit_curve=curve(best), eta0_curve=curve(0.0), cos_i=[m for m, _ in incl], eta_star=[e for _, e in incl]))
    return runs
