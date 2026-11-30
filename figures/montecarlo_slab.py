"""Monte Carlo multiple scattering in plane-parallel slabs, and the effective-absorption fits (Appendix on scattering).

Geometries (optical depths are extinction optical depths at V, measured vertically):
  mixed  : emitters uniform in a dust slab of total tau0
  screen : emitters below a dust slab (isotropic, emitting into the upper hemisphere; downward light is lost)
Photons scatter with the Henyey-Greenstein phase function and the albedo and asymmetry parameter of the WD01 MW grains.
The escape fraction per |cos i| bin and angle-averaged, per wavelength, is compared with the model in which scattering
is an effective absorption kappa (1 - omega)^eta.
"""
import numpy as np
from scipy.optimize import minimize_scalar

from laplace_dust.grains import load_wd01, mix

_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy renamed trapz in version 2

LAMS = np.array([1250, 1500, 1800, 2000, 2175, 2400, 2800, 3500, 4400, 5500, 7000, 9000.0])  # wavelengths [A]
MUB = np.linspace(0, 1, 11)  # the |cos i| bins of the escaping photons
GEOMETRIES = (("mixed", 0.5), ("mixed", 2.0), ("screen", 0.5), ("screen", 1.5))  # geometry, vertical tau_V
I_V = int(np.where(LAMS == 5500)[0][0])  # the V-band entry
N_PHOTONS = 400000  # photons followed per geometry and wavelength
INCLINATION_BINS = (1, 5, 9)  # the |cos i| bins where eta* is fitted for the eta-against-inclination panel
MAX_RMS = 0.6  # keep an inclination only if the effective-absorption form describes it this well
ETA_BOUNDS = (0, 1.5)  # the range searched for eta*


def grain_curves():
    """WD01 MW extinction (normalized at V), albedo and asymmetry parameter at LAMS, interpolated in log wavelength."""
    grains = load_wd01("MW")
    ext, albedo, g = mix(grains)  # the published mixture (f_C = 1)
    log_table = np.log(grains["wavelength_um"] * 1e4)  # the table grid in log(Angstrom)
    log_lams = np.log(LAMS)

    def at_lams(y):
        return np.interp(log_lams, log_table, y)  # linear interpolation in log(lambda)

    k_ext = at_lams(ext)
    k_ext = k_ext / k_ext[I_V]  # normalized at V
    return k_ext, at_lams(albedo), at_lams(g)


def henyey_greenstein(g, n, rng):
    """Draw n cosines of the scattering angle from the Henyey-Greenstein phase function."""
    if abs(g) < 1e-3:  # isotropic
        return 2 * rng.random(n) - 1
    s = (1 - g * g) / (1 - g + 2 * g * rng.random(n))  # the standard inversion
    return (1 + g * g - s * s) / (2 * g)


def run(tau0, omega, g, geometry, rng):
    """Follow photons through a slab of optical depth tau0; return the escape fraction per |mu| bin and in total."""
    if geometry == "mixed":  # emitters uniform in the slab, isotropic
        z = tau0 * rng.random(N_PHOTONS)
        mu = 2 * rng.random(N_PHOTONS) - 1
    else:  # screen: start at z = 0 moving upward; the observer is above
        z = np.zeros(N_PHOTONS)
        mu = rng.random(N_PHOTONS)
    escaped_mu = []  # the |mu| of every photon that escapes toward the observer
    while z.size:  # until every photon has escaped or been absorbed
        path = -np.log(rng.random(z.size))  # the optical path to the next interaction
        z = z + mu * path  # move
        left_top = z > tau0  # left through the top face
        left_bottom = z < 0  # left through the bottom face
        if geometry == "mixed":  # both faces face an observer
            escaped_mu.append(np.abs(mu[left_top | left_bottom]))
        else:  # only the top face does
            escaped_mu.append(mu[left_top])
        inside = ~(left_top | left_bottom)  # the photons still inside
        z = z[inside]
        mu = mu[inside]
        scattered = rng.random(z.size) < omega  # scattered (kept) or absorbed (dropped)
        z = z[scattered]
        mu = mu[scattered]
        cos_angle = henyey_greenstein(g, z.size, rng)  # the cosine of the scattering angle
        azimuth = 2 * np.pi * rng.random(z.size)  # and its azimuth
        sin_old = np.sqrt(np.clip(1 - mu * mu, 0, 1))
        sin_angle = np.sqrt(np.clip(1 - cos_angle * cos_angle, 0, 1))
        mu = np.clip(mu * cos_angle + sin_old * sin_angle * np.cos(azimuth), -1, 1)  # the new direction cosine
    all_mu = np.concatenate(escaped_mu)
    counts, _ = np.histogram(all_mu, MUB)  # escaped photons per |mu| bin
    bin_norm = N_PHOTONS * np.diff(MUB)  # isotropic emission puts the fraction dmu into each bin
    return counts / bin_norm, all_mu.size / N_PHOTONS  # escape fraction per bin (relative to intrinsic), and in total


def simulate(seed=42):
    """Run every geometry at every wavelength with one seeded generator (the call order fixes the realization)."""
    rng = np.random.default_rng(seed)
    k_ext, omega, g = grain_curves()
    runs = {}
    for geometry, tau0 in GEOMETRIES:
        per_bin_rows, totals = [], []
        for j in range(LAMS.size):  # the slab is thicker in the UV by the extinction curve
            per_bin, total = run(tau0 * k_ext[j], omega[j], g[j], geometry, rng)
            per_bin_rows.append(per_bin.tolist())
            totals.append(total)
        runs[f"{geometry}_{tau0}"] = dict(perbin=per_bin_rows, total=totals)
    return dict(lams=LAMS.tolist(), kext=k_ext.tolist(), omega=omega.tolist(), g=g.tolist(), mub=MUB.tolist(), runs=runs)


def transmission_without_scattering(k, tau0, mu, geometry):
    """Transmission without scattering at inclination cos i = mu: the slab average or the screen."""
    x = k * tau0 / mu  # the optical depth along the line of sight
    return (-np.expm1(-x)) / x if geometry == "mixed" else np.exp(-x)


def absorption_opacity(k_ext, omega, eta):
    """The effective absorption opacity kappa_ext (1 - omega)^eta, per unit extinction optical depth at V (not normalized at V)."""
    return k_ext * (1 - omega) ** eta


def fit_eta_per_inclination(results):
    """Best scattering index eta* at three inclinations for every run (the analysis behind the eta-against-i panel)."""
    k_ext = np.array(results["kext"])
    omega = np.array(results["omega"])
    mub = np.array(results["mub"])
    best_eta = {}
    for key, run_result in results["runs"].items():
        geometry, tau0 = key.split("_")
        tau0 = float(tau0)
        escape = np.array(run_result["perbin"]).T  # (bin, wavelength)
        for b in INCLINATION_BINS:
            mu = 0.5 * (mub[b] + mub[b + 1])  # the bin center
            a_mc = -np.log(np.clip(escape[b], 1e-6, None))  # the Monte Carlo attenuation (natural log)
            curve_mc = a_mc / a_mc[I_V]  # normalized at V

            def rms_of(eta):
                """rms difference between the effective-absorption attenuation curve at this eta and the Monte Carlo one."""
                a_model = -np.log(transmission_without_scattering(absorption_opacity(k_ext, omega, eta), tau0, mu, geometry))
                return np.sqrt(np.mean((a_model / a_model[I_V] - curve_mc) ** 2))

            best = minimize_scalar(rms_of, bounds=ETA_BOUNDS, method="bounded")
            if best.fun < MAX_RMS:  # keep only the inclinations the form can describe
                best_eta[f"{key}_mu{mu:.2f}"] = dict(eta=float(best.x), rms_best=float(best.fun))
    return best_eta


def fit_eta_orientation_averaged(results):
    """Best eta* for the orientation-averaged light of every run: the four runs of the figure."""
    k_ext = np.array(results["kext"])
    omega = np.array(results["omega"])
    mus = np.linspace(0.0005, 1, 2000)  # the inclinations averaged over
    per_inclination = fit_eta_per_inclination(results)
    runs = []
    for key, run_result in results["runs"].items():
        geometry, tau0 = key.split("_")
        tau0 = float(tau0)
        a_mc = -np.log(np.array(run_result["total"]))  # the orientation-averaged Monte Carlo attenuation
        curve_mc = a_mc / a_mc[I_V]

        def averaged_curve(eta):
            """The orientation-averaged effective-absorption attenuation curve at this eta, normalized at V."""
            transmission = []
            for k in absorption_opacity(k_ext, omega, eta):  # one wavelength at a time
                transmission.append(_trapezoid(transmission_without_scattering(k, tau0, mus, geometry), mus))
            a_model = -np.log(np.array(transmission))
            return a_model / a_model[I_V]

        def rms_of(eta):
            return np.sqrt(np.mean((averaged_curve(eta) - curve_mc) ** 2))

        best_eta = minimize_scalar(rms_of, bounds=ETA_BOUNDS, method="bounded").x
        # eta* at each inclination of this run, ordered by cos i
        inclinations = sorted((float(name.split("_mu")[1]), fit["eta"])
                              for name, fit in per_inclination.items() if name.startswith(key + "_mu"))
        label = ("stars mixed with dust" if geometry == "mixed" else "dust screen above stars") + f", $\\tau_V$={tau0}"
        runs.append(dict(key=key, geometry=geometry, tau_V=tau0, label=label, mc_curve=curve_mc, best_eta=float(best_eta),
                         fit_curve=averaged_curve(best_eta), eta0_curve=averaged_curve(0.0),
                         cos_i=[mu for mu, _ in inclinations], eta_star=[eta for _, eta in inclinations]))
    return runs
