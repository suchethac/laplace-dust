"""Dust grain tables and the effective opacity that enters the Laplace transform.

Only two tables of a grain model are needed: the extinction opacity kappa_lambda and the albedo omega_lambda.
Scattered light is restored as an effective opacity (equation 16),

    k_eff(lambda) = kappa_lambda (1 - omega_lambda)^eta / [kappa_V (1 - omega_V)^eta],

with eta = 0 the extinction curve (all scattered light lost) and eta = 1 the absorption opacity (all scattered light
escapes).  The paper's joint inference gives eta = 0.50.  The shipped tables are the Weingartner & Draine (2001)
MW and SMC-bar models rebuilt population by population, so that the abundance f_C of the small carbonaceous grains
(which produce the 2175 A bump) scales together with their albedo.
"""
from importlib.resources import files

import numpy as np

from ._array import namespace

V_BAND_A = 5500.0  # every opacity is normalized to 1 here
COMPONENTS = ("small_carbonaceous", "graphite", "silicate")  # the three grain populations of the tables


def load_wd01(name="MW"):
    """Load a shipped WD01 table, "MW" or "SMC_bar": the wavelength grid and, per population, ext/sca/gsca per H atom."""
    path = files("laplace_dust") / "data" / "grains" / f"wd01_{name.lower()}.csv"
    lines = [line for line in path.read_text().splitlines() if line and not line.startswith("#")]  # drop comments
    column = dict(zip(lines[0].split(","), np.loadtxt(lines[1:], delimiter=",").T))  # header row -> columns
    grains = {"wavelength_um": column["wavelength_um"]}
    for c in COMPONENTS:  # gsca is the asymmetry parameter g times the scattering cross section
        grains[c] = {q: column[f"{c}_{q}"] for q in ("ext", "sca", "gsca")}
    return grains


def grain_table(wavelength_A, extinction, albedo=None, g=None):
    """Your own grain model, for use wherever load_wd01() is: its extinction and albedo on a wavelength grid [A].

    The units of extinction do not matter, only its shape is used (kappa, a cross section, A_lambda / A_V, ...).  Without an
    albedo the grains only absorb, so the scattering index has no effect.  g, the asymmetry parameter, is not used by the model.
    """
    lam, ext = np.asarray(wavelength_A, dtype=float), np.asarray(extinction, dtype=float)
    albedo = np.broadcast_to(0.0 if albedo is None else np.asarray(albedo, dtype=float), lam.shape)
    g = np.broadcast_to(0.0 if g is None else np.asarray(g, dtype=float), lam.shape)
    if lam.ndim != 1 or ext.shape != lam.shape:
        raise ValueError("wavelength_A and extinction must be 1-d arrays of the same length")
    if not np.all(np.isfinite(lam) & np.isfinite(ext) & (lam > 0) & (ext > 0)):
        raise ValueError("wavelengths and extinction must be finite and positive")
    if not np.all((albedo >= 0) & (albedo < 1)):
        raise ValueError("the albedo must be at least 0 and below 1")
    order = np.argsort(lam)
    if np.any(np.diff(lam[order]) == 0):
        raise ValueError("a wavelength is repeated")
    if not lam.min() <= V_BAND_A <= lam.max():
        raise ValueError("the table must include 5500 A, where the opacity is normalized")
    ext = ext / np.interp(V_BAND_A, lam[order], ext[order])  # any units: cross sections in cm^2 would underflow in 32 bits
    return {"wavelength_um": lam[order] / 1e4, "ext": ext[order], "sca": (ext * albedo)[order], "gsca": (ext * albedo * g)[order]}


def mix(grains, f_C=1.0):
    """Sum the populations with the small carbonaceous grains scaled by f_C; return (ext, albedo, g) on the table grid."""
    if "ext" in grains:  # a single mixture from grain_table
        if namespace(f_C) is not np or f_C != 1.0:  # a traced f_C would otherwise do nothing
            raise ValueError("f_C scales the small carbonaceous grains of the WD01 tables; leave it at 1 for your own grain table")
        ext, sca = grains["ext"], grains["sca"]
        return ext, sca / ext, grains["gsca"] / np.where(sca > 0, sca, 1.0)
    scale = {"small_carbonaceous": f_C, "graphite": 1.0, "silicate": 1.0}  # f_C = 1 is the WD01 MW abundance
    ext = sum(scale[c] * grains[c]["ext"] for c in COMPONENTS)  # total extinction per H
    sca = sum(scale[c] * grains[c]["sca"] for c in COMPONENTS)  # total scattering per H
    gsca = sum(scale[c] * grains[c]["gsca"] for c in COMPONENTS)  # total g-weighted scattering
    return ext, sca / ext, gsca / sca  # extinction, albedo, asymmetry parameter


def effective_opacity(grains, wavelength_A, eta=0.5, f_C=1.0):
    """The effective opacity of the scattering model normalized to 1 at V, interpolated log-log from the table to wavelength_A [A].

    Raises ValueError outside the wavelength range of the table: np.interp would hold the edge value there.  With JAX
    wavelengths, which may be traced, the opacity is NaN there instead.
    """
    xp = namespace(wavelength_A, eta, f_C)
    lam = xp.asarray(wavelength_A, dtype=float)  # the requested wavelengths [A]
    lo, hi = 1e4 * grains["wavelength_um"].min(), 1e4 * grains["wavelength_um"].max()  # the table range [A]
    if namespace(wavelength_A) is np and np.any((np.asarray(wavelength_A) < lo) | (np.asarray(wavelength_A) > hi)):
        raise ValueError(f"wavelengths outside the grain table ({lo:.0f} to {hi:.0f} A): the opacity would be held at its edge")
    ext, albedo, _ = mix(grains, f_C)  # the mixture for this f_C
    log_k = xp.log(ext) + eta * xp.log1p(-albedo)  # log[kappa (1 - omega)^eta] on the table grid
    log_lam = np.log(grains["wavelength_um"] * 1e4)  # the table grid in log(Angstrom)
    k = xp.exp(xp.interp(xp.log(lam), log_lam, log_k) - xp.interp(np.log(V_BAND_A), log_lam, log_k))  # relative to V, so tau_lambda = k_eff tau_V
    if namespace(wavelength_A) is not np:
        k = xp.where((lam < lo) | (lam > hi), xp.nan, k)  # a traced wavelength cannot raise
    return k


def extinction_curve(grains, wavelength_A, f_C=1.0):
    """The extinction curve kappa_lambda / kappa_V (eta = 0: scattered light counted as lost)."""
    return effective_opacity(grains, wavelength_A, eta=0.0, f_C=f_C)


def absorption_opacity(grains, wavelength_A, eta=0.5, f_C=1.0):
    """The opacity that heats the dust, kappa (1 - omega) / [kappa_V (1 - omega_V)^eta] (equation 17).

    Its transmission T gives the absorbed light 1 - T.  It is not 1 at V: tau_V is defined at the effective opacity.
    """
    _, albedo, _ = mix(grains, f_C)
    return effective_opacity(grains, wavelength_A, eta=1.0, f_C=f_C) * _escape_V(grains, albedo) ** (1.0 - eta)


def dust_surface_density(m0, kappa_V, grains, eta=0.5, f_C=1.0):
    """The dust surface density of a V-band column m0, m0 / [(1 - omega_V)^eta kappa_V], in the inverse of the units of kappa_V."""
    _, albedo, _ = mix(grains, f_C)
    return m0 / (_escape_V(grains, albedo) ** eta * kappa_V)


def scattering_index(cos_i):
    """The scattering index of a galaxy seen at inclination i, 0.34 + 0.78 cos i, from the TNG50-SKIRT images."""
    return 0.34 + 0.78 * cos_i


def _escape_V(grains, albedo):
    """1 - omega at V, interpolated as in effective_opacity."""
    xp = namespace(albedo)
    return xp.exp(xp.interp(np.log(V_BAND_A), np.log(grains["wavelength_um"] * 1e4), xp.log1p(-albedo)))
