"""Dust grain tables and the effective opacity that enters the Laplace transform.

Only two tables of a grain model are needed: the extinction opacity kappa_lambda and the albedo omega_lambda.
Scattered light is restored as an effective opacity (eq:eta),

    k_eff(lambda) = kappa_lambda (1 - omega_lambda)^eta / [kappa_V (1 - omega_V)^eta],

with eta = 0 the extinction curve (all scattered light lost), eta = 1 the absorption opacity (all scattered light
escapes) and eta = 1 adopted for orientation-averaged light.  The shipped tables are the Weingartner & Draine (2001)
MW and SMC-bar models rebuilt component by component, so that the abundance f_C of the small carbonaceous grains
(the carriers of the 2175 A bump) can be scaled together with their albedo.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
from types import ModuleType
from typing import Any, Mapping

import numpy as np

from .backend import array_module

Array = Any  # a numpy or jax array
V_BAND_A = 5500.0  # the wavelength at which every opacity is normalized to 1
WAVELENGTH_LIMITS_A = (1000.0, 30000.0)  # the range of the shipped tables (0.1-3 um)
SMALL_GRAINS = "small_carbonaceous"  # the component that f_C scales
_FILES = {"MW": "wd01_mw.csv", "SMC_bar": "wd01_smc_bar.csv"}  # model name -> shipped table


@dataclass(frozen=True)
class Component:
    """Cross sections per H atom [cm^2] of one grain population on the model's wavelength grid."""

    ext: np.ndarray  # extinction = absorption + scattering
    sca: np.ndarray  # scattering
    gsca: np.ndarray  # asymmetry parameter g times the scattering cross section


@dataclass(frozen=True)
class GrainModel:
    """A grain model as the sum of its populations; a mixture is any linear combination of them."""

    name: str  # "MW" or "SMC_bar"
    wavelength_um: np.ndarray  # the 300-point grid of the tables
    components: Mapping[str, Component]  # population name -> cross sections


@dataclass(frozen=True)
class Mixture:
    """The extinction, albedo and asymmetry parameter of a mixture of populations (per H atom, on the model grid)."""

    ext: Array  # extinction cross section per H [cm^2]
    albedo: Array  # scattering fraction of the extinction, omega
    g: Array  # mean cosine of the scattering angle


def load_wd01(name: str = "MW") -> GrainModel:
    """Load a shipped WD01 table: ``"MW"`` (R_V = 3.1, with small carbonaceous grains) or ``"SMC_bar"`` (without)."""
    if name not in _FILES:  # only the two shipped models exist
        raise ValueError(f"unknown grain model {name!r}; choose one of {sorted(_FILES)}")
    path = files("laplace_dust") / "data" / "grains" / _FILES[name]  # inside the installed package
    lines = [ln for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]  # drop comments
    columns = lines[0].split(",")  # the header row names the columns
    table = np.loadtxt(lines[1:], delimiter=",")  # the numbers, one row per wavelength
    col = {name: table[:, i] for i, name in enumerate(columns)}  # column name -> array
    names = {n.rsplit("_", 1)[0] for n in columns if n != "wavelength_um"}  # population names
    components = {  # rebuild each population from its three columns
        c: Component(ext=col[f"{c}_ext"], sca=col[f"{c}_sca"], gsca=col[f"{c}_gsca"]) for c in sorted(names)
    }
    return GrainModel(name=name, wavelength_um=col["wavelength_um"], components=components)


def mix(model: GrainModel, scale: Mapping[str, float] | None = None, xp: ModuleType | None = None) -> Mixture:
    """Sum the populations, each multiplied by ``scale[name]`` (default 1), and form the albedo after the sum."""
    xp = array_module(xp)  # numpy unless the caller passes jax.numpy (then a scale may be a traced value)
    scale = {} if scale is None else scale  # no scaling means the published model
    unknown = set(scale) - set(model.components)  # a typo in a population name must not pass silently
    if unknown:
        raise ValueError(f"unknown components {sorted(unknown)}; the model has {sorted(model.components)}")
    ext = sum(scale.get(c, 1.0) * comp.ext for c, comp in model.components.items())  # total extinction
    sca = sum(scale.get(c, 1.0) * comp.sca for c, comp in model.components.items())  # total scattering
    gsca = sum(scale.get(c, 1.0) * comp.gsca for c, comp in model.components.items())  # total g * scattering
    albedo = sca / ext  # the scattering fraction of the mixture
    g = gsca / xp.maximum(sca, 1e-300)  # the scattering-weighted asymmetry parameter (guarded where sca = 0)
    return Mixture(ext=ext, albedo=albedo, g=g)


def effective_opacity(
    model: GrainModel,
    wavelength_A: Array,
    eta: float = 1.0,
    f_C: float = 1.0,
    xp: ModuleType | None = None,
) -> Array:
    """The effective opacity k_eff(lambda) of eq:eta, normalized to 1 at V (5500 A).

    ``eta`` is the scattering index and ``f_C`` the abundance of small carbonaceous grains relative to the MW model.
    The table is interpolated linearly in log(k) against log(lambda), exactly as in the paper's analysis code.
    """
    xp = array_module(xp)  # numpy unless the caller passes jax.numpy
    lam = np.asarray(wavelength_A, dtype=float)  # the requested wavelengths are static numbers
    lo, hi = WAVELENGTH_LIMITS_A  # the range of the tables
    if lam.min() < lo or lam.max() > hi:  # never extrapolate silently outside the tables
        raise ValueError(f"wavelengths must lie within {lo:.0f}-{hi:.0f} A (got {lam.min():.0f}-{lam.max():.0f} A)")
    m = mix(model, {SMALL_GRAINS: f_C}, xp)  # the mixture with the small grains scaled by f_C
    log_k = xp.log(m.ext) + eta * xp.log1p(-m.albedo)  # log[kappa (1 - omega)^eta] on the table grid
    log_lam_table = np.log(model.wavelength_um * 1e4)  # the table grid in log(Angstrom)
    k = xp.exp(xp.interp(np.log(lam), log_lam_table, log_k))  # log-log interpolation to the requested wavelengths
    k_v = xp.exp(xp.interp(np.log(V_BAND_A), log_lam_table, log_k))  # the same opacity at V
    return k / k_v  # normalized so that tau_lambda = k_eff tau_V


def extinction_curve(model: GrainModel, wavelength_A: Array, f_C: float = 1.0, xp: ModuleType | None = None) -> Array:
    """The extinction curve kappa_lambda / kappa_V (eta = 0: scattered light counted as lost)."""
    return effective_opacity(model, wavelength_A, eta=0.0, f_C=f_C, xp=xp)  # the eta = 0 case of eq:eta
