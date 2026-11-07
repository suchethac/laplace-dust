"""The fiducial model of the paper: diffuse gamma columns with an unobscured fraction, birth clouds for young stars.

Every star sees the diffuse dust (eq:Td),

    T_d = f_u + (1 - f_u) (1 + theta_d k)^(-<tau_V>_d / theta_d),

and stars younger than t_bc also sit inside their birth clouds (eq:Tbc),

    T_bc = (1 + theta_bc k)^(-<tau_V>_bc / theta_bc),

so that T(t) = T_d T_bc for t < t_bc and T_d otherwise (eq:agemodel with a step).  Nebular lines, which form around
the youngest stars, see T_d T_bc.  The galaxy attenuation curve is the light-weighted average over ages (eq:Agal),
with A_V an outcome rather than a parameter.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Mapping

import numpy as np

from .backend import array_module
from .families import gamma, gamma_unobscured
from .grid import WavelengthGrid
from .ssp import SSPTable

Array = Any  # a numpy or jax array

PRIOR_SUPPORT: Mapping[str, tuple[float, float]] = {  # suggested prior ranges of the paper (Table of parameters)
    "f_C": (0.0, 1.5),  # abundance of small carbonaceous grains relative to the MW
    "eta": (0.4, 1.6),  # scattering index; 1 for orientation-averaged light
    "tau_d": (0.0, 3.0),  # mean V-band column of the diffuse dust
    "theta_d": (0.01, 10.0),  # clumpiness (width) of the diffuse columns
    "f_u": (0.0, 1.0),  # fraction of light that bypasses the diffuse dust
    "tau_bc": (0.0, 5.0),  # mean V-band column of the birth clouds
    "theta_bc": (0.01, 10.0),  # clumpiness of the birth-cloud columns
    "t_bc": (1.0e6, 1.0e7),  # cloud dispersal time in years
}


@dataclass(frozen=True)
class DustParams:
    """The eight parameters of the fiducial model; the defaults are the fiducial values calibrated on the KC13 stacks."""

    f_C: float = 0.34  # small carbonaceous grains relative to the MW (the 2175 A bump)
    eta: float = 1.0  # scattering index of the effective opacity
    tau_d: float = 0.85  # <tau_V>_d, mean diffuse column of the obscured light
    theta_d: float = 0.10  # theta_d, clumpiness of the diffuse columns
    f_u: float = 0.13  # unobscured fraction of the diffuse layer
    tau_bc: float = 2.05  # <tau_V>_bc, mean birth-cloud column
    theta_bc: float = 0.31  # theta_bc, clumpiness of the birth-cloud columns
    t_bc: float = 1.0e7  # dispersal time in years: stars younger than this sit in their clouds

    def replace(self, **changes: float) -> "DustParams":
        """A new parameter set with some values changed; the original is never modified."""
        return dataclasses.replace(self, **changes)  # frozen dataclasses are copied, not mutated


FIDUCIAL = DustParams()  # the fiducial model: fiducial grains (f_C = 0.34, eta = 1) in the fiducial geometry


def validate(params: DustParams) -> list[str]:
    """One message per parameter outside its suggested prior support; an empty list when all are inside."""
    messages = []
    for name, (lo, hi) in PRIOR_SUPPORT.items():  # check every parameter against its range
        value = getattr(params, name)
        if not lo <= value <= hi:  # outside the support
            messages.append(f"{name} = {value:g} lies outside its prior support {lo:g}-{hi:g}")
    return messages


def transmission_diffuse(k: Array, params: DustParams, xp: ModuleType | None = None) -> Array:
    """The diffuse layer every star sees: gamma columns plus the unobscured fraction (eq:Td)."""
    return gamma_unobscured(k, params.tau_d, params.theta_d, params.f_u, xp)  # f_u + (1 - f_u)(1 + theta k)^(-tau/theta)


def transmission_birthcloud(k: Array, params: DustParams, xp: ModuleType | None = None) -> Array:
    """The birth clouds that stars younger than t_bc also see (eq:Tbc)."""
    return gamma(k, params.tau_bc, params.theta_bc, xp)  # (1 + theta_bc k)^(-tau_bc/theta_bc), no unobscured light


def transmission_lines(k: Array, params: DustParams, xp: ModuleType | None = None) -> Array:
    """Nebular lines form around the youngest stars, so they see both layers: T_d T_bc."""
    return transmission_diffuse(k, params, xp) * transmission_birthcloud(k, params, xp)  # independent layers multiply


def transmission_by_age(k: Array, age_yr: Array, params: DustParams, xp: ModuleType | None = None) -> Array:
    """T(t) for every age: (n_age, n_wavelength); T_d T_bc below t_bc, T_d above (eq:agemodel with a step)."""
    xp = array_module(xp)  # numpy unless the caller passes jax.numpy
    T_d = transmission_diffuse(k, params, xp)  # (n_wavelength,) seen by all stars
    T_bc = transmission_birthcloud(k, params, xp)  # (n_wavelength,) seen by the young stars only
    young = xp.asarray(age_yr) < params.t_bc  # (n_age,) True inside the birth-cloud phase
    return xp.where(young[:, None], T_d * T_bc, T_d)  # broadcast to (n_age, n_wavelength)


def galaxy_attenuation(
    k: Array,
    age_yr: Array,
    L_lambda: Array,
    weights: Array,
    params: DustParams,
    xp: ModuleType | None = None,
) -> Array:
    """The galaxy attenuation curve A_lambda in magnitudes (eq:Agal).

    ``L_lambda`` has shape (n_age, n_wavelength) and ``weights`` (n_age,) is the mass formed in each age bin
    (``ssp.sfh_weights``).  A_V is the value at the V-band entry of the wavelength grid.
    """
    xp = array_module(xp)  # numpy unless the caller passes jax.numpy
    n_age, n_wavelength = np.shape(age_yr)[0], np.shape(k)[0]  # the shapes are static even under JAX tracing
    if np.shape(L_lambda) != (n_age, n_wavelength):  # the SSP table must match the opacity grid and the ages
        raise ValueError(f"L_lambda has shape {np.shape(L_lambda)}, expected ({n_age}, {n_wavelength})")
    if isinstance(weights, (np.ndarray, list, tuple)) and float(np.sum(weights)) <= 0.0:  # no stars formed
        raise ValueError("the SFH weights sum to zero: no stars formed, so no attenuation is defined")
    T = transmission_by_age(k, age_yr, params, xp)  # (n_age, n_wavelength)
    w = xp.asarray(weights)[:, None]  # (n_age, 1) ready to broadcast over wavelength
    intrinsic = (w * L_lambda).sum(axis=0)  # the SED without dust: the SFH-weighted sum of the SSPs
    observed = (w * L_lambda * T).sum(axis=0)  # the same sum with each age dimmed by its transmission (eq:Lobs)
    return -2.5 * xp.log10(observed / intrinsic)  # A_lambda = -2.5 log10(L_obs / L_int)


@dataclass(frozen=True)
class GalaxySummary:
    """The attenuation curve of one galaxy and the numbers the paper quotes from it."""

    A: np.ndarray  # A_lambda on the full wavelength grid [mag]
    A_V: float  # attenuation at V (an outcome of the geometry and the SFH)
    S: float  # the UV-to-optical slope A_1500 / A_V
    curve: np.ndarray  # the normalized attenuation curve A_lambda / A_V on the 140-point curve grid
    ebv_ratio: float  # nebular over stellar color excess E(B-V)
    young_fraction: np.ndarray  # fraction of the intrinsic light from stars younger than t_bc, per wavelength


def summarize(k: Array, grid: WavelengthGrid, ssp: SSPTable, weights: Array, params: DustParams) -> GalaxySummary:
    """Evaluate the galaxy attenuation curve on the paper grid and summarize it (numpy only)."""
    A = galaxy_attenuation(k, ssp.age_yr, ssp.L_lambda, weights, params)  # the curve on the full grid
    i_v, i_b = grid.index["V"], grid.index["B"]  # positions of the landmarks
    i_hb, i_ha = grid.index["Hbeta"], grid.index["Halpha"]
    A_V = float(A[i_v])
    A_lines = -2.5 * np.log10(transmission_lines(k, params))  # the lines see both layers
    ebv_neb = (A_lines[i_hb] - A_lines[i_ha]) / (k[i_hb] - k[i_ha]) * (k[i_b] - k[i_v])  # Balmer decrement -> E(B-V)
    ebv_star = float(A[i_b] - A[i_v])  # the stellar color excess
    young = ssp.age_yr < params.t_bc  # the ages still inside their clouds
    w = np.asarray(weights)[:, None]
    intrinsic = (w * ssp.L_lambda).sum(axis=0)  # the intrinsic SED
    young_fraction = (w[young] * ssp.L_lambda[young]).sum(axis=0) / intrinsic  # the young stars' share, per wavelength
    return GalaxySummary(
        A=A,
        A_V=A_V,
        S=float(A[grid.index["1500"]] / A_V),
        curve=A[: grid.n_curve] / A_V,
        ebv_ratio=float(ebv_neb / ebv_star) if ebv_star > 0 else float("nan"),
        young_fraction=young_fraction,
    )
