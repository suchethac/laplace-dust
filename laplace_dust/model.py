"""The fiducial model of the paper: diffuse gamma columns with an unobscured fraction, birth clouds for young stars.

Every star sees the diffuse dust (eq:Td),

    T_d = f_u + (1 - f_u) (1 + theta_d k)^(-<tau_V>_d / theta_d),

and stars younger than t_bc also sit inside their birth clouds (eq:Tbc),

    T_bc = (1 + theta_bc k)^(-<tau_V>_bc / theta_bc),

so T(t) = T_d T_bc for t < t_bc and T_d otherwise.  Nebular lines, which form around the youngest stars, see T_d T_bc.
The galaxy attenuation curve is the light-weighted average over ages (eq:Agal); A_V is an outcome, not a parameter.
"""
import dataclasses
from dataclasses import dataclass

import numpy as np

from .families import gamma, gamma_unobscured

PRIOR_SUPPORT = {  # suggested prior ranges from the paper's table of parameters
    "f_C": (0.0, 1.5),  # small carbonaceous grains relative to the MW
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
    """The eight parameters of the fiducial model; the defaults are the fiducial values (calibrated on the KC13 stacks)."""

    f_C: float = 0.34  # small carbonaceous grains relative to the MW (the 2175 A bump)
    eta: float = 1.0  # scattering index of the effective opacity
    tau_d: float = 0.85  # <tau_V>_d, mean diffuse column of the obscured light
    theta_d: float = 0.10  # theta_d, clumpiness of the diffuse columns
    f_u: float = 0.13  # unobscured fraction of the diffuse layer
    tau_bc: float = 2.05  # <tau_V>_bc, mean birth-cloud column
    theta_bc: float = 0.31  # theta_bc, clumpiness of the birth-cloud columns
    t_bc: float = 1.0e7  # dispersal time in years: stars younger than this sit in their clouds

    def replace(self, **changes):
        """A copy with some values changed, e.g. FIDUCIAL.replace(tau_d=2.0)."""
        return dataclasses.replace(self, **changes)


FIDUCIAL = DustParams()  # fiducial grains (f_C = 0.34, eta = 1) in the fiducial geometry


def transmission_diffuse(k, p):
    """The diffuse layer every star sees: gamma columns plus the unobscured fraction (eq:Td)."""
    return gamma_unobscured(k, p.tau_d, p.theta_d, p.f_u)


def transmission_birthcloud(k, p):
    """The birth clouds that stars younger than t_bc also see (eq:Tbc)."""
    return gamma(k, p.tau_bc, p.theta_bc)


def transmission_lines(k, p):
    """Nebular lines form around the youngest stars, so they see both layers."""
    return transmission_diffuse(k, p) * transmission_birthcloud(k, p)


def transmission_by_age(k, age_yr, p):
    """T(t) for every age, shape (n_age, n_wavelength): T_d T_bc below t_bc, T_d above."""
    young = np.asarray(age_yr)[:, None] < p.t_bc  # which ages are still inside their clouds
    return np.where(young, transmission_lines(k, p), transmission_diffuse(k, p))


def galaxy_attenuation(k, age_yr, L_lambda, weights, p):
    """The galaxy attenuation curve A_lambda in magnitudes (eq:Agal).

    L_lambda has shape (n_age, n_wavelength) and weights (n_age,) is the mass formed in each age bin.
    """
    w = np.asarray(weights)[:, None]  # ready to broadcast over wavelength
    intrinsic = (w * L_lambda).sum(axis=0)  # the SED without dust
    observed = (w * L_lambda * transmission_by_age(k, age_yr, p)).sum(axis=0)  # each age dimmed by its transmission
    return -2.5 * np.log10(observed / intrinsic)  # A = -2.5 log10(L_obs / L_int)


@dataclass(frozen=True)
class GalaxySummary:
    """The attenuation curve of one galaxy and the numbers the paper quotes from it."""

    A: np.ndarray  # A_lambda on the full wavelength grid [mag]
    A_V: float  # attenuation at V, an outcome of the geometry and the SFH
    S: float  # the UV-to-optical slope A_1500 / A_V
    curve: np.ndarray  # A_lambda / A_V on the 140-point attenuation-curve grid
    ebv_ratio: float  # nebular over stellar color excess E(B-V)
    young_fraction: np.ndarray  # fraction of the intrinsic light from stars younger than t_bc, per wavelength


def summarize(k, grid, ssp, weights, p):
    """Evaluate the galaxy attenuation curve on the paper grid and summarize it."""
    A = galaxy_attenuation(k, ssp.age_yr, ssp.L_lambda, weights, p)
    i = grid.index  # positions of the landmark wavelengths
    A_lines = -2.5 * np.log10(transmission_lines(k, p))  # the lines see both layers
    balmer_mag = A_lines[i["Hbeta"]] - A_lines[i["Halpha"]]  # the Balmer decrement in magnitudes
    tau_V_gas = balmer_mag / (k[i["Hbeta"]] - k[i["Halpha"]])  # divided by the opacity difference: V-band optical depth of the gas
    ebv_neb = tau_V_gas * (k[i["B"]] - k[i["V"]])  # times k_B - k_V: E(B-V) of the gas
    ebv_star = A[i["B"]] - A[i["V"]]  # the stellar color excess
    w = np.asarray(weights)[:, None]
    young = ssp.age_yr < p.t_bc
    young_fraction = (w[young] * ssp.L_lambda[young]).sum(axis=0) / (w * ssp.L_lambda).sum(axis=0)
    return GalaxySummary(A=A, A_V=A[i["V"]], S=A[i["1500"]] / A[i["V"]], curve=A[: grid.n_curve] / A[i["V"]],
                         ebv_ratio=ebv_neb / ebv_star, young_fraction=young_fraction)
