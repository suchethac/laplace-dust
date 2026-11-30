"""The model of the paper: one gamma distribution of V-band columns at each stellar age.

Stars of age t see columns tau_V drawn from a gamma distribution with mean m(t) and width theta(t), so their light is
transmitted by the Laplace transform of that distribution (eq:Tgamma),

    T(k, t) = (1 + theta(t) k)^(-m(t) / theta(t)),

at the effective opacity k = k_lambda normalized at V.  The mean column falls with age as a power law and carries a
birth-cloud term that fades within 10 Myr (eq:mt),

    m(t) = m0 [(t / 1 Gyr)^(-beta) + A_bc exp(-t / 10 Myr)],

and the width rises from theta0 for the youngest stars to theta0 R for old stars over about 1 Gyr (eq:thetat),

    theta(t) = theta0 [1 + (R - 1)(1 - exp(-t / 1 Gyr))],   theta0 = m0 (theta0/m0),   R = s_old^2 / (theta0/m0),

where s_old is the relative scatter (standard deviation over mean) of the old-star columns.  The galaxy attenuation curve is
the light-weighted average over ages (eq:Agal), so A_V is an outcome of the geometry and the star formation history.
"""
import dataclasses
from dataclasses import dataclass

import numpy as np

from .families import gamma

T_REF_YR = 1.0e9  # reference age of m0: the column at 1 Gyr
T_BC_YR = 1.0e7  # e-folding time of the birth-cloud term in m(t)
T_THETA_YR = 1.0e9  # e-folding time over which the width grows from theta0 to theta0 R
AGE_FLOOR_YR = 1.0e6  # ages below 1 Myr use the 1 Myr power-law term (the SSP grid starts near 0)

PRIOR_SUPPORT = {  # the priors of the paper's table of parameters (uniform; "log" = uniform in log10)
    "m0": ("log", -2.0, 1.0),  # column at 1 Gyr
    "beta": ("linear", 0.0, 0.3),  # age slope of the column
    "A_bc": ("log", -0.2, 1.0),  # birth-cloud column relative to m0
    "theta_rel": ("log", -0.6, 0.9),  # relative width theta0 / m0
    "s_old": ("linear", 0.0, 1.73),  # relative scatter of the old-star columns, up to sqrt(3)
    "f_C": ("linear", 0.0, 1.5),  # small carbonaceous grains relative to the MW (the paper uses [0, 1] at both epochs)
    "eta": ("linear", 0.0, 2.0),  # scattering index of the effective opacity
}


@dataclass(frozen=True)
class DustParams:
    """The seven parameters of the model; the defaults are the joint posterior medians of the paper (z ~ 0 grains)."""

    m0: float = 0.53  # column at 1 Gyr
    beta: float = 0.19  # age slope of the column: m falls as (t / 1 Gyr)^(-beta)
    A_bc: float = 4.3  # birth-cloud column in units of m0, fading as exp(-t / 10 Myr)
    theta_rel: float = 3.4  # relative width theta0 / m0 of the youngest stars' columns
    s_old: float = 0.54  # relative scatter of the old-star columns (the paper's limit is s_old < 1.05; 0.54 is drawn)
    f_C: float = 0.18  # small carbonaceous grains relative to the MW at z ~ 0 (0.49 at z ~ 1)
    eta: float = 0.90  # scattering index: 0 = extinction, 1 = absorption opacity

    @property
    def theta0(self):
        """The width of the youngest stars' columns, theta0 = m0 (theta0 / m0)."""
        return self.m0 * self.theta_rel  # the relative width times the column scale

    @property
    def R(self):
        """The ratio of the old-star width to theta0, R = s_old^2 / (theta0 / m0)."""
        return self.s_old**2 / self.theta_rel  # so that theta(old) / m(old) = s_old^2 at 1 Gyr

    def replace(self, **changes):
        """A copy with some values changed, e.g. FIDUCIAL.replace(beta=0.3)."""
        return dataclasses.replace(self, **changes)


FIDUCIAL = DustParams()  # the joint fit of the paper with z ~ 0 grains
FIDUCIAL_Z1 = FIDUCIAL.replace(f_C=0.49)  # the same geometry with the z ~ 1 grains (the KC13 stacks)


def mean_column(age_yr, p):
    """The mean V-band column m(t) of stars of age t in years (eq:mt)."""
    t = np.asarray(age_yr, dtype=float)  # ages in years
    power_law = (np.maximum(t, AGE_FLOOR_YR) / T_REF_YR) ** (-p.beta)  # (t / 1 Gyr)^(-beta), floored at 1 Myr
    birth_cloud = p.A_bc * np.exp(-t / T_BC_YR)  # the birth-cloud term, gone after a few 10 Myr
    return p.m0 * (power_law + birth_cloud)  # both in units of m0


def column_width(age_yr, p):
    """The width theta(t) = Var(tau_V) / <tau_V> of the columns of stars of age t in years (eq:thetat)."""
    t = np.asarray(age_yr, dtype=float)  # ages in years
    growth = 1.0 - np.exp(-t / T_THETA_YR)  # 0 for the youngest stars, 1 for old stars
    return p.theta0 * (1.0 + (p.R - 1.0) * growth)  # from theta0 to theta0 R


def transmission_by_age(k, age_yr, p):
    """T(k, t) for every age, shape (n_age, n_wavelength): the gamma transform at each age's m(t) and theta(t) (eq:Tgamma)."""
    m = mean_column(age_yr, p)[:, None]  # (n_age, 1): mean column of each age
    theta = column_width(age_yr, p)[:, None]  # (n_age, 1): width of each age
    return gamma(np.asarray(k)[None, :], m, theta)  # (1 + theta k)^(-m / theta), broadcast over wavelength


def galaxy_attenuation(k, age_yr, L_lambda, weights, p):
    """The galaxy attenuation curve A_lambda in magnitudes (eq:Agal).

    L_lambda has shape (n_age, n_wavelength) and weights (n_age,) is the mass formed in each age bin.
    """
    w = np.asarray(weights)[:, None]  # ready to broadcast over wavelength
    intrinsic = (w * L_lambda).sum(axis=0)  # the SED without dust
    observed = (w * L_lambda * transmission_by_age(k, age_yr, p)).sum(axis=0)  # each age dimmed by its transmission
    return -2.5 * np.log10(observed / intrinsic)  # A = -2.5 log10(L_obs / L_int)


def transmission_lines(k, age_yr, Q_ion, weights, p):
    """What nebular lines see: the transmission averaged over ages with the ionizing photons as weights (n_wavelength,)."""
    w = np.asarray(weights) * np.asarray(Q_ion)  # line luminosity of each age is proportional to its ionizing photons
    return (w[:, None] * transmission_by_age(k, age_yr, p)).sum(axis=0) / w.sum()  # the photon-weighted mean of T


@dataclass(frozen=True)
class GalaxySummary:
    """The attenuation curve of one galaxy and the numbers the paper quotes from it."""

    A: np.ndarray  # A_lambda on the full wavelength grid [mag]
    A_V: float  # attenuation at V, an outcome of the geometry and the SFH
    S: float  # the UV-to-optical slope A_1500 / A_V
    curve: np.ndarray  # A_lambda / A_V on the 140-point attenuation-curve grid
    ebv_ratio: float  # nebular over stellar color excess E(B-V)


def summarize(k, grid, ssp, weights, p):
    """Evaluate the galaxy attenuation curve on the paper grid and summarize it."""
    A = galaxy_attenuation(k, ssp.age_yr, ssp.L_lambda, weights, p)  # the galaxy curve
    i = grid.index  # positions of the landmark wavelengths
    A_lines = -2.5 * np.log10(transmission_lines(k, ssp.age_yr, ssp.Q_ion, weights, p))  # what the lines see
    balmer_mag = A_lines[i["Hbeta"]] - A_lines[i["Halpha"]]  # the Balmer decrement in magnitudes
    tau_V_gas = balmer_mag / (k[i["Hbeta"]] - k[i["Halpha"]])  # divided by the opacity difference: V-band depth of the gas
    ebv_neb = tau_V_gas * (k[i["B"]] - k[i["V"]])  # times k_B - k_V: E(B-V) of the gas
    ebv_star = A[i["B"]] - A[i["V"]]  # the stellar color excess
    return GalaxySummary(A=A, A_V=A[i["V"]], S=A[i["1500"]] / A[i["V"]], curve=A[: grid.n_curve] / A[i["V"]],
                         ebv_ratio=ebv_neb / ebv_star)
