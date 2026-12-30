"""The Laplace dust model of the paper: two gamma layers of V-band columns at each stellar age.

Stars of age t see their light through two independent layers.  The diffuse dust has columns tau_V drawn from a gamma
distribution with mean m(t) and width theta(t); the birth clouds have a second gamma distribution with mean m_bc e^(-t/10 Myr)
and a constant width theta_bc.  Both layers are transformed at the effective opacity k = k_lambda normalized at V
(equation 28),

    T(k, t) = [1 + theta(t) k]^(-m(t) / theta(t)) * [1 + theta_bc k]^(-m_bc e^(-t / 10 Myr) / theta_bc).

The diffuse mean column falls with age as a power law (equation 23),

    m(t) = m0 (t / 1 Gyr)^(-beta_age),

and its width changes in one transition over about 1 Gyr, from theta0 for the youngest stars to theta0 R for old stars,

    theta(t) = theta0 [1 + (R - 1)(1 - exp(-t / 1 Gyr))],   theta0 = m0 (theta0 / m0),   R = s_old^2 / (theta0 / m0),

where s_old is the relative scatter (standard deviation over mean) of the old-star columns.  R is floored at 0.01; with the default s_old = 0.05 the old-star width is far smaller than theta0, so the diffuse dust in front of old stars is nearly a uniform screen.  The galaxy attenuation curve is
the light-weighted average over ages, so A_V is an outcome of the geometry and the star formation history.
"""
import dataclasses
import math
from dataclasses import dataclass
from importlib.resources import files

import numpy as np

from ._array import namespace
from .families import attenuation, gamma

T_REF_YR = 1.0e9  # reference age of m0: the column at 1 Gyr
T_BC_YR = 1.0e7  # e-folding time of the birth-cloud column
T_THETA_YR = 1.0e9  # e-folding time of the transition from theta0 to theta0 R
AGE_FLOOR_YR = 1.0e6  # ages below 1 Myr use the 1 Myr power-law value (the SSP grid starts near 0)
R_RANGE = (0.01, 5.5)  # below the floor R is set to the floor (s_old = 0.05 gives R < 0.01); the upper end covers RECOMMENDED_RANGES (R = 5.4)

RECOMMENDED_RANGES = {  # flat priors for one galaxy, the paper's Table 3 ("log" = uniform in log10, limits in log10)
    "m0": ("log", -2.0, 1.0),  # 0.01 to 10
    "beta_age": ("linear", 0.0, 0.3),
    "theta_rel": ("log", math.log10(0.6), math.log10(5.5)),
    "m_bc": ("log", math.log10(0.4), math.log10(14.0)),
    "theta_bc_rel": ("log", math.log10(0.3), math.log10(1.9)),
    "s_old": ("linear", 0.0, 1.8),  # the other defaults go with s_old = 0.05
    "f_C": ("linear", 0.0, 1.0),
    "eta": ("linear", 0.0, 1.6),  # for unknown inclination; see scattering_index for a known one
}

PRIOR_SUPPORT = {  # the priors of the paper's calibration of the fiducial model with galaxy populations; for one galaxy use RECOMMENDED_RANGES
    "m0": ("log", -2.0, 1.0),  # diffuse column at 1 Gyr
    "beta_age": ("gaussian", 0.05, 0.075, 0.0, 0.3),  # mean, standard deviation, limits; from the TNG50 images
    "theta_rel": ("log", -0.6, 0.9),  # relative width theta0 / m0 of the youngest stars
    "m_bc": ("log", -2.5, 1.5),  # mean birth-cloud column of the youngest stars
    "theta_bc": ("log", -2.0, 2.0),  # birth-cloud clump depth itself (absolute V-band optical depth)
    "eta": ("linear", 0.0, 1.0),  # scattering index of the effective opacity
}


@dataclass(frozen=True)
class DustParams:
    """The parameters of the model; the defaults are the default values of the paper's Table 3."""

    m0: float = 0.42  # diffuse column at 1 Gyr: a starting value, to be fitted for every galaxy
    beta_age: float = 0.05  # age slope of the diffuse column: m falls as (t / 1 Gyr)^(-beta_age)
    theta_rel: float = 1.25  # relative width theta0 / m0 of the youngest stars' diffuse columns
    m_bc: float = 5.3  # mean birth-cloud column of the youngest stars (absolute V-band optical depth)
    theta_bc_rel: float = 0.75  # birth-cloud clump depth in units of m_bc: theta_bc / m_bc
    s_old: float = 0.05  # relative scatter of the old-star columns: a nearly uniform screen
    f_C: float = 0.5  # small carbonaceous grains relative to the MW
    eta: float = 0.6  # scattering index: 0 = extinction, 1 = absorption opacity

    @property
    def theta0(self):
        """The width of the youngest stars' diffuse columns, theta0 = m0 (theta0 / m0)."""
        return self.m0 * self.theta_rel  # the relative width times the column scale

    @property
    def theta_bc(self):
        """The birth-cloud clump depth, theta_bc = m_bc (theta_bc / m_bc); constant in age."""
        return self.m_bc * self.theta_bc_rel

    @property
    def R(self):
        """The ratio of the old-star width to theta0, R = s_old^2 / (theta0 / m0), limited to R_RANGE.

        Above R_RANGE it raises ValueError; for JAX parameters, which may be traced, it is NaN instead.
        """
        xp = namespace(self.s_old, self.theta_rel)
        if xp is not np:
            on = self.theta_rel != 0
            R = self.s_old**2 / xp.where(on, self.theta_rel, 1.0)
            return xp.where(on, xp.where(R > R_RANGE[1], xp.nan, xp.maximum(R, R_RANGE[0])), R_RANGE[0])
        if self.theta_rel == 0:  # theta0 = 0: the width is zero for every R
            return R_RANGE[0]
        R = self.s_old**2 / self.theta_rel  # so that theta(old) / m(old) = s_old^2 at 1 Gyr
        if R > R_RANGE[1]:
            raise ValueError(f"R = {R:.3g} is above {R_RANGE[1]}: s_old is too large for this theta_rel")
        return max(R, R_RANGE[0])  # the floor: s_old below sqrt(0.01 theta0/m0) gives R = 0.01

    def replace(self, **changes):
        """A copy with some values changed, e.g. FIDUCIAL.replace(beta_age=0.3)."""
        return dataclasses.replace(self, **changes)


FIDUCIAL = DustParams()  # the default values
# FIDUCIAL in versions 0.1.0 and 0.1.1, from an earlier calibration that the paper does not use; kept to reproduce results of those versions.
JOINT_FIT = DustParams(m0=0.50, beta_age=0.13, theta_rel=1.7, m_bc=2.7, theta_bc_rel=0.70, f_C=0.037, eta=0.50)
FIDUCIAL_Z1 = JOINT_FIT.replace(f_C=0.43)  # the same for z ~ 1, as in those versions

# The paper's fit to galaxy populations, for reproducing its figures; not a prior for single galaxies.
POSTERIOR = {  # name -> (median, 16%, 84%), unrounded, of the calibration of the fiducial model; f_C is fixed at 0.5 and s_old at 0.05 in it
    "m0": (0.433829, 0.361591, 0.517448),  # column at 1 Gyr
    "beta_age": (0.042776, 0.011755, 0.107795),  # age slope of the diffuse column
    "theta_rel": (1.241285, 1.006576, 1.745675),  # theta0 / m0
    "m_bc": (5.247439, 3.721472, 6.329904),  # birth-cloud column of the youngest stars
    "theta_bc_rel": (0.733582, 0.635410, 0.845691),  # theta_bc / m_bc
    "sigma_bc": (0.418911, 0.349014, 0.497137),  # scatter of log10 m_bc between galaxies, for populations only
    "eta": (0.619162, 0.490089, 0.730723),  # scattering index
}


def load_posterior():
    """The 2000 shipped draws of the calibration of the fiducial model, float32: one array per name of POSTERIOR (see data/PROVENANCE.md).

    The arrays f_C and f_C_z1 are constant at 0.5: the fit holds f_C fixed, so they are not a constraint.

    They reproduce the paper's figures.  Do not use them as priors for single galaxies.
    """
    with (files("laplace_dust") / "data" / "posterior" / "draws.npz").open("rb") as f:  # a numpy archive
        z = np.load(f)
        return {k: z[k] for k in z.files}  # read while the file is open


def mean_column(age_yr, p):
    """The mean V-band column m(t) of the diffuse dust of stars of age t in years (equation 23)."""
    xp = namespace(age_yr, p.m0, p.beta_age)
    t = xp.asarray(age_yr, dtype=float)  # ages in years
    return p.m0 * (xp.maximum(t, AGE_FLOOR_YR) / T_REF_YR) ** (-p.beta_age)  # (t / 1 Gyr)^(-beta), floored at 1 Myr


def birth_column(age_yr, p):
    """The mean V-band column m_bc e^(-t / 10 Myr) of the birth clouds of stars of age t in years."""
    xp = namespace(age_yr, p.m_bc)
    return p.m_bc * xp.exp(-xp.asarray(age_yr, dtype=float) / T_BC_YR)  # gone after a few 10 Myr


def column_width(age_yr, p):
    """The width theta(t) = Var(tau_V) / <tau_V> of the diffuse columns of stars of age t in years (equation 25)."""
    xp = namespace(age_yr)
    t = xp.asarray(age_yr, dtype=float)  # ages in years
    growth = 1.0 - xp.exp(-t / T_THETA_YR)  # the fraction of the transition completed at age t
    return p.theta0 * (1.0 + (p.R - 1.0) * growth)  # from theta0 to theta0 R


def transmission_by_age(k, age_yr, p):
    """T(k, t) for every age, shape (n_age, n_wavelength): the diffuse and birth-cloud gamma transforms multiplied (equation 28)."""
    m = mean_column(age_yr, p)[:, None]  # (n_age, 1): mean diffuse column of each age
    theta = column_width(age_yr, p)[:, None]  # (n_age, 1): width of each age
    m_bc = birth_column(age_yr, p)[:, None]  # (n_age, 1): mean birth-cloud column of each age
    k = namespace(k).asarray(k)[None, :]  # (1, n_wavelength)
    return gamma(k, m, theta) * gamma(k, m_bc, p.theta_bc)  # diffuse transmission times birth-cloud transmission


def _transmission(k, age_yr, p):
    """T(k, t) from the parameters of the Laplace dust model, or p itself when it is already an array of transmissions."""
    if isinstance(p, DustParams):
        return transmission_by_age(k, age_yr, p)
    shape = (len(age_yr), len(k))
    if np.shape(p) != shape:
        raise ValueError(f"the transmissions have shape {np.shape(p)}; (n_age, n_wavelength) is {shape}")
    return p


def columns_by_age(star_age_yr, tau_V, mass, age_yr, tau_edges=None):
    """The table P(tau_V | t) of a simulated galaxy.  Returns tau_edges, P of shape (len(age_yr), n_bins) with rows that sum
    to 1, and the mass formed at each age, which is the weights argument of galaxy_sed and galaxy_attenuation.

    star_age_yr, tau_V and mass describe the star particles: the age, the V-band optical depth in front of each one, and the
    mass formed.  age_yr are the increasing ages of your stellar spectra; each particle goes to the nearest one in log age.  An
    age without particles takes the row of the nearest age that has some.
    """
    star_age_yr, tau_V, mass, age_yr = (np.asarray(a, dtype=float) for a in (star_age_yr, tau_V, mass, age_yr))
    if np.any(tau_V < 0) or not np.all(np.isfinite(tau_V)):
        raise ValueError("tau_V must be finite and not negative")
    if not np.all(np.isfinite(star_age_yr)) or not np.all(np.isfinite(mass) & (mass >= 0)):
        raise ValueError("star_age_yr and mass must be finite, and mass not negative")
    if not np.all(np.diff(age_yr) > 0):
        raise ValueError("age_yr must increase")
    if tau_edges is None:  # 40 bins per decade from 1e-3; the first bin starts at zero
        top = max(1.001 * tau_V.max(), 1e-2)
        tau_edges = np.concatenate([[0.0], np.geomspace(1e-3, top, int(np.ceil(40 * np.log10(top / 1e-3))) + 1)])
    tau_edges = np.asarray(tau_edges, dtype=float)
    if tau_V.min() < tau_edges[0] or tau_V.max() > tau_edges[-1]:
        raise ValueError("some columns are outside tau_edges")
    log_age = np.log(np.maximum(age_yr, 1.0))
    row = np.searchsorted(0.5 * (log_age[1:] + log_age[:-1]), np.log(np.maximum(star_age_yr, 1.0)))
    P = np.histogram2d(row, tau_V, bins=[np.arange(age_yr.size + 1) - 0.5, tau_edges], weights=mass)[0]
    total = P.sum(axis=1)
    filled = np.flatnonzero(total > 0)
    if filled.size == 0:
        raise ValueError("the star particles have no mass")
    nearest = filled[np.abs(log_age[:, None] - log_age[filled]).argmin(axis=1)]
    return tau_edges, P[nearest] / total[nearest, None], total


def galaxy_sed(k, age_yr, L_lambda, weights, p):
    """The SED of a galaxy seen through its dust (equation 9); the arguments are those of galaxy_attenuation."""
    w = namespace(weights).asarray(weights)[:, None]  # ready to broadcast over wavelength
    return (w * L_lambda * _transmission(k, age_yr, p)).sum(axis=0)  # each age dimmed by its transmission


def galaxy_attenuation(k, age_yr, L_lambda, weights, p):
    """The galaxy attenuation curve A_lambda in magnitudes (equations 1 and 9).

    L_lambda has shape (n_age, n_wavelength) and weights (n_age,) is the mass formed in each age bin.  p is a DustParams, or
    an array of transmissions T(k, t) of shape (n_age, n_wavelength) from any column distribution.
    """
    w = namespace(weights).asarray(weights)[:, None]  # ready to broadcast over wavelength
    intrinsic = (w * L_lambda).sum(axis=0)  # the SED without dust
    return attenuation(galaxy_sed(k, age_yr, L_lambda, weights, p) / intrinsic)  # A = -2.5 log10(L_obs / L_int)


def transmission_lines(k, age_yr, Q_ion, weights, p):
    """What nebular lines see: the transmission averaged over ages with the ionizing photons as weights (n_wavelength,).

    p is a DustParams or an array of transmissions, as in galaxy_attenuation.
    """
    Q_relative = Q_ion / Q_ion.max()  # photon rates near 1e46 would overflow in the 32-bit default of JAX
    w = namespace(weights, Q_ion).asarray(weights) * Q_relative  # line luminosity of each age is proportional to its ionizing photons
    return (w[:, None] * _transmission(k, age_yr, p)).sum(axis=0) / w.sum()  # the photon-weighted mean of T


@dataclass(frozen=True)
class GalaxySummary:
    """The attenuation curve of one galaxy and the numbers the paper quotes from it."""

    A: np.ndarray  # A_lambda on the full wavelength grid [mag]
    A_V: float  # attenuation at V, an outcome of the geometry and the SFH
    S: float  # the UV-to-optical slope A_1500 / A_V
    curve: np.ndarray  # A_lambda / A_V on the 140-point attenuation-curve grid
    ebv_ratio: float  # nebular over stellar color excess E(B-V)


def summarize(k, grid, ssp, weights, p):
    """Evaluate the galaxy attenuation curve on the paper grid and summarize it; p is as in galaxy_attenuation."""
    A = galaxy_attenuation(k, ssp.age_yr, ssp.L_lambda, weights, p)  # the galaxy curve
    i = grid.index  # positions of the landmark wavelengths
    A_lines = attenuation(transmission_lines(k, ssp.age_yr, ssp.Q_ion, weights, p))  # what the lines see
    balmer_mag = A_lines[i["Hbeta"]] - A_lines[i["Halpha"]]  # the Balmer decrement in magnitudes
    tau_V_gas = balmer_mag / (k[i["Hbeta"]] - k[i["Halpha"]])  # divided by the opacity difference: V-band depth of the gas
    ebv_neb = tau_V_gas * (k[i["B"]] - k[i["V"]])  # times k_B - k_V: E(B-V) of the gas
    ebv_star = A[i["B"]] - A[i["V"]]  # the stellar color excess
    return GalaxySummary(A=A, A_V=A[i["V"]], S=A[i["1500"]] / A[i["V"]], curve=A[: grid.n_curve] / A[i["V"]],
                         ebv_ratio=ebv_neb / ebv_star)
