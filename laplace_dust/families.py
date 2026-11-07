"""Closed-form transmissions of the usual column distributions (Table "Sightline distributions" of the paper).

The light of stars seen through a distribution P(tau_V) of V-band optical depths escapes with the fraction

    T(k) = <exp(-k tau_V)> = int_0^inf P(tau_V) exp(-k tau_V) dtau_V,

which is the Laplace transform of P evaluated at the opacity k = kappa_lambda / kappa_V normalized at V (eq:T,
eq:Tlaplace).  Each function below returns T for one family, with ``k`` any array of opacities.  Two rules hold for
every family: independent layers multiply (``layers``), and a mixture of geometries is a weighted sum (``mixture``).
Attenuation in magnitudes is A = -2.5 log10 T (``attenuation``).
"""
from __future__ import annotations

from functools import reduce
from types import ModuleType
from typing import Any, Sequence

import numpy as np

from .backend import array_module

Array = Any  # a numpy or jax array; the functions work with either


def screen(k: Array, tau0: float, xp: ModuleType | None = None) -> Array:
    """Uniform screen: every star behind the same column tau0, so attenuation equals extinction."""
    xp = array_module(xp)  # numpy unless the caller passes jax.numpy
    return xp.exp(-tau0 * xp.asarray(k))  # T = exp(-tau0 k)


def covering(k: Array, tau0: float, f_u: float, xp: ModuleType | None = None) -> Array:
    """Covering fraction: a fraction f_u of the light sees no dust, the rest a uniform screen tau0."""
    return f_u + (1.0 - f_u) * screen(k, tau0, xp)  # T = f_u + (1 - f_u) exp(-tau0 k)


def gamma(k: Array, tau_mean: float, theta: float, xp: ModuleType | None = None) -> Array:
    """Gamma distribution of columns with mean tau_mean and clumpiness theta = Var(tau_V) / <tau_V>.

    T = (1 + theta k)^(-tau_mean / theta), written as exp(-(tau_mean / theta) log1p(theta k)) so that theta -> 0
    recovers the screen exp(-tau_mean k) without loss of precision.
    """
    xp = array_module(xp)  # numpy unless the caller passes jax.numpy
    if isinstance(theta, (int, float)) and theta <= 0.0:  # a zero or negative width is not a distribution
        raise ValueError(f"theta must be positive (got {theta}); use screen() for a single column")
    shape = tau_mean / theta  # the gamma shape parameter <tau_V>/theta (large shape = nearly uniform columns)
    return xp.exp(-shape * xp.log1p(theta * xp.asarray(k)))  # (1 + theta k)^(-shape), stable for tiny theta


def gamma_unobscured(k: Array, tau_mean: float, theta: float, f_u: float, xp: ModuleType | None = None) -> Array:
    """Gamma columns plus a fraction f_u of light at zero column: the diffuse dust of the fiducial model (eq:Td)."""
    return f_u + (1.0 - f_u) * gamma(k, tau_mean, theta, xp)  # the spike at tau_V = 0 transmits everything


def poisson_clumps(k: Array, n_clumps: float, tau_clump: float, xp: ModuleType | None = None) -> Array:
    """Poisson-distributed clumps (Natta & Panagia 1984): on average n_clumps clumps of depth tau_clump per sightline."""
    xp = array_module(xp)  # numpy unless the caller passes jax.numpy
    return xp.exp(-n_clumps * (1.0 - xp.exp(-tau_clump * xp.asarray(k))))  # T = exp[-N (1 - exp(-tau_c k))]


def slab(k: Array, tau0: float, xp: ModuleType | None = None) -> Array:
    """Stars mixed uniformly in a dust slab of total column tau0: tau_V uniform on [0, tau0] (Hahn et al. 2021)."""
    xp = array_module(xp)  # numpy unless the caller passes jax.numpy
    x = tau0 * xp.asarray(k)  # the slab optical depth at this wavelength
    small = x < 1e-6  # where the ratio (1 - e^-x)/x would lose precision
    x_safe = xp.where(small, 1.0, x)  # avoid dividing by zero inside where()
    return xp.where(small, 1.0 - 0.5 * x, (1.0 - xp.exp(-x_safe)) / x_safe)  # T = (1 - e^-x)/x, series near 0


def sphere(k: Array, tau0: float, xp: ModuleType | None = None) -> Array:
    """Stars mixed uniformly in a dusty sphere of radial column tau0 (Osterbrock 1989; Varosi & Dwek 1999, Eq. 19)."""
    xp = array_module(xp)  # numpy unless the caller passes jax.numpy
    x = tau0 * xp.asarray(k)  # the radial optical depth at this wavelength
    small = x < 0.02  # below this the closed form cancels catastrophically; use its series instead
    x_safe = xp.where(small, 1.0, x)  # avoid dividing by zero inside where()
    closed = 3.0 * (2.0 * x_safe**2 - 1.0 + (2.0 * x_safe + 1.0) * xp.exp(-2.0 * x_safe)) / (8.0 * x_safe**3)
    series = 1.0 - 0.75 * x + 0.4 * x**2 - x**3 / 6.0  # Taylor expansion of the same expression about x = 0
    return xp.where(small, series, closed)  # T = 3[2x^2 - 1 + (2x + 1) e^-2x] / (8 x^3)


def stable(k: Array, a: float, p: float, xp: ModuleType | None = None) -> Array:
    """One-sided stable distribution of columns: a power-law attenuation curve T = exp(-a k^p), 0 < p <= 1."""
    xp = array_module(xp)  # numpy unless the caller passes jax.numpy
    return xp.exp(-a * xp.asarray(k) ** p)  # the Laplace transform of a one-sided stable density


def tempered_stable(k: Array, a: float, b: float, p: float, xp: ModuleType | None = None) -> Array:
    """Tempered stable columns: the stable form with a maximum column of order 1/b, T = exp{-a[(k + b)^p - b^p]}."""
    xp = array_module(xp)  # numpy unless the caller passes jax.numpy
    return xp.exp(-a * ((xp.asarray(k) + b) ** p - b**p))  # reduces to stable() when b = 0


def lognormal(k: Array, mu: float, sigma: float, n_nodes: int = 40) -> np.ndarray:
    """Lognormal columns (turbulent screens; Fischera & Dopita 2003), by Gauss-Hermite quadrature (numpy only)."""
    x, w = np.polynomial.hermite.hermgauss(n_nodes)  # nodes and weights for int exp(-x^2) f(x) dx
    tau = np.exp(mu + np.sqrt(2.0) * sigma * x)  # the column at each node: ln tau ~ Normal(mu, sigma)
    integrand = np.exp(-np.asarray(k)[..., None] * tau)  # exp(-k tau) at every node, k on the leading axes
    return (integrand * w).sum(axis=-1) / np.sqrt(np.pi)  # the quadrature sum, normalized


def laplace_numeric(k: Array, tau: Array, weights: Array, xp: ModuleType | None = None) -> Array:
    """The transform of any sampled distribution: columns tau_i carrying light weights w_i (a histogram or particles).

    T(k) = sum_i w_i exp(-k tau_i) / sum_i w_i.  ``k`` keeps its shape; ``tau`` and ``weights`` are 1-d.
    """
    xp = array_module(xp)  # numpy unless the caller passes jax.numpy
    tau, weights = xp.asarray(tau), xp.asarray(weights)  # one column and one weight per sightline
    transmitted = weights * xp.exp(-xp.asarray(k)[..., None] * tau)  # light that escapes through each sightline
    return transmitted.sum(axis=-1) / weights.sum()  # the light-weighted mean transmission (eq:T)


def layers(*transmissions: Array) -> Array:
    """Independent dust layers multiply: a birth cloud and then the diffuse dust give T = T_bc T_d."""
    return reduce(lambda a, b: a * b, transmissions)  # the columns add, so the transmissions multiply


def mixture(weights: Sequence[float], *transmissions: Array) -> Array:
    """A mixture of geometries: a fraction w_j of the light sees geometry j, so T = sum_j w_j T_j."""
    if abs(float(np.sum(weights)) - 1.0) > 1e-8:  # the fractions must account for all the light
        raise ValueError(f"mixture weights must sum to 1 (got {float(np.sum(weights))})")
    if len(weights) != len(transmissions):  # one weight per geometry
        raise ValueError("one weight per transmission is required")
    return reduce(lambda a, b: a + b, (w * T for w, T in zip(weights, transmissions)))  # the weighted sum


def attenuation(transmission: Array, xp: ModuleType | None = None) -> Array:
    """Attenuation in magnitudes, A = -2.5 log10 T (eq:Adef)."""
    xp = array_module(xp)  # numpy unless the caller passes jax.numpy
    return -2.5 * xp.log10(xp.asarray(transmission))  # the definition of attenuation
