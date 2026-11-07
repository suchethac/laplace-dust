"""Closed-form derivatives of ln T for the gamma family (the section on what the Laplace form costs).

With T = (1 + theta k)^(-<tau>/theta):

    d ln T / d<tau>  = -ln(1 + theta k) / theta
    d ln T / dtheta  = (<tau>/theta^2) ln(1 + theta k) - (<tau>/theta) k / (1 + theta k)

The derivative with respect to each SFH weight is the attenuated SSP itself, so an SED code needs nothing else.
"""
from __future__ import annotations

from types import ModuleType
from typing import Any

from .backend import array_module

Array = Any  # a numpy or jax array


def dlnT_dtau(k: Array, tau_mean: float, theta: float, xp: ModuleType | None = None) -> Array:
    """Derivative of ln T with respect to the mean column <tau_V>."""
    xp = array_module(xp)  # numpy unless the caller passes jax.numpy
    return -xp.log1p(theta * xp.asarray(k)) / theta  # more column, less transmission, by this much per unit tau


def dlnT_dtheta(k: Array, tau_mean: float, theta: float, xp: ModuleType | None = None) -> Array:
    """Derivative of ln T with respect to the clumpiness theta."""
    xp = array_module(xp)  # numpy unless the caller passes jax.numpy
    k = xp.asarray(k)
    first = (tau_mean / theta**2) * xp.log1p(theta * k)  # from the exponent -tau/theta
    second = (tau_mean / theta) * k / (1.0 + theta * k)  # from the base 1 + theta k
    return first - second  # a wider distribution transmits more at fixed mean column
