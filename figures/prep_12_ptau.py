"""Recompute the data of Figure 12 (fig:ptau): column distributions and the attenuation curves they give.

Writes figures/output/data/12_ptau.json: four families of P(tau_V) and their normalized attenuation curves A(k)/A_V
against the normalized opacity k.  Purely analytic.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy.special import gammaln

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from common import save_data  # noqa: E402
from laplace_dust.families import gamma_unobscured  # noqa: E402

TAU = np.linspace(1e-4, 4, 2000)  # the columns on which the densities are drawn
K = np.linspace(0, 6, 400)  # the opacities of the attenuation curves
C_LEVY = 0.6  # scale of the one-sided stable (Levy, p = 1/2) distribution


def gamma_pdf(t: np.ndarray, mean: float, theta: float) -> np.ndarray:
    """The gamma density with mean and clumpiness theta."""
    a = mean / theta  # the shape parameter
    return np.exp((a - 1) * np.log(t) - t / theta - gammaln(a) - a * np.log(theta))


def A_gamma(k, mean: float, theta: float, fu: float = 0.0):
    """Attenuation (natural log) of gamma columns plus an unobscured fraction."""
    return -np.log(gamma_unobscured(k, mean, theta, fu))  # -ln T


def levy_pdf(t: np.ndarray, c: float) -> np.ndarray:
    """The one-sided stable (Levy) density with index 1/2, whose transform is exp(-c sqrt(k))."""
    return c / (2 * np.sqrt(np.pi)) * t**-1.5 * np.exp(-(c**2) / (4 * t))


def main() -> str:
    """Write the four families."""
    families = [
        dict(name="gamma_0.3", label=r"gamma, $\langle\tau\rangle=1,\ \theta=0.3$",
             pdf=gamma_pdf(TAU, 1, 0.3), curve=A_gamma(K, 1, 0.3) / A_gamma(1, 1, 0.3)),
        dict(name="gamma_1", label=r"gamma, $\theta=1$ (exponential)",
             pdf=gamma_pdf(TAU, 1, 1.0), curve=A_gamma(K, 1, 1) / A_gamma(1, 1, 1)),
        dict(name="gamma_0.3_fu", label=r"gamma $\theta=0.3$ + $f_{\rm u}=0.3$ atom",
             pdf=0.7 * gamma_pdf(TAU, 1, 0.3), curve=A_gamma(K, 1, 0.3, 0.3) / A_gamma(1, 1, 0.3, 0.3), atom=0.3),
        dict(name="levy", label=r"one-sided stable, $p=1/2$ (Levy)", pdf=levy_pdf(TAU, C_LEVY), curve=K**0.5),
    ]
    return save_data("12_ptau", dict(tau=TAU, k=K, families=families, screen_tau=1.0))


if __name__ == "__main__":
    main()
