"""Recompute the data of Figure 12 (fig:ptau): column distributions and the attenuation curves they give.

Writes figures/output/data/12_ptau.json: four families of P(tau_V) and their normalized attenuation curves A(k)/A_V
against the normalized opacity k.  Purely analytic.
"""
import os
import sys

import numpy as np
from scipy.special import gammaln

HERE = os.path.dirname(os.path.abspath(__file__))  # the figures/ folder
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # so that the sibling modules are found from any working directory
from common import save_data  # noqa: E402
from laplace_dust.families import gamma_unobscured, stable  # noqa: E402

TAU = np.linspace(1e-4, 4, 2000)  # the columns on which the densities are drawn
K = np.linspace(0, 6, 400)  # the opacities of the attenuation curves
C_LEVY = 0.6  # scale of the one-sided stable (Levy, p = 1/2) distribution
F_U = 0.3  # unobscured fraction of the third family


def gamma_pdf(tau, mean, theta):
    """The gamma density with mean column and clumpiness theta."""
    shape = mean / theta  # the shape parameter of the gamma distribution
    return np.exp((shape - 1) * np.log(tau) - tau / theta - gammaln(shape) - shape * np.log(theta))


def log_attenuation_gamma(k, mean, theta, f_u=0.0):
    """Attenuation in natural-log units, -ln T, of gamma columns plus an unobscured fraction."""
    return -np.log(gamma_unobscured(k, mean, theta, f_u))


def levy_pdf(tau, scale):
    """The one-sided stable (Levy) density with index 1/2, whose transform is exp(-scale sqrt(k))."""
    return scale / (2 * np.sqrt(np.pi)) * tau**-1.5 * np.exp(-(scale**2) / (4 * tau))


def main():
    """Write the four families."""
    # each attenuation curve is -ln T(k) divided by its value at k = 1, so that it reads A_lambda / A_V
    narrow = log_attenuation_gamma(K, 1, 0.3) / log_attenuation_gamma(1, 1, 0.3)
    exponential = log_attenuation_gamma(K, 1, 1) / log_attenuation_gamma(1, 1, 1)
    with_spike = log_attenuation_gamma(K, 1, 0.3, F_U) / log_attenuation_gamma(1, 1, 0.3, F_U)
    families = [
        dict(name="gamma_0.3", label=r"gamma, $\langle\tau\rangle=1,\ \theta=0.3$",
             pdf=gamma_pdf(TAU, 1, 0.3), curve=narrow),
        dict(name="gamma_1", label=r"gamma, $\theta=1$ (exponential)",
             pdf=gamma_pdf(TAU, 1, 1.0), curve=exponential),
        dict(name="gamma_0.3_fu", label=r"gamma $\theta=0.3$ + $f_{\rm u}=0.3$ atom",
             pdf=(1 - F_U) * gamma_pdf(TAU, 1, 0.3), curve=with_spike, atom=F_U),
        dict(name="levy", label=r"one-sided stable, $p=1/2$ (Levy)", pdf=levy_pdf(TAU, C_LEVY), curve=-np.log(stable(K, C_LEVY, 0.5)) / C_LEVY),
    ]
    return save_data("12_ptau", dict(tau=TAU, k=K, families=families, screen_tau=1.0))


if __name__ == "__main__":
    main()
