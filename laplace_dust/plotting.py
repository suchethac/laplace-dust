"""Plots of the paper's Table 1: the column distribution of each star-dust geometry and the attenuation curve it gives.

Needs matplotlib: pip install "laplace-dust[plot]".
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import families
from .grains import V_BAND_A, extinction_curve, load_wd01

DARK, LIGHT, ORANGE = "#08306b", "#9ecae1", "#e6550d"


@dataclass(frozen=True)
class Geometry:
    """One row of Table 1: its transmission T(k, **parameters), random columns drawn from it, and example parameters."""

    label: str
    transmission: Callable
    draw: Callable  # draw(rng, n, **parameters) -> n columns tau_V
    parameters: dict  # the example values; every one has a mean column of 1


def _draw_covering(rng, n, tau0, f_u):
    return np.where(rng.random(n) < f_u, 0.0, tau0)


def _draw_sphere(rng, n, tau0):
    points = rng.normal(size=(n, 3))
    points *= (rng.random(n) ** (1 / 3) / np.linalg.norm(points, axis=1))[:, None]  # uniform in the unit sphere
    x, y, z = points.T
    return tau0 * (np.sqrt(1 - x**2 - y**2) - z)


def _draw_clumps(rng, n, n_clumps, depths):
    """The summed depth of a Poisson number of clumps per sightline; depths(size) draws the depth of each clump."""
    hits = rng.poisson(n_clumps, n)
    return np.bincount(np.repeat(np.arange(n), hits), weights=depths(hits.sum()), minlength=n)


def _draw_gamma(rng, n, tau_mean, theta):
    return rng.gamma(tau_mean / theta, theta, n) if theta > 0 else np.full(n, tau_mean)


def _draw_mega_grains(rng, n, n_clumps, tau_clump, tau_icm):
    return tau_icm + _draw_clumps(rng, n, n_clumps, lambda size: 2 * tau_clump * np.sqrt(rng.random(size)))


def _draw_clump_spectrum(rng, n, tau_mean, theta, alpha):
    if alpha > 0:
        raise ValueError("the columns can be drawn only for alpha <= 0 (clump_spectrum itself takes any alpha < 1)")
    if alpha == 0 or theta == 0:
        return _draw_gamma(rng, n, tau_mean, theta)
    return _draw_clumps(rng, n, tau_mean / (-alpha * theta), lambda size: rng.gamma(-alpha, theta, size))


def _layers(k, tau_mean, theta, tau0):
    return families.layers(families.gamma(k, tau_mean, theta), families.screen(k, tau0))


GEOMETRIES = {
    "screen": Geometry("uniform screen", families.screen, lambda rng, n, tau0: np.full(n, tau0), {"tau0": 1.0}),
    "covering": Geometry("covering fraction", families.covering, _draw_covering, {"tau0": 4 / 3, "f_u": 0.25}),
    "slab": Geometry("stars mixed in a slab", families.slab, lambda rng, n, tau0: tau0 * rng.random(n), {"tau0": 2.0}),
    "sphere": Geometry("stars mixed in a sphere", families.sphere, _draw_sphere, {"tau0": 4 / 3}),
    "beta": Geometry("beta distribution", families.beta, lambda rng, n, tau_max, a, b: tau_max * rng.beta(a, b, n),
                     {"tau_max": 3.0, "a": 1.5, "b": 3.0}),
    "poisson_clumps": Geometry("Poisson clumps", families.poisson_clumps,
                               lambda rng, n, n_clumps, tau_clump: tau_clump * rng.poisson(n_clumps, n), {"n_clumps": 2.0, "tau_clump": 0.5}),
    "gamma": Geometry("gamma", families.gamma, _draw_gamma, {"tau_mean": 1.0, "theta": 0.7}),
    "gamma_unobscured": Geometry("gamma plus unobscured", families.gamma_unobscured,
                                 lambda rng, n, tau_mean, theta, f_u: np.where(rng.random(n) < f_u, 0.0, _draw_gamma(rng, n, tau_mean, theta)),
                                 {"tau_mean": 4 / 3, "theta": 0.5, "f_u": 0.25}),
    "mega_grains": Geometry("mega-grains", families.mega_grains, _draw_mega_grains, {"n_clumps": 1.5, "tau_clump": 0.4, "tau_icm": 0.2}),
    "lognormal": Geometry("lognormal", families.lognormal, lambda rng, n, mu, sigma: rng.lognormal(mu, sigma, n), {"mu": -0.32, "sigma": 0.8}),
    "layers": Geometry("two layers: gamma and screen", _layers,
                       lambda rng, n, tau_mean, theta, tau0: tau0 + _draw_gamma(rng, n, tau_mean, theta), {"tau_mean": 0.6, "theta": 0.4, "tau0": 0.4}),
    "clump_spectrum": Geometry("clumps with a spectrum of depths", families.clump_spectrum, _draw_clump_spectrum,
                               {"tau_mean": 1.0, "theta": 0.8, "alpha": -0.5}),
}


def plot_columns(tau_V, weights=None, ax=None, tau_max=4.0, bins=60):
    """Draw a column distribution from a sample of columns: a histogram, with a stem for each column that repeats (a delta function)."""
    ax = _axes(ax)
    tau_V = np.asarray(tau_V, dtype=float)
    weights = np.ones(tau_V.size) if weights is None else np.asarray(weights, dtype=float)
    values, index, counts = np.unique(tau_V, return_inverse=True, return_counts=True)
    share = np.bincount(index, weights=weights) / weights.sum()
    spike = counts > max(1, 1e-4 * tau_V.size)
    edges = np.linspace(0, tau_max, bins + 1)
    density = np.histogram(values[~spike], edges, weights=share[~spike])[0] / np.diff(edges)
    if density.any():
        ax.stairs(density, edges, fill=True, color=LIGHT)
        ax.stairs(density, edges, color=DARK, lw=1.2)
    spike &= values <= tau_max
    if spike.any():
        ax.vlines(values[spike], 0, share[spike], color=ORANGE, lw=2)
        ax.plot(values[spike], share[spike], "o", color=ORANGE, ms=5, clip_on=False, zorder=3)
    ax.set(xlim=(0, tau_max), ylim=(0, 1.35 * max(density.max(), share[spike].max(initial=0.0))),
           xlabel=r"V-band optical depth $\tau_V$", ylabel=r"$P(\tau_V)$")
    return ax


def plot_curve(transmission, wavelength_A=None, extinction=None, ax=None):
    """Draw the attenuation curve A_lambda / A_V of a transmission function T(k), with the opacity of the grains it starts from."""
    ax = _axes(ax)
    wavelength_A, extinction = _opacity(wavelength_A, extinction)
    A, A_V = families.attenuation(transmission(extinction)), float(families.attenuation(transmission(np.ones(1)))[0])
    x = 1e4 / wavelength_A
    ax.plot(x, extinction, "k:", lw=1.2, label="opacity of the grains")
    ax.plot(x, A / A_V, color=DARK, lw=2, label=f"$A_V$ = {A_V:.2f}")
    ax.set(xlim=(x.min(), x.max()), ylim=(0, 1.35 * extinction.max()), xlabel=r"$1/\lambda$ [$\mu$m$^{-1}$]", ylabel=r"$A_\lambda/A_V$")
    ax.legend(loc="upper left", frameon=False)
    return ax


def plot_geometry(name, wavelength_A=None, extinction=None, axes=None, mean_column=None, n=500_000, **parameters):
    """Draw one geometry of Table 1: its column distribution and its attenuation curve.  Returns the two axes.

    name is a key of GEOMETRIES and the parameters are those of the function of that name, e.g. plot_geometry("gamma", theta=2).
    mean_column, if given, multiplies all the columns so that their mean has this value.
    extinction is kappa / kappa_V at wavelength_A (the Milky Way by default).
    """
    import matplotlib.pyplot as plt

    if name not in GEOMETRIES:
        raise ValueError(f"unknown geometry {name!r}; choose from {', '.join(GEOMETRIES)}")
    g = GEOMETRIES[name]
    unknown = set(parameters) - set(g.parameters)
    if unknown:
        raise ValueError(f"{name} does not use {sorted(unknown)}; its parameters are {', '.join(g.parameters)}")
    p = {**g.parameters, **parameters}
    tau = g.draw(np.random.default_rng(0), n, **p)
    if tau.mean() == 0:
        raise ValueError(f"{name} has no dust with these parameters")
    scale = 1.0 if mean_column is None else mean_column / tau.mean()
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    plot_columns(scale * tau, ax=axes[0], tau_max=4.0 * scale * tau.mean())
    axes[0].text(0.97, 0.94, g.label, transform=axes[0].transAxes, ha="right", va="top")
    plot_curve(lambda k: g.transmission(scale * k, **p), wavelength_A, extinction, axes[1])
    return axes


def plot_table1(names=None, mean_column=1.0, wavelength_A=None, extinction=None):
    """Draw every geometry of Table 1 (or those in names) at the same mean column.  Returns the figure."""
    import matplotlib.pyplot as plt

    names = list(GEOMETRIES) if names is None else list(names)
    rows = -(-len(names) // 2)
    fig, axes = plt.subplots(rows, 4, figsize=(14, 2.7 * rows), squeeze=False, layout="constrained")
    pairs = axes.reshape(-1, 2)
    for name, pair in zip(names, pairs):
        plot_geometry(name, wavelength_A, extinction, pair, mean_column)
    for ax in pairs[len(names):].flat:
        ax.set_axis_off()
    for ax in axes[:-1].flat:
        ax.set_xlabel("")
    return fig


def _axes(ax):
    if ax is not None:
        return ax
    import matplotlib.pyplot as plt

    return plt.subplots(figsize=(4.6, 3.6), layout="constrained")[1]


def _opacity(wavelength_A, extinction):
    if (wavelength_A is None) != (extinction is None):
        raise ValueError("give both wavelength_A and extinction, or neither")
    if wavelength_A is None:
        wavelength_A = np.geomspace(1250.0, 10000.0, 200)
        extinction = extinction_curve(load_wd01("MW"), wavelength_A)
    wavelength_A, extinction = np.asarray(wavelength_A, dtype=float), np.asarray(extinction, dtype=float)
    order = np.argsort(wavelength_A)
    at_V = np.interp(V_BAND_A, wavelength_A[order], extinction[order], left=np.nan, right=np.nan)
    if not abs(at_V - 1) < 0.03:
        raise ValueError(f"extinction must be 1 at 5500 A, and is {at_V:.3g} (nan: not covered); effective_opacity and extinction_curve give it so")
    return wavelength_A, extinction
