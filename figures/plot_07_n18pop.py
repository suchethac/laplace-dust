"""Figure 7 (fig:n18pop): the Narayanan et al. (2018) distribution of attenuation curves reproduced by a population.

Four panels, at redshifts z = 0, 2, 4 and 6, show the median and 1-sigma band of the N18 attenuation curves, the population with assumed
widths, and the population with fitted widths, as A_lambda/A_3000.
Reads laplace_dust/data/figdata/07_n18pop.json.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))  # the figures/ folder
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # so that common.py is found from any working directory
from common import COL, grid, load_data, save_fig, style  # noqa: E402

NAME = "07_n18pop"  # figure and data file name
BLUE = COL["blue"]  # population with assumed widths
ORANGE = COL["orange"]  # population with fitted widths
GRAY = COL["lightgrey"]  # N18 band
FIG_W, FIG_H = 7.1, 2.15  # figure size in inches
PANEL_W, PANEL_H = 1.5, 1.2  # panel width and height in inches
PANEL_X0 = 0.58  # left edge of the first panel in inches
PANEL_GAP = 0.22  # gap between panels in inches
PANEL_Y0 = 0.5  # bottom edge of the panels in inches
LABEL_SIZE = 9.5  # axis label size


def band_mask(bx, lower, upper, median, x_min):
    """Where to draw the N18 band: past x_min, once the upper edge has left its initial constant run and encloses the median."""
    first = int(np.argmax(bx >= x_min))  # first point inside the plotted range
    moved = np.abs(upper - upper[first]) > 1e-6  # the upper edge has left its starting value
    enclosed = (lower <= median) & (upper >= median)  # the band contains the median
    return (bx >= x_min) & (np.cumsum(moved & enclosed) > 0)


def main(show: bool = False) -> str:
    """Draw the figure from the shipped data and return the path of the PDF."""
    style(legend=6.3, lw=1.4)  # the paper's style
    d = load_data(NAME)  # attenuation curves at four redshifts
    x = d["inv_lam"]  # inverse wavelength grid (descending)
    fig = plt.figure(figsize=(FIG_W, FIG_H))  # full-width strip
    handles, labels = [], []  # legend entries, taken from the last panel
    for j, p in enumerate(d["panels"]):
        left = PANEL_X0 + j * (PANEL_W + PANEL_GAP)  # left edge of this panel in inches
        ax = fig.add_axes([left / FIG_W, PANEL_Y0 / FIG_H, PANEL_W / FIG_W, PANEL_H / FIG_H])  # one landscape panel
        grid(ax)
        # N18 median and 1-sigma band
        bx = p["n18_band_x"]  # wavelengths of the N18 band
        n18_median = np.interp(bx, x[::-1], p["n18_median"][::-1])  # N18 median at those wavelengths
        ok = band_mask(bx, p["n18_band_lower"], p["n18_band_upper"], n18_median, d["band_x_min"])  # where the band is drawn
        ax.fill_between(bx[ok], p["n18_band_lower"][ok], p["n18_band_upper"][ok], color=GRAY, alpha=0.35, lw=0,
                        label=r"N18: median $\pm1\sigma$")
        ax.plot(x, p["n18_median"], color=COL["ink"], ls="--", lw=1.2, label="N18: median")
        # population with assumed widths: only the 1-sigma edges
        median, sd = p["assumed_median"], p["assumed_sd"]
        ax.plot(x, median - sd, color=BLUE, lw=0.9, ls=":")  # lower edge
        ax.plot(x, median + sd, color=BLUE, lw=0.9, ls=":", label=r"pop., assumed widths: $\pm1\sigma$")  # upper edge
        # population with fitted widths: band and median
        median, sd = p["fitted_median"], p["fitted_sd"]
        ax.fill_between(x, median - sd, median + sd, color=ORANGE, alpha=0.3, lw=0, label=r"pop., fitted: $\pm1\sigma$")
        ax.plot(x, median, color=ORANGE, lw=1.3, label="pop., fitted: median")
        ax.text(0.04, 0.95, f"$z = {p['z']}$", transform=ax.transAxes, ha="left", va="top", fontsize=10)  # redshift
        ax.set_xlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]", fontsize=LABEL_SIZE, labelpad=1)
        ax.tick_params(labelsize=8.5)
        ax.set_xlim(1, 8.2)
        ax.set_ylim(0, 4.0)
        if j == 0:
            ax.set_ylabel(r"$A_\lambda/A_{3000}$", fontsize=LABEL_SIZE, labelpad=1)  # y label on the first panel only
        if j == len(d["panels"]) - 1:
            handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.55, 1.015), ncol=3, fontsize=8.5,
               columnspacing=1.2, handlelength=1.5, handletextpad=0.5)  # one legend above all panels
    return save_fig(fig, NAME, show)


if __name__ == "__main__":
    main()
