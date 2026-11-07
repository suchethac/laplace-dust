"""Figure 7 (fig:n18pop): the Narayanan et al. (2018) distribution of attenuation curves reproduced by a population.

Four panels, at redshifts z = 0, 2, 4 and 6, show the median and 1-sigma band of the N18 curves, the population with assumed widths,
and the population with fitted widths, as A_lambda/A_3000.
Reads laplace_dust/data/figdata/07_n18pop.json.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
from common import COL, grid, load_data, save_fig, style
import numpy as np
import matplotlib.pyplot as plt

NAME = "07_n18pop"  # figure and data file name
BLUE, ORANGE, GRAY = COL["blue"], COL["orange"], COL["lightgrey"]  # colors of the population and of N18
W, H = 7.1, 2.15  # figure size in inches
TOPW, TOPH, TOPX0, TOPGAP, BOTY0 = 1.5, 1.2, 0.58, 0.22, 0.5  # panel width, height, left edge, gap and bottom edge in inches
FS = 9.5  # axis label size


def band_mask(bx, lo, up, med, xmin):
    """Where to draw the N18 band: only past xmin, once the upper edge has left its initial constant run and the band encloses the median."""
    i0 = int(np.argmax(bx >= xmin))  # first point inside the plotted range
    moved = np.abs(up - up[i0]) > 1e-6  # the upper edge has left its starting value
    return (bx >= xmin) & (np.cumsum(moved & (lo <= med) & (up >= med)) > 0)


def main(show: bool = False) -> str:
    """Draw the figure from the shipped data and return the path of the PDF."""
    style(legend=6.3, lw=1.4)  # the paper's style
    d = load_data(NAME)  # curves at four redshifts
    x = d["inv_lam"]  # inverse wavelength grid (descending)
    fig = plt.figure(figsize=(W, H))  # full-width strip
    handles, labels = [], []  # legend entries, taken from the last panel
    for j, p in enumerate(d["panels"]):
        ax = fig.add_axes([(TOPX0 + j * (TOPW + TOPGAP)) / W, BOTY0 / H, TOPW / W, TOPH / H])  # one landscape panel
        grid(ax)  # light grid
        bx = p["n18_band_x"]  # wavelengths of the N18 band
        med = np.interp(bx, x[::-1], p["n18_median"][::-1])  # N18 median at those wavelengths
        ok = band_mask(bx, p["n18_band_lower"], p["n18_band_upper"], med, d["band_x_min"])  # where the band is drawn
        ax.fill_between(bx[ok], p["n18_band_lower"][ok], p["n18_band_upper"][ok], color=GRAY, alpha=0.35, lw=0, label=r"N18: median $\pm1\sigma$")  # N18 1-sigma band
        ax.plot(x, p["n18_median"], color=COL["ink"], ls="--", lw=1.2, label="N18: median")  # N18 median
        m, s = p["assumed_median"], p["assumed_sd"]  # population with assumed widths
        ax.plot(x, m - s, color=BLUE, lw=0.9, ls=":")  # lower 1-sigma edge, assumed widths
        ax.plot(x, m + s, color=BLUE, lw=0.9, ls=":", label=r"pop., assumed widths: $\pm1\sigma$")  # upper 1-sigma edge, assumed widths
        m, s = p["fitted_median"], p["fitted_sd"]  # population with fitted widths
        ax.fill_between(x, m - s, m + s, color=ORANGE, alpha=0.3, lw=0, label=r"pop., fitted: $\pm1\sigma$")  # 1-sigma band, fitted widths
        ax.plot(x, m, color=ORANGE, lw=1.3, label="pop., fitted: median")  # median, fitted widths
        ax.text(0.04, 0.95, f"$z = {p['z']}$", transform=ax.transAxes, ha="left", va="top", fontsize=10)  # redshift of the panel
        ax.set_xlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]", fontsize=FS, labelpad=1)  # x label
        ax.tick_params(labelsize=8.5)  # tick number size
        ax.set_xlim(1, 8.2)  # wavelength range
        ax.set_ylim(0, 4.0)  # height
        if j == 0:
            ax.set_ylabel(r"$A_\lambda/A_{3000}$", fontsize=FS, labelpad=1)  # y label on the first panel only
        if j == len(d["panels"]) - 1:
            handles, labels = ax.get_legend_handles_labels()  # legend entries
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.55, 1.015), ncol=3, fontsize=8.5,
               columnspacing=1.2, handlelength=1.5, handletextpad=0.5)  # one legend above all panels
    return save_fig(fig, NAME, show)  # write the PDF


if __name__ == "__main__":
    main()
