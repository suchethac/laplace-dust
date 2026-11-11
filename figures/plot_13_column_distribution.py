"""Figure 13 (fig:column_distribution): attenuation of one TNG50-SKIRT view predicted from the dust column distribution.

Shows A_lambda of galaxy 599865, view O4 (inclination 84 deg), at the eta fitted to the measured attenuation A_corr in all 16 bands
(the PDR clearing time of the young stars is fitted per view; 2.5 Myr for this view). Filled circles are the measured A_corr in all 16 bands. The solid line and open squares are the transform of
the light-weighted dust column histogram, monochromatic and band-integrated. The dashed line and open triangles are the same
with a moment-matched gamma distribution of optical depth.
Reads laplace_dust/data/figdata/13_column_distribution.json.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))  # the figures/ folder
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # so that common.py is found from any working directory
from common import load_data, save_fig, style  # noqa: E402

NAME = "13_column_distribution"  # figure and data file name
# Okabe-Ito colors
C_MEASURED = "#000000"  # measured attenuation: black
C_HISTOGRAM = "#0072B2"  # column histogram: blue
C_GAMMA = "#D55E00"  # moment-matched gamma distribution: vermillion


def main(show: bool = False) -> str:
    """Draw the figure from the shipped data and return the path of the PDF."""
    style(legend=8, lw=1.0, size=9, legend_boost=0)  # the paper's style
    plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 8})  # small text
    d = load_data(NAME)  # attenuation curves and band values
    curve = d["curve"]  # monochromatic attenuation curves
    bands = d["bands"]  # per-band values
    names = sorted(bands, key=lambda b: bands[b]["pivot_A"])  # bands in order of wavelength
    band_um = np.array([bands[b]["pivot_A"] for b in names]) / 1e4  # band wavelengths in micrometers
    curve_um = np.array(curve["wavelength_A"]) / 1e4  # wavelengths of the attenuation curves in micrometers
    fig, ax = plt.subplots(figsize=(3.4, 2.1))  # one-column figure
    fig.subplots_adjust(left=0.125, right=0.985, bottom=0.175, top=0.975)
    # monochromatic attenuation curves from the column histogram and from the gamma distribution
    ax.plot(curve_um, curve["A_hist"], color=C_HISTOGRAM, lw=1.3, ls="-", zorder=3)  # column histogram, monochromatic
    ax.plot(curve_um, curve["A_gamma"], color=C_GAMMA, lw=1.2, ls="--", zorder=2)  # moment-matched gamma, monochromatic
    # the same integrated over each band
    ax.plot(band_um, [bands[b]["A_hist"] for b in names], ls="none", marker="s", ms=3.8, mfc="none", mec=C_HISTOGRAM,
            mew=0.9, zorder=4)  # column histogram, band-integrated
    ax.plot(band_um, [bands[b]["A_gamma"] for b in names], ls="none", marker="^", ms=3.8, mfc="none", mec=C_GAMMA,
            mew=0.9, zorder=4)  # moment-matched gamma, band-integrated
    # the measured attenuation
    ax.plot(band_um, [bands[b]["A_corr"] for b in names], ls="none", marker="o", ms=3.2, color=C_MEASURED, zorder=5)  # A_corr measured in each band
    ax.set_xscale("log")  # wavelength on a log axis
    ax.set_xlim(0.13, 2.5)
    ax.set_xticks([0.15, 0.3, 0.5, 1.0, 2.0])
    ax.set_xticklabels(["0.15", "0.3", "0.5", "1", "2"])  # plain numbers
    ax.set_ylim(0, 2.6)
    ax.minorticks_on()
    ax.tick_params(which="minor", axis="x", labelbottom=False)  # no numbers on minor ticks
    ax.set_xlabel(r"wavelength [$\mu$m]", labelpad=1)
    ax.set_ylabel(r"$A_\lambda$ [mag]", labelpad=2)
    handles = [
        Line2D([], [], ls="none", marker="o", ms=3.2, color=C_MEASURED, label=r"TNG50-SKIRT, $A_{\rm corr}$"),
        Line2D([], [], color=C_HISTOGRAM, lw=1.3, marker="s", ms=3.8, mfc="none", mew=0.9, label="column histogram"),
        Line2D([], [], color=C_GAMMA, lw=1.2, ls="--", marker="^", ms=3.8, mfc="none", mew=0.9,
               label="moment-matched gamma"),
    ]
    ax.legend(handles=handles, loc="upper right", handlelength=2.0, handletextpad=0.4, labelspacing=0.25,
              borderaxespad=0.3, frameon=False)
    view = f"{d['id']}, {d['obs']}, $i$ = {d['inclination_deg']:.0f}°, $\\eta$ = {d['eta']:.2f}"  # which view
    ax.text(0.03, 0.05, view, transform=ax.transAxes, ha="left", va="bottom", fontsize=8)
    return save_fig(fig, NAME, show)


if __name__ == "__main__":
    main()
