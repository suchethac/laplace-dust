"""Figure 13 (fig:column_distribution): attenuation of one TNG50-SKIRT view predicted from the dust column distribution.

Shows A_lambda of galaxy 599865, view O4 (inclination 84 deg), at the eta fitted to the measured attenuation A_corr in the bands
V r I J H Ks B R. Filled circles are the measured A_corr in all 16 bands. The solid line and open squares are the transform of the
light-weighted dust column histogram, monochromatic and band-integrated. The dashed line and open triangles are the same with a
moment-matched gamma distribution of optical depth.
Reads laplace_dust/data/figdata/13_column_distribution.json.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
from common import load_data, save_fig, style
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

NAME = "13_column_distribution"  # figure and data file name
# Okabe-Ito colors: measured black, histogram blue, gamma vermillion
C_MEAS, C_HIST, C_GAM = "#000000", "#0072B2", "#D55E00"


def main(show: bool = False) -> str:
    """Draw the figure from the shipped data and return the path of the PDF."""
    style(legend=8, lw=1.0, size=9, legend_boost=0)  # the paper's style
    plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})  # small text
    d = load_data(NAME)  # curves and band values
    curve, bands = d["curve"], d["bands"]  # monochromatic curves and per-band values
    names = sorted(bands, key=lambda b: bands[b]["pivot_A"])  # bands in order of wavelength
    lam_b = np.array([bands[b]["pivot_A"] for b in names]) / 1e4  # band wavelengths in micrometers
    lam_c = np.array(curve["wavelength_A"]) / 1e4  # wavelengths of the attenuation curves in micrometers
    fig, ax = plt.subplots(figsize=(3.4, 2.1))  # one-column figure
    fig.subplots_adjust(left=0.125, right=0.985, bottom=0.175, top=0.975)  # tight margins
    ax.plot(lam_c, curve["A_hist"], color=C_HIST, lw=1.3, ls="-", zorder=3)  # column histogram, monochromatic
    ax.plot(lam_c, curve["A_gamma"], color=C_GAM, lw=1.2, ls="--", zorder=2)  # gamma distribution, monochromatic
    ax.plot(lam_b, [bands[b]["A_hist"] for b in names], ls="none", marker="s", ms=3.8, mfc="none", mec=C_HIST, mew=0.9, zorder=4)  # column histogram, per band
    ax.plot(lam_b, [bands[b]["A_gamma"] for b in names], ls="none", marker="^", ms=3.8, mfc="none", mec=C_GAM, mew=0.9, zorder=4)  # gamma distribution, per band
    ax.plot(lam_b, [bands[b]["A_corr"] for b in names], ls="none", marker="o", ms=3.2, color=C_MEAS, zorder=5)  # measured attenuation
    ax.set_xscale("log")  # wavelength on a log axis
    ax.set_xlim(0.13, 2.5)  # wavelength range
    ax.set_xticks([0.15, 0.3, 0.5, 1.0, 2.0])  # wavelength ticks
    ax.set_xticklabels(["0.15", "0.3", "0.5", "1", "2"])  # plain numbers
    ax.set_ylim(0, 2.6)  # attenuation range
    ax.minorticks_on()  # minor ticks
    ax.tick_params(which="minor", axis="x", labelbottom=False)  # no numbers on minor ticks
    ax.set_xlabel(r"wavelength [$\mu$m]", labelpad=1)  # x label
    ax.set_ylabel(r"$A_\lambda$ [mag]", labelpad=2)  # y label
    handles = [
        Line2D([], [], ls="none", marker="o", ms=3.2, color=C_MEAS, label=r"TNG50-SKIRT, $A_{\rm corr}$"),
        Line2D([], [], color=C_HIST, lw=1.3, marker="s", ms=3.8, mfc="none", mew=0.9, label="column histogram"),
        Line2D([], [], color=C_GAM, lw=1.2, ls="--", marker="^", ms=3.8, mfc="none", mew=0.9, label="moment-matched gamma"),
    ]  # legend entries
    ax.legend(handles=handles, loc="upper right", handlelength=2.0, handletextpad=0.4, labelspacing=0.25, borderaxespad=0.3, frameon=False)  # what each symbol is
    ax.text(0.03, 0.05, f"{d['id']}, {d['obs']}, $i$ = {d['inclination_deg']:.0f}°, $\\eta$ = {d['eta']:.2f}", transform=ax.transAxes, ha="left", va="bottom", fontsize=8)  # which view
    return save_fig(fig, NAME, show)  # write the PDF


if __name__ == "__main__":
    main()
