"""Figure 18 (fig:column_distribution): the attenuation of one TNG50-SKIRT image, from its particle column, against the measured extinction.

The image is galaxy 599865 seen edge-on (inclination 84 degrees), with the scattering index eta fitted to the measured A_corr over
16 bands.  Filled circles: the measured A_corr in each band.  Solid line and open squares: the exact transform of the light-weighted
particle column histogram, per age group, for the monochromatic and the band-integrated values.  Dashed line and open triangles: the
same with a moment-matched gamma distribution of optical depth per age group.
Reads laplace_dust/data/figdata/18_column_distribution.json.
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # so that common.py is found from any working directory
from common import PALETTE, load_data, save_fig_exact, style  # noqa: E402

NAME = "18_column_distribution"  # data file and PDF name
style(legend=8, lw=1.0, size=9, legend_boost=0)  # the paper's style
plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "text.usetex": False,
                     "savefig.bbox": "standard"})  # printed sizes, no LaTeX text
C_MEAS = PALETTE["ink"]  # measured A_corr: filled black circles, so the blue line stays unique
C_HIST = PALETTE["data"]  # the column histogram: blue, solid
C_GAM = "#d55e00"  # the moment-matched gamma: vermilion, dashed

d = load_data(NAME)  # the shipped data
cv, bd = d["curve"], d["bands"]  # the fine-grid model lines and the per-band values
names = sorted(bd, key=lambda b: bd[b]["pivot_A"])  # bands from short to long wavelength
lam_b = np.array([bd[b]["pivot_A"] for b in names]) / 1e4  # band pivot wavelengths in micron
lam_c = np.array(cv["wavelength_A"]) / 1e4  # fine-grid wavelengths in micron

fig, ax = plt.subplots(figsize=(3.4, 2.6))  # one column
fig.subplots_adjust(left=0.125, right=0.985, bottom=0.15, top=0.975)  # margins
ax.plot(lam_c, cv["A_hist"], color=C_HIST, lw=1.3, ls="-", zorder=3)  # the column histogram, monochromatic
ax.plot(lam_c, cv["A_gamma"], color=C_GAM, lw=1.2, ls="--", zorder=2)  # the gamma model
ax.plot(lam_b, [bd[b]["A_hist"] for b in names], ls="none", marker="s", ms=3.8, mfc="none", mec=C_HIST, mew=0.9, zorder=4)  # histogram per band
ax.plot(lam_b, [bd[b]["A_gamma"] for b in names], ls="none", marker="^", ms=3.8, mfc="none", mec=C_GAM, mew=0.9, zorder=4)  # gamma per band
ax.plot(lam_b, [bd[b]["A_corr"] for b in names], ls="none", marker="o", ms=3.6, color=C_MEAS, mec=C_MEAS, mew=0.5, zorder=5)  # measured
ax.set_xscale("log")  # logarithmic wavelength axis
ax.set_xlim(0.13, 2.5)  # wavelength range in micron
ax.set_xticks([0.15, 0.3, 0.5, 1.0, 2.0]); ax.set_xticklabels(["0.15", "0.3", "0.5", "1", "2"])  # wavelength ticks
ax.set_ylim(0, 2.6)  # extinction range in mag
ax.minorticks_on(); ax.tick_params(which="minor", axis="x", labelbottom=False)  # minor ticks on x without labels
ax.set_xlabel(r"wavelength [$\mu$m]", labelpad=1)  # x label
ax.set_ylabel(r"$A_\lambda$ [mag]", labelpad=2)  # y label
h = [Line2D([], [], ls="none", marker="o", ms=3.6, color=C_MEAS, mec=C_MEAS, mew=0.5, label=r"TNG50-SKIRT, $A_{\rm corr}$"),  # legend: measured
     Line2D([], [], color=C_HIST, lw=1.3, marker="s", ms=3.8, mfc="none", mew=0.9, label="column histogram"),  # legend: histogram
     Line2D([], [], color=C_GAM, lw=1.2, ls="--", marker="^", ms=3.8, mfc="none", mew=0.9, label="moment-matched gamma")]  # legend: gamma
ax.legend(handles=h, loc="upper right", handlelength=2.0, handletextpad=0.4, labelspacing=0.25, borderaxespad=0.3, frameon=False)  # upper right
ax.text(0.03, 0.05, f"599865, $i$ = {d['inclination_deg']:.0f}°, $\\eta$ = {d['eta']:.2f}, $\\tau_{{\\rm clear}}$ = {d['tau_clear_myr']:.0f} Myr",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=8)  # the image, inclination, eta and clearing time in the corner
save_fig_exact(fig, NAME)  # save at the printed size, without cropping
