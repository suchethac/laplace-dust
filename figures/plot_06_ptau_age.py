"""Figure 06 (fig:ptau_age): the distribution of the V-band optical depth of the diffuse column against stellar age.

Map of the density P(tau_V | t) per unit tau_V, on a linear optical-depth axis (horizontal) against log10 of the stellar age (vertical),
normalized to one peak over all ages and optical depths (tau_V >= 0.05) and drawn on a log grey scale with a colour bar on the right.
The mean column m(t) (dashed crimson) and its birth-cloud part (dash-dot crimson, where it is at least 10 per cent of m(t)) are
drawn over the map.  Dashed guides mark the ages of 3 Myr and 3 Gyr.
Reads laplace_dust/data/figdata/06_ptau_age.json.
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LogNorm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # so that common.py is found from any working directory
from common import PALETTE, LAPLACE_SLICES, load_data, save_fig_exact, style  # noqa: E402

NAME = "06_ptau_age"  # data file and PDF name
LINE = PALETTE["model"]  # the mean-column and birth-cloud lines
LOG_DECADES = 3.0  # the log colour scale spans three decades, from 0.001 to 1
TAU_MIN_PEAK = 0.05  # the peak is taken over optical depths of at least 0.05
AGE_LABEL = r"Age $\log_{10}t$ [yr]"  # the age axis label, as in the Laplace figure
SINGLE_H = 2.2  # figure height in inches (the width is 3.35 in)
SINGLE_BOX = (0.55, 0.42, 2.05, 1.62)  # the map: x, y, width, height in inches
SINGLE_CBAR_BOX = (2.70, 0.42, 0.13, 1.62)  # the vertical colour bar beside the map, in inches
FIG_W = 3.35  # one column, in inches


def _box(x, y, w, h, H):
    """Convert a box in inches to figure fractions."""
    return [x / FIG_W, y / H, w / FIG_W, h / H]


def _case(lw):
    """A white casing under the crimson lines, so they stay visible over the dark map."""
    return [pe.withStroke(linewidth=lw + 0.6, foreground="white")]


def draw_map(ax, D, gpeak):
    """Draw the density map, the two curves and the age guides on ax; return the mappable for the colour bar."""
    t = np.asarray(D["t_myr"], float) * 1e6; lt = np.log10(t)  # ages in years and their log
    tau = np.asarray(D["tau_lin"], float); p = np.asarray(D["p_lin"], float)  # optical-depth grid and density
    ok = tau >= TAU_MIN_PEAK  # the cells that are drawn
    ratio = p / gpeak  # density divided by the one global peak
    ratio = np.ma.masked_where(np.broadcast_to(~ok, ratio.shape), ratio)  # optical depths below 0.05 are left white
    norm = LogNorm(vmin=10.0 ** -LOG_DECADES, vmax=1.0)  # log colour from 0.001 to 1
    tau_e = np.concatenate([[tau[0] - 0.5 * (tau[1] - tau[0])], 0.5 * (tau[1:] + tau[:-1]), [tau[-1] + 0.5 * (tau[1] - tau[0])]])  # cell edges in tau
    lt_e = np.concatenate([[lt[0] - 0.5 * (lt[1] - lt[0])], 0.5 * (lt[1:] + lt[:-1]), [lt[-1] + 0.5 * (lt[1] - lt[0])]])  # cell edges in log age
    pm = ax.pcolormesh(tau_e, lt_e, ratio, cmap="Greys", norm=norm, shading="flat", rasterized=True)  # the density map
    bc_ok = np.asarray(D["m_birth_cloud"]) >= 0.1 * np.asarray(D["m"])  # birth-cloud part drawn only where it is at least 10 per cent of m(t)
    ax.plot(D["m"], lt, color=LINE, lw=0.8, ls=(0, (6, 2.2)), zorder=3, label=r"mean column $m(t)$", path_effects=_case(0.8))  # mean column
    ax.plot(np.asarray(D["m_birth_cloud"])[bc_ok], lt[bc_ok], color=LINE, lw=0.8, ls=(0, (4, 1.6, 1, 1.6)), zorder=3,
            label="birth-cloud part", path_effects=_case(0.8))  # birth-cloud part
    for lab, age_yr in (("3 Myr", 3e6), ("3 Gyr", 3e9)):  # the two age guides
        y = np.log10(age_yr); col = LAPLACE_SLICES[lab]  # the guide height and its colour
        ax.axhline(y, color=col, lw=0.8, ls=(0, (4, 2)) if lab == "3 Myr" else (0, (1, 1.4)), zorder=4)  # dashed for 3 Myr, dotted for 3 Gyr
        ax.text(4.95, y + 0.07, lab, color=col, fontsize=8, ha="right", va="bottom", bbox=dict(fc="white", ec="none", pad=0.15, alpha=0.85), zorder=5)
    ax.set_xlim(0, 5); ax.set_ylim(6, 10)  # optical depth 0 to 5, age 1 Myr to 10 Gyr
    ax.set_xticks([0, 1, 2, 3, 4, 5]); ax.set_yticks([6, 7, 8, 9, 10])  # tick positions
    ax.set_xlabel(r"Optical depth $\tau_V$", labelpad=1); ax.set_ylabel(AGE_LABEL, labelpad=1)  # axis labels
    ax.set_title("", pad=4, fontsize=8, linespacing=1.0)  # no title on the single panel
    return pm


style(size=8.3, legend=6.0)  # the paper's style
plt.rcParams.update({"axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "xtick.major.size": 2.3,
                     "ytick.major.size": 2.3, "xtick.minor.visible": False, "ytick.minor.visible": False})  # printed sizes and short ticks
D = load_data(NAME)  # the shipped data
ok = D["tau_lin"] >= TAU_MIN_PEAK  # the same cells as the map
gpeak = float(np.asarray(D["p_lin"], float)[:, ok].max())  # the one global peak of the density
fig = plt.figure(figsize=(FIG_W, SINGLE_H))  # one column, landscape
ax = fig.add_axes(_box(*SINGLE_BOX, H=SINGLE_H))  # the map
pm = draw_map(ax, D, gpeak)  # draw it
h, lab = ax.get_legend_handles_labels()  # the two curves
ax.legend(h, lab, loc="center right", bbox_to_anchor=(1.0, 0.6), fontsize=8, frameon=True, facecolor="white", edgecolor="none",
          framealpha=0.85, handlelength=2.0, labelspacing=0.25, borderpad=0.3, borderaxespad=0.3, handletextpad=0.5)  # legend inside the map
cax = fig.add_axes(_box(*SINGLE_CBAR_BOX, H=SINGLE_H))  # the colour bar
cbar = fig.colorbar(pm, cax=cax, orientation="vertical")  # vertical, beside the map
cbar.set_ticks([1e-3, 1e-2, 1e-1, 1.0]); cbar.set_ticklabels(["0.001", "0.01", "0.1", "1"]); cbar.ax.minorticks_off()  # decade ticks
cbar.outline.set_linewidth(0.5); cbar.ax.tick_params(labelsize=8.5, length=2.5, pad=1.5)  # thin outline, ticks
cbar.set_label("density / global peak", fontsize=9, labelpad=2)  # colour bar label
save_fig_exact(fig, NAME)  # save at the printed size, without cropping
