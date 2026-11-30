"""Figure 14 (fig:clumps): the clump family of dust structures, in one row of four panels, read left to right.

(a) What a sightline crosses in four members of the family: near-identical clouds (alpha = -3), discrete clouds of mixed size
(alpha = -1), many thin structures (gamma, alpha = 0) and a finer haze (inverse Gaussian, alpha = 1/2).
(b) Their column distributions tau P(tau) at the same mean column and relative width, with the probability of meeting no cloud
as bars at the left.
(c) The unobscured fraction f_u against the relative variance nu for several alpha < 0.
(d) The attenuation curves of the members (Weingartner and Draine 2001 Milky Way grains, eta = 1) and of a plain screen.
Lines differ in colour and line style, so the panels read in black and white. The file saves one PDF: 14_clumps.pdf.
Reads laplace_dust/data/figdata/14_clumps.json.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # so that common.py is found from any working directory
from common import CLUMPS_GREY, CLUMPS_TEXT, COL, PALETTE, grid, load_data, save_fig, style  # noqa: E402

NAME = "14_clumps"  # data file and PDF name
# one colour per member: lightness rises with alpha; gamma is blue and the inverse Gaussian dark orange-brown
PAL = {-3.0: "#141820", -1.0: "#5e3c99", -0.5: "#c51b7d", -0.3: "#d55e00", -0.1: "#e6ab02", 0.0: "#1f78b4", 0.5: "#e08214"}
LSTY = {-3.0: "-", -1.0: (0, (4, 1.6)), -0.5: (0, (1.2, 1.4)), -0.3: (0, (5, 1.5, 1.2, 1.5)), -0.1: (0, (2.5, 1.2, 1, 1.2, 1, 1.2)),
        0.0: (0, (1.2, 1.4)), 0.5: (0, (7, 2, 1, 2, 1, 2))}  # one line style per member
NAMES = {-3.0: "near-identical clouds", -1.0: "discrete clouds", 0.0: "gamma", 0.5: "inverse Gaussian"}  # short member names
MEMBERS = [-3.0, -1.0, 0.0, 0.5]  # the four members drawn in panels (a), (b) and (d)
DUST = PALETTE["dust_dark"]  # colour of the dust in the schematic
RNG = np.random.default_rng(3)  # fixed random numbers for the schematic's thin layers

style(legend=6.5, lw=1.2, size=8, legend_boost=0)  # the paper's style, with its font sizes
d = load_data(NAME)  # the shipped data


def strip(ax, y0, al):
    """One horizontal strip of dust for member al, with three arrows going up through it."""
    h = 0.7  # half height of the arrows
    if al == -3.0:  # near-identical clouds: three equal ellipses
        for x in (1.2, 4.6, 8.0):
            ax.add_patch(Ellipse((x, y0), 1.1, 0.55, color=DUST, alpha=0.85, lw=0))
    elif al == -1.0:  # discrete clouds of mixed size
        for x, s in ((0.9, 0.5), (2.6, 1.2), (5.9, 0.7), (8.3, 1.0)):
            ax.add_patch(Ellipse((x, y0), s, 0.5 * s, color=DUST, alpha=0.85, lw=0))
    elif al == 0.0:  # many thin structures: nine thin lines with small random offsets
        for y in np.linspace(y0 - 0.25, y0 + 0.25, 9):
            ax.plot([0.2, 9.8], [y + RNG.normal(0, 0.01)] * 2, color=DUST, lw=0.6, alpha=0.45)
    else:  # the finer haze: one pale band
        ax.add_patch(plt.Rectangle((0.2, y0 - 0.27), 9.6, 0.54, color=DUST, alpha=0.32, lw=0))
    for x in (1.2, 3.5, 6.9):  # three arrows through the dust
        ax.annotate("", xy=(x, y0 + h), xytext=(x, y0 - h), arrowprops=dict(arrowstyle="-|>", color=CLUMPS_GREY, lw=0.6,
                                                                              mutation_scale=4))
    ax.text(0.2, y0 + 0.4, NAMES[al], fontsize=8, color=PALETTE["ink"], ha="left", va="bottom", fontweight="bold")  # member name
    ax.text(9.8, y0 + 0.4, rf"$\alpha={al:g}$", fontsize=8, color=CLUMPS_TEXT, ha="right", va="bottom")  # its alpha


def panel_a(ax):
    """Panel (a): the schematic of what a sightline crosses, one strip per member."""
    ax.set_xlim(0, 10)  # x range of the schematic
    ax.set_ylim(0.2, 8.6)  # y range of the schematic
    ax.axis("off")  # no axes for a drawing
    for i, al in enumerate(MEMBERS):  # the strips from top to bottom
        strip(ax, 7.4 - 2.05 * i, al)  # each strip 2.05 units below the last
    ax.set_title("(a) What a sightline crosses", loc="left")  # panel title


def panel_b(ax):
    """Panel (b): tau_V P(tau_V) against tau_V for each member, with the no-cloud probability as a bar."""
    grid(ax)  # light grid
    tau = np.array(d["tau"])  # the column grid
    for m in d["members"]:  # each member
        if m["alpha"] not in MEMBERS:  # only the four drawn members
            continue
        c = PAL[m["alpha"]]  # its colour
        ax.plot(tau, m["tauP"], color=c, lw=1.5, ls=LSTY[m["alpha"]], label=NAMES[m["alpha"]])  # the distribution
        if m["atom"] > 0:  # the probability of no cloud, as a bar at the left
            x0 = {-3.0: 1.4e-3, -1.0: 2.0e-3}[m["alpha"]]  # where the bar sits
            ax.bar(x0, m["atom"], width=x0 * 0.3, color=c, lw=0)  # the bar
    ax.axvline(2.6e-3, ymax=0.36, color=PALETTE["lightgrey"], lw=0.6, ls=":")  # dotted guide, stops below the "no cloud" label
    ax.text(1.05e-3, 0.40, "no cloud", fontsize=8, color=CLUMPS_TEXT, ha="left", va="bottom")  # label of the bars
    ax.set_xscale("log")  # logarithmic column axis
    ax.set_xlim(1e-3, 20)  # column range
    ax.set_ylim(0, 1.0)  # height range, with room for the legend
    ax.set_xlabel(r"$\tau_V$")  # x axis label
    ax.set_ylabel(r"$\tau_V\,P(\tau_V)$")  # y axis label
    ax.legend(loc="upper right", frameon=False, handlelength=1.4)  # member legend
    ax.set_title("(b) Column distribution", loc="left")  # panel title


def panel_c(ax):
    """Panel (c): the unobscured fraction f_u against the relative variance nu, for each alpha of the family."""
    grid(ax)  # light grid
    for f in d["fu_curves"]:  # one line per alpha
        ax.plot(d["nu_grid"], f["fu"], color=PAL[f["alpha"]], lw=1.3, ls=LSTY[f["alpha"]], label=rf"$\alpha={f['alpha']:g}$")
    ax.set_xscale("log")  # logarithmic nu axis
    ax.set_yscale("log")  # logarithmic f_u axis
    ax.set_xlim(0.01, 10)  # nu range
    ax.set_ylim(1e-3, 1)  # f_u range, with room on the left for the legend
    ax.set_xlabel(r"relative variance $\nu$")  # x axis label
    ax.set_ylabel(r"$f_u$")  # y axis label
    ax.legend(loc="upper left", frameon=False, handlelength=0.8, labelspacing=0.12, borderaxespad=0.2)  # alpha legend
    ax.set_title("(c) Unobscured fraction", loc="left")  # panel title


def panel_d(ax):
    """Panel (d): the attenuation curve A_lambda/A_V against wavelength for each member and for the screen."""
    grid(ax)  # light grid
    lam = np.array(d["lam"]) / 1e4  # wavelength in micrometres
    ax.plot(lam, d["screen_curve"], color=CLUMPS_GREY, lw=0.9, ls=(0, (2, 1.5)), label="screen")  # the plain screen, dashed grey
    for m in d["members"]:  # each member drawn in the family
        if m["alpha"] in MEMBERS:
            ax.plot(lam, m["curve"], color=PAL[m["alpha"]], lw=1.5, ls=LSTY[m["alpha"]])  # its attenuation curve
    ax.set_xscale("log")  # logarithmic wavelength axis
    ax.set_xlim(0.125, 1.0)  # wavelength range
    ax.set_xticks([0.2, 0.3, 0.5, 1.0])  # the tick positions
    ax.set_xticklabels(["0.2", "0.3", "0.5", "1"])  # tick labels
    ax.minorticks_off()  # no minor ticks on the log axis
    ax.set_xlabel(r"$\lambda$ [$\mu$m]")  # x axis label
    ax.set_ylabel(r"$A_\lambda/A_V$")  # y axis label
    ax.legend(loc="upper right", frameon=False, handlelength=1.4)  # legend of the screen
    ax.set_title("(d) Attenuation curve", loc="left")  # panel title


fig, axs = plt.subplots(1, 4, figsize=(7.1, 2.25), gridspec_kw=dict(width_ratios=[1.05, 1, 1, 1]))  # four panels in a row
plt.subplots_adjust(left=0.01, right=0.995, top=0.88, bottom=0.2, wspace=0.42)  # margins and the gaps between the panels
panel_a(axs[0])  # the schematic
panel_b(axs[1])  # the column distributions
panel_c(axs[2])  # the unobscured fractions
panel_d(axs[3])  # the attenuation curves
save_fig(fig, NAME)  # save the PDF cropped to the content
