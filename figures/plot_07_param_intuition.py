"""Figure 07 (fig:param_intuition): what each parameter of the dust model does, for young and old stars.

Five cells in one row: m0 (the mean diffuse column at 1 Gyr), beta (the age slope of the column), A_bc (the birth-cloud column),
theta0/m0 (the relative width of the clumps) and s_old (the width for old stars). Each cell has two
small edge-on sketches (low and high value of the parameter) above a plot of tau_V P(tau_V | t) for a 10 Myr star (blue) and a
5 Gyr star (red). Low values are dashed, high values solid. Saved as output/07_param_intuition.pdf.
Reads laplace_dust/data/figdata/07_param_intuition.json (the distributions, the panel settings and the clump positions).
"""
import os  # paths
import sys  # import path of common.py

import matplotlib.pyplot as plt  # plotting
import numpy as np  # arrays
from matplotlib.patches import Circle, Ellipse, Rectangle  # the shapes of the sketches

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # so that common.py is found from any working directory
from common import PALETTE, load_data, save_fig_exact, style  # noqa: E402

NAME = "07_param_intuition"  # data file and PDF name
style(size=7)  # the paper's style, base font 7 pt (the sizes below override it)
plt.rcParams.update({"axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})  # nothing below 8 pt
ORDER = ["m0", "beta", "A_bc", "rel", "nu"]  # the order of the cells, left to right
LS = {"low": (0, (3.5, 1.8)), "high": "-"}  # low value dashed, high value solid
C_Y, C_O = PALETTE["young"], PALETTE["old"]  # blue for young stars, coral for old stars
DUST, INK = PALETTE["dust_dark"], PALETTE["ink"]  # dust color and text color
TITLES = {"m0": "$m_0$\ncolumn at 1 Gyr", "rel": r"$\theta_0/m_0$" "\nrelative width",
          "beta": r"$\beta$" "\nage slope of the column", "nu": r"$s_{\rm old}$" "\nold-star width",
          "A_bc": r"$A_{\rm bc}$" "\nbirth-cloud column"}  # cell titles: symbol, then the name
d = load_data(NAME)  # the shipped figure data
Y0 = 0.42  # height of the dust layer and of the stars in the sketches


def layer(ax, a=0.4, half=0.08):
    """Draw the uniform dust layer with opacity a and half thickness half on ax."""
    ax.add_patch(Rectangle((0.03, Y0 - half), 0.94, 2 * half, color=DUST, alpha=a, lw=0, zorder=1))  # a horizontal band of dust


def star(ax, x, y, c):
    """Draw a star at (x, y) in color c with an arrow up to the observer; young stars are stars, old stars small dots."""
    ax.annotate("", xy=(x, 0.93), xytext=(x, y), arrowprops=dict(arrowstyle="-|>", color=c, lw=0.9, alpha=0.75, mutation_scale=6), zorder=3)  # sightline arrow
    young = c == C_Y  # young stars are the large stars
    ax.plot(x, y, "*" if young else "o", ms=8.5 if young else 3.6, color=c, mec="white", mew=0.4, zorder=5)  # the star itself


def sketch(ax, key, level):
    """Draw the cartoon of the geometry for parameter key at level high or low on ax."""
    ax.set_xlim(0, 1)  # horizontal limits of the sketch
    ax.set_ylim(0, 1)  # vertical limits of the sketch
    ax.set_axis_off()  # no axes
    hi = level == "high"  # the high-value sketch
    if key == "nu":  # s_old: two old stars at the height of the cell, in the layer; the same dust area in both sketches
        if hi:  # two patches and a light strip at the young star's column add up to the uniform slab
            for x in (0.55, 0.87):  # patch A holds old star 1; old star 2 sits in the gap between A and B
                ax.add_patch(Ellipse((x, Y0), 0.226, 0.35, color=DUST, alpha=0.75, lw=0, zorder=2))  # a dust patch
            ax.add_patch(Rectangle((0.22, Y0 - 0.08), 0.16, 0.16, color=DUST, alpha=0.4, lw=0, zorder=1.5))  # light strip at the young star
        else:  # the uniform slab
            ax.add_patch(Rectangle((0.03, Y0 - 0.08), 0.94, 0.16, color=DUST, alpha=0.4, lw=0, zorder=1))  # a flat slab of dust
        star(ax, 0.30, Y0, C_Y)  # the young star
        star(ax, 0.55, Y0, C_O)  # old star 1
        star(ax, 0.71, Y0, C_O)  # old star 2
    elif key == "m0":  # the mean column: a thick layer at high value, a thin one at low value
        layer(ax, 0.75 if hi else 0.2, 0.12 if hi else 0.06)  # the layer
        star(ax, 0.3, Y0, C_Y)  # young star
        star(ax, 0.68, Y0, C_O)  # old star
    elif key == "rel":  # the clumpiness: many small clumps at low value, a few big ones at high value, the same total dust
        layer(ax, 0.08)  # a faint layer under the clumps
        clumps = d["clump_positions"]["high" if hi else "low"]  # the positions drawn for this sketch
        n = len(clumps["xs"])  # 3 clumps at high value, 14 at low
        s = 0.07 * np.sqrt(14 / n)  # clump width, so that the total dust area is the same
        for i, (x, y) in enumerate(zip(clumps["xs"], clumps["ys"])):  # each clump
            w, hgt = (0.17, 0.15) if i == 0 else (s, 0.6 * s)  # the young star's clump has one moderate size in both sketches
            ax.add_patch(Ellipse((x, y), w, hgt, color=DUST, alpha=0.75, lw=0, zorder=2))  # the clump
        star(ax, 0.3, Y0, C_Y)  # young star, in its clump
        star(ax, 0.68, Y0, C_O)  # old star
    elif key == "beta":  # the age slope: the old stars see less dust, the young ones more, through a bigger clump
        layer(ax, 0.07 if hi else 0.2)  # the layer thins at high beta
        ax.add_patch(Ellipse((0.3, Y0), 0.3 if hi else 0.17, 0.26 if hi else 0.15, color=DUST, alpha=0.8, lw=0, zorder=2))  # clump at the young star
        star(ax, 0.3, Y0, C_Y)  # young star
        star(ax, 0.68, Y0, C_O)  # old star
    elif key == "A_bc":  # the birth-cloud column: a dark blob around the young star at high value
        layer(ax, 0.2)  # the layer
        if hi:
            ax.add_patch(Circle((0.3, Y0), 0.12, color=DUST, alpha=0.85, lw=0, zorder=4))  # the birth cloud
        star(ax, 0.3, Y0, C_Y)  # young star
        star(ax, 0.68, Y0, C_O)  # old star
    ax.text(0.03, 0.02, level, ha="left", va="bottom", fontsize=8, color=PALETTE["ref"])  # label the sketch low or high


def ptau(ax, panel):
    """Draw the tau_V distributions of one parameter panel (young and old stars, with the weight at tau_V = 0) on ax."""
    tau = np.array(d["tau"])  # the grid of tau_V values
    for c in panel["curves"]:  # each distribution of the panel
        if c["level"] == "base":  # the base distribution is not drawn
            continue
        col = C_Y if c["age"] == "young" else C_O  # color by age
        young = c["age"] == "young"  # young stars get a star marker, old stars a dot
        ax.plot(tau, c["tauP"], color=col, lw=1.3, ls=LS[c["level"]], zorder=3)  # the distribution, dashed or solid
        ip = int(np.argmax(c["tauP"]))  # the peak of the distribution
        ax.plot(tau[ip], c["tauP"][ip], marker="*" if young else "o", ms=6.5 if young else 4.2, color=col, mec="white", mew=0.5, zorder=5)  # marker at the peak
        if c["no_cloud"] > 0:  # the weight at tau_V = 0, drawn as a bar at the left edge
            x0 = 1.3e-4 if young else 1.9e-4  # bar position, a little different for each age
            ax.bar(x0, c["no_cloud"], width=x0 * 0.28, color=col, alpha=0.5 if c["level"] == "low" else 1.0, lw=0, zorder=4)  # the bar
    peak = max(max(max(c["tauP"]), c["no_cloud"]) for c in panel["curves"] if c["level"] != "base")  # the tallest distribution in the cell
    ax.set_xscale("log")  # logarithmic tau_V axis
    ax.set_xlim(1e-4, 30)  # tau_V range
    ax.set_ylim(0, 1.1 * peak)  # each cell has its own height
    ax.set_xticks([1e-3, 0.1, 10])  # three tau_V ticks
    ax.set_xticklabels(["0.001", "0.1", "10"])  # their labels
    ax.minorticks_off()  # no minor ticks
    ax.set_yticks([])  # no y ticks
    ax.tick_params(labelsize=8, length=2, pad=1.5)  # tick size and spacing
    ax.set_xlabel(r"$\tau_V$", fontsize=8, labelpad=0)  # x label


fig = plt.figure(figsize=(7.1, 2.55))  # two-column width, 7.1 in
by_key = {p["key"]: p for p in d["panels"]}  # the panels by name
outer = fig.add_gridspec(1, len(ORDER), left=0.03, right=0.998, top=0.875, bottom=0.125, wspace=0.1)  # one cell per parameter
for n, key in enumerate(ORDER):  # left to right
    panel = by_key[key]  # the data of this cell
    cell = outer[0, n].subgridspec(2, 2, height_ratios=[0.66, 1.0], hspace=0.05, wspace=0.04)  # two sketches above one plot
    a0 = fig.add_subplot(cell[0, 0])  # the low sketch
    sketch(a0, key, "low")  # draw it
    a1 = fig.add_subplot(cell[0, 1])  # the high sketch
    sketch(a1, key, "high")  # draw it
    p0, p1 = a0.get_position(), a1.get_position()  # their positions, to centre the title
    fig.text(0.5 * (p0.x0 + p1.x1), p0.y1 + 0.012, TITLES[key], ha="center", va="bottom", fontsize=8, linespacing=1.0)  # the cell title
    ax = fig.add_subplot(cell[1, :])  # the distribution plot under the sketches
    ptau(ax, panel)  # draw the tau_V distributions
    if n == 0:  # the legend and the y label only in the first cell
        ax.set_ylabel(r"$\tau_V\,P(\tau_V\,|\,t)$", fontsize=8, labelpad=1)  # y label
        h = [plt.Line2D([], [], color=C_Y, lw=1.3, marker="*", ms=6.5, mec="white", mew=0.5, label="10 Myr"),  # young star entry
             plt.Line2D([], [], color=C_O, lw=1.3, marker="o", ms=4.2, mec="white", mew=0.5, label="5 Gyr")]  # old star entry
        h += [plt.Line2D([], [], color=PALETTE["ref"], ls=LS[l], lw=1.2, label=l) for l in ("low", "high")]  # low and high entries
        ax.legend(handles=h, loc="upper left", fontsize=8, frameon=False, handlelength=1.3, handletextpad=0.3, labelspacing=0.15,
                  borderaxespad=0.05)  # the legend
save_fig_exact(fig, NAME)  # save output/07_param_intuition.pdf at the figure's own size
