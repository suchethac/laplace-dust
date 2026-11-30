"""Figure 08 (fig:params): the effect of each parameter of the final model, one at a time.

Each of the eight panels shows A_lambda/A_V of a galaxy with one stochastic star formation history, for the lowest to the highest
value of one parameter: m0 (the mean diffuse column at 1 Gyr), beta (the age slope of the column), A_bc (the birth-cloud column),
theta0/m0 (the relative width of the clumps), s_old (the width for old stars), f_C (the share of small carbonaceous grains),
eta (the scattering index) and the star formation history. The base model is black; the other values are colored from dark
(lowest) to light (highest), with one marker per rank. The grey dotted curve is the effective extinction curve. The ninth cell
holds the rank key. Saved as output/08_params.pdf.
Reads laplace_dust/data/figdata/08_params.json (the attenuation curves, the labels of each panel and the base value of eta).
"""
import os  # paths
import sys  # import path of common.py

import matplotlib  # colors
import matplotlib.pyplot as plt  # plotting
import numpy as np  # arrays
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator  # the fixed wavelength ticks

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # so that common.py is found from any working directory
from common import COL, PALETTE, grid, load_data, save_fig_exact, style  # noqa: E402

NAME = "08_params"  # data file and PDF name
style(legend=7.0, lw=1.6)  # the paper's style, legend 7 pt (boosted), lines 1.6 pt
plt.rcParams.update({"axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})  # printed sizes
d = load_data(NAME)  # the shipped figure data
_PLASMA = plt.get_cmap("plasma")  # color scale: hue and lightness both change, lightness rises with the value
RANK = {-2: (_PLASMA(0.10), "o"), -1: (_PLASMA(0.35), "s"), 0: ("#000000", "^"), 1: (_PLASMA(0.60), "D"), 2: (_PLASMA(0.85), "v")}  # color and marker per rank; base black
XTICKS = [0.13, 0.2, 0.3, 0.5, 1.0]  # wavelengths (microns) that are labelled on the x axis
TITLES = {"m0": "$m_0$ column at 1 Gyr", "rel": r"$\theta_0/m_0$ relative width", "beta": r"$\beta$ age slope of the column",
          "nu": r"$s_{\rm old}$ old-star width", "A_bc": r"$A_{\rm bc}$ birth-cloud column", "fC": r"$f_{\rm C}$ small carbonaceous grains",
          "eta": r"$\eta$ scattering index", "sfh": "star formation history"}  # panel titles: symbol, then name

fig, axs = plt.subplots(3, 3, figsize=(7.1, 4.7), sharex=True, sharey=True)  # nine cells, 7.1 in wide (full text width)
fig.subplots_adjust(hspace=0.45, wspace=0.10, left=0.075, right=0.99, top=0.95, bottom=0.085)  # spacing between the cells
PANELS = d["panels"]  # the eight panels, in the order of the figure
for ax, panel in zip(axs.flat, PANELS):  # one panel per cell
    ax.set_xscale("log")  # logarithmic wavelength axis
    grid(ax)  # light grid behind the attenuation curves
    nb = panel["i_base"]  # index of the base value in this panel
    style_of = [RANK[i - nb] for i in range(len(panel["labels"]))]  # color and marker of each value, by its rank from the base
    ax.plot(d["lam_um"], d["extinction_curve"], color=PALETTE["grey"], lw=0.9, ls=(0, (2, 1.5)), zorder=2)  # the effective extinction curve
    for i, (curve, label) in enumerate(zip(panel["curves"], panel["labels"])):  # each value of the parameter
        base = i == nb  # is it the base model?
        c, mk = style_of[i]  # its color and marker
        ax.plot(d["lam_um"], curve, color=c, lw=2.1 if base else 1.5, zorder=4 if base else 3, label=label,  # the attenuation curve
                marker=mk, markevery=(0.025 * i, 0.16), ms=3.6, mew=0.6, mfc="white", mec=c)  # with a marker every so often
    ax.set_title(TITLES[panel["key"]], fontsize=8.8, loc="center", color=COL["ink"], pad=2, linespacing=1.0)  # the panel title
    if panel["key"] == "sfh":  # the star formation history panel has its own legend with the timescales
        hs, ls_ = ax.get_legend_handles_labels()  # the handles and labels of its attenuation curves
        order = [0, 1, 3, 4, 2]  # three columns: 30 Myr and 300 Myr, 1 Gyr and 10 Gyr, then the base alone
        ax.legend([hs[i] for i in order], [ls_[i].replace("constant, ", "") for i in order], loc="upper left", ncol=3, fontsize=8,
                  handlelength=1.0, handletextpad=0.3, columnspacing=0.5, labelspacing=0.1, borderaxespad=0.15, frameon=False,
                  markerscale=0.8)  # the legend
    else:  # the other panels print their values inside the frame, from the top right
        prev = None  # the last text drawn, to stack the next one to its left
        for i in reversed(range(len(panel["labels"]))):  # from the highest value to the lowest
            c = style_of[i][0]  # the color of this value
            txt = panel["labels"][i]  # its label
            if i == nb:  # the base value at two significant figures (eta at two decimals)
                try:
                    txt = f"{float(txt):.2f}" if panel["key"] == "eta" else f"{float(txt):.2g}"  # rounded base value
                except ValueError:  # a label that is not a number is printed as it is
                    pass
            if i > nb:  # lighter ranks get a darker shade of the same hue, so the text reads on white
                c = tuple(0.62 * np.asarray(matplotlib.colors.to_rgb(c)))  # darken the color
            kw = dict(fontsize=8, color=c, ha="right", va="top", fontweight="bold" if i == nb else "normal", zorder=6)  # text style
            if prev is None:  # the first value goes in the top right corner of the frame
                prev = ax.annotate(txt, xy=(0.955, 0.955), xycoords="axes fraction", **kw)
            else:  # the others are stacked to the left of the one before
                prev = ax.annotate(txt, xy=(0, 1), xycoords=prev, xytext=(-3.5, 0), textcoords="offset points", **kw)
    ax.set_ylim(0, 8.5)  # the same vertical range in every panel
    ax.set_yticks([0, 2, 4, 6, 8])  # vertical ticks
    ax.xaxis.set_major_locator(FixedLocator(XTICKS))  # the chosen wavelength ticks
    ax.xaxis.set_major_formatter(FixedFormatter(["0.13", "0.2", "0.3", "0.5", "1"]))  # their labels
    ax.xaxis.set_minor_locator(NullLocator())  # no minor ticks
    ax.tick_params(axis="x", labelbottom=True)  # wavelength labels under every cell
for ax in axs[-1]:  # the bottom row
    ax.set_xlabel(r"wavelength [$\mu$m]")  # the x label
H = [plt.Line2D([], [], color=RANK[r][0], marker=RANK[r][1], ms=4.0, mew=0.6, mfc="white", mec=RANK[r][0], lw=2.1 if r == 0 else 1.5)
     for r in (-2, -1, 0, 1, 2)] + [plt.Line2D([], [], color=PALETTE["grey"], lw=0.9, ls=(0, (2, 1.5)))]  # rank key entries and the extinction curve
LABELS = ["lowest", "low", "base", "high", "highest", r"extinction, $\eta=%.2f$" % d["base_eta"]]  # their names
lax = axs.flat[len(PANELS)]  # the empty ninth cell holds the key
lax.set_axis_off()  # no axes in the key cell
lax.legend(H, LABELS, loc="center", ncol=2, fontsize=8, frameon=False, handlelength=2.0, columnspacing=1.0, labelspacing=0.3)  # the key
for ax in axs[:, 0]:  # the left column
    ax.set_ylabel(r"$A_\lambda/A_V$")  # the y label
save_fig_exact(fig, NAME)  # save output/08_params.pdf at the figure's own size
