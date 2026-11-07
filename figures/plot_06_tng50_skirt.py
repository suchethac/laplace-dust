"""Figure 6 (fig:tng50_skirt): the dust column prediction compared with the TNG50-SKIRT images.

The prediction uses the young stars with the full MAPPINGS template ratio, for 23 galaxies with gas (115 views). Panel (a) shows
the residual A_pred - A_corr in all 16 bands, ordered by wavelength (box 16-84 percent, whiskers 2.5-97.5 percent; an arrow marks
a whisker beyond the axis), at the best eta (fitted to V r I J H Ks B R) and at eta = 1; bands outside the eta fit are shaded.
Panel (b) shows the best eta against inclination.
Reads laplace_dust/data/figdata/06_tng50_skirt.json.
"""
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))  # the figures/ folder
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # so that common.py is found from any working directory
from common import COL, grid, load_data, save_fig, style  # noqa: E402

NAME = "06_tng50_skirt"  # figure and data file name
CLASS_ORDER = ["SF disk", "SF spheroid", "Q disk", "Q spheroid"]  # galaxy classes
CLASS_COLORS = dict(zip(CLASS_ORDER, [COL["blue"], COL["aqua"], COL["orange"], COL["red"]]))  # one color per class
BEST_COLOR = COL["ink"]  # color of the best-eta boxes
ETA1_COLOR = "#c4c7cc"  # fill of the eta = 1 boxes
ETA1_EDGE = "#8d929c"  # edge of the eta = 1 boxes
TOL = 0.02  # shaded band of +-0.02 mag
BAND_MIXED = (1.06, 1.22)  # eta range of a mixed slab
BAND_FOREGROUND = (0.64, 0.71)  # eta range of a foreground layer
ETA_MAX = 3.3  # top of panel (b)
YLIM = (-0.34, 0.20)  # range of panel (a)
MARK = dict(con="o", up="^", down="v", unc="x")  # marker by fit status
MS = dict(con=4.6, up=5.2, down=5.2, unc=5.0)  # marker sizes


def lighten(color, f=0.45):
    """Mix a color with white."""
    rgb = np.array(matplotlib.colors.to_rgb(color))
    return tuple(rgb + (1 - rgb) * f)


def status(v):
    """Fit status of a view: at a bound (up or down), unconstrained, or constrained."""
    if v["at_bound"]:
        return "up" if v["best_eta"] > 1 else "down"
    return "unc" if v["unconstrained"] else "con"


def draw_boxes(ax, resid, bands, key, offset, color, face):
    """Draw one box per band for the residuals of one fit; an arrow marks a whisker that runs beyond the axis."""
    stats = []
    for band in bands:  # percentiles of the residual in this band
        r = resid[key][band]
        stats.append(dict(med=r["median"], q1=r["p16"], q3=r["p84"], whislo=r["p2_5"], whishi=r["p97_5"], fliers=[]))
    median_color = color if face == "none" else "white"
    ax.bxp(stats, positions=np.arange(len(bands)) + offset, widths=0.32, showfliers=False, patch_artist=True,
           manage_ticks=False, zorder=3, boxprops=dict(facecolor=face, edgecolor=color, lw=0.9),
           medianprops=dict(color=median_color, lw=1.4), whiskerprops=dict(color=color, lw=0.9),
           capprops=dict(color=color, lw=0.9))
    for j, band in enumerate(bands):
        if resid[key][band]["p2_5"] < YLIM[0]:
            ax.annotate("", xy=(j + offset, YLIM[0] + 0.004), xytext=(j + offset, YLIM[0] + 0.05), zorder=4,
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, mutation_scale=6, shrinkA=0,
                                        shrinkB=0))  # arrow at the axis edge


def draw_residuals(ax, d, bands, fit_bands):
    """Panel (a): the residual of the prediction in every band, at the best eta and at eta = 1."""
    resid = d["resid"]
    grid(ax)
    ax.axhspan(-TOL, TOL, color=COL["aqua"], alpha=0.15, lw=0, zorder=0)  # +-0.02 mag band
    for j, band in enumerate(bands):
        if band not in fit_bands:
            ax.axvspan(j - 0.5, j + 0.5, color="#000000", alpha=0.07, lw=0, zorder=0)  # bands outside the eta fit
    ax.axhline(0, color=COL["ink"], lw=0.8, zorder=1)  # zero residual
    draw_boxes(ax, resid, bands, "eta1", 0.19, ETA1_EDGE, ETA1_COLOR)  # residuals at eta = 1
    draw_boxes(ax, resid, bands, "best", -0.19, BEST_COLOR, BEST_COLOR)  # residuals at the best eta
    ax.set_xticks(range(len(bands)))  # one tick per band
    ax.set_xticklabels(bands, rotation=45, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_xlim(-0.5, len(bands) - 0.5)
    ax.set_ylim(*YLIM)
    ax.set_title("(a) Residual of the prediction", fontsize=9)
    ax.set_xlabel("band (increasing wavelength)")
    ax.set_ylabel(r"$A_{\rm pred}-A_{\rm corr}$ [mag]")
    rms_best = resid["best"]["rms_all_views"]
    rms_eta1 = resid["eta1"]["rms_all_views"]
    rms_text = f"rms over the $\\eta$-fit bands:\nbest $\\eta$ {rms_best:.3f} mag, $\\eta=1$ {rms_eta1:.3f} mag"
    ax.text(0.985, 0.03, rms_text, transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5), zorder=6)  # rms of both fits in the corner
    handles = [  # what each box and shading is
        Patch(fc=BEST_COLOR, ec=BEST_COLOR, label=r"best $\eta$"),
        Patch(fc=ETA1_COLOR, ec=ETA1_EDGE, label=r"$\eta=1$"),
        Patch(fc=COL["aqua"], alpha=0.3, lw=0, label=r"$\pm0.02$ mag"),
        Patch(fc="#000000", alpha=0.12, lw=0, label=r"not in the $\eta$ fit"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=8, ncol=4, columnspacing=0.8, handletextpad=0.4,
              borderpad=0.3, frameon=True, framealpha=0.95, edgecolor="none")


def draw_views(ax, d):
    """Panel (b): the best eta of every view against its inclination, with the median in inclination bins."""
    grid(ax)
    ax.axhspan(*BAND_MIXED, color=COL["aqua"], alpha=0.2, lw=0, zorder=0)  # eta expected for a mixed slab
    ax.axhspan(*BAND_FOREGROUND, color=COL["dust"], alpha=0.2, lw=0, zorder=0)  # eta expected for a foreground layer
    box = dict(fc="white", ec="none", alpha=0.75, pad=0.6)  # white box behind the labels
    ax.text(1.5, np.mean(BAND_MIXED) + 0.03, "mixed slab", ha="left", va="bottom", fontsize=8, color="#127a54",
            bbox=box, zorder=6)  # name of the upper band
    ax.text(1.5, np.mean(BAND_FOREGROUND) - 0.04, "foreground layer", ha="left", va="top", fontsize=8, color="#6b5236",
            bbox=box, zorder=6)  # name of the lower band
    for v in d["views"]:
        if v["best_eta"] is None:
            continue  # views without a fit are not drawn
        fit_status = status(v)  # constrained, at a bound, or unconstrained
        color = CLASS_COLORS[v["cls"]]  # color of the galaxy class
        if fit_status == "unc":
            kw = dict(color=lighten(color, 0.55) if v["low_corr"] else color, mew=1.1)  # a cross; lighter for low map correlation
        elif v["low_corr"]:
            kw = dict(mfc="none", mec=color, mew=0.9)  # open marker for low map correlation
        else:
            kw = dict(mfc=color, mec="none", mew=0, alpha=0.9)  # filled marker
        ax.plot(v["inc"], v["best_eta"], MARK[fit_status], ms=MS[fit_status], ls="", zorder=3, **kw)  # one view
    for e in d["eta_bins"].values():
        s = e["not_unconstrained"] if "not_unconstrained" in e else e["constrained"]  # views constrained in this bin
        x_center = 0.5 * (e["lo"] + e["hi"])  # center of the inclination bin
        y_err = [[s["median"] - s["p16"]], [s["p84"] - s["median"]]]  # 16-84 percent range
        x_err = [[x_center - e["lo"]], [e["hi"] - x_center]]  # width of the bin
        ax.errorbar(x_center, s["median"], yerr=y_err, xerr=x_err, fmt="D", color=COL["ink"], ms=7, mfc=COL["ink"],
                    elinewidth=0.9, capsize=2, zorder=5)  # median of the bin
    ax.set_xlim(0, 90)
    ax.set_ylim(-0.1, ETA_MAX)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_xlabel("inclination [deg] (0 = face-on)")
    ax.set_ylabel(r"best-fitting $\eta$")


def views_legend_handles():
    """Legend entries of panel (b): the galaxy classes, the bin median and the fit status."""
    dark = COL["ink"]
    handles = [Line2D([], [], marker="o", ls="", color=CLASS_COLORS[c], ms=4.6, mew=0, label=c) for c in CLASS_ORDER]
    handles += [
        Line2D([], [], marker="D", ls="-", color=dark, ms=5, lw=0.9, label="median, 16–84%"),
        Line2D([], [], marker="o", ls="", color=dark, ms=4.6, mew=0, label="constrained"),
        Line2D([], [], marker="^", ls="", color=dark, ms=5.2, mew=0, label=r"$\eta$ at 3"),
        Line2D([], [], marker="v", ls="", color=dark, ms=5.2, mew=0, label=r"$\eta$ at 0"),
        Line2D([], [], marker="x", ls="", color=dark, ms=5, mew=1.1, label="unconstrained"),
        Line2D([], [], marker="o", ls="", mfc="none", mec=dark, ms=4.6, mew=0.9, label="low map corr. (open)"),
    ]
    return handles


def main(show: bool = False) -> str:
    """Draw the figure from the shipped data and return the path of the PDF."""
    style(legend=8, lw=1.2, size=9, legend_boost=0)  # the paper's style
    d = load_data(NAME)  # residuals and per-view results
    bands = list(d["bands"])  # band names, ordered by wavelength
    fit_bands = set(d["fit_bands"])  # bands used for the eta fit
    fig, ax = plt.subplots(1, 2, figsize=(8.05, 3.6), gridspec_kw=dict(width_ratios=[1.45, 1]))  # two panels
    fig.subplots_adjust(wspace=0.2)
    panel_a, panel_b = ax
    draw_residuals(panel_a, d, bands, fit_bands)
    draw_views(panel_b, d)
    for panel in ax:
        panel.tick_params(labelsize=8)  # small tick numbers
    # the legend of (b) sits above the panel, level with the top of panel (a); the axes of (b) end below it
    box_b = panel_b.get_position()
    legend = panel_b.legend(handles=views_legend_handles(), loc="upper center",
                            bbox_to_anchor=(box_b.x0 + box_b.width / 2, panel_a.get_position().y1),
                            bbox_transform=fig.transFigure, fontsize=8, ncol=2, columnspacing=0.7, handletextpad=0.2,
                            labelspacing=0.25, borderpad=0.3, frameon=False)
    fig.canvas.draw()  # measure the legend
    box_a = panel_a.get_position()
    box_b = panel_b.get_position()
    legend_height = legend.get_window_extent().transformed(fig.transFigure.inverted()).height  # in figure units
    panel_b.set_position([box_b.x0, box_a.y0, box_b.width, box_a.height - legend_height - 0.02])  # leave room for the legend
    title_pad = (legend_height + 0.02) * fig.get_figheight() * 72 + plt.rcParams["axes.titlepad"]  # in points
    panel_b.set_title(r"(b) Best-fitting $\eta$ and inclination", fontsize=9, pad=title_pad)  # level with the title of (a)
    return save_fig(fig, NAME, show)


if __name__ == "__main__":
    main()
