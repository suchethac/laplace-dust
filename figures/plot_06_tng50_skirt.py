"""Figure 6 (fig:tng50_skirt): the dust column prediction compared with the TNG50-SKIRT images.

The prediction uses the young stars (younger than 10 Myr) with the MAPPINGS III template ratio at a fitted PDR clearing
time tau_clear (f_PDR = exp(-t / tau_clear)), for the TNG50-SKIRT galaxies with gas. Two figures are written. 06_tng50_skirt.pdf shows the best scattering index eta of
every view against its inclination: circles are star-forming and squares are quiescent, blue is disk and green is spheroid, gray
marks views with A_V below the dusty limit, open symbols mark a dust-map correlation below 0.95, filled diamonds are the medians
of all constrained views and open diamonds the medians of the dusty views; the red line is the fitted eta = a + b cos i, with
the darker band the 68% range of the line (galaxy bootstrap) and the lighter band the 68% range of the views, which includes the
intrinsic scatter and is the sampling prior of the model.
06_residuals.pdf shows the residual A_pred - A_corr in all 16 bands, ordered by wavelength (box 16-84 percent, whiskers
2.5-97.5 percent; an arrow marks a whisker beyond the axis), at the best eta and tau_clear (both fitted to all 16 bands) and
at eta = 1 with tau_clear refitted.
Reads laplace_dust/data/figdata/06_tng50_skirt.json.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))  # the figures/ folder
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # so that common.py is found from any working directory
from common import COL, grid, load_data, save_fig, style  # noqa: E402

NAME = "06_tng50_skirt"  # figure and data file name
MORPH_COLORS = dict(disk=COL["blue"], spheroid=COL["aqua"])  # color by morphology
SHAPES = dict(SF="o", Q="s")  # marker by star formation activity
FIT_COLOR = COL["red"]  # fitted eta against cos i
GRAY_POINT = "#b4b8c0"  # views with A_V below the dusty limit and unconstrained views
BEST_COLOR = COL["ink"]  # color of the best-fit boxes
ETA1_COLOR = "#c4c7cc"  # fill of the eta = 1 boxes
ETA1_EDGE = "#8d929c"  # edge of the eta = 1 boxes
TOL = 0.02  # shaded band of +-0.02 mag
BAND_MIXED = (1.06, 1.22)  # eta range of a mixed slab
BAND_FOREGROUND = (0.64, 0.71)  # eta range of a foreground layer
ETA_MAX = 2.5  # top of the inclination panel
YLIM = (-0.34, 0.20)  # range of the residual panel
RESID_NAME = "06_residuals"  # file name of the residual figure
MS = 4.4  # marker size
ALPHA_LINE = 0.30  # opacity of the 68 percent band of the line (darker)
ALPHA_VIEWS = 0.12  # opacity of the 68 percent band of the views (lighter)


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


def draw_residuals(ax, d, bands):
    """Residual figure: the residual of the prediction in every band, at the best eta and tau_clear and at eta = 1 with tau_clear refitted."""
    resid = d["resid"]
    grid(ax)
    ax.axhspan(-TOL, TOL, color=COL["aqua"], alpha=0.15, lw=0, zorder=0)  # +-0.02 mag band
    ax.axhline(0, color=COL["ink"], lw=0.8, zorder=1)  # zero residual
    draw_boxes(ax, resid, bands, "eta1", 0.19, ETA1_EDGE, ETA1_COLOR)  # residuals at eta = 1
    draw_boxes(ax, resid, bands, "best", -0.19, BEST_COLOR, BEST_COLOR)  # residuals at the best eta and tau_clear
    ax.set_xticks(range(len(bands)))  # one tick per band
    ax.set_xticklabels(bands, rotation=45, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_xlim(-0.5, len(bands) - 0.5)
    ax.set_ylim(*YLIM)
    ax.set_xlabel("band (increasing wavelength)")
    ax.set_ylabel(r"$A_{\rm pred}-A_{\rm corr}$ [mag]")
    rms_best = resid["best"]["rms_all_bands"]
    rms_eta1 = resid["eta1"]["rms_all_bands"]
    rms_text = (f"rms over all 16 bands:\nbest $\\eta$ and $\\tau_{{\\rm clear}}$ {rms_best:.3f} mag, "
                f"$\\eta=1$ {rms_eta1:.3f} mag")
    ax.text(0.985, 0.03, rms_text, transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5), zorder=6)  # rms of both fits in the corner
    handles = [  # what each box and shading is
        Patch(fc=BEST_COLOR, ec=BEST_COLOR, label=r"best $\eta$ and $\tau_{\rm clear}$"),
        Patch(fc=ETA1_COLOR, ec=ETA1_EDGE, label=r"$\eta=1$, $\tau_{\rm clear}$ refitted"),
        Patch(fc=COL["aqua"], alpha=0.3, lw=0, label=r"$\pm0.02$ mag"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=8, ncol=3, columnspacing=0.8, handletextpad=0.4,
              borderpad=0.3, frameon=True, framealpha=0.95, edgecolor="none")


def draw_fit_line(ax, eta_fit):
    """Draw the fitted eta against inclination with the 68 percent band of the line and the 68 percent band of the views."""
    inc = np.degrees(np.arccos(np.array(eta_fit["band"]["cos_i"])))  # inclination of each point of the fitted line
    ax.fill_between(inc, eta_fit["predictive"]["p16"], eta_fit["predictive"]["p84"], color=FIT_COLOR, alpha=ALPHA_VIEWS,
                    lw=0, zorder=1)  # 68 percent of the views, which includes the scatter
    ax.fill_between(inc, eta_fit["band"]["p16"], eta_fit["band"]["p84"], color=FIT_COLOR, alpha=ALPHA_LINE, lw=0,
                    zorder=1)  # 68 percent of the line
    ax.plot(inc, eta_fit["band"]["p50"], color=FIT_COLOR, lw=1.4, zorder=4)  # median of the fit


def draw_view(ax, v):
    """Draw one view: unconstrained views as gray crosses, others by class, with open symbols for low map correlation."""
    activity, morphology = v["cls"].split()  # star formation activity and morphology
    if v["unconstrained"]:
        ax.plot(v["inc"], v["best_eta"], "x", ms=4.2, mew=0.9, color=GRAY_POINT, zorder=2)  # unconstrained: a cross
        return
    color = MORPH_COLORS[morphology] if v["dusty"] else GRAY_POINT  # gray when A_V is below the dusty limit
    marker = "v" if v["at_bound"] else SHAPES[activity]  # a triangle at the lower bound
    if v["low_corr"]:
        kw = dict(mfc="none", mec=color, mew=0.9)  # open marker for low map correlation
    else:
        kw = dict(mfc=color, mec="none", mew=0, alpha=0.9)  # filled marker
    ax.plot(v["inc"], v["best_eta"], marker, ms=MS, ls="", zorder=3 if v["dusty"] else 2, **kw)  # one view


def draw_bin_medians(ax, eta_bins):
    """Draw the median in each inclination bin: all constrained views (filled) and the dusty views (open)."""
    for e in eta_bins.values():
        x_center = 0.5 * (e["lo"] + e["hi"])  # center of the inclination bin
        for key, shift, face in (("all_constrained", -2.0, COL["ink"]), ("dusty", 2.0, "white")):
            s = e[key]
            y_err = [[s["median"] - s["p16"]], [s["p84"] - s["median"]]]  # 16-84 percent range
            x_err = [[x_center - e["lo"]], [e["hi"] - x_center]] if key == "all_constrained" else None  # bin width
            ax.errorbar(x_center + shift, s["median"], yerr=y_err, xerr=x_err, fmt="D", color=COL["ink"], ms=6.5,
                        mfc=face, mec=COL["ink"], mew=1.0, elinewidth=0.9, capsize=2, zorder=5)  # median of the bin


def draw_views(ax, d):
    """Inclination figure: the best eta of every view against its inclination, with the medians in inclination bins."""
    grid(ax)
    ax.axhspan(*BAND_MIXED, color=COL["aqua"], alpha=0.15, lw=0, zorder=0)  # eta expected for a mixed slab
    ax.axhspan(*BAND_FOREGROUND, color=COL["dust"], alpha=0.2, lw=0, zorder=0)  # eta expected for a foreground layer
    box = dict(fc="white", ec="none", alpha=0.75, pad=0.6)  # white box behind the labels
    ax.text(88.5, BAND_MIXED[1] + 0.03, "mixed slab", ha="right", va="bottom", fontsize=8, color="#127a54", bbox=box,
            zorder=6)  # name of the upper band
    ax.text(1.5, BAND_FOREGROUND[0] - 0.03, "foreground layer", ha="left", va="top", fontsize=8, color="#6b5236",
            bbox=box, zorder=6)  # name of the lower band
    draw_fit_line(ax, d["eta_fit"])  # fitted eta against inclination
    for v in d["views"]:
        if v["best_eta"] is None:
            continue  # views without a fit are not drawn
        draw_view(ax, v)
    draw_bin_medians(ax, d["eta_bins"])
    ax.set_xlim(0, 90)
    ax.set_ylim(-0.1, ETA_MAX)
    ax.set_yticks([0, 1, 2])
    ax.set_xlabel("inclination [deg] (0 = face-on)")
    ax.set_ylabel(r"best-fitting $\eta$")


def views_legend_handles(dusty_av):
    """Legend entries of the inclination figure: the classes, the gray views, the medians, the fitted line with its two bands and the fit status."""
    dark = COL["ink"]
    disk, spheroid = MORPH_COLORS["disk"], MORPH_COLORS["spheroid"]
    return [
        Line2D([], [], marker="o", ls="", color=disk, ms=MS, mew=0, label="SF disk"),
        Line2D([], [], marker="o", ls="", color=spheroid, ms=MS, mew=0, label="SF spheroid"),
        Line2D([], [], marker="s", ls="", color=disk, ms=MS, mew=0, label="Q disk"),
        Line2D([], [], marker="s", ls="", color=spheroid, ms=MS, mew=0, label="Q spheroid"),
        Line2D([], [], marker="o", ls="", color=GRAY_POINT, ms=MS, mew=0, label=rf"$A_V<{dusty_av:g}$"),
        Line2D([], [], marker="o", ls="", mfc="none", mec=dark, ms=MS, mew=0.9, label="dust-map corr. $<0.95$"),
        Line2D([], [], marker="D", ls="-", color=dark, ms=5, lw=0.9, label="median, all"),
        Line2D([], [], marker="D", ls="-", color=dark, mfc="white", ms=5, lw=0.9,
               label=rf"median, $A_V\geq{dusty_av:g}$"),
        Line2D([], [], color=FIT_COLOR, lw=1.4, label=r"$a+b\cos i$"),
        Patch(fc=FIT_COLOR, alpha=ALPHA_LINE, lw=0, label="68%: line"),
        Patch(fc=FIT_COLOR, alpha=ALPHA_VIEWS, lw=0, label="68%: views (prior)"),
        Line2D([], [], marker="v", ls="", color=dark, ms=4.6, mew=0, label=r"$\eta$ at 0"),
        Line2D([], [], marker="x", ls="", color=GRAY_POINT, ms=4.2, mew=0.9, label="unconstrained"),
    ]


def main(show: bool = False) -> str:
    """Draw both figures from the shipped data and return the path of the first PDF."""
    style(legend=8, lw=1.2, size=9, legend_boost=0)  # the paper's style
    d = load_data(NAME)  # residuals and per-view results
    bands = list(d["bands"])  # band names, ordered by wavelength
    fig2, ax2 = plt.subplots(figsize=(7.1, 2.7))  # residuals in all bands, full width
    draw_residuals(ax2, d, bands)
    ax2.tick_params(labelsize=8)  # small tick numbers
    fig2.tight_layout()
    save_fig(fig2, RESID_NAME, show)  # second figure
    fig, ax = plt.subplots(figsize=(3.4, 3.55))  # best eta against inclination, one column wide
    draw_views(ax, d)
    ax.tick_params(labelsize=8)  # small tick numbers
    ax.legend(handles=views_legend_handles(d["dusty_AV"]), loc="lower center", bbox_to_anchor=(0.5, 1.01),
              fontsize=7.5, ncol=2, columnspacing=0.7, handletextpad=0.2, labelspacing=0.2, borderpad=0.3,
              frameon=False)  # legend above
    fig.tight_layout()
    return save_fig(fig, NAME, show)  # first figure


if __name__ == "__main__":
    main()
