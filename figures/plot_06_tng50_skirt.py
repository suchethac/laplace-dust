"""Figure 6 (fig:tng50_skirt): the dust column prediction compared with the TNG50-SKIRT images.

The prediction uses the young stars with the full MAPPINGS template ratio, for 23 galaxies with gas (115 views). Panel (a) shows the
residual A_pred - A_corr in all 16 bands, ordered by wavelength (box 16-84 percent, whiskers 2.5-97.5 percent; an arrow marks a whisker
beyond the axis), at the best eta (fitted to V r I J H Ks B R) and at eta = 1; bands outside the eta fit are shaded. Panel (b) shows
the best eta against inclination.
Reads laplace_dust/data/figdata/06_tng50_skirt.json.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
from common import COL, grid, load_data, save_fig, style
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

NAME = "06_tng50_skirt"  # figure and data file name
CLASS_ORDER = ["SF disk", "SF spheroid", "Q disk", "Q spheroid"]  # galaxy classes
CLASS_COLORS = dict(zip(CLASS_ORDER, [COL["blue"], COL["aqua"], COL["orange"], COL["red"]]))  # one color per class
BEST_COLOR, ETA1_COLOR = COL["ink"], "#c4c7cc"  # colors of the best-eta and eta = 1 boxes
TOL = 0.02  # shaded band of +-0.02 mag
BAND_MIXED, BAND_FOREGROUND = (1.06, 1.22), (0.64, 0.71)  # eta ranges of a mixed slab and of a foreground layer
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


def draw_boxes(a, resid, bands, key, off, color, face):
    """Draw one box per band for the residuals of one fit; an arrow marks a whisker that runs beyond the axis."""
    stats = [dict(med=resid[key][b]["median"], q1=resid[key][b]["p16"], q3=resid[key][b]["p84"],
                  whislo=resid[key][b]["p2_5"], whishi=resid[key][b]["p97_5"], fliers=[]) for b in bands]  # percentiles per band
    a.bxp(stats, positions=np.arange(len(bands)) + off, widths=0.32, showfliers=False, patch_artist=True, manage_ticks=False, zorder=3,
          boxprops=dict(facecolor=face, edgecolor=color, lw=0.9), medianprops=dict(color=color if face == "none" else "white", lw=1.4),
          whiskerprops=dict(color=color, lw=0.9), capprops=dict(color=color, lw=0.9))  # boxes and whiskers
    for j, b in enumerate(bands):
        if resid[key][b]["p2_5"] < YLIM[0]:
            a.annotate("", xy=(j + off, YLIM[0] + 0.004), xytext=(j + off, YLIM[0] + 0.05), zorder=4,
                       arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, mutation_scale=6, shrinkA=0, shrinkB=0))  # arrow at the axis edge


def main(show: bool = False) -> str:
    """Draw the figure from the shipped data and return the path of the PDF."""
    style(legend=8, lw=1.2, size=9, legend_boost=0)  # the paper's style
    d = load_data(NAME)  # residuals and per-view results
    bands, resid, fit_bands = list(d["bands"]), d["resid"], set(d["fit_bands"])  # band names, residuals, bands used for the eta fit
    fig, ax = plt.subplots(1, 2, figsize=(8.05, 3.6), gridspec_kw=dict(width_ratios=[1.45, 1]))  # two panels
    fig.subplots_adjust(wspace=0.2)  # gap between the panels
    # (a) residuals of the prediction in each band
    a = ax[0]
    grid(a)  # light grid
    a.axhspan(-TOL, TOL, color=COL["aqua"], alpha=0.15, lw=0, zorder=0)  # +-0.02 mag band
    for j, band in enumerate(bands):
        if band not in fit_bands:
            a.axvspan(j - 0.5, j + 0.5, color="#000000", alpha=0.07, lw=0, zorder=0)  # shade bands that are not in the eta fit
    a.axhline(0, color=COL["ink"], lw=0.8, zorder=1)  # zero residual
    draw_boxes(a, resid, bands, "eta1", 0.19, "#8d929c", ETA1_COLOR)  # residuals at eta = 1
    draw_boxes(a, resid, bands, "best", -0.19, BEST_COLOR, BEST_COLOR)  # residuals at the best eta
    a.set_xticks(range(len(bands)))  # one tick per band
    a.set_xticklabels(bands, rotation=45, ha="right", rotation_mode="anchor")  # band names
    a.tick_params(axis="x", which="minor", bottom=False, top=False)  # no minor ticks
    a.set_xlim(-0.5, len(bands) - 0.5)  # all bands
    a.set_ylim(*YLIM)  # residual range
    a.set_title("(a) Residual of the prediction", fontsize=9)  # panel title
    a.set_xlabel("band (increasing wavelength)")  # x label
    a.set_ylabel(r"$A_{\rm pred}-A_{\rm corr}$ [mag]")  # y label
    rms_text = f"rms over the $\\eta$-fit bands:\nbest $\\eta$ {resid['best']['rms_all_views']:.3f} mag, $\\eta=1$ {resid['eta1']['rms_all_views']:.3f} mag"  # rms of both fits
    a.text(0.985, 0.03, rms_text, transform=a.transAxes, ha="right", va="bottom", fontsize=8, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5), zorder=6)  # rms in the corner
    legend_a = [Patch(fc=BEST_COLOR, ec=BEST_COLOR, label=r"best $\eta$"), Patch(fc=ETA1_COLOR, ec="#8d929c", label=r"$\eta=1$"),
                Patch(fc=COL["aqua"], alpha=0.3, lw=0, label=r"$\pm0.02$ mag"), Patch(fc="#000000", alpha=0.12, lw=0, label=r"not in the $\eta$ fit")]  # what each box and shading is
    a.legend(handles=legend_a, loc="upper right", fontsize=8, ncol=4, columnspacing=0.8, handletextpad=0.4, borderpad=0.3, frameon=True, framealpha=0.95, edgecolor="none")  # legend of panel (a)
    # (b) best eta against inclination
    b = ax[1]
    grid(b)  # light grid
    b.axhspan(*BAND_MIXED, color=COL["aqua"], alpha=0.2, lw=0, zorder=0)  # eta expected for a mixed slab
    b.axhspan(*BAND_FOREGROUND, color=COL["dust"], alpha=0.2, lw=0, zorder=0)  # eta expected for a foreground layer
    box = dict(fc="white", ec="none", alpha=0.75, pad=0.6)  # white box behind the labels
    b.text(1.5, np.mean(BAND_MIXED) + 0.03, "mixed slab", ha="left", va="bottom", fontsize=8, color="#127a54", bbox=box, zorder=6)  # name of the upper band
    b.text(1.5, np.mean(BAND_FOREGROUND) - 0.04, "foreground layer", ha="left", va="top", fontsize=8, color="#6b5236", bbox=box, zorder=6)  # name of the lower band
    for v in d["views"]:
        if v["best_eta"] is None:
            continue  # views without a fit are not drawn
        st = status(v)  # constrained, at a bound, or unconstrained
        color = CLASS_COLORS[v["cls"]]  # color of the galaxy class
        if st == "unc":
            kw = dict(color=lighten(color, 0.55) if v["low_corr"] else color, mew=1.1)  # a cross; lighter for low map correlation
        elif v["low_corr"]:
            kw = dict(mfc="none", mec=color, mew=0.9)  # open marker for low map correlation
        else:
            kw = dict(mfc=color, mec="none", mew=0, alpha=0.9)  # filled marker
        b.plot(v["inc"], v["best_eta"], MARK[st], ms=MS[st], ls="", zorder=3, **kw)  # one view
    for e in d["eta_bins"].values():
        s = e["not_unconstrained"] if "not_unconstrained" in e else e["constrained"]  # views that are constrained in this bin
        xc = 0.5 * (e["lo"] + e["hi"])  # center of the inclination bin
        b.errorbar(xc, s["median"], yerr=[[s["median"] - s["p16"]], [s["p84"] - s["median"]]], xerr=[[xc - e["lo"]], [e["hi"] - xc]],
                   fmt="D", color=COL["ink"], ms=7, mfc=COL["ink"], elinewidth=0.9, capsize=2, zorder=5)  # median and 16-84 percent of the bin
    b.set_xlim(0, 90)  # inclination range
    b.set_ylim(-0.1, ETA_MAX)  # eta range
    b.set_yticks([0, 1, 2, 3])  # eta ticks
    b.set_xlabel("inclination [deg] (0 = face-on)")  # x label
    b.set_ylabel(r"best-fitting $\eta$")  # y label
    dark = COL["ink"]
    legend_b = [Line2D([], [], marker="o", ls="", color=CLASS_COLORS[c], ms=4.6, mew=0, label=c) for c in CLASS_ORDER]  # galaxy classes
    legend_b += [
        Line2D([], [], marker="D", ls="-", color=dark, ms=5, lw=0.9, label="median, 16–84%"),
        Line2D([], [], marker="o", ls="", color=dark, ms=4.6, mew=0, label="constrained"),
        Line2D([], [], marker="^", ls="", color=dark, ms=5.2, mew=0, label=r"$\eta$ at 3"),
        Line2D([], [], marker="v", ls="", color=dark, ms=5.2, mew=0, label=r"$\eta$ at 0"),
        Line2D([], [], marker="x", ls="", color=dark, ms=5, mew=1.1, label="unconstrained"),
        Line2D([], [], marker="o", ls="", mfc="none", mec=dark, ms=4.6, mew=0.9, label="low map corr. (open)"),
    ]  # median and fit status
    for a_ in ax:
        a_.tick_params(labelsize=8)  # small tick numbers
    # the legend of (b) sits above the panel, level with the top of panel (a); the axes of (b) end below it
    pb0 = b.get_position()
    leg = b.legend(handles=legend_b, loc="upper center", bbox_to_anchor=(pb0.x0 + pb0.width / 2, a.get_position().y1), bbox_transform=fig.transFigure,
                   fontsize=8, ncol=2, columnspacing=0.7, handletextpad=0.2, labelspacing=0.25, borderpad=0.3, frameon=False)  # legend of panel (b)
    fig.canvas.draw()  # measure the legend
    pa, pb = a.get_position(), b.get_position()
    leg_h = leg.get_window_extent().transformed(fig.transFigure.inverted()).height  # legend height in figure units
    b.set_position([pb.x0, pa.y0, pb.width, pa.height - leg_h - 0.02])  # shorten (b) to leave room for the legend
    b.set_title(r"(b) Best-fitting $\eta$ and inclination", fontsize=9, pad=(leg_h + 0.02) * fig.get_figheight() * 72 + plt.rcParams["axes.titlepad"])  # title level with the title of (a)
    return save_fig(fig, NAME, show)  # write the PDF


if __name__ == "__main__":
    main()
