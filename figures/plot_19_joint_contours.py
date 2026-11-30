"""Figure 19 (fig:joint_contours): the joint posterior of the shared parameters, as a corner plot.

Diagonal: one-dimensional posterior histograms (outlines), with the posterior median (dashed) and the best fit (dotted); the
s_old panel shows only its 95 percent upper limit. Lower triangle: 68 and 95 percent density contours of each pair, with the best
fit as a star. The f_C parameter has two distributions: z~0 (blue, filled) and z~1 (vermilion, hatched). Reads
laplace_dust/data/figdata/19_joint_contours.json (the histograms and contours are computed from the posterior chains when the data
are exported; the chains themselves are not shipped).
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # so that common.py is found from any working directory
from common import load_data, save_fig_exact, style  # noqa: E402

style(size=8.5)  # the paper's style with 8.5 pt base font
plt.rcParams.update({"axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})  # label sizes
D = load_data("19_joint_contours")  # the shipped data

INK = "#141414"  # black for the lines and markers
FILL_C, HATCH_C = "#4a78b5", "#c0582b"  # z~0 and joint: blue fill; z~1: vermilion hatch (greyscale: fill versus hatch)
CORNER_SIZE = 5.0  # the square corner, in inches
LABELS = {"log_m0": r"$\log m_0$", "beta": r"$\beta$", "log_A_bc": r"$\log A_{\rm bc}$", "log_rel": r"$\log(\theta_0/m_0)$",
          "s_old": r"$s_{\rm old}$", "f_C": r"$f_{\rm C}$", "eta": r"$\eta$"}  # axis labels
ORDER = D["order"]  # parameters in corner order
N = len(ORDER)  # the corner is N by N
LIM = D["limits"]  # axis limits per parameter
ONE = D["one_d"]  # diagonal histograms, medians and best fits
S_OLD_UL = D["s_old_upper_limit_95"]  # 95 percent upper limit of s_old
PAIRS = {}  # the density contours of each lower-triangle panel, keyed by (row, column)
for p in D["pairs"]:
    PAIRS.setdefault((p["row"], p["col"]), []).append(p)
SERIES = {k: ([k] if k != "f_C" else ["f_C@z0", "f_C@z1"]) for k in ORDER}  # distributions drawn for each parameter


def step_hist(ax, edges, density, **kw):
    """Draw a pre-computed histogram as an outline: one point at each bin centre carries that bin's density as its weight."""
    centres = 0.5 * (edges[1:] + edges[:-1])  # one point inside each bin
    ax.hist(centres, bins=edges, weights=density, histtype="step", **kw)  # the outline of the stored densities


plt.rcParams["hatch.color"] = HATCH_C  # hatch colour of the z~1 contours
plt.rcParams["hatch.linewidth"] = 0.6  # hatch line width
fig, ax = plt.subplots(N, N, figsize=(CORNER_SIZE, CORNER_SIZE), gridspec_kw=dict(hspace=0.06, wspace=0.06))  # tight grid of panels
fig.subplots_adjust(left=0.72 / CORNER_SIZE, right=1 - 0.04 / CORNER_SIZE, bottom=0.74 / CORNER_SIZE, top=1 - 0.04 / CORNER_SIZE)  # margins

for i, ki in enumerate(ORDER):  # row: the parameter on the y axis
    for j, kj in enumerate(ORDER):  # column: the parameter on the x axis
        a = ax[i, j]  # this panel
        if j > i:  # upper triangle: empty
            a.axis("off")
            continue
        if i == j:  # diagonal: the one-dimensional histograms
            for name in SERIES[ki]:
                s = ONE[name]  # the stored histogram of this distribution
                st = s["style"]  # fill (z~0 or joint) or hatch (z~1)
                c = FILL_C if st == "fill" else HATCH_C  # colour of the outline
                step_hist(a, s["edges"], s["density"], color=c, lw=1.2, ls="-" if st == "fill" else (0, (3, 1.5)))
                if ki == "s_old":  # s_old has only an upper limit: a dash-dot line and an arrow into the allowed side
                    a.axvline(S_OLD_UL, color=INK, lw=0.9, ls="-.")
                    a.annotate("", xy=(S_OLD_UL - 0.25, 0.55), xytext=(S_OLD_UL, 0.55), xycoords=("data", "axes fraction"),
                               arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, mutation_scale=7))
                else:  # posterior median (dashed, in the colour of the distribution)
                    a.axvline(s["median"], color=c, lw=0.8, ls="--")
                if ki != "s_old":  # best fit (dotted); s_old has no best-fit line on its diagonal
                    a.axvline(s["best"], color=INK, lw=0.8, ls=":")
            a.set_yticks([])  # no density axis
        else:  # lower triangle: the density contours of the pair
            for p in PAIRS[(ki, kj)]:
                Z = np.asarray(p["H"]).T  # smoothed 2-d histogram, rows along y
                xc, yc = p["x_centers"], p["y_centers"]  # bin centres along x and y
                lv = p["levels"]  # the 95 and 68 percent levels
                top = float(Z.max()) * 1.01  # the highest level, a little above the peak
                if p["style"] == "fill":  # blue filled contours (68 and 95 percent) and lines
                    a.contourf(xc, yc, Z, levels=[lv[0], lv[1], top], colors=[FILL_C], alpha=0.0)  # invisible base layer
                    a.contourf(xc, yc, Z, levels=[lv[0], top], colors=[FILL_C], alpha=0.25)  # 95 percent area
                    a.contourf(xc, yc, Z, levels=[lv[1], top], colors=[FILL_C], alpha=0.45)  # 68 percent area
                    a.contour(xc, yc, Z, levels=[lv[0], lv[1]], colors=[FILL_C], linewidths=0.7)  # outlines
                else:  # vermilion hatched contours
                    a.contourf(xc, yc, Z, levels=[lv[0], top], colors="none", hatches=["////"])
                    a.contour(xc, yc, Z, levels=[lv[0], lv[1]], colors=[HATCH_C], linewidths=0.8, linestyles=[(0, (3, 1.5))])
                a.plot(p["x_best"], p["y_best"], marker="*", ms=6, color=INK, mec="white", mew=0.4, zorder=6)  # best fit
            a.set_ylim(*LIM[ki])  # y range of the row
        a.set_xlim(*LIM[kj])  # x range of the column
        a.tick_params(labelsize=9, direction="in", length=2.5)  # ticks inside, 9 pt
        if i < N - 1:
            a.set_xticklabels([])  # only the bottom row has x tick labels
        else:
            a.set_xlabel(LABELS[kj], fontsize=10.5)  # x label on the bottom row
            for t in a.get_xticklabels():
                t.set_rotation(45)  # tilted tick labels
        if j > 0 or i == 0:
            a.set_yticklabels([])  # only the first column has y tick labels
        else:
            a.set_ylabel(LABELS[ki], fontsize=10.5)  # y label on the first column

hs = [Patch(fc=FILL_C, alpha=0.45, ec=FILL_C, label=r"joint posterior; $f_{\rm C}$ at $z\sim0$"),  # legend entries
      Patch(fc="none", ec=HATCH_C, hatch="////", label=r"$f_{\rm C}$ at $z\sim1$"),
      Line2D([], [], marker="*", ls="", color=INK, ms=7, label="best fit (dotted on the diagonal)"),
      Line2D([], [], color=INK, ls="--", lw=0.8, label="posterior median (diagonal)"),
      Line2D([], [], color=INK, ls="-.", lw=0.9, label=r"$s_{\rm old}$: 95% upper limit, " + f"{S_OLD_UL:.3g}")]
fig.legend(handles=hs, loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=9, frameon=False)  # in the empty upper triangle

save_fig_exact(fig, "19_joint_contours")  # the PDF at its printed size, 5.0 in square
