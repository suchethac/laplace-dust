"""Figure 10 (fig:tng_params): TNG50 sets the form, and the data set sets the width.

(a) Histogram of the relative width theta0/m0 of the 186 dusty TNG50 views (A_V >= 0.10), with the median and the 16-84 percent
    range of the joint posterior. (b) The old-star width s_old of the same views, with the posterior median, its 16-84 percent
    range and the 95 percent upper limit (the allowed side is shaded). Reads laplace_dust/data/figdata/10_tng_params.json.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # so that common.py is found from any working directory
from common import PALETTE, load_data, save_fig_exact, style  # noqa: E402

style(size=8)  # the paper's style with 8 pt base font
D = load_data("10_tng_params")  # the shipped data
INK = PALETTE["ink"]  # black for lines and outlines
TNG_FILL = PALETTE["data"]  # blue fill of the TNG50 histograms
LEG = dict(loc="upper right", ncol=2, frameon=False, fontsize=8, handlelength=1.4,  # legend layout shared by both panels
           columnspacing=0.8, labelspacing=0.2, borderaxespad=0.1, handletextpad=0.5)

th_m = D["views_theta_over_m"]  # theta0/m0 of each dusty view
s_v = D["views_s_true"]  # s_old of each dusty view
th_p16, th_med, th_p84 = D["joint_theta_p16_median_p84"]  # theta0/m0 of the joint fit
s_p16, s_med, s_p84 = D["joint_s_p16_median_p84"]  # s_old of the joint fit
s_lim = D["s_limit_95"]  # 95 percent upper limit of s_old
lim_label = f"{s_lim:.3g}"  # the limit to three significant figures
ba = D["bins_theta"]  # histogram edges of panel (a)
bb = D["bins_s"]  # histogram edges of panel (b)

plt.rcParams.update({"axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})  # label sizes
fig, (ca, cb) = plt.subplots(2, 1, figsize=(3.35, 2.6))  # one column, two panels stacked
fig.subplots_adjust(left=0.2, right=0.97, top=0.97, bottom=0.165, hspace=0.45)  # margins of the stacked panels

# (a) theta0/m0 of the dusty views
ca.axvspan(th_p16, th_p84, ymin=0, ymax=1, facecolor=PALETTE["grey"], alpha=0.35, lw=0, zorder=1)  # 16-84 percent band
nca, _, _ = ca.hist(th_m, bins=ba, color=PALETTE["data"], edgecolor=INK, linewidth=0.4, zorder=3)  # histogram of the views
ca.axvline(th_med, ymax=0.62, color=INK, lw=1.4, zorder=5)  # median of the joint fit
ca.set_ylim(0, 2.4 * nca.max())  # headroom for the legend
ca.set_xscale("log")  # logarithmic width axis
ca.set_xlim(ba[0], ba[-1])
ca.xaxis.set_major_locator(FixedLocator([0.1, 1, 10]))  # ticks at 0.1, 1, 10
ca.xaxis.set_major_formatter(FixedFormatter(["0.1", "1", "10"]))
ca.xaxis.set_minor_locator(NullLocator())  # no minor ticks
ca.set_xlabel(r"$\theta_0/m_0$")
ca.set_ylabel("TNG50 images")
ca.legend(handles=[Patch(facecolor=PALETTE["data"], edgecolor=INK, lw=0.4, label="TNG50 dusty images"),  # legend entries
                   Line2D([], [], color=INK, lw=1.4, label="joint fit, median"),
                   Patch(facecolor=PALETTE["grey"], alpha=0.35, lw=0, label="joint fit, 16-84%")],
          **dict(LEG, loc="upper left", ncol=1))  # one column, upper left

# (b) s_old of the dusty views
ncb, _, _ = cb.hist(s_v, bins=bb, color=PALETTE["data"], edgecolor=INK, linewidth=0.4, zorder=3)  # histogram of the views
cb.axvspan(bb[0], s_lim, facecolor=PALETTE["grey"], alpha=0.12, lw=0, zorder=1)  # the allowed side: below the limit
cb.axvline(s_lim, ymax=0.62, color=INK, lw=1.2, ls=(0, (4, 1.5)), zorder=5)  # the 95 percent upper limit
cb.annotate("", xy=(s_lim * 0.55, 0.42), xytext=(s_lim, 0.42), xycoords=("data", "axes fraction"),  # arrow into the allowed side
            textcoords=("data", "axes fraction"), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2, mutation_scale=10), zorder=6)
cb.set_ylim(0, 2.0 * ncb.max())  # headroom for the legend
cb.set_xscale("log")  # logarithmic width axis
cb.set_xlim(bb[0], bb[-1])
cb.xaxis.set_major_locator(FixedLocator([0.1, 0.3, 1, 3]))  # ticks at 0.1, 0.3, 1, 3
cb.xaxis.set_major_formatter(FixedFormatter(["0.1", "0.3", "1", "3"]))
cb.xaxis.set_minor_locator(NullLocator())  # no minor ticks
cb.set_xlabel(r"old-star width $s_{\rm old}$")
cb.set_ylabel("TNG50 images")
cb.legend(handles=[Patch(facecolor=PALETTE["data"], edgecolor=INK, lw=0.4, label="TNG50 dusty images"),  # legend entries
                   Patch(facecolor=PALETTE["grey"], alpha=0.12, lw=0, label="allowed side"),
                   Line2D([], [], color=INK, lw=1.2, ls=(0, (4, 1.5)), label=f"95% upper limit, {lim_label}")],
          **dict(LEG, loc="upper left", ncol=1))  # clear of the limit line

save_fig_exact(fig, "10_tng_params")  # the PDF at its printed size, 3.35 in wide
