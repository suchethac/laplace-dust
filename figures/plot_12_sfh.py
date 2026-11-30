"""Figure 12 (fig:sfh): (a) one dust model under named and stochastic star formation histories, with the reference attenuation
curves; (b) the scatter of log10 S at fixed A_V, as half the 16-84% width per GSWLC A_V bin against the bin's median A_V.

Series in (b): run (a) with the star formation history alone, run (c) with galaxy-to-galaxy scatter, and GSWLC. Each series differs
in colour, marker and line style, and is readable in greyscale. The figure is one column (3.35 in) with the two panels stacked.
The file saves one PDF: 12_sfh.pdf. Reads laplace_dust/data/figdata/12_sfh.json.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # so that common.py is found from any working directory
from common import CAT, COL, PALETTE, grid, load_data, save_fig_exact, style  # noqa: E402

NAME = "12_sfh"  # data file and PDF name
STACK_H = 4.5  # height of the figure in inches: two stacked landscape panels
STOCH = COL["lightgrey"]  # grey band of the stochastic histories
REF_STYLE = [":", "-.", (0, (1, 1))]  # line styles of the three reference attenuation curves
# the named histories: colour and style together identify each line (no blue or green: those are the populations)
SFH_COL = ["#d62728", "#8c564b", COL["violet"], COL["ink"], "#e377c2"]  # one colour per history
SFH_LS = ["-", "--", "-.", "-", (0, (8, 3))]  # one line style per history
SFH_LW = [1.3, 1.3, 1.3, 1.5, 1.3]  # line widths
SFH_MK = [None, None, None, None, "o"]  # only the last history carries markers
SHORT = ["burst", "const. 300 Myr", "const. 10 Gyr", r"del. $\tau$ = 3 Gyr", r"del. $\tau$ = 1 Gyr"]  # legend names
# panel (b) series: colour, line style and marker differ; lightness ordered for greyscale (GSWLC darkest, run (a) lightest)
SERIES = [("a", "SFHs alone", CAT[1], "--", "s"),
          ("c", "with galaxy-to-galaxy scatter", PALETTE["model"], "-", "o"),
          ("gswlc", "GSWLC", COL["ink"], ":", "^")]
TITLE_A = "(a) Named and stochastic SFHs"  # panel (a) title
TITLE_B = "(b) Scatter of $\\log_{10} S$ at fixed $A_V$"  # panel (b) title
LEG = dict(frameon=True, framealpha=0.85, edgecolor="none", fancybox=False, handlelength=1.6, labelspacing=0.2,
           borderpad=0.25, handletextpad=0.4, borderaxespad=0.2, fontsize=7.5)  # legend style
REF_LEG_X = 0.47  # left edge of the reference attenuation curve legend in panel (a), in axes fraction
A_YTOP = 11.0  # top of the y range of panel (a), leaving room for both legends
ETA_BAND = "delayed, tau=3 Gyr"  # the named history that carries the band of the scattering index
ETA_BAND_COL = "#8fb8de"  # pale blue, distinct from the grey stochastic bands

style(size=9, lw=1.2, legend=6.2)  # the paper's style
plt.rcParams.update({"axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.titlesize": 8.5})

d = load_data(NAME)  # the shipped data
MAIN = d["fig_sfh_etafree_f0"]  # run (a), the named and stochastic histories, the reference curves
EDGE_LO = d["fig_sfh_etafree_eta0p1_f0"]  # the run with the scattering index at its lower edge
EDGE_HI = d["fig_sfh_etafree_eta1p6_f0"]  # the run with the scattering index at its upper edge
SCAT = d["fig_sfh_etafree_etadiv_f0"]  # panel (b): the scatter per A_V bin
x = MAIN["inv_lam"]  # 1/lambda in um^-1 on the model grid


def band_fill(ax, q, colour, alpha_outer=0.13, alpha_inner=0.32):
    """Draw the 2.5-97.5 and 16-84 percent bands and the median of the quantile rows q on ax."""
    q = np.array(q)  # the five quantile rows as an array
    ax.fill_between(x, q[0], q[4], color=colour, alpha=alpha_outer, lw=0)  # the outer band
    ax.fill_between(x, q[1], q[3], color=colour, alpha=alpha_inner, lw=0)  # the inner band
    ax.plot(x, q[2], color=colour, lw=1.5)  # the median


def legend(ax, handles, labels, title=None, loc="upper left", bbox=None, **kw):
    """Add a legend to ax with the given handles and labels."""
    leg = ax.legend(handles, labels, title=title, loc=loc, ncol=1, columnspacing=0.8, bbox_to_anchor=bbox, **dict(LEG, **kw))
    if title:  # the title in a slightly smaller size
        leg.get_title().set_fontsize(8)
    return leg


def draw_a(ax):
    """Panel (a): named SFHs (A_V in the legend), the stochastic band, the reference curves; legends in the upper part."""
    grid(ax)  # light grid
    ax.set_xlim(1, 8.2)  # x range in 1/um
    ax.set_ylim(0, A_YTOP)  # y range
    ax.set_xlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]")  # x axis label
    ax.set_title(TITLE_A, pad=4)  # panel title
    ax.set_ylabel(r"$A_\lambda / A_V$")  # y axis label
    band_fill(ax, MAIN["ref_bands"]["stoch"], STOCH, alpha_outer=0.6, alpha_inner=0.6)  # the stochastic band
    for ref, ls in zip(MAIN["reference"], REF_STYLE):  # the three reference attenuation curves
        ax.plot(x, ref["curve"], color=COL["grey"], ls=ls, lw=1.0)
    ax.plot(x, MAIN["grain_curve"], color=COL["ink"], ls="--", lw=1.0)  # the grain attenuation curve at the fitted f_C
    ha, la = [], []  # handles and labels of the named histories
    for s, lab, c, ls, lw, mk in zip(MAIN["named"], SHORT, SFH_COL, SFH_LS, SFH_LW, SFH_MK):  # one line per history
        h, = ax.plot(x, s["curve"], color=c, ls=ls, lw=lw, marker=mk or "None", markersize=2.6, markevery=12)
        ha.append(h)
        la.append(f"{lab}, $A_V$={s['AV']:.2f}")  # the legend shows the history and its A_V
    for s, s0, s1 in zip(MAIN["named"], EDGE_LO["named"], EDGE_HI["named"]):  # the eta band of the chosen history
        if s["label"] == ETA_BAND:  # only that history gets the band
            c0, c1 = np.asarray(s0["curve"]), np.asarray(s1["curve"])  # its two edge attenuation curves
            ax.fill_between(x, np.minimum(c0, c1), np.maximum(c0, c1), color=ETA_BAND_COL, alpha=0.45, lw=0, zorder=1.5)  # the band
    hr_eta = [Patch(fc=ETA_BAND_COL, alpha=0.45, lw=0)]  # legend patch of the band
    named = legend(ax, ha, la, title="named SFH", loc="upper left", handlelength=1.1, handletextpad=0.25)  # the history legend
    ax.add_artist(named)  # keep it when the second legend is added
    hr = [Line2D([], [], color=COL["grey"], ls=ls, lw=1.0) for ls in REF_STYLE] + [Line2D([], [], color=COL["ink"], ls="--", lw=1.0)]
    lr = ["Calzetti (2000)", "SMC bar (Gordon 2003)", "MW (Cardelli 1989)", r"extinction curve ($f_{\rm C}$ = %.2f)" % MAIN["f_C"]]
    hr += hr_eta  # the band entry
    lr += [r"$\eta$ 0.1$-$1.6, del. $\tau$ = 3 Gyr"]  # its label
    legend(ax, hr, lr, loc="upper left", bbox=(REF_LEG_X, 1.0))  # the reference legend, right of the history legend
    ax.text(8.05, 0.25, "stochastic SFHs\n(gray band)", color=COL["grey"], ha="right", va="bottom", fontsize=7.5,
            linespacing=0.95)  # label of the grey band in the empty lower right


def draw_b(ax):
    """Panel (b): per GSWLC A_V bin, half the 16-84% width of log10 S against the bin's median A_V."""
    top = max(0.17, 1.08 * max(max(SCAT["scatter"][k]["hw1684"]) for k in ("a", "c", "gswlc")))  # y range from the largest value
    grid(ax)  # light grid
    ax.set_xlim(0, 1.7)  # x range in A_V
    ax.set_ylim(0, top)  # y range
    ax.set_xlabel(r"median $A_V$ in the bin")  # x axis label
    ax.set_ylabel(r"half 16–84% width" "\n" r"of $\log_{10} S$", linespacing=1.0)  # y axis label on two lines
    ax.set_title(TITLE_B, pad=4)  # panel title
    handles, labels = [], []  # the series handles and labels
    for key, lab, c, ls, mk in SERIES:  # one line per series
        s = SCAT["scatter"][key]  # the bins of this series
        h, = ax.plot(s["medAV"], s["hw1684"], color=c, ls=ls, lw=1.3, marker=mk, markersize=3.6)  # the line with markers
        if "err" in s:  # GSWLC: bootstrap error of the spread in each bin
            ax.errorbar(s["medAV"], s["hw1684"], yerr=s["err"], fmt="none", ecolor=c, elinewidth=0.8, capsize=1.5,
                        zorder=h.get_zorder())  # error bars in the series colour
        handles.append(h)
        labels.append(lab)
    legend(ax, handles, labels, loc="upper right")  # the series legend in the upper right


fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.35, STACK_H), gridspec_kw=dict(height_ratios=[1.45, 1.0]))  # panel (a) is taller
fig.subplots_adjust(left=0.165, right=0.97, bottom=0.1, top=0.945, hspace=0.45)  # margins and the gap between the panels
draw_a(a1)  # panel (a) on top
draw_b(a2)  # panel (b) below
save_fig_exact(fig, NAME)  # save at the printed size
