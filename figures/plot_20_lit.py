"""Figure 20 (fig:lit): literature attenuation curves with the step-H2 model fit, eta = 0.90.

Eight representative published attenuation curves (solid blue, A_lambda/A_V against 1/lambda), each with the model fit to it
(dashed crimson), in a 2 x 4 grid of panels with shared axes.  Each panel is titled with the name of its law.
Reads laplace_dust/data/figdata/20_lit.json.  Saves figures/output/20_lit.pdf at its printed size (7.10 in wide).
"""
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # so that common.py is found from any working directory
from common import PALETTE, grid, load_data, paper_fonts, save_fig_exact, style  # noqa: E402

NAME = "20_lit"  # data file and PDF name
DATA_C, MODEL_C = PALETTE["data"], PALETTE["model"]  # published attenuation curve blue, model fit crimson
NC, NR = 4, 2  # panels per row and per column
PW, PH = 1.575, 0.80  # landscape panel size [in]
TITLE = 0.18  # one-line name of the law above each panel [in]
GX, GY = 0.10, 0.04  # gaps between panels [in]
W_LEFT, W_RIGHT = 0.42, 0.08  # room for the y label and ticks; right margin [in]
W = W_LEFT + NC * PW + (NC - 1) * GX + W_RIGHT  # figure width = 7.10 in
H_BOT, H_TOP = 0.36, 0.26  # x tick labels and common x label; legend row [in]
H = H_BOT + H_TOP + NR * (TITLE + PH) + (NR - 1) * GY  # figure height, at most 3.5 in

style(size=9, legend=8, legend_boost=1.0, lw=1.3)  # the paper's style
paper_fonts()  # the paper's font sizes
plt.rcParams.update({"axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})  # label and tick sizes

D = load_data(NAME)  # the shipped data
YMAX = float(D["ymax"])  # common upper limit of A_lambda/A_V
fig, axes = plt.subplots(NR, NC, figsize=(W, H), sharex=True, sharey=True)  # 2 x 4 panels sharing both axes
fig.subplots_adjust(left=W_LEFT / W, right=1 - W_RIGHT / W, bottom=H_BOT / H, top=1 - H_TOP / H,
                    wspace=GX / PW, hspace=(TITLE + GY) / PH)  # place the panels in inches

for a, p in zip(axes.ravel(), D["panels"]):  # one panel per law, row by row
    grid(a)  # light grid behind the data
    a.plot(p["published_x"], p["published_y"], color=DATA_C, lw=1.3, zorder=3)  # the published attenuation curve
    a.plot(p["model_x"], p["model_y"], color=MODEL_C, ls=(0, (4, 2)), lw=1.0, zorder=4)  # the model fit, dashed
    a.set_xlim(1, 8.2)  # range of 1/lambda shown
    a.set_ylim(0, YMAX)  # the same range of A_lambda/A_V in every panel
    a.set_xticks([2, 4, 6, 8])  # x ticks
    a.set_yticks([2, 4, 6])  # y ticks
    a.tick_params(length=2.5, pad=1.5)  # short ticks close to the labels
    a.set_title(p["title"], fontsize=8, pad=2)  # the name of the law

fig.supxlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]", y=0.10 / H, fontsize=9)  # one x label for the whole figure
fig.supylabel(r"$A_\lambda/A_V$", x=0.02, fontsize=9)  # one y label for the whole figure

handles = [Line2D([], [], color=DATA_C, lw=1.3, label="published attenuation curve"),  # legend: the published attenuation curve
           Line2D([], [], color=MODEL_C, ls=(0, (4, 2)), lw=1.0, label=r"model fit, $\eta=0.90$")]  # legend: the model fit
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1 - H_TOP / H + 0.01), ncol=2, frameon=False,
           fontsize=8, handlelength=2.4, columnspacing=2.0)  # one row above the panels
save_fig_exact(fig, NAME)  # 7.10 in wide, as printed
