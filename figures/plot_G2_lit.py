"""Figure 9 (fig:lit): Model fits to published attenuation curves. The solid lines are eight published attenuation curves (Lo Faro et al.
2017; Calzetti et al. 2000; Kriek and Conroy 2013; Salim et al. 2018; Reddy et al. 2015; Conroy et al. 2010; Shivaei et al. 2020), and the
dashed lines are the model fits at the posterior median eta of the joint fit. Reads laplace_dust/data/figdata/G2_lit.json.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from common import FONT, PALETTE, grid, load_data, save_fig_exact, style

style(size=FONT["label"], legend=FONT["legend"], legend_boost=0.0, lw=1.3)
plt.rcParams.update({"axes.labelsize": FONT["label"], "xtick.labelsize": FONT["tick"], "ytick.labelsize": FONT["tick"],
                     "legend.fontsize": FONT["legend"]})

D = load_data("G2_lit")
DATA_C, MODEL_C = PALETTE["data"], PALETTE["model"]
NC, NR = 4, 2
PW, PH = 1.575, 0.80  # landscape panel [in]
TITLE = 0.23  # one-line curve name (10 pt) above each panel [in]
GX, GY = 0.10, 0.04  # gaps between panels [in]
W_LEFT, W_RIGHT = 0.42, 0.08  # y label and tick room; right margin [in]
W = W_LEFT + NC * PW + (NC - 1) * GX + W_RIGHT  # = 7.10 in
H_BOT, H_TOP = 0.44, 0.32  # x tick labels + common x label; legend row [in]
H = H_BOT + H_TOP + NR * (TITLE + PH) + (NR - 1) * GY

fig, axes = plt.subplots(NR, NC, figsize=(W, H), sharex=True, sharey=True)
fig.subplots_adjust(left=W_LEFT / W, right=1 - W_RIGHT / W, bottom=H_BOT / H, top=1 - H_TOP / H,
                    wspace=GX / PW, hspace=(TITLE + GY) / PH)

for a, c in zip(axes.ravel(), D["curves"]):
    grid(a)
    a.plot(c["x"], c["target"], color=DATA_C, lw=1.3, zorder=3)
    a.plot(c["x_model"], c["model"], color=MODEL_C, ls=(0, (4, 2)), lw=1.0, zorder=4)
    a.set_xlim(1, 8.2)
    a.set_ylim(0, D["ymax"])
    a.set_xticks([2, 4, 6, 8])
    a.set_yticks([2, 4, 6])
    a.tick_params(length=2.5, pad=1.5)
    a.set_title(c["title"], fontsize=FONT["legend"], pad=2)

fig.supxlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]", y=0.10 / H, fontsize=FONT["label"])
fig.supylabel(r"$A_\lambda/A_V$", x=0.02, fontsize=FONT["label"])

handles = [Line2D([], [], color=DATA_C, lw=1.3, label="published attenuation curve"),
           Line2D([], [], color=MODEL_C, ls=(0, (4, 2)), lw=1.0, label=r"model fit, $\eta=%.2f$" % D["eta"])]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1 - H_TOP / H + 0.01), ncol=2, frameon=False,
           fontsize=FONT["legend"], handlelength=2.4, columnspacing=2.0)
save_fig_exact(fig, "G2_lit")
