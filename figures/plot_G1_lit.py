"""Figure G1: eight published attenuation curves (black), each with the model fit at the default eta of 0.60 (dashed, dark blue), in a 2 x 4 grid."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import FONT, PALETTE, grid, load_data, save_fig_exact, style

style(size=FONT["label"])
DATA_C, MODEL_C = PALETTE["data"], PALETTE["model"]
VALID_XMAX = {"Reddy 2015": 1e4 / 1500.0}  # the law's limit of validity at short wavelengths
NC, NR = 4, 2
PW, PH = 1.575, 1.03  # panel size [in]
GX, GY = 0.10, 0.04  # gaps between panels [in]
W_LEFT, W_RIGHT = 0.42, 0.08  # y label and tick room; right margin [in]
W = W_LEFT + NC * PW + (NC - 1) * GX + W_RIGHT  # 7.10 in
H_BOT, H_TOP = 0.44, 0.32  # x tick labels and common x label; legend row [in]
H = H_BOT + H_TOP + NR * PH + (NR - 1) * GY
D = load_data("G1_lit")
fig, axes = plt.subplots(NR, NC, figsize=(W, H), sharex=True, sharey=True)
fig.subplots_adjust(left=W_LEFT / W, right=1 - W_RIGHT / W, bottom=H_BOT / H, top=1 - H_TOP / H, wspace=GX / PW, hspace=GY / PH)

for a, c in zip(axes.ravel(), D["curves"]):
    grid(a)
    x, t = np.asarray(c["x"]), np.asarray(c["target"])  # the published curve
    xm, m = np.asarray(c["x_model"]), np.asarray(c["model"])  # the model fit on the fine grid
    xmax = VALID_XMAX.get(c["title"], np.inf)  # both lines stop at the law's limit of validity
    v = x <= xmax
    a.plot(x[v], t[v], color=DATA_C, lw=1.3, zorder=3)
    vf = xm <= xmax
    a.plot(xm[vf], m[vf], color=MODEL_C, ls=(0, (4, 2)), lw=1.0, zorder=4)
    a.set_xlim(1, 8.2)
    a.set_ylim(0, D["ymax"])
    a.set_xticks([2, 4, 6, 8])
    a.set_yticks([2, 4, 6])
    a.tick_params(length=2.5, pad=1.5)
    a.text(0.04, 0.96, c["title"], transform=a.transAxes, ha="left", va="top", fontsize=FONT["legend"])

fig.supxlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]", y=0.10 / H, fontsize=FONT["label"])
fig.supylabel(r"$A_\lambda/A_V$", x=0.02, fontsize=FONT["label"])
handles = [Line2D([], [], color=DATA_C, lw=1.3, label="published attenuation curve"),
           Line2D([], [], color=MODEL_C, ls=(0, (4, 2)), lw=1.0, label=r"model fit, $\eta=%.2f$" % D["eta"])]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1 - H_TOP / H + 0.01), ncol=2, frameon=False,
           fontsize=FONT["legend"], handlelength=2.4, columnspacing=2.0)
save_fig_exact(fig, "G1_lit")
