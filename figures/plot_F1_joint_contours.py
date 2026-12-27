"""Figure F1: the joint posterior of the final model: one-dimensional histograms on the diagonal (with the posterior median
and the best fit) and two-dimensional 68% and 95% contours below it. f_C has two series: at z~0 (filled) and at z~1 (hatched)."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from common import FONT, grid, load_data, save_fig_exact, style

style(size=FONT["tick"])
plt.rcParams.update({"axes.labelsize": FONT["label"], "xtick.labelsize": FONT["tick"], "ytick.labelsize": FONT["tick"],
                     "legend.fontsize": FONT["legend"]})
INK = "#141414"
FILL_C, HATCH_C = "#4a78b5", "#c0582b"  # z~0 / joint: blue fill; z~1: vermilion hatch
CORNER_P = [("log_m0", r"$\log m_0$"), ("beta", r"$\beta_{\rm age}$"), ("log_rel", r"$\log(\theta_0/m_0)$"), ("log_mbc", r"$\log m_{\rm bc}$"),
            ("log_rbc", r"$\log(\theta_{\rm bc}/m_{\rm bc})$"), ("f_C", r"$f_{\rm C}$"), ("eta", r"$\eta$")]
CORNER_SIZE = 5.0  # in: the 7 x 7 grid

d = load_data("F1_joint_contours")
P = {p["name"]: p for p in d["params"]}  # the histograms, medians, best fits and ranges of each parameter
PAIRS = {(c["row"], c["col"]): c["combos"] for c in d["pairs"]}  # the two-dimensional grids of each lower-triangle cell
N = len(CORNER_P)
plt.rcParams["hatch.color"] = HATCH_C
plt.rcParams["hatch.linewidth"] = 0.6
fig, ax = plt.subplots(N, N, figsize=(CORNER_SIZE, CORNER_SIZE), gridspec_kw=dict(hspace=0.06, wspace=0.06))
fig.subplots_adjust(left=0.72 / CORNER_SIZE, right=1 - 0.04 / CORNER_SIZE, bottom=0.64 / CORNER_SIZE, top=1 - 0.04 / CORNER_SIZE)


def rng(k):
    """The plotted range of parameter k."""
    return tuple(P[k]["range"])


for i, (ki, li) in enumerate(CORNER_P):
    for j, (kj, lj) in enumerate(CORNER_P):
        a = ax[i, j]
        if j > i:
            a.axis("off")
            continue
        if i == j:  # the one-dimensional histogram of each series
            for s in P[ki]["series"]:
                c = FILL_C if s["style"] == "fill" else HATCH_C
                a.stairs(s["density"], s["edges"], color=c, lw=1.2, ls="-" if s["style"] == "fill" else (0, (3, 1.5)))
                a.axvline(s["median"], color=c, lw=0.8, ls="--")
                a.axvline(s["best"], color=INK, lw=0.8, ls=":")
            a.set_yticks([])
        else:  # the two-dimensional contours of the pair
            for cb in PAIRS[(i, j)]:
                xc, yc, H, lv = np.asarray(cb["xc"]), np.asarray(cb["yc"]), np.asarray(cb["H"]), cb["levels"]
                if cb["style"] == "fill":
                    a.contourf(xc, yc, H.T, levels=[lv[0], lv[1], H.max() * 1.01], colors=[FILL_C], alpha=0.0)
                    a.contourf(xc, yc, H.T, levels=[lv[0], H.max() * 1.01], colors=[FILL_C], alpha=0.25)
                    a.contourf(xc, yc, H.T, levels=[lv[1], H.max() * 1.01], colors=[FILL_C], alpha=0.45)
                    a.contour(xc, yc, H.T, levels=[lv[0], lv[1]], colors=[FILL_C], linewidths=0.7)
                else:
                    a.contourf(xc, yc, H.T, levels=[lv[0], H.max() * 1.01], colors="none", hatches=["////"])
                    a.contour(xc, yc, H.T, levels=[lv[0], lv[1]], colors=[HATCH_C], linewidths=0.8, linestyles=[(0, (3, 1.5))])
                a.plot(cb["best_x"], cb["best_y"], marker="*", ms=6, color=INK, mec="white", mew=0.4, zorder=6)
            a.set_ylim(rng(ki))
        a.set_xlim(rng(kj))
        a.tick_params(labelsize=FONT["tick"], direction="in", length=2.5)
        xl = rng(kj)
        w = xl[1] - xl[0]
        ticks = []  # at most two x ticks, kept away from the edges, a tick only if it is far enough from the last one
        for t in MaxNLocator(4, steps=[1, 2, 5, 10]).tick_values(*xl):
            if xl[0] + 0.12 * w < t < xl[1] - 0.12 * w and all(abs(t - u) > 0.7 * w for u in ticks):
                ticks.append(t)
        a.set_xticks(ticks)
        if i != j:
            a.yaxis.set_major_locator(MaxNLocator(3))
        if i < N - 1:
            a.set_xticklabels([])
        else:
            a.set_xlabel(lj, fontsize=FONT["label"])
            a.tick_params(axis="x", labelrotation=0)
        if j > 0 or i == 0:
            a.set_yticklabels([])
        else:
            a.set_ylabel(li, fontsize=FONT["label"])
hs = [Patch(fc=FILL_C, alpha=0.45, ec=FILL_C, label=r"joint posterior; $f_{\rm C}$ at $z\sim0$"),
      Patch(fc="none", ec=HATCH_C, hatch="////", label=r"$f_{\rm C}$ at $z\sim1$"),
      Line2D([], [], marker="*", ls="", color=INK, ms=7, label="best fit (dotted on the diagonal)"),
      Line2D([], [], color=INK, ls="--", lw=0.8, label="posterior median (diagonal)")]
fig.legend(handles=hs, loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=FONT["legend"], frameon=False)
save_fig_exact(fig, "F1_joint_contours")
