"""Figure F1: the joint posterior of the paper's main fit (the default fit, 4 NUTS chains, 4000 draws), with a prior on beta_age
from TNG50. One-dimensional histograms on the diagonal, with the posterior median (dashed) and the default values (dotted);
two-dimensional 68% and 95% contours below it, with the best fit as a star. The abundance f_C is held at 0.5 in the fit, so it
is not a constraint and the corner shows the birth-cloud scatter sigma_bc in its place. The axes span the 95% region of the draws."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, MultipleLocator

from common import FONT, load_data, save_fig_exact, style

style(size=FONT["tick"])
plt.rcParams.update({"axes.labelsize": FONT["label"], "xtick.labelsize": FONT["tick"], "ytick.labelsize": FONT["tick"],
                     "legend.fontsize": FONT["legend"]})
INK = "#141414"
FILL_C = "#4a78b5"  # the joint posterior: blue fill
CORNER_P = [("log_m0", r"$\log m_0$"), ("beta", r"$\beta_{\rm age}$"), ("log_rel", r"$\log(\theta_0/m_0)$"), ("log_mbc", r"$\log m_{\rm bc}$"),
            ("log_rbc", r"$\log(\theta_{\rm bc}/m_{\rm bc})$"), ("sig_A", r"$\sigma_{\rm bc}$"), ("eta", r"$\eta$")]
CORNER_TICKS = {"log_m0": [-0.6, -0.3], "beta": [0.0, 0.2], "log_rel": [0.0, 0.5], "log_mbc": [0.0, 0.5, 1.0], "log_rbc": [-0.2, 0.1],
                "sig_A": [0.3, 0.6], "eta": [0.4, 0.8]}  # round ticks, the same in each row and column
CORNER_SIZE = 5.0  # in: the 7 x 7 grid

d = load_data("F1_joint_contours")
P = {p["name"]: p for p in d["params"]}  # axis ranges, histograms, medians and default values
PAIRS = {(c["row"], c["col"]): c for c in d["pairs"]}  # density grids of the lower triangle; bin centers are per parameter
N = len(CORNER_P)
fig, ax = plt.subplots(N, N, figsize=(CORNER_SIZE, CORNER_SIZE), gridspec_kw=dict(hspace=0.06, wspace=0.06))
fig.subplots_adjust(left=0.72 / CORNER_SIZE, right=1 - 0.04 / CORNER_SIZE, bottom=0.64 / CORNER_SIZE, top=1 - 0.04 / CORNER_SIZE)


def rng(k):
    """The axis range of parameter k."""
    return tuple(P[k]["range"])


def minus_ticks(axis):
    """Tick labels with a true minus sign, and minor ticks every 0.1."""
    axis.set_major_formatter(lambda v, _: f"{v:g}".replace("-", "\u2212"))
    axis.set_minor_locator(MultipleLocator(0.1))


for i, (ki, li) in enumerate(CORNER_P):
    for j, (kj, lj) in enumerate(CORNER_P):
        a = ax[i, j]
        if j > i:
            a.axis("off")
            continue
        if i == j:  # the one-dimensional histogram, with the median and the default value
            p = P[ki]
            a.stairs(p["density"], p["edges"], color=FILL_C, lw=1.2, ls="-")
            a.axvline(p["median"], color=FILL_C, lw=0.8, ls="--")
            a.axvline(p["best"], color=INK, lw=0.8, ls=":")
            a.set_yticks([])
        else:  # the two-dimensional contours of the pair
            c = PAIRS[(i, j)]
            xc, yc = np.asarray(P[kj]["centers"]), np.asarray(P[ki]["centers"])
            H, lv = np.asarray(c["H"]), c["levels"]
            a.contourf(xc, yc, H.T, levels=[lv[0], lv[1], H.max() * 1.01], colors=[FILL_C], alpha=0.0)
            a.contourf(xc, yc, H.T, levels=[lv[0], H.max() * 1.01], colors=[FILL_C], alpha=0.25)
            a.contourf(xc, yc, H.T, levels=[lv[1], H.max() * 1.01], colors=[FILL_C], alpha=0.45)
            a.contour(xc, yc, H.T, levels=[lv[0], lv[1]], colors=[FILL_C], linewidths=0.7)
            a.plot(c["best_x"], c["best_y"], marker="*", ms=6, color=INK, mec="white", mew=0.4, zorder=6, clip_on=False)
            a.set_ylim(rng(ki))
            a.yaxis.set_major_locator(FixedLocator(CORNER_TICKS[ki]))
            minus_ticks(a.yaxis)
        a.set_xlim(rng(kj))
        a.tick_params(labelsize=FONT["tick"], direction="in", length=2.5)
        a.set_xticks(CORNER_TICKS[kj])
        minus_ticks(a.xaxis)
        if i < N - 1:
            a.set_xticklabels([])
        else:
            a.set_xlabel(lj, fontsize=FONT["label"])
            a.tick_params(axis="x", labelrotation=0)
        if j > 0 or i == 0:
            a.set_yticklabels([])
        else:
            a.set_ylabel(li, fontsize=FONT["label"])
hs = [Patch(fc=FILL_C, alpha=0.45, ec=FILL_C, label="joint posterior"),
      Line2D([], [], marker="*", ls="", color=INK, ms=7, label="default values (dotted on the diagonal)"),
      Line2D([], [], color=INK, ls="--", lw=0.8, label="posterior median (diagonal)")]
fig.legend(handles=hs, loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=FONT["legend"], frameon=False)
save_fig_exact(fig, "F1_joint_contours")
