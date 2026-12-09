"""Figure F2 (fig:joint_contours): Joint posterior of the geometry and grain parameters from the z~0 data (GSWLC) and the z~1
stacks (KC13), with contours at 68% and 95%.  The panels are log m0, beta_age, log(theta0/m0), log m_bc, log(theta_bc/m_bc)
with m_bc the mean birth-cloud column, f_C at z~0 (filled) and at z~1 (hatched), and eta.  The star and the dotted lines show
the smoothed maximum-likelihood fit, and the dashed lines show the posterior median.
Reads laplace_dust/data/figdata/F2_joint_contours.json.
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from common import FONT, load_data, save_fig_exact, style

style(size=FONT["tick"])
plt.rcParams.update({"axes.labelsize": FONT["label"], "xtick.labelsize": FONT["tick"], "ytick.labelsize": FONT["tick"],
                     "legend.fontsize": FONT["legend"]})
INK = "#141414"
FILL_C, HATCH_C = "#4a78b5", "#c0582b"  # z~0 / joint: blue fill; z~1: vermilion hatch (greyscale: fill vs hatch)
CORNER_SIZE = 5.0  # in, square
LABELS = {"log_m0": r"$\log m_0$", "beta": r"$\beta_{\rm age}$", "log_rel": r"$\log(\theta_0/m_0)$", "log_mbc": r"$\log m_{\rm bc}$",
          "log_rbc": r"$\log(\theta_{\rm bc}/m_{\rm bc})$", "f_C": r"$f_{\rm C}$", "eta": r"$\eta$"}
plt.rcParams["hatch.color"] = HATCH_C
plt.rcParams["hatch.linewidth"] = 0.6

D = load_data("F2_joint_contours")
P = D["params"]
N = len(P)
COMBOS = {(p["row"], p["col"]): p["combos"] for p in D["pairs"]}


def draw_diagonal(a, p):
    """Histogram of one parameter (one line per series) with its median (dashed) and best fit (dotted)."""
    for s in p["series"]:
        c = FILL_C if s["style"] == "fill" else HATCH_C
        edges = s["edges"]
        centers = 0.5 * (edges[:-1] + edges[1:])
        a.hist(centers, bins=edges, weights=s["density"], histtype="step", color=c, lw=1.2, ls="-" if s["style"] == "fill" else (0, (3, 1.5)))
        a.axvline(s["median"], color=c, lw=0.8, ls="--")
        a.axvline(s["best"], color=INK, lw=0.8, ls=":")
    a.set_yticks([])


def draw_pair(a, combos, p_range_i):
    """Filled (both series fill) or hatched 68% and 95% density contours, with the best-fit star, for one panel."""
    for combo in combos:
        H = combo["H"].T
        lv = combo["levels"]
        xc, yc = combo["xc"], combo["yc"]
        top = H.max() * 1.01
        if combo["style"] == "fill":
            a.contourf(xc, yc, H, levels=[lv[0], lv[1], top], colors=[FILL_C], alpha=0.0)
            a.contourf(xc, yc, H, levels=[lv[0], top], colors=[FILL_C], alpha=0.25)
            a.contourf(xc, yc, H, levels=[lv[1], top], colors=[FILL_C], alpha=0.45)
            a.contour(xc, yc, H, levels=[lv[0], lv[1]], colors=[FILL_C], linewidths=0.7)
        else:
            a.contourf(xc, yc, H, levels=[lv[0], top], colors="none", hatches=["////"])
            a.contour(xc, yc, H, levels=[lv[0], lv[1]], colors=[HATCH_C], linewidths=0.8, linestyles=[(0, (3, 1.5))])
        a.plot(combo["best_x"], combo["best_y"], marker="*", ms=6, color=INK, mec="white", mew=0.4, zorder=6)
    a.set_ylim(p_range_i)


fig, ax = plt.subplots(N, N, figsize=(CORNER_SIZE, CORNER_SIZE), gridspec_kw=dict(hspace=0.06, wspace=0.06))
fig.subplots_adjust(left=0.72 / CORNER_SIZE, right=1 - 0.04 / CORNER_SIZE, bottom=0.74 / CORNER_SIZE, top=1 - 0.04 / CORNER_SIZE)
for i, pi in enumerate(P):
    for j, pj in enumerate(P):
        a = ax[i, j]
        if j > i:
            a.axis("off")
            continue
        if i == j:
            draw_diagonal(a, pi)
        else:
            draw_pair(a, COMBOS[(i, j)], pi["range"])
        a.set_xlim(pj["range"])
        a.tick_params(labelsize=FONT["tick"], direction="in", length=2.5)
        _xl = pj["range"]
        _w = _xl[1] - _xl[0]
        a.set_xticks([t for t in MaxNLocator(2).tick_values(*_xl) if _xl[0] + 0.10 * _w < t < _xl[1] - 0.10 * _w])
        if i != j:
            a.yaxis.set_major_locator(MaxNLocator(3))
        if i < N - 1:
            a.set_xticklabels([])
        else:
            a.set_xlabel(LABELS[pj["name"]], fontsize=FONT["label"])
            a.tick_params(axis="x", labelrotation=0)
        if j > 0 or i == 0:
            a.set_yticklabels([])
        else:
            a.set_ylabel(LABELS[pi["name"]], fontsize=FONT["label"])
hs = [Patch(fc=FILL_C, alpha=0.45, ec=FILL_C, label=r"joint posterior; $f_{\rm C}$ at $z\sim0$"),
      Patch(fc="none", ec=HATCH_C, hatch="////", label=r"$f_{\rm C}$ at $z\sim1$"),
      Line2D([], [], marker="*", ls="", color=INK, ms=7, label="best fit (dotted on the diagonal)"),
      Line2D([], [], color=INK, ls="--", lw=0.8, label="posterior median (diagonal)")]
fig.legend(handles=hs, loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=FONT["legend"], frameon=False)
save_fig_exact(fig, "F2_joint_contours")
