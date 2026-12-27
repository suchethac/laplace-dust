"""Figure 05 (fig:param_intuition): meaning of the geometry parameters. Sketches of low and high values of each parameter, above the
tau_V distributions that they produce. Cells in the order m0 (column at 1 Gyr), beta_age (slope of the column with age), theta0/m0
(relative width), s_old (old-star width), m_bc (birth-cloud column) and theta_bc/m_bc (birth-cloud relative width). Arrows show
sightlines toward the observer. The lower panels show tau_V P(tau_V | t) at 10 Myr (thin lines with stars) and 5 Gyr (thick lines
with circles) for the low (light) and high (dark) values. The sketches hold the same dust in many small or a few large clumps
(relative widths, diffuse and birth-cloud), and in a uniform slab or dense patches with gaps (s_old); the birth-cloud cells sketch
the cloud around the youngest stars. Reads laplace_dust/data/figdata/05_param_intuition.json.
"""
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Circle, Rectangle

from common import OUTPUT, PALETTE, load_data, panel_letter, paper_fonts, style

style(size=10)
paper_fonts()
d = load_data("05_param_intuition")
LEVEL_COL = {"low": plt.get_cmap("Blues")(0.55), "high": plt.get_cmap("Oranges")(0.85)}  # low = light blue, high = dark orange
LS = "-"  # low and high both solid; the age is shown by the width (10 Myr thin, 5 Gyr thick) and by the marker
AGE_LW = {"young": 1.0, "old": 2.0}
C_Y, C_O, DUST, INK = PALETTE["young"], PALETTE["old"], PALETTE["dust_dark"], PALETTE["ink"]
ORDER = ["m0", "beta", "rel", "nu", "m_bc", "r_bc"]  # physical groups: diffuse dust, then birth clouds
SHORT = {"m0": "$m_0$\n1 Gyr column", "beta": r"$\beta_{\rm age}$" "\nslope with age", "m_bc": r"$m_{\rm bc}$" "\nbirth column",
         "r_bc": r"$\theta_{\rm bc}/m_{\rm bc}$" "\nbirth relative width", "rel": r"$\theta_0/m_0$" "\nrelative width",
         "nu": r"$s_{\rm old}$" "\nold-star width"}
RNG = np.random.default_rng(4)


def layer(ax, a=0.4, half=0.08):
    """Draw the uniform dust layer (opacity a, half thickness half) on ax."""
    ax.add_patch(Rectangle((0.03, 0.42 - half), 0.94, 2 * half, color=DUST, alpha=a, lw=0, zorder=1))


def star(ax, x, y, c):
    """Draw a star at (x, y) in colour c with an arrow to the observer; young stars are stars, old stars small dots."""
    ax.annotate("", xy=(x, 0.93), xytext=(x, y), arrowprops=dict(arrowstyle="-|>", color=c, lw=0.9, alpha=0.75, mutation_scale=6), zorder=3)
    young = c == C_Y
    ax.plot(x, y, "*" if young else "o", ms=8.5 if young else 3.6, color=c, mec="white", mew=0.4, zorder=5)


def sketch(ax, key, level):
    """Draw the cartoon of the geometry for parameter key at level high or low on ax."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    ax.grid(False)
    hi = level == "high"
    y0 = 0.42
    if key == "nu":  # two old stars at the height of the layer; the same dust area in both sketches
        if hi:  # two patches (0.124) and a light strip at the young star's column (0.026) = slab area (0.150)
            for x in (0.55, 0.87):
                ax.add_patch(Ellipse((x, y0), 0.226, 0.35, color=DUST, alpha=0.75, lw=0, zorder=2))
            ax.add_patch(Rectangle((0.22, y0 - 0.08), 0.16, 0.16, color=DUST, alpha=0.4, lw=0, zorder=1.5))
        else:
            ax.add_patch(Rectangle((0.03, y0 - 0.08), 0.94, 0.16, color=DUST, alpha=0.4, lw=0, zorder=1))
        star(ax, 0.30, y0, C_Y)
        star(ax, 0.55, y0, C_O)
        star(ax, 0.71, y0, C_O)
    elif key == "m0":
        layer(ax, 0.75 if hi else 0.2, 0.12 if hi else 0.06)
        star(ax, 0.3, y0, C_Y)
        star(ax, 0.68, y0, C_O)
    elif key == "rel":  # the same total dust: many small clumps (low) against a few big ones (high)
        layer(ax, 0.08)
        n = 3 if hi else 14
        s = 0.07 * np.sqrt(14 / n)
        xs = [0.3] + list(RNG.uniform(0.08, 0.92, n - 1))
        ys = [y0] + list(y0 + RNG.normal(0, 0.03, n - 1))
        for i, (x, y) in enumerate(zip(xs, ys)):
            w, hgt = (0.17, 0.15) if i == 0 else (s, 0.6 * s)  # the young star's clump has one moderate size in both sketches
            ax.add_patch(Ellipse((x, y), w, hgt, color=DUST, alpha=0.75, lw=0, zorder=2))
        star(ax, 0.3, y0, C_Y)
        star(ax, 0.68, y0, C_O)
    elif key == "beta":  # the tilt with age: old stars see less dust
        layer(ax, 0.07 if hi else 0.2)
        ax.add_patch(Ellipse((0.3, y0), 0.3 if hi else 0.17, 0.26 if hi else 0.15, color=DUST, alpha=0.8, lw=0, zorder=2))
        star(ax, 0.3, y0, C_Y)
        star(ax, 0.68, y0, C_O)
    elif key == "m_bc":  # the birth-cloud column itself: a small thin cloud around the young star against a large dense one
        layer(ax, 0.2)
        ax.add_patch(Circle((0.3, y0), 0.13 if hi else 0.06, color=DUST, alpha=0.9 if hi else 0.5, lw=0, zorder=4))
        star(ax, 0.3, y0, C_Y)
        star(ax, 0.68, y0, C_O)
    elif key == "r_bc":  # the same birth-cloud dust (equal total area) in many small clumps (low) or two big ones (high)
        layer(ax, 0.2)
        cl = [(x, y0 + (0.04 if i % 2 else -0.04), 0.045) for i, x in enumerate(np.linspace(0.12, 0.48, 7))] if not hi else [(0.3, y0, 0.084), (0.47, y0, 0.084)]
        if not hi:
            cl[3] = (0.3, y0, 0.045)
        for x, y, r in cl:
            ax.add_patch(Ellipse((x, y), 2 * r, 1.8 * r, color=DUST, alpha=0.75, lw=0, zorder=4))
        star(ax, 0.3, y0, C_Y)
        star(ax, 0.68, y0, C_O)
    ax.text(0.03, 0.02, level, ha="left", va="bottom", fontsize=10, color=PALETTE["ref"])


def ptau(ax, panel, xr, peak):
    """Draw the tau_V distributions of one parameter panel (curves for young and old stars, weight at tau_V = 0) on ax."""
    tau = np.array(d["tau"])
    for c in panel["curves"]:
        if c["level"] == "base":
            continue
        col = LEVEL_COL[c["level"]]
        young = c["age"] == "young"  # one marker per curve, at its peak: star = 10 Myr, dot = 5 Gyr
        ax.plot(tau, c["tauP"], color=col, lw=AGE_LW[c["age"]], ls=LS, zorder=3)
        ip = int(np.argmax(c["tauP"]))
        ax.plot(tau[ip], c["tauP"][ip], marker="*" if young else "o", ms=6.5 if young else 4.2, color=col, mec="white", mew=0.5, zorder=5)
        if c["no_cloud"] > 0:
            x0 = 1.3e-4 if young else 1.9e-4
            ax.bar(x0, c["no_cloud"], width=x0 * 0.28, color=col, alpha=0.5 if c["level"] == "low" else 1.0, lw=0, zorder=4)
    ax.set_xscale("log")
    ax.set_xlim(*xr)
    ax.set_ylim(0, 1.1 * peak)
    ax.set_xticks([0.1, 1, 10])
    ax.set_xticklabels(["0.1", "1", "10"])
    ax.minorticks_off()
    ax.set_yticks([])  # each cell keeps its own y range
    ax.tick_params(labelsize=10, length=2, pad=1.5)
    ax.set_xlabel(r"$\tau_V$", fontsize=10, labelpad=0)


def tau_range(panels):
    """One common tau_V range for every cell: from 0.05 to 1.2 times the largest 99th percentile of the plotted density tau P(tau) d ln tau."""
    lt = np.log(np.array(d["tau"]))
    q = []
    for p in panels:
        for c in p["curves"]:
            if c["level"] == "base":
                continue
            w = np.asarray(c["tauP"])
            cd = np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(lt))
            cd = cd / cd[-1]
            q.append(np.exp(np.interp(0.99, cd, lt[1:])))
    return (0.05, float(1.2 * max(q)))


def peak_of(panel):
    """The tallest plotted value of a panel (curves or the tau_V = 0 weight), for its y range."""
    return max(max(max(c["tauP"]), c["no_cloud"]) for c in panel["curves"] if c["level"] != "base")


SHOWN = sorted(d["panels"], key=lambda p: ORDER.index(p["key"]))
XR = tau_range(SHOWN)
print("tau_V range:", XR)
H = 2.65
fig = plt.figure(figsize=(7.1, H))  # 7.1 in exactly (two columns)
outer = fig.add_gridspec(1, len(SHOWN), left=0.03, right=0.998, top=0.886, bottom=0.203, wspace=0.1)
for n, panel in enumerate(SHOWN):
    cell = outer[0, n].subgridspec(2, 2, height_ratios=[0.66, 1.0], hspace=0.05, wspace=0.04)
    a0 = fig.add_subplot(cell[0, 0])
    sketch(a0, panel["key"], "low")
    a1 = fig.add_subplot(cell[0, 1])
    sketch(a1, panel["key"], "high")
    p0, p1 = a0.get_position(), a1.get_position()  # the title is centred over the cell's two sketches
    fig.text(0.5 * (p0.x0 + p1.x1), p0.y1 + 0.012, SHORT[panel["key"]], ha="center", va="bottom", fontsize=10, linespacing=1.0)
    ax = fig.add_subplot(cell[1, :])
    ptau(ax, panel, XR, peak_of(panel))
    panel_letter(ax, "abcdef"[n])
    if n == 0:
        ax.set_ylabel(r"$\tau_V\,P(\tau_V\,|\,t)$", fontsize=10, labelpad=1)
h = [plt.Line2D([], [], color=INK, lw=AGE_LW["young"], marker="*", ms=6.5, mec="white", mew=0.5, label="10 Myr"),
     plt.Line2D([], [], color=INK, lw=AGE_LW["old"], marker="o", ms=4.2, mec="white", mew=0.5, label="5 Gyr")]
h += [plt.Line2D([], [], color=LEVEL_COL[l], ls=LS, lw=1.6, label=l) for l in ("low", "high")]
fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), fontsize=10, frameon=False, handlelength=1.6,
           handletextpad=0.4, columnspacing=1.6)
os.makedirs(OUTPUT, exist_ok=True)
fig.savefig(os.path.join(OUTPUT, "05_param_intuition.pdf"))
