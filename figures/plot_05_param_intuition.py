"""Figure 05: the dust geometry behind each parameter, and what it does to the optical depth of a young and an old star.

Top: edge-on sketches of a low and a high value of each parameter. Bottom: tau_V P(tau_V | t) for a 10 Myr star (thin, star marker)
and a 5 Gyr star (thick, circle). The low value is gray and the high value black; where the two coincide the low curve is drawn as gray dashes on the black one."""

import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Circle, Rectangle
from common import PALETTE, paper_fonts, load_data, panel_letter, save_fig, style
style(size=10)
paper_fonts()
ORDER = ["m0", "beta", "rel", "nu", "m_bc", "r_bc"]
d = load_data("05_param_intuition")
LEVEL_COL = {"low": "0.6", "high": "#000000"}
AGE_LW = {"young": 0.85, "old": 3.2}
AGE_MS = {"young": 7.5, "old": 4.6}                            # 10 Myr star, 5 Gyr circle
C_Y, C_O, DUST, INK = PALETTE["young"], PALETTE["old"], PALETTE["dust_dark"], PALETTE["ink"]
SHORT = {"m0": "$m_0$\n1 Gyr column", "beta": r"$\beta_{\rm age}$" "\nslope with age", "m_bc": r"$m_{\rm bc}$" "\nbirth column",
         "r_bc": r"$\theta_{\rm bc}/m_{\rm bc}$" "\nbirth relative width", "rel": r"$\theta_0/m_0$" "\nrelative width", "nu": r"$s_{\rm old}$" "\nold-star width"}
RNG = np.random.default_rng(4)                                  # the random clump positions of the "rel" sketch


def layer(ax, a=0.4, half=0.08):
    """Draw the uniform dust layer (opacity a, half thickness half) on ax."""
    ax.add_patch(Rectangle((0.03, 0.42 - half), 0.94, 2 * half, color=DUST, alpha=a, lw=0, zorder=1))


def star(ax, x, y, c):
    """Draw a star (young) or dot (old) at (x, y) in color c, with an arrow toward the observer."""
    ax.annotate("", xy=(x, 0.93), xytext=(x, y), arrowprops=dict(arrowstyle="-|>", color=c, lw=0.9, alpha=0.75, mutation_scale=6), zorder=3)
    young = c == C_Y
    ax.plot(x, y, "*" if young else "o", ms=8.5 if young else 3.6, color=c, mec="white", mew=0.4, zorder=5)


def sketch(ax, key, level):
    """Draw the cartoon of the geometry for parameter `key` at level "high" or "low" on ax."""
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_axis_off(); ax.grid(False); hi = level == "high"; y0 = 0.42
    if key == "nu":                                                   # s_old: two old stars in the layer; the same dust area in both sketches
        if hi:
            for x in (0.55, 0.87):
                ax.add_patch(Ellipse((x, y0), 0.226, 0.35, color=DUST, alpha=0.75, lw=0, zorder=2))
            ax.add_patch(Rectangle((0.22, y0 - 0.08), 0.16, 0.16, color=DUST, alpha=0.4, lw=0, zorder=1.5))
        else:
            ax.add_patch(Rectangle((0.03, y0 - 0.08), 0.94, 0.16, color=DUST, alpha=0.4, lw=0, zorder=1))
        star(ax, 0.30, y0, C_Y); star(ax, 0.55, y0, C_O); star(ax, 0.71, y0, C_O)
    elif key == "m0":
        layer(ax, 0.75 if hi else 0.2, 0.12 if hi else 0.06); star(ax, 0.3, y0, C_Y); star(ax, 0.68, y0, C_O)
    elif key == "rel":                                                # same total dust: many small clumps (low) against a few big ones (high)
        layer(ax, 0.08); n = 3 if hi else 14; s = 0.07 * np.sqrt(14 / n)
        xs = [0.3] + list(RNG.uniform(0.08, 0.92, n - 1)); ys = [y0] + list(y0 + RNG.normal(0, 0.03, n - 1))
        for i, (x, y) in enumerate(zip(xs, ys)):
            w, hgt = (0.17, 0.15) if i == 0 else (s, 0.6 * s)        # the young star's clump has the same size in both sketches
            ax.add_patch(Ellipse((x, y), w, hgt, color=DUST, alpha=0.75, lw=0, zorder=2))
        star(ax, 0.3, y0, C_Y); star(ax, 0.68, y0, C_O)
    elif key == "beta":                                               # m(t) tilts with age: a larger clump at high beta around the young star
        layer(ax, 0.07 if hi else 0.2)
        ax.add_patch(Ellipse((0.3, y0), 0.3 if hi else 0.17, 0.26 if hi else 0.15, color=DUST, alpha=0.8, lw=0, zorder=2))
        star(ax, 0.3, y0, C_Y); star(ax, 0.68, y0, C_O)
    elif key == "m_bc":                                               # the birth-cloud column: a small cloud around the young star (low) or a large one (high)
        layer(ax, 0.2)
        ax.add_patch(Circle((0.3, y0), 0.13 if hi else 0.06, color=DUST, alpha=0.9 if hi else 0.5, lw=0, zorder=4))
        star(ax, 0.3, y0, C_Y); star(ax, 0.68, y0, C_O)
    elif key == "r_bc":                                               # same birth-cloud dust: many small clumps (low) or two big ones (high)
        layer(ax, 0.2)
        cl = [(x, y0 + (0.04 if i % 2 else -0.04), 0.045) for i, x in enumerate(np.linspace(0.12, 0.48, 7))] if not hi else [(0.3, y0, 0.084), (0.47, y0, 0.084)]
        if not hi: cl[3] = (0.3, y0, 0.045)
        for x, y, r in cl:
            ax.add_patch(Ellipse((x, y), 2 * r, 1.8 * r, color=DUST, alpha=0.75, lw=0, zorder=4))
        star(ax, 0.3, y0, C_Y); star(ax, 0.68, y0, C_O)
    ax.text(0.03, 0.02, level, ha="left", va="bottom", fontsize=10, color=PALETTE["ref"])


def tau_range(panels):
    """One tau_V range for every cell: from 0.05 to 1.2 times the 99th percentile of the widest curve (in ln tau)."""
    lt = np.log(np.array(d["tau"])); q = []
    for p in panels:
        for c in p["curves"]:
            w = np.asarray(c["tauP"]); cd = np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(lt)); cd = cd / cd[-1]
            q.append(np.exp(np.interp(0.99, cd, lt[1:])))
    return (0.05, float(1.2 * max(q)))


def ptau(ax, panel, xr):
    """Draw the tau_V distribution of one parameter panel for a 10 Myr and a 5 Gyr star on ax."""
    tau = np.array(d["tau"])
    for c in panel["curves"]:
        col = LEVEL_COL[c["level"]]
        young = c["age"] == "young"
        lw, ms, ls, z = AGE_LW[c["age"]], AGE_MS[c["age"]], "-", 3
        twin = [o for o in panel["curves"] if o["age"] == c["age"] and o["level"] != c["level"]]
        if twin and np.allclose(c["tauP"], twin[0]["tauP"], rtol=0.02, atol=2e-3):   # low and high coincide: one line, grey dashes on black
            if c["level"] == "high": ms += 2.5
            else: ls, z = (0, (3, 3) if young else (1.2, 1.2)), 3.5
        ax.plot(tau, c["tauP"], color=col, lw=lw, ls=ls, zorder=z)
        ip = int(np.argmax(c["tauP"]))
        ax.plot(tau[ip], c["tauP"][ip], marker="*" if young else "o", ms=ms, color=col, mec="white", mew=0.5, zorder=5 if c["level"] == "high" else 5.5)
    peak = max(max(c["tauP"]) for c in panel["curves"])
    ax.set_xscale("log"); ax.set_xlim(*xr); ax.set_ylim(0, 1.1 * peak)
    xt = [t for t in (0.01, 0.1, 1, 10) if t >= xr[0]]
    ax.set_xticks(xt); ax.set_xticklabels([f"{t:g}" for t in xt]); ax.minorticks_off()
    ax.set_yticks([])
    ax.tick_params(labelsize=10, length=2, pad=1.5); ax.set_xlabel(r"$\tau_V$", fontsize=10, labelpad=0)


panels = sorted(d["panels"], key=lambda p: ORDER.index(p["key"]))
XR = tau_range(panels)
fig = plt.figure(figsize=(7.1, 2.65))
outer = fig.add_gridspec(1, len(panels), left=0.03, right=0.998, top=0.88, bottom=0.205, wspace=0.1)
for n, panel in enumerate(panels):
    cell = outer[0, n].subgridspec(2, 2, height_ratios=[0.66, 1.0], hspace=0.05, wspace=0.04)
    a0 = fig.add_subplot(cell[0, 0]); sketch(a0, panel["key"], "low")
    a1 = fig.add_subplot(cell[0, 1]); sketch(a1, panel["key"], "high")
    p0, p1 = a0.get_position(), a1.get_position()
    fig.text(0.5 * (p0.x0 + p1.x1), p0.y1 + 0.012, SHORT[panel["key"]], ha="center", va="bottom", fontsize=10, linespacing=1.0)
    ax = fig.add_subplot(cell[1, :]); ptau(ax, panel, XR); panel_letter(ax, "abcdef"[n])
    if n == 0:
        ax.set_ylabel(r"$\tau_V\,P(\tau_V\,|\,t)$", fontsize=10, labelpad=1)
h = [plt.Line2D([], [], color=INK, lw=AGE_LW["young"], marker="*", ms=AGE_MS["young"], mec="white", mew=0.5, label="10 Myr"),
     plt.Line2D([], [], color=INK, lw=AGE_LW["old"], marker="o", ms=AGE_MS["old"], mec="white", mew=0.5, label="5 Gyr"),
     plt.Line2D([], [], color=LEVEL_COL["low"], ls="-", lw=1.6, label="low"), plt.Line2D([], [], color=LEVEL_COL["high"], ls="-", lw=1.6, label="high")]
fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), fontsize=10, frameon=False, handlelength=1.6, handletextpad=0.4, columnspacing=1.6)
save_fig(fig, "05_param_intuition")
