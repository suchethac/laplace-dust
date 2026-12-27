"""Figure 02: from the extinction curve and the geometry to the galaxy attenuation curve: the column distribution, its Laplace transform, single ages and the galaxy."""

import os
import numpy as np, matplotlib.pyplot as plt
from scipy.stats import gamma as G
from matplotlib.patches import Ellipse, Circle, Rectangle
from common import PALETTE, paper_fonts, load_data, panel_letter, save_fig, style
style(size=10)
paper_fonts()
ORDER = ["m0", "beta", "A_bc", "m_bc", "theta_bc", "rel", "nu", "R"]
HIDDEN = {"alpha"}                                                            # the gamma model has no clump index alpha: its cell is not drawn
d = load_data("05_param_intuition")
LEVEL_COL = {"low": "0.6", "high": "#000000"}
LS = {"low": "-", "high": "-"}                                 # both solid; age by width (10 Myr thin, 5 Gyr thick) and marker
AGE_LW = {"young": 0.85, "old": 3.2}
AGE_MS = {"young": 7.5, "old": 4.6}                            # 10 Myr star, 5 Gyr circle
C_Y, C_O, DUST, INK = PALETTE["young"], PALETTE["old"], PALETTE["dust_dark"], PALETTE["ink"]
TITLES = {"m0": "$m_0$\ncolumn at 1 Gyr", "rel": r"$\theta_0/m_0$" "\nrelative width", "alpha": r"$\alpha$" "\nclump index",
          "beta": r"$\beta_{\rm age}$" "\nslope of the column with age", "R": r"$R$" "\nclump-depth ratio", "nu": r"$s_{\rm old}$" "\nold-star width",
          "A_bc": r"$A_{\rm bc}$" "\nbirth-cloud column", "m_bc": r"$m_{\rm bc}$" "\nbirth-cloud column", "theta_bc": r"$\theta_{\rm bc}$" "\nbirth-cloud depth", "r_bc": r"$\theta_{\rm bc}/m_{\rm bc}$" "\nbirth-cloud relative width"}
SHORT = {"m0": "$m_0$\n1 Gyr column", "beta": r"$\beta_{\rm age}$" "\nslope with age", "m_bc": r"$m_{\rm bc}$" "\nbirth column", "theta_bc": r"$\theta_{\rm bc}$" "\nbirth depth", "r_bc": r"$\theta_{\rm bc}/m_{\rm bc}$" "\nbirth relative width",
         "birth": r"$m_{\rm bc}$, $\theta_{\rm bc}/m_{\rm bc}$" "\nbirth cloud", "rel": r"$\theta_0/m_0$" "\nrelative width", "nu": r"$s_{\rm old}$" "\nold-star width"}
RNG = np.random.default_rng(4)



def layer(ax, a=0.4, half=0.08):
    """Draw the uniform dust layer (opacity a, half thickness half) on ax."""
    ax.add_patch(Rectangle((0.03, 0.42 - half), 0.94, 2 * half, color=DUST, alpha=a, lw=0, zorder=1))


def star(ax, x, y, c):
    """Draw a star at (x, y) in color c with an arrow to the observer; young stars are stars, old stars small dots."""
    ax.annotate("", xy=(x, 0.93), xytext=(x, y), arrowprops=dict(arrowstyle="-|>", color=c, lw=0.9, alpha=0.75, mutation_scale=6), zorder=3)
    young = c == C_Y
    ax.plot(x, y, "*" if young else "o", ms=8.5 if young else 3.6, color=c, mec="white", mew=0.4, zorder=5)


def sketch(ax, key, level, first=False):
    """Draw the cartoon of the geometry for parameter `key` at level high or low on ax."""
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_axis_off(); ax.grid(False); hi = level == "high"; y0 = 0.42
    if key == "nu":                                                   # s_old: two old stars at the theta0/m0 cell's height (in the layer); same dust area in both
        if hi:                                                        # two patches (0.124) and a light strip at the young star's column (0.026) = slab area (0.150)
            for x in (0.55, 0.87):                                    # patch A holds old star 1 (0.55); old star 2 (0.71) is in the gap between A and B
                ax.add_patch(Ellipse((x, y0), 0.226, 0.35, color=DUST, alpha=0.75, lw=0, zorder=2))
            ax.add_patch(Rectangle((0.22, y0 - 0.08), 0.16, 0.16, color=DUST, alpha=0.4, lw=0, zorder=1.5))   # young column: same grey as the low slab
        else:
            ax.add_patch(Rectangle((0.03, y0 - 0.08), 0.94, 0.16, color=DUST, alpha=0.4, lw=0, zorder=1))   # uniform slab
        star(ax, 0.30, y0, C_Y); star(ax, 0.55, y0, C_O); star(ax, 0.71, y0, C_O)   # same stars in both sketches
    elif key == "m0":
        layer(ax, 0.75 if hi else 0.2, 0.12 if hi else 0.06); star(ax, 0.3, y0, C_Y); star(ax, 0.68, y0, C_O)
    elif key == "rel":                                                # same total dust: many small clumps (low) against a few big ones (high)
        layer(ax, 0.08); n = 3 if hi else 14; s = 0.07 * np.sqrt(14 / n)
        xs = [0.3] + list(RNG.uniform(0.08, 0.92, n - 1)); ys = [y0] + list(y0 + RNG.normal(0, 0.03, n - 1))
        for i, (x, y) in enumerate(zip(xs, ys)):
            w, hgt = (0.17, 0.15) if i == 0 else (s, 0.6 * s)
            ax.add_patch(Ellipse((x, y), w, hgt, color=DUST, alpha=0.75, lw=0, zorder=2))   # around the star; young stars sit in denser gas)
        star(ax, 0.3, y0, C_Y); star(ax, 0.68, y0, C_O)
    elif key == "alpha":
        if hi:
            for y in np.linspace(y0 - 0.08, y0 + 0.08, 7):
                ax.plot([0.04, 0.96], [y, y], color=DUST, lw=0.5, alpha=0.5, zorder=2)
            star(ax, 0.3, y0, C_Y); star(ax, 0.68, y0, C_O)
        else:
            for x in (0.18, 0.82):
                ax.add_patch(Ellipse((x, y0), 0.22, 0.22, color=DUST, alpha=0.85, lw=0, zorder=2))
            star(ax, 0.18, y0, C_Y); star(ax, 0.5, y0, C_O)            # young behind a cloud, old in a gap
    elif key == "beta":
        layer(ax, 0.07 if hi else 0.2)                                # at high beta (lighter box), young stars more (bigger clump); unlike A_bc
        ax.add_patch(Ellipse((0.3, y0), 0.3 if hi else 0.17, 0.26 if hi else 0.15, color=DUST, alpha=0.8, lw=0, zorder=2))
        star(ax, 0.3, y0, C_Y); star(ax, 0.68, y0, C_O)
    elif key == "R":
        layer(ax, 0.4)
        star(ax, 0.15, y0, C_Y)
        if hi:
            star(ax, 0.45, 0.7, C_O); star(ax, 0.78, 0.17, C_O)        # above the layer (clear) and below it (whole layer)
        else:
            star(ax, 0.45, y0, C_O); star(ax, 0.78, y0 + 0.02, C_O)
    elif key == "A_bc":
        layer(ax, 0.2)
        if hi:
            ax.add_patch(Circle((0.3, y0), 0.12, color=DUST, alpha=0.85, lw=0, zorder=4))
        star(ax, 0.3, y0, C_Y); star(ax, 0.68, y0, C_O)
    elif key == "m_bc":                                               # the birth-cloud column itself (absolute): small thin cloud around the young star against a large dense one
        layer(ax, 0.2)
        ax.add_patch(Circle((0.3, y0), 0.13 if hi else 0.06, color=DUST, alpha=0.9 if hi else 0.5, lw=0, zorder=4))
        star(ax, 0.3, y0, C_Y); star(ax, 0.68, y0, C_O)
    elif key == "birth":
        layer(ax, 0.2)
        cl = [(0.3, y0, 0.084), (0.47, y0, 0.084)] if hi else [(x, y0 + (0.03 if i % 2 else -0.03), 0.032) for i, x in enumerate(np.linspace(0.18, 0.42, 5))]
        for x, y, r in cl:
            ax.add_patch(Ellipse((x, y), 2 * r, 1.8 * r, color=DUST, alpha=0.8, lw=0, zorder=4))
        star(ax, 0.3, y0, C_Y); star(ax, 0.68, y0, C_O)
    elif key in ("theta_bc", "r_bc"):                                           # same birth-cloud dust (equal total area) in many small clumps (low theta_bc) or two big ones (high)
        layer(ax, 0.2)
        cl = [(x, y0 + (0.04 if i % 2 else -0.04), 0.045) for i, x in enumerate(np.linspace(0.12, 0.48, 7))] if not hi else [(0.3, y0, 0.084), (0.47, y0, 0.084)]
        if not hi: cl[3] = (0.3, y0, 0.045)
        for x, y, r in cl:
            ax.add_patch(Ellipse((x, y), 2 * r, 1.8 * r, color=DUST, alpha=0.75, lw=0, zorder=4))
        star(ax, 0.3, y0, C_Y); star(ax, 0.68, y0, C_O)
    ax.text(0.03, 0.02, level, ha="left", va="bottom", fontsize=10, color=PALETTE["ref"])



XR = (1e-4, 30)


def ptau(ax, panel, first):
    """Draw the tau_V distributions of one parameter panel (curves for young and old stars, weight at tau_V = 0) on ax."""
    tau = np.array(d["tau"])
    for c in panel["curves"]:
        if c["level"] == "base":
            continue
        col = LEVEL_COL[c["level"]]
        young = c["age"] == "young"                                   # one marker per curve, at its peak: star = 10 Myr, dot = 5 Gyr
        lw, ms, ls, z = AGE_LW[c["age"]], AGE_MS[c["age"]], "--" if c.get("fam") == "th" else LS[c["level"]], 3   # row5: theta_bc family dashed
        twin = [o for o in panel["curves"] if o["age"] == c["age"] and o.get("fam") == c.get("fam") and o["level"] not in (c["level"], "base")]
        if twin and np.allclose(c["tauP"], twin[0]["tauP"], rtol=0.02, atol=2e-3):   # low and high coincide: one line at the age's own width, grey dashes on black
            if c["level"] == "high": ms += 2.5
            else: ls, z = (0, (3, 3) if young else (1.2, 1.2)), 3.5
        ax.plot(tau, c["tauP"], color=col, lw=lw, ls=ls, zorder=z)
        ip = int(np.argmax(c["tauP"]))
        ax.plot(tau[ip], c["tauP"][ip], marker="*" if young else "o", ms=ms, color=col, mec="white", mew=0.5, zorder=5 if c["level"] == "high" else 5.5)
        if c["no_cloud"] > 0:
            x0 = 1.3e-4 if c["age"] == "young" else 1.9e-4
            ax.bar(x0, c["no_cloud"], width=x0 * 0.28, color=col, alpha=0.5 if c["level"] == "low" else 1.0, lw=0, zorder=4)
            if panel["key"] == "alpha" and c["age"] == "young":
                ax.text(x0 * 1.5, c["no_cloud"], r"$\tau_V=0$", fontsize=10, ha="left", va="bottom", color=PALETTE["ink"], zorder=6)
    peak = max(max(max(c["tauP"]), c["no_cloud"]) for c in panel["curves"] if c["level"] != "base")
    ax.set_xscale("log"); ax.set_xlim(*XR); ax.set_ylim(0, 1.1 * peak)
    xt = [1e-3, 0.1, 10] if XR[0] == 1e-4 else [t for t in (0.01, 0.1, 1, 10) if t >= XR[0]]
    ax.set_xticks(xt); ax.set_xticklabels([f"{t:g}" for t in xt]); ax.minorticks_off()
    ax.set_yticks([])
    ax.tick_params(labelsize=10, length=2, pad=1.5); ax.set_xlabel(r"$\tau_V$", fontsize=10, labelpad=0)


_N = len([p for p in d["panels"] if p["key"] not in HIDDEN]); ROW = "row6"  # one row of six cells
_TWO = _N > 5 and not ROW     # six cells (m_bc and theta_bc replace A_bc): two rows of three, 7.1 x 4.9 in (landscape)
_H = 4.9 if _TWO else 2.65
fig = plt.figure(figsize=(7.1, _H))
ORDER_SIX = ["m0", "beta", "rel", "nu", "m_bc", "r_bc"]
if any(p["key"] == "r_bc" for p in d["panels"]): ORDER = ORDER_SIX
SHOWN = [p for p in sorted(d["panels"], key=lambda p: ORDER.index(p["key"]) if p["key"] in ORDER else len(ORDER)) if p["key"] not in HIDDEN]
if ROW == "row5":
    _by = {p["key"]: p for p in SHOWN}; _i = [p["key"] for p in SHOWN].index("m_bc")
    _birth = dict(key="birth", curves=[dict(c, fam="m") for c in _by["m_bc"]["curves"]] + [dict(c, fam="th") for c in _by["r_bc"]["curves"]])
    SHOWN = [p for p in SHOWN if p["key"] not in ("m_bc", "r_bc")]; SHOWN.insert(_i, _birth)
if ROW:    # one common range for every cell: upper end = 1.2 x the largest 99th percentile of the plotted density tau P(tau) d ln tau over all curves;
    _lt = np.log(np.array(d["tau"])); _q = []        # lower end stays 1e-4 (it holds 97.5 percent of the widest curve, the s_old high 5 Gyr tail; the density below is invisible)
    for _p in SHOWN:
        for _c in _p["curves"]:
            if _c["level"] == "base": continue
            _w = np.asarray(_c["tauP"]); _cd = np.cumsum(0.5 * (_w[1:] + _w[:-1]) * np.diff(_lt)); _cd = _cd / _cd[-1]
            _q.append(np.exp(np.interp(0.99, _cd, _lt[1:])))
    XLO = 0.05; XR = (XLO, float(1.2 * max(_q)))
    print("tau_V range of the single-row variants:", XR, "(default 1e-4 to 30)")
outer = fig.add_gridspec(2 if _TWO else 1, 3 if _TWO else len(SHOWN), left=0.03, right=0.998, top=0.93 if _TWO else 0.88, bottom=0.115 if _TWO else 0.205,
                         wspace=0.1, **(dict(hspace=0.36) if _TWO else {}))
for n, panel in enumerate(SHOWN):
    cell = outer[n // 3, n % 3] if _TWO else outer[0, n]
    cell = cell.subgridspec(2, 2, height_ratios=[0.66, 1.0], hspace=0.05, wspace=0.04)
    a0 = fig.add_subplot(cell[0, 0]); sketch(a0, panel["key"], "low")
    a1 = fig.add_subplot(cell[0, 1]); sketch(a1, panel["key"], "high", first=n == 0)
    p0, p1 = a0.get_position(), a1.get_position()
    fig.text(0.5 * (p0.x0 + p1.x1), p0.y1 + 0.012 * 2.65 / _H, (SHORT if ROW else TITLES)[panel["key"]], ha="center", va="bottom", fontsize=10, linespacing=1.0)
    ax = fig.add_subplot(cell[1, :]); ptau(ax, panel, n == 0); panel_letter(ax, "abcdef"[n])
    if n == 0:
        ax.set_ylabel(r"$\tau_V\,P(\tau_V\,|\,t)$", fontsize=10, labelpad=1)
h = [plt.Line2D([], [], color=INK, lw=AGE_LW["young"], marker="*", ms=AGE_MS["young"], mec="white", mew=0.5, label="10 Myr"), plt.Line2D([], [], color=INK, lw=AGE_LW["old"], marker="o", ms=AGE_MS["old"], mec="white", mew=0.5, label="5 Gyr")]
h += [plt.Line2D([], [], color=LEVEL_COL[l], ls=LS[l], lw=1.6, label=l) for l in ("low", "high")]
if ROW == "row5":
    h += [plt.Line2D([], [], color=INK, ls="-", lw=1.4, label=r"$m_{\rm bc}$"), plt.Line2D([], [], color=INK, ls="--", lw=1.4, label=r"$\theta_{\rm bc}/m_{\rm bc}$")]
fig.legend(handles=h, loc="lower center", ncol=6 if ROW == "row5" else 4, bbox_to_anchor=(0.5, 0.0), fontsize=10, frameon=False, handlelength=1.6, handletextpad=0.4, columnspacing=1.6)
save_fig(fig, "05_param_intuition")

