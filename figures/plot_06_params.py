"""Figure 02: from the extinction curve and the geometry to the galaxy attenuation curve: the column distribution, its Laplace transform, single ages and the galaxy."""

import os, sys, json, numpy as np, matplotlib, matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
from common import paper_fonts, COL, PALETTE, load_data, style, grid
style(legend=10, lw=1.6)
paper_fonts()
RPAR = "nuold"                                    # default nuold: _nuold data and the s_old cells; FIG_RPAR=R: the earlier R cell
TAG = ""          # FIG_TAG: previews (e.g. _tngbase)
OUT = "06_params"
d = load_data("06_params")
_B, _O = plt.get_cmap("Blues"), plt.get_cmap("Oranges")
_RAMPS = {"divergent": [_B(0.5), _B(0.65), _O(0.8), _O(1.0)],
          "oranges": [_O(0.35), _O(0.55), _O(0.78), _O(0.97)],              # one hue, light = low, dark = high
          "puor": [plt.get_cmap("PuOr_r")(v) for v in (0.0, 0.22, 0.78, 1.0)],   # purple below, orange above (colour-blind safe diverging)
          "cividis": [plt.get_cmap("cividis")(v) for v in (0.0, 0.3, 0.7, 0.95)]}  # dark blue to yellow, lightness rises with the value
_R = _RAMPS["divergent"]
RANK = {-2: (_R[0], "o"), -1: (_R[1], "s"), 0: ("#000000", "^"), 1: (_R[2], "D"), 2: (_R[3], "v")}   # base black, one marker per rank   # base black, one marker per rank
SHOW_ALPHA = False   # default off: the gamma model has no clump index alpha
XTICKS = [0.13, 0.2, 0.3, 0.5, 1.0]

TITLES = {"m0": "$m_0$ column at 1 Gyr", "rel": r"$\theta_0/m_0$ relative width", "alpha": r"$\alpha$ clump index",
          "beta": r"$\beta_{\rm age}$ slope of the column with age", "R": r"$R$ clump-depth ratio", "nu": r"$s_{\rm old}$ old-star width",
          "A_bc": r"$A_{\rm bc}$ birth-cloud column", "m_bc": r"$m_{\rm bc}$ birth-cloud column", "theta_bc": r"$\theta_{\rm bc}$ birth-cloud depth", "r_bc": r"$\theta_{\rm bc}/m_{\rm bc}$ birth-cloud relative width", "fC": r"$f_{\rm C}$ small carbonaceous grains", "eta": r"$\eta$ scattering index",
          "sfh": "SFH: constant over the last"}


_H = 5.0
_FINAL = True                           # nine panels (m_bc and theta_bc replace A_bc), the rank key goes under the figure: 7.1 x 5.6 in, still landscape
if _FINAL: _H = 4.7
fig, axs = plt.subplots(3, 3, figsize=(7.1, _H), sharex=True, sharey=True)
fig.subplots_adjust(hspace=0.36 if _H == 4.6 else (0.30 if _FINAL else 0.45), wspace=0.10, left=0.075, right=0.99, top=0.95 if not _FINAL else 0.965, bottom=0.155 if _H == 4.6 else (0.155 if _FINAL else 0.11))   # 3.4 in: room between a row's tick labels and the next row's titles
def s_of(nu, alpha):
    """True relative scatter of the old-star columns, s = sqrt((1 - alpha) nu_old)."""
    return float(np.sqrt((1.0 - alpha) * nu))


def old_star_cells(panels):
    """Relabel the nu_old panel as s_old. The curves are unchanged (computed at nu_old); only the labels change. Cells: 0.02, its
    geometric midpoint with the joint base, the joint base, the joint 95% upper limit (alpha: joint base) and the TNG50 median (alpha 0,
    gamma fits). The stored labels are checked against the values before they are replaced."""
    if RPAR != "nuold":
        return panels
    # robust limit alpha; TNG50 nu = s^2/(1 - alpha) with s = 1.476, label 1.48). Read from figdata, not re-derived here.
    nu_cells = [float(c["nu_old"]) for c in d["s_cells"]["cells"]]
    out = []
    for p in panels:
        if p["key"] != "nu":
            out.append(p); continue
        assert [f"{v:.2g}" if abs(v) < 1 else f"{v:.3g}" for v in nu_cells] == list(p["labels"]), p["labels"]
        alphas = p["alpha_cells"]                                    # per cell: the limit cell at its own alpha (-0.241), the rest at the joint base
        labels = [(f"{s_of(v, a):.3g} (UL)" if False else f"{s_of(v, a):.3g}") for i, (v, a) in enumerate(zip(nu_cells, alphas))]
        print("s_old cells: nu", [round(v, 4) for v in nu_cells], "alpha", [round(a, 4) for a in alphas], "s", labels)
        out.append(dict(p, labels=labels))
    return out


PANELS = [p for p in old_star_cells(d["panels"]) if SHOW_ALPHA or p["key"] != "alpha"]
for ax, panel in zip(axs.flat, PANELS):
    ax.set_xscale("log"); grid(ax)
    nb = panel["i_base"]
    style_of = [RANK[i - nb] for i in range(len(panel["labels"]))]
    first = panel is d["panels"][0]
    ax.plot(d["lam_um"], d["extinction_curve"], color=PALETTE["grey"], lw=0.9, ls=(0, (2, 1.5)), zorder=2,
            label=None)
    for i, (curve, label) in enumerate(zip(panel["curves"], panel["labels"])):
        base = i == nb
        c, mk = style_of[i]
        ax.plot(d["lam_um"], curve, color=c, lw=2.1 if base else 1.5, zorder=4 if base else 3, label=label,
                marker=mk, markevery=(0.025 * i, 0.16), ms=3.6, mew=0.6, mfc="white", mec=c)
    ax.set_title(TITLES[panel["key"]], fontsize=10, loc="center", color=COL["ink"], pad=2, linespacing=1.0)
    sfh = panel["key"] == "sfh"
    prev = None
    for i in reversed(range(len(panel["labels"]))):
        if sfh and i == nb: continue
        c = style_of[i][0]; txt = panel["labels"][i].replace("constant, ", "")
        if not sfh: txt = f"{float(txt):.2f}" if i == nb and panel["key"] == "eta" else f"{float(txt):.2g}"   # two significant digits (eta base 0.50, as the text)
        if i > nb:                                                  # light ranks: darker shade of the same hue for text (white page, greyscale);
            c = tuple(0.62 * np.asarray(matplotlib.colors.to_rgb(c)))   # the left-to-right order (lowest to highest) carries the rank
        kw = dict(fontsize=10, color=c, ha="right", va="top", fontweight="bold" if i == nb else "normal", zorder=6)
        if prev is None:
            prev = ax.annotate(txt, xy=(0.955, 0.955), xycoords="axes fraction", **kw)
        else:
            prev = ax.annotate(txt, xy=(0, 1), xycoords=prev, xytext=(-3.5, 0), textcoords="offset points", **kw)
    if sfh:                                                            # the fiducial (black) below the row
        ax.annotate("stochastic", xy=(0.955, 0.81), xycoords="axes fraction", fontsize=10, color="#000000", ha="right", va="top", fontweight="bold", zorder=6)
    ax.set_ylim(0, 9.2); ax.set_yticks([0, 2, 4, 6, 8])
    ax.xaxis.set_major_locator(FixedLocator(XTICKS)); ax.xaxis.set_major_formatter(FixedFormatter(["0.13", "0.2", "0.3", "0.5", "1"]))
    ax.xaxis.set_minor_locator(NullLocator()); ax.tick_params(axis="x", labelbottom=True)
for ax in axs[:-1].ravel(): ax.tick_params(axis="x", labelbottom=False)
for ax in axs[-1]: ax.set_xlabel(r"wavelength [$\mu$m]")
H = [plt.Line2D([], [], color=RANK[r][0], marker=RANK[r][1], ms=4.0, mew=0.6, mfc="white", mec=RANK[r][0], lw=2.1 if r == 0 else 1.5)
     for r in (-2, -1, 0, 1, 2)] + [plt.Line2D([], [], color=PALETTE["grey"], lw=0.9, ls=(0, (2, 1.5)))]
LABELS = ["lowest", "low", "fiducial", "high", "highest", r"effective extinction, $\eta=%.2f$" % d["base"]["eta"]]   # base eta (1 before the eta-free pool)
if len(PANELS) < axs.size:                                         # 8 panels: the shared legend takes the empty last cell, inside its axes
    lax = axs.flat[len(PANELS)]; lax.set_axis_off()
    lax.legend(H, LABELS, loc="lower center", ncol=2, fontsize=10, frameon=False, handlelength=1.4, columnspacing=0.6, labelspacing=0.3, borderaxespad=0.0)
else:                                                              # 9 panels (alpha on): one shared legend under the figure
    fig.legend(H, LABELS, loc="lower center", ncol=6, fontsize=10, frameon=False,
               handlelength=2.0, columnspacing=1.0, bbox_to_anchor=(0.54, 0.0))     # rank within each panel (values in the caption)
for ax in axs[:, 0]: ax.set_ylabel(r"$A_\lambda/A_V$")
from common import save_fig_exact
save_fig_exact(fig, OUT)                                   # same save as before (no crop, then close); also the notebook's PNG preview

