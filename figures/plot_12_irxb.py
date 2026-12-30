"""Figure 12: the infrared excess IRX = L_IR / L_FUV against beta, the fitted model against data it did not use: (a) the z~0
starbursts of Takeuchi et al. (2012) and the model of the top-sSFR subset; (b) the z~1 stacks of Bourne et al. (2017) and the
stacks of Heinis et al. (2013), and the model. Each model is a band between the two column assumptions (normal and uniform),
darker where at least N_MIN model galaxies fall in the bin. Panel (a) shows the band at f_C = 0.5 and at f_C = 0."""
import matplotlib.pyplot as plt
import numpy as np

from common import FONT, PALETTE, grid, load_data, panel_letter, save_fig_exact, style

N_MIN = 20  # bins with fewer model galaxies are drawn pale
PALE_ALPHA = 0.4
YLIM = (0.3, 10 ** 3.5)
INK, MODEL = PALETTE["ink"], PALETTE["model"]
STY = dict(bourne_data=dict(marker="o", ms=4.2, color=PALETTE["data"], mfc=PALETTE["data"], ls="none"),
           heinis_data=dict(marker="s", ms=3.8, color=PALETTE["data2"], mfc=PALETTE["data2"], mec=PALETTE["data2"], mew=0.9, ls="none"),
           takeuchi_data=dict(marker="o", ms=3.6, color=PALETTE["data"], mfc=PALETTE["data"], ls="none"),
           bourne_model=dict(marker="o", ms=4.6, color=MODEL, mfc="white", mew=1.0, ls="--"),
           heinis_model=dict(marker="s", ms=4.0, color=MODEL, mfc="white", mew=1.0, ls=":"),
           takeuchi_model=dict(marker="o", ms=4.6, color=MODEL, mfc="white", mew=1.0, ls="--"))
LEG = dict(loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, handlelength=2.2,
           labelspacing=0.25, borderpad=0.3, handletextpad=0.4, borderaxespad=0.3)

style()
plt.rcParams.update({"axes.labelsize": FONT["label"], "xtick.labelsize": FONT["tick"], "ytick.labelsize": FONT["tick"],
                     "legend.fontsize": FONT["legend"], "font.size": FONT["tick"], "lines.linewidth": 1.0})
d = load_data("12_irxb")


def band(ax, x, y1, y2, n1, n2, sty, label, hatch=None):
    """The model band between the two column assumptions; darker where both have at least N_MIN galaxies, pale otherwise."""
    x, y1, y2 = (np.asarray(v, float) for v in (x, y1, y2))
    n = np.minimum(np.asarray(n1), np.asarray(n2))
    o = np.argsort(x)
    x, y1, y2, n = x[o], y1[o], y2[o], n[o]
    lo, hi = np.minimum(y1, y2), np.maximum(y1, y2)
    if hatch:  # hatched and unfilled: it separates this band from a solid one in grayscale
        ax.fill_between(x, lo, hi, facecolor="none", edgecolor=sty["color"], hatch=hatch, alpha=0.6, lw=0, zorder=2)
        ax.fill_between(x, lo, hi, where=n >= N_MIN, facecolor="none", edgecolor=sty["color"], hatch=hatch, alpha=1.0, lw=0, zorder=2)
    else:
        ax.fill_between(x, lo, hi, color=PALETTE["model_pale"], alpha=0.5, lw=0, zorder=2)
        ax.fill_between(x, lo, hi, where=n >= N_MIN, interpolate=False, color=PALETTE["model_pale"], alpha=1.0, lw=0, zorder=2)
    for y in (y1, y2):
        ax.plot(x, y, color=sty["color"], ls=sty["ls"], lw=0.8, zorder=3)
    if hatch:
        return ax.fill_between([], [], [], facecolor="none", edgecolor=sty["color"], hatch=hatch, lw=0.8, ls=sty["ls"], label=label)
    return ax.fill_between([], [], [], color=PALETTE["model_pale"], alpha=1.0, lw=0.8, ls=sty["ls"], edgecolor=sty["color"], label=label)


def panel_z1(ax):
    """Bourne+17 and Heinis+13 with the model band, z~1."""
    B, H, bm, hm = d["bourne"], d["heinis"], d["bourne_model"], d["heinis_model"]
    hd = ax.errorbar(B["beta"], B["IRX"], yerr=[B["IRX"] - B["IRX_lo"], B["IRX_hi"] - B["IRX"]], elinewidth=0.8, capsize=1.5,
                     zorder=5, label=r"Bourne+17, $0.5<z<1.5$", **STY["bourne_data"])
    e = np.asarray(H["logIRX_err"], float)
    lg = np.asarray(H["logIRX"], float)
    hh = ax.errorbar(H["beta"], 10 ** lg, yerr=[10 ** lg * (1 - 10 ** -e), 10 ** lg * (10 ** e - 1)],
                     elinewidth=0.7, capsize=1.2, zorder=5, label=r"Heinis+13, $z\sim1.4$", **STY["heinis_data"])
    mb = band(ax, bm["beta"], bm["IRX_normal"], bm["IRX_uniform"], bm["n_normal"], bm["n_uniform"], STY["bourne_model"], "model, as Bourne+17")
    mh = band(ax, hm["beta"], 10 ** np.asarray(hm["logIRX_normal"]), 10 ** np.asarray(hm["logIRX_uniform"]), hm["n_normal"], hm["n_uniform"],
              STY["heinis_model"], "model, as Heinis+13", hatch="//////")
    ax.legend([hd, hh, mb, mh], ["Bourne+17", "Heinis+13", "model, as Bourne+17", "model, as Heinis+13"],
              **{**LEG, "loc": "upper center", "bbox_to_anchor": (0.5, -0.36), "handlelength": 1.6, "labelspacing": 0.1, "ncol": 2,
                 "columnspacing": 1.0})
    ax.set_xlim(-2.0, 1.8)
    panel_letter(ax, "b")
    ax.text(0.17, 0.97, r"$z\sim1$", transform=ax.transAxes, ha="left", va="top", fontsize=FONT["title"], color=INK, zorder=10)


def panel_z0(ax):
    """Takeuchi+12 starbursts with the model of the top-sSFR subset at f_C = 0.5 and f_C = 0, z~0."""
    T, tb, t0 = d["takeuchi"], d["takeuchi_model"], d["takeuchi_model_fc0"]
    hd, = ax.plot(T["beta_GLX"], 10 ** np.asarray(T["logIRX"]), zorder=5, label="Takeuchi+12", **STY["takeuchi_data"])
    mb = band(ax, tb["beta"], 10 ** np.asarray(tb["logIRX_normal"]), 10 ** np.asarray(tb["logIRX_uniform"]), tb["n_normal"], tb["n_uniform"],
              STY["takeuchi_model"], "model, top-sSFR subset")
    m0 = band(ax, t0["beta"], 10 ** np.asarray(t0["logIRX_normal"]), 10 ** np.asarray(t0["logIRX_uniform"]), t0["n_normal"], t0["n_uniform"],
              STY["heinis_model"], "", hatch="//////")
    ax.legend([hd, mb, plt.Line2D([], [], ls="none"), m0], ["Takeuchi+12", r"$f_{\rm C}=0.5$", "", r"$f_{\rm C}=0$"],
              **{**LEG, "loc": "upper right", "bbox_to_anchor": (1.0, 1.0), "ncol": 2, "columnspacing": 1.0, "handlelength": 1.8})
    ax.set_xlim(-2.4, 0.2)
    panel_letter(ax, "a")
    ax.text(0.2, 0.97, r"$z\sim0$", transform=ax.transAxes, ha="left", va="top", fontsize=FONT["title"], color=INK, zorder=10)


fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.35, 3.95))  # one column, two landscape panels stacked
panel_z0(a1)
panel_z1(a2)
for a, xl in ((a1, r"$\beta_\mathrm{GLX}$ (GALEX FUV$-$NUV)"), (a2, r"$\beta_\mathrm{UV}$")):
    a.set_yscale("log")
    a.set_ylim(*YLIM)
    a.set_xlabel(xl)
    grid(a)
for a in (a1, a2):
    a.set_ylabel(r"IRX $= L_\mathrm{IR}/L_\mathrm{FUV}$")
fig.tight_layout(pad=0.3, h_pad=0.5)
save_fig_exact(fig, "12_irxb")
