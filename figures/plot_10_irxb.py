"""Figure 12 (fig:irxb): The IRX--beta_UV relation of the fitted model against data not used in the fit. (a) At z~0, the starbursts of
Takeuchi et al. (2012) (circles) and the model (band). (b) At z~1, the galaxies of Bourne et al. (2017) (circles; model: filled band)
and the stacks of Heinis et al. (2013) (squares; model: hatched band). The bands span two distributions of log m0: a normal distribution
with width 0.3 dex centred on the fitted median, and a uniform distribution over [-1.5, 0.8]. Reads laplace_dust/data/figdata/10_irxb.json.
"""
import matplotlib.pyplot as plt
import numpy as np

from common import FONT, PALETTE, grid, load_data, panel_letter, save_fig_exact, style

style()
plt.rcParams.update({"axes.labelsize": FONT["label"], "xtick.labelsize": FONT["tick"], "ytick.labelsize": FONT["tick"],
                     "legend.fontsize": FONT["legend"], "font.size": FONT["tick"], "lines.linewidth": 1.0})

D = load_data("10_irxb")
N_MIN = int(D["n_min_pale"])  # model bins with fewer galaxies are drawn pale
PALE_ALPHA = 0.4
INK, MODEL = PALETTE["ink"], PALETTE["model"]
YLIM = (0.3, 10**3.5)
STY = dict(bourne_data=dict(marker="o", ms=4.2, color=PALETTE["data"], mfc=PALETTE["data"], ls="none"),
           heinis_data=dict(marker="s", ms=3.8, color=PALETTE["data2"], mfc=PALETTE["data2"], mec=PALETTE["data2"], mew=0.9, ls="none"),
           takeuchi_data=dict(marker="o", ms=3.6, color=PALETTE["data"], mfc=PALETTE["data"], ls="none"),
           bourne_model=dict(marker="o", ms=4.6, color=MODEL, mfc="white", mew=1.0, ls="--"),
           heinis_model=dict(marker="s", ms=4.0, color=MODEL, mfc="white", mew=1.0, ls=":"),
           takeuchi_model=dict(marker="o", ms=4.6, color=MODEL, mfc="white", mew=1.0, ls="--"))
LEG = dict(loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, handlelength=2.2,
           labelspacing=0.25, borderpad=0.3, handletextpad=0.4, borderaxespad=0.3)


def band(ax, x, y1, y2, n1, n2, sty, hatch=None):
    """Model band between the two column assumptions; bins where both have at least N_MIN galaxies are drawn darker, the rest pale."""
    x, y1, y2 = (np.asarray(v, float) for v in (x, y1, y2))
    n = np.minimum(np.asarray(n1), np.asarray(n2))
    o = np.argsort(x)
    x, y1, y2, n = x[o], y1[o], y2[o], n[o]
    lo, hi = np.minimum(y1, y2), np.maximum(y1, y2)
    if hatch:  # hatched and unfilled, so the band also differs from a solid one in greyscale
        ax.fill_between(x, lo, hi, facecolor="none", edgecolor=sty["color"], hatch=hatch, alpha=0.45, lw=0, zorder=2)
        ax.fill_between(x, lo, hi, where=n >= N_MIN, facecolor="none", edgecolor=sty["color"], hatch=hatch, alpha=0.9, lw=0, zorder=2)
    else:
        ax.fill_between(x, lo, hi, color=PALETTE["model_pale"], alpha=0.5, lw=0, zorder=2)
        ax.fill_between(x, lo, hi, where=n >= N_MIN, interpolate=False, color=PALETTE["model_pale"], alpha=1.0, lw=0, zorder=2)
    for y in (y1, y2):
        ax.plot(x, y, color=sty["color"], ls=sty["ls"], lw=0.8, zorder=3)
    if hatch:
        return ax.fill_between([], [], [], facecolor="none", edgecolor=sty["color"], hatch=hatch, lw=0.8, ls=sty["ls"])
    return ax.fill_between([], [], [], color=PALETTE["model_pale"], alpha=1.0, lw=0.8, ls=sty["ls"], edgecolor=sty["color"])


def panel_z1(ax):
    """The z~1 panel: Bourne+17 and Heinis+13 data with the model bands."""
    B, H, bb, hb = D["bourne"], D["heinis"], D["bourne_band"], D["heinis_band"]
    hd = ax.errorbar(B["beta"], B["IRX"], yerr=[np.subtract(B["IRX"], B["IRX_lo"]), np.subtract(B["IRX_hi"], B["IRX"])], elinewidth=0.8,
                     capsize=1.5, zorder=5, label=r"Bourne+17, $0.5<z<1.5$", **STY["bourne_data"])
    logIRX = np.asarray(H["logIRX"], float)
    err = np.asarray(H["logIRX_err"], float)
    hh = ax.errorbar(H["beta"], 10**logIRX, yerr=[10**logIRX * (1 - 10**-err), 10**logIRX * (10**err - 1)], elinewidth=0.7, capsize=1.2,
                     zorder=5, label=r"Heinis+13, $z\sim1.4$", **STY["heinis_data"])
    mb = band(ax, bb["beta"], bb["IRX_normal"], bb["IRX_uniform"], bb["n_normal"], bb["n_uniform"], STY["bourne_model"])
    mh = band(ax, hb["beta"], 10**np.asarray(hb["logIRX_normal"], float), 10**np.asarray(hb["logIRX_uniform"], float),
              hb["n_normal"], hb["n_uniform"], STY["heinis_model"], hatch="////")
    l1 = ax.legend([hd, hh], ["Bourne+17", "Heinis+13"], **{**LEG, "handlelength": 1.6, "bbox_to_anchor": (0.15, 0.83)})
    ax.add_artist(l1)
    ax.legend([mb, mh], ["model, as Bourne+17", "model, as Heinis+13"],
              **{**LEG, "loc": "lower right", "bbox_to_anchor": (1.0, 0.03), "handlelength": 1.8})
    ax.set_xlim(-2.0, 1.8)
    panel_letter(ax, "b")
    ax.text(0.2, 0.97, r"$z\sim1$", transform=ax.transAxes, ha="left", va="top", fontsize=FONT["title"], color=INK, zorder=10)


def panel_z0(ax):
    """The z~0 panel: Takeuchi+12 starbursts with the top-sSFR model band."""
    T, tb = D["takeuchi"], D["takeuchi_band"]
    hd, = ax.plot(T["beta_GLX"], 10**np.asarray(T["logIRX"], float), zorder=5, label=r"Takeuchi+12, $z\sim0$", **STY["takeuchi_data"])
    mb = band(ax, tb["beta"], 10**np.asarray(tb["logIRX_normal"], float), 10**np.asarray(tb["logIRX_uniform"], float),
              tb["n_normal"], tb["n_uniform"], STY["takeuchi_model"])
    ax.legend([hd, mb], [r"Takeuchi+12, $z\sim0$", "model, top-sSFR (median)"], **{**LEG, "loc": "upper right", "bbox_to_anchor": (1.0, 1.0)})
    ax.set_xlim(-2.4, 0.2)
    panel_letter(ax, "a")
    ax.text(0.2, 0.97, r"$z\sim0$", transform=ax.transAxes, ha="left", va="top", fontsize=FONT["title"], color=INK, zorder=10)


def main():
    """Draw the two stacked panels (3.35 in wide) and save figures/output/10_irxb.pdf."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.35, 3.95))
    panel_z0(a1)
    panel_z1(a2)
    for a, xl in ((a1, r"$\beta_\mathrm{GLX}$ (GALEX FUV$-$NUV)"), (a2, r"$\beta_\mathrm{UV}$")):
        a.set_yscale("log")
        a.set_ylim(*YLIM)
        a.set_xlabel(xl)
        grid(a)
    for a in (a1, a2):
        a.set_ylabel(r"IRX $= L_\mathrm{IR}/L_\mathrm{FUV}$")
    a2.text(0.97, 0.96, f"pale: $<{N_MIN}$ model galaxies", transform=a2.transAxes, ha="right", va="top", fontsize=FONT["annot"], color=PALETTE["ref"])
    fig.tight_layout(pad=0.3, h_pad=0.5)
    save_fig_exact(fig, "10_irxb")


if __name__ == "__main__":
    main()
