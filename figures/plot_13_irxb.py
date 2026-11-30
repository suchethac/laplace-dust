"""Figure 13 (fig:irxb): IRX against beta, the fitted model population against data it never saw.

(a) z~0: Takeuchi et al. (2012) starbursts (beta_GLX and L_TIR / L_FUV per galaxy), with the model's high-sSFR subset in
    beta_GLX bins (median of the model, band between the two dust-column assumptions).
(b) z~1: Bourne et al. (2017) and Heinis et al. (2013) data, with the model averaged as each source did, again as a band
    between the two dust-column assumptions (hatched for Heinis et al.).
Pale model points and bands have fewer than 20 model galaxies.  Reads laplace_dust/data/figdata/13_irxb.json.
Saves figures/output/13_irxb.pdf at its printed size (3.35 in wide, two panels stacked).
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # so that common.py is found from any working directory
from common import CAT, PALETTE, grid, load_data, save_fig_exact, style  # noqa: E402

NAME = "13_irxb"  # data file and PDF name
N_MIN = 20  # model bins with fewer galaxies are drawn pale
PALE_ALPHA = 0.4  # transparency of the pale points
PROVISIONAL = "model points provisional (current pool)"  # note printed under both panels
YLIM = (0.3, 1500.0)  # IRX axis limits
INK, MODEL = PALETTE["ink"], PALETTE["model"]  # black ink and the model colour

# style of each series: marker, colour and line style (line styles also separate the sources in greyscale)
BOURNE_DATA = dict(marker="o", ms=4.2, color=PALETTE["data"], mfc=PALETTE["data"], ls="none")
HEINIS_DATA = dict(marker="^", ms=4.0, color=PALETTE["accent"], mfc=PALETTE["accent"], mec=INK, mew=0.5, ls="none")
TAKEUCHI_DATA = dict(marker="D", ms=3.0, color=CAT[1], mfc=CAT[1], ls="none")
BOURNE_MODEL = dict(marker="o", ms=4.6, color=MODEL, mfc="white", mew=1.0, ls="--")
HEINIS_MODEL = dict(marker="s", ms=4.0, color=MODEL, mfc="white", mew=1.0, ls=":")
TAKEUCHI_MODEL = dict(marker="o", ms=4.6, color=MODEL, mfc="white", mew=1.0, ls="--")
LEG = dict(loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, handlelength=2.2,
           labelspacing=0.25, borderpad=0.3, handletextpad=0.4, borderaxespad=0.3)  # legend layout

style()  # the paper's style
plt.rcParams.update({"axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8, "font.size": 8.5,
                     "lines.linewidth": 1.0})  # font sizes and line width of this figure


def band(ax, x, y1, y2, n1, n2, sty, label, hatch=None):
    """Shade the model between its two dust-column assumptions (y1 and y2 per bin); darker where both have >= N_MIN galaxies."""
    x, y1, y2 = (np.asarray(v, float) for v in (x, y1, y2))  # arrays of float values
    n = np.minimum(np.asarray(n1), np.asarray(n2))  # the smaller of the two galaxy counts in each bin
    o = np.argsort(x)  # sort the bins by beta so the band is drawn left to right
    x, y1, y2, n = x[o], y1[o], y2[o], n[o]
    lo, hi = np.minimum(y1, y2), np.maximum(y1, y2)  # lower and upper edge of the band
    if hatch:  # hatched and unfilled: a band that stays apart from a solid one in greyscale
        ax.fill_between(x, lo, hi, facecolor="none", edgecolor=sty["color"], hatch=hatch, alpha=0.45, lw=0, zorder=2)  # all bins, pale
        ax.fill_between(x, lo, hi, where=n >= N_MIN, facecolor="none", edgecolor=sty["color"], hatch=hatch, alpha=0.9, lw=0, zorder=2)  # enough galaxies
    else:  # shaded band
        ax.fill_between(x, lo, hi, color=sty["color"], alpha=0.12, lw=0, zorder=2)  # all bins, pale
        ax.fill_between(x, lo, hi, where=n >= N_MIN, interpolate=False, color=sty["color"], alpha=0.25, lw=0, zorder=2)  # enough galaxies
    for y in (y1, y2):  # the two edges as lines, in the source's line style
        ax.plot(x, y, color=sty["color"], ls=sty["ls"], lw=0.8, zorder=3)
    if hatch:  # legend handle for the hatched band
        return ax.fill_between([], [], [], facecolor="none", edgecolor=sty["color"], hatch=hatch, lw=0.8, ls=sty["ls"], label=label)
    return ax.fill_between([], [], [], color=sty["color"], alpha=0.25, lw=0.8, ls=sty["ls"], edgecolor=sty["color"], label=label)  # legend handle


def panel_z0(ax, D):
    """Panel (a): the z~0 Takeuchi et al. starbursts and the model's high-sSFR band."""
    T = D["takeuchi_data"]  # the starbursts
    hd, = ax.plot(T["beta_GLX"], 10 ** T["logIRX"], zorder=5, label=r"Takeuchi+12 starbursts, $z\sim0$", **TAKEUCHI_DATA)  # the starbursts as points
    B = D["takeuchi_band"]  # the model band
    handles, labels = [hd], [hd.get_label()]  # legend entries so far
    handles.append(band(ax, B["beta"], 10 ** np.asarray(B["logIRX_median_normal"]), 10 ** np.asarray(B["logIRX_median_uniform"]),
                        B["n_normal"], B["n_uniform"], TAKEUCHI_MODEL, "model, top-sSFR subset"))  # the model band
    labels.append("model, top-sSFR subset (median)")  # its legend text
    ax.legend(handles, labels, **LEG)  # the legend in the upper left
    ax.set_xlim(-2.4, 0.2)  # beta_GLX range
    ax.set_title(r"(a) $z\sim0$", loc="left", fontsize=9)  # panel title


def panel_z1(ax, D):
    """Panel (b): the z~1 Bourne et al. and Heinis et al. points and their model bands."""
    B = D["bourne_data"]  # the Bourne et al. points
    hd = ax.errorbar(B["beta"], B["IRX"], yerr=[np.asarray(B["IRX"]) - np.asarray(B["IRX_lo"]), np.asarray(B["IRX_hi"]) - np.asarray(B["IRX"])],
                     elinewidth=0.8, capsize=1.5, zorder=5, label=r"Bourne+17, $0.5<z<1.5$", **BOURNE_DATA)  # points with their bars
    H = D["heinis_data"]  # the Heinis et al. points
    logIRX = np.asarray(H["logIRX"])  # log IRX of each bin
    logIRX_err = np.asarray(H["logIRX_err"])  # its error in dex
    hh = ax.errorbar(H["beta"], 10 ** logIRX, yerr=[10 ** logIRX * (1 - 10 ** -logIRX_err), 10 ** logIRX * (10 ** logIRX_err - 1)],
                     elinewidth=0.7, capsize=1.2, zorder=5, label=r"Heinis+13, $z\sim1.4$", **HEINIS_DATA)  # points with their errors
    BB = D["bourne_band"]  # the Bourne et al. model band
    mb = band(ax, BB["beta"], BB["IRX_normal"], BB["IRX_uniform"], BB["n_normal"], BB["n_uniform"], BOURNE_MODEL, "model, as Bourne+17")
    HB = D["heinis_band"]  # the Heinis et al. model band
    mh = band(ax, HB["beta"], 10 ** np.asarray(HB["logIRX_normal"]), 10 ** np.asarray(HB["logIRX_uniform"]),
              HB["n_normal"], HB["n_uniform"], HEINIS_MODEL, "model, as Heinis+13", hatch="////")  # hatched band
    # data key in the upper left, model key in the empty lower right
    l1 = ax.legend([hd, hh], ["Bourne+17", "Heinis+13"], **{**LEG, "handlelength": 1.6})  # the data legend
    ax.add_artist(l1)  # keep it when the second legend is drawn
    ax.legend([mb, mh], ["model, as Bourne+17", "model, as Heinis+13"],
              **{**LEG, "loc": "lower right", "bbox_to_anchor": (1.0, 0.09), "handlelength": 1.8})  # the model legend
    ax.set_xlim(-2.0, 1.8)  # beta_UV range
    ax.set_title(r"(b) $z\sim1$", loc="left", fontsize=9)  # panel title


D = load_data(NAME)  # the shipped data
fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.35, 3.4))  # one column, two panels stacked
panel_z0(a1, D)  # top panel: z~0
panel_z1(a2, D)  # bottom panel: z~1
for a, xl in ((a1, r"$\beta_\mathrm{GLX}$ (GALEX FUV$-$NUV)"), (a2, r"$\beta_\mathrm{UV}$")):  # each panel has its own beta definition
    a.set_yscale("log")  # IRX on a log axis
    a.set_ylim(*YLIM)  # the same range for both panels
    a.set_xlabel(xl)  # x label of the panel
    grid(a)  # light grid behind the data
a1.text(0.97, 0.03, PROVISIONAL, transform=a1.transAxes, ha="right", va="bottom", fontsize=7, color=PALETTE["ref"], style="italic")  # note
a2.text(0.03, 0.03, PROVISIONAL, transform=a2.transAxes, ha="left", va="bottom", fontsize=7, color=PALETTE["ref"], style="italic")  # note
for a in (a1, a2):  # the same y label for both panels
    a.set_ylabel(r"IRX $= L_\mathrm{IR}/L_\mathrm{FUV}$")
a2.text(0.97, 0.03, f"pale: $<{N_MIN}$ model galaxies", transform=a2.transAxes, ha="right", va="bottom", fontsize=7, color=PALETTE["ref"])  # key for pale points
fig.tight_layout(pad=0.3, h_pad=0.5)  # compact spacing
save_fig_exact(fig, NAME)  # 3.35 in wide, as printed
