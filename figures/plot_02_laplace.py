"""Figure 02 (fig:laplace): from the extinction curve and the optical depth distribution to the galaxy attenuation curve.

Five square panels with straight arrows: (a) the extinction curve along a sightline, (b) the optical depth distribution at each
age, (c) the transmission in opacity space, (d) the transmission at each wavelength, (e) the attenuation curves of the age slices
and of the whole galaxy. The V band, the UV bump and the FUV are followed through all panels. Saved as output/02_laplace.pdf.
Reads laplace_dust/data/figdata/02_laplace.json.
"""
import os  # noqa: F401  (kept out of the drawing; no environment switches here)
import sys

import matplotlib.pyplot as plt  # plotting
from matplotlib.lines import Line2D  # legend handles drawn by hand
from matplotlib.patches import ConnectionPatch  # arrows that join two panels across the figure

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # so that common.py is found from any working directory
from common import LAPLACE_CMAP, LAPLACE_MARKS, LAPLACE_SLICES, load_data, save_fig_exact, style  # noqa: E402

NAME = "02_laplace"  # data file and PDF name
style(size=8.3, legend=6.0)  # the paper's style and base font sizes
plt.rcParams.update({"axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,  # label and tick sizes
                     "xtick.major.size": 2.3, "ytick.major.size": 2.3,  # short tick marks
                     "xtick.minor.visible": False, "ytick.minor.visible": False})  # no minor ticks
d = load_data(NAME)  # the shipped figure data
CMAP = plt.get_cmap(LAPLACE_CMAP)  # colormap of the transmission maps
A_MAX, Y_MAX, K_MAX = 3.0, 5.0, 4.0  # top of the transmission color scale, top of the extinction axes, top of the opacity axis (unused)
AGE_LABEL = r"Age $\log_{10}t$ [yr]"  # shared y label of the maps
LAM_LABEL = r"$1/\lambda\ [\mu\mathrm{m}^{-1}]$"  # shared x label of the wavelength axes
MARK_LINE = dict(lw=1.1, ls=(0, (2.2, 1.6)))  # dashed line style that follows the V, UV bump and FUV
age_extent = [d["lt_edges"][0], d["lt_edges"][-1]]  # the age range of the maps

for s_ in d["slices"]:  # each age slice
    s_["colour"] = LAPLACE_SLICES[s_["label"]]  # take its color from the palette
for m_ in d["marks"]:  # each marked band
    m_["colour"] = LAPLACE_MARKS[m_["name"]]  # take its color from the palette

fig = plt.figure(figsize=(7.1, 2.05))  # two-column width, 7.1 in
widths = [1, 0.5, 1, 0.5, 1, 0.5, 1, 0.5, 1]  # five panels and four narrow gaps for the arrows
grid = fig.add_gridspec(1, len(widths), width_ratios=widths, left=0.052, right=0.993, top=0.76, bottom=0.165, wspace=0)  # the layout
ax = {k: fig.add_subplot(grid[0, i]) for k, i in zip("abcde", [0, 2, 4, 6, 8])}  # the five panels by letter
for a in ax.values():  # every panel
    a.set_box_aspect(1)  # square

# (a) extinction curve ---------------------------------------------------------------------------
ax["a"].plot(d["inv_lam"], d["extinction"], color="k", lw=1.1)  # extinction curve of the dust grains
ax["a"].set_xlim(0.3, 8)  # wavelength range in inverse microns
ax["a"].set_ylim(0, Y_MAX)  # extinction range
ax["a"].set_xlabel(LAM_LABEL, labelpad=1)  # x label
ax["a"].set_ylabel(r"$\hat\kappa_\lambda=\kappa_\lambda/\kappa_V$", labelpad=1)  # y label: extinction relative to V
ax["a"].set_title("(a) Extinction curve\nalong a sightline", pad=7, linespacing=1.0)  # panel title
# (b) optical depth distribution -----------------------------------------------------------------
ax["b"].imshow(d["P_rows_scaled"], origin="lower", aspect="auto", cmap="Greys", vmin=0, vmax=1,
               extent=[d["tau_edges"][0], d["tau_edges"][-1]] + age_extent)  # grey map of the optical depth at each age
ax["b"].set_xlabel(r"Optical depth $\tau_V$", labelpad=1)  # x label: optical depth in V
ax["b"].set_ylabel(AGE_LABEL, labelpad=1)  # y label: age
ax["b"].set_title("(b) Optical depth\ndistribution " r"$P(\tau_V\,|\,t)$", pad=7, linespacing=1.0)  # panel title
# (c) transmission in opacity space --------------------------------------------------------------
ax["c"].imshow(d["A_k"], origin="lower", aspect="auto", cmap=CMAP, vmin=0, vmax=A_MAX,
               extent=[d["kgrid"][0], d["kgrid"][-1]] + age_extent)  # map of the attenuation for each opacity and age
ax["c"].set_xticks([0, 1, 2, 3, 4])  # opacity ticks
ax["c"].set_xlabel(r"Grain opacity $\hat\kappa$", labelpad=1)  # x label: opacity relative to V
ax["c"].set_ylabel(AGE_LABEL, labelpad=1)  # y label: age
ax["c"].set_title(r"(c) Transmission" "\n" r"$T(\hat\kappa,t)=\mathcal{L}\{P\}(\hat\kappa)$", pad=7, linespacing=1.0)  # title with formula
# (d) transmission at each wavelength ------------------------------------------------------------
ax["d"].imshow(d["A_lam"], origin="lower", aspect="auto", cmap=CMAP, vmin=0, vmax=A_MAX,
               extent=[d["inv_lam"][0], d["inv_lam"][-1]] + age_extent)  # map of the attenuation for each wavelength and age
ax["d"].set_xlabel(LAM_LABEL, labelpad=1)  # x label: wavelength
ax["d"].set_ylabel(AGE_LABEL, labelpad=1)  # y label: age
ax["d"].set_title(r"(d) $T_\lambda(t)=T(\hat\kappa_\lambda,t)$" "\n" r"As $A_\lambda(t)=-2.5\log_{10}T_\lambda$", pad=7, linespacing=1.0)  # title
# (e) normalized attenuation curves --------------------------------------------------------------
ax["e"].plot(d["inv_lam"], d["extinction"], color="0.55", lw=0.8, ls=":", zorder=5)  # thin light grey extinction curve for reference
SLICE_LS = {"3 Myr": (0, (4, 2)), "3 Gyr": (0, (1.2, 1.3))}  # dash pattern of each age slice (readable in black and white)
MARK_LS = {"V": (0, (4, 1.6)), "UV bump": (0, (5, 1.5, 1.2, 1.5)), "FUV": (0, (1.2, 1.3))}  # dash pattern of each marked band
for s in d["slices"]:  # each age slice
    ax["e"].plot(d["inv_lam"], s["curve"], color=s["colour"], lw=1.7 if s["label"] == "3 Gyr" else 1.1,  # heavier line for the old slice
                 ls=SLICE_LS.get(s["label"], (0, (4, 2))))  # its attenuation curve
ax["e"].plot(d["inv_lam"], d["galaxy_curve"], color="k", lw=1.6, zorder=4)  # attenuation curve of the whole galaxy, thick black
ax["e"].set_xlim(0.3, 8)  # wavelength range
ax["e"].set_ylim(0, Y_MAX)  # limits, reset below for the legend
ax["e"].set_xlabel(LAM_LABEL, labelpad=1)  # x label: wavelength
ax["e"].set_ylabel(r"$A_\lambda/A_V$", labelpad=1)  # y label: attenuation relative to V
ax["e"].set_title("(e) Attenuation\ncurves", pad=7, linespacing=1.0)  # panel title
# compact legend in the empty upper-left region; the attenuation curves carry no labels
_h = [Line2D([], [], color="k", lw=1.6, label="galaxy, all ages")] + \
     [Line2D([], [], color=s["colour"], lw=1.7 if s["label"] == "3 Gyr" else 1.1, ls=SLICE_LS.get(s["label"], (0, (4, 2))),
             label=s["label"]) for s in d["slices"]] + \
     [Line2D([], [], color="0.55", lw=0.8, ls=":", label="extinction")]  # legend entries: galaxy, each slice, extinction
ax["e"].legend(handles=_h, loc="upper left", fontsize=8, frameon=True, framealpha=0.9, edgecolor="none", handlelength=1.4,
               handletextpad=0.3, labelspacing=0.12, borderpad=0.2, borderaxespad=0.15)  # the legend
ax["e"].set_ylim(0, 7.6)  # headroom above the attenuation curves for the legend
ax["e"].set_yticks([0, 2, 4, 6])  # y ticks
# age slices in the maps -------------------------------------------------------------------------
for s in d["slices"]:  # each age slice
    for k in "bcd":  # the three maps
        ax[k].axhline(s["log_age"], color=s["colour"], lw=0.8, ls=SLICE_LS.get(s["label"], (0, (4, 2))))  # horizontal line at its age
    ax["b"].text(7.8, s["log_age"] + 0.07, s["label"], color=s["colour"], fontsize=8, ha="right", va="bottom",  # its name in map b
                 bbox=dict(fc="white", ec="none", pad=0.15, alpha=0.85))
# V, UV bump and FUV followed through (a)-(e) ----------------------------------------------------
for m in d["marks"]:  # each marked band
    x, k, c = m["inv_lam"], m["k"], m["colour"]  # its wavelength, its opacity and its color
    ML = dict(MARK_LINE, ls=MARK_LS[m["name"]])  # its dash pattern
    ax["a"].plot([x, x], [0, k], color=c, **ML)  # drop a line from the wavelength up to the extinction curve
    ax["a"].plot([0.3, x], [k, k], color=c, **ML)  # and across to the axis value
    ax["a"].plot(x, k, "o", ms=3.5, color=c, mec="white", mew=0.4, zorder=5)  # dot on the extinction curve
    ax["c"].axvline(k, color=c, **ML)  # the same opacity in map c
    ax["d"].axvline(x, color=c, **ML)  # the same wavelength in map d
    ax["e"].axvline(x, color=c, alpha=0.5, zorder=0, **ML)  # and in panel e, faint
mark = {m["name"]: m for m in d["marks"]}  # the marked bands by name
ax["c"].text(1.05, 9.85, r"$\hat\kappa=1$: $A_V$", color=mark["V"]["colour"], fontsize=8, ha="left", va="top")  # label in map c
ax["a"].text(4.6, 3.35, "UV bump", fontsize=8, ha="center", va="bottom", bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.9), zorder=6)  # UV bump label
ax["a"].text(2.05, 0.85, "V", fontsize=8, color=mark["V"]["colour"], ha="left", va="top", bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.9), zorder=6)  # V label
ax["a"].text(6.75, 2.25, "FUV", fontsize=8, color=mark["FUV"]["colour"], ha="left", va="top", bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.9), zorder=6)  # FUV label


def operator(a1, a2, words, equation):
    """Draw an arrow between panels a1 and a2, with the words and the equation centred above it."""
    p1, p2 = a1.get_position(), a2.get_position()  # the positions of the two panels in figure coordinates
    x_mid = 0.5 * (p1.x1 + p2.x0)  # the middle of the gap between them
    y = p1.y1 + 0.2  # the height of the arrow
    fig.add_artist(ConnectionPatch((p1.x1 + 0.004, y), (p2.x0 - 0.004, y), "figure fraction", "figure fraction", arrowstyle="-|>",
                                   mutation_scale=9, lw=1.1, color="0.15"))  # the straight arrow
    te = fig.text(x_mid, y + 0.03, equation, ha="center", va="bottom", fontsize=9, color="0.15")  # the equation above the arrow
    r = fig.canvas.get_renderer()  # to measure where the equation ends
    top = fig.transFigure.inverted().transform(te.get_window_extent(r))[1, 1]  # top edge of the equation in figure coordinates
    fig.text(x_mid, top + 0.01, words, ha="center", va="bottom", fontsize=8, color="0.15")  # the words above the equation


fig.canvas.draw()  # draw once so the positions of the equations are known
operator(ax["b"], ax["c"], "Laplace transform", r"$\mathcal{L}$")  # from the distribution to the transmission
operator(ax["c"], ax["d"], "Wavelength dependence", r"$\hat\kappa=\hat\kappa_\lambda$")  # from opacity to wavelength
operator(ax["d"], ax["e"], "Age integral", r"$\int\,\psi\,L_\lambda T_\lambda\,dt$")  # from transmission to the galaxy attenuation curve
save_fig_exact(fig, NAME)  # save output/02_laplace.pdf at the figure's own size
