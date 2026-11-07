"""Figure 2 (fig:laplace): from the extinction curve and the optical depth distribution to the galaxy attenuation curve.

Five square panels joined by arrows: (a) the extinction curve along one sightline, (b) the optical depth distribution at each
stellar age, (c) the transmission in opacity space, (d) the transmission at each wavelength, (e) the normalized attenuation
curves. The V band, the UV bump and the far-UV (FUV) are followed through the panels.
Reads laplace_dust/data/figdata/02_laplace.json.
"""
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch

HERE = os.path.dirname(os.path.abspath(__file__))  # the figures/ folder
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # so that common.py is found from any working directory
from common import load_data, save_fig, style  # noqa: E402

NAME = "02_laplace"  # figure and data file name
A_MAX = 3.0  # top of the color range of the transmission maps [mag]
Y_MAX = 5.0  # height of the extinction and attenuation-curve panels
AGE_LABEL = r"Age $\log_{10}t$ [yr]"  # age axis label
LAM_LABEL = r"$1/\lambda\ [\mu\mathrm{m}^{-1}]$"  # inverse wavelength axis label
MARK_LINE = dict(lw=1.1, ls=(0, (2.2, 1.6)))  # dotted guide lines for V, UV bump and FUV
TEXT_BOX = dict(fc="white", ec="none", pad=0.4, alpha=0.9)  # white box behind labels so they stay legible
SMALL_BOX = dict(fc="white", ec="none", pad=0.3, alpha=0.9)  # smaller white box
AGE_BOX = dict(fc="white", ec="none", pad=0.15, alpha=0.85)  # white box behind the age names in panel (b)


def draw_operator(fig, left, right, words, equation):
    """Draw an arrow from the left panel to the right panel with the operation named above it."""
    left_box = left.get_position()  # panel positions in the figure
    right_box = right.get_position()
    x_mid = 0.5 * (left_box.x1 + right_box.x0)  # middle of the gap
    y = left_box.y1 + 0.2  # height of the arrow, above the panel titles
    start = (left_box.x1 + 0.004, y)
    end = (right_box.x0 - 0.004, y)
    arrow = ConnectionPatch(start, end, "figure fraction", "figure fraction",
                            arrowstyle="-|>", mutation_scale=9, lw=1.1, color="0.15")  # straight arrow between the panels
    fig.add_artist(arrow)
    eq = fig.text(x_mid, y + 0.03, equation, ha="center", va="bottom", fontsize=9, color="0.15")  # the equation above the arrow
    eq_box = eq.get_window_extent(fig.canvas.get_renderer())  # where the equation ended up, in pixels
    top = fig.transFigure.inverted().transform(eq_box)[1, 1]  # its top edge in figure fractions
    fig.text(x_mid, top + 0.01, words, ha="center", va="bottom", fontsize=8, color="0.15")  # the name of the operation above it


def main(show: bool = False) -> str:
    """Draw the figure from the shipped data and return the path of the PDF."""
    style(size=8.3, legend=6.0)  # the paper's style
    plt.rcParams.update({"xtick.labelsize": 8, "ytick.labelsize": 8, "xtick.major.size": 2.3, "ytick.major.size": 2.3,
                         "xtick.minor.visible": False, "ytick.minor.visible": False})  # small ticks for small panels
    d = load_data(NAME)  # maps, extinction and attenuation curves, and marks
    cmap = plt.get_cmap("Oranges")  # color map of the transmission panels
    age_extent = [d["lt_edges"][0], d["lt_edges"][-1]]  # age range of the maps
    fig = plt.figure(figsize=(7.1, 2.05))  # full-width strip
    widths = [1, 0.5, 1, 0.5, 1, 0.5, 1, 0.5, 1]  # five panels with equal gaps for the arrows
    gs = fig.add_gridspec(1, len(widths), width_ratios=widths, left=0.052, right=0.993, top=0.76, bottom=0.165, wspace=0)
    ax = {name: fig.add_subplot(gs[0, i]) for name, i in zip("abcde", [0, 2, 4, 6, 8])}  # the five panels
    for panel in ax.values():
        panel.set_box_aspect(1)  # square panels

    # (a) extinction curve along one sightline
    ax["a"].plot(d["inv_lam"], d["extinction"], color="k", lw=1.1)  # the extinction curve along one sightline
    ax["a"].set_xlim(0.3, 8)
    ax["a"].set_ylim(0, Y_MAX)
    ax["a"].set_xlabel(LAM_LABEL, labelpad=1)
    ax["a"].set_ylabel(r"$\hat\kappa_\lambda=\kappa_\lambda/\kappa_V$", labelpad=1)  # opacity relative to V
    ax["a"].set_title("(a) Extinction curve\nalong a sightline", pad=7, linespacing=1.0)  # panel title

    # (b) optical depth distribution at each age
    tau_extent = [d["tau_edges"][0], d["tau_edges"][-1]]
    ax["b"].imshow(d["P_rows_scaled"], origin="lower", aspect="auto", cmap="Greys", vmin=0, vmax=1,
                   extent=tau_extent + age_extent)  # one row per age, each scaled to its peak
    ax["b"].set_xlabel(r"Optical depth $\tau_V$", labelpad=1)
    ax["b"].set_ylabel(AGE_LABEL, labelpad=1)
    ax["b"].set_title("(b) Optical depth\ndistribution " r"$P(\tau_V\,|\,t)$", pad=7, linespacing=1.0)

    # (c) transmission as a function of grain opacity
    opacity_extent = [d["kgrid"][0], d["kgrid"][-1]]
    ax["c"].imshow(d["A_k"], origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=A_MAX,
                   extent=opacity_extent + age_extent)  # attenuation against opacity and age
    ax["c"].set_xticks([0, 1, 2, 3, 4])
    ax["c"].set_xlabel(r"Grain opacity $\hat\kappa$", labelpad=1)
    ax["c"].set_ylabel(AGE_LABEL, labelpad=1)
    ax["c"].set_title(r"(c) Transmission" "\n" r"$T(\hat\kappa,t)=\mathcal{L}\{P\}(\hat\kappa)$", pad=7, linespacing=1.0)

    # (d) transmission at each wavelength
    lam_extent = [d["inv_lam"][0], d["inv_lam"][-1]]
    ax["d"].imshow(d["A_lam"], origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=A_MAX,
                   extent=lam_extent + age_extent)  # attenuation against wavelength and age
    ax["d"].set_xlabel(LAM_LABEL, labelpad=1)
    ax["d"].set_ylabel(AGE_LABEL, labelpad=1)
    ax["d"].set_title(r"(d) $T_\lambda(t)=T(\hat\kappa_\lambda,t)$" "\n" r"As $A_\lambda(t)=-2.5\log_{10}T_\lambda$",
                      pad=7, linespacing=1.0)

    # (e) normalized attenuation curves
    ax["e"].plot(d["inv_lam"], d["extinction"], color="0.45", lw=1.6, ls=":", zorder=5)  # extinction curve for comparison, dotted
    for age in d["slices"]:
        ax["e"].plot(d["inv_lam"], age["curve"], color=age["colour"], lw=0.9, ls=(0, (4, 2)))  # attenuation curve of one stellar age
    ax["e"].plot(d["inv_lam"], d["galaxy_curve"], color="k", lw=1.6, zorder=4)  # attenuation curve of the whole galaxy, summed over ages
    ax["e"].set_xlim(0.3, 8)
    ax["e"].set_ylim(0, Y_MAX)
    ax["e"].set_xlabel(LAM_LABEL, labelpad=1)
    ax["e"].set_ylabel(r"$A_\lambda/A_V$", labelpad=1)  # attenuation relative to V
    ax["e"].set_title("(e) Attenuation\ncurves", pad=7, linespacing=1.0)
    ax["e"].text(0.65, 4.85, "Galaxy attenuation\n(all ages)", color="k", fontsize=8, ha="left", va="top",
                 linespacing=1.0, zorder=6, bbox=TEXT_BOX)  # name of the black attenuation curve
    ax["e"].text(3.9, 2.75, "Extinction", color="0.45", fontsize=8, ha="right", va="bottom", zorder=6,
                 bbox=TEXT_BOX)  # name of the dotted extinction curve
    age_name_positions = [(7.9, 1.5, "top"), (7.9, 2.05, "bottom")]  # where the two age names sit
    for age, (x, y, va) in zip(d["slices"], age_name_positions):
        ax["e"].text(x, y, age["label"], color=age["colour"], fontsize=8, ha="right", va=va, zorder=6,
                     bbox=TEXT_BOX)  # name of the attenuation curve of one age

    # the two ages marked as dashed lines in the maps
    for age in d["slices"]:
        for name in "bcd":
            ax[name].axhline(age["log_age"], color=age["colour"], lw=0.7, ls=(0, (4, 2)))  # line at this stellar age
        ax["b"].text(7.8, age["log_age"] + 0.07, age["label"], color=age["colour"], fontsize=8, ha="right", va="bottom",
                     bbox=AGE_BOX)  # name of the age next to its dashed line

    # V, UV bump and FUV followed through panels (a) to (e)
    for mark in d["marks"]:
        x = mark["inv_lam"]  # wavelength of this mark
        k = mark["k"]  # its opacity on the extinction curve
        color = mark["colour"]
        ax["a"].plot([x, x], [0, k], color=color, **MARK_LINE)  # vertical guide up to the extinction curve
        ax["a"].plot([0.3, x], [k, k], color=color, **MARK_LINE)  # horizontal guide to the opacity axis
        ax["a"].plot(x, k, "o", ms=3.5, color=color, mec="white", mew=0.4, zorder=5)  # dot on the extinction curve
        ax["c"].axvline(k, color=color, **MARK_LINE)  # same opacity in the transmission map
        ax["d"].axvline(x, color=color, **MARK_LINE)  # same wavelength in the wavelength map
        ax["e"].axvline(x, color=color, alpha=0.5, zorder=0, **MARK_LINE)  # same wavelength in the attenuation curves
    marks = {m["name"]: m for m in d["marks"]}  # marks by name
    ax["c"].text(1.05, 9.85, r"$\hat\kappa=1$: $A_V$", color=marks["V"]["colour"], fontsize=8, ha="left", va="top")  # V sits at opacity 1
    ax["a"].text(4.6, 3.35, "UV bump", fontsize=8, ha="center", va="bottom", bbox=SMALL_BOX, zorder=6)  # the 2175 A bump
    ax["a"].text(2.05, 0.85, "V", fontsize=8, color=marks["V"]["colour"], ha="left", va="top", bbox=SMALL_BOX,
                 zorder=6)  # the V band
    ax["a"].text(6.75, 2.25, "FUV", fontsize=8, color=marks["FUV"]["colour"], ha="left", va="top", bbox=SMALL_BOX,
                 zorder=6)  # the far-UV band

    # arrows between the panels naming each step
    fig.canvas.draw()  # fix the panel positions before measuring them
    draw_operator(fig, ax["b"], ax["c"], "Laplace transform", r"$\mathcal{L}_{\tau_V}$")
    draw_operator(fig, ax["c"], ax["d"], "Wavelength dependence", r"$\hat\kappa=\hat\kappa_\lambda$")
    draw_operator(fig, ax["d"], ax["e"], "Age integral", r"$\int\,\psi\,L_\lambda T_\lambda\,dt$")
    return save_fig(fig, NAME, show)


if __name__ == "__main__":
    main()
