"""Figure 2 (fig:laplace): from the extinction curve and the optical depth distribution to the galaxy attenuation curve.

Five square panels joined by arrows: (a) the extinction curve along one sightline, (b) the optical depth distribution at each stellar age,
(c) the transmission in opacity space, (d) the transmission at each wavelength, (e) the normalized attenuation curves. The V band,
the UV bump and the far-UV (FUV) are followed through the panels.
Reads laplace_dust/data/figdata/02_laplace.json.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
from common import load_data, save_fig, style
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch

NAME = "02_laplace"  # figure and data file name
A_MAX, Y_MAX = 3.0, 5.0  # color range of the transmission maps and height of the attenuation-curve panels
AGE_LABEL = r"Age $\log_{10}t$ [yr]"  # age axis label
LAM_LABEL = r"$1/\lambda\ [\mu\mathrm{m}^{-1}]$"  # inverse wavelength axis label
MARK_LINE = dict(lw=1.1, ls=(0, (2.2, 1.6)))  # dotted guide lines for V, UV bump and FUV
TEXT_BOX = dict(fc="white", ec="none", pad=0.4, alpha=0.9)  # white box behind labels so they stay legible
SMALL_BOX = dict(fc="white", ec="none", pad=0.3, alpha=0.9)  # smaller white box


def draw_operator(fig, a1, a2, words, equation):
    """Draw an arrow from panel a1 to panel a2 with the operation named above it."""
    p1, p2 = a1.get_position(), a2.get_position()  # panel positions in the figure
    x_mid = 0.5 * (p1.x1 + p2.x0)  # middle of the gap
    y = p1.y1 + 0.2  # height of the arrow, above the panel titles
    arrow = ConnectionPatch((p1.x1 + 0.004, y), (p2.x0 - 0.004, y), "figure fraction", "figure fraction",
                            arrowstyle="-|>", mutation_scale=9, lw=1.1, color="0.15")  # straight arrow between the panels
    fig.add_artist(arrow)  # show the arrow
    eq = fig.text(x_mid, y + 0.03, equation, ha="center", va="bottom", fontsize=9, color="0.15")  # the equation above the arrow
    top = fig.transFigure.inverted().transform(eq.get_window_extent(fig.canvas.get_renderer()))[1, 1]  # top edge of the equation
    fig.text(x_mid, top + 0.01, words, ha="center", va="bottom", fontsize=8, color="0.15")  # the name of the operation above it


def main(show: bool = False) -> str:
    """Draw the figure from the shipped data and return the path of the PDF."""
    style(size=8.3, legend=6.0)  # the paper's style
    plt.rcParams.update({"xtick.labelsize": 8, "ytick.labelsize": 8, "xtick.major.size": 2.3, "ytick.major.size": 2.3,
                         "xtick.minor.visible": False, "ytick.minor.visible": False})  # small ticks for small panels
    d = load_data(NAME)  # maps, curves and marks
    cmap = plt.get_cmap("Oranges")  # color map of the transmission panels
    age_extent = [d["lt_edges"][0], d["lt_edges"][-1]]  # age range of the maps
    fig = plt.figure(figsize=(7.1, 2.05))  # full-width strip
    widths = [1, 0.5, 1, 0.5, 1, 0.5, 1, 0.5, 1]  # five panels with equal gaps for the arrows
    gs = fig.add_gridspec(1, len(widths), width_ratios=widths, left=0.052, right=0.993, top=0.76, bottom=0.165, wspace=0)  # layout
    ax = {k: fig.add_subplot(gs[0, i]) for k, i in zip("abcde", [0, 2, 4, 6, 8])}  # the five panels
    for a in ax.values():
        a.set_box_aspect(1)  # square panels
    # (a) extinction curve along one sightline
    ax["a"].plot(d["inv_lam"], d["extinction"], color="k", lw=1.1)  # extinction curve
    ax["a"].set_xlim(0.3, 8)  # wavelength range
    ax["a"].set_ylim(0, Y_MAX)  # height
    ax["a"].set_xlabel(LAM_LABEL, labelpad=1)  # x label
    ax["a"].set_ylabel(r"$\hat\kappa_\lambda=\kappa_\lambda/\kappa_V$", labelpad=1)  # opacity relative to V
    ax["a"].set_title("(a) Extinction curve\nalong a sightline", pad=7, linespacing=1.0)  # panel title
    # (b) optical depth distribution at each age
    ax["b"].imshow(d["P_rows_scaled"], origin="lower", aspect="auto", cmap="Greys", vmin=0, vmax=1,
                   extent=[d["tau_edges"][0], d["tau_edges"][-1]] + age_extent)  # distribution of optical depth for each age
    ax["b"].set_xlabel(r"Optical depth $\tau_V$", labelpad=1)  # x label
    ax["b"].set_ylabel(AGE_LABEL, labelpad=1)  # y label
    ax["b"].set_title("(b) Optical depth\ndistribution " r"$P(\tau_V\,|\,t)$", pad=7, linespacing=1.0)  # panel title
    # (c) transmission as a function of grain opacity
    ax["c"].imshow(d["A_k"], origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=A_MAX,
                   extent=[d["kgrid"][0], d["kgrid"][-1]] + age_extent)  # attenuation against opacity and age
    ax["c"].set_xticks([0, 1, 2, 3, 4])  # opacity ticks
    ax["c"].set_xlabel(r"Grain opacity $\hat\kappa$", labelpad=1)  # x label
    ax["c"].set_ylabel(AGE_LABEL, labelpad=1)  # y label
    ax["c"].set_title(r"(c) Transmission" "\n" r"$T(\hat\kappa,t)=\mathcal{L}\{P\}(\hat\kappa)$", pad=7, linespacing=1.0)  # panel title
    # (d) transmission at each wavelength
    ax["d"].imshow(d["A_lam"], origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=A_MAX,
                   extent=[d["inv_lam"][0], d["inv_lam"][-1]] + age_extent)  # attenuation against wavelength and age
    ax["d"].set_xlabel(LAM_LABEL, labelpad=1)  # x label
    ax["d"].set_ylabel(AGE_LABEL, labelpad=1)  # y label
    ax["d"].set_title(r"(d) $T_\lambda(t)=T(\hat\kappa_\lambda,t)$" "\n" r"As $A_\lambda(t)=-2.5\log_{10}T_\lambda$", pad=7, linespacing=1.0)  # panel title
    # (e) normalized attenuation curves
    ax["e"].plot(d["inv_lam"], d["extinction"], color="0.45", lw=1.6, ls=":", zorder=5)  # extinction curve for comparison
    for s in d["slices"]:
        ax["e"].plot(d["inv_lam"], s["curve"], color=s["colour"], lw=0.9, ls=(0, (4, 2)))  # attenuation curve of one stellar age
    ax["e"].plot(d["inv_lam"], d["galaxy_curve"], color="k", lw=1.6, zorder=4)  # attenuation curve of the whole galaxy
    ax["e"].set_xlim(0.3, 8)  # wavelength range
    ax["e"].set_ylim(0, Y_MAX)  # height
    ax["e"].set_xlabel(LAM_LABEL, labelpad=1)  # x label
    ax["e"].set_ylabel(r"$A_\lambda/A_V$", labelpad=1)  # attenuation relative to V
    ax["e"].set_title("(e) Attenuation\ncurves", pad=7, linespacing=1.0)  # panel title
    ax["e"].text(0.65, 4.85, "Galaxy attenuation\n(all ages)", color="k", fontsize=8, ha="left", va="top", linespacing=1.0, zorder=6, bbox=TEXT_BOX)  # name of the black attenuation curve
    ax["e"].text(3.9, 2.75, "Extinction", color="0.45", fontsize=8, ha="right", va="bottom", zorder=6, bbox=TEXT_BOX)  # name of the dotted extinction curve
    for s, (x, y, va) in zip(d["slices"], [(7.9, 1.5, "top"), (7.9, 2.05, "bottom")]):
        ax["e"].text(x, y, s["label"], color=s["colour"], fontsize=8, ha="right", va=va, zorder=6, bbox=TEXT_BOX)  # name of an age attenuation curve
    # the two ages marked as dashed lines in the maps
    for s in d["slices"]:
        for k in "bcd":
            ax[k].axhline(s["log_age"], color=s["colour"], lw=0.7, ls=(0, (4, 2)))  # line at this stellar age
        ax["b"].text(7.8, s["log_age"] + 0.07, s["label"], color=s["colour"], fontsize=8, ha="right", va="bottom",
                     bbox=dict(fc="white", ec="none", pad=0.15, alpha=0.85))  # age name
    # V, UV bump and FUV followed through panels (a) to (e)
    for m in d["marks"]:
        x, k, c = m["inv_lam"], m["k"], m["colour"]  # wavelength, opacity and color of this mark
        ax["a"].plot([x, x], [0, k], color=c, **MARK_LINE)  # vertical guide up to the extinction curve
        ax["a"].plot([0.3, x], [k, k], color=c, **MARK_LINE)  # horizontal guide to the opacity axis
        ax["a"].plot(x, k, "o", ms=3.5, color=c, mec="white", mew=0.4, zorder=5)  # dot on the extinction curve
        ax["c"].axvline(k, color=c, **MARK_LINE)  # same opacity in the transmission map
        ax["d"].axvline(x, color=c, **MARK_LINE)  # same wavelength in the wavelength map
        ax["e"].axvline(x, color=c, alpha=0.5, zorder=0, **MARK_LINE)  # same wavelength in the curves
    mark = {m["name"]: m for m in d["marks"]}  # marks by name
    ax["c"].text(1.05, 9.85, r"$\hat\kappa=1$: $A_V$", color=mark["V"]["colour"], fontsize=8, ha="left", va="top")  # the V band sits at opacity 1
    ax["a"].text(4.6, 3.35, "UV bump", fontsize=8, ha="center", va="bottom", bbox=SMALL_BOX, zorder=6)  # name of the 2175 A bump
    ax["a"].text(2.05, 0.85, "V", fontsize=8, color=mark["V"]["colour"], ha="left", va="top", bbox=SMALL_BOX, zorder=6)  # V band mark
    ax["a"].text(6.75, 2.25, "FUV", fontsize=8, color=mark["FUV"]["colour"], ha="left", va="top", bbox=SMALL_BOX, zorder=6)  # far-UV mark
    # arrows between the panels naming each step
    fig.canvas.draw()  # fix the panel positions
    draw_operator(fig, ax["b"], ax["c"], "Laplace transform", r"$\mathcal{L}_{\tau_V}$")  # step from (b) to (c)
    draw_operator(fig, ax["c"], ax["d"], "Wavelength dependence", r"$\hat\kappa=\hat\kappa_\lambda$")  # step from (c) to (d)
    draw_operator(fig, ax["d"], ax["e"], "Age integral", r"$\int\,\psi\,L_\lambda T_\lambda\,dt$")  # step from (d) to (e)
    return save_fig(fig, NAME, show)  # write the PDF


if __name__ == "__main__":
    main()
