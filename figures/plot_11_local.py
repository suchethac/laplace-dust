"""Figure 11 (fig:local): the UV slope delta against A_V for model populations at z = 0, compared with the local Universe.

Shows the GSWLC relation (Salim et al. 2018), the EAGLE+SKIRT relation of Trayford et al. (2020), Chevallard et al. (2013), and
UniverseMachine populations with three sets of priors (KC13 at z of about 1, S18 at z = 0, N18 at z = 0).
Reads laplace_dust/data/figdata/11_local.json.
"""
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba

HERE = os.path.dirname(os.path.abspath(__file__))  # the figures/ folder
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # so that common.py is found from any working directory
from common import grid, load_data, save_fig, style  # noqa: E402

NAME = "11_local"  # figure and data file name
# Okabe-Ito colors, safe for color-blind readers; every model also has its own line style and marker
GREEN = "#009E73"  # GSWLC
RED = "#D55E00"  # Chevallard et al. (2013)
BLUE = "#0072B2"  # population with KC13 priors
ORANGE = "#E69F00"  # population with S18 priors
VIOLET = "#CC79A7"  # population with N18 priors
GREY = "#6E6E6E"  # Trayford et al. (2020)
TRAYFORD_LABEL = "EAGLE+SKIRT, $z=0.1$–2\n(Trayford+20)"  # legend name of the Trayford relation
LEGEND = dict(fontsize=8, handlelength=1.6, labelspacing=0.15, borderpad=0.3, handletextpad=0.5, framealpha=0.9,
              frameon=True, edgecolor="none")


def draw_band(ax, band, color, label, marker, ls, ms=3.2):
    """Draw a population: the median as a line with markers and the 16-84 percent range as a band."""
    ax.fill_between(band["x"], band["lo"], band["hi"], color=color, alpha=0.13, lw=0)  # 16-84 percent range of the population
    face = "white" if marker in ("s", "^") else color  # open squares and triangles
    ax.plot(band["x"], band["med"], marker=marker, ls=ls, color=color, ms=ms, mec=color, mfc=face, mew=0.8, label=label)  # median of the population


def main(show: bool = False) -> str:
    """Draw the figure from the shipped data and return the path of the PDF."""
    style(legend=6.3, lw=1.4)  # the paper's style
    d = load_data(NAME)  # relations and populations
    fig, ax = plt.subplots(figsize=(3.4, 2.1), constrained_layout=True)  # one-column figure
    grid(ax)
    ax.set_xlabel(r"$A_V$", fontsize=9)
    ax.tick_params(labelsize=8.5)
    ax.set_xlim(0, 1.5)
    plt.rcParams["hatch.linewidth"] = 0.35  # fine hatching
    # GSWLC relation (Salim et al. 2018): hatched range and mean
    gswlc = d["gswlc"]
    ax.fill_between(gswlc["AV"], gswlc["lo"], gswlc["hi"], facecolor=to_rgba(GREEN, 0.14), edgecolor=to_rgba(GREEN, 0.55),
                    hatch="//", lw=0, label="GSWLC (Salim+18)")  # GSWLC range
    ax.plot(gswlc["AV"], gswlc["mean"], color=GREEN, lw=1.8)  # GSWLC mean relation
    # EAGLE+SKIRT relation (Trayford et al. 2020): back-hatched range and median
    trayford = d["trayford20"]
    band = ax.fill_between(trayford["AV"], trayford["lo"], trayford["hi"], facecolor=to_rgba(GREY, 0.10),
                           edgecolor=to_rgba(GREY, 0.85), hatch="\\\\\\\\\\", lw=0)  # Trayford range
    band.set_hatch_linewidth(0.6)
    line, = ax.plot(trayford["AV"], trayford["med"], color=GREY, lw=1.3, ls=(0, (4, 1.2, 1, 1.2, 1, 1.2)), marker="D",
                    ms=2.6, mfc="white", mec=GREY, mew=0.8)  # Trayford median
    # Chevallard et al. (2013) relation
    chevallard_av = d["chevallard_as_plotted"]["AV"]
    chevallard_delta = d["chevallard_as_plotted"]["delta"]
    ax.plot(chevallard_av, chevallard_delta, color=RED, lw=1.4, ls=(0, (5, 2)), marker="x", ms=3.2, mew=0.9,
            markevery=max(1, len(chevallard_av) // 8), label="Chevallard+13")  # Chevallard et al. relation
    # UniverseMachine populations with three sets of priors
    draw_band(ax, d["sec73_priors"]["delta"], BLUE, r"UM, KC13 ($z\sim1$) priors", "o", "-")
    draw_band(ax, d["local_priors"]["delta"], ORANGE, r"UM, S18 ($z=0$) priors", "s", (0, (1.2, 1.2)))
    draw_band(ax, d["n18_priors"]["delta"], VIOLET, r"UM, N18 ($z=0$) priors", "^", "-.")
    ax.set_ylabel(r"slope $\delta$", fontsize=9)
    ax.set_ylim(-1.5, 0.9)  # high enough not to clip the Trayford band
    # observed relations upper left, models lower right
    handles, labels = ax.get_legend_handles_labels()
    upper = ax.legend([handles[0], (band, line)], [labels[0], TRAYFORD_LABEL], loc="upper left", borderaxespad=0.25,
                      **{**LEGEND, "frameon": False})
    ax.add_artist(upper)  # keep it
    ax.legend(handles[1:], labels[1:], loc="lower right", **LEGEND)
    return save_fig(fig, NAME, show)


if __name__ == "__main__":
    main()
