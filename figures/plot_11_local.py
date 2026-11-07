"""Figure 11 (fig:local): the UV slope delta against A_V for model populations at z = 0, compared with the local Universe.

Shows the GSWLC relation (Salim et al. 2018), the EAGLE+SKIRT relation of Trayford et al. (2020), Chevallard et al. (2013), and
UniverseMachine populations with three sets of priors (KC13 at z of about 1, S18 at z = 0, N18 at z = 0).
Reads laplace_dust/data/figdata/11_local.json.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
from common import grid, load_data, save_fig, style
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba

NAME = "11_local"  # figure and data file name
# Okabe-Ito colors, safe for color-blind readers; every model also has its own line style and marker
GREEN, RED, BLUE, ORANGE, VIOLET = "#009E73", "#D55E00", "#0072B2", "#E69F00", "#CC79A7"
GREY = "#6E6E6E"  # Trayford et al. (2020)
T_LABEL = "EAGLE+SKIRT, $z=0.1$–2\n(Trayford+20)"  # legend name of the Trayford relation
LEG = dict(fontsize=8, handlelength=1.6, labelspacing=0.15, borderpad=0.3, handletextpad=0.5, framealpha=0.9, frameon=True, edgecolor="none")  # legend look


def draw_band(ax, b, color, label, marker, ls, ms=3.2):
    """Draw a population: the median as a line with markers and the 16-84 percent range as a band."""
    ax.fill_between(b["x"], b["lo"], b["hi"], color=color, alpha=0.13, lw=0)  # 16-84 percent range
    ax.plot(b["x"], b["med"], marker=marker, ls=ls, color=color, ms=ms, mec=color, mfc="white" if marker in ("s", "^") else color, mew=0.8, label=label)  # median


def main(show: bool = False) -> str:
    """Draw the figure from the shipped data and return the path of the PDF."""
    style(legend=6.3, lw=1.4)  # the paper's style
    d = load_data(NAME)  # relations and populations
    g = d["gswlc"]  # GSWLC relation
    fig, a = plt.subplots(figsize=(3.4, 2.1), constrained_layout=True)  # one-column figure
    grid(a)  # light grid
    a.set_xlabel(r"$A_V$", fontsize=9)  # x label
    a.tick_params(labelsize=8.5)  # tick number size
    a.set_xlim(0, 1.5)  # A_V range
    plt.rcParams["hatch.linewidth"] = 0.35  # fine hatching
    a.fill_between(g["AV"], g["lo"], g["hi"], facecolor=to_rgba(GREEN, 0.14), edgecolor=to_rgba(GREEN, 0.55), hatch="//", lw=0, label="GSWLC (Salim+18)")  # GSWLC range, hatched
    a.plot(g["AV"], g["mean"], color=GREEN, lw=1.8)  # GSWLC mean
    t = d["trayford20"]  # EAGLE+SKIRT relation
    band = a.fill_between(t["AV"], t["lo"], t["hi"], facecolor=to_rgba(GREY, 0.10), edgecolor=to_rgba(GREY, 0.85), hatch="\\\\\\\\\\", lw=0)  # Trayford range, back-hatched
    band.set_hatch_linewidth(0.6)  # fine hatching
    line, = a.plot(t["AV"], t["med"], color=GREY, lw=1.3, ls=(0, (4, 1.2, 1, 1.2, 1, 1.2)), marker="D", ms=2.6, mfc="white", mec=GREY, mew=0.8)  # Trayford median
    cx, cy = d["chevallard_as_plotted"]["AV"], d["chevallard_as_plotted"]["delta"]  # Chevallard et al. relation
    a.plot(cx, cy, color=RED, lw=1.4, ls=(0, (5, 2)), marker="x", ms=3.2, mew=0.9, markevery=max(1, len(cx) // 8), label="Chevallard+13")  # Chevallard line
    draw_band(a, d["sec73_priors"]["delta"], BLUE, r"UM, KC13 ($z\sim1$) priors", "o", "-")  # population with KC13 priors
    draw_band(a, d["local_priors"]["delta"], ORANGE, r"UM, S18 ($z=0$) priors", "s", (0, (1.2, 1.2)))  # population with S18 priors
    draw_band(a, d["n18_priors"]["delta"], VIOLET, r"UM, N18 ($z=0$) priors", "^", "-.")  # population with N18 priors
    a.set_ylabel(r"slope $\delta$", fontsize=9)  # y label
    a.set_ylim(-1.5, 0.9)  # slope range, high enough not to clip the Trayford band
    handles, labels = a.get_legend_handles_labels()  # all legend entries
    upper = a.legend([handles[0], (band, line)], [labels[0], T_LABEL], loc="upper left", borderaxespad=0.25, **{**LEG, "frameon": False})  # observed relations, upper left
    a.add_artist(upper)  # keep it
    a.legend(handles[1:], labels[1:], loc="lower right", **LEG)  # models, lower right
    return save_fig(fig, NAME, show)  # write the PDF


if __name__ == "__main__":
    main()
