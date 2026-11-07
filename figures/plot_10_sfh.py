"""Figure 10 (fig:sfh): one dust grain model gives a diversity of attenuation curves.

Three panels of A_lambda/A_V: (a) five named star formation histories (SFHs) and stochastic SFHs, (b) simulated SFHs with a
fixed geometry, (c) simulated SFHs with geometry drawn from priors. Gray lines are published attenuation and extinction curves.
Reads laplace_dust/data/figdata/10_sfh.json.
"""
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))  # the figures/ folder
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # so that common.py is found from any working directory
from common import COL, grid, load_data, save_fig, style  # noqa: E402

NAME = "10_sfh"  # figure and data file name
SFH_COLORS = ["#d62728", "#8c564b", "#1baf7a", "#bcbd22", "#e377c2"]  # five named SFHs
REF_STYLES = [":", "-.", (0, (1, 1))]  # Calzetti, SMC bar, Milky Way
UM_COLOR = COL["blue"]  # UniverseMachine SFHs
TNG_COLOR = COL["orange"]  # TNG300 SFHs
STOCH_COLOR = COL["purple"]  # stochastic SFHs
PANEL_TEXT = ["(a) five SFHs, stochastic SFHs", "(b) simulated SFHs, fixed geometry", "(c) simulated SFHs, geometry from priors"]
# short legend names for the reference attenuation curves and the named SFHs; a name ending in a space gets its value in brackets
SHORT = {"Calzetti et al. (2000)": "Calzetti 2000", "SMC bar extinction (Gordon et al. 2003)": "SMC bar",
         "MW extinction (Cardelli et al. 1989)": "MW", "dust grain curve": "effective extinction curve", "burst": "burst ",
         "constant, 300": "const. 300 Myr ", "constant, 10": "const. 10 Gyr ", "delayed, tau=3": r"del. $\tau$=3 Gyr ",
         "delayed, tau=1": r"del. $\tau$=1 Gyr "}
LEGEND_LOOK = dict(fontsize=7.5, handlelength=1.6, labelspacing=0.22, columnspacing=0.7, handletextpad=0.35, borderaxespad=0.3,
                   borderpad=0.3, frameon=True, framealpha=0.5, edgecolor="none")
LEGEND_NARROW = dict(LEGEND_LOOK, handlelength=1.1, columnspacing=0.4, handletextpad=0.3)  # for the one-column legends


def short(label):
    """Shorten a legend name; names ending in a space carry the value after the equals sign in brackets."""
    for key, value in SHORT.items():
        if label.startswith(key):
            value_in_brackets = "(" + label.split("=")[-1].rstrip(")").strip() + ")"
            return value + (value_in_brackets if value.endswith(" ") else "")
    return label


def population_name(name, label):
    """Legend name inside a population legend: the median keeps the population name, bands keep their range."""
    return name if label.endswith("median") else label.split(": ")[1]


def main(show: bool = False) -> str:
    """Draw the figure from the shipped data and return the path of the PDF."""
    style(legend=4.7, lw=1.2, size=9)  # the paper's style
    d = load_data(NAME)  # attenuation curves and population percentiles
    x = d["inv_lam"]  # wavelength grid of the attenuation curves
    x_bands = d["inv_lam_bands"]  # wavelength grid of the percentile bands
    handles = {}  # legend name -> line or patch, to build the grouped legends

    def remember(handle, label):
        handles.setdefault(label, handle)  # keep the first handle of each name

    def draw_bands(ax, q, color, name, fill=True):
        """Draw the median, 16-84 and 2.5-97.5 percent range of a population, as filled bands or as lines."""
        if fill:
            wide = ax.fill_between(x_bands, q[0], q[4], color=color, alpha=0.13, lw=0)
            narrow = ax.fill_between(x_bands, q[1], q[3], color=color, alpha=0.32, lw=0)
            remember(wide, f"{name}: 2.5–97.5%")
            remember(narrow, f"{name}: 16–84%")
        else:
            for k in (0, 4):
                ax.plot(x_bands, q[k], color=color, lw=0.8, ls=":")  # dotted 2.5 and 97.5 percent lines
            for k in (1, 3):
                ax.plot(x_bands, q[k], color=color, lw=0.9, ls="--")  # dashed 16 and 84 percent lines
            remember(Line2D([], [], color=color, lw=0.8, ls=":"), f"{name}: 2.5–97.5%")
            remember(Line2D([], [], color=color, lw=0.9, ls="--"), f"{name}: 16–84%")
        remember(ax.plot(x_bands, q[2], color=color, lw=1.6)[0], f"{name}: median")

    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.15), sharey=True)  # three panels with one y axis
    fig.subplots_adjust(wspace=0.1)
    for i, panel in enumerate(ax):
        grid(panel)
        panel.set_xlim(1, 8.2)
        panel.set_ylim(0, 8)
        panel.set_xlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]")
        panel.set_title(PANEL_TEXT[i], fontsize=8, pad=3)
        for reference, ls in zip(d["reference"], REF_STYLES):
            line = panel.plot(x, reference["curve"], color=COL["grey"], ls=ls, lw=1.0)[0]  # published reference attenuation or extinction curve
            remember(line, reference["label"])
        grain_line = panel.plot(x, d["grain_curve"], color=COL["ink"], ls="--", lw=1.0)[0]  # effective extinction of the grains
        remember(grain_line, r"dust grain curve ($f_{\rm C}=0.34$, $\eta=1$)")
    draw_bands(ax[0], d["prior_geometry"]["stoch"], STOCH_COLOR, "stochastic SFHs, geometry from priors")
    for sfh, color in zip(d["named"], SFH_COLORS):
        line = ax[0].plot(x, sfh["curve"], color=color, lw=1.1)[0]  # one named SFH
        remember(line, f"{sfh['label']} ($A_V$ = {sfh['AV']:.2f})")
    ax[0].set_ylabel(r"$A_\lambda/A_V$")
    draw_bands(ax[1], d["fiducial_geometry"]["um"], UM_COLOR, "UniverseMachine SFHs")
    draw_bands(ax[1], d["fiducial_geometry"]["tng"], TNG_COLOR, "TNG300 SFHs", fill=False)
    draw_bands(ax[2], d["prior_geometry"]["um"], UM_COLOR, "UniverseMachine SFHs")
    draw_bands(ax[2], d["prior_geometry"]["tng"], TNG_COLOR, "TNG300 SFHs", fill=False)

    # sort the legend names into the groups of the three legends
    labels = list(handles)
    reference_labels = [r["label"] for r in d["reference"]]
    stoch = [name for name in labels if name.startswith("stochastic")]
    refs = [name for name in labels if name in reference_labels or name.startswith("dust grain")]
    named = [name for name in labels if any(name.startswith(s["label"]) for s in d["named"])]
    um = [name for name in labels if name.startswith("UniverseMachine")][::-1]
    tng = [name for name in labels if name.startswith("TNG300")][::-1]

    # legend of panel (a): the stochastic SFHs as one entry, then the named SFHs
    stoch_entry = tuple(handles[name] for name in stoch)
    legend_a = ax[0].legend([stoch_entry] + [handles[name] for name in named], ["stochastic SFHs"] + [short(n) for n in named],
                            loc="upper left", ncol=1, handler_map={tuple: HandlerTuple(ndivide=None)}, **LEGEND_NARROW)
    ax[0].add_artist(legend_a)  # keep it
    # legend of the reference attenuation and extinction curves, in panel (b)
    ax[1].legend([handles[name] for name in refs], [short(name) for name in refs], loc="upper left", ncol=1,
                 title="attenuation and extinction curves", title_fontsize=7.5, **LEGEND_NARROW)
    # legend of the populations, in panel (c)
    population_handles = [handles[name] for name in um + tng]
    population_names = [population_name("UniverseMachine", n) for n in um] + [population_name("TNG300", n) for n in tng]
    for panel in ax[2:]:
        panel.legend(population_handles, population_names, loc="upper left", ncol=2,
                     **dict(LEGEND_LOOK, handlelength=1.3, columnspacing=0.5))
    return save_fig(fig, NAME, show)


if __name__ == "__main__":
    main()
