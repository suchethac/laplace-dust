"""Figure 9 (fig:kc): bump amplitude against slope of the attenuation curve.

Single panel: the UniverseMachine population (68 and 95 percent contours), three model sweeps, and the relations of
Kriek & Conroy (2013) and Narayanan et al. (2018).
Reads laplace_dust/data/figdata/09_kc.json.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))  # the figures/ folder
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # so that common.py is found from any working directory
from common import COL, density_contours, grid, load_data, save_fig, style  # noqa: E402

NAME = "09_kc"  # figure and data file name
# model sweeps: data key, color, marker, legend label
SWEEPS = [
    ("constant", COL["blue"], "o", "constant SFH, varying age"),
    ("delayed", COL["orange"], "s", r"delayed-$\tau$, age 10 Gyr"),
    ("burst", COL["aqua"], "^", "10 Gyr + recent burst"),
]
LEGEND = dict(fontsize=8, handlelength=1.2, labelspacing=0.25, borderpad=0.3, framealpha=0.9, frameon=True, edgecolor="none")
KC_NAME = "Kriek & Conroy (2013)"  # literature relation
N18_NAME = "Narayanan et al. (2018)"  # literature relation
YLIM = (-1.6, 6.0)  # bump amplitude E_b axis range, as in the paper


def main(show: bool = False) -> str:
    """Draw the figure from the shipped data and return the path of the PDF."""
    style(legend=6.5, lw=1.4)  # the paper's style
    d = load_data(NAME)  # population and sweeps
    population = d["um_prior_geometry"]  # UniverseMachine population with geometry from priors
    fig, ax = plt.subplots(figsize=(3.4, 2.2), constrained_layout=True)  # one-column figure
    grid(ax)
    density_contours(ax, population["delta"], population["Eb"], COL["blue"])  # 68 and 95 percent contours
    ax.fill_between([], [], [], color=COL["blue"], alpha=0.15, label="UniverseMachine: 68, 95%")  # legend entry for the contours
    for kind, color, marker, label in SWEEPS:
        sweep = d["sweeps"][kind]
        ax.plot(sweep["delta"], sweep["Eb"], marker=marker, ms=3, mfc="white", mew=0.8, color=color, label=label)  # one model sweep
    delta = np.linspace(-0.8, 0.4, 20)  # slopes where the literature relations are drawn
    ax.plot(delta, 0.85 - 1.9 * delta, color=COL["ink"], ls="--", lw=1.1, label=KC_NAME)  # Kriek & Conroy relation
    ax.plot(delta, 0.69 - 0.46 * delta, color=COL["grey"], ls=":", lw=1.3, label=N18_NAME)  # Narayanan relation
    ax.set_xlabel(r"slope $\delta$")
    ax.set_ylabel(r"bump amplitude $E_b$")
    ax.set_xlim(-0.85, 0.6)
    ax.set_ylim(*YLIM)
    ax.tick_params(labelsize=8)
    ax.xaxis.label.set_size(8.5)
    ax.yaxis.label.set_size(8.5)
    # two legends: the literature relations upper left, everything else upper right
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))  # entries by name
    relations = [KC_NAME, N18_NAME]
    first = ax.legend([by_label[name] for name in relations], ["Kriek & Conroy 13", "Narayanan+18"], loc="upper left", **LEGEND)
    ax.add_artist(first)  # keep it when the second legend is added
    models = [name for name in labels if name not in relations]
    ax.legend([by_label[name] for name in models], models, loc="upper right", **LEGEND)
    return save_fig(fig, NAME, show)


if __name__ == "__main__":
    main()
