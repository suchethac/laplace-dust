"""Figure 9 (fig:kc): bump amplitude against slope of the attenuation curve.

Single panel: the UniverseMachine population (68 and 95 percent contours), three model sweeps, and the relations of
Kriek & Conroy (2013) and Narayanan et al. (2018).
Reads laplace_dust/data/figdata/09_kc.json.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
from common import COL, density_contours, grid, load_data, save_fig, style
import numpy as np
import matplotlib.pyplot as plt

NAME = "09_kc"  # figure and data file name
# model sweeps: data key, color, marker, legend label
SWEEPS = [
    ("constant", COL["blue"], "o", "constant SFH, varying age"),
    ("delayed", COL["orange"], "s", r"delayed-$\tau$, age 10 Gyr"),
    ("burst", COL["aqua"], "^", "10 Gyr + recent burst"),
]
LEGEND = dict(fontsize=8, handlelength=1.2, labelspacing=0.25, borderpad=0.3, framealpha=0.9, frameon=True, edgecolor="none")  # legend look
KC_NAME, N18_NAME = "Kriek & Conroy (2013)", "Narayanan et al. (2018)"  # literature relations


def main(show: bool = False) -> str:
    """Draw the figure from the shipped data and return the path of the PDF."""
    style(legend=6.5, lw=1.4)  # the paper's style
    d = load_data(NAME)  # population and sweeps
    um = d["um_prior_geometry"]  # UniverseMachine population with geometry from priors
    fig, a = plt.subplots(figsize=(3.4, 2.2), constrained_layout=True)  # one-column figure
    grid(a)  # light grid
    density_contours(a, um["delta"], um["Eb"], COL["blue"])  # 68 and 95 percent contours of the population
    a.fill_between([], [], [], color=COL["blue"], alpha=0.15, label="UniverseMachine: 68, 95%")  # legend entry for the contours
    for kind, color, marker, label in SWEEPS:
        a.plot(d["sweeps"][kind]["delta"], d["sweeps"][kind]["Eb"], marker=marker, ms=3, mfc="white", mew=0.8, color=color, label=label)  # one model sweep
    delta = np.linspace(-0.8, 0.4, 20)  # slopes where the literature relations are drawn
    a.plot(delta, 0.85 - 1.9 * delta, color=COL["ink"], ls="--", lw=1.1, label=KC_NAME)  # Kriek & Conroy relation
    a.plot(delta, 0.69 - 0.46 * delta, color=COL["grey"], ls=":", lw=1.3, label=N18_NAME)  # Narayanan relation
    a.set_xlabel(r"slope $\delta$")  # x label
    a.set_ylabel(r"bump amplitude $E_b$")  # y label
    a.set_xlim(-0.85, 0.6)  # slope range
    a.set_ylim(0, 3.0)  # amplitude range
    a.tick_params(labelsize=8)  # small tick numbers
    a.xaxis.label.set_size(8.5)  # small x label
    a.yaxis.label.set_size(8.5)  # small y label
    handles, labels = a.get_legend_handles_labels()  # all legend entries
    by_label = dict(zip(labels, handles))  # entries by name
    relations = [KC_NAME, N18_NAME]  # the literature entries
    first = a.legend([by_label[k] for k in relations], ["Kriek & Conroy 13", "Narayanan+18"], loc="upper left", **LEGEND)  # literature legend
    a.add_artist(first)  # keep it when the second legend is added
    models = [k for k in labels if k not in relations]  # the model entries
    a.legend([by_label[k] for k in models], models, loc="upper right", **LEGEND)  # model legend
    return save_fig(fig, NAME, show)  # write the PDF


if __name__ == "__main__":
    main()
