"""Figure 12 (fig:ptau, appendix): sightline distributions of optical depth and the attenuation curves they produce.

Panel (a) shows the distributions P(tau) of the V-band optical depth; panel (b) shows the resulting attenuation A_lambda/A_V
against the normalized grain opacity, for each distribution and for a uniform screen.
Reads laplace_dust/data/figdata/12_ptau.json.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))  # the figures/ folder
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # so that common.py is found from any working directory
from common import COL, load_data, panel_label, save_fig, style  # noqa: E402

NAME = "12_ptau"  # figure and data file name
# color and line style of each distribution family
STYLE = {
    "gamma_0.3": (COL["blue"], "-"),
    "gamma_1": (COL["aqua"], "-"),
    "gamma_0.3_fu": (COL["violet"], "--"),
    "levy": (COL["orange"], "-"),
}
# legend names of the families in panel (b)
SHORT = {
    "gamma_0.3": r"gamma $\theta=0.3$",
    "gamma_1": r"gamma $\theta=1$",
    "gamma_0.3_fu": r"+ $f_{\rm u}=0.3$",
    "levy": r"one-sided stable, $p=1/2$: $\hat\kappa^{1/2}$",
}


def main(show: bool = False) -> str:
    """Draw the figure from the shipped data and return the path of the PDF."""
    style(legend=7.5, lw=1.4)  # the paper's style
    d = load_data(NAME)  # distributions and attenuation curves
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.6))  # two panels

    # (a) the distributions of optical depth
    for family in d["families"]:
        color, ls = STYLE[family["name"]]
        ax[0].plot(d["tau"], family["pdf"], color=color, ls=ls, label=family["label"].replace("Levy", "Lévy"))  # distribution of optical depth
        if "atom" in family:  # the unobscured fraction is a spike at tau = 0
            ax[0].vlines(0.02, 0, family["atom"] * 2.2, color=color, lw=2.2, zorder=12)  # spike for the unobscured fraction
            ax[0].text(0.08, 0.62, r"$f_{\rm u}$", color=color, zorder=12)  # name of the spike
    ax[0].vlines(d["screen_tau"], 0, 1.6, color=COL["ink"], lw=2.2, zorder=10,
                 label="uniform screen (delta function)")  # a uniform screen has one optical depth
    ax[0].set_xlim(0, 3)
    ax[0].set_ylim(0, 4.4)
    ax[0].set_xlabel(r"V-band optical depth $\tau$")
    ax[0].set_ylabel(r"$P(\tau)$")
    ax[0].legend(loc="upper right")

    # (b) attenuation against normalized opacity
    k = d["k"]  # normalized grain opacity
    ax[1].fill_between(k, np.minimum(1, k), np.maximum(1, k), color=COL["grey"], alpha=0.12, lw=0,
                       label="allowed region")  # attenuation must lie in this region
    ax[1].plot(k, k, color=COL["ink"], ls="--", zorder=10,
               label=r"uniform screen: $A_\lambda\propto\hat\kappa_\lambda$")  # a uniform screen gives a straight line
    for family in d["families"]:
        color, ls = STYLE[family["name"]]
        ax[1].plot(k, family["curve"], color=color, ls=ls, label=SHORT[family["name"]])  # attenuation curve of this family
    ax[1].set_xlim(0, 6)
    ax[1].set_ylim(0, 8.8)
    ax[1].set_xlabel(r"normalized grain opacity $\hat\kappa_\lambda$")
    ax[1].set_ylabel(r"$A_\lambda/A_V$")
    ax[1].legend(loc="upper left", fontsize=8)

    for panel, letter in zip(ax, "ab"):
        panel_label(panel, f"({letter})")
    fig.tight_layout()
    return save_fig(fig, NAME, show)


if __name__ == "__main__":
    main()
