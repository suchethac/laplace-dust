"""Figure 12 (fig:ptau, appendix): sightline distributions of optical depth and the attenuation curves they produce.

Panel (a) shows the distributions P(tau) of the V-band optical depth; panel (b) shows the resulting attenuation A_lambda/A_V against
the normalized grain opacity, for each distribution and for a uniform screen.
Reads laplace_dust/data/figdata/12_ptau.json.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
from common import COL, load_data, panel_label, save_fig, style
import numpy as np
import matplotlib.pyplot as plt

NAME = "12_ptau"  # figure and data file name
# color and line style of each distribution family
STYLE = {"gamma_0.3": (COL["blue"], "-"), "gamma_1": (COL["aqua"], "-"), "gamma_0.3_fu": (COL["violet"], "--"), "levy": (COL["orange"], "-")}
# legend names of the families in panel (b)
SHORT = {"gamma_0.3": r"gamma $\theta=0.3$", "gamma_1": r"gamma $\theta=1$", "gamma_0.3_fu": r"+ $f_{\rm u}=0.3$",
         "levy": r"one-sided stable, $p=1/2$: $\hat\kappa^{1/2}$"}


def main(show: bool = False) -> str:
    """Draw the figure from the shipped data and return the path of the PDF."""
    style(legend=7.5, lw=1.4)  # the paper's style
    d = load_data(NAME)  # distributions and curves
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.6))  # two panels
    # (a) the distributions of optical depth
    for f in d["families"]:
        color, ls = STYLE[f["name"]]  # style of this family
        ax[0].plot(d["tau"], f["pdf"], color=color, ls=ls, label=f["label"].replace("Levy", "Lévy"))  # distribution of optical depth
        if "atom" in f:  # the unobscured fraction is a spike at tau = 0
            ax[0].vlines(0.02, 0, f["atom"] * 2.2, color=color, lw=2.2, zorder=12)  # spike for the unobscured fraction
            ax[0].text(0.08, 0.62, r"$f_{\rm u}$", color=color, zorder=12)  # name of the spike
    ax[0].vlines(d["screen_tau"], 0, 1.6, color=COL["ink"], lw=2.2, zorder=10, label="uniform screen (delta function)")  # a uniform screen has one optical depth
    ax[0].set_xlim(0, 3)  # optical depth range
    ax[0].set_ylim(0, 4.4)  # height
    ax[0].set_xlabel(r"V-band optical depth $\tau$")  # x label
    ax[0].set_ylabel(r"$P(\tau)$")  # y label
    ax[0].legend(loc="upper right")  # family names
    # (b) attenuation against normalized opacity
    k = d["k"]  # normalized grain opacity
    ax[1].fill_between(k, np.minimum(1, k), np.maximum(1, k), color=COL["grey"], alpha=0.12, lw=0, label="allowed region")  # attenuation must lie in this region
    ax[1].plot(k, k, color=COL["ink"], ls="--", zorder=10, label=r"uniform screen: $A_\lambda\propto\hat\kappa_\lambda$")  # uniform screen gives a straight line
    for f in d["families"]:
        color, ls = STYLE[f["name"]]  # style of this family
        ax[1].plot(k, f["curve"], color=color, ls=ls, label=SHORT[f["name"]])  # attenuation curve of this family
    ax[1].set_xlim(0, 6)  # opacity range
    ax[1].set_ylim(0, 8.8)  # height
    ax[1].set_xlabel(r"normalized grain opacity $\hat\kappa_\lambda$")  # x label
    ax[1].set_ylabel(r"$A_\lambda/A_V$")  # y label
    ax[1].legend(loc="upper left", fontsize=8)  # curve names
    for a, letter in zip(ax, "ab"):
        panel_label(a, f"({letter})")  # panel letter
    fig.tight_layout()  # fit the panels in the figure
    return save_fig(fig, NAME, show)  # write the PDF


if __name__ == "__main__":
    main()
