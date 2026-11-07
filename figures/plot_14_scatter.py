"""Figure 14 (fig:scatter, appendix): Monte Carlo calibration of the scattering index eta.

Panel (a) compares the Monte Carlo attenuation curves (points) with the fitted model (solid) and with eta = 0 (dotted) for several dust
geometries; panel (b) shows the best eta against inclination, with the orientation average as a dashed line.
Reads laplace_dust/data/figdata/14_scatter.json.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
from common import COL, load_data, panel_label, save_fig, style
import matplotlib.pyplot as plt

NAME = "14_scatter"  # figure and data file name
COLORS = [COL["violet"], COL["blue"], COL["aqua"], COL["orange"], COL["red"], COL["grey"]]  # one color per geometry
MARKERS = ["o", "s", "^", "D", "v", "P"]  # one marker per geometry, so colors are not the only cue


def main(show: bool = False) -> str:
    """Draw the figure from the shipped data and return the path of the PDF."""
    style(legend=7, lw=1.4)  # the paper's style
    d = load_data(NAME)  # Monte Carlo runs
    x = d["inv_lam"]  # inverse wavelength grid
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.6))  # two panels
    for r, color, marker in zip(d["runs"], COLORS, MARKERS):
        label = r["label"].replace("dust screen", "dust layer") + f" ($\\eta^*$={r['best_eta']:.2f})"  # geometry name and its best eta
        ax[0].plot(x, r["mc_curve"], marker, ms=3.5, color=color, label=label)  # Monte Carlo result as points
        ax[0].plot(x, r["fit_curve"], "-", color=color, lw=1)  # model at the best eta
        ax[0].plot(x, r["eta0_curve"], ":", color=color, lw=0.8)  # model with eta = 0
        ax[1].plot(r["cos_i"], r["eta_star"], marker + "-", color=color, ms=3)  # best eta at each inclination
        ax[1].axhline(r["best_eta"], color=color, lw=0.6, ls="--")  # best eta averaged over orientation
    ax[0].set_xlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]")  # x label
    ax[0].set_ylabel(r"$A_\lambda/A_V$")  # y label
    ax[0].set_ylim(0, 7.6)  # height
    ax[0].legend(fontsize=8, loc="upper left")  # geometry names
    ax[1].plot([], [], "k--", lw=0.6, label="orientation average")  # legend entry for the dashed lines
    ax[1].legend(fontsize=8, loc="upper left")  # name of the dashed lines
    ax[1].set_xlabel(r"$\cos i$ (0 = edge-on)")  # x label
    ax[1].set_ylabel(r"best scattering index $\eta^*$")  # y label
    ax[1].set_ylim(-0.05, 1.6)  # height
    for a, letter in zip(ax, "ab"):
        panel_label(a, f"({letter})")  # panel letter
    fig.tight_layout()  # fit the panels in the figure
    return save_fig(fig, NAME, show)  # write the PDF


if __name__ == "__main__":
    main()
