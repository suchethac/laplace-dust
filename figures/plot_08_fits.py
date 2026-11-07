"""Figure 8 (fig:fits): published attenuation and extinction curves with the fiducial-model fits.

Eight panels (two rows of four) share one y axis, A_lambda/A_V. Each shows a published attenuation curve, the best single-population fit,
the fiducial-model fit with Milky Way grains, and the fiducial-model fit with SMC-bar grains, with the rms of each fit. The top
row holds local attenuation curves; the bottom row holds attenuation curves at z of about 1 and above and simulated
attenuation curves.
Reads laplace_dust/data/figdata/08_fits.json.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))  # the figures/ folder
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # so that common.py is found from any working directory
from common import COL, grid, load_data, save_fig, style  # noqa: E402

NAME = "08_fits"  # figure and data file name
SHORT = {"Salim+18 star-forming": "Salim+18 SF", "Salim+18 quiescent": "Salim+18 Q"}  # shorter titles that fit in a panel
LEGEND_LABELS = ["published attenuation curve", "single pop., MW", "fiducial, MW", "fiducial, SMC bar"]  # one-row legend
FIG_W = 5.6  # figure width in inches
LEFT, RIGHT = 0.075, 0.995  # horizontal margins as fractions of the figure
WSPACE, HSPACE = 0.08, 0.05  # spacing between panels
BOTTOM_IN = 0.33  # bottom margin (ticks, label) in inches
TOP_IN = 0.27  # top margin (legend) in inches


def draw_panel(ax, x, p, y_max):
    """Draw one published attenuation or extinction curve with its three fits."""
    grid(ax)
    ax.plot(x, p["target"], color=COL["ink"], lw=2.2, label="published attenuation curve")  # the published attenuation curve being fitted
    ax.plot(x, p["single"]["curve"], color=COL["grey"], ls=(0, (4, 2)), lw=1.2, zorder=5,
            label="single population, MW grains")  # best single-population fit, on top of the blue attenuation curve
    ax.plot(x, p["mw"]["curve"], color=COL["blue"], lw=1.3, label="fiducial, MW grains")  # fiducial model with Milky Way grains
    ax.plot(x, p["smc"]["curve"], color=COL["orange"], ls=":", lw=1.4, label="fiducial, SMC-bar grains")  # fiducial model with SMC-bar grains
    ax.set_ylim(0, y_max)  # shared height; the SMC-bar fit may be clipped
    ax.set_xlim(1, 8.2)


def main(show: bool = False) -> str:
    """Draw the figure from the shipped data and return the path of the PDF."""
    style(size=9, legend=6.0, legend_boost=1.5, lw=1.3)  # the paper's style
    d = load_data(NAME)  # attenuation curves and fits
    x = d["inv_lam"]  # inverse wavelength grid
    top = max(max(np.max(p["target"]), np.max(p["mw"]["curve"])) for p in d["panels"])  # highest published or fiducial attenuation curve
    y_max = float(np.ceil(top * 1.02))  # shared upper limit
    panel_w = FIG_W * (RIGHT - LEFT) / (4 + 3 * WSPACE)  # panel width in inches
    panel_h = 0.75 * panel_w  # 4:3 panels
    fig_h = BOTTOM_IN + TOP_IN + panel_h * (2 + HSPACE)  # figure height in inches
    fig, ax = plt.subplots(2, 4, figsize=(FIG_W, fig_h), sharey=True, sharex=True)  # two rows of four panels
    fig.subplots_adjust(left=LEFT, right=RIGHT, bottom=BOTTOM_IN / fig_h, top=1 - TOP_IN / fig_h,
                        wspace=WSPACE, hspace=HSPACE)
    for panel, p in zip(ax.ravel(), d["panels"]):
        draw_panel(panel, x, p, y_max)
        peak = float(np.max(p["target"]))  # height of the published attenuation curve
        rms_bottom = max(0.03, 0.05 + peak / y_max) if peak < 0.35 * y_max else 0.025  # lift the numbers above a low published attenuation curve
        title = SHORT.get(p["title"], p["title"]).replace("Conroy+10", "Conroy+10, B=0.8").replace(" (", "\n(")
        panel.text(0.04, 0.96, title, transform=panel.transAxes, va="top", ha="left", fontsize=8, linespacing=1.1)
        panel.set_xticks([2, 4, 6, 8])
        panel.set_yticks([0, 2, 4, 6])
        # rms of the three fits, each in the color of its fit
        rms_values = [(p["single"]["rms"], COL["grey"]), (p["mw"]["rms"], COL["blue"]), (p["smc"]["rms"], COL["orange"])]
        for i, (value, color) in enumerate(rms_values):
            panel.text(0.97, rms_bottom + 0.097 * (2 - i), f"{value:.3f}", transform=panel.transAxes, va="bottom",
                       ha="right", fontsize=8, color=color, bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.5),
                       zorder=6)
    for panel in ax[0]:
        panel.tick_params(labelbottom=False)  # wavelength numbers on the bottom row only
    for panel in ax[1]:
        panel.set_xlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]", labelpad=1)
    for panel in ax[:, 0]:
        panel.set_ylabel(r"$A_\lambda/A_V$")  # on the left column
    for panel in ax[:, 1:].ravel():
        panel.tick_params(labelleft=False)  # no y numbers inside the grid
    handles, _ = ax[0, 0].get_legend_handles_labels()  # line styles of the four attenuation curves
    fig.legend(handles, LEGEND_LABELS, loc="lower center", bbox_to_anchor=(0.5, 1 - TOP_IN / fig_h), ncol=4, fontsize=8,
               handlelength=1.8, columnspacing=1.0, handletextpad=0.5)  # one-row legend above the panels
    return save_fig(fig, NAME, show)


if __name__ == "__main__":
    main()
