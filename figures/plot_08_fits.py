"""Figure 8 (fig:fits): published attenuation and extinction curves with the fiducial-model fits.

Eight panels (two rows of four) share one y axis, A_lambda/A_V. Each shows a published curve, the best single-population fit,
the fiducial-model fit with Milky Way grains, and the fiducial-model fit with SMC-bar grains, with the rms of each fit. The top row
holds local curves; the bottom row holds curves at z of about 1 and above and simulated curves.
Reads laplace_dust/data/figdata/08_fits.json.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
from common import COL, grid, load_data, save_fig, style
import numpy as np
import matplotlib.pyplot as plt

NAME = "08_fits"  # figure and data file name
SHORT = {"Salim+18 star-forming": "Salim+18 SF", "Salim+18 quiescent": "Salim+18 Q"}  # shorter titles that fit in a panel
LEGEND_LABELS = ["published", "single pop., MW", "fiducial, MW", "fiducial, SMC bar"]  # one-row legend
W, LEFT, RIGHT, WSP, HSP = 5.6, 0.075, 0.995, 0.08, 0.05  # figure width, margins and spacing
BOT_IN, TOP_IN = 0.33, 0.27  # bottom margin (ticks, label) and top margin (legend) in inches


def draw_panel(a, x, p, ylim):
    """Draw one published curve with its three fits and the rms of each fit (rms of A_lambda/A_V)."""
    grid(a)  # light grid
    a.plot(x, p["target"], color=COL["ink"], lw=2.2, label="published curve")  # published curve
    a.plot(x, p["single"]["curve"], color=COL["grey"], ls=(0, (4, 2)), lw=1.2, zorder=5, label="single population, MW grains")  # single population fit, on top of the blue one
    a.plot(x, p["mw"]["curve"], color=COL["blue"], lw=1.3, label="fiducial, MW grains")  # fiducial model, Milky Way grains
    a.plot(x, p["smc"]["curve"], color=COL["orange"], ls=":", lw=1.4, label="fiducial, SMC-bar grains")  # fiducial model, SMC-bar grains
    a.set_ylim(0, ylim)  # shared height; the SMC-bar fit may be clipped
    a.set_xlim(1, 8.2)  # wavelength range


def main(show: bool = False) -> str:
    """Draw the figure from the shipped data and return the path of the PDF."""
    style(size=9, legend=6.0, legend_boost=1.5, lw=1.3)  # the paper's style
    d = load_data(NAME)  # curves and fits
    x = d["inv_lam"]  # inverse wavelength grid
    top = max(max(np.max(p["target"]), np.max(p["mw"]["curve"])) for p in d["panels"])  # highest published or fiducial curve
    ymax = float(np.ceil(top * 1.02))  # shared upper limit
    pw = W * (RIGHT - LEFT) / (4 + 3 * WSP)  # panel width in inches
    ph = 0.75 * pw  # panel height, 4:3 panels
    h = BOT_IN + TOP_IN + ph * (2 + HSP)  # figure height
    fig, ax = plt.subplots(2, 4, figsize=(W, h), sharey=True, sharex=True)  # two rows of four panels
    fig.subplots_adjust(left=LEFT, right=RIGHT, bottom=BOT_IN / h, top=1 - TOP_IN / h, wspace=WSP, hspace=HSP)  # tight layout
    for a, p in zip(ax.ravel(), d["panels"]):
        draw_panel(a, x, p, ymax)  # the curves of one panel
        peak = float(np.max(p["target"]))  # height of the published curve
        base = max(0.03, 0.05 + peak / ymax) if peak < 0.35 * ymax else 0.025  # lift the numbers above a low curve
        title = SHORT.get(p["title"], p["title"]).replace("Conroy+10", "Conroy+10, B=0.8").replace(" (", "\n(")  # name of the published curve
        a.text(0.04, 0.96, title, transform=a.transAxes, va="top", ha="left", fontsize=8, linespacing=1.1)  # name in the upper left
        a.set_xticks([2, 4, 6, 8])  # wavelength ticks
        a.set_yticks([0, 2, 4, 6])  # attenuation ticks
        rms = [(p["single"]["rms"], COL["grey"], ""), (p["mw"]["rms"], COL["blue"], ""), (p["smc"]["rms"], COL["orange"], "")]  # rms of the three fits
        for i, (value, color, _) in enumerate(rms):
            a.text(0.97, base + 0.097 * (2 - i), f"{value:.3f}", transform=a.transAxes, va="bottom", ha="right", fontsize=8, color=color,
                   bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.5), zorder=6)  # rms of one fit, in the color of its curve
    for a in ax[0]:
        a.tick_params(labelbottom=False)  # wavelength numbers on the bottom row only
    for a in ax[1]:
        a.set_xlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]", labelpad=1)  # x label
    for a in ax[:, 0]:
        a.set_ylabel(r"$A_\lambda/A_V$")  # y label on the left column
    for a in ax[:, 1:].ravel():
        a.tick_params(labelleft=False)  # no y numbers inside the grid
    handles, _ = ax[0, 0].get_legend_handles_labels()  # line styles of the four curves
    fig.legend(handles, LEGEND_LABELS, loc="lower center", bbox_to_anchor=(0.5, 1 - TOP_IN / h), ncol=4, fontsize=8,
               handlelength=1.8, columnspacing=1.0, handletextpad=0.5)  # one-row legend above the panels
    return save_fig(fig, NAME, show)  # write the PDF


if __name__ == "__main__":
    main()
