"""Figure 4 (fig:params): the effect of each model parameter on the attenuation curve.

Nine panels, one per parameter. Each shows the attenuation curve A_lambda/A_V for several values of that parameter, with the
effective extinction curve for reference. Blues are values below the fiducial one (darker is further), black is the fiducial
value, reds are values above it (darker is further).
Reads laplace_dust/data/figdata/04_params.json.
"""
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

HERE = os.path.dirname(os.path.abspath(__file__))  # the figures/ folder
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # so that common.py is found from any working directory
from common import COL, grid, load_data, save_fig, style  # noqa: E402

NAME = "04_params"  # figure and data file name
BELOW = ["#1f4e9c", "#4d8fdc", "#9cc3ee"]  # third, second, first value below the fiducial
ABOVE = ["#f0a78f", "#e0603c", "#9e2a1a"]  # first, second, third value above the fiducial
MARKERS = ["o", "s", "^", "D", "v"]  # a marker per attenuation curve, so that colors are not the only cue
XTICKS = [0.13, 0.2, 0.3, 0.5, 1.0]  # wavelength ticks in micrometers
XTICK_LABELS = ["0.13", "0.2", "0.3", "0.5", "1"]
EXTINCTION_COLOR = "#8a8f99"  # gray extinction curve for reference
RANGE_COLOR = "#4a4d55"  # color of the S and A_V ranges above each panel


def main(show: bool = False) -> str:
    """Draw the figure from the shipped data and return the path of the PDF."""
    style(legend=7.0, lw=1.6)  # the paper's style
    d = load_data(NAME)  # attenuation curves of the nine parameters
    fig, axs = plt.subplots(3, 3, figsize=(7.1, 7.5), sharex=True, sharey=True)  # 3 by 3 panels
    fig.subplots_adjust(hspace=0.56, wspace=0.08)  # room for the two-line titles
    for ax, panel in zip(axs.flat, d["panels"]):
        ax.set_xscale("log")  # wavelength on a log axis
        grid(ax)
        n_below = panel["i_fiducial"]  # number of values below the fiducial one
        n_above = len(panel["labels"]) - n_below - 1  # number of values above it
        colors = BELOW[len(BELOW) - n_below:] + [COL["ink"]] + ABOVE[:n_above]  # blues, black, reds
        extinction_label = "effective extinction" if panel["key"] == "fC" else None  # named once, in one panel
        ax.plot(d["lam_um"], d["extinction_curve"], color=EXTINCTION_COLOR, lw=0.9, ls=(0, (2, 1.5)), zorder=2,
                label=extinction_label)  # extinction curve for reference
        for i, (curve, label) in enumerate(zip(panel["curves"], panel["labels"])):
            is_fiducial = i == panel["i_fiducial"]  # the fiducial value is drawn thicker
            ax.plot(
                d["lam_um"], curve, color=colors[i], lw=2.1 if is_fiducial else 1.5, zorder=4 if is_fiducial else 3,
                label=label + (" (fiducial)" if is_fiducial else ""), marker=MARKERS[i], markevery=(0.025 * i, 0.12),
                ms=4.0, mew=0.6, mfc="white", mec=colors[i],
            )  # attenuation curve for one value of the parameter
        ax.set_title(panel["title"], fontsize=10, loc="left", color=COL["ink"], pad=14)  # name of the parameter
        s_min, s_max = panel["S_range"]  # range of the UV slope over the attenuation curves
        av_min, av_max = panel["AV_range"]  # range of A_V over the attenuation curves
        s_text = f"{s_min:.1f}" if f"{s_min:.1f}" == f"{s_max:.1f}" else f"{s_min:.1f}–{s_max:.1f}"  # one value when the range rounds to one
        av_text = f"{av_min:.2f}" if f"{av_min:.2f}" == f"{av_max:.2f}" else f"{av_min:.2f}–{av_max:.2f}"  # one value when the range rounds to one
        ax.text(0.0, 1.02, rf"$S$ = {s_text},   $A_V$ = {av_text}",  # header with both ranges
                transform=ax.transAxes, fontsize=8.1, color=RANGE_COLOR, va="bottom")
        ax.legend(loc="upper right", fontsize=8, handlelength=1.4, labelspacing=0.25, borderaxespad=0.2)  # parameter values
        ax.set_ylim(0, 6.6)
        ax.xaxis.set_major_locator(FixedLocator(XTICKS))
        ax.xaxis.set_major_formatter(FixedFormatter(XTICK_LABELS))  # plain numbers
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="x", labelbottom=True)  # wavelength numbers under every panel
    for ax in axs[-1]:
        ax.set_xlabel(r"wavelength [$\mu$m]")  # on the bottom row
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$A_\lambda/A_V$")  # on the left column
    return save_fig(fig, NAME, show)


if __name__ == "__main__":
    main()
