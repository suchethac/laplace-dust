"""Figure 05 (fig:age_columns): how the mass and the dust-optical-depth fraction of the TNG50-SKIRT columns change with stellar age.

Top: m(t)/m(3 Gyr), the ratio of the column mass in each age bin to the 2-4 Gyr bin, with the power-law model and, dashed, the
same model with the birth-cloud term.  Bottom: theta(t)/theta(3 Gyr), the same ratio for the fraction of optical depth in the
stellar population, with the single-transition (step) model.  The age axis is shared and the region below 30 Myr is shaded.
Points are the medians over the dusty images, with 16-84 percent ranges.
Reads laplace_dust/data/figdata/05_age_columns.json.
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # so that common.py is found from any working directory
from common import PALETTE, load_data, save_fig_exact, style  # noqa: E402

NAME = "05_age_columns"  # data file and PDF name
style(size=8)  # the paper's style at 8 pt base size
plt.rcParams.update({"axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})  # printed sizes
d = load_data(NAME)  # the shipped data
AC = d["age_columns"]  # everything this figure draws
INK = PALETTE["ink"]  # the ink colour of the lines and points
DATA = INK  # the TNG50 points use the same ink
PT = AC["points"]  # the binned medians and ranges
NPV = AC["beta"]["n"]  # number of dusty images in the sample


def axes(ax, ylab, ylim, yt):
    """Format one panel: log age axis in Myr with a shaded region below 30 Myr, log y axis with fixed ticks, and the y label."""
    ax.axvspan(0.5, 30, color="#9a9ea8", alpha=0.12, lw=0)  # the region below 30 Myr
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.5, 13800); ax.set_ylim(*ylim)  # log scales and limits
    ax.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000, 10000])); ax.xaxis.set_major_formatter(FixedFormatter(["1", "10", "100", "1000", "10$^4$"]))  # age ticks
    ax.xaxis.set_minor_locator(NullLocator())  # no minor ticks on x
    ax.yaxis.set_major_locator(FixedLocator(yt)); ax.yaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in yt]))  # fixed y ticks
    ax.yaxis.set_minor_locator(NullLocator())  # no minor ticks on y
    ax.set_ylabel(ylab)


# two stacked panels in one column: 3.35 in wide, 2.5 in high, with no gap between them
fig, (a, b) = plt.subplots(2, 1, figsize=(3.35, 2.5), sharex=True, sharey=False)
plt.subplots_adjust(left=0.19, right=0.975, top=0.97, bottom=0.2, hspace=0.0)

axes(a, r"$m(t)/m(3\,\mathrm{Gyr})$", (0.4, max(5.6, 1.12 * float(np.max(AC["power_law_birth_cloud"])))), [0.5, 1, 2, 4])  # top panel
a.plot(AC["t_myr"], AC["power_law"], color=INK, lw=1.4, label="power law fitted to TNG50")  # power-law model
a.plot(AC["t_myr"], AC["power_law_birth_cloud"], color=INK, lw=1.0, ls=(0, (3.5, 1.8)), label="with the birth-cloud term of this work")  # with birth clouds
axes(b, r"$\theta(t)/\theta(3\,\mathrm{Gyr})$", (0.15, 4), [0.2, 0.5, 1, 2])  # bottom panel
b.plot(AC["t_myr"], AC["step"], color=INK, lw=1.4, label="single transition over 1 Gyr, fitted to TNG50")  # step model
for ax_, key in ((a, "m"), (b, "theta")):  # the binned TNG50 medians in both panels
    med, lo, hi = (np.array(PT[key][p], float) for p in ("median", "p16", "p84"))  # median and the 16 and 84 percent ends
    ax_.errorbar(PT["t_myr"], med, yerr=[med - lo, hi - med], fmt="o", ms=3.2, color=DATA, mfc="white", mew=0.8,
                 elinewidth=0.7, capsize=0, zorder=3,
                 label=("TNG50 columns (%d images)" % NPV) if key == "theta" else "_nolegend_")  # the legend entry is in the lower panel only
a.legend(loc="upper right", fontsize=8, frameon=False, borderaxespad=0.2, handlelength=1.6, labelspacing=0.2)  # top legend
b.legend(loc="upper left", fontsize=8, frameon=False, borderaxespad=0.2, handlelength=1.6, labelspacing=0.2)  # bottom legend
b.set_xlabel("Stellar age [Myr]")  # shared age axis label, on the bottom panel
save_fig_exact(fig, NAME)  # save at the printed size, without cropping
