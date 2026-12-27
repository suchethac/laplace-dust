"""Figure 04 (fig:age_columns): column distributions in TNG50-SKIRT against stellar age, relative to the 2-4 Gyr bin of each image.
Circles: medians and 16-84% ranges over the images of the mean column (a) and the clump depth (b). Solid lines: fits to TNG50 of a
power law in age (a) and of a single transition over 1 Gyr (b). Dashed line in (a): with the birth-cloud term of the Laplace dust
model. Shaded: ages not resolved in TNG50. Reads laplace_dust/data/figdata/04_age_columns.json.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

from common import PALETTE, load_data, panel_letter, save_fig_exact, style

style(size=10)
AC = load_data("04_age_columns")["fig_age_h2"]["age_columns"]
PT = AC["points"]
NPV = AC["beta"]["n"]  # number of dusty TNG50 images
DATA, MODEL = PALETTE["data"], PALETTE["model"]


def axes(ax, ylab, ylim, yt):
    """Log age and log column axes with fixed ticks; the first 30 Myr are shaded."""
    ax.axvspan(0.5, 30, color=PALETTE["grey"], alpha=0.12, lw=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.5, 13800)
    ax.set_ylim(*ylim)
    ax.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000, 10000]))
    ax.xaxis.set_major_formatter(FixedFormatter(["1", "10", "100", "1000", "10$^4$"]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(FixedLocator(yt))
    ax.yaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in yt]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel(ylab)


fig, (a, b) = plt.subplots(2, 1, figsize=(3.35, 3.1), sharex=True); plt.subplots_adjust(left=0.19, right=0.975, top=0.77, bottom=0.19, hspace=0.0)
plt.subplots_adjust(left=0.19, right=0.975, top=0.87, bottom=0.2, hspace=0.0)

axes(a, r"$m(t)/m(3\,\mathrm{Gyr})$", (0.4, max(8.0, 1.12 * float(np.max(AC["power_law_birth_cloud"])))), [0.5, 1, 2, 4])
a.plot(AC["t_myr"], AC["power_law"], color=MODEL, lw=1.4, label="power law fitted to TNG50")
a.plot(AC["t_myr"], AC["power_law_birth_cloud"], color=MODEL, lw=1.0, ls=(0, (3.5, 1.8)), label="with Laplace dust model birth clouds")

axes(b, r"$\theta(t)/\theta(3\,\mathrm{Gyr})$", (0.15, 8), [0.2, 0.5, 1, 2])
b.plot(AC["t_myr"], AC["step"], color=MODEL, lw=1.4, label="1 Gyr transition, fitted to TNG50")

for ax, key in ((a, "m"), (b, "theta")):
    med, lo, hi = (np.array(PT[key][p], float) for p in ("median", "p16", "p84"))
    ax.errorbar(PT["t_myr"], med, yerr=[med - lo, hi - med], fmt="o", ms=3.2, color=DATA, mfc=DATA, mew=0.8,
                elinewidth=0.7, capsize=0, zorder=3,
                label=("TNG50 columns (%d images)" % NPV) if key == "theta" else "_nolegend_")

a.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=10, frameon=False, borderaxespad=0.1, handlelength=1.6, labelspacing=0.2)
b.legend(loc="upper right", fontsize=10, frameon=False, borderaxespad=0.2, handlelength=1.6, labelspacing=0.2)
panel_letter(a, "a")
panel_letter(b, "b")
b.set_xlabel("Stellar age [Myr]")
save_fig_exact(fig, "04_age_columns")
