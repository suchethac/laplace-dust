"""Figure 04: the mean column m(t) and the clump depth theta(t) in TNG50-SKIRT against stellar age, relative to the 2 to 4 Gyr bin of each image.

Points: medians and 16-84% ranges over the dusty images. Lines: power-law (m) and step (theta) fits to TNG50, and the
power law with the birth-cloud term of the Laplace dust model (dashed). The region younger than 30 Myr is shaded."""

import numpy as np, matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
from common import PALETTE, paper_fonts, load_data, panel_letter, save_fig_exact, style
style(size=10)
paper_fonts()
d = load_data("04_age_columns")
AC, PT, NPV = d["age_columns"], d["age_columns"]["points"], d["n_views"]
DATA, MODEL = PALETTE["data"], PALETTE["model"]


def axes(ax, ylab, ylim, yt):
    """Log age axis (Myr) and log y axis with fixed ticks; the shaded region is the first 30 Myr."""
    ax.axvspan(0.5, 30, color="#9a9ea8", alpha=0.12, lw=0)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.5, 13800); ax.set_ylim(*ylim)
    ax.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000, 10000])); ax.xaxis.set_major_formatter(FixedFormatter(["1", "10", "100", "1000", "10$^4$"]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(FixedLocator(yt)); ax.yaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in yt])); ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel(ylab)


fig, (a, b) = plt.subplots(2, 1, figsize=(3.35, 3.1), sharex=True, sharey=False)
plt.subplots_adjust(left=0.19, right=0.975, top=0.77, bottom=0.19, hspace=0.0)

axes(a, r"$m(t)/m(3\,\mathrm{Gyr})$", (0.4, 1.12 * float(np.max(AC["power_law_birth_cloud"]))), [0.5, 1, 2, 4])
l_pow, = a.plot(AC["t_myr"], AC["power_law"], color=MODEL, lw=1.4, label="(a) power law fitted to TNG50")
l_bc, = a.plot(AC["t_myr"], AC["power_law_birth_cloud"], color=MODEL, lw=1.0, ls=(0, (3.5, 1.8)), label="(a) with Laplace dust model birth clouds")

axes(b, r"$\theta(t)/\theta(3\,\mathrm{Gyr})$", (0.13, 2.9), [0.2, 0.5, 1, 2])
l_step, = b.plot(AC["t_myr"], AC["step"], color=MODEL, lw=1.4, label="(b) 1 Gyr transition, fitted to TNG50")

eb = {}
for ax, key in ((a, "m"), (b, "theta")):
    med, lo, hi = (np.array(PT[key][p], float) for p in ("median", "p16", "p84"))
    eb[key] = ax.errorbar(PT["t_myr"], med, yerr=[med - lo, hi - med], fmt="o", ms=3.2, color=DATA, mfc=DATA, mew=0.8,
                          elinewidth=0.7, capsize=0, zorder=3,
                          label=("TNG50 columns (%d images)" % NPV) if key == "theta" else "_nolegend_")

a.legend([l_pow, l_bc, l_step, eb["theta"]], [h.get_label() for h in (l_pow, l_bc, l_step, eb["theta"])], loc="lower left",
         bbox_to_anchor=(0.0, 1.0), fontsize=10, frameon=False, borderaxespad=0.1, handlelength=1.6, labelspacing=0.2)
panel_letter(a, "a", y=0.04, va="bottom"); panel_letter(b, "b", y=0.04, va="bottom")
b.set_xlabel("Stellar age [Myr]")
save_fig_exact(fig, "04_age_columns")
