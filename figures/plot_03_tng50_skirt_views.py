"""Figure 03 (fig:tng50_skirt_views): five TNG50-SKIRT images of one galaxy and their attenuation.

Top: five V-band thumbnails of the galaxy, ordered by increasing inclination; each frame is coloured like its line.
Bottom: the measured attenuation A_corr in 16 bands (points) and, for each image, the attenuation predicted from its own
particle columns at eta(i) (lines).  Nothing is fitted.  Reads laplace_dust/data/figdata/03_tng50_skirt_views.json.
Saves figures/output/03_tng50_skirt_views.pdf at its printed size (3.35 in wide, one column).
"""
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # so that common.py is found from any working directory
from common import PALETTE, load_data, save_fig_exact, seq_colors, style  # noqa: E402

NAME = "03_tng50_skirt_views"  # data file and PDF name
MARK = ["o", "s", "^", "D", "v"]  # one marker per image, so the images do not rely on colour alone
LSTY = ["-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1))]  # one line style per image (greyscale-readable)
LAM_TICKS = [0.15, 0.2, 0.3, 0.5, 1, 2]  # wavelength ticks in micron

style(size=8.5)  # the paper's style
plt.rcParams.update({"font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})

D = load_data(NAME)  # the shipped data
views = D["views"]  # the five images in order of inclination
cols = seq_colors(len(views), 0.45, 0.95)  # blue shades: lighter = more face-on
model = PALETTE["model"]  # crimson lines

fig = plt.figure(figsize=(3.35, 3.0))  # one column
gs = fig.add_gridspec(2, 1, height_ratios=[0.9, 2.0], hspace=0.12, left=0.15, right=0.985, top=0.985, bottom=0.135)  # two rows
gt = gs[0].subgridspec(1, 5, wspace=0.08)  # the thumbnails in one row
lab_fs, leg_ncol, leg_fs = 8, 2, 8  # label and legend sizes
ms, mew, lw = 3.0, 0.5, 0.9  # marker size, marker edge width, line width

for k, v in enumerate(views):  # one thumbnail per image
    ax = fig.add_subplot(gt[k])  # the k-th frame of the row
    ax.imshow(v["thumbnail"], origin="lower", cmap="gray", vmin=0, vmax=255, interpolation="nearest")  # grey levels, as the paper
    ax.set_xticks([])  # no ticks on the thumbnails
    ax.set_yticks([])
    for sp in ax.spines.values():  # the frame takes the colour of its line
        sp.set_edgecolor(cols[k])
        sp.set_linewidth(1.6)
    ax.set_xlabel(v["label"], fontsize=lab_fs, labelpad=1.5, linespacing=1.0)  # the inclination under the thumbnail

ax = fig.add_subplot(gs[1])  # the attenuation panel
lam_um = D["wavelength_um"]  # the wavelength grid of the predicted curves
for k, v in enumerate(views):  # each image
    ax.plot(lam_um, v["curve_A"], ls=LSTY[k], color=model, lw=lw, zorder=2)  # the predicted attenuation of this image
    ax.plot(v["pivot_um"], v["A_corr"], ls="", marker=MARK[k], ms=ms, mfc=cols[k], mec=cols[k], mew=mew, zorder=3)  # its 16 band points
top = 1.1 * max(max(v["curve_A"]) for v in views)  # the y axis reaches 10 per cent above the highest attenuation
ax.set_xscale("log")  # wavelength on a log axis
ax.set_xlim(0.13, 2.5)  # wavelength range
ax.set_ylim(0, top)  # attenuation range
ax.set_xticks(LAM_TICKS)  # the ticks, labelled in plain numbers
ax.set_xticklabels(["0.15", "0.2", "0.3", "0.5", "1", "2"])
ax.minorticks_off()  # no minor ticks on the log axis
ax.tick_params(labelsize=8)  # tick label size
ax.set_xlabel(r"wavelength [$\mu$m]", labelpad=1, fontsize=9)  # x label
ax.set_ylabel(r"$A_\lambda$ [mag]", labelpad=2, fontsize=9)  # y label

h = [Line2D([], [], ls=LSTY[k], color=model, lw=lw, marker=MARK[k], ms=ms, mfc=cols[k], mec=cols[k], mew=mew, label=v["label"])
     for k, v in enumerate(views)]  # one legend entry per image
ax.legend(handles=h, loc="upper right", ncol=leg_ncol, fontsize=leg_fs,
          title=r"points: radiative transfer; lines: prediction, $\eta(i)$", title_fontsize=leg_fs,
          handlelength=2.0, handletextpad=0.4, columnspacing=0.8, labelspacing=0.25, borderaxespad=0.2, frameon=False)  # legend
save_fig_exact(fig, NAME)  # one column, as printed
