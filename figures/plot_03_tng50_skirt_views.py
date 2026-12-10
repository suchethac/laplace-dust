"""Figure 03 (fig:tng50_skirt_views): Five TNG50-SKIRT images of one galaxy and their attenuation. Top: five V-band thumbnails of the
galaxy, ordered by increasing inclination; each frame is coloured like its line. Bottom: the measured attenuation A_corr in 16 bands
(points) and, for each image, the attenuation predicted from its own particle columns at eta(i) (lines). Nothing is fitted.
Reads laplace_dust/data/figdata/03_tng50_skirt_views.json.
"""
import base64
import io

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from common import load_data, save_fig_exact, seq_colors, style

NAME = "03_tng50_skirt_views"  # data file and PDF name
MARK = ["o", "s", "^", "D", "v"]  # one marker per image, so the images do not rely on colour alone
LSTY = ["-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1))]  # one line style per image (greyscale-readable)
MODEL_COLOUR = "#b0203a"  # crimson model lines
LAM_TICKS = [0.15, 0.2, 0.3, 0.5, 1, 2]  # wavelength ticks in micron

style(size=8.5)
plt.rcParams.update({"font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})
plt.rcParams.update({"axes.grid": False})  # no house-style grid on this figure

D = load_data(NAME)
views = D["views"]  # the five images in order of inclination
cols = seq_colors(len(views), 0.45, 0.95)  # blue shades: lighter = more face-on

fig = plt.figure(figsize=(3.35, 3.0))  # one column
gs = fig.add_gridspec(2, 1, height_ratios=[0.9, 2.0], hspace=0.12, left=0.15, right=0.985, top=0.985, bottom=0.135)
gt = gs[0].subgridspec(1, 5, wspace=0.08)  # the thumbnails in one row
lab_fs, leg_ncol, leg_fs = 8, 2, 8
ms, mew, lw = 3.0, 0.5, 0.9  # marker size, marker edge width, line width

for k, v in enumerate(views):  # one thumbnail per image
    ax = fig.add_subplot(gt[k])
    # the 8-bit grey indices of the thumbnail (PNG, shipped as base64)
    indices = mpimg.imread(io.BytesIO(base64.b64decode(v["thumbnail_png"])))
    indices = np.rint(np.asarray(indices, float) * 255).astype(np.uint8)
    ax.imshow(indices, origin="lower", cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():  # the frame takes the colour of its line
        sp.set_edgecolor(cols[k])
        sp.set_linewidth(1.6)
    ax.set_xlabel(v["label"], fontsize=lab_fs, labelpad=1.5, linespacing=1.0)

ax = fig.add_subplot(gs[1])  # the attenuation panel
lam_um = D["wavelength_um"]
for k, v in enumerate(views):
    ax.plot(lam_um, v["curve"], ls=LSTY[k], color=MODEL_COLOUR, lw=lw, zorder=2)
    ax.plot(v["pivot_um"], v["A_corr"], ls="", marker=MARK[k], ms=ms, mfc=cols[k], mec=cols[k], mew=mew, zorder=3)
top = D["ymax"]
ax.set_xscale("log")
ax.set_xlim(0.13, 2.5)
ax.set_ylim(0, top)
ax.set_xticks(LAM_TICKS)
ax.set_xticklabels(["0.15", "0.2", "0.3", "0.5", "1", "2"])
ax.minorticks_off()
ax.tick_params(labelsize=8)
ax.set_xlabel(r"wavelength [$\mu$m]", labelpad=1, fontsize=9)
ax.set_ylabel(r"$A_\lambda$ [mag]", labelpad=2, fontsize=9)

h = [Line2D([], [], ls=LSTY[k], color=MODEL_COLOUR, lw=lw, marker=MARK[k], ms=ms, mfc=cols[k], mec=cols[k], mew=mew, label=v["label"])
     for k, v in enumerate(views)]
ax.legend(handles=h, loc="upper right", ncol=leg_ncol, fontsize=leg_fs,
          title=r"points: radiative transfer; lines: prediction, $\eta(i)$", title_fontsize=leg_fs,
          handlelength=2.0, handletextpad=0.4, columnspacing=0.8, labelspacing=0.25, borderaxespad=0.2, frameon=False)
save_fig_exact(fig, NAME)
