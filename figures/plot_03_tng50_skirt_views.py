"""Figure 03: five dust-attenuated TNG50-SKIRT images of one galaxy at five inclinations, and the attenuation of the radiative
transfer in 16 bands (points) against the attenuation predicted from the particle columns (lines)."""
import base64
import io

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.image import imread
from matplotlib.lines import Line2D

from common import load_data, save_fig_exact, seq_colors, style

style(size=8.5)  # the paper's style for this figure
plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
                     "axes.grid": False})  # no grid on the image figure, 10 pt text

d = load_data("03_tng50_skirt_views")
views = d["views"]
LSTY = ["-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1))]  # one line style per inclination
MARK = ["o", "s", "^", "D", "v"]  # one marker per inclination
MODEL = "#b0203a"  # crimson model lines
cols = seq_colors(len(views), 0.45, 0.95)  # blue data, lighter for the face-on image
lab = [w["label"] for w in views]  # "$i$ = 12 deg" and so on
thumb_lab = [l.replace(" (", "\n(") for l in lab]  # two-line labels under the thumbnails
thumb_lab[0] += "\nface-on"  # the lowest inclination is face-on
lab_fs, ms, mew, lw = 10, 3.0, 0.5, 0.9  # column layout: 3.35 in wide

fig = plt.figure(figsize=(3.35, 3.0))
gs = fig.add_gridspec(2, 1, height_ratios=[0.9, 2.0], hspace=0.12, left=0.15, right=0.985, top=0.985, bottom=0.135)
gt = gs[0].subgridspec(1, 5, wspace=0.08)  # five thumbnails in a row
for k, w in enumerate(views):
    ax = fig.add_subplot(gt[k])
    thumb = imread(io.BytesIO(base64.b64decode(w["thumbnail_png"])))  # the stored 8-bit image, read back
    if thumb.ndim == 3:  # a colour PNG of a grey image: one channel
        thumb = thumb[..., 0]
    ax.imshow(thumb, origin="lower", cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():  # a frame in the colour of the curve
        sp.set_edgecolor(cols[k])
        sp.set_linewidth(1.6)
    ax.set_xlabel(thumb_lab[k], fontsize=lab_fs, labelpad=1.5, linespacing=0.95)

ax = fig.add_subplot(gs[1])
lam_um = np.asarray(d["wavelength_um"])  # the fine wavelength grid of the curves
for k, w in enumerate(views):
    ax.plot(lam_um, w["curve"], ls=LSTY[k], color=MODEL, lw=lw, zorder=2)  # model: the particle-column prediction
    ax.plot(w["pivot_um"], w["A_corr"], ls="", marker=MARK[k], ms=ms, mfc=cols[k], mec=cols[k], mew=mew, zorder=3)  # the radiative transfer
ax.set_xscale("log")
ax.set_xlim(0.13, 2.5)
ax.set_ylim(0, d["ymax"])  # 1.1 times the largest curve
ax.set_xticks([0.15, 0.2, 0.3, 0.5, 1, 2])
ax.set_xticklabels(["0.15", "0.2", "0.3", "0.5", "1", "2"])
ax.minorticks_off()
ax.tick_params(labelsize=10)
ax.set_xlabel(r"wavelength [$\mu$m]", labelpad=1, fontsize=10)
ax.set_ylabel(r"$A_\lambda$ [mag]", labelpad=2, fontsize=10)
h = [Line2D([], [], ls=LSTY[k], color=MODEL, lw=lw, marker=MARK[k], ms=ms, mfc=cols[k], mec=cols[k], mew=mew, label=lab[k])
     for k in range(len(views))]
ax.legend(handles=h, loc="upper right", ncol=1, fontsize=10, handlelength=2.0, handletextpad=0.4, columnspacing=0.8,
          labelspacing=0.25, borderaxespad=0.2, frameon=False)
save_fig_exact(fig, "03_tng50_skirt_views")
