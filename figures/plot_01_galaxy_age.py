"""Figure 01 (fig:schematic): geometry as a function of age for a synthetic disk galaxy.

(a) to (c): face-on maps of the dust, the young stars (under about 100 Myr) and the old stars (over about 1 Gyr).
(d) An edge-on illustration: old stars in a thin disk with a bulge, a thin dust lane, young clusters inside it, and sightlines
toward a face-on observer above. Saved as output/01_galaxy_age.pdf.
Reads laplace_dust/data/figdata/01_galaxy_age.json (the face-on maps and the composed edge-on image).
"""
import base64  # decodes the edge-on image stored as text
import os  # paths
import sys
import zlib  # decompresses the edge-on image

import matplotlib.pyplot as plt  # plotting
import numpy as np  # arrays
from matplotlib.colors import LinearSegmentedColormap, PowerNorm  # color maps and the dust color stretch
from matplotlib.patches import Circle  # the birth clouds

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # so that common.py is found from any working directory
from common import GALAXY_DUST, GALAXY_INK, GALAXY_OLD, GALAXY_OLD_END, GALAXY_OLD_RAMP, GALAXY_YOUNG, PALETTE, load_data, save_fig, style  # noqa: E402

NAME = "01_galaxy_age"  # data file and PDF name
style(size=8.5)  # the paper's style, base font 8.5 pt
d = load_data(NAME)  # the shipped figure data
C_YOUNG, C_OLD, C_INK = GALAXY_YOUNG, GALAXY_OLD, PALETTE["ink"]  # colors of young stars, old stars and the ink
X0, X1, Z0, Z1 = -5.0, 5.0, -1.25, 1.25  # horizontal and vertical extent of the edge-on panel
ZTOP = Z1 + 1.65  # the image reaches the top of the panel
NZ, NX = int(d["edge_on_shape"][0]), int(d["edge_on_shape"][1])  # rows and columns of the edge-on image


def stretch(img, soft):
    """Arcsinh intensity stretch of img with softening soft, scaled so the maximum is 1."""
    return np.arcsinh(soft * img / img.max()) / np.arcsinh(soft)


def edge_on_image():
    """Decode the composed edge-on image (float64 RGB, rows by columns by channels) from the shipped text."""
    raw = zlib.decompress(base64.b64decode(d["edge_on_rgb_f64_zlib_b64"]))  # undo the compression and the text encoding
    return np.frombuffer(raw, dtype=np.float64).reshape(NZ, NX, 3)  # rebuild the image array


def face_on(fig, gs):
    """Draw the face-on panels (dust, young stars, old stars) into grid gs of fig."""
    ax = fig.add_subplot(gs[0, 0])  # first column: the dust
    ax.imshow(d["tau_d"], cmap="Greys", norm=PowerNorm(0.5, vmin=0, vmax=d["tau_d_vmax"]), origin="lower")  # grey dust map, square-root scale
    ax.set_axis_off()  # no axes
    ax.set_title("(a) Dust", pad=2, fontsize=8.5)  # panel title
    for j, (img, label, c, soft) in enumerate([(d["young"], "(b) Young stars", C_YOUNG, 30), (d["old"], "(c) Old stars", C_OLD, 15)]):
        ax = fig.add_subplot(gs[0, j + 1])  # the next two columns
        cmap = LinearSegmentedColormap.from_list("s", ["white", c, GALAXY_INK])  # white to the star color to black
        ax.imshow(stretch(img, soft), cmap=cmap, vmin=0, vmax=1.05, origin="lower")  # the stretched star map
        ax.set_axis_off()  # no axes
        ax.set_title(label, color=c, pad=2, fontsize=8.5)  # panel title in the star color


def ray(ax, x, z, c, text):
    """Draw a sightline at horizontal position x from height z to the observer, with a marker and a label."""
    young = c == C_YOUNG  # young sightlines get a star, old ones a dot
    for lw, al in ((9, 0.07), (5, 0.12), (2.2, 0.25), (0.9, 0.9)):  # a soft glow of four widths
        core = lw < 1  # the thin core line
        ax.plot([x, x], [z, Z1 + 0.42], color=c, lw=1.1 if (core and not young) else lw, alpha=al, solid_capstyle="round",
                ls=(0, (3, 1.6)) if (core and not young) else "-", zorder=5)  # old sightlines are dashed so they read in black and white
    ax.scatter([x], [z], s=90 if young else 16, marker="*" if young else "o", color=c, edgecolor="white", lw=0.6, zorder=7)  # the marker
    ax.text(x, Z1 + 0.48, text, ha="center", va="bottom", fontsize=8, color=c, linespacing=0.95)  # its label above the panel


def edge_on(fig, gs):
    """Draw the edge-on panel with the image, the birth clouds, the sightlines and the observer arrow into grid gs of fig."""
    ax = fig.add_subplot(gs[1, :])  # the bottom row spans all columns
    ax.imshow(edge_on_image(), extent=[X0, X1, Z0, ZTOP], origin="lower", aspect="auto", interpolation="bilinear", zorder=1)  # the image
    for (x, z) in [(-1.05, 0.0), (3.8, -0.01)]:  # the two places with birth clouds, around the youngest clusters
        for rr, al in ((0.16, 0.25), (0.1, 0.45)):  # an outer and an inner cloud
            ax.add_patch(Circle((x, z), rr, color=GALAXY_DUST, alpha=al, lw=0, zorder=3))  # a dust-colored disk
    ray(ax, -2.85, 0.0, C_YOUNG, "young")  # a young star in the disk
    ray(ax, -1.05, 0.0, C_YOUNG, "youngest")  # the youngest star, inside its birth cloud
    ray(ax, 0.75, 0.03, C_OLD, "old,\nbetween\nclumps")  # an old star between the arm clumps
    ray(ax, 2.6, 0.5, C_OLD, "old,\nnear")  # an old star on the near side of the dust layer
    ray(ax, 4.3, -0.42, C_OLD, "old,\nfar")  # an old star on the far side, seen through the layer
    ax.annotate("", xy=(-4.85, Z1 + 1.2), xytext=(-4.85, Z1 + 0.42), arrowprops=dict(arrowstyle="-|>", color=C_INK, lw=0.8))  # observer arrow
    ax.text(-4.7, Z1 + 1.12, "observer", fontsize=8, color=C_INK, va="center", ha="left")  # its label
    ax.set_xlim(X0, X1)  # horizontal limits
    ax.set_ylim(Z0, ZTOP)  # vertical limits
    ax.set_axis_off()  # no axes
    ax.set_title("(d) Edge-on", pad=1, fontsize=8.5)  # panel title


fig = plt.figure(figsize=(3.4, 2.6))  # one column, compact
gs = fig.add_gridspec(2, 3, left=0.01, right=0.99, top=0.94, bottom=0.01, height_ratios=[1.0, 1.0], wspace=0.04, hspace=0.12)  # the layout
face_on(fig, gs)  # top row: dust, young and old maps
edge_on(fig, gs)  # bottom row: the edge-on illustration
save_fig(fig, NAME, pad=0.02)  # save output/01_galaxy_age.pdf, cropped with a 0.02 in margin
