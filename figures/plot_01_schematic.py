"""Figure 1 (fig:schematic): where the dust and the stars of different ages sit in a galaxy.

Panel (a) is the dust optical depth across a simulated galaxy; the two lower panels show the light of young and of old stars.
Reads laplace_dust/data/figdata/01_schematic.json.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm

HERE = os.path.dirname(os.path.abspath(__file__))  # the figures/ folder
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # so that common.py is found from any working directory
from common import load_data, save_fig, style  # noqa: E402

NAME = "01_schematic"  # figure and data file name
C_YOUNG = "#2563eb"  # blue for young stars
C_OLD = "#dc2626"  # red for old stars
STRETCH_YOUNG = 30  # how strongly the young image is stretched to show faint light
STRETCH_OLD = 15  # the same for the old image


def stretch(img, strength):
    """Brighten faint light of an image so that its structure shows (the image is scaled to its maximum)."""
    return np.arcsinh(strength * img / img.max()) / np.arcsinh(strength)


def main(show: bool = False) -> str:
    """Draw the figure from the shipped data and return the path of the PDF."""
    style(size=9)  # the paper's font sizes
    d = load_data(NAME)  # images and labels
    fig = plt.figure(figsize=(3.4, 3.55))  # one-column figure
    # one image on top, two below
    gs = fig.add_gridspec(2, 4, left=0.0, right=1.0, top=0.95, bottom=0.0, wspace=0.04, hspace=0.12)
    # (a) dust optical depth, gray scale, darker where there is more dust
    ax = fig.add_subplot(gs[0, 1:3])  # top row, centered
    ax.imshow(d["tau_d"], cmap="Greys", norm=PowerNorm(0.5, vmin=0, vmax=d["tau_d_vmax"]), origin="lower")  # dust map
    ax.set_axis_off()
    ax.set_title("(a) Optical depth across a galaxy", pad=3)
    # (b), (c) young and old stars, each in its own color: image, title, color, stretch
    panels = [
        (d["young"], d["young_label"], C_YOUNG, STRETCH_YOUNG),
        (d["old"], d["old_label"], C_OLD, STRETCH_OLD),
    ]
    for j, (img, label, color, strength) in enumerate(panels):
        ax = fig.add_subplot(gs[1, 2 * j:2 * j + 2])  # left or right half of the bottom row
        cmap = LinearSegmentedColormap.from_list("s", ["white", color, "#0b0b0b"])  # white to the star color to black
        ax.imshow(stretch(img, strength), cmap=cmap, vmin=0, vmax=1.05, origin="lower")  # light of this stellar population
        ax.set_axis_off()
        ax.set_title(label, color=color, pad=3)  # title in the same color as the light
    return save_fig(fig, NAME, show)


if __name__ == "__main__":
    main()
