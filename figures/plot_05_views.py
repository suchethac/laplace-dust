"""Figure 5 (fig:views): the measured attenuation of five views of one TNG50-SKIRT galaxy with the fiducial-model fit.

Galaxy 599865 is shown from five viewing directions, ordered by inclination. The lower panel shows A_lambda against wavelength:
dots are the measured band attenuation (A_corr) in the bands used for the fit, lines are the fitted fiducial-model attenuation
curves. When the file 05_views_thumbnails.npz is present next to the data, a row of V-band thumbnails of the views is drawn
above the panel.
Reads laplace_dust/data/figdata/05_views.json (and, optionally, 05_views_thumbnails.npz).
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))  # the figures/ folder
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # so that common.py is found from any working directory
from common import SHIPPED, load_data, save_fig, style  # noqa: E402

NAME = "05_views"  # figure and data file name
THUMBNAILS = "05_views_thumbnails.npz"  # optional V-band images, one array per view id ("O1" to "O5")
YMAX = 2.4  # top of the attenuation axis
YMIN = -0.06  # the near-IR attenuation is slightly negative in the face-on view
WAVELENGTH_TICKS = [0.15, 0.2, 0.3, 0.5, 1, 2]  # micrometers


def load_thumbnails():
    """Return the thumbnail arrays by view id, or None when the file is not shipped."""
    path = SHIPPED / THUMBNAILS
    if not path.is_file():
        return None  # the thumbnail row is skipped
    with np.load(str(path)) as f:
        return {name: np.array(f[name], dtype=float) for name in f.files}


def draw_thumbnails(fig, gs_top, views, colors, thumbs):
    """Draw one V-band thumbnail per view in a row, framed in the color of that view's attenuation curve."""
    cells = gs_top.subgridspec(1, len(views), wspace=0.06)  # one cell per view
    vmax = max(thumbs[v["id"]].max() for v in views)  # common brightness scale
    for k, v in enumerate(views):
        ax = fig.add_subplot(cells[k])
        image = np.log10(np.clip(thumbs[v["id"]] / vmax, 1e-4, 1))  # V-band image on a log scale
        ax.imshow(image, origin="lower", cmap="gray", vmin=-4, vmax=0, interpolation="nearest")
        ax.set_xticks([])  # no axes numbers on an image
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(colors[k])  # frame in the color of the view
            spine.set_linewidth(1.6)
        label = f"$i$ = {v['inclination_deg']:.0f}°"  # inclination of the view
        twins = [w for w in views if round(w["inclination_deg"]) == round(v["inclination_deg"])]  # views at the same inclination
        if len(twins) > 1:
            sign = "+" if v["observer_dot_Lhat"] > 0 else "−"  # which side of the galaxy spin the observer is on
            label += f"\n{v['id']}, {sign}L"  # tell the twin views apart
        ax.set_xlabel(label, fontsize=8, labelpad=1.5, linespacing=1.05)  # label under the image


def main(show: bool = False) -> str:
    """Draw the figure from the shipped data and return the path of the PDF."""
    style(legend=7.0, lw=1.0, size=9.0, legend_boost=0.0)  # the paper's style
    plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8})  # small text
    d = load_data(NAME)  # per-view bands and fitted attenuation curves
    views = sorted(d["views"], key=lambda v: (v["inclination_deg"], v["id"]))  # increasing inclination
    colors = plt.cm.YlGnBu(np.linspace(0.4, 1.0, len(views)))  # one color per view, darker for more inclined
    lam = np.asarray(d["wavelength_um"])  # wavelength grid of the fitted attenuation curves
    thumbs = load_thumbnails()  # None when the images are not shipped
    if thumbs is None:
        fig = plt.figure(figsize=(3.6, 2.35))  # attenuation panel only
        gs = fig.add_gridspec(1, 1, left=0.155, right=0.985, top=0.985, bottom=0.17)
        ax = fig.add_subplot(gs[0])
    else:
        fig = plt.figure(figsize=(3.6, 2.95))  # thumbnails above the attenuation panel
        gs = fig.add_gridspec(2, 1, height_ratios=[0.62, 2.0], hspace=0.30, left=0.155, right=0.985, top=0.985, bottom=0.14)
        draw_thumbnails(fig, gs[0], views, colors, thumbs)
        ax = fig.add_subplot(gs[1])
    for k, v in enumerate(views):
        ax.plot(lam, v["A_model"], "-", color=colors[k], lw=1.0)  # fitted attenuation curve of this view
        for band in v["bands"]:
            if band["fitted"]:
                ax.plot(band["pivot_A"] / 1e4, band["A"], "o", ms=3.0, color=colors[k], mfc=colors[k], mew=0.7,
                        zorder=3)  # measured attenuation in a band used for the fit
    ax.set_xscale("log")  # wavelength on a log axis
    ax.set_xlim(0.13, 2.5)
    ax.set_ylim(YMIN, YMAX)
    ax.set_xticks(WAVELENGTH_TICKS)
    ax.set_xticklabels([f"{t:g}" for t in WAVELENGTH_TICKS])  # plain numbers
    ax.minorticks_on()
    ax.tick_params(which="minor", axis="x", labelbottom=False)  # no numbers on minor ticks
    ax.set_xlabel(r"wavelength [$\mu$m]", labelpad=1)
    ax.set_ylabel(r"$A_\lambda$ [mag]", labelpad=2)
    handles = [  # lines are the model, dots are the measurement
        Line2D([], [], ls="-", color="0.25", lw=1.0, label="fiducial"),
        Line2D([], [], marker="o", ls="", color="0.3", ms=3.0, label=r"TNG50-SKIRT, $A_{\rm corr}$"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=8, handlelength=1.6, handletextpad=0.4, labelspacing=0.2,
              borderaxespad=0.3)
    return save_fig(fig, NAME, show)


if __name__ == "__main__":
    main()
