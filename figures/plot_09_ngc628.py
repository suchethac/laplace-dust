"""Figure 09: CIGALE fits of NGC 628 with the Laplace dust model and with the modified Calzetti form. (a) Photometry of
22 bands (black), the best-fit SEDs without nebular emission (Laplace dust model solid blue, modified Calzetti dashed
orange) and the residuals below them, with a color image of the galaxy in the corner. (b) The attenuation curves,
A_lambda in magnitudes from 0.1 to 1 micron, with their 16-84% ranges as bands; a corner triangle of the stellar mass, the
SFR over 100 Myr and A_V of the posteriors of both fits sits in the upper right of (b)."""
import base64
import io

import matplotlib
import matplotlib.patheffects
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import label as regions

from common import load_data, save_fig_exact

D = load_data("09_ngc628")
STYLE = {"laplace": ("#08306b", "-", "#9ecae1"), "calzetti": ("#e6550d", "--", "#fdd0a2")}  # color, line style, band
LABEL = {"laplace": "Laplace dust", "calzetti": "modified Calzetti"}
CORNER_LABEL = ("$\\log M_*$\n[M$_\\odot$]", "$\\log$ SFR\n[M$_\\odot$/yr]", "$A_V$\n[mag]")
TICKS = ([9.8, 9.9, 10], [0, 0.05, 0.1], [0.1, 0.15, 0.2])
TICK_LABELS = (["9.8", "9.9", "10"], ["0", "", "0.1"], ["0.1", "", "0.2"])  # middle ticks unlabelled: no room
BINS = 40
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.direction": "in", "ytick.direction": "in",
                     "axes.grid": True, "grid.alpha": 0.25, "pdf.fonttype": 42})


def galaxy_image(ax):
    """Colour cutout of NGC 628, 10 arcmin on a side, north up and east left; 2 arcmin scale bar."""
    png = Image.open(io.BytesIO(base64.b64decode(D["image_png"])))
    image = (np.asarray(png) / 255) ** 0.7  # brightened for the small inset
    start, end, row = 25, 25 + 2 / (1.2 / 60), len(image) - 35  # pixels: 1.2 arcsec per pixel
    inset = ax.inset_axes([0.5, 0.025, 0.47, 0.42])
    inset.set_anchor("SE")
    inset.imshow(image, interpolation="antialiased")
    inset.grid(False)
    inset.set(xticks=[], yticks=[])
    halo = [matplotlib.patheffects.withStroke(linewidth=2, foreground="k")]
    inset.plot([start, end], [row, row], color="w", lw=1.4, path_effects=halo)
    inset.text((start + end) / 2, row - 10, "2'", color="w", ha="center", va="bottom", fontsize=8, path_effects=halo)


def sed_panel(sed_ax, res_ax):
    """Panel (a): the photometry, the two SEDs and the residuals of the models in each band."""
    um, flux, error = D["um"], D["flux"], D["error"]
    offsets = {"laplace": 0.97, "calzetti": 1.03}
    for name in LABEL:
        color, ls, _ = STYLE[name]
        sed_ax.plot(D["sed"][name]["wavelength_nm"] / 1e3, D["sed"][name]["Fnu"], color=color, ls=ls,
                    lw=0.8 if name == "laplace" else 0.6, label=LABEL[name])
        model = D["model"][name]
        res_ax.errorbar(um * offsets[name], (flux - model) / flux, error / flux, fmt="o" if name == "laplace" else "s",
                        color=color, mfc=color if name == "laplace" else "w", ms=2.8, lw=0.6)
    sed_ax.errorbar(um, flux, error, fmt="o", color="k", ms=2.8, lw=0.8, zorder=5, label="NGC 628")
    sed_ax.set(xscale="log", yscale="log", xlim=(0.0912, 700), ylim=(0.4, 3e6), ylabel=r"$S_\nu$ [mJy]")
    sed_ax.legend(loc="upper left", bbox_to_anchor=(0, 0.91), frameon=False, borderaxespad=0.2, handlelength=1.4, handletextpad=0.5)
    sed_ax.set_ylim(10, 1e6)  # five decades; the far-UV drop of the models runs off the bottom
    galaxy_image(sed_ax)
    res_ax.axhline(0, color="k", lw=0.6)
    res_ax.set(ylim=(-0.5, 0.5), ylabel=r"$\Delta S_\nu/S_\nu$", xlabel=r"wavelength [$\mu$m]")


def curve_panel(curve_ax):
    """Panel (b): A_lambda/A_V of both fits with their 16-84% ranges, linear in A_lambda/A_V, 0.1 to 1 micron."""
    C = D["curves"]
    for name in LABEL:
        color, ls, band = STYLE[name]
        low, median, high = C[name]["p16"], C[name]["p50"], C[name]["p84"]
        curve_ax.fill_between(C["wavelength_um"], low, high, color=band, alpha=0.7, lw=0)
        curve_ax.plot(C["wavelength_um"], median, color=color, ls=ls, lw=1.2, label=LABEL[name])
    curve_ax.set(xscale="log", xlim=(0.0912, 2.0), xlabel=r"wavelength [$\mu$m]", ylabel=r"$A_\lambda$ [mag]")
    curve_ax.set_ylim(0, 5.0)
    curve_ax.set_xticks([0.1, 0.2, 0.5, 1, 2], ["0.1", "0.2", "0.5", "1", "2"])
    curve_ax.set_xlim(0.1, 1)
    curve_ax.set_xticks([0.1, 0.2, 0.3, 0.5, 1], ["0.1", "0.2", "0.3", "0.5", "1"])
    curve_ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def corner(panel):
    """Lower triangle of the posteriors: the smoothed histograms as drawn, with contours of 68% and 95% of the weight."""
    lim = D["corner"]["limits"]
    for i in range(3):
        for j in range(i + 1):
            a = panel(i, j)
            a.grid(False)
            for name in LABEL:
                color, ls, band = STYLE[name]
                if i == j:
                    hist = D["corner"]["hist1"][name][i]
                    edges = np.linspace(*lim[i], BINS + 1)
                    a.plot((edges[:-1] + edges[1:]) / 2, hist / hist.max(), color=color, ls=ls, lw=0.9)
                    continue
                hist = D["corner"]["hist2"][name][f"{j}{i}"]  # keys: column, then row
                ranked = np.sort(hist.ravel())[::-1]
                l95, l68 = (ranked[np.searchsorted(np.cumsum(ranked), p * ranked.sum())] for p in (0.95, 0.68))
                x = (np.linspace(*lim[j], BINS + 1)[:-1] + np.linspace(*lim[j], BINS + 1)[1:]) / 2
                y = (np.linspace(*lim[i], BINS + 1)[:-1] + np.linspace(*lim[i], BINS + 1)[1:]) / 2
                if name == "laplace":
                    a.contourf(x, y, largest_region(hist, l68), levels=[l68, hist.max()], colors=[band])
                for level in (l95, l68):
                    a.contour(x, y, largest_region(hist, level), levels=[level], colors=color, linestyles=ls, linewidths=0.8)
            a.set_xlim(lim[j])
            a.set_ylim((0, 1.12) if i == j else lim[i])
            a.set_xticks(TICKS[j], TICK_LABELS[j])
            if i != j:
                a.set_yticks(TICKS[i], TICK_LABELS[i])
            a.tick_params(labelsize=8, length=2, pad=1, labelbottom=i == 2, labelleft=j == 0 and i > 0)
            if i == j:
                a.set_yticks([])
            if i == 2:
                a.set_xlabel(CORNER_LABEL[j], fontsize=8, labelpad=1)
                a.tick_params(axis="x", labelrotation=0)
            if j == 0 and i > 0:
                a.set_ylabel(CORNER_LABEL[i], fontsize=8, labelpad=1)


def largest_region(hist, level):
    """hist with the regions above level, other than the largest, set to zero (no detached contour islands)."""
    labels, _ = regions(hist >= level)
    largest = np.bincount(labels.ravel())[1:].argmax() + 1
    return np.where((labels > 0) & (labels != largest), 0, hist)


fig = plt.figure(figsize=(7.1, 3.0), layout="constrained")
top, bottom = fig.subfigures(1, 2, width_ratios=[1, 1.25])
sed_ax, res_ax = top.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [2.6, 1]})
curve_ax = bottom.subplots()
sed_panel(sed_ax, res_ax)
curve_panel(curve_ax)
for ax, text in ((sed_ax, "(a)"), (curve_ax, "(b)")):
    ax.annotate(text, (0, 1), (4, -4), xycoords="axes fraction", textcoords="offset points", va="top")
fig.canvas.draw()
fig.set_layout_engine("none")
box = curve_ax.get_window_extent()
size = 0.58  # inches per corner panel
w, h = size * fig.dpi / box.width, size * fig.dpi / box.height  # in axes fractions of (b)
dx, dy = 0.04 * fig.dpi / box.width, 0.04 * fig.dpi / box.height  # equal offsets from the frame, 0.04 in


def panel(i, j):
    return curve_ax.inset_axes([1 - dx - (3 - j) * w, 1 - dy - (i + 1) * h, w, h])


corner(panel)
save_fig_exact(fig, "09_ngc628")
