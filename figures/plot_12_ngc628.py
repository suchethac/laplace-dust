"""Figure 12: CIGALE fits of NGC 628 with the Laplace dust model and with the modified Calzetti form. (a) Photometry of
22 bands (points), the best-fit SEDs without nebular emission (Laplace dust model solid, modified Calzetti dashed) and
the residuals below them, with a color image of the galaxy in the corner. (b) The attenuation curves as A_lambda in
magnitudes from 0.1 to 1 micron, with their 16-84% ranges as bands; a corner triangle of the posteriors of stellar mass,
the SFR over 100 Myr and A_V of both fits sits in the upper right of (b)."""
import base64
import io

import matplotlib
import matplotlib.patheffects
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from common import FONT, PALETTE, load_data, panel_letter, save_fig_exact, style

D = load_data("12_ngc628")
STYLE = {"laplace": (PALETTE["model"], "-", PALETTE["model_pale"]),
         "calzetti": (PALETTE["data2"], "--", PALETTE["data2"])}  # color, line style, band
BAND_ALPHA = {"laplace": 0.9, "calzetti": 0.18}
LW = {"sed": {"laplace": 1.1, "calzetti": 0.7}, "curve": {"laplace": 1.6, "calzetti": 1.2}, "corner": {"laplace": 1.1, "calzetti": 0.9}}
DASH = (0, (3, 1.5))  # dashes of the corner panels, short enough for their size
LEGEND = {"laplace": "Laplace dust model", "calzetti": "modified Calzetti"}
# two ticks per corner axis, and labels without units (the caption states them)
AXES = (([9.8, 10], ["9.8", "10"], "$\\log M_*$"), ([0, 0.1], ["0", "0.1"], "$\\log$ SFR"), ([0.1, 0.2], ["0.1", "0.2"], "$A_V$"))
BINS, SMOOTH = 40, 3.0  # histogram bins per axis; Gaussian smoothing in bins, as printed
style()  # the paper's style: STIX, text >= 10 pt


def galaxy_image(ax):
    """Color cutout of NGC 628, 10 arcmin on a side, north up and east left, with a 2 arcmin scale bar."""
    image = (np.asarray(Image.open(io.BytesIO(base64.b64decode(D["image_png"])))) / 255) ** 0.7  # brightened for the inset
    start, end, row = 25, 25 + 2 / (1.2 / 60), len(image) - 35  # pixels; 1.2 arcsec per pixel
    inset = ax.inset_axes([0.5, 0.025, 0.47, 0.42])
    inset.set_anchor("SE")
    inset.imshow(image, interpolation="antialiased")
    inset.grid(False)
    inset.set(xticks=[], yticks=[])
    halo = [matplotlib.patheffects.withStroke(linewidth=2, foreground="k")]
    inset.plot([start, end], [row, row], color="w", lw=1.4, path_effects=halo)
    inset.text((start + end) / 2, row - 10, "2'", color="w", ha="center", va="bottom", fontsize=FONT["annot"], path_effects=halo)


def sed_panel(sed_ax, res_ax):
    """Panel (a): the photometry, the two SEDs and the residuals (data minus model, over data) in each band."""
    um, flux, error = D["um"], D["flux"], D["error"]
    offsets = {"laplace": 0.97, "calzetti": 1.03}
    for name in LEGEND:
        color, ls, _ = STYLE[name]
        sed_ax.plot(D["sed"][name]["wavelength_nm"] / 1e3, D["sed"][name]["Fnu"], color=color, ls=ls,
                    lw=LW["sed"][name], label=LEGEND[name])
        model = D["model"][name]
        res_ax.errorbar(um * offsets[name], (flux - model) / flux, error / flux, fmt="o" if name == "laplace" else "s",
                        color=color, mfc=color if name == "laplace" else "w", ms=3.4 if name == "laplace" else 2.8, lw=0.6,
                        mew=1.0 if name == "laplace" else 1.3)
    sed_ax.errorbar(um, flux, error, fmt="o", color=PALETTE["data"], ls="none", ms=2.8, elinewidth=0.8, zorder=5, label="NGC 628")
    sed_ax.set(xscale="log", yscale="log", xlim=(0.0912, 700), ylim=(10, 3e6), ylabel=r"$S_\nu$ [mJy]")
    sed_ax.legend(loc="upper left", bbox_to_anchor=(0, 0.91), frameon=False, borderaxespad=0.2, handlelength=1.4,
                  handletextpad=0.5, labelspacing=0.3)
    galaxy_image(sed_ax)
    res_ax.axhline(0, color="k", lw=0.6)
    res_ax.set(ylim=(-0.5, 0.5), ylabel=r"$\Delta S_\nu/S_\nu$", xlabel=r"wavelength [$\mu$m]")


def curve_panel(curve_ax):
    """Panel (b): A_lambda in magnitudes of both fits with their 16-84% ranges, linear, from 0.1 to 1 micron."""
    C = D["curves"]
    for name in LEGEND:
        color, ls, band = STYLE[name]
        curve_ax.fill_between(C["wavelength_um"], C[name]["p16"], C[name]["p84"], color=band, alpha=BAND_ALPHA[name], lw=0)
        curve_ax.plot(C["wavelength_um"], C[name]["p50"], color=color, ls=ls, lw=LW["curve"][name])
    curve_ax.set(xscale="log", xlim=(0.1, 1), xlabel=r"wavelength [$\mu$m]", ylabel=r"$A_\lambda$ [mag]", ylim=(0, 5.0))
    curve_ax.set_xticks([0.1, 0.2, 0.3, 0.5, 1], ["0.1", "0.2", "0.3", "0.5", "1"])
    curve_ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def largest_region(hist, level):
    """hist with the regions above level, other than the largest, set to zero (no detached contour islands)."""
    from scipy.ndimage import label as regions
    labels, _ = regions(hist >= level)
    largest = np.bincount(labels.ravel())[1:].argmax() + 1
    return np.where((labels > 0) & (labels != largest), 0, hist)


def corner(panel):
    """Lower triangle of the posteriors: smoothed histograms as drawn, with contours of 68% and 95% of the weight."""
    lim = D["corner"]["limits"]
    for i in range(3):
        for j in range(i + 1):
            a = panel(i, j)
            a.grid(False)
            for name in LEGEND:
                color, ls, _ = STYLE[name]
                ls, lw = DASH if ls == "--" else ls, LW["corner"][name]
                order = 3 if name == "laplace" else 2
                if i == j:
                    hist = D["corner"]["hist1"][name][i]
                    edges = np.linspace(*lim[i], BINS + 1)
                    a.plot((edges[:-1] + edges[1:]) / 2, hist / hist.max(), color=color, ls=ls, lw=lw, zorder=order)
                    continue
                hist = D["corner"]["hist2"][name][f"{j}{i}"]  # keys: column, then row
                ranked = np.sort(hist.ravel())[::-1]
                l95, l68 = (ranked[np.searchsorted(np.cumsum(ranked), p * ranked.sum())] for p in (0.95, 0.68))
                ex, ey = np.linspace(*lim[j], BINS + 1), np.linspace(*lim[i], BINS + 1)
                x, y = (ex[:-1] + ex[1:]) / 2, (ey[:-1] + ey[1:]) / 2
                if name == "laplace":
                    a.contourf(x, y, largest_region(hist, l68), levels=[l68, hist.max()], colors=[color], alpha=0.35)
                for level in (l95, l68):
                    a.contour(x, y, largest_region(hist, level), levels=[level], colors=color, linestyles=[ls],
                              linewidths=lw, zorder=order)
            a.set_xlim(lim[j])
            a.set_ylim((0, 1.12) if i == j else lim[i])
            a.minorticks_off()
            a.set_xticks(*AXES[j][:2])
            if i != j:
                a.set_yticks(*AXES[i][:2])
            a.tick_params(labelsize=FONT["tick"], length=2, pad=1, labelbottom=i == 2, labelleft=j == 0 and i > 0)
            if i == j:
                a.set_yticks([])
            if i == 2:
                a.set_xlabel(AXES[j][2], fontsize=FONT["tick"], labelpad=1)
                a.tick_params(axis="x", labelrotation=0)
            if j == 0 and i > 0:
                a.set_ylabel(AXES[i][2], fontsize=FONT["tick"], labelpad=1)


fig = plt.figure(figsize=(0.95 * 7.1, 3.3), layout="constrained")
top, bottom = fig.subfigures(1, 2, width_ratios=[1.04, 0.96])
sed_ax, res_ax = top.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [2.6, 1]})
curve_ax = bottom.subplots()
sed_panel(sed_ax, res_ax)
curve_panel(curve_ax)
panel_letter(sed_ax, "a")
panel_letter(curve_ax, "b")
fig.canvas.draw()
fig.set_layout_engine("none")
sed, res = sed_ax.get_position(), res_ax.get_position()
low = res.y1 + 0.04 / fig.get_figheight()  # 0.04 in between the SED and the residuals
sed_ax.set_position([sed.x0, low, sed.width, sed.y1 - low])
res_ax.set_yticks([-0.5, 0, 0.5], ["\u22120.5", "0.0", ""])  # the top label would touch the SED panel
box = curve_ax.get_window_extent()
size = 0.58  # inches per corner panel
w, h = size * fig.dpi / box.width, size * fig.dpi / box.height  # in axes fractions of (b)
dx, dy = 0.04 * fig.dpi / box.width, 0.04 * fig.dpi / box.height  # equal offsets from the frame, 0.04 in


def panel(i, j):
    return curve_ax.inset_axes([1 - dx - (3 - j) * w, 1 - dy - (i + 1) * h, w, h])


corner(panel)
save_fig_exact(fig, "12_ngc628")
