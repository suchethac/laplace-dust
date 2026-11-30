"""Figure 04 (fig:tng50_skirt, fig:tng50_skirt_residuals): the scattering index and the band residuals of the TNG50-SKIRT images.

Two PDFs are written (both named in the paper's figure list):
  04_tng50_skirt            (main text, one column): the best scattering index eta of each dusty image against the inclination,
                            with the shape-only fit to the Weingartner and Draine 2001 (WD01) grains as a band and a line, the
                            same fit for the THEMIS grains as a line, dashed lines for each sSFR third, and the medians in
                            three inclination bins.
  04_tng50_skirt_residuals  (appendix, full width): the residual A_pred - A_corr in each of the 16 bands for the dusty images,
                            for eta = 1 (not drawn), eta(i) and the best eta of each image.
Reads laplace_dust/data/figdata/04_tng50_skirt.json.
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # so that common.py is found from any working directory
from common import PALETTE, load_data, save_fig_exact, style, grid  # noqa: E402

NAME = "04_tng50_skirt"  # data file and PDF name of the main panel
RESID_NAME = "04_tng50_skirt_residuals"  # PDF name of the appendix panel
style(legend=8, lw=1.2, size=9, legend_boost=0)  # the paper's style
INK, REF = PALETTE["ink"], PALETTE["ref"]  # text ink and the grey of the reference lines
BLUE, BLUE_PALE = PALETTE["data"], PALETTE["data_pale"]  # per-image eta in the appendix panel
CRIMSON = PALETTE["model"]  # eta(i) in the appendix panel
SSFR_BINS = ("low", "mid", "high")  # sSFR thirds, from low to high sSFR
SSFR_SHADE = {"low": "#d55e00", "mid": "#00897b", "high": "#7b3f9e"}  # vermilion, teal, purple: distinct also in greyscale by marker and dash
SSFR_MARK = {"low": "o", "mid": "s", "high": "^"}  # one marker per sSFR third
SSFR_DASH = {"low": (0, (4, 2)), "mid": (0, (1, 1.5, 4, 1.5)), "high": (0, (1, 1.2))}  # one dash pattern per sSFR third
THEMIS_LS = (0, (8, 2.5))  # long dashes for the THEMIS line
GREY_LINE = "#2b2b2b"  # the WD01 and THEMIS lines in the main panel
PRIOR_BAND, PRIOR_LINE = "#8fb8de", "#1f4e8c"  # WD01 prior band (light blue) and its line (dark blue)
BAND_ALPHA = 0.6  # transparency of the WD01 band
BAR_X = 3.0  # inclination of the flat-range bar, at the face-on edge
AVG_WD01 = dict(marker="o", ms=5.5, mfc=PRIOR_LINE, mec="white", mew=0.8)  # WD01 average over inclination: filled
AVG_THEMIS = dict(marker="o", ms=5.5, mfc="white", mec=GREY_LINE, mew=1.2)  # THEMIS average over inclination: open
AV_LIMIT = 0.10  # the dusty images have A_V >= 0.10 mag (used in the data, not here)

d = load_data(NAME)  # the shipped data
bands = list(d["bands"])  # the 16 band names
R = d["resid_dusty"]  # residuals per band, dusty images
YLIM = (-0.40, 0.15)  # the y range of the residual panel; whiskers beyond it get an arrow
RMS = {k: round(R[k]["rms_all_bands"], 3) for k in ("eta_i", "best")}  # rms over the 16 bands, 3 digits, as in the table


def fmt(x):
    """Two-decimal number with a true minus sign."""
    return f"{x:.2f}".replace("-", "−")


def panel_resid(a):
    """Appendix panel: per-band residuals of the dusty images, boxes for eta(i) (crimson) and for the best eta (pale blue)."""
    tick, leg, lab = 8, 8, 9  # font sizes of this panel in points
    grid(a)  # light grid behind the data
    a.axhline(0, color=REF, lw=0.8, ls="--", zorder=1)  # zero residual

    def boxes(key, off, edge, fc, hatch, medc):
        """Box and whisker plot of one case: box 16-84%, whiskers 2.5-97.5%, median line; shifted by off along x."""
        st = [dict(med=R[key][x]["median"], q1=R[key][x]["p16"], q3=R[key][x]["p84"], whislo=R[key][x]["p2_5"], whishi=R[key][x]["p97_5"], fliers=[]) for x in bands]
        a.bxp(st, positions=np.arange(len(bands)) + off, widths=0.26, showfliers=False, patch_artist=True, manage_ticks=False, zorder=3,
              boxprops=dict(facecolor=fc, edgecolor=edge, lw=0.6, hatch=hatch), medianprops=dict(color=medc, lw=1.1),
              whiskerprops=dict(color=edge, lw=0.6), capprops=dict(color=edge, lw=0.6))
        for j, x in enumerate(bands):  # a whisker below the axis gets an arrow at the bottom edge
            if R[key][x]["p2_5"] < YLIM[0]:
                a.annotate("", xy=(j + off, YLIM[0] + 0.004), xytext=(j + off, YLIM[0] + 0.05), zorder=4,
                           arrowprops=dict(arrowstyle="-|>", color=edge, lw=0.6, mutation_scale=4, shrinkA=0, shrinkB=0))

    boxes("eta_i", -0.16, CRIMSON, CRIMSON, None, "white")  # eta(i), left of each band
    boxes("best", 0.16, BLUE, BLUE_PALE, None, BLUE)  # best eta per image, right of each band
    a.set_xticks(range(len(bands))); a.set_xticklabels(bands, rotation=90)  # band names along x, vertical
    a.tick_params(axis="x", which="minor", bottom=False, top=False)  # no minor ticks on x
    a.set_xlim(-0.5, len(bands) - 0.5); a.set_ylim(*YLIM)  # the bands fill the width
    a.set_xlabel("band (increasing wavelength)", fontsize=lab)
    a.set_ylabel(r"$A_{\rm pred}-A_{\rm corr}$ [mag]", fontsize=lab)
    ha = [Patch(fc=CRIMSON, ec=CRIMSON, label=rf"$\eta(i)$ (rms {RMS['eta_i']:.3f} mag)"),  # legend entry for eta(i)
          Patch(fc=BLUE_PALE, ec=BLUE, lw=0.6, label=rf"$\eta$ per image (rms {RMS['best']:.3f} mag)")]  # and for the best eta
    a.legend(handles=ha, loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=leg, ncol=2, columnspacing=1.0, handlelength=1.6,
             handletextpad=0.3, borderpad=0.1, borderaxespad=0.1, frameon=False)  # above the axes, outside the plot
    a.tick_params(labelsize=tick)  # tick label size


def bin_medians(ax, rows):
    """Median and 16-84% range of eta in each inclination bin, as open diamonds with bars."""
    for lo, hi, s in rows:
        hi = min(hi, 90); xc = 0.5 * (lo + hi)  # the bin edges, capped at 90 deg; the bin centre
        ax.errorbar(xc, s["median"], yerr=[[s["median"] - s["p16"]], [s["p84"] - s["median"]]], xerr=[[xc - lo], [hi - xc]],
                    fmt="D", color=INK, ms=6.5, mfc="white", mec=INK, mew=1.1, elinewidth=0.9, capsize=2, zorder=8)


def panel_shape(c):
    """Main panel: eta of each dusty image against inclination, with the WD01 fit and its prior band, the THEMIS fit and the sSFR lines."""
    lab = 10.5  # axis label size in points
    grid(c)  # light grid behind the data
    S, W, T = d["shape_mw"], d["shape_mw"], d["shape_themis"]  # WD01 block (used for points and band), and the THEMIS block
    c.axhline(1.0, color=REF, lw=0.8, ls="--", zorder=3)  # eta = 1 reference
    cg = np.linspace(0.0, 1.0, 200); ig = np.degrees(np.arccos(cg))  # a fine grid in cos i, and the matching inclinations
    wline = W["line"]["a"] + W["line"]["b"] * cg  # the WD01 fit against cos i
    c.fill_between(ig, np.clip(wline + W["band"]["lo"], W["band"]["clip"], None), wline + W["band"]["hi"], color=PRIOR_BAND, alpha=BAND_ALPHA, lw=0, zorder=2)  # the prior band
    c.plot(ig, wline, color=PRIOR_LINE, lw=1.9, zorder=7)  # the WD01 line
    O = T["line"]  # the THEMIS fit
    c.plot(ig, O["a"] + O["b"] * cg, color=GREY_LINE, lw=1.4, ls=THEMIS_LS, zorder=5)  # THEMIS line in long dashes
    inc = {f"{v['id']}_{v['obs']}": v["inc"] for v in d["views"] if v["dusty"]}  # inclination of each dusty image
    tert = {f"{v['id']}_{v['obs']}": v["ssfr_tercile"] for v in d["views"] if v["dusty"]}  # its sSFR third
    for k, e in S["eta"].items():  # one point per image
        t = tert.get(k)  # the sSFR third of this image
        if t is None: continue  # images outside the dusty set are not drawn
        c.plot(inc[k], e, SSFR_MARK[t], ms=3.4, mfc=SSFR_SHADE[t], mec=SSFR_SHADE[t], mew=0.3, ls="", zorder=4, clip_on=False)  # eta = 0 images sit on the axis
    for t in SSFR_BINS:  # one dashed line per sSFR third
        L = S["ssfr_lines"][t]["line"]
        if L is None: continue  # too few galaxies for a line
        c.plot(ig, L["a"] + L["b"] * cg, color=SSFR_SHADE[t], ls=SSFR_DASH[t], lw=1.2, zorder=5)
    bin_medians(c, [(e["lo"], e["hi"], e) for e in S["eta_bins"].values()])  # medians in the inclination bins
    lo, hi = W["flat"]  # the range of eta when the inclination is unknown
    c.plot([BAR_X, BAR_X], [lo, hi], color=REF, alpha=0.45, lw=5.5, solid_capstyle="butt", zorder=6)  # a translucent bar for that range
    for yc in (lo, hi):  # end caps on the bar
        c.plot([BAR_X - 2.0, BAR_X + 2.0], [yc, yc], color=REF, lw=1.3, solid_capstyle="butt", zorder=6)
    for ln, st in ((d["shape_mw"]["line"], AVG_WD01), (d["shape_themis"]["line"], AVG_THEMIS)):  # the average over orientations
        c.plot(BAR_X, ln["a"] + 0.5 * ln["b"], ls="", zorder=7, **st)  # a + b/2: mean cos i is 1/2 over random orientations
    top = 1.9  # the y range (WD01 maximum 1.56, band top 1.81)
    c.set_xlim(0, 90); c.set_ylim(0, top); c.set_yticks([0, 0.5, 1, 1.5])  # inclination from 0 to 90 deg, eta from 0
    c.set_xlabel("inclination [deg] (0 = face-on)", fontsize=lab)
    c.set_ylabel(r"$\eta$", fontsize=13)


def legend_top(fig):
    """The legends above the main panel: the sSFR thirds on the left; the medians, the lines and the averages on the right."""
    leg_size = 7.5  # legend font size in points
    SF = d["ssfr_fit"]; e0, e1 = SF["edges_log_ssfr"]  # the sSFR edges
    labels = {"low": f"< {fmt(e0)}", "mid": f"{fmt(e0)} to {fmt(e1)}", "high": f"> {fmt(e1)}"}  # one label per sSFR third
    hs = [Line2D([], [], marker=SSFR_MARK[t], color=SSFR_SHADE[t], ls=SSFR_DASH[t], lw=1.2, ms=3.5, mfc=SSFR_SHADE[t], mec=SSFR_SHADE[t], label=labels[t]) for t in SSFR_BINS]
    hs += [Line2D([], [], marker="D", ls="", mfc="white", mec=INK, ms=6.5, mew=1.1, label="median in inclination bins")]  # the diamonds
    T = d["shape_themis"]["line"]; W = d["shape_mw"]["line"]  # the two fits, for their labels
    hs += [Line2D([], [], color=GREY_LINE, lw=1.4, ls=THEMIS_LS, label="THEMIS: " + rf"${fmt(T['a'])}+{fmt(T['b'])}\cos i$")]  # THEMIS line
    hs += [(Patch(fc=PRIOR_BAND, alpha=BAND_ALPHA, lw=0), Line2D([], [], color=PRIOR_LINE, lw=1.9))]  # WD01 band and line
    lab = [h.get_label() for h in hs[:-1]] + [rf"WD01: ${fmt(W['a'])}+{fmt(W['b'])}\cos i$, prior band"]  # labels of the handles so far
    for g, st in (("WD01", AVG_WD01), ("THEMIS", AVG_THEMIS)):  # the two orientation averages
        ln = d["shape_mw" if g == "WD01" else "shape_themis"]["line"]
        hs.append(Line2D([], [], ls="", **st)); lab.append(rf"{g} average over $i$: {fmt(ln['a'] + 0.5 * ln['b'])}")
    kw = dict(fontsize=leg_size, handlelength=1.4, handletextpad=0.35, labelspacing=0.15, borderaxespad=0.15, frameon=False)
    leg = fig.legend(handles=hs[:3], labels=lab[:3], loc="outside upper left", title=r"$\log(\mathrm{sSFR}/\mathrm{yr}^{-1})$",
                     title_fontsize=leg_size, alignment="left", **kw)  # left: the sSFR bins under their own title
    fig.add_artist(leg)  # keep the first legend when the second one is added
    fig.legend(handles=hs[3:], labels=lab[3:], loc="outside upper right", **dict(kw, handlelength=2.4))  # right: medians, lines, averages


# appendix panel: full width, 7.1 in
fig, a = plt.subplots(figsize=(7.1, 2.3)); plt.subplots_adjust(left=0.075, right=0.993, top=0.9, bottom=0.27)  # margins as printed
panel_resid(a)  # draw the residuals
save_fig_exact(fig, RESID_NAME)  # save at the figure size

# main panel: one column, 3.35 in wide, 3.0 in high, with a constrained layout that packs the axes against the outside legends
fig, b = plt.subplots(figsize=(3.35, 3.0), layout="constrained")
fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, hspace=0, wspace=0)  # almost no padding
panel_shape(b)  # draw the scattering index against inclination
legend_top(fig)  # the legends above the axes
save_fig_exact(fig, NAME)  # save at the figure size
