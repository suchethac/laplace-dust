"""Figure 09 (fig:local): the z~0 UV-optical slope and the z~1 slope and bump panels, with the joint-fit model.

(a) z~0: the median log10 S = A_FUV/A_V in eight A_V bins, for the GSWLC catalogue, TNG50-SKIRT images, TNG50 particle columns at
eta = 1, EAGLE-SKIRT and this work (line with a 16-84% band), with the Calzetti et al. (2000) and Salim & Narayanan (2020) relations.
(b, c) z~1: the KC13 stacks against W_Halpha, as slope delta and bump amplitude E_b, with this work (line with a 16-84% band).
The file saves two PDFs: 09_local.pdf (the figure) only; no suffix. Reads laplace_dust/data/figdata/09_local.json.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # so that common.py is found from any working directory
from common import PALETTE, grid, load_data, save_fig, style  # noqa: E402

NAME = "09_local"  # data file and PDF name
PANEL_H = 2.4  # figure height in inches (full width is 7.1 in)
TICK, LABEL, LEGEND = 8, 9, 8  # font sizes in points: tick labels, axis labels, legends

DATA, MODEL, MODEL_PALE = PALETTE["data"], PALETTE["model"], PALETTE["model_pale"]  # observed blue, model crimson, pink band
DATA_LABEL = "KC13 stacks"  # legend text of the observed z~1 points
MODEL_LABEL = "this work, 16-84%"  # legend text of the model line and band
KW = dict(fontsize=8, handlelength=1.6, labelspacing=0.2, borderpad=0.3, handletextpad=0.5, framealpha=0.9, frameon=True,
          edgecolor="none")  # legend style of the z~1 panels
W_ROW_MAX = 90.4  # the youngest model row reaches W = 90.4 A, so the model line stops there


def draw_sav_panel(ax, D):
    """Draw the z~0 panel (a): S against A_V with every source and the two literature relations."""
    R = D["relation"]  # the bin edges and the bin values of every source
    OFF = 0.012  # small x offsets so the TNG50 markers do not overlap

    # GSWLC: the catalogue medians, with the 16-84 spread drawn as bars
    g = D["gswlc_bins"]  # the catalogue bins
    gx = [float(np.log10(np.sqrt(a * b))) for a, b in R["edges8"]]  # log10 of the geometric centre of each A_V bin
    gl = ax.errorbar(gx, g["med"], yerr=g["half_16_84"], fmt="o", ms=3.4, color=PALETTE["ink"], ecolor=PALETTE["ink"],
                     elinewidth=0.8, capsize=1.5, zorder=4)  # black circles
    # TNG50-SKIRT images and TNG50 particle columns: bin medians with galaxy-bootstrap errors (drawn bins only)
    sk = [b for b in R["skirt_bins"] if b["drawn"]]  # the TNG50-SKIRT bins that are drawn
    sl = ax.errorbar([b["logc"] - OFF for b in sk], [b["med"] for b in sk], yerr=[b["boot_std"] for b in sk], fmt="s", ms=3.2,
                     color=DATA, ecolor=DATA, elinewidth=0.7, capsize=1.2, zorder=5)  # blue squares
    pa = [b for b in R["particle_bins"] if b["drawn"]]  # the particle bins that are drawn
    pl = ax.errorbar([b["logc"] + OFF for b in pa], [b["med"] for b in pa], yerr=[b["boot_std"] for b in pa], fmt="^", ms=3.4,
                     color=PALETTE["accent"], ecolor=PALETTE["accent"], elinewidth=0.7, capsize=1.2, zorder=5, mfc="white")  # open orange triangles
    # this work: the model bins as a line, with the band between their lower and upper values
    M = R["model_bins"]  # the model bins
    ml, = ax.plot([m["logc"] for m in M], [m["med"] for m in M], "-", color=MODEL, lw=1.6, zorder=6)  # model line
    if any(m["hi"] > m["lo"] for m in M):  # draw the band only where it has width
        ax.fill_between([m["logc"] for m in M], [m["lo"] for m in M], [m["hi"] for m in M], color=MODEL_PALE, lw=0, zorder=1)  # pink band
    # EAGLE-SKIRT: its own digitised bin medians, as a dashed grey line
    E = R["eagle_points"]  # the digitised points
    el, = ax.plot(E["logAV"], E["logS"], "--", color=PALETTE["ref"], lw=1.2, zorder=3)

    # the two literature relations: Calzetti et al. (2000) as a flat level, Salim & Narayanan (2020) as a straight line
    Lt = D["literature"]  # the literature values
    extra = []  # (handle, legend text) of the literature lines
    xs = np.linspace(-1.08, 0.36, 50)  # x values across the panel (clipped by the axes)
    extra.append((ax.plot(xs, np.full_like(xs, Lt["calzetti"]["logS"]), ":", color="#8c510a", lw=1.4, zorder=2)[0],
                  "Calzetti+00 curve"))  # dotted brown level
    lo, hi = np.log10(Lt["sn20"]["AV_range_drawn"])  # the A_V range where the relation is drawn
    xr = np.linspace(lo, hi, 50)  # x values over that range
    extra.append((ax.plot(xr, Lt["sn20"]["a"] + Lt["sn20"]["b"] * xr, "-.", color=PALETTE["ink"], lw=1.1, zorder=3)[0],
                  "Salim & Narayanan (2020)"))  # dash-dot black line

    ax.set_xlim(np.log10(0.12), np.log10(2.0))  # the x range covers the drawn data
    ax.set_ylim(-0.02, 1.06)  # the y range covers the drawn data
    ax.set_xlabel(r"$\log_{10} A_V$")  # x axis label
    ax.set_ylabel(r"median $\log_{10} S$,  $S = A_{\rm FUV}/A_V$")  # y axis label
    ax.grid(True, color=PALETTE["grid"], lw=0.5)  # light grid behind the data
    ax.set_axisbelow(True)  # grid under the data
    handles = [gl, sl, pl, ml, el] + [h for h, _ in extra]  # all handles, the three data markers first
    labels = ["GSWLC $z\\sim0$", "TNG50-SKIRT images", r"TNG50 particle columns, $\eta=1$", "this work",
              "EAGLE-SKIRT (T20)"] + [t for _, t in extra]  # the matching legend texts
    kw = dict(frameon=False, fontsize=8, handlelength=1.8, labelspacing=0.2, handletextpad=0.4, borderaxespad=0.3)  # legend style
    l1 = ax.legend(handles[:3], labels[:3], loc="lower left", **kw)  # data markers in the empty lower left corner
    ax.add_artist(l1)  # keep this legend when the second one is added
    ax.legend(handles[3:], labels[3:], loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.85,
              **{k: v for k, v in kw.items() if k != "frameon"})  # lines in the upper right, on a white box


def draw_kc_panels(axes, z):
    """Draw the z~1 panels (b, c): the slope delta and the bump amplitude E_b against W_Halpha. z is the z1 block of the joint data."""
    W, W_grid = z["W"], z["W_grid"]  # the stack widths and the model grid
    spec = [("delta", "delta_err", "delta_best", "delta_lo", "delta_hi", r"slope $\delta$", "(b) $z\\sim1$"),
            ("Eb", "Eb_err", "Eb_best", "Eb_lo", "Eb_hi", r"bump amplitude $E_b$", "(c) $z\\sim1$")]  # the two panels
    for k, (a, (y, e, best, lo, hi, ylab, title)) in enumerate(zip(axes, spec)):  # one pass per panel
        grid(a)  # light grid
        # observed stacks with 1-sigma error bars (blue filled circles)
        d_handle = a.errorbar(W, z[y], yerr=z[e], fmt="o", ms=3.2, color=DATA, mfc=DATA, mec=DATA, ecolor=DATA, elinewidth=0.7,
                              capsize=1.5, capthick=0.7, zorder=4, label=DATA_LABEL)
        mk = np.asarray(W_grid) <= W_ROW_MAX  # keep the model only where its star formation rows reach
        cen = z[best.replace("_best", "_med")] if best.replace("_best", "_med") in z else z[best]  # median of the model draws when present
        cen = np.asarray(cen)[mk]  # the model centre line over the drawn range
        lo_v, hi_v = np.asarray(z[lo])[mk], np.asarray(z[hi])[mk]  # the lower and upper band values
        x = np.asarray(W_grid)[mk]  # the model's W values
        band = a.fill_between(x, lo_v, hi_v, color=MODEL_PALE, lw=0, alpha=0.85, zorder=2)  # pink 16-84% band
        line, = a.plot(x, cen, color=MODEL, lw=1.5, zorder=3)  # crimson model line
        m_handle, m_label = (band, line), MODEL_LABEL  # the handle and text for the legend
        a.set_xlabel(r"$W_{\mathrm{H}\alpha}$ (Å)")  # x axis label in angstroms
        a.set_ylabel(ylab)  # y axis label of this panel
        a.set_xlim(0, 145)  # the x range covers all 22 stacks
        a.set_title(title + (": slope" if k == 0 else ": bump"), loc="left", fontsize=9)  # panel title
        if k == 1:  # the bump panel has room in its upper right corner for the legend
            a.legend([d_handle, m_handle], [DATA_LABEL, m_label], loc="upper right", **KW)  # data and model entries


if __name__ == "__main__":
    style(legend=LEGEND, lw=1.4)  # the paper's style and line widths
    plt.rcParams.update({"xtick.labelsize": TICK, "ytick.labelsize": TICK, "legend.fontsize": LEGEND,
                         "axes.labelsize": LABEL, "font.size": TICK})  # font sizes of the printed figure
    d = load_data(NAME)  # the shipped data: the joint-fit block and the S-A_V block
    J = d["fig_local_joint"]  # the observed points and the joint-fit model of the z~1 stacks
    D = d["fig_sav_sources"]  # the z~0 relation of every source
    fig, ax = plt.subplots(1, 3, figsize=(7.1, PANEL_H), constrained_layout=True,
                           gridspec_kw=dict(width_ratios=[1.25, 1, 1]))  # three panels side by side, the first one wider
    draw_sav_panel(ax[0], D)  # panel (a) on the left
    ax[0].set_title(r"(a) $z\sim0$: UV-optical slope", loc="left", fontsize=9)  # its title
    draw_kc_panels(ax[1:], J["z1"])  # panels (b) and (c) on the right
    save_fig(fig, NAME, pad=0.02)  # save the PDF cropped to the content
