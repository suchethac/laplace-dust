"""Figure 07: the shape-only scattering index eta per TNG50-SKIRT image against inclination, for the dust-attenuated images, with
the WD01 grains (points, the model line and its prior band) and the THEMIS grains (one line), and the range for an unknown inclination."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory

from common import FONT, PALETTE, grid, load_data, save_fig_exact, style

style(legend=FONT["legend"], lw=1.2, size=FONT["tick"], legend_boost=0)
INK, REF = PALETTE["ink"], PALETTE["ref"]
SSFR_BINS = ("low", "mid", "high")  # sSFR tertiles, low to high
SSFR_SHADE = dict(zip(SSFR_BINS, (PALETTE["grey"], PALETTE["ref"], PALETTE["ink"])))  # grey to black, low to high
SSFR_MARK = {"low": "o", "mid": "s", "high": "^"}
SSFR_DASH = {"low": (0, (4, 2)), "mid": (0, (1, 1.5, 4, 1.5)), "high": (0, (1, 1.2))}  # per-tertile line dashes
THEMIS_LS = (0, (8, 2.5))  # THEMIS line: long dashes
GREY_LINE = "#2b2b2b"
TICK, LEG, LAB = FONT["tick"], FONT["legend"], FONT["label"]
BAND_ALPHA = 0.6  # the prior band
BAR_X = 3.0  # the flat range bar inside the axes, at the face-on edge
PRIOR_BAND, PRIOR_LINE = PALETTE["model_pale"], PALETTE["model"]  # the WD01 model line and its band
AVG_WD01 = dict(marker="o", ms=5.5, mfc=PRIOR_LINE, mec="white", mew=0.8)  # WD01 orientation average: filled
AVG_THEMIS = dict(marker="o", ms=5.5, mfc="white", mec=PALETTE["data_single"], mew=1.2)  # THEMIS orientation average: open
LEGEND_H, LEGEND_GAP, LEGEND_BLOCK = 2.75, 0.36, 0.78  # figure height, second legend top, legends' height above the axes [in]

d = load_data("07_tng50_skirt")


def fmt(x):
    """Two-decimal number with a true minus sign."""
    return f"{x:.2f}".replace("-", "\u2212")


def bin_medians(ax, rows):
    """Median and 16-84% of eta in the inclination bins (open diamonds)."""
    for lo, hi, s in rows:
        hi = min(hi, 90)
        xc = 0.5 * (lo + hi)
        ax.errorbar(xc, s["median"], yerr=[[s["median"] - s["p16"]], [s["p84"] - s["median"]]], xerr=[[xc - lo], [hi - xc]],
                    fmt="D", color=INK, ms=6.5, mfc="white", mec=INK, mew=1.1, elinewidth=0.9, capsize=2, zorder=8)


def panel_shape(c, key):
    """Shape-only eta per image against inclination: the points and the per-tertile lines for d[key], the WD01 line with its
    prior band, the THEMIS line (for WD01 points) and the flat range as a bar beside the orientation averages."""
    grid(c)
    S, W = d[key], d["shape_mw"]
    c.axhline(1.0, color=REF, lw=0.8, ls="--", zorder=3)
    cg = np.linspace(0.0, 1.0, 200)  # cos i on a fine grid
    ig = np.degrees(np.arccos(cg))  # inclination [deg]
    wline = W["line"]["a"] + W["line"]["b"] * cg  # the WD01 line
    c.fill_between(ig, np.clip(wline + W["band"]["lo"], W["band"]["clip"], None), wline + W["band"]["hi"], color=PRIOR_BAND,
                   alpha=BAND_ALPHA, lw=0, zorder=2)
    c.plot(ig, wline, color=PRIOR_LINE, lw=1.9, zorder=7)
    T = d["shape_themis"]["line"]
    c.plot(ig, T["a"] + T["b"] * cg, color=PALETTE["data_single"], lw=1.4, ls=THEMIS_LS, zorder=5)  # THEMIS: the one grain-change line
    inc = {f"{v['id']}_{v['obs']}": v["inc"] for v in d["views"] if v["dusty"]}
    tert = {f"{v['id']}_{v['obs']}": v["ssfr_tercile"] for v in d["views"] if v["dusty"]}
    for k, e in S["eta"].items():
        t = tert.get(k)
        if t is None:
            continue
        c.plot(inc[k], e, SSFR_MARK[t], ms=3.4, mfc=SSFR_SHADE[t], mec=SSFR_SHADE[t], mew=0.3, ls="", zorder=4, clip_on=False)
    for t in SSFR_BINS:
        L = S["ssfr_lines"][t]["line"]
        if L is None:
            continue
        c.plot(ig, L["a"] + L["b"] * cg, color=SSFR_SHADE[t], ls=SSFR_DASH[t], lw=1.2, zorder=5)
    bin_medians(c, [(e["lo"], e["hi"], e) for e in S["eta_bins"].values()])
    lo, hi = W["flat"]  # the range for an unknown inclination, as a bar inside the axes
    c.plot([BAR_X, BAR_X], [lo, hi], color=REF, alpha=0.45, lw=5.5, solid_capstyle="butt", zorder=6)
    for yc in (lo, hi):  # end caps
        c.plot([BAR_X - 2.0, BAR_X + 2.0], [yc, yc], color=REF, lw=1.3, solid_capstyle="butt", zorder=6)
    for ln, st in ((d["shape_mw"]["line"], AVG_WD01), (d["shape_themis"]["line"], AVG_THEMIS)):
        c.plot(BAR_X, ln["a"] + 0.5 * ln["b"], ls="", zorder=7, **st)  # orientation average: cos i = 1/2 on average
    c.set_xlim(0, 90)
    c.set_ylim(0, 1.9)
    c.set_yticks([0, 0.5, 1, 1.5])
    c.set_xlabel("inclination [deg] (0 = face-on)", fontsize=LAB)
    c.set_ylabel(r"$\eta$", fontsize=13)
    c.tick_params(labelsize=TICK)


def legend_top(fig):
    """The sSFR tertiles above the panel, and the THEMIS and WD01 lines with the prior band below them."""
    SF = d["ssfr_fit"]
    e0, e1 = SF["edges_log_ssfr"]
    labels = {"low": f"< {fmt(e0)}", "mid": f"{fmt(e0)} to {fmt(e1)}", "high": f"> {fmt(e1)}"}
    hs = [Line2D([], [], marker=SSFR_MARK[t], color=SSFR_SHADE[t], ls=SSFR_DASH[t], lw=1.2, ms=3.5, mfc=SSFR_SHADE[t], mec=SSFR_SHADE[t],
                 label=labels[t]) for t in SSFR_BINS]
    W = d["shape_mw"]["line"]
    T = d["shape_themis"]["line"]
    hs += [Line2D([], [], color=PALETTE["data_single"], lw=1.4, ls=THEMIS_LS, label=rf"THEMIS: ${fmt(T['a'])}+{fmt(T['b'])}\cos i$")]
    hs += [(Patch(fc=PRIOR_BAND, alpha=BAND_ALPHA, lw=0), Line2D([], [], color=PRIOR_LINE, lw=1.9))]
    lab = [h.get_label() for h in hs[:-1]] + [rf"WD01: ${fmt(W['a'])}+{fmt(W['b'])}\cos i$, prior band"]
    kw = dict(fontsize=LEG, handlelength=1.4, handletextpad=0.35, labelspacing=0.15, borderaxespad=0.15, frameon=False)
    leg = fig.legend(handles=hs[:3], labels=lab[:3], loc="upper left", bbox_to_anchor=(0.0, 1.0),
                     title=r"$\log(\mathrm{sSFR}/\mathrm{yr}^{-1})$", title_fontsize=LEG, alignment="left",
                     **dict(kw, ncols=3, columnspacing=0.8))
    fig.add_artist(leg)
    fig.legend(handles=hs[3:], labels=lab[3:], loc="upper left", bbox_to_anchor=(0.0, 1.0 - LEGEND_GAP / LEGEND_H),
               **dict(kw, handlelength=2.4))


fig, b = plt.subplots(figsize=(3.35, LEGEND_H))
fig.subplots_adjust(left=0.42 / 3.35, right=0.97, top=(LEGEND_H - LEGEND_BLOCK) / LEGEND_H, bottom=0.6 / LEGEND_H)
panel_shape(b, "shape_mw")
legend_top(fig)
save_fig_exact(fig, "07_tng50_skirt")
