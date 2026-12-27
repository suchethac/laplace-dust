"""Figure D3 (fig:tng50_skirt): Shape-only scattering index against inclination for the dust-attenuated TNG50-SKIRT images,
fitted with the WD01 grains of the model.  Circles, squares, and triangles show the low, middle, and high thirds in sSFR (thin
lines: their fits), and diamonds show the medians in inclination bins.  The solid line and band are the fit to all the images,
and the long-dashed line is that for the THEMIS grains.  The gray strip is the range 0.1-1.6 for an unknown inclination, with the
averages over inclination for WD01 (filled) and THEMIS (open); the thin dashed line is eta = 1.
Reads laplace_dust/data/figdata/07_tng50_skirt.json.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory

from common import FONT, PALETTE, grid, load_data, save_fig_exact, style

style(legend=FONT["legend"], lw=1.2, size=FONT["tick"], legend_boost=0)
INK, REF = PALETTE["ink"], PALETTE["ref"]
SSFR_BINS = ("low", "mid", "high")  # sSFR thirds, low to high
SSFR_SHADE = dict(zip(SSFR_BINS, (PALETTE["grey"], PALETTE["ref"], PALETTE["ink"])))  # grey-to-black ramp, low light
SSFR_MARK = {"low": "o", "mid": "s", "high": "^"}
SSFR_DASH = {"low": (0, (4, 2)), "mid": (0, (1, 1.5, 4, 1.5)), "high": (0, (1, 1.2))}  # per-third line dashes
THEMIS_LS = (0, (8, 2.5))  # THEMIS line: long dashes
PRIOR_BAND, PRIOR_LINE = PALETTE["model_pale"], PALETTE["model"]  # WD01 line and band
BAND_ALPHA = 0.6
BAR_X = 3.0  # flat-range bar inside the axes at the face-on edge
AVG_WD01 = dict(marker="o", ms=5.5, mfc=PRIOR_LINE, mec="white", mew=0.8)  # WD01 orientation average: filled
AVG_THEMIS = dict(marker="o", ms=5.5, mfc="white", mec=PALETTE["data_single"], mew=1.2)  # THEMIS orientation average: open
TICK, LEG, LAB = FONT["tick"], FONT["legend"], FONT["label"]  # pt: ticks, legends, axis labels
LEGEND_H, LEGEND_GAP, LEGEND_BLOCK = 3.6, 0.95, 1.55  # figure height (in), second legend top (in below the figure top), legend block (in)
d = load_data("07_tng50_skirt")


def fmt(x):
    """Two-decimal number with a true minus sign."""
    return f"{x:.2f}".replace("-", "−")


def bin_medians(ax, rows):
    """Median and 16-84% of eta in the inclination bins (open diamonds)."""
    for lo, hi, s in rows:
        hi = min(hi, 90)
        xc = 0.5 * (lo + hi)
        ax.errorbar(xc, s["median"], yerr=[[s["median"] - s["p16"]], [s["p84"] - s["median"]]], xerr=[[xc - lo], [hi - xc]],
                    fmt="D", color=INK, ms=6.5, mfc="white", mec=INK, mew=1.1, elinewidth=0.9, capsize=2, zorder=8)


def panel_shape(c):
    """Shape-only eta per image against inclination: points and per-sSFR-third lines for WD01 grains, the WD01 line with its
    prior band, the THEMIS line, and the flat 0.1-1.6 range as a bar inside the axes past 90 deg."""
    grid(c)
    S = W = d["shape_mw"]
    c.axhline(1.0, color=REF, lw=0.8, ls="--", zorder=3)
    cg = np.linspace(0.0, 1.0, 200)
    ig = np.degrees(np.arccos(cg))
    wline = W["line"]["a"] + W["line"]["b"] * cg
    c.fill_between(ig, np.clip(wline + W["band"]["lo"], W["band"]["clip"], None), wline + W["band"]["hi"], color=PRIOR_BAND, alpha=BAND_ALPHA, lw=0, zorder=2)
    c.plot(ig, wline, color=PRIOR_LINE, lw=1.9, zorder=7)
    T = d["shape_themis"]["line"]
    c.plot(ig, T["a"] + T["b"] * cg, color=PALETTE["data_single"], lw=1.4, ls=THEMIS_LS, zorder=5)
    inc = {f"{v['id']}_{v['obs']}": v["inc"] for v in d["views"]}
    tert = {f"{v['id']}_{v['obs']}": v["ssfr_tercile"] for v in d["views"]}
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
    lo, hi = W["flat"]
    c.plot([BAR_X, BAR_X], [lo, hi], color=REF, alpha=0.45, lw=5.5, solid_capstyle="butt", zorder=6)
    for yc in (lo, hi):
        c.plot([BAR_X - 2.0, BAR_X + 2.0], [yc, yc], color=REF, lw=1.3, solid_capstyle="butt", zorder=6)
    for ln, st in ((d["shape_mw"]["line"], AVG_WD01), (d["shape_themis"]["line"], AVG_THEMIS)):
        c.plot(BAR_X, ln["a"] + 0.5 * ln["b"], ls="", zorder=7, **st)
    c.set_xlim(0, 90)
    c.set_ylim(0, 1.9)
    c.set_yticks([0, 0.5, 1, 1.5])
    c.set_xlabel("inclination [deg] (0 = face-on)", fontsize=LAB)
    c.set_ylabel(r"$\eta$", fontsize=13)


def legend_top(fig):
    """The sSFR-third legend above the panel, and the second legend with the THEMIS and WD01 lines and the prior band."""
    e0, e1 = d["edges_log_ssfr"]
    labels = {"low": f"< {fmt(e0)}", "mid": f"{fmt(e0)} to {fmt(e1)}", "high": f"> {fmt(e1)}"}
    hs = [Line2D([], [], marker=SSFR_MARK[t], color=SSFR_SHADE[t], ls=SSFR_DASH[t], lw=1.2, ms=3.5, mfc=SSFR_SHADE[t], mec=SSFR_SHADE[t], label=labels[t])
          for t in SSFR_BINS]
    T = d["shape_themis"]["line"]
    W = d["shape_mw"]["line"]
    hs += [Line2D([], [], color=PALETTE["data_single"], lw=1.4, ls=THEMIS_LS, label="THEMIS: " + rf"${fmt(T['a'])}+{fmt(T['b'])}\cos i$")]
    hs += [(Patch(fc=PRIOR_BAND, alpha=BAND_ALPHA, lw=0), Line2D([], [], color=PRIOR_LINE, lw=1.9))]
    lab = [h.get_label() for h in hs[:-1]] + [rf"WD01: ${fmt(W['a'])}+{fmt(W['b'])}\cos i$, prior band"]
    kw = dict(fontsize=LEG, handlelength=1.4, handletextpad=0.35, labelspacing=0.15, borderaxespad=0.15, frameon=False)
    leg = fig.legend(handles=hs[:3], labels=lab[:3], loc="upper left", bbox_to_anchor=(0.0, 1.0), title=r"$\log(\mathrm{sSFR}/\mathrm{yr}^{-1})$",
                     title_fontsize=LEG, alignment="left", **kw)
    fig.add_artist(leg)
    fig.legend(handles=hs[3:], labels=lab[3:], loc="upper left", bbox_to_anchor=(0.0, 1.0 - LEGEND_GAP / LEGEND_H), **dict(kw, handlelength=2.4))


fig, b = plt.subplots(figsize=(3.35, LEGEND_H))
fig.subplots_adjust(left=0.42 / 3.35, right=0.97, top=(LEGEND_H - LEGEND_BLOCK) / LEGEND_H, bottom=0.7 / LEGEND_H)
panel_shape(b)
legend_top(fig)
save_fig_exact(fig, "07_tng50_skirt")
