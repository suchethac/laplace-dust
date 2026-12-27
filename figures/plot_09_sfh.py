"""Figure 11 (fig:sfh): one dust model under named and stochastic star formation histories (A_V in the legend), with the reference
curves, the full-prior band and the eta band of the delayed tau = 3 Gyr history. Each series is distinct by colour and line style.
The eta band is drawn between the two band-edge runs (eta = 0.1 and eta = 1.6). Reads load_data("09_sfh") and writes
figures/output/09_sfh.pdf.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from common import COL, FONT, PALETTE, grid, load_data, save_fig_exact, style

STOCH = COL["lightgrey"]
REF_STYLE = [":", "-.", (0, (6, 2, 1, 2))]  # Calzetti, SMC, MW
SFH_COL = [COL["ink"], "#4b2a86", "#c8282a", "#e06210", "#d9a400"]  # lightness rises in legend order
SFH_LS = ["-", "--", (0, (4, 1.2, 1, 1.2, 1, 1.2)), (0, (1.2, 1.6)), (0, (9, 3))]
SFH_LW = [1.4, 1.3, 1.3, 1.5, 1.3]
SFH_MK = [None, None, None, None, "o"]
SHORT = ["burst", "const. 300 Myr", "const. 10 Gyr", r"del. $\tau$ = 3 Gyr", r"del. $\tau$ = 1 Gyr"]
ETA_BAND = "delayed, tau=3 Gyr"  # the named SFH that carries the eta band
ETA_BAND_COL = "#8fb8de"  # pale blue, distinct from the grey stochastic bands
PB_COL = "#fde9d9"  # very light orange: the full-prior band
LEG = dict(frameon=True, framealpha=0.85, edgecolor="none", fancybox=False, handlelength=1.6, labelspacing=0.2,
           borderpad=0.25, handletextpad=0.4, borderaxespad=0.2, fontsize=FONT["legend"], columnspacing=0.8)
A_YTOP = 15.5  # headroom for the named-SFH legend above the curves


def draw_sfh(ax, d, E0, E1):
    """Named SFHs, stochastic and full-prior bands, the eta band and the reference curves, with their two legends above the axes."""
    x = d["inv_lam"]
    grid(ax)
    ax.set_xlim(1, 8.2)
    ax.set_ylim(0, A_YTOP)
    ax.set_xlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]")
    ax.set_ylabel(r"$A_\lambda / A_V$")
    plt.rcParams["hatch.linewidth"] = 0.4
    PB = d["prior_band"]
    ax.fill_between(x, PB["band"][1], PB["band"][3], facecolor=PB_COL, edgecolor="0.72", hatch="////", lw=0, zorder=0.5)
    band_fill(ax, x, d["ref_bands"]["stoch"], STOCH, alpha_outer=0.6, alpha_inner=0.6)
    for ref, ls in zip(d["reference"], REF_STYLE):
        ax.plot(x, ref["curve"], color=COL["grey"], ls=ls, lw=1.0)
    ax.plot(x, d["grain_curve"], color=COL["ink"], ls="--", lw=1.0)
    ha, la = [], []
    for s, lab, c, ls, lw, mk in zip(d["named"], SHORT, SFH_COL, SFH_LS, SFH_LW, SFH_MK):
        h, = ax.plot(x, np.asarray(s["curve"]), color=c, ls=ls, lw=lw, marker=mk or "None", markersize=2.6, markevery=12)
        ha.append(h)
        la.append(f"{lab}, $A_V$={s['AV']:.2f}")
    for s, s0, s1 in zip(d["named"], E0["named"], E1["named"]):
        assert s0["label"] == s["label"] == s1["label"] and np.allclose(E0["inv_lam"], d["inv_lam"])
        if s["label"] == ETA_BAND:
            c0, c1 = np.asarray(s0["curve"]), np.asarray(s1["curve"])
            ax.fill_between(x, np.minimum(c0, c1), np.maximum(c0, c1), color=ETA_BAND_COL, alpha=0.45, lw=0, zorder=1.5)
    hr_eta = [Patch(fc=ETA_BAND_COL, alpha=0.45, lw=0)]
    named = ax.legend(ha, la, title="named SFH", loc="lower left", bbox_to_anchor=(-0.30, 1.02), **dict(LEG, handlelength=2.4, handletextpad=0.25))
    ax.add_artist(named)
    hr = [Line2D([], [], color=COL["grey"], ls=ls, lw=1.0) for ls in REF_STYLE] + [Line2D([], [], color=COL["ink"], ls="--", lw=1.0)]
    lr = ["Calzetti (2000)", "SMC (Gordon 2003)", "MW (Cardelli 1989)", r"extinction, $f_{\rm C}$ = %.2f" % d["f_C"]]
    hr += hr_eta
    lr += [r"$\eta$ band (del. $\tau$=3 Gyr)"]
    hr += [Patch(fc=STOCH, alpha=0.6, lw=0)]
    lr += ["stochastic SFHs"]
    hr += [Patch(fc=PB_COL, ec="0.72", hatch="////", lw=0)]
    lr += ["full prior geometry"]
    ax.legend(hr, lr, loc="lower right", bbox_to_anchor=(1.04, 1.02), **dict(LEG, frameon=False, handlelength=1.6))


def band_fill(ax, x, q, colour, alpha_outer, alpha_inner):
    """The 2.5-97.5 and 16-84 percent bands and the median of the quantile rows q."""
    q = np.array([np.asarray(r) for r in q])
    ax.fill_between(x, q[0], q[4], color=colour, alpha=alpha_outer, lw=0)
    ax.fill_between(x, q[1], q[3], color=colour, alpha=alpha_inner, lw=0)
    ax.plot(x, q[2], color=colour, lw=1.5)


style(size=FONT["label"], lw=1.2, legend=FONT["legend"], legend_boost=0.0)
plt.rcParams.update({"axes.labelsize": FONT["label"], "xtick.labelsize": FONT["tick"], "ytick.labelsize": FONT["tick"],
                     "legend.fontsize": FONT["legend"], "axes.titlesize": FONT["title"]})
D = load_data("09_sfh")
TOP, BOT, PH = 1.25, 0.5, 2.0  # inches: legend block above, x label below, panel height
H = TOP + PH + BOT
fig, ax = plt.subplots(figsize=(3.35, H))
fig.subplots_adjust(left=0.23, right=0.97, bottom=BOT / H, top=1 - TOP / H)
draw_sfh(ax, D["fig_sfh"], D["fig_sfh_eta0p1"], D["fig_sfh_eta1p6"])
save_fig_exact(fig, "09_sfh")
