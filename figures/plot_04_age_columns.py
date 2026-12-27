"""Figure 02: from the extinction curve and the geometry to the galaxy attenuation curve: the column distribution, its Laplace transform, single ages and the galaxy."""

import os, json
import numpy as np, matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
from common import PALETTE, paper_fonts, load_data, panel_letter, save_fig, save_fig_exact, style
style(size=10)
paper_fonts()
d = load_data("04_age_columns")["fig_age_h2"]; t, M, P = np.array(d["t_myr"]), d["model"], d["params"]
NEW = True
G = load_data("04_age_columns")["fig_tng_age"]
GB = [b_ for b_ in G["bins"] if b_["n"]]; TG = np.array([b_["t_myr_median"] for b_ in GB])
step = lambda tt, R: 1.0 + (R - 1.0) * (1.0 - np.exp(-np.asarray(tt) / G["t_theta_myr"]))
INK = PALETTE["ink"]; DATA = PALETTE["data"]; MODEL = PALETTE["model"]      # data: black filled circles; Laplace dust model lines: dark blue

RPAR = "R"
assert RPAR in ("R", "nuold"), RPAR
_ANA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
# fits is in the R / nu_old histogram of fig_tng_params (Section 5). Only the TNG50 columns and the step model at the TNG50 median R remain.
if RPAR == "nuold":
    NU_TNG = json.load(open(os.path.join(_ANA, "nuold_check_tng.json")))["nu_old_product"][1]     # median of the 186 per-view products
    LAB_TNG = "step model, median TNG50 image"
else:
    LAB_TNG = "step model, median TNG50 image"


def pts(ax, key):
    """Plot the TNG50 binned medians with 16-84 percentile error bars for quantity `key` on `ax`."""
    med = np.array([b_[key]["median"] for b_ in GB]); lo = np.array([b_[key]["p16"] for b_ in GB]); hi = np.array([b_[key]["p84"] for b_ in GB])
    ax.errorbar(TG, med, yerr=[med - lo, hi - med], fmt="o", ms=3.2, color=DATA, mfc="white",
                mew=0.8, elinewidth=0.7, capsize=0, label="TNG50 columns (%d images)" % G["n_views"], zorder=3)


def axes(ax, ylab, ylim, yt):
    """Format `ax` with log age axis (Myr), log y axis, fixed ticks, y limits `ylim` and label `ylab`."""
    ax.axvspan(0.5, 30, color="#9a9ea8", alpha=0.12, lw=0)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.5, 13800); ax.set_ylim(*ylim)
    ax.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000, 10000])); ax.xaxis.set_major_formatter(FixedFormatter(["1", "10", "100", "1000", "10$^4$"]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(FixedLocator(yt)); ax.yaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in yt])); ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel(ylab)


# fig_age_columns_ptau.pdf. Unset: the two-panel figure and its file name are unchanged.
PTAU = False
if PTAU:
    from matplotlib.gridspec import GridSpec
    fig = plt.figure(figsize=(3.35, 3.95)); gs = GridSpec(4, 1, height_ratios=[0.95, 0.95, 0.5, 1.19], hspace=0.0)
    a = fig.add_subplot(gs[0]); b = fig.add_subplot(gs[1], sharex=a); cax_row = fig.add_subplot(gs[2]); c = fig.add_subplot(gs[3], sharex=a)
    plt.subplots_adjust(left=0.19, right=0.975, top=0.97, bottom=0.115, hspace=0.0)
else:
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.35, 3.1), sharex=True, sharey=False); plt.subplots_adjust(left=0.19, right=0.975, top=0.77, bottom=0.19, hspace=0.0)
if NEW:
    AC = d["age_columns"]; PT = AC["points"]; NPV = AC["beta"]["n"]
    axes(a, r"$m(t)/m(3\,\mathrm{Gyr})$", (0.4, 1.12 * float(np.max(AC["power_law_birth_cloud"]))), [0.5, 1, 2, 4])
    LN = [(a, a.plot(AC["t_myr"], AC["power_law"], color=MODEL, lw=1.4, label="(a) power law fitted to TNG50")[0], AC["power_law"]),
          (a, a.plot(AC["t_myr"], AC["power_law_birth_cloud"], color=MODEL, lw=1.0, ls=(0, (3.5, 1.8)),
                     label="(a) with Laplace dust model birth clouds")[0], AC["power_law_birth_cloud"])]
    axes(b, r"$\theta(t)/\theta(3\,\mathrm{Gyr})$", (0.13, 2.9), [0.2, 0.5, 1, 2])
    LN.append((b, b.plot(AC["t_myr"], AC["step"], color=MODEL, lw=1.4, label="(b) 1 Gyr transition, fitted to TNG50")[0], AC["step"]))
    EB = []
    for ax_, key in ((a, "m"), (b, "theta")):
        med, lo, hi = (np.array(PT[key][p], float) for p in ("median", "p16", "p84"))
        eb = ax_.errorbar(PT["t_myr"], med, yerr=[med - lo, hi - med], fmt="o", ms=3.2, color=DATA, mfc=DATA, mew=0.8,
                          elinewidth=0.7, capsize=0, zorder=3,
                          label=("TNG50 columns (%d images)" % NPV) if key == "theta" else "_nolegend_")   # one key, in the lower legend
        EB.append((eb, med, lo, hi))
    hs = [h_ for ax_ in (a, b) for h_ in ax_.get_legend_handles_labels()[0]]; ls = [l_ for ax_ in (a, b) for l_ in ax_.get_legend_handles_labels()[1]]
    keep = [k for k, l_ in enumerate(ls) if not l_.startswith("_")]
    a.legend([hs[k] for k in keep], [ls[k] for k in keep], loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=10, frameon=False, borderaxespad=0.1, handlelength=1.6, labelspacing=0.2)
else:
    mref = np.interp(P["t_ref_myr"], t, M["mean"])
    axes(a, r"$m(t)/m(3\,\mathrm{Gyr})$", (0.4, 5.6), [0.5, 1, 2, 4])
    a.plot(t, np.array(M["mean"]) / mref, color=INK, lw=1.4, label=r"model, $A_{\rm bc}=0$")
    a.plot(t, np.array(M["mean_bc"]) / mref, color=INK, lw=1.0, ls=(0, (3.5, 1.8)), label="model, with birth clouds")
    pts(a, "m"); a.legend(loc="upper right", fontsize=10, frameon=False, borderaxespad=0.2, handlelength=1.6, labelspacing=0.2)
    axes(b, r"$\theta(t)/\theta(3\,\mathrm{Gyr})$", (0.15, 4), [0.2, 0.5, 1, 2])      # range set by the TNG50 bins and the step model alone
    tref = G["t_ref_myr"]
    b.plot(t, step(t, G["R_tng50_median"]) / step(tref, G["R_tng50_median"]), color=INK, lw=1.4, label=LAB_TNG)
    pts(b, "theta"); b.legend(loc="upper left", fontsize=10, frameon=False, borderaxespad=0.2, handlelength=1.6, labelspacing=0.2)
if NEW:
    # assert: every drawn value equals the figdata value (lines exact; error bars to 1e-12, since errorbar forms med + (hi - med))
    for ax_, ln, arr in LN:
        assert np.array_equal(np.asarray(ln.get_xdata(), float), np.asarray(AC["t_myr"], float)), ln.get_label()
        assert np.array_equal(np.asarray(ln.get_ydata(), float), np.asarray(arr, float)), ln.get_label()
    for eb, med, lo, hi in EB:
        assert np.array_equal(np.asarray(eb.lines[0].get_ydata(), float), med)
        segs = eb.lines[2][0].get_segments()                    # one vertical bar per point, from p16 to p84
        assert len(segs) == len(lo) and all(np.allclose(np.sort(s[:, 1]), np.sort([l_, h_]), rtol=0, atol=1e-12) for s, l_, h_ in zip(segs, lo, hi)), "error bars"
    print("drawn == figdata: %d lines, %d point sets, all exact" % (len(LN), len(EB)))
panel_letter(a, "a", y=0.04, va="bottom"); panel_letter(b, "b", y=0.04, va="bottom")   # (a) lower left: the empty corner, so the y-range need not stretch for it
if not PTAU: b.set_xlabel("Stellar age [Myr]")
if PTAU:
    from plot_fig_ptau_age import draw_map
    pm = draw_map(c, load_data("fig_ptau_age"), zero_band=True)    # same x axis (shared with a, b); tick labels and x label on this panel; tau = 0 strip at the bottom
    a.tick_params(labelbottom=False); b.tick_params(labelbottom=False)
    c.tick_params(labelbottom=True); c.set_xlabel("Stellar age [Myr]"); panel_letter(c, "c")
    p_row = cax_row.get_position(); cax_row.set_position([p_row.x0, p_row.y0, p_row.width, 0.14 / 3.95])   # bar at the bottom of row 3; ticks and label above it
    cb = fig.colorbar(pm, cax=cax_row, orientation="horizontal", location="top")
    cb.set_label(r"density per $\log\tau_V$", fontsize=10.5, labelpad=2); cb.ax.tick_params(labelsize=10, length=2)
# printed at the final size: no tight crop, so the file is 3.35 in wide and 2.5 in tall and the include scale is 1 (fonts as set)
name = "04_age_columns"
save_fig_exact(fig, name)                                  # same save as before (no crop, then close); also the notebook's PNG preview

