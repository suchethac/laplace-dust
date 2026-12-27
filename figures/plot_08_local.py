"""Figure 07 (fig:local): observed attenuation relations with the Laplace dust model at the posterior median of the joint fit (line
and band). (a) Median log10 S against A_V at z~0 for GSWLC (circles; bars show the range of the galaxies in each bin), the TNG50-SKIRT
images (squares), and the Laplace transform of their particle columns at eta = 1 (open triangles), with EAGLE-SKIRT, the Calzetti et al.
(2000) attenuation curve, and the relation of Salim & Narayanan (2020) for comparison. (b, c) Slope and bump amplitude of the KC13
stacks at z~1 against the H-alpha equivalent width. Reads load_data("08_local") and writes figures/output/08_local.pdf.
"""
import matplotlib.pyplot as plt
import numpy as np

from common import FONT, PALETTE, grid, load_data, panel_letter, save_fig, style

LEGEND, LABEL, TICK = 10, 10.5, 10  # text sizes at the printed size (points)
MODEL_LABEL = "Laplace dust model\n16-84%"  # two lines so the key fits the 1.6 in panel at 10 pt
KC_LABEL = "KC13 stacks"
GSWLC_LABEL = "GSWLC (Salim+18)"
SCATTER_LABEL = "scatter, 16-84%"
KW = dict(fontsize=FONT["legend"], handlelength=1.6, labelspacing=0.2, borderpad=0.3, handletextpad=0.5, framealpha=0.9, frameon=True,
          edgecolor="none")
DATA, DATA_PALE = PALETTE["data"], PALETTE["data_pale"]  # observed points: medium blue
MODEL, MODEL_PALE = PALETTE["model"], PALETTE["model_pale"]  # the Laplace dust model: crimson line, pink band


def points(a, x, y, err, label):
    """Observed values with 1-sigma error bars (filled blue markers)."""
    return a.errorbar(x, y, yerr=err, fmt="o", ms=3.2, color=DATA, mfc=DATA, mec=DATA, ecolor=DATA, elinewidth=0.7,
                      capsize=1.5, capthick=0.7, zorder=4, label=label)


def scatter_band(a, x, lo, hi, label):
    """Observed scatter (16-84%) as a blue hatched band; hatch and lightness keep it apart from the model band in greyscale."""
    b = a.fill_between(x, lo, hi, facecolor=DATA_PALE, edgecolor=DATA, hatch="////", lw=0, alpha=0.55, zorder=1)
    b.set_hatch_linewidth(0.4)
    return b, label


def model(a, x, best, lo, hi, label):
    """Model line at the median with its 16-84% band."""
    band = a.fill_between(x, lo, hi, color=MODEL_PALE, lw=0, alpha=0.85, zorder=2)
    line, = a.plot(x, best, color=MODEL, lw=1.5, zorder=3)
    return (band, line), label


def draw_sav(ax, D):
    """The z~0 S-A_V panel: GSWLC bin medians, TNG50-SKIRT images, TNG50 particle columns at eta = 1, the model median with its band,
    EAGLE-SKIRT, and the Calzetti and Salim & Narayanan references."""
    R = D["relation"]
    OFF = 0.012  # small x offsets so the TNG50 markers do not overlap
    g = D["gswlc_bins"]
    gx = [float(np.log10(np.sqrt(a * b))) for a, b in R["edges8"]]
    gl = ax.errorbar(gx, g["med"], yerr=g["half_16_84"], fmt="o", ms=3.4, color=PALETTE["ink"], ecolor=PALETTE["ink"],
                     elinewidth=0.8, capsize=1.5, zorder=4)
    sk = [b for b in R["skirt_bins"] if b["drawn"]]
    sl = ax.errorbar([b["logc"] - OFF for b in sk], [b["med"] for b in sk], yerr=[b["boot_std"] for b in sk], fmt="s", ms=3.2,
                     color=PALETTE["data2"], ecolor=PALETTE["data2"], elinewidth=0.7, capsize=1.2, zorder=5)
    pa = [b for b in R["particle_bins"] if b["drawn"]]
    pl = ax.errorbar([b["logc"] + OFF for b in pa], [b["med"] for b in pa], yerr=[b["boot_std"] for b in pa], fmt="^", ms=3.4,
                     color=PALETTE["data3"], ecolor=PALETTE["data3"], elinewidth=0.7, capsize=1.2, zorder=5, mfc="white")
    M = R["model_bins"]
    ml, = ax.plot([m["logc"] for m in M], [m["med"] for m in M], "-", color=PALETTE["model"], lw=1.6, zorder=6)
    if any(m["hi"] > m["lo"] for m in M):
        ax.fill_between([m["logc"] for m in M], [m["lo"] for m in M], [m["hi"] for m in M], color=PALETTE["model_pale"], lw=0, zorder=1)
    E = R["eagle_points"]
    el, = ax.plot(E["logAV"], E["logS"], "--", color=PALETTE["ref"], lw=1.2, zorder=3)
    Lt = D["literature"]
    xs = np.linspace(-1.08, 0.36, 50)  # clipped by the axes
    calz = ax.plot(xs, np.full_like(xs, Lt["calzetti"]["logS"]), ":", color=PALETTE["grey"], lw=1.6, zorder=2)[0]
    lo, hi = np.log10(Lt["sn20"]["AV_range_drawn"])
    xr = np.linspace(lo, hi, 50)
    sn20 = ax.plot(xr, Lt["sn20"]["a"] + Lt["sn20"]["b"] * xr, "-.", color=PALETTE["ink"], lw=1.1, zorder=3)[0]
    ax.set_xlim(np.log10(0.12), np.log10(2.0))
    ax.set_ylim(-0.12, 1.8)
    ax.set_xlabel(r"$\log_{10} A_V$")
    ax.set_ylabel("median $\\log_{10} S$,\n" r"$S = A_{\rm FUV}/A_V$")
    ax.grid(True, color=PALETTE["grid"], lw=0.5)
    ax.set_axisbelow(True)
    data_h = [gl, sl, pl]
    data_l = [r"GSWLC $z\sim0$", "TNG50-SKIRT images", r"TNG50 particles, $\eta=1$"]
    line_h = [ml, el, calz, sn20]
    line_l = ["Laplace dust model", "EAGLE-SKIRT (T20)", "Calzetti+00", "Salim & Narayanan+20"]
    kw = dict(frameon=False, fontsize=FONT["legend"], handlelength=1.8, labelspacing=0.2, handletextpad=0.4, borderaxespad=0.3)
    l1 = ax.legend(data_h, data_l, loc="lower left", bbox_to_anchor=(0.0, 0.0), **kw)
    ax.add_artist(l1)
    ax.legend(line_h, line_l, loc="upper right", bbox_to_anchor=(1.0, 0.92), **dict(kw, handlelength=1.3))


def draw_kc(axes, z):
    """Panels (b, c): the z~1 KC13 slope delta and bump amplitude E_b against W_Halpha, with the model median and band."""
    W, W_grid = z["W"], z["W_grid"]
    spec = [("delta", "delta_err", "delta_best", "delta_lo", "delta_hi", r"slope $\delta$", "b"),
            ("Eb", "Eb_err", "Eb_best", "Eb_lo", "Eb_hi", r"bump amplitude $E_b$", "c")]
    for a, (y, e, best, lo, hi, ylab, letter) in zip(axes, spec):
        grid(a)
        d_handle = points(a, W, z[y], z[e], KC_LABEL)
        mk = np.isfinite(np.asarray(z[lo], float)) & np.isfinite(np.asarray(z[hi], float))
        cen = z[best.replace("_best", "_med")] if best.replace("_best", "_med") in z else z[best]
        m_handle, m_label = model(a, np.asarray(W_grid)[mk], np.asarray(cen)[mk], np.asarray(z[lo])[mk], np.asarray(z[hi])[mk], MODEL_LABEL)
        a.set_xlabel(r"$W_{\mathrm{H}\alpha}$ [Å]")
        a.set_ylabel(ylab)
        a.set_xlim(0, 145)
        panel_letter(a, letter)
        a.text(0.2, 0.97, r"$z\sim1$", transform=a.transAxes, ha="left", va="top", fontsize=FONT["title"], color=PALETTE["ink"], zorder=10)
        lo_y, hi_y = a.get_ylim()
        a.set_ylim(lo_y, hi_y + 0.25 * (hi_y - lo_y))
        if letter == "c":
            a.set_ylim(lo_y, max(hi_y + 0.25 * (hi_y - lo_y), 6.0))
            a.legend([d_handle, m_handle], [KC_LABEL, m_label], loc="upper right", bbox_to_anchor=(1.0, 0.84), **KW)
    return axes


def draw_local(a, z):
    """Panel (a), z~0: GSWLC binned medians of log10(A_FUV/A_V) against A_V, with the scatter and the model in the same bins."""
    grid(a)
    x = z["AV"]
    s_handle = scatter_band(a, x, z["med"] - z["sd"], z["med"] + z["sd"], SCATTER_LABEL)
    m_handle, m_label = model(a, x, z["model_best"], z["model_lo"], z["model_hi"], MODEL_LABEL)
    d_handle = points(a, x, z["med"], z["err"], GSWLC_LABEL)
    a.set_xlim(0, 2.1)
    a.set_xlabel(r"$A_V$")
    a.set_ylabel(r"$\log_{10}(A_{\mathrm{FUV}}/A_V)$")
    panel_letter(a, "c")
    a.text(0.2, 0.97, r"$z\sim0$", transform=a.transAxes, ha="left", va="top", fontsize=FONT["title"], color=PALETTE["ink"], zorder=10)
    a.legend([d_handle, s_handle[0], m_handle], [GSWLC_LABEL, SCATTER_LABEL, m_label], loc="upper right", **KW)
    return a


style(legend=LEGEND, lw=1.4)
plt.rcParams.update({"xtick.labelsize": TICK, "ytick.labelsize": TICK, "legend.fontsize": LEGEND, "axes.labelsize": LABEL,
                     "font.size": TICK})
d = load_data("08_local")
J, D = d["fig_local_joint"], d["fig_sav_sources"]
fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.75), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
draw_sav(ax[0], D)
panel_letter(ax[0], "a")
ax[0].text(0.2, 0.97, r"$z\sim0$", transform=ax[0].transAxes, ha="left", va="top", fontsize=FONT["title"], color=PALETTE["ink"], zorder=10)
xb = d["z0_ext"]["bins"]
M0 = D["relation"]["model_bins"][0]
xs = [b["logAV_center"] for b in xb] + [M0["logc"]]
ax[0].plot(xs, [b["best"] for b in xb] + [M0["med"]], "-", color=PALETTE["model"], lw=1.6, alpha=0.45, zorder=6)
ax[0].fill_between(xs, [b["p16"] for b in xb] + [M0["lo"]], [b["p84"] for b in xb] + [M0["hi"]],
                   color=PALETTE["model_pale"], alpha=0.5, lw=0, zorder=1)
ax[0].set_xlim(-1.22, ax[0].get_xlim()[1])
draw_kc(ax[1:], J["z1"])
save_fig(fig, "08_local", pad=0.02)
