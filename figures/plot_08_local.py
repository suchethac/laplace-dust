"""Figure 08: the attenuation relations against the Laplace dust model at the posterior median of the joint fit. (a) the UV-optical
slope S against A_V at z~0, with GSWLC, TNG50-SKIRT, the TNG50 particle columns at eta = 1, EAGLE-SKIRT and two literature relations;
(b, c) the z~1 KC13 stacks: the slope delta and the bump amplitude E_b against W(H-alpha), with the model band."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple

from common import FONT, PALETTE, grid, load_data, panel_letter, save_fig, style

DATA, MODEL, MODEL_PALE = PALETTE["data"], PALETTE["model"], PALETTE["model_pale"]
TICK, LABEL, LEGEND = 10, 10.5, 10  # every text at least the paper's body size
KEY_X = (0.0, 0.60)  # left edges of the two key blocks under panel (a)
PANEL_H, KEY_H = 2.15, 0.60  # panel height and key strip under the panels [in]
DATA_LABEL = "KC13 stacks"
MODEL_LABEL = "Laplace dust model"
OFF = 0.012  # small x offsets so the TNG50 markers do not overlap


def points(a, x, y, err, label):
    """Observed values with 1-sigma error bars."""
    return a.errorbar(x, y, yerr=err, fmt="o", ms=3.2, color=DATA, mfc=DATA, mec=DATA, ecolor=DATA, elinewidth=0.7,
                      capsize=1.5, capthick=0.7, zorder=4, label=label)


def model(a, x, best, lo, hi, label):
    """Joint-fit model: a line at the best values, with a band between the 16th and 84th percentiles."""
    band = a.fill_between(x, lo, hi, color=MODEL_PALE, lw=0, alpha=0.85, zorder=2)
    line, = a.plot(x, best, color=MODEL, lw=1.5, zorder=3)
    return (band, line), label


def draw_kc(axes, z):
    """The z~1 panels: slope delta (b) and bump amplitude E_b (c) against W(H-alpha) of the KC13 stacks."""
    W, W_grid = z["W"], z["W_grid"]
    spec = [("delta", "delta_err", "delta_med", "delta_lo", "delta_hi", r"slope $\delta$", "b"),
            ("Eb", "Eb_err", "Eb_med", "Eb_lo", "Eb_hi", r"bump amplitude $E_b$", "c")]
    KW = dict(fontsize=FONT["legend"], handlelength=1.6, labelspacing=0.2, borderpad=0.3, handletextpad=0.5, framealpha=0.9,
              frameon=True, edgecolor="none")
    for a, (y, e, cen_key, lo, hi, ylab, letter) in zip(axes, spec):
        grid(a)
        d_handle = points(a, W, z[y], z[e], DATA_LABEL)
        mk = np.isfinite(np.asarray(z[lo], float)) & np.isfinite(np.asarray(z[hi], float))  # where every draw's sequence reaches
        model(a, np.asarray(W_grid)[mk], np.asarray(z[cen_key])[mk], np.asarray(z[lo])[mk], np.asarray(z[hi])[mk], MODEL_LABEL)
        a.set_xlabel(r"$W_{\mathrm{H}\alpha}$ [Å]")
        a.set_ylabel(ylab)
        a.set_xlim(0, 145)  # all 22 stacks
        panel_letter(a, letter)
        a.text(0.2, 0.97, r"$z\sim1$", transform=a.transAxes, ha="left", va="top", fontsize=FONT["title"], color=PALETTE["ink"], zorder=10)
        lo_, hi_ = a.get_ylim()
        a.set_ylim(lo_, hi_ + 0.25 * (hi_ - lo_))  # headroom for the letter and tag
        if letter == "c":  # the bump panel: data key only (the model is keyed in (a))
            a.set_ylim(lo_, 5.0)
            a.legend([d_handle], [DATA_LABEL], loc="upper right", bbox_to_anchor=(1.0, 0.89), **KW)


def draw_sav(ax, D):
    """The z~0 S-A_V panel: GSWLC bin medians, TNG50-SKIRT, TNG50 particle columns at eta = 1, EAGLE-SKIRT, the model line and
    band, and the Calzetti and Salim & Narayanan references. Returns the four key blocks."""
    R = D["relation"]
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
    ml, = ax.plot([m["logc"] for m in M], [m["med"] for m in M], "-", color=MODEL, lw=1.6, zorder=6)
    if any(m["hi"] > m["lo"] for m in M):
        ax.fill_between([m["logc"] for m in M], [m["lo"] for m in M], [m["hi"] for m in M], color=MODEL_PALE, lw=0, zorder=1)
    E = R["eagle_points"]
    el, = ax.plot(E["logAV"], E["logS"], "--", color=PALETTE["ref"], lw=1.2, zorder=3)
    Lt = D["literature"]
    xs = np.linspace(-1.08, 0.36, 50)  # the Calzetti line, clipped by the axes
    cal, = ax.plot(xs, np.full_like(xs, Lt["calzetti"]["logS"]), ":", color=PALETTE["grey"], lw=1.6, zorder=2)
    lo, hi = np.log10(Lt["sn20"]["AV_range_drawn"])
    xr = np.linspace(lo, hi, 50)
    sn, = ax.plot(xr, Lt["sn20"]["a"] + Lt["sn20"]["b"] * xr, "-.", color=PALETTE["ink"], lw=1.1, zorder=3)
    ax.set_xlim(np.log10(0.12), np.log10(2.0))
    ax.set_ylim(-0.12, 1.8)
    ax.set_xlabel(r"$\log_{10} A_V$")
    ax.set_ylabel("median $\\log_{10} S$,\n" r"$S = A_{\rm FUV}/A_V$")
    ax.grid(True, color=PALETTE["grid"], lw=0.5)
    ax.set_axisbelow(True)
    band = ax.fill_between([], [], [], color=MODEL_PALE, lw=0)
    return [("Observed", [gl], ["GSWLC $z\\sim0$"]),
            ("Simulations", [sl, pl, el], ["TNG50-SKIRT images", r"TNG50 particles, $\eta=1$", "EAGLE-SKIRT (T20)"]),
            ("Model", [(band, ml)], ["Laplace dust model"]),
            ("Reference relations", [cal, sn], ["Calzetti+00", "Salim & Narayanan+20"])]


style(legend=LEGEND, lw=1.4)
plt.rcParams.update({"xtick.labelsize": TICK, "ytick.labelsize": TICK, "legend.fontsize": LEGEND, "axes.labelsize": LABEL,
                     "font.size": TICK})
J = load_data("08_local")["fig_local_joint"]
D = load_data("08_local")["fig_sav_sources"]
fig = plt.figure(figsize=(7.1, PANEL_H + KEY_H), constrained_layout=True)
gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1, 1], height_ratios=[PANEL_H, KEY_H])
ax = [fig.add_subplot(gs[0, i]) for i in range(3)]
kax = fig.add_subplot(gs[1, :])
kax.axis("off")
blocks = draw_sav(ax[0], D)
panel_letter(ax[0], "a")
obs, sim, mod, ref = blocks
ax[0].legend(obs[1] + mod[1], obs[2] + mod[2], loc="upper right", bbox_to_anchor=(1.0, 0.88), frameon=False, fontsize=LEGEND,
             handlelength=1.6, labelspacing=0.2, handletextpad=0.4, borderaxespad=0.15, handler_map={tuple: HandlerTuple(ndivide=1, pad=0)})
for (t, h, l), x, nc in zip((sim, ref), KEY_X, (2, 1)):
    kax.add_artist(kax.legend(h, l, title=t, loc="upper left", bbox_to_anchor=(x, 1.0), frameon=False, alignment="left", fontsize=LEGEND,
                              ncols=nc, columnspacing=1.2, title_fontsize=LEGEND, handlelength=1.6, labelspacing=0.2, handletextpad=0.4,
                              borderaxespad=0, handler_map={tuple: HandlerTuple(ndivide=1, pad=0)}))
ax[0].text(0.2, 0.97, r"$z\sim0$", transform=ax[0].transAxes, ha="left", va="top", fontsize=FONT["title"], color=PALETTE["ink"], zorder=10)
xb = load_data("08_local")["z0_ext"]["bins"]  # the three extension bins at z~0
M0 = D["relation"]["model_bins"][0]  # the first solid point of the model
xs = [b["logAV_center"] for b in xb] + [M0["logc"]]
ax[0].plot(xs, [b["best"] for b in xb] + [M0["med"]], "-", color=MODEL, lw=1.6, alpha=0.45, zorder=6)
ax[0].fill_between(xs, [b["p16"] for b in xb] + [M0["lo"]], [b["p84"] for b in xb] + [M0["hi"]], color=MODEL_PALE, alpha=0.5, lw=0, zorder=1)
ax[0].set_xlim(-1.22, ax[0].get_xlim()[1])
ax[0].set_ylim(-0.3, 2.15)
draw_kc(ax[1:], J["z1"])
save_fig(fig, "08_local", pad=0.02)
