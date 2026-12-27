"""Figure 02: from the extinction curve and the geometry to the galaxy attenuation curve: the column distribution, its Laplace transform, single ages and the galaxy."""

import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from common import CLUMPS_GREY, CLUMPS_TEXT, FONT, paper_fonts, COL, PALETTE, load_data, save_fig, style, grid, panel_letter
style(legend=FONT["legend"], lw=1.2, size=FONT["tick"], legend_boost=0)
paper_fonts()
d = load_data("C1_clumps")
# curves) and every line has its own style
# the inverse Gaussian a dark orange-brown (was pale yellow); every series has its own line style
_BL = lambda v: plt.get_cmap("Blues")(v)
PAL = {-3.0: _BL(1.0), -1.0: _BL(0.9), -0.5: _BL(0.78), -0.3: _BL(0.6), -0.1: _BL(0.42), 0.0: PALETTE["ink"], 0.5: PALETTE["data_single"]}
LSTY = {-3.0: "-", -1.0: (0, (4, 1.6)), -0.5: (0, (1.2, 1.4)), -0.3: (0, (5, 1.5, 1.2, 1.5)), -0.1: (0, (2.5, 1.2, 1, 1.2, 1, 1.2)),
        0.0: (0, (1.2, 1.4)), 0.5: (0, (7, 2, 1, 2, 1, 2))}
NAMES = {-3.0: "near-identical clouds", -1.0: "discrete clouds", 0.0: "gamma", 0.5: "inverse Gaussian"}
SHORT = {-3.0: "near-identical", -1.0: "discrete clouds", 0.0: "gamma", 0.5: "inverse Gaussian"}   # panel (b) legend: fits the 10 pt panel width
MEMBERS = [-3.0, -1.0, 0.0, 0.5]
DUST = PALETTE["dust_dark"]; RNG = np.random.default_rng(3)


def strip(ax, y0, al):
    """One horizontal strip of dust for member al, with three rays going up."""
    h = 0.75
    if al == -3.0:
        for x in (1.2, 4.6, 8.0):
            ax.add_patch(Ellipse((x, y0), 1.1, 0.55, color=DUST, alpha=0.85, lw=0))
    elif al == -1.0:
        for x, s in ((0.9, 0.5), (2.6, 1.2), (5.9, 0.7), (8.3, 1.0)):
            ax.add_patch(Ellipse((x, y0), s, 0.5 * s, color=DUST, alpha=0.85, lw=0))
    elif al == 0.0:
        for y in np.linspace(y0 - 0.25, y0 + 0.25, 9):
            ax.plot([0.2, 9.8], [y + RNG.normal(0, 0.01)] * 2, color=DUST, lw=0.6, alpha=0.45)
    else:
        ax.add_patch(plt.Rectangle((0.2, y0 - 0.27), 9.6, 0.54, color=DUST, alpha=0.32, lw=0))
    for x in (1.2, 3.5, 6.9):
        ax.annotate("", xy=(x, y0 + h), xytext=(x, y0 - h), arrowprops=dict(arrowstyle="-|>", color=CLUMPS_GREY, lw=0.6, mutation_scale=4))
    ax.text(0.2, y0 + 0.4, NAMES[al], fontsize=FONT["annot"], color=PALETTE["ink"], ha="left", va="bottom", fontweight="bold")
    ax.text(9.8, y0 + 0.4, rf"$\alpha={al:g}$", fontsize=FONT["annot"], color=CLUMPS_TEXT, ha="right", va="bottom")


def panel_a(ax):
    """Draw panel (a), the schematic of what a sightline crosses for each clump member, on `ax`."""
    ax.set_xlim(0, 10); ax.set_ylim(0.2, 10.4); ax.axis("off")
    for i, al in enumerate(MEMBERS):
        strip(ax, 7.6 - 2.2 * i, al)
    panel_letter(ax, "a")                                  # schematic: no grid (axis off)


def panel_b(ax):
    """Draw panel (b), tau_V P(tau_V) against tau_V for each member; the no-cloud atom is a bar in its own slot at tau_V = 0."""
    pos = ax.get_position(); w0 = 0.13 * pos.width                      # narrow zero-column slot left of the log axis
    ax0 = ax.figure.add_axes([pos.x0, pos.y0, w0, pos.height])
    ax.set_position([pos.x0 + w0 + 0.004, pos.y0, pos.width - w0 - 0.004, pos.height])
    grid(ax); grid(ax0); tau = np.array(d["tau"])
    for m in d["members"]:
        if m["alpha"] not in MEMBERS:
            continue
        c = PAL[m["alpha"]]
        ax.plot(tau, m["tauP"], color=c, lw=1.5, ls=LSTY[m["alpha"]])
        if m["atom"] > 0:
            ax0.bar({-3.0: -0.2, -1.0: 0.2}[m["alpha"]], m["atom"], width=0.34, color=c, lw=0)
    ax.set_xscale("log"); ax.set_xlim(3e-3, 20); ax.set_ylim(0, 0.45); ax0.set_ylim(0, 0.45)   # natural range: curves peak 0.41, bars 0.36
    ax0.set_xlim(-0.4, 0.4); ax0.set_xticks([0]); ax0.set_xticklabels(["0"])
    ax.set_yticklabels([]); ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_linestyle((0, (2, 2))); ax0.spines["right"].set_visible(False)
    ax.set_xlabel(r"$\tau_V$"); ax0.set_ylabel(r"$\tau_V\,P(\tau_V)$")
    panel_letter(ax, "b", x=0.07)   # clear of the y axis spine


def panel_c(ax):
    """Draw panel (c), the unobscured fraction f_u against relative variance nu, on `ax`."""
    grid(ax)
    for f in d["fu_curves"]:
        if f["alpha"] not in (-3.0, -1.0):
            continue
        ax.plot(d["nu_grid"], f["fu"], color=PAL[f["alpha"]], lw=1.5, ls=LSTY[f["alpha"]])
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.08, 14); ax.set_ylim(1e-4, 1)
    ax.set_xticks([0.1, 1, 10]); ax.set_xticklabels(["0.1", "1", "10"]); ax.minorticks_off(); ax.set_xlabel(r"relative variance $\nu$"); ax.set_ylabel(r"$f_{\rm u}$", labelpad=1)
    panel_letter(ax, "d")


def panel_d(ax):
    """Draw panel (d), the attenuation curve A_lambda/A_V against wavelength in micron for each member and the screen, on `ax`."""
    grid(ax); lam = np.array(d["lam"]) / 1e4
    ax.plot(lam, d["screen_curve"], color=CLUMPS_GREY, lw=0.9, ls=(0, (2, 1.5)))
    for m in d["members"]:
        if m["alpha"] in MEMBERS:
            ax.plot(lam, m["curve"], color=PAL[m["alpha"]], lw=1.5, ls=LSTY[m["alpha"]])
    ax.set_xscale("log"); ax.set_xlim(0.125, 1.0)
    ax.set_xticks([0.2, 0.3, 0.5, 1.0]); ax.set_xticklabels(["0.2", "0.3", "0.5", "1"]); ax.minorticks_off()
    ax.set_xlabel(r"$\lambda$ [$\mu$m]"); ax.set_ylabel(r"$A_\lambda/A_V$")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.05)                    # headroom for the member key above the curves
    panel_letter(ax, "c")


H = 1.95   # in: 0.42 bottom + 1.53 panels
fig, axs = plt.subplots(1, 4, figsize=(7.1, H), gridspec_kw=dict(width_ratios=[1.45, 1, 1, 1]))   # wide (a): names + alpha at 10 pt
bot = 0.42 / H
plt.subplots_adjust(left=0.005, right=0.985, top=bot + 1.53 / H, bottom=bot, wspace=0.36)
panel_a(axs[0]); panel_b(axs[1]); panel_d(axs[2]); panel_c(axs[3])
KEY = [(-3.0, r"$\alpha=-3$"), (-1.0, r"$\alpha=-1$"), (0.0, r"$\alpha=0$"), (0.5, r"$\alpha=1/2$")]
hs = [plt.Line2D([], [], color=PAL[k], lw=1.5, ls=LSTY[k], label=t) for k, t in KEY]
hs.append(plt.Line2D([], [], color=CLUMPS_GREY, lw=0.9, ls=(0, (2, 1.5)), label="screen"))
axs[2].legend(handles=hs, loc="upper right", bbox_to_anchor=(1.0, 0.97), frameon=False, handlelength=1.2, handletextpad=0.3, labelspacing=0.2, borderaxespad=0.0, borderpad=0.0)
fig.canvas.draw(); rd = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
gl = inv.transform((axs[2].get_tightbbox(rd).x0, 0))[0] - axs[1].get_position().x1
gr = inv.transform((axs[3].get_tightbbox(rd).x0, 0))[0] - axs[2].get_position().x1
pc = axs[2].get_position(); axs[2].set_position([pc.x0 + (gr - gl) / 2, pc.y0, pc.width, pc.height])
save_fig(fig, "C1_clumps")

