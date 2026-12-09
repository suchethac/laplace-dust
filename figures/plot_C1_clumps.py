"""Figure C1 (fig:clumps): four clumpy media of one family at equal mean column, <tau_V> = 0.5, and relative variance of the columns
nu = Var(tau_V)/<tau_V>^2 = 1.3. (a) Sightlines for alpha = -3 (near-identical clouds), -1 (discrete clouds), 0 (gamma) and 1/2
(inverse Gaussian). (b) Column distributions tau_V P(tau_V); left bars show unobscured light. (c) Unobscured fraction against
nu = (1 - alpha) theta/m, for alpha < 0. (d) Normalized attenuation curves at eta = 1 (the absorption limit), with a screen (dotted).
Reads laplace_dust/data/figdata/C1_clumps.json.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

from common import CLUMPS_GREY, CLUMPS_TEXT, FONT, PALETTE, load_data, grid, panel_letter, save_fig, style

style(legend=FONT["legend"], lw=1.2, size=FONT["tick"], legend_boost=0)
d = load_data("C1_clumps")

_blues = lambda v: plt.get_cmap("Blues")(v)  # alpha < 0 family: lightness rises with alpha
PAL = {-3.0: _blues(0.98), -1.0: _blues(0.85), -0.5: _blues(0.72), -0.3: _blues(0.6), -0.1: _blues(0.48),
       0.0: PALETTE["ink"], 0.5: PALETTE["data_single"]}  # gamma black, inverse Gaussian red
LSTY = {-3.0: "-", -1.0: (0, (4, 1.6)), -0.5: (0, (1.2, 1.4)), -0.3: (0, (5, 1.5, 1.2, 1.5)), -0.1: (0, (2.5, 1.2, 1, 1.2, 1, 1.2)),
        0.0: (0, (1.2, 1.4)), 0.5: (0, (7, 2, 1, 2, 1, 2))}  # every series has its own line style
NAMES = {-3.0: "near-identical clouds", -1.0: "discrete clouds", 0.0: "gamma", 0.5: "inverse Gaussian"}
SHORT = {-3.0: "near-identical", -1.0: "discrete clouds", 0.0: "gamma", 0.5: "inverse Gaussian"}
MEMBERS = [-3.0, -1.0, 0.0, 0.5]
DUST = PALETTE["dust_dark"]
RNG = np.random.default_rng(3)  # the gamma strip's random offsets


def strip(ax, y0, al):
    """One horizontal strip of dust for member al, with three rays going up."""
    h = 0.7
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
    """Panel (a): the sightlines of the four members."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0.2, 10.4)
    ax.axis("off")
    for i, al in enumerate(MEMBERS):
        strip(ax, 7.4 - 2.05 * i, al)
    panel_letter(ax, "a")


def panel_b(ax):
    """Panel (b): tau_V P(tau_V) for each member, with the no-cloud atom as a bar."""
    grid(ax)
    tau = np.array(d["tau"])
    for m in d["members"]:
        if m["alpha"] not in MEMBERS:
            continue
        c = PAL[m["alpha"]]
        ax.plot(tau, m["tauP"], color=c, lw=1.5, ls=LSTY[m["alpha"]], label=SHORT[m["alpha"]])
        if m["atom"] > 0:
            x0 = {-3.0: 1.4e-3, -1.0: 2.0e-3}[m["alpha"]]
            ax.bar(x0, m["atom"], width=x0 * 0.3, color=c, lw=0)
    ax.text(1.05e-3, 0.48, "no cloud", fontsize=FONT["annot"], color=CLUMPS_TEXT, ha="left", va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 20)
    ax.set_ylim(0, 2.0)
    ax.set_xlabel(r"$\tau_V$")
    ax.set_ylabel(r"$\tau_V\,P(\tau_V)$")
    ax.legend(loc="upper right", bbox_to_anchor=(0.96, 0.80), frameon=False, handlelength=0.8, handletextpad=0.4, labelspacing=0.1, borderaxespad=0.0)
    panel_letter(ax, "b", x=0.07)


def panel_c(ax):
    """Panel (c): the unobscured fraction f_u against the relative variance nu, for the alpha < 0 members."""
    grid(ax)
    for f in d["fu_curves"]:
        ax.plot(d["nu_grid"], f["fu"], color=PAL[f["alpha"]], lw=1.3, ls=LSTY[f["alpha"]], label=rf"$\alpha={f['alpha']:g}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-3, 10)
    ax.set_ylim(1e-4, 1)
    ax.set_xlabel(r"relative variance $\nu$")
    ax.set_ylabel(r"$f_u$")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.86), frameon=False, handlelength=0.5, handletextpad=0.3, labelspacing=0.0,
              borderaxespad=0.0, borderpad=0.0)
    panel_letter(ax, "c")


def panel_d(ax):
    """Panel (d): A_lambda/A_V against wavelength in micron, for each member and the screen."""
    grid(ax)
    lam = np.array(d["lam"]) / 1e4
    ax.plot(lam, d["screen_curve"], color=CLUMPS_GREY, lw=0.9, ls=(0, (2, 1.5)), label="screen")
    for m in d["members"]:
        if m["alpha"] in MEMBERS:
            ax.plot(lam, m["curve"], color=PAL[m["alpha"]], lw=1.5, ls=LSTY[m["alpha"]])
    ax.set_xscale("log")
    ax.set_xlim(0.125, 1.0)
    ax.set_xticks([0.2, 0.3, 0.5, 1.0])
    ax.set_xticklabels(["0.2", "0.3", "0.5", "1"])
    ax.minorticks_off()
    ax.set_xlabel(r"$\lambda$ [$\mu$m]")
    ax.set_ylabel(r"$A_\lambda/A_V$")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.12)
    ax.legend(loc="upper right", frameon=False, handlelength=1.4)
    panel_letter(ax, "d")


fig, axs = plt.subplots(1, 4, figsize=(7.1, 2.25), gridspec_kw=dict(width_ratios=[1.45, 1, 1, 1]))
plt.subplots_adjust(left=0.01, right=0.995, top=0.88, bottom=0.2, wspace=0.42)
panel_a(axs[0])
panel_b(axs[1])
panel_c(axs[2])
panel_d(axs[3])
save_fig(fig, "C1_clumps")
