"""Figure E1: scattering as an effective absorption, against Monte Carlo radiative transfer through plane-parallel slabs.
One panel of orientation-averaged attenuation curves A_lambda/A_V for two geometries (stars mixed with dust, and a dust
layer above the stars) at two optical depths each: the Monte Carlo points, the model at the best scattering index eta*
(solid lines), and the model with the scattered light lost, eta = 0 (dotted lines). Each run has its own marker and color."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import CAT, FONT, PALETTE, load_data, save_fig_exact, style

style(legend=FONT["legend"], lw=1.4)
d = load_data("E1_scatter")
x = d["inv_lam"]
NAMES = {"mixed": "mixed", "screen": "layer"}
COLORS = [CAT[0], CAT[1], PALETTE["data_single"], "#7a1a1a"]  # mixed slabs blue, layers red
MARKERS = ["o", "s", "^", "D"]  # distinct markers, so the runs do not rely on color alone

fig, ax = plt.subplots(figsize=(3.35, 2.6))
slabs = []
for r, c, m in zip(d["runs"], COLORS, MARKERS, strict=True):
    ax.plot(x, r["mc_curve"], m, ms=4, color=c)
    ax.plot(x, r["fit_curve"], "-", color=c, lw=1)
    ax.plot(x, r["eta0_curve"], ":", color=c, lw=1)
    slabs.append(Line2D([], [], color=c, marker=m, ms=4, lw=1, label=rf"{NAMES[r['geometry']]}, $\tau_0={r['tau_V']}$"))
kinds = [Line2D([], [], color="k", marker="o", ms=4, ls="none", label="Monte Carlo"),
         Line2D([], [], color="k", ls="-", lw=1, label=r"model, best $\eta$"),
         Line2D([], [], color="k", ls=":", lw=1, label=r"scattered light lost ($\eta=0$)")]
ax.legend(handles=kinds, loc="upper left", fontsize=FONT["legend"], frameon=False, handlelength=1.4, handletextpad=0.4, labelspacing=0.2, borderaxespad=0.3)
ax.add_artist(ax.get_legend())
ax.legend(handles=slabs, loc="lower right", ncol=2, fontsize=FONT["legend"], frameon=False, columnspacing=0.8, handlelength=1.2, handletextpad=0.3, labelspacing=0.15,
          borderaxespad=0.2)
ax.set_xlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]"); ax.set_ylabel(r"$A_\lambda/A_V$"); ax.set_ylim(0, 6.4)
fig.tight_layout(pad=0.3)
save_fig_exact(fig, "E1_scatter")
