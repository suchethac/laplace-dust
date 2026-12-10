"""Figure D1 (fig:scatter): Monte Carlo scattering as an effective absorption, compared with Monte Carlo radiative transfer
through plane-parallel slabs.  (a) Attenuation curves averaged over viewing angles, for stars mixed with dust and for a dust
layer above the stars; points show the Monte Carlo transmission and lines the absorption-only formulation at the best
scattering index (solid) and at eta = 0 (dotted).  (b) Best scattering index at cos i = 0.15, 0.55 and 0.95 (points) and for
the average over viewing angles (dashed).  Reads load_data("D1_scatter") and writes figures/output/D1_scatter.pdf."""
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt

from common import CAT, FONT, PALETTE, load_data, panel_letter, save_fig_exact, style

style(legend=FONT["legend"], lw=1.4)
d = load_data("D1_scatter")
x = d["inv_lam"]
COLOURS = [CAT[0], CAT[1], PALETTE["data_single"], "#7a1a1a", "#7a8291", "#9a9ea8"]  # mixed runs blue, layer runs red, then greys
MARKERS = ["o", "s", "^", "D", "v", "P"]  # distinct markers, so the runs do not rely on colour alone
DASH = ["--", (0, (6, 2)), (0, (3, 1.5)), (0, (5, 1.5, 1, 1.5)), (0, (1.5, 1.5)), (0, (8, 2, 1.5, 2, 1.5, 2))]  # one dash pattern per run (greyscale)

fig, ax = plt.subplots(2, 1, figsize=(3.35, 4.6))
for r, c, m, dsh in zip(d["runs"], COLOURS, MARKERS, DASH):
    ax[0].plot(x, r["mc_curve"], m, ms=3.5, color=c, label=r["label"].replace("stars mixed with dust", "mixed").replace("dust screen above stars", "layer").replace("dust layer above stars", "layer"))
    ax[0].plot(x, r["fit_curve"], "-", color=c, lw=1)
    ax[0].plot(x, r["eta0_curve"], ":", color=c, lw=0.8)
    ax[1].plot(r["cos_i"], r["eta_star"], m + "-", color=c, ms=3)
    ax[1].axhline(r["best_eta"], color=c, lw=0.8, ls=dsh)
ax[0].set_xlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]")
ax[0].set_ylabel(r"$A_\lambda/A_V$")
ax[0].set_ylim(0, 9.5)
ax[0].legend(fontsize=FONT["legend"], loc="upper left", bbox_to_anchor=(0.0, 0.92), labelspacing=0.15, handletextpad=0.3, ncol=2, columnspacing=0.4, handlelength=1.0, borderaxespad=0.1)

_short = lambda l: l.replace("stars mixed with dust", "mixed").replace("dust screen above stars", "layer").replace("dust layer above stars", "layer")
_handles = [Line2D([], [], color=c, ls=dsh, lw=0.8, marker=m, ms=3.5, label=_short(r["label"]) + f": {r['best_eta']:.2f}") for r, c, m, dsh in zip(d["runs"], COLOURS, MARKERS, DASH)]
ax[1].legend(handles=_handles, fontsize=FONT["legend"], loc="upper left", bbox_to_anchor=(0.0, 0.9), ncol=1, columnspacing=0.4, handlelength=3.2, handletextpad=0.3, labelspacing=0.1, borderaxespad=0.1,
             title="dashed: mean over angles", title_fontsize=FONT["legend"], frameon=False)
ax[1].set_xlabel(r"$\cos i$ (0 = edge-on)")
ax[1].set_ylabel(r"best scattering index $\eta^*$")
ax[1].set_ylim(-0.05, 3.6)
for a, t in zip(ax, ("a", "b")):
    panel_letter(a, t)
fig.tight_layout()
save_fig_exact(fig, "D1_scatter")
