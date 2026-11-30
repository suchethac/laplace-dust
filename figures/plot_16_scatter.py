"""Figure 16 (fig:scatter): scattering as an effective absorption, compared with Monte Carlo radiative transfer through
plane-parallel slabs.

(a) Attenuation curves of plane-parallel slabs from a Monte Carlo radiative transfer with scattering (markers), the curve of the
effective opacity at the best eta (solid) and at eta = 0 (dotted).  (b) The best eta of each slab against the viewing angle, with
its average over angles (dashed).  Reads laplace_dust/data/figdata/16_scatter.json (prep_16_scatter.py recomputes it).
"""
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # so that common.py is found from any working directory
from common import SCATTER_RUNS, load_data, save_fig_exact, style  # noqa: E402

NAME = "16_scatter"  # data file and PDF name
MARKERS = ["o", "s", "^", "D", "v", "P"]  # one marker per slab, so the slabs do not rely on color alone


def short(label):
    """Shorter slab names for the legends."""
    return label.replace("stars mixed with dust", "mixed").replace("dust screen above stars", "layer").replace("dust layer above stars", "layer")


style(legend=7, lw=1.4)  # the paper's style
d = load_data(NAME)  # the shipped data
x = d["inv_lam"]  # 1 / lambda in um^-1
fig, ax = plt.subplots(2, 1, figsize=(3.35, 4.1))  # one column, two panels stacked
for r, c, m in zip(d["runs"], SCATTER_RUNS, MARKERS):
    ax[0].plot(x, r["mc_curve"], m, ms=3.5, color=c, label=short(r["label"]) + f" ($\\eta^*$={r['best_eta']:.2f})")  # Monte Carlo
    ax[0].plot(x, r["fit_curve"], "-", color=c, lw=1)  # the effective opacity at the best eta
    ax[0].plot(x, r["eta0_curve"], ":", color=c, lw=0.8)  # the extinction curve (eta = 0)
    ax[1].plot(r["cos_i"], r["eta_star"], m + "-", color=c, ms=3)  # best eta at each viewing angle
    ax[1].axhline(r["best_eta"], color=c, lw=0.6, ls="--")  # its average over angles
ax[0].set_xlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]")
ax[0].set_ylabel(r"$A_\lambda/A_V$")
ax[0].set_ylim(0, 7.8)
ax[0].legend(fontsize=7.5, loc="upper left", labelspacing=0.2, handletextpad=0.3, ncol=2, columnspacing=0.6, handlelength=1.0)
handles = [Line2D([], [], color=c, ls="--", lw=0.8, marker=m, ms=3.5, label=short(r["label"]) + f": {r['best_eta']:.2f}")
           for r, c, m in zip(d["runs"], SCATTER_RUNS, MARKERS)]  # one legend entry per dashed average line
ax[1].legend(handles=handles, fontsize=7.5, loc="upper left", ncol=2, columnspacing=0.6, handlelength=1.8, handletextpad=0.3,
             labelspacing=0.2, borderaxespad=0.2, title="average over viewing angles (dashed)", title_fontsize=7.5, frameon=False)
ax[1].set_xlabel(r"$\cos i$ (0 = edge-on)")
ax[1].set_ylabel(r"best scattering index $\eta^*$")
ax[1].set_ylim(-0.05, 2.25)
for a, t in zip(ax, ("(a) Monte Carlo attenuation curves", "(b) Best index by viewing angle")):
    a.set_title(t, loc="left")  # panel titles
fig.tight_layout()
save_fig_exact(fig, NAME)  # 3.35 in wide, as printed
