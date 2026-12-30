"""Figure 02: from the extinction curve and the geometry to the galaxy attenuation curve: the column distribution, its Laplace transform, single ages and the galaxy."""

import os
import matplotlib.pyplot as plt
from common import CAT, FONT, PALETTE, load_data, panel_letter, save_fig_exact, style
style(legend=FONT["legend"], lw=1.4)
d = load_data("E1_scatter"); x = d["inv_lam"]
for r in d["runs"]: r["label"] = r["label"].replace(r"\tau_V", r"\tau_0")   # the text's symbol
# Order: black, dark blue, mid blue, then greys (dark, mid, light)
COLOURS = [CAT[0], CAT[1], PALETTE["data_single"], "#7a1a1a", "#7a8291", "#9a9ea8"]
DASH = ["--", (0, (6, 2)), (0, (3, 1.5)), (0, (5, 1.5, 1, 1.5)), (0, (1.5, 1.5)), (0, (8, 2, 1.5, 2, 1.5, 2))]

WIDE = False
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.6)) if WIDE else plt.subplots(2, 1, figsize=(3.35, 4.2), gridspec_kw=dict(height_ratios=[1, 1]))
MARKERS = ["o", "s", "^", "D", "v", "P"]                     # distinct markers, so the runs do not rely on colour alone
for r, c, m, dsh in zip(d["runs"], COLOURS, MARKERS, DASH):
    ax[0].plot(x, r["mc_curve"], m, ms=3.5, color=c, label=(r["label"].replace("dust screen", "dust layer") if WIDE else r["label"].replace("stars mixed with dust", "mixed").replace("dust screen above stars", "layer").replace("dust layer above stars", "layer")))   # eta* values are in panel (b)'s legend
    ax[0].plot(x, r["fit_curve"], "-", color=c, lw=1)
    ax[0].plot(x, r["eta0_curve"], ":", color=c, lw=0.8)
    ax[1].plot(r["cos_i"], r["eta_star"], m + "-", color=c, ms=3); ax[1].axhline(r["best_eta"], color=c, lw=0.8, ls=dsh)
ax[0].set_xlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]"); ax[0].set_ylabel(r"$A_\lambda/A_V$"); ax[0].set_ylim(0, 7.6 if WIDE else 5.3)
if WIDE: ax[0].legend(fontsize=FONT["legend"], loc="upper left", bbox_to_anchor=(0.0, 0.92), labelspacing=0.15, handletextpad=0.3, ncol=1 if WIDE else 2, columnspacing=0.4, handlelength=1.0, borderaxespad=0.1)
# average lines, each with its run's marker, name and value
from matplotlib.lines import Line2D
_short = lambda l: l.replace("stars mixed with dust", "mixed").replace("dust screen above stars", "layer").replace("dust layer above stars", "layer")
_h = [Line2D([], [], color=c, ls=dsh, lw=0.8, marker=m, ms=3.5, label=_short(r["label"]) + f": {r['best_eta']:.2f}") for r, c, m, dsh in zip(d["runs"], COLOURS, MARKERS, DASH)]
if WIDE:
    ax[1].legend(handles=_h, fontsize=FONT["legend"], loc="upper left", bbox_to_anchor=(0.0, 0.9), ncol=1, columnspacing=0.4, handlelength=3.2, handletextpad=0.3, labelspacing=0.1, borderaxespad=0.1,
                 title="dashed: mean over angles", title_fontsize=FONT["legend"], frameon=False)
else:
    KEY_H = 0.5                                              # strip height [in]
    fig.legend(handles=_h, fontsize=FONT["legend"], loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=0.5, handlelength=1.4, handletextpad=0.3,
               labelspacing=0.15, borderaxespad=0.0, title="values: mean over angles (dashed lines in b)", title_fontsize=FONT["legend"], frameon=False)
ax[1].set_xlabel(r"$\cos i$ (0 = edge-on)"); ax[1].set_ylabel(r"best scattering index $\eta^*$"); ax[1].set_ylim(-0.05, 1.6 if WIDE else 1.45)
for a, t in zip(ax, ("a", "b")): panel_letter(a, t)
fig.tight_layout(pad=0.3, h_pad=0.4, rect=(0, 0, 1, 1) if WIDE else (0, 0, 1, 1 - KEY_H / 4.2))
save_fig_exact(fig, "E1_scatter")

