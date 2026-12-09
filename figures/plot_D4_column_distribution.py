"""Figure D4 (fig:column_distribution): attenuation of the edge-on image of subhalo 599865 (i = 84 deg, eta = 0.58, clearing time 3 Myr,
as drawn), A_lambda in magnitudes against wavelength. Filled circles are the measured A_corr in the 16 bands, the solid line with open
squares is the exact transform of the light-weighted particle column histogram, and the dashed line with open triangles is a gamma
distribution with the mean and variance of the obscured columns in each of three age groups. Reads
laplace_dust/data/figdata/D4_column_distribution.json.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import FONT, PALETTE, load_data, save_fig_exact, style

style(legend=FONT["legend"], lw=1.0, size=FONT["tick"], legend_boost=0)
plt.rcParams.update({"font.size": FONT["tick"], "axes.labelsize": FONT["label"], "xtick.labelsize": FONT["tick"],
                     "ytick.labelsize": FONT["tick"], "legend.fontsize": FONT["legend"]})
C_MEAS = PALETTE["data"]  # measured A_corr: filled black circles
C_HIST = PALETTE["model"]  # exact transform, the Laplace dust model prediction: dark blue, solid
C_GAM = PALETTE["ref"]  # moment-matched gamma: grey, dashed

d = load_data("D4_column_distribution")
cv, bd = d["curve"], d["bands"]
names = sorted(bd, key=lambda b: bd[b]["pivot_A"])
lam_b = np.array([bd[b]["pivot_A"] for b in names]) / 1e4
lam_c = np.array(cv["wavelength_A"]) / 1e4

fig, ax = plt.subplots(figsize=(3.4, 2.6))
fig.subplots_adjust(left=0.125, right=0.985, bottom=0.15, top=0.975)
ax.plot(lam_c, cv["A_hist"], color=C_HIST, lw=1.3, ls="-", zorder=3)
ax.plot(lam_c, cv["A_gamma"], color=C_GAM, lw=1.2, ls="--", zorder=2)
ax.plot(lam_b, [bd[b]["A_hist"] for b in names], ls="none", marker="s", ms=3.8, mfc="none", mec=C_HIST, mew=0.9, zorder=4)
ax.plot(lam_b, [bd[b]["A_gamma"] for b in names], ls="none", marker="^", ms=3.8, mfc="none", mec=C_GAM, mew=0.9, zorder=4)
ax.plot(lam_b, [bd[b]["A_corr"] for b in names], ls="none", marker="o", ms=3.6, color=C_MEAS, mec=C_MEAS, mew=0.5, zorder=5)
ax.set_xscale("log")
ax.set_xlim(0.13, 2.5)
ax.set_xticks([0.15, 0.3, 0.5, 1.0, 2.0])
ax.set_xticklabels(["0.15", "0.3", "0.5", "1", "2"])
ax.set_ylim(0, 2.6)
ax.minorticks_on()
ax.tick_params(which="minor", axis="x", labelbottom=False)
ax.set_xlabel(r"wavelength [$\mu$m]", labelpad=1)
ax.set_ylabel(r"$A_\lambda$ [mag]", labelpad=2)
handles = [Line2D([], [], ls="none", marker="o", ms=3.6, color=C_MEAS, mec=C_MEAS, mew=0.5, label=r"TNG50-SKIRT, $A_{\rm corr}$"),
           Line2D([], [], color=C_HIST, lw=1.3, marker="s", ms=3.8, mfc="none", mew=0.9, label="column histogram"),
           Line2D([], [], color=C_GAM, lw=1.2, ls="--", marker="^", ms=3.8, mfc="none", mew=0.9, label="moment-matched gamma")]
ax.legend(handles=handles, loc="upper right", handlelength=2.0, handletextpad=0.4, labelspacing=0.25, borderaxespad=0.3, frameon=False)
ax.text(0.03, 0.05, f"599865, $i$ = {d['inclination_deg']:.0f}°, $\\eta$ = {d['eta']:.2f}, $\\tau_{{\\rm clear}}$ = {d['tau_clear_myr']:.0f} Myr",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=FONT["annot"])
save_fig_exact(fig, "D4_column_distribution")
