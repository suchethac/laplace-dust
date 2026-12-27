"""Figure D2 (fig:tng50_skirt_residuals): Residuals of the particle-column attenuation against the radiative transfer in each
band, for the 186 dusty TNG50-SKIRT images.  In each band, one box shows the residual of the relation eta(i) = 0.49 + 0.35 cos i
for the absolute scattering index, and the other the residual of the index fitted to each image.  The boxes span the 16-84%
range about the median, and the whiskers the 2.5-97.5% range.  The legend gives the rms over the 16 bands of each case.
Reads laplace_dust/data/figdata/D2_tng50_skirt_residuals.json.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from common import FONT, PALETTE, grid, load_data, save_fig_exact, style

style(legend=FONT["legend"], lw=1.2, size=FONT["tick"], legend_boost=0)
REF = PALETTE["ref"]
BLUE, BLUE_PALE = PALETTE["data"], PALETTE["data_pale"]
CRIMSON = PALETTE["model"]
TICK, LEG, LAB = FONT["tick"], FONT["legend"], FONT["label"]  # pt: ticks, legends, axis labels
d = load_data("D2_tng50_skirt_residuals")
bands = list(d["bands"])
R = d["resid_dusty"]
YLIM = (-0.40, 0.15)  # the whiskers beyond the lower limit are marked by an arrow
RMS = {k: round(R[k]["rms_all_bands"], 3) for k in ("eta_i", "best")}  # printed to 3 digits


def panel_resid(a):
    """Per-band residuals of the dusty images: eta(i) and the best eta of each image."""
    grid(a)
    a.axhline(0, color=REF, lw=0.8, ls="--", zorder=1)

    def boxes(key, off, edge, fc, hatch, medc):
        st = [dict(med=R[key][x]["median"], q1=R[key][x]["p16"], q3=R[key][x]["p84"], whislo=R[key][x]["p2_5"], whishi=R[key][x]["p97_5"], fliers=[]) for x in bands]
        a.bxp(st, positions=np.arange(len(bands)) + off, widths=0.26, showfliers=False, patch_artist=True, manage_ticks=False, zorder=3,
              boxprops=dict(facecolor=fc, edgecolor=edge, lw=0.6, hatch=hatch), medianprops=dict(color=medc, lw=1.1),
              whiskerprops=dict(color=edge, lw=0.6), capprops=dict(color=edge, lw=0.6))
        for j, x in enumerate(bands):
            if R[key][x]["p2_5"] < YLIM[0]:
                a.annotate("", xy=(j + off, YLIM[0] + 0.004), xytext=(j + off, YLIM[0] + 0.05), zorder=4,
                           arrowprops=dict(arrowstyle="-|>", color=edge, lw=0.6, mutation_scale=4, shrinkA=0, shrinkB=0))

    boxes("eta_i", -0.16, CRIMSON, CRIMSON, None, "white")
    boxes("best", 0.16, PALETTE["data_single"], PALETTE["data_single"], None, "white")
    _bl = lambda b: b if b in ("FUV", "NUV") else (r"$K_s$" if b == "Ks" else rf"${b}$")
    a.set_xticks(range(len(bands)))
    a.set_xticklabels([_bl(b) for b in bands], rotation=0, fontsize=TICK)
    a.tick_params(axis="x", which="minor", bottom=False, top=False)
    a.set_xlim(-0.5, len(bands) - 0.5)
    a.set_ylim(*YLIM)
    a.set_xlabel("band (increasing wavelength)", fontsize=LAB)
    a.set_ylabel(r"$A_{\rm pred}-A_{\rm corr}$ [mag]", fontsize=LAB)
    ha = [Patch(fc=CRIMSON, ec=CRIMSON, label=rf"$\eta(i)$ (rms {RMS['eta_i']:.3f} mag)"),
          Patch(fc=BLUE_PALE, ec=BLUE, lw=0.6, label=rf"$\eta$ per image (rms {RMS['best']:.3f} mag)")]
    a.legend(handles=ha, loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=LEG, ncol=2, columnspacing=1.0, handlelength=1.6, handletextpad=0.3,
             borderpad=0.1, borderaxespad=0.1, frameon=False)
    a.tick_params(labelsize=TICK)


fig, a = plt.subplots(figsize=(7.1, 1.95))
plt.subplots_adjust(left=0.075, right=0.993, top=0.9, bottom=0.27)
panel_resid(a)
save_fig_exact(fig, "D2_tng50_skirt_residuals")
