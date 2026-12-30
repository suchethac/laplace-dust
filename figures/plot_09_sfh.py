"""Figure 09: the attenuation curves A_lambda / A_3000 of 250 UniverseMachine galaxies at fixed dust (f_C = 1), colored by their
sSFR (plasma colormap: yellow for low sSFR, dark purple for high), with three parametric star formation histories (delayed, constant and burst) in black
and the Milky Way extinction curve in green."""
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from common import FONT, MW_EXTINCTION, grid, load_data, save_fig_exact, style

style(size=FONT["label"], lw=1.2, legend=FONT["legend"], legend_boost=0.0)  # every text at least 10 pt
plt.rcParams.update({"axes.labelsize": FONT["label"], "xtick.labelsize": FONT["tick"], "ytick.labelsize": FONT["tick"],
                     "legend.fontsize": FONT["legend"], "axes.titlesize": FONT["title"]})
s = load_data("09_sfh")
lam = np.asarray(s["lam_um"])
lim = (1e-12, 3e-10)  # the sSFR range of the color bar [yr^-1]
fig, ax = plt.subplots(figsize=(3.35, 2.45))
grid(ax)
cmap = LinearSegmentedColormap.from_list("paper_curves", plt.get_cmap("plasma_r")(np.linspace(0.12, 1, 256)))  # plasma reversed, no palest yellow
lc = LineCollection([np.c_[lam, c] for c in s["curves"]], cmap=cmap, norm=LogNorm(*lim), lw=0.6, alpha=0.8, zorder=3)
lc.set_array(np.clip(s["curves_ssfr"], *lim))
ax.add_collection(lc)
for key, lab, ls in (("delayed, tau 1 Gyr", r"delayed, $\tau_{\rm SF}=1$ Gyr", "--"), ("constant, 10 Gyr", "constant, 10 Gyr", "-"),
                     ("burst, 30 Myr", "burst, 30 Myr", ":")):
    ax.plot(lam, s["parametric"][key], color="black", ls=ls, lw=1.5, zorder=6, label=lab)
ax.plot(lam, s["extinction_curve"], zorder=5.5, **MW_EXTINCTION)
ax.set_xscale("log")
ax.set_xlim(0.125, 0.5)
ax.set_ylim(0, 4.35)
ax.set_yticks([0, 1, 2, 3, 4])
ax.set_xticks([0.15, 0.2, 0.3, 0.4, 0.5])
ax.xaxis.set_major_formatter(mt.FixedFormatter(["0.15", "0.2", "0.3", "0.4", "0.5"]))
ax.xaxis.set_minor_formatter(mt.NullFormatter())
ax.set_xlabel(r"wavelength [$\mu$m]")
ax.set_ylabel(r"$A_\lambda / A_{3000}$")
ax.legend(loc="upper right", frameon=False, handlelength=1.8, handletextpad=0.4, borderaxespad=0.2, labelspacing=0.25)
cb = fig.colorbar(lc, ax=ax, pad=0.02, aspect=25)
cb.solids.set_alpha(1)
cb.set_label(r"sSFR [yr$^{-1}$]")
cb.set_ticks([1e-12, 1e-11, 1e-10])
cb.minorticks_off()
fig.tight_layout(pad=0.3)
save_fig_exact(fig, "09_sfh")
