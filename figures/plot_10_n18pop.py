"""Figure 10: attenuation curves normalized at 3000 A for the WD01 Milky Way grains of N18 (f_C = 1): the N18 median and its
+/-1 sigma band (gray), and 250 model galaxies with UniverseMachine star formation histories, colored by their A_V (plasma colormap: yellow for little dust), with the median of the model (dashed) and the Milky Way extinction curve (dotted)."""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.legend_handler import HandlerTuple

import style as figstyle
from common import FONT, grid, load_data, save_fig_exact

figstyle.use()
plt.rcParams.update({"font.size": FONT["tick"], "axes.labelsize": FONT["label"], "xtick.labelsize": FONT["tick"],
                     "ytick.labelsize": FONT["tick"], "legend.fontsize": FONT["legend"],
                     "lines.linewidth": 1.1, "axes.linewidth": 0.6, "hatch.linewidth": 0.4})
G = load_data("10_n18pop")
lam = np.asarray(G["lam_um"])  # um
xq = np.asarray(G["wavelength_um_inv"])  # 1/um
N18_X0 = 1e4 / 3000.0  # 1/um: the normalization point
N18_X_TAPER = 3.72  # first column blueward of the narrow spike at 2800 A in N18's own 1-sigma lines
ok = xq >= N18_X0 - 1e-9  # band and median drawn from 3000 A blueward
n18_med = np.asarray(G["n18"]["median"])
n18_lo = np.asarray(G["n18"]["lower"]).copy()
n18_hi = np.asarray(G["n18"]["upper"]).copy()
# the band tapers to zero width at 3000 A, as the normalization requires
_j = int(np.argmin(np.abs(xq - N18_X_TAPER)))
_taper = (xq >= N18_X0 - 1e-9) & (xq < xq[_j])
_f = (xq[_taper] - N18_X0) / (xq[_j] - N18_X0)
n18_hi[_taper] = n18_med[_taper] + _f * (n18_hi[_j] - n18_med[_j])
n18_lo[_taper] = n18_med[_taper] - _f * (n18_med[_j] - n18_lo[_j])
curves = np.asarray(G["curves"])
curves_AV = np.asarray(G["curves_AV"])
model_med = np.asarray(G["model_median"])

fig, ax = plt.subplots(figsize=(3.35, 2.3))
grid(ax)
n18_band = ax.fill_between(lam[ok], n18_lo[ok], n18_hi[ok], facecolor="0.8", edgecolor="0.25", linewidth=0.8, zorder=1)
for e in (n18_lo, n18_hi):  # the band edges again, above the model lines
    ax.plot(lam[ok], e[ok], color="0.25", lw=0.8, zorder=4)
n18_line, = ax.plot(lam[ok], n18_med[ok], color="black", lw=1.3, zorder=6)
cmap = LinearSegmentedColormap.from_list("paper_curves", plt.get_cmap("plasma_r")(np.linspace(0.12, 1, 256)))  # plasma reversed, no palest yellow
lines = LineCollection([np.c_[lam, c] for c in curves], cmap=cmap, norm=LogNorm(0.03, 3), lw=0.6, alpha=0.6, zorder=3)
lines.set_array(curves_AV)
ax.add_collection(lines)
ax.plot(lam, model_med, color="white", ls="--", lw=2.6, zorder=5)
med_line, = ax.plot(lam, model_med, color="#08306b", ls="--", lw=1.5, zorder=6)
ext = np.asarray(G["extinction_curve"])
ax.plot(lam, ext, color="white", lw=2.8, zorder=5)
ext_line, = ax.plot(lam, ext, color="#00913f", ls=(0, (1, 0.8)), lw=1.8, zorder=6.5)
ax.set_xscale("log")
ax.set_xlim(0.125, 0.5)
ax.set_ylim(0, 3.9)
ax.set_xticks([0.15, 0.2, 0.3, 0.4, 0.5])
ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["0.15", "0.2", "0.3", "0.4", "0.5"]))
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel(r"wavelength [$\mu$m]")
ax.set_ylabel(r"$A_\lambda / A_{3000}$")
ax.add_artist(ax.legend([ext_line], ["MW extinction curve"], loc="lower left", frameon=False, handlelength=1.4, handletextpad=0.4,
                        borderaxespad=0.2))
ax.legend([(n18_band, n18_line), med_line], ["Narayanan+18", "Laplace dust model"],
          handler_map={tuple: HandlerTuple(ndivide=None)}, loc="upper right", frameon=True, facecolor="white", edgecolor="none",
          framealpha=0.9, handlelength=1.4, handletextpad=0.4, borderaxespad=0.4, borderpad=0.05, labelspacing=0.3)
cb = fig.colorbar(lines, ax=ax, pad=0.02, aspect=25)
cb.solids.set_alpha(1)
cb.set_label(r"$A_V$ of model galaxies [mag]")
cb.set_ticks([0.03, 0.1, 0.3, 1, 3])
cb.set_ticklabels(["0.03", "0.1", "0.3", "1", "3"])
cb.minorticks_off()
fig.tight_layout(pad=0.3)
save_fig_exact(fig, "10_n18pop")
