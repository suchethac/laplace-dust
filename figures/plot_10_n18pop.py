"""Figure G1: attenuation curves normalized at 3000 A for the WD01 Milky Way grains of N18 (f_C = 1), against the N18 median and its
range, with the model: the bands of the star formation histories alone and of the full geometry drawn over the prior ranges."""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple

import style as figstyle
from common import FONT, PALETTE, grid, load_data, save_fig_exact

figstyle.use()
plt.rcParams.update({"font.size": FONT["tick"], "axes.labelsize": FONT["label"], "xtick.labelsize": FONT["tick"],
                     "ytick.labelsize": FONT["tick"], "legend.fontsize": FONT["legend"],
                     "lines.linewidth": 1.1, "axes.linewidth": 0.6, "hatch.linewidth": 0.4})
G = load_data("10_n18pop")
lam = np.asarray(G["lam"]) / 1e4  # um
xq = np.asarray(G["wavelength_um_inv"])  # 1/um
N18_X0 = 1e4 / 3000.0  # 1/um: the normalization point
N18_X_TAPER = 3.52  # the first column where both dashed N18 lines are separated
ok = xq >= N18_X0 - 1e-9  # band and median drawn from 3000 A blueward
n18 = G["n18"]
n18_med = np.asarray(n18["median"])
n18_lo = np.asarray(n18["lower"]).copy()
n18_hi = np.asarray(n18["upper"]).copy()
# the band tapers to zero width at 3000 A, as the normalization requires (the digitized dashed lines merge into the median there)
_j = int(np.argmin(np.abs(xq - N18_X_TAPER)))
_taper = (xq >= N18_X0 - 1e-9) & (xq < xq[_j])
_f = (xq[_taper] - N18_X0) / (xq[_j] - N18_X0)
n18_hi[_taper] = n18_med[_taper] + _f * (n18_hi[_j] - n18_med[_j])
n18_lo[_taper] = n18_med[_taper] - _f * (n18_med[_j] - n18_lo[_j])
row_i = G["rows"]["i"]  # the model with the SFHs alone
row_ii = G["rows"]["iv"]  # the model with the full prior geometry
MODEL_I, MODEL_PALE, N18_GREY = PALETTE["model"], PALETTE["model_pale"], PALETTE["grey"]
fig, ax = plt.subplots(figsize=(3.35, 2.45))
grid(ax)
# N18: a grey band, a black median
n18_band = ax.fill_between(lam[ok], n18_lo[ok], n18_hi[ok], facecolor=N18_GREY, edgecolor=PALETTE["ref"], alpha=0.4, linewidth=0.4, zorder=1)
n18_line, = ax.plot(lam[ok], n18_med[ok], color="black", lw=1.3, zorder=6)
# the model with the full geometry: a hatched pale band, a dashed median
ii_band = ax.fill_between(lam, row_ii["p16"], row_ii["p84"], facecolor=MODEL_PALE, edgecolor=MODEL_I, hatch="////", linewidth=0.3, alpha=0.9, zorder=2)
ii_line, = ax.plot(lam, row_ii["p50"], color=MODEL_I, ls="--", lw=1.3, zorder=5)
# the model with the SFHs alone: a narrow pale band, a solid median
i_band = ax.fill_between(lam, row_i["p16"], row_i["p84"], facecolor=MODEL_PALE, edgecolor=MODEL_I, linewidth=0.3, alpha=0.9, zorder=3)
i_line, = ax.plot(lam, row_i["p50"], color=MODEL_I, ls="-", lw=1.4, zorder=5)
ax.plot([3000 / 1e4] * 2, [0, 1.0], color="0.4", lw=0.5, ls=":", zorder=1)  # the normalization marker
ax.set_xscale("log")
ax.set_xlim(0.12, 1.0)
ax.set_ylim(0, 3.7)
ax.set_xticks([0.15, 0.2, 0.3, 0.5, 1.0])
ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["0.15", "0.2", "0.3", "0.5", "1"]))
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel(r"wavelength [$\mu$m]")
ax.set_ylabel(r"$A_\lambda / A_{3000}$")
handles = [(n18_band, n18_line), (i_band, i_line), (ii_band, ii_line)]
labels = ["N18, median $\\pm1\\sigma$", "model, SFHs alone", "model, full geometry"]
ax.text(0.97, 0.45, r"$f_{\rm C} = 1$ (WD01 MW, as N18)", transform=ax.transAxes, ha="right", va="center", fontsize=FONT["legend"])
ax.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=None)}, loc="upper right", frameon=True, facecolor="white",
          edgecolor="none", framealpha=0.9, handlelength=1.4, handletextpad=0.4, borderaxespad=0.2)
fig.tight_layout(pad=0.3)
save_fig_exact(fig, "10_n18pop")
