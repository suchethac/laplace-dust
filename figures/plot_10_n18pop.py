"""Figure 10 (fig:n18pop): attenuation curves normalised at 3000 A, at one extinction curve, the WD01 Milky Way mixture of N18 (f_C = 1).
The gray band and black line are the N18 median and the +/-1 sigma range (their Figure 9). The filled band is the 16-84% range of the
model with only the SFHs varying, and the hatched band adds the geometry drawn over the prior ranges of the fit, including those of the
birth-cloud column and clump depth. Reads load_data("10_n18pop") and writes figures/output/10_n18pop.pdf.
"""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple

from common import FONT, PALETTE, grid, load_data, save_fig_exact
from style import use

use()
plt.rcParams.update({"font.size": FONT["tick"], "axes.labelsize": FONT["label"], "xtick.labelsize": FONT["tick"],
                     "ytick.labelsize": FONT["tick"], "legend.fontsize": FONT["legend"], "lines.linewidth": 1.1,
                     "axes.linewidth": 0.6, "hatch.linewidth": 0.4})

MODEL_I = PALETTE["model"]  # the Laplace dust model: orange line with a light orange band
MODEL_PALE = PALETTE["model_pale"]
N18_GREY = PALETTE["grey"]
N18_X0 = 1e4 / 3000.0  # 1/um: normalisation point

d = load_data("10_n18pop")
lam = np.asarray(d["lam"]) / 1e4  # um
xq = np.asarray(d["wavelength_um_inv"])  # 1/um
n18_med = np.asarray(d["n18"]["median"])
n18_lo = np.asarray(d["n18"]["lower"])
n18_hi = np.asarray(d["n18"]["upper"])
ok = xq >= N18_X0 - 1e-9  # the N18 band and median are drawn from 3000 A blueward
# Near 3000 A the dashed 1-sigma lines of N18 Fig. 9 merge with their median line, so the band keeps the digitized edges for
# 1/lambda >= 3.52 um^-1 (2841 A) and between 3000 and 2841 A its half-widths shrink linearly to zero at 3000 A (interpolated)
N18_X_TAPER = 3.52  # the first column where both dashed lines are separated from the median line
_j = int(np.argmin(np.abs(xq - N18_X_TAPER)))
_taper = (xq >= N18_X0 - 1e-9) & (xq < xq[_j])
_f = (xq[_taper] - N18_X0) / (xq[_j] - N18_X0)
n18_hi, n18_lo = n18_hi.copy(), n18_lo.copy()
n18_hi[_taper] = n18_med[_taper] + _f * (n18_hi[_j] - n18_med[_j])
n18_lo[_taper] = n18_med[_taper] - _f * (n18_med[_j] - n18_lo[_j])
FC = float(d["f_C"])
row_i, row_ii = d["rows"]["i"], d["rows"]["iv"]

fig, ax = plt.subplots(figsize=(3.35, 2.75))
grid(ax)
n18_band = ax.fill_between(lam[ok], n18_lo[ok], n18_hi[ok], facecolor=N18_GREY, edgecolor=PALETTE["ref"], alpha=0.4, linewidth=0.4, zorder=1)
n18_line, = ax.plot(lam[ok], n18_med[ok], color="black", lw=1.3, zorder=6)
ii_band = ax.fill_between(lam, row_ii["p16"], row_ii["p84"], facecolor=MODEL_PALE, edgecolor=MODEL_I, hatch="////", linewidth=0.3, alpha=0.9, zorder=2)
ii_line, = ax.plot(lam, row_ii["p50"], color=MODEL_I, ls="--", lw=1.3, zorder=5)
i_band = ax.fill_between(lam, row_i["p16"], row_i["p84"], facecolor=MODEL_PALE, edgecolor=MODEL_I, linewidth=0.3, alpha=0.9, zorder=3)
i_line, = ax.plot(lam, row_i["p50"], color=MODEL_I, ls="-", lw=1.4, zorder=5)
ax.plot([3000 / 1e4] * 2, [0, 1.0], color="0.4", lw=0.5, ls=":", zorder=1)  # normalisation marker
ax.set_xscale("log")
ax.set_xlim(0.12, 1.0)
ax.set_ylim(0, 4.9)
ax.set_xticks([0.15, 0.2, 0.3, 0.5, 1.0])
ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["0.15", "0.2", "0.3", "0.5", "1"]))
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel(r"wavelength [$\mu$m]")
ax.set_ylabel(r"$A_\lambda / A_{3000}$")
handles = [(n18_band, n18_line), (i_band, i_line), (ii_band, ii_line)]
labels = ["N18, median and $\\pm1\\sigma$", "model, SFHs alone", "model, SFHs and full prior geometry"]
ax.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=None)}, loc="upper right",
          title=(r"$f_C = 1$ (WD01 MW, as N18)" if FC == 1.0 else r"$f_C = %.2f$ (fitted, $z\sim0$)" % FC),
          title_fontsize=FONT["legend"], frameon=True, facecolor="white", edgecolor="none", framealpha=0.9,
          handlelength=2.0, borderaxespad=0.3)
fig.tight_layout(pad=0.3)
save_fig_exact(fig, "10_n18pop")
