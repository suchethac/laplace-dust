"""Figure 11 (fig:n18pop): A_lambda/A_3000 against wavelength at f_C = 1 (the WD01 Milky Way grain mix of N18), for the
Narayanan et al. (2018) population and two model rows of this work.

N18: the median (black line) and its +/-1 sigma band (sand), drawn from 3000 A to the blue end of the digitized range.
Model, SFHs alone (crimson, solid): a narrow band and its median.
Model, SFHs and the dust column (blue, dashed, hatched): a wide band and its median.
Bands are the 16-84 percentile range of the draws. The file saves one PDF: 11_n18pop.pdf. Reads laplace_dust/data/figdata/11_n18pop.json.
"""
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # so that common.py is found from any working directory
from common import PALETTE, load_data, save_fig_exact, style  # noqa: E402

NAME = "11_n18pop"  # data file and PDF name
N18_X0 = 1e4 / 3000.0  # 1/lambda in um^-1 of 3000 A: where the N18 band and median start
MODEL_I = PALETTE["model"]  # crimson: SFHs alone
LBLUE = PALETTE["data_pale"]  # light blue: the band of SFHs and the dust column
BLUE = PALETTE["base"]  # blue: the median of SFHs and the dust column

style(legend=7.0, lw=1.1)  # the paper's style
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                     "lines.linewidth": 1.1, "axes.linewidth": 0.6, "hatch.linewidth": 0.4})  # font and line sizes of the figure

d = load_data(NAME)  # the shipped numbers
lam = np.asarray(d["lam_um"])  # wavelength in micrometres
xq = np.asarray(d["wavelength_um_inv"])  # 1/lambda in um^-1 of each point
n18_med = np.asarray(d["n18_median"])  # N18 median, A_lambda/A_3000
n18_lo = np.asarray(d["n18_lower"])  # N18 lower edge of the band
n18_hi = np.asarray(d["n18_upper"])  # N18 upper edge of the band
ok = xq >= N18_X0 - 1e-9  # the N18 band and median are drawn from 3000 A blueward
row_i = d["model_sfh_only"]  # the model with SFHs alone
row_ii = d["model_sfh_and_column"]  # the model with SFHs and the dust column

fig, ax = plt.subplots(figsize=(3.35, 2.75))  # one column
# N18: sand band, black median
n18_band = ax.fill_between(lam[ok], n18_lo[ok], n18_hi[ok], facecolor=PALETTE["accent_mid"],
                           edgecolor=PALETTE["accent_dark"], alpha=0.75, linewidth=0.4, zorder=1)  # the +/-1 sigma band
n18_line, = ax.plot(lam[ok], n18_med[ok], color="black", lw=1.3, zorder=6)  # the N18 median
# model row ii (SFHs and the dust column): wide light-blue hatched band, dashed blue median
ii_band = ax.fill_between(lam, row_ii["p16"], row_ii["p84"], facecolor=LBLUE, edgecolor=BLUE, hatch="////", linewidth=0.3,
                          alpha=0.9, zorder=2)  # the 16-84% band
ii_line, = ax.plot(lam, row_ii["p50"], color=BLUE, ls="--", lw=1.3, zorder=5)  # the median
# model row i (SFHs alone): narrow crimson band, solid median
i_band = ax.fill_between(lam, row_i["p16"], row_i["p84"], facecolor=MODEL_I, edgecolor=MODEL_I, linewidth=0.3, alpha=0.9,
                         zorder=3)  # the 16-84% band
i_line, = ax.plot(lam, row_i["p50"], color=MODEL_I, ls="-", lw=1.4, zorder=5)  # the median
ax.axvline(3000 / 1e4, color="0.4", lw=0.5, ls=":")  # a faint dotted line at 3000 A, the normalization
ax.set_xscale("log")  # logarithmic wavelength axis
ax.set_xlim(0.12, 1.0)  # wavelength range in micrometres
ax.set_ylim(0, 3.3)  # attenuation range
ax.set_xticks([0.15, 0.2, 0.3, 0.5, 1.0])  # the tick positions
ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["0.15", "0.2", "0.3", "0.5", "1"]))  # tick labels as plain numbers
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())  # no minor tick labels
ax.set_xlabel(r"wavelength [$\mu$m]")  # x axis label
ax.set_ylabel(r"$A_\lambda / A_{3000}$")  # y axis label
handles = [(n18_band, n18_line), (i_band, i_line), (ii_band, ii_line)]  # one entry per line, band and median together
labels = ["N18, median and $\\pm1\\sigma$", "model, SFHs alone", "model, SFHs and dust column"]  # their legend texts
ax.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=None)}, loc="upper right",
          title=r"$f_C = 1$ (WD01 MW, as N18)", title_fontsize=8, frameon=True, facecolor="white", edgecolor="none",
          framealpha=0.9, handlelength=2.0, borderaxespad=0.3)  # legend in the upper right, clear of the N18 band
fig.tight_layout(pad=0.3)  # close the margins
save_fig_exact(fig, NAME)  # save at the printed size
