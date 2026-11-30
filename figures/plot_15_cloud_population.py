"""Figure 15 (fig:cloud_population): the clump family built from a population of independent clouds.

(a) The per-cloud column spectrum x n_c(x) for clouds whose number falls as R^-xi with size (xi = 2.5, 3, 3.5) at constant density,
with the power laws x^(-alpha), alpha = xi - 3.
(b) The transmission T(s) of the total column through the population (Monte Carlo, xi = 3, constant density) against the clump family
at the formula alpha = 0 (with theta from the variance) and at the effective alpha fitted over s = 0.03 to 6, with the residual in
magnitudes in the panel below. Line styles and ordered lightness keep the figure readable in black and white.
The file saves one PDF: 15_cloud_population.pdf. Reads laplace_dust/data/figdata/15_cloud_population.json.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # so that common.py is found from any working directory
from common import CLOUD_CASES, CLOUD_CURVES, load_data, save_fig_exact, style  # noqa: E402

NAME = "15_cloud_population"  # data file and PDF name
# the three size distributions: colour and line style of each
CASES = [("p=2.5,q=0", CLOUD_CASES[0], "-"), ("p=3,q=0", CLOUD_CASES[1], (0, (4, 1.6))), ("p=3.5,q=0", CLOUD_CASES[2], (0, (1.2, 1.4)))]

style(size=8.5)  # the paper's style and base font
plt.rcParams.update({"axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})  # label and tick sizes

d = load_data(NAME)  # the shipped data
fig = plt.figure(figsize=(3.35, 3.0))  # one column, compact, with the two panels stacked
a = fig.add_subplot(fig.add_gridspec(1, 1, left=0.18, right=0.97, top=0.935, bottom=0.62)[0])  # panel (a) on top
g2 = fig.add_gridspec(2, 1, left=0.18, right=0.97, top=0.45, bottom=0.125, height_ratios=[1.0, 0.33], hspace=0.07)  # panel (b) and its residual
b = fig.add_subplot(g2[0])  # the transmission panel
r = fig.add_subplot(g2[1], sharex=b)  # the residual panel, sharing the x axis of (b)
for key, c, ls in CASES:  # one line per size distribution
    e = d["cases"][key]  # its data
    x = np.array(e["xs"])  # the column through one cloud, in units of the maximum
    nu = np.array(e["nu"])  # the per-cloud spectrum
    y = x * nu  # x times the spectrum
    y = y / np.interp(0.03, x, y)  # normalized at x = 0.03
    a.plot(x, y, color=c, ls=ls, lw=1.4, label=rf"$\xi = {e['p']:g}$: $\alpha={e['alpha_formula']:+.1f}$")  # the spectrum
    a.plot(x, (x / 0.03) ** (-e["alpha_formula"]), color=c, lw=0.6, alpha=0.6)  # the power law of the same alpha, thin
a.set_xscale("log")  # logarithmic column axis
a.set_yscale("log")  # logarithmic spectrum axis
a.set_xlim(1e-3, 1.2)  # column range
a.set_ylim(0.003, 20)  # spectrum range
a.set_xlabel(r"column through one cloud $x$ (units of $X_{\max}$)")  # x axis label
a.set_ylabel(r"$x\,n_c(x)$, normalized")  # y axis label
a.legend(loc="lower center", bbox_to_anchor=(0.6, 0.0), frameon=False, fontsize=7.5, labelspacing=0.15, handlelength=2.0)  # legend in the lower middle

e = d["cases"]["p=3,q=0"]  # the population used in panel (b)
S = np.array(d["s"])  # the column grid in units of the mean column
lnT_mc = np.array(e["lnT_mc"])  # ln T of the Monte Carlo population
f = e["mc_fit"]  # the fitted family parameters
x = e["extended_fit"]  # the fit over the extended range
lnT_ts = lambda s, th, al: -np.log1p(th * s) / th if abs(al) < 1e-9 else -np.expm1(al * np.log1p(th * s)) / (al * th)  # ln T of the family
CUR = [("population (Monte Carlo)", lnT_mc, CLOUD_CURVES[0], "-", 2.2),  # the population, solid and thick
       (rf"family, $\alpha=0$, $\theta$ from variance", lnT_ts(S, e["mc_var"], 0.0), CLOUD_CURVES[1], (0, (4, 1.6)), 1.3),  # alpha = 0
       (rf"family, effective $\alpha={f['alpha']:.1f}$", lnT_ts(S, f["theta"], f["alpha"]), CLOUD_CURVES[2], (0, (1.2, 1.2)), 1.5)]  # fitted
for lab, lt, c, ls, lw in CUR:  # each line and its residual
    b.plot(S, np.exp(lt), color=c, ls=ls, lw=lw, label=lab)  # the transmission
    if lt is not lnT_mc:  # the population is the reference, so it has no residual
        r.plot(S, -2.5 / np.log(10) * (lt - lnT_mc), color=c, ls=ls, lw=lw)  # the difference in magnitudes
r.axhline(0, color=CLOUD_CASES[0], lw=0.6)  # zero residual line
b.set_xscale("log")  # logarithmic s axis
b.set_xlim(0.03, 6)  # s range
b.set_ylabel(r"$T(s)$")  # transmission axis label
b.tick_params(labelbottom=False)  # the residual panel carries the x labels
b.legend(loc="lower left", frameon=False, handlelength=1.8, fontsize=7.5, labelspacing=0.1, borderaxespad=0.15, handletextpad=0.4)  # legend
b.set_title(rf"fit to $s\leq3\times10^4$: $\alpha={x['alpha']:.2f}$", loc="right", fontsize=8, pad=2)  # the fit's alpha
r.set_xlabel(r"$s$ (units of 1/mean column)")  # x axis label of the residual
r.set_ylabel(r"$\Delta A$ (mag)")  # residual axis label
for ax, lab in ((a, "(a)"), (b, "(b)")):  # the panel letters
    ax.set_title(lab, loc="left", fontsize=9, pad=2)  # above the axes, at the left
save_fig_exact(fig, NAME)  # save at the printed size
