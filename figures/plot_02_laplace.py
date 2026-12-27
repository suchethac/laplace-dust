"""Figure 02: from the extinction curve and the geometry to the galaxy attenuation curve: the column distribution, its Laplace transform, single ages and the galaxy."""

import os, sys, numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
from common import LAPLACE_CMAP, LAPLACE_MARKS, LAPLACE_SLICES, load_data, save_fig_exact, style
style(size=8.3, legend=6.0)
plt.rcParams.update({"axes.grid": False, "axes.titlesize": 9.0})
LAPLACE_MARKS = dict(LAPLACE_MARKS, V="#1b4f8a")                    # the V mark keeps the old data blue (the shared data colour is now black)
plt.rcParams.update({"axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "xtick.major.size": 2.3, "ytick.major.size": 2.3, "xtick.minor.visible": False, "ytick.minor.visible": False})
d = load_data("02_laplace")
CMAP, A_MAX, Y_MAX, K_MAX = plt.get_cmap(LAPLACE_CMAP), 3.0, 5.0, 4.0
AGE_LABEL = r"Age $\log_{10}t$ [yr]"; LAM_LABEL = r"$1/\lambda\ [\mu\mathrm{m}^{-1}]$"
MARK_LINE = dict(lw=1.1, ls=(0, (2.2, 1.6)))
age_extent = [d["lt_edges"][0], d["lt_edges"][-1]]
for s_ in d["slices"]: s_["colour"] = LAPLACE_SLICES[s_["label"]]     # colours baked in figdata (V was green) come from palette.py
for m_ in d["marks"]: m_["colour"] = LAPLACE_MARKS[m_["name"]]

FIG_H = 2.36
fig = plt.figure(figsize=(7.1, FIG_H))                 # 7.1 in exactly (two columns)
widths = [1, 0.5, 1, 0.5, 1, 0.5, 1, 0.5, 1]                              # panels and equal gaps
grid = fig.add_gridspec(1, len(widths), width_ratios=widths, left=0.052, right=0.993, top=1 - 0.802 / FIG_H, bottom=0.338 / FIG_H, wspace=0)
ax = {k: fig.add_subplot(grid[0, i]) for k, i in zip("abcde", [0, 2, 4, 6, 8])}
for a in ax.values(): a.set_box_aspect(1)

# (a) extinction curve ---------------------------------------------------------------------------
ax["a"].plot(d["inv_lam"], d["extinction"], color="k", lw=1.1)
ax["a"].set_xlim(0.3, 8); ax["a"].set_ylim(0, Y_MAX)
ax["a"].set_xlabel(LAM_LABEL, labelpad=1); ax["a"].set_ylabel(r"$\hat\kappa_\lambda=\kappa_\lambda/\kappa_V$", labelpad=1)
ax["a"].set_title("(a) Extinction curve\nalong a sightline", pad=7, linespacing=1.0)
# (b) optical depth distribution -----------------------------------------------------------------
ax["b"].imshow(d["P_rows_scaled"], origin="lower", aspect="auto", cmap="Greys", vmin=0, vmax=1, extent=[d["tau_edges"][0], d["tau_edges"][-1]] + age_extent)
ax["b"].set_xlabel(r"Optical depth $\tau_V$", labelpad=1); ax["b"].set_ylabel(AGE_LABEL, labelpad=1)
ax["b"].set_title("(b) Optical depth\ndistribution " r"$P(\tau_V\,|\,t)$", pad=7, linespacing=1.0)
# (c) transmission in opacity space --------------------------------------------------------------
ax["c"].imshow(d["A_k"], origin="lower", aspect="auto", cmap=CMAP, vmin=0, vmax=A_MAX, extent=[d["kgrid"][0], d["kgrid"][-1]] + age_extent)
ax["c"].set_xticks([0, 1, 2, 3, 4]); ax["c"].set_xlabel(r"Grain opacity $\hat\kappa$", labelpad=1); ax["c"].set_ylabel(AGE_LABEL, labelpad=1)
ax["c"].set_title(r"(c) Transmission" "\n" r"$T(\hat\kappa,t)=\mathcal{L}\{P\}(\hat\kappa)$", pad=7, linespacing=1.0)
# (d) transmission at each wavelength ------------------------------------------------------------
ax["d"].imshow(d["A_lam"], origin="lower", aspect="auto", cmap=CMAP, vmin=0, vmax=A_MAX, extent=[d["inv_lam"][0], d["inv_lam"][-1]] + age_extent)
ax["d"].set_xlabel(LAM_LABEL, labelpad=1); ax["d"].set_ylabel(AGE_LABEL, labelpad=1)
ax["d"].set_title(r"(d) $T_\lambda(t)=T(\hat\kappa_\lambda,t)$" "\n" r"As $A_\lambda(t)=-2.5\log_{10}T_\lambda$", pad=7, linespacing=1.0)
# (e) normalized attenuation curves --------------------------------------------------------------
ax["e"].plot(d["inv_lam"], d["extinction"], color="0.55", lw=0.8, ls=":", zorder=5)
NEWV = True                            # own dash per slice and per marker line (black and white; 3 Gyr dotted as the
SLICE_LS = {"3 Myr": (0, (4, 2)), "3 Gyr": (0, (1.2, 1.3))} if NEWV else {}
MARK_LS = {"V": (0, (4, 1.6)), "UV bump": (0, (5, 1.5, 1.2, 1.5)), "FUV": (0, (1.2, 1.3))} if NEWV else {}
for s in d["slices"]: ax["e"].plot(d["inv_lam"], s["curve"], color=s["colour"], lw=(1.7 if s["label"] == "3 Gyr" else 1.1) if NEWV else 0.9, ls=SLICE_LS.get(s["label"], (0, (4, 2))))
ax["e"].plot(d["inv_lam"], d["galaxy_curve"], color="k", lw=1.6, zorder=4)
ax["e"].set_xlim(0.3, 8); ax["e"].set_ylim(0, Y_MAX); ax["e"].set_xlabel(LAM_LABEL, labelpad=1); ax["e"].set_ylabel(r"$A_\lambda/A_V$", labelpad=1)
ax["e"].set_title("(e) Attenuation\ncurves", pad=7, linespacing=1.0)
from matplotlib.lines import Line2D as _L2
_h = [_L2([], [], color="k", lw=1.6, label="galaxy, all ages")] + \
     [_L2([], [], color=s["colour"], lw=(1.7 if s["label"] == "3 Gyr" else 1.1) if NEWV else 0.9, ls=SLICE_LS.get(s["label"], (0, (4, 2))), label=s["label"]) for s in d["slices"]] + \
     [_L2([], [], color="0.55", lw=0.8, ls=":", label="extinction")]
ax["e"].legend(handles=_h, loc="upper left", fontsize=8, frameon=True, framealpha=0.9, edgecolor="none", handlelength=1.4,
               handletextpad=0.3, labelspacing=0.12, borderpad=0.2, borderaxespad=0.15)
ax["e"].set_ylim(0, 7.6); ax["e"].set_yticks([0, 2, 4, 6])
# age slices in the maps -------------------------------------------------------------------------
for s in d["slices"]:
    for k in "bcd": ax[k].axhline(s["log_age"], color=s["colour"], lw=0.8 if NEWV else 0.7, ls=SLICE_LS.get(s["label"], (0, (4, 2))))
    ax["b"].text(7.8, s["log_age"] + 0.07, s["label"], color=s["colour"], fontsize=8, ha="right", va="bottom", bbox=dict(fc="white", ec="none", pad=0.15, alpha=0.85))
# V, UV bump and FUV followed through (a)-(e) ----------------------------------------------------
for m in d["marks"]:
    x, k, c = m["inv_lam"], m["k"], m["colour"]
    ML = dict(MARK_LINE, ls=MARK_LS[m["name"]]) if NEWV else MARK_LINE
    ax["a"].plot([x, x], [0, k], color=c, **ML); ax["a"].plot([0.3, x], [k, k], color=c, **ML); ax["a"].plot(x, k, "o", ms=3.5, color=c, mec="white", mew=0.4, zorder=5)
    ax["c"].axvline(k, color=c, **ML); ax["d"].axvline(x, color=c, **ML); ax["e"].axvline(x, color=c, alpha=0.5, zorder=0, **ML)
mark = {m["name"]: m for m in d["marks"]}
ax["c"].text(1.2, 8.3, r"$\hat\kappa=1$: $A_V$", color=mark["V"]["colour"], fontsize=8, ha="left", va="center", bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.85), zorder=6)
ax["a"].text(4.6, 3.35, "UV bump", fontsize=8, ha="center", va="bottom", bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.9), zorder=6)
ax["a"].text(2.05, 0.85, "V", fontsize=8, color=mark["V"]["colour"], ha="left", va="top", bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.9), zorder=6)
ax["a"].text(5.6, 2.25, "FUV", fontsize=8, color=mark["FUV"]["colour"], ha="center", va="top", bbox=dict(fc="white", ec="none", pad=0.05, alpha=0.9), zorder=6)
# operators between the panels: straight arrow, words on one line and the equation on the next, both centred over it ---
def operator(a1, a2, words, equation, sub=None):
    """Draw an arrow between panels a1 and a2 with the equation and a descriptive label above it."""
    p1, p2 = a1.get_position(), a2.get_position(); x_mid = 0.5 * (p1.x1 + p2.x0); y = p1.y1 + 0.41 / FIG_H
    fig.add_artist(ConnectionPatch((p1.x1 + 0.004, y), (p2.x0 - 0.004, y), "figure fraction", "figure fraction", arrowstyle="-|>", mutation_scale=9, lw=1.1, color="0.15"))
    te = fig.text(x_mid, y + 0.06 / FIG_H, equation, ha="center", va="bottom", fontsize=9, color="0.15")
    r = fig.canvas.get_renderer(); top = fig.transFigure.inverted().transform(te.get_window_extent(r))[1, 1]
    if sub:
        ts = fig.text(x_mid, top + 0.02 / FIG_H, sub, ha="center", va="bottom", fontsize=9, color="0.15")
        top = fig.transFigure.inverted().transform(ts.get_window_extent(r))[1, 1]
    fig.text(x_mid, top + 0.02 / FIG_H, words, ha="center", va="bottom", fontsize=9, fontweight="bold" if "Laplace" in words else "normal", color="0.15")
fig.canvas.draw()
operator(ax["b"], ax["c"], "Laplace transform", r"$\mathcal{L}\{P\}(\hat\kappa)=\int_0^\infty P(\tau_V\,|\,t)\,e^{-\hat\kappa\tau_V}\,d\tau_V$")
operator(ax["c"], ax["d"], "Wavelength dependence", r"$\hat\kappa=\hat\kappa_\lambda$", sub="(extinction curve)")
operator(ax["d"], ax["e"], "Age integral", r"$\int\,\psi\,L_\lambda T_\lambda\,dt$", sub="(stellar population)")
save_fig_exact(fig, "02_laplace")

