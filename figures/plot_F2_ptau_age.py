"""Figure F2: the column distribution P(tau_V given t) of the model against stellar age, on a logarithmic colour scale of the
density over its global peak, with the mean column and the birth-cloud part (crimson) and guides at 3 Myr and 3 Gyr."""
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from common import FONT, LAPLACE_SLICES, PALETTE, load_data, panel_letter, save_fig_exact, style

AGE_LABEL = r"Age $\log_{10}t$ [yr]"
LOG_DECADES = 3.0  # the log colour scale spans three decades
LINE = PALETTE["data_single"]  # the mean and birth-cloud lines: red
FIG_W, FIG_H = 3.35, 2.2  # one column; a landscape map
SINGLE_H = FIG_H
SINGLE_BOX = (0.55, 0.42, 2.05, 1.62)  # inches: x, y, w, h of the map
SINGLE_CBAR_BOX = (2.70, 0.42, 0.13, 1.62)  # the colour bar beside the map, full map height

d = load_data("F2_ptau_age")


def _box(x, y, w, h, H=FIG_H):
    """A box in inches from the bottom left of the figure, as figure fractions."""
    return [x / FIG_W, y / H, w / FIG_W, h / H]


def _case():
    """A white casing under the crimson lines, so that they show over the dark map."""
    return [pe.withStroke(linewidth=0.8 + 0.6, foreground="white")]


def global_peak(D):
    """The highest density over the drawn cells (tau_V >= 0.05), at all ages: the one normalisation of the figure."""
    return float(np.asarray(D["p_lin"], float)[:, np.asarray(D["tau_lin"], float) >= 0.05].max())


def draw_laplace(ax, D, gpeak):
    """The map of density over the global peak, with the mean and birth-cloud columns and the 3 Myr and 3 Gyr guides."""
    t = np.asarray(D["t_myr"], float) * 1e6  # ages in years
    lt = np.log10(t)  # log10 age
    tau = np.asarray(D["tau_lin"], float)  # optical depth cells
    p = np.asarray(D["p_lin"], float)  # density per cell
    ok = tau >= 0.05  # the cells drawn
    ratio = np.ma.masked_where(np.broadcast_to(~ok, p.shape), p / gpeak)  # density over the peak; tau_V < 0.05 left white
    norm = LogNorm(vmin=10.0 ** -LOG_DECADES, vmax=1.0)  # log colour, capped at 1
    tau_e = np.concatenate([[tau[0] - 0.5 * (tau[1] - tau[0])], 0.5 * (tau[1:] + tau[:-1]), [tau[-1] + 0.5 * (tau[1] - tau[0])]])
    lt_e = np.concatenate([[lt[0] - 0.5 * (lt[1] - lt[0])], 0.5 * (lt[1:] + lt[:-1]), [lt[-1] + 0.5 * (lt[1] - lt[0])]])
    ax.grid(False)
    pm = ax.pcolormesh(tau_e, lt_e, ratio, cmap="Greys", norm=norm, shading="flat", rasterized=True)
    bc_ok = np.asarray(D["m_birth_cloud"]) >= 0.1 * np.asarray(D["m"])  # the birth-cloud part where it is at least 0.1 m(t)
    ax.plot(D["m"], lt, color=LINE, lw=0.8, ls=(0, (6, 2.2)), zorder=3, label="mean total column", path_effects=_case())
    ax.plot(np.asarray(D["m_birth_cloud"])[bc_ok], lt[bc_ok], color=LINE, lw=0.8, ls=(0, (4, 1.6, 1, 1.6)), zorder=3,
            label="birth-cloud part", path_effects=_case())
    for lab, age_yr in (("3 Myr", 3e6), ("3 Gyr", 3e9)):
        y = np.log10(age_yr)
        col = LAPLACE_SLICES[lab]
        ax.axhline(y, color=col, lw=0.8, ls=(0, (4, 2)) if lab == "3 Myr" else (0, (1, 1.4)), zorder=4)  # dash and dot
        ax.text(4.95, y + 0.07, lab, color=col, fontsize=10, ha="right", va="bottom",
                bbox=dict(fc="white", ec="none", pad=0.15, alpha=0.85), zorder=5)
    ax.set_xlim(0, 5)
    ax.set_ylim(6, 10)
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_yticks([6, 7, 8, 9, 10])
    ax.set_xlabel(r"Optical depth $\tau_V$", labelpad=1)
    ax.set_ylabel(AGE_LABEL, labelpad=1)
    return pm


style(size=10, legend=10)
plt.rcParams.update({"xtick.major.size": 2.3, "ytick.major.size": 2.3, "xtick.minor.visible": False, "ytick.minor.visible": False})
fig = plt.figure(figsize=(FIG_W, SINGLE_H))
ax = fig.add_axes(_box(*SINGLE_BOX, H=SINGLE_H))
pm = draw_laplace(ax, d, global_peak(d))
h, lab = ax.get_legend_handles_labels()  # the two lines
ax.legend(h, lab, loc="center right", bbox_to_anchor=(1.0, 0.6), fontsize=10, frameon=True, facecolor="white", edgecolor="none",
          framealpha=0.85, handlelength=2.0, labelspacing=0.25, borderpad=0.3, borderaxespad=0.3, handletextpad=0.5)
cax = fig.add_axes(_box(*SINGLE_CBAR_BOX, H=SINGLE_H))
cbar = fig.colorbar(pm, cax=cax, orientation="vertical")
cbar.set_ticks([1e-3, 1e-2, 1e-1, 1.0])
cbar.set_ticklabels(["0.001", "0.01", "0.1", "1"])
cbar.ax.minorticks_off()
cbar.outline.set_linewidth(0.5)
cbar.ax.tick_params(labelsize=10, length=2.5, pad=1.5)
cbar.set_label("density / global peak", fontsize=10.5, labelpad=2)
save_fig_exact(fig, "F2_ptau_age")
