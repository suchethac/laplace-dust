"""Figure F1 (fig:ptau_age): column distribution P(tau_V | t) of the Laplace dust model against stellar age. The colour is the density
on a logarithmic scale over three decades, normalized to the peak density; columns below tau_V = 0.05 are left blank. The dashed line is
the mean column of the diffuse dust, and the dash-dotted line the mean column of the birth clouds. Reads
laplace_dust/data/figdata/F1_ptau_age.json.
"""
import numpy as np
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from common import PALETTE, LAPLACE_SLICES, load_data, save_fig_exact, style

FIG_W = 3.35  # one column, in inches
FIG_H = 2.2
BOX = (0.55, 0.42, 2.05, 1.62)  # map: x, y, width, height in inches, from the bottom left
CBAR_BOX = (2.70, 0.42, 0.13, 1.62)  # colour bar beside the map, full map height
TAU_MIN = 0.05  # columns below this are not drawn
LOG_DECADES = 3.0
LINE = PALETTE["data_single"]
AGE_LABEL = r"Age $\log_{10}t$ [yr]"


def _edge_centres(c):
    """Cell edges of the (uniform) centres c."""
    return np.concatenate([[c[0] - 0.5 * (c[1] - c[0])], 0.5 * (c[1:] + c[:-1]), [c[-1] + 0.5 * (c[1] - c[0])]])


def _casing(lw):
    """A white stroke under each line, so the crimson lines stay visible over the dark map."""
    return [pe.withStroke(linewidth=lw + 0.6, foreground="white")]


def draw_map(ax, D, gpeak):
    """The density map on linear tau_V against log10 age, with the mean and birth-cloud lines; returns the mappable."""
    t_yr = np.asarray(D["t_myr"], float) * 1e6
    lt = np.log10(t_yr)
    tau = np.asarray(D["tau_lin"], float)
    p = np.asarray(D["p_lin"], float)
    ok = tau >= TAU_MIN
    ratio = np.ma.masked_where(np.broadcast_to(~ok, p.shape), p / gpeak)
    norm = LogNorm(vmin=10.0 ** -LOG_DECADES, vmax=1.0)
    ax.grid(False)
    pm = ax.pcolormesh(_edge_centres(tau), _edge_centres(lt), ratio, cmap="Greys", norm=norm, shading="flat", rasterized=True)
    bc_ok = np.asarray(D["m_birth_cloud"]) >= 0.1 * np.asarray(D["m"])
    ax.plot(D["m"], lt, color=LINE, lw=0.8, ls=(0, (6, 2.2)), zorder=3, label=r"mean column $m(t)$", path_effects=_casing(0.8))
    ax.plot(np.asarray(D["m_birth_cloud"])[bc_ok], lt[bc_ok], color=LINE, lw=0.8, ls=(0, (4, 1.6, 1, 1.6)), zorder=3,
            label="birth-cloud part", path_effects=_casing(0.8))
    for lab, age_yr in (("3 Myr", 3e6), ("3 Gyr", 3e9)):
        y = np.log10(age_yr)
        ax.axhline(y, color=LAPLACE_SLICES[lab], lw=0.8, ls=(0, (4, 2)) if lab == "3 Myr" else (0, (1, 1.4)), zorder=4)
        ax.text(4.95, y + 0.07, lab, color=LAPLACE_SLICES[lab], fontsize=10, ha="right", va="bottom",
                bbox=dict(fc="white", ec="none", pad=0.15, alpha=0.85), zorder=5)
    ax.set_xlim(0, 5)
    ax.set_ylim(6, 10)
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_yticks([6, 7, 8, 9, 10])
    ax.set_xlabel(r"Optical depth $\tau_V$", labelpad=1)
    ax.set_ylabel(AGE_LABEL, labelpad=1)
    return pm


def main():
    """Draw the map with its colour bar and save the figure at its printed size."""
    D = load_data("F1_ptau_age")
    tau = np.asarray(D["tau_lin"], float)
    gpeak = float(np.asarray(D["p_lin"], float)[:, tau >= TAU_MIN].max())  # one peak over tau_V >= 0.05 and all ages
    style(size=10, legend=10)
    plt.rcParams.update({"xtick.major.size": 2.3, "ytick.major.size": 2.3, "xtick.minor.visible": False, "ytick.minor.visible": False})
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_axes([BOX[0] / FIG_W, BOX[1] / FIG_H, BOX[2] / FIG_W, BOX[3] / FIG_H])
    pm = draw_map(ax, D, gpeak)
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h, lab, loc="center right", bbox_to_anchor=(1.0, 0.6), fontsize=10, frameon=True, facecolor="white", edgecolor="none",
              framealpha=0.85, handlelength=2.0, labelspacing=0.25, borderpad=0.3, borderaxespad=0.3, handletextpad=0.5)
    cax = fig.add_axes([CBAR_BOX[0] / FIG_W, CBAR_BOX[1] / FIG_H, CBAR_BOX[2] / FIG_W, CBAR_BOX[3] / FIG_H])
    cbar = fig.colorbar(pm, cax=cax, orientation="vertical")
    cbar.set_ticks([1e-3, 1e-2, 1e-1, 1.0])
    cbar.set_ticklabels(["0.001", "0.01", "0.1", "1"])
    cbar.ax.minorticks_off()
    cbar.outline.set_linewidth(0.5)
    cbar.ax.tick_params(labelsize=10, length=2.5, pad=1.5)
    cbar.set_label("density / global peak", fontsize=10.5, labelpad=2)
    save_fig_exact(fig, "F1_ptau_age")


if __name__ == "__main__":
    main()
