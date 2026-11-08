"""Figure 3 (fig:grains) and its companion (fig:effext): the WD01 dust grain model.

Writes two PDFs from the shipped data. 03_grains.pdf has two panels: (a) the extinction by grain population and (b) the
albedo and the asymmetry parameter of the scattering. 03_effext.pdf has one panel: the effective extinction curves for
different treatments of scattering.
Reads laplace_dust/data/figdata/03_grains.json.
"""
import os
import sys

import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))  # the figures/ folder
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # so that common.py is found from any working directory
from common import COL, load_data, panel_label, save_fig, style  # noqa: E402

NAME = "03_grains"  # name of the data file and of the two-panel figure
NAME_EFFEXT = "03_effext"  # name of the one-panel figure
XLABEL = r"$1/\lambda$ [$\mu$m$^{-1}$]"  # inverse wavelength
SIZE_GRAINS = (7.1, 2.5)  # full-width figure, two landscape panels (inches)
SIZE_EFFEXT = (3.4, 2.4)  # column-width figure, one landscape panel (inches)
YMAX_GRAINS = 10  # top of the extinction-by-population panel
YMAX_EFFEXT = 12  # top of the effective extinction panel
PANEL_LABEL_HEIGHTS = (0.27, 0.04)  # panel (a) sits higher so that it clears the PAH/VSG and silicate extinction curves
# effective extinction curves: data key, legend label, color, line style
EFFECTIVE = [
    ("MW_ext", r"MW, $\eta=0$ (extinction)", COL["blue"], "--"),
    ("MW_eff", r"MW, diffusion limit", COL["aqua"], "-"),
    ("MW_abs", r"MW, $\eta=1$ (absorption)", COL["blue"], "-"),
    ("MW35_abs", r"MW $f_{\rm C}=0.34$, $\eta=1$", COL["violet"], "-"),
    ("SMC_ext", r"SMC bar, $\eta=0$", COL["orange"], "-"),
]


def main(show: bool = False) -> str:
    """Draw both figures from the shipped data and return the path of the first PDF (03_grains.pdf)."""
    style(legend=7.5, lw=1.4)  # the paper's style
    d = load_data(NAME)  # extinction curves
    x = d["inv_lam"]  # inverse wavelength grid
    ext = d["extinction"]  # extinction of each component
    fig, ax = plt.subplots(1, 2, figsize=SIZE_GRAINS)  # two panels side by side

    # (a) extinction of each grain population
    ax[0].plot(x, ext["MW_total"], color=COL["ink"], label="MW total")  # Milky Way total
    ax[0].plot(x, ext["silicate"], color=COL["blue"], label="silicate")  # silicate grains
    ax[0].plot(x, ext["carbon"], color=COL["orange"], label="carbonaceous (power law)")  # large carbonaceous grains
    ax[0].plot(x, ext["pah_vsg"], color=COL["violet"], label=r"PAH/VSG ($b_{\rm C}$ log-normal)")  # small grains, source of the bump
    ax[0].plot(x, ext["SMC_total"], color=COL["grey"], ls="--", label="SMC bar total")  # SMC bar total
    ax[0].set_xlabel(XLABEL)  # inverse wavelength
    ax[0].set_ylabel(r"$C_{\rm ext}(\lambda)/C_{\rm ext}(V)$")  # extinction relative to V
    ax[0].legend(loc="upper left", fontsize=8)  # legend in the upper left
    ax[0].set_ylim(0, YMAX_GRAINS)  # top of the panel

    # (b) albedo and asymmetry of the scattering
    ax[1].plot(x, d["albedo_MW"], color=COL["blue"], label=r"$\omega$, MW")  # Milky Way albedo
    ax[1].plot(x, d["albedo_SMC"], color=COL["orange"], label=r"$\omega$, SMC bar")  # SMC bar albedo
    ax[1].plot(x, d["g_MW"], color=COL["blue"], ls=":", label=r"$g$, MW")  # Milky Way asymmetry parameter
    ax[1].set_xlabel(XLABEL)  # inverse wavelength
    ax[1].set_ylabel(r"albedo $\omega$, asymmetry $g$")  # both quantities share the axis
    ax[1].set_ylim(0, 1)  # both quantities lie between 0 and 1
    ax[1].legend(loc="lower center", labelspacing=0.25)  # legend at the bottom

    for panel, letter, y in zip(ax, "ab", PANEL_LABEL_HEIGHTS):
        panel_label(panel, f"({letter})", y=y)  # panel letters (a) and (b)
    fig.tight_layout()  # no overlapping labels
    path = save_fig(fig, NAME, show)  # the two-panel figure

    # effective extinction curves for several treatments of scattering, one panel and no panel letter
    fig2, ax2 = plt.subplots(figsize=SIZE_EFFEXT)  # one panel
    for key, label, color, ls in EFFECTIVE:
        ax2.plot(d["inv_lam_eff"], d["effective"][key], color=color, ls=ls, label=label)  # one treatment of scattering
    ax2.set_xlabel(XLABEL)  # inverse wavelength
    ax2.set_ylabel(r"effective $\hat\kappa_\lambda$")  # effective opacity
    ax2.legend(loc="upper left", fontsize=8)  # legend in the upper left
    ax2.set_ylim(0, YMAX_EFFEXT)  # top of the panel
    fig2.tight_layout()  # no overlapping labels
    save_fig(fig2, NAME_EFFEXT, show)  # the one-panel figure
    return path


if __name__ == "__main__":
    main()
