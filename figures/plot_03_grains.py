"""Figure 3 (fig:grains) and its companion (fig:effext): the WD01 dust grain model.

Writes two PDFs from the shipped data. 03_grains.pdf has two panels: (a) the extinction by grain population and (b) the
albedo and the asymmetry parameter of the scattering. 03_effext.pdf has one panel: the effective extinction curves of the
WD01 MW grains (f_C = 1) for scattering indices eta = 0, 0.5, 1 and 1.6, the shaded eta = 0.4 to 1.6 prior band, and the
diffusion limit. The eta sequence is evaluated with laplace_dust.grains.effective_opacity (eq:eta); the diffusion limit
is the shipped one.
Reads laplace_dust/data/figdata/03_grains.json.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

from laplace_dust.grains import effective_opacity, load_wd01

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
ETAS = [(0.0, r"$\eta=0$ (extinction)"), (0.5, r"$\eta=0.5$"), (1.0, r"$\eta=1$ (absorption)"), (1.6, r"$\eta=1.6$")]  # scattering index, legend label
ETA_BAND = (0.4, 1.6)  # prior range of the scattering index
BAND_LABEL = "$\\eta=0.4$\u20131.6 (prior)"  # legend label of the band, with an en dash
BAND_ALPHA = 0.12  # transparency of the band
BLUES = (0.4, 1.0)  # span of the Blues color map, light (eta = 0) to dark (eta = 1.6)
XLIM_EFFEXT = (1, 8)  # inverse wavelength range of the effective extinction panel
LW_DIFFUSION = 1.0  # line width of the diffusion limit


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

    # effective extinction curves of the WD01 MW grains, one panel and no panel letter
    grains = load_wd01("MW")  # WD01 Milky Way grains, f_C = 1
    x_eff = np.asarray(d["inv_lam_eff"])  # inverse wavelength grid of the effective extinction curves
    lam_A = 1e4 / x_eff  # the same grid as wavelength [Angstrom]
    low, high = (effective_opacity(grains, lam_A, eta=e) for e in ETA_BAND)  # edges of the prior band
    colors = plt.cm.Blues(np.linspace(*BLUES, len(ETAS)))  # one ordered sequence, light to dark
    fig2, ax2 = plt.subplots(figsize=SIZE_EFFEXT)  # one panel
    ax2.fill_between(x_eff, low, high, color=COL["blue"], alpha=BAND_ALPHA, lw=0, label=BAND_LABEL)  # prior band
    for (eta, label), color in zip(ETAS, colors):
        ax2.plot(x_eff, effective_opacity(grains, lam_A, eta=eta), color=color, label=label)  # effective extinction curve for this eta
    ax2.plot(x_eff, d["effective"]["MW_eff"], color=COL["grey"], ls=":", lw=LW_DIFFUSION, label="diffusion limit")  # shipped diffusion limit
    ax2.set_xlabel(XLABEL)  # inverse wavelength
    ax2.set_ylabel(r"effective $\hat\kappa_\lambda$")  # effective opacity
    ax2.set_xlim(*XLIM_EFFEXT)  # inverse wavelength range
    ax2.legend(loc="upper left", fontsize=8, labelspacing=0.25, handlelength=1.6)  # legend in the upper left
    ax2.set_ylim(0, YMAX_EFFEXT)  # top of the panel
    fig2.tight_layout()  # no overlapping labels
    save_fig(fig2, NAME_EFFEXT, show)  # the one-panel figure
    return path


if __name__ == "__main__":
    main()
