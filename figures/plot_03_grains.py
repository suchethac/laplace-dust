"""Figure 3 (fig:grains): the WD01 dust grain model.

Panel (a) shows the extinction by grain component, (b) the albedo and the asymmetry of the scattering, and (c) the effective opacity
for different treatments of scattering.
Reads laplace_dust/data/figdata/03_grains.json.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
from common import COL, load_data, panel_label, save_fig, style
import matplotlib.pyplot as plt

NAME = "03_grains"  # figure and data file name
XLABEL = r"$1/\lambda$ [$\mu$m$^{-1}$]"  # inverse wavelength
YMAX = 13.5  # top of the extinction panels
# effective opacity curves of panel (c): data key, legend label, color, line style
EFFECTIVE = [
    ("MW_ext", r"MW, $\eta=0$ (extinction)", COL["blue"], "--"),
    ("MW_eff", r"MW, diffusion limit", COL["aqua"], "-"),
    ("MW_abs", r"MW, $\eta=1$ (absorption)", COL["blue"], "-"),
    ("MW35_abs", r"MW $f_{\rm C}=0.34$, $\eta=1$", COL["violet"], "-"),
    ("SMC_ext", r"SMC bar, $\eta=0$", COL["orange"], "-"),
]


def main(show: bool = False) -> str:
    """Draw the figure from the shipped data and return the path of the PDF."""
    style(legend=7.5, lw=1.4)  # the paper's style
    d = load_data(NAME)  # curves
    x = d["inv_lam"]  # inverse wavelength grid
    ext = d["extinction"]  # extinction of each component
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.35))  # three panels side by side
    # (a) extinction of each grain component
    ax[0].plot(x, ext["MW_total"], color=COL["ink"], label="MW total")  # Milky Way total
    ax[0].plot(x, ext["silicate"], color=COL["blue"], label="silicate")  # silicate grains
    ax[0].plot(x, ext["carbon"], color=COL["orange"], label="carbonaceous (power law)")  # large carbonaceous grains
    ax[0].plot(x, ext["pah_vsg"], color=COL["violet"], label=r"PAH/VSG ($b_{\rm C}$ log-normal)")  # small carbonaceous grains, source of the UV bump
    ax[0].plot(x, ext["SMC_total"], color=COL["grey"], ls="--", label="SMC bar total")  # SMC bar total
    ax[0].set_xlabel(XLABEL)  # x label
    ax[0].set_ylabel(r"$C_{\rm ext}(\lambda)/C_{\rm ext}(V)$")  # extinction relative to V
    ax[0].legend(loc="upper left", fontsize=8)  # component names
    ax[0].set_ylim(0, YMAX)  # shared height with panel (c)
    # (b) albedo and asymmetry of the scattering
    ax[1].plot(x, d["albedo_MW"], color=COL["blue"], label=r"$\omega$, MW")  # Milky Way albedo
    ax[1].plot(x, d["albedo_SMC"], color=COL["orange"], label=r"$\omega$, SMC bar")  # SMC bar albedo
    ax[1].plot(x, d["g_MW"], color=COL["blue"], ls=":", label=r"$g$, MW")  # Milky Way asymmetry
    ax[1].set_xlabel(XLABEL)  # x label
    ax[1].set_ylabel(r"albedo $\omega$, asymmetry $g$")  # y label
    ax[1].set_ylim(0, 1)  # both quantities lie between 0 and 1
    ax[1].legend(loc="lower center", labelspacing=0.25)  # names of the dust components
    # (c) effective opacity for several treatments of scattering
    for key, label, color, ls in EFFECTIVE:
        ax[2].plot(d["inv_lam_eff"], d["effective"][key], color=color, ls=ls, label=label)  # one treatment of scattering
    ax[2].set_xlabel(XLABEL)  # x label
    ax[2].set_ylabel(r"effective $\hat\kappa_\lambda$")  # effective opacity
    ax[2].legend(loc="upper left", fontsize=8)  # treatment names
    ax[2].set_ylim(0, YMAX)  # same height as panel (a)
    # panel letters; (a) sits higher so that it clears the PAH/VSG and silicate curves
    for a, letter, y in zip(ax, "abc", (0.2, 0.04, 0.04)):
        panel_label(a, f"({letter})", y=y)  # panel letter
    fig.tight_layout()  # fit the panels in the figure
    return save_fig(fig, NAME, show)  # write the PDF


if __name__ == "__main__":
    main()
