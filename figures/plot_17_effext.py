"""Figure 17 (fig:effext and fig:grains): the grain model and the effective extinction curves of the scattering index eta.

Two PDFs are written from the same data:
  17_effext_grains.pdf  (Appendix C, fig:grains): (a) extinction by grain component, (b) albedo and asymmetry, one column.
  17_effext.pdf         (Section 3.2, fig:effext): effective opacity against wavelength, the band of eta across galaxies and the
                        curve at the fitted eta, with the diffusion limit.
Reads laplace_dust/data/figdata/17_effext.json (exported from the paper's grain model and the final fit).
"""
import os
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # so that common.py is found from any working directory
from common import COL, load_data, save_fig_exact, style  # noqa: E402

style(legend=7.5, lw=1.4)  # the paper's style: 7.5 pt legends, 1.4 pt lines
d = load_data("17_effext")  # the shipped data
x = d["inv_lam"]  # 1 / lambda of the grain model in um^-1
E = d["extinction"]  # extinction by component, in units of the V-band extinction

# Grain model: extinction by component (a) and albedo and asymmetry (b), one column with the panels stacked
with plt.rc_context({"axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8}):
    fig, ax = plt.subplots(2, 1, figsize=(3.35, 4.1))  # 3.35 in wide (one column), 4.1 in tall
    # (a) extinction by component
    ax[0].plot(x, E["MW_total"], color=COL["ink"], lw=1.6, label="MW total")  # total extinction of the Milky Way dust
    ax[0].plot(x, E["silicate"], color=COL["blue"], label="silicate")  # silicate grains
    ax[0].plot(x, E["carbon"], color=COL["orange"], ls="--", label="carbonaceous (power law)")  # large carbonaceous grains
    ax[0].plot(x, E["pah_vsg"], color=COL["violet"], ls="-.", label=r"small carbonaceous ($b_{\rm C}$)")  # small carbonaceous grains
    ax[0].plot(x, E["SMC_total"], color=COL["grey"], ls=":", lw=1.8, label="SMC bar total")  # total extinction of the SMC bar
    ax[0].set_xlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]")  # wavelength axis
    ax[0].set_ylabel(r"$C_{\rm ext}(\lambda)/C_{\rm ext}(V)$")  # extinction normalized to V
    _h, _l = ax[0].get_legend_handles_labels()  # the handles and labels in plotting order
    _o = [0, 1, 4, 2, 3]  # the order of the legend entries (SMC total in the first column)
    ax[0].legend([_h[i] for i in _o], [_l[i] for i in _o], loc="upper left", fontsize=7.5, ncol=2, columnspacing=0.8,
                 labelspacing=0.15, handlelength=1.6, handletextpad=0.4, borderaxespad=0.2)  # two columns, compact
    ax[0].set_ylim(0, 13)  # headroom so the legend sits above the curves
    ax[0].set_title("(a) Extinction by component")  # panel title
    # (b) albedo and asymmetry
    ax[1].plot(x, d["albedo_MW"], color=COL["blue"], label=r"$\omega$, MW")  # albedo of the Milky Way grains
    ax[1].plot(x, d["albedo_SMC"], color=COL["orange"], ls="--", label=r"$\omega$, SMC bar")  # albedo of the SMC bar grains
    ax[1].plot(x, d["g_MW"], color=COL["blue"], ls=":", label=r"$g$, MW")  # asymmetry parameter of the Milky Way grains
    ax[1].set_xlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]")  # wavelength axis
    ax[1].set_ylabel(r"albedo $\omega$, asymmetry $g$")  # both quantities run from 0 to 1
    ax[1].set_ylim(0, 1)
    ax[1].legend(loc="lower center", labelspacing=0.15, ncol=3, columnspacing=0.8, handlelength=1.6, fontsize=7.5,
                 borderaxespad=0.15)  # three columns along the bottom
    ax[1].set_title("(b) Albedo and asymmetry")  # panel title
    fig.tight_layout()  # no overlapping labels
    save_fig_exact(fig, "17_effext_grains")  # the grain-model PDF

# Effective opacity: the band of eta across galaxies, the curve at the fitted eta and the diffusion limit
ef = d["effext"]  # the band and the central curve, already computed from the grain model
eta_central = ef["eta_central"]  # the fitted eta of the final fit
with plt.rc_context({"axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8}):
    fig2, e = plt.subplots(figsize=(3.35, 2.4))  # one column, one landscape panel
    e.fill_between(ef["inv_lam"], ef["band_lo"], ef["band_hi"], color=COL["blue"], alpha=0.25, lw=0,
                   label="$\\eta$ across galaxies (0.1–1.6)")  # shaded band of the effective opacity
    e.plot(ef["inv_lam"], ef["central"], color=COL["orange"], lw=1.6,
           label=rf"fitted $\eta = {eta_central:.2f}$")  # curve at the fitted eta
    e.plot(d["inv_lam_eff"], d["effective"]["MW_eff"], color=COL["ink"], ls=":", lw=1.1, label="diffusion limit")  # diffusion limit
    e.set_xlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]")  # wavelength axis
    e.set_ylabel(r"effective $\hat\kappa_\lambda$")  # effective opacity
    e.set_xlim(1, 8)  # the wavelength range of the figure
    e.legend(loc="upper left", labelspacing=0.25, handlelength=1.6)  # legend in the upper left corner
    fig2.tight_layout()  # no overlapping labels
    save_fig_exact(fig2, "17_effext")  # the effective opacity PDF
