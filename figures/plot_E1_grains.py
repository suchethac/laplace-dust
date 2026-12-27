"""Figure 02: from the extinction curve and the geometry to the galaxy attenuation curve: the column distribution, its Laplace transform, single ages and the galaxy."""

import os
import matplotlib.pyplot as plt
from common import CAT, COL, FONT, PALETTE, load_data, panel_letter, save_fig_exact, seq_colors, style
style(legend=FONT["legend"], lw=1.4)
d = load_data("E1_grains"); x = d["inv_lam"]; E = d["extinction"]

# One grain model (WD01 MW, f_C = 1). Equation eq:eta applied to the stored MW extinction and albedo; this reproduces the stored
# eta = 0 and eta = 1 curves (d["effective"]) to 0.3%. The diffusion limit is the stored MW_eff (closest to eta = 0.6).
import numpy as np
# inclination, flat 0.1-1.6; the central curve is at the fitted eta of the final model
ETA_CENTRAL = 0.5013703819965055  # the eta of the reference point of the final model
ETA_LO, ETA_HI = 0.1, 1.6
N_ETA_BAND = 61                                  # eta grid for the band; eff(eta) is exponential in eta, so the edges bound it
xa = np.array(x); o = np.argsort(xa); xa = xa[o]
K = np.array(E["MW_total"])[o]; w = np.array(d["albedo_MW"])[o]
xV = 1e4 / 5500.0; KV, wV = np.interp(xV, xa, K), np.interp(xV, xa, w)
def eff(eta):
    """Effective opacity curve for scattering index `eta`, normalized to its V-band value."""
    return K * (1 - w) ** eta / (KV * (1 - wV) ** eta)
m = (xa >= 1.0) & (xa <= 8.0)
band = np.array([eff(e_) for e_ in np.linspace(ETA_LO, ETA_HI, N_ETA_BAND)])      # (eta, wavelength)
band_lo, band_hi = band.min(axis=0), band.max(axis=0)
# monotonicity check: at every wavelength the min and max over the grid must sit on the band edges
assert np.allclose(band_lo, np.minimum(eff(ETA_LO), eff(ETA_HI)), rtol=1e-12) and np.allclose(band_hi, np.maximum(eff(ETA_LO), eff(ETA_HI)), rtol=1e-12)
def draw_effext(e):
    """Effective extinction curve of the WD01 MW grains: the eta band across galaxies, the fitted eta, the diffusion limit."""
    e.fill_between(xa[m], band_lo[m], band_hi[m], color=PALETTE["model_pale"], alpha=1.0, lw=0,
                   label="$\\eta$ across galaxies (0.1\u20131.6)")
    e.plot(xa[m], eff(ETA_CENTRAL)[m], color=PALETTE["model"], lw=1.6, label=rf"fitted $\eta = {ETA_CENTRAL:.2f}$")   # two decimals, as the text; model = orange
    e.plot(d["inv_lam_eff"], d["effective"]["MW_eff"], color=COL["ink"], ls=":", lw=1.1, label="diffusion limit")
    e.set_xlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]"); e.set_ylabel(r"effective $\hat\kappa_\lambda$"); e.set_xlim(1, 8)
    e.set_ylim(0, 14)
    e.legend(loc="upper left", labelspacing=0.25, handlelength=1.6)


# one colmn usually", asked for this figure the same day); GRAINS_WIDE=1 restores the 7.10 in side-by-side version
with plt.rc_context({"axes.labelsize": FONT["label"], "axes.titlesize": FONT["title"], "xtick.labelsize": FONT["tick"], "ytick.labelsize": FONT["tick"], "legend.fontsize": FONT["legend"]}):
    _WIDE = False
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.5)) if _WIDE else plt.subplots(3, 1, figsize=(3.35, 5.75), gridspec_kw=dict(height_ratios=[1.35, 1.0, 1.1]))
    # (a) extinction by component ---------------------------------------------------------------
    ax[0].plot(x, E["MW_total"], color=PALETTE["data_single"], lw=1.6, label="MW total")
    ax[0].plot(x, E["silicate"], color=PALETTE["ref"], lw=1.1, label="silicate")
    ax[0].plot(x, E["carbon"], color=PALETTE["grey"], ls="--", lw=1.3, label="carbonaceous (power law)")
    ax[0].plot(x, E["pah_vsg"], color=PALETTE["ref"], ls="-.", lw=1.1, label=r"small carbonaceous ($b_{\rm C}$)")
    ax[0].plot(x, E["SMC_total"], color=PALETTE["grey"], ls=":", lw=1.8, label="SMC bar total")
    ax[0].set_xlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]"); ax[0].set_ylabel(r"$C_{\rm ext}(\lambda)/C_{\rm ext}(V)$")
    _h, _l = ax[0].get_legend_handles_labels(); _o = [0, 1, 4, 2, 3] if not _WIDE else list(range(len(_h)))   # one column: short labels in the first legend column
    ax[0].legend([_h[i] for i in _o], [_l[i] for i in _o], loc="upper left", bbox_to_anchor=(0.0, 0.9), fontsize=FONT["legend"], ncol=1, columnspacing=0.8, labelspacing=0.15, handlelength=1.6, handletextpad=0.4, borderaxespad=0.2); ax[0].set_ylim(0, 12 if _WIDE else 11)
    if not _WIDE:   # key above panel (a), across the column: inside it covers the SMC curve
        ax[0].legend([_h[i] for i in _o], [_l[i] for i in _o], loc="upper center", bbox_to_anchor=(0.5, 1.0), bbox_transform=fig.transFigure, ncol=2,
                     fontsize=FONT["legend"], columnspacing=0.8, labelspacing=0.15, handlelength=1.4, handletextpad=0.4, borderaxespad=0.1, frameon=False).set_in_layout(False)   # one column at 10 pt: headroom for the five-line legend   # legend below the panel letter (top left)   # one column: headroom so the legend sits above the curves   # one column: headroom so the legend clears the SMC curve
    panel_letter(ax[0], "a")
    # (b) albedo and asymmetry ------------------------------------------------------------------
    ax[1].plot(x, d["albedo_MW"], color=PALETTE["data_single"], lw=1.4, label=r"$\omega$, MW")
    ax[1].plot(x, d["albedo_SMC"], color=PALETTE["ref"], ls="--", label=r"$\omega$, SMC bar")
    ax[1].plot(x, d["g_MW"], color=PALETTE["grey"], ls=":", lw=1.8, label=r"$g$, MW")
    ax[1].set_xlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]"); ax[1].set_ylabel(r"albedo $\omega$, asymmetry $g$"); ax[1].set_ylim(0, 1)
    ax[1].set_ylim(0, 1.36 if not _WIDE else 1)   # headroom above the curves (max ~0.8) for the two-column legend
    ax[1].legend(loc="upper center", labelspacing=0.15, ncol=1 if _WIDE else 2, columnspacing=0.6, handlelength=1.4, fontsize=FONT["legend"], borderaxespad=0.15)
    panel_letter(ax[1], "b")
    if not _WIDE:
        draw_effext(ax[2])
        _h, _l = ax[2].get_legend_handles_labels()   # shorter band label and handles: the legend stays left of the band peak
        ax[2].legend(_h, ["$\\eta$ range 0.1\u20131.6", _l[1], _l[2]], loc="upper left", bbox_to_anchor=(0.0, 0.88), labelspacing=0.2, handlelength=1.1, handletextpad=0.4, borderaxespad=0.2)   # below the panel letter
        ax[2].set_ylim(0, 14); panel_letter(ax[2], "c")                                  # headroom for the moved legend over the band peak
    for _a in ax: _a.set_xticks(range(2, 11, 2) if _a is not ax[2] else range(2, 9, 2))   # same ticks as before the height cut
    if not _WIDE:
        ax[0].set_xlim(ax[1].get_xlim()); ax[0].set_xlabel(""); ax[0].tick_params(labelbottom=False)
    fig.tight_layout(h_pad=0.5, rect=(0, 0, 1, 1 if _WIDE else 1 - 0.46 / 5.75))
    save_fig_exact(fig, "E1_grains")
