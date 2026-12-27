"""Figure E1 (fig:grains): Extinction, albedo, and effective extinction curve of the WD01 dust grain model.  (a) Extinction by
grain component, normalized to the MW total at V, with the SMC-bar total dotted.  (b) Albedo of the MW and SMC-bar grains and
the MW asymmetry parameter g.  (c) Effective extinction curve of the MW grains at the fitted eta (solid line), with the range of
eta from 0.1 to 1.6 shaded and the diffusion limit dotted.  Reads laplace_dust/data/figdata/E1_grains.json.
"""
import matplotlib.pyplot as plt

from common import COL, FONT, PALETTE, load_data, panel_letter, save_fig_exact, style

style(legend=FONT["legend"], lw=1.4)
d = load_data("E1_grains")
x = d["inv_lam"]
E = d["extinction"]
xa = d["eta_band"]["inv_lam"]  # wavelengths of panel (c), in increasing order, 1-8 per um
band_lo, band_hi = d["eta_band"]["lo"], d["eta_band"]["hi"]  # the eta band 0.1-1.6 across galaxies
eta_fitted = d["eta_fitted"]
curve_fitted = d["eta_fitted_curve"]


def draw_effext(e):
    """Effective extinction curve of the WD01 MW grains: the eta band across galaxies, the fitted eta, the diffusion limit."""
    e.fill_between(xa, band_lo, band_hi, color=PALETTE["model_pale"], alpha=1.0, lw=0,
                   label="$\\eta$ across galaxies (0.1–1.6)")
    e.plot(xa, curve_fitted, color=PALETTE["model"], lw=1.6, label=rf"fitted $\eta = {eta_fitted:.2f}$")
    e.plot(d["inv_lam_eff"], d["effective"]["MW_eff"], color=COL["ink"], ls=":", lw=1.1, label="diffusion limit")
    e.set_xlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]")
    e.set_ylabel(r"effective $\hat\kappa_\lambda$")
    e.set_xlim(1, 8)
    e.set_ylim(0, 14)  # headroom so the legend sits above the band peak (about 8.5 at 4.6 um^-1)
    e.legend(loc="upper left", labelspacing=0.25, handlelength=1.6)


fig, ax = plt.subplots(3, 1, figsize=(3.35, 5.75), gridspec_kw=dict(height_ratios=[1.35, 1.0, 1.1]))
# (a) extinction by component
ax[0].plot(x, E["MW_total"], color=PALETTE["data_single"], lw=1.6, label="MW total")
ax[0].plot(x, E["silicate"], color=PALETTE["ref"], lw=1.1, label="silicate")
ax[0].plot(x, E["carbon"], color=PALETTE["grey"], ls="--", lw=1.3, label="carbonaceous (power law)")
ax[0].plot(x, E["pah_vsg"], color=PALETTE["ref"], ls="-.", lw=1.1, label=r"small carbonaceous ($b_{\rm C}$)")
ax[0].plot(x, E["SMC_total"], color=PALETTE["grey"], ls=":", lw=1.8, label="SMC bar total")
ax[0].set_xlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]")
ax[0].set_ylabel(r"$C_{\rm ext}(\lambda)/C_{\rm ext}(V)$")
_h, _l = ax[0].get_legend_handles_labels()
_o = [0, 1, 4, 2, 3]  # one column: short labels in the first legend column
ax[0].legend([_h[i] for i in _o], [_l[i] for i in _o], loc="upper left", bbox_to_anchor=(0.0, 0.9), fontsize=FONT["legend"], ncol=1,
             columnspacing=0.8, labelspacing=0.15, handlelength=1.6, handletextpad=0.4, borderaxespad=0.2)
ax[0].set_ylim(0, 16)
panel_letter(ax[0], "a")
# (b) albedo and asymmetry
ax[1].plot(x, d["albedo_MW"], color=PALETTE["data_single"], lw=1.4, label=r"$\omega$, MW")
ax[1].plot(x, d["albedo_SMC"], color=PALETTE["ref"], ls="--", label=r"$\omega$, SMC bar")
ax[1].plot(x, d["g_MW"], color=PALETTE["grey"], ls=":", lw=1.8, label=r"$g$, MW")
ax[1].set_xlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]")
ax[1].set_ylabel(r"albedo $\omega$, asymmetry $g$")
ax[1].set_ylim(0, 1.3)  # headroom above the curves (max ~0.8) for the two-column legend
ax[1].legend(loc="upper center", labelspacing=0.15, ncol=2, columnspacing=0.6, handlelength=1.4, fontsize=FONT["legend"], borderaxespad=0.15)
panel_letter(ax[1], "b")
# (c) effective extinction
draw_effext(ax[2])
ax[2].get_legend().set_bbox_to_anchor((0.0, 0.9), transform=ax[2].transAxes)  # legend below the panel letter
ax[2].set_ylim(0, 13)
panel_letter(ax[2], "c")
fig.tight_layout()
save_fig_exact(fig, "E1_grains")
