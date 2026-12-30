"""Figure D1: the Weingartner & Draine (2001) Milky Way grain model: extinction by grain population (a), albedo and asymmetry
parameter (b), and the effective extinction curve (c) for the scattering index eta, with the band over eta from 0 to 1.6."""
import matplotlib.pyplot as plt
import numpy as np

from common import COL, FONT, PALETTE, grid, load_data, panel_letter, save_fig_exact, style

style(legend=FONT["legend"], lw=1.4)
d = load_data("D1_grains")
x = d["inv_lam"]
E = d["extinction"]
ETA_LO, ETA_HI = 0.0, 1.6  # the band of eta across galaxies (unknown inclination)
N_ETA_BAND = 61  # eta grid for the band; the effective opacity is exponential in eta, so the edges bound it

# Effective opacity (equation for eta): the stored MW extinction and albedo, normalized to the V band.
o = np.argsort(x)
xa = np.asarray(x)[o]
K = np.asarray(E["MW_total"])[o]
w = np.asarray(d["albedo_MW"])[o]
xV = 1e4 / 5500.0
KV, wV = np.interp(xV, xa, K), np.interp(xV, xa, w)


def eff(eta):
    """Effective opacity curve for scattering index eta, normalized to its V-band value."""
    return K * (1 - w) ** eta / (KV * (1 - wV) ** eta)


m = (xa >= 1.0) & (xa <= 8.0)
band = np.array([eff(e) for e in np.linspace(ETA_LO, ETA_HI, N_ETA_BAND)])  # (eta, wavelength)
band_lo, band_hi = band.min(axis=0), band.max(axis=0)
assert np.allclose(band_lo, np.minimum(eff(ETA_LO), eff(ETA_HI)), rtol=1e-12)  # the edges are the extreme eta
assert np.allclose(band_hi, np.maximum(eff(ETA_LO), eff(ETA_HI)), rtol=1e-12)

fig, ax = plt.subplots(3, 1, figsize=(3.35, 5.75), gridspec_kw=dict(height_ratios=[1.35, 1.0, 1.1]))
# (a) extinction by grain population
ax[0].plot(x, E["MW_total"], color=PALETTE["data_single"], lw=1.6, label="MW total")
ax[0].plot(x, E["silicate"], color=PALETTE["ref"], lw=1.1, label="silicate")
ax[0].plot(x, E["carbon"], color=PALETTE["grey"], ls="--", lw=1.3, label="carbonaceous (power law)")
ax[0].plot(x, E["pah_vsg"], color=PALETTE["ref"], ls="-.", lw=1.1, label=r"small carbonaceous ($b_{\rm C}$)")
ax[0].plot(x, E["SMC_total"], color=PALETTE["grey"], ls=":", lw=1.8, label="SMC bar total")
ax[0].set_xlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]")
ax[0].set_ylabel(r"$C_{\rm ext}(\lambda)/C_{\rm ext}(V)$")
h, lab = ax[0].get_legend_handles_labels()
order = [0, 1, 4, 2, 3]
ax[0].set_ylim(0, 9)
ax[0].set_yticks(range(0, 9, 2))
ax[0].legend([h[i] for i in order], [lab[i] for i in order], loc="upper center", bbox_to_anchor=(0.5, 1.0), bbox_transform=fig.transFigure,
             ncol=2, fontsize=FONT["legend"], columnspacing=0.8, labelspacing=0.15, handlelength=1.4, handletextpad=0.4,
             borderaxespad=0.1, frameon=False).set_in_layout(False)
panel_letter(ax[0], "a")
# (b) albedo and asymmetry parameter
ax[1].plot(x, d["albedo_MW"], color=PALETTE["data_single"], lw=1.4, label=r"$\omega$, MW")
ax[1].plot(x, d["albedo_SMC"], color=PALETTE["ref"], ls="--", label=r"$\omega$, SMC bar")
ax[1].plot(x, d["g_MW"], color=PALETTE["grey"], ls=":", lw=1.8, label=r"$g$, MW")
ax[1].set_xlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]")
ax[1].set_ylabel(r"albedo $\omega$, asymmetry $g$")
ax[1].set_ylim(0, 1.36)
ax[1].legend(loc="upper center", labelspacing=0.15, ncol=2, columnspacing=0.6, handlelength=1.4, fontsize=FONT["legend"], borderaxespad=0.15)
panel_letter(ax[1], "b")
# (c) effective extinction curve
band_h = ax[2].fill_between(xa[m], band_lo[m], band_hi[m], color=PALETTE["model_pale"], alpha=1.0, lw=0)
default_h, = ax[2].plot(xa[m], eff(d["eta_default"])[m], color=PALETTE["model"], lw=1.6)
limit_h, = ax[2].plot(d["inv_lam_eff"], d["effective"]["MW_eff"], color=COL["ink"], ls=":", lw=1.1)
ax[2].set_xlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]")
ax[2].set_ylabel(r"effective $\hat\kappa_\lambda$")
ax[2].set_xlim(1, 8)
ax[2].set_ylim(0, 14)
ax[2].legend([band_h, default_h, limit_h], ["$\\eta$ range 0\u20131.6", rf"default $\eta = {d['eta_default']:.2f}$", "diffusion limit"],
             loc="upper left", bbox_to_anchor=(0.0, 0.88), labelspacing=0.2, handlelength=1.1,
             handletextpad=0.4, borderaxespad=0.2)
panel_letter(ax[2], "c")
for a in ax:
    grid(a)
    a.set_xticks(range(2, 11, 2) if a is not ax[2] else range(2, 9, 2))
ax[0].set_xlim(ax[1].get_xlim())
ax[0].set_xlabel("")
ax[0].tick_params(labelbottom=False)
fig.tight_layout(h_pad=0.5, rect=(0, 0, 1, 1 - 0.46 / 5.75))
save_fig_exact(fig, "D1_grains")
