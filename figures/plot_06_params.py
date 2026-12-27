"""Figure 06 (fig:params): effect of each parameter of the model and of the SFH on the galaxy attenuation curve. Each panel varies one
parameter about its fiducial value (thick black line), with the values listed in the panel and f_C at its z ~ 0 value. The panels are
grouped by physical role: the diffuse dust (m0, beta_age, theta0/m0; top row), the old stars and the birth clouds (s_old, m_bc,
theta_bc/m_bc; middle row), and the grains and the SFH (f_C, eta, SFH; bottom row). In the s_old panel, the middle value is the fixed
0.05 and the highest, 1.48, is the TNG50 value. The SFH panel shows SFHs that are constant over the last 30 Myr to 10 Gyr, and the thin
dashed line is the effective extinction curve at the fitted eta = 0.50. Reads laplace_dust/data/figdata/06_params.json.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

from common import COL, PALETTE, load_data, grid, save_fig_exact, style, paper_fonts

style(legend=10, lw=1.6)
paper_fonts()
d = load_data("06_params")

# one colour and one marker per rank relative to the base, the same in every panel: blue below the fiducial, orange above
_B, _O = plt.get_cmap("Blues"), plt.get_cmap("Oranges")
_R = [_B(0.5), _B(0.65), _O(0.8), _O(1.0)]  # below blue, above orange; lightness falls from lowest to highest (greyscale order)
RANK = {-2: (_R[0], "o"), -1: (_R[1], "s"), 0: ("#000000", "^"), 1: (_R[2], "D"), 2: (_R[3], "v")}  # base black, one marker per rank
XTICKS = [0.13, 0.2, 0.3, 0.5, 1.0]

TITLES = {"m0": "$m_0$ column at 1 Gyr", "rel": r"$\theta_0/m_0$ relative width", "beta": r"$\beta_{\rm age}$ slope of the column with age",
          "nu": r"$s_{\rm old}$ old-star width", "m_bc": r"$m_{\rm bc}$ birth-cloud column",
          "r_bc": r"$\theta_{\rm bc}/m_{\rm bc}$ birth-cloud relative width", "fC": r"$f_{\rm C}$ small carbonaceous grains",
          "eta": r"$\eta$ scattering index", "sfh": "star formation history"}


def s_of(nu, alpha):
    """True relative scatter of the old-star columns, s = sqrt((1 - alpha) nu_old)."""
    return float(np.sqrt((1.0 - alpha) * nu))


def old_star_cells(panels):
    """Relabel the nu_old panel as s_old. The curves are unchanged (computed at nu_old); only the labels change."""
    nu_cells = [float(c["nu_old"]) for c in d["s_cells"]["cells"]]
    out = []
    for p in panels:
        if p["key"] != "nu":
            out.append(p)
            continue
        assert [f"{v:.2g}" if abs(v) < 1 else f"{v:.3g}" for v in nu_cells] == list(p["labels"]), p["labels"]
        alphas = p["alpha_cells"]
        labels = [f"{s_of(v, a):.3g}" for v, a in zip(nu_cells, alphas)]
        out.append(dict(p, labels=labels))
    return out


PANELS = old_star_cells(d["panels"])
fig, axs = plt.subplots(3, 3, figsize=(7.1, 4.7), sharex=True, sharey=True); fig.subplots_adjust(hspace=0.30, wspace=0.10, left=0.075, right=0.99, top=0.965, bottom=0.155)  # 7.1 in = full text width
fig.subplots_adjust(hspace=0.45, wspace=0.10, left=0.075, right=0.99, top=0.95, bottom=0.165)
for ax, panel in zip(axs.flat, PANELS):
    ax.set_xscale("log")
    grid(ax)
    nb = panel["i_base"]
    style_of = [RANK[i - nb] for i in range(len(panel["labels"]))]
    ax.plot(d["lam_um"], d["extinction_curve"], color=PALETTE["grey"], lw=0.9, ls=(0, (2, 1.5)), zorder=2)
    for i, (curve, label) in enumerate(zip(panel["curves"], panel["labels"])):
        base = i == nb
        c, mk = style_of[i]
        ax.plot(d["lam_um"], curve, color=c, lw=2.1 if base else 1.5, zorder=4 if base else 3, label=label,
                marker=mk, markevery=(0.025 * i, 0.16), ms=3.6, mew=0.6, mfc="white", mec=c)
    ax.set_title(TITLES[panel["key"]], fontsize=10, loc="center", color=COL["ink"], pad=2, linespacing=1.0)
    if panel["key"] == "sfh":  # the SFH timescales in a small legend, upper left
        hs, ls_ = ax.get_legend_handles_labels()
        order = [0, 1, 3, 4, 2]  # 3 columns: 30 and 300 Myr | 1 and 10 Gyr | base
        ax.legend([hs[i] for i in order], [ls_[i].replace("constant, ", "").replace("base", "fiducial") for i in order], loc="upper left", ncol=3,
                  fontsize=10, handlelength=0.8, handletextpad=0.2, columnspacing=0.3, labelspacing=0.1, borderaxespad=0.15, frameon=False,
                  markerscale=0.8)
    else:  # the values of each panel in one line, each in its rank colour, upper right
        prev = None
        for i in reversed(range(len(panel["labels"]))):
            c = style_of[i][0]
            txt = panel["labels"][i]
            if i == nb:  # base at two significant figures (eta at two decimals)
                try:
                    txt = f"{float(txt):.2f}" if panel["key"] == "eta" else f"{float(txt):.2g}"
                except ValueError:
                    pass
            if i > nb:  # light ranks: a darker shade of the same hue for the text
                c = tuple(0.62 * np.asarray(to_rgb(c)))
            kw = dict(fontsize=10, color=c, ha="right", va="top", fontweight="bold" if i == nb else "normal", zorder=6)
            if prev is None:
                prev = ax.annotate(txt, xy=(0.955, 0.955), xycoords="axes fraction", **kw)
            else:
                prev = ax.annotate(txt, xy=(0, 1), xycoords=prev, xytext=(-3.5, 0), textcoords="offset points", **kw)
    ax.set_ylim(0, 8.5)
    ax.set_yticks([0, 2, 4, 6, 8])
    ax.xaxis.set_major_locator(FixedLocator(XTICKS))
    ax.xaxis.set_major_formatter(FixedFormatter(["0.13", "0.2", "0.3", "0.5", "1"]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis="x", labelbottom=True)
for ax in axs[-1]:
    ax.set_xlabel(r"wavelength [$\mu$m]")
H = [plt.Line2D([], [], color=RANK[r][0], marker=RANK[r][1], ms=4.0, mew=0.6, mfc="white", mec=RANK[r][0], lw=2.1 if r == 0 else 1.5)
     for r in (-2, -1, 0, 1, 2)] + [plt.Line2D([], [], color=PALETTE["grey"], lw=0.9, ls=(0, (2, 1.5)))]
LABELS = ["lowest", "low", "fiducial", "high", "highest", r"extinction, $\eta=%.2f$" % d["base"]["eta"]]
fig.legend(H, LABELS, loc="lower center", ncol=6, fontsize=10, frameon=False, handlelength=2.0, columnspacing=1.0, bbox_to_anchor=(0.54, 0.0))
for ax in axs[:, 0]:
    ax.set_ylabel(r"$A_\lambda/A_V$")
save_fig_exact(fig, "06_params")
