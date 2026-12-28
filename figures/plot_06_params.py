"""Figure 06: the effect of each parameter of the model on A_lambda/A_V, one parameter at a time.

Each panel varies one parameter about the default values (black, bold), with the others fixed; the colors run from blue for the lowest
value to orange for the highest and the gray dotted line is the effective extinction curve. The labels in each panel are the
values, and the last panel varies the star formation history."""

import matplotlib, numpy as np, matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
from common import COL, PALETTE, load_data, paper_fonts, save_fig_exact, style, grid
style(legend=10, lw=1.6)
paper_fonts()
d = load_data("06_params")
_B, _O = plt.get_cmap("Blues"), plt.get_cmap("Oranges")
_R = [_B(0.5), _B(0.65), _O(0.8), _O(1.0)]                       # below the fiducial blue, above orange; lightness falls from lowest to highest
RANK = {-2: (_R[0], "o"), -1: (_R[1], "s"), 0: ("#000000", "^"), 1: (_R[2], "D"), 2: (_R[3], "v")}   # one color and one marker per rank
XTICKS = [0.13, 0.2, 0.3, 0.5, 1.0]
TITLES = {"m0": "$m_0$ column at 1 Gyr", "rel": r"$\theta_0/m_0$ relative width", "beta": r"$\beta_{\rm age}$ slope of the column with age",
          "nu": r"$s_{\rm old}$ old-star width", "m_bc": r"$m_{\rm bc}$ birth-cloud column", "r_bc": r"$\theta_{\rm bc}/m_{\rm bc}$ birth-cloud relative width",
          "fC": r"$f_{\rm C}$ small carbonaceous grains", "eta": r"$\eta$ scattering index", "sfh": "SFH: constant over the last"}

fig, axs = plt.subplots(3, 3, figsize=(7.1, 4.7), sharex=True, sharey=True)
fig.subplots_adjust(hspace=0.30, wspace=0.10, left=0.075, right=0.99, top=0.965, bottom=0.155)
for ax, panel in zip(axs.flat, d["panels"]):
    ax.set_xscale("log"); grid(ax)
    nb = panel["i_base"]
    style_of = [RANK[i - nb] for i in range(len(panel["labels"]))]
    ax.plot(d["lam_um"], d["extinction_curve"], color=PALETTE["grey"], lw=0.9, ls=(0, (2, 1.5)), zorder=2)
    for i, curve in enumerate(panel["curves"]):
        c, mk = style_of[i]
        ax.plot(d["lam_um"], curve, color=c, lw=2.1 if i == nb else 1.5, zorder=4 if i == nb else 3,
                marker=mk, markevery=(0.025 * i, 0.16), ms=3.6, mew=0.6, mfc="white", mec=c)
    ax.set_title(TITLES[panel["key"]], fontsize=10, loc="center", color=COL["ink"], pad=2, linespacing=1.0)
    # the values, upper right, one line, each in its rank color; the sfh panel prints its constant-SFH durations the same way
    sfh = panel["key"] == "sfh"
    prev = None
    for i in reversed(range(len(panel["labels"]))):
        if sfh and i == nb: continue
        c = style_of[i][0]; txt = panel["labels"][i].replace("constant, ", "")
        if not sfh: txt = f"{float(txt):.2f}" if i == nb and panel["key"] == "eta" else f"{float(txt):.{3 if i == nb else 2}g}"
        if i > nb:                                                  # lighter ranks: a darker shade of the same hue for the text (greyscale order)
            c = tuple(0.62 * np.asarray(matplotlib.colors.to_rgb(c)))
        kw = dict(fontsize=10, color=c, ha="right", va="top", fontweight="bold" if i == nb else "normal", zorder=6)
        if prev is None:
            prev = ax.annotate(txt, xy=(0.955, 0.955), xycoords="axes fraction", **kw)
        else:
            prev = ax.annotate(txt, xy=(0, 1), xycoords=prev, xytext=(-3.5, 0), textcoords="offset points", **kw)
    if sfh:                                                            # the fiducial (black) below the row
        ax.annotate("stochastic", xy=(0.955, 0.81), xycoords="axes fraction", fontsize=10, color="#000000", ha="right", va="top", fontweight="bold", zorder=6)
    ax.set_ylim(0, 9.6); ax.set_yticks([0, 2, 4, 6, 8])
    ax.xaxis.set_major_locator(FixedLocator(XTICKS)); ax.xaxis.set_major_formatter(FixedFormatter(["0.13", "0.2", "0.3", "0.5", "1"]))
    ax.xaxis.set_minor_locator(NullLocator()); ax.tick_params(axis="x", labelbottom=True)
for ax in axs[:-1].ravel(): ax.tick_params(axis="x", labelbottom=False)
for ax in axs[-1]: ax.set_xlabel(r"wavelength [$\mu$m]")
H = [plt.Line2D([], [], color=RANK[r][0], marker=RANK[r][1], ms=4.0, mew=0.6, mfc="white", mec=RANK[r][0], lw=2.1 if r == 0 else 1.5)
     for r in (-2, -1, 0, 1, 2)] + [plt.Line2D([], [], color=PALETTE["grey"], lw=0.9, ls=(0, (2, 1.5)))]
LABELS = ["lowest", "low", "fiducial", "high", "highest", r"effective extinction, $\eta=%.2f$" % d["base"]["eta"]]
fig.legend(H, LABELS, loc="lower center", ncol=6, fontsize=10, frameon=False, handlelength=2.0, columnspacing=1.0, bbox_to_anchor=(0.54, 0.0))
for ax in axs[:, 0]: ax.set_ylabel(r"$A_\lambda/A_V$")
save_fig_exact(fig, "06_params")
