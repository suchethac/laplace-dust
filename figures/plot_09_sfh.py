"""Figure 09: attenuation curves of the model for three parametric star formation histories (A_V in the key, from the paper's table of SFHs), the Calzetti
attenuation law, the effective extinction of the grains, and the band of the stochastic star formation histories."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from common import COL, FONT, PALETTE, grid, load_data, panel_letter, save_fig_exact, style

style(size=FONT["label"], lw=1.2, legend=FONT["legend"], legend_boost=0.0)  # every text at least 10 pt
plt.rcParams.update({"axes.labelsize": FONT["label"], "xtick.labelsize": FONT["tick"], "ytick.labelsize": FONT["tick"],
                     "legend.fontsize": FONT["legend"], "axes.titlesize": FONT["title"]})
d = load_data("09_sfh")["fig_sfh"]
x = d["inv_lam"]
STOCH = "0.42"  # the darkest band, so that the nested bands form a lightness ladder in greyscale
REF_STYLE = [":", "-.", (0, (6, 2, 1, 2))]  # the Calzetti and two other reference laws
SFH_COL = [plt.cm.Blues(v) for v in np.linspace(0.35, 0.95, 5)]  # one blue ramp in legend order
SFH_LS = ["-", "--", (0, (4, 1.2, 1, 1.2, 1, 1.2)), (0, (1.2, 1.6)), (0, (9, 3))]
SFH_LW = [1.4, 1.3, 1.3, 1.5, 1.3]
SFH_MK = [None, None, None, None, "o"]
SHORT = ["burst", "const. 300 Myr", "const. 10 Gyr", r"del. $\tau_{\rm SF}$ = 3 Gyr", r"del. $\tau_{\rm SF}$ = 1 Gyr"]
SIMPLE_SFH = (0, 2, 4)  # the three named SFHs drawn
SIMPLE_REF = (0,)  # the Calzetti law drawn
A_YTOP = 11.0  # headroom for the key above the curves
LEG = dict(frameon=True, framealpha=0.85, edgecolor="none", fancybox=False, handlelength=1.6, labelspacing=0.2,
           borderpad=0.25, handletextpad=0.4, borderaxespad=0.2, fontsize=FONT["legend"])


def band_fill(ax, q, colour, alpha_outer, alpha_inner):
    """The 2.5-97.5 and 16-84 percent bands and the median of the quantile rows q."""
    q = np.array(q)
    ax.fill_between(x, q[0], q[4], color=colour, alpha=alpha_outer, lw=0)
    ax.fill_between(x, q[1], q[3], color=colour, alpha=alpha_inner, lw=0)
    ax.plot(x, q[2], color=colour, lw=1.5)


def draw_a(ax, fig):
    """The attenuation curves: named SFHs with their A_V, the stochastic band, the reference law and the key above the axes."""
    grid(ax)
    ax.set_xlim(1, 8.2)
    ax.set_ylim(0, A_YTOP)
    ax.set_xlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]")
    panel_letter(ax, "a")
    ax.set_ylabel(r"$A_\lambda / A_V$")
    plt.rcParams["hatch.linewidth"] = 0.4
    band_fill(ax, d["ref_bands"]["stoch"], STOCH, alpha_outer=0.6, alpha_inner=0.6)
    for i, (ref, ls) in enumerate(zip(d["reference"], REF_STYLE)):
        if i in SIMPLE_REF:
            ax.plot(x, ref["curve"], color=COL["grey"], ls=ls, lw=1.0)
    ax.plot(x, d["grain_curve"], color=COL["ink"], ls="-", lw=0.8)  # the effective extinction, solid thin black
    ha, la = [], []
    for i, (s, lab, c, ls, lw, mk) in enumerate(zip(d["named"], SHORT, SFH_COL, SFH_LS, SFH_LW, SFH_MK)):
        if i not in SIMPLE_SFH:
            continue
        h, = ax.plot(x, s["curve"], color=c, ls=ls, lw=lw, marker=mk or "None", markersize=2.6, markevery=12)
        if i == 2:  # const. 10 Gyr runs inside the grey band
            h.set(marker="s", markersize=4.2, markerfacecolor="white", markevery=(0.03, 0.1))
        ha.append(h)
        la.append(f"{lab}, $A_V$={s['AV_table']:.2f}")
    hr = [Line2D([], [], color=COL["ink"], ls="-", lw=0.8)] + [Line2D([], [], color=COL["grey"], ls=REF_STYLE[i], lw=1.0) for i in SIMPLE_REF] \
        + [Line2D([], [], color=STOCH, lw=1.5), Patch(fc=STOCH, alpha=0.6, lw=0)]
    lr = [r"effective extinction, $f_{\rm C}$ = %.2f" % d["f_C"]] + ["Calzetti (2000)"] * len(SIMPLE_REF) + ["stochastic median", "stochastic SFHs"]
    ax.set_ylim(0, 7)  # the key above the axes: column 1 the named SFHs, column 2 the references
    ax.legend(ha + hr, la + lr, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), bbox_transform=fig.transFigure,
              **dict(LEG, handlelength=1.4, handletextpad=0.25, columnspacing=0.5, borderaxespad=0.1, borderpad=0.0, frameon=False))


TOP, BOT, PH = 0.72, 0.42, 2.1  # in: key block above, x label below, panel height
H = TOP + PH + BOT
fig, ax = plt.subplots(figsize=(3.35, H))
fig.subplots_adjust(left=0.23, right=0.97, bottom=BOT / H, top=1 - TOP / H)
draw_a(ax, fig)
for t in list(ax.texts):  # a single panel carries no letter
    if t.get_text() in ("(a)", "(b)"):
        t.remove()
save_fig_exact(fig, "09_sfh")
