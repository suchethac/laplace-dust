"""Figure 08: observed attenuation relations with the Laplace dust model at the default values and its 16-84% band over the posterior. (a) the UV-optical
slope S = A_FUV/A_V against A_V at z~0: GSWLC bin medians, TNG50-SKIRT images, TNG50 particle columns at eta = 1, EAGLE-SKIRT, two
reference relations and the model. (b) E_b against delta, the model traced over stellar age. (c, d) delta and
E_b against W(H-alpha) of the KC13 stacks at z~1, with the model band."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D

from common import FONT, PALETTE, grid, load_data, save_fig_exact, style

INK, DATA, MODEL, MODEL_PALE = PALETTE["ink"], PALETTE["data"], PALETTE["model"], PALETTE["model_pale"]
TICK, LABEL, LEGEND = FONT["tick"], FONT["label"], FONT["legend"]
W_IN, LEFT, RIGHT, PH, BOTTOM, TOP, KEY = 7.1, 0.44, 0.03, 1.50, 0.38, 0.05, 0.42  # inches
GAPS = (0.33, 0.46, 0.33)  # before panels (b), (c), (d): the tick labels and label of the next panel
DLIM, WMAX, LIGHT, BAR, OFF = (-0.8, 0.35), 145.0, 0.45, "0.62", 0.012  # delta range of (b); W range; lightness outside the fit; error bars; x offset of TNG50 markers
WL, EB = r"$W_{\mathrm{H}\alpha}$ [Å]", dict(ylabel=r"$E_b$", ylim=(-0.45, 3.45), yticks=[0, 1, 2, 3])


def model_seg(a, x, y, fit):
    """Model line: solid where fit, lighter elsewhere."""
    light = ~fit | ~np.r_[fit[1:], True] | ~np.r_[True, fit[:-1]]
    a.plot(x, np.where(light, y, np.nan), color=MODEL, lw=1.5, alpha=LIGHT, zorder=3)
    a.plot(x, np.where(fit, y, np.nan), color=MODEL, lw=1.5, zorder=3.1)


def model_band(a, x, lo, hi, fit):
    """16-84% band of the model, lighter outside the fit."""
    a.fill_between(x, lo, hi, where=fit, color=MODEL_PALE, lw=0, alpha=0.85, zorder=2)
    a.fill_between(x, lo, hi, where=~fit, color=MODEL_PALE, lw=0, alpha=LIGHT, zorder=2)


def stacks(a, x, y, xerr, yerr):
    """KC13 stacks: light error bars under the model, points on top."""
    a.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="none", ecolor=BAR, elinewidth=0.6, capsize=0, zorder=1.7)
    a.plot(x, y, "o", ms=3.0, color=DATA, zorder=4)


def draw_sav(a, D):
    """Panel (a): the z~0 relation. Returns the legend blocks of the observed, simulated, model and reference series."""
    gl = a.errorbar(D["gswlc"]["logc"], D["gswlc"]["med"], yerr=D["gswlc"]["half"], fmt="o", ms=3.4, color=INK, ecolor=INK,
                    elinewidth=0.8, capsize=1.5, zorder=4)
    _, caps, bars = gl  # the GSWLC spread is drawn as light bars without caps
    for q in caps:
        q.set(markersize=0, markeredgewidth=0)
    bars[0].set(color=BAR, zorder=1.7)
    S, P = D["skirt"], D["particles"]
    sl = a.errorbar(np.asarray(S["logc"]) - OFF, S["med"], yerr=S["err"], fmt="s", ms=3.2, color=PALETTE["data2"], ecolor=PALETTE["data2"],
                    elinewidth=0.7, capsize=1.2, zorder=5)
    pl = a.errorbar(np.asarray(P["logc"]) + OFF, P["med"], yerr=P["err"], fmt="^", ms=3.4, color=PALETTE["data3"], ecolor=PALETTE["data3"],
                    elinewidth=0.7, capsize=1.2, zorder=5, mfc="white")
    M = D["model"]
    ml, = a.plot(M["logc"], M["med"], "-", color=MODEL, lw=1.6, zorder=6)
    a.fill_between(M["logc"], M["lo"], M["hi"], color=MODEL_PALE, lw=0, zorder=1)
    el, = a.plot(D["eagle"]["logAV"], D["eagle"]["logS"], "--", color=PALETTE["ref"], lw=1.2, zorder=3)
    xs = np.linspace(-1.08, 0.36, 50)
    cal, = a.plot(xs, np.full_like(xs, D["calzetti_logS"]), ":", color=PALETTE["grey"], lw=1.6, zorder=2)
    lo, hi = np.log10(D["sn20"]["AV_range"]); xr = np.linspace(lo, hi, 50)
    sn, = a.plot(xr, D["sn20"]["a"] + D["sn20"]["b"] * xr, "-.", color=INK, lw=1.1, zorder=3)
    a.grid(True, color=PALETTE["grid"], lw=0.5)
    a.set_axisbelow(True)
    band = a.fill_between([], [], [], color=MODEL_PALE, lw=0)
    return [("Observed", [gl], ["GSWLC $z\\sim0$"]),
            ("Simulations", [sl, pl, el], ["TNG50-SKIRT images", r"TNG50 particles, $\eta=1$", "EAGLE-SKIRT (T20)"]),
            ("Model", [(band, ml)], ["Laplace dust model"]),
            ("Reference relations", [cal, sn], ["Calzetti+00", "Salim & Narayanan+20"])]


def draw_model_ends(a, D):
    """The model continued to the panel edges, lighter, from the extension bins at z~0 and the first and last model bins."""
    E, M = D["ext"], D["model"]
    ex = [(E["logAV"][i], E["best"][i], E["p16"][i], E["p84"][i]) for i in range(4)]
    pt = lambda k: (M["logc"][k], M["med"][k], M["lo"][k], M["hi"][k])
    for part in ([ex[0], ex[1], ex[2], pt(0)], [pt(-1), ex[3]]):
        x, y, lo, hi = np.array(part).T
        a.plot(x, y, "-", color=MODEL, lw=1.5, alpha=LIGHT, zorder=6)
        a.fill_between(x, lo, hi, color=MODEL_PALE, alpha=LIGHT, lw=0, zorder=1)


def draw_dEb(a, D):
    """Panel (b): the model traced over stellar age with its 16-84% band, and the KC13 stacks."""
    grid(a)
    x = np.linspace(*DLIM, 461)
    a.plot(x, 0.85 - 1.9 * x, "-", color=PALETTE["grey"], lw=0.9, zorder=1.5)
    B, L, z = D["band_b"], D["line_b"], D["z1"]
    model_band(a, B["x"], B["lo"], B["hi"], B["fit"].astype(bool))
    model_seg(a, L["x"], L["y"], L["fit"].astype(bool))
    stacks(a, z["delta"], z["Eb"], z["delta_err"], z["Eb_err"])
    a.set_xlim(*DLIM)


def draw_w(a, z, m, key):
    """Panels (c, d): delta or E_b of the model and the stacks against W(H-alpha)."""
    grid(a)
    model_band(a, m["W"], m["lo"], m["hi"], m["fit"].astype(bool))
    model_seg(a, m["W"], m["ref"], m["fit"].astype(bool))
    stacks(a, z["W"], z[key], None, z[key + "_err"])
    a.set_xlim(0, WMAX)


def fmt(a, text, xlabel, xticks, ylabel, ylim, yticks, right=True):
    """Panel tag, labels, limits and ticks."""
    a.text(0.965 if right else 0.04, 0.965, text, transform=a.transAxes, ha="right" if right else "left", va="top",
           fontsize=FONT["title"], color=INK, zorder=10)
    a.set_xticks(xticks)
    a.set_xlabel(xlabel, labelpad=1)
    a.set_ylim(*ylim)
    a.set_yticks(yticks)
    a.set_ylabel(ylabel, labelpad=1)
    a.tick_params(pad=1.5)


style(legend=LEGEND, lw=1.4)
plt.rcParams.update({"xtick.labelsize": TICK, "ytick.labelsize": TICK, "axes.labelsize": LABEL})
D = load_data("08_local")
pw = (W_IN - LEFT - RIGHT - sum(GAPS)) / 4
H = KEY + BOTTOM + PH + TOP
fig = plt.figure(figsize=(W_IN, H))
a, b, c, d = (fig.add_axes([(LEFT + i * pw + sum(GAPS[:i])) / W_IN, (KEY + BOTTOM) / H, pw / W_IN, PH / H]) for i in range(4))
sav = draw_sav(a, D)
draw_model_ends(a, D)
a.set_xlim(-1.15, 0.25)
draw_dEb(b, D)
draw_w(c, D["z1"], D["W_delta"], "delta")
draw_w(d, D["z1"], D["W_Eb"], "Eb")
fmt(a, r"(a) $z\sim0$", r"$\log A_V$", [-1, -0.5, 0], r"median $\log S$", (0, 1.2), [0, 0.4, 0.8, 1.2])
fmt(b, r"(b) $z\sim1$", r"$\delta$", [-0.6, -0.3, 0], **EB)
fmt(c, r"(c) $z\sim1$", WL, [0, 50, 100], r"$\delta$", (-0.8, 0.5), [-0.5, 0, 0.5], right=False)
fmt(d, r"(d) $z\sim1$", WL, [0, 50, 100], **EB)
(_, (o,), _), (_, sim, sl), (_, mod, ml), (_, ref, rl) = sav
hs = [o, mod[0], sim[0], sim[1], sim[2], ref[0], ref[1], Line2D([], [], color=PALETTE["grey"], lw=0.9)]
ls = ["Observed (GSWLC, KC13)", ml[0], *sl, *rl, "KC13 direct fit"]
fig.legend(hs, ls, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), frameon=False, fontsize=FONT["legend"], handlelength=1.6,
           handletextpad=0.4, columnspacing=0.9, labelspacing=0.2, borderaxespad=0.1, borderpad=0.0,
           handler_map={tuple: HandlerTuple(ndivide=1, pad=0)})
save_fig_exact(fig, "08_local")
