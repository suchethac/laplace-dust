"""Figure 10 (fig:sfh): one dust grain model gives a diversity of attenuation curves.

Three panels of A_lambda/A_V: (a) five named star formation histories (SFHs) and stochastic SFHs, (b) simulated SFHs with a fixed
geometry, (c) simulated SFHs with geometry drawn from priors. Gray lines are reference curves.
Reads laplace_dust/data/figdata/10_sfh.json.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
from common import COL, grid, load_data, save_fig, style
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D

NAME = "10_sfh"  # figure and data file name
SFH_COLORS = ["#d62728", "#8c564b", "#1baf7a", "#bcbd22", "#e377c2"]  # five named SFHs
REF_STYLES = [":", "-.", (0, (1, 1))]  # Calzetti, SMC bar, Milky Way
UM, TNG, STOCH = COL["blue"], COL["orange"], COL["purple"]  # colors of the three populations
PANEL_TEXT = ["(a) five SFHs, stochastic SFHs", "(b) simulated SFHs, fixed geometry", "(c) simulated SFHs, geometry from priors"]
# short legend names for the reference curves and the named SFHs
SHORT = {"Calzetti et al. (2000)": "Calzetti 2000", "SMC bar extinction (Gordon et al. 2003)": "SMC bar",
         "MW extinction (Cardelli et al. 1989)": "MW", "dust grain curve": "effective extinction curve", "burst": "burst ",
         "constant, 300": "const. 300 Myr ", "constant, 10": "const. 10 Gyr ", "delayed, tau=3": r"del. $\tau$=3 Gyr ",
         "delayed, tau=1": r"del. $\tau$=1 Gyr "}
KW = dict(fontsize=7.5, handlelength=1.6, labelspacing=0.22, columnspacing=0.7, handletextpad=0.35, borderaxespad=0.3,
          borderpad=0.3, frameon=True, framealpha=0.5, edgecolor="none")  # legend look


def short(label):
    """Shorten a legend name; names ending in a space carry the value after the equals sign in brackets."""
    for key, value in SHORT.items():
        if label.startswith(key):
            return value + ("(" + label.split("=")[-1].rstrip(")").strip() + ")" if value.endswith(" ") else "")
    return label


def main(show: bool = False) -> str:
    """Draw the figure from the shipped data and return the path of the PDF."""
    style(legend=4.7, lw=1.2, size=9)  # the paper's style
    d = load_data(NAME)  # curves and population percentiles
    x, xb = d["inv_lam"], d["inv_lam_bands"]  # wavelength grids of the curves and of the percentile bands
    handles = {}  # legend name -> line or patch, to build the grouped legends

    def remember(handle, label):
        handles.setdefault(label, handle)  # keep the first handle of each name

    def draw_bands(ax, q, color, name, fill=True):
        """Draw the median, 16-84 and 2.5-97.5 percent range of a population, as filled bands or as lines."""
        if fill:
            remember(ax.fill_between(xb, q[0], q[4], color=color, alpha=0.13, lw=0), f"{name}: 2.5–97.5%")  # wide band
            remember(ax.fill_between(xb, q[1], q[3], color=color, alpha=0.32, lw=0), f"{name}: 16–84%")  # narrow band
        else:
            for k in (0, 4):
                ax.plot(xb, q[k], color=color, lw=0.8, ls=":")  # dotted 2.5 and 97.5 percent lines
            for k in (1, 3):
                ax.plot(xb, q[k], color=color, lw=0.9, ls="--")  # dashed 16 and 84 percent lines
            remember(Line2D([], [], color=color, lw=0.8, ls=":"), f"{name}: 2.5–97.5%")  # legend entry
            remember(Line2D([], [], color=color, lw=0.9, ls="--"), f"{name}: 16–84%")  # legend entry
        remember(ax.plot(xb, q[2], color=color, lw=1.6)[0], f"{name}: median")  # median attenuation curve

    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.15), sharey=True)  # three panels with one y axis
    fig.subplots_adjust(wspace=0.1)  # narrow gaps
    for i, a in enumerate(ax):
        grid(a)  # light grid
        a.set_xlim(1, 8.2)  # wavelength range
        a.set_ylim(0, 8)  # height
        a.set_xlabel(r"$1/\lambda$ [$\mu$m$^{-1}$]")  # x label
        a.set_title(PANEL_TEXT[i], fontsize=8, pad=3)  # panel title
        for ref, ls in zip(d["reference"], REF_STYLES):
            remember(a.plot(x, ref["curve"], color=COL["grey"], ls=ls, lw=1.0)[0], ref["label"])  # published reference curve
        remember(a.plot(x, d["grain_curve"], color=COL["ink"], ls="--", lw=1.0)[0], r"dust grain curve ($f_{\rm C}=0.34$, $\eta=1$)")  # effective extinction of the grains
    draw_bands(ax[0], d["prior_geometry"]["stoch"], STOCH, "stochastic SFHs, geometry from priors")  # stochastic SFHs in panel (a)
    for s, color in zip(d["named"], SFH_COLORS):
        remember(ax[0].plot(x, s["curve"], color=color, lw=1.1)[0], f"{s['label']} ($A_V$ = {s['AV']:.2f})")  # one named SFH
    ax[0].set_ylabel(r"$A_\lambda/A_V$")  # y label
    draw_bands(ax[1], d["fiducial_geometry"]["um"], UM, "UniverseMachine SFHs")  # UniverseMachine SFHs, fixed geometry
    draw_bands(ax[1], d["fiducial_geometry"]["tng"], TNG, "TNG300 SFHs", fill=False)  # TNG300 SFHs, fixed geometry
    draw_bands(ax[2], d["prior_geometry"]["um"], UM, "UniverseMachine SFHs")  # UniverseMachine SFHs, prior geometry
    draw_bands(ax[2], d["prior_geometry"]["tng"], TNG, "TNG300 SFHs", fill=False)  # TNG300 SFHs, prior geometry
    labels = list(handles)  # all legend names
    stoch = [l for l in labels if l.startswith("stochastic")]  # stochastic entries
    refs = [l for l in labels if l in [r["label"] for r in d["reference"]] or l.startswith("dust grain")]  # reference entries
    named = [l for l in labels if any(l.startswith(s["label"]) for s in d["named"])]  # named SFH entries
    legend_a = ax[0].legend([tuple(handles[l] for l in stoch)] + [handles[l] for l in named], ["stochastic SFHs"] + [short(l) for l in named],
                            loc="upper left", ncol=1, handler_map={tuple: HandlerTuple(ndivide=None)},
                            **dict(KW, handlelength=1.1, columnspacing=0.4, handletextpad=0.3))  # legend of panel (a)
    ax[0].add_artist(legend_a)  # keep it
    ax[1].legend([handles[l] for l in refs], [short(l) for l in refs], loc="upper left", ncol=1, title="reference curves (all panels)",
                 title_fontsize=7.5, **dict(KW, handlelength=1.1, columnspacing=0.4, handletextpad=0.3))  # legend of the reference curves
    um = [l for l in labels if l.startswith("UniverseMachine")][::-1]  # UniverseMachine entries
    tng = [l for l in labels if l.startswith("TNG300")][::-1]  # TNG300 entries
    names = lambda n, l: n if l.endswith("median") else l.split(": ")[1]  # median keeps the population name, bands keep their range
    for a in ax[2:]:
        a.legend([handles[l] for l in um + tng], [names("UniverseMachine", l) for l in um] + [names("TNG300", l) for l in tng],
                 loc="upper left", ncol=2, **dict(KW, handlelength=1.3, columnspacing=0.5))  # legend of the populations
    return save_fig(fig, NAME, show)  # write the PDF


if __name__ == "__main__":
    main()
