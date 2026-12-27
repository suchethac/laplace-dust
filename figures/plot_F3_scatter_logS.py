"""Figure 08 (fig:scatter_logS): the scatter of log10 S at fixed A_V for GSWLC (dotted), the SFHs alone (dashed), the model with
galaxy-to-galaxy scatter (solid), and one SFH for every galaxy with the same inference and noise (dash-dotted). Each value is half the
16-84% width of log10 S in a GSWLC A_V bin, against the bin's median A_V. Reads load_data("F3_scatter_logS") and writes
figures/output/F3_scatter_logS.pdf.
"""
import matplotlib.pyplot as plt

from common import COL, FONT, PALETTE, grid, load_data, save_fig_exact, style

LEG = dict(frameon=True, framealpha=0.85, edgecolor="none", fancybox=False, handlelength=1.6, labelspacing=0.2,
           borderpad=0.25, handletextpad=0.4, borderaxespad=0.2, fontsize=FONT["legend"], columnspacing=0.8)
# series: key, label, colour, line style, marker (colour, line style and marker differ; lightness ordered for greyscale)
SCAT = [("a", "SFHs alone", PALETTE["model"], "--", "s"),
        ("c", "with galaxy-to-galaxy scatter", PALETTE["model"], "-", "o"),
        ("gswlc", "GSWLC", PALETTE["data"], ":", "o"),
        ("noise", "noise only (one SFH)", PALETTE["ref"], (0, (5, 1.5, 1.2, 1.5)), "^")]


def draw_scatter(ax, DB):
    """Half the 16-84% width of log10 S against the median A_V of each GSWLC bin, for the runs of the figure."""
    top = max(0.17, 1.6 * max(max(DB["scatter"][k]["hw1684"]) for k in ("a", "c", "gswlc")))
    grid(ax)
    ax.set_xlim(0, 1.7)
    ax.set_ylim(0, top)
    ax.set_xlabel(r"median $A_V$ in the bin")
    ax.set_ylabel(r"half 16–84% width" "\n" r"of $\log_{10} S$", linespacing=1.0)
    handles, labels = [], []
    for key, lab, c, ls, mk in SCAT:
        if key not in DB["scatter"]:
            continue
        s = DB["scatter"][key]
        h, = ax.plot(s["medAV"], s["hw1684"], color=c, ls=ls, lw=1.3, marker=mk, markersize=3.6)
        if "err" in s:  # GSWLC: bootstrap error of the spread per bin
            ax.errorbar(s["medAV"], s["hw1684"], yerr=s["err"], fmt="none", ecolor=c, elinewidth=0.8, capsize=1.5, zorder=h.get_zorder())
        handles.append(h)
        labels.append(lab)
    ax.legend(handles, labels, loc="upper right", **LEG)


style(size=FONT["label"], lw=1.2, legend=FONT["legend"], legend_boost=0.0)
plt.rcParams.update({"axes.labelsize": FONT["label"], "xtick.labelsize": FONT["tick"], "ytick.labelsize": FONT["tick"],
                     "legend.fontsize": FONT["legend"], "axes.titlesize": FONT["title"]})
d = load_data("F3_scatter_logS")["fig_sfh"]
fig, ax = plt.subplots(figsize=(3.35, 2.3))
fig.subplots_adjust(left=0.23, right=0.97, bottom=0.22, top=0.96)
draw_scatter(ax, d)
save_fig_exact(fig, "F3_scatter_logS")
