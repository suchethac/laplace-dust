"""The figure palette of the companion repository: blue based, with one warm accent and no green or teal.

Pure colour definitions with no paths or styles, so that any script can load it.  common.py re-exports everything."""
import numpy as np
import matplotlib.pyplot as plt

PALETTE = dict(
    ink="#141820", grey="#9a9ea8", lightgrey="#9a9ea8", grid="#e3e2de", ref="#5b606b",
    base="#2546a8",
    data="#141820", data_pale="#a6a6a6",
    accent="#e69f00", accent_pale="#f6d8a0",
    model="#1b4f8a", model_pale="#b7cde6",
    data_single="#c0262d",
    data2="#e06210", data3="#5b8fc9",
    accent_light="#f1e2bf", accent_mid="#d9b56f", accent_dark="#8f6a2a",
    young="#2546a8", old="#ef8a7a", old_text="#b8402f", dust="#8a6d4b", dust_dark="#3a302a")
OBS = {"z1": dict(label=r"$z\sim1$ (KC13)", fc=PALETTE["accent_light"], ec="#b79349", hatch=None, alpha=0.85),
       "z0": dict(label=r"$z\sim0$ (GSWLC)", fc=PALETTE["accent_mid"], ec="#7a5a22", hatch="////", alpha=0.7),
       "joint": dict(label="both (joint)", fc=PALETTE["accent_dark"], ec=PALETTE["accent_dark"], hatch=None, alpha=0.8)}
CAT = ["#1b4f8a", "#5b8fc9", "#a9c4e0", "#e69f00", "#b0203a", "#7a8291"]
COL = dict(ink="#141820", grey="#7a8291", lightgrey="#9a9ea8", grid="#e3e2de",
           blue="#2a78d6", orange="#eb6834", aqua=CAT[2], violet="#6250d6", purple="#7b6fd0",
           red="#c23b6b", green=CAT[1], darkred="#c23b3b", dust="#8a6d4b", young="#3b7dd8", old="#d4553a")

LAPLACE_CMAP = "Oranges"
LAPLACE_SLICES = {"3 Myr": "#2563eb", "3 Gyr": "#dc2626"}
LAPLACE_MARKS = {"V": PALETTE["data"], "UV bump": "#111111", "FUV": "#7c3aed"}
GALAXY_YOUNG, GALAXY_OLD, GALAXY_INK = "#2563eb", "#dc2626", "#0b0b0b"
GALAXY_OLD_RAMP, GALAXY_OLD_END, GALAXY_DUST = "#f6c9bf", "#3a0c0c", "#1b1714"
PARAMS_BELOW = ["#1f4e9c", "#4d8fdc", "#9cc3ee"]
PARAMS_ABOVE = ["#f0a78f", "#e0603c", "#9e2a1a"]
PARAMS_EXT, PARAMS_TEXT = "#8a8f99", "#4a4d55"
SFH_COLOURS = ["#d62728", "#8c564b", CAT[1], "#bcbd22", "#e377c2"]
SFH_BANDS = dict(um=COL["blue"], tng=COL["orange"], stoch=COL["purple"])
LOCAL = dict(chevallard="#D55E00", kc13="#0072B2", s18="#E69F00", n18="#CC79A7", trayford="#6E6E6E",
             gswlc_fill=PALETTE["accent_mid"], gswlc_line=PALETTE["accent_dark"])
KC_SWEEPS = dict(constant=COL["blue"], delayed=COL["orange"], burst=PALETTE["model"])
SCATTER_RUNS = ["#0072B2", "#141820", "#E69F00", "#7f2704", "#CC79A7", "#7a8291"]
AGE_H2_AGES = ["#0072B2", "#56B4E9", "#E69F00", "#D55E00"]
AGE_H2_MEAN, AGE_H2_DEPTH = "#141820", "#D55E00"
CLOUD_CASES = ["#1a1a1a", "#5c5c5c", "#9a9a9a"]; CLOUD_CURVES = ["#1a1a1a", "#6a6a6a", "#a8a8a8"]
MW_EXTINCTION = dict(color="#35c46a", ls=(0, (3.6, 1.3, 1, 1.3)), lw=1.8, label="MW extinction curve")  # Figures 9 and 10
AGE_POINTS_GREY = "#6e6e6e"
LIT_MODEL_GREY = "#6e6e6e"
JOINT_FILL = ["#d0d0d0", "#8c8c8c"]; JOINT_LINE = "#1a1a1a"
CLUMPS_PAL = {-3.0: "#3f007d", -1.0: "#6a51a3", -0.5: "#807dba", -0.3: "#9e9ac8", -0.1: "#c9b3d6", 0.0: "#e69f00", 0.5: "#f6d8a0"}
CLUMPS_GREY, CLUMPS_TEXT = "#8a8f99", "#5b606b"


def seq_cmap(lo=0.22, hi=1.0, name="paper_blues"):
    """Sequential map: matplotlib 'Blues' truncated so the lightest end stays visible on white."""
    from matplotlib.colors import LinearSegmentedColormap
    base = plt.get_cmap("Blues")
    return LinearSegmentedColormap.from_list(name, base(np.linspace(lo, hi, 256)))


def seq_colors(n, lo=0.3, hi=0.95):
    """n ordered colours, light to dark, from the paper sequential map."""
    return [plt.get_cmap("Blues")(v) for v in np.linspace(lo, hi, n)]


def rank_style(n_below, n_above):
    """Colours and markers for curves ranked relative to a base (black): lowest..highest as light..dark blues (ordered lightness)."""
    marks = ["o", "s", "^", "D", "v"]
    cols = seq_colors(max(n_below + n_above, 1), 0.3, 0.9)
    out = []
    for i in range(n_below + 1 + n_above):
        out.append(("#000000" if i == n_below else cols[i - (1 if i > n_below else 0)], marks[i]))
    return out
