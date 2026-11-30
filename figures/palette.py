"""The paper's palette: blue based with one warm accent.  Every plot script takes its colors from here."""
import numpy as np
import matplotlib.pyplot as plt

# ---- the ONE paper palette ------------------------------
# Every plot script imports from here; no hard-coded colours in the plot scripts.
PALETTE = dict(
    ink="#141820", grey="#9a9ea8", lightgrey="#9a9ea8", grid="#e3e2de", ref="#5b606b",   # text, neutral lines (reference lines are grey dashed), grid
    base="#2546a8",                  # the intuition figure's blue
    data="#1b4f8a", data_pale="#a9c4e0",       # data / simulation points (old Fig. 5 blue); pale = weak signal / unconstrained
    accent="#e69f00", accent_pale="#f6d8a0",     # second class (orange)
    model="#b0203a", model_pale="#e8aeb8",      # model / fit lines (crimson); bands are the same crimson at low alpha (pink)
    accent_light="#f1e2bf", accent_mid="#d9b56f", accent_dark="#8f6a2a",   # observational ranges: warm sand tones in three lightness steps, distinct from the pink model band
    young="#2546a8", old="#ef8a7a", old_text="#b8402f", dust="#8a6d4b", dust_dark="#3a302a")   # young blue / old coral where a figure encodes age
# observational ranges (z~1 KC13 / z~0 GSWLC / both): warm tone in three lightness steps, z~0 also hatched
OBS = {"z1": dict(label=r"$z\sim1$ (KC13)", fc=PALETTE["accent_light"], ec="#b79349", hatch=None, alpha=0.85),
       "z0": dict(label=r"$z\sim0$ (GSWLC)", fc=PALETTE["accent_mid"], ec="#7a5a22", hatch="////", alpha=0.7),
       "joint": dict(label="both (joint)", fc=PALETTE["accent_dark"], ec=PALETTE["accent_dark"], hatch=None, alpha=0.8)}
# categorical lines (distinguish also by line style or marker): dark blue, mid blue, pale blue, orange, crimson, grey
CAT = ["#1b4f8a", "#5b8fc9", "#a9c4e0", "#e69f00", "#b0203a", "#7a8291"]
# legacy dictionary: the colours the older figures used before the restyle .
# aqua and green map to blues of CAT.
COL = dict(ink="#141820", grey="#7a8291", lightgrey="#9a9ea8", grid="#e3e2de",
           blue="#2a78d6", orange="#eb6834", aqua=CAT[2], violet="#6250d6", purple="#7b6fd0",
           red="#c23b6b", green=CAT[1], darkred="#c23b3b", dust="#8a6d4b", young="#3b7dd8", old="#d4553a")

# ---- per-figure colour constants (each plot script reads its own; no single global map) ----------------------------------
LAPLACE_CMAP = "Oranges"                                                    # Fig. 2 image maps (panels c, d)
LAPLACE_SLICES = {"3 Myr": "#2563eb", "3 Gyr": "#dc2626"}          # young / old slice lines
LAPLACE_MARKS = {"V": PALETTE["data"], "UV bump": "#111111", "FUV": "#7c3aed"}  #
GALAXY_YOUNG, GALAXY_OLD, GALAXY_INK = "#2563eb", "#dc2626", "#0b0b0b"   # Figs. 1 (fig_galaxy, fig_galaxy_age)
GALAXY_OLD_RAMP, GALAXY_OLD_END, GALAXY_DUST = "#f6c9bf", "#3a0c0c", "#1b1714"
PARAMS_BELOW = ["#1f4e9c", "#4d8fdc", "#9cc3ee"]              # fig_params: 3rd, 2nd, 1st value below the fiducial
PARAMS_ABOVE = ["#f0a78f", "#e0603c", "#9e2a1a"]              # 1st, 2nd, 3rd above
PARAMS_EXT, PARAMS_TEXT = "#8a8f99", "#4a4d55"
SFH_COLOURS = ["#d62728", "#8c564b", CAT[1], "#bcbd22", "#e377c2"]     # five named SFHs ()
SFH_BANDS = dict(um=COL["blue"], tng=COL["orange"], stoch=COL["purple"])
LOCAL = dict(chevallard="#D55E00", kc13="#0072B2", s18="#E69F00", n18="#CC79A7", trayford="#6E6E6E",
             gswlc_fill=PALETTE["accent_mid"], gswlc_line=PALETTE["accent_dark"])
KC_SWEEPS = dict(constant=COL["blue"], delayed=COL["orange"], burst=PALETTE["model"])
SCATTER_RUNS = ["#0072B2", "#141820", "#E69F00", "#7f2704", "#CC79A7", "#7a8291"]  # distinct hues : mixed = blue/black, layer = gold/burnt orange; thicker tau darker; L* 46/8/71/29
AGE_H2_AGES = ["#0072B2", "#56B4E9", "#E69F00", "#D55E00"]         # Okabe-Ito young to old ()
AGE_H2_MEAN, AGE_H2_DEPTH = "#141820", "#D55E00"
CLOUD_CASES = ["#1a1a1a", "#5c5c5c", "#9a9a9a"]; CLOUD_CURVES = ["#1a1a1a", "#6a6a6a", "#a8a8a8"]  # greys
AGE_POINTS_GREY = "#6e6e6e"                         # fu_age points; age_columns uses ink
LIT_MODEL_GREY = "#6e6e6e"
JOINT_FILL = ["#d0d0d0", "#8c8c8c"]; JOINT_LINE = "#1a1a1a"
CLUMPS_PAL = {-3.0: "#3f007d", -1.0: "#6a51a3", -0.5: "#807dba", -0.3: "#9e9ac8", -0.1: "#c9b3d6", 0.0: "#e69f00", 0.5: "#f6d8a0"}  # purples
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
