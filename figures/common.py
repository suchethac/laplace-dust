"""Shared paths, colors and helpers for the paper figures.

Layout
    figures/plot_<NN>_<label>.py   reads the shipped laplace_dust/data/figdata/<NN>_<label>.json and draws figure NN of the paper
    figures/prep_<NN>_<label>.py   (some figures) recomputes that data with this package into figures/output/data/<NN>_<label>.json
The plot scripts contain no physics: everything they draw is in the JSON.  They find the data through the installed
package, so they run from any working directory.  The style, colors and helpers are those of the paper, so each figure
comes out as it is printed.
"""
import json
import os
import sys
from importlib.resources import files

import matplotlib
import numpy as np

if "ipykernel" not in sys.modules:  # headless unless we are inside a notebook
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))  # the figures/ folder of the repository
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # so that palette.py and style.py are found from any working directory
from palette import *  # noqa: E402,F401,F403  (PALETTE, OBS, CAT, COL and the per-figure colors)

OUTPUT = os.path.join(HERE, "output")  # where the PDFs go (git-ignored)
OUTPUT_DATA = os.path.join(OUTPUT, "data")  # where recomputed JSON goes (never overwrites the shipped data)
SHIPPED = files("laplace_dust") / "data" / "figdata"  # the data behind the paper's figures
FONT = dict(tick=10.0, label=10.5, legend=10.0, annot=10.0, title=10.5)  # font sizes in points at the printed size


def _to_json(obj):
    """Convert numpy scalars and arrays for json.dump."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()  # arrays become nested lists
    return obj.item()  # a numpy scalar becomes a Python number


def _is_numeric(obj):
    """True for a number, None, or a non-empty list of such (at any depth)."""
    return isinstance(obj, (int, float)) or obj is None or (isinstance(obj, list) and obj and all(_is_numeric(v) for v in obj))


def _arrays(obj):
    """Turn rectangular numeric lists into numpy arrays, recursively; ragged lists become lists of arrays."""
    if isinstance(obj, dict):
        return {key: _arrays(value) for key, value in obj.items()}  # every value of a dictionary
    if isinstance(obj, list):
        if _is_numeric(obj):
            try:
                return np.array(obj, dtype=float)  # 1-d or n-d numbers; None becomes nan
            except ValueError:
                pass  # ragged: fall through to a list of arrays
        return [_arrays(v) for v in obj]  # lists of dictionaries or of ragged rows stay lists
    return obj  # strings, booleans


def load_data(name):
    """Read the shipped data of figure ``name`` (e.g. "08_params"); numeric lists come back as numpy arrays."""
    return _arrays(json.loads((SHIPPED / f"{name}.json").read_text()))


def save_data(name, payload):
    """Write recomputed figure data to figures/output/data/<name>.json and return the path."""
    os.makedirs(OUTPUT_DATA, exist_ok=True)  # create the output folder on first use
    path = os.path.join(OUTPUT_DATA, f"{name}.json")
    with open(path, "w") as f:
        json.dump(payload, f, default=_to_json, separators=(",", ":"))  # compact JSON
    print(f"wrote {path} ({os.path.getsize(path) // 1024} KB)")
    return path


def _finish(fig, show):
    """Show the figure inline (in a notebook, or when asked) or close it."""
    if show or "ipykernel" in sys.modules:
        plt.show()
    else:
        plt.close(fig)


def save_fig(fig, name, pad=0.02, show=False):
    """Save figures/output/<name>.pdf cropped to its content (``pad`` inches of margin) and return the path."""
    os.makedirs(OUTPUT, exist_ok=True)
    path = os.path.join(OUTPUT, f"{name}.pdf")
    fig.savefig(path, bbox_inches="tight", pad_inches=pad)  # tight crop, as in the paper
    _finish(fig, show)
    return path


def save_fig_exact(fig, name, show=False):
    """Save figures/output/<name>.pdf at the figure's own size (no crop), so a 3.35 in figure prints at scale 1."""
    os.makedirs(OUTPUT, exist_ok=True)
    path = os.path.join(OUTPUT, f"{name}.pdf")
    with plt.rc_context({"savefig.bbox": None}):  # the style crops by default; this figure keeps its size
        fig.savefig(path)
    _finish(fig, show)
    return path


def style(**kw):
    """Apply the paper's style (style.py), its font sizes and the light grid; keyword overrides (legend=, lw=, size=) go to style.use."""
    from style import use

    use(**kw)  # the scienceplots style, line widths and fonts
    paper_fonts()  # one set of font sizes for every figure
    plt.rcParams.update({"axes.grid": True, "grid.color": PALETTE["grid"], "grid.linewidth": 0.5, "grid.linestyle": "-",
                         "axes.axisbelow": True})  # light grid on every axis (turn off on image axes)


def paper_fonts():
    """Set the paper's font sizes: tick labels 10 pt, axis labels 10.5 pt, legends 10 pt, titles 10.5 pt."""
    plt.rcParams.update({"axes.labelsize": FONT["label"], "xtick.labelsize": FONT["tick"], "ytick.labelsize": FONT["tick"],
                         "legend.fontsize": FONT["legend"], "font.size": FONT["tick"], "axes.titlesize": FONT["title"]})


def panel_label(ax, text, x=0.97, y=0.04, ha="right", **kw):
    """Put a panel label such as "(a)" inside the axes (default lower right)."""
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, **kw)


def panel_letter(ax, letter, x=0.03, y=0.97, **kw):
    """A bare panel letter "(a)" in the top-left corner of ax, with no title text."""
    kw = dict(dict(fontsize=FONT["title"], ha="left", va="top", color=PALETTE["ink"], zorder=10), **kw)
    return ax.text(x, y, f"({letter})", transform=ax.transAxes, **kw)


def grid(ax):
    """A light grid behind the data."""
    ax.grid(True, color=COL["grid"], lw=0.5)  # the paper's light grey grid
    ax.set_axisbelow(True)  # grid lines under the data


def density_contours(ax, x, y, color, xlog=False, bins=(40, 36), xrange=None, yrange=None, levels=(0.95, 0.68),
                     smooth=0.8, fill_alpha=0.12, line_alpha=0.7, lw=0.7, zorder=0):
    """Draw the 68% and 95% contours of the 2-d density of the points (x, y); xlog bins x in log10."""
    from scipy.ndimage import gaussian_filter

    xx = np.log10(x) if xlog else x  # the coordinate that is binned
    xr = (xx.min(), xx.max()) if xrange is None else xrange  # the histogram covers all the points unless a range is given
    yr = (y.min(), y.max()) if yrange is None else yrange
    counts, x_edges, y_edges = np.histogram2d(xx, y, bins=bins, range=(xr, yr))  # the 2-d histogram
    densest_first = np.sort(counts.ravel())[::-1]  # bin counts from the densest down
    enclosed = np.cumsum(densest_first) / densest_first.sum()  # the fraction of points enclosed so far
    level_counts = sorted(densest_first[np.searchsorted(enclosed, f)] for f in levels)  # counts that enclose each level
    smoothed = gaussian_filter(counts, smooth)  # smoothed for drawing
    x_centers = 0.5 * (x_edges[1:] + x_edges[:-1])  # bin centers
    y_centers = 0.5 * (y_edges[1:] + y_edges[:-1])
    if xlog:
        x_centers = 10**x_centers  # back to linear x for the axes
    fill_levels = [level_counts[0], level_counts[-1], smoothed.max() + 1]  # shade everything inside the outer contour
    ax.contourf(x_centers, y_centers, smoothed.T, levels=fill_levels, colors=[color], alpha=fill_alpha, zorder=zorder)
    ax.contour(x_centers, y_centers, smoothed.T, levels=level_counts, colors=[color], linewidths=lw, alpha=line_alpha,
               zorder=zorder)


def running_mean(x, c, v=None, w=0.2):
    """Running mean of c over a window of width w in x, using only the points where the mask v is True (NaN elsewhere)."""
    x = np.asarray(x, float)
    c = np.asarray(c, float)
    v = np.ones(c.shape, bool) if v is None else np.asarray(v, bool)  # all points by default
    out = np.full(c.shape, np.nan)
    for i in np.flatnonzero(v):
        window = v & (np.abs(x - x[i]) <= w / 2)  # the points within w/2 of point i
        out[i] = c[window].mean()
    return out
