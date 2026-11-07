"""Shared paths, colors and helpers for the paper figures.

Layout
    figures/prep_<NN>_<label>.py   recomputes a figure's data with this package and writes figures/output/data/<NN>_<label>.json
    figures/plot_<NN>_<label>.py   reads the shipped laplace_dust/data/figdata/<NN>_<label>.json and draws the figure
The plot scripts contain no physics: everything they draw is in the JSON.  They find the data through the installed
package, so they run from any working directory.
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
OUTPUT = os.path.join(HERE, "output")  # where the PDFs go (git-ignored)
OUTPUT_DATA = os.path.join(OUTPUT, "data")  # where recomputed JSON goes (never overwrites the shipped data)
SHIPPED = files("laplace_dust") / "data" / "figdata"  # the data behind the manuscript figures

COL = dict(  # the colors used across the paper; one place so that a change propagates
    ink="#141820", grey="#7a8291", lightgrey="#9a9ea8", grid="#e3e2de",
    blue="#2a78d6", orange="#eb6834", aqua="#1baf7a", violet="#6250d6", purple="#7b6fd0",
    red="#c23b6b", green="#2e9e4f", darkred="#c23b3b", dust="#8a6d4b", young="#3b7dd8", old="#d4553a",
)


def _to_json(obj):
    """Convert numpy scalars and arrays for json.dump."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj.item()  # a numpy scalar


def _arrays(obj):
    """Turn numeric lists into numpy arrays, recursively; lists of dictionaries stay lists."""
    if isinstance(obj, dict):
        return {key: _arrays(value) for key, value in obj.items()}
    if isinstance(obj, list):
        numeric = obj and all(isinstance(v, (int, float)) or v is None or isinstance(v, list) for v in obj)
        if numeric:
            return np.array(obj, dtype=float)  # None becomes nan
        return [_arrays(v) for v in obj]
    return obj


def load_data(name):
    """Read the shipped data of figure ``name`` (e.g. "04_params"); numeric lists come back as numpy arrays."""
    return _arrays(json.loads((SHIPPED / f"{name}.json").read_text()))


def save_data(name, payload):
    """Write recomputed figure data to figures/output/data/<name>.json and return the path."""
    os.makedirs(OUTPUT_DATA, exist_ok=True)
    path = os.path.join(OUTPUT_DATA, f"{name}.json")
    with open(path, "w") as f:
        json.dump(payload, f, default=_to_json, separators=(",", ":"))
    print(f"wrote {path} ({os.path.getsize(path) // 1024} KB)")
    return path


def save_fig(fig, name, show=False, pad=0.02):
    """Save figures/output/<name>.pdf (tight bounding box) and return the path; show it inline when asked."""
    os.makedirs(OUTPUT, exist_ok=True)
    path = os.path.join(OUTPUT, f"{name}.pdf")
    fig.savefig(path, bbox_inches="tight", pad_inches=pad)
    if show:  # inside a notebook
        plt.show()
    else:
        plt.close(fig)
    return path


def style(**kw):
    """Apply the paper's matplotlib style (see style.py); keyword overrides go through."""
    from style import use  # imported here so that figures/ need not be on the path when common is imported

    use(**kw)


def panel_label(ax, text, x=0.97, y=0.04, ha="right", **kw):
    """Put a panel label such as "(a)" inside the axes."""
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, **kw)


def grid(ax):
    """A light grid behind the data."""
    ax.grid(True, color=COL["grid"], lw=0.5)
    ax.set_axisbelow(True)


def density_contours(ax, x, y, color, bins=(40, 36), levels=(0.95, 0.68), smooth=0.8, fill_alpha=0.12, line_alpha=0.7,
                     lw=0.7, zorder=0):
    """Draw the 68% and 95% contours of the 2-d density of the points (x, y)."""
    from scipy.ndimage import gaussian_filter

    x_range = (x.min(), x.max())  # the histogram covers all the points
    y_range = (np.min(y), np.max(y))
    counts, x_edges, y_edges = np.histogram2d(x, y, bins=bins, range=(x_range, y_range))  # the 2-d histogram
    densest_first = np.sort(counts.ravel())[::-1]  # bin counts from the densest down
    enclosed = np.cumsum(densest_first) / densest_first.sum()  # the fraction of points enclosed so far
    level_counts = sorted(densest_first[np.searchsorted(enclosed, f)] for f in levels)  # counts that enclose each level
    smoothed = gaussian_filter(counts, smooth)  # smoothed for drawing
    x_centers = 0.5 * (x_edges[1:] + x_edges[:-1])
    y_centers = 0.5 * (y_edges[1:] + y_edges[:-1])
    fill_levels = [level_counts[0], level_counts[-1], smoothed.max() + 1]  # shade everything inside the outer contour
    ax.contourf(x_centers, y_centers, smoothed.T, levels=fill_levels, colors=[color], alpha=fill_alpha, zorder=zorder)
    ax.contour(x_centers, y_centers, smoothed.T, levels=level_counts, colors=[color], linewidths=lw, alpha=line_alpha,
               zorder=zorder)
