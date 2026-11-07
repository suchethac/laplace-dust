"""Shared paths, colors and helpers for the paper figures.

Layout
    figures/prep_<NN>_<label>.py   recomputes a figure's data with this package and writes figures/output/data/<NN>_<label>.json
    figures/plot_<NN>_<label>.py   reads the shipped laplace_dust/data/figdata/<NN>_<label>.json and draws the figure
The plot scripts contain no physics: everything they draw is in the JSON.  They find the data through the installed
package, so they run from any working directory.
"""
from __future__ import annotations

import json
import os
import sys
from importlib.resources import files
from typing import Any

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


def _to_json(obj: Any):
    """Convert numpy scalars and arrays for json.dump."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    raise TypeError(type(obj))


def _arrays(obj: Any):
    """Turn rectangular numeric lists into numpy arrays, recursively; ragged lists stay lists."""
    if isinstance(obj, dict):
        return {k: _arrays(v) for k, v in obj.items()}
    if isinstance(obj, list):
        numeric = obj and all(isinstance(v, (int, float)) or v is None or isinstance(v, list) for v in obj)
        if numeric:  # try a rectangular float array; fall back to a list of converted elements
            try:
                return np.array(obj, dtype=float)
            except ValueError:
                pass
        return [_arrays(v) for v in obj]
    return obj


def load_data(name: str) -> dict:
    """Read the shipped data of figure ``name`` (e.g. "04_params"); numeric lists come back as numpy arrays."""
    return _arrays(json.loads((SHIPPED / f"{name}.json").read_text()))


def load_output_data(name: str) -> dict:
    """Read a recomputed figure data file from figures/output/data/."""
    with open(os.path.join(OUTPUT_DATA, f"{name}.json")) as f:
        return _arrays(json.load(f))


def save_data(name: str, payload: dict) -> str:
    """Write recomputed figure data to figures/output/data/<name>.json and return the path."""
    os.makedirs(OUTPUT_DATA, exist_ok=True)
    path = os.path.join(OUTPUT_DATA, f"{name}.json")
    with open(path, "w") as f:
        json.dump(payload, f, default=_to_json, separators=(",", ":"))
    print(f"wrote {path} ({os.path.getsize(path) // 1024} KB)")
    return path


def save_fig(fig, name: str, show: bool = False, pad: float = 0.02) -> str:
    """Save figures/output/<name>.pdf (tight bounding box) and return the path; show it inline when asked."""
    os.makedirs(OUTPUT, exist_ok=True)
    path = os.path.join(OUTPUT, f"{name}.pdf")
    fig.savefig(path, bbox_inches="tight", pad_inches=pad)
    if show:  # inside a notebook
        plt.show()
    else:
        plt.close(fig)
    return path


def style(**kw) -> None:
    """Apply the paper's matplotlib style (see style.py); keyword overrides go through."""
    from style import use  # local import so that the module is found from any working directory

    use(**kw)


def panel_label(ax, text: str, x: float = 0.97, y: float = 0.04, ha: str = "right", **kw) -> None:
    """Put a panel label such as "(a)" inside the axes."""
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, **kw)


def grid(ax) -> None:
    """A light grid behind the data."""
    ax.grid(True, color=COL["grid"], lw=0.5)
    ax.set_axisbelow(True)


def density_contours(ax, x, y, color, xlog=False, bins=(40, 36), xrange=None, yrange=None, levels=(0.95, 0.68),
                     smooth=0.8, fill_alpha=0.12, line_alpha=0.7, lw=0.7, zorder=0) -> None:
    """Draw the 68% and 95% contours of the 2-d density of the points (x, y)."""
    from scipy.ndimage import gaussian_filter

    xx = np.log10(x) if xlog else np.asarray(x)  # histogram in log x when asked
    xr = (xx.min(), xx.max()) if xrange is None else xrange
    yr = (np.min(y), np.max(y)) if yrange is None else yrange
    H, xe, ye = np.histogram2d(xx, y, bins=bins, range=(xr, yr))  # the 2-d histogram
    Hs = np.sort(H.ravel())[::-1]  # bin counts from the densest down
    cum = np.cumsum(Hs) / Hs.sum()  # the enclosed fraction
    lv = sorted(Hs[np.searchsorted(cum, f)] for f in levels)  # the counts that enclose each level
    Hf = gaussian_filter(H, smooth)  # smoothed for drawing
    xc = 0.5 * (xe[1:] + xe[:-1])
    yc = 0.5 * (ye[1:] + ye[:-1])
    if xlog:
        xc = 10**xc
    ax.contourf(xc, yc, Hf.T, levels=[lv[0], lv[-1], Hf.max() + 1], colors=[color], alpha=fill_alpha, zorder=zorder)
    ax.contour(xc, yc, Hf.T, levels=lv, colors=[color], linewidths=lw, alpha=line_alpha, zorder=zorder)
