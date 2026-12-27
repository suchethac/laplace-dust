"""Shared helpers for the figures of the companion repository: the paper's style, font sizes and drawing helpers.

Plot scripts read the shipped laplace_dust/data/figdata/<NN>_<label>.json through load_data and write figures/output/<NN>_<label>.pdf
through save_fig or save_fig_exact.  The helpers are those of the paper's figures, so each figure comes out as it is printed.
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
import style as figstyle  # noqa: E402  (the paper's scienceplots style and font sizes)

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
    """Read the shipped data of figure ``name`` (e.g. "08_local"); numeric lists come back as numpy arrays."""
    return _arrays(json.loads((SHIPPED / f"{name}.json").read_text()))


def save_data(name, payload):
    """Write recomputed figure data to figures/output/data/<name>.json and return the path."""
    os.makedirs(OUTPUT_DATA, exist_ok=True)  # create the output folder on first use
    path = os.path.join(OUTPUT_DATA, f"{name}.json")
    with open(path, "w") as f:
        json.dump(payload, f, default=_to_json, separators=(",", ":"))  # compact JSON
    print(f"wrote {path} ({os.path.getsize(path) // 1024} KB)")
    return path


def save_fig(fig, name, pad=0.02):
    """Save figures/output/<name>.pdf cropped to its content (``pad`` inches of margin)."""
    os.makedirs(OUTPUT, exist_ok=True)  # create the output folder on first use
    fig.savefig(os.path.join(OUTPUT, f"{name}.pdf"), bbox_inches="tight", pad_inches=pad)  # tight crop, as printed
    plt.close(fig)


def save_fig_exact(fig, name):
    """Save figures/output/<name>.pdf at the figure's own size (no crop), so a 3.35 in figure prints at scale 1."""
    os.makedirs(OUTPUT, exist_ok=True)  # create the output folder on first use
    with plt.rc_context({"savefig.bbox": None}):  # the style crops by default; this figure keeps its size
        fig.savefig(os.path.join(OUTPUT, f"{name}.pdf"))
    plt.close(fig)


def style(**kw):
    """Apply the paper's style; keyword overrides (legend=, lw=, size=) go to figstyle.use."""
    figstyle.use(**kw)  # the scienceplots style, line widths and fonts
    paper_fonts()  # one set of font sizes for every figure
    plt.rcParams.update({"axes.grid": True, "grid.color": PALETTE["grid"], "grid.linewidth": 0.5, "grid.linestyle": "-",
                         "axes.axisbelow": True})  # light grid on every axis (turn off on image axes)


def paper_fonts():
    """Set the paper's font sizes: tick labels 10 pt, axis labels 10.5 pt, legends 10 pt, titles 10.5 pt."""
    plt.rcParams.update({"axes.labelsize": FONT["label"], "xtick.labelsize": FONT["tick"], "ytick.labelsize": FONT["tick"],
                         "legend.fontsize": FONT["legend"], "font.size": FONT["tick"], "axes.titlesize": FONT["title"]})


def panel_label(ax, text, x=0.97, y=0.04, ha="right", **kw):
    """Put the panel label text on ax in axes coordinates (default lower right)."""
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, **kw)


def panel_letter(ax, letter, x=0.03, y=0.97, **kw):
    """A bare "(a)" inside the top-left corner, no title text."""
    kw = dict(dict(fontsize=FONT["title"], ha="left", va="top", color=PALETTE["ink"], zorder=10), **kw)
    return ax.text(x, y, f"({letter})", transform=ax.transAxes, **kw)


def grid(ax):
    """Turn on the standard light grid on ax, below the data."""
    ax.grid(True, color=COL["grid"], lw=0.5)
    ax.set_axisbelow(True)


def density_contours(ax, x, y, color, xlog=False, bins=(40, 36), xrange=None, yrange=None, levels=(0.95, 0.68),
                     smooth=0.8, fill_alpha=0.12, line_alpha=0.7, lw=0.7, zorder=0):
    """68% and 95% contours of the 2-d density of the points (x, y)."""
    from scipy.ndimage import gaussian_filter
    xx = np.log10(x) if xlog else x
    xr = (xx.min(), xx.max()) if xrange is None else xrange
    yr = (y.min(), y.max()) if yrange is None else yrange
    H, xe, ye = np.histogram2d(xx, y, bins=bins, range=(xr, yr))
    Hs = np.sort(H.ravel())[::-1]
    cum = np.cumsum(Hs) / Hs.sum()
    lv = sorted(Hs[np.searchsorted(cum, f)] for f in levels)
    Hf = gaussian_filter(H, smooth)
    xc = 0.5 * (xe[1:] + xe[:-1])
    yc = 0.5 * (ye[1:] + ye[:-1])
    if xlog:
        xc = 10 ** xc
    ax.contourf(xc, yc, Hf.T, levels=[lv[0], lv[-1], Hf.max() + 1], colors=[color], alpha=fill_alpha, zorder=zorder)
    ax.contour(xc, yc, Hf.T, levels=lv, colors=[color], linewidths=lw, alpha=line_alpha, zorder=zorder)


def running_mean(x, c, v=None, w=0.2):
    """Running mean of c over a window of width w in x, using only the points where the mask v is True; NaN where v is False."""
    x = np.asarray(x, float)
    c = np.asarray(c, float)
    v = np.ones(c.shape, bool) if v is None else np.asarray(v, bool)
    out = np.full(c.shape, np.nan)
    for i in np.flatnonzero(v):
        m = v & (np.abs(x - x[i]) <= w / 2)
        out[i] = c[m].mean()
    return out
