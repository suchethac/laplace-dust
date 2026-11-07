"""The paper's figure style: the scienceplots "science" style without LaTeX rendering, plus the paper's font sizes."""
from __future__ import annotations

import matplotlib.pyplot as plt
import scienceplots  # noqa: F401  (registers the "science" style on import)


def use(legend: float = 7.0, lw: float = 1.4, size: float = 10.5, legend_boost: float = 1.8) -> None:
    """Apply the style.  ``size`` is the base font; per-figure legend sizes are boosted so they stay legible in print."""
    legend = legend + legend_boost  # the legend size requested by each figure, enlarged
    plt.style.use(["science", "no-latex"])  # full box, inward ticks on all sides, serif fonts, no LaTeX
    plt.rcParams.update({
        "font.size": size, "legend.fontsize": legend, "lines.linewidth": lw, "axes.linewidth": 0.6,
        "axes.labelsize": size, "axes.titlesize": size, "xtick.labelsize": size - 1, "ytick.labelsize": size - 1,
        "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "svg.fonttype": "none",
        "figure.dpi": 100, "mathtext.fontset": "stix", "font.family": "STIXGeneral",
    })
