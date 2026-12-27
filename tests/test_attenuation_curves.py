"""The shipped table of published attenuation curves."""
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).parents[1] / "figures" / "data"


def test_published_curves_match_figure_g2():
    table = json.loads((DATA / "attenuation_curves.json").read_text())
    wave = np.array(table["wavelength_A"])
    curves = {c["name"]: np.array(c["A_over_AV"], dtype=float) for c in table["curves"]}
    assert len(curves) == 36
    for c in table["curves"]:
        lo, hi = c["range_A"]
        A = curves[c["name"]]
        assert c["reference"] and c["form"]
        assert np.array_equal(np.isfinite(A), (wave >= lo - 1e-3) & (wave <= hi + 1e-3))
        assert abs(np.interp(5500.0, wave, A) - 1) < 2e-3
    for drawn in json.loads((DATA / "G2_lit.json").read_text())["curves"]:
        name = drawn["name"].replace("δ", "delta").replace("λ", "lambda").replace("−", "-")
        at_drawn = np.interp(1e4 / np.array(drawn["x"]), wave, curves[name])
        assert np.allclose(at_drawn, drawn["target"], atol=2e-4), name
