"""The model against the paper's own analysis code, on a grid of parameters (values stored by tests/make_reference.py)."""
import json
from pathlib import Path

import numpy as np

from laplace_dust import DustParams, effective_opacity, galaxy_attenuation, load_ssp, load_wd01, transmission_by_age

REF = json.loads((Path(__file__).parent / "reference_model_e.json").read_text())  # inputs and outputs of the analysis code


def test_model_matches_the_analysis_code():
    """Same transmission and galaxy curve to 1e-12 at the analysis opacity; our grain opacity to 3e-4 of the analysis one.

    The analysis interpolates k linearly in f_C between grain mixtures tabulated every 0.05, while effective_opacity mixes
    the grains at f_C itself; the two agree at the nodes and differ by at most about 1.2e-4 (relative) between them.
    """
    ssp, MW = load_ssp(), load_wd01("MW")
    ages = np.array(REF["age_yr"])  # the 107 SSP ages of the analysis
    assert np.allclose(ssp.age_yr, ages, rtol=1e-12) and np.allclose(ssp.wavelength_A, REF["wavelength_A"], rtol=1e-12)
    for s in REF["sets"]:
        p, k = DustParams(**s["params"]), np.array(s["k"])  # one parameter set and the analysis opacity for it
        lnT = np.log(transmission_by_age(k, ages, p))[REF["age_index"]]  # ln T at the six stored ages
        assert np.allclose(lnT, s["lnT"], rtol=1e-12, atol=1e-12)
        for name, w in REF["sfh_weights"].items():  # constant 1 Gyr and delayed tau = 3 Gyr at 10 Gyr
            assert np.allclose(galaxy_attenuation(k, ages, ssp.L_lambda, np.array(w), p), s["A"][name], rtol=1e-12, atol=1e-12)
        ours = effective_opacity(MW, ssp.wavelength_A, eta=p.eta, f_C=p.f_C)  # this package's WD01 tables
        assert np.max(np.abs(ours / k - 1)) < 3e-4
