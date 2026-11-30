"""Write tests/reference_model_e.json from the paper's own analysis code (run once; the test reads the stored file).

The analysis code is not part of this package.  Point LAPDUST_ANALYSIS at the paper's analysis folder and TENGRI_DATA at the
folder with the SSP grid, then run from the analysis folder (its grain model reads a cache there):

    cd $LAPDUST_ANALYSIS && python3 /path/to/laplace-dust/tests/make_reference.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.environ["LAPDUST_ANALYSIS"])  # the paper's analysis code
os.environ["LAPDUST_FIX_ALPHA"] = "0"  # the paper's model: gamma columns (alpha = 0)
os.environ["LAPDUST_RPAR"] = "sold_u"  # the old-star width given as s_old
import kc_h2s as K  # noqa: E402  the model as fitted in the paper
import test40_h0_photometry as T  # noqa: E402  grain curves, ages and SSP light

BASE = dict(m0=0.53, beta=0.19, A_bc=4.3, theta_rel=3.4, s_old=0.54, f_C=0.18, eta=0.90)  # the package's FIDUCIAL
SETS = [BASE, dict(BASE, f_C=0.49), dict(BASE, beta=0.0), dict(BASE, beta=0.3), dict(BASE, A_bc=10 ** -0.2),
        dict(BASE, A_bc=10.0, m0=0.2), dict(BASE, theta_rel=10 ** -0.6), dict(BASE, theta_rel=10 ** 0.9, m0=2.0),
        dict(BASE, s_old=0.05), dict(BASE, s_old=1.7, eta=0.2), dict(BASE, eta=1.8, f_C=1.0)]  # one per prior edge
AGE_INDEX = [0, 20, 40, 60, 80, 106]  # six of the 107 SSP ages kept in the file


def weights(psi):
    """Mass formed per age bin for a rate psi on the SSP ages (the analysis bin widths)."""
    return psi * T.DT


SFHS = {"constant_1Gyr": weights((T.AGE < 1e9).astype(float)),  # constant over the last 1 Gyr
        "delayed_tau3Gyr_10Gyr": weights(np.where(1e10 - T.AGE > 0, (1e10 - T.AGE) * np.exp(-(1e10 - T.AGE) / 3e9), 0.0))}


def one(q):
    """ln T at the kept ages, the opacity, and A_lambda of the two SFHs for one parameter set, from the analysis code."""
    p = dict(log_m0=np.log10(q["m0"]), log_rel=np.log10(q["theta_rel"]), log_A_bc=np.log10(q["A_bc"]), beta=q["beta"],
             s_old=q["s_old"], f_C=q["f_C"], eta=q["eta"], alpha=0.0)
    p.update(log_theta0=p["log_m0"] + p["log_rel"], R=q["s_old"] ** 2 / q["theta_rel"])  # as the fit builds them
    Tr = K.transmissions(p)[0]  # (n_age, n_wavelength)
    A = {n: (-2.5 * np.log10((w[:, None] * T.L_ * Tr).sum(0) / (w[:, None] * T.L_).sum(0))).tolist() for n, w in SFHS.items()}
    return dict(params=q, k=T.kgrain(q["f_C"], q["eta"]).tolist(), lnT=np.log(Tr[AGE_INDEX]).tolist(), A=A)


out = dict(note="Reference values from the paper's analysis code (kc_h2s.transmissions, test40 grain curves); tests/make_reference.py",
           wavelength_A=T.X.tolist(), age_yr=T.AGE.tolist(), age_index=AGE_INDEX,
           sfh_weights={n: w.tolist() for n, w in SFHS.items()}, sets=[one(q) for q in SETS])
here = os.path.dirname(os.path.abspath(__file__))
json.dump(out, open(os.path.join(here, "reference_model_e.json"), "w"), indent=0)
print("wrote reference_model_e.json with", len(SETS), "parameter sets")
