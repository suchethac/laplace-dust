"""Write tests/reference.json from the paper's own analysis code (the test reads the stored file).

The analysis code is not part of this package.  Set LAPDUST_ANALYSIS to the paper's analysis folder and TENGRI_DATA to the
folder with the SSP grid, then run from the analysis folder (its grain model reads a cache there):

    cd $LAPDUST_ANALYSIS && LAPDUST_ANALYSIS=$LAPDUST_ANALYSIS TENGRI_DATA=$TENGRI_DATA python3 /path/to/tests/make_reference.py
"""
import dataclasses
import json
import os
import sys

import numpy as np

ANALYSIS = os.environ["LAPDUST_ANALYSIS"]  # the paper's analysis code
sys.path.insert(0, ANALYSIS)
# The final model of the paper: decoupled birth clouds, s_old fixed and given to the code as sold_u, free beta and eta.
os.environ.update(LAPDUST_FIX_ALPHA="0", LAPDUST_RPAR="sold_u", LAPDUST_BC="decoupled", LAPDUST_FREE_BETA="1",
                  LAPDUST_FREE_ETA="1", LAPDUST_ETA_PHYS="1", LAPDUST_SOLD_FIX="0.05", LAPDUST_SIGTH_FIX="0",
                  LAPDUST_FC0_FLOOR="0", LAPDUST_B_DIRECT="1", LAPDUST_ETA="0.6097670274599172")
import kc_h2s as K  # noqa: E402  the model as fitted in the paper
import rpar  # noqa: E402  the old-star width coordinate and its clamp
import test40_h0_photometry as T  # noqa: E402  grain curves, ages and SSP light

from laplace_dust import JOINT_FIT, PRIOR_SUPPORT, DustParams  # noqa: E402

assert T.DECOUPLED and not T.TIED and T.BC_FC is None and T.NODES is None and T.THTAB_SPEC is None, "not the final-model mode"
assert T.T_BC == 1e7 and K.POP is None and rpar.MODE == "sold_u", "analysis switches differ from the final model"


EDGES = {**PRIOR_SUPPORT, "f_C": ("linear", 0.0, 1.0)}  # f_C is fixed in the calibration


def edge_values(name):
    """The two prior edges of one free parameter, in the package's units (log-uniform priors are given in log10)."""
    kind, *_, lo, hi = EDGES[name]
    return [10.0 ** lo, 10.0 ** hi] if kind == "log" else [lo, hi]


def prior_edge_sets():
    """JOINT_FIT with each free parameter at each prior edge; theta_bc is absolute, so the relative width follows m_bc."""
    sets = []
    for name in EDGES:
        for v in edge_values(name):
            if name == "theta_bc":
                sets.append(JOINT_FIT.replace(theta_bc_rel=v / JOINT_FIT.m_bc))
            else:
                sets.append(JOINT_FIT.replace(**{name: v}))
    return sets


SETS = [JOINT_FIT, JOINT_FIT.replace(s_old=0.5)] + prior_edge_sets()  # s_old = 0.5 keeps R off the floor
AGE_INDEX = [0, 20, 40, 60, 80, 106]  # six of the 107 SSP ages kept in the file


def weights(psi):
    """Mass formed per age bin for a rate psi on the SSP ages (the analysis bin widths)."""
    return psi * T.DT


SFHS = {"constant_1Gyr": weights((T.AGE < 1e9).astype(float)),  # constant over the last 1 Gyr
        "delayed_tau3Gyr_10Gyr": weights(np.where(1e10 - T.AGE > 0, (1e10 - T.AGE) * np.exp(-(1e10 - T.AGE) / 3e9), 0.0))}


def analysis_inputs(q):
    """The analysis code's parameter dict for one package parameter set (its own R, with its floor)."""
    log_rel = np.log10(q.theta_rel)
    log_R = rpar.log_r(q.s_old, log_rel)  # the fit's derivation of R from s_old: floored at 0.01, None above 4.7
    assert log_R is not None, "R above the fit's range"
    lm0 = np.log10(q.m0)
    return dict(log_m0=lm0, log_rel=log_rel, log_theta0=lm0 + log_rel, log_mbc=np.log10(q.m_bc),
                log_thbc=np.log10(q.theta_bc), beta=q.beta_age, R=10.0 ** log_R, alpha=0.0, f_C=q.f_C, eta=q.eta)


def one(q):
    """ln T at the kept ages, the opacity, and A_lambda of the two SFHs for one parameter set, from the analysis code."""
    Tr = K.transmissions(analysis_inputs(q))[0]  # (n_age, n_wavelength): diffuse and birth-cloud layers multiplied
    A = {n: (-2.5 * np.log10((w[:, None] * T.L_ * Tr).sum(0) / (w[:, None] * T.L_).sum(0))).tolist() for n, w in SFHS.items()}
    return dict(params=dataclasses.asdict(q), k=T.kgrain(q.f_C, q.eta).tolist(), lnT=np.log(Tr[AGE_INDEX]).tolist(), A=A)


def build():
    """The reference document for SETS."""
    return dict(note="Reference values from the paper's analysis code (kc_h2s.transmissions, test40 grain curves); tests/make_reference.py",
                wavelength_A=T.X.tolist(), age_yr=T.AGE.tolist(), age_index=AGE_INDEX,
                sfh_weights={n: w.tolist() for n, w in SFHS.items()}, sets=[one(q) for q in SETS])


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    json.dump(build(), open(os.path.join(here, "reference.json"), "w"), indent=0)
    print("wrote reference.json with", len(SETS), "parameter sets")
