"""Recompute the data of Figure 02 (02_laplace, fig:laplace): from the extinction curve and the geometry to the galaxy attenuation curve.

Writes figures/output/data/02_laplace.json: P(tau_V | t) of the synthetic galaxy, its Laplace transform T(k, t),
A_lambda(t), the attenuation curves of two single ages and of the whole galaxy, and the numbers quoted in the text.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))  # the figures/ folder
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # so that the sibling modules are found from any working directory
import toy_galaxy  # noqa: E402
from common import save_data  # noqa: E402

LAMBDA_V_UM = 0.551  # the V band
LAMBDA_FUV_UM = 0.1528  # the GALEX FUV band
BLUE_EDGE_INV_LAM = 3.0  # the "excess" is measured blueward of 1/lambda = 3 per micron (the UV)


def main():
    """Build the synthetic galaxy and write everything the figure draws."""
    galaxy = toy_galaxy.build()  # the seeded synthetic galaxy
    log_age_centers = galaxy["lt_c"]  # log10 age at the center of each age bin
    inv_lam = galaxy["xg"]  # 1/lambda grid of the attenuation curves [1/um]
    extinction = galaxy["kh"]  # the extinction curve kappa_lambda / kappa_V on that grid
    transform = galaxy["Tk"]  # T(k, t): transmission against opacity k, per age bin
    transmission = galaxy["Tl"]  # T_lambda(t): transmission against wavelength, per age bin
    galaxy_attenuation = galaxy["Agal"]  # A_lambda of the whole galaxy [mag]

    def attenuation_curve_of_age(b):
        """A_lambda / A_V of one age bin, where A_V is its attenuation at k = 1."""
        a_v = -2.5 * np.log10(np.interp(1.0, galaxy["kgrid"], transform[b]))  # A_V of this age
        return -2.5 * np.log10(transmission[b]) / a_v

    # the V band, the UV bump and the FUV band, followed through the panels
    marks = []
    for name, wavelength_um in toy_galaxy.MARKS:
        marks.append(dict(name=name, inv_lam=1 / wavelength_um, k=float(np.interp(1 / wavelength_um, inv_lam, extinction)),
                          colour=toy_galaxy.MARK_COLOURS[name]))
    # the two single ages drawn in panel (e)
    slices = []
    for log_age, colour, label in toy_galaxy.SLICES:
        b = int(np.argmin(abs(log_age_centers - log_age)))  # the nearest age bin
        slices.append(dict(log_age=log_age_centers[b], row=b, colour=colour, label=label, curve=attenuation_curve_of_age(b)))
    # the numbers quoted in the text
    a_v = float(np.interp(1 / LAMBDA_V_UM, inv_lam, galaxy_attenuation))  # A_V of the galaxy
    inv_lam_fuv = 1 / LAMBDA_FUV_UM
    a_fuv = float(np.interp(inv_lam_fuv, inv_lam, galaxy_attenuation))  # A_FUV of the galaxy
    excess_in_uv = []  # how far each single age rises above the extinction curve in the UV
    for b in range(log_age_centers.size):
        excess = attenuation_curve_of_age(b) - extinction
        excess_in_uv.append(excess[inv_lam > BLUE_EDGE_INV_LAM].max())
    max_excess = float(max(excess_in_uv))
    numbers = dict(
        A_V_galaxy=a_v,
        A_FUV_galaxy=a_fuv,
        ratio_galaxy=a_fuv / a_v,  # A_FUV / A_V of the galaxy
        ratio_extinction=float(np.interp(inv_lam_fuv, inv_lam, extinction)),  # the same ratio on the extinction curve
        ratio_slices={s["label"]: float(np.interp(inv_lam_fuv, inv_lam, s["curve"])) for s in slices},  # and for the two ages
        max_excess_single_age=max_excess,
    )
    print({key: (round(v, 3) if isinstance(v, float) else v) for key, v in numbers.items()})
    return save_data("02_laplace", dict(
        lt_edges=galaxy["lt_edges"], lt_c=log_age_centers, tau_edges=galaxy["tau_edges"],
        P_rows_scaled=np.sqrt(galaxy["P2"] / galaxy["P2"].max(axis=1, keepdims=True)),  # (b) each row scaled to its peak
        kgrid=galaxy["kgrid"], A_k=-2.5 * np.log10(transform),  # (c) the transform as attenuation
        inv_lam=inv_lam, extinction=extinction, A_lam=-2.5 * np.log10(transmission),  # (a) and (d)
        galaxy_curve=galaxy_attenuation / a_v, slices=slices, marks=marks, numbers=numbers,  # (e)
    ))


if __name__ == "__main__":
    main()
