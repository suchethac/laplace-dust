"""Recompute the data of Figure 2 (fig:laplace): from the extinction curve and the geometry to the galaxy attenuation curve.

Writes figures/output/data/02_laplace.json: P(tau_V | t) of the synthetic galaxy, its Laplace transform T(k, t),
A_lambda(t), the attenuation curves of two single ages and of the whole galaxy, and the numbers quoted in the text.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import toy_galaxy as TG  # noqa: E402
from common import save_data  # noqa: E402

LAMBDA_V_UM, LAMBDA_FUV_UM = 0.551, 0.1528  # the V band and the GALEX FUV band


def main() -> str:
    """Build the synthetic galaxy and write everything the figure draws."""
    G = TG.build()  # the seeded synthetic galaxy
    lt_c, xg, kh, Tk, Tl, Agal = G["lt_c"], G["xg"], G["kh"], G["Tk"], G["Tl"], G["Agal"]

    def A_V_of_row(b: int) -> float:  # A_V of one age bin: its transform at k = 1
        return -2.5 * np.log10(np.interp(1.0, G["kgrid"], Tk[b]))

    marks = [dict(name=nm, inv_lam=1 / lam, k=float(np.interp(1 / lam, xg, kh)), colour=TG.MARK_COLOURS[nm]) for nm, lam in TG.MARKS]
    slices = []
    for lt, colour, label in TG.SLICES:  # the two single ages drawn in panel (e)
        b = int(np.argmin(abs(lt_c - lt)))  # the nearest age bin
        slices.append(dict(log_age=lt_c[b], row=b, colour=colour, label=label, curve=-2.5 * np.log10(Tl[b]) / A_V_of_row(b)))
    AV_gal = float(np.interp(1 / LAMBDA_V_UM, xg, Agal))  # A_V of the galaxy
    x_fuv = 1 / LAMBDA_FUV_UM  # 1/lambda of the FUV band
    numbers = dict(  # the numbers quoted in the text
        A_V_galaxy=AV_gal,
        A_FUV_galaxy=float(np.interp(x_fuv, xg, Agal)),
        ratio_galaxy=float(np.interp(x_fuv, xg, Agal)) / AV_gal,  # A_FUV / A_V of the galaxy
        ratio_extinction=float(np.interp(x_fuv, xg, kh)),  # the same ratio on the extinction curve
        ratio_slices={s["label"]: float(np.interp(x_fuv, xg, s["curve"])) for s in slices},  # and for the two ages
        max_excess_single_age=float(max((-2.5 * np.log10(Tl[b]) / A_V_of_row(b) - kh)[xg > 3].max() for b in range(lt_c.size))),
    )
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in numbers.items()})
    return save_data("02_laplace", dict(
        lt_edges=G["lt_edges"], lt_c=lt_c, tau_edges=G["tau_edges"],
        P_rows_scaled=np.sqrt(G["P2"] / G["P2"].max(axis=1, keepdims=True)),  # (b) each row scaled to its peak
        kgrid=G["kgrid"], A_k=-2.5 * np.log10(Tk),  # (c) the transform as attenuation
        inv_lam=xg, extinction=kh, A_lam=-2.5 * np.log10(Tl),  # (a) and (d)
        galaxy_curve=Agal / AV_gal, slices=slices, marks=marks, numbers=numbers,  # (e)
    ))


if __name__ == "__main__":
    main()
