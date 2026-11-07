"""The wavelength grid on which the paper evaluates attenuation curves.

140 points spaced logarithmically from 1250 to 10000 A carry the attenuation curve itself; six landmark wavelengths are appended
so that A_V, the B band, the Balmer lines and the 1500 and 2175 A reference points are evaluated exactly rather
than interpolated.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

N_CURVE = 140  # number of points in the attenuation-curve part of the grid
CURVE_RANGE_A = (1250.0, 10000.0)  # far-UV to 1 micron
LANDMARKS: tuple[tuple[str, float], ...] = (  # name -> wavelength in Angstrom, appended after the attenuation curve
    ("V", 5500.0),  # the normalization of every opacity and of A_V
    ("B", 4400.0),  # for the stellar color excess E(B-V)
    ("Hbeta", 4861.0),  # for the nebular color excess from the Balmer decrement
    ("Halpha", 6563.0),
    ("1500", 1500.0),  # the UV reference of the slope S = A_1500 / A_V
    ("2175", 2175.0),  # the center of the bump
)


@dataclass(frozen=True)
class WavelengthGrid:
    """Wavelengths in Angstrom with the positions of the named landmarks."""

    wavelength_A: np.ndarray  # all wavelengths: the attenuation curve first, then the landmarks
    index: Mapping[str, int]  # landmark name -> position in wavelength_A
    n_curve: int  # how many leading points form the attenuation curve

    @property
    def curve(self) -> np.ndarray:
        """The attenuation-curve part of the grid (the first n_curve wavelengths)."""
        return self.wavelength_A[: self.n_curve]  # a view, never modified


def paper_grid() -> WavelengthGrid:
    """The grid used throughout the paper: geomspace(1250, 10000, 140) A plus the six landmarks."""
    curve = np.geomspace(CURVE_RANGE_A[0], CURVE_RANGE_A[1], N_CURVE)  # equal steps in log(lambda)
    extra = np.array([wavelength for _, wavelength in LANDMARKS])  # the landmarks in their fixed order
    index = {name: N_CURVE + position for position, (name, _) in enumerate(LANDMARKS)}  # where each one sits
    return WavelengthGrid(wavelength_A=np.concatenate([curve, extra]), index=index, n_curve=N_CURVE)
