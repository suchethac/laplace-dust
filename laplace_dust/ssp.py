"""Simple stellar population spectra and star formation histories.

The galaxy SED is a sum over stellar ages, L_obs(lambda) = sum_t w_t L_lambda(t) T_lambda(t), with w_t = psi(t) dt
the mass formed in each age bin (equation 9).  This module loads the SSP luminosities L_lambda(t) and builds the weights
w_t.  A reduced solar-metallicity table (107 ages on the paper's 146-point wavelength grid) ships with the package;
the full FSPS MIST+C3K grid can be read with ``load_ssp_grid`` when h5py is installed.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files

import numpy as np

from ._array import namespace
from .grid import paper_grid

LSUN_ERG_S = 3.828e33  # the solar luminosity in erg/s
C_A_PER_S = 2.998e18  # the speed of light in Angstrom/s, to convert L_nu to L_lambda
H_PLANCK = 6.626e-27  # Planck's constant in erg s
C_CM_PER_S = 3.0e10  # the speed of light in cm/s
LYMAN_LIMIT_A = 912.0  # photons below this wavelength ionize hydrogen
HALPHA_PER_Q = 1.37e-12  # erg per ionizing photon in H-alpha for case B recombination
SOLAR_METALLICITY = 0.0142  # the metallicity of the shipped table
SHIPPED_TABLE = "mist_c3k_solar_reduced.npz"  # inside laplace_dust/data/ssp/
_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy renamed trapz in version 2


@dataclass(frozen=True)
class SSPTable:
    """Luminosities of simple stellar populations per unit stellar mass formed."""

    wavelength_A: np.ndarray  # the wavelengths of the spectra
    age_yr: np.ndarray  # the ages, increasing
    L_lambda: np.ndarray  # (n_age, n_wavelength) in Lsun per Angstrom per Msun formed
    Q_ion: np.ndarray  # (n_age,) hydrogen-ionizing photons per second per Msun formed
    metallicity: float  # the mass fraction of metals Z
    L_lambda_smooth: np.ndarray | None = None  # (n_age, n_smooth) spectra smoothed to R ~ 50, for the synthetic galaxy
    smooth_inv_lam_um: np.ndarray | None = None  # the 1/lambda grid [1/um] of the smoothed spectra


def load_ssp() -> SSPTable:
    """The shipped reduced table: solar metallicity, 107 ages, the paper's 146-point wavelength grid."""
    path = files("laplace_dust") / "data" / "ssp" / SHIPPED_TABLE  # inside the installed package
    with path.open("rb") as f:  # a compressed numpy archive
        z = np.load(f)
        return SSPTable(
            wavelength_A=z["wavelength_A"],
            age_yr=z["age_yr"],
            L_lambda=z["L_lambda"],
            Q_ion=z["Q_ion"],
            metallicity=float(z["metallicity"]),
            L_lambda_smooth=z["L_lambda_smooth"] if "L_lambda_smooth" in z else None,
            smooth_inv_lam_um=z["smooth_inv_lam_um"] if "smooth_inv_lam_um" in z else None,
        )


def smooth_spectra(wave_A: np.ndarray, L_lam: np.ndarray, inv_lam_um: np.ndarray, resolution: float = 50.0) -> np.ndarray:
    """Smooth spectra to a resolving power R and sample them on a 1/lambda grid (needs scipy).

    The synthetic galaxy of the paper weights its ages with spectra smoothed this way, so that stellar absorption
    features do not enter the age weights of its attenuation curve.
    """
    from scipy.ndimage import gaussian_filter1d  # optional dependency, imported only here

    lam_A = 1e4 / np.asarray(inv_lam_um, dtype=float)  # the requested wavelengths in Angstrom
    log_lam = np.linspace(np.log(lam_A.min() * 0.9), np.log(lam_A.max() * 1.1), 4000)  # a fine uniform log grid
    step = log_lam[1] - log_lam[0]  # its spacing in ln(lambda)
    fine = np.array([np.interp(np.exp(log_lam), wave_A, spectrum) for spectrum in L_lam])  # spectra on the fine grid
    sigma = (1.0 / resolution / 2.355) / step  # a Gaussian of FWHM 1/R in ln(lambda), in grid steps
    smoothed = gaussian_filter1d(fine, sigma, axis=1, mode="nearest")  # the smoothing
    return np.array([np.interp(np.log(lam_A), log_lam, row) for row in smoothed])  # back to the requested grid


def load_ssp_grid(
    path: str,
    metallicity: float = SOLAR_METALLICITY,
    wavelength_A: np.ndarray | None = None,
    smooth_inv_lam_um: np.ndarray | None = None,
) -> SSPTable:
    """Read one metallicity of the full FSPS MIST+C3K grid (fsps_mist_c3k_a_chabrier.h5) onto a wavelength grid.

    The grid is the one the paper hosts at https://halos.as.arizona.edu/suchethacooray/ssp-spectra/ .
    With ``smooth_inv_lam_um`` the spectra are also smoothed to R ~ 50 on that 1/lambda grid (see ``smooth_spectra``).
    """
    import h5py  # optional dependency, imported only here

    grid = paper_grid().wavelength_A if wavelength_A is None else np.asarray(wavelength_A, dtype=float)
    with h5py.File(path, "r") as f:  # the file holds L_nu on a native wavelength grid for 12 metallicities
        wave = f["ssp_wave"][:]  # native wavelengths in Angstrom
        log_met = f["ssp_lgmet"][:]  # log10 of the metallicity of each slice
        log_age_gyr = f["ssp_lg_age_gyr"][:]  # log10 of the ages in Gyr
        i_met = int(np.argmin(np.abs(log_met - np.log10(metallicity))))  # the nearest metallicity slice
        L_nu = f["ssp_flux"][i_met]  # (n_age, n_wave) in Lsun/Hz per Msun formed
    L_lam = L_nu * C_A_PER_S / wave**2  # L_lambda = L_nu c / lambda^2, now in Lsun/A per Msun
    on_grid = np.array([np.interp(grid, wave, spectrum) for spectrum in L_lam])  # linear interpolation per age
    ionizing = wave < LYMAN_LIMIT_A  # the part of the spectrum that ionizes hydrogen
    photons_per_A = L_lam[:, ionizing] * LSUN_ERG_S * wave[ionizing] * 1e-8 / (H_PLANCK * C_CM_PER_S)  # L / (h c / lambda)
    Q_ion = _trapezoid(photons_per_A, wave[ionizing], axis=1)  # photons per second per Msun formed
    smooth = None if smooth_inv_lam_um is None else smooth_spectra(wave, L_lam, smooth_inv_lam_um)  # optional
    return SSPTable(
        wavelength_A=grid,
        age_yr=10 ** (log_age_gyr + 9),  # Gyr -> yr
        L_lambda=on_grid,
        Q_ion=Q_ion,
        metallicity=float(10 ** log_met[i_met]),
        L_lambda_smooth=smooth,
        smooth_inv_lam_um=None if smooth_inv_lam_um is None else np.asarray(smooth_inv_lam_um, dtype=float),
    )


def age_bin_widths(age_yr: np.ndarray) -> np.ndarray:
    """The width dt of the bin around each tabulated age: edges at the geometric midpoints, from 0 to 1.1 x the last age."""
    age = np.asarray(age_yr, dtype=float)
    edges = np.concatenate([[0.0], np.sqrt(age[1:] * age[:-1]), [1.1 * age[-1]]])  # one more edge than ages
    return np.diff(edges)  # the width of each bin


def sfh_constant(age_yr: np.ndarray, duration_yr: float) -> np.ndarray:
    """A constant star formation rate of 1 Msun/yr over the last ``duration_yr`` years."""
    xp = namespace(age_yr, duration_yr)
    return (xp.asarray(age_yr) < duration_yr).astype(float)  # 1 inside the episode, 0 before it


def sfh_delayed(age_yr: np.ndarray, age_gal_yr: float, tau_yr: float) -> np.ndarray:
    """A delayed exponential, psi proportional to t exp(-t/tau) with t the time since the galaxy formed."""
    xp = namespace(age_yr, age_gal_yr, tau_yr)
    since_formation = age_gal_yr - xp.asarray(age_yr, dtype=float)  # time from formation to when the stars formed
    return xp.where(since_formation > 0, since_formation * xp.exp(-since_formation / tau_yr), 0.0)  # zero before formation


def sfh_weights(age_yr: np.ndarray, psi: np.ndarray) -> np.ndarray:
    """The mass formed in each age bin, w_t = psi(t) dt: the weights of the sum over SSPs."""
    return namespace(psi).asarray(psi, dtype=float) * age_bin_widths(age_yr)  # rate times bin width


def halpha_luminosity(ssp: SSPTable) -> np.ndarray:
    """The intrinsic H-alpha luminosity per Msun formed (Lsun), from the ionizing photons, case B."""
    return HALPHA_PER_Q * ssp.Q_ion / LSUN_ERG_S  # erg/s per photon times photons per second, in Lsun
