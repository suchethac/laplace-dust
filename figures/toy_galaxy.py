"""The synthetic galaxy of Figures 1 and 2 (illustrative, not a simulation).

Geometry: an inclined two-armed spiral disk (axis ratio 0.62, position angle 28 deg, pitch 17 deg); log-normal dust
with lanes on the inner edges of the arms, normalized to a light-weighted full-disk column of 1.6, in a layer of unit
scale height; a star at height z sees the fraction F_front(z) of the column.  Stars: 4000 particles per bin in 40 bins
of log age (6-10).  Young stars are born in clusters on the arm pattern, inside birth clouds (Gamma(1.5, 2.0) column
decaying as exp(-t / 8 Myr); 12% break out at birth), drift downstream and disperse (clustered fraction
exp(-t / 150 Myr)); the stellar scale height grows from 0.3 to 2.5 dust scale heights with age.  SFH psi(t)
proportional to exp(-t / 6 Gyr) in lookback time.

Derived: P(tau_V | t) (80 bins in 0-8), T(k, t) = mean of exp(-k tau) over the particles of each age bin (the exact
sum of eq:sum), T_lambda(t) = T(k_lambda, t), and the galaxy attenuation curve
A_lambda = -2.5 log10[sum psi L T / sum psi L].  The extinction curve is the WD01 MW model with scattered light
counted as lost (eta = 0), and the SSP spectra are the shipped MIST+C3K table smoothed to R ~ 50.
"""
from __future__ import annotations

import numpy as np

from laplace_dust.grains import extinction_curve as grain_extinction
from laplace_dust.grains import load_wd01
from laplace_dust.ssp import load_ssp

C_YOUNG, C_OLD = "#2563eb", "#dc2626"  # colors of the young and old age slices
MARKS = [("V", 0.551), ("UV bump", 0.2175), ("FUV", 0.1528)]  # name, wavelength in um (GALEX FUV: Morrissey et al. 2005)
MARK_COLOURS = {"V": "#15803d", "UV bump": "#111111", "FUV": "#7c3aed"}  # colors of the marked wavelengths
SLICES = [(6.45, C_YOUNG, "3 Myr"), (9.45, C_OLD, "3 Gyr")]  # log age, color, label of the two age slices


def gaussian_field(n: int, slope: float, rng: np.random.Generator) -> np.ndarray:
    """A Gaussian random field with power spectrum k^-slope and unit variance (the dust's small-scale structure)."""
    kx = np.fft.fftfreq(n)[:, None]  # wavenumbers along x
    ky = np.fft.fftfreq(n)[None, :]  # wavenumbers along y
    k = np.hypot(kx, ky)  # the wavenumber magnitude
    k[0, 0] = np.inf  # no power in the mean
    noise = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))  # white noise in Fourier space
    field = np.fft.ifft2(k ** (-slope / 2) * noise).real  # colored by the power spectrum
    return (field - field.mean()) / field.std()  # zero mean, unit variance


def extinction_curve(inv_lam_um: np.ndarray) -> np.ndarray:
    """The WD01 MW extinction curve (eta = 0, f_C = 1) normalized at V, on a 1/lambda grid in 1/um."""
    return grain_extinction(load_wd01("MW"), 1e4 / np.asarray(inv_lam_um))  # kappa_lambda / kappa_V


def ssp_luminosity(inv_lam_um: np.ndarray, log_ages: np.ndarray) -> np.ndarray:
    """SSP luminosity L_lambda(t) [Lsun/A per Msun], smoothed to R ~ 50, interpolated in log age to the requested ages."""
    table = load_ssp()  # the shipped table carries the smoothed spectra on the synthetic galaxy's grid
    if table.smooth_inv_lam_um is None or not np.allclose(table.smooth_inv_lam_um, inv_lam_um):  # must be the same grid
        raise ValueError("the shipped SSP table has no smoothed spectra on this 1/lambda grid")
    log_table_ages = np.log10(table.age_yr)  # the tabulated log ages
    out = np.empty((log_ages.size, inv_lam_um.size))  # (requested ages, wavelengths)
    for j in range(inv_lam_um.size):  # interpolate each wavelength column in log age
        out[:, j] = np.interp(log_ages, log_table_ages, table.L_lambda_smooth[:, j])
    return out


def build(seed: int = 7, n: int = 360, Nbin: int = 4000, csize: int = 6, t_clear: float = 8e6, f_break: float = 0.12,
          tau_sfh: float = 6e9) -> dict:
    """Build the galaxy: the dust map, the star particles with their columns, and the derived distributions."""
    rng = np.random.default_rng(seed)  # one seeded generator; the call order below fixes the realization
    # --- dust map -----------------------------------------------------------------------------------------------
    yy, xx = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]  # sky coordinates of the pixels
    q, pa, pitch = 0.62, np.deg2rad(28), np.deg2rad(17)  # axis ratio, position angle, pitch angle of the arms
    xr = xx * np.cos(pa) + yy * np.sin(pa)  # rotate to the disk frame
    yr = (-xx * np.sin(pa) + yy * np.cos(pa)) / q  # and deproject the inclination
    r = np.hypot(xr, yr) + 1e-6  # radius in the disk plane
    phi = np.arctan2(yr, xr)  # azimuth in the disk plane

    def arms(phase: float, width: float) -> np.ndarray:  # a two-armed logarithmic spiral pattern
        s = np.cos(2 * (phi - np.log(r / 0.1) / np.tan(pitch)) + phase)
        return np.exp((s - 1) / width) * (1 - np.exp(-((r / 0.12) ** 2)))

    g = gaussian_field(n, 2.6, rng)  # the small-scale dust structure
    tau_d = np.exp(-r / 0.33) * (0.35 + 2.4 * arms(0.45, 0.12)) * np.exp(0.75 * g - 0.28) * np.exp(-((r / 0.95) ** 4))
    L_disc = np.exp(-r / 0.24) * np.exp(-((r / 1.05) ** 6))  # the smooth light distribution of the disk
    tau_d *= 1.6 / (L_disc * tau_d).sum() * L_disc.sum()  # light-weighted full column = 1.6

    def F_front(z: np.ndarray, hd: float = 1.0) -> np.ndarray:  # fraction of the column in front of a star at height z
        return np.where(z > 0, 0.5 * np.exp(-z / hd), 1 - 0.5 * np.exp(z / hd))

    def pix_of(x: np.ndarray, y: np.ndarray):  # the pixel of each particle
        iy = np.clip(np.round((y + 1) / 2 * (n - 1)).astype(int), 0, n - 1)
        ix = np.clip(np.round((x + 1) / 2 * (n - 1)).astype(int), 0, n - 1)
        return iy, ix

    # --- star particles -----------------------------------------------------------------------------------------
    lt_edges = np.linspace(6.0, 10.0, 41)  # 40 bins of log age
    lt_c = 0.5 * (lt_edges[1:] + lt_edges[:-1])  # their centers
    pd_flat = (L_disc / L_disc.sum()).ravel()  # where the dispersed stars sit: the smooth disk
    drifts = np.linspace(0, 1.6, 33)  # the arm phases that clusters have drifted to, by age
    patterns = [(arms(-0.35 - d, 0.10) * np.exp(-r / 0.35) * (r < 0.85)).ravel() for d in drifts]
    patterns = [p / p.sum() for p in patterns]  # normalized to probabilities
    ages, taus, xs, ys = [], [], [], []
    for b in range(lt_c.size):  # one age bin at a time
        lt_b = rng.uniform(lt_edges[b], lt_edges[b + 1], Nbin)  # the log ages of the particles
        t_b = 10**lt_b  # their ages in years
        clustered = rng.random(Nbin) < np.exp(-t_b / 1.5e8)  # still in their cluster on the arms?
        xp = np.empty(Nbin)
        yp = np.empty(Nbin)
        k = (~clustered).sum()  # the dispersed particles are placed on the smooth disk
        iy, ix = np.unravel_index(rng.choice(n * n, size=k, p=pd_flat), (n, n))
        xp[~clustered] = ix / (n - 1) * 2 - 1 + rng.normal(0, 0.003, k)
        yp[~clustered] = iy / (n - 1) * 2 - 1 + rng.normal(0, 0.003, k)
        m = clustered.sum()  # the clustered particles come in clusters of csize members
        memb = np.arange(m) // csize  # cluster membership
        ncl = memb.max() + 1 if m else 0  # number of clusters
        t_m = t_b[clustered]  # ages of the clustered particles
        tcl = np.array([t_m[memb == c][0] for c in range(ncl)])  # the age of each cluster
        drift = 0.55 * np.log10(1 + tcl / 1e7)  # how far each cluster has drifted downstream
        di = np.clip(np.searchsorted(drifts, drift), 0, drifts.size - 1)  # the matching arm pattern
        pat_cl = []
        for u in np.unique(di):  # place the clusters on their drifted pattern
            sel = np.where(di == u)[0]
            pat_cl.extend(zip(sel, rng.choice(n * n, size=sel.size, p=patterns[u])))
        pat_cl = [p for _, p in sorted(pat_cl)]  # back in cluster order
        cy, cx = np.unravel_index(np.array(pat_cl, dtype=int), (n, n))
        cxs, cys = cx / (n - 1) * 2 - 1, cy / (n - 1) * 2 - 1  # cluster centers in sky coordinates
        tau_bc0 = np.where(rng.random(ncl) < f_break, 0.0, rng.gamma(1.5, 2.0, ncl))  # birth-cloud column at birth
        spread = 0.004 * np.sqrt(1 + t_m / 2e7)  # clusters spread with age
        if m:
            xp[clustered] = cxs[memb] + rng.normal(0, 1, m) * spread
            yp[clustered] = cys[memb] + rng.normal(0, 1, m) * spread
        hstar = 0.3 + 2.2 * (lt_b - 6) / 4  # the stellar scale height grows with age
        z = rng.laplace(0, hstar)  # heights of the dispersed stars
        z[clustered] = rng.laplace(0, 0.3, m)  # clusters stay in the thin layer
        iy, ix = pix_of(xp, yp)
        tau = tau_d[iy, ix] * F_front(z)  # the diffuse column in front of each star
        if m:
            tau[clustered] += tau_bc0[memb] * np.exp(-t_m / t_clear)  # plus the dispersing birth cloud
        ages.append(lt_b)
        taus.append(tau)
        xs.append(xp)
        ys.append(yp)
    lt_p = np.concatenate(ages)  # all particles: log age
    tau_p = np.concatenate(taus)  # column
    x_p = np.concatenate(xs)  # position
    y_p = np.concatenate(ys)
    bin_p = np.repeat(np.arange(lt_c.size), Nbin)  # the age bin of each particle
    t_c = 10**lt_c  # the ages of the bins
    mass_per_dex = t_c * np.exp(-t_c / tau_sfh)  # the SFH: mass formed per dex of age
    mass_p = (mass_per_dex / Nbin)[bin_p]  # mass carried by each particle
    # --- P(tau|t), T(k,t), T_lambda(t), galaxy attenuation ------------------------------------------------------
    tau_edges = np.linspace(0, 8, 81)  # the column histogram bins
    P2 = np.array([np.histogram(tau_p[bin_p == b], bins=tau_edges, density=True)[0] for b in range(lt_c.size)])
    kgrid = np.linspace(0, 4.0, 161)  # opacities at which the transform is evaluated
    Tk = np.array([[np.exp(-k * tau_p[bin_p == b]).mean() for k in kgrid] for b in range(lt_c.size)])  # exact sum
    xg = np.linspace(0.3, 8.0, 300)  # the 1/lambda grid of the attenuation curves [1/um]
    kh = extinction_curve(xg)  # the extinction curve on it
    Tl = np.array([np.interp(kh, kgrid, Tk[b]) for b in range(lt_c.size)])  # T_lambda(t) = T(k_lambda, t)
    Lssp = ssp_luminosity(xg, lt_c)  # (age, lambda) SSP luminosities
    Wl = mass_per_dex[:, None] * Lssp  # the light of each age at each wavelength
    Agal = -2.5 * np.log10((Wl * Tl).sum(0) / Wl.sum(0))  # the galaxy attenuation curve (eq:Agal)
    return dict(n=n, tau_d=tau_d, lt_p=lt_p, x_p=x_p, y_p=y_p, mass_p=mass_p, lt_c=lt_c, lt_edges=lt_edges,
                tau_edges=tau_edges, P2=P2, kgrid=kgrid, Tk=Tk, xg=xg, kh=kh, Tl=Tl, Agal=Agal, Wl=Wl)
