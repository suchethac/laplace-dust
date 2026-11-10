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
import numpy as np

from laplace_dust.grains import extinction_curve as grain_extinction
from laplace_dust.grains import load_wd01
from laplace_dust.ssp import load_ssp

C_YOUNG = "#2563eb"  # color of the young age slice
C_OLD = "#dc2626"  # color of the old age slice
MARKS = [("V", 0.551), ("UV bump", 0.2175), ("FUV", 0.1528)]  # name, wavelength in um (GALEX FUV: Morrissey et al. 2005)
MARK_COLOURS = {"V": "#15803d", "UV bump": "#111111", "FUV": "#7c3aed"}  # colors of the marked wavelengths
SLICES = [(6.45, C_YOUNG, "3 Myr"), (9.45, C_OLD, "3 Gyr")]  # log age, color, label of the two age slices

SEED = 7  # fixes the realization; the order of the random draws below matters
N_PIX = 360  # the dust map has N_PIX x N_PIX pixels covering [-1, 1] on each side
N_PER_BIN = 4000  # star particles in each age bin
CLUSTER_SIZE = 6  # stars born together in one cluster
T_CLEAR_YR = 8e6  # birth clouds decay as exp(-t / T_CLEAR_YR)
F_BREAK = 0.12  # fraction of clusters that have already broken out of their cloud at birth
TAU_SFH_YR = 6e9  # the SFH falls as exp(-t / TAU_SFH_YR) in lookback time
AXIS_RATIO = 0.62  # minor over major axis of the inclined disk
POSITION_ANGLE = np.deg2rad(28)  # rotation of the disk on the sky
PITCH_ANGLE = np.deg2rad(17)  # pitch angle of the spiral arms
FULL_COLUMN = 1.6  # light-weighted V-band column through the whole disk
N_AGE_BINS = 40  # bins of log age from 6 to 10
LOG_AGE_RANGE = (6.0, 10.0)
CLUSTERED_TIMESCALE_YR = 1.5e8  # the clustered fraction falls as exp(-t / CLUSTERED_TIMESCALE_YR)


def gaussian_field(n, slope, rng):
    """A Gaussian random field with power spectrum k^-slope and unit variance (the dust's small-scale structure)."""
    kx = np.fft.fftfreq(n)[:, None]  # wavenumbers along x
    ky = np.fft.fftfreq(n)[None, :]  # wavenumbers along y
    k = np.hypot(kx, ky)  # the wavenumber magnitude
    k[0, 0] = np.inf  # no power in the mean
    noise = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))  # white noise in Fourier space
    field = np.fft.ifft2(k ** (-slope / 2) * noise).real  # colored by the power spectrum
    return (field - field.mean()) / field.std()  # zero mean, unit variance


def extinction_curve(inv_lam_um):
    """The WD01 MW extinction curve (eta = 0, f_C = 1) normalized at V, on a 1/lambda grid in 1/um."""
    return grain_extinction(load_wd01("MW"), 1e4 / np.asarray(inv_lam_um))  # kappa_lambda / kappa_V


def ssp_luminosity(inv_lam_um, log_ages):
    """SSP luminosity L_lambda(t) [Lsun/A per Msun], smoothed to R ~ 50, interpolated in log age to the requested ages."""
    table = load_ssp()  # the shipped table carries the smoothed spectra on the synthetic galaxy's grid
    log_table_ages = np.log10(table.age_yr)  # the tabulated log ages
    luminosity = np.empty((log_ages.size, inv_lam_um.size))  # (requested ages, wavelengths)
    for j in range(inv_lam_um.size):  # interpolate each wavelength column in log age
        luminosity[:, j] = np.interp(log_ages, log_table_ages, table.L_lambda_smooth[:, j])
    return luminosity


def pixel_of(x, y):
    """The (row, column) of the dust-map pixel under each particle position."""
    row = np.clip(np.round((y + 1) / 2 * (N_PIX - 1)).astype(int), 0, N_PIX - 1)
    column = np.clip(np.round((x + 1) / 2 * (N_PIX - 1)).astype(int), 0, N_PIX - 1)
    return row, column


def front_fraction(z, scale_height=1.0):
    """The fraction of the dust column in front of a star at height z above the midplane."""
    return np.where(z > 0, 0.5 * np.exp(-z / scale_height), 1 - 0.5 * np.exp(z / scale_height))


def build():
    """Build the galaxy: the dust map, the star particles with their columns, and the derived distributions."""
    n = N_PIX
    rng = np.random.default_rng(SEED)  # one seeded generator; the call order below fixes the realization

    # --- dust map: a two-armed spiral with small-scale structure ---
    sky_y, sky_x = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]  # sky coordinates of the pixels
    x_disk = sky_x * np.cos(POSITION_ANGLE) + sky_y * np.sin(POSITION_ANGLE)  # rotate to the disk frame
    y_disk = (-sky_x * np.sin(POSITION_ANGLE) + sky_y * np.cos(POSITION_ANGLE)) / AXIS_RATIO  # and deproject the inclination
    radius = np.hypot(x_disk, y_disk) + 1e-6  # radius in the disk plane
    azimuth = np.arctan2(y_disk, x_disk)  # azimuth in the disk plane

    def arms(phase, width):
        """A two-armed logarithmic spiral pattern, brightest on the arms."""
        angle = np.cos(2 * (azimuth - np.log(radius / 0.1) / np.tan(PITCH_ANGLE)) + phase)
        return np.exp((angle - 1) / width) * (1 - np.exp(-((radius / 0.12) ** 2)))

    small_scale = gaussian_field(n, 2.6, rng)  # the small-scale dust structure
    tau_d = (np.exp(-radius / 0.33) * (0.35 + 2.4 * arms(0.45, 0.12)) * np.exp(0.75 * small_scale - 0.28)
             * np.exp(-((radius / 0.95) ** 4)))  # the V-band column through the disk
    light_disk = np.exp(-radius / 0.24) * np.exp(-((radius / 1.05) ** 6))  # the smooth light distribution of the disk
    tau_d *= FULL_COLUMN / (light_disk * tau_d).sum() * light_disk.sum()  # light-weighted full column = 1.6
    smooth = np.exp(-radius / 0.33) * (0.35 + 2.4 * arms(0.45, 0.12)) * np.exp(-((radius / 0.95) ** 4))  # tau_d without
    # the small-scale term and the normalization: the ingredients the web explorer rebuilds the columns from (no draws)

    # --- star particles, one age bin at a time ---
    log_age_edges = np.linspace(*LOG_AGE_RANGE, N_AGE_BINS + 1)
    log_age_centers = 0.5 * (log_age_edges[1:] + log_age_edges[:-1])
    disk_probability = (light_disk / light_disk.sum()).ravel()  # dispersed stars follow the smooth disk
    drifts = np.linspace(0, 1.6, 33)  # the arm phases that clusters have drifted to, by age
    patterns = [(arms(-0.35 - drift, 0.10) * np.exp(-radius / 0.35) * (radius < 0.85)).ravel() for drift in drifts]
    patterns = [pattern / pattern.sum() for pattern in patterns]  # normalized to probabilities
    log_ages, columns, xs, ys, ingredients = [], [], [], [], []
    for b in range(log_age_centers.size):
        log_age = rng.uniform(log_age_edges[b], log_age_edges[b + 1], N_PER_BIN)  # the log ages of the particles
        age = 10**log_age  # their ages in years
        clustered = rng.random(N_PER_BIN) < np.exp(-age / CLUSTERED_TIMESCALE_YR)  # still in their cluster on the arms?
        x = np.empty(N_PER_BIN)
        y = np.empty(N_PER_BIN)
        # the dispersed particles are placed on the smooth disk
        n_dispersed = (~clustered).sum()
        row, column = np.unravel_index(rng.choice(n * n, size=n_dispersed, p=disk_probability), (n, n))
        x[~clustered] = column / (n - 1) * 2 - 1 + rng.normal(0, 0.003, n_dispersed)
        y[~clustered] = row / (n - 1) * 2 - 1 + rng.normal(0, 0.003, n_dispersed)
        # the clustered particles come in clusters of CLUSTER_SIZE members
        n_clustered = clustered.sum()
        member_of = np.arange(n_clustered) // CLUSTER_SIZE  # which cluster each clustered particle belongs to
        n_clusters = member_of.max() + 1 if n_clustered else 0
        age_clustered = age[clustered]  # ages of the clustered particles
        cluster_age = np.array([age_clustered[member_of == c][0] for c in range(n_clusters)])  # the age of each cluster
        drift = 0.55 * np.log10(1 + cluster_age / 1e7)  # how far each cluster has drifted downstream
        pattern_index = np.clip(np.searchsorted(drifts, drift), 0, drifts.size - 1)  # the matching arm pattern
        placed = []  # (cluster, pixel) pairs, filled pattern by pattern
        for u in np.unique(pattern_index):  # place the clusters on their drifted pattern
            clusters = np.where(pattern_index == u)[0]
            placed.extend(zip(clusters, rng.choice(n * n, size=clusters.size, p=patterns[u])))
        pixels = [pixel for _, pixel in sorted(placed)]  # back in cluster order
        cluster_row, cluster_column = np.unravel_index(np.array(pixels, dtype=int), (n, n))
        cluster_x = cluster_column / (n - 1) * 2 - 1  # cluster centers in sky coordinates
        cluster_y = cluster_row / (n - 1) * 2 - 1
        # birth-cloud column at birth: none for the clusters that have already broken out
        breakout_draw = rng.random(n_clusters)  # the uniform that decides each cluster's breakout
        broken_out = breakout_draw < F_BREAK
        cloud_draw = rng.gamma(1.5, 2.0, n_clusters)  # the birth-cloud column of each cluster before breakout
        cloud_column = np.where(broken_out, 0.0, cloud_draw)
        spread = 0.004 * np.sqrt(1 + age_clustered / 2e7)  # clusters spread with age
        if n_clustered:
            x[clustered] = cluster_x[member_of] + rng.normal(0, 1, n_clustered) * spread
            y[clustered] = cluster_y[member_of] + rng.normal(0, 1, n_clustered) * spread
        star_height = 0.3 + 2.2 * (log_age - 6) / 4  # the stellar scale height grows with age
        z = rng.laplace(0, star_height)  # heights of the dispersed stars
        z[clustered] = rng.laplace(0, 0.3, n_clustered)  # clusters stay in the thin layer
        row, column = pixel_of(x, y)
        column_in_front = tau_d[row, column] * front_fraction(z)  # the diffuse column in front of each star
        if n_clustered:
            column_in_front[clustered] += cloud_column[member_of] * np.exp(-age_clustered / T_CLEAR_YR)  # plus the birth cloud
        scale = np.where(clustered, 0.3, star_height)  # the scale of each particle's Laplace height draw
        cluster_breakout = np.full(N_PER_BIN, np.nan)  # per particle: its cluster's breakout uniform and cloud draw
        cluster_cloud = np.full(N_PER_BIN, np.nan)
        if n_clustered:
            cluster_breakout[clustered] = breakout_draw[member_of]
            cluster_cloud[clustered] = cloud_draw[member_of]
        ingredients.append(dict(smooth=smooth[row, column], g=small_scale[row, column], unit_z=z / scale,
                                clustered=clustered, breakout=cluster_breakout, cloud=cluster_cloud))
        log_ages.append(log_age)
        columns.append(column_in_front)
        xs.append(x)
        ys.append(y)
    lt_p = np.concatenate(log_ages)  # all particles: log age
    tau_p = np.concatenate(columns)  # column
    x_p = np.concatenate(xs)  # position
    y_p = np.concatenate(ys)
    bin_p = np.repeat(np.arange(log_age_centers.size), N_PER_BIN)  # the age bin of each particle
    age_centers = 10**log_age_centers  # the ages of the bins
    mass_per_dex = age_centers * np.exp(-age_centers / TAU_SFH_YR)  # the SFH: mass formed per dex of age
    mass_p = (mass_per_dex / N_PER_BIN)[bin_p]  # mass carried by each particle

    # --- P(tau|t), T(k,t), T_lambda(t) and the galaxy attenuation curve ---
    tau_edges = np.linspace(0, 8, 81)  # the column histogram bins
    P2 = np.array([np.histogram(tau_p[bin_p == b], bins=tau_edges, density=True)[0] for b in range(log_age_centers.size)])
    kgrid = np.linspace(0, 4.0, 161)  # opacities at which the transform is evaluated
    Tk = np.array([[np.exp(-k * tau_p[bin_p == b]).mean() for k in kgrid] for b in range(log_age_centers.size)])  # exact sum
    xg = np.linspace(0.3, 8.0, 300)  # the 1/lambda grid of the attenuation curves [1/um]
    kh = extinction_curve(xg)  # the extinction curve on it
    Tl = np.array([np.interp(kh, kgrid, Tk[b]) for b in range(log_age_centers.size)])  # T_lambda(t) = T(k_lambda, t)
    ssp_L = ssp_luminosity(xg, log_age_centers)  # (age, lambda) SSP luminosities
    Wl = mass_per_dex[:, None] * ssp_L  # the light of each age at each wavelength
    Agal = -2.5 * np.log10((Wl * Tl).sum(0) / Wl.sum(0))  # the galaxy attenuation curve (eq:Agal)
    return dict(n=n, tau_d=tau_d, lt_p=lt_p, x_p=x_p, y_p=y_p, mass_p=mass_p, lt_c=log_age_centers, lt_edges=log_age_edges,
                tau_edges=tau_edges, P2=P2, kgrid=kgrid, Tk=Tk, xg=xg, kh=kh, Tl=Tl, Agal=Agal, Wl=Wl,
                tau_p=tau_p, bin_p=bin_p, mass_per_dex=mass_per_dex,  # the particle columns and age bins, for re-evaluation
                smooth=smooth, small_scale=small_scale, light_disk=light_disk,  # and the ingredients of the columns
                ingredients={key: np.concatenate([part[key] for part in ingredients]) for key in ingredients[0]})
