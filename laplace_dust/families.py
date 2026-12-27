"""Transmissions of any column distribution, and the closed forms of the paper's Table 1.

Stars seen through a distribution P(tau_V) of V-band optical depths transmit the fraction

    T(k) = <exp(-k tau_V)> = integral of P(tau_V) exp(-k tau_V) dtau_V,

the Laplace transform of P evaluated at the opacity k = kappa_lambda / kappa_V normalized at V (equations 6 and 11).
Each function returns T for one family, with k any array of opacities.  Independent layers multiply (``layers``), a
mixture of geometries is a weighted sum (``mixture``), and attenuation in magnitudes is -2.5 log10 T (``attenuation``).
"""
import numpy as np

from ._array import namespace


def screen(k, tau0):
    """Uniform screen: every star behind the same column tau0, so attenuation equals extinction."""
    xp = namespace(k, tau0)
    return xp.exp(-tau0 * xp.asarray(k))  # T = exp(-tau0 k)


def covering(k, tau0, f_u):
    """Covering fraction: a fraction f_u of the light sees no dust, the rest a uniform screen tau0."""
    return f_u + (1 - f_u) * screen(k, tau0)  # the unobscured light passes untouched


def gamma(k, tau_mean, theta):
    """Gamma distribution of columns with mean tau_mean and clumpiness theta = Var(tau_V) / <tau_V>.

    T = (1 + theta k)^(-tau_mean / theta) = exp(-tau_mean k * log1p(x) / x) with x = theta k, so that theta = 0 gives the
    uniform screen exp(-tau_mean k) and tau_mean = 0 gives T = 1; no division by theta.
    """
    xp = namespace(k, tau_mean, theta)
    k = xp.asarray(k, dtype=float)
    x = theta * k  # the product theta k
    g = xp.where(x > 0, xp.log1p(x) / xp.where(x > 0, x, 1.0), 1.0 - x / 2)  # log1p(x)/x; its series at x = 0 keeps the gradient right
    return xp.exp(-tau_mean * k * g)  # exp(-<tau> k g)


def gamma_unobscured(k, tau_mean, theta, f_u):
    """Gamma columns plus a fraction f_u of light at zero column (a covering fraction of unobscured light)."""
    return f_u + (1 - f_u) * gamma(k, tau_mean, theta)  # the spike at tau_V = 0 transmits everything


def poisson_clumps(k, n_clumps, tau_clump):
    """Poisson-distributed clumps (Natta & Panagia 1984): on average n_clumps clumps of depth tau_clump per sightline."""
    xp = namespace(k, n_clumps, tau_clump)
    return xp.exp(-n_clumps * (1 - xp.exp(-tau_clump * xp.asarray(k))))  # T = exp[-N (1 - exp(-tau_c k))]


def slab(k, tau0):
    """Stars mixed uniformly in a dust slab of total column tau0: tau_V uniform on [0, tau0] (Hahn et al. 2021)."""
    xp = namespace(k, tau0)
    x = tau0 * xp.asarray(k, dtype=float)  # the slab optical depth at this wavelength
    return xp.where(x > 0, -xp.expm1(-x) / xp.where(x > 0, x, 1), 1.0 - x / 2)  # T = (1 - e^-x)/x, and 1 at x = 0


def sphere(k, tau0):
    """Stars mixed uniformly in a dusty sphere of radial column tau0 (Osterbrock 1989; Varosi & Dwek 1999)."""
    xp = namespace(k, tau0)
    x = tau0 * xp.asarray(k, dtype=float)  # the radial optical depth at this wavelength
    safe = xp.where(x > 0.02, x, 1.0)  # the closed form cancels catastrophically near x = 0
    closed = 3 * (2 * safe**2 - 1 + (2 * safe + 1) * xp.exp(-2 * safe)) / (8 * safe**3)
    series = 1 - 0.75 * x + 0.4 * x**2 - x**3 / 6  # its Taylor series about x = 0
    return xp.where(x > 0.02, closed, series)  # T = 3[2x^2 - 1 + (2x + 1) e^-2x] / (8 x^3)


def beta(k, tau_max, a, b, n_terms=600):
    """Beta distribution of columns on (0, tau_max) with shapes a and b: Kummer's function M(a; a + b; -tau_max k).

    Summed as M(a; a + b; -q) = e^-q M(b; a + b; q), whose terms are all positive.
    """
    xp = namespace(k, tau_max, a, b)
    if xp is np and (a <= 0 or b <= 0):
        raise ValueError("a and b must be positive")
    q = tau_max * xp.asarray(k, dtype=float)
    q_limit = n_terms - 10 * np.sqrt(n_terms)  # the terms peak at n = q with a width of sqrt(q)
    if xp is np and np.any(q > q_limit):
        raise ValueError(f"tau_max * k is above {q_limit:.0f}: increase n_terms")
    n = xp.arange(n_terms)
    log_ratio = xp.log(b + n) - xp.log(a + b + n) - xp.log(n + 1.0)  # of term n + 1 to term n, without q
    log_term = xp.concatenate([xp.zeros(1), xp.cumsum(log_ratio)[:-1]])
    safe = xp.where(q > 0, q, 1.0)
    total = xp.exp(log_term + n * xp.log(safe)[..., None] - safe[..., None]).sum(axis=-1)
    T = xp.where(q > 0, total, 1.0 - a / (a + b) * q)  # its series at q = 0 keeps the gradient right
    return T if xp is np else xp.where(q > q_limit, xp.nan, T)


def mega_grains(k, n_clumps, tau_clump, tau_icm=0.0):
    """Mega-grains: a Poisson number (mean n_clumps) of spherical clumps in an interclump medium of column tau_icm.

    tau_clump is the depth of a clump from its center to its edge.
    """
    xp = namespace(k, n_clumps, tau_clump, tau_icm)
    q = tau_clump * xp.asarray(k, dtype=float)
    safe = xp.where(q > 0.02, q, 1.0)  # the closed form cancels near q = 0
    closed = 1 - 1 / (2 * safe**2) + (1 / safe + 1 / (2 * safe**2)) * xp.exp(-2 * safe)
    series = 4 * q / 3 - q**2 + 8 * q**3 / 15 - 2 * q**4 / 9
    P_int = xp.where(q > 0.02, closed, series)  # the fraction of photons removed by one clump
    return screen(k, tau_icm) * xp.exp(-n_clumps * P_int)


def clump_spectrum(k, tau_mean, theta, alpha):
    """Poisson clumps with depths distributed as tau_c^(-1 - alpha) e^(-tau_c / theta), alpha < 1; alpha = 0 is the gamma distribution."""
    xp = namespace(k, tau_mean, theta, alpha)
    if xp is np and alpha >= 1:
        raise ValueError("alpha must be below 1")
    k = xp.asarray(k, dtype=float)
    x = theta * k
    log_x = xp.log1p(x)
    y = alpha * log_x
    g = xp.where(y == 0, 1.0 + y / 2, xp.expm1(y) / xp.where(y == 0, 1.0, y))  # [(1 + theta k)^alpha - 1] / (alpha log_x)
    per_x = xp.where(x > 0, log_x / xp.where(x > 0, x, 1.0), 1.0 - x / 2)  # as in gamma: theta = 0 is the uniform screen
    return xp.exp(-tau_mean * k * per_x * g)


def stable(k, a, p):
    """One-sided stable distribution of columns: a power-law attenuation curve, T = exp(-a k^p) with 0 < p <= 1."""
    xp = namespace(k, a, p)
    return xp.exp(-a * xp.asarray(k) ** p)


def tempered_stable(k, a, b, p):
    """Tempered stable columns: the stable form with a maximum column of order 1/b, T = exp{-a[(k + b)^p - b^p]}."""
    xp = namespace(k, a, b, p)
    return xp.exp(-a * ((xp.asarray(k) + b) ** p - b**p))


def lognormal(k, mu, sigma, n_nodes=40):
    """Lognormal columns (turbulent screens; Fischera & Dopita 2003), by Gauss-Hermite quadrature."""
    xp = namespace(k, mu, sigma)
    x, w = np.polynomial.hermite.hermgauss(n_nodes)  # nodes and weights for the integral of exp(-x^2) f(x)
    tau = xp.exp(mu + np.sqrt(2) * sigma * x)  # the column at each node: ln tau ~ Normal(mu, sigma)
    return (xp.exp(-xp.asarray(k)[..., None] * tau) * w).sum(axis=-1) / np.sqrt(np.pi)  # the quadrature sum


def laplace_numeric(k, tau, weights):
    """The transform of any sampled distribution: columns tau_i carrying light weights w_i (a histogram or particles).

    T(k) = sum_i w_i exp(-k tau_i) / sum_i w_i; k keeps its shape, tau and weights are 1-d.
    """
    xp = namespace(k, tau, weights)
    weights = xp.asarray(weights)
    transmitted = weights * xp.exp(-xp.asarray(k)[..., None] * xp.asarray(tau))  # light escaping along each sightline
    return transmitted.sum(axis=-1) / weights.sum()  # the light-weighted mean transmission (equation 6)


def histogram(k, tau_edges, fractions, f_u=0.0):
    """The transform of a histogram of columns, with the light spread evenly over each bin (equation 14).

    tau_edges are the n + 1 bin edges and fractions the light in the n bins, normalized here to 1 - f_u; f_u is the light at zero
    column.  With fractions of shape (n_age, n) the result is T(k, t) of shape (n_age, n_wavelength).
    """
    xp = namespace(k, tau_edges, fractions, f_u)
    tau_edges, fractions = xp.asarray(tau_edges, dtype=float), xp.asarray(fractions, dtype=float)
    total = fractions.sum(axis=-1, keepdims=True)
    if xp is np and (tau_edges[0] < 0 or np.any(np.diff(tau_edges) <= 0)):
        raise ValueError("tau_edges must increase and start at zero or above")
    if xp is np and not np.all(fractions >= 0):
        raise ValueError("the fractions must not be negative")
    if xp is np and np.any(total <= 0):
        raise ValueError("a row of the histogram has no light: merge that age bin with its neighbor")
    k = xp.asarray(k, dtype=float)
    shape = fractions.shape[:-1] + k.shape
    k = k.reshape(1, -1)
    lower, width = tau_edges[:-1, None], xp.diff(tau_edges)[:, None]
    per_bin = screen(lower, k) * slab(k, width)  # each bin is a mixed slab behind a uniform screen
    return (f_u + (1 - f_u) * (fractions / total) @ per_bin).reshape(shape)


def layers(*transmissions):
    """Independent dust layers multiply: a birth cloud and then the diffuse dust give T = T_bc T_d."""
    xp = namespace(*transmissions)
    return xp.prod(xp.asarray(transmissions), axis=0)  # the columns add, so the transmissions multiply


def mixture(weights, *transmissions):
    """A mixture of geometries: a fraction w_j of the light sees geometry j, so T = sum_j w_j T_j."""
    return sum(w * T for w, T in zip(weights, transmissions))


def attenuation(transmission):
    """Attenuation in magnitudes, A = -2.5 log10 T (equation 1)."""
    return -2.5 * namespace(transmission).log10(transmission)


def dlnT_dtau(k, tau_mean, theta):
    """Derivative of ln T of the gamma family with respect to the mean column (closed form, for gradient codes)."""
    xp = namespace(k, theta)
    return -xp.log1p(theta * xp.asarray(k)) / theta


def dlnT_dtheta(k, tau_mean, theta):
    """Derivative of ln T of the gamma family with respect to the clumpiness theta."""
    xp = namespace(k, tau_mean, theta)
    k = xp.asarray(k)
    return (tau_mean / theta**2) * xp.log1p(theta * k) - (tau_mean / theta) * k / (1 + theta * k)
