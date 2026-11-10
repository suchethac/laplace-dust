"""Write web/galaxy.json: the synthetic galaxy of the paper's Figures 1 and 2 (figures/toy_galaxy.py), for the
"Synthetic galaxy" tab.  Called by export_data.py.

Two data paths:
- exact: P(tau_V | t) and T(k, t) from all 160,000 particle columns (the paper's numbers);
- tweakable: for every 8th particle of each age bin (20,000 in all), the ingredients of its column, so that the page
  rebuilds the columns for other generation parameters:
      tau = column / Z(s) * smooth * exp(s g) * F_front(u * scale)  +  [clustered, not broken out] cloud_scale * cloud * exp(-t / t_clear)
  with smooth the dust pattern at the particle's pixel without its small-scale term, g the Gaussian field there,
  Z(s) the light-weighted mean of smooth * exp(s g) over the full 360 x 360 disk (so the light-weighted mean column
  stays at `column` for any s), u = z / scale the unit height draw (scale 0.3 for clustered stars, h(age) x
  height_scale for the others), cloud the cluster's Gamma(1.5, 2.0) draw and breakout its uniform (broken out when
  breakout < f_break).
Large arrays are stored as little-endian float32 (or uint8) in base64.
"""
import base64

import numpy as np
from scipy.ndimage import gaussian_filter

import toy_galaxy

K_MAX, N_K = 10.0, 401  # the exact transform on linspace(0, 10, 401) (the paper's 0.025 step)
K_SUB = 161  # the page's transform of the subsample: linspace(0, 10, 161)
STRIDE = 8  # every 8th particle of each age bin
MAP_BLOCK = 3  # 360 x 360 maps averaged over 3 x 3 pixels to 120 x 120
V_UM, FUV_UM = 0.551, 0.1528  # the V and GALEX FUV wavelengths of Figure 2 (prep_02_laplace.py)
SLICE_BINS = (4, 34)  # the age bins of the paper's 3 Myr and 3 Gyr slices
S_GRID = np.linspace(0, 1.5, 151)  # the clumpiness values at which Z(s) is tabulated
DEFAULTS = dict(column=1.6, s=0.75, cloud_scale=1.0, t_clear_yr=8e6, f_break=0.12, height_scale=1.0)
TWEAKED = dict(column=2.5, s=1.2, cloud_scale=2.0, t_clear_yr=2e7, f_break=0.5, height_scale=2.0)  # for the JS test


def b64(values, dtype="<f4"):
    """A base64 string of the values as little-endian float32 (or another numpy type)."""
    return base64.b64encode(np.ascontiguousarray(np.ravel(values), dtype=dtype).tobytes()).decode("ascii")


def as_f32(values):
    """The values as the page will read them (float32), back in float64."""
    return np.asarray(values, dtype=np.float32).astype(float)


def block_mean(img):
    """Average a 360 x 360 map over 3 x 3 pixels."""
    n = img.shape[0] // MAP_BLOCK
    return img.reshape(n, MAP_BLOCK, n, MAP_BLOCK).mean(axis=(1, 3))


def map_pixel(x, y, n):
    """The pixel (row * n + column) of an n x n map over [-1, 1]^2 under each sky position, as numpy's histogram2d."""
    row = np.clip(np.floor((y + 1) / 2 * n).astype(int), 0, n - 1)  # rows follow y, as histogram2d(y, x)
    column = np.clip(np.floor((x + 1) / 2 * n).astype(int), 0, n - 1)
    return row * n + column


def columns(sub, lnZ, p):
    """The columns of the subsample for generation parameters p, from the float32 ingredients (written here from the
    formulas of toy_galaxy.build(), independently of web/model.js)."""
    Z = np.exp(np.interp(p["s"], S_GRID, lnZ))
    scale = np.where(sub["clustered"], 0.3, (0.3 + 2.2 * (sub["log_age"] - 6) / 4) * p["height_scale"])
    tau = p["column"] / Z * sub["smooth"] * np.exp(p["s"] * sub["g"]) * toy_galaxy.front_fraction(sub["unit_z"] * scale)
    cloudy = sub["clustered"] & (sub["breakout"] >= p["f_break"])  # still inside its birth cloud
    tau[cloudy] += p["cloud_scale"] * sub["cloud"][cloudy] * np.exp(-10 ** sub["log_age"][cloudy] / p["t_clear_yr"])
    return tau


def figure2_numbers(tau, bins, kgrid, xg, kh, W):
    """A_FUV/A_V of the galaxy and of the two paper ages, from columns tau with age bins `bins`."""
    Tk = np.array([[np.exp(-k * tau[bins == b]).mean() for k in kgrid] for b in range(W.shape[0])])
    Tl = np.array([np.interp(kh, kgrid, row) for row in Tk])
    A = -2.5 * np.log10((W * Tl).sum(0) / W.sum(0))
    out = {"A_galaxy": A, "ratio_galaxy": float(np.interp(1 / FUV_UM, xg, A) / np.interp(1 / V_UM, xg, A)),
           "ratio_extinction": float(np.interp(1 / FUV_UM, xg, kh))}
    for name, b in zip(("ratio_3Myr", "ratio_3Gyr"), SLICE_BINS):
        av_b = -2.5 * np.log10(np.interp(1.0, kgrid, Tk[b]))  # A_V of this age, at k = 1
        out[name] = float(np.interp(1 / FUV_UM, xg, -2.5 * np.log10(Tl[b]) / av_b))
    return out


def galaxy_json(ssp, paper_numbers):
    """Everything the Synthetic galaxy tab needs, and the reference numbers for web/test_model.mjs."""
    g = toy_galaxy.build()  # seeded; the same realization as the paper
    n_bins = g["lt_c"].size
    ing = g["ingredients"]
    xg = ssp.smooth_inv_lam_um
    kh = toy_galaxy.extinction_curve(xg)  # eta = 0, f_C = 1
    W = g["mass_per_dex"][:, None] * toy_galaxy.ssp_luminosity(xg, g["lt_c"])  # light of each age bin

    # the exact path: all particles
    kgrid = np.linspace(0, K_MAX, N_K)
    Tk = np.array([[np.exp(-k * g["tau_p"][g["bin_p"] == b]).mean() for k in kgrid] for b in range(n_bins)])
    exact = figure2_numbers(g["tau_p"], g["bin_p"], kgrid, xg, kh, W)

    # the tweakable path: every 8th particle of each bin, its ingredients as float32
    take = (np.arange(g["tau_p"].size) % toy_galaxy.N_PER_BIN) % STRIDE == 0
    sub = {"log_age": as_f32(g["lt_p"][take]), "smooth": as_f32(ing["smooth"][take]), "g": as_f32(ing["g"][take]),
           "unit_z": as_f32(ing["unit_z"][take]), "clustered": ing["clustered"][take],
           "breakout": as_f32(np.nan_to_num(ing["breakout"][take], nan=1.0)), "cloud": as_f32(np.nan_to_num(ing["cloud"][take]))}
    bins = g["bin_p"][take]
    L, S, G = g["light_disk"], g["smooth"], g["small_scale"]
    lnZ = np.array([np.log((L * S * np.exp(s * G)).sum() / L.sum()) for s in S_GRID])  # full-resolution normalization
    tau_default = columns(sub, lnZ, DEFAULTS)
    tau_tweaked = columns(sub, lnZ, TWEAKED)
    k_sub = np.linspace(0, K_MAX, K_SUB)
    default_sub = figure2_numbers(tau_default, bins, k_sub, xg, kh, W)
    tweaked_sub = figure2_numbers(tau_tweaked, bins, k_sub, xg, kh, W)

    # the maps of Figure 1: the stars as fixed pictures (asinh stretch, 8 bits), the dust from its ingredients
    pictures = {}
    for name, selected, blur, strength in (("young", g["lt_p"] < 8.0, 1.2, 30), ("old", g["lt_p"] > 9.0, 2.0, 15)):
        image, _, _ = np.histogram2d(g["y_p"][selected], g["x_p"][selected], bins=g["n"], range=[[-1, 1], [-1, 1]],
                                     weights=g["mass_p"][selected])  # as prep_01_schematic.py
        img = block_mean(gaussian_filter(image, blur))
        unit = np.arcsinh(strength * img / img.max()) / np.arcsinh(strength) / 1.05  # as plot_01_schematic.py
        pictures[name] = b64(np.round(np.clip(unit, 0, 1) * 255), "<u1")
    clustered = sub["clustered"]
    block = {
        "lt_edges": g["lt_edges"].tolist(), "lt_c": g["lt_c"].tolist(), "tau_edges": g["tau_edges"].tolist(),
        "mass_per_dex": g["mass_per_dex"].tolist(), "k_max": K_MAX, "n_k": N_K, "n_k_sub": K_SUB,
        "Tk": b64(Tk), "P2": b64(g["P2"]),  # exact path, rows of n_k and 80 values
        "n_particles": int(g["tau_p"].size),
        "sub": {"n": int(take.sum()), "bin": b64(bins, "<u1"), "log_age": b64(sub["log_age"]),
                "smooth": b64(sub["smooth"]), "g": b64(sub["g"]), "unit_z": b64(sub["unit_z"]),
                "clustered": b64(clustered, "<u1"),
                "pixel": b64(map_pixel(g["x_p"][take], g["y_p"][take], g["n"] // MAP_BLOCK), "<u2"),  # for the observed maps
                "breakout": b64(sub["breakout"][clustered]), "cloud": b64(sub["cloud"][clustered])},  # clustered only
        "s_grid": S_GRID.tolist(), "lnZ": lnZ.tolist(), "defaults": DEFAULTS,
        "maps": {"young": pictures["young"], "old": pictures["old"], "size": g["n"] // MAP_BLOCK,
                 "smooth": b64(block_mean(S)), "g": b64(block_mean(G))},
        "tau_d_vmax": float(np.quantile(g["tau_d"], 0.995)),  # top of the dust map's color scale at the paper's values
    }
    reference = {
        **{k: v for k, v in exact.items() if k != "A_galaxy"}, "A_galaxy": exact["A_galaxy"].tolist(),
        "paper": paper_numbers,
        "default_subsample": {k: v for k, v in default_sub.items() if k != "A_galaxy"},
        "tweaked": {"params": TWEAKED, "tau": b64(tau_tweaked),
                    **{k: v for k, v in tweaked_sub.items() if k != "A_galaxy"}},
    }
    return {**block, "reference": reference}
