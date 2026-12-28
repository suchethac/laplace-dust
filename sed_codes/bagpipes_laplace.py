"""Use the Laplace dust model (Cooray) in BAGPIPES, with the transmission computed at each stellar age.

Import this module once, then set ``model_components["dust"]["type"] = "Laplace"``.
No BAGPIPES file is edited. Written for BAGPIPES 1.5.1; it replaces one private method, so check it after an upgrade.

Dust parameters (defaults are ``laplace_dust.FIDUCIAL``): m0, beta_age, theta_rel, m_bc, theta_bc_rel, s_old, f_C, eta.
``theta_bc`` may be given in place of ``theta_bc_rel``. qpah, umin and gamma set the dust emission as usual.
"""
from types import SimpleNamespace

import numpy as np
from bagpipes import config
from bagpipes.models.dust_attenuation_model import dust_attenuation
from bagpipes.models.model_galaxy import model_galaxy

from laplace_dust import FIDUCIAL, absorption_opacity, effective_opacity, load_wd01, transmission_by_age

NAMES = ("m0", "beta_age", "theta_rel", "m_bc", "theta_bc_rel", "s_old", "f_C", "eta")
EMISSION = ("qpah", "umin", "gamma")
GRAINS = load_wd01("MW")


def parameters(dust):
    """DustParams from the BAGPIPES dust dictionary."""
    known = {"type", "theta_bc", *NAMES, *EMISSION}
    unknown = [key for key in dust if key not in known and "_prior" not in key]
    if unknown:
        raise ValueError(f"the Laplace dust model does not use {unknown}")
    values = {name: dust[name] for name in NAMES if name in dust}
    if "theta_bc" in dust:
        if "theta_bc_rel" in dust:
            raise ValueError("give theta_bc or theta_bc_rel, not both")
        m_bc = values.get("m_bc", FIDUCIAL.m_bc)
        values["theta_bc_rel"] = dust["theta_bc"] / m_bc if m_bc > 0 else 0.0
    return FIDUCIAL.replace(**values)


def opacity(wavelength_A, p, table=effective_opacity):
    """Opacity for the light that leaves the galaxy, or (table=absorption_opacity) for the light that heats the dust: the grain table from 1000 A to 3 um, extended to the range of BAGPIPES."""
    wl = np.asarray(wavelength_A, dtype=float)
    k = table(GRAINS, np.clip(wl, 1000.0, 30000.0), eta=p.eta, f_C=p.f_C)
    a, b = table(GRAINS, np.array([25000.0, 30000.0]), eta=p.eta, f_C=p.f_C)
    slope = np.log(b / a) / np.log(30000.0 / 25000.0)
    k = np.where(wl > 30000.0, k * (np.maximum(wl, 30000.0) / 30000.0) ** slope, k)  # power law beyond 3 um
    return np.where(wl <= 912.0, 0.0, k)  # the Lyman continuum is not attenuated


def fraction_below(t_bc):
    """Fraction of each BAGPIPES age bin that is younger than t_bc [Gyr], as BAGPIPES splits it."""
    widths = np.diff(config.age_bins)
    return np.clip((t_bc * 1e9 - config.age_bins[:-1]) / widths, 0.0, 1.0)


def magnitudes(after, before):
    """-2.5 log10(after / before), zero where there is no light."""
    ratio = np.divide(after, before, out=np.ones_like(after), where=before > 0)
    return -2.5 * np.log10(np.maximum(ratio, 1e-300))


def _full_spectrum(self, model_comp):
    """Attenuate the light age by age, then let BAGPIPES assemble the spectrum with its own dust step switched off."""
    if "dust" not in model_comp or model_comp["dust"]["type"] != "Laplace":
        return _bagpipes_full_spectrum(self, model_comp)
    if model_comp.get("nebular", {}).get("fesc", 0.0) != 0.0:
        raise NotImplementedError("fesc > 0 is not supported with the Laplace dust model")

    p = parameters(model_comp["dust"])
    wl = self.wavelengths
    t_bc = model_comp.get("t_bc", 0.01)
    young = fraction_below(t_bc)
    age_yr = config.age_sampling  # [yr] (the comment in bagpipes/config.py says Gyr; the values are years)
    ssp = self.stellar.grid  # (wavelength, metallicity, age), per unit mass formed

    light = np.einsum("za,wza->aw", self.sfh.ceh.grid, ssp, optimize=True)  # (age, wavelength)
    T = transmission_by_age(opacity(wl, p), age_yr, p)
    T_abs = transmission_by_age(opacity(wl, p, absorption_opacity), age_yr, p)  # scattered light does not heat the dust
    after = light * T
    absorbed = [self._trap_weights @ (light * (1.0 - T_abs)).sum(axis=0)]  # stars; nebular emission is added below
    young_stars, old_stars = young @ after, (1.0 - young) @ after
    spec_stars = SimpleNamespace(spectrum=lambda *_: (young_stars, old_stars))  # BAGPIPES adds nebular emission in place

    nebular, stellar, dust_atten = self.nebular, self.stellar, self.dust_atten
    neb_trans = {}  # T of the nebular emission: on the model grid and at the line wavelengths
    if nebular:
        below = wl < 912.0
        # ionizing photons per unit mass formed, (metallicity, age); only the relative values matter
        photons = np.einsum("w,wza->za", (self._trap_weights * wl)[below], ssp[below], optimize=True)

        def weights(grid):  # share of the ionizing photons from each age younger than t_bc
            q = young * (grid * photons).sum(axis=0)
            return q / q.sum() if q.sum() > 0 else None

        def spectrum(grid, t_bc, logU):
            emitted, w = nebular.spectrum(grid, t_bc, logU), weights(grid)
            seen = emitted if w is None else emitted * (w @ T)
            if w is not None:
                absorbed.append(self._trap_weights @ (emitted * (1.0 - w @ T_abs)))
            return seen

        def line_fluxes(grid, t_bc, logU):
            w = weights(grid)
            neb_trans["grid"], neb_trans["lines"] = np.ones_like(wl), np.ones_like(config.line_wavs)
            if w is not None:
                neb_trans["grid"] = w @ T
                neb_trans["lines"] = w[w > 0] @ transmission_by_age(opacity(config.line_wavs, p), age_yr[w > 0], p)
            return nebular.line_fluxes(grid, t_bc, logU) * neb_trans["lines"]

        self.nebular = SimpleNamespace(spectrum=spectrum, line_fluxes=line_fluxes)

    self.stellar, self.dust_atten = spec_stars, False
    try:
        _bagpipes_full_spectrum(self, model_comp)
    finally:
        self.stellar, self.nebular, self.dust_atten = stellar, nebular, dust_atten

    # In the line photometry the line in its pixel carries the attenuation of the pixel, not of the line wavelength.
    if nebular:
        for lp in (self._line_phot, self._line_phot_uvj):
            if lp is not None:
                ratio = neb_trans["grid"][lp["ind"]] / np.maximum(neb_trans["lines"][lp["sel"]], 1e-300)
                lp["pix_lum"] = lp["pix_lum"] * ratio

    # Energy balance: the dust emits what it absorbed.
    emission = {name: model_comp["dust"].get(name, default) for name, default in zip(EMISSION, (2.0, 1.0, 0.01))}
    igm = self.igm.trans(model_comp["redshift"])
    self.absorbed_lum = sum(absorbed)  # [L_sun]
    self.dust_lum_spectrum = self.absorbed_lum * self.dust_emission.spectrum(**emission)  # [L_sun / A], rest frame
    self.spectrum_full = self.spectrum_full + self._spec_conv * self.dust_lum_spectrum * igm
    self.spectrum_bc = self._spec_conv * young_stars * igm * (self.dla_trans if "dla" in model_comp else 1.0)

    # The curve of the whole galaxy, in the form BAGPIPES stores: A_lambda / A_V.
    A = magnitudes(after.sum(axis=0), light.sum(axis=0))
    self.dust_atten.A_V = np.interp(5500.0, wl, A)
    scale = self.dust_atten.A_V if self.dust_atten.A_V > 0 else 1.0
    self.dust_atten.A_cont = A / scale
    if nebular:
        self.dust_atten.A_line = -2.5 * np.log10(np.maximum(neb_trans["lines"], 1e-300)) / scale


def _placeholder(self, param):
    """BAGPIPES asks for a curve before the light is known; _full_spectrum fills it in."""
    return np.zeros_like(self.wavelengths), np.zeros_like(config.line_wavs)


dust_attenuation.Laplace = _placeholder
if not hasattr(model_galaxy, "_laplace_original"):  # safe to import or reload twice
    model_galaxy._laplace_original = model_galaxy._calculate_full_spectrum
_bagpipes_full_spectrum = model_galaxy._laplace_original
model_galaxy._calculate_full_spectrum = _full_spectrum
