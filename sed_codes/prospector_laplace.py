"""Prospector source with the Laplace dust model: attenuation computed at each stellar age.

Use LaplaceStepBasis in place of prospect.sources.FastStepBasis. No Prospector or FSPS file is changed.
"""
import numpy as np
from prospect.models import priors
from prospect.sources import FastStepBasis

from laplace_dust import FIDUCIAL, PRIOR_SUPPORT, DustParams, absorption_opacity, effective_opacity, load_wd01, transmission_by_age

GRAINS = load_wd01("MW")
CLIGHT = 2.998e18  # A/s

# The dust parameters as Prospector model parameters, with the broad priors of the paper; eta has its range for one galaxy. theta_bc is the absolute
# birth-cloud width, as in the paper's prior; the package's theta_bc_rel is theta_bc / m_bc.
UNITS = {"m0": "V optical depth, diffuse dust at 1 Gyr", "beta_age": "age slope of the diffuse column",
         "theta_rel": "theta0 / m0", "m_bc": "V optical depth, birth clouds", "theta_bc": "birth-cloud width",
         "f_C": "2175 A grains relative to MW", "eta": "scattering index"}


def laplace_model_params():
    """model_params entries for the seven Laplace parameters, all free."""
    out = {}
    for name, (kind, lo, hi) in {**PRIOR_SUPPORT, "eta": ("linear", 0.1, 1.6)}.items():
        prior = priors.LogUniform(mini=10**lo, maxi=10**hi) if kind == "log" else priors.TopHat(mini=lo, maxi=hi)
        out[name] = {"N": 1, "isfree": True, "init": getattr(FIDUCIAL, name), "prior": prior, "units": UNITS[name]}
    return out


def opacity(wave, eta, f_C, table=effective_opacity):
    """Opacity at the FSPS wavelengths [A] for the light that leaves the galaxy, or (table=absorption_opacity) that heats the dust: the grain table from 1000 A to 3 um, extended."""
    k = table(GRAINS, np.clip(wave, 1000.0, 30000.0), eta=eta, f_C=f_C)  # held at 1000 A below it
    a, b = table(GRAINS, np.array([25000.0, 30000.0]), eta=eta, f_C=f_C)
    slope = np.log(b / a) / np.log(30000.0 / 25000.0)
    k = np.where(wave > 30000.0, k * (np.maximum(wave, 30000.0) / 30000.0) ** slope, k)  # power law beyond 3 um
    return np.where(wave <= 912.0, 0.0, k)  # the Lyman continuum is not attenuated


def luminosity(wave, spec):
    """Integral of L_nu over frequency."""
    return -np.trapezoid(spec, CLIGHT / wave)


class LaplaceStepBasis(FastStepBasis):
    """FastStepBasis (binned SFH) with the Laplace dust model. FSPS gives the dust-free SSPs and the SFH weights.

    Each call stores the spectra without and with dust (before dust emission), per solar mass formed, in
    spec_intrinsic and spec_attenuated. Dust emission uses the Draine & Li templates of FSPS (duste_umin,
    duste_qpah, duste_gamma), scaled to the absorbed energy; set add_dust_emission=False to leave it out.
    """

    def get_galaxy_spectrum(self, **params):
        self.update(**params)
        p = self.params
        m_bc = float(p["m_bc"])
        dust = DustParams(m0=float(p["m0"]), beta_age=float(p["beta_age"]), theta_rel=float(p["theta_rel"]), m_bc=m_bc,
                          theta_bc_rel=float(p["theta_bc"]) / m_bc if m_bc > 0 else 0.0,
                          f_C=float(p["f_C"]), eta=float(p["eta"]))
        # 1. Prospector's own composite spectrum with all FSPS dust off. This also sets the SFH weights in FSPS.
        for name, off in (("dust1", 0.0), ("dust2", 0.0), ("add_dust_emission", False)):
            self.ssp.params[name] = off
        wave, spec0, mfrac = super().get_galaxy_spectrum()
        mtot = self.params["mass"].sum()
        tmax = self.ssp.params["tage"]  # the age of the composite [Gyr]
        weights = self.ssp._ssp_weights[:, 0] / mtot  # mass formed at each SSP age, per solar mass formed

        # 2. The SSPs at each age (they include nebular emission if add_neb_emission is on).
        self.ssp.params["sfh"] = 0
        _, ssp = self.ssp.get_spectrum(tage=0, peraa=False)  # (n_age, n_wave)
        lines = self.ssp.emline_luminosity  # (n_age, n_line)
        ages = 10 ** self.ssp.ssp_ages  # yr
        self.ssp.params["sfh"] = 3

        # 3. Attenuate age by age, then sum.
        use = weights > 0
        weights, ssp, ages = weights[use], ssp[use], ages[use]
        T = transmission_by_age(opacity(wave, dust.eta, dust.f_C), ages, dust)
        spec = weights @ (ssp * T)
        self.spec_intrinsic, self.spec_attenuated = spec0, spec

        line_wave = self.ssp.emline_wavelengths
        T_lines = transmission_by_age(opacity(line_wave, dust.eta, dust.f_C), ages, dust)
        self._line_specific_luminosity = weights @ (lines[use] * T_lines)

        # 4. Dust emission: the absorbed energy, re-emitted with the FSPS Draine & Li spectrum.
        T_abs = transmission_by_age(opacity(wave, dust.eta, dust.f_C, absorption_opacity), ages, dust)  # scattered light does not heat the dust
        self.dust_luminosity = luminosity(wave, weights @ (ssp * (1.0 - T_abs)))
        if not p.get("nebemlineinspec", True):  # lines are not in the spectra: add what they lose
            T_abs = transmission_by_age(opacity(line_wave, dust.eta, dust.f_C, absorption_opacity), ages, dust)
            self.dust_luminosity += (weights @ (lines[use] * (1.0 - T_abs))).sum()
        if p.get("add_dust_emission", False) and self.dust_luminosity > 0:
            shape = self.dust_shape(tmax)
            spec = spec + shape * self.dust_luminosity / luminosity(wave, shape)
        return wave, spec, mfrac

    def dust_shape(self, tage):
        """Draine & Li spectrum from FSPS (arbitrary units): a run with a tiny dust2, emission on minus off."""
        self.ssp.params["dust2"] = 1e-3  # small enough that FSPS self-absorption of its emission is negligible
        out = []
        for on in (True, False):
            self.ssp.params["add_dust_emission"] = on
            for name in ("duste_umin", "duste_qpah", "duste_gamma"):
                if name in self.params:
                    self.ssp.params[name] = float(self.params[name])
            _, spec = self.ssp.get_spectrum(tage=tage, peraa=False)
            out.append(spec)
        self.ssp.params["dust2"] = 0.0
        self.ssp.params["add_dust_emission"] = False
        return np.clip(out[0] - out[1], 0.0, None)
