"""CIGALE module: attenuation by the Laplace dust model (Cooray), computed at each stellar age.

Copy this file into pcigale/sed_modules/ and use it in place of another dustatt_* module, after bc03 and nebular.
"""
import numpy as np

from laplace_dust import DustParams, absorption_opacity, effective_opacity, load_wd01, transmission_by_age
from pcigale.data import SimpleDatabase as Database
from pcigale.sed_modules import SedModule

__category__ = "dust attenuation"

_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy renamed trapz in version 2
NAMES = ("m0", "beta_age", "theta_rel", "m_bc", "theta_bc_rel", "s_old", "f_C", "eta")


def opacity(wl_nm, grains, eta, f_C, table=effective_opacity):
    """Opacity for the light that leaves the galaxy, or (table=absorption_opacity) for the light that heats the dust: the grain table from 100 nm to 3 um, extended to the range of CIGALE."""
    wl = np.asarray(wl_nm) * 10.0  # Angstrom
    k = table(grains, np.clip(wl, 1000.0, 30000.0), eta=eta, f_C=f_C)
    a, b = table(grains, np.array([25000.0, 30000.0]), eta=eta, f_C=f_C)
    slope = np.log(b / a) / np.log(30000.0 / 25000.0)
    k = np.where(wl > 30000.0, k * (np.maximum(wl, 30000.0) / 30000.0) ** slope, k)  # power law beyond 3 um
    return np.where(wl <= 912.0, 0.0, k)  # as the other CIGALE modules: the Lyman continuum is not attenuated


class LaplaceAtt(SedModule):
    """Laplace dust model: diffuse dust and birth clouds, each with gamma distributed columns, at every stellar age."""

    parameters = {
        "m0": ("cigale_list(minvalue=0.)", "Mean V-band optical depth of the diffuse dust at a stellar age of 1 Gyr.", 0.42),
        "beta_age": ("cigale_list()", "Age slope of the diffuse column.", 0.05),
        "theta_rel": ("cigale_list(minvalue=0.)", "Relative width of the young stars' diffuse columns.", 1.25),
        "m_bc": ("cigale_list(minvalue=0.)", "Mean V-band optical depth of the birth clouds.", 5.3),
        "theta_bc_rel": ("cigale_list(minvalue=0.)", "Relative width of the birth-cloud columns.", 0.75),
        "s_old": ("cigale_list(minvalue=0.)", "Relative scatter of the old stars' columns.", 0.05),
        "f_C": ("cigale_list(minvalue=0.)", "Small carbonaceous grains (2175 A bump) relative to the Milky Way.", 0.5),
        "eta": ("cigale_list()", "Scattering index: 0 extinction, 1 absorption only.", 0.6),
        "filters": ("string()", "Filters in which the attenuation is saved, separated by &.",
                    "galex.FUV & generic.bessell.B & generic.bessell.V"),
    }
    _last = None  # the stellar light by age of the last SFH: CIGALE changes the dust parameters fastest

    def _init_code(self):
        self.values = {name: float(self.parameters[name]) for name in NAMES}
        self.dust = DustParams(**self.values)
        self.grains = load_wd01("MW")
        self.filter_list = [item.strip() for item in self.parameters["filters"].split("&")]

    def light_by_age(self, sed):
        """Stellar light and ionizing photons of this SFH in about 60 age bins, with the split at the separation age."""
        if "bc03" not in [name.split(".")[0] for name, _ in sed.modules]:
            raise ValueError("dustatt_laplace needs the bc03 stellar populations")
        key = (sed.info["stellar.imf"], sed.info["stellar.metallicity"], sed.info["stellar.old_young_separation_age"])
        sfh = sed.sfh
        last = LaplaceAtt._last
        if last is not None and last[0] == key and np.array_equal(last[1], sfh):
            return last[2]
        with Database("bc03") as db:
            ssp = db.get(imf={0: "salp", 1: "chab"}[key[0]], Z=key[1])
        edges = np.unique(np.concatenate([np.arange(30), np.geomspace(30, ssp.t.size, 40).astype(int), [key[2]]]))
        edges = edges[edges < sfh.size]  # bins of 1 Myr up to 30 Myr, then logarithmic
        formed = 1e6 * sfh[::-1]  # mass formed in each 1 Myr step, youngest first
        light = np.add.reduceat(ssp.spec[:, : sfh.size] * formed, edges, axis=1)
        photons = np.add.reduceat(ssp.info[2, : sfh.size] * formed, edges)
        mass = np.add.reduceat(formed, edges)
        time = np.add.reduceat((ssp.t[: sfh.size] - 0.5) * formed, edges)
        centers = 0.5 * (edges + np.append(edges[1:], sfh.size))
        age_yr = 1e6 * np.divide(time, mass, out=centers.astype(float), where=mass > 0)
        result = ssp.wl, age_yr, edges < key[2], light, photons
        LaplaceAtt._last = (key, sfh, result)
        return result

    def transmissions(self, sed, table=effective_opacity):
        """Transmitted fraction of the young and old stars, and of their nebular emission as a function of wavelength."""
        eta, f_C = self.dust.eta, self.dust.f_C
        wl_ssp, age_yr, young, light, photons = self.light_by_age(sed)
        T = transmission_by_age(opacity(wl_ssp, self.grains, eta, f_C, table), age_yr, self.dust).T
        out = {}
        for name, group in (("young", young), ("old", ~young)):
            before = light[:, group].sum(axis=1)
            after = (light[:, group] * T[:, group]).sum(axis=1)
            ratio = np.divide(after, before, out=np.ones_like(after), where=before > 0)
            out[f"stellar.{name}"] = lambda wl, ratio=ratio: np.interp(wl, wl_ssp, ratio)

            def nebular(wl, group=group):
                q = photons[group]
                if q.sum() == 0:
                    return np.ones_like(wl)
                T_age = transmission_by_age(opacity(wl, self.grains, eta, f_C, table), age_yr[group], self.dust)
                return q @ T_age / q.sum()
            out[f"nebular.{name}"] = nebular
        return out

    def process(self, sed):
        wl = sed.wavelength_grid
        T = self.transmissions(sed)
        T_abs = self.transmissions(sed, absorption_opacity)  # scattered light leaves the sightline but does not heat the dust
        before = {name: sed.compute_fnu(name) for name in self.filter_list}
        absorbed = 0.0
        for contribution in [name for name in sed.luminosities if "absorption" not in name]:
            origin, age = contribution.split(".")[0], contribution.split(".")[-1].split("_")[-1]
            before_dust = sed.luminosities[contribution]
            absorbed += _trapezoid(before_dust * (1.0 - T_abs[f"{origin}.{age}"](wl)), wl)
            change = before_dust * (T[f"{origin}.{age}"](wl) - 1.0)
            sed.add_contribution(f"attenuation.{contribution}", wl, change)
        sed.add_module(self.name, self.parameters)

        if sed.lines:
            line_wl = np.array([line[0] for line in sed.lines.values()])
            T_old, T_young = T["nebular.old"](line_wl), T["nebular.young"](line_wl)
            for (name, (wave, old, young)), a, b in zip(list(sed.lines.items()), T_old, T_young):
                sed.lines[name] = (wave, old * a, young * b)

        for name, value in self.values.items():
            sed.add_info(f"attenuation.{name}", value)
        sed.add_info("dust.luminosity", sed.info.get("dust.luminosity", 0.0) + absorbed, True, True, unit="W")
        for name in self.filter_list:
            sed.add_info(f"attenuation.{name}", -2.5 * np.log10(sed.compute_fnu(name) / before[name]), unit="mag")


# SedModule to be returned by get_module
Module = LaplaceAtt
