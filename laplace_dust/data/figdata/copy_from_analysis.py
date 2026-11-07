"""Copy the figure data of the paper's analysis folder into this package (run by the authors).

Usage:  python3 copy_from_analysis.py <analysis_dir> [<output_dir>]

Each manuscript figure has one JSON file written by the paper's ``prep_*`` script.  The copy renames the files to
``<figure number>_<label>.json`` and rewrites the few keys and strings that still used working labels from the
drafting of the paper, so that the public copy uses the paper's final vocabulary.  It refuses to write a file in
which any such label survives.
"""
from __future__ import annotations

import json
import os
import re
import sys

MAPPING = {  # public name -> file name in <analysis_dir>/figures/figdata/
    "01_schematic": "fig01_galaxy",  # synthetic two-armed spiral: dust column, young and old stars
    "02_laplace": "fig02_laplace",  # from the extinction curve and the geometry to the galaxy attenuation curve
    "03_grains": "fig06_grains",  # WD01 extinction by population, albedo, effective extinction curves
    "04_params": "fig03_params",  # one parameter at a time
    "05_views": "atlas_views_599865",  # five TNG50-SKIRT views of one galaxy with the fiducial inference
    "06_tng50_skirt": "fig17_atlas_final",  # residuals and best eta over the TNG50-SKIRT views
    "07_n18pop": "fig12_n18pop",  # Narayanan et al. 2018 attenuation curve populations at z = 0, 2, 4, 6
    "08_fits": "fig08_fits_extended",  # eight literature attenuation curves with fits
    "09_kc": "fig10_kc",  # bump against slope vs Kriek & Conroy 2013 and N18
    "10_sfh": "fig09_sfh",  # one grain model, a diversity of attenuation curves
    "11_local": "fig14_local",  # slope against A_V vs the local Universe (Salim et al. 2018)
    "12_ptau": "fig04_ptau",  # examples of P(tau_V) and their attenuation curves
    "13_column_distribution": "fig_atlas_ptau_final",  # V-weighted column distribution at two inclinations
    "14_scatter": "figA1_scatter",  # Monte Carlo slabs vs the effective absorption
}
KEY_RENAMES = {"pooled_rms": "rms_all_views", "pooled": "all_views", "pilot": "first_three"}  # old key -> new key
TEXT_REPLACEMENTS = [  # (pattern, replacement) applied to every string value
    (re.compile(r"bump-carrier fraction|bump carriers?|bump-carriers?", re.I), "small carbonaceous grains"),
    (re.compile(r"fig:atlas_ptau"), "fig:column_distribution"),
    (re.compile(r"fig:atlas"), "fig:tng50_skirt"),
    (re.compile(r"the Atlas|Atlas"), "the TNG50-SKIRT images"),
    (re.compile(r"atlas", re.I), "tng50_skirt"),
    (re.compile(r"sightline model", re.I), "fiducial model"),
    (re.compile(r"pilot", re.I), "first three galaxies"),
    (re.compile(r"pooled", re.I), "all views"),
    (re.compile(r"^curves are smoothed"), "attenuation curves are smoothed"),
]
BANNED = re.compile(r"atlas|pooled|sightline model|pilot|uv ceiling|ledger|corner solution|bump.carrier", re.I)


def clean(obj):
    """Return a copy of a JSON object with the keys renamed and the strings rewritten (the input is not modified)."""
    if isinstance(obj, dict):
        return {KEY_RENAMES.get(k, k): clean(v) for k, v in obj.items()}  # rename, then recurse into the values
    if isinstance(obj, list):
        return [clean(v) for v in obj]  # recurse into every element
    if isinstance(obj, str):
        for pattern, replacement in TEXT_REPLACEMENTS:  # rewrite each working label in turn
            obj = pattern.sub(replacement, obj)
        return obj
    return obj  # numbers, booleans and None pass through


def offenders(obj, path=""):
    """List the (path, text) pairs where a banned label survives, in keys or string values."""
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            found += [(path + k, k)] if BANNED.search(k) else []
            found += offenders(v, path + k + ".")
    elif isinstance(obj, list):
        for v in obj:
            found += offenders(v, path)
    elif isinstance(obj, str) and BANNED.search(obj):
        found.append((path, obj[:80]))
    return found


def main(analysis_dir: str, output_dir: str) -> None:
    """Copy and clean every file of MAPPING."""
    source_dir = os.path.join(analysis_dir, "figures", "figdata")
    for public, original in MAPPING.items():
        with open(os.path.join(source_dir, original + ".json")) as f:
            data = clean(json.load(f))  # the cleaned copy
        remaining = offenders(data)
        if remaining:  # never ship a working label
            raise SystemExit(f"{public}: banned labels remain: {remaining[:5]}")
        out = os.path.join(output_dir, public + ".json")
        with open(out, "w") as f:
            json.dump(data, f, separators=(",", ":"))  # compact, like the originals
        print(f"wrote {out} ({os.path.getsize(out) // 1024} KB) from {original}.json")


if __name__ == "__main__":
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))
    main(os.path.abspath(sys.argv[1]), os.path.abspath(out_dir))
