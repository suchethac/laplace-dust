"""The data behind the 14 manuscript figures ships with the package, parses, and carries no drafting-era labels."""
import json
import re
from importlib.resources import files

import pytest

FIGURES = [  # number_label, in manuscript order
    "01_schematic", "02_laplace", "03_grains", "04_params", "05_views", "06_tng50_skirt", "07_n18pop",
    "08_fits", "09_kc", "10_sfh", "11_local", "12_ptau", "13_column_distribution", "14_scatter",
]
BANNED = re.compile(r"atlas|pooled|sightline model|pilot|uv ceiling|ledger|corner solution|bump.carrier", re.I)


def walk(obj, path=""):
    """Yield (path, key-or-string-value) for every key and every string value in a nested JSON object."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield path + key, key
            yield from walk(value, path + key + ".")
    elif isinstance(obj, list):
        for value in obj:
            yield from walk(value, path)
    elif isinstance(obj, str):
        yield path, obj


@pytest.mark.parametrize("name", FIGURES)
def test_figure_data_ships_and_is_clean(name):
    path = files("laplace_dust") / "data" / "figdata" / f"{name}.json"
    assert path.is_file(), f"missing {name}.json"
    data = json.loads(path.read_text())
    offenders = [(p, s) for p, s in walk(data) if BANNED.search(s)]
    assert offenders == [], offenders[:5]
