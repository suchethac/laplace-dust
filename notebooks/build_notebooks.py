"""Build the notebooks from cells_01.py, cells_02.py, ... (so that their content is reviewable as plain text).

Run:  python3 build_notebooks.py 01        (writes and executes notebook 01; without a number, all of them)

03, 04 and 05 need CIGALE, BAGPIPES and Prospector (with SPS_HOME set).

In a cells file, "# %% [markdown]" starts a text cell and "# %%" a code cell; text lines are plain Markdown inside triple quotes.
"""
import re
import sys
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

HERE = Path(__file__).resolve().parent
NOTEBOOKS = {"cells_01.py": "01_from_extinction_to_sed.ipynb", "cells_02.py": "02_fit_a_spectrum_with_jax.ipynb",
             "cells_03.py": "03_use_in_cigale.ipynb",
             "cells_04.py": "04_use_in_bagpipes.ipynb", "cells_05.py": "05_use_in_prospector.ipynb"}


def cells(source):
    """The notebook cells of one cells file."""
    for kind, body in re.findall(r"^# %%( \[markdown\])?\n(.*?)(?=^# %%|\Z)", source, flags=re.S | re.M):
        if kind:
            yield nbformat.v4.new_markdown_cell(re.fullmatch(r'\s*r?"""(.*)"""\s*', body, flags=re.S).group(1).strip())
        else:
            yield nbformat.v4.new_code_cell(body.strip())


def keep_images(nb):
    """Replace each slider plot by the image it shows at its starting values; the sliders return when the cell is run."""
    state = nb.metadata.pop("widgets", {}).get("application/vnd.jupyter.widget-state+json", {}).get("state", {})
    for cell in nb.cells:
        for output in cell.get("outputs", []):
            view = output.get("data", {}).pop("application/vnd.jupyter.widget-view+json", None)
            if view:
                children = [state[ref.removeprefix("IPY_MODEL_")] for ref in state[view["model_id"]]["state"]["children"]]
                shown = [o for child in children for o in child["state"].get("outputs", [])]
                output["data"] = next(o["data"] for o in shown if "image/png" in o.get("data", {}))


def main(wanted):
    for name, notebook in NOTEBOOKS.items():
        if wanted and not any(notebook.startswith(w) for w in wanted):
            continue
        nb = nbformat.v4.new_notebook(cells=list(cells((HERE / name).read_text())))
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        ExecutePreprocessor(timeout=1200, store_widget_state=True).preprocess(nb, {"metadata": {"path": str(HERE)}})
        keep_images(nb)
        nbformat.write(nb, HERE / notebook)
        print(f"wrote {notebook}")


if __name__ == "__main__":
    main(sys.argv[1:])
