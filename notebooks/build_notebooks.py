"""Build the notebooks from cells_01.py, cells_02.py, ... (so that their content is reviewable as plain text).

Run:  python3 build_notebooks.py 01        (writes and executes notebook 01; without a number, all of them)

04, 05, 06 and 07 need CIGALE, BAGPIPES and Prospector (with SPS_HOME set).

In a cells file, "# %% [markdown]" starts a text cell and "# %%" a code cell; text lines are plain Markdown inside triple quotes.
"""
import re
import sys
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

HERE = Path(__file__).resolve().parent
NOTEBOOKS = {"cells_01.py": "01_from_extinction_to_sed.ipynb", "cells_02.py": "02_fit_a_spectrum_with_jax.ipynb",
             "cells_03_geometry.py": "03_from_dust_columns_to_sed.ipynb", "cells_04.py": "04_use_in_cigale.ipynb",
             "cells_05.py": "05_use_in_bagpipes.ipynb", "cells_06.py": "06_use_in_prospector.ipynb",
             "cells_07.py": "07_ngc628_in_cigale.ipynb"}


def cells(source):
    """The notebook cells of one cells file."""
    for kind, body in re.findall(r"^# %%( \[markdown\])?\n(.*?)(?=^# %%|\Z)", source, flags=re.S | re.M):
        if kind:
            yield nbformat.v4.new_markdown_cell(re.fullmatch(r'\s*r?"""(.*)"""\s*', body, flags=re.S).group(1).strip())
        else:
            yield nbformat.v4.new_code_cell(body.strip())


# Runs before the notebook and is not saved: each slider plot is drawn once, at its starting values.  The real widgets can
# make the notebook runner hang, and GitHub shows only images anyway.  The sliders appear when a reader runs the cell.
DRAW_ONCE = """
import ipywidgets
def draw_once(function, **controls):
    function(**{name: control.value if hasattr(control, "value") else control[0] for name, control in controls.items()})
ipywidgets.interact = draw_once
"""


def main(wanted):
    for name, notebook in NOTEBOOKS.items():
        if wanted and not any(notebook.startswith(w) for w in wanted):
            continue
        nb = nbformat.v4.new_notebook(cells=list(cells((HERE / name).read_text())))
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nb.cells.insert(0, nbformat.v4.new_code_cell(DRAW_ONCE if name == "cells_01.py" else ""))
        ExecutePreprocessor(timeout=1200).preprocess(nb, {"metadata": {"path": str(HERE)}})
        del nb.cells[0]
        for cell in nb.cells:
            for item in [cell, *cell.get("outputs", [])]:
                if item.get("execution_count"):
                    item["execution_count"] -= 1  # the cell above is not saved
        nbformat.write(nb, HERE / notebook)
        print(f"wrote {notebook}")


if __name__ == "__main__":
    main(sys.argv[1:])
