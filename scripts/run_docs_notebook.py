"""Execute a docs notebook in place, with a hidden setup cell (Overpass endpoint, fonts).

usage: python scripts/run_docs_notebook.py <notebook.ipynb> <scratch_dir>

The setup cell points OSMnx at ``CITYIMAGE_OVERPASS_URL``, which must be set (there is no
default), and registers Liberation Serif as Times New Roman, which the cityImage plots ask for
and Linux lacks. A failing notebook is written to the scratch folder
and left unchanged in place. Run by ``scripts/run_docs_notebooks.sh``.
"""

import os
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

SETUP = """\
import osmnx as ox
import os
ox.settings.overpass_url = os.environ["CITYIMAGE_OVERPASS_URL"]
ox.settings.overpass_rate_limit = True
ox.settings.requests_timeout = 300
%matplotlib inline
import dataclasses, glob
import matplotlib.font_manager as fm
for _f in glob.glob('/usr/share/fonts/truetype/liberation2/LiberationSerif-*.ttf'):
    _e = fm.ttfFontProperty(fm.get_font(_f))
    fm.fontManager.ttflist.append(dataclasses.replace(_e, name='Times New Roman'))
"""


def main(notebook: str, scratch_dir: str) -> int:
    if not os.environ.get("CITYIMAGE_OVERPASS_URL"):
        print("set CITYIMAGE_OVERPASS_URL to the Overpass API the notebook should use")
        return 2
    # The environment may not be activated: point GDAL/PROJ at its data, as activation would.
    os.environ.setdefault("PROJ_DATA", os.path.join(sys.prefix, "share", "proj"))
    os.environ.setdefault("GDAL_DATA", os.path.join(sys.prefix, "share", "gdal"))
    path = Path(notebook).resolve()
    scratch = Path(scratch_dir)
    nb = nbformat.read(path, as_version=4)
    nb.cells.insert(0, nbformat.v4.new_code_cell(SETUP))
    client = NotebookClient(
        nb, timeout=14400, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}}
    )
    start = time.time()
    try:
        client.execute()
    except CellExecutionError as exc:
        nbformat.write(nb, scratch / f"{path.stem}_failed.ipynb")
        print(f"FAILED after {time.time() - start:.0f}s")
        print(str(exc)[-3000:])
        return 1
    nb.cells.pop(0)
    count = 0  # execution counts from 1, without the setup cell
    for cell in nb.cells:
        if cell.cell_type == "code":
            count += 1
            cell.execution_count = count
            for output in cell.get("outputs", []):
                if "execution_count" in output:
                    output["execution_count"] = count
    nbformat.write(nb, path)
    print(f"ok in {time.time() - start:.0f}s", path.stat().st_size // 1024, "KB")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))
