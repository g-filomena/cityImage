#!/bin/bash
# Execute the docs notebooks in place, one after the other, against the Overpass of
# CITYIMAGE_OVERPASS_URL (default: gdsl1's local one, 127.0.0.1:12346). No retries: a notebook
# that fails is logged and the next one runs.
# usage: scripts/run_docs_notebooks.sh <run dir> [notebook ...]   (names without .ipynb)
# e.g. on gdsl1: scripts/run_docs_notebooks.sh ~/runs/cityImage/<date>_notebooks
set -u
RUN=$1; shift
mkdir -p "$RUN/data" "$RUN/logs"
REPO=$(cd "$(dirname "$0")/.." && pwd)
PY=${PYTHON:-python}
NBS=${*:-NetworkCleaning Nodes_Paths_fromOSM Nodes_Paths_Local_Files Barriers Districts_fromOSM Districts_Local_Files Landmarks_fromOSM Landmarks_Local_Files}
"$PY" -c "import cityImage, osmnx; print('cityImage', cityImage.__version__, cityImage.__file__, 'osmnx', osmnx.__version__)"
cd "$REPO/docs/notebooks" || exit 1
for nb in $NBS; do
  echo "=== $nb $(date +%T)"
  "$PY" "$REPO/scripts/run_docs_notebook.py" "$nb.ipynb" "$RUN/data" > "$RUN/logs/$nb.log" 2>&1
  tail -n 1 "$RUN/logs/$nb.log"
done
echo "=== ALL DONE $(date +%T)"
