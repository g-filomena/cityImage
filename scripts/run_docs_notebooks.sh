#!/bin/bash
# Execute the docs notebooks in place, one after the other, against the Overpass instance of
# CITYIMAGE_OVERPASS_URL, which must be set (there is no default). No retries: a notebook that
# fails is logged and the next one runs.
# usage: CITYIMAGE_OVERPASS_URL=<url> scripts/run_docs_notebooks.sh <run dir> [notebook ...]
#        (notebook names without .ipynb)
set -u
if [ -z "${CITYIMAGE_OVERPASS_URL:-}" ]; then
  echo "set CITYIMAGE_OVERPASS_URL to the Overpass API the notebooks should use" >&2
  exit 2
fi
RUN=$1; shift
mkdir -p "$RUN/data" "$RUN/logs"
REPO=$(cd "$(dirname "$0")/.." && pwd)
PY=${PYTHON:-python}
NBS=${*:-NetworkCleaning Nodes_Paths_fromOSM Nodes_Paths_Local_Files Barriers Districts_fromOSM Districts_Sensitivity Districts_Local_Files Landmarks_fromOSM Landmarks_Local_Files Landmarks_3D_from_Rasters}
"$PY" -c "import cityImage, osmnx; print('cityImage', cityImage.__version__, cityImage.__file__, 'osmnx', osmnx.__version__)"
cd "$REPO/docs/notebooks" || exit 1
for nb in $NBS; do
  echo "=== $nb $(date +%T)"
  "$PY" "$REPO/scripts/run_docs_notebook.py" "$nb.ipynb" "$RUN/data" > "$RUN/logs/$nb.log" 2>&1
  tail -n 1 "$RUN/logs/$nb.log"
done
echo "=== ALL DONE $(date +%T)"
