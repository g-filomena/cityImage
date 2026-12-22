"""Optional 3D sight-line generation utilities for cityImage.

This module keeps the cityImage 3D sight-line workflow out of the lightweight
core. The visibility test is closed-form (see :func:`_analytic_obstructions_3d`),
so the only heavy dependencies are Dask and psutil, used to batch the 2D
planimetric pre-filter; both are imported lazily by the functions that need them,
so importing :mod:`cityImage` or resolving its public API does not require the
``visibility3d`` extra to be installed.
"""

from __future__ import annotations

import concurrent.futures
import gc
import logging
import multiprocessing
import shutil
import tempfile
import time
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, MultiPolygon, Point, Polygon

from ._deprecation import module_getattr, warn_deprecated_argument
from .buildings import known_bases, known_heights
from .network_topology import consolidate_nodes

LOGGER = logging.getLogger(__name__)

_VISIBILITY3D_OPTIONAL_DEPENDENCIES = {
    "dask": "dask",
    "dask.diagnostics": "dask",
    "psutil": "psutil",
}


def _import_optional_dependency(import_name: str):
    """Import an optional visibility3d dependency with a clear error message."""
    try:
        return import_module(import_name)
    except ImportError as exc:
        package_name = _VISIBILITY3D_OPTIONAL_DEPENDENCIES.get(import_name, import_name)
        raise ImportError(
            "cityImage visibility3d functionality requires optional dependency "
            f"'{package_name}'. Install the 'visibility3d' extra with: "
            'python -m pip install -e ".[visibility3d]"'
        ) from exc


def _require_visibility3d_dependencies(*import_names: str) -> None:
    """Raise a clear error if required optional 3D dependencies are missing."""
    if not import_names:
        import_names = tuple(_VISIBILITY3D_OPTIONAL_DEPENDENCIES)

    missing = []
    for import_name in import_names:
        try:
            import_module(import_name)
        except ImportError:
            missing.append(_VISIBILITY3D_OPTIONAL_DEPENDENCIES.get(import_name, import_name))

    if missing:
        raise ImportError(
            "cityImage visibility3d functionality requires optional dependencies: "
            f"{', '.join(missing)}. Install the 'visibility3d' extra with: "
            'python -m pip install -e ".[visibility3d]"'
        )


def _show_progress_logs() -> None:
    """Show this module's INFO records, which ``verbose=True`` asks for.

    The logger is set to INFO. When no handler up the logger hierarchy would show its records (the
    caller has not configured logging), a console handler is added to it, once.
    """
    LOGGER.setLevel(logging.INFO)
    if not LOGGER.hasHandlers():
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        LOGGER.addHandler(handler)


class _ProgressLogger:
    """Progress and timing for :func:`compute_3d_sight_lines`, logged at INFO, in one place.

    Holds the run's start time and chunk count so callers do not thread them through.
    When ``enabled`` is ``False`` every reporting method is a no-op (``step`` still times
    the block but logs nothing), so the compute path is silent unless the caller opts in
    via ``compute_3d_sight_lines(..., verbose=True)``. ``format_wall_time`` stays static and
    usable without an instance; ``chunk`` and ``total`` report against the run start.
    """

    BAR_WIDTH = 24

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.total_start = time.perf_counter()
        self.n_chunks = 0
        self._logged_bar_step = -1

    @staticmethod
    def format_wall_time(seconds: float) -> str:
        """Format a duration in seconds as a compact h/m/s string."""
        if seconds >= 3600:
            return f"{int(seconds // 3600)}h {int((seconds % 3600) // 60)}m {int(seconds % 60)}s"
        if seconds >= 60:
            return f"{int(seconds // 60)}m {seconds % 60:.1f}s"
        return f"{seconds:.1f}s"

    @contextmanager
    def step(self, label):
        """Time a one-off step, then (when enabled) log its wall time."""
        start = time.perf_counter()
        yield
        if not self.enabled:
            return
        elapsed = self.format_wall_time(time.perf_counter() - start)
        LOGGER.info("%s [%s]", label, elapsed)

    def chunk(self, done, n_lines, n_records, t_2d, t_3d):
        """Log the chunk loop's progress: progress bar, times, ETA.

        A line is logged only when the bar advances a step, and for the last chunk, so a run of
        hundreds of chunks logs at most ``BAR_WIDTH + 1`` lines.
        """
        if not self.enabled:
            return
        elapsed = time.perf_counter() - self.total_start
        width = self.BAR_WIDTH
        filled = int(width * done / self.n_chunks) if self.n_chunks else 0
        last = bool(self.n_chunks) and done >= self.n_chunks
        if filled == self._logged_bar_step and not last:
            return
        self._logged_bar_step = filled
        bar = "#" * filled + "-" * (width - filled)
        eta = ""
        if 0 < done < self.n_chunks:
            eta = f" ETA {self.format_wall_time(elapsed / done * (self.n_chunks - done))}"
        line = (
            f"chunk {done:>3}/{self.n_chunks} [{bar}] {n_lines:>8,} lines  "
            f"2d {t_2d:4.0f}s 3d {t_3d:4.0f}s -> {n_records:>6,} sight lines  "
            f"| elapsed {self.format_wall_time(elapsed)}{eta}"
        )
        LOGGER.info(line)

    def total(self):
        """Log the total wall time since the run started."""
        if not self.enabled:
            return
        elapsed = self.format_wall_time(time.perf_counter() - self.total_start)
        LOGGER.info("compute_3d_sight_lines total wall time: %s", elapsed)


# The most candidate sight lines in a chunk: each chunk is one task of a worker.
_SIGHT_LINES_CHUNK_SIZE = 500000


def compute_3d_sight_lines(
    nodes_gdf: gpd.GeoDataFrame,
    target_buildings_gdf: gpd.GeoDataFrame,
    obstructions_buildings_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame | None = None,
    city_name: str | None = None,
    distance_along: float = 10,
    min_observer_target_distance: float = 300,
    max_observer_target_distance: float | None = None,
    observer_height: float = 1.6,
    sight_lines_chunk_size: int | None = None,
    consolidate: bool | None = None,
    consolidate_tolerance: float | None = None,
    num_workers: int = 20,
    verbose: bool = False,
    tmp_dir: str | Path | None = None,
    min_target_height: float = 5.0,
):
    """Compute visible 3D sight lines between observer nodes and target buildings.

    The workflow samples target points along building roofs, generates candidate
    observer-target lines, removes lines that are too short, filters 2D
    obstructions, and resolves the remaining candidates with a closed-form
    (analytic) 3D visibility test against the vertical-extrusion obstructions.
    Large candidate sets are processed in chunks and written temporarily to
    GeoPackage files before being merged.

    Building ``height`` is treated as above-ground and added to ``base`` (terrain
    elevation, 0 when missing) to obtain the absolute roof elevation used for both
    targets and occluders; node ``z`` must be on the same vertical datum as ``base``.
    Heights are read through ``known_heights``: a building without one is neither a
    target nor an obstruction.

    The run time grows with the candidate lines, observers times target points: on the centre
    of Boston the exact 3D test takes about 50 s per chunk of half a million lines, in each
    worker. ``max_observer_target_distance`` and a longer ``distance_along`` shorten it, but
    change the result: the first drops the long views, which are those of the tallest
    buildings, the landmarks seen from afar; the second drops target points, and with them the
    buildings seen from one side only. The defaults keep every view.

    Parameters
    ----------
    nodes_gdf : geopandas.GeoDataFrame
        Observer nodes. Required columns are ``geometry``, ``x``, ``y`` and
        ``nodeID``; ``z`` (observer elevation) is optional. Without elevations (no
        ``z`` column, or every value missing) observers stand at 0, the ground of a
        building without a ``base``; where some nodes have one, the nodes without are
        left out.
    target_buildings_gdf : geopandas.GeoDataFrame
        Buildings to use as visibility targets. Required columns are
        ``buildingID``, ``geometry``, ``height``, and optionally ``base``. Only the
        buildings at least ``min_target_height`` tall are targets.
    obstructions_buildings_gdf : geopandas.GeoDataFrame
        Buildings to use as possible obstructions. Required columns are
        ``buildingID``, ``geometry``, ``height``, and optionally ``base``.
    edges_gdf, city_name, sight_lines_chunk_size, consolidate, consolidate_tolerance
        Deprecated, removed in cityImage 4.0; until then they work as before, with a
        ``FutureWarning``. ``consolidate`` merged the observers within
        ``consolidate_tolerance`` (with the ``edges_gdf``), ``city_name`` prefixed the temporary
        files, ``sight_lines_chunk_size`` capped the candidate lines of a chunk (500000).
    distance_along : float, default 10
        Sampling distance along target-building roof edges: a roof vertex becomes a target point
        each time the outline has run this far since the last one (at least one point per
        building). Sparser sampling misses buildings seen from one side only: on Boston's centre,
        200 m left 326 of 1408 buildings unreached that 20 m reached, and 20 m left 39 that
        10 m reached. The run time grows with the number of target points.
    min_observer_target_distance : float, default 300
        Minimum 2D distance allowed between observer and target.
    max_observer_target_distance : float or None, default None
        Maximum 2D distance allowed between observer and target. When set, candidate
        observer-target pairs are generated with a KD-tree radius query, so only near
        pairs are ever materialised (rather than the full observer x target cartesian
        product). Sight lines longer than this are never considered: in a dense city
        they are dominated by the (rare, mostly obstructed) long lines that account for
        the bulk of the 2D-obstruction cost. ``None`` reproduces the historical
        unbounded behaviour.
    observer_height : float, default 1.6
        Eye height of the observer above the ground, in metres. The sight line starts
        at node ``z`` plus this height.
    num_workers : int, default 20
        Number of processes computing chunks in parallel, each single-threaded; the result is the
        same whatever their number. With 1, or a single chunk, the chunks run in this process and
        the 2D obstruction check uses this many Dask threads. Each process holds its own copy of
        the targets, obstructions and observers: lower ``num_workers`` when memory is short. The
        processes start from a fork server or are spawned, so they import the calling script
        again: a script (not a notebook) must call this function under
        ``if __name__ == "__main__":``, as Python's ``multiprocessing`` requires.
    verbose : bool, default False
        When ``True``, progress is logged at INFO on the ``cityImage.visibility3d`` logger, and
        shown: a bar with per-step 2D/3D times and an ETA each time the bar advances, plus step
        and total wall times. The logger is set to INFO, and prints to the console when logging
        is not configured. When ``False`` (the default) the compute path is silent.
    tmp_dir : str or Path, optional
        Folder in which the per-chunk GeoPackages are written, inside a temporary subfolder
        removed once they are merged (or on error). A city-scale run can write tens of GB there.
        Defaults to the working directory.
    min_target_height : float, default 5.0
        Minimum height, in metres, of a target building. Every building with a height
        is an obstruction, whatever its height.

    Returns
    -------
    geopandas.GeoDataFrame
        Visible 3D sight lines: ``nodeID``, ``buildingID``, the target's ``height`` and
        ``base``, ``length`` and the line from the observer's eye to the roof point. With no
        visible line, an empty frame with the same columns, in the obstructions' CRS.
    """
    for name, value in (
        ("edges_gdf", edges_gdf),
        ("city_name", city_name),
        ("sight_lines_chunk_size", sight_lines_chunk_size),
        ("consolidate", consolidate),
        ("consolidate_tolerance", consolidate_tolerance),
    ):
        if value is not None:
            warn_deprecated_argument("compute_3d_sight_lines", name)
    city_name = city_name or "cityImage"
    sight_lines_chunk_size = sight_lines_chunk_size or _SIGHT_LINES_CHUNK_SIZE
    consolidate = bool(consolidate)
    consolidate_tolerance = consolidate_tolerance or 0.0

    # The 3D visibility test is closed-form (see _analytic_obstructions_3d); only the
    # 2D batching stack (dask + psutil) is required.
    _require_visibility3d_dependencies("dask", "psutil")
    if verbose:
        _show_progress_logs()
    progress = _ProgressLogger(enabled=verbose)

    # Step 0: Prepare data
    with progress.step(" 00 - Preparing observers, targets and obstructions"):
        observers, targets, obstructions_gdf = _prepare_3d_sight_lines(
            nodes_gdf,
            target_buildings_gdf,
            obstructions_buildings_gdf,
            distance_along=distance_along,
            observer_height=observer_height,
            min_target_height=min_target_height,
            consolidate=consolidate,
            consolidate_tolerance=consolidate_tolerance,
            edges_gdf=edges_gdf,
        )

    num_observers = len(observers)
    num_targets = len(targets)
    # With a distance cap, a typical observer only pairs with the fraction of targets
    # inside the cap radius, so far fewer candidate lines are generated per observer.
    # Estimate that fraction from the target footprint area to size chunks realistically
    # (an uncapped run keeps the historical estimate of "every observer x every target").
    est_pairs_per_observer = num_targets
    if max_observer_target_distance is not None and num_targets:
        target_xy_all = _points_xy(targets["target_geo"])
        span_x = float(np.ptp(target_xy_all[:, 0])) or 1.0
        span_y = float(np.ptp(target_xy_all[:, 1])) or 1.0
        cap_fraction = min(1.0, np.pi * max_observer_target_distance**2 / (span_x * span_y))
        est_pairs_per_observer = max(1, int(num_targets * cap_fraction))
    projected_nr_sight_lines = num_observers * est_pairs_per_observer
    obstructions_sindex = obstructions_gdf.sindex  # GeoPandas SpatialIndex wrapper
    # Footprint polygons + roof heights for the closed-form 3D visibility test (the
    # obstruction buildings are vertical extrusions, so no ray tracing is needed).
    occluders = _AnalyticOccluders(obstructions_gdf)

    if projected_nr_sight_lines <= sight_lines_chunk_size:
        observer_chunks = [observers]
    else:
        observers_per_chunk = max(1, sight_lines_chunk_size // est_pairs_per_observer)
        num_chunks = int(np.ceil(num_observers / observers_per_chunk))
        # Split by row position and index back with .iloc so each chunk stays a GeoDataFrame.
        # np.array_split(observers, ...) would coerce the frame to bare ndarrays, which later
        # break in _filter_distance (chunk.drop(columns="geometry")).
        observer_chunks = [
            observers.iloc[positions]
            for positions in np.array_split(np.arange(num_observers), num_chunks)
        ]

    # Chunks are written to a private temporary folder, removed once they are merged (or on
    # error), so nothing is left behind.
    chunk_dir = Path(
        tempfile.mkdtemp(
            prefix=f"{city_name}_sight_lines_",
            dir=Path(tmp_dir) if tmp_dir is not None else Path.cwd(),
        )
    )
    context = {
        "targets": targets,
        "obstructions_gdf": obstructions_gdf,
        "obstructions_sindex": obstructions_sindex,
        "occluders": occluders,
        "nodes_gdf": nodes_gdf,
        "min_distance": min_observer_target_distance,
        "max_distance": max_observer_target_distance,
        "consolidate": consolidate,
        "observer_height": observer_height,
    }
    try:
        progress.n_chunks = len(observer_chunks)
        chunk_files = [
            chunk_dir / f"{city_name}_chunk_sight_lines_{n}.gpkg"
            for n in range(len(observer_chunks))
        ]
        if num_workers > 1 and len(observer_chunks) > 1:
            results = _chunks_in_processes(
                observer_chunks, chunk_files, context, num_workers, progress
            )
        else:
            context["threads"] = num_workers
            results = {}
            for n, chunk in enumerate(observer_chunks):
                results[n] = _write_chunk(chunk, chunk_files[n], context)
                progress.chunk(n + 1, *results[n][1:])
        # In chunk order, whatever order they finished in, so the result does not depend on it.
        out_files = [results[n][0] for n in sorted(results) if results[n][0] is not None]
        tmp_sight_lines = _no_sight_lines(obstructions_gdf.crs)
        if out_files:
            with progress.step(" -- Merging chunk files"):
                tmp_sight_lines = _merge_gpkg_chunks_to_gdf(out_files, "matchesIDs")
                tmp_sight_lines = tmp_sight_lines.drop(["visible"], axis=1, errors="ignore")
        else:
            LOGGER.info("No visible sight-lines")
            progress.total()
            return tmp_sight_lines

        if consolidate:
            with progress.step(" 04 - Final check"):
                sight_lines = _last_check(
                    tmp_sight_lines,
                    obstructions_gdf,
                    obstructions_sindex,
                    occluders,
                    nodes_gdf,
                    progress,
                    num_workers=num_workers,
                    observer_height=observer_height,
                )
        else:
            sight_lines = tmp_sight_lines

        progress.total()
        return sight_lines
    finally:
        shutil.rmtree(chunk_dir, ignore_errors=True)


def _no_sight_lines(crs):
    """An empty result, with the columns and dtypes of a result that has sight lines."""
    columns = {
        "nodeID": pd.Series(dtype="int64"),
        "buildingID": pd.Series(dtype="int64"),
        "height": pd.Series(dtype="float64"),
        "base": pd.Series(dtype="float64"),
        "length": pd.Series(dtype="float64"),
    }
    return gpd.GeoDataFrame(columns, geometry=gpd.GeoSeries([], crs=crs), crs=crs)


def _chunk_sight_lines(chunk, context):
    """The visible sight lines from one chunk of observers: the candidates within the distance
    band, their 2D obstruction split, and the analytic 3D test of the 2D-obstructed ones.

    Returns
    -------
    tuple
        The visible lines (None when there are none), the number of candidates, and the 2D and
        3D times in seconds.
    """
    potential_sight_lines = _filter_distance(
        chunk, context["targets"], context["min_distance"], context["max_distance"]
    )
    n_lines = len(potential_sight_lines)
    if potential_sight_lines.empty:
        return None, 0, 0.0, 0.0

    visibles = []
    t0 = time.perf_counter()
    visible_2d, obstructed_2d = _obstructions_2d(
        potential_sight_lines,
        context["obstructions_gdf"],
        context["obstructions_sindex"],
        num_workers=context["threads"],
    )
    t_2d = time.perf_counter() - t0
    if not visible_2d.empty:
        visibles.append(visible_2d)

    t0 = time.perf_counter()
    if not obstructed_2d.empty:
        import shapely

        # Vectorised 3D segment construction (observer/target are 3D Points).
        observer_xyz = shapely.get_coordinates(
            np.asarray(obstructed_2d["observer_geo"], dtype=object), include_z=True
        )
        target_xyz = shapely.get_coordinates(
            np.asarray(obstructed_2d["target_geo"], dtype=object), include_z=True
        )
        obstructed_2d["geometry"] = shapely.linestrings(
            np.stack([observer_xyz, target_xyz], axis=1)
        )
        visible_3d = _analytic_obstructions_3d(obstructed_2d, context["occluders"], "matchesIDs")
        if not visible_3d.empty:
            visibles.append(visible_3d)
    t_3d = time.perf_counter() - t0

    if not visibles:
        return None, n_lines, t_2d, t_3d
    visibles = [
        df.drop(columns=[c for c in ("visible", "z") if c in df.columns]) for df in visibles
    ]
    sight_lines = _finalize_sight_lines(
        pd.concat(visibles, ignore_index=True),
        context["nodes_gdf"],
        context["consolidate"],
        context["observer_height"],
    )
    return sight_lines, n_lines, t_2d, t_3d


def _write_chunk(chunk, chunk_file, context):
    """Computes one chunk and writes its visible lines to ``chunk_file``.

    Returns
    -------
    tuple
        The file (None when no line is visible), the number of candidates and of visible lines,
        and the 2D and 3D times.
    """
    sight_lines, n_lines, t_2d, t_3d = _chunk_sight_lines(chunk, context)
    if sight_lines is None:
        return None, n_lines, 0, t_2d, t_3d
    sight_lines.to_file(chunk_file)
    n_records = len(sight_lines)
    del sight_lines
    gc.collect()
    return chunk_file, n_lines, n_records, t_2d, t_3d


# The shared inputs of a worker process, set once by _init_chunk_worker.
_WORKER_CONTEXT = None


def _init_chunk_worker(context):
    """Builds a worker's spatial index and occluders, which are not sent between processes."""
    global _WORKER_CONTEXT
    context = dict(context)
    context["obstructions_sindex"] = context["obstructions_gdf"].sindex
    context["occluders"] = _AnalyticOccluders(context["obstructions_gdf"])
    _WORKER_CONTEXT = context


def _run_chunk(n, chunk, chunk_file):
    return n, _write_chunk(chunk, chunk_file, _WORKER_CONTEXT)


def _chunks_in_processes(observer_chunks, chunk_files, context, num_workers, progress):
    """Computes the chunks in ``num_workers`` processes, one chunk each at a time.

    The chunks are independent and each runs its 2D split single-threaded, so the processes do
    not contend for the interpreter lock as threads would. Each worker receives the inputs once
    and builds its own index and occluders. Workers start from a fork server where there is one,
    otherwise they spawn: never forked from this process, whose threads (Dask's, the caller's)
    could leave a forked child waiting on a lock no thread will release.
    """
    methods = multiprocessing.get_all_start_methods()
    method = "forkserver" if "forkserver" in methods else "spawn"
    shipped = {k: v for k, v in context.items() if k not in ("obstructions_sindex", "occluders")}
    shipped["threads"] = 1
    results = {}
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=multiprocessing.get_context(method),
        initializer=_init_chunk_worker,
        initargs=(shipped,),
    ) as pool:
        futures = [
            pool.submit(_run_chunk, n, chunk, chunk_files[n])
            for n, chunk in enumerate(observer_chunks)
        ]
        for done, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            n, result = future.result()
            results[n] = result
            progress.chunk(done, *result[1:])
    return results


## Preparation ###########################
def _prepare_3d_sight_lines(
    nodes_gdf,
    target_buildings_gdf,
    obstructions_gdf,
    distance_along=10,
    observer_height=1.6,
    min_target_height=5.0,
    consolidate=False,
    consolidate_tolerance=0.0,
    edges_gdf=None,
):
    """Prepare observers, target points, and obstruction geometries.

    Parameters
    ----------
    nodes_gdf : geopandas.GeoDataFrame
        Observer nodes with ``geometry``, ``x``, ``y``, ``nodeID``; ``z`` is
        optional (see ``_observer_z``).
    target_buildings_gdf : geopandas.GeoDataFrame
        Target buildings with ``buildingID``, ``geometry``, ``height``, and
        optionally ``base``.
    obstructions_gdf : geopandas.GeoDataFrame
        Buildings considered as potential obstructions.
    distance_along : float, default 10
        Sampling distance along target-building roof edges.
    observer_height : float, default 1.6
        Eye height above node ``z``, in metres.
    min_target_height : float, default 5.0
        Minimum height, in metres, of a target building.
    consolidate : bool, default False
        Whether to consolidate observer nodes.
    consolidate_tolerance : float, default 0.0
        Tolerance used for observer consolidation.
    edges_gdf : geopandas.GeoDataFrame or None, default None
        Network edges required when observer consolidation is enabled.

    Returns
    -------
    tuple
        ``(observer_points_gdf, target_points, obstructions_gdf)`` prepared for
        3D sight-line generation.
    """

    # assign() returns a copy, so the caller's frame is never mutated.
    nodes_gdf = nodes_gdf.assign(z=_observer_z(nodes_gdf))
    unknown = nodes_gdf["z"].isna()
    if unknown.any():
        LOGGER.info("Left out %d observer node(s) without an elevation (z)", int(unknown.sum()))
    nodes_gdf = nodes_gdf.loc[~unknown, ["geometry", "x", "y", "nodeID", "z"]].copy()
    nodes_gdf["geometry"] = _observer_eyes(nodes_gdf, observer_height)

    target_buildings_gdf = _prepare_buildings_gdf(target_buildings_gdf)
    obstructions_gdf = _prepare_buildings_gdf(obstructions_gdf)
    _warn_on_elevation_mismatch(nodes_gdf["z"], obstructions_gdf["base"])
    target_buildings_gdf = target_buildings_gdf[target_buildings_gdf["height"] >= min_target_height]
    target_points = _prepare_targets(target_buildings_gdf, distance_along)
    target_points = target_points.drop("geometry", axis=1)

    if consolidate:
        observer_points_gdf = consolidate_nodes(
            nodes_gdf, edges_gdf, consolidate_edges_too=False, tolerance=consolidate_tolerance
        )
    else:
        observer_points_gdf = nodes_gdf.copy()

    target_points = target_points.set_geometry("target_geo", crs=nodes_gdf.crs)
    observer_points_gdf["observer_geo"] = observer_points_gdf["geometry"]
    observer_points_gdf = observer_points_gdf.drop(["x", "y", "z"], axis=1)

    # The analytic 3D test works directly on footprints + roof elevations, so no 3D solids are
    # built; each obstruction is its footprint without courtyards (holes), every part of it.
    obstructions_gdf["geometry"] = obstructions_gdf["geometry"].apply(_filled_footprint)

    return observer_points_gdf, target_points, obstructions_gdf


def _filled_footprint(geometry):
    """A Polygon or MultiPolygon footprint without its holes."""
    if isinstance(geometry, MultiPolygon):
        return MultiPolygon([Polygon(part.exterior) for part in geometry.geoms])
    return Polygon(geometry.exterior)


def _observer_z(nodes_gdf):
    """Node elevations (``z``) as given, NaN where unknown; 0 for every node when none has one
    (no ``z`` column, or every value missing), the ground level of a building without a ``base``.
    """
    if "z" in nodes_gdf.columns:
        z = pd.to_numeric(nodes_gdf["z"], errors="coerce").astype(float)
        if z.notna().any():
            return z
    return pd.Series(0.0, index=nodes_gdf.index)


def _observer_eyes(nodes_gdf, observer_height):
    """Return 3D observer points at node ``z`` (see ``_observer_z``) plus ``observer_height``."""
    z = _observer_z(nodes_gdf)
    return gpd.points_from_xy(
        nodes_gdf.geometry.x, nodes_gdf.geometry.y, z + observer_height, crs=nodes_gdf.crs
    )


def _warn_on_elevation_mismatch(node_z, building_base):
    """Warn when the observers stand on terrain and the buildings do not, or the reverse.

    Roofs are ``base + height`` and eyes ``z + observer_height``: with elevations on one side
    only, the two are measured from different grounds and the sight lines are wrong.
    """
    nodes_on_terrain = bool((node_z != 0.0).any())
    buildings_on_terrain = bool((building_base != 0.0).any())
    if nodes_on_terrain != buildings_on_terrain:
        with_elevations = "nodes" if nodes_on_terrain else "buildings"
        without = "buildings (base)" if nodes_on_terrain else "nodes (z)"
        LOGGER.warning(
            "The %s have elevations but the %s do not: observers and roofs are measured "
            "from different grounds",
            with_elevations,
            without,
        )


def _prepare_buildings_gdf(buildings_gdf):
    """Clean and standardize a building GeoDataFrame for 3D processing.

    Parameters
    ----------
    buildings_gdf : geopandas.GeoDataFrame
        Building footprints with ``buildingID``, ``geometry``, ``height``, and
        optionally ``base``.

    Returns
    -------
    geopandas.GeoDataFrame
        Building table indexed by ``buildingID`` with the buildings that have a height
        (see ``known_heights``), and ``base`` 0 where missing.
    """
    # A copy first, so the base default below stays out of the caller's frame.
    buildings_gdf = buildings_gdf.copy()
    if "base" not in buildings_gdf.columns:
        buildings_gdf["base"] = 0.0
    buildings_gdf["base"] = known_bases(buildings_gdf["base"])
    # A building without a height (missing, unreadable or not above zero) is never an obstruction.
    heights = known_heights(buildings_gdf["height"]) if "height" in buildings_gdf.columns else None
    if heights is None or heights.isna().all():
        raise ValueError("3D sight lines need building heights: no building has one")
    buildings_gdf["height"] = heights
    buildings_gdf = buildings_gdf[buildings_gdf["height"].notna()]
    buildings_gdf = buildings_gdf[["buildingID", "geometry", "height", "base"]].copy()
    buildings_gdf.index = buildings_gdf.buildingID
    buildings_gdf.index.name = None
    return buildings_gdf


def _prepare_targets(target_buildings_gdf, distance_along):
    """Generate 3D target points along target-building roof perimeters.

    Parameters
    ----------
    target_buildings_gdf : geopandas.GeoDataFrame
        Target buildings with ``geometry``, ``height``, and ``base`` columns.
    distance_along : float
        Sampling distance along each roof perimeter.

    Returns
    -------
    geopandas.GeoDataFrame
        Exploded target-point table with a ``target_geo`` geometry column.
    """

    target_buildings = target_buildings_gdf.copy()
    target_buildings["geometry"] = target_buildings_gdf["geometry"].apply(
        lambda geom: (
            geom
            if isinstance(geom, Polygon)
            else geom.convex_hull
            if geom.is_valid
            else geom.buffer(0)
        )
    )

    def extrude_roof(geometry, base, height):
        if isinstance(geometry, Polygon):
            return add_height_to_line(geometry.exterior, base, height)
        elif isinstance(geometry, MultiPolygon):
            return LineString(
                [
                    point
                    for poly in geometry.geoms
                    for point in add_height_to_line(poly.exterior, base, height).coords
                ]
            )

    def add_height_to_line(exterior, base, height):
        # Absolute roof elevation = terrain base + above-ground height.
        return LineString([(coord[0], coord[1], height + base) for coord in exterior.coords])

    # create the roof
    building_tops = target_buildings.apply(
        lambda row: extrude_roof(row.geometry, row.base, row.height), axis=1
    )
    target_buildings["target_geo"] = [
        _downsample_coords(line, distance_along) for line in building_tops
    ]

    # 3. explode into individual vertices → Points
    target_points = target_buildings.explode("target_geo", ignore_index=True)
    target_points["target_geo"] = target_points["target_geo"].apply(Point)
    return target_points


def _downsample_coords(line, distance_along):
    """Sample representative coordinates along a LineString.

    Parameters
    ----------
    line : shapely.geometry.LineString
        Source line geometry.
    distance_along : float
        Minimum accumulated distance between selected coordinates.

    Returns
    -------
    list[tuple]
        Coordinates sampled along the line. If no coordinate reaches the
        requested spacing, the coordinate closest to the line midpoint is
        returned.
    """
    coords = np.array(line.coords)
    if coords.shape[0] == 0:
        return []
    selected, dist = [], 0.0
    for i in range(1, len(coords)):
        seg_len = np.linalg.norm(coords[i] - coords[i - 1])
        dist += seg_len
        if dist >= distance_along:
            selected.append(tuple(coords[i]))
            dist = 0.0
    if not selected:
        mid = np.array(line.interpolate(line.length / 2.0).coords[0])
        dists = np.linalg.norm(coords - mid, axis=1)
        selected = [tuple(coords[np.argmin(dists)])]
    return selected


def _merge_gpkg_chunks_to_gdf(out_files, potential_obstructions_column):
    """Merge temporary GeoPackage sight-line chunks.

    Parameters
    ----------
    out_files : sequence of path-like
        GeoPackage chunk files written by ``compute_3d_sight_lines``.
    potential_obstructions_column : str
        Kept for API compatibility with the chunking workflow.

    Returns
    -------
    geopandas.GeoDataFrame
        Combined sight-line chunks.
    """

    # Read each chunk one at a time and append to a list, then concat all together
    gdfs = []
    for f in out_files:
        gdfs.append(gpd.read_file(f))
    final_gdf = pd.concat(gdfs, ignore_index=True)
    return final_gdf


def _points_xy(point_series):
    """Vectorised 2D coordinates (dropping z) for a series/array of shapely Points."""
    import shapely

    return shapely.get_coordinates(np.asarray(point_series, dtype=object))


## Step 0 ###########################
def _filter_distance(
    chunk, targets, min_observer_target_distance, max_observer_target_distance=None
):
    """
    Filters potential observer-target pairs by distance and generates sight line geometries.

    Parameters
    ----------
    chunk : GeoDataFrame
        Observer points (usually a subset/chunk of all observers).
    targets : GeoDataFrame
        Target points to be paired with observers.
    min_observer_target_distance : float
        Minimum allowed 2D distance between observer and target (in CRS units).
    max_observer_target_distance : float or None, default None
        Maximum allowed 2D distance between observer and target (in CRS units). When
        set, candidate pairs are found with a spatial-index radius query so only pairs
        within the cap are ever materialised; ``None`` keeps every pair beyond the minimum
        (the full cartesian product), reproducing the historical behaviour.

    Returns
    -------
    potential_lines : GeoDataFrame
        GeoDataFrame of observer-target pairs meeting the distance thresholds,
        with new 'geometry' (LineString) and coordinate columns.
    """

    import shapely

    # Vectorised 2D coordinates (drops z) — one small array per side, never per pair.
    observer_attrs = chunk.drop(columns="geometry")
    observer_xy = _points_xy(observer_attrs["observer_geo"])
    target_xy = _points_xy(targets["target_geo"])

    min_sq = float(min_observer_target_distance) ** 2

    if max_observer_target_distance is not None:
        # Spatial-index radius query: only pairs within the cap are enumerated, so we never
        # materialise the observer x target cartesian product (the source of both the
        # runtime blow-up on long lines and the memory pressure on large cities).
        target_tree = shapely.STRtree(shapely.points(target_xy))
        observer_pos, target_pos = target_tree.query(
            shapely.points(observer_xy),
            predicate="dwithin",
            distance=float(max_observer_target_distance),
        )
        delta = observer_xy[observer_pos] - target_xy[target_pos]
        keep = (delta * delta).sum(axis=1) >= min_sq
        observer_pos, target_pos = observer_pos[keep], target_pos[keep]
        # Observer-major order, as in the uncapped branch below.
        order = np.lexsort((target_pos, observer_pos))
        observer_pos, target_pos = observer_pos[order], target_pos[order]
    else:
        # The distance filter runs on coordinate arrays: only the pairs it keeps get their
        # attribute columns (a cross merge would copy them, Points included, for every pair).
        dx = observer_xy[:, 0][:, None] - target_xy[None, :, 0]
        dy = observer_xy[:, 1][:, None] - target_xy[None, :, 1]
        keep = (dx * dx + dy * dy) >= min_sq
        observer_pos, target_pos = np.nonzero(keep)

    # Materialise only the surviving pairs, by row position (fast .take, no merge).
    left = observer_attrs.take(observer_pos).reset_index(drop=True)
    right = pd.DataFrame(targets).take(target_pos).reset_index(drop=True)
    potential_lines = pd.concat([left, right], axis=1)

    # Vectorised 2D line construction for the planimetric obstruction check.
    segments = (
        np.stack([observer_xy[observer_pos], target_xy[target_pos]], axis=1)
        if len(observer_pos)
        else np.empty((0, 2, 2))
    )
    potential_lines["geometry"] = shapely.linestrings(segments)

    return potential_lines


## Step 1 ###########################
def _obstructions_2d(potential_sight_lines, obstructions_gdf, obstructions_sindex, num_workers=20):
    """Split candidate sight lines by 2D planimetric obstruction status.

    Parameters
    ----------
    potential_sight_lines : geopandas.GeoDataFrame
        Candidate sight lines with 2D line geometry.
    obstructions_gdf : geopandas.GeoDataFrame
        Obstruction geometries with a ``buildingID`` column.
    obstructions_sindex : geopandas.sindex.SpatialIndex
        Spatial index built from ``obstructions_gdf``.
    num_workers : int, default 20
        Number of worker threads used by Dask.

    Returns
    -------
    tuple[geopandas.GeoDataFrame, geopandas.GeoDataFrame]
        Visible lines and lines that require 3D obstruction testing.
    """

    _require_visibility3d_dependencies("dask", "psutil")
    dask = _import_optional_dependency("dask")

    potential_sight_lines = potential_sight_lines.copy()
    sub_chunks = _define_batches(potential_sight_lines)
    tasks = [
        dask.delayed(_find_obstructions_2d)(sub_chunk, obstructions_gdf, obstructions_sindex)
        for sub_chunk in sub_chunks
    ]
    results = dask.compute(*tasks, scheduler="threads", num_workers=num_workers)

    visibles = [r[0] for r in results]
    potentially_obstructeds = [r[1] for r in results]
    visible = pd.concat(visibles, ignore_index=True)
    potentially_obstructed = pd.concat(potentially_obstructeds, ignore_index=True)
    return visible, potentially_obstructed


def _define_batches(
    potential_sight_lines, min_size=50, max_size=25_000, mem_fraction=0.1, row_weight_bytes=10_000
):
    """
    Splits a GeoDataFrame of sight lines into memory-aware batches for efficient parallel processing.

    Batch size is based on available system memory and estimated row weight.

    Parameters
    ----------
    potential_sight_lines : GeoDataFrame
        Data to be divided into batches.
    min_size : int, optional
        Minimum number of rows per batch (default: 50).
    max_size : int, optional
        Maximum number of rows per batch (default: 25,000). The previous 2,000 cap was
        always binding (the memory estimate is very conservative), which fragmented the
        2D check into thousands of tiny Dask tasks whose scheduling overhead dominated.
    mem_fraction : float, optional
        Fraction of available system memory to use for each batch (default: 0.1).
    row_weight_bytes : int, optional
        Estimated memory usage per row, in bytes (default: 10,000).

    Yields
    ------
    GeoDataFrame
        The next batch of rows.
    """

    psutil = _import_optional_dependency("psutil")
    available_mem = psutil.virtual_memory().available
    rows_per_batch = int(available_mem * mem_fraction / row_weight_bytes)
    rows_per_batch = max(min_size, min(rows_per_batch, max_size))
    n = len(potential_sight_lines)
    for start in range(0, n, rows_per_batch):
        yield potential_sight_lines.iloc[start : start + rows_per_batch]


def _obstruction_candidates_slice(
    endpoint_xyz, obstructions_sindex, bounds, tops, poly_ids, piece_length=200.0
):
    """Candidate obstruction building IDs per sight line, for one slice of lines.

    A fully vectorised bounding-box broad phase: for each line we keep the buildings whose
    bounding box the line segment actually enters (a Liang–Barsky slab clip) and whose
    extruded top rises above the sight line over that entry interval. Every other
    bounding-box overlap is dropped because it provably cannot block the line. This prunes
    each line's thousands of bounding-box overlaps down to the few tens of buildings along
    its corridor. The result is a *superset* of the true footprint crossers; the exact
    crossing-and-height decision is made analytically in :func:`_analytic_obstructions_3d`.

    Parameters
    ----------
    endpoint_xyz : numpy.ndarray, shape (n_lines, 2, 3)
        Observer/target endpoints (x, y, z) for the slice's lines.
    obstructions_sindex : geopandas.sindex.SpatialIndex
        Spatial index over the obstruction geometries.
    bounds : numpy.ndarray, shape (n_obstructions, 4)
        ``[minx, miny, maxx, maxy]`` per obstruction (cached).
    tops : numpy.ndarray, shape (n_obstructions,)
        ``height + base`` per obstruction (cached).
    poly_ids : numpy.ndarray
        ``buildingID`` per obstruction (positional order of the index).
    piece_length : float, default 200
        Longest piece of a line whose bounding box queries the index. It changes the time,
        not the candidates.

    Returns
    -------
    list[list[int]]
        Candidate obstruction building IDs for each line in the slice.
    """
    import shapely

    n_lines = endpoint_xyz.shape[0]
    xy0, xy1 = endpoint_xyz[:, 0, :2], endpoint_xyz[:, 1, :2]
    z0, z1 = endpoint_xyz[:, 0, 2], endpoint_xyz[:, 1, 2]

    # The index is queried with pieces of each line, at most piece_length long: a long diagonal
    # line's bounding box holds thousands of buildings its pieces' boxes never meet. Piece k of
    # n covers t in [k/n, (k+1)/n] of its line; the pieces' boxes, 1 mm wider, only gather
    # candidates, and the tests below run on the whole line's parameters, clipped to the piece.
    lengths = np.hypot(*(xy1 - xy0).T)
    n_pieces = np.maximum(1, np.ceil(lengths / piece_length)).astype(np.int64)
    piece_line = np.repeat(np.arange(n_lines), n_pieces)
    first_piece = np.repeat(np.cumsum(n_pieces) - n_pieces, n_pieces)
    k = np.arange(piece_line.size) - first_piece
    t_from = k / n_pieces[piece_line]
    t_to = (k + 1) / n_pieces[piece_line]
    line_delta = xy1 - xy0
    a = xy0[piece_line] + t_from[:, None] * line_delta[piece_line]
    b = xy0[piece_line] + t_to[:, None] * line_delta[piece_line]
    piece_boxes = shapely.box(
        np.minimum(a[:, 0], b[:, 0]) - 1e-3,
        np.minimum(a[:, 1], b[:, 1]) - 1e-3,
        np.maximum(a[:, 0], b[:, 0]) + 1e-3,
        np.maximum(a[:, 1], b[:, 1]) + 1e-3,
    )
    # Bounding-box broad phase only (no exact predicate): fast tree traversal.
    piece_pos, tree_pos = obstructions_sindex.query(piece_boxes, predicate=None)
    if len(piece_pos) == 0:
        return [[] for _ in range(n_lines)]
    line_pos = piece_line[piece_pos]

    p0 = xy0[line_pos]
    delta = xy1[line_pos] - p0
    with np.errstate(divide="ignore", invalid="ignore"):
        t_low = (bounds[tree_pos, :2] - p0) / delta
        t_high = (bounds[tree_pos, 2:] - p0) / delta
        t_min = np.minimum(t_low, t_high)
        t_max = np.maximum(t_low, t_high)
    # Axis-parallel segments produce NaN slabs, which make no constraint: fmax and fmin take
    # the other value where one is NaN.
    # The whole line enters a box over [max(t_min, 0), min(t_max, 1)]; the pieces cover [0, 1],
    # so it does exactly when one piece's share of that interval is not empty.
    t_enter = np.fmax(np.fmax(t_min[:, 0], t_min[:, 1]), t_from[piece_pos])
    t_exit = np.fmin(np.fmin(t_max[:, 0], t_max[:, 1]), t_to[piece_pos])

    # Keep bbox-entering pairs that could block (top above the line's lowest z over the
    # entry interval). Missing/degenerate z (NaN) conservatively keeps the pair. z is linear
    # along the line, so its lowest point over the whole interval is the lowest of the pieces'.
    enters_box = t_enter <= t_exit
    pair_z0 = z0[line_pos]
    pair_dz = z1[line_pos] - pair_z0
    z_lowest = np.minimum(pair_z0 + t_enter * pair_dz, pair_z0 + t_exit * pair_dz)
    can_block = ~(np.isfinite(z_lowest) & (z_lowest > tops[tree_pos] + 1e-6))
    keep = enters_box & can_block

    # One (line, building) pair however many pieces kept it, in building order per line.
    n_tree = len(poly_ids)
    pair_keys = np.unique(line_pos[keep].astype(np.int64) * n_tree + tree_pos[keep])
    pair_lines, pair_trees = np.divmod(pair_keys, n_tree)
    per_line = np.bincount(pair_lines, minlength=n_lines)
    return [
        ids.tolist()
        for ids in np.split(poly_ids[pair_trees].astype(np.int64), np.cumsum(per_line)[:-1])
    ]


def _find_obstructions_2d(sub_chunk, obstructions_gdf, obstructions_sindex, slice_size=750):
    """Find candidate obstructions for a batch of sight lines (bounding-box broad phase).

    Splits each candidate line into a list of possible obstruction building IDs and
    partitions the batch into ``visible`` (no candidate obstruction — visible without any
    ray casting) and ``obstructed`` (has candidates, needs the 3D check). Candidate
    finding uses a bounding-box + vertical prune rather than an exact ``crosses`` test;
    see :func:`_obstruction_candidates_slice`. Lines are processed in slices of
    ``slice_size`` so the bounding-box broad phase never materialises more than a bounded
    number of (line, building) pairs at once.

    Parameters
    ----------
    sub_chunk : geopandas.GeoDataFrame
        Batch of candidate sight lines. Only the line ``geometry`` (with
        ``observer_geo``/``target_geo`` as a fallback for missing z) is read here. The
        target's own ``buildingID`` is *not* stripped from the candidate obstructions, so a
        line reaching a roof point across the target's own footprint can be occluded by that
        footprint — the physically correct result for a vertical-extrusion building. The
        exact crossing-and-height decision is deferred to :func:`_analytic_obstructions_3d`.
    obstructions_gdf : geopandas.GeoDataFrame
        Obstruction geometries with ``buildingID`` and (for the prune) ``height``/``base``.
    obstructions_sindex : geopandas.sindex.SpatialIndex
        Spatial index built from ``obstructions_gdf``.
    slice_size : int, default 750
        Number of lines whose bounding-box candidates are materialised at once.

    Returns
    -------
    tuple[geopandas.GeoDataFrame, geopandas.GeoDataFrame]
        Lines with no candidate obstruction and lines with candidate IDs in ``matchesIDs``.
    """

    import shapely

    # Bounds/tops are identical for every batch and chunk; compute once per frame.
    # (Concurrent dask threads may race on first use — the value is idempotent.)
    prune_cache = obstructions_gdf.attrs.get("_ci_v3d_prune_cache")
    if prune_cache is None:
        prune_cache = (
            obstructions_gdf.bounds.to_numpy(),
            (obstructions_gdf["height"] + obstructions_gdf["base"]).to_numpy(),
            obstructions_gdf["buildingID"].to_numpy(),
        )
        obstructions_gdf.attrs["_ci_v3d_prune_cache"] = prune_cache
    bounds, tops, poly_ids = prune_cache

    # Endpoints (x, y, z). Per-chunk lines are planimetric with z in observer_geo/
    # target_geo; the consolidation re-check passes 3D lines directly.
    endpoint_xyz = shapely.get_coordinates(
        np.asarray(sub_chunk.geometry, dtype=object), include_z=True
    ).reshape(-1, 2, 3)
    if np.isnan(endpoint_xyz[:, :, 2]).any() and "observer_geo" in sub_chunk.columns:
        endpoint_xyz[:, 0, 2] = shapely.get_coordinates(
            np.asarray(sub_chunk["observer_geo"], dtype=object), include_z=True
        )[:, 2]
        endpoint_xyz[:, 1, 2] = shapely.get_coordinates(
            np.asarray(sub_chunk["target_geo"], dtype=object), include_z=True
        )[:, 2]

    obstructionIDs = []
    for start in range(0, len(sub_chunk), slice_size):
        stop = start + slice_size
        obstructionIDs.extend(
            _obstruction_candidates_slice(
                endpoint_xyz[start:stop],
                obstructions_sindex,
                bounds,
                tops,
                poly_ids,
            )
        )

    sub_chunk["matchesIDs"] = obstructionIDs

    mask = sub_chunk["matchesIDs"].map(len) > 0
    visible = sub_chunk.loc[~mask].reset_index(drop=True).copy()
    obstructed = sub_chunk.loc[mask].reset_index(drop=True)

    return visible, obstructed


## Step 3 ###########################
class _AnalyticOccluders:
    """Footprints and roof heights for the analytic 3D visibility test.

    The obstruction buildings are vertical extrusions (flat roofs), so a sight line is
    occluded by a building exactly when the line's planimetric projection crosses the
    building footprint AND the line dips to or below the roof somewhere over that crossing.
    That is a closed-form test on the footprint and the ``height + base`` roof elevation — no
    triangulated mesh or ray tracing is needed (see ``_footprint_blocks``).

    Buildings are held by position (``position`` maps a ``buildingID`` to it): ``polygons``
    (prepared; None for a missing or empty footprint), ``tops``, and every edge of every ring
    of the footprint (``edge_a`` -> ``edge_b``), a building's ``edge_count`` edges from
    ``edge_start``.
    """

    def __init__(self, obstructions_gdf):
        import shapely

        geoms = obstructions_gdf.geometry.to_numpy()
        polys = np.empty(len(geoms), dtype=object)
        for i, geom in enumerate(geoms):
            if geom is None or geom.is_empty:
                polys[i] = None
            elif geom.geom_type in ("Polygon", "MultiPolygon"):
                polys[i] = geom
            else:  # a ring or closed line
                polys[i] = shapely.Polygon(geom)
        ids = obstructions_gdf["buildingID"].to_numpy()
        self.position = {building: k for k, building in enumerate(ids)}
        self.tops = (obstructions_gdf["height"] + obstructions_gdf["base"]).to_numpy(dtype=float)
        self.polygons = polys
        known = np.nonzero(np.array([poly is not None for poly in polys], dtype=bool))[0]
        shapely.prepare(polys[known])

        parts, part_of = shapely.get_parts(polys[known], return_index=True)
        rings, ring_of = shapely.get_rings(parts, return_index=True)
        coords, coord_of = shapely.get_coordinates(rings, return_index=True)
        same_ring = coord_of[1:] == coord_of[:-1]
        building = known[part_of[ring_of[coord_of[:-1][same_ring]]]]
        order = np.argsort(building, kind="stable")
        self.edge_a = coords[:-1][same_ring][order]
        self.edge_b = coords[1:][same_ring][order]
        self.edge_count = np.bincount(building, minlength=len(ids))
        self.edge_start = np.cumsum(self.edge_count) - self.edge_count


def _expand(count, start):
    """For items owning ``count[k]`` consecutive entries from ``start[k]``: each entry's item
    and its index."""
    item = np.repeat(np.arange(count.size), count)
    first = np.repeat(np.cumsum(count) - count, count)
    return item, np.repeat(start, count) + (np.arange(item.size) - first)


def _footprint_blocks(endpoint, positions, occluders, eps=1e-6, chunk=20000):
    """Whether each building blocks each sight line: pair k is the line ``endpoint[k]``
    (observer and target, x, y, z) and the building at ``positions[k]`` (-1: none).

    The building blocks when the line's 2D projection runs through its closed footprint for
    more than ``eps`` and the line is at or below its roof (``+ eps``) at one of the points
    where it meets the footprint: where it crosses or touches its boundary, or an end of a
    stretch inside. Height is linear along the line, so that is its lowest point there. This
    is what the line's intersection with the footprint gives (its length and its vertices),
    without building it: the line is cut where it meets the footprint's edges, and each piece
    is inside or out as its midpoint (GEOS's point test on the prepared footprint).
    """
    if len(positions) > chunk:
        return np.concatenate(
            [
                _footprint_blocks(endpoint[k : k + chunk], positions[k : k + chunk], occluders, eps)
                for k in range(0, len(positions), chunk)
            ]
        )
    import shapely

    n = len(positions)
    found = positions >= 0
    pos = np.where(found, positions, 0)
    p0 = endpoint[:, 0, :2]
    d = endpoint[:, 1, :2] - p0
    z0 = endpoint[:, 0, 2]
    dz = endpoint[:, 1, 2] - z0
    length = np.hypot(d[:, 0], d[:, 1])
    count = np.where(found, occluders.edge_count[pos], 0)

    # Where the line meets each edge, as t along the line: a crossing, or the two ends of an
    # overlap with a collinear edge.
    pair, edge = _expand(count, occluders.edge_start[pos])
    q0 = occluders.edge_a[edge]
    e = occluders.edge_b[edge] - q0
    dd = d[pair]
    w = q0 - p0[pair]
    denom = dd[:, 0] * e[:, 1] - dd[:, 1] * e[:, 0]
    w_cross_d = w[:, 0] * dd[:, 1] - w[:, 1] * dd[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (w[:, 0] * e[:, 1] - w[:, 1] * e[:, 0]) / denom
        s = w_cross_d / denom
        dd2 = np.einsum("ij,ij->i", dd, dd)
        ta = np.einsum("ij,ij->i", w, dd) / dd2
        tb = np.einsum("ij,ij->i", w + e, dd) / dd2
    crosses = (denom != 0) & (t >= 0) & (t <= 1) & (s >= 0) & (s <= 1)
    low = np.maximum(np.minimum(ta, tb), 0)
    high = np.minimum(np.maximum(ta, tb), 1)
    overlaps = (denom == 0) & (w_cross_d == 0) & (low <= high)
    met_pair = np.concatenate([pair[crosses], pair[overlaps], pair[overlaps]])
    met_t = np.concatenate([t[crosses], low[overlaps], high[overlaps]])

    # The line cut there (and at its ends): each piece inside or out as its midpoint.
    cut_pair = np.concatenate([met_pair, np.arange(n), np.arange(n)])
    cut_t = np.concatenate([met_t, np.zeros(n), np.ones(n)])
    order = np.lexsort((cut_t, cut_pair))
    cut_pair, cut_t = cut_pair[order], cut_t[order]
    piece = (cut_pair[1:] == cut_pair[:-1]) & (cut_t[1:] > cut_t[:-1])
    piece_pair = cut_pair[:-1][piece]
    t_from, t_to = cut_t[:-1][piece], cut_t[1:][piece]
    middle = p0[piece_pair] + ((t_from + t_to) / 2)[:, None] * d[piece_pair]
    inside = found[piece_pair] & shapely.intersects_xy(
        occluders.polygons[pos[piece_pair]], middle[:, 0], middle[:, 1]
    )
    piece_pair, t_from, t_to = piece_pair[inside], t_from[inside], t_to[inside]

    inside_length = np.bincount(
        piece_pair, weights=(t_to - t_from) * length[piece_pair], minlength=n
    )
    point_pair = np.concatenate([met_pair, piece_pair, piece_pair])
    point_t = np.concatenate([met_t, t_from, t_to])
    low_enough = z0[point_pair] + point_t * dz[point_pair] <= occluders.tops[pos[point_pair]] + eps
    under_roof = np.bincount(point_pair[low_enough], minlength=n) > 0
    return found & (inside_length > eps) & under_roof


def _analytic_obstructions_3d(
    potential_sight_lines, occluders, potential_obstructions_column, eps=1e-6
):
    """Return the visible subset of candidate sight lines, tested analytically.

    For every (line, candidate-building) pair, the building occludes the line when the line's
    2D projection runs through the footprint for a positive length and the line's height
    there falls to or below the roof (``height + base``; see ``_footprint_blocks``). A line is
    visible when none of its candidate buildings occlude it. This reproduces the ray-traced
    visibility exactly for vertical-extrusion buildings, and — unlike a mesh ray cast — a
    building that merely touches the line at an endpoint (its shared roof corner) meets it
    over no length and does not occlude.

    Parameters
    ----------
    potential_sight_lines : geopandas.GeoDataFrame
        Candidate sight lines with 3D ``geometry`` and a candidate-obstruction column.
    occluders : _AnalyticOccluders
        Footprints and roof tops of the obstruction buildings.
    potential_obstructions_column : str
        Column holding, per line, the list of candidate obstruction building IDs.
    eps : float, default 1e-6
        Minimum crossing length (in CRS units) that counts as a real footprint crossing.

    Returns
    -------
    geopandas.GeoDataFrame
        The visible sight lines (rows of ``potential_sight_lines`` that no building blocks).
    """
    import shapely

    n = len(potential_sight_lines)
    if n == 0:
        return potential_sight_lines.copy()

    endpoint = shapely.get_coordinates(
        np.asarray(potential_sight_lines.geometry, dtype=object), include_z=True
    ).reshape(-1, 2, 3)

    matches = potential_sight_lines[potential_obstructions_column].tolist()
    counts = np.fromiter((len(m) for m in matches), dtype=np.int64, count=n)
    max_candidates = int(counts.max()) if n else 0
    if max_candidates == 0:
        return potential_sight_lines.copy()

    blocked = np.zeros(n, dtype=bool)
    # Early-exit rounds: a line is occluded as soon as ONE candidate blocks it, so test the
    # r-th candidate of every still-unresolved line together (vectorised), drop the ones it
    # blocks, and advance. In a dense city most lines block on an early candidate, so this
    # touches a few candidates per line instead of exhaustively testing all of them.
    for r in range(max_candidates):
        active = np.nonzero(~blocked & (counts > r))[0]
        if active.size == 0:
            break
        positions = np.fromiter(
            (occluders.position.get(matches[i][r], -1) for i in active),
            dtype=np.int64,
            count=active.size,
        )
        blocked[active[_footprint_blocks(endpoint[active], positions, occluders, eps)]] = True

    return potential_sight_lines.loc[~blocked].reset_index(drop=True)


def _last_check(
    potential_sight_lines,
    obstructions_gdf,
    obstructions_sindex,
    occluders,
    nodes_gdf,
    progress,
    num_workers,
    observer_height=1.6,
):
    """Run a final 2D/3D obstruction check on consolidated sight lines.

    Parameters
    ----------
    potential_sight_lines : geopandas.GeoDataFrame
        Candidate sight lines to re-check.
    obstructions_gdf : geopandas.GeoDataFrame
        Building obstructions with 2D and 3D obstruction attributes.
    obstructions_sindex : geopandas.sindex.SpatialIndex
        Spatial index built from ``obstructions_gdf``.
    occluders : _AnalyticOccluders
        Footprint polygons and roof tops for the analytic visibility test.
    nodes_gdf : geopandas.GeoDataFrame
        Original observer nodes used to finalize sight-line geometries.
    progress : _ProgressLogger
        Progress reporter from the parent run; its ``step`` timers print only when the run
        was started with ``verbose=True``.
    num_workers : int
        Unused; kept for signature stability with earlier callers.
    observer_height : float, default 1.6
        Eye height above node ``z``, in metres.

    Returns
    -------
    geopandas.GeoDataFrame
        Finalized sight lines that pass the last obstruction check.
    """
    with progress.step("   04a - Re-checking 2d obstructions (consolidated lines)"):
        visible_2d, obstructed = _find_obstructions_2d(
            potential_sight_lines, obstructions_gdf, obstructions_sindex
        )
    with progress.step("   04b - Re-checking 3d obstructions (consolidated lines)"):
        visible_3d = _analytic_obstructions_3d(obstructed, occluders, "matchesIDs")
    sight_lines_tmp = pd.concat([visible_2d, visible_3d], ignore_index=True)
    return _finalize_sight_lines(sight_lines_tmp, nodes_gdf, False, observer_height)


def _finalize_sight_lines(sight_lines_tmp, nodes_gdf, consolidate, observer_height=1.6):
    """Finalize, clean, and deduplicate visible sight lines.

    Parameters
    ----------
    sight_lines_tmp : pandas.DataFrame or geopandas.GeoDataFrame
        Temporary sight-line results with observer/target references.
    nodes_gdf : geopandas.GeoDataFrame
        Original observer nodes with ``nodeID`` and ``geometry``; ``z`` is optional
        (see ``_observer_z``).
    consolidate : bool
        Whether observer node consolidation was used.
    observer_height : float, default 1.6
        Eye height above node ``z``, in metres, where each sight line starts.

    Returns
    -------
    geopandas.GeoDataFrame
        Cleaned visible sight lines with ``nodeID``, ``buildingID``, ``geometry``,
        and ``length``.
    """
    # Work on a copy: this frame is the caller's original nodes GeoDataFrame, and
    # replacing its geometry with 3D points in place would leak out of this function.
    nodes_gdf = nodes_gdf.copy()
    nodes_gdf["geometry"] = _observer_eyes(nodes_gdf, observer_height)
    oldIDs_column = "old_nodeID"

    if consolidate:
        sight_lines_tmp = sight_lines_tmp.explode(column=oldIDs_column, ignore_index=True)
        sight_lines_tmp["nodeID"] = sight_lines_tmp[oldIDs_column]
        geom_map = nodes_gdf.set_index("nodeID")["geometry"]
        sight_lines_tmp["observer_geo"] = sight_lines_tmp["nodeID"].map(geom_map)

    if "observer_geo" in sight_lines_tmp.columns:
        sight_lines_tmp["geometry"] = [
            LineString([observer, target])
            for observer, target in zip(
                sight_lines_tmp["observer_geo"], sight_lines_tmp["target_geo"], strict=False
            )
        ]

    sight_lines_tmp = sight_lines_tmp.drop(
        [
            oldIDs_column,
            "observer_geo",
            "target_geo",
            "matchesIDs",
        ],
        errors="ignore",
        axis=1,
    )
    sight_lines = gpd.GeoDataFrame(sight_lines_tmp, geometry="geometry", crs=nodes_gdf.crs)
    sight_lines["length"] = sight_lines.geometry.length

    if not consolidate:
        sight_lines = sight_lines.sort_values(
            ["buildingID", "nodeID", "length"], ascending=[False, False, False]
        ).drop_duplicates(["buildingID", "nodeID"], keep="first")
        sight_lines = sight_lines.reset_index(drop=True)

    sight_lines["nodeID"] = sight_lines["nodeID"].astype(int)
    sight_lines["buildingID"] = sight_lines["buildingID"].astype(int)
    return sight_lines


__getattr__ = module_getattr(__name__)
