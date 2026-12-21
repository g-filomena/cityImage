"""Landmark components of buildings (structural, visual, cultural, pragmatic) and their global
and local scores.

The buildings come already loaded; downloading them is ``cityImage.osm``'s or
``cityImage.io``'s.
"""

from __future__ import annotations

import concurrent.futures
import logging
import warnings
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Polygon

from ._deprecation import module_getattr, warn_deprecated_argument, warn_replaced
from .buildings import known_heights
from .data_utils import _is_missing_scalar, rescale
from .schema import _is_known_land_use

logger = logging.getLogger(__name__)

# Process-pool workers for the 2D advance-visibility isovist. The per-building isovist is
# CPU-bound and GIL-limited (threads plateau at ~4x), so real speed-up needs processes.
# Each worker keeps one copy of the obstruction set (shipped once when the pool starts) and
# builds its spatial index once; building geometries stream in as small tasks. Kept at
# module level and picklable so the "spawn" start method works on every platform.
_STRUCTURAL_OBSTRUCTIONS = None


def _init_structural_worker(obstructions_gdf):
    global _STRUCTURAL_OBSTRUCTIONS
    _STRUCTURAL_OBSTRUCTIONS = obstructions_gdf
    _ = obstructions_gdf.sindex  # build the (cached) index once per worker


def _structural_visibility_task(args):
    from .visibility2d import visibility_polygon2d

    geometry, max_expansion_distance = args
    return visibility_polygon2d(geometry, _STRUCTURAL_OBSTRUCTIONS, None, max_expansion_distance)


def _advance_visibility_areas(geometries, obstructions_gdf, max_expansion_distance, workers):
    """2D advance-visibility area per building geometry, in insertion order.

    Runs across a ``spawn`` process pool when ``workers > 1``; falls back to a serial pass
    for a single worker, a trivial input, or if the pool cannot start (the result is
    identical either way — only the execution changes).
    """
    from .visibility2d import visibility_polygon2d

    # The isovists read only the obstruction geometries: a geometry-only frame is lighter to
    # index and to ship to each worker process.
    obstructions_gdf = gpd.GeoDataFrame(geometry=obstructions_gdf.geometry.reset_index(drop=True))
    sindex = obstructions_gdf.sindex

    def _serial():
        return [
            visibility_polygon2d(geometry, obstructions_gdf, sindex, max_expansion_distance)
            for geometry in geometries
        ]

    if not workers or workers <= 1 or len(geometries) <= 1:
        return _serial()

    import multiprocessing as mp

    tasks = [(geometry, max_expansion_distance) for geometry in geometries]
    chunksize = max(1, len(tasks) // (workers * 10))
    try:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_structural_worker,
            initargs=(obstructions_gdf,),
        ) as executor:
            return list(executor.map(_structural_visibility_task, tasks, chunksize=chunksize))
    except Exception as exc:  # environment-dependent; never fail the whole stage over it
        import warnings

        warnings.warn(
            f"structural_score: parallel visibility failed ({exc!r}); running serially.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _serial()


def structural_score(
    buildings_gdf,
    obstructions_gdf,
    edges_gdf,
    advance_vis_expansion_distance=300,
    neighbours_radius=150,
    workers=1,
):
    """
    The function computes the "Structural Landmark Component" sub-scores of each building.
    It considers:
    - distance from the street network:
    - advance 2d visibility polygon;
    - number of neighbouring buildings in a given radius.

    Parameters
    ----------
    buildings_gdf: Polygon GeoDataFrame
        Buildings GeoDataFrame - case study area.
    edges_gdf: LineString GeoDataFrame
        Street segmetns GeoDataFrame.
    obstructions_gdf: Polygon GeoDataFrame
        Obstructions GeoDataFrame.
    advance_vis_expansion_distance: float
        2d advance visibility - it indicates up to which distance from the building boundaries the 2dvisibility polygon can expand.
    neighbours_radius: float
        Neighbours - search radius for other adjacent buildings.
    workers: int
        Number of processes used for the (CPU-bound) 2D advance-visibility computation.
        ``1`` runs serially; higher values parallelise it across a process pool. The result
        is identical regardless of the worker count.

    Returns
    -------
    buildings_gdf: Polygon GeoDataFrame
        The updated buildings GeoDataFrame.
    """
    buildings_gdf = buildings_gdf.copy()
    _assert_all_polygons(buildings_gdf)
    if buildings_gdf.empty:
        buildings_gdf["road"] = pd.Series(dtype=float, index=buildings_gdf.index)
        buildings_gdf["2dvis"] = pd.Series(dtype=float, index=buildings_gdf.index)
        buildings_gdf["neigh"] = pd.Series(dtype=int, index=buildings_gdf.index)
        return buildings_gdf

    # The 2D visibility works in the plane: z is dropped, courtyards (holes) are kept.
    if buildings_gdf.geometry.has_z.any():
        buildings_gdf["geometry"] = gpd.GeoSeries(
            shapely.force_2d(buildings_gdf.geometry.to_numpy()),
            index=buildings_gdf.index,
            crs=buildings_gdf.crs,
        )

    obstructions_gdf = buildings_gdf if obstructions_gdf is None else obstructions_gdf
    street_network = edges_gdf.geometry.union_all()

    buildings_gdf["road"] = buildings_gdf.geometry.distance(street_network)
    buildings_gdf["2dvis"] = _advance_visibility_areas(
        list(buildings_gdf.geometry),
        obstructions_gdf,
        advance_vis_expansion_distance,
        workers,
    )
    buildings_gdf["neigh"] = _numbers_neighbours(
        buildings_gdf.geometry, obstructions_gdf, radius=neighbours_radius
    )

    return buildings_gdf


def _numbers_neighbours(geometries, obstructions_gdf, radius):
    """For each geometry, the number of obstructions intersecting its ``radius`` buffer, the
    geometry itself included when it is an obstruction; one query of the spatial index."""
    buffers = geometries.buffer(radius)
    positions, _ = obstructions_gdf.sindex.query(buffers, predicate="intersects")
    return np.bincount(positions, minlength=len(buffers)).astype(int)


def visibility_score(buildings_gdf, sight_lines=None, method="longest", edges_gdf=None):
    """Calculate visibility landmark sub-scores.

    Adds:

    - fac: the area of the facade facing the street, its width times the height. The width is a
      side of the building's minimum rotated rectangle: the side facing the street of
      ``edges_gdf`` nearest the building or, without ``edges_gdf``, the shorter side. It does not
      depend on how the building is oriented on the map;
    - 3dvis: 3D visibility score, derived from sight-line lengths, each measure divided by its
      largest value over the buildings reached, so a reached building scores above 0 and the most
      visible 1; 0 for a building no sight line reaches (not visible, or too short to be a target)
      when another building is reached.
      When no building with a height is reached (``sight_lines`` None or empty, or matching none
      of them), ``3dvis`` is NaN for every building: there is no visibility to score.

    Heights are read through ``known_heights``. A building without a height gets NaN for both,
    so it stays out of their rescaling in the landmark scores.
    """
    if sight_lines is None:
        sight_lines = pd.DataFrame()

    buildings_gdf = buildings_gdf.copy()
    if "height" in buildings_gdf.columns:
        buildings_gdf["height"] = known_heights(buildings_gdf["height"])
        known = buildings_gdf["height"].notna()
    else:
        known = pd.Series(False, index=buildings_gdf.index)

    buildings_gdf["fac"] = np.nan
    if known.any():
        streets = None
        if edges_gdf is not None:
            streets = edges_gdf.geometry
            if streets.crs is not None and buildings_gdf.crs is not None:
                streets = streets.to_crs(buildings_gdf.crs)
        widths = _facade_widths(buildings_gdf.geometry[known], streets)
        buildings_gdf.loc[known, "fac"] = widths * buildings_gdf.loc[known, "height"].to_numpy()

    buildings_gdf["3dvis"] = np.nan
    if not known.any() or sight_lines.empty:
        return buildings_gdf

    sight_lines = sight_lines.copy()
    sight_lines["nodeID"] = sight_lines["nodeID"].astype(int)
    sight_lines["buildingID"] = sight_lines["buildingID"].astype(int)
    sight_lines["length"] = sight_lines.geometry.length

    stats = sight_lines.groupby("buildingID").agg({"length": ["mean", "max", "count"]})
    stats.columns = stats.columns.droplevel(0)
    stats = stats.rename(columns={"count": "nr_lines"})

    # Divided by the largest value, not rescaled min-max: the least visible building reached
    # stays above the 0 of the buildings no sight line reaches.
    for column in ["max", "mean", "nr_lines"]:
        largest = stats[column].max()
        stats[column + "_sc"] = stats[column] / largest if largest > 0 else 0.0

    if method == "longest":
        stats["3dvis"] = stats["max_sc"]
    elif method == "combined":
        stats["3dvis"] = (
            stats["max_sc"] * 0.5 + stats["mean_sc"] * 0.25 + stats["nr_lines_sc"] * 0.25
        )
    else:
        raise ValueError("method must be either 'longest' or 'combined'")

    # Mapped by buildingID rather than merged, so the scored frame keeps the caller's index.
    reached = buildings_gdf["buildingID"].isin(stats.index) & known
    if reached.any():
        buildings_gdf["3dvis"] = (
            buildings_gdf["buildingID"].map(stats["3dvis"]).fillna(0.0).where(known)
        )

    return buildings_gdf


def _facade_widths(geometries, streets=None):
    """The width of each building's facade, in its CRS: a side of its minimum rotated rectangle,
    the one facing the street nearest the building (its midpoint nearest that street, or those
    streets when several are as near; between sides as near, the longer). Without ``streets`` (a GeoSeries of lines), the shorter side.
    A building whose rectangle is a line has that line's length; an empty one, 0."""
    geometries = np.asarray(geometries, dtype=object)
    rectangles = shapely.minimum_rotated_rectangle(geometries)
    nearest = np.full(len(geometries), None, dtype=object)
    if streets is not None and len(streets):
        # every street as near as the nearest one, together: the choice does not depend on the
        # order of the streets
        lines = np.asarray(streets, dtype=object)
        building, street = shapely.STRtree(lines).query_nearest(geometries, all_matches=True)
        for k in np.unique(building):
            nearest[k] = shapely.union_all(lines[street[building == k]])
    widths = []
    for rectangle, street in zip(rectangles, nearest, strict=True):
        if rectangle is None or rectangle.is_empty:
            widths.append(0.0)
            continue
        if rectangle.geom_type != "Polygon":
            widths.append(float(rectangle.length))
            continue
        corners = np.asarray(rectangle.exterior.coords)[:5, :2]
        sides = [shapely.LineString(corners[k : k + 2]) for k in range(4)]
        lengths = [side.length for side in sides]
        if street is None:
            widths.append(float(min(lengths)))
            continue
        distances = [side.interpolate(0.5, normalized=True).distance(street) for side in sides]
        facing = min(range(4), key=lambda k: (round(distances[k], 6), -lengths[k]))
        widths.append(float(lengths[facing]))
    return np.asarray(widths, dtype=float)


def _is_historic(value: Any) -> bool:
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except Exception:
        pass
    return str(value).strip().lower() not in {"0", "no", "false", "", "none", "nan"}


def cultural_score(
    buildings_gdf,
    historic_elements_gdf=None,
    score_column: str | None = None,
    from_OSM: bool = False,
):
    """Compute a cultural landmark component per building.

    ``cult`` counts the historic elements intersecting each building, or sums their
    ``score_column``; with ``from_OSM=True`` it is 1 for a building with a ``historic`` tag. A
    building with nothing gets 0 when another building has something; when no building has
    anything (no historic layer, no element intersecting a building, no ``historic`` tag, or
    every sum 0), ``cult`` is NaN for every building: there is no cultural information to score.
    A ``score_column`` value that is missing or not a number is unknown: it is skipped (and the
    number skipped is logged), and a building whose elements all have one is NaN, not 0.
    """
    buildings_gdf = buildings_gdf.copy()
    cult = _cultural_values(buildings_gdf, historic_elements_gdf, score_column, from_OSM)
    buildings_gdf["cult"] = cult if (cult > 0).any() else np.nan
    return buildings_gdf


def _cultural_values(buildings_gdf, historic_elements_gdf, score_column, from_OSM):
    """Each building's cultural value (see ``cultural_score``), 0 where it has nothing."""
    cult = pd.Series(0.0, index=buildings_gdf.index)

    if from_OSM:
        if "historic" not in buildings_gdf.columns:
            raise ValueError("from_OSM=True requires buildings_gdf to contain a 'historic' column")
        return buildings_gdf["historic"].apply(_is_historic).astype(float)

    if historic_elements_gdf is None or len(historic_elements_gdf) == 0:
        return cult

    if buildings_gdf.crs != historic_elements_gdf.crs:
        raise ValueError(
            "CRS mismatch: buildings_gdf and historic_elements_gdf must have the same CRS"
        )

    right_cols = ["geometry"]
    if score_column is not None:
        if score_column not in historic_elements_gdf.columns:
            raise ValueError(f"score_column '{score_column}' not found in historic_elements_gdf")
        right_cols.append(score_column)

    left = buildings_gdf[["geometry"]]
    left = left[left.geometry.notna()].copy()
    right = historic_elements_gdf[right_cols]
    right = right[right.geometry.notna()].copy()
    if left.empty or right.empty:
        return cult

    try:
        joined = gpd.sjoin(left, right, how="inner", predicate="intersects")
    except TypeError:
        joined = gpd.sjoin(left, right, how="inner", op="intersects")
    if joined.empty:
        return cult

    if score_column is None:
        values = joined.groupby(joined.index).size().astype(float)
    else:
        unreadable = int(pd.to_numeric(right[score_column], errors="coerce").isna().sum())
        if unreadable:
            logger.warning(
                "cultural_score: %d historic elements have no readable %r and are skipped",
                unreadable,
                score_column,
            )
        # An unreadable score is unknown, not 0: a building whose elements all lack one has no
        # known cultural value (NaN); a building with no element at all has 0.
        scores = pd.to_numeric(joined[score_column], errors="coerce")
        values = scores.groupby(joined.index).sum(min_count=1).astype(float)
    return values.reindex(buildings_gdf.index, fill_value=0.0)


def pragmatic_score(
    buildings_gdf,
    land_uses_column: str = "land_uses",
    overlaps_column: str = "land_uses_overlap",
    search_radius: float = 200,
    default_land_use: str | None = None,
):
    """Compute the pragmatic landmark index ``prag``: how unexpected a building's land use is
    among its neighbours'.

    For each land use of a building, 1 minus its weighted share among the known land uses of the
    other buildings within ``search_radius``; a building's ``prag`` is the largest over its land
    uses. The weights are ``overlaps_column``, aligned with the land uses (equal shares where
    they are missing or do not match), and each building's known land uses share its weight.

    A land use is unknown where the list is missing or empty, and an entry that is missing,
    empty or ``"unknown"`` (``classify_sparse_land_uses``'s default) is no land use. A building
    without a known land use has a NaN ``prag`` and adds nothing to its neighbours' shares; a
    building with neighbours but none with a known land use has NaN too. A building with no other
    building within ``search_radius`` is as unexpected as can be: 1.

    ``default_land_use`` is deprecated: a label given to the buildings without a land use, read as
    any other label (``"unknown"`` included), as cityImage did before 3.2.
    """
    gdf = buildings_gdf.copy()
    if default_land_use is not None:
        warn_deprecated_argument("pragmatic_score", "default_land_use")
        is_land_use = _is_any_label
    else:
        is_land_use = _is_known_land_use

    def _as_list(v):
        if isinstance(v, list | tuple | set):
            return list(v)
        if isinstance(v, np.ndarray):
            return v.tolist()
        if _is_missing_scalar(v):
            return []
        return [v]

    for column in (land_uses_column, overlaps_column):
        if column not in gdf.columns:
            gdf[column] = pd.Series([[] for _ in range(len(gdf))], index=gdf.index, dtype="object")
    labels = [_as_list(v) for v in gdf[land_uses_column]]
    if default_land_use is not None:
        labels = [v or [default_land_use] for v in labels]
    gdf[land_uses_column] = pd.Series(labels, index=gdf.index, dtype="object")

    def _weights_for_row(row_labels, weights):
        weights = _as_list(weights)
        if not row_labels:
            return []
        try:
            weights = [float(x) for x in weights]
        except (TypeError, ValueError):
            weights = []
        total = float(np.nansum(weights)) if weights else 0.0
        if len(weights) != len(row_labels) or not np.isfinite(total) or total <= 0:
            return [1.0 / len(row_labels)] * len(row_labels)
        return [x / total for x in weights]

    weights = [
        _weights_for_row(row, w) for row, w in zip(labels, gdf[overlaps_column], strict=True)
    ]
    gdf[overlaps_column] = pd.Series(weights, index=gdf.index, dtype="object")

    if gdf.empty:
        gdf["prag"] = pd.Series(dtype=float, index=gdf.index)
        return gdf

    # The known land uses, one row each, their weights sharing the building's.
    rows: list[int] = []
    known_labels: list[Any] = []
    known_weights: list[float] = []
    for position, (row_labels, row_weights) in enumerate(zip(labels, weights, strict=True)):
        known = [
            (label, w)
            for label, w in zip(row_labels, row_weights, strict=True)
            if is_land_use(label)
        ]
        total = sum(w for _, w in known if np.isfinite(w))
        for label, w in known:
            rows.append(position)
            known_labels.append(label)
            known_weights.append(w / total if total > 0 else 1.0 / len(known))
    known_uses = pd.DataFrame(
        {
            "neighbour": np.asarray(rows, dtype=np.int64),
            "label": pd.Series(known_labels, dtype=object),
            "w": np.asarray(known_weights, dtype=float),
        }
    )

    # The pairs of buildings within ``search_radius`` of each other: one query of the index.
    building_pos, neighbour_pos = gdf.sindex.query(
        gdf.geometry.buffer(search_radius), predicate="intersects"
    )
    other = building_pos != neighbour_pos
    pairs = pd.DataFrame(
        {
            "building": building_pos[other].astype(np.int64),
            "neighbour": neighbour_pos[other].astype(np.int64),
        }
    )
    has_neighbour = np.zeros(len(gdf), dtype=bool)
    has_neighbour[pairs["building"].to_numpy()] = True
    shares = pairs.merge(known_uses, on="neighbour")
    total_w = shares.groupby("building")["w"].sum()
    label_w = shares.groupby(["building", "label"])["w"].sum()

    own = known_uses.rename(columns={"neighbour": "building"})
    total = own["building"].map(total_w).fillna(0.0).to_numpy()
    same = label_w.reindex(pd.MultiIndex.from_frame(own[["building", "label"]])).to_numpy()
    same = np.nan_to_num(same.astype(float), nan=0.0)
    alone = ~has_neighbour[own["building"].to_numpy()]
    with np.errstate(divide="ignore", invalid="ignore"):
        prag = np.where(total > 0, 1.0 - same / total, np.where(alone, 1.0, np.nan))

    scores = pd.Series(prag, dtype=float).groupby(own["building"].to_numpy()).max()
    gdf["prag"] = pd.Series(np.arange(len(gdf)), index=gdf.index).map(scores).astype(float)
    return gdf


def _is_any_label(label: Any) -> bool:
    """With the deprecated ``default_land_use``: every entry that is not missing is a label."""
    return not _is_missing_scalar(label)


# The indexes of each component. The visual component is computed only where a building has a
# height; the cultural and pragmatic components are their single index.
VISUAL_INDEXES = ("fac", "height", "3dvis")
STRUCTURAL_INDEXES = ("area", "neigh", "2dvis", "road")
COMPONENT_INDEXES = {
    "vScore": VISUAL_INDEXES,
    "sScore": STRUCTURAL_INDEXES,
    "cScore": ("cult",),
    "pScore": ("prag",),
}
# Indexes where a lower value makes a building stand out.
INVERSE_INDEXES = ("neigh", "road")


def _with_known_heights(buildings_gdf):
    """A copy with ``height``, where there is one, read through ``known_heights``: NaN where
    missing, unreadable or not above zero. A frame without a height column is left without one.

    Where the layer has heights, the visual score is computed and a building without one has none
    (NaN, adding nothing to the weighted sums): an unknown height never makes a building stand out,
    and the building can still be a landmark
    through its other components. It is not an obstruction to 3D sight lines either. Heights are
    the caller's to supply; drop such buildings beforehand to leave them out of the scores.
    """
    buildings_gdf = buildings_gdf.copy()
    if "height" in buildings_gdf.columns:
        buildings_gdf["height"] = known_heights(buildings_gdf["height"])
    return buildings_gdf


def _has_heights(buildings_gdf):
    """Whether at least one building has a height (read by ``_with_known_heights``)."""
    return "height" in buildings_gdf.columns and buildings_gdf["height"].notna().any()


def _component_scores(buildings_gdf, indexes_weights, components_weights, suffix=""):
    """Rescale the indexes over ``buildings_gdf`` and write each component and its rescaled
    value (``<component><suffix>`` and ``..._sc``); return the weighted sum of the components.

    A component is written only when at least one of its indexes has a value; the visual one
    only when a building has a height. Rescaling runs over the known values: a NaN index stays
    NaN and never moves the others' scale, and a building without a height has no visual score.
    The weighted sums skip what is unknown (see ``_sum_of_known``): it adds nothing, and a sum is
    NaN only for a building none of whose terms is known.
    """
    has_heights = _has_heights(buildings_gdf)
    terms = []
    for component, weight in components_weights.items():
        if component == "vScore" and not has_heights:
            continue
        # The visual indexes of a building without a height are unknown, whatever the frame holds.
        if component == "vScore":
            rows = buildings_gdf["height"].notna()
        else:
            rows = pd.Series(True, index=buildings_gdf.index)
        indexes = [
            index
            for index in COMPONENT_INDEXES.get(component, ())
            if index in buildings_gdf.columns and buildings_gdf[index].where(rows).notna().any()
        ]
        if not indexes:
            continue
        for index in indexes:
            buildings_gdf[f"{index}_sc"] = rescale(
                buildings_gdf[index].where(rows), inverse=index in INVERSE_INDEXES
            )
        if len(COMPONENT_INDEXES[component]) == 1:
            score = buildings_gdf[f"{indexes[0]}_sc"]
        else:
            score = _sum_of_known(
                [buildings_gdf[f"{index}_sc"] * indexes_weights[index] for index in indexes],
                buildings_gdf.index,
            )
        if component == "vScore":
            score = score.where(rows)
        buildings_gdf[f"{component}{suffix}"] = score
        buildings_gdf[f"{component}{suffix}_sc"] = rescale(score)
        terms.append(buildings_gdf[f"{component}{suffix}_sc"] * weight)
    return _sum_of_known(terms, buildings_gdf.index)


def _sum_of_known(terms, index):
    """The sum of ``terms`` (Series on ``index``) over the known values: an unknown (NaN) term is
    skipped, adding nothing, and the sum is NaN only where every term is unknown (everywhere when
    there is no term). Unknown never becomes 0. The terms are added in their order, so where all
    are known the sum is the plain one."""
    total = pd.Series(0.0, index=index)
    known = pd.Series(False, index=index)
    for term in terms:
        present = term.notna()
        total = total + term.where(present, 0.0)
        known = known | present
    return total.where(known)


def _sum_of_known_values(terms):
    """``_sum_of_known`` for numpy arrays (or numbers) of one shape."""
    total = known = None
    for term in terms:
        term = np.asarray(term, dtype=float)
        present = ~np.isnan(term)
        part = np.where(present, term, 0.0)
        total = part if total is None else total + part
        known = present if known is None else known | present
    if total is None:
        return np.nan
    return np.where(known, total, np.nan)


def _compute_global_scores(buildings_gdf, global_indexes_weights, global_components_weights):
    """The global scores of :func:`~cityImage.score_buildings_global`, with the weights as given
    (validated there)."""
    buildings_gdf = _with_known_heights(buildings_gdf)

    if not (abs(sum(global_components_weights.values()) - 1.0) < 1e-6):
        raise ValueError("Global components weights must sum to 1.0")

    gScore = _component_scores(buildings_gdf, global_indexes_weights, global_components_weights)
    buildings_gdf["gScore"] = gScore
    buildings_gdf["gScore_sc"] = rescale(gScore)
    return buildings_gdf


def _compute_local_scores(
    buildings_gdf, local_indexes_weights, local_components_weights, rescaling_radius=1500
):
    """The local scores of :func:`~cityImage.score_buildings_local`, with the weights as given
    (validated there)."""

    # A copy, so the score columns are not added to the caller's frame.
    buildings_gdf = _with_known_heights(buildings_gdf)

    # Validate that local_components_weights sum to 1.0
    if not (abs(sum(local_components_weights.values()) - 1.0) < 1e-6):
        raise ValueError("Local components weights must sum to 1.0")

    geometries = np.asarray(buildings_gdf.geometry.values, dtype=object)
    tree = shapely.STRtree(geometries)
    columns = {
        index: pd.to_numeric(buildings_gdf[index], errors="coerce").to_numpy(dtype=float)
        for indexes in COMPONENT_INDEXES.values()
        for index in indexes
        if index in buildings_gdf.columns
    }
    has_height = (
        buildings_gdf["height"].notna().to_numpy()
        if "height" in buildings_gdf.columns
        else np.zeros(len(buildings_gdf), dtype=bool)
    )

    scores = np.zeros(len(buildings_gdf))
    for start in range(0, len(geometries), _LOCAL_SCORE_BATCH):
        stop = min(start + _LOCAL_SCORE_BATCH, len(geometries))
        # 16 segments per quarter circle, as geometry.buffer draws it (shapely.buffer draws 8).
        buffers = shapely.buffer(geometries[start:stop], rescaling_radius, quad_segs=16)
        focal, neighbour = tree.query(buffers, predicate="intersects")
        order = np.argsort(focal, kind="stable")
        focal, neighbour = focal[order], neighbour[order]
        bounds = np.searchsorted(focal, np.arange(stop - start + 1))
        for k in range(stop - start):
            window = neighbour[bounds[k] : bounds[k + 1]]
            scores[start + k] = _window_local_score(
                window,
                int(np.flatnonzero(window == start + k)[0]),
                columns,
                has_height,
                local_indexes_weights,
                local_components_weights,
            )

    buildings_gdf["lScore"] = scores
    buildings_gdf["lScore_sc"] = rescale(buildings_gdf["lScore"])
    return buildings_gdf


# Buildings whose neighbourhoods are queried at once: bounds the memory of the (building,
# neighbour) pairs, which number the buildings times their neighbours.
_LOCAL_SCORE_BATCH = 2000


def _scale(values, inverse=False):
    """``rescale`` on an array: min-max over the known values; constant values map to 0,
    or 1 when ``inverse``; NaN stays NaN."""
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        low, high = np.nanmin(values), np.nanmax(values)
    if high == low:
        return np.where(np.isnan(values), np.nan, 1.0 if inverse else 0.0)
    scaled = (values - low) / (high - low)
    return 1 - scaled if inverse else scaled


def _window_local_score(window, focal, columns, has_height, indexes_weights, components_weights):
    """The local score of the building at position ``focal`` of ``window``: ``_component_scores``
    over the buildings of the window, read at the focal building. The same operations in the same
    order, on arrays, so the result is the same to the last bit."""
    rows_height = has_height[window]
    terms = []
    for component, weight in components_weights.items():
        if component == "vScore" and not rows_height.any():
            continue
        rows = rows_height if component == "vScore" else np.ones(len(window), dtype=bool)
        values = {
            index: np.where(rows, columns[index][window], np.nan)
            for index in COMPONENT_INDEXES.get(component, ())
            if index in columns
        }
        indexes = [index for index, v in values.items() if not np.isnan(v).all()]
        if not indexes:
            continue
        scaled = {
            index: _scale(values[index], inverse=index in INVERSE_INDEXES) for index in indexes
        }
        if len(COMPONENT_INDEXES[component]) == 1:
            score = scaled[indexes[0]]
        else:
            score = _sum_of_known_values(
                [scaled[index] * indexes_weights[index] for index in indexes]
            )
        if component == "vScore":
            score = np.where(rows, score, np.nan)
        terms.append(_scale(score)[focal] * weight)
    return float(_sum_of_known_values(terms))


def compute_global_scores(buildings_gdf, global_indexes_weights, global_components_weights):
    """Deprecated: use :func:`~cityImage.score_buildings_global` (``index_weights=``,
    ``component_weights=``); removed in cityImage 4.0. Scores as it does, with the weights as
    given."""
    warn_replaced("compute_global_scores", "score_buildings_global")
    return _compute_global_scores(buildings_gdf, global_indexes_weights, global_components_weights)


def compute_local_scores(
    buildings_gdf, local_indexes_weights, local_components_weights, rescaling_radius=1500
):
    """Deprecated: use :func:`~cityImage.score_buildings_local` (``index_weights=``,
    ``component_weights=``, ``rescaling_radius=``); removed in cityImage 4.0. Scores as it does,
    with the weights as given."""
    warn_replaced("compute_local_scores", "score_buildings_local")
    return _compute_local_scores(
        buildings_gdf, local_indexes_weights, local_components_weights, rescaling_radius
    )


def _assert_all_polygons(gdf: gpd.GeoDataFrame):
    """Raise TypeError if a GeoDataFrame contains non-Polygon geometries.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        GeoDataFrame expected to contain only Shapely Polygon geometries.
    """

    invalid = gdf[~gdf.geometry.apply(lambda g: isinstance(g, (Polygon)))]
    if not invalid.empty:
        raise TypeError(
            f"Found non-polygon geometries: {invalid.geometry.geom_type.unique().tolist()}"
        )


__getattr__ = module_getattr(__name__)
