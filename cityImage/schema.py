"""Schema helpers for cityImage core data tables.

This module defines the minimum column contracts used by the scoring layer.
It is intentionally lightweight: it validates data produced by OSMnx,
GeoPandas, momepy, cityseer, or any other upstream workflow without forcing
cityImage to own the whole loading/cleaning pipeline.
"""

from __future__ import annotations

import os
import sys
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from .buildings import known_bases, known_heights
from .data_utils import _is_missing_scalar

NODE_ID = "nodeID"
EDGE_ID = "edgeID"
BUILDING_ID = "buildingID"
GEOMETRY = "geometry"

LAND_USES = "land_uses"
LAND_USES_OVERLAP = "land_uses_overlap"
# The land use of a building whose land use is not known (``classify_sparse_land_uses``): like a
# missing or empty entry, it is no land use.
UNKNOWN_LAND_USE = "unknown"
LAND_USES_RAW = "land_uses_raw"

AREA = "area"
HEIGHT = "height"
BASE = "base"

REQUIRED_NODES_COLUMNS = (NODE_ID, GEOMETRY)
REQUIRED_EDGES_COLUMNS = (EDGE_ID, "u", "v", GEOMETRY)
REQUIRED_BUILDINGS_COLUMNS = (BUILDING_ID, GEOMETRY)

OPTIONAL_BUILDINGS_COLUMNS = (
    AREA,
    HEIGHT,
    BASE,
    LAND_USES,
    LAND_USES_OVERLAP,
    LAND_USES_RAW,
)


class SchemaError(ValueError):
    """Raised when a GeoDataFrame does not match a cityImage schema contract."""


@dataclass(frozen=True)
class SchemaReport:
    """Simple validation report returned by schema-checking helpers."""

    name: str
    ok: bool
    missing_columns: tuple[str, ...] = ()
    message: str = ""


def missing_columns(gdf: pd.DataFrame, required_columns: Iterable[str]) -> tuple[str, ...]:
    """Return required columns that are absent from a DataFrame."""
    return tuple(column for column in required_columns if column not in gdf.columns)


def require_columns(
    gdf: pd.DataFrame,
    required_columns: Iterable[str],
    *,
    frame_name: str = "DataFrame",
) -> None:
    """Raise a SchemaError if required columns are missing."""
    missing = missing_columns(gdf, required_columns)
    if missing:
        missing_str = ", ".join(missing)
        raise SchemaError(f"{frame_name} is missing required columns: {missing_str}")


def require_geometry(
    gdf: gpd.GeoDataFrame,
    *,
    frame_name: str = "GeoDataFrame",
    allow_empty: bool = False,
) -> None:
    """Validate that a GeoDataFrame has a geometry column with valid entries."""
    if not isinstance(gdf, gpd.GeoDataFrame):
        raise SchemaError(f"{frame_name} must be a GeoDataFrame")

    if gdf.geometry.name not in gdf.columns:
        raise SchemaError(f"{frame_name} must have an active geometry column")

    if gdf.geometry.isna().any():
        raise SchemaError(f"{frame_name} contains missing geometries")

    if not allow_empty and gdf.geometry.is_empty.any():
        raise SchemaError(f"{frame_name} contains empty geometries")


def _is_known_land_use(label: Any) -> bool:
    """Whether ``label``, an entry of a land-use list, is a land use: not missing, not empty and
    not ``UNKNOWN_LAND_USE``."""
    if _is_missing_scalar(label):
        return False
    text = str(label).strip()
    return bool(text) and text != UNKNOWN_LAND_USE


def _has_known_land_use(value: Any) -> bool:
    """Whether a land-use cell (a list, a single label or missing) holds a known land use."""
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return any(_is_known_land_use(label) for label in value)
    return _is_known_land_use(value)


def _is_list_like_cell(value: Any) -> bool:
    """Return True when a cell contains a non-string iterable."""
    return isinstance(value, (list, tuple, set))


def require_land_use_lists(
    buildings_gdf: pd.DataFrame,
    *,
    land_uses_column: str = LAND_USES,
    overlaps_column: str = LAND_USES_OVERLAP,
    frame_name: str = "buildings_gdf",
) -> None:
    """Validate list-like land-use columns used by pragmatic scoring."""
    require_columns(buildings_gdf, [land_uses_column], frame_name=frame_name)

    bad_land_uses = ~buildings_gdf[land_uses_column].apply(_is_list_like_cell)
    if bad_land_uses.any():
        raise SchemaError(f"{frame_name}.{land_uses_column} must contain list-like values")

    if overlaps_column not in buildings_gdf.columns:
        return

    bad_overlaps = ~buildings_gdf[overlaps_column].apply(_is_list_like_cell)
    if bad_overlaps.any():
        raise SchemaError(f"{frame_name}.{overlaps_column} must contain list-like values")

    lengths_match = all(
        len(land_uses) == len(overlaps)
        for land_uses, overlaps in zip(
            buildings_gdf[land_uses_column], buildings_gdf[overlaps_column], strict=True
        )
    )
    if not lengths_match:
        raise SchemaError(
            f"{frame_name}.{land_uses_column} and {frame_name}.{overlaps_column} "
            "must have matching list lengths"
        )


def _id_problem(gdf: pd.DataFrame, column: str) -> str:
    """Why ``column`` cannot identify the rows (missing or repeated values), or ""."""
    values = gdf[column]
    if values.isna().any():
        return f"{column} has {int(values.isna().sum())} missing value(s)"
    repeated = values[values.duplicated()].unique()
    if len(repeated):
        shown = ", ".join(str(value) for value in repeated[:5])
        return f"{column} repeats {len(repeated)} value(s), e.g. {shown}"
    return ""


def _first_frame_outside_cityimage() -> int:
    """The ``stacklevel``, for a ``warnings.warn`` in the function calling this one, of the first
    frame outside cityImage: the line that called cityImage, whatever the decorators between."""
    package = os.path.dirname(os.path.abspath(__file__))
    frame: Any = sys._getframe(1)  # the function about to warn: stacklevel 1
    level = 1
    # code that cityImage generates (a dataclass's __init__) has a file name such as "<string>"
    while frame is not None and (
        frame.f_code.co_filename.startswith("<")
        or os.path.abspath(frame.f_code.co_filename).startswith(package)
    ):
        frame = frame.f_back
        level += 1
    return level


def _warn_if_not_in_metres(gdf: gpd.GeoDataFrame, frame_name: str) -> None:
    """A UserWarning, at the line that called cityImage, when ``gdf`` has rows and a CRS that does
    not measure in metres (degrees, feet, a world Mercator): cityImage takes CRS units as metres."""
    from .geometry import _is_metric

    if gdf.empty or gdf.crs is None or _is_metric(gdf.crs):
        return
    warnings.warn(
        f"{frame_name} is in {gdf.crs.name!r}, which does not measure in metres: cityImage takes "
        f"lengths, areas and distances in CRS units as metres; project it first, e.g. "
        f"{frame_name}.to_crs({frame_name}.estimate_utm_crs())",
        UserWarning,
        stacklevel=_first_frame_outside_cityimage(),
    )


def _require_schema(report: Any, name: str) -> None:
    """Raise a ValueError naming the missing columns when ``report`` is not ok."""
    if not report.ok:
        missing = ", ".join(report.missing_columns)
        raise ValueError(f"{name} does not match the cityImage schema; missing: {missing}")


def validate_nodes_gdf(nodes_gdf: gpd.GeoDataFrame) -> SchemaReport:
    """Validate the minimal cityImage node table contract: the columns, the geometries, and a
    ``nodeID`` that is never missing nor repeated. A frame in a CRS that does not measure in metres
    gets a UserWarning."""
    missing = missing_columns(nodes_gdf, REQUIRED_NODES_COLUMNS)
    if missing:
        return SchemaReport("nodes_gdf", False, missing, "missing required columns")

    require_geometry(nodes_gdf, frame_name="nodes_gdf")
    _warn_if_not_in_metres(nodes_gdf, "nodes_gdf")
    problem = _id_problem(nodes_gdf, NODE_ID)
    if problem:
        return SchemaReport("nodes_gdf", False, (), problem)
    return SchemaReport("nodes_gdf", True)


def validate_edges_gdf(edges_gdf: gpd.GeoDataFrame) -> SchemaReport:
    """Validate the minimal cityImage edge table contract: the columns, the geometries, and an
    ``edgeID`` that is never missing nor repeated. A frame in a CRS that does not measure in metres
    gets a UserWarning."""
    missing = missing_columns(edges_gdf, REQUIRED_EDGES_COLUMNS)
    if missing:
        return SchemaReport("edges_gdf", False, missing, "missing required columns")

    require_geometry(edges_gdf, frame_name="edges_gdf")
    _warn_if_not_in_metres(edges_gdf, "edges_gdf")
    problem = _id_problem(edges_gdf, EDGE_ID)
    if problem:
        return SchemaReport("edges_gdf", False, (), problem)
    return SchemaReport("edges_gdf", True)


def validate_buildings_gdf(
    buildings_gdf: gpd.GeoDataFrame,
    *,
    require_land_uses: bool = False,
    require_height: bool = False,
) -> SchemaReport:
    """Validate the minimal cityImage building table contract: the columns, the geometries, and a
    ``buildingID`` that is never missing nor repeated. A frame in a CRS that does not measure in metres
    gets a UserWarning."""
    required = list(REQUIRED_BUILDINGS_COLUMNS)
    if require_height:
        required.append(HEIGHT)
    if require_land_uses:
        required.append(LAND_USES)

    missing = missing_columns(buildings_gdf, required)
    if missing:
        return SchemaReport("buildings_gdf", False, missing, "missing required columns")

    require_geometry(buildings_gdf, frame_name="buildings_gdf")
    _warn_if_not_in_metres(buildings_gdf, "buildings_gdf")
    problem = _id_problem(buildings_gdf, BUILDING_ID)
    if problem:
        return SchemaReport("buildings_gdf", False, (), problem)

    if require_land_uses:
        require_land_use_lists(buildings_gdf)

    return SchemaReport("buildings_gdf", True)


def ensure_building_schema_defaults(
    buildings_gdf: gpd.GeoDataFrame,
    *,
    add_area: bool = True,
) -> gpd.GeoDataFrame:
    """Return buildings with common non-semantic cityImage defaults populated.

    This function fills geometry-derived and numeric defaults only. It does not
    classify land use and does not fabricate ``land_uses`` or
    ``land_uses_overlap``. ``height`` is always a float column in metres, NaN where a
    building's height is unknown (see ``known_heights``) or when there is no height column;
    ``base`` likewise, 0 where it is missing or unreadable (see ``known_bases``).
    """
    gdf = buildings_gdf.copy()
    require_columns(gdf, REQUIRED_BUILDINGS_COLUMNS, frame_name="buildings_gdf")
    require_geometry(gdf, frame_name="buildings_gdf")

    if add_area and AREA not in gdf.columns:
        gdf[AREA] = gdf.geometry.area

    gdf[HEIGHT] = known_heights(gdf[HEIGHT]) if HEIGHT in gdf.columns else np.nan
    gdf[BASE] = known_bases(gdf[BASE]) if BASE in gdf.columns else 0.0

    return gdf


# --- what an unknown building score is -------------------------------------------------------
#
# A score that is not known is NaN, never 0: a 0 is a known value (a building no sight line
# reaches, one with no historic element). Each score column may be NaN only as its rule says:
_NAN_WHERE_NO_HEIGHT = "exactly where the height is unknown"
_NAN_WHERE_NO_HEIGHT_OR_ALL = "where the height is unknown, or for every building"
_NAN_WHERE_UNKNOWN = "where it is not known"
_NAN_WHERE_NOTHING_KNOWN = "exactly where every component it sums is unknown"
_NAN_ONLY_WHERE_NOTHING_KNOWN = "only where every score index is unknown"
_NAN_WHERE_NO_LAND_USE = "where the land use is unknown, and where every neighbour's is"
_NAN_NEVER = "never"

_SCORE_NAN_RULES: dict[str, str] = {
    # ``height`` itself is an input, read through ``known_heights``; its rescaled value is a score.
    **dict.fromkeys(("fac", "height_sc", "fac_sc"), _NAN_WHERE_NO_HEIGHT),
    **dict.fromkeys(("vScore", "vScore_sc"), _NAN_WHERE_NO_HEIGHT),
    **dict.fromkeys(("3dvis", "3dvis_sc"), _NAN_WHERE_NO_HEIGHT_OR_ALL),
    **dict.fromkeys(("cult", "cult_sc", "cScore", "cScore_sc"), _NAN_WHERE_UNKNOWN),
    **dict.fromkeys(
        (
            *(f"{index}{sc}" for index in ("area", "road", "2dvis", "neigh") for sc in ("", "_sc")),
            *(f"sScore{sc}" for sc in ("", "_sc")),
        ),
        _NAN_NEVER,
    ),
    # A building's prag is unknown without a known land use of its own, or when it has
    # neighbours and none of them has one.
    **dict.fromkeys(("prag", "prag_sc", "pScore", "pScore_sc"), _NAN_WHERE_NO_LAND_USE),
    **dict.fromkeys(("gScore", "gScore_sc"), _NAN_WHERE_NOTHING_KNOWN),
    # lScore writes no components, so only one direction can be read off the frame.
    **dict.fromkeys(("lScore", "lScore_sc"), _NAN_ONLY_WHERE_NOTHING_KNOWN),
}
# What gScore sums (the components written) and what lScore may draw on (the indexes).
_SCORE_COMPONENTS = ("vScore", "sScore", "cScore", "pScore")
_SCORE_INDEXES = ("height", "fac", "3dvis", "area", "neigh", "2dvis", "road", "cult", "prag")
_INTEGER_SCORES = ("neigh",)


def _score_problems(buildings_gdf: pd.DataFrame) -> list[str]:
    """Where the score columns of ``buildings_gdf`` break ``_SCORE_NAN_RULES``, one line each:
    a NaN where the column's rule allows none, a rescaled ``*_sc`` outside [0, 1], a column that
    is not float (``neigh``: integer). Columns the frame lacks are not checked."""
    problems = []
    gdf = buildings_gdf
    no_height = (
        known_heights(gdf[HEIGHT]).isna().to_numpy()
        if HEIGHT in gdf.columns
        else np.ones(len(gdf), dtype=bool)
    )
    components = [c for c in _SCORE_COMPONENTS if c in gdf.columns]
    indexes = [c for c in _SCORE_INDEXES if c in gdf.columns]
    no_component = gdf[components].isna().all(axis=1).to_numpy() if components else None
    no_index = gdf[indexes].isna().all(axis=1).to_numpy() if indexes else None
    no_land_use = (
        ~gdf[LAND_USES].map(_has_known_land_use).to_numpy(dtype=bool)
        if LAND_USES in gdf.columns
        else np.ones(len(gdf), dtype=bool)
    )
    everywhere = np.ones(len(gdf), dtype=bool)
    no_component = everywhere if no_component is None else no_component
    no_index = everywhere if no_index is None else no_index
    for column, rule in _SCORE_NAN_RULES.items():
        if column not in gdf.columns:
            continue
        values = gdf[column]
        integer = column in _INTEGER_SCORES
        if not (
            pd.api.types.is_integer_dtype(values)
            if integer
            else pd.api.types.is_float_dtype(values)
        ):
            kind = "integer" if integer else "float"
            problems.append(f"{column} is {values.dtype}, not {kind}")
            continue
        nan = values.isna().to_numpy()
        allowed = {
            _NAN_WHERE_NO_HEIGHT: nan == no_height,
            _NAN_WHERE_NO_HEIGHT_OR_ALL: (nan == no_height) | nan.all(),
            _NAN_WHERE_UNKNOWN: everywhere,
            _NAN_WHERE_NOTHING_KNOWN: nan == no_component,
            _NAN_ONLY_WHERE_NOTHING_KNOWN: ~nan | no_index,
            _NAN_WHERE_NO_LAND_USE: nan | ~no_land_use,
            _NAN_NEVER: ~nan,
        }[rule]
        wrong = ~allowed
        if wrong.any():
            problems.append(
                f"{column}: {int(wrong.sum())} values break the rule that it is NaN {rule}"
            )
        if column.endswith("_sc"):
            known = values.dropna()
            outside = int(((known < -1e-12) | (known > 1 + 1e-12)).sum())
            if outside:
                problems.append(f"{column}: {outside} values outside [0, 1]")
    return problems
