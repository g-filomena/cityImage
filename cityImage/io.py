"""File IO bridge helpers for cityImage.

GeoPandas owns file reading. cityImage owns conversion from loaded raw
GeoDataFrames into cityImage schemas and downstream semantics.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from .adapters import standardize_buildings_gdf
from .buildings import (
    _drop_buildings_below_height,
    known_bases,
    select_buildings_by_study_area,
)
from .data_utils import _is_missing_scalar
from .geometry import _areas, _metric_crs, multipolygons_to_polygons
from .network import network_from_lines
from .schema import LAND_USES_RAW

logger = logging.getLogger(__name__)


def _polygonal_buildings(buildings: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Keep valid polygonal building geometries."""
    return buildings[
        buildings.geometry.notna()
        & ~buildings.geometry.is_empty
        & buildings.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
    ].copy()


def network_from_file(
    input_path: str,
    crs: Any,
    *,
    dict_columns: Mapping[str, str | None] | None = None,
    other_columns: Sequence[str] | None = None,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Load line geometries from file and convert them to cityImage network schema.

    Parameters
    ----------
    input_path : str
        Path to a vector file readable by GeoPandas.
    crs : Any
        Target CRS for output nodes and edges: projected, in metres (degrees, feet and world
        Mercator projections raise a ValueError).
    dict_columns : Mapping[str, str | None], optional
        Mapping from cityImage edge columns to source columns.
    other_columns : Sequence[str], optional
        Additional source columns to preserve on the output edges.

    Returns
    -------
    tuple[geopandas.GeoDataFrame, geopandas.GeoDataFrame]
        Nodes and edges in cityImage schema.
    """
    crs = _metric_crs(crs)
    edges_raw = gpd.read_file(input_path)
    return network_from_lines(
        edges_raw,
        crs,
        dict_columns=dict_columns,
        other_columns=other_columns or [],
    )


def buildings_from_file(
    input_path: str,
    crs: Any,
    *,
    case_study_area: Any = None,
    distance_from_center: float | None = None,
    height_field: str | None = None,
    base_field: str | None = None,
    land_uses_raw_field: str | None = None,
    min_area: float = 200,
    min_height: float = 5,
) -> gpd.GeoDataFrame:
    """Load building polygons from file and convert them to cityImage schema.

    GeoPandas handles file reading and CRS conversion. cityImage standardises
    identifiers, area, height/base defaults, and source/provenance land-use
    columns.

    Heights come from ``height_field``, or from an existing ``height`` column, read as metres
    (see ``known_heights``); bases likewise from ``base_field`` or a ``base`` column, a missing
    or unreadable base being 0 (see ``known_bases``). Buildings whose height is lower than ``min_height`` are dropped; a
    building without a height (missing, unreadable or not above zero) is kept with a NaN height.
    The landmark scores give such a building no visual score (NaN, adding nothing to the landmark
    score), and leave the visual component out when no building has a height. Heights are the caller's to supply.
    """
    crs = _metric_crs(crs)
    buildings = gpd.read_file(input_path).to_crs(crs).copy()
    buildings = _polygonal_buildings(buildings)

    buildings["area"] = _areas(buildings.geometry)
    buildings = buildings[buildings["area"] >= min_area].copy()

    if height_field is not None and height_field not in buildings.columns:
        raise ValueError(f"height_field {height_field!r} not found in input file")
    if base_field is not None and base_field not in buildings.columns:
        raise ValueError(f"base_field {base_field!r} not found in input file")
    if land_uses_raw_field is not None and land_uses_raw_field not in buildings.columns:
        raise ValueError(f"land_uses_raw_field {land_uses_raw_field!r} not found in input file")

    if height_field is not None:
        buildings["height"] = buildings[height_field]
    if "height" in buildings.columns:
        buildings = _drop_buildings_below_height(buildings, min_height)

    if base_field is not None:
        buildings["base"] = known_bases(buildings[base_field])
    elif "base" in buildings.columns:
        buildings["base"] = known_bases(buildings["base"])
    else:
        buildings["base"] = 0.0

    land_uses_raw_column = land_uses_raw_field
    if land_uses_raw_column is None and LAND_USES_RAW in buildings.columns:
        land_uses_raw_column = LAND_USES_RAW

    if "buildingID" not in buildings.columns:
        buildings = buildings.reset_index(drop=True)
        buildings["buildingID"] = buildings.index.astype(int)

    buildings = multipolygons_to_polygons(buildings, columnID="buildingID")
    buildings = standardize_buildings_gdf(
        buildings,
        building_id_column="buildingID",
        land_uses_raw_column=land_uses_raw_column,
        validate=False,
    )

    if case_study_area is not None:
        buildings = select_buildings_by_study_area(
            buildings,
            method="polygon",
            polygon=case_study_area,
        )
    elif distance_from_center:
        buildings = select_buildings_by_study_area(
            buildings,
            method="distance",
            distance=float(distance_from_center),
        )

    return buildings.reset_index(drop=True)


def _gpkg_ready(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """A copy of ``gdf`` that a GeoPackage stores whole: every column written and read back.

    - Column names become text, and a name a GeoPackage would take for another (names differ
      only in case there, as OSM's ``fixme`` and ``FIXME``; ``fid`` is its feature ID) gets a
      suffix, ``_2``, ``_3`` ...; each renaming is logged.
    - List-like values become JSON lists (a missing item ``null``), which :func:`_from_gpkg`
      reads back; dicts their text; durations and integers beyond 64 bits, which it has no type
      for, become text.
    """
    out = gdf.copy()
    geometry = out.geometry.name
    taken = {"fid", str(geometry).lower()}
    names = {}
    for column in out.columns:
        if column == geometry:
            continue
        name = str(column)
        if name.lower() in taken:
            stem, k = name, 2
            while f"{stem}_{k}".lower() in taken:
                k += 1
            name = f"{stem}_{k}"
            logger.warning(
                "to_file: column %r is written as %r (a GeoPackage takes the name for another)",
                column,
                name,
            )
        taken.add(name.lower())
        names[column] = name
    out = out.rename(columns=names)

    for column in out.columns:
        if column == geometry:
            continue
        values = out[column]
        if pd.api.types.is_timedelta64_dtype(values):
            out[column] = values.astype(str).where(values.notna(), None)
        elif pd.api.types.is_unsigned_integer_dtype(values) and len(values):
            if values.max() > np.iinfo("int64").max:
                out[column] = values.astype(str)
            else:
                out[column] = values.astype("int64")
        elif values.dtype == object:
            out[column] = values.apply(_gpkg_value)
    return out


_LIST_LIKE = (list, tuple, set, np.ndarray)


def _gpkg_value(value: Any) -> Any:
    """A value of an object column as a GeoPackage can store it. A list-like becomes a JSON list
    (``["retail", null]``): a missing item (None, NaN, ...) is ``null`` in its place, so that
    lists read back with their items where they were (``land_uses`` and ``land_uses_overlap`` go
    by position), numbers stay numbers and an item may hold a comma."""
    if isinstance(value, _LIST_LIKE):
        return json.dumps(_json_item(value), ensure_ascii=False)
    if isinstance(value, dict):
        return str(value)
    if isinstance(value, pd.Timedelta):
        return str(value)
    is_integer = isinstance(value, (int, np.integer)) and not isinstance(value, bool)
    if is_integer and not np.iinfo("int64").min <= int(value) <= np.iinfo("int64").max:
        return str(value)
    return value


def _json_item(item: Any) -> Any:
    """An item of a list as JSON holds it: a missing value is None (``null``), a number or a
    bool its Python self, a list-like a list (a set in a fixed order), anything else its text."""
    if isinstance(item, _LIST_LIKE):
        items = sorted(item, key=str) if isinstance(item, set) else list(item)
        return [_json_item(x) for x in items]
    if _is_missing_scalar(item):
        return None
    if isinstance(item, (bool, np.bool_)):
        return bool(item)
    if isinstance(item, (int, np.integer)):
        return int(item)
    if isinstance(item, (float, np.floating)):
        return float(item)
    return item if isinstance(item, str) else str(item)


def _from_gpkg(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """A layer read from a GeoPackage written by :func:`_gpkg_ready`, with its lists back: a text
    column whose every value is a JSON list becomes a column of lists (``null`` items None, a
    missing cell None). Other columns are left as read."""
    geometry = gdf.geometry.name
    for column in gdf.columns:
        dtype = gdf[column].dtype
        if column == geometry or not (
            pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype)
        ):
            continue
        values = gdf[column].tolist()
        texts = [value for value in values if not _is_missing_scalar(value)]
        if not texts or not all(
            isinstance(text, str) and text.startswith("[") and text.endswith("]") for text in texts
        ):
            continue
        try:
            lists = [None if _is_missing_scalar(value) else json.loads(value) for value in values]
        except ValueError:
            continue
        if all(item is None or isinstance(item, list) for item in lists):
            gdf[column] = pd.Series(lists, index=gdf.index, dtype=object)
    return gdf
