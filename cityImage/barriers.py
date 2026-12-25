"""Lynch's edges: the barriers of a city, from OpenStreetMap features.

This module keeps cityImage's barrier semantics (types, which are structuring) while
delegating raw OSM feature retrieval to OSMnx. Assigning barriers to streets is PedSimCity's;
the deprecated public functions that did it stay until cityImage 4.0.

Preferred workflow:

```python
features = {
    name: ox.features_from_place(place, tags=tags)
    for name, tags in ci.barriers.barrier_osm_feature_tags().items()
}
barriers = ci.barriers_from_osm_features(**features, crs=target_crs)
```

That sends one Overpass query per kind of feature; ``ci.barriers_from_osm(place)`` downloads them
all in one.

The old live OSM-loading functions were intentionally removed from the core API.
"""

from __future__ import annotations

import re
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
    MultiPolygon,
    Polygon,
)
from shapely.ops import unary_union

from ._deprecation import warn_deprecated_argument, warn_moved_out
from .geometry import _working_crs
from .network import _tagged

ROAD_BARRIER_HIGHWAYS = {"trunk", "motorway"}
PRIMARY_ROAD_BARRIER_HIGHWAYS = {"primary"}
SECONDARY_ROAD_BARRIER_HIGHWAYS = {"secondary"}
WATERWAY_BARRIER_VALUES = {"river", "canal"}
# Waterways mapped as areas that are part of the water area: docks and basins.
WATERWAY_AREA_VALUES = {"dock"}
EXCLUDED_WATER_VALUES = {
    "river",
    "stream",
    "canal",
    "riverbank",
    "reflecting_pool",
    "reservoir",
    "bay",
}
# The ``water`` values of the surfaces of rivers and canals (``natural=water``), part of the
# water area whatever their size.
RIVER_SURFACE_VALUES = {"river", "riverbank", "canal"}
RAILWAY_BARRIER_VALUES = {"rail"}
LIGHT_RAILWAY_BARRIER_VALUES = {"light_rail", "tram"}
PARK_LEISURE_VALUES = {"park"}
# m²: the parks kept by the deprecated park barriers (``park_barriers_from_osm_features``).
_PARKS_MIN_AREA = 100000


def barrier_osm_feature_tags(
    *,
    include_primary: bool = True,
    include_secondary: bool = False,
    keep_light_rail: bool = False,
) -> dict[str, dict[str, Any]]:
    """Return the OSM tag queries for the features the barrier extractors keep.

    Each query names only the values its extractor retains, so a download fetches
    motorways rather than every highway feature. Pass the same flags as to
    :func:`barriers_from_osm_features`. Parks are no barriers: no query fetches them.
    """
    highways = set(ROAD_BARRIER_HIGHWAYS)
    if include_primary:
        highways |= PRIMARY_ROAD_BARRIER_HIGHWAYS
    if include_secondary:
        highways |= SECONDARY_ROAD_BARRIER_HIGHWAYS
    railways = set(RAILWAY_BARRIER_VALUES)
    if keep_light_rail:
        railways |= LIGHT_RAILWAY_BARRIER_VALUES
    return {
        "roads_gdf": {"highway": sorted(highways)},
        "waterways_gdf": {"waterway": sorted(WATERWAY_BARRIER_VALUES | WATERWAY_AREA_VALUES)},
        "water_gdf": {"natural": "water"},
        "coastline_gdf": {"natural": "coastline"},
        "railways_gdf": {"railway": sorted(railways)},
    }


def _empty_barriers(crs: Any = None, barrier_type: str | None = None) -> gpd.GeoDataFrame:
    """Return an empty barrier GeoDataFrame."""
    data: dict[str, Any] = {"barrier_type": []}
    if barrier_type is not None:
        data["barrier_type"] = pd.Series(dtype="object")
    return gpd.GeoDataFrame(data, geometry=gpd.GeoSeries([], crs=crs), crs=crs)


def _as_projected(gdf: gpd.GeoDataFrame | None, crs: Any = None) -> gpd.GeoDataFrame:
    """Return a defensive projected copy, or an empty GeoDataFrame."""
    if gdf is None:
        return gpd.GeoDataFrame(geometry=[], crs=crs)

    if not isinstance(gdf, gpd.GeoDataFrame):
        raise TypeError("barrier feature inputs must be GeoDataFrames or None")

    out = gdf.copy()
    if "geometry" not in out:
        out = gpd.GeoDataFrame(out, geometry=[], crs=crs)

    out = out[out.geometry.notna() & ~out.geometry.is_empty].copy()

    if crs is not None:
        if out.crs is None:
            out = out.set_crs("EPSG:4326")
        out = out.to_crs(crs)

    return out


def _ensure_column(gdf: gpd.GeoDataFrame, column: str, default: Any = pd.NA) -> gpd.GeoDataFrame:
    """Ensure a GeoDataFrame has a column."""
    if column not in gdf.columns:
        gdf = gdf.copy()
        gdf[column] = default
    return gdf


def _union_all(geometries: Any) -> Any:
    """Union geometries with GeoPandas/Shapely compatibility."""
    if hasattr(geometries, "union_all"):
        return geometries.union_all()
    return unary_union(list(geometries))


def _features_gdf(geometries: list[Any], crs: Any, barrier_type: str) -> gpd.GeoDataFrame:
    """Create a normalised barrier GeoDataFrame from geometries."""
    geometries = [
        geometry for geometry in geometries if geometry is not None and not geometry.is_empty
    ]
    if not geometries:
        return _empty_barriers(crs=crs, barrier_type=barrier_type)

    return gpd.GeoDataFrame(
        {"barrier_type": [barrier_type] * len(geometries)},
        geometry=geometries,
        crs=crs,
    )


def _drop_tunnels(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Drop features tagged as tunnels; an absent tag or ``tunnel=no`` is not a tunnel."""
    if "tunnel" not in gdf.columns:
        return gdf
    tunnel = gdf["tunnel"]
    return gdf[tunnel.isna() | tunnel.isin(["no", 0, "0"])].copy()


def _geometries_to_lines(gdf: gpd.GeoDataFrame, barrier_type: str, crs: Any) -> gpd.GeoDataFrame:
    """Union and simplify a set of geometries into barrier line features."""
    if gdf.empty:
        return _empty_barriers(crs=crs, barrier_type=barrier_type)

    geometries = _simplify_barrier(_union_all(gdf.geometry))
    return _features_gdf(geometries, crs=crs, barrier_type=barrier_type)


def road_barriers_from_osm_features(
    roads_gdf: gpd.GeoDataFrame | None,
    crs: Any = None,
    *,
    include_primary: bool = False,
    include_secondary: bool = False,
) -> gpd.GeoDataFrame:
    """Build road barrier features from already-downloaded OSM highway features.

    Motorways and trunk roads, and primary roads with ``include_primary``, are ``"road"``
    barriers. Secondary roads, with ``include_secondary``, are ``"secondary_road"`` barriers,
    structuring too: including them is the one choice about them.
    """
    crs = _working_crs(crs, roads_gdf)
    roads = _as_projected(roads_gdf, crs)
    if roads.empty:
        return _empty_barriers(crs=crs, barrier_type="road")

    roads = _drop_tunnels(_ensure_column(roads, "highway"))
    major = set(ROAD_BARRIER_HIGHWAYS)
    if include_primary:
        major |= PRIMARY_ROAD_BARRIER_HIGHWAYS
    kinds = [(major, "road")]
    if include_secondary:
        kinds.append((SECONDARY_ROAD_BARRIER_HIGHWAYS, "secondary_road"))

    parts = [
        _geometries_to_lines(roads[roads["highway"].isin(values)], barrier_type=kind, crs=crs)
        for values, kind in kinds
    ]
    parts = [part for part in parts if not part.empty]
    if not parts:
        return _empty_barriers(crs=crs, barrier_type="road")
    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=crs)


def water_barriers_from_osm_features(
    *,
    waterways_gdf: gpd.GeoDataFrame | None = None,
    water_gdf: gpd.GeoDataFrame | None = None,
    coastline_gdf: gpd.GeoDataFrame | None = None,
    crs: Any = None,
    lakes_area: float = 50000,
    min_lake_boundary_length: float = 500,
    area: Any = None,
) -> gpd.GeoDataFrame:
    """Build water barrier features from already-downloaded OSM water features.

    A water barrier is an edge between water and land, as in Lynch: the shore of the water area.
    The water area joins the surfaces of rivers and canals (``natural=water`` with a ``water`` in
    ``RIVER_SURFACE_VALUES``), the lakes of more than ``lakes_area`` m² (the other
    ``natural=water``, not in ``EXCLUDED_WATER_VALUES``, with an outline of at least
    ``min_lake_boundary_length`` m), the docks (``waterway=dock``), the locks (a ``waterway``
    with ``lock=yes``, as wide as its ``width``) and the sea. Islands under 1 ha are water, and so
    is a gap under 50 m between waters (a dam, a lock's gates, surfaces mapped apart at a bridge,
    a narrower pier). The axis of a river or a canal (``waterway``) is a barrier only on land,
    where no surface is mapped, and not as a stub under 100 m off the water or a stretch of
    200 m at most joining two waters.

    ``area`` is the area the features were downloaded over: a polygon in longitude/latitude, as
    the ``polygon`` downloads take it, or a GeoSeries or GeoDataFrame. The sea is the part of it
    on the right of the coastline (OSM draws the coastline with the land on its left), and the
    water area and the axes stop at its edge, which is no shore: a river's surface or axis
    reaching beyond it comes whole from OSM, the water around it does not. Without ``area`` the
    sea is not known: the coastline is the shore where it meets land, not where it runs across
    a river's mouth.
    """
    barriers, _ = _water(
        waterways_gdf,
        water_gdf,
        coastline_gdf,
        crs,
        lakes_area=lakes_area,
        min_lake_boundary_length=min_lake_boundary_length,
        area=area,
    )
    return barriers


# Square metres: an island smaller than this is part of the water around it.
_ISLAND_MIN_AREA = 10000.0
# Metres: the water area is closed by this distance (grown by it, then shrunk), so that a gap
# narrower than twice it is water.
_WATER_CLOSING = 25.0
# Metres: the width of a lock whose ``width`` gives none.
_LOCK_WIDTH = 10.0
# Metres: an axis this near the water area runs on it, and an axis' end this near the water
# ends on it.
_AXIS_ON_WATER = 5.0
_END_ON_WATER = 15.0
# Metres: a piece of axis shorter than this with an end on the water is a stub; one of this
# length at most with both ends on it joins two waters.
_STUB = 100.0
_GAP_MAX = 200.0
# Metres: the width of the strips along either side of the coastline that tell the sea's side,
# and how near the download area's edge the water area's outline lies on it.
_SIDE_STRIP = 1.0
_ON_EDGE = 1.0


def _water(
    waterways_gdf: gpd.GeoDataFrame | None,
    water_gdf: gpd.GeoDataFrame | None,
    coastline_gdf: gpd.GeoDataFrame | None,
    crs: Any,
    *,
    lakes_area: float,
    min_lake_boundary_length: float,
    area: Any,
) -> tuple[gpd.GeoDataFrame, Any]:
    """The water barriers (``water_barriers_from_osm_features``) and the water area they bound,
    a geometry in their CRS, None without water."""
    crs = _working_crs(crs, waterways_gdf, water_gdf, coastline_gdf)
    waterways = _as_projected(waterways_gdf, crs)
    for column in ("waterway", "lock", "width"):
        waterways = _ensure_column(waterways, column)
    water = _ensure_column(_as_projected(water_gdf, crs), "water")
    coastline = _coastline_lines(coastline_gdf, crs)
    frames_crs = next(
        (frame.crs for frame in (waterways, water, coastline) if frame.crs is not None), None
    )
    download_area = _download_area(area, crs if crs is not None else frames_crs)
    # the coastline's ways joined into lines, each still drawn with the sea on its right
    coast = shapely.get_parts(
        shapely.line_merge(
            shapely.multilinestrings(shapely.get_parts(coastline.to_numpy())), directed=True
        )
    )
    water_area = _water_area(
        waterways, water, coast, download_area, lakes_area, min_lake_boundary_length
    )
    # the axes against all the water, beyond the download area too, where an axis still runs in
    # its river
    axes = _axes_on_land(waterways, water_area, coast)
    if water_area is not None and download_area is not None:
        # a polygon reaching beyond the download area comes whole, the water around it does not:
        # the water area stops at the area's edge
        clipped = shapely.get_parts(shapely.intersection(water_area, download_area))
        clipped = clipped[np.isin(shapely.get_type_id(clipped), (3, 6))]  # Polygon, MultiPolygon
        water_area = shapely.union_all(clipped) if len(clipped) else None
    if axes is not None and download_area is not None:
        axes = _lines_within(axes, download_area)

    lines: list[Any] = []
    if water_area is not None:
        shore = water_area.boundary
        if download_area is not None:
            shore = shapely.difference(shore, shapely.buffer(download_area.boundary, _ON_EDGE))
        lines.append(shore)
    if download_area is None and len(coast):
        # Without the sea, the coastline is the shore; where it runs along the water area (across
        # a river's mouth) the two have water on both sides.
        coast_line = shapely.union_all(coast)
        if water_area is not None:
            lines = [shapely.difference(lines[0], shapely.buffer(coast_line, _ON_EDGE))]
            coast_line = shapely.difference(coast_line, shapely.buffer(water_area, _ON_EDGE))
        lines.append(coast_line)
    if axes is not None:
        lines.append(axes)

    lines = [line for line in lines if not line.is_empty]
    if not lines:
        return _empty_barriers(crs=crs, barrier_type="water"), water_area
    merged = shapely.line_merge(shapely.union_all(lines))
    return _features_gdf(_simplify_barrier(merged), crs=crs, barrier_type="water"), water_area


def _download_area(area: Any, crs: Any) -> Any:
    """``area`` (see ``water_barriers_from_osm_features``) as one geometry in ``crs``; None
    without it."""
    if area is None:
        return None
    if isinstance(area, gpd.GeoDataFrame):
        area = area.geometry
    if isinstance(area, gpd.GeoSeries):
        series = area if area.crs is not None else area.set_crs("EPSG:4326")
    else:
        series = gpd.GeoSeries([area], crs="EPSG:4326")
    if crs is not None:
        series = series.to_crs(crs)
    geometry = series.union_all()
    return None if geometry is None or geometry.is_empty else geometry


def _lines_within(geometry: Any, download_area: Any, water_area: Any = None) -> Any:
    """The lines of ``geometry`` within ``download_area`` and off ``water_area`` (either may be
    None), None when no line is."""
    if download_area is not None:
        geometry = shapely.intersection(geometry, download_area)
    if water_area is not None:
        geometry = shapely.difference(geometry, water_area)
    parts = shapely.get_parts(shapely.get_parts(geometry))
    # a LineString, not a point it only touches, nor the empty line left of one all outside
    lines = parts[(shapely.get_type_id(parts) == 1) & ~shapely.is_empty(parts)]
    if not len(lines):
        return None
    return lines[0] if len(lines) == 1 else shapely.line_merge(shapely.multilinestrings(lines))


def _on_land_within(
    barriers: gpd.GeoDataFrame, download_area: Any, water_area: Any
) -> gpd.GeoDataFrame:
    """``barriers`` cut to ``download_area`` (OSM gives whole a way that reaches beyond it) and
    off ``water_area``: over the water, on a bridge, the edge is the water's."""
    if (download_area is None and water_area is None) or barriers.empty:
        return barriers
    cut = [_lines_within(geometry, download_area, water_area) for geometry in barriers.geometry]
    barriers = barriers.copy()
    barriers[barriers.geometry.name] = gpd.GeoSeries(cut, index=barriers.index, crs=barriers.crs)
    return barriers[barriers.geometry.notna()]


def _water_area(
    waterways: gpd.GeoDataFrame,
    water: gpd.GeoDataFrame,
    coast: np.ndarray,
    download_area: Any,
    lakes_area: float,
    min_lake_boundary_length: float,
) -> Any:
    """The water area (see ``water_barriers_from_osm_features``): the surfaces of rivers and
    canals, the lakes, the docks, the locks and the sea (``_sea``) joined, with their islands
    under ``_ISLAND_MIN_AREA`` and their gaps under twice ``_WATER_CLOSING`` filled. None
    without water."""
    surfaces = water[water.geom_type.isin(["Polygon", "MultiPolygon"])]
    rivers = surfaces.geometry[surfaces["water"].isin(RIVER_SURFACE_VALUES)]
    lakes = surfaces.geometry[~surfaces["water"].isin(EXCLUDED_WATER_VALUES)]
    lakes = lakes[(lakes.area > lakes_area) & (lakes.boundary.length >= min_lake_boundary_length)]
    polygonal = waterways.geom_type.isin(["Polygon", "MultiPolygon"])
    docks = waterways.geometry[polygonal & waterways["waterway"].isin(WATERWAY_AREA_VALUES)]
    locks = waterways[~polygonal & waterways["lock"].map(_tagged)]
    lock_areas = [
        shapely.buffer(geometry, _lock_width(width) / 2, cap_style="flat")
        for geometry, width in zip(locks.geometry, locks["width"], strict=True)
    ]
    sea = _sea(coast, download_area)
    parts = [*rivers, *lakes, *docks, *lock_areas, *([sea] if sea is not None else [])]
    if not parts:
        return None
    area = _without_islets(shapely.union_all(parts))
    closed = shapely.buffer(
        shapely.buffer(area, _WATER_CLOSING, quad_segs=4), -_WATER_CLOSING, quad_segs=4
    )
    # the closing only adds: joined with the area, which keeps its outline where no gap closes
    # (the buffers' arcs, drawn as chords, would cut its corners)
    area = _without_islets(shapely.union(area, closed))
    return None if area.is_empty else area


def _without_islets(area: Any) -> Any:
    """``area`` with its holes under ``_ISLAND_MIN_AREA`` filled."""
    return shapely.union_all(
        [
            Polygon(
                polygon.exterior,
                [ring for ring in polygon.interiors if Polygon(ring).area >= _ISLAND_MIN_AREA],
            )
            for polygon in shapely.get_parts(area)
            if isinstance(polygon, Polygon)
        ]
    )


def _lock_width(value: Any) -> float:
    """A lock's ``width`` in metres, its first number; ``_LOCK_WIDTH`` when it gives none."""
    if isinstance(value, str):
        match = re.match(r"\s*(\d+(?:\.\d+)?)", value)
        if match and float(match.group(1)) > 0:
            return float(match.group(1))
    elif isinstance(value, int | float) and not isinstance(value, bool) and value > 0:
        return float(value)
    return _LOCK_WIDTH


def _sea(coast: np.ndarray, download_area: Any) -> Any:
    """The sea within ``download_area``: the faces the coastline cuts it into that lie more on
    the coastline's right, where OSM draws the sea, than on its left. None without either."""
    if download_area is None or len(coast) == 0:
        return None
    # the coastline up to just beyond the area's edge, so that it crosses the edge and the
    # noding cuts the area there (a piece ending on the edge misses it by a rounding error)
    inside = shapely.intersection(coast, shapely.buffer(download_area, _ON_EDGE))
    inside = inside[~shapely.is_empty(inside)]
    if len(inside) == 0:
        return None
    noded = shapely.node(shapely.union_all([download_area.boundary, *inside]))
    faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(noded)))
    faces = faces[shapely.within(shapely.point_on_surface(faces), download_area)]
    right = shapely.union_all(shapely.buffer(coast, -_SIDE_STRIP, single_sided=True))
    left = shapely.union_all(shapely.buffer(coast, _SIDE_STRIP, single_sided=True))
    on_right = shapely.area(shapely.intersection(faces, right))
    on_left = shapely.area(shapely.intersection(faces, left))
    sea = faces[on_right > on_left]
    return shapely.union_all(sea) if len(sea) else None


def _axes_on_land(waterways: gpd.GeoDataFrame, water_area: Any, coast: np.ndarray) -> Any:
    """The axes of the rivers and canals of ``waterways`` (not their locks) on land: off the
    water area, without the stubs ending on the water (the area or the coastline) and the pieces
    joining two waters (``_STUB``, ``_GAP_MAX``). None without any."""
    axes = waterways.geometry[
        waterways["waterway"].isin(WATERWAY_BARRIER_VALUES)
        & ~waterways["lock"].map(_tagged)
        & waterways.geom_type.isin(["LineString", "MultiLineString"])
    ]
    if axes.empty:
        return None
    lines = shapely.union_all(axes.to_numpy())
    if water_area is not None:
        lines = shapely.difference(lines, shapely.buffer(water_area, _AXIS_ON_WATER))
    pieces = shapely.get_parts(shapely.line_merge(lines))
    pieces = pieces[shapely.length(pieces) > 0]
    shores = [geometry for geometry in (water_area, *coast) if geometry is not None]
    if shores and len(pieces):
        reach = shapely.union_all(shores)
        starts_on = shapely.dwithin(reach, shapely.get_point(pieces, 0), _END_ON_WATER)
        ends_on = shapely.dwithin(reach, shapely.get_point(pieces, -1), _END_ON_WATER)
        length = shapely.length(pieces)
        stub = (starts_on | ends_on) & (length < _STUB)
        gap = starts_on & ends_on & (length <= _GAP_MAX)
        pieces = pieces[~stub & ~gap]
    return shapely.union_all(pieces) if len(pieces) else None


def _coastline_lines(coastline_gdf: gpd.GeoDataFrame | None, crs: Any = None) -> gpd.GeoSeries:
    """The lines of ``coastline_gdf`` (``natural=coastline``) in ``crs``, each in the direction
    OSM draws it: the land on its left, the sea on its right."""
    coastline = _as_projected(coastline_gdf, crs)
    if coastline.empty:
        return gpd.GeoSeries([], crs=coastline.crs if coastline.crs is not None else crs)
    lines = coastline.geometry[coastline.geom_type.isin(["LineString", "MultiLineString"])]
    return lines.reset_index(drop=True)


def railway_barriers_from_osm_features(
    railways_gdf: gpd.GeoDataFrame | None,
    crs: Any = None,
    *,
    keep_light_rail: bool = False,
) -> gpd.GeoDataFrame:
    """Build railway barrier features from already-downloaded OSM railway features."""
    crs = _working_crs(crs, railways_gdf)
    railways = _as_projected(railways_gdf, crs)
    if railways.empty:
        return _empty_barriers(crs=crs, barrier_type="railway")

    railways = _ensure_column(railways, "railway")
    to_keep = set(RAILWAY_BARRIER_VALUES)
    if keep_light_rail:
        to_keep |= LIGHT_RAILWAY_BARRIER_VALUES

    railways = railways[railways["railway"].isin(to_keep)].copy()

    railways = _drop_tunnels(railways)

    if railways.empty:
        return _empty_barriers(crs=crs, barrier_type="railway")

    # The outline 10 m around the tracks and the areas they close (a yard, a loop): tracks under
    # 20 m apart, and the land between them, are one barrier.
    tracks = _union_all(railways.geometry)
    closed = shapely.polygonize(shapely.get_parts(tracks))
    outline = shapely.union_all([tracks, closed]).buffer(10).boundary
    return _features_gdf(_simplify_barrier(outline), crs=crs, barrier_type="railway")


def _park_barriers_from_osm_features(
    parks_gdf: gpd.GeoDataFrame | None,
    crs: Any = None,
    *,
    min_area: float = _PARKS_MIN_AREA,
) -> gpd.GeoDataFrame:
    """``park_barriers_from_osm_features``: each park of at least ``min_area`` is one ``"park"``
    barrier, its outline; parks are never merged, however near."""
    crs = _working_crs(crs, parks_gdf)
    parks = _as_projected(parks_gdf, crs)
    if parks.empty:
        return _empty_barriers(crs=crs, barrier_type="park")

    parks = _ensure_column(parks, "leisure")
    parks = parks[parks["leisure"].isin(PARK_LEISURE_VALUES)].copy()
    parks["area"] = parks.geometry.area
    parks = parks[parks["area"] >= min_area].copy()

    if parks.empty:
        return _empty_barriers(crs=crs, barrier_type="park")

    # A closing of each park on its own: its gaps and holes narrower than 20 m fill, and the
    # outline stays on its edge. A wider hole (an enclave, a pond) stays, a ring of its outline
    # and a hole of the park in _along_within_parks.
    closed = parks.geometry.buffer(10).buffer(-10)
    return _features_gdf(list(closed[~closed.is_empty].boundary), crs=crs, barrier_type="park")


def barriers_from_osm_features(
    *,
    roads_gdf: gpd.GeoDataFrame | None = None,
    waterways_gdf: gpd.GeoDataFrame | None = None,
    water_gdf: gpd.GeoDataFrame | None = None,
    coastline_gdf: gpd.GeoDataFrame | None = None,
    railways_gdf: gpd.GeoDataFrame | None = None,
    parks_gdf: gpd.GeoDataFrame | None = None,
    crs: Any = None,
    include_primary: bool = True,
    include_secondary: bool = False,
    lakes_area: float = 50000,
    parks_min_area: float | None = None,
    keep_light_rail: bool = False,
    area: Any = None,
) -> gpd.GeoDataFrame:
    """Build a combined cityImage barrier layer from already-downloaded OSM features: roads,
    water and railways (``barrier_type`` ``road``, ``secondary_road``, ``water``, ``railway``).

    The barrier rules measure areas, lengths and buffers in metres: a ``crs`` must be projected in
    metres, and with ``crs=None`` input in another CRS (longitude/latitude, feet, Mercator) is
    projected to the UTM zone of the joint extent, one CRS for every barrier type.

    ``area`` is the area the features were downloaded over, which tells where the sea is (see
    :func:`water_barriers_from_osm_features`). The barriers stop at its edge: OSM gives whole a
    way or a surface that reaches beyond it. Roads and railways are barriers on land only: over
    the water area, on a bridge, the edge is the shore; on land a bridge or a viaduct is still one.

    ``parks_gdf`` and ``parks_min_area`` are deprecated, removed in cityImage 4.0: parks are not
    Lynch's edges. Until then, parks given as ``parks_gdf`` are barriers of type ``park`` (those
    of at least ``parks_min_area`` m², 100 000 by default), with a ``FutureWarning``.
    """
    if parks_gdf is not None:
        warn_deprecated_argument("barriers_from_osm_features", "parks_gdf")
    if parks_min_area is not None:
        warn_deprecated_argument("barriers_from_osm_features", "parks_min_area")
    barriers, _ = _barriers_and_water(
        roads_gdf=roads_gdf,
        waterways_gdf=waterways_gdf,
        water_gdf=water_gdf,
        coastline_gdf=coastline_gdf,
        railways_gdf=railways_gdf,
        parks_gdf=parks_gdf,
        crs=crs,
        include_primary=include_primary,
        include_secondary=include_secondary,
        lakes_area=lakes_area,
        parks_min_area=parks_min_area,
        keep_light_rail=keep_light_rail,
        area=area,
    )
    return barriers


def _barriers_and_water(
    *,
    roads_gdf: gpd.GeoDataFrame | None,
    waterways_gdf: gpd.GeoDataFrame | None,
    water_gdf: gpd.GeoDataFrame | None,
    coastline_gdf: gpd.GeoDataFrame | None,
    railways_gdf: gpd.GeoDataFrame | None,
    crs: Any,
    include_primary: bool,
    include_secondary: bool,
    lakes_area: float,
    keep_light_rail: bool,
    area: Any,
    parks_gdf: gpd.GeoDataFrame | None = None,
    parks_min_area: float | None = None,
) -> tuple[gpd.GeoDataFrame, Any]:
    """``barriers_from_osm_features``, and the water area its water barriers bound (a geometry
    in its CRS, None without water). ``parks_gdf`` and ``parks_min_area`` are the deprecated
    arguments' (park barriers, until 4.0)."""
    crs = _working_crs(
        crs, roads_gdf, waterways_gdf, water_gdf, coastline_gdf, railways_gdf, parks_gdf
    )
    water, water_area = _water(
        waterways_gdf,
        water_gdf,
        coastline_gdf,
        crs,
        lakes_area=lakes_area,
        min_lake_boundary_length=500,
        area=area,
    )
    download_area = _download_area(area, crs)
    parts = [
        _on_land_within(
            road_barriers_from_osm_features(
                roads_gdf,
                crs=crs,
                include_primary=include_primary,
                include_secondary=include_secondary,
            ),
            download_area,
            water_area,
        ),
        water,
        _on_land_within(
            railway_barriers_from_osm_features(
                railways_gdf,
                crs=crs,
                keep_light_rail=keep_light_rail,
            ),
            download_area,
            water_area,
        ),
        # whole: a park's area is built from its outline (_park_areas), and a cut ring bounds none
        _park_barriers_from_osm_features(
            parks_gdf,
            crs=crs,
            min_area=_PARKS_MIN_AREA if parks_min_area is None else parks_min_area,
        ),
    ]
    parts = [part for part in parts if not part.empty]

    if not parts:
        empty = gpd.GeoDataFrame(
            {"barrierID": pd.Series(dtype="int64"), "barrier_type": pd.Series(dtype="object")},
            geometry=gpd.GeoSeries([], crs=crs),
            crs=crs,
        )
        return empty, water_area

    barriers = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=crs)
    barriers = barriers.reset_index(drop=True)
    barriers["barrierID"] = barriers.index.astype(int)
    return barriers, water_area


def _along_water(edges_gdf: gpd.GeoDataFrame, barriers_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Assign the water barriers (rivers, canals, lakes, the coastline) along each street segment.

    ``a_rivers`` lists the water barriers within 200 m along a street (see
    ``_barriers_along_edges``), which leaves out the water the street crosses; ``bridge`` is
    true for a street crossing water.
    """
    edges_gdf = edges_gdf.set_index("edgeID", drop=False)
    edges_gdf.index.name = None
    water = barriers_gdf[barriers_gdf["barrier_type"] == "water"]
    crossing = _crossing_barriers_all(edges_gdf.geometry, water)
    edges_gdf["bridge"] = [len(ids) > 0 for ids in crossing]
    edges_gdf["a_rivers"] = _barriers_along(edges_gdf, water, offset=200)
    return edges_gdf


def _along_within_parks(
    edges_gdf: gpd.GeoDataFrame, barriers_gdf: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Add ``w_parks``: the IDs of the parks whose area each street segment enters (not those it
    only touches).

    A park's area is rebuilt from its own outline (see `_park_areas`), so a street in a hole of
    a park (an enclave, a pond) is not within it; parks are never merged, so a street between
    two parks is within neither.
    """
    edges_gdf = edges_gdf.copy()  # so w_parks is not written into the caller's frame
    edges_gdf["w_parks"] = _crossing_barriers_all(edges_gdf.geometry, _park_areas(barriers_gdf))
    return edges_gdf


def _park_areas(barriers_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """The parks of a barrier layer as polygons, with their ``barrierID``.

    Each park's area is built from its own outline (the rows of its ``barrierID``): an inner
    ring is a hole of it. Another park is never a hole, even when it lies within. An outline
    that is not closed (clipped by a study area) bounds no area.
    """
    rings = barriers_gdf[barriers_gdf["barrier_type"] == "park"]
    ids: list[Any] = []
    areas: list[Any] = []
    for barrier_id, outline in rings.groupby("barrierID", sort=False).geometry:
        area = shapely.build_area(shapely.union_all(outline.to_numpy()))
        if not area.is_empty:
            ids.append(barrier_id)
            areas.append(area)
    return gpd.GeoDataFrame(
        {"barrierID": pd.Series(ids, dtype=rings["barrierID"].dtype)},
        geometry=gpd.GeoSeries(areas, crs=barriers_gdf.crs),
    )


def _barriers_along_one(
    ix_line: int,
    edges_gdf: gpd.GeoDataFrame,
    barriers_gdf: gpd.GeoDataFrame,
    edges_gdf_sindex: Any = None,
    offset: float = 100,
) -> list[int]:
    """Return the IDs of the barriers along one edge, ``edges_gdf.loc[ix_line]``.

    The rule is that of ``_barriers_along_edges``, which does every edge at once and is the
    one to use for a whole network. ``edges_gdf_sindex`` is not used (the edges' own spatial
    index is); it stays for the calls that pass it.
    """
    position = edges_gdf.index.get_loc(ix_line)
    return _barriers_along(edges_gdf, barriers_gdf, offset, positions=[position])[0]


def _barriers_along_edges(
    edges_gdf: gpd.GeoDataFrame,
    barriers_gdf: gpd.GeoDataFrame,
    offset: float = 100,
) -> pd.Series:
    """The IDs of the barriers along each street segment, as a Series indexed like ``edges_gdf``.

    A barrier is along a street when it comes within ``offset`` of it without touching or
    crossing it, and the straight line from the street's midpoint to the nearest point of the
    barrier crosses no other street near this one (one whose bounding box meets the street's
    ``offset`` buffer's). A barrier of several rows (one ``barrierID``) is judged as one: it is
    left out when any row meets the street, and listed once, where its first row is.
    """
    return pd.Series(
        _barriers_along(edges_gdf, barriers_gdf, offset), index=edges_gdf.index, dtype=object
    )


def _barriers_along(
    edges_gdf: gpd.GeoDataFrame,
    barriers_gdf: gpd.GeoDataFrame,
    offset: float,
    positions: list[int] | None = None,
) -> list[list[int]]:
    """Barriers along the edges at ``positions`` (all by default), in the barriers' order."""
    geometries = edges_gdf.geometry.to_numpy()
    if positions is None:
        positions = list(range(len(geometries)))
    if barriers_gdf.empty or not positions:
        return [[] for _ in positions]

    lines = geometries[positions]
    # 16 segments per quarter circle, as geometry.buffer(): shapely.buffer() defaults to 8, whose
    # coarser ends leave out a barrier a few centimetres inside the offset
    buffers = shapely.buffer(lines, offset, quad_segs=16)
    barrier_geometries = barriers_gdf.geometry.to_numpy()
    barrier_ids = barriers_gdf["barrierID"].to_numpy()

    # every (edge, barrier) pair within offset of the edge, without the barrier IDs that touch or
    # cross it
    line_ix, barrier_ix = barriers_gdf.sindex.query(buffers, predicate="intersects")
    meeting = shapely.intersects(lines[line_ix], barrier_geometries[barrier_ix])
    keep = _without_ids(line_ix, barrier_ix, meeting, barrier_ids)
    line_ix, barrier_ix = line_ix[keep], barrier_ix[keep]

    # the sight line from the edge's midpoint to the barrier's nearest point
    midpoints = shapely.line_interpolate_point(lines, 0.5, normalized=True)
    sight_lines = shapely.shortest_line(midpoints[line_ix], barrier_geometries[barrier_ix])

    # a pair is blocked by another edge crossing its sight line, among the edges whose bounding
    # box meets the edge's buffer's
    pair_ix, blocker_ix = edges_gdf.sindex.query(sight_lines, predicate="intersects")
    edge_positions = np.asarray(positions)[line_ix]
    not_itself = blocker_ix != edge_positions[pair_ix]
    pair_ix, blocker_ix = pair_ix[not_itself], blocker_ix[not_itself]
    blocker_bounds = shapely.bounds(geometries[blocker_ix])
    buffer_bounds = shapely.bounds(buffers)[line_ix[pair_ix]]
    near = (
        (blocker_bounds[:, 0] <= buffer_bounds[:, 2])
        & (blocker_bounds[:, 2] >= buffer_bounds[:, 0])
        & (blocker_bounds[:, 1] <= buffer_bounds[:, 3])
        & (blocker_bounds[:, 3] >= buffer_bounds[:, 1])
    )
    blocked = np.zeros(len(line_ix), dtype=bool)
    blocked[pair_ix[near]] = True

    return _ids_per_line(len(positions), line_ix[~blocked], barrier_ix[~blocked], barrier_ids)


def _without_ids(
    line_ix: np.ndarray, barrier_ix: np.ndarray, flagged: np.ndarray, barrier_ids: np.ndarray
) -> np.ndarray:
    """Which (line, barrier row) pairs to keep: not those of a barrier ID with any pair flagged
    for the line, so a barrier of several rows is judged as one."""
    flagged_ids = set(zip(line_ix[flagged], barrier_ids[barrier_ix[flagged]], strict=True))
    return np.array(
        [
            (line, barrier_ids[barrier]) not in flagged_ids
            for line, barrier in zip(line_ix, barrier_ix, strict=True)
        ],
        dtype=bool,
    )


def _ids_per_line(
    n_lines: int, line_ix: np.ndarray, barrier_ix: np.ndarray, barrier_ids: np.ndarray
) -> list[list[int]]:
    """Group barrier IDs by line, as Python ints: each ID once, in the order of its first row."""
    result: list[list[int]] = [[] for _ in range(n_lines)]
    ids = barrier_ids.tolist()
    order = np.lexsort((barrier_ix, line_ix))
    for line, barrier in zip(line_ix[order], barrier_ix[order], strict=True):
        if ids[barrier] not in result[line]:
            result[line].append(ids[barrier])
    return result


def structuring_barriers(barriers_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """The structuring barriers of ``barriers_gdf``: those that separate the parts of a city and
    bound its districts (``water``, ``railway``, ``road``, and ``secondary_road`` when the
    secondary roads were included), without parks, which bound places without dividing the
    city (cityImage builds none; a layer of one's own, as PedSimCity's, may hold them).

    The barriers that ``image_of_the_city``'s ``district_barriers`` use, so the ones to draw
    with the districts.
    """
    return barriers_gdf[barriers_gdf["barrier_type"] != "park"]


def _assign_structuring_barriers(
    edges_gdf: gpd.GeoDataFrame, barriers_gdf: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Add boolean ``sep_barr``: whether a street crosses a structuring barrier
    (:func:`structuring_barriers`: water, railway, major road, secondary road when included; not
    a park)."""
    edges_gdf = edges_gdf.copy()
    structuring = structuring_barriers(barriers_gdf)
    crossing = _crossing_barriers_all(edges_gdf.geometry, structuring)
    edges_gdf["sep_barr"] = [len(ids) > 0 for ids in crossing]
    return edges_gdf


def _crossing_barriers(line_geometry: LineString, barriers_gdf: gpd.GeoDataFrame) -> list[int]:
    """Return IDs of barriers crossing a line, excluding boundary touches."""
    return _crossing_barriers_all(gpd.GeoSeries([line_geometry]), barriers_gdf)[0]


def _within_parks(line_geometry: LineString, park_polygons: gpd.GeoDataFrame) -> list[int]:
    """Return IDs of parks intersecting a line, excluding boundary-touching parks."""
    return _crossing_barriers_all(gpd.GeoSeries([line_geometry]), park_polygons)[0]


def _crossing_barriers_all(lines: gpd.GeoSeries, barriers_gdf: gpd.GeoDataFrame) -> list[list[int]]:
    """For each line, the IDs of the barriers it intersects, without those it only touches.

    A barrier ID with any row touching the line is left out, as are its other rows.
    """
    if barriers_gdf.empty or len(lines) == 0:
        return [[] for _ in range(len(lines))]
    line_geometries = lines.to_numpy()
    barrier_geometries = barriers_gdf.geometry.to_numpy()
    barrier_ids = barriers_gdf["barrierID"].to_numpy()

    line_ix, barrier_ix = barriers_gdf.sindex.query(line_geometries, predicate="intersects")
    touching = shapely.touches(line_geometries[line_ix], barrier_geometries[barrier_ix])
    keep = _without_ids(line_ix, barrier_ix, touching, barrier_ids)
    return _ids_per_line(len(line_geometries), line_ix[keep], barrier_ix[keep], barrier_ids)


def _simplify_barrier(geometries: Any) -> list[Any]:
    """Return line-like barrier geometries from a Shapely geometry collection."""
    if geometries is None or geometries.is_empty:
        return []

    if isinstance(geometries, Polygon):
        return [geometries.boundary]

    if isinstance(geometries, LineString):
        return [geometries]

    if isinstance(geometries, MultiLineString):
        return list(geometries.geoms)

    if isinstance(geometries, MultiPolygon):
        return list(geometries.boundary.geoms)

    if isinstance(geometries, GeometryCollection):
        features = list(geometries.geoms)
        for index, feature in enumerate(features):
            if isinstance(feature, Polygon):
                features[index] = feature.boundary
        return features

    return []


# Moved to PedSimCity: public until cityImage 4.0, with a FutureWarning.


def along_water(edges_gdf: gpd.GeoDataFrame, barriers_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Deprecated, removed in cityImage 4.0 (along_water moves to PedSimCity). Assign the water
    barriers (rivers, canals, lakes, the coastline) along each street segment.
    """
    warn_moved_out("along_water")
    return _along_water(edges_gdf, barriers_gdf)


def park_barriers_from_osm_features(
    parks_gdf: gpd.GeoDataFrame | None,
    crs: Any = None,
    *,
    min_area: float = _PARKS_MIN_AREA,
) -> gpd.GeoDataFrame:
    """Deprecated, removed in cityImage 4.0 (parks are not Lynch's edges; they are PedSimCity's).
    Build park barrier features from already-downloaded OSM leisure features: each park of at
    least ``min_area`` is one ``"park"`` barrier, its outline; parks are never merged, however
    near.
    """
    warn_moved_out("park_barriers_from_osm_features")
    return _park_barriers_from_osm_features(parks_gdf, crs, min_area=min_area)


def along_within_parks(
    edges_gdf: gpd.GeoDataFrame, barriers_gdf: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Deprecated, removed in cityImage 4.0 (along_within_parks moves to PedSimCity). Add
    ``w_parks``: the IDs of the parks whose area each street segment enters (not those it only
    touches).
    """
    warn_moved_out("along_within_parks")
    return _along_within_parks(edges_gdf, barriers_gdf)


def barriers_along(
    ix_line: int,
    edges_gdf: gpd.GeoDataFrame,
    barriers_gdf: gpd.GeoDataFrame,
    edges_gdf_sindex: Any = None,
    offset: float = 100,
) -> list[int]:
    """Deprecated, removed in cityImage 4.0 (barriers_along moves to PedSimCity). Return the IDs of
    the barriers along one edge, ``edges_gdf.loc[ix_line]``.
    """
    warn_moved_out("barriers_along")
    return _barriers_along_one(ix_line, edges_gdf, barriers_gdf, edges_gdf_sindex, offset)


def barriers_along_edges(
    edges_gdf: gpd.GeoDataFrame,
    barriers_gdf: gpd.GeoDataFrame,
    offset: float = 100,
) -> pd.Series:
    """Deprecated, removed in cityImage 4.0 (barriers_along_edges moves to PedSimCity). The IDs of
    the barriers along each street segment, as a Series indexed like ``edges_gdf``.
    """
    warn_moved_out("barriers_along_edges")
    return _barriers_along_edges(edges_gdf, barriers_gdf, offset)


def assign_structuring_barriers(
    edges_gdf: gpd.GeoDataFrame, barriers_gdf: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Deprecated, removed in cityImage 4.0 (assign_structuring_barriers moves to PedSimCity). Add
    boolean ``sep_barr``: whether a street crosses a structuring barrier
    (:func:`structuring_barriers`: water, railway, major road, secondary road when included; not a
    park).
    """
    warn_moved_out("assign_structuring_barriers")
    return _assign_structuring_barriers(edges_gdf, barriers_gdf)
