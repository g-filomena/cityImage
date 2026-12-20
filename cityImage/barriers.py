"""Lynchian barrier extraction and assignment.

This module preserves cityImage's barrier semantics while delegating raw OSM
feature retrieval to external libraries such as OSMnx.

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
    box,
)
from shapely.ops import polygonize_full, unary_union

ROAD_BARRIER_HIGHWAYS = {"trunk", "motorway"}
PRIMARY_ROAD_BARRIER_HIGHWAYS = {"primary"}
SECONDARY_ROAD_BARRIER_HIGHWAYS = {"secondary"}
WATERWAY_BARRIER_VALUES = {"river", "canal"}
EXCLUDED_WATER_VALUES = {
    "river",
    "stream",
    "canal",
    "riverbank",
    "reflecting_pool",
    "reservoir",
    "bay",
}
RAILWAY_BARRIER_VALUES = {"rail"}
LIGHT_RAILWAY_BARRIER_VALUES = {"light_rail", "tram"}
PARK_LEISURE_VALUES = {"park"}


def barrier_osm_feature_tags(
    *,
    include_primary: bool = True,
    include_secondary: bool = False,
    keep_light_rail: bool = False,
) -> dict[str, dict[str, Any]]:
    """Return the OSM tag queries for the features the barrier extractors keep.

    Each query names only the values its extractor retains, so a download fetches
    motorways rather than every highway feature, parks rather than every leisure
    feature. Pass the same flags as to :func:`barriers_from_osm_features`.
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
        "waterways_gdf": {"waterway": sorted(WATERWAY_BARRIER_VALUES)},
        "water_gdf": {"natural": "water"},
        "coastline_gdf": {"natural": "coastline"},
        "railways_gdf": {"railway": sorted(railways)},
        "parks_gdf": {"leisure": sorted(PARK_LEISURE_VALUES)},
    }


def _empty_barriers(crs: Any = None, barrier_type: str | None = None) -> gpd.GeoDataFrame:
    """Return an empty barrier GeoDataFrame."""
    data: dict[str, Any] = {"barrier_type": []}
    if barrier_type is not None:
        data["barrier_type"] = pd.Series(dtype="object")
    return gpd.GeoDataFrame(data, geometry=gpd.GeoSeries([], crs=crs), crs=crs)


def _resolve_crs(crs: Any, *frames: gpd.GeoDataFrame | None) -> Any:
    """Return ``crs``, or the local UTM zone when none is given and the input is longitude/latitude.

    The barrier rules measure areas, lengths and buffers in CRS units, which on longitude/latitude
    input are degrees: lakes and parks would fall below every area threshold and a 10-unit buffer
    would spread a railway over 20 degrees. Such input is projected to its UTM zone, as
    ``buildings_from_osm`` and ``network_from_osm`` do. Input without a CRS is used as it is, in
    its own units.
    """
    if crs is not None:
        return crs
    geographic = [
        frame
        for frame in frames
        if isinstance(frame, gpd.GeoDataFrame)
        and not frame.empty
        and frame.crs is not None
        and frame.crs.is_geographic
    ]
    if not geographic:
        return None
    # The zone of the frames' joint extent, found from their bounding boxes alone.
    extents = [
        gpd.GeoSeries([box(*frame.total_bounds)], crs=frame.crs).to_crs("EPSG:4326")
        for frame in geographic
    ]
    return gpd.GeoSeries(pd.concat(extents, ignore_index=True), crs="EPSG:4326").estimate_utm_crs()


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
    barriers. Secondary roads, with ``include_secondary``, are ``"secondary_road"`` barriers:
    edges of the image, but not structuring ones (see :func:`assign_structuring_barriers`).
    """
    crs = _resolve_crs(crs, roads_gdf)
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
    lakes_area: float = 1000,
    min_lake_boundary_length: float = 500,
) -> gpd.GeoDataFrame:
    """Build water barrier features from already-downloaded OSM water features."""
    crs = _resolve_crs(crs, waterways_gdf, water_gdf, coastline_gdf)
    parts: list[gpd.GeoDataFrame] = []

    waterways = _as_projected(waterways_gdf, crs)
    if not waterways.empty:
        waterways = _ensure_column(waterways, "waterway")
        waterways = waterways[waterways["waterway"].isin(WATERWAY_BARRIER_VALUES)].copy()
        parts.append(_geometries_to_lines(waterways, barrier_type="water", crs=crs))

    water = _as_projected(water_gdf, crs)
    if not water.empty:
        if "water" in water.columns:
            water = water[~water["water"].isin(EXCLUDED_WATER_VALUES)].copy()
        water["area"] = water.geometry.area
        water = water[water["area"] > lakes_area].copy()
        lakes = _geometries_to_lines(water, barrier_type="water", crs=crs)
        if not lakes.empty:
            lakes["length"] = lakes.geometry.length
            lakes = lakes[lakes["length"] >= min_lake_boundary_length].drop(columns=["length"])
        parts.append(lakes)

    coastline = _as_projected(coastline_gdf, crs)
    if not coastline.empty:
        parts.append(_geometries_to_lines(coastline, barrier_type="water", crs=crs))

    parts = [part for part in parts if not part.empty]
    if not parts:
        return _empty_barriers(crs=crs, barrier_type="water")

    water_all = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=crs)
    return _geometries_to_lines(water_all, barrier_type="water", crs=crs)


def railway_barriers_from_osm_features(
    railways_gdf: gpd.GeoDataFrame | None,
    crs: Any = None,
    *,
    keep_light_rail: bool = False,
) -> gpd.GeoDataFrame:
    """Build railway barrier features from already-downloaded OSM railway features."""
    crs = _resolve_crs(crs, railways_gdf)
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

    railway_union = _union_all(railways.geometry)
    polygons = polygonize_full(railway_union)
    railway_boundary = unary_union(polygons).buffer(10).boundary
    return _features_gdf(_simplify_barrier(railway_boundary), crs=crs, barrier_type="railway")


def park_barriers_from_osm_features(
    parks_gdf: gpd.GeoDataFrame | None,
    crs: Any = None,
    *,
    min_area: float = 100000,
) -> gpd.GeoDataFrame:
    """Build park barrier features from already-downloaded OSM leisure features."""
    crs = _resolve_crs(crs, parks_gdf)
    parks = _as_projected(parks_gdf, crs)
    if parks.empty:
        return _empty_barriers(crs=crs, barrier_type="park")

    parks = _ensure_column(parks, "leisure")
    parks = parks[parks["leisure"].isin(PARK_LEISURE_VALUES)].copy()
    parks["area"] = parks.geometry.area
    parks = parks[parks["area"] >= min_area].copy()

    if parks.empty:
        return _empty_barriers(crs=crs, barrier_type="park")

    # A closing: parks less than 20 m apart merge, holes narrower than 20 m fill, and the outline
    # stays on the park's edge. A wider hole (an enclave, a pond) stays: its ring is a park
    # barrier of its own, and a hole of the park in along_within_parks.
    park_boundary = _union_all(parks.geometry).buffer(10).buffer(-10).boundary
    return _features_gdf(_simplify_barrier(park_boundary), crs=crs, barrier_type="park")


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
    lakes_area: float = 1000,
    parks_min_area: float = 100000,
    keep_light_rail: bool = False,
) -> gpd.GeoDataFrame:
    """Build a combined cityImage barrier layer from already-downloaded OSM features.

    With ``crs=None``, longitude/latitude input is projected to its local UTM zone, one CRS for
    every barrier type.
    """
    crs = _resolve_crs(
        crs, roads_gdf, waterways_gdf, water_gdf, coastline_gdf, railways_gdf, parks_gdf
    )
    parts = [
        road_barriers_from_osm_features(
            roads_gdf,
            crs=crs,
            include_primary=include_primary,
            include_secondary=include_secondary,
        ),
        water_barriers_from_osm_features(
            waterways_gdf=waterways_gdf,
            water_gdf=water_gdf,
            coastline_gdf=coastline_gdf,
            crs=crs,
            lakes_area=lakes_area,
        ),
        railway_barriers_from_osm_features(
            railways_gdf,
            crs=crs,
            keep_light_rail=keep_light_rail,
        ),
        park_barriers_from_osm_features(
            parks_gdf,
            crs=crs,
            min_area=parks_min_area,
        ),
    ]
    parts = [part for part in parts if not part.empty]

    if not parts:
        return gpd.GeoDataFrame(
            {"barrierID": pd.Series(dtype="int64"), "barrier_type": pd.Series(dtype="object")},
            geometry=gpd.GeoSeries([], crs=crs),
            crs=crs,
        )

    barriers = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=crs)
    barriers = barriers.reset_index(drop=True)
    barriers["barrierID"] = barriers.index.astype(int)
    return barriers


def along_water(edges_gdf: gpd.GeoDataFrame, barriers_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Assign the water barriers along each street segment.

    ``a_rivers`` lists the water barriers within 200 m along a street (see
    :func:`barriers_along_edges`), which leaves out the water the street crosses; ``bridge`` is
    true for a street crossing water.
    """
    edges_gdf = edges_gdf.set_index("edgeID", drop=False)
    edges_gdf.index.name = None
    water = barriers_gdf[barriers_gdf["barrier_type"].isin(["water"])]
    crossing = _crossing_barriers_all(edges_gdf.geometry, water)
    edges_gdf["bridge"] = [len(ids) > 0 for ids in crossing]
    edges_gdf["a_rivers"] = _barriers_along(edges_gdf, water, offset=200)
    return edges_gdf


def along_within_parks(
    edges_gdf: gpd.GeoDataFrame, barriers_gdf: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Add ``w_parks``: the IDs of the parks whose area each street segment enters (not those it
    only touches).

    A park's area is rebuilt from all the park rings at once (see `_park_areas`), so a
    street in a hole of a park (an enclave, a pond) is not within it.
    """
    edges_gdf = edges_gdf.copy()  # so w_parks is not written into the caller's frame
    edges_gdf["w_parks"] = _crossing_barriers_all(edges_gdf.geometry, _park_areas(barriers_gdf))
    return edges_gdf


def _park_areas(barriers_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """The parks of a barrier layer as polygons, with the ``barrierID`` of their outline.

    The park barriers are the rings of the parks' outlines. The polygons are built from all the
    rings at once, so a ring within another is a hole of it (and a ring within that hole a park
    again). Each polygon takes the ID of the ring that runs along most of its exterior. A ring
    that is not closed (an outline clipped by a study area) bounds no area.
    """
    rings = barriers_gdf[barriers_gdf["barrier_type"] == "park"]
    columns = {"barrierID": pd.Series(dtype="int64")}
    if rings.empty:
        return gpd.GeoDataFrame(columns, geometry=gpd.GeoSeries([], crs=barriers_gdf.crs))
    built = shapely.build_area(shapely.union_all(rings.geometry.to_numpy()))
    areas = [area for area in shapely.get_parts(built) if not area.is_empty]
    ring_geometries = rings.geometry.to_numpy()
    ring_ids = rings["barrierID"].to_numpy()
    ids = []
    for area in areas:
        candidates = rings.sindex.query(area.exterior, predicate="intersects")
        overlap = shapely.length(shapely.intersection(ring_geometries[candidates], area.exterior))
        ids.append(ring_ids[candidates[np.argmax(overlap)]])
    return gpd.GeoDataFrame(
        {"barrierID": pd.Series(ids, dtype=ring_ids.dtype)},
        geometry=gpd.GeoSeries(areas, crs=barriers_gdf.crs),
    )


def barriers_along(
    ix_line: int,
    edges_gdf: gpd.GeoDataFrame,
    barriers_gdf: gpd.GeoDataFrame,
    edges_gdf_sindex: Any = None,
    offset: float = 100,
) -> list[int]:
    """Return the IDs of the barriers along one edge, ``edges_gdf.loc[ix_line]``.

    The rule is that of :func:`barriers_along_edges`, which does every edge at once and is the
    one to use for a whole network. ``edges_gdf_sindex`` is not used (the edges' own spatial
    index is); it stays for the calls that pass it.
    """
    position = edges_gdf.index.get_loc(ix_line)
    return _barriers_along(edges_gdf, barriers_gdf, offset, positions=[position])[0]


def barriers_along_edges(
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


_NON_STRUCTURING_BARRIER_TYPES = ("secondary_road", "park")


def _structuring_barriers(barriers_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """The structuring barriers: those that separate the parts of a city (water, railways, major
    roads), without parks and secondary roads, which bound places without dividing the city."""
    return barriers_gdf[~barriers_gdf["barrier_type"].isin(_NON_STRUCTURING_BARRIER_TYPES)]


def assign_structuring_barriers(
    edges_gdf: gpd.GeoDataFrame,
    barriers_gdf: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Add boolean ``sep_barr``: whether a street crosses a structuring barrier (water, railway,
    major road; not a park or a secondary road)."""
    edges_gdf = edges_gdf.copy()
    crossing = _crossing_barriers_all(edges_gdf.geometry, _structuring_barriers(barriers_gdf))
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
