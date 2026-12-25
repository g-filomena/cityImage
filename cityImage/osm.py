"""OSM bridge helpers for cityImage.

OSMnx owns raw OSM acquisition. cityImage owns conversion from OSMnx outputs
into cityImage schemas and downstream semantics.

This module is lazily exposed from ``cityImage.__init__``. Importing
``cityImage`` does not import OSMnx.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import geopandas as gpd
import osmnx as ox
import pandas as pd
from shapely.geometry import Point

from ._deprecation import warn_deprecated_argument
from .adapters import standardize_buildings_gdf
from .barriers import PARK_LEISURE_VALUES, _barriers_and_water, barrier_osm_feature_tags
from .data_utils import _is_missing_scalar
from .geometry import _areas, _metric_crs, multipolygons_to_polygons
from .landuse import classify_raw_land_uses_into_osm_groups, raw_land_uses_from_osm
from .network import _resolve_list_edges_gdf, reset_index_graph_gdfs

OSM_DOWNLOAD_METHODS = {"OSMplace", "distance_from_address", "distance_from_point", "polygon"}
DEFAULT_NETWORK_METADATA_COLUMNS = (
    "name",
    "highway",
    "oneway",
    "lanes",
    "maxspeed",
    "bridge",
    "tunnel",
    "lit",
    "surface",
)

WALK_NETWORK_TYPES = {"walk", "foot", "pedestrian"}

# OSMnx's walk filter without its ``sidewalk*=separate`` exclusions, which drop a street whose
# sidewalk is drawn as a way of its own (and leave a hole where that sidewalk is not drawn), and
# without ``motorroad=yes`` roads, closed to pedestrians. The second query adds the cycleways open
# to pedestrians; OSMnx joins the two.
WALK_FILTER = [
    '["highway"]["area"!~"yes"]["access"!~"private"]'
    '["highway"!~"abandoned|bus_guideway|construction|cycleway|motor|no|planned|platform|proposed'
    '|raceway|razed|rest_area|services"]'
    '["foot"!~"no"]["service"!~"private"]["motorroad"!~"yes"]',
    '["highway"="cycleway"]["area"!~"yes"]["access"!~"private"]'
    '["foot"~"^(yes|designated|permissive|destination|official)$"]',
]


def _empty_osm_features(tags, crs=None):
    """Return an empty OSM-like GeoDataFrame for missing Overpass results."""
    columns = list(tags.keys()) if isinstance(tags, dict) else []
    return gpd.GeoDataFrame({column: [] for column in columns}, geometry=[], crs=crs or "EPSG:4326")


def _empty_network(crs=None) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Return an empty cityImage-style network."""
    output_crs = crs or "EPSG:4326"
    empty_edges = gpd.GeoDataFrame(
        columns=["edgeID", "u", "v", "key", "length"],
        geometry=[],
        crs=output_crs,
    )
    empty_nodes = gpd.GeoDataFrame(
        columns=["nodeID", "x", "y", "z"],
        geometry=[],
        crs=output_crs,
    )
    return empty_nodes, empty_edges


def _distance_arg(distance: float | None, download_method: str) -> float | None:
    """Return distance unchanged, but do not silently invent one."""
    if download_method in {"distance_from_address", "distance_from_point"} and distance is None:
        raise ValueError(
            "distance is required when download_method is "
            f"{download_method!r}; pass an explicit distance in metres"
        )
    return distance


def _required_distance(distance: float | None, download_method: str) -> float:
    """The distance of a distance-based download method, which must be given."""
    checked = _distance_arg(distance, download_method)
    if checked is None:
        raise ValueError(f"distance is required when download_method is {download_method!r}")
    return checked


def _unit_overlaps_for_land_uses(value):
    """Equal overlap weights, one per entry of a land-use list (none for no land use). A missing
    entry (None, NaN) is not a land use: it takes no share, so the weights stay aligned with the
    entries and the known ones share the building."""
    if isinstance(value, tuple | set | list):
        values = list(value)
    elif _is_missing_scalar(value):
        values = []
    else:
        values = [value]

    known = [not _is_missing_scalar(item) for item in values]
    if not any(known):
        return [0.0] * len(values)

    weight = 1.0 / sum(known)
    return [weight if is_known else 0.0 for is_known in known]


def _validate_download_method(download_method: str) -> None:
    if download_method not in OSM_DOWNLOAD_METHODS:
        raise ValueError(
            f"download_method must be one of: {', '.join(sorted(OSM_DOWNLOAD_METHODS))}"
        )


def _no_matching_data(exc: Exception) -> bool:
    """Whether an error of an OSMnx download means that the area has nothing to download (an
    empty layer), and not that the server answered without data.

    OSMnx raises ``InsufficientResponseError`` for both. A server too busy to answer sends a
    page that is not JSON (an HTML page with status 200); OSMnx then raises it from the
    ``JSONDecodeError``, a ``ValueError``. That is an error, not an empty area, and it is raised
    again, so that a city is not built without its barriers or buildings.
    """
    if exc.__class__.__name__ != "InsufficientResponseError":
        return False
    if isinstance(exc.__cause__, ValueError):
        raise RuntimeError(
            "the OpenStreetMap server answered without data (it may be busy); try again later"
        ) from exc
    return True


def features_from_osm(
    query: Any,
    tags: Mapping[str, Any],
    *,
    download_method: str = "OSMplace",
    distance: float | None = None,
    crs: Any = None,
) -> gpd.GeoDataFrame:
    """Download raw OSM features through OSMnx and optionally project them.

    OSMnx owns acquisition. cityImage keeps this wrapper to centralise the
    download-method dispatch used by the OSM bridge helpers. With ``crs=None`` the features stay
    in longitude/latitude, as downloaded; a ``crs`` must be projected in metres.
    """
    crs = _metric_crs(crs)  # before downloading: a refused CRS costs no query
    _validate_download_method(download_method)
    osm_tags = dict(tags)

    try:
        if download_method == "OSMplace":
            features = ox.features_from_place(query, tags=osm_tags)
        elif download_method == "distance_from_address":
            features = ox.features_from_address(
                query,
                tags=osm_tags,
                dist=_required_distance(distance, download_method),
            )
        elif download_method == "distance_from_point":
            features = ox.features_from_point(
                query,
                tags=osm_tags,
                dist=_required_distance(distance, download_method),
            )
        elif download_method == "polygon":
            features = ox.features_from_polygon(query, tags=osm_tags)
        else:
            raise ValueError(f"Unknown download_method: {download_method}")
    except Exception as exc:
        if not _no_matching_data(exc):
            raise
        features = _empty_osm_features(tags, crs="EPSG:4326")

    if crs is not None and not features.empty:
        features = features.to_crs(crs)
    elif crs is not None:
        features = features.set_crs("EPSG:4326", allow_override=True).to_crs(crs)

    return features


def _tag_values(value: Any) -> list[str] | bool:
    """A tag query's value as OSMnx reads it: ``True`` (any value) or a list of values."""
    if value is True:
        return True
    return [value] if isinstance(value, str) else list(value)


def _combined_tags(tags_by_name: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """One tags query asking for every feature any of ``tags_by_name`` asks for."""
    combined: dict[str, Any] = {}
    for tags in tags_by_name.values():
        for key, value in tags.items():
            values = _tag_values(value)
            current = combined.get(key, [])
            if isinstance(values, bool) or current is True:
                combined[key] = True
            else:
                combined[key] = sorted({*current, *values})
    return combined


def _matches_tags(features: gpd.GeoDataFrame, tags: Mapping[str, Any]) -> pd.Series:
    """The rows carrying at least one of ``tags``, matched as OSMnx matches a tags query."""
    matches = pd.Series(False, index=features.index)
    for key, value in tags.items():
        if key not in features.columns:
            continue
        values = _tag_values(value)
        column = features[key]
        matches |= column.notna() if values is True else column.isin(values)
    return matches


def _features_by_tags(
    features: gpd.GeoDataFrame, tags_by_name: Mapping[str, Mapping[str, Any]]
) -> dict[str, gpd.GeoDataFrame]:
    """Split one download made with :func:`_combined_tags` into a frame per query, as each
    query alone would have returned it: the rows it matches, the columns those rows fill."""
    split: dict[str, gpd.GeoDataFrame] = {}
    geometry = features.geometry.name
    for name, tags in tags_by_name.items():
        rows = features[_matches_tags(features, tags)]
        if rows.empty:
            split[name] = _empty_osm_features(tags, crs=features.crs)
            continue
        filled = [c for c in rows.columns if c == geometry or rows[c].notna().any()]
        split[name] = rows[filled].copy()
    return split


def _network_from_osmnx_graph(
    graph: Any,
    ox: Any,
    crs: Any,
    metadata_columns: Sequence[str],
    dict_columns: Mapping[str, str | None] | None,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Convert an OSMnx graph while preserving legacy cityImage semantics."""
    graph = ox.project_graph(graph, to_crs=crs) if crs is not None else ox.project_graph(graph)
    graph_crs = crs or graph.graph.get("crs")

    nodes_gdf = ox.graph_to_gdfs(
        graph,
        nodes=True,
        edges=False,
        node_geometry=True,
        fill_edge_geometry=False,
    )
    edges_gdf = ox.graph_to_gdfs(
        graph,
        nodes=False,
        edges=True,
        node_geometry=False,
        fill_edge_geometry=True,
    )

    if nodes_gdf.empty or edges_gdf.empty:
        return _empty_network(graph_crs)

    nodes_gdf = nodes_gdf.drop(["highway", "ref"], axis=1, errors="ignore")
    edges_gdf = edges_gdf.reset_index()
    # the length of the projected geometry, as everywhere else in cityImage (OSMnx's own
    # ``length`` is metres along the ground, measured before projecting)
    edges_gdf["length"] = edges_gdf.geometry.length
    nodes_gdf["nodeID"] = nodes_gdf.index
    nodes_gdf, edges_gdf = reset_index_graph_gdfs(nodes_gdf, edges_gdf, nodeID="nodeID")

    if "geometry" not in nodes_gdf.columns:
        nodes_gdf = gpd.GeoDataFrame(
            nodes_gdf,
            geometry=[Point(xy) for xy in zip(nodes_gdf["x"], nodes_gdf["y"], strict=False)],
            crs=graph_crs,
        )

    new_columns: list[str] = []
    for key, value in (dict_columns or {}).items():
        if value is not None:
            if value not in edges_gdf.columns:
                raise ValueError(f"dict_columns maps {key!r} to missing column {value!r}")
            edges_gdf[key] = edges_gdf[value]
            new_columns.append(key)

    other_columns = [column for column in metadata_columns if column in edges_gdf.columns]
    to_keep = ["edgeID", "u", "v", "key", "geometry", "length", *new_columns, *other_columns]
    # Preserve order while avoiding duplicate columns when dict mappings target metadata names.
    to_keep = list(dict.fromkeys(to_keep))
    edges_gdf = edges_gdf[to_keep].copy()
    edges_gdf = _resolve_list_edges_gdf(edges_gdf)

    nodes_gdf = nodes_gdf[["nodeID", "x", "y", "geometry"]].copy()
    nodes_gdf["x"] = nodes_gdf.geometry.apply(lambda geom: geom.coords[0][0])
    nodes_gdf["y"] = nodes_gdf.geometry.apply(lambda geom: geom.coords[0][1])
    if len(nodes_gdf.geometry.iloc[0].coords[0]) > 2:
        nodes_gdf["z"] = nodes_gdf.geometry.apply(lambda geom: geom.coords[0][2])
    else:
        nodes_gdf["z"] = 0.0  # 2D network: ground level, as a building without a base

    nodes_gdf = nodes_gdf[nodes_gdf.nodeID.isin(pd.unique(edges_gdf[["u", "v"]].values.ravel()))]
    return nodes_gdf, edges_gdf


def network_from_osm(
    query: Any,
    *,
    download_method: str = "OSMplace",
    network_type: str = "all",
    crs: Any = None,
    distance: float | None = None,
    metadata_columns: Sequence[str] = DEFAULT_NETWORK_METADATA_COLUMNS,
    dict_columns: Mapping[str, str | None] | None = None,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Download an OSM network and convert it to cityImage network schema.

    OSMnx owns graph acquisition and projection; cityImage converts the graph to its node/edge
    schema and keeps the selected metadata. ``network_type="walk"`` (or ``"foot"``,
    ``"pedestrian"``) downloads with :data:`WALK_FILTER`, both directions walkable.

    ``crs=None`` projects to the local UTM zone; a ``crs`` must be projected in metres (degrees,
    feet and world Mercator projections, Web Mercator included, raise a ValueError, before
    anything is downloaded). The edges' ``length`` is the length of their geometry in the CRS, as
    everywhere else in cityImage, not OSMnx's (metres along the ground, measured before
    projecting): the two differ slightly in a UTM CRS.
    """
    crs = _metric_crs(crs)
    _validate_download_method(download_method)

    filter_kwargs: dict[str, Any] = {}
    if network_type in WALK_NETWORK_TYPES:
        # "walk" is one of OSMnx's bidirectional network types: one-way streets are walkable both
        # ways.
        network_type = "walk"
        filter_kwargs["custom_filter"] = WALK_FILTER

    try:
        if download_method == "OSMplace":
            graph = ox.graph_from_place(
                query,
                network_type=network_type,
                retain_all=True,
                simplify=True,
                **filter_kwargs,
            )
        elif download_method == "distance_from_address":
            graph = ox.graph_from_address(
                query,
                dist=_required_distance(distance, download_method),
                network_type=network_type,
                retain_all=True,
                simplify=True,
                **filter_kwargs,
            )
        elif download_method == "distance_from_point":
            graph = ox.graph_from_point(
                query,
                dist=_required_distance(distance, download_method),
                network_type=network_type,
                retain_all=True,
                simplify=True,
                **filter_kwargs,
            )
        else:
            graph = ox.graph_from_polygon(
                query,
                network_type=network_type,
                retain_all=True,
                simplify=True,
                **filter_kwargs,
            )
    except Exception as exc:
        if not _no_matching_data(exc):
            raise
        return _empty_network(crs)

    return _network_from_osmnx_graph(
        graph,
        ox,
        crs,
        metadata_columns=metadata_columns,
        dict_columns=dict_columns,
    )


def _polygonal_buildings(buildings: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Keep valid polygonal building geometries."""
    return buildings[
        buildings.geometry.notna()
        & ~buildings.geometry.is_empty
        & buildings.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
    ].copy()


def buildings_from_osm(
    query: Any,
    *,
    download_method: str = "OSMplace",
    crs: Any = None,
    distance: float | None = 1000,
    min_area: float | None = 200,
    default_land_use: str | None = None,
    keep_osm_heights: bool = False,
) -> gpd.GeoDataFrame:
    """Download OSM buildings and convert them to cityImage building schema.

    The function derives raw OSM land-use candidates, classifies them into
    cityImage land-use groups, removes very small polygons, and standardises
    building identifiers and area.

    A building whose tags give no land use (``building=yes`` alone) has none: an empty
    ``land_uses`` list, so no pragmatic score. ``default_land_use`` gives such buildings that
    land use instead (``"residential"`` before 3.2).

    OSM ``height`` tags are kept only with ``keep_osm_heights=True``, read as metres (``"12 m"``,
    ``"12,5"``; see ``known_heights``). They usually cover only some buildings: a building
    without one has a NaN height and no visual score (NaN, adding nothing to the landmark
    score). By default every height is NaN and the visual score component is left out; heights
    from another source (``assign_building_heights_from_other_gdf``, rasters) can be assigned
    instead.
    """
    crs = _metric_crs(crs)
    buildings = features_from_osm(
        query,
        {"building": True},
        download_method=download_method,
        distance=distance,
        crs=crs,
    )
    buildings = _polygonal_buildings(buildings)
    if not keep_osm_heights:
        buildings = buildings.drop(columns=["height"], errors="ignore")

    if crs is None and not buildings.empty:
        # Without buildings there is no place to choose a UTM zone for: the empty frame stays in
        # lon/lat, as an empty network does.
        buildings = ox.projection.project_gdf(buildings)

    buildings = multipolygons_to_polygons(buildings)
    buildings = raw_land_uses_from_osm(buildings, default=default_land_use or "")
    buildings = classify_raw_land_uses_into_osm_groups(
        buildings,
        land_uses_raw_column="land_uses_raw",
        new_group_column="land_uses",
    )

    buildings["area"] = _areas(buildings.geometry)
    if min_area is not None:
        buildings = buildings[buildings["area"] >= min_area].copy()

    buildings = buildings.reset_index(drop=True)
    buildings["buildingID"] = buildings.index.astype(int)

    buildings["land_uses_overlap"] = buildings["land_uses"].apply(_unit_overlaps_for_land_uses)

    return standardize_buildings_gdf(
        buildings,
        building_id_column="buildingID",
        land_uses_raw_column="land_uses_raw",
    )


def barriers_from_osm(
    query: Any,
    *,
    download_method: str = "OSMplace",
    crs: Any = None,
    distance: float | None = None,
    include_primary: bool = True,
    include_secondary: bool = False,
    parks_min_area: float | None = None,
) -> gpd.GeoDataFrame:
    """Download OSM features and build the combined cityImage barrier layer.

    OSMnx downloads roads, railways, water and coastline, in one Overpass query; the features are
    then split by kind as separate queries would have returned them. cityImage applies its
    barrier extraction semantics and returns a single barrier GeoDataFrame. The download covers
    the area OSMnx builds from the query (a place's polygon, the square around a point or an
    address), which tells where the sea is (see
    :func:`~cityImage.barriers.water_barriers_from_osm_features`); the barriers stop at its
    edge, though OSM gives whole the ways and surfaces that reach beyond it. Roads and railways
    are barriers on land only: over the water, on a bridge, the edge is the shore.

    ``parks_min_area`` is deprecated, removed in cityImage 4.0: parks are not Lynch's edges.
    Until then, given, it downloads the parks too, and the parks of at least that area (m²) are
    barriers of type ``park``, with a ``FutureWarning``.
    """
    if parks_min_area is not None:
        warn_deprecated_argument("barriers_from_osm", "parks_min_area")
    barriers, _ = _barriers_and_water_from_osm(
        query,
        download_method=download_method,
        crs=crs,
        distance=distance,
        include_primary=include_primary,
        include_secondary=include_secondary,
        parks_min_area=parks_min_area,
    )
    return barriers


def _query_polygon(query: Any, download_method: str, distance: float | None) -> Any:
    """The polygon, in longitude/latitude, that OSMnx downloads over for ``query``: the place's
    geocoded polygon, the square of ``distance`` around the point or the address, or the polygon
    given."""
    _validate_download_method(download_method)
    if download_method == "polygon":
        return query
    if download_method == "OSMplace":
        return ox.geocode_to_gdf(query).union_all()
    point = ox.geocode(query) if download_method == "distance_from_address" else query
    bbox = ox.utils_geo.bbox_from_point(point, _required_distance(distance, download_method))
    return ox.utils_geo.bbox_to_poly(bbox)


def _barriers_and_water_from_osm(
    query: Any,
    *,
    download_method: str,
    crs: Any,
    distance: float | None,
    include_primary: bool,
    include_secondary: bool,
    parks_min_area: float | None = None,
) -> tuple[gpd.GeoDataFrame, gpd.GeoSeries]:
    """``barriers_from_osm``, and the water area its water barriers bound (one row, none without
    water), which ``image_of_the_city`` leaves out of the districts' drawing. With the
    deprecated ``parks_min_area``, the parks too (until 4.0)."""
    crs = _metric_crs(crs)
    tags_by_name = barrier_osm_feature_tags(
        include_primary=include_primary, include_secondary=include_secondary
    )
    if parks_min_area is not None:
        tags_by_name["parks_gdf"] = {"leisure": sorted(PARK_LEISURE_VALUES)}
    polygon = _query_polygon(query, download_method, distance)
    features = features_from_osm(
        polygon, _combined_tags(tags_by_name), download_method="polygon", crs=crs
    )
    barriers, water_area = _barriers_and_water(
        **_features_by_tags(features, tags_by_name),
        crs=crs,
        include_primary=include_primary,
        include_secondary=include_secondary,
        lakes_area=50000,
        parks_min_area=parks_min_area,
        keep_light_rail=False,
        area=polygon,
    )
    return barriers, gpd.GeoSeries([] if water_area is None else [water_area], crs=barriers.crs)
