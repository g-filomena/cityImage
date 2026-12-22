"""The districts of ``image_of_the_city``: the network they partition, its partition, and its
drawing over the study area without its water.

Private: these are the steps of the pipeline (see :func:`cityImage.image_of_the_city` and
``CityImageConfig``); the public functions they use are in ``regions`` and ``barriers``.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from .barriers import assign_structuring_barriers, structuring_barriers
from .data_utils import _is_missing_scalar
from .graph import dual_gdf, dual_graph_from_gdf
from .network import _tagged
from .network_topology import clean_network
from .regions import (
    INVALID_DISTRICT,
    _as_multipolygon,
    district_polygons,
    districts_to_nodes_from_polygons,
    identify_regions,
)
from .schema import _require_schema, validate_edges_gdf, validate_nodes_gdf

if TYPE_CHECKING:
    from .pipeline import CityImageConfig

# The OSM highway values the districts' network leaves out: motorways are Lynch's edges.
DISTRICT_EXCLUDED_HIGHWAYS: tuple[str, ...] = ("motorway", "motorway_link")

# A download query: what, how, and how far (see ``network_from_osm``).
Query = tuple[Any, str, "float | None"]


@dataclass
class DistrictNetwork:
    """The streets the districts partition and their dual graph; ``source`` says where they come
    from (for the metadata), ``barriers_area`` is the query of the area over which barriers bound
    them (None: nowhere to download from)."""

    edges: gpd.GeoDataFrame
    graph: Any
    source: str
    barriers_area: Query | None


def district_source(place: Any, given: bool, config: CityImageConfig) -> str:
    """Which network the districts partition: ``"given"`` (``district_nodes``/``district_edges``),
    ``"drive"`` (the drive network of the district area, downloaded) or ``"paths"`` (the paths
    network: with no place to download from, or the deprecated ``district_network="same"``)."""
    if given:
        return "given"
    if config._districts_on_drive and (place is not None or config.district_place is not None):
        return "drive"
    return "paths"


def district_network(
    source: str,
    study_area: Query | None,
    crs: Any,
    config: CityImageConfig,
    *,
    nodes: gpd.GeoDataFrame,
    edges: gpd.GeoDataFrame,
    dual_graph: Any = None,
    district_nodes: gpd.GeoDataFrame | None = None,
    district_edges: gpd.GeoDataFrame | None = None,
) -> DistrictNetwork:
    """The network the districts partition, as ``source`` says (see :func:`district_source`),
    cleaned and without ``DISTRICT_EXCLUDED_HIGHWAYS``, with its dual graph, and the area over
    which barriers bound it: the hull of a given network, the district area of a downloaded one,
    the study area for the paths network. ``study_area`` is the query of the study area (None
    when the layers were given); ``dual_graph``, the paths network's, is reused when it can be.
    """
    if source == "given":
        assert district_nodes is not None and district_edges is not None
        _require_schema(validate_nodes_gdf(district_nodes), "district_nodes")
        _require_schema(validate_edges_gdf(district_edges), "district_edges")
        if crs is not None:
            district_nodes, district_edges = district_nodes.to_crs(crs), district_edges.to_crs(crs)
        district_nodes, district_edges = clean_network(
            district_nodes, district_edges, **dict(config.clean_kwargs)
        )
        hull = gpd.GeoSeries([district_edges.geometry.union_all().convex_hull], crs=crs)
        area: Query | None = (hull.to_crs("EPSG:4326").iloc[0], "polygon", None)
        label, dual_graph = "given", None
    elif source == "drive":
        from .osm import network_from_osm

        place = study_area[0] if study_area is not None else None
        method, distance = (study_area[1], study_area[2]) if study_area is not None else ("", None)
        area = _district_area(place, method, distance, config)
        district_nodes, district_edges = network_from_osm(
            area[0], download_method=area[1], network_type="drive", crs=crs, distance=area[2]
        )
        district_nodes, district_edges = clean_network(
            district_nodes, district_edges, **dict(config.clean_kwargs)
        )
        label = (
            f"OSM (drive) of {config.district_place}"
            if config.district_place is not None
            else f"OSM (drive), study area + {config.district_margin:g} m"
        )
        dual_graph = None
    else:
        district_nodes, district_edges, area, label = nodes, edges, study_area, "paths network"
    kept, graph = _district_network(
        district_nodes, district_edges, crs, config, dual_graph=dual_graph
    )
    return DistrictNetwork(kept, graph, label, area)


def _district_area(
    place: Any, download_method: str, distance: float | None, config: CityImageConfig
) -> tuple[Any, str, float | None]:
    """The query of the area the districts partition: ``district_place``, or else the study
    area widened by ``district_margin``."""
    if config.district_place is not None:
        return config.district_place, config.district_download_method, config.district_distance
    return _widened_area(place, download_method, distance, config.district_margin)


def _widened_area(
    place: Any, download_method: str, distance: float | None, margin: float
) -> tuple[Any, str, float | None]:
    """The query of the area of ``place`` widened by ``margin`` metres: a distance grows by it,
    a place or a polygon is buffered by it."""
    if margin == 0:
        return place, download_method, distance
    if download_method in {"distance_from_point", "distance_from_address"} and distance:
        return place, download_method, distance + margin
    if download_method == "polygon":
        polygon = place
    else:
        import osmnx as ox

        polygon = ox.geocode_to_gdf(place).geometry.union_all()
    area = gpd.GeoSeries([polygon], crs="EPSG:4326")
    metric = area.estimate_utm_crs()
    wider = gpd.GeoSeries([area.to_crs(metric).iloc[0].buffer(margin)], crs=metric)
    return wider.to_crs("EPSG:4326").iloc[0], "polygon", None


def _highway_values(value: Any) -> set[str]:
    """The OSM ``highway`` values of an edge: one, or several on a merged edge."""
    if isinstance(value, list | tuple | set | np.ndarray):
        return {str(v) for v in value if not _is_missing_scalar(v)}
    if _is_missing_scalar(value):
        return set()
    return set(re.findall(r"[A-Za-z_]+", str(value)))


def _district_network(
    nodes: gpd.GeoDataFrame,
    edges: gpd.GeoDataFrame,
    crs: Any,
    config: CityImageConfig,
    dual_graph: Any = None,
) -> tuple[gpd.GeoDataFrame, Any]:
    """The streets the districts partition (without ``DISTRICT_EXCLUDED_HIGHWAYS``) and their
    dual graph; ``dual_graph``, the dual graph of all ``edges``, is reused when none is left out.

    A street is left out only after cleaning, so that cleaning does not drop as an island the
    part of the network the left-out streets alone connect.
    """
    excluded = set(
        DISTRICT_EXCLUDED_HIGHWAYS
        if config.district_excluded_highways is None
        else config.district_excluded_highways
    )
    if excluded and "highway" in edges.columns:
        left_out = edges["highway"].apply(lambda value: bool(_highway_values(value) & excluded))
    else:
        left_out = pd.Series(False, index=edges.index)
    if dual_graph is not None and not left_out.any():
        return edges, dual_graph
    edges = edges[~left_out]
    nodes_dual, edges_dual = dual_gdf(nodes, edges, crs)
    return edges, dual_graph_from_gdf(nodes_dual, edges_dual)


def districts(
    nodes: gpd.GeoDataFrame,
    edges: gpd.GeoDataFrame,
    district_edges: gpd.GeoDataFrame,
    district_graph: Any,
    config: CityImageConfig,
    barriers: gpd.GeoDataFrame | None = None,
    water: gpd.GeoDataFrame | None = None,
    river_surfaces: gpd.GeoSeries | None = None,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame | None, gpd.GeoDataFrame]:
    """Partition ``district_edges``, draw the partitions over the study area and give each node
    the district it lies in.

    The partitions with more than ``min_district_size`` streets are drawn from the streets'
    centroids (``district_polygons``) over the study area (the hull of the nodes): they cover it
    without overlapping, and the area of a partition left out goes to its neighbours. Each node
    takes the district of the polygon it lies in.

    With ``barriers``, the streets of ``district_edges`` crossing a structuring barrier are left
    out of the partition (``sep_barr``), so a district does not hold together across a river, a
    railway or a major road. Only the structuring barriers count, as for ``sep_barr``; they are
    not clipped to the study area, so that they also bound the districts in the wider network.

    With ``water`` (the ``"water"`` barriers), the rivers, lakes and sea are
    left out of the study area (``_without_water``), so no district covers them; so are
    ``river_surfaces`` (the polygons of rivers and canals, downloaded with the barriers), which
    play no part in the partition.
    """
    weight = config.district_weight
    column = f"p_{weight or 'topo'}"
    barrier_field = None
    if barriers is not None:
        barriers = structuring_barriers(barriers)
        if barriers.empty:
            barriers = None  # only parks: nothing bounds the districts
    if barriers is not None:
        if "barrierID" not in barriers.columns:
            barriers = barriers.assign(barrierID=np.arange(len(barriers)))
        district_edges = assign_structuring_barriers(district_edges, barriers)
        barrier_field = "sep_barr"
    partitioned = identify_regions(
        district_graph,
        district_edges,
        weight=weight,
        random_state=config.random_state,
        resolution=config.district_resolution,
        barrier_field=barrier_field,
    )
    sizes = partitioned[column].value_counts()
    kept = partitioned[
        partitioned[column].isin(sizes[sizes > config.min_district_size].index)
        & (partitioned[column] != INVALID_DISTRICT)
    ]
    if kept.empty:
        warnings.warn(
            f"districts not computed: no partition has more than {config.min_district_size} "
            "streets",
            UserWarning,
            stacklevel=3,
        )
        return nodes, None, _partition_of(partitioned, column, kept)

    study_area = nodes.geometry.union_all().convex_hull
    if water is not None and not water.empty:
        study_area = _without_water(study_area, water, nodes, edges)
    if river_surfaces is not None and not river_surfaces.empty:
        rivers = shapely.union_all(river_surfaces.to_crs(nodes.crs).geometry.to_numpy())
        if not shapely.covers(rivers, study_area):
            study_area = shapely.difference(study_area, rivers)
    polygons = district_polygons(kept, column, study_area)
    polygons[column] = polygons[column].astype(int)
    nodes = districts_to_nodes_from_polygons(nodes, polygons, column)
    nodes = nodes.rename(columns={column: "district"})
    polygons = polygons.rename(columns={column: "district"})
    polygons["geometry"] = [_as_multipolygon(polygon) for polygon in polygons.geometry]
    return nodes, polygons.reset_index(drop=True), _partition_of(partitioned, column, kept)


def _partition_of(
    partitioned: gpd.GeoDataFrame, column: str, kept: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """The partitioned streets with their district (``district``), missing where none was kept."""
    district = partitioned[column].where(partitioned.index.isin(kept.index))
    return partitioned.drop(columns=column).assign(district=district.astype("Int64"))


def _without_water(
    area: Any, water: gpd.GeoDataFrame, nodes: gpd.GeoDataFrame, edges: gpd.GeoDataFrame
) -> Any:
    """``area`` without its water: split along the water barriers (the outlines of rivers and
    lakes, the axes of rivers and canals, the coastline), the pieces holding a node.

    A river or a lake mapped with its outline is a piece without nodes, and goes; along a river
    mapped by its axis alone both banks hold nodes, and nothing goes. The lines are taken a metre
    beyond the area, so that where they leave it they cross the boundary (a line cut exactly at
    the boundary may end a hair short of it, and close nothing); where a line has a gap, as
    OSM's coastline sometimes has, the water there stays. A node on a water line holds neither
    of its sides, and nor does a node on a bridge (all its edges with a ``bridge``). Without a
    piece holding a node, the area is kept whole.
    """
    lines = shapely.intersection(
        shapely.union_all(water.geometry.to_numpy()), shapely.buffer(area, 1.0)
    )
    if lines.is_empty:
        return area
    pieces = shapely.get_parts(
        shapely.polygonize(shapely.get_parts(shapely.union_all([area.boundary, lines])))
    )
    pieces = pieces[shapely.within(shapely.point_on_surface(pieces), area)]
    if len(pieces) < 2:
        return area
    holding = nodes[~shapely.dwithin(nodes.geometry.to_numpy(), lines, 1e-6)]
    if "bridge" in edges.columns:
        ends = pd.concat(
            [
                edges[["u", "bridge"]].rename(columns={"u": "node"}),
                edges[["v", "bridge"]].rename(columns={"v": "node"}),
            ]
        )
        on_land = ends.loc[~ends["bridge"].map(_tagged), "node"]
        holding = holding[holding["nodeID"].isin(on_land)]
    _, with_nodes = shapely.STRtree(pieces).query(
        holding.geometry.to_numpy(), predicate="intersects"
    )
    if len(with_nodes) == 0:
        return area
    return shapely.union_all(pieces[np.unique(with_nodes)])
