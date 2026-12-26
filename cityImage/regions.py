"""Districts (Lynch's regions): partitions of a street network and their polygons.

``identify_regions_dual`` partitions the dual graph (streets as nodes) and
``identify_regions_primal`` the primal graph (junctions as nodes), with NetworkX's Louvain
method; ``district_polygons`` draws a partition of the streets as polygons that tile an area.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union

from .data_utils import _is_missing_scalar

INVALID_DISTRICT = 999999


def _best_partition(
    graph: Any, weight: str, random_state: int | None = 0, resolution: float = 1.0
) -> dict[Any, int]:
    """The Louvain partition of ``graph`` that maximises modularity (NetworkX), as a mapping
    from its nodes to community numbers, the largest community first.

    Louvain visits nodes in random order, so the partition is fixed by ``random_state``;
    ``None`` draws a different one on each call. The nodes are first put in order of position
    (see ``_canonical_graph``), so the partition, and the numbering of the communities (the
    largest first, then the one with the lowest-ranked node), do not depend on the order of the
    rows or on their IDs. ``resolution`` (Reichardt & Bornholdt's
    gamma) sets the scale of the communities: below 1 fewer and larger, above 1 more and
    smaller.

    ``weight="topo"`` partitions on the topology alone. Any other weight must be an attribute
    of the edges: Louvain counts a missing one as 1 without a word, which would hand back a
    topological partition under the weight's name. Louvain reads a weight as how strongly two
    nodes are tied, as given.
    """
    import networkx as nx

    edges = graph.edges(data=True)
    if weight != "topo" and edges and not any(weight in data for *_, data in edges):
        available = set().union(*(data.keys() for *_, data in edges))
        raise ValueError(
            f"no edge of the graph has a {weight!r} attribute to weight the partition by; "
            f"available: {sorted(map(str, available))} (or weight=None for topology alone)"
        )

    graph, rank = _canonical_graph(graph)
    communities = nx.community.louvain_communities(
        graph,
        weight=None if weight == "topo" else weight,
        resolution=resolution,
        seed=random_state,
    )
    communities = sorted(
        communities, key=lambda community: (-len(community), min(rank[n] for n in community))
    )
    return {node: number for number, community in enumerate(communities) for node in community}


def _canonical_graph(graph: Any) -> tuple[Any, dict[Any, int]]:
    """A copy of ``graph`` whose nodes, and each node's neighbours, come in order of position,
    and each node's rank in that order.

    Louvain visits the nodes in an order drawn from the seed and their neighbours in the graph's
    order, so the same network handed over with its rows in another order would otherwise give
    other districts. A node's position is its ``x``/``y`` (a dual node's are its street's
    centroid), else its geometry's centroid; ties, and nodes without either, go by ``length``,
    then by the node's name.
    """

    def key(node):
        data = graph.nodes[node]
        x, y = data.get("x"), data.get("y")
        if (_is_missing_scalar(x) or _is_missing_scalar(y)) and data.get("geometry") is not None:
            centroid = data["geometry"].centroid
            x, y = centroid.x, centroid.y
        located = not (_is_missing_scalar(x) or _is_missing_scalar(y))
        length = data.get("length")
        length = round(float(length), 6) if length is not None and not pd.isna(length) else 0.0
        if not located:
            return (1, 0.0, 0.0, length, str(node))
        return (0, round(float(x), 6), round(float(y), 6), length, str(node))

    order = sorted(graph.nodes, key=key)
    rank = {node: k for k, node in enumerate(order)}
    canonical = graph.__class__()
    canonical.graph.update(graph.graph)
    canonical.add_nodes_from((node, graph.nodes[node]) for node in order)
    edges: list[tuple[Any, ...]]
    if graph.is_multigraph():
        edges = [(u, v, k, d) for u, v, k, d in graph.edges(keys=True, data=True)]
    else:
        edges = [(u, v, d) for u, v, d in graph.edges(data=True)]

    def edge_key(edge):
        a, b = rank[edge[0]], rank[edge[1]]
        return (a, b) if graph.is_directed() else (min(a, b), max(a, b))

    canonical.add_edges_from(sorted(edges, key=edge_key))
    return canonical, rank


def _is_true(value: Any) -> bool:
    """Whether a barrier flag is set: True, 1 or "true"/"yes"/"1" (as read back from a file)."""
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1"}
    return bool(value) if value is not None and not pd.isna(value) else False


def _flagged(gdf: gpd.GeoDataFrame, column: str) -> pd.Series:
    """The rows of ``gdf`` where the boolean ``column`` is set."""
    if column not in gdf.columns:
        raise KeyError(f"edges_gdf has no {column!r} column to leave barrier crossings out by")
    return gdf[column].map(_is_true).astype(bool)


def _dual_id_dict(partition: Mapping[Any, int], dual_graph: Any, attribute: str) -> dict[Any, int]:
    """Map a dual-graph node partition to a primal edge attribute value."""
    regions: dict[Any, int] = {}
    for node, district in partition.items():
        regions[dual_graph.nodes[node][attribute]] = district
    return regions


def _geometry_union(geometries: gpd.GeoSeries) -> Any:
    """Union geometries with GeoPandas/Shapely compatibility."""
    if hasattr(geometries, "union_all"):
        return geometries.union_all()
    return unary_union(list(geometries))


def _regions_from_dual_partition(
    partition: Mapping[Any, int],
    dual_graph: Any,
    edges_gdf: gpd.GeoDataFrame,
    *,
    column: str = "p_topo",
) -> gpd.GeoDataFrame:
    """Assign a precomputed dual-graph partition to primal street segments.

    Parameters
    ----------
    partition
        Mapping from dual-graph node IDs to district/community IDs.
    dual_graph
        Dual graph whose nodes expose an ``edgeID`` attribute.
    edges_gdf
        Primal street-segment GeoDataFrame containing an ``edgeID`` column.
    column
        Output district column name.
    """
    edge_partition = _dual_id_dict(partition, dual_graph, "edgeID")
    regions = edges_gdf.copy()
    regions[column] = regions["edgeID"].map(edge_partition)
    return regions


def _regions_from_primal_partition(
    partition: Mapping[Any, int],
    nodes_gdf: gpd.GeoDataFrame,
    *,
    column: str = "p_topo",
) -> gpd.GeoDataFrame:
    """Assign a precomputed primal-graph partition to street nodes."""
    regions = nodes_gdf.copy()
    regions[column] = regions["nodeID"].map(partition)
    return regions


def identify_regions_dual(
    dual_graph: Any,
    edges_gdf: gpd.GeoDataFrame,
    weight: str | None = None,
    random_state: int | None = 0,
    resolution: float = 1.0,
    barrier_field: str | None = None,
) -> gpd.GeoDataFrame:
    """Identify edge-based regions: the Louvain partition of the dual graph (NetworkX).

    ``weight`` is the weight of the links, read as how strongly two streets are tied: ``None``
    partitions on the topology alone. With ``"rad"`` (or ``"deg"``), the deflection between two
    streets, a turn ties two streets and a street going straight on into the next ties them
    little: a region is held together by local movement, the turns between the streets of a
    neighbourhood, and the long straight lines of through movement (avenues, main roads) are
    cheap to cut and bound the regions, as Lynch's main roads often bound his districts. With
    ``"length"`` long streets tie the most.

    The partition maximises modularity on the dual graph. It is fixed by
    ``random_state``; ``None`` draws a different one on each call. ``resolution`` sets the scale
    of the regions: below 1 fewer and larger, above 1 more and smaller. Modularity cannot tell
    apart communities below a size that grows with the network, so the same ``resolution`` gives
    larger regions on a larger network.

    ``barrier_field`` names a boolean column of ``edges_gdf`` (e.g. ``sep_barr``, true for the
    streets crossing a structuring barrier): the streets where it is true, those crossing a barrier
    such as bridges, are left out of the partition and get no region. A region then never
    reaches across a barrier through them: a river crossed only by bridges separates the
    regions on its two banks, as Lynch's edges bound his districts.
    """
    if weight is None:
        weight = "topo"

    graph = dual_graph
    if barrier_field is not None:
        crossing = set(edges_gdf.loc[_flagged(edges_gdf, barrier_field), "edgeID"])
        graph = dual_graph.subgraph(
            node
            for node, data in dual_graph.nodes(data=True)
            if data.get("edgeID", node) not in crossing
        )
    partition = _best_partition(
        graph, weight=weight, random_state=random_state, resolution=resolution
    )
    return _regions_from_dual_partition(
        partition,
        dual_graph,
        edges_gdf,
        column=f"p_{weight}",
    )


def identify_regions_primal(
    graph: Any,
    nodes_gdf: gpd.GeoDataFrame,
    weight: str | None = None,
    random_state: int | None = 0,
    resolution: float = 1.0,
    barrier_field: str | None = None,
) -> gpd.GeoDataFrame:
    """Identify node-based regions: the Louvain partition of the primal graph (NetworkX).

    ``weight`` is the weight of the links, read as how strongly two junctions are tied:
    ``None`` partitions on the topology alone; with ``"length"`` the junctions of long streets
    tie the most.

    The partition is fixed by ``random_state``; ``None`` draws a different one on each call.
    ``resolution`` sets the scale of the regions: below 1 fewer and larger, above 1 more and
    smaller.

    ``barrier_field`` names a boolean edge attribute of ``graph`` (e.g. ``sep_barr``): the
    streets where it is true, those crossing a barrier, are left out of the partition, so that
    no region reaches across a barrier through them. Their end nodes keep a region.
    """
    if weight is None:
        weight = "topo"

    if barrier_field is not None:
        edges = (
            graph.edges(keys=True, data=True) if graph.is_multigraph() else graph.edges(data=True)
        )
        crossing = [edge[:-1] for edge in edges if _is_true(edge[-1].get(barrier_field))]
        graph = graph.copy()
        graph.remove_edges_from(crossing)
    partition = _best_partition(
        graph, weight=weight, random_state=random_state, resolution=resolution
    )
    return _regions_from_primal_partition(partition, nodes_gdf, column=f"p_{weight}")


def district_polygons(
    edges_gdf: gpd.GeoDataFrame,
    column: str,
    area: Any = None,
) -> gpd.GeoDataFrame:
    """Draw the districts of a partition of the streets as polygons that tile ``area``.

    Each street's centroid (its node in the dual graph) carries the street's district (``column``);
    a district is the union of the Voronoi cells of its centroids, cut to ``area``, the convex
    hull of the streets when None. Every point of ``area`` is in the district of the nearest
    centroid, so the districts cover ``area`` without overlapping. Streets without a district
    (missing, or ``INVALID_DISTRICT``) are left out, and their area goes to the neighbouring
    districts. Where streets share a centroid, it takes the district with the most length among
    them, then the lowest.

    Returns
    -------
    GeoDataFrame
        One row per district with a part in ``area``: ``column`` and a MultiPolygon (one type for
        every row, as a GeoPackage layer keeps it), sorted by ``column``.
    """
    districts = edges_gdf[column]
    streets = edges_gdf[districts.notna() & (districts != INVALID_DISTRICT)]
    if streets.empty:
        raise ValueError(f"No street has a district in {column!r} to draw")
    if area is None:
        area = streets.geometry.union_all().convex_hull
    centroids = shapely.get_coordinates(streets.geometry.centroid.to_numpy())
    sites = pd.DataFrame(
        {
            "x": centroids[:, 0],
            "y": centroids[:, 1],
            "district": streets[column].to_numpy(),
            "length": streets.geometry.length.to_numpy(),
        }
    )
    sites = (
        sites.groupby(["x", "y", "district"], sort=False)["length"]
        .sum()
        .reset_index()
        .sort_values(["x", "y", "length", "district"], ascending=[True, True, False, True])
        .drop_duplicates(["x", "y"])
    )
    points = shapely.points(sites[["x", "y"]].to_numpy())
    labels = sites["district"].to_numpy()
    if len(points) == 1:
        cells, owner = np.array([area]), np.array([0])
    else:
        cells = shapely.get_parts(
            shapely.voronoi_polygons(shapely.multipoints(points), extend_to=area)
        )
        cell_pos, owner = shapely.STRtree(points).query(cells, predicate="contains")
        cells = cells[cell_pos]
    by_district: dict[Any, list[Any]] = {}
    for cell, k in zip(cells, owner, strict=True):
        by_district.setdefault(labels[k], []).append(cell)
    drawn = {
        district: _polygonal(shapely.intersection(shapely.union_all(parts), area))
        for district, parts in by_district.items()
    }
    drawn = {district: polygon for district, polygon in drawn.items() if not polygon.is_empty}
    order = sorted(drawn)
    return gpd.GeoDataFrame(
        {column: pd.Series(order, dtype=districts.dtype)},
        geometry=[_as_multipolygon(drawn[district]) for district in order],
        crs=edges_gdf.crs,
    )


def _as_multipolygon(geometry: Any) -> Any:
    """``geometry`` (polygonal) as a MultiPolygon."""
    return shapely.multipolygons(shapely.get_parts(geometry))


def _polygonal(geometry: Any) -> Any:
    """The polygonal part of ``geometry``, valid."""
    geometry = shapely.make_valid(geometry)
    parts = [g for g in shapely.get_parts(geometry) if g.geom_type in ("Polygon", "MultiPolygon")]
    return shapely.union_all(parts) if parts else Polygon()
