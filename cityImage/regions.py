"""Districts (Lynch's regions): partitions of a street network and their polygons.

``identify_regions_dual`` partitions the dual graph (streets as nodes) and
``identify_regions_primal`` the primal graph (junctions as nodes), with NetworkX's Louvain
method; ``district_polygons`` draws a partition of the streets as polygons that tile an area.
Assigning nodes and streets to districts, amending them and finding gateways are PedSimCity's;
the deprecated public functions that did it stay until cityImage 4.0.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Polygon
from shapely.ops import polygonize_full, unary_union

from ._deprecation import module_getattr, warn_deprecated_function, warn_moved_out
from .data_utils import _is_missing_scalar
from .street_network import network_aware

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


def _graph_from_gdfs(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
):
    """Build a NetworkX graph using cityImage graph semantics, imported lazily."""
    from .graph import graph_from_gdf

    return graph_from_gdf(nodes_gdf, edges_gdf)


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


def _polygonise_partitions(
    edges_gdf: gpd.GeoDataFrame,
    column: str,
    convex_hull: bool = True,
    buffer: float = 30,
    *,
    blocks: bool = False,
    min_block_width: float = 20,
    closing: float = 50,
) -> gpd.GeoDataFrame:
    """Create district polygons from edge-based partition labels (``polygonise_partitions``).

    By default the streets of each partition, with the blocks they close (``polygonize_full``),
    are buffered by ``buffer`` and, with ``convex_hull``, replaced by their convex hull.

    With ``blocks=True`` the districts are made of blocks: the blocks that all the streets of
    ``edges_gdf`` close together, at least ``min_block_width`` wide, each given to the partition
    owning the longest part of its outline (a tie to the lowest partition). A block on the border
    of two districts goes to one of them, rather than to neither. A district is its blocks with,
    outside every block, a margin of ``buffer``, closed (buffered by ``closing`` and back);
    where the margins of two districts meet (across a river, a park), each point goes to the
    district whose blocks or streets are nearest. A partition owning no block is its streets,
    buffered by ``buffer``, cut out of the others. The streets that close no block (dead ends,
    bridges, a street on its own) and the strips between the two carriageways of a road are left
    to the margins, so a district does not reach over the water along a bridge or a riverside
    road; the convex hull would. The districts never overlap.
    """
    if blocks:
        return _tiled_partitions(edges_gdf, column, buffer, min_block_width, closing)

    polygons = []
    partition_ids = []

    for partition_id in edges_gdf[column].unique():
        partition_edges = edges_gdf[edges_gdf[column] == partition_id]
        streets = _geometry_union(partition_edges.geometry)
        polygonised = polygonize_full(streets)
        polygon = unary_union(polygonised).buffer(buffer)
        polygons.append(polygon.convex_hull if convex_hull else polygon)
        partition_ids.append(partition_id)

    return gpd.GeoDataFrame(
        {column: partition_ids},
        geometry=polygons,
        crs=edges_gdf.crs,
    )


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


def _tiled_partitions(
    edges_gdf: gpd.GeoDataFrame,
    column: str,
    buffer: float,
    min_block_width: float,
    closing: float,
) -> gpd.GeoDataFrame:
    """``polygonise_partitions(blocks=True)``: the blocks of all the streets, each to the
    partition owning most of its outline, with margins that never overlap."""
    edges = edges_gdf[edges_gdf[column].notna() & edges_gdf.geometry.notna()]
    partition_ids = list(pd.unique(edges[column]))
    lines = edges.geometry.to_numpy()
    labels = edges[column].to_numpy()

    # The blocks of the whole network, at least min_block_width wide.
    half_width = min_block_width / 2
    blocks = [
        block
        for block in shapely.get_parts(polygonize_full(_geometry_union(edges.geometry))[0])
        if not block.buffer(-half_width).is_empty
    ]
    # Each block to the partition owning the longest part of its outline (lowest on a tie).
    tree = shapely.STRtree(lines)
    owned: dict[Any, list[Any]] = {partition: [] for partition in partition_ids}
    order = {partition: rank for rank, partition in enumerate(sorted(partition_ids, key=repr))}
    for block in blocks:
        outline = block.boundary.buffer(0.01)
        lengths: dict[Any, float] = {}
        for i in tree.query(outline, predicate="intersects"):
            shared = lines[i].intersection(outline).length
            lengths[labels[i]] = lengths.get(labels[i], 0.0) + shared
        if lengths:
            owner = max(lengths, key=lambda p: (round(lengths[p], 6), -order[p]))
            owned[owner].append(block)

    streets = {p: shapely.union_all(lines[labels == p]) for p in partition_ids}
    tiles = {p: shapely.union_all(owned[p]) if owned[p] else None for p in partition_ids}
    # A partition owning no block is its buffered streets, cut out of the others.
    bare = {p: streets[p].buffer(buffer) for p in partition_ids if tiles[p] is None}
    cut = shapely.union_all(list(bare.values())) if bare else Polygon()
    all_tiles = shapely.union_all([t for t in tiles.values() if t is not None]).union(cut)

    # The margins, outside every block (and every bare partition).
    margins = {}
    for p, tile in tiles.items():
        if tile is None:
            continue
        reach = tile.buffer(buffer)
        if closing:
            reach = reach.buffer(closing).buffer(-closing)
        margins[p] = reach.difference(all_tiles)
    margins = {p: m for p, m in margins.items() if not m.is_empty}
    contested = _pairwise_overlap(list(margins.values()))
    if not contested.is_empty:
        territory = _nearest_territories(
            {p: tiles[p] if tiles[p] is not None else streets[p] for p in margins},
            contested,
            step=max(buffer / 3, 1.0),
        )
        margins = {
            p: m.difference(contested).union(m.intersection(contested).intersection(territory[p]))
            for p, m in margins.items()
        }

    polygons = []
    for p in partition_ids:
        tile = tiles[p]
        if tile is None:
            others = shapely.union_all([g for q, g in bare.items() if q != p] or [Polygon()])
            polygon = bare[p].difference(others)
        else:
            polygon = tile.difference(cut).union(margins.get(p, Polygon()))
        polygons.append(_polygonal(polygon))
    return gpd.GeoDataFrame({column: partition_ids}, geometry=polygons, crs=edges_gdf.crs)


def _pairwise_overlap(geometries: list[Any]) -> Any:
    """Where two or more of ``geometries`` overlap."""
    if len(geometries) < 2:
        return Polygon()
    tree = shapely.STRtree(geometries)
    left, right = tree.query(geometries, predicate="intersects")
    pieces = [
        geometries[a].intersection(geometries[b]) for a, b in zip(left, right, strict=True) if a < b
    ]
    return _polygonal(shapely.union_all(pieces)) if pieces else Polygon()


def _nearest_territories(cores: dict[Any, Any], area: Any, step: float) -> dict[Any, Any]:
    """For each key, the part of ``area`` nearer its core than any other core: the Voronoi cells
    of points along the cores' outlines, ``step`` apart, merged by core."""
    near = area.buffer(step)
    sites, owners = [], []
    for key, core in cores.items():
        outline = core.boundary if core.geom_type.endswith("Polygon") else core
        points = shapely.get_coordinates(
            shapely.segmentize(outline.intersection(near.buffer(4 * step)), step)
        )
        sites.append(points)
        owners += [key] * len(points)
    coordinates = np.vstack([s for s in sites if len(s)]) if owners else np.empty((0, 2))
    coordinates, first = np.unique(coordinates, axis=0, return_index=True)
    owners_array = np.asarray(owners, dtype=object)[first]
    territories = {key: Polygon() for key in cores}
    if len(coordinates) == 0:
        return territories
    if len(coordinates) == 1:
        territories[owners_array[0]] = area
        return territories
    points = shapely.points(coordinates)
    cells = shapely.get_parts(shapely.voronoi_polygons(shapely.multipoints(points), extend_to=near))
    cell_of, site = shapely.STRtree(points).query(cells, predicate="contains")
    for cell, point in zip(cell_of, site, strict=True):
        key = owners_array[point]
        territories[key] = territories[key].union(cells[cell].intersection(near))
    return territories


def _polygonal(geometry: Any) -> Any:
    """The polygonal part of ``geometry``, valid."""
    geometry = shapely.make_valid(geometry)
    parts = [g for g in shapely.get_parts(geometry) if g.geom_type in ("Polygon", "MultiPolygon")]
    return shapely.union_all(parts) if parts else Polygon()


@network_aware("nodes")
def _districts_to_nodes_from_edges(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    column: str,
) -> gpd.GeoDataFrame:
    """Assign edge-based district IDs to nodes: each node takes the district of its nearest
    street that has one (streets left out of the partition, such as those crossing a barrier,
    are skipped). Where several such streets are as near, as at a junction of streets of
    different districts, the node takes the district most of them belong to, then the lowest.
    """
    nodes_gdf = nodes_gdf.copy()
    streets = edges_gdf[edges_gdf[column].notna()]
    if streets.empty:
        raise ValueError(f"No street has a district in {column!r} to assign to the nodes")
    nodes_gdf[column] = _nearest_district(nodes_gdf.geometry, streets, column)
    return nodes_gdf


def _nearest_district(points: gpd.GeoSeries, gdf: gpd.GeoDataFrame, column: str) -> np.ndarray:
    """For each point, the district (``column``) of the nearest row of ``gdf``: of several as
    near, the district most of them have, then the lowest."""
    point_pos, row_pos = gdf.sindex.nearest(points, return_all=True)
    districts = gdf[column].to_numpy()[row_pos]
    found = pd.DataFrame({"point": point_pos, "district": districts})
    counts = found.groupby(["point", "district"]).size().rename("n").reset_index()
    counts = counts.sort_values(["point", "n", "district"], ascending=[True, False, True])
    chosen = counts.drop_duplicates("point").set_index("point")["district"]
    return chosen.reindex(range(len(points))).to_numpy().astype(int)


@network_aware("edges")
def _districts_to_edges_from_nodes(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    column: str,
) -> gpd.GeoDataFrame:
    """Assign node-based district IDs to edges.

    The output preserves the old columns:
    ``{column}_uv``, ``{column}_u``, and ``{column}_v``.
    """
    edges_gdf = edges_gdf.copy()
    # Look nodes up by nodeID, not by index label: a frame whose index is not its nodeIDs (after a
    # filter and reset_index, say) would otherwise read another node's district without error.
    district_of = pd.Series(nodes_gdf[column].to_numpy(), index=nodes_gdf["nodeID"].to_numpy())
    district_u = edges_gdf["u"].map(district_of)
    district_v = edges_gdf["v"].map(district_of)
    unassigned = district_u.isna() | district_v.isna()
    if unassigned.any():
        raise ValueError(
            f"{int(unassigned.sum())} edge(s) have an endpoint without a district in {column!r}: "
            f"edgeIDs {edges_gdf.loc[unassigned, 'edgeID'].tolist()[:20]}"
        )
    district_u = district_u.astype(int)
    district_v = district_v.astype(int)
    edges_gdf[f"{column}_uv"] = district_u.where(district_u == district_v, INVALID_DISTRICT)
    edges_gdf[f"{column}_u"] = district_u
    edges_gdf[f"{column}_v"] = district_v
    return edges_gdf


def _districts_to_nodes_from_polygons(
    nodes_gdf: gpd.GeoDataFrame,
    partitions_gdf: gpd.GeoDataFrame,
    column: str,
) -> gpd.GeoDataFrame:
    """Assign polygon-based district IDs to nodes: each node takes the district of the polygon it
    lies in, or else of the nearest. In several polygons (on a border), or as near to several, it
    takes the district most of them belong to, then the lowest. The nodes may be of any network:
    the districts' own, or another over the same area (a walk network for the districts of the
    drive network, from ``district_polygons``)."""
    nodes_gdf = nodes_gdf.copy()
    if partitions_gdf.empty:
        raise ValueError("Cannot assign districts from an empty GeoDataFrame of polygons")
    nodes_gdf[column] = _nearest_district(nodes_gdf.geometry, partitions_gdf, column)
    return nodes_gdf


def _amend_nodes_membership(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    column: str,
    min_size_district: int = 10,
    barrier_field: str | None = None,
) -> gpd.GeoDataFrame:
    """Amend node membership based on connectivity and minimum district size.

    Nodes of districts smaller than ``min_size_district``, or cut off from the rest of their
    district, are reassigned to a neighbouring district, pass after pass, until every node belongs
    to a valid one.

    ``barrier_field`` names a boolean column of ``edges_gdf`` (e.g. ``sep_barr``): the streets
    crossing a barrier do not hold a district together, and a node joins a district across one
    only when no other neighbour can take it.

    The network must be connected: run ``remove_disconnected_islands`` first. An island can never
    reach a valid district, so amending it could not finish.

    Raises
    ------
    ValueError
        If the network is not connected, if no district reaches ``min_size_district`` (a network
        smaller than it included), if a pass leaves invalid nodes and amends none, or if amending
        does not settle within one pass per node. None of these can finish.
    """
    nodes_gdf = nodes_gdf.copy()
    # Node look-ups below use .loc by nodeID, so index by nodeID regardless of the caller's index
    # (a plain RangeIndex would otherwise KeyError once a small/disconnected district is amended).
    nodes_gdf = nodes_gdf.set_index("nodeID", drop=False)
    nodes_gdf.index.name = None

    _require_connected(nodes_gdf, edges_gdf)
    stages = [edges_gdf]
    if barrier_field is not None:
        # First within the barriers; what is left joins a district across one.
        stages.insert(0, edges_gdf[~_flagged(edges_gdf, barrier_field)])

    nodes_gdf = _check_disconnected_districts(nodes_gdf, stages[0], column, min_size_district)
    if (nodes_gdf[column] == INVALID_DISTRICT).all():
        raise ValueError(
            f"No district reaches min_size_district ({min_size_district}) in a network of "
            f"{len(nodes_gdf)} nodes: there is no valid district to amend the nodes into"
        )
    for number, links in enumerate(stages):
        last = number == len(stages) - 1
        nodes_gdf = _amend_in_passes(nodes_gdf, links, column, min_size_district, strict=last)
    return nodes_gdf


def _amend_in_passes(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    column: str,
    min_size_district: int,
    *,
    strict: bool,
) -> gpd.GeoDataFrame:
    """Amend invalid nodes along ``edges_gdf``, pass after pass, until none is left.

    A pass that amends nothing raises when ``strict``; otherwise it stops there, leaving the
    remaining nodes invalid.
    """
    nodes_gdf = _check_disconnected_districts(nodes_gdf, edges_gdf, column, min_size_district)
    # Bounded: a run needing more passes than there are nodes is going round in circles, with
    # nodes trading districts pass after pass.
    max_passes = len(nodes_gdf)
    passes = 0
    while INVALID_DISTRICT in nodes_gdf[column].unique():
        passes += 1
        if passes > max_passes:
            raise ValueError(
                f"Amending did not settle within {max_passes} passes; "
                + _describe_invalid_nodes(nodes_gdf, column)
            )
        previous = nodes_gdf[column].to_numpy(copy=True)
        nodes_gdf[column] = _amend_pass(nodes_gdf, edges_gdf, column)
        nodes_gdf = _check_disconnected_districts(nodes_gdf, edges_gdf, column, min_size_district)
        # Compared by value, so a change of dtype alone does not count as progress.
        if np.array_equal(nodes_gdf[column].to_numpy(), previous):
            if not strict:
                break
            raise ValueError(
                "A pass amended no node; " + _describe_invalid_nodes(nodes_gdf, column)
            )
    return nodes_gdf


def _describe_invalid_nodes(nodes_gdf: gpd.GeoDataFrame, column: str) -> str:
    """Name the nodes still without a valid district, the first 20 of them."""
    invalid = nodes_gdf.loc[nodes_gdf[column] == INVALID_DISTRICT, "nodeID"].tolist()
    return f"{len(invalid)} node(s) cannot be amended into a valid district: {invalid[:20]}"


def _require_connected(nodes_gdf: gpd.GeoDataFrame, edges_gdf: gpd.GeoDataFrame) -> None:
    """Raise if the network is not a single connected component."""
    import networkx as nx

    graph = _graph_from_gdfs(nodes_gdf, edges_gdf)
    if graph.number_of_nodes() and not nx.is_connected(graph):
        raise ValueError(
            "The network is not connected: remove its islands first "
            "(remove_disconnected_islands), as they can never join a valid district"
        )


def _amend_pass(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    column: str,
) -> pd.Series:
    """One pass of amending: every invalid node joins its most plausible neighbouring district.

    The districts are read as they stand at the start of the pass; ``nodes_gdf`` is indexed by
    ``nodeID``.
    """
    amended = nodes_gdf[column].astype(int)
    invalid = nodes_gdf.index[nodes_gdf[column] == INVALID_DISTRICT]
    if invalid.empty:
        return amended
    u, v = edges_gdf["u"].to_numpy(), edges_gdf["v"].to_numpy()
    ends = pd.DataFrame({"node": np.concatenate([u, v]), "other": np.concatenate([v, u])})
    ends = ends[ends["node"].isin(invalid) & (ends["node"] != ends["other"])]
    neighbours = ends.groupby("node", sort=False)["other"].agg(list)
    for node_id in invalid:
        amended[node_id] = _amend_node_membership(
            node_id, neighbours.get(node_id, []), nodes_gdf, column
        )
    return amended


def _amend_node_membership(
    node_id: Any,
    neighbours: list[Any],
    nodes_gdf: gpd.GeoDataFrame,
    column: str,
) -> int:
    """The district an invalid node joins: the one most of its neighbours belong to; of districts
    as many belong to, that of the nearest of those neighbours, then the lowest;
    ``INVALID_DISTRICT`` when no neighbour has a valid one."""
    positions = nodes_gdf.index.get_indexer(pd.unique(np.asarray(neighbours)))
    tmp_nodes = nodes_gdf.iloc[np.sort(positions[positions >= 0])]
    tmp_nodes = tmp_nodes[tmp_nodes[column] != INVALID_DISTRICT]

    if tmp_nodes.empty:
        return INVALID_DISTRICT

    counts = tmp_nodes[column].value_counts()
    tied = counts[counts == counts.max()].index
    if len(tied) == 1:
        return int(tied[0])

    # Of the districts as many neighbours belong to, the nearest neighbour's; at the same
    # distance, the lowest district.
    candidates = tmp_nodes[tmp_nodes[column].isin(tied)]
    distance = candidates.geometry.distance(nodes_gdf.loc[node_id].geometry).to_numpy()
    nearest = candidates[column].to_numpy()[np.isclose(distance, distance.min())]
    return int(nearest.min())


def _check_disconnected_districts(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    column: str,
    min_size: int = 10,
) -> gpd.GeoDataFrame:
    """Mark too-small/disconnected districts as invalid.

    A district of fewer than ``min_size`` nodes is invalid. Otherwise only its largest part
    connected by its own streets (both ends in the district) keeps it; the other nodes are
    invalid. Of two largest parts, the one with the lowest point (smallest x, then y) stays.
    One graph holds the streets inside every district, so its connected components are the
    districts' parts.
    """
    try:
        import networkx as nx
    except ImportError as exc:
        raise ImportError("amend_nodes_membership requires networkx") from exc

    nodes_gdf = nodes_gdf.copy()
    districts = nodes_gdf[column]
    valid = districts.notna() & (districts != INVALID_DISTRICT)

    sizes = districts[valid].value_counts()
    too_small = valid & districts.map(sizes).lt(min_size)
    nodes_gdf.loc[too_small, column] = INVALID_DISTRICT
    valid &= ~too_small

    node_ids = nodes_gdf["nodeID"].to_numpy()
    district_of = pd.Series(districts[valid].to_numpy(), index=node_ids[valid.to_numpy()])
    district_of = district_of[~district_of.index.duplicated()]
    u, v = edges_gdf["u"].to_numpy(), edges_gdf["v"].to_numpy()
    du, dv = district_of.reindex(u).to_numpy(), district_of.reindex(v).to_numpy()
    inside = pd.notna(du) & pd.notna(dv) & (du == dv)

    graph = nx.Graph()
    graph.add_nodes_from(district_of.index)
    graph.add_edges_from(zip(u[inside], v[inside], strict=True))

    # Of a district's largest parts, the one with the lowest point (smallest x, then y) stays,
    # whatever the order of the rows.
    point = {node: (p.x, p.y) for node, p in zip(node_ids, nodes_gdf.geometry, strict=True)}
    best: dict[Any, tuple[int, tuple[int, tuple[float, float]]]] = {}
    component_of: dict[Any, int] = {}
    for number, component in enumerate(nx.connected_components(graph)):
        district = district_of[next(iter(component))]
        for node in component:
            component_of[node] = number
        rank = (-len(component), min(point[node] for node in component))
        if district not in best or rank < best[district][1]:
            best[district] = (number, rank)

    keep = {number for number, _ in best.values()}
    component = pd.Series(node_ids).map(component_of)
    cut_off = valid.to_numpy() & ~component.isin(keep).to_numpy()
    nodes_gdf.loc[cut_off, column] = INVALID_DISTRICT
    return nodes_gdf


def _find_gateways(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    column: str,
) -> gpd.GeoDataFrame:
    """Identify nodes lying on a district boundary.

    ``gateway`` is 1 for a node joined by a street to a node of another district (``column``),
    otherwise 0. A missing district counts as a district of its own; the ends of a street that
    are not in ``nodes_gdf`` are ignored.
    """
    nodes_gdf = nodes_gdf.copy()
    district = pd.Series(pd.factorize(nodes_gdf[column])[0], index=nodes_gdf["nodeID"].to_numpy())
    district = district[~district.index.duplicated()]
    u, v = edges_gdf["u"].to_numpy(), edges_gdf["v"].to_numpy()
    ends = pd.DataFrame({"node": np.concatenate([u, v]), "other": np.concatenate([v, u])})
    ends = ends[ends["node"].isin(district.index) & ends["other"].isin(district.index)]
    differ = district.reindex(ends["node"]).to_numpy() != district.reindex(ends["other"]).to_numpy()
    nodes_gdf["gateway"] = nodes_gdf["nodeID"].isin(ends["node"][differ]).astype("int64")
    return nodes_gdf


# Deprecated: they moved to PedSimCity (MOVED_OUT); each warns and answers as before.


@network_aware("nodes")
def amend_nodes_membership(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    column: str,
    min_size_district: int = 10,
    barrier_field: str | None = None,
) -> gpd.GeoDataFrame:
    """Deprecated, removed in cityImage 4.0: amending the districts of a network's nodes is
    PedSimCity's (``pipeline/districts.py``). Nodes of districts smaller than
    ``min_size_district``, or cut off from the rest of their district, join a neighbouring one;
    ``barrier_field`` names the streets that do not hold a district together. The network must be
    connected; a ValueError when amending cannot finish."""
    warn_moved_out("amend_nodes_membership")
    return _amend_nodes_membership(nodes_gdf, edges_gdf, column, min_size_district, barrier_field)


@network_aware("nodes")
def find_gateways(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    column: str,
) -> gpd.GeoDataFrame:
    """Deprecated, removed in cityImage 4.0: gateways are PedSimCity's
    (``pipeline/districts.py``). ``gateway`` is 1 for a node joined by a street to a node of
    another district (``column``), otherwise 0."""
    warn_moved_out("find_gateways")
    return _find_gateways(nodes_gdf, edges_gdf, column)


def polygonise_partitions(
    edges_gdf: gpd.GeoDataFrame,
    column: str,
    convex_hull: bool = True,
    buffer: float = 30,
    *,
    blocks: bool = False,
    min_block_width: float = 20,
    closing: float = 50,
) -> gpd.GeoDataFrame:
    """Deprecated, removed in cityImage 4.0: the districts are drawn from the streets' centroids
    (:func:`district_polygons`). Draws the districts of a partition of the streets from the
    streets themselves: buffered, with the blocks they close, and with ``convex_hull`` their
    convex hull; with ``blocks=True``, as the blocks all the streets close, each to one
    district."""
    warn_deprecated_function("polygonise_partitions")
    return _polygonise_partitions(
        edges_gdf,
        column,
        convex_hull,
        buffer,
        blocks=blocks,
        min_block_width=min_block_width,
        closing=closing,
    )


# Moved to PedSimCity: public until cityImage 4.0, with a FutureWarning.


def districts_to_nodes_from_edges(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    column: str,
) -> gpd.GeoDataFrame:
    """Deprecated, removed in cityImage 4.0 (districts_to_nodes_from_edges moves to PedSimCity).
    Assign edge-based district IDs to nodes: each node takes the district of its nearest street that
    has one (streets left out of the partition, such as those crossing a barrier, are skipped).
    Where several such streets are as near, as at a junction of streets of different districts, the
    node takes the district most of them belong to, then the lowest.
    """
    warn_moved_out("districts_to_nodes_from_edges")
    return _districts_to_nodes_from_edges(nodes_gdf, edges_gdf, column)


def districts_to_edges_from_nodes(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    column: str,
) -> gpd.GeoDataFrame:
    """Deprecated, removed in cityImage 4.0 (districts_to_edges_from_nodes moves to PedSimCity).
    Assign node-based district IDs to edges.
    """
    warn_moved_out("districts_to_edges_from_nodes")
    return _districts_to_edges_from_nodes(nodes_gdf, edges_gdf, column)


def districts_to_nodes_from_polygons(
    nodes_gdf: gpd.GeoDataFrame,
    partitions_gdf: gpd.GeoDataFrame,
    column: str,
) -> gpd.GeoDataFrame:
    """Deprecated, removed in cityImage 4.0 (districts_to_nodes_from_polygons moves to PedSimCity).
    Assign polygon-based district IDs to nodes: each node takes the district of the polygon it lies
    in, or else of the nearest. In several polygons (on a border), or as near to several, it takes
    the district most of them belong to, then the lowest. The nodes may be of any network: the
    districts' own, or another over the same area (a walk network for the districts of the drive
    network, from ``district_polygons``).
    """
    warn_moved_out("districts_to_nodes_from_polygons")
    return _districts_to_nodes_from_polygons(nodes_gdf, partitions_gdf, column)


# Deprecated: public until cityImage 4.0, with a FutureWarning.


def regions_from_dual_partition(
    partition: Mapping[Any, int],
    dual_graph: Any,
    edges_gdf: gpd.GeoDataFrame,
    *,
    column: str = "p_topo",
) -> gpd.GeoDataFrame:
    """Deprecated, removed in cityImage 4.0: map the partition onto the streets or nodes yourself,
    or use identify_regions_dual or identify_regions_primal. Assign a precomputed dual-graph
    partition to primal street segments.
    """
    warn_deprecated_function("regions_from_dual_partition")
    return _regions_from_dual_partition(partition, dual_graph, edges_gdf, column=column)


def regions_from_primal_partition(
    partition: Mapping[Any, int],
    nodes_gdf: gpd.GeoDataFrame,
    *,
    column: str = "p_topo",
) -> gpd.GeoDataFrame:
    """Deprecated, removed in cityImage 4.0: map the partition onto the streets or nodes yourself,
    or use identify_regions_dual or identify_regions_primal. Assign a precomputed primal-graph
    partition to street nodes.
    """
    warn_deprecated_function("regions_from_primal_partition")
    return _regions_from_primal_partition(partition, nodes_gdf, column=column)


__getattr__ = module_getattr(__name__)
