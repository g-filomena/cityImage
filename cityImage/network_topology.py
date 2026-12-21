"""Network topology preparation utilities.

This module is the hard replacement for the old split modules:

* ``graph_clean.py``
* ``graph_consolidate.py``
* ``graph_topology.py``

The purpose is to keep all legacy graph-preparation behaviour in one explicit
boundary module, while the core cityImage semantics rely on already-prepared
``nodes_gdf``/``edges_gdf`` inputs.

No live OSM/file loading is owned here. For new work, prefer external network
preparation tools first, then pass cleaned GeoDataFrames into cityImage. These
helpers are retained for workflows that need the historical cityImage topology
operations.
"""

from __future__ import annotations

import functools
from collections import defaultdict

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from shapely import STRtree
from shapely.geometry import LineString, Point

from ._deprecation import module_getattr, renamed_parameters
from .angles import _round_coord as _coord_key
from .data_utils import _is_missing_scalar, convert_numeric_columns
from .geometry import center_line
from .graph import _oneway_flags, graph_from_gdf, node_degrees
from .network import JOINED_COLUMNS, _all_values, _value_parts
from .street_network import network_aware


# -----------------------------------------------------------------------------
# Topology fixing
# -----------------------------------------------------------------------------
def _index_like(gdf, original, id_column):
    """Index ``gdf`` by its ID column (named as ``original``'s index) if ``original`` is indexed by
    its IDs, else by position."""
    if original.index.equals(pd.Index(original[id_column])):
        gdf = gdf.set_index(id_column, drop=False)
        gdf.index.name = original.index.name
        return gdf
    return gdf.reset_index(drop=True)


def _index_as_given(step):
    """Return a step's nodes and edges indexed as the caller's were: by their IDs where the
    caller's were, else by position (0..n-1), never by a filtered position with gaps."""

    @functools.wraps(step)
    def wrapper(nodes_gdf, edges_gdf, *args, **kwargs):
        nodes_out, edges_out = step(nodes_gdf, edges_gdf, *args, **kwargs)
        return (
            _index_like(nodes_out, nodes_gdf, "nodeID"),
            _index_like(edges_out, edges_gdf, "edgeID"),
        )

    return wrapper


@network_aware("network")
@_index_as_given
def fix_network_topology(nodes_gdf, edges_gdf):
    """
    Node the network at shared, un-noded vertices.

    An edge is split at one of its own internal vertices only when that vertex **coincides with a
    vertex** (endpoint or internal) of another edge: two edges genuinely meet there but the junction
    was never noded. Crossings that do **not** share a vertex are left intact — this covers
    grade-separated bridges/tunnels and ways that merely cross in 2D, which must not be noded, as
    well as an edge whose vertex happens to fall on another edge's interior (the split would only be
    undone by the pseudo-node simplification anyway). No new vertices are ever introduced.

    Existing nodes and edges keep their IDs, attributes and dtypes: a split edge keeps its edgeID
    on its first piece, and a split point takes the node already there or, if there is none, a new
    node (see _split_edges).

    Parameters
    ----------
    nodes_gdf: Point GeoDataFrame
        The nodes (junctions) GeoDataFrame.
    edges_gdf: LineString GeoDataFrame
        The street segments GeoDataFrame.

    Returns
    -------
    nodes_gdf, edges_gdf: tuple of GeoDataFrames
        Copies of the nodes, with any new junction added, and of the updated edges.
    """
    coords_list = [list(geometry.coords) for geometry in edges_gdf.geometry]

    # coordinate -> set of edge positions carrying it as any vertex (endpoint or internal)
    vertex_edges = defaultdict(set)
    for pos, coords in enumerate(coords_list):
        for coord in coords:
            vertex_edges[_coord_key(coord)].add(pos)

    # An internal vertex that is also a vertex of a *different* edge is a shared, un-noded junction
    # -> a split point. Endpoints are already u/v nodes, so only internal vertices are considered.
    split_keys = []
    for pos, coords in enumerate(coords_list):
        endpoints = {_coord_key(coords[0]), _coord_key(coords[-1])}
        internal = {_coord_key(coord) for coord in coords[1:-1]} - endpoints
        split_keys.append({key for key in internal if vertex_edges[key] - {pos}})

    return _split_edges(nodes_gdf, edges_gdf, split_keys)


@network_aware("network")
@_index_as_given
def fix_fake_self_loops(nodes_gdf, edges_gdf):
    """
    Split edges that run through an existing node without being split there.

    An internal vertex of an edge that lies on a node (another edge's end, or the edge's own start
    or end, as in a way that loops back through its first node) becomes a split point. A node's
    position is its point and the end coordinates of its edges, so float noise between the two
    does not hide it. Existing nodes and edges keep their IDs, attributes and dtypes (see
    _split_edges).

    Parameters
    ----------
    nodes_gdf: Point GeoDataFrame
        The nodes (junctions) GeoDataFrame.
    edges_gdf: LineString GeoDataFrame
        The street segments GeoDataFrame.

    Returns
    -------
    nodes_gdf, edges_gdf: tuple of GeoDataFrames
        Copies of the nodes and of the updated edges.
    """
    node_keys = {_coord_key(point.coords[0]) for point in nodes_gdf.geometry}
    for geometry in edges_gdf.geometry:
        node_keys.add(_coord_key(geometry.coords[0]))
        node_keys.add(_coord_key(geometry.coords[-1]))
    split_keys = [
        {_coord_key(coord) for coord in geometry.coords[1:-1]} & node_keys
        for geometry in edges_gdf.geometry
    ]
    return _split_edges(nodes_gdf, edges_gdf, split_keys)


def _split_at_vertices(line, keys):
    """Split a line at each internal vertex whose ``_coord_key`` is in ``keys``, keeping z.

    A piece that would have no length (a vertex repeated at a split point, or at the line's end)
    is left out: the pieces either side of it already meet there.
    """
    coords = list(line.coords)
    lines, current = [], [coords[0]]
    start, moved = _coord_key(coords[0]), False
    for coord in coords[1:-1]:
        current.append(coord)
        key = _coord_key(coord)
        moved = moved or key != start
        if key in keys:
            if moved:
                lines.append(LineString(current))
            current, start, moved = [coord], key, False
    current.append(coords[-1])
    if moved or _coord_key(coords[-1]) != start or not lines:
        lines.append(LineString(current))
    return lines


def _oriented_ends(nodes_gdf, edges_gdf):
    """Per edge, the nodes at the first and at the last coordinate of its geometry.

    That is ``(u, v)``, or ``(v, u)`` for a line stored against its labels: whichever pairing puts
    the labelled nodes nearer to the line's ends.
    """
    xy = {
        node_id: point.coords[0]
        for node_id, point in zip(nodes_gdf["nodeID"], nodes_gdf.geometry, strict=True)
    }

    def _d2(a, b):
        return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2

    ends = []
    for u, v, line in zip(edges_gdf["u"], edges_gdf["v"], edges_gdf.geometry, strict=True):
        first, last = line.coords[0], line.coords[-1]
        reversed_ = (
            u != v
            and u in xy
            and v in xy
            and _d2(first, xy[v]) + _d2(last, xy[u]) < _d2(first, xy[u]) + _d2(last, xy[v])
        )
        ends.append((v, u) if reversed_ else (u, v))
    return ends


def _split_edges(nodes_gdf, edges_gdf, split_keys):
    """Split edges at internal vertices, keeping every existing nodeID, edgeID, attribute and dtype.

    ``split_keys`` holds, per edge row, the ``_coord_key`` of the vertices to split that edge at,
    wherever the edge passes them. The pieces of a split edge are copies of its row, oriented by
    its geometry: the first starts at the node at the line's first coordinate and keeps the edgeID,
    the last ends at the node at its last coordinate, and the others get new edgeIDs after the
    largest. A split point takes the node at its coordinates (a node's point, or an edge end
    labelled with it) or, if there is none, a new node after the largest nodeID, shared by every
    edge split there. A new node's ``z`` is the vertex's own, or else interpolated along the edge
    between its end nodes; its other columns are left missing (integer and boolean columns become
    nullable to hold that).
    """
    nodes_gdf, edges_gdf = nodes_gdf.copy(), edges_gdf.copy()
    if not any(split_keys):
        return nodes_gdf, edges_gdf

    ends = _oriented_ends(nodes_gdf, edges_gdf)
    node_at = {}
    for node_id, point in zip(nodes_gdf["nodeID"], nodes_gdf.geometry, strict=True):
        node_at.setdefault(_coord_key(point.coords[0]), node_id)
    for (start, end), line in zip(ends, edges_gdf.geometry, strict=True):
        node_at.setdefault(_coord_key(line.coords[0]), start)
        node_at.setdefault(_coord_key(line.coords[-1]), end)

    if "z" in nodes_gdf.columns:
        node_z = dict(zip(nodes_gdf["nodeID"], nodes_gdf["z"], strict=True))
    elif nodes_gdf.geometry.has_z.any():
        node_z = dict(zip(nodes_gdf["nodeID"], nodes_gdf.geometry.z, strict=True))
    else:
        node_z = {}
    node_dims = 3 if nodes_gdf.geometry.has_z.any() else 2
    next_node = nodes_gdf["nodeID"].max() + 1 if len(nodes_gdf) else 0
    next_edge = edges_gdf["edgeID"].max() + 1
    new_nodes = []

    def _node_for(coord, fraction, start, end):
        nonlocal next_node
        key = _coord_key(coord)
        if key in node_at:
            return node_at[key]
        z = coord[2] if len(coord) > 2 else None
        z_start, z_end = node_z.get(start), node_z.get(end)
        if z is None and not (_is_missing_scalar(z_start) or _is_missing_scalar(z_end)):
            z = z_start + fraction * (z_end - z_start)
        point = coord[:2] if z is None else (coord[0], coord[1], z)
        node = {"nodeID": next_node, "geometry": Point(point[:node_dims])}
        for column, value in zip(("x", "y", "z"), point, strict=False):
            if column in nodes_gdf.columns:
                node[column] = value
        new_nodes.append(node)
        node_at[key] = next_node
        next_node += 1
        return node_at[key]

    take, geometries, edge_ids, us, vs, order = [], [], [], [], [], []
    for pos, keys in enumerate(split_keys):
        if not keys:
            continue
        line, (start, end) = edges_gdf.geometry.iloc[pos], ends[pos]
        lines = _split_at_vertices(line, keys)
        travelled, piece_u = 0.0, start
        for n, piece in enumerate(lines):
            travelled += piece.length
            if n == len(lines) - 1:
                piece_v = end
            else:
                fraction = travelled / line.length if line.length else 0.0
                piece_v = _node_for(piece.coords[-1], fraction, start, end)
            if n == 0:
                edge_ids.append(edges_gdf["edgeID"].iloc[pos])
            else:
                edge_ids.append(next_edge)
                next_edge += 1
            take.append(pos)
            geometries.append(piece)
            us.append(piece_u)
            vs.append(piece_v)
            order.append((pos, n))
            piece_u = piece_v

    # Pieces are copies of their edge's row, so every column keeps its dtype.
    pieces = edges_gdf.iloc[take].reset_index(drop=True)
    pieces["edgeID"] = pd.Series(edge_ids).astype(edges_gdf["edgeID"].dtype)
    pieces["u"] = pd.Series(us).astype(edges_gdf["u"].dtype)
    pieces["v"] = pd.Series(vs).astype(edges_gdf["v"].dtype)
    pieces[edges_gdf.geometry.name] = gpd.GeoSeries(geometries, crs=edges_gdf.crs)

    # The pieces of a split edge take its place in the frame, so row order is kept.
    kept = [pos for pos, keys in enumerate(split_keys) if not keys]
    new_edges = pd.concat([edges_gdf.iloc[kept].reset_index(drop=True), pieces], ignore_index=True)
    sort_key = [(pos, 0) for pos in kept] + order
    new_edges = new_edges.iloc[sorted(range(len(sort_key)), key=sort_key.__getitem__)]
    new_edges["length"] = new_edges.geometry.length
    new_edges = _index_like(new_edges, edges_gdf, "edgeID")

    if new_nodes:
        added = gpd.GeoDataFrame(new_nodes, geometry="geometry", crs=nodes_gdf.crs)
        if nodes_gdf.geometry.name != "geometry":
            added = added.rename_geometry(nodes_gdf.geometry.name)
        combined = _keep_dtypes(pd.concat([nodes_gdf, added]), nodes_gdf)
        nodes_gdf = _index_like(combined, nodes_gdf, "nodeID")

    return nodes_gdf, new_edges


def _keep_dtypes(gdf, original):
    """Cast ``gdf``'s columns back to ``original``'s dtypes after rows with missing values were
    added: integer and boolean columns become their nullable counterparts where a value is missing.
    """
    for column, dtype in original.dtypes.items():
        if column == original.geometry.name or gdf[column].dtype == dtype:
            continue
        if gdf[column].isna().any():
            if pd.api.types.is_bool_dtype(dtype):
                dtype = "boolean"
            elif pd.api.types.is_integer_dtype(dtype) and not isinstance(
                dtype, pd.api.extensions.ExtensionDtype
            ):
                dtype = "Int64"
        gdf[column] = gdf[column].astype(dtype)
    return gdf


@network_aware("network")
@_index_as_given
def remove_disconnected_islands(nodes_gdf, edges_gdf):
    """
    Remove disconnected islands from a graph: keep the component with the most nodes and, of
    components with as many, the longest, then the one with the lowest point (smallest x, then y),
    so that the choice depends on the geometry alone.

    Parameters:
    -----------
    nodes_gdf: Point GeoDataFrame
        The nodes (junctions) GeoDataFrame.
    edges_gdf: LineString GeoDataFrame
        The street segments GeoDataFrame.

    Returns
    -------
    nodes_gdf, edges_gdf: tuple of GeoDataFrames
        The updated junctions and street segments GeoDataFrame.
    """
    # The components need the junctions and which streets join them, not their attributes.
    Ng = nx.Graph()
    Ng.add_nodes_from(nodes_gdf["nodeID"])
    Ng.add_edges_from(zip(edges_gdf["u"], edges_gdf["v"], strict=True))
    if Ng.number_of_nodes() == 0:
        return nodes_gdf, edges_gdf  # an empty network has no islands (and NetworkX raises)
    if not nx.is_connected(Ng):
        largest_component = _largest_component(Ng, nodes_gdf, edges_gdf)
        # Create a subgraph of Ng consisting only of this component:
        G = Ng.subgraph(largest_component)
        to_keep = list(G.nodes())
        nodes_gdf = nodes_gdf[nodes_gdf["nodeID"].isin(to_keep)]
        edges_gdf = edges_gdf[
            (edges_gdf.u.isin(nodes_gdf["nodeID"])) & (edges_gdf.v.isin(nodes_gdf["nodeID"]))
        ]

    return nodes_gdf, edges_gdf


def _largest_component(graph, nodes_gdf, edges_gdf):
    """The component ``remove_disconnected_islands`` keeps (see there)."""
    point = {
        node: _coord_key(p.coords[0])
        for node, p in zip(nodes_gdf["nodeID"], nodes_gdf.geometry, strict=True)
    }
    length = defaultdict(float)
    component_of = {}
    components = list(nx.connected_components(graph))
    for k, component in enumerate(components):
        for node in component:
            component_of[node] = k
    for u, line in zip(edges_gdf["u"], edges_gdf.geometry, strict=True):
        length[component_of[u]] += line.length

    def rank(k):
        return (-len(components[k]), -round(length[k], 6), min(point[n] for n in components[k]))

    return components[min(range(len(components)), key=rank)]


# -----------------------------------------------------------------------------
# Network cleaning
# -----------------------------------------------------------------------------
@network_aware("network")
@renamed_parameters
def clean_network(
    nodes_gdf,
    edges_gdf,
    dead_ends=False,
    remove_islands=True,
    same_vertices_edges=True,
    self_loops=True,
    fix_topology=False,
    preserve_direction=False,
    nodes_to_keep_regardless=None,
    same_vertices_tolerance=5.0,
):
    """
    Cleans a street network by applying a series of topology and geometry corrections to nodes and edges GeoDataFrames.


    This function can:
        - Remove pseudo-nodes
        - Remove duplicate nodes and edges (by geometry or node pairing)
        - Remove disconnected islands (optional)
        - Remove edges with the same vertices but different geometry (optional)
        - Remove dead-ends (optional)
        - Remove self-loops (optional)
        - Fix topology by breaking lines at intersections (optional)

    The steps that only remove or merge (duplicates, self-loops, dead ends, streets mapped twice,
    pseudo-nodes) repeat until a whole pass changes nothing, so the network returned is one that
    a second call with the same options leaves as it is. Whether a network is already so is
    :meth:`StreetNetwork.is_clean <cityImage.StreetNetwork.is_clean>`, with the same options.

    Parameters
    ----------
    nodes_gdf : GeoDataFrame
        Point GeoDataFrame containing network nodes (junctions), must include a unique node ID column.
    edges_gdf : GeoDataFrame
        LineString GeoDataFrame containing street segments, must include columns for start/end node IDs and geometry.
    dead_ends : bool, optional
        If True, removes dead-end nodes and corresponding edges. Default is False.
    remove_islands : bool, optional
        If True, removes disconnected components ("islands") in the network. Default is True.
    same_vertices_edges : bool, optional
        If True, resolves multiple edges between the same pair of nodes: a street mapped more
        than once (within 10% in length and `same_vertices_tolerance` in distance) is reduced to
        its most central edge, and different streets are kept as parallel edges (see
        clean_same_vertices_edges). Default is True.
    same_vertices_tolerance : float, optional
        Largest distance, in CRS units, between two edges joining the same nodes for them to be
        taken as one street mapped twice (see clean_same_vertices_edges). Default is 5.
    self_loops : bool, optional
        If True, removes self-loop edges (where start and end node are the same). A loop street,
        which leaves a junction and returns to it, is one such edge once its pseudo-nodes are
        merged, however many nodes it was mapped with. False keeps it. Default is True.
    fix_topology : bool, optional
        If True, breaks lines at intersections with other lines in the streets GeoDataFrame. Default is False.
    preserve_direction : bool, optional
        If True, considers edge direction: edges with the same coordinates but opposite directions are not considered duplicates,
        and a pseudo-node where the direction changes is kept (see simplify_graph), so `oneway` stays exact.
        `oneway` is then read as in `dual_gdf`: True, 1 or "yes" is one-way, False, 0, "no" or missing
        is two-way; any other value, such as OSM's "-1" or "reversible", raises a ValueError.
        If False, such edges are treated as duplicates. Default is False.
    nodes_to_keep_regardless : list, optional
        List of node IDs to always keep, even if they would otherwise be removed (e.g. for transport stations). Default is empty list.

    Returns
    -------
    nodes_gdf : GeoDataFrame
        Cleaned nodes GeoDataFrame.
    edges_gdf : GeoDataFrame
        Cleaned edges GeoDataFrame.
    """

    nodes_gdf, edges_gdf, _ = _clean(
        nodes_gdf,
        edges_gdf,
        dead_ends=dead_ends,
        remove_islands=remove_islands,
        same_vertices_edges=same_vertices_edges,
        self_loops=self_loops,
        fix_topology=fix_topology,
        preserve_direction=preserve_direction,
        nodes_to_keep_regardless=nodes_to_keep_regardless,
        same_vertices_tolerance=same_vertices_tolerance,
    )
    return nodes_gdf, edges_gdf


def _clean(
    nodes_gdf,
    edges_gdf,
    *,
    dead_ends=False,
    remove_islands=True,
    same_vertices_edges=True,
    self_loops=True,
    fix_topology=False,
    preserve_direction=False,
    nodes_to_keep_regardless=None,
    same_vertices_tolerance=5.0,
    first_change_only=False,
):
    """clean_network's work, with what each step changed: (nodes, edges, changes), where
    ``changes`` maps a step's name to [nodes removed, nodes added, edges removed, edges added,
    edges whose geometry changed], summed over the passes. With ``first_change_only``, raises
    _Changed at the first step that changes the network instead (see _is_clean)."""
    keep = list(nodes_to_keep_regardless or [])
    changes = defaultdict(lambda: [0, 0, 0, 0, 0])
    crs = nodes_gdf.crs
    nodes_gdf, edges_gdf = _prepare_dataframes(nodes_gdf, edges_gdf)

    def run(name, step):
        nonlocal nodes_gdf, edges_gdf
        node_ids, edge_ids = set(nodes_gdf["nodeID"]), set(edges_gdf["edgeID"])
        nodes_gdf, edges_gdf = step(nodes_gdf, edges_gdf)
        new_nodes, new_edges = set(nodes_gdf["nodeID"]), set(edges_gdf["edgeID"])
        record = changes[name]
        record[0] += len(node_ids - new_nodes)
        record[1] += len(new_nodes - node_ids)
        record[2] += len(edge_ids - new_edges)
        record[3] += len(new_edges - edge_ids)
        if first_change_only and any(record):
            raise _Changed(name)

    def without_self_loops(nodes, edges):
        edges = edges[edges["u"] != edges["v"]]
        return _drop_unused_nodes(nodes, edges), edges

    def without_elevators(nodes, edges):
        if "highway" not in edges.columns:
            return nodes, edges
        return nodes, edges[edges["highway"] != "elevator"]

    # an elevator is not a street
    run("remove_elevators", without_elevators)
    # removes fake self-loops wrongly coded by the data source
    run("fix_fake_self_loops", fix_fake_self_loops)
    # Topology first: ways that cross at a shared vertex without either ending there are not joined
    # until it is fixed, so a dead-end or island test before it sees streets as cut off that are not.
    if fix_topology:
        run("fix_network_topology", fix_network_topology)
    if dead_ends:
        run("fix_dead_ends", lambda n, e: fix_dead_ends(n, e, keep))
    if remove_islands:
        run("remove_disconnected_islands", remove_disconnected_islands)

    # The steps of a pass only remove or merge nodes and edges, never add one: the passes repeat
    # until one changes nothing, which must come. What a pass leaves is therefore what every step
    # leaves as it is, with no separate test of when to stop that could disagree with a step.
    while True:
        size = (len(nodes_gdf), len(edges_gdf))
        edges_gdf["length"] = edges_gdf["geometry"].length  # to account for small changes
        run("clean_duplicate_nodes", clean_duplicate_nodes)
        if self_loops:
            run("self_loops", without_self_loops)
        if dead_ends:
            run("fix_dead_ends", lambda n, e: fix_dead_ends(n, e, keep))
        run(
            "clean_duplicate_edges",
            lambda n, e: clean_duplicate_edges(n, e, preserve_direction, self_loops=self_loops),
        )
        # edges with different geometries but same u-v nodes pairs
        if same_vertices_edges:
            run(
                "clean_same_vertices_edges",
                lambda n, e: clean_same_vertices_edges(
                    n, e, preserve_direction, same_vertices_tolerance
                ),
            )
        run("simplify_graph", lambda n, e: simplify_graph(n, e, keep, preserve_direction))
        if self_loops:
            run("self_loops", without_self_loops)
        if dead_ends:
            run("fix_dead_ends", lambda n, e: fix_dead_ends(n, e, keep))
        if (len(nodes_gdf), len(edges_gdf)) == size:
            break

    # No second island removal here: the loop (node/edge de-duplication, dead-end and pseudo-node
    # removal) can only merge or peel, never split a component, so any islands were already removed
    # before the loop.
    nodes_gdf["x"], nodes_gdf["y"] = nodes_gdf.geometry.x, nodes_gdf.geometry.y
    before = edges_gdf.geometry.to_wkb()
    edges_gdf = correct_edge_geometries(nodes_gdf, edges_gdf)  # correct edges coordinates
    changes["correct_edge_geometries"][4] += int((edges_gdf.geometry.to_wkb() != before).sum())
    if first_change_only:
        if changes["correct_edge_geometries"][4]:
            raise _Changed("correct_edge_geometries")
        return nodes_gdf, edges_gdf, {}
    nodes_gdf, edges_gdf = _finalize_dataframes(nodes_gdf, edges_gdf, crs)
    return nodes_gdf, edges_gdf, {name: record for name, record in changes.items() if any(record)}


class _Changed(Exception):
    """A step of _clean changed the network (raised with ``first_change_only``)."""


def _is_clean(nodes_gdf, edges_gdf, **options):
    """Whether clean_network, with these options, would leave the network as it is; the same
    answer as an empty _clean_report, but it stops at the first step that changes something."""
    try:
        _clean(nodes_gdf, edges_gdf, first_change_only=True, **options)
    except _Changed:
        return False
    return True


def _clean_report(nodes_gdf, edges_gdf, **options):
    """What clean_network, with these options, would change in the network, one line per step;
    empty when it would leave the network as it is."""
    _, _, changes = _clean(nodes_gdf, edges_gdf, **options)
    lines = []
    for name, (nodes_out, nodes_in, edges_out, edges_in, moved) in changes.items():
        parts = [
            f"{verb} {count} {what}"
            for verb, count, what in (
                ("removes", nodes_out, "nodes"),
                ("adds", nodes_in, "nodes"),
                ("removes", edges_out, "edges"),
                ("adds", edges_in, "edges"),
                ("moves the ends of", moved, "edges"),
            )
            if count
        ]
        lines.append(f"{name} {', '.join(parts)}")
    return lines


def _prepare_dataframes(nodes_gdf, edges_gdf):
    """
    Prepare nodes and edges dataframes for further analysis by extracting the x,y coordinates of the nodes
    and adding new columns to the edges dataframe.

    Parameters
    ----------
    nodes_gdf: Point GeoDataFrame
        nodes (junctions) GeoDataFrame.
    edges_gdf: LineString GeoDataFrame
        The street segments GeoDataFrame.
    crs : str, or pyproj.CRS
        Coordinate Reference System for the output GeoDataFrames. Can be a string (e.g. 'EPSG:32633'), or a pyproj.CRS object.

    Returns:
    ----------
    nodes_gdf, edges_gdf: tuple of GeoDataFrames
        The cleaned junctions and street segments GeoDataFrames.
    """

    nodes_gdf = nodes_gdf.copy().set_index("nodeID", drop=False)
    edges_gdf = edges_gdf.copy().set_index("edgeID", drop=False)

    nodes_gdf.index.name, edges_gdf.index.name = None, None
    nodes_gdf["x"], nodes_gdf["y"] = nodes_gdf.geometry.x, nodes_gdf.geometry.y
    edges_gdf = edges_gdf.sort_index()
    return nodes_gdf, edges_gdf


def _finalize_dataframes(nodes_gdf, edges_gdf, crs):
    """
    Final steps to output clean dataframes.

    Parameters
    ----------
    nodes_gdf: Point GeoDataFrame
        nodes (junctions) GeoDataFrame.
    edges_gdf: LineString GeoDataFrame
        The street segments GeoDataFrame.
    crs : str, or pyproj.CRS
        Coordinate Reference System for the output GeoDataFrames. Can be a string (e.g. 'EPSG:32633'), or a pyproj.CRS object.

    Returns:
    ----------
    nodes_gdf, edges_gdf: tuple of GeoDataFrames
        The cleaned junctions and street segments GeoDataFrames.
    """

    nodes_gdf = nodes_gdf.drop(["wkt"], axis=1, errors="ignore")  # remove temporary columns
    edges_gdf = edges_gdf.drop(["coords", "tmp", "code", "wkt"], axis=1, errors="ignore")
    edges_gdf["length"] = edges_gdf["geometry"].length
    edges_gdf = edges_gdf.set_index("edgeID", drop=False)
    nodes_gdf = nodes_gdf.set_index("nodeID", drop=False)
    nodes_gdf.index.name = None
    edges_gdf.index.name = None
    nodes_gdf = convert_numeric_columns(nodes_gdf)
    edges_gdf = convert_numeric_columns(edges_gdf)
    nodes_gdf = nodes_gdf.set_crs(crs)
    edges_gdf = edges_gdf.set_crs(crs)
    return nodes_gdf, edges_gdf


def _oneway_of(edges_gdf):
    """Each edge's ``oneway`` as 1 or 0 (see graph._oneway_flags), by index; 0 without the column."""
    if "oneway" not in edges_gdf.columns:
        return dict.fromkeys(edges_gdf.index, 0)
    return _oneway_flags(edges_gdf["oneway"]).to_dict()


def _direction_breaks(first_oneway, second_oneway, first_at_u, second_at_u):
    """Whether two segments meeting at a pseudo-node cannot be merged without losing direction:
    one is one-way and the other is not, or both are one-way and do not run on from one into the
    other (they both start, or both end, at the node).
    """
    if first_oneway != second_oneway:
        return True
    return first_oneway == 1 and first_at_u == second_at_u


@network_aware("network")
@_index_as_given
def clean_duplicate_nodes(nodes_gdf, edges_gdf):
    """
    Removes duplicate nodes in a network based on coincident geometry, updating both nodes and edges GeoDataFrames.

    Nodes on the same point (as ``_coord_key`` rounds it, to 1e-10, and at the same ``z``, where
    there is one) are merged into the first of them. An unknown ``z`` (NaN) is a value of its own:
    two nodes on one point with no known ``z`` are merged, as in a 2D network, but a node of
    unknown ``z`` is not merged with one of known ``z``, which may be a bridge over it. Edges that referred to a merged node refer to
    the kept one, and their ends are moved onto its point. Neither input is modified.

    Parameters
    ----------
    nodes_gdf : GeoDataFrame
        Point GeoDataFrame containing network nodes (junctions).
    edges_gdf : GeoDataFrame
        LineString GeoDataFrame containing street segments.

    Returns
    -------
    nodes_gdf : GeoDataFrame
        Cleaned nodes GeoDataFrame with duplicates removed.
    edges_gdf : GeoDataFrame
        Edges GeoDataFrame with references to duplicate node IDs updated.
    """

    nodes_gdf = nodes_gdf.copy().set_index("nodeID", drop=False)
    nodes_gdf.index.name = None

    keys = pd.Series(
        [_coord_key(point.coords[0]) for point in nodes_gdf.geometry], index=nodes_gdf.index
    ).astype(str)
    if "z" in nodes_gdf.columns:
        keys = keys + "|" + nodes_gdf["z"].astype(float).round(10).astype(str)
    keep = nodes_gdf.index.to_series().groupby(keys.to_numpy(), sort=False).transform("first")
    node_mapping = keep[keep.index != keep].to_dict()

    if not node_mapping:
        return nodes_gdf, edges_gdf  # No changes needed

    new_nodes = nodes_gdf[keep.index == keep]
    edges_gdf = edges_gdf.copy()
    touched = edges_gdf["u"].isin(node_mapping.keys()) | edges_gdf["v"].isin(node_mapping.keys())
    edges_gdf[["u", "v"]] = edges_gdf[["u", "v"]].replace(node_mapping)
    if touched.any():
        edges_gdf.loc[touched, "geometry"] = _ends_on_nodes(new_nodes, edges_gdf[touched])
    return new_nodes, edges_gdf


def _ends_on_nodes(nodes_gdf, edges_gdf):
    """The edges' geometries with their first and last vertex moved onto their u and v nodes'
    points (x and y; a vertex's z is kept)."""
    point_of = dict(zip(nodes_gdf["nodeID"], nodes_gdf.geometry, strict=True))
    lines = []
    for u, v, line in zip(edges_gdf["u"], edges_gdf["v"], edges_gdf.geometry, strict=True):
        coords = list(line.coords)
        for at, node in ((0, u), (-1, v)):
            point = point_of[node]
            coords[at] = (point.x, point.y, *coords[at][2:])
        lines.append(LineString(coords))
    return gpd.GeoSeries(lines, index=edges_gdf.index, crs=edges_gdf.crs)


@network_aware("network")
@_index_as_given
def simplify_graph(
    nodes_gdf,
    edges_gdf,
    nodes_to_keep_regardless=None,
    preserve_direction=False,
):
    """

    The function identify pseudo-nodes, namely nodes that represent intersection between only 2 segments.
    The segments geometries are merged and the node is removed from the nodes_gdf GeoDataFrame.
    The merged segment may join two nodes already joined by another segment: parallel segments
    are kept (see clean_same_vertices_edges). Merging the last pseudo-node of a loop street leaves
    a self-loop, which is kept: whether it stays is clean_network's `self_loops`. Each
    attribute of a merged segment takes the non-null value covering the greatest length among the
    segments merged into it; a tie goes to the value first by its text, so the result does not
    depend on the IDs. ``name``, ``maxspeed``, ``lit`` and ``surface`` keep every value of the
    segments instead, as one text separated by ``"; "`` (as for edges OSMnx merges).

    With `preserve_direction`, a pseudo-node is kept where merging would lose the direction of a
    one-way street (``oneway`` True, 1 or "yes"): one segment is one-way and the other is not, or
    both are one-way but do not run on from one into the other. One-way segments that do are
    merged in their direction. A ``oneway`` value other than True/1/"yes" or False/0/"no"/missing
    (OSM's "-1", "reversible") raises a ValueError.

    Parameters
    ----------
    nodes_gdf: Point GeoDataFrame
        The nodes (junctions) GeoDataFrame.
    edges_gdf: LineString GeoDataFrame
        The street segments GeoDataFrame.
    nodes_to_keep_regardless: list
        List of nodeIDs representing nodes to keep, even when pseudo-nodes (e.g. stations, when modelling transport networks).
    preserve_direction: bool
        Whether a pseudo-node where the direction changes is kept. Default is False.

    Returns
    -------
    nodes_gdf, edges_gdf: tuple of GeoDataFrames
        The cleaned junctions and street segments GeoDataFrames.
    """
    if nodes_to_keep_regardless is None:
        nodes_to_keep_regardless = []

    nodes_gdf = nodes_gdf.copy()
    edges_gdf = edges_gdf.copy()
    to_edit = list(set(n for n, d in node_degrees(edges_gdf).items() if d == 2))

    if len(to_edit) == 0:
        return (nodes_gdf, edges_gdf)

    # Pseudo-nodes by the edges' u and v rather than by nodes_gdf, which may lack a node an edge
    # refers to.
    if nodes_to_keep_regardless:
        keep = set(nodes_to_keep_regardless)
        to_edit = [node for node in to_edit if node not in keep]

    # In order of position, so that which node of a ring of pseudo-nodes is left (all of them
    # but one go) depends on the geometry alone, not on the IDs or the rows' order.
    end_point = {}
    for u, v, line in zip(edges_gdf["u"], edges_gdf["v"], edges_gdf.geometry, strict=True):
        end_point.setdefault(u, _coord_key(line.coords[0]))
        end_point.setdefault(v, _coord_key(line.coords[-1]))
    to_edit.sort(key=lambda node: end_point[node])

    # Edges as dicts, with a node -> edges map, so that each pseudo-node is resolved with dict
    # lookups rather than a scan of the frame. Of a node's edges, the two at the lowest frame
    # positions are merged.
    u_of = edges_gdf["u"].to_dict()
    v_of = edges_gdf["v"].to_dict()
    geom_of = edges_gdf["geometry"].to_dict()
    order = {eid: pos for pos, eid in enumerate(edges_gdf.index)}
    # A merged edge keeps its first piece's edgeID and, merging only equal values, its oneway.
    oneway_of = _oneway_of(edges_gdf) if preserve_direction else None

    incidence = defaultdict(set)
    for eid in edges_gdf.index:
        incidence[u_of[eid]].add(eid)
        incidence[v_of[eid]].add(eid)

    dropped_edges: set = set()
    dropped_nodes: set = set()
    pieces = {eid: [eid] for eid in edges_gdf.index}

    for nodeID in to_edit:
        incident = sorted(
            (e for e in incidence[nodeID] if e not in dropped_edges), key=order.__getitem__
        )
        if len(incident) == 0:
            dropped_nodes.add(nodeID)
            continue
        if len(incident) == 1:
            continue  # possible dead end

        first, second = incident[0], incident[1]
        u1, v1, u2, v2 = u_of[first], v_of[first], u_of[second], v_of[second]
        coords_first, coords_second = list(geom_of[first].coords), list(geom_of[second].coords)

        # Which end of each segment is the pseudo-node: two segments of a loop street share both
        # their ends, so the shared end alone does not say where they meet.
        first_at_u, second_at_u = u1 == nodeID, u2 == nodeID
        if preserve_direction and _direction_breaks(
            oneway_of[first], oneway_of[second], first_at_u, second_at_u
        ):
            continue
        if first_at_u and second_at_u:  # meeting at u
            new_u, new_v = v1, v2
            line_a, line_b = coords_first[::-1], coords_second
        elif first_at_u:  # meeting at u and v
            new_u, new_v = u2, v1
            line_a, line_b = coords_second, coords_first
        elif second_at_u:  # meeting at v and u
            new_u, new_v = u1, v2
            line_a, line_b = coords_first, coords_second
        else:  # meeting at v and v
            new_u, new_v = u1, u2
            line_a, line_b = coords_first, coords_second[::-1]

        # detach both edges from their endpoints and remove the pseudo-node and second segment
        incidence[u1].discard(first)
        incidence[v1].discard(first)
        incidence[u2].discard(second)
        incidence[v2].discard(second)
        dropped_edges.add(second)
        dropped_nodes.add(nodeID)

        if _coord_key(line_a[-1]) == _coord_key(line_b[0]):
            merged_line = line_a + line_b[1:]
        else:
            merged_line = line_a + line_b

        u_of[first], v_of[first] = new_u, new_v
        geom_of[first] = LineString(merged_line)
        incidence[new_u].add(first)
        incidence[new_v].add(first)
        pieces[first] += pieces.pop(second)

    original = edges_gdf
    surviving = [eid for eid in edges_gdf.index if eid not in dropped_edges]
    edges_gdf = edges_gdf.loc[surviving].copy()
    edges_gdf["u"] = edges_gdf.index.map(u_of)
    edges_gdf["v"] = edges_gdf.index.map(v_of)
    edges_gdf["geometry"] = edges_gdf.index.map(geom_of)
    merged = {eid: pieces[eid] for eid in surviving if len(pieces[eid]) > 1}
    if merged:
        edges_gdf = _merge_attributes(edges_gdf, original, merged)
        if "length" in edges_gdf.columns:
            targets = list(merged)
            edges_gdf.loc[targets, "length"] = edges_gdf.loc[targets].geometry.length

    if dropped_nodes:
        nodes_gdf = nodes_gdf[~nodes_gdf["nodeID"].isin(dropped_nodes)]

    return nodes_gdf, edges_gdf


_STRUCTURAL_EDGE_COLUMNS = frozenset(
    {"edgeID", "u", "v", "geometry", "length", "coords", "code", "tmp", "wkt"}
)


def _merge_attributes(edges_gdf, original, merged):
    """Give each merged edge, per attribute, the non-null value covering the most length; for
    ``name``, ``maxspeed``, ``lit`` and ``surface`` (``JOINED_COLUMNS``) every value of its pieces
    instead, as OSMnx's merges keep them: one text separated by ``"; "`` (``_all_values``), or the
    value itself when the pieces have only one.

    ``merged`` maps a surviving edgeID to the edgeIDs of ``original`` merged into it. A tie goes
    to the value first by its text (``repr``), whatever the IDs or the order of the pieces. Only
    the merged rows are written, so the other rows are left as they are, and so is each column's
    dtype unless a joined text goes into a column of another type (it becomes ``object``).
    """
    lengths = original.geometry.length
    long = pd.DataFrame(
        [(target, piece) for target, group in merged.items() for piece in group],
        columns=["_target", "_piece"],
    )
    long["_w"] = lengths.reindex(long["_piece"]).to_numpy()
    edges_gdf = edges_gdf.copy()
    for column in original.columns:
        if column in _STRUCTURAL_EDGE_COLUMNS or column == original.geometry.name:
            continue
        if column in JOINED_COLUMNS:
            edges_gdf = _join_values(edges_gdf, original[column], merged, column)
            continue
        values = original[column].reindex(long["_piece"]).to_numpy(dtype=object)
        present = np.array([not _is_missing_scalar(value) for value in values], dtype=bool)
        frame = long[present].assign(_v=values[present])
        if frame.empty:
            continue  # no merged edge has a value; each already carries a missing one
        frame["_k"] = [repr(value) for value in frame["_v"]]
        # Lengths rounded, so that pieces of equal length tie whatever their float noise.
        weight = frame.groupby(["_target", "_k"], sort=False)["_w"].sum().round(9).reset_index()
        best = weight.sort_values(
            ["_target", "_w", "_k"], ascending=[True, False, True], kind="stable"
        ).drop_duplicates("_target")
        # The piece each winning value was first met on: taking the value from the column by
        # that piece keeps the column's dtype.
        first_piece = frame.drop_duplicates(["_target", "_k"]).set_index(["_target", "_k"])[
            "_piece"
        ]
        targets = list(best["_target"])
        chosen = original[column].loc[
            [first_piece.loc[key] for key in zip(best["_target"], best["_k"], strict=True)]
        ]
        chosen.index = targets
        edges_gdf.loc[targets, column] = chosen
    return edges_gdf


def _join_values(edges_gdf, values, merged, column):
    """Write on each merged edge every value of its pieces in ``values`` (see _merge_attributes)."""
    by_piece = values.to_dict()
    joined = {}
    for target, group in merged.items():
        known = [by_piece[piece] for piece in group if _value_parts(by_piece[piece])]
        if not known:
            continue
        parts = {part for value in known for part in _value_parts(value)}
        single = len(parts) == 1 and not isinstance(known[0], (list, tuple, set, np.ndarray))
        joined[target] = known[0] if single else _all_values(known)
    if any(isinstance(v, str) for v in joined.values()) and edges_gdf[column].dtype != object:
        edges_gdf[column] = edges_gdf[column].astype(object)
    for target, value in joined.items():
        edges_gdf.at[target, column] = value
    return edges_gdf


@network_aware("network")
@_index_as_given
def fix_dead_ends(nodes_gdf, edges_gdf, nodes_to_keep_regardless=None):
    """

    The function removes dead-ends: nodes from where only one segment originates, and that segment.
    It repeats until none is left, so a street ending in a dead end is removed back to the junction
    where it meets the rest of the network. Removal stops at a node in `nodes_to_keep_regardless`,
    which is kept together with the segments leading from it back to that junction. A component
    with no loop has no such junction and is left as it is. Nodes no segment references are dropped.

    Parameters
    ----------
    nodes_gdf: Point GeoDataFrame
        The nodes (junctions) GeoDataFrame.
    edges_gdf: LineString GeoDataFrame
        The street segments GeoDataFrame
    nodes_to_keep_regardless: list
        List of nodeIDs never removed as dead ends (e.g. stations, when modelling transport
        networks).

    Returns
    -------
    nodes_gdf, edges_gdf: tuple of GeoDataFrames
        The cleaned junctions and street segments GeoDataFrames.
    """
    keep = set(nodes_to_keep_regardless or [])
    edge_ids = edges_gdf.index.to_list()
    us, vs = edges_gdf["u"].to_list(), edges_gdf["v"].to_list()

    # Peel dead ends from a queue, updating degrees as each segment goes: O(edges) in all.
    degree = defaultdict(int)
    incident = defaultdict(list)
    for pos, (u, v) in enumerate(zip(us, vs, strict=True)):
        degree[u] += 1
        degree[v] += 1
        incident[u].append(pos)
        incident[v].append(pos)

    removed = [False] * len(edge_ids)
    queue = [node for node, deg in degree.items() if deg == 1 and node not in keep]
    while queue:
        node = queue.pop()
        if degree[node] != 1:
            continue
        pos = next(p for p in incident[node] if not removed[p])
        removed[pos] = True
        other = vs[pos] if us[pos] == node else us[pos]
        degree[node] -= 1
        degree[other] -= 1
        if degree[other] == 1 and other not in keep:
            queue.append(other)

    # A component whose segments all went is loop-free: restore it rather than delete it.
    if any(removed):
        component = nx.Graph()
        component.add_edges_from(zip(us, vs, strict=True))
        survivors = {us[pos] for pos, gone in enumerate(removed) if not gone}
        for nodes in nx.connected_components(component):
            if nodes.isdisjoint(survivors):
                for pos in (p for node in nodes for p in incident[node]):
                    removed[pos] = False

    # By position: a boolean list selects columns, not rows, when it is empty (no edges).
    edges_gdf = edges_gdf.iloc[np.flatnonzero(~np.asarray(removed, dtype=bool))].copy()
    return _drop_unused_nodes(nodes_gdf.copy(), edges_gdf), edges_gdf


def _drop_unused_nodes(nodes_gdf, edges_gdf):
    """Keep only the nodes that some edge references as its u or v."""
    used = set(edges_gdf["u"]).union(edges_gdf["v"])
    return nodes_gdf[nodes_gdf["nodeID"].isin(used)].copy()


@network_aware("network")
@renamed_parameters
@_index_as_given
def clean_same_vertices_edges(
    nodes_gdf, edges_gdf, preserve_direction=False, same_vertices_tolerance=5.0
):
    """
    Resolves edges that share the same start and end nodes (same vertices).

    Edges joining the same pair of nodes are either one street mapped more than once, or different
    streets between the same two junctions (a crescent, a loop round a block). Two edges are taken
    as the same street when the longer is at most 10% longer than the shorter and they lie within
    `same_vertices_tolerance` of each other (Hausdorff distance). A street is every edge linked to
    another through a chain of such matches, so the grouping does not depend on edge order.

    Each street mapped more than once becomes one edge, the middle of its copies, ranked by their
    total distance to the others: with an odd number of copies the most central one, as mapped;
    with an even number the centre line of the two most central (see center_line), which keeps the
    row, edgeID and attributes of the more central, or shorter, of the two. Different streets are
    all kept, as parallel edges between the same nodes; no node is added.

    Self-loops (u equal to v) are left as they are: removing them is up to clean_duplicate_edges
    or the `self_loops` option of clean_network.

    If `preserve_direction` is False, treats edges as undirected (edges (u,v) and (v,u) are considered duplicates).
    If True, edges in opposite directions are not treated as duplicates.

    Parameters
    ----------
    nodes_gdf : GeoDataFrame
        GeoDataFrame of nodes (junctions), must include unique node IDs.
    edges_gdf : GeoDataFrame
        GeoDataFrame of street segments (edges), must include 'u', 'v', 'geometry', and 'length' columns.
    preserve_direction : bool
        Whether to preserve edge direction (see above).
    same_vertices_tolerance : float
        Largest distance, in CRS units, between two edges taken as the same street (default: 5).
        It keeps apart distinct streets of similar length, such as the two sides of a block.

    Returns
    -------
    nodes_gdf : GeoDataFrame
        Filtered nodes, only those referenced by remaining edges.
    edges_gdf : GeoDataFrame
        The edges, with each street mapped more than once reduced to one edge.
    """
    edges_gdf = edges_gdf.copy()
    edges_gdf["code"] = _pair_codes(edges_gdf, preserve_direction)
    edges_gdf["length"] = edges_gdf.geometry.length
    streets = _same_streets(edges_gdf, same_vertices_tolerance)
    if not streets:
        return nodes_gdf, edges_gdf

    for street in streets:
        if len(street) % 2 == 0:
            # No middle copy: the centre line of the two most central, in the kept edge's direction.
            kept, other = street[0], street[1]
            edges_gdf.loc[kept, "geometry"] = center_line(
                [edges_gdf.loc[kept, "geometry"], edges_gdf.loc[other, "geometry"]]
            )
            edges_gdf.loc[kept, "length"] = edges_gdf.loc[kept, "geometry"].length
    edges_gdf = edges_gdf.drop([index for street in streets for index in street[1:]], axis=0)
    return _drop_unused_nodes(nodes_gdf, edges_gdf), edges_gdf


def _content_rank(edges_gdf, positions):
    """A sort key per row (by position): the copy of a street to keep comes first.

    The copy with the most attributes set comes first, then the first by its attribute values
    (compared as text, column by column): a rule that depends on what the copies hold, never on
    their IDs or on the order of the rows.
    """
    columns = sorted(
        c
        for c in edges_gdf.columns
        if c not in _STRUCTURAL_EDGE_COLUMNS and c != edges_gdf.geometry.name
    )
    values = edges_gdf[columns].to_numpy(dtype=object) if columns else None
    ranks = {}
    for pos in positions:
        row = values[pos] if values is not None else ()
        present = sum(not _is_missing_scalar(value) for value in row)
        ranks[pos] = (-present, tuple(repr(value) for value in row))
    return ranks


def _copies_to_drop(edges_gdf, keys):
    """A boolean mask of the rows to drop so that of the rows sharing a key only the one ranked
    first by ``_content_rank`` is left."""
    keys = pd.Series(keys, index=range(len(keys)))
    repeated = keys.duplicated(keep=False).to_numpy()
    drop = np.zeros(len(keys), dtype=bool)
    if not repeated.any():
        return drop
    positions = np.flatnonzero(repeated)
    rank = _content_rank(edges_gdf, positions)
    groups: dict = defaultdict(list)
    for pos in positions:
        groups[keys.iloc[pos]].append(pos)
    for members in groups.values():
        keep = min(members, key=lambda pos: (rank[pos], pos))
        drop[[pos for pos in members if pos != keep]] = True
    return drop


def _same_streets(edges_gdf, tolerance):
    """Groups of edges that are one street mapped more than once, the edge to keep first.

    Edges are compared only within the same ``code`` (node pair); self-loops are skipped. Two
    edges match when the longer is at most 10% longer than the shorter and their Hausdorff distance
    is within ``tolerance``; a group is a connected set of matches. Only groups of two or more are
    returned, each led by its most central edge (smallest total Hausdorff distance to the others,
    then the shortest, then the first by ``_content_rank``, then by its coordinates).
    """
    candidates = edges_gdf[
        edges_gdf["code"].duplicated(keep=False) & (edges_gdf["u"] != edges_gdf["v"])
    ]
    streets = []
    for _, group in candidates.groupby("code", sort=True):
        ids = list(group.index)
        lengths = group.geometry.length.to_numpy()
        lines = list(group.geometry)
        distance = np.zeros((len(ids), len(ids)))
        matches = nx.Graph()
        matches.add_nodes_from(range(len(ids)))
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                distance[i, j] = distance[j, i] = lines[i].hausdorff_distance(lines[j])
                short, long = sorted((lengths[i], lengths[j]))
                if long <= short * 1.1 and distance[i, j] <= tolerance:
                    matches.add_edge(i, j)

        for component in nx.connected_components(matches):
            if len(component) < 2:
                continue
            group_members = sorted(component)
            rank = _content_rank(group, group_members)
            order = sorted(
                group_members,
                key=lambda i: (
                    round(distance[i, group_members].sum(), 9),
                    round(lengths[i], 9),
                    rank[i],
                    _undirected_coords(lines[i]),
                ),
            )
            streets.append([ids[i] for i in order])
    return streets


def _pair_codes(edges_gdf, preserve_direction):
    """A 'u-v' code per edge, with the lower nodeID first unless direction is preserved."""
    if preserve_direction:
        return edges_gdf["u"].astype(str) + "-" + edges_gdf["v"].astype(str)
    return np.where(
        edges_gdf["v"] >= edges_gdf["u"],
        edges_gdf["u"].astype(str) + "-" + edges_gdf["v"].astype(str),
        edges_gdf["v"].astype(str) + "-" + edges_gdf["u"].astype(str),
    )


@network_aware("network")
@_index_as_given
def clean_duplicate_edges(
    nodes_gdf,
    edges_gdf,
    preserve_direction=False,
    self_loops=False,
):
    """
    Cleans and deduplicates network edges, and removes unused nodes.


    The function performs the following:
      - Generates a unique 'code' for each edge, based on node IDs, with or without preserving direction.
      - Removes self-loop edges (edges from a node to itself), when ``self_loops`` is True.
      - Drops copies of an edge: edges along the same coordinates, in the same order or, unless
        direction is preserved, reversed. Of the copies, the one with the most attributes set is
        kept, then the first by its attribute values, whatever their IDs or order.
      - Updates the node GeoDataFrame to keep only those nodes actually used by the remaining edges.

    Parameters
    ----------
    nodes_gdf : GeoDataFrame
        GeoDataFrame containing nodes, must include a 'nodeID' column.
    edges_gdf : GeoDataFrame
        GeoDataFrame containing edges, must include 'u', 'v', and 'geometry' columns.
    preserve_direction : bool, optional
        If True, edge direction is preserved; edges (u,v) and (v,u) are considered distinct.
        If False, edges are treated as undirected and geometric duplicates (with reversed coords) are removed.
        Default is False.
    self_loops : bool, optional
        If True, removes self-loop edges. Default is False; clean_network passes its own
        ``self_loops``.

    Returns
    -------
    nodes_gdf : GeoDataFrame
        Filtered nodes GeoDataFrame, containing only nodes referenced by the cleaned edges.
    edges_gdf : GeoDataFrame
        Cleaned edges GeoDataFrame, deduplicated, and without self-loops when ``self_loops``.
    """
    edges_gdf = edges_gdf.copy()
    edges_gdf["code"] = _pair_codes(edges_gdf, preserve_direction)

    if self_loops:
        edges_gdf = edges_gdf[edges_gdf["u"] != edges_gdf["v"]]

    # Copies run along the same coordinates: in the same order, or, unless direction is
    # preserved, in either order.
    keys = []
    for line in edges_gdf.geometry:
        coords = tuple(tuple(coord) for coord in line.coords)
        keys.append(coords if preserve_direction else min(coords, coords[::-1]))
    edges_gdf = edges_gdf[~_copies_to_drop(edges_gdf, keys)]

    return _drop_unused_nodes(nodes_gdf, edges_gdf), edges_gdf


@network_aware("edges")
def correct_edge_geometries(nodes_gdf, edges_gdf):
    """
    Move each edge's first and last vertex onto its ``u`` and ``v`` nodes' points.

    Only x and y are moved: a 3D line keeps its own z at each end. Nodes are found by ``nodeID``,
    whatever the frames' index. Neither input is modified.

    Parameters
    ----------
    nodes_gdf: Point GeoDataFrame
        The nodes (junctions) GeoDataFrame.
    edges_gdf: LineString GeoDataFrame
        The street segments GeoDataFrame.

    Returns
    -------
    edges_gdf: LineString GeoDataFrame
        A copy of the street segments, with their ends on their nodes.
    """
    edges_gdf = edges_gdf.copy()
    if len(edges_gdf):
        edges_gdf["geometry"] = _ends_on_nodes(nodes_gdf, edges_gdf)
    return edges_gdf


def _clusters_within_tolerance(nodes_gdf, tolerance):
    """Cluster labels, one per node, such that all nodes sharing a label lie within `tolerance`
    of each other.

    Nodes are taken as seeds in decreasing order of how many neighbours they have within
    `tolerance` (ties broken by nodeID), so dense junction cores seed first. Each seed collects
    its unassigned neighbours, nearest first, admitting one only if it is within `tolerance` of
    every member already admitted. The result does not depend on row order.
    """
    geometries = nodes_gdf.geometry.to_numpy()
    xy = np.column_stack([nodes_gdf.geometry.x.to_numpy(), nodes_gdf.geometry.y.to_numpy()])
    node_ids = nodes_gdf["nodeID"].to_numpy()

    tree = STRtree(geometries)
    left, right = tree.query(geometries, predicate="dwithin", distance=tolerance)
    neighbours = defaultdict(list)
    for i, j in zip(left, right, strict=True):
        if i != j:
            neighbours[i].append(j)

    order = sorted(range(len(xy)), key=lambda i: (-len(neighbours[i]), node_ids[i]))
    labels = np.full(len(xy), -1, dtype=int)
    next_label = 0
    for seed in order:
        if labels[seed] >= 0:
            continue
        members = [seed]
        candidates = [j for j in neighbours[seed] if labels[j] < 0]
        candidates.sort(key=lambda j: (np.hypot(*(xy[j] - xy[seed])), node_ids[j]))
        for j in candidates:
            if np.all(np.hypot(*(xy[members] - xy[j]).T) <= tolerance):
                members.append(j)
        labels[members] = next_label
        next_label += 1
    return labels


@network_aware("network", consolidate_edges_too=True)
def consolidate_nodes(
    nodes_gdf,
    edges_gdf,
    consolidate_edges_too=False,
    tolerance=20,
):
    """
    Consolidates nodes in a spatial network that are within a given distance (tolerance), preserving topology and unclustered nodes.

    Nodes are clustered so that every pair in a cluster lies within `tolerance` of each other,
    and each cluster is represented by a single consolidated node at the mean of its members.
    For clusters containing disconnected components, each connected component is further split into its own consolidated node.
    Optionally, edges can be updated to reference the new consolidated node IDs and geometries.

    Parameters
    ----------
    nodes_gdf : GeoDataFrame
        GeoDataFrame of nodes, must include columns 'nodeID' and 'geometry'. If present, 'z' is averaged for clusters.
    edges_gdf : GeoDataFrame
        GeoDataFrame of edges for checking network connectivity.
    consolidate_edges_too : bool, optional
        If True, also returns the updated edges GeoDataFrame (default: False).
    tolerance : float, optional
        Distance threshold for clustering nodes (in CRS units): the largest distance between any
        two nodes merged into one (default: 20).

    Returns
    -------
    consolidated_nodes_gdf : GeoDataFrame
        GeoDataFrame of consolidated nodes. Columns include:
            - 'old_nodeID': list of the merged node IDs
            - 'x', 'y': centroid coordinates
            - 'z' (optional): averaged elevation for the cluster
            - 'nodeID': new node ID
            - 'geometry': consolidated node Point geometry
    consolidated_edges_gdf : GeoDataFrame (optional)
        Only returned if `consolidate_edges_too` is True.
        Edges with endpoints mapped to new consolidated node IDs and geometries, `length`
        recomputed; an edge whose two ends merged is dropped (a loop street, whose ends were
        already one node, is kept), and of edges that now run along exactly
        the same coordinates (either way) only the first is kept. A consolidated node left
        without edges this way (a component within the tolerance) is dropped from the nodes.
    """

    nodes_gdf = nodes_gdf.copy().set_index("nodeID", drop=False)
    nodes_gdf.index.name = None
    nodes_gdf = nodes_gdf.drop(columns=["x", "y"], errors="ignore")
    if nodes_gdf.empty:
        columns = {"old_nodeID": pd.Series(dtype=object), "x": [], "y": []}
        if "z" in nodes_gdf.columns:
            columns["z"] = []
        columns["nodeID"] = pd.Series(dtype="int64")
        empty = gpd.GeoDataFrame(columns, geometry=gpd.GeoSeries([], crs=nodes_gdf.crs))
        if consolidate_edges_too:
            return empty, edges_gdf.iloc[:0].copy()
        return empty
    graph = graph_from_gdf(nodes_gdf, edges_gdf)

    # Steps 1-2: Cluster nodes so that every pair in a cluster lies within tolerance
    new_column = "new_nodeID"
    labels = _clusters_within_tolerance(nodes_gdf, tolerance)
    gdf = pd.DataFrame(nodes_gdf.drop(columns="geometry"))
    gdf[new_column] = labels
    centroids = (
        pd.DataFrame(
            {"x": nodes_gdf.geometry.x.to_numpy(), "y": nodes_gdf.geometry.y.to_numpy()},
            index=nodes_gdf.index,
        )
        .groupby(labels)
        .mean()
    )
    gdf["x"] = gdf[new_column].map(centroids["x"])
    gdf["y"] = gdf[new_column].map(centroids["y"])
    new_nodeID = gdf[new_column].max() + 1

    # Step 3: Split non-connected components in clusters
    for _cluster_label, nodes_subset in gdf.groupby(new_column):
        if len(nodes_subset) > 1:  # Skip unclustered nodes
            wccs = list(nx.connected_components(graph.subgraph(nodes_subset.index)))
            if len(wccs) > 1:
                for wcc in wccs:
                    idx = list(wcc)
                    subcluster_centroid = nodes_gdf.loc[idx].geometry.union_all().centroid
                    gdf.loc[idx, ["x", "y"]] = subcluster_centroid.x, subcluster_centroid.y
                    gdf.loc[idx, new_column] = new_nodeID
                    new_nodeID += 1

    # Step 4: Consolidate nodes, but preserve unclustered ones
    consolidated_nodes = []
    has_z = "z" in nodes_gdf.columns
    oldIDs_column = "old_nodeID"

    for new_nodeID, nodes_subset in gdf.groupby(new_column):
        old_nodeIDs = nodes_subset["nodeID"].to_list()
        cluster_x, cluster_y = nodes_subset.iloc[0][["x", "y"]]

        new_node = {
            oldIDs_column: old_nodeIDs,
            "x": cluster_x,
            "y": cluster_y,
            "nodeID": new_nodeID,
        }

        if has_z:
            new_node["z"] = (
                nodes_gdf.loc[old_nodeIDs, "z"].mean()
                if len(old_nodeIDs) > 1
                else nodes_gdf.loc[old_nodeIDs[0], "z"]
            )

        consolidated_nodes.append(new_node)

    # Convert list of dicts to DataFrame
    consolidated_nodes_df = pd.DataFrame(consolidated_nodes)

    # Create final GeoDataFrame
    consolidated_nodes_gdf = gpd.GeoDataFrame(
        consolidated_nodes_df,
        geometry=gpd.points_from_xy(
            consolidated_nodes_df["x"],
            consolidated_nodes_df["y"],
            consolidated_nodes_df["z"] if "z" in consolidated_nodes_df.columns else None,
        ),
        crs=nodes_gdf.crs,
    )

    if consolidate_edges_too:
        consolidated_edges_gdf = consolidate_edges(edges_gdf, consolidated_nodes_gdf)
        # A node whose every edge merged away (a component smaller than the tolerance) is
        # dropped with them; a node that had no edge in the input stays as it was.
        used = set(consolidated_edges_gdf["u"]) | set(consolidated_edges_gdf["v"])
        had_edges = set(edges_gdf["u"]) | set(edges_gdf["v"])
        emptied = [
            node_id not in used and any(old in had_edges for old in old_ids)
            for node_id, old_ids in zip(
                consolidated_nodes_gdf["nodeID"], consolidated_nodes_gdf[oldIDs_column], strict=True
            )
        ]
        consolidated_nodes_gdf = consolidated_nodes_gdf[~np.array(emptied, dtype=bool)]
        return consolidated_nodes_gdf.reset_index(drop=True), consolidated_edges_gdf

    return consolidated_nodes_gdf


def consolidate_edges(edges_gdf, consolidated_nodes_gdf):
    """Consolidate edge geometries after node consolidation.

    Parameters
    ----------
    edges_gdf : geopandas.GeoDataFrame
        cityImage edge table, whose ``u`` and ``v`` are the original node IDs.
    consolidated_nodes_gdf : geopandas.GeoDataFrame
        The consolidated nodes, as ``consolidate_nodes`` returns them: each with its new
        ``nodeID``, its ``geometry`` and, in ``old_nodeID``, the list of the original node IDs
        it replaces.

    Returns
    -------
    geopandas.GeoDataFrame
        Edge table with updated endpoints and geometries.

    Notes
    -----
    This helper preserves cityImage endpoint and identifier semantics while applying
    geometry consolidation. It is not a generic line-merge wrapper.
    """

    oldIDs_column = "old_nodeID"
    # Create a mapping from the original node IDs to their new nodeID and geometry
    nodes_mapping = consolidated_nodes_gdf.explode(oldIDs_column)[
        [oldIDs_column, "geometry", "nodeID"]
    ].set_index(oldIDs_column)

    def _update_edge(row):

        old_u, old_v, geom = row["u"], row["v"], row["geometry"]

        # Map old_u and old_v to their corresponding new nodeIDs
        new_u_id = nodes_mapping.loc[old_u, "nodeID"]
        new_v_id = nodes_mapping.loc[old_v, "nodeID"]

        # Get the new geometries for u and v
        new_u_geom = nodes_mapping.loc[old_u, "geometry"]
        new_v_geom = nodes_mapping.loc[old_v, "geometry"]

        # Update the geometry (replace first and last coordinates), keeping the edge's own
        # dimensionality: consolidated nodes carry z when the input nodes had a 'z' column.
        if isinstance(geom, LineString):
            dims = 3 if geom.has_z else 2
            new_coords = (
                [new_u_geom.coords[0][:dims]]
                + list(geom.coords[1:-1])
                + [new_v_geom.coords[0][:dims]]
            )
            geom = LineString(new_coords)

        return pd.Series({"u": new_u_id, "v": new_v_id, "geometry": geom})

    # Apply updates to the edges
    consolidated_edges = edges_gdf.copy()
    if consolidated_edges.empty:
        return consolidated_edges
    was_loop = (consolidated_edges["u"] == consolidated_edges["v"]).to_numpy()
    consolidated_edges[["u", "v", "geometry"]] = consolidated_edges.apply(_update_edge, axis=1)
    # A street whose two ends merged is gone; a loop street, whose ends were one node, stays.
    consolidated_edges = consolidated_edges[
        (consolidated_edges.u != consolidated_edges.v).to_numpy() | was_loop
    ]
    if "length" in consolidated_edges.columns:
        consolidated_edges["length"] = consolidated_edges.geometry.length

    # Two edges whose ends merged into the same nodes become one line when neither has an inner
    # vertex (a street and the sidewalk beside it): the same street twice, so the first is kept,
    # as clean_duplicate_edges does. Left in, they would also share a dual-node point, which
    # GeoMason, keying nodes by coordinate, merges into one node.
    consolidated_edges = consolidated_edges[~_same_line_twice(consolidated_edges)]
    consolidated_edges.index = consolidated_edges["edgeID"]
    consolidated_edges.index.name = None

    return consolidated_edges


def _undirected_coords(line):
    """A line's coordinates, in whichever of its two directions sorts first."""
    coords = tuple(tuple(coord) for coord in line.coords)
    return min(coords, coords[::-1])


def _same_line_twice(edges_gdf):
    """Mark every edge but one of those that run along exactly the same coordinates, either way:
    the one ranked first by ``_content_rank`` is left."""
    keys = []
    for line in edges_gdf.geometry:
        coords = tuple(tuple(coord) for coord in line.coords)
        keys.append(min(coords, coords[::-1]))
    return pd.Series(_copies_to_drop(edges_gdf, keys), index=edges_gdf.index)


__getattr__ = module_getattr(__name__)
