"""Network centrality helpers used by cityImage.

This module replaces the old ``graph_centrality.py`` module.

Design decision
---------------
cityImage no longer owns generic network centrality algorithms. Standard
centralities are delegated to NetworkX or igraph. cityImage keeps only the thin
API glue and the two project-specific metrics that were already part of the
library behaviour:

* reach centrality based on reachable node attributes within a network radius;
* straightness centrality using Euclidean/network-distance ratios.

``igraph`` is a core dependency but is still imported lazily (only when a centrality
operation runs), so ``import cityImage`` stays light.
"""

from __future__ import annotations

import math
from math import sqrt
from typing import Any

import pandas as pd

from ._deprecation import module_getattr


def _import_igraph():
    """Import igraph lazily, keeping it out of module import so ``import cityImage`` stays light."""
    import igraph as ig

    return ig


def _nodes_dict(ig_graph: Any) -> dict[int, tuple[float, float]]:
    """Create a dictionary of igraph node indices and their x/y coordinates."""
    return {v.index: (v["x"], v["y"]) for v in ig_graph.vs}


def _assign_attributes_from_nx_to_igraph(nx_graph: Any, ig_graph: Any) -> None:
    """Transfer NetworkX node attributes to matching igraph vertices."""
    original_ids = list(nx_graph.nodes)
    for idx, node in enumerate(ig_graph.vs):
        nx_node_attrs = nx_graph.nodes[original_ids[idx]]
        for attr, value in nx_node_attrs.items():
            node[attr] = value


def _euclidean_distance(xs: float, ys: float, xt: float, yt: float) -> float:
    """Return Euclidean distance between source and target coordinates."""
    return sqrt((xs - xt) ** 2 + (ys - yt) ** 2)


def _nx_to_igraph(
    nx_graph: Any, weight: str | None, zero_as: float | None = None
) -> tuple[Any, list[Any]]:
    """Convert a NetworkX graph to igraph and preserve node attributes.

    The edges carry ``weight`` as igraph's ``"weight"``; with ``weight=None`` they carry none.
    With ``zero_as``, a weight of 0 is carried as that value (see ``_zero_weight_value``).
    Parallel edges of a ``MultiGraph`` become one edge, the lightest, as NetworkX counts paths:
    two parallel edges are one way between their nodes, not two.
    """
    ig = _import_igraph()

    original_ids = list(nx_graph.nodes)
    id_to_index = {original_id: index for index, original_id in enumerate(original_ids)}

    edges = []
    weights = []
    if nx_graph.is_multigraph():
        lightest: dict[tuple[int, int], Any] = {}
        for u, v, value in nx_graph.edges(data=weight, default=1.0):
            pair = (id_to_index[u], id_to_index[v])
            if not nx_graph.is_directed():
                pair = (min(pair), max(pair))
            value = 1.0 if weight is None else value
            if pair not in lightest or value < lightest[pair]:
                lightest[pair] = value
        edges, weights = list(lightest), list(lightest.values())
    else:
        for u, v, value in nx_graph.edges(data=weight):
            edges.append((id_to_index[u], id_to_index[v]))
            weights.append(value)

    # n: every node, those without an edge included (from edges alone igraph makes only as
    # many vertices as the highest index an edge names).
    ig_graph = ig.Graph(n=len(original_ids), edges=edges, directed=nx_graph.is_directed())
    if weight is not None:
        if zero_as is not None:
            weights = [zero_as if value == 0 else value for value in weights]
        ig_graph.es["weight"] = weights
    _assign_attributes_from_nx_to_igraph(nx_graph, ig_graph)

    return ig_graph, original_ids


def _networkx_centrality(
    nx_graph: Any,
    *,
    measure: str,
    weight: str | None,
    normalized: bool,
) -> dict[Any, float]:
    """Delegate standard centralities to NetworkX."""
    import networkx as nx

    if measure == "betweenness":
        return nx.betweenness_centrality(nx_graph, weight=weight, normalized=normalized)

    if measure == "closeness":
        # NetworkX's closeness centrality uses the ``distance`` keyword for edge
        # distances. The function is normalised according to NetworkX semantics.
        return nx.closeness_centrality(nx_graph, distance=weight)

    raise ValueError(f"NetworkX backend does not support measure: {measure}")


def calculate_centrality(
    nx_graph: Any,
    measure: str = "betweenness",
    weight: str | None = "weight",
    radius: float | None = None,
    attribute: str | None = None,
    normalized: bool = False,
    backend: str = "igraph",
) -> dict[Any, float]:
    """Calculate centrality values for a NetworkX graph.

    Parameters
    ----------
    nx_graph
        Input NetworkX graph: a ``Graph``, ``DiGraph`` or ``MultiGraph``. A directed graph gives
        directed measures; parallel edges of a ``MultiGraph`` are all kept.
    measure
        One of ``"betweenness"``, ``"closeness"``, ``"straightness"``, or
        ``"reach"``.
    weight
        Edge attribute used as distance/weight; ``None`` counts every edge as 1. For
        betweenness with igraph, a weight of 0 (two collinear segments of the dual graph) counts
        as a negligible one, 1e-8 of the total weight: of two routes of the same total, the
        shortest paths are those with fewer edges of weight 0.
    radius
        Required for ``measure="reach"``.
    attribute
        Required for ``measure="reach"``; node attribute to sum over reachable
        nodes.
    measure
        Closeness is computed over the nodes each node reaches, and is 0 for a node that
        reaches none, with either backend.
    normalized
        For betweenness, divide as NetworkX does, whichever the backend: by ``(n-1)(n-2)``
        for a directed graph and by ``(n-1)(n-2)/2`` for an undirected one, ``n`` being the
        number of nodes. For straightness, average over the reachable nodes only.
    backend
        ``"igraph"`` preserves historical cityImage behaviour. ``"networkx"``
        delegates standard betweenness/closeness directly to NetworkX. Reach and
        straightness always use the igraph-distance implementation because they
        are cityImage-specific helpers. The two backends give the same betweenness
        except where shortest paths tie: igraph counts as equal two path lengths that
        differ only by rounding (two routes with the same angles summed in another
        order), NetworkX does not and keeps one of them. With float weights such as
        the dual graph's angles, igraph is the closer to exact arithmetic. NetworkX
        takes weights of 0 as they are, and then counts some shortest paths more than
        once.

    Returns
    -------
    dict
        Mapping from original NetworkX node IDs to centrality values.
    """
    if measure in {"betweenness", "closeness"} and backend == "networkx":
        return _networkx_centrality(
            nx_graph,
            measure=measure,
            weight=weight,
            normalized=normalized,
        )

    if backend != "igraph":
        raise ValueError("backend must be either 'igraph' or 'networkx'")

    # igraph's betweenness refuses weights of 0 (two collinear segments of the dual graph).
    zero_as = _zero_weight_value(nx_graph, weight) if measure == "betweenness" else None
    ig_graph, original_ids = _nx_to_igraph(nx_graph, weight=weight, zero_as=zero_as)
    ig_weight = "weight" if weight is not None else None

    if measure == "betweenness":
        centrality_values = ig_graph.betweenness(weights=ig_weight)
        if normalized:
            scale = _betweenness_scale(ig_graph.vcount(), nx_graph.is_directed())
            centrality_values = [value * scale for value in centrality_values]
    elif measure == "closeness":
        # A node that reaches no other has closeness 0, as in NetworkX (igraph gives NaN).
        centrality_values = [
            0.0 if math.isnan(value) else value for value in ig_graph.closeness(weights=ig_weight)
        ]
    elif measure == "straightness":
        centrality_values = straightness_centrality(
            ig_graph,
            weight=ig_weight,
            normalized=normalized,
        )
    elif measure == "reach":
        if radius is None or attribute is None:
            raise ValueError(
                "For reach centrality, both radius and attribute parameters must be provided"
            )
        centrality_values = reach_centrality(
            ig_graph,
            weight=ig_weight,
            radius=radius,
            attribute=attribute,
        )
    else:
        raise ValueError(f"Unsupported centrality type: {measure}")

    return {original_ids[i]: centrality_values[i] for i in range(len(original_ids))}


def _betweenness_scale(n_nodes: int, directed: bool) -> float:
    """The factor turning igraph's betweenness into NetworkX's normalised one: 1 / ((n-1)(n-2))
    of the ordered pairs, which igraph counts once per unordered pair when undirected."""
    if n_nodes <= 2:
        return 1.0
    scale = 1.0 / ((n_nodes - 1) * (n_nodes - 2))
    return scale if directed else 2.0 * scale


def _zero_weight_value(nx_graph: Any, weight: str | None) -> float | None:
    """The weight that stands for 0 in igraph's betweenness, or ``None`` when no edge weighs 0.

    igraph refuses weights of 0, and NetworkX, which takes them, counts some shortest paths more
    than once through them. A 0 counts as 1e-8 of the total weight: negligible against the other
    weights, but above igraph's tolerance on path lengths (a relative 1e-10), so that of two
    routes of the same total the one with fewer edges of weight 0 is the shortest. Without any
    positive weight every edge counts the same.
    """
    if weight is None:
        return None
    values = [value for _, _, value in nx_graph.edges(data=weight)]
    if not any(value == 0 for value in values):
        return None
    total = sum(value for value in values if value is not None and value > 0)
    return 1e-8 * total if total > 0 else 1.0


def edge_betweenness_centrality(
    nx_graph: Any,
    weight: str | None = "weight",
    normalized: bool = False,
) -> dict[tuple[Any, ...], float]:
    """Edge betweenness of a NetworkX graph, computed with igraph.

    The keys are those of ``networkx.edge_betweenness_centrality``: ``(u, v)`` for a ``Graph``
    or ``DiGraph``, ``(u, v, key)`` for a ``MultiGraph``, so the result goes straight to
    :func:`append_edges_metrics`. So are the values, except where shortest paths tie: igraph
    counts as equal two path lengths that differ only by rounding, NetworkX keeps one of the
    paths (see :func:`calculate_centrality`). igraph's shortest paths run in C, many times faster
    than NetworkX's on a city network. A ``weight`` of 0, which igraph's betweenness refuses,
    counts as a negligible one, as in :func:`calculate_centrality`.

    Parameters
    ----------
    nx_graph
        Input NetworkX graph: a ``Graph``, ``DiGraph`` or ``MultiGraph``. A directed graph gives
        directed betweenness. In a ``MultiGraph``, as in NetworkX, parallel edges are one step
        between their two nodes, as long as the shortest of them; its value is split evenly
        among the parallel edges of that length, and the longer ones get 0.
    weight
        Edge attribute used as distance; ``None`` counts every edge as 1.
    normalized
        As in NetworkX: divide by ``n(n-1)`` for a directed graph and by ``n(n-1)/2`` for an
        undirected one, ``n`` being the number of nodes.

    Returns
    -------
    dict
        Mapping from the graph's edges to their betweenness.
    """
    zero_as = _zero_weight_value(nx_graph, weight)
    scale = 1.0
    n_nodes = nx_graph.number_of_nodes()
    if normalized and n_nodes > 1:
        scale = 1.0 / (n_nodes * (n_nodes - 1))
        if not nx_graph.is_directed():
            scale *= 2.0

    if not nx_graph.is_multigraph():
        values = _igraph_edge_betweenness(nx_graph, weight, zero_as)
        return {edge: value * scale for edge, value in zip(nx_graph.edges(), values, strict=True)}

    # One edge per pair of nodes, as long as the shortest parallel edge, as NetworkX counts paths.
    import networkx as nx

    simple = nx.DiGraph() if nx_graph.is_directed() else nx.Graph()
    simple.add_nodes_from(nx_graph.nodes)
    for u, v, value in nx_graph.edges(data=weight, default=1.0):
        value = 1.0 if weight is None else value
        if not simple.has_edge(u, v) or value < simple[u][v]["w"]:
            simple.add_edge(u, v, w=value)
    pair_values = _igraph_edge_betweenness(simple, "w", zero_as)
    for (u, v), value in zip(simple.edges(), pair_values, strict=True):
        simple[u][v]["bc"] = value

    result = {}
    for u, v, key, value in nx_graph.edges(keys=True, data=weight, default=1.0):
        value = 1.0 if weight is None else value
        pair = simple[u][v]
        if value == pair["w"]:
            shortest = sum(
                1
                for data in nx_graph[u][v].values()
                if (1.0 if weight is None else data.get(weight, 1.0)) == pair["w"]
            )
            result[(u, v, key)] = pair["bc"] / shortest * scale
        else:
            result[(u, v, key)] = 0.0
    return result


def _igraph_edge_betweenness(
    nx_graph: Any, weight: str | None, zero_as: float | None = None
) -> list[float]:
    """igraph's edge betweenness of a graph without parallel edges, in its edge order."""
    ig_graph, _ = _nx_to_igraph(nx_graph, weight=weight, zero_as=zero_as)
    return ig_graph.edge_betweenness(weights="weight" if weight is not None else None)


def reach_centrality(
    ig_graph: Any,
    weight: str | None,
    radius: float,
    attribute: str,
) -> dict[int, float]:
    """Calculate reach centrality from an igraph graph.

    Reach centrality is the sum of a node attribute over all other nodes
    reachable within a network-distance radius.
    """
    n_nodes = ig_graph.vcount()
    reach: dict[int, float] = {}

    shortest_paths = ig_graph.distances(weights=weight)

    for node in range(n_nodes):
        sp = shortest_paths[node]
        reach[node] = sum(
            ig_graph.vs[target][attribute]
            for target, dist in enumerate(sp)
            if dist != float("inf") and dist <= radius and target != node
        )

    return reach


def straightness_centrality(
    ig_graph: Any,
    weight: str | None,
    normalized: bool = True,
) -> dict[int, float]:
    """Calculate straightness centrality from an igraph graph.

    Straightness is the mean ratio between Euclidean distance and weighted
    network distance to all reachable targets.
    """
    n_nodes = ig_graph.vcount()
    coord_nodes = _nodes_dict(ig_graph)
    values: dict[int, float] = {}

    shortest_paths = ig_graph.distances(weights=weight)

    for node in range(n_nodes):
        sp = shortest_paths[node]

        if len(sp) > 0 and n_nodes > 1:
            straightness = 0.0

            for target, network_dist in enumerate(sp):
                if node != target and network_dist < float("inf"):
                    euclidean_dist = _euclidean_distance(*coord_nodes[node], *coord_nodes[target])
                    straightness += euclidean_dist / network_dist

            values[node] = straightness / (n_nodes - 1.0)

            if normalized:
                reachable_nodes = sum(1 for dist in sp if dist < float("inf")) - 1
                if reachable_nodes > 0:
                    values[node] *= (n_nodes - 1.0) / reachable_nodes
                else:
                    values[node] = 0.0
        else:
            values[node] = 0.0

    return values


def weight_nodes(
    nodes_gdf: Any,
    services_gdf: Any,
    nx_graph: Any,
    field_name: str,
    radius: float = 400,
) -> Any:
    """Assign local opportunity counts to nodes and to the NetworkX graph.

    Graph nodes are matched by ``nodeID`` (as ``graph_from_gdf`` keys them), whatever the index of
    ``nodes_gdf``; the counts are also written to ``nodes_gdf[field_name]``.
    """
    import numpy as np

    # Every node's buffer against the services at once, through the spatial index.
    buffers = nodes_gdf.geometry.buffer(radius).to_numpy()
    node_pos, _ = services_gdf.sindex.query(buffers, predicate="intersects")
    counts = np.bincount(node_pos, minlength=len(nodes_gdf))

    # By nodeID: the index label is another node's, or none, unless the frame is indexed by it.
    graph_nodes = nodes_gdf["nodeID"] if "nodeID" in nodes_gdf.columns else nodes_gdf.index
    for graph_node, count in zip(graph_nodes, counts, strict=True):
        nx_graph.nodes[graph_node][field_name] = int(count)

    nodes_gdf[field_name] = counts
    return nx_graph


def _dict_to_df(list_dict: list[dict[Any, Any]], list_col: list[str]) -> pd.DataFrame:
    """Build a DataFrame from aligned dictionaries without depending on utilities.py."""
    df = pd.DataFrame(list_dict).T
    df.columns = [f"d{i}" for i, _ in enumerate(df, 1)]
    df.columns = list_col
    return df


def append_edges_metrics(
    edges_gdf: pd.DataFrame,
    graph: Any,
    dicts: list[dict[Any, Any]],
    column_names: list[str],
) -> pd.DataFrame:
    """Attach edge-level centrality values to an edges GeoDataFrame.

    ``dicts`` map the graph's edges to values, keyed as the graph yields them: ``(u, v)`` for a
    ``Graph``, ``(u, v, key)`` for a ``MultiGraph`` - the keys
    ``networkx.edge_betweenness_centrality`` returns for each.

    A ``Graph`` (``graph_from_gdf``) holds one edge per pair of nodes, the shortest, so the other
    parallel streets in ``edges_gdf`` are missing from it: they get 0, the exact value for
    shortest-path measures such as betweenness, which no shortest path takes them into. A
    ``MultiGraph`` (``graph_from_gdf(..., multi=True)``) holds every street; weighted by length, networkx gives
    the longer parallel streets 0 there too, and unweighted it splits a value evenly between
    them.
    """
    edge_ids: dict[tuple[Any, ...], Any]
    if graph.is_multigraph():
        edge_ids = {
            (u, v, key): data["edgeID"] for u, v, key, data in graph.edges(keys=True, data=True)
        }
    else:
        edge_ids = {(u, v): data["edgeID"] for u, v, data in graph.edges(data=True)}
    metrics = list(column_names)

    dicts = [*dicts, edge_ids]
    column_names = [*column_names, "edgeID"]

    tmp = _dict_to_df(dicts, column_names)
    tmp.edgeID = tmp.edgeID.astype(int)
    edges_gdf = pd.merge(edges_gdf, tmp, on="edgeID", how="left")
    edges_gdf.index = edges_gdf.edgeID
    edges_gdf.index.name = None
    if not graph.is_multigraph():
        missing = ~edges_gdf["edgeID"].isin(set(edge_ids.values()))
        edges_gdf.loc[missing, metrics] = 0.0
    return edges_gdf


class Error(Exception):
    """Base class for centrality exceptions."""


class _ColumnError(Error):
    """Raised when a column name is not provided."""


class _NameError(Error):
    """Raised when an unsupported or missing centrality name is requested."""


__getattr__ = module_getattr(__name__)
