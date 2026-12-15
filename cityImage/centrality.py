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

from math import sqrt
from typing import Any

import pandas as pd

pd.set_option("display.precision", 3)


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


def _nx_to_igraph(nx_graph: Any, weight: str | None) -> tuple[Any, list[Any]]:
    """Convert a NetworkX graph to igraph and preserve node attributes.

    The edges carry ``weight`` as igraph's ``"weight"``; with ``weight=None`` they carry none.
    """
    ig = _import_igraph()

    original_ids = list(nx_graph.nodes)
    id_to_index = {original_id: index for index, original_id in enumerate(original_ids)}

    # One igraph edge per NetworkX edge, parallel edges of a MultiGraph included; shortest paths
    # then take the lightest of them.
    edges = []
    weights = []
    for u, v, value in nx_graph.edges(data=weight):
        edges.append((id_to_index[u], id_to_index[v]))
        weights.append(value)

    ig_graph = ig.Graph(edges=edges, directed=nx_graph.is_directed())
    if weight is not None:
        ig_graph.es["weight"] = weights
    _assign_attributes_from_nx_to_igraph(nx_graph, ig_graph)

    return ig_graph, original_ids


def _networkx_centrality(
    nx_graph: Any,
    *,
    measure: str,
    weight: str,
    normalized: bool,
) -> dict[Any, float]:
    """Delegate standard centralities to NetworkX."""
    if measure == "betweenness":
        return nx_graph.__class__.__module__ and __import__("networkx").betweenness_centrality(
            nx_graph,
            weight=weight,
            normalized=normalized,
        )

    if measure == "closeness":
        # NetworkX's closeness centrality uses the ``distance`` keyword for edge
        # distances. The function is normalised according to NetworkX semantics.
        return __import__("networkx").closeness_centrality(nx_graph, distance=weight)

    raise ValueError(f"NetworkX backend does not support measure: {measure}")


def calculate_centrality(
    nx_graph: Any,
    measure: str = "betweenness",
    weight: str = "weight",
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
        Edge attribute used as distance/weight.
    radius
        Required for ``measure="reach"``.
    attribute
        Required for ``measure="reach"``; node attribute to sum over reachable
        nodes.
    normalized
        Normalisation flag. Preserves the existing straightness semantics and is
        also passed through to NetworkX betweenness when ``backend="networkx"``.
    backend
        ``"igraph"`` preserves historical cityImage behaviour. ``"networkx"``
        delegates standard betweenness/closeness directly to NetworkX. Reach and
        straightness always use the igraph-distance implementation because they
        are cityImage-specific helpers. The two backends give the same betweenness
        except where shortest paths tie: igraph counts as equal two path lengths that
        differ only by rounding (two routes with the same angles summed in another
        order), NetworkX does not and keeps one of them. With float weights such as
        the dual graph's angles, igraph is the closer to exact arithmetic.

    Returns
    -------
    dict
        Mapping from original NetworkX node IDs to centrality values.
    """
    # igraph refuses edge weights of 0 in betweenness; NetworkX, which gives the same values but
    # for ties under rounding, takes them (two collinear segments of the dual graph have an
    # angle of 0).
    if measure == "betweenness" and _has_zero_weight(nx_graph, weight):
        backend = "networkx"

    if measure in {"betweenness", "closeness"} and backend == "networkx":
        return _networkx_centrality(
            nx_graph,
            measure=measure,
            weight=weight,
            normalized=normalized,
        )

    if backend != "igraph":
        raise ValueError("backend must be either 'igraph' or 'networkx'")

    ig_graph, original_ids = _nx_to_igraph(nx_graph, weight=weight)

    if measure == "betweenness":
        centrality_values = ig_graph.betweenness(weights="weight")
    elif measure == "closeness":
        centrality_values = ig_graph.closeness(weights="weight")
    elif measure == "straightness":
        centrality_values = straightness_centrality(
            ig_graph,
            weight="weight",
            normalized=normalized,
        )
    elif measure == "reach":
        if radius is None or attribute is None:
            raise ValueError(
                "For reach centrality, both radius and attribute parameters must be provided"
            )
        centrality_values = reach_centrality(
            ig_graph,
            weight="weight",
            radius=radius,
            attribute=attribute,
        )
    else:
        raise ValueError(f"Unsupported centrality type: {measure}")

    return {original_ids[i]: centrality_values[i] for i in range(len(original_ids))}


def _has_zero_weight(nx_graph: Any, weight: str | None) -> bool:
    """Whether any edge of ``nx_graph`` has a ``weight`` of 0."""
    if weight is None:
        return False
    return any(value == 0 for _, _, value in nx_graph.edges(data=weight))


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
    than NetworkX's on a city network. A graph with an edge ``weight`` of 0, which igraph's
    betweenness refuses, is computed with NetworkX.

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
    if _has_zero_weight(nx_graph, weight):
        import networkx as nx

        return nx.edge_betweenness_centrality(nx_graph, weight=weight, normalized=normalized)

    scale = 1.0
    n_nodes = nx_graph.number_of_nodes()
    if normalized and n_nodes > 1:
        scale = 1.0 / (n_nodes * (n_nodes - 1))
        if not nx_graph.is_directed():
            scale *= 2.0

    if not nx_graph.is_multigraph():
        values = _igraph_edge_betweenness(nx_graph, weight)
        return {edge: value * scale for edge, value in zip(nx_graph.edges(), values, strict=True)}

    # One edge per pair of nodes, as long as the shortest parallel edge, as NetworkX counts paths.
    import networkx as nx

    simple = nx.DiGraph() if nx_graph.is_directed() else nx.Graph()
    simple.add_nodes_from(nx_graph.nodes)
    for u, v, value in nx_graph.edges(data=weight, default=1.0):
        value = 1.0 if weight is None else value
        if not simple.has_edge(u, v) or value < simple[u][v]["w"]:
            simple.add_edge(u, v, w=value)
    pair_values = _igraph_edge_betweenness(simple, "w")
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
                if (1.0 if weight is None else data.get(weight)) == pair["w"]
            )
            result[(u, v, key)] = pair["bc"] / shortest * scale
        else:
            result[(u, v, key)] = 0.0
    return result


def _igraph_edge_betweenness(nx_graph: Any, weight: str | None) -> list[float]:
    """igraph's edge betweenness of a graph without parallel edges, in its edge order."""
    ig_graph, _ = _nx_to_igraph(nx_graph, weight=weight)
    return ig_graph.edge_betweenness(weights="weight" if weight is not None else None)


def reach_centrality(
    ig_graph: Any,
    weight: str,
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
    weight: str,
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

    Graph nodes are matched by ``nodeID`` (as ``graph_fromGDF`` keys them), whatever the index of
    ``nodes_gdf``; the counts are also written to ``nodes_gdf[field_name]``.
    """
    sindex = services_gdf.sindex

    for node_id, node in nodes_gdf.iterrows():
        buffer = node["geometry"].buffer(radius)
        possible_matches_index = list(sindex.intersection(buffer.bounds))
        possible_matches = services_gdf.iloc[possible_matches_index]
        precise_matches = possible_matches[possible_matches.intersects(buffer)]
        weight_value = len(precise_matches)

        nodes_gdf.at[node_id, field_name] = weight_value
        # By nodeID: the index label is another node's, or none, unless the frame is indexed by it.
        graph_node = node["nodeID"] if "nodeID" in nodes_gdf.columns else node_id
        nx_graph.nodes[graph_node][field_name] = weight_value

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

    A ``Graph`` (``graph_fromGDF``) holds one edge per pair of nodes, the shortest, so the other
    parallel streets in ``edges_gdf`` are missing from it: they get 0, the exact value for
    shortest-path measures such as betweenness, which no shortest path takes them into. A
    ``MultiGraph`` (``multiGraph_fromGDF``) holds every street; weighted by length, networkx gives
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


class columnError(Error):
    """Raised when a column name is not provided."""


class nameError(Error):
    """Raised when an unsupported or missing centrality name is requested."""
