"""Contracts of the centrality measures, with NetworkX and plain shortest paths as oracles.

On every network of the catalogue, as a ``Graph`` and as a ``MultiGraph``, weighted by length or
not:

- betweenness (raw and normalised), closeness and edge betweenness agree with NetworkX (the
  catalogue's lengths do not tie by rounding, where the two may differ by design);
- straightness and reach agree with a direct computation from NetworkX's shortest paths;
- every node gets a value, and renaming the nodes renames the values and changes nothing else;
- the graph is left as it was; an empty graph gives an empty result.
"""

from __future__ import annotations

import math
from fractions import Fraction

import networkx as nx
import numpy as np
import pytest

import cityImage as ci
from tests.contracts import catalogue as cat

pytest.importorskip("igraph")

SHAPES = list(cat.SHAPES)
pytestmark = pytest.mark.timeout(120)


def _graphs(shape):
    nodes, edges = cat.network_in(shape, "sparse_ids")
    return {
        "graph": ci.graph_from_gdf(nodes, edges),
        "multigraph": ci.graph_from_gdf(nodes, edges, multi=True),
    }


def _exact(graph, weight):
    """The graph with its weights as exact fractions, so that NetworkX finds exactly the ties of
    real arithmetic (three thirds of a street are as long as the street), as igraph, comparing
    lengths with a tolerance, does."""
    if weight is None:
        return graph
    exact = graph.copy()
    for *_, data in exact.edges(data=True):
        data[weight] = Fraction(data[weight]).limit_denominator(10**6)
    return exact


def _close(a: dict, b: dict):
    assert a.keys() == b.keys()
    for key in a:
        assert math.isclose(a[key], b[key], rel_tol=1e-7, abs_tol=1e-9), (key, a[key], b[key])


def _edges_snapshot(graph):
    return sorted(
        (str(u), str(v), sorted(d.items(), key=str).__repr__())
        for u, v, d in graph.edges(data=True)
    )


@pytest.mark.parametrize("kind", ["graph", "multigraph"])
@pytest.mark.parametrize("weight", ["length", None])
@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("shape", SHAPES)
def test_betweenness_agrees_with_networkx(shape, normalized, weight, kind):
    graph = _graphs(shape)[kind]
    before = _edges_snapshot(graph)
    ours = ci.calculate_centrality(graph, "betweenness", weight=weight, normalized=normalized)
    assert _edges_snapshot(graph) == before, "the graph was modified"
    theirs = nx.betweenness_centrality(_exact(graph, weight), weight=weight, normalized=normalized)
    _close(ours, {k: float(v) for k, v in theirs.items()})
    if normalized:
        assert all(0 <= value <= 1 + 1e-12 for value in ours.values())


@pytest.mark.parametrize("kind", ["graph", "multigraph"])
@pytest.mark.parametrize("weight", ["length", None])
@pytest.mark.parametrize("shape", SHAPES)
def test_closeness_agrees_with_networkx_on_connected_networks(shape, weight, kind):
    graph = _graphs(shape)[kind]
    if not nx.is_connected(graph):
        pytest.skip("closeness is defined differently on disconnected graphs")
    ours = ci.calculate_centrality(graph, "closeness", weight=weight)
    _close(ours, nx.closeness_centrality(graph, distance=weight))


@pytest.mark.parametrize("kind", ["graph", "multigraph"])
@pytest.mark.parametrize("weight", ["length", None])
@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("shape", SHAPES)
def test_edge_betweenness_agrees_with_networkx(shape, normalized, weight, kind):
    graph = _graphs(shape)[kind]
    ours = ci.edge_betweenness_centrality(graph, weight=weight, normalized=normalized)
    theirs = nx.edge_betweenness_centrality(
        _exact(graph, weight), weight=weight, normalized=normalized
    )
    _close(ours, {k: float(v) for k, v in theirs.items()})


def _shortest(graph, weight):
    return dict(nx.all_pairs_dijkstra_path_length(graph, weight=weight or (lambda *_: 1)))


@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("shape", SHAPES)
def test_straightness_is_the_mean_ratio_of_crow_flight_to_network_distance(shape, normalized):
    graph = _graphs(shape)["graph"]
    ours = ci.calculate_centrality(graph, "straightness", weight="length", normalized=normalized)
    distances = _shortest(graph, "length")
    n = graph.number_of_nodes()
    for node in graph.nodes:
        x, y = graph.nodes[node]["x"], graph.nodes[node]["y"]
        ratios = [
            math.hypot(graph.nodes[t]["x"] - x, graph.nodes[t]["y"] - y) / d
            for t, d in distances[node].items()
            if t != node
        ]
        expected = sum(ratios) / (len(ratios) if normalized else n - 1) if ratios else 0.0
        assert math.isclose(ours[node], expected, rel_tol=1e-9, abs_tol=1e-12), node
        assert 0 <= ours[node] <= 1 + 1e-9


@pytest.mark.parametrize("radius", [0.0, 150.0, 1e9])
@pytest.mark.parametrize("shape", SHAPES)
def test_reach_sums_the_attribute_of_the_other_nodes_within_the_radius(shape, radius):
    graph = _graphs(shape)["graph"]
    for k, node in enumerate(graph.nodes):
        graph.nodes[node]["jobs"] = float(k % 5)
    ours = ci.calculate_centrality(graph, "reach", weight="length", radius=radius, attribute="jobs")
    distances = _shortest(graph, "length")
    for node in graph.nodes:
        expected = sum(
            graph.nodes[t]["jobs"] for t, d in distances[node].items() if t != node and d <= radius
        )
        assert math.isclose(ours[node], expected), node


@pytest.mark.parametrize("measure", ["betweenness", "closeness", "straightness"])
@pytest.mark.parametrize("shape", SHAPES)
def test_centrality_follows_the_nodes_when_they_are_renamed(shape, measure):
    graph = _graphs(shape)["graph"]
    mapping = {node: f"n{node}" for node in graph.nodes}
    renamed = nx.relabel_nodes(graph, mapping)
    ours = ci.calculate_centrality(graph, measure, weight="length")
    theirs = ci.calculate_centrality(renamed, measure, weight="length")
    _close({mapping[k]: v for k, v in ours.items()}, theirs)


@pytest.mark.parametrize("measure", ["betweenness", "closeness", "straightness"])
def test_centrality_of_an_empty_graph(measure):
    assert ci.calculate_centrality(nx.Graph(), measure, weight="length") == {}


@pytest.mark.parametrize("measure", ["betweenness", "closeness", "straightness"])
def test_centrality_of_a_single_node(measure):
    graph = nx.Graph()
    graph.add_node(7, x=0.0, y=0.0)
    value = ci.calculate_centrality(graph, measure, weight="length")
    assert list(value) == [7] and not np.isnan(value[7]) and value[7] >= 0


@pytest.mark.parametrize("shape", SHAPES)
def test_dual_betweenness_with_collinear_streets_is_finite_and_complete(shape):
    nodes, edges = cat.network_in(shape, "range_index")
    nodes_dual, edges_dual = ci.dual_gdf(nodes, edges, cat.CRS)
    dual = ci.dual_graph_from_gdf(nodes_dual, edges_dual)
    values = ci.calculate_centrality(dual, "betweenness", weight="rad", normalized=True)
    assert set(values) == set(edges["edgeID"])
    assert all(np.isfinite(v) and 0 <= v <= 1 + 1e-12 for v in values.values())


@pytest.mark.parametrize("kind", ["graph", "multigraph"])
@pytest.mark.parametrize("shape", SHAPES)
def test_append_edges_metrics_gives_every_street_one_value(shape, kind):
    nodes, edges = cat.network_in(shape, "shuffled")
    graph = (
        ci.graph_from_gdf(nodes, edges)
        if kind == "graph"
        else ci.graph_from_gdf(nodes, edges, multi=True)
    )
    values = ci.edge_betweenness_centrality(graph, weight="length")
    out = ci.append_edges_metrics(edges, graph, [values], ["Eb"])
    assert sorted(out["edgeID"]) == sorted(edges["edgeID"]), "rows lost or added"
    assert not out["Eb"].isna().any(), "a street without a value"
    assert list(out.index) == list(out["edgeID"])
