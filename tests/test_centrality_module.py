"""Tests for centrality delegation."""

from __future__ import annotations

import networkx as nx
import pytest

import cityImage as ci


def _path_graph():
    graph = nx.Graph()
    graph.add_node(1, x=0.0, y=0.0, opportunity=10.0)
    graph.add_node(2, x=1.0, y=0.0, opportunity=20.0)
    graph.add_node(3, x=2.0, y=0.0, opportunity=30.0)
    graph.add_edge(1, 2, weight=1.0, edgeID=101)
    graph.add_edge(2, 3, weight=1.0, edgeID=102)
    return graph


def test_standard_centrality_can_delegate_to_networkx_without_igraph():
    graph = _path_graph()

    betweenness = ci.calculate_centrality(
        graph,
        measure="betweenness",
        weight="weight",
        normalized=True,
        backend="networkx",
    )
    closeness = ci.calculate_centrality(
        graph,
        measure="closeness",
        weight="weight",
        backend="networkx",
    )

    assert betweenness == {1: 0.0, 2: 1.0, 3: 0.0}
    assert closeness[2] > closeness[1]
    assert closeness[2] > closeness[3]


def test_igraph_backend_preserves_reach_semantics_when_extra_is_available():
    pytest.importorskip("igraph")

    graph = _path_graph()
    reach = ci.calculate_centrality(
        graph,
        measure="reach",
        weight="weight",
        radius=1.0,
        attribute="opportunity",
    )

    assert reach == {1: 20.0, 2: 40.0, 3: 20.0}


def test_igraph_backend_preserves_straightness_semantics_when_extra_is_available():
    pytest.importorskip("igraph")

    graph = _path_graph()
    straightness = ci.calculate_centrality(
        graph,
        measure="straightness",
        weight="weight",
        normalized=True,
    )

    assert straightness == {
        1: pytest.approx(1.0),
        2: pytest.approx(1.0),
        3: pytest.approx(1.0),
    }


def test_invalid_backend_raises_clear_error():
    graph = _path_graph()

    with pytest.raises(ValueError, match="backend"):
        ci.calculate_centrality(graph, backend="not-a-backend")


def _random_weighted(graph_class, seed, zero_share=0.0):
    rng = __import__("random").Random(seed)
    base = nx.gnm_random_graph(60, 150, seed=seed, directed=graph_class is nx.DiGraph)
    graph = graph_class()
    graph.add_nodes_from((node * 7 + 3, {"x": 0.0, "y": 0.0}) for node in base)  # sparse IDs
    for u, v in base.edges:
        weight = 0.0 if rng.random() < zero_share else rng.uniform(0.1, 3.0)
        graph.add_edge(u * 7 + 3, v * 7 + 3, weight=weight)
    if graph.is_multigraph():  # parallel edges: one as short, one longer
        u, v = next(iter(base.edges))
        graph.add_edge(u * 7 + 3, v * 7 + 3, weight=graph[u * 7 + 3][v * 7 + 3][0]["weight"])
        graph.add_edge(u * 7 + 3, v * 7 + 3, weight=50.0)
    return graph


@pytest.mark.parametrize("graph_class", [nx.Graph, nx.DiGraph, nx.MultiGraph])
@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("weight", ["weight", None])
def test_edge_betweenness_matches_networkx(graph_class, normalized, weight):
    graph = _random_weighted(graph_class, seed=3)
    expected = nx.edge_betweenness_centrality(graph, weight=weight, normalized=normalized)
    result = ci.edge_betweenness_centrality(graph, weight=weight, normalized=normalized)
    assert result.keys() == expected.keys()
    for edge, value in expected.items():
        assert result[edge] == pytest.approx(value, abs=1e-9)


def test_betweenness_with_zero_weights_matches_networkx():
    # igraph's betweenness refuses weights of 0 (collinear segments in the dual graph).
    graph = _random_weighted(nx.Graph, seed=5, zero_share=0.3)
    nodes = ci.calculate_centrality(graph, measure="betweenness", weight="weight")
    edges = ci.edge_betweenness_centrality(graph, weight="weight")
    assert nodes == pytest.approx(
        nx.betweenness_centrality(graph, weight="weight", normalized=False)
    )
    assert edges == pytest.approx(
        nx.edge_betweenness_centrality(graph, weight="weight", normalized=False)
    )


def test_igraph_node_betweenness_matches_networkx():
    graph = _random_weighted(nx.Graph, seed=7)
    result = ci.calculate_centrality(graph, measure="betweenness", weight="weight")
    expected = nx.betweenness_centrality(graph, weight="weight", normalized=False)
    assert result == pytest.approx(expected, abs=1e-9)
