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


def _exact_betweenness(graph):
    """Betweenness by listing every simple path, in exact arithmetic: the shortest paths are those
    of the least total weight and, among them, of the fewest edges of weight 0."""
    import itertools
    from fractions import Fraction

    nodes = dict.fromkeys(graph, Fraction(0))
    edges = {frozenset(edge): Fraction(0) for edge in graph.edges}
    for source, target in itertools.combinations(graph.nodes, 2):
        paths = []
        for path in nx.all_simple_paths(graph, source, target):
            weights = [graph[a][b]["weight"] for a, b in itertools.pairwise(path)]
            key = (sum(Fraction(w) for w in weights), sum(w == 0 for w in weights))
            paths.append((key, path))
        best = min(key for key, _ in paths)
        shortest = [path for key, path in paths if key == best]
        for path in shortest:
            for node in path[1:-1]:
                nodes[node] += Fraction(1, len(shortest))
            for a, b in itertools.pairwise(path):
                edges[frozenset((a, b))] += Fraction(1, len(shortest))
    return nodes, edges


@pytest.mark.parametrize("seed", range(12))
def test_betweenness_with_zero_weights_is_exact(seed):
    # igraph's betweenness refuses weights of 0 (collinear segments in the dual graph), and
    # NetworkX counts some shortest paths twice through them.
    rng = __import__("random").Random(seed)
    graph = nx.gnm_random_graph(8, 13, seed=seed)
    if not nx.is_connected(graph):
        pytest.skip("a disconnected draw")
    for u, v in graph.edges:
        graph[u][v]["weight"] = rng.choice([0, 0, 1, 2, 3]) + rng.choice([0, 0.5])
    expected_nodes, expected_edges = _exact_betweenness(graph)

    nodes = ci.calculate_centrality(graph, measure="betweenness", weight="weight")
    edges = ci.edge_betweenness_centrality(graph, weight="weight")

    assert nodes == pytest.approx({n: float(v) for n, v in expected_nodes.items()}, abs=1e-9)
    assert {frozenset(e): v for e, v in edges.items()} == pytest.approx(
        {e: float(v) for e, v in expected_edges.items()}, abs=1e-9
    )


def test_betweenness_through_a_weight_of_zero():
    graph = nx.Graph()
    graph.add_edge(1, 2, weight=1.0)
    graph.add_edge(2, 3, weight=0.0)
    normalized = ci.calculate_centrality(graph, weight="weight", normalized=True)
    assert normalized == pytest.approx({1: 0.0, 2: 1.0, 3: 0.0})


def test_igraph_node_betweenness_matches_networkx():
    graph = _random_weighted(nx.Graph, seed=7)
    result = ci.calculate_centrality(graph, measure="betweenness", weight="weight")
    expected = nx.betweenness_centrality(graph, weight="weight", normalized=False)
    assert result == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("graph_class", [nx.Graph, nx.DiGraph, nx.MultiGraph])
@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("weight", ["weight", None])
def test_node_betweenness_matches_networkx(graph_class, normalized, weight):
    graph = _random_weighted(graph_class, seed=11)
    result = ci.calculate_centrality(
        graph, measure="betweenness", weight=weight, normalized=normalized
    )
    expected = nx.betweenness_centrality(graph, weight=weight, normalized=normalized)
    assert result == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("measure", ["closeness", "straightness"])
def test_centrality_without_weight_counts_every_edge_as_one(measure):
    weighted = _path_graph()
    for _, _, data in weighted.edges(data=True):
        data["weight"] = 1.0
    unweighted = _path_graph()
    for _, _, data in unweighted.edges(data=True):
        data["weight"] = 9.0  # ignored
    assert ci.calculate_centrality(unweighted, measure=measure, weight=None) == pytest.approx(
        ci.calculate_centrality(weighted, measure=measure, weight="weight")
    )


def test_edge_betweenness_of_parallel_edges_without_the_weight():
    # A missing weight counts as 1 in the path lengths and among the parallel edges alike.
    graph = nx.MultiGraph()
    graph.add_edge(0, 1, length=1.0)
    graph.add_edge(1, 2)
    graph.add_edge(1, 2, length=1.0)
    expected = nx.edge_betweenness_centrality(graph, weight="length", normalized=False)
    assert ci.edge_betweenness_centrality(graph, weight="length") == pytest.approx(expected)
    graph.remove_edge(1, 2, key=1)
    graph.add_edge(1, 2)  # every shortest parallel edge lacks the weight
    expected = nx.edge_betweenness_centrality(graph, weight="length", normalized=False)
    assert ci.edge_betweenness_centrality(graph, weight="length") == pytest.approx(expected)
